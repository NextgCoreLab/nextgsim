//! CLI Command Handler for gNB Application
//!
//! This module implements the command handler for CLI commands sent to the gNB.
//! It processes commands like status queries, UE listing, and UE release requests.
//!
//! # Architecture
//!
//! The command handler receives `CliCommand` messages from the App task and
//! generates appropriate responses. It accesses gNB state through the task base
//! to gather information about connected AMFs, UEs, and overall status.
//!
//! # Reference
//!
//! Based on UERANSIM's `src/gnb/app/cmd_handler.cpp` implementation.

use std::net::SocketAddr;

use super::status::{GnbStatusInfo, UserPlaneDropCounts};
use crate::tasks::{GnbCliCommandType, GnbTaskBase, SatelliteSwitch};
use nextgsim_common::geo::GeoLocation;
use nextgsim_rrc::procedures::suspend_config::T380_MINUTES_TO_INDEX;

/// Response from a CLI command.
#[derive(Debug, Clone)]
pub struct CliResponse {
    /// Response content
    pub content: String,
    /// Whether this is an error response
    pub is_error: bool,
    /// Destination address for the response
    pub destination: Option<SocketAddr>,
}

impl CliResponse {
    /// Creates a successful response.
    pub fn success(content: String, destination: Option<SocketAddr>) -> Self {
        Self {
            content,
            is_error: false,
            destination,
        }
    }

    /// Creates an error response.
    pub fn error(content: String, destination: Option<SocketAddr>) -> Self {
        Self {
            content,
            is_error: true,
            destination,
        }
    }
}

/// CLI command handler for the gNB.
///
/// This handler processes CLI commands and generates responses.
/// It requires access to the gNB task base for querying state.
pub struct GnbCmdHandler<'a> {
    /// Reference to the task base for accessing gNB state
    task_base: &'a GnbTaskBase,
    /// Current status information
    status_info: &'a GnbStatusInfo,
    /// Connected UE contexts (UE ID -> UE info)
    ue_contexts: &'a std::collections::HashMap<i32, UeContext>,
    /// Connected AMF contexts (AMF ID -> AMF info)
    amf_contexts: &'a std::collections::HashMap<i32, AmfContext>,
}

/// UE context information for CLI display.
#[derive(Debug, Clone)]
pub struct UeContext {
    /// UE ID
    pub ue_id: i32,
    /// RAN UE NGAP ID
    pub ran_ue_ngap_id: i64,
    /// AMF UE NGAP ID (if assigned)
    pub amf_ue_ngap_id: Option<i64>,
}

impl UeContext {
    /// Creates a new UE context.
    pub fn new(ue_id: i32, ran_ue_ngap_id: i64) -> Self {
        Self {
            ue_id,
            ran_ue_ngap_id,
            amf_ue_ngap_id: None,
        }
    }

    /// Formats the UE context as YAML.
    pub fn to_yaml(&self) -> String {
        let mut yaml = format!(
            "ue_id: {}\nran_ue_ngap_id: {}",
            self.ue_id, self.ran_ue_ngap_id
        );
        if let Some(amf_id) = self.amf_ue_ngap_id {
            yaml.push_str(&format!("\namf_ue_ngap_id: {amf_id}"));
        }
        yaml
    }
}

/// An AMF with an NG interface, for CLI display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmfContext {
    /// The SCTP client ID of the association
    pub amf_id: i32,
    /// AMF name (if provided)
    pub amf_name: Option<String>,
}

impl<'a> GnbCmdHandler<'a> {
    /// Creates a new command handler.
    pub fn new(
        task_base: &'a GnbTaskBase,
        status_info: &'a GnbStatusInfo,
        ue_contexts: &'a std::collections::HashMap<i32, UeContext>,
        amf_contexts: &'a std::collections::HashMap<i32, AmfContext>,
    ) -> Self {
        Self {
            task_base,
            status_info,
            ue_contexts,
            amf_contexts,
        }
    }

    /// Handles a CLI command and returns a response.
    pub fn handle_command(
        &self,
        command: &GnbCliCommandType,
        response_addr: Option<SocketAddr>,
    ) -> CliResponse {
        match command {
            GnbCliCommandType::Info => self.handle_info(response_addr),
            GnbCliCommandType::Status => self.handle_status(response_addr),
            GnbCliCommandType::AmfList => self.handle_amf_list(response_addr),
            GnbCliCommandType::UeList => self.handle_ue_list(response_addr),
            GnbCliCommandType::UeInfo { ue_id } => self.handle_ue_info(*ue_id, response_addr),
            GnbCliCommandType::UeRelease { ue_id } => self.handle_ue_release(*ue_id, response_addr),
            GnbCliCommandType::CounterCheck { ue_id } => {
                self.handle_counter_check(*ue_id, response_addr)
            }
            GnbCliCommandType::UeSuspend {
                ue_id,
                t380_minutes,
            } => self.handle_ue_suspend(*ue_id, *t380_minutes, response_addr),
            GnbCliCommandType::XnPathSwitch { ue_id, .. } => {
                self.handle_xn_path_switch(*ue_id, response_addr)
            }
            GnbCliCommandType::RanConfigUpdate { amf_id } => {
                self.handle_ran_config_update(*amf_id, response_addr)
            }
            GnbCliCommandType::Satellite(change) => self.handle_satellite(*change, response_addr),
            GnbCliCommandType::Location(to) => self.handle_location(*to, response_addr),
            GnbCliCommandType::NgRemoval { amf_id } => {
                self.handle_ng_removal(*amf_id, response_addr)
            }
            GnbCliCommandType::UpSetupFail { psi } => {
                self.handle_up_setup_fail(*psi, response_addr)
            }
        }
    }

    /// Handles the UP-SETUP-FAIL test fault (nextgsim#609).
    ///
    /// Refused unless the gNB config opts in with `test_faults: true`: it makes
    /// the gNB fail a session it could set up. On success the App task arms it in
    /// the NGAP task.
    fn handle_up_setup_fail(&self, psi: u8, response_addr: Option<SocketAddr>) -> CliResponse {
        if !self.task_base.config.test_faults {
            return CliResponse::error(
                "up-setup-fail is a test fault and this gNB does not allow test faults \
                 (set test_faults: true in its config)"
                    .to_string(),
                response_addr,
            );
        }
        CliResponse::success(
            format!(
                "Armed: the next PDU session resource setup of PSI {psi}, for whichever UE \
                 comes first, fails once (exact only with one UE)"
            ),
            response_addr,
        )
    }

    /// Handles the INFO command - shows gNB configuration.
    fn handle_info(&self, response_addr: Option<SocketAddr>) -> CliResponse {
        let config = &self.task_base.config;
        let yaml = format!(
            "nci: {}\n\
             gnb_id_length: {}\n\
             plmn:\n  mcc: {}\n  mnc: {}\n\
             tac: {}\n\
             link_ip: {}\n\
             ngap_ip: {}\n\
             gtp_ip: {}",
            config.nci,
            config.gnb_id_length,
            config.plmn.mcc,
            config.plmn.mnc,
            config.tac,
            config.link_ip,
            config.ngap_ip,
            config.gtp_ip,
        );
        CliResponse::success(yaml, response_addr)
    }

    /// Handles the STATUS command - shows gNB status.
    fn handle_status(&self, response_addr: Option<SocketAddr>) -> CliResponse {
        let drops = &self.task_base.user_plane_drops;
        let status = GnbStatusInfo {
            user_plane_drops: UserPlaneDropCounts {
                uplink: drops.uplink(),
                downlink: drops.downlink(),
            },
            signalling_backlogs: self.task_base.signalling_backlogs.count(),
            ..self.status_info.clone()
        };
        match status.to_yaml() {
            Ok(yaml) => CliResponse::success(yaml, response_addr),
            Err(e) => CliResponse::error(format!("Failed to serialize status: {e}"), response_addr),
        }
    }

    /// Handles the `AMF_LIST` command - shows connected AMFs.
    fn handle_amf_list(&self, response_addr: Option<SocketAddr>) -> CliResponse {
        if self.amf_contexts.is_empty() {
            return CliResponse::success("amfs: []".to_string(), response_addr);
        }

        let mut yaml = String::from("amfs:");
        let mut amfs: Vec<_> = self.amf_contexts.values().collect();
        amfs.sort_unstable_by_key(|amf| amf.amf_id);
        for amf in amfs {
            yaml.push_str(&format!("\n  - id: {}", amf.amf_id));
            if let Some(name) = &amf.amf_name {
                yaml.push_str(&format!("\n    name: {name}"));
            }
        }
        CliResponse::success(yaml, response_addr)
    }

    /// Handles the `UE_LIST` command - shows connected UEs.
    fn handle_ue_list(&self, response_addr: Option<SocketAddr>) -> CliResponse {
        if self.ue_contexts.is_empty() {
            return CliResponse::success("ues: []".to_string(), response_addr);
        }

        let mut yaml = String::from("ues:");
        for ue in self.ue_contexts.values() {
            yaml.push_str(&format!(
                "\n  - ue_id: {}\n    ran_ngap_id: {}",
                ue.ue_id, ue.ran_ue_ngap_id
            ));
            if let Some(amf_id) = ue.amf_ue_ngap_id {
                yaml.push_str(&format!("\n    amf_ngap_id: {amf_id}"));
            }
        }
        CliResponse::success(yaml, response_addr)
    }

    /// Handles the `UE_INFO` command - shows details for a specific UE.
    fn handle_ue_info(&self, ue_id: i32, response_addr: Option<SocketAddr>) -> CliResponse {
        match self.ue_contexts.get(&ue_id) {
            Some(ue) => CliResponse::success(ue.to_yaml(), response_addr),
            None => CliResponse::error(format!("UE not found with ID: {ue_id}"), response_addr),
        }
    }

    /// Handles the `UE_RELEASE` command - requests UE context release.
    ///
    /// Note: This only validates the UE exists. The actual release is performed
    /// by sending a message to the NGAP task.
    fn handle_ue_release(&self, ue_id: i32, response_addr: Option<SocketAddr>) -> CliResponse {
        if !self.ue_contexts.contains_key(&ue_id) {
            return CliResponse::error(format!("UE not found with ID: {ue_id}"), response_addr);
        }
        // The actual release will be triggered by the App task after this returns
        CliResponse::success(
            format!("Requesting UE context release for UE {ue_id}"),
            response_addr,
        )
    }

    /// Handles the COUNTER-CHECK command (TS 38.331 §5.3.6, #938). The RRC task does the
    /// check and logs its result.
    fn handle_counter_check(&self, ue_id: i32, response_addr: Option<SocketAddr>) -> CliResponse {
        if !cfg!(feature = "drb-pdcp") {
            return CliResponse::error(
                "counter-check needs a gNB built with drb-pdcp: the DRBs have no COUNT without it"
                    .to_string(),
                response_addr,
            );
        }
        if !self.ue_contexts.contains_key(&ue_id) {
            return CliResponse::error(format!("UE not found with ID: {ue_id}"), response_addr);
        }
        CliResponse::success(
            format!("Checking the COUNTs of UE {ue_id}; the result is in the gNB log"),
            response_addr,
        )
    }

    /// Handles the UE-SUSPEND command (TS 38.331 §5.3.8.3, issue #38).
    ///
    /// Validates the UE and the `t380` before the App task forwards anything: an
    /// unknown UE is an operator typo, and a `t380` outside
    /// `PeriodicRNAU-TimerValue` would be refused later by
    /// `initiate_rrc_suspend` — which would then fall back to a plain *release*,
    /// so the operator would have released the UE by asking to suspend it.
    fn handle_ue_suspend(
        &self,
        ue_id: i32,
        t380_minutes: Option<u16>,
        response_addr: Option<SocketAddr>,
    ) -> CliResponse {
        if !self.ue_contexts.contains_key(&ue_id) {
            return CliResponse::error(format!("UE not found with ID: {ue_id}"), response_addr);
        }
        if let Some(minutes) = t380_minutes {
            if !T380_MINUTES_TO_INDEX.iter().any(|(m, _)| *m == minutes) {
                let legal: Vec<String> = T380_MINUTES_TO_INDEX
                    .iter()
                    .map(|(m, _)| m.to_string())
                    .collect();
                return CliResponse::error(
                    format!(
                        "t380 of {minutes} minutes is not a PeriodicRNAU-TimerValue; \
                         legal values are {}",
                        legal.join(", ")
                    ),
                    response_addr,
                );
            }
        }
        CliResponse::success(
            format!(
                "Suspending UE {ue_id} to RRC_INACTIVE (t380={t380_minutes:?} min); without \
                 SRB2 and a DRB it is released instead"
            ),
            response_addr,
        )
    }

    /// Handles the XN-PATH-SWITCH command (TS 38.413 §8.4.4, issue #39).
    ///
    /// Validates the UE before the App task forwards anything: a PATH SWITCH REQUEST for
    /// a UE this node does not hold would ask the 5GC to move tunnels that do not exist.
    fn handle_xn_path_switch(&self, ue_id: i32, response_addr: Option<SocketAddr>) -> CliResponse {
        if !self.ue_contexts.contains_key(&ue_id) {
            return CliResponse::error(format!("UE not found with ID: {ue_id}"), response_addr);
        }
        CliResponse::success(
            format!("Sending PATH SWITCH REQUEST for UE {ue_id}"),
            response_addr,
        )
    }

    /// Answers `satellite`: switches if asked to, and shows the result.
    fn handle_satellite(
        &self,
        change: Option<SatelliteSwitch>,
        response_addr: Option<SocketAddr>,
    ) -> CliResponse {
        let site = &self.task_base.site;
        match change {
            Some(SatelliteSwitch::On(orbit)) => site.switch_on(orbit),
            Some(SatelliteSwitch::Off) => site.switch_off(),
            None => {}
        }
        CliResponse::success(site.describe(), response_addr)
    }

    /// Answers `location`: moves the antenna if asked to, and shows where it is.
    fn handle_location(
        &self,
        to: Option<GeoLocation>,
        response_addr: Option<SocketAddr>,
    ) -> CliResponse {
        let site = &self.task_base.site;
        match to.map_or(Ok(()), |to| site.move_to(to)) {
            Ok(()) => CliResponse::success(site.location().to_string(), response_addr),
            Err(e) => CliResponse::error(e, response_addr),
        }
    }

    /// Answers `ng-removal`. Only an AMF of `amf-list` has an interface to remove.
    fn handle_ng_removal(&self, amf_id: i32, response_addr: Option<SocketAddr>) -> CliResponse {
        if !self.amf_contexts.contains_key(&amf_id) {
            return CliResponse::error(format!("AMF not found with ID: {amf_id}"), response_addr);
        }
        CliResponse::success(
            format!(
                "Asking AMF {amf_id} to remove the NG interface. When it agrees, its UEs are \
                 released and the gNB does not connect to it again before a restart"
            ),
            response_addr,
        )
    }

    /// Handles the RAN-CONFIG-UPDATE command (TS 38.413 §8.7.2, issue #41).
    ///
    /// Validates the target before the App task sends anything: an unknown AMF ID
    /// is an operator typo, and answering "sent" for it would be a lie.
    fn handle_ran_config_update(
        &self,
        amf_id: Option<i32>,
        response_addr: Option<SocketAddr>,
    ) -> CliResponse {
        match amf_id {
            Some(id) if !self.amf_contexts.contains_key(&id) => {
                CliResponse::error(format!("AMF not found with ID: {id}"), response_addr)
            }
            Some(id) => CliResponse::success(
                format!("Sending RAN Configuration Update to AMF {id}"),
                response_addr,
            ),
            None if self.amf_contexts.is_empty() => {
                CliResponse::error("No AMF is connected".to_string(), response_addr)
            }
            None => CliResponse::success(
                format!(
                    "Sending RAN Configuration Update to {} AMF(s)",
                    self.amf_contexts.len()
                ),
                response_addr,
            ),
        }
    }
}

/// Parses a CLI command string into a `GnbCliCommandType`.
///
/// # Supported Commands
///
/// - `info` - Show gNB configuration
/// - `status` - Show gNB status
/// - `amf-list` - List connected AMFs
/// - `ue-list` - List connected UEs
/// - `ue-info <ue_id>` - Show UE details
/// - `ue-release <ue_id>` - Release UE context
/// - `counter-check <ue_id>` - Compare the COUNTs of a UE's DRBs with those of the UE
/// - `ue-suspend <ue_id> [t380_minutes]` - Suspend a UE to RRC_INACTIVE
/// - `xn-path-switch <ue_id> <source_amf_ue_ngap_id>` - Report an Xn handover-in
/// - `ran-config-update [amf_id]` - Send a RAN Configuration Update (all AMFs if omitted)
/// - `satellite [on [leo|meo|geo|haps] | off]` - Show or change whether the cell is on a
///   satellite
/// - `location [<latitude> <longitude> [altitude_m] [speed_m_s] [heading_deg]]` - Show or
///   change where the antenna is
/// - `ng-removal <amf_id>` - Ask an AMF to remove the NG interface
/// - `up-setup-fail <psi>` - Test fault: fail the next setup of a PDU session with ID
///   `psi` once, for whichever UE comes first, so exact only with one UE (needs
///   `test_faults: true`)
///
/// # Returns
///
/// * `Ok(GnbCliCommandType)` - Successfully parsed command
/// * `Err(String)` - Parse error with description
pub fn parse_cli_command(input: &str) -> Result<GnbCliCommandType, String> {
    let tokens: Vec<&str> = input.split_whitespace().collect();

    if tokens.is_empty() {
        return Err("Empty command".to_string());
    }

    match tokens[0].to_lowercase().as_str() {
        "info" => Ok(GnbCliCommandType::Info),
        "status" => Ok(GnbCliCommandType::Status),
        "amf-list" => Ok(GnbCliCommandType::AmfList),
        "ue-list" => Ok(GnbCliCommandType::UeList),
        "ue-info" => {
            if tokens.len() < 2 {
                return Err("ue-info requires a UE ID argument".to_string());
            }
            let ue_id = tokens[1]
                .parse::<i32>()
                .map_err(|_| format!("Invalid UE ID: {}", tokens[1]))?;
            Ok(GnbCliCommandType::UeInfo { ue_id })
        }
        "ue-release" => {
            if tokens.len() < 2 {
                return Err("ue-release requires a UE ID argument".to_string());
            }
            let ue_id = tokens[1]
                .parse::<i32>()
                .map_err(|_| format!("Invalid UE ID: {}", tokens[1]))?;
            Ok(GnbCliCommandType::UeRelease { ue_id })
        }
        "counter-check" => {
            let token = tokens.get(1).ok_or("Usage: counter-check <ue_id>")?;
            let ue_id = token
                .parse::<i32>()
                .map_err(|_| format!("Invalid UE ID: {token}"))?;
            Ok(GnbCliCommandType::CounterCheck { ue_id })
        }
        // `xn-path-switch <ue_id> <source_amf_ue_ngap_id>`. Both arguments are required:
        // the source's AMF UE NGAP ID is what an Xn peer would have supplied, and there is
        // no sensible default for it (see `NgapMessage::SendPathSwitchRequest`).
        "xn-path-switch" => {
            if tokens.len() < 3 {
                return Err("Usage: xn-path-switch <ue_id> <source_amf_ue_ngap_id>".to_string());
            }
            let ue_id = tokens[1]
                .parse::<i32>()
                .map_err(|_| format!("Invalid UE ID: {}", tokens[1]))?;
            let source_amf_ue_ngap_id = tokens[2]
                .parse::<u64>()
                .map_err(|_| format!("Invalid source AMF UE NGAP ID: {}", tokens[2]))?;
            Ok(GnbCliCommandType::XnPathSwitch {
                ue_id,
                source_amf_ue_ngap_id,
            })
        }
        // `ue-suspend <ue_id> [t380_minutes]`. The t380 is optional because a UE can be
        // suspended with no periodic RNAU at all -- the RNA-crossing trigger still
        // applies (TS 38.304 §5.5).
        "ue-suspend" => {
            if tokens.len() < 2 {
                return Err("Usage: ue-suspend <ue_id> [t380_minutes]".to_string());
            }
            let ue_id = tokens[1]
                .parse::<i32>()
                .map_err(|_| format!("Invalid UE ID: {}", tokens[1]))?;
            let t380_minutes = match tokens.get(2) {
                None => None,
                Some(token) => Some(
                    token
                        .parse::<u16>()
                        .map_err(|_| format!("Invalid t380 minutes: {token}"))?,
                ),
            };
            Ok(GnbCliCommandType::UeSuspend {
                ue_id,
                t380_minutes,
            })
        }
        // An optional AMF ID: with none, every Ready AMF is told. TS 38.413 §8.7.2
        // is per-association, and an operator whose configuration changed means it
        // changed for all of them.
        "ran-config-update" => {
            let amf_id = match tokens.get(1) {
                None => None,
                Some(token) => Some(
                    token
                        .parse::<i32>()
                        .map_err(|_| format!("Invalid AMF ID: {token}"))?,
                ),
            };
            Ok(GnbCliCommandType::RanConfigUpdate { amf_id })
        }
        "satellite" => match tokens[1..] {
            [] => Ok(GnbCliCommandType::Satellite(None)),
            ["on"] => Ok(GnbCliCommandType::Satellite(Some(SatelliteSwitch::On(
                None,
            )))),
            ["on", orbit] => Ok(GnbCliCommandType::Satellite(Some(SatelliteSwitch::On(
                Some(orbit.parse()?),
            )))),
            ["off"] => Ok(GnbCliCommandType::Satellite(Some(SatelliteSwitch::Off))),
            _ => Err("Usage: satellite [on [leo|meo|geo|haps] | off]".to_string()),
        },
        "location" => Ok(GnbCliCommandType::Location(match &tokens[1..] {
            [] => None,
            args => Some(GeoLocation::parse(args)?),
        })),
        "ng-removal" => {
            let Some(token) = tokens.get(1) else {
                return Err("Usage: ng-removal <amf_id> (see amf-list)".to_string());
            };
            let amf_id = token
                .parse::<i32>()
                .map_err(|_| format!("Invalid AMF ID: {token}"))?;
            Ok(GnbCliCommandType::NgRemoval { amf_id })
        }
        // `up-setup-fail <psi>` (nextgsim#609), a test fault. PSI 0 is "no PDU
        // session" and 15 is the last one (TS 24.007 §11.2.3.1b).
        "up-setup-fail" => {
            let Some(token) = tokens.get(1) else {
                return Err(
                    "Usage: up-setup-fail <psi> (test fault: fails the next setup of \
                            that PSI for whichever UE comes first)"
                        .to_string(),
                );
            };
            let psi = token
                .parse::<u8>()
                .ok()
                .filter(|p| (1..=15).contains(p))
                .ok_or_else(|| format!("Invalid PDU session ID: {token} (1..=15)"))?;
            Ok(GnbCliCommandType::UpSetupFail { psi })
        }
        _ => Err(format!("Unknown command: {}", tokens[0])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::{
        AppMessage, GtpMessage, NgapMessage, RlsMessage, RrcMessage, SctpMessage, TaskHandle,
        TaskMessage,
    };
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;
    use std::collections::HashMap;
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::Arc;
    use tokio::sync::mpsc;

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
    fn test_parse_info_command() {
        let cmd = parse_cli_command("info").unwrap();
        assert!(matches!(cmd, GnbCliCommandType::Info));
    }

    #[test]
    fn test_parse_status_command() {
        let cmd = parse_cli_command("status").unwrap();
        assert!(matches!(cmd, GnbCliCommandType::Status));
    }

    /// #1066: the switch and the place, and what the commands answer.
    #[test]
    fn the_cell_goes_to_a_satellite_and_moves_by_command_1066() {
        let base = create_task_base(test_config());
        let status = GnbStatusInfo::default();
        let (ues, amfs) = (HashMap::new(), HashMap::new());
        let handler = GnbCmdHandler::new(&base, &status, &ues, &amfs);
        let run = |line: &str| {
            let command = parse_cli_command(line).expect(line);
            handler.handle_command(&command, None)
        };
        assert_eq!(run("satellite").content, "satellite: false");
        assert!(!run("location 48.14 11.58 520").is_error);
        assert_eq!(
            run("location").content,
            "latitude_deg: 48.140000\nlongitude_deg: 11.580000\naltitude_m: 520\n\
             speed_m_s: 0.0\nheading_deg: 0.0"
        );
        let on = run("satellite on").content;
        assert!(on.starts_with("satellite: true\ntype: LEO\nlatitude_deg: 48.14"));
        assert!(on.contains("one_way_delay_ms: 2.001"), "{on}");
        assert!(run("satellite on geo").content.contains("k_offset: 279"));
        assert!(run("location 0 19.2")
            .content
            .contains("altitude_m: 35786000"));
        let low = run("location 0 19.2 520");
        assert!(low.is_error && low.content.contains("8000"));
        assert_eq!(run("satellite off").content, "satellite: false");
        assert!(run("location").content.contains("altitude_m: 520"));

        for bad in [
            "satellite up",
            "satellite on moon",
            "satellite off now",
            "location 48",
            "location 91 0",
        ] {
            assert!(parse_cli_command(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn test_parse_amf_list_command() {
        let cmd = parse_cli_command("amf-list").unwrap();
        assert!(matches!(cmd, GnbCliCommandType::AmfList));
    }

    #[test]
    fn test_parse_ue_list_command() {
        let cmd = parse_cli_command("ue-list").unwrap();
        assert!(matches!(cmd, GnbCliCommandType::UeList));
    }

    #[test]
    fn test_parse_ue_info_command() {
        let cmd = parse_cli_command("ue-info 42").unwrap();
        assert!(matches!(cmd, GnbCliCommandType::UeInfo { ue_id: 42 }));
    }

    #[test]
    fn test_parse_ue_release_command() {
        let cmd = parse_cli_command("ue-release 123").unwrap();
        assert!(matches!(cmd, GnbCliCommandType::UeRelease { ue_id: 123 }));
    }

    #[test]
    fn counter_check_parses_a_ue_id_938() {
        assert!(matches!(
            parse_cli_command("counter-check 7"),
            Ok(GnbCliCommandType::CounterCheck { ue_id: 7 })
        ));
        assert!(parse_cli_command("counter-check").is_err());
        assert!(parse_cli_command("counter-check x").is_err());
    }

    /// Refused for an unknown UE, and in a build whose DRBs have no COUNT.
    #[test]
    fn counter_check_needs_a_ue_and_drb_pdcp_938() {
        let task_base = create_task_base(test_config());
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::from([(42, UeContext::new(42, 4200))]);
        let amf_contexts = HashMap::new();
        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let ask = |ue_id| handler.handle_command(&GnbCliCommandType::CounterCheck { ue_id }, None);
        assert!(ask(999).is_error);
        assert_eq!(ask(42).is_error, !cfg!(feature = "drb-pdcp"));
    }

    #[test]
    fn test_parse_empty_command() {
        let result = parse_cli_command("");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Empty"));
    }

    #[test]
    fn test_parse_unknown_command() {
        let result = parse_cli_command("unknown");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unknown"));
    }

    #[test]
    fn test_parse_ue_info_missing_id() {
        let result = parse_cli_command("ue-info");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("requires"));
    }

    #[test]
    fn test_parse_ue_info_invalid_id() {
        let result = parse_cli_command("ue-info abc");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid"));
    }

    /// #609: `up-setup-fail <psi>` parses a PSI in 1..=15 and nothing else.
    #[test]
    fn up_setup_fail_parses_a_psi_609() {
        assert!(matches!(
            parse_cli_command("up-setup-fail 1"),
            Ok(GnbCliCommandType::UpSetupFail { psi: 1 })
        ));
        assert!(matches!(
            parse_cli_command("up-setup-fail 15"),
            Ok(GnbCliCommandType::UpSetupFail { psi: 15 })
        ));
        for bad in [
            "up-setup-fail",
            "up-setup-fail 0",
            "up-setup-fail 16",
            "up-setup-fail x",
        ] {
            assert!(parse_cli_command(bad).is_err(), "{bad:?}");
        }
    }

    /// #609: the `up-setup-fail` test fault is refused unless the gNB config sets
    /// `test_faults: true`, and answered as armed when it does. The App task
    /// forwards it to NGAP only on a non-error answer.
    ///
    /// REVERT-VERIFIED (specs/evidence-609): without the config check, this fails
    /// at "refused when off".
    #[test]
    fn up_setup_fail_is_refused_unless_test_faults_609() {
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();
        let cmd = GnbCliCommandType::UpSetupFail { psi: 1 };

        let off = create_task_base(test_config());
        assert!(!off.config.test_faults, "off by default");
        let response = GnbCmdHandler::new(&off, &status_info, &ue_contexts, &amf_contexts)
            .handle_command(&cmd, None);
        assert!(response.is_error, "refused when off: {}", response.content);
        assert!(
            response.content.contains("test_faults"),
            "{}",
            response.content
        );

        let mut config = test_config();
        config.test_faults = true;
        let on = create_task_base(config);
        let response = GnbCmdHandler::new(&on, &status_info, &ue_contexts, &amf_contexts)
            .handle_command(&cmd, None);
        assert!(!response.is_error, "armed when on: {}", response.content);
        assert!(response.content.contains("PSI 1"), "{}", response.content);
    }

    #[test]
    fn test_handle_info_command() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::Info, None);

        assert!(!response.is_error);
        assert!(response.content.contains("nci: 16"));
        assert!(response.content.contains("mcc: 310"));
    }

    #[test]
    fn test_handle_status_command() {
        let config = test_config();
        let task_base = create_task_base(config);
        let mut status_info = GnbStatusInfo::new();
        status_info.is_ngap_up = true;
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::Status, None);

        assert!(!response.is_error);
        assert!(response.content.contains("is-ngap-up: true"));
        assert!(response
            .content
            .contains("user-plane-drops:\n  uplink: 0\n  downlink: 0"));
        assert!(response.content.contains("signalling-backlogs: 0"));
        // #902: a backlog towards a task that reads nothing.
        let (stuck, _rx) = mpsc::channel(1);
        let mut outbox = crate::queues::Outbox::new(
            "test",
            &TaskHandle::new(stuck),
            &task_base.signalling_backlogs,
        );
        for m in 0..=crate::queues::OUTBOX_LIMIT {
            outbox.send(m);
        }

        // #868: the counters the GTP and RLS tasks write. Both queues are closed
        // here, so every packet offered is dropped.
        let drops = &task_base.user_plane_drops;
        let mut uplink = drops.uplink_sender(&task_base.gtp_tx);
        for _ in 0..2 {
            uplink.offer(GtpMessage::UeContextRelease { ue_id: 1 });
        }
        drops
            .downlink_sender(&task_base.rls_tx)
            .offer(RlsMessage::SetOffAir);
        let response = handler.handle_command(&GnbCliCommandType::Status, None);
        assert!(response
            .content
            .contains("user-plane-drops:\n  uplink: 2\n  downlink: 1"));
        assert!(response.content.contains("signalling-backlogs: 1"));
    }

    #[test]
    fn test_handle_ue_list_empty() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::UeList, None);

        assert!(!response.is_error);
        assert!(response.content.contains("ues: []"));
    }

    #[test]
    fn test_handle_ue_list_with_ues() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let mut ue_contexts = HashMap::new();
        ue_contexts.insert(1, UeContext::new(1, 100));
        ue_contexts.insert(2, UeContext::new(2, 200));
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::UeList, None);

        assert!(!response.is_error);
        assert!(response.content.contains("ue_id: 1"));
        assert!(response.content.contains("ue_id: 2"));
    }

    #[test]
    fn test_handle_ue_info_found() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let mut ue_contexts = HashMap::new();
        let mut ue = UeContext::new(42, 4200);
        ue.amf_ue_ngap_id = Some(9999);
        ue_contexts.insert(42, ue);
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::UeInfo { ue_id: 42 }, None);

        assert!(!response.is_error);
        assert!(response.content.contains("ue_id: 42"));
        assert!(response.content.contains("ran_ue_ngap_id: 4200"));
        assert!(response.content.contains("amf_ue_ngap_id: 9999"));
    }

    #[test]
    fn test_handle_ue_info_not_found() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::UeInfo { ue_id: 999 }, None);

        assert!(response.is_error);
        assert!(response.content.contains("not found"));
    }

    #[test]
    fn test_handle_ue_release_found() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let mut ue_contexts = HashMap::new();
        ue_contexts.insert(42, UeContext::new(42, 4200));
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::UeRelease { ue_id: 42 }, None);

        assert!(!response.is_error);
        assert!(response.content.contains("Requesting"));
    }

    #[test]
    fn test_handle_ue_release_not_found() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::UeRelease { ue_id: 999 }, None);

        assert!(response.is_error);
        assert!(response.content.contains("not found"));
    }

    #[test]
    fn test_handle_amf_list_empty() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::AmfList, None);

        assert!(!response.is_error);
        assert!(response.content.contains("amfs: []"));
    }

    #[test]
    fn test_handle_amf_list_with_amfs() {
        let config = test_config();
        let task_base = create_task_base(config);
        let status_info = GnbStatusInfo::new();
        let ue_contexts = HashMap::new();
        let mut amf_contexts = HashMap::new();
        for (amf_id, name) in [(2, None), (1, Some("amf-a"))] {
            let amf_name = name.map(str::to_string);
            amf_contexts.insert(amf_id, AmfContext { amf_id, amf_name });
        }

        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        let response = handler.handle_command(&GnbCliCommandType::AmfList, None);

        assert!(!response.is_error);
        assert!(response.content.contains("amfs:"));
    }

    #[test]
    fn test_ue_context_to_yaml() {
        let mut ue = UeContext::new(1, 100);
        ue.amf_ue_ngap_id = Some(200);
        let yaml = ue.to_yaml();
        assert!(yaml.contains("ue_id: 1"));
        assert!(yaml.contains("ran_ue_ngap_id: 100"));
        assert!(yaml.contains("amf_ue_ngap_id: 200"));
    }

    #[test]
    fn test_cli_response_success() {
        let response = CliResponse::success("test".to_string(), None);
        assert!(!response.is_error);
        assert_eq!(response.content, "test");
    }

    #[test]
    fn test_cli_response_error() {
        let response = CliResponse::error("error".to_string(), None);
        assert!(response.is_error);
        assert_eq!(response.content, "error");
    }

    #[test]
    fn test_parse_case_insensitive() {
        assert!(parse_cli_command("INFO").is_ok());
        assert!(parse_cli_command("Status").is_ok());
        assert!(parse_cli_command("UE-LIST").is_ok());
    }

    /// #39: the Xn path-switch entry point parses, and both arguments are required.
    #[test]
    fn xn_path_switch_parses_and_requires_both_arguments() {
        assert!(matches!(
            parse_cli_command("xn-path-switch 7 4242").expect("parses"),
            GnbCliCommandType::XnPathSwitch {
                ue_id: 7,
                source_amf_ue_ngap_id: 4242
            }
        ));
        assert!(
            parse_cli_command("xn-path-switch 7").is_err(),
            "the source's AMF UE NGAP ID is what an Xn peer would supply; there is no \
             sensible default for it"
        );
        assert!(parse_cli_command("xn-path-switch").is_err());
        assert!(parse_cli_command("xn-path-switch x 1").is_err());
        assert!(parse_cli_command("xn-path-switch 7 x").is_err());
    }

    /// A PATH SWITCH REQUEST for a UE this node does not hold is refused before anything
    /// is sent: it would ask the 5GC to move tunnels that do not exist.
    ///
    /// A revert round that disabled the check matched no test at all.
    #[test]
    fn xn_path_switch_refuses_a_ue_this_node_does_not_hold() {
        let mut ue_contexts = HashMap::new();
        ue_contexts.insert(42, UeContext::new(42, 4200));
        let amf_contexts = HashMap::new();
        let task_base = create_task_base(GnbConfig::default());
        let status_info = GnbStatusInfo::new();
        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);

        assert!(
            handler
                .handle_command(
                    &GnbCliCommandType::XnPathSwitch {
                        ue_id: 99,
                        source_amf_ue_ngap_id: 1
                    },
                    None
                )
                .is_error,
            "an unknown UE must be refused"
        );
        assert!(
            !handler
                .handle_command(
                    &GnbCliCommandType::XnPathSwitch {
                        ue_id: 42,
                        source_amf_ue_ngap_id: 1
                    },
                    None
                )
                .is_error,
            "and a known one accepted, or the refusal above proves nothing"
        );
    }

    /// #38: the operator-facing entry point for suspension parses, with and without a
    /// `t380`.
    #[test]
    fn ue_suspend_parses_with_and_without_a_t380() {
        assert!(matches!(
            parse_cli_command("ue-suspend 7").expect("parses"),
            GnbCliCommandType::UeSuspend {
                ue_id: 7,
                t380_minutes: None
            }
        ));
        assert!(matches!(
            parse_cli_command("ue-suspend 7 30").expect("parses"),
            GnbCliCommandType::UeSuspend {
                ue_id: 7,
                t380_minutes: Some(30)
            }
        ));
        assert!(
            parse_cli_command("ue-suspend").is_err(),
            "a UE ID is required: suspending 'the UE' is not a thing"
        );
        assert!(parse_cli_command("ue-suspend x").is_err());
        assert!(parse_cli_command("ue-suspend 7 forever").is_err());
    }

    /// A `t380` outside `PeriodicRNAU-TimerValue` is refused at the CLI.
    ///
    /// This matters more than it looks: `initiate_rrc_suspend` refuses an unencodable
    /// `t380` and the RRC task then falls back to a plain **release**, so without this
    /// check an operator would have released the UE by asking to suspend it. A revert
    /// round that disabled the validation matched no test at all.
    #[test]
    fn ue_suspend_refuses_an_unknown_ue_and_a_non_enumerated_t380() {
        let mut ue_contexts = HashMap::new();
        ue_contexts.insert(42, UeContext::new(42, 4200));
        let amf_contexts = HashMap::new();
        let task_base = create_task_base(GnbConfig::default());
        let status_info = GnbStatusInfo::new();
        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);

        assert!(
            handler
                .handle_command(
                    &GnbCliCommandType::UeSuspend {
                        ue_id: 99,
                        t380_minutes: Some(30)
                    },
                    None
                )
                .is_error,
            "an unknown UE ID must be refused"
        );
        assert!(
            handler
                .handle_command(
                    &GnbCliCommandType::UeSuspend {
                        ue_id: 42,
                        t380_minutes: Some(45)
                    },
                    None
                )
                .is_error,
            "45 minutes is not a PeriodicRNAU-TimerValue, and accepting it would make \
             the RRC task fall back to a RELEASE"
        );
        // The positive controls: every enumerated value is accepted, and so is none.
        for (minutes, _) in T380_MINUTES_TO_INDEX {
            assert!(
                !handler
                    .handle_command(
                        &GnbCliCommandType::UeSuspend {
                            ue_id: 42,
                            t380_minutes: Some(*minutes)
                        },
                        None
                    )
                    .is_error,
                "t380 of {minutes} min is enumerated and must be accepted"
            );
        }
        assert!(
            !handler
                .handle_command(
                    &GnbCliCommandType::UeSuspend {
                        ue_id: 42,
                        t380_minutes: None
                    },
                    None
                )
                .is_error,
            "no periodic RNAU is a legal configuration: the crossing trigger remains"
        );
    }

    /// #41, criterion 6: the operator-facing entry point for RAN CONFIGURATION
    /// UPDATE parses, with and without an AMF ID.
    #[test]
    fn ran_config_update_parses_with_and_without_an_amf_id() {
        assert!(matches!(
            parse_cli_command("ran-config-update").expect("parses"),
            GnbCliCommandType::RanConfigUpdate { amf_id: None }
        ));
        assert!(matches!(
            parse_cli_command("ran-config-update 3").expect("parses"),
            GnbCliCommandType::RanConfigUpdate { amf_id: Some(3) }
        ));
        // A non-numeric argument is an error rather than being read as "all AMFs",
        // which would silently do something broader than the operator asked.
        assert!(parse_cli_command("ran-config-update all").is_err());
    }

    #[test]
    fn ng_removal_needs_an_amf_that_is_connected_1042() {
        assert!(matches!(
            parse_cli_command("ng-removal 3").expect("parses"),
            GnbCliCommandType::NgRemoval { amf_id: 3 }
        ));
        assert!(parse_cli_command("ng-removal").is_err());
        assert!(parse_cli_command("ng-removal all").is_err());

        let amf = AmfContext {
            amf_id: 3,
            amf_name: None,
        };
        let (ue_contexts, amf_contexts) = (HashMap::new(), HashMap::from([(3, amf)]));
        let task_base = create_task_base(GnbConfig::default());
        let status_info = GnbStatusInfo::new();
        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);
        for (amf_id, is_error) in [(3, false), (0, true)] {
            let command = GnbCliCommandType::NgRemoval { amf_id };
            assert_eq!(handler.handle_command(&command, None).is_error, is_error);
        }
    }

    /// An unknown AMF ID is refused before anything is sent: answering "sent" for
    /// an AMF that does not exist would be a lie, and the App task only forwards
    /// to NGAP when the response is not an error.
    #[test]
    fn ran_config_update_refuses_an_unknown_amf_and_an_empty_pool() {
        let ue_contexts = HashMap::new();
        let amf_contexts = HashMap::new();
        let task_base = create_task_base(GnbConfig::default());
        let status_info = GnbStatusInfo::new();
        let handler = GnbCmdHandler::new(&task_base, &status_info, &ue_contexts, &amf_contexts);

        let response = handler.handle_command(
            &GnbCliCommandType::RanConfigUpdate { amf_id: Some(7) },
            None,
        );
        assert!(response.is_error, "an unknown AMF ID must be refused");

        let response =
            handler.handle_command(&GnbCliCommandType::RanConfigUpdate { amf_id: None }, None);
        assert!(
            response.is_error,
            "with no AMF connected there is nothing to update"
        );
    }
}
