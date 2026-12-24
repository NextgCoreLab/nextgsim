//! The `nr-she-eas` EAS sidecar: its config, and its EDGE-3 registration at
//! the EES (TS 29.558 `Eees_EASRegistration`).
//!
//! ```yaml
//! eas_id: eas-local
//! address: 10.60.0.11        # the dn (or pod) address; default 127.0.0.1; never published
//! bind_address: 127.0.0.1    # optional: bind here, advertise `address` (a relay in front)
//! max_resp_time_ms: 10       # svcKpi.maxRespTime
//! avl_comp: 50               # svcKpi.avlComp
//! ees:
//!   api_root: "http://172.23.0.31:7777"
//!   nf_instance_id: "..."    # the EES's; its tokens are requested for it (#596)
//!   oauth2: { nrf: "http://172.23.0.10:7777", nf_instance_id: "...",
//!             cca_key_file: /var/lib/eas/cca.pem, register: true }
//! demo:
//!   enabled: true
//!   d443a-edge-budget: { enabled: true, mode: measured-budget }
//! ```
//!
//! The registration is made once and then left alone: in Acts 2 and 3 the
//! EAS's advertisement stays byte-identical while the path changes under it.
//! It is checked every `check_interval_s`, and re-created if the EES lost it
//! (an eesd restart). Applied load lowers the local `avlComp` (the jobs slow
//! down) and, unless `--no-kpi-patch`, merge-patches `svcKpi.avlComp` at the
//! EES (`ModifyIndEASRegistration`). On shutdown the registration is deleted,
//! so a restarted sidecar does not leave a stale twin under its `easId`.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use nextgsim_common::config::NrfOAuth2Config;
use nextgsim_demo::demo_log;
use nextgsim_sbi_client::{SbiClient, SbiError, Scope};
use serde::Deserialize;
use serde_json::Value;

use super::eel::{self, EasAd};
use super::{ees_scope, EASREG_PATH, KEY, SCOPE_EASREGISTRATION};

/// The sidecar's config file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EasConfig {
    /// `easProf.easId`.
    pub eas_id: String,
    /// The EAS's `endPt`, and the address the reflector and the job listener
    /// bind unless `bind_address` is set. Default loopback: set it to the `dn`
    /// (or pod) address.
    #[serde(default = "default_address")]
    pub address: IpAddr,
    /// The address the reflector and the job listener bind when it is not
    /// `address`, which stays the `endPt`. A relay owns `address` and forwards
    /// here (e.g. `127.0.0.1`). Default: `address`.
    #[serde(default)]
    pub bind_address: Option<IpAddr>,
    /// The STAMP Session-Reflector port. Keep it outside the host's ephemeral
    /// range (`net.ipv4.ip_local_port_range`): upfd's Session-Sender uses an
    /// ephemeral port, and a reflector on one could be mistaken for a sender.
    #[serde(default = "default_stamp_port")]
    pub stamp_port: u16,
    /// The job listener port.
    #[serde(default = "default_job_port")]
    pub job_port: u16,
    /// The infer listener port, opened only with `--infer` (#474).
    #[serde(default = "default_infer_port")]
    pub infer_port: u16,
    /// `svcKpi.maxRespTime`, ms.
    pub max_resp_time_ms: u32,
    /// `svcKpi.avlComp`, unloaded.
    pub avl_comp: u32,
    /// `easProf.acIds`, if any.
    #[serde(default)]
    pub ac_ids: Vec<String>,
    /// The EES.
    pub ees: EesConfig,
    /// How often the registration is checked, s.
    #[serde(default = "default_check_interval")]
    pub check_interval_s: u64,
    /// The `demo:` block (read by `nextgsim-demo`, accepted here).
    #[serde(default)]
    pub demo: Option<serde_yaml::Value>,
}

/// `ees:`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EesConfig {
    /// `http://host:port` (h2c).
    pub api_root: String,
    /// NRF OAuth2. Absent: calls carry no token, which eesd refuses (401).
    #[serde(default)]
    pub oauth2: Option<NrfOAuth2Config>,
    /// The EES's nfInstanceId: the `eees-easregistration` token is requested
    /// for this instance (`targetNfInstanceId`, #596). Absent: for the type
    /// "EES", which nextgcore's NRF refuses since nextgcore#1753.
    #[serde(default)]
    pub nf_instance_id: Option<String>,
}

fn default_address() -> IpAddr {
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}
fn default_stamp_port() -> u16 {
    super::stamp::STAMP_PORT
}
fn default_job_port() -> u16 {
    super::job::DEFAULT_PORT
}
fn default_infer_port() -> u16 {
    super::infer::DEFAULT_PORT
}
fn default_check_interval() -> u64 {
    5
}

impl EasConfig {
    /// Refuse a config the sidecar cannot serve.
    pub fn validate(&self) -> Result<(), String> {
        if self.eas_id.trim().is_empty() {
            return Err("eas_id is empty".into());
        }
        if self.eas_id.len() > super::job::MAX_EAS_ID {
            return Err(format!(
                "eas_id is longer than {} octets",
                super::job::MAX_EAS_ID
            ));
        }
        if self.avl_comp == 0 {
            return Err("avl_comp must be positive".into());
        }
        if self.address.is_unspecified() {
            return Err(
                "address must be the EAS's own (dn or pod) address: it is also the endPt \
                 the EES hands out, so a wildcard cannot be it"
                    .into(),
            );
        }
        if self.bind_address.is_some_and(|a| a.is_unspecified()) {
            return Err(
                "bind_address must be one address the relay forwards to, not a wildcard".into(),
            );
        }
        if !self.ees.api_root.starts_with("http://") {
            return Err("ees.api_root must be http://host:port (h2c)".into());
        }
        Ok(())
    }

    /// The advertisement.
    pub fn ad(&self) -> EasAd {
        EasAd {
            eas_id: self.eas_id.clone(),
            ip: self.address,
            max_resp_time_ms: self.max_resp_time_ms,
            avl_comp: self.avl_comp,
            ac_ids: self.ac_ids.clone(),
        }
    }

    /// The address the listeners bind: `bind_address`, else `address`.
    pub fn listen_ip(&self) -> IpAddr {
        self.bind_address.unwrap_or(self.address)
    }

    pub fn stamp_addr(&self) -> SocketAddr {
        SocketAddr::new(self.listen_ip(), self.stamp_port)
    }

    pub fn job_addr(&self) -> SocketAddr {
        SocketAddr::new(self.listen_ip(), self.job_port)
    }

    pub fn infer_addr(&self) -> SocketAddr {
        SocketAddr::new(self.listen_ip(), self.infer_port)
    }
}

/// The EAS's registration at the EES.
///
/// The advertisement is the desired state: a load changes it at once
/// ([`Registrar::set_avl_comp`]) and marks the KPI pending. Every
/// [`Registrar::ensure`] then makes the EES hold it: a fresh registration
/// carries it, and an existing one is merge-patched until the patch lands.
#[derive(Debug)]
pub struct Registrar {
    client: SbiClient,
    api_root: String,
    /// The token every call carries ([`Registrar::with_ees_instance`]).
    scope: Scope,
    ad: EasAd,
    /// The Individual EAS Registration resource, absolute.
    location: Option<String>,
    /// `ad.avl_comp` has not reached the EES's registration yet.
    kpi_pending: bool,
}

/// What a check found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Check {
    /// Registered just now (a fresh POST, carrying the current KPI).
    Registered(String),
    /// The registration is there and holds the current KPI.
    Alive,
    /// The pending `avlComp` was merge-patched just now.
    Patched,
    /// The EES could not be reached or refused; retried next time (a pending
    /// KPI stays pending).
    Failed(String),
}

impl Registrar {
    pub fn new(client: SbiClient, api_root: &str, ad: EasAd) -> Self {
        Self {
            client,
            api_root: api_root.trim_end_matches('/').to_string(),
            scope: ees_scope(SCOPE_EASREGISTRATION, None),
            ad,
            location: None,
            kpi_pending: false,
        }
    }

    /// Request the calls' tokens for the EES instance `ees_nf_instance_id`
    /// (`ees.nf_instance_id`, #596); `None` leaves them for the type "EES".
    pub fn with_ees_instance(mut self, ees_nf_instance_id: Option<&str>) -> Self {
        self.scope = ees_scope(SCOPE_EASREGISTRATION, ees_nf_instance_id);
        self
    }

    /// The token scope the calls carry.
    pub fn scope(&self) -> &Scope {
        &self.scope
    }

    /// The registration resource, if any.
    pub fn location(&self) -> Option<&str> {
        self.location.as_deref()
    }

    /// What is advertised now (the desired state).
    pub fn ad(&self) -> &EasAd {
        &self.ad
    }

    /// Whether an `avlComp` change has not reached the EES yet.
    pub fn kpi_pending(&self) -> bool {
        self.kpi_pending
    }

    /// Advertise `avl_comp` from now on. The EES is told at the next
    /// [`Self::ensure`], and at every one after until it holds it.
    pub fn set_avl_comp(&mut self, avl_comp: u32) {
        if avl_comp != self.ad.avl_comp {
            demo_log!(
                info,
                KEY,
                "EAS-KPI eas={} svcKpi.avlComp {} -> {avl_comp} (pending at the EES)",
                self.ad.eas_id,
                self.ad.avl_comp
            );
            self.ad.avl_comp = avl_comp;
            self.kpi_pending = true;
        }
    }

    /// Register if not registered; otherwise check the registration,
    /// re-register if the EES no longer has it (404), and merge-patch a
    /// pending KPI.
    pub async fn ensure(&mut self) -> Check {
        if let Some(loc) = self.location.clone() {
            match self.client.get_json::<Value>(&loc, Some(&self.scope)).await {
                Ok(_) if !self.kpi_pending => return Check::Alive,
                Ok(_) => match self.patch(&loc).await {
                    Ok(status) => {
                        demo_log!(
                            info,
                            KEY,
                            "EAS-KPI-PATCH eas={} svcKpi.avlComp={} ({status})",
                            self.ad.eas_id,
                            self.ad.avl_comp
                        );
                        self.kpi_pending = false;
                        return Check::Patched;
                    }
                    Err(Some(404)) => self.gone(&loc),
                    Err(Some(status)) => {
                        return Check::Failed(format!("patch: status {status}; still pending"))
                    }
                    Err(None) => return Check::Failed("patch: no answer; still pending".into()),
                },
                Err(SbiError::Status { status: 404 }) => self.gone(&loc),
                Err(e) => return Check::Failed(format!("check: {e}")),
            }
        }
        let body = eel::eas_registration(&self.ad);
        let url = format!("{}{EASREG_PATH}", self.api_root);
        match self.client.post_json(&url, &body, Some(&self.scope)).await {
            Ok(r) if r.status.as_u16() == 201 => {
                let Some(raw) = r.headers.get("location").and_then(|v| v.to_str().ok()) else {
                    return Check::Failed("201 without a Location".into());
                };
                let Some(loc) = super::resolve_location(&self.api_root, raw) else {
                    return Check::Failed(format!(
                        "201 with a Location on another origin ({raw}): not followed"
                    ));
                };
                let id = serde_json::from_slice::<Value>(&r.body)
                    .ok()
                    .and_then(|v| v["registrationId"].as_str().map(str::to_string))
                    .unwrap_or_else(|| loc.rsplit('/').next().unwrap_or("").to_string());
                demo_log!(
                    info,
                    KEY,
                    "EAS-REG eas={} registrationId={id} endPt={} maxRespTime={} ms avlComp={}",
                    self.ad.eas_id,
                    self.ad.ip,
                    self.ad.max_resp_time_ms,
                    self.ad.avl_comp
                );
                self.location = Some(loc.clone());
                self.kpi_pending = false;
                Check::Registered(loc)
            }
            Ok(r) => Check::Failed(format!("register: status {}", r.status.as_u16())),
            Err(e) => Check::Failed(format!("register: {e}")),
        }
    }

    fn gone(&mut self, loc: &str) {
        demo_log!(
            warn,
            KEY,
            "EAS-REG eas={} registration {loc} is gone at the EES (restarted?): \
             registering again",
            self.ad.eas_id
        );
        self.location = None;
    }

    /// Merge-patch the current `svcKpi.avlComp`: the 2xx status, or the
    /// failing status (`None`: no answer).
    async fn patch(&self, loc: &str) -> Result<u16, Option<u16>> {
        let body = eel::avl_comp_patch(&self.ad, self.ad.avl_comp);
        match self
            .client
            .patch_merge_json(loc, &body, Some(&self.scope))
            .await
        {
            Ok(r) if matches!(r.status.as_u16(), 200 | 204) => Ok(r.status.as_u16()),
            Ok(r) => Err(Some(r.status.as_u16())),
            Err(SbiError::Unauthorized { .. }) => Err(Some(401)),
            Err(SbiError::Forbidden) => Err(Some(403)),
            Err(_) => Err(None),
        }
    }

    /// Delete the registration.
    pub async fn deregister(&mut self) -> Result<(), String> {
        let Some(loc) = self.location.take() else {
            return Ok(());
        };
        let r = self
            .client
            .delete(&loc, Some(&self.scope))
            .await
            .map_err(|e| e.to_string())?;
        demo_log!(
            info,
            KEY,
            "EAS-DEREG eas={} {loc}: {}",
            self.ad.eas_id,
            r.status.as_u16()
        );
        Ok(())
    }
}
