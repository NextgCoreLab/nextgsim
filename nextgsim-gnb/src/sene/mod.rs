//! The gNB as a Sensing Entity (SenE) reporting to a SenF over SEN2
//! (nextgsim#713, TS 23.137 §4.3.2).
//!
//! Each report period the client asks its scene source where the targets are,
//! runs the ISAC engine's seeded detection stage
//! ([`nextgsim_isac::detection`]) over them, applies the sensing consent gate,
//! and POSTs the detections to the SenF's `/sen2/v0/reports`. Every success
//! answer is a directive whose `state` (ACTIVE or IDLE) and `reportPeriodMs`
//! rule; its commands (ACTIVATE, DEACTIVATE, PARAMS, and #451's HINT) ride
//! along, so the gNB opens no listener. A HINT is acted on only by demo D442S
//! (the `hint` module, in its builds alone); otherwise it is counted and
//! ignored. In IDLE the client senses nothing and polls with `detections: []`
//! each period.
//!
//! **Failures.** A 409 `SETUP_REQUIRED` starts a new setup (seq back to 0).
//! Any other refused or failed report (400, 413, 429, 5xx, a timeout) is
//! dropped, never retried or queued; the session stands, and `seq` moves on
//! for every report posted, so a report senfd accepted but whose answer was
//! lost is never repeated.
//!
//! **Off by default.** With no `sen2` block in the gNB config nothing here
//! runs, and the gNB's behaviour and logs are unchanged. Like nextgcore's
//! senfd (#2478), SEN2 is base code, not demo-gated; a demo (#469, S2b) only
//! feeds the scene source.
//!
//! **Non-normative.** SEN2's routes and JSON are nextgcore's stand-in
//! ([`wire`]), and the gNB registers at the NRF as an AF so the SenF can check
//! an NRF-issued token (scope `sen2`, audience `SENF`), as the D441A exporter
//! (`crate::congestion::exporter`) does for its NWDAF token. A gNB with no
//! `sen2` block never contacts the NRF, and the profile is deregistered at
//! shutdown ([`shutdown`]). It fails closed: a report either carries a token
//! or is not sent.
//!
//! **Bounded.** One report is in flight at a time. A period that comes due
//! while the previous report is still out is skipped and counted, so nothing
//! queues while the SenF is slow or unreachable. A failed setup is retried
//! with an exponential backoff (1 s doubling to 30 s, plus up to a quarter of
//! jitter).
//!
//! **Logs (#602).** INFO only when the state changes: `SEN2 setup sene=<x>
//! state=<s>`, `SEN2 ACTIVATE received`, `SEN2 DEACTIVATE received`, `SEN2
//! report sent (first) sene=<x>`, and withdraw/enable. One WARN when the
//! client starts failing; everything else at DEBUG.

pub mod wire;

#[cfg(feature = "demo-d442a-senf-tracking")]
pub mod scene;

#[cfg(feature = "demo-d442s-sense-to-connect")]
pub mod hint;

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nextgsim_common::config::{GnbConfig, Sen2Config};
use nextgsim_isac::detection::{DetectionModel, DetectionStage, ScenePoint};
use nextgsim_isac::saas::{
    DefaultAllowPolicy, PolicyDecision, SensingApiRequest, SensingConsumer, SensingPolicy,
    SensingServiceType,
};
use nextgsim_isac::Vector3;
use nextgsim_sbi_client::{CcaKey, OAuth2Config, SbiClient, SbiClientConfig, SbiError, Scope};
use serde::Serialize;
use serde_json::Value;
use tokio::sync::{mpsc, watch};
use tracing::{debug, info, warn};

use wire::{Command, Directive, EnuM, Report, SeneState, SetupRequest, Sigma};

/// The token audience: the SenF.
pub const TARGET_NF_TYPE: &str = "SENF";
/// The token scope SEN2 routes check (a non-normative scope holder in the
/// SenF's profile, #469 plan §4).
pub const SERVICE: &str = "sen2";
/// The nfType the gNB registers as.
pub const NF_TYPE: &str = "AF";
/// The shortest report period honoured, ms: the SenF takes at most 20 reports
/// a second from one SenE.
pub const MIN_REPORT_PERIOD_MS: u64 = 50;
/// The longest report period honoured, ms.
pub const MAX_REPORT_PERIOD_MS: u64 = 60_000;
/// The period used until the SenF names one, ms.
pub const DEFAULT_REPORT_PERIOD_MS: u64 = 1000;
/// The first setup retry, and the cap the backoff doubles to.
pub const SETUP_BACKOFF_MIN: Duration = Duration::from_secs(1);
/// See [`SETUP_BACKOFF_MIN`].
pub const SETUP_BACKOFF_MAX: Duration = Duration::from_secs(30);

/// Checks a `sen2` block against the engine and against what senfd accepts
/// (`sen2/v0` §3.1, §4.2): ids and URIs set, a `sene_id` of 1-64
/// `[A-Za-z0-9._-]`, each position coordinate within ±100 km, a range in
/// (0, 10 km], and every sigma above 0 and within its cap (range 1 km,
/// angles 90°, Doppler 100 m/s).
///
/// # Errors
///
/// The first problem, naming the field.
pub fn validate_config(c: &Sen2Config) -> Result<(), String> {
    if c.nrf_uri.trim().is_empty() {
        return Err("sen2.nrf_uri is empty".into());
    }
    if c.senf_uri.as_deref().is_some_and(|u| u.trim().is_empty()) {
        return Err("sen2.senf_uri is empty (leave it out to discover the SenF)".into());
    }
    if c.sene_id.is_empty()
        || c.sene_id.len() > 64
        || !c
            .sene_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err(format!(
            "sen2.sene_id {:?} must be 1-64 characters of [A-Za-z0-9._-]",
            c.sene_id
        ));
    }
    if c.nf_instance_id.trim().is_empty() {
        return Err("sen2.nf_instance_id is empty".into());
    }
    if c.position_enu_m
        .iter()
        .any(|v| !v.is_finite() || v.abs() > 100_000.0)
    {
        return Err("sen2.position_enu_m must be three finite numbers within ±100000 m".into());
    }
    if !(c.sensing_range_m > 0.0 && c.sensing_range_m <= 10_000.0) {
        return Err(format!(
            "sen2.sensing_range_m must be in (0, 10000], not {}",
            c.sensing_range_m
        ));
    }
    let m = &c.model;
    for (name, v, cap) in [
        ("sigma_range_m", m.sigma_range_m, 1000.0),
        ("sigma_az_deg", m.sigma_az_deg, 90.0),
        ("sigma_el_deg", m.sigma_el_deg, 90.0),
        (
            "sigma_doppler_mps",
            m.sigma_doppler_mps,
            wire::MAX_SIGMA_DOPPLER_MPS,
        ),
    ] {
        if !(v > 0.0 && v <= cap) {
            return Err(format!("sen2.model.{name} must be in (0, {cap}], not {v}"));
        }
    }
    detection_model(c)
        .validate()
        .map_err(|e| format!("sen2: {e}"))
}

/// The engine's detection model for a `sen2` block: its noise model, out to
/// `sensing_range_m`.
pub fn detection_model(c: &Sen2Config) -> DetectionModel {
    let m = &c.model;
    DetectionModel {
        sigma_range_m: m.sigma_range_m,
        sigma_az_deg: m.sigma_az_deg,
        sigma_el_deg: m.sigma_el_deg,
        sigma_doppler_hz: wire::sigma_mps_to_hz(m.sigma_doppler_mps, m.carrier_hz),
        carrier_hz: m.carrier_hz,
        pd: m.pd,
        fa_rate: m.fa_rate,
        ghost_rate: m.ghost_rate,
        ghost_extra_range_m: m.ghost_extra_range_m,
        max_range_m: c.sensing_range_m,
    }
}

/// `nrCellId`: the 36-bit NCI as 9 hex digits (TS 29.571 `NrCellId`).
pub fn nr_cell_id(nci: u64) -> String {
    format!("{:09X}", nci & 0xF_FFFF_FFFF)
}

/// Unix-epoch milliseconds now.
pub fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The SenF's SEN2 root in a TS 29.510 `SearchResult`: the first instance
/// offering [`SERVICE`], at its first `ipEndPoints` entry with the service's
/// `scheme` (http when it names none; port 7777, nextgcore's SBI port, when
/// the entry names none), else the instance's first IPv4 address on 7777.
pub fn senf_from_search_result(result: &Value) -> Option<String> {
    for inst in result.get("nfInstances")?.as_array()? {
        let services = inst
            .get("nfServices")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let svc = services
            .iter()
            .find(|s| s.get("serviceName").and_then(Value::as_str) == Some(SERVICE));
        let Some(svc) = svc else { continue };
        let scheme = match svc.get("scheme").and_then(Value::as_str) {
            Some("https") => "https",
            _ => "http",
        };
        if let Some(ep) = svc
            .get("ipEndPoints")
            .and_then(Value::as_array)
            .and_then(|e| e.first())
        {
            if let Some(ip) = ep.get("ipv4Address").and_then(Value::as_str) {
                let port = ep.get("port").and_then(Value::as_u64).unwrap_or(7777);
                return Some(format!("{scheme}://{ip}:{port}"));
            }
        }
        if let Some(ip) = inst
            .get("ipv4Addresses")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
        {
            return Some(format!("{scheme}://{ip}:7777"));
        }
    }
    None
}

/// What `nr-cli <gnb> sen2-status` reports.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Status {
    /// This SenE.
    pub sene_id: String,
    /// `NOT_SET_UP`, `IDLE`, `ACTIVE` or `WITHDRAWN`.
    pub state: String,
    /// The SenF in use, once known.
    pub senf: Option<String>,
    /// Successful setups.
    pub setups: u64,
    /// When the last setup succeeded, Unix ms.
    pub last_setup_ms: Option<u64>,
    /// The report period in force, ms.
    pub report_period_ms: u64,
    /// Reports the SenF accepted.
    pub reports_sent: u64,
    /// Reports refused or not sent (no token, transport, a non-2xx answer).
    pub reports_failed: u64,
    /// Periods skipped because the previous report was still out.
    pub periods_skipped: u64,
    /// Periods whose detections the consent gate withheld.
    pub consent_denied: u64,
    /// Detections dropped by the per-report cut (64, or the SenF's
    /// `maxDetections`). The cut follows the shuffle, so it drops at random.
    pub detections_cut: u64,
    /// Detections dropped for a range beyond `sensingRangeM` (a noisy range
    /// past the edge, or a ghost), sen2/v0 §4.2.
    pub dropped_beyond_range: u64,
    /// Detections sent without their Doppler, which was beyond ±300 m/s or
    /// had a sigma outside (0, 100] m/s, sen2/v0 §4.2.
    pub doppler_omitted: u64,
    /// The most detections per report in force.
    pub max_detections: usize,
    /// The last failure, if any. Recovery leaves it set.
    pub last_error: Option<String>,
    /// When `last_error` was set, Unix ms (nextgsim#773); `None` until the first
    /// failure. A setup failure the client has since recovered from is older
    /// than `last_setup_ms`.
    pub last_error_ms: Option<u64>,
    /// Demo D442A `biased`: detections whose biased range fell beyond
    /// `sensingRangeM` and were dropped.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    pub d442a_bias_dropped: u64,
    /// HINTs ignored because demo D442S is not active (nextgsim#451).
    pub hints_ignored: u64,
}

/// What one report period came to.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Withdrawn locally (`isac-config disable`): nothing done.
    Withdrawn,
    /// Not set up, and the setup backoff has not run out.
    Backoff,
    /// A setup was tried and failed, for this reason.
    SetupFailed(String),
    /// A setup succeeded; reporting starts next period.
    SetUp,
    /// The consent gate withheld this period's detections: nothing sensed or
    /// sent.
    ConsentDenied(String),
    /// A report of this many detections went out (none when IDLE) and the
    /// SenF answered this.
    Sent {
        /// The answer's status.
        status: u16,
        /// Detections in the report.
        detections: usize,
    },
    /// The SenF answered 409 `SETUP_REQUIRED`: set up again next period.
    SetupRequired,
    /// The report was not sent, and why.
    NotSent(String),
}

/// A local control, from the CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Stop reporting (`isac-config disable`).
    Withdraw,
    /// Set up again and report (`isac-config enable`).
    Enable,
}

/// Demo D442S's part of the client (nextgsim#451 S2).
#[cfg(feature = "demo-d442s-sense-to-connect")]
#[derive(Default)]
struct D442s {
    /// The shared consent, hold-off and ledger state; `None` until
    /// [`Sen2Client::set_d442s`] (no HINT is acted on before).
    hints: Option<crate::sensing_hints::SensingHints>,
    /// Where an acted-on HINT goes.
    rrc: Option<crate::tasks::TaskHandle<crate::tasks::RrcMessage>>,
    /// The gNB's handover neighbours, which a HINT's `nextSenE.nci` must name.
    neighbours: Vec<nextgsim_common::config::HandoverNeighbourConfig>,
    /// Each report's detection links.
    links: hint::LinkMap,
    /// For the scene the next report senses, each point's UE link.
    scene_links: Vec<Option<i32>>,
    /// The first report that sensed, for the "no HINT yet" line.
    first_report_at: Option<tokio::time::Instant>,
    hint_seen: bool,
    no_hint_logged: bool,
}

/// The SEN2 client: one per gNB.
pub struct Sen2Client {
    cfg: Sen2Config,
    nci: u64,
    stage: DetectionStage,
    sensor: Vector3,
    policy: Arc<dyn SensingPolicy>,
    nrf: String,
    base: SbiClientConfig,
    plain: SbiClient,
    client: SbiClient,
    senf: Option<String>,
    registration: Arc<Mutex<Option<Registration>>>,
    /// Demo D442A's state, read at each report so a mode switch applies to
    /// the next one.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    d442a_demo: Option<&'static nextgsim_demo::DemoRuntime>,
    /// Demo D442A's Echo scene this client senses: its own, empty, until
    /// [`spawn`] gives it the process's ([`scene::shared`]).
    #[cfg(feature = "demo-d442a-senf-tracking")]
    echo_scene: Arc<Mutex<scene::EchoScene>>,
    /// Whether D442A's one "HINT ignored" line has been logged.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    hint_ignored_logged: bool,
    /// Demo D442S's links and handles.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    d442s: D442s,
    state: Option<SeneState>,
    period_ms: u64,
    seq: u64,
    backoff: Duration,
    next_setup_at: Option<Instant>,
    withdrawn: bool,
    reported_once: bool,
    failing: bool,
    status: Arc<Mutex<Status>>,
}

impl Sen2Client {
    /// The client for `config`'s `sen2` block, with the default (allow-all)
    /// consent policy.
    ///
    /// # Errors
    ///
    /// No `sen2` block, an invalid one, or an unusable CCA key file.
    pub fn new(config: &GnbConfig) -> Result<Self, String> {
        Self::with_policy(config, Arc::new(DefaultAllowPolicy))
    }

    /// [`Self::new`] with the consent gate `policy`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_policy(config: &GnbConfig, policy: Arc<dyn SensingPolicy>) -> Result<Self, String> {
        let cfg = config.sen2.clone().ok_or("no sen2 block")?;
        validate_config(&cfg)?;
        let stage = DetectionStage::new(detection_model(&cfg), cfg.seed ^ config.nci)?;
        let nrf = cfg.nrf_uri.trim_end_matches('/').to_string();
        crate_key_file_check(&cfg.cca_key_file)?;
        let key = CcaKey::load_or_create(&cfg.cca_key_file)
            .map_err(|e| format!("sen2 CCA key {}: {e}", cfg.cca_key_file.display()))?;
        if let Some(dir) = &cfg.cca_public_jwk_dir {
            key.publish_jwk(dir, &cfg.nf_instance_id).map_err(|e| {
                format!("sen2: publish the CCA public JWK to {}: {e}", dir.display())
            })?;
        }
        let base = SbiClientConfig {
            timeout: Duration::from_secs(2),
            retries: 0,
            ..SbiClientConfig::default()
        }
        .with_nrf_tls_from_env(&nrf);
        let client = SbiClient::new(SbiClientConfig {
            oauth2: Some(OAuth2Config::new(
                nrf.clone(),
                cfg.nf_instance_id.clone(),
                NF_TYPE,
                key,
            )),
            ..base.clone()
        });
        let [x, y, z] = cfg.position_enu_m;
        let status = Arc::new(Mutex::new(Status {
            sene_id: cfg.sene_id.clone(),
            state: "NOT_SET_UP".into(),
            report_period_ms: DEFAULT_REPORT_PERIOD_MS,
            max_detections: nextgsim_isac::detection::MAX_DETECTIONS_PER_REPORT,
            ..Status::default()
        }));
        Ok(Self {
            senf: cfg
                .senf_uri
                .as_deref()
                .map(|u| u.trim_end_matches('/').to_string()),
            nci: config.nci,
            stage,
            sensor: Vector3::new(x, y, z),
            policy,
            nrf,
            plain: SbiClient::new(base.clone()),
            base,
            client,
            registration: Arc::new(Mutex::new(None)),
            #[cfg(feature = "demo-d442a-senf-tracking")]
            d442a_demo: nextgsim_demo::installed(),
            #[cfg(feature = "demo-d442a-senf-tracking")]
            echo_scene: Arc::new(Mutex::new(scene::EchoScene::new())),
            #[cfg(feature = "demo-d442a-senf-tracking")]
            hint_ignored_logged: false,
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            d442s: D442s {
                neighbours: config.handover_neighbours.clone(),
                ..D442s::default()
            },
            state: None,
            period_ms: DEFAULT_REPORT_PERIOD_MS,
            seq: 0,
            backoff: SETUP_BACKOFF_MIN,
            next_setup_at: None,
            withdrawn: false,
            reported_once: false,
            failing: false,
            status,
            cfg,
        })
    }

    /// The status cell the client writes.
    pub fn status(&self) -> Arc<Mutex<Status>> {
        self.status.clone()
    }

    /// The report period in force, ms.
    pub fn period_ms(&self) -> u64 {
        self.period_ms
    }

    /// The state, `None` before setup.
    pub fn state(&self) -> Option<SeneState> {
        self.state
    }

    fn set_status(&self, f: impl FnOnce(&mut Status)) {
        if let Ok(mut s) = self.status.lock() {
            f(&mut s);
        }
    }

    fn state_label(&self) -> &'static str {
        if self.withdrawn {
            "WITHDRAWN"
        } else {
            self.state.map_or("NOT_SET_UP", SeneState::as_str)
        }
    }

    fn publish_state(&self) {
        let label = self.state_label();
        let period = self.period_ms;
        let max = self.stage.max_detections();
        self.set_status(|s| {
            s.state = label.into();
            s.report_period_ms = period;
            s.max_detections = max;
        });
    }

    /// One WARN when the client starts failing, then DEBUG until it recovers.
    fn failed(&mut self, what: &str, why: &str) {
        if self.failing {
            debug!("SEN2 {what} failed sene={}: {why}", self.cfg.sene_id);
        } else {
            warn!("SEN2 {what} failed sene={}: {why}", self.cfg.sene_id);
            self.failing = true;
        }
        let why = format!("{what}: {why}");
        let now = unix_ms();
        self.set_status(|s| {
            s.last_error = Some(why);
            s.last_error_ms = Some(now);
        });
    }

    fn recovered(&mut self) {
        if self.failing {
            info!("SEN2 recovered sene={}", self.cfg.sene_id);
            self.failing = false;
        }
    }

    /// Apply a local control.
    pub fn control(&mut self, c: Control) {
        match c {
            Control::Withdraw if !self.withdrawn => {
                self.withdrawn = true;
                self.state = None;
                info!("{}", withdrawn_line(&self.cfg.sene_id));
            }
            Control::Enable if self.withdrawn => {
                self.withdrawn = false;
                self.next_setup_at = None;
                self.backoff = SETUP_BACKOFF_MIN;
                info!(
                    "SEN2 enabled sene={} (isac-config enable)",
                    self.cfg.sene_id
                );
            }
            _ => {}
        }
        self.publish_state();
    }

    /// Read demo D442A's mode from `demo` instead of the installed state (a
    /// test's own runtime).
    /// The Echo scene this client senses.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    pub fn echo_scene(&self) -> Arc<Mutex<scene::EchoScene>> {
        self.echo_scene.clone()
    }

    /// Sense `scene` as demo D442A's Echo scene.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    pub fn set_echo_scene(&mut self, scene: Arc<Mutex<scene::EchoScene>>) {
        self.echo_scene = scene;
    }

    /// Demo D442S: the shared state its HINTs read and write, and RRC, which
    /// hands a UE over. Until this is called no HINT is acted on.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    pub fn set_d442s(
        &mut self,
        hints: crate::sensing_hints::SensingHints,
        rrc: crate::tasks::TaskHandle<crate::tasks::RrcMessage>,
    ) {
        self.d442s.hints = Some(hints);
        self.d442s.rrc = Some(rrc);
    }

    /// Demo D442S: for the scene the next report senses, each point's UE
    /// link (`None` for a point not linked).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    pub fn set_scene_links(&mut self, links: Vec<Option<i32>>) {
        self.d442s.scene_links = links;
    }

    /// Demo D442S: how many reports' links are kept.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    pub fn linked_reports(&self) -> usize {
        self.d442s.links.len()
    }

    #[cfg(all(test, feature = "demo-d442a-senf-tracking"))]
    pub(crate) fn set_d442a_demo(&mut self, demo: Option<&'static nextgsim_demo::DemoRuntime>) {
        self.d442a_demo = demo;
    }

    /// The NRF registration, once made: [`deregister`] takes it.
    pub fn registration(&self) -> Arc<Mutex<Option<Registration>>> {
        self.registration.clone()
    }

    async fn register(&mut self) -> Result<(), String> {
        if self.registration.lock().is_ok_and(|r| r.is_some()) {
            return Ok(());
        }
        let id = self.cfg.nf_instance_id.clone();
        let hb = nextgsim_sbi_client::nrf::register_af(&self.nrf, &id, self.base.clone()).await?;
        info!("SEN2 registered at the NRF as {NF_TYPE} {id}");
        let beat = tokio::spawn(nextgsim_sbi_client::nrf::keep_registered(
            self.nrf.clone(),
            id.clone(),
            self.base.clone(),
            nextgsim_sbi_client::nrf::beat_every(hb),
        ));
        if let Ok(mut r) = self.registration.lock() {
            *r = Some(Registration {
                nrf: self.nrf.clone(),
                id,
                base: self.base.clone(),
                beat,
            });
        }
        Ok(())
    }

    async fn senf(&mut self) -> Result<String, String> {
        if let Some(s) = &self.senf {
            return Ok(s.clone());
        }
        let uri = format!(
            "{}/nnrf-disc/v1/nf-instances?target-nf-type={TARGET_NF_TYPE}&requester-nf-type={NF_TYPE}&service-names={SERVICE}",
            self.nrf
        );
        let v: Value = self
            .plain
            .get_json(&uri, None)
            .await
            .map_err(|e| format!("SenF discovery: {e}"))?;
        let s = senf_from_search_result(&v).ok_or("no SenF offering sen2 at the NRF")?;
        debug!("SEN2 discovered SenF {s}");
        let found = s.clone();
        self.set_status(|st| st.senf = Some(found));
        self.senf = Some(s.clone());
        Ok(s)
    }

    /// Forget a discovered SenF after a transport error, so the next attempt
    /// discovers again; a configured one is kept.
    fn forget_senf(&mut self) {
        if self.cfg.senf_uri.is_none() {
            self.senf = None;
        }
    }

    fn setup_request(&self) -> SetupRequest {
        let m = &self.cfg.model;
        SetupRequest {
            sene_id: self.cfg.sene_id.clone(),
            nci: nr_cell_id(self.nci),
            position_enu_m: EnuM {
                e: self.cfg.position_enu_m[0],
                n: self.cfg.position_enu_m[1],
                u: self.cfg.position_enu_m[2],
            },
            sensing_range_m: self.cfg.sensing_range_m,
            sigma: Sigma {
                range_m: m.sigma_range_m,
                az_deg: m.sigma_az_deg,
                el_deg: m.sigma_el_deg,
                doppler_mps: Some(m.sigma_doppler_mps),
            },
        }
    }

    async fn try_setup(&mut self) -> Result<Directive, String> {
        self.register().await?;
        let senf = self.senf().await?;
        let uri = format!("{senf}{}", wire::SETUP_PATH);
        let scope = Scope::new(TARGET_NF_TYPE, SERVICE);
        let r = match self
            .client
            .post_json(&uri, &self.setup_request(), Some(&scope))
            .await
        {
            Ok(r) => r,
            Err(e) => {
                if is_transport(&e) {
                    self.forget_senf();
                }
                return Err(e.to_string());
            }
        };
        if !r.status.is_success() {
            return Err(status_text(r.status.as_u16(), &r.body));
        }
        wire::directive_of(&r.body)
    }

    async fn setup(&mut self) -> Outcome {
        if self.next_setup_at.is_some_and(|t| Instant::now() < t) {
            return Outcome::Backoff;
        }
        match self.try_setup().await {
            Ok(directive) => {
                self.seq = 0;
                // A HINT's reportSeq names a report of this session only.
                #[cfg(feature = "demo-d442s-sense-to-connect")]
                self.d442s.links.clear();
                self.backoff = SETUP_BACKOFF_MIN;
                self.next_setup_at = None;
                self.recovered();
                info!(
                    "SEN2 setup sene={} state={} period_ms={}",
                    self.cfg.sene_id,
                    directive.state.as_str(),
                    clamp_period(directive.report_period_ms)
                );
                // The setup's own directive: the session starts in its state.
                self.state = None;
                self.apply_directive(directive);
                let now = unix_ms();
                self.set_status(|s| {
                    s.setups += 1;
                    s.last_setup_ms = Some(now);
                });
                Outcome::SetUp
            }
            Err(why) => {
                self.next_setup_at = Some(Instant::now() + jittered(self.backoff));
                self.backoff = (self.backoff * 2).min(SETUP_BACKOFF_MAX);
                self.failed("setup", &why);
                Outcome::SetupFailed(why)
            }
        }
    }

    /// Apply a directive: log and apply its commands (`maxDetections`),
    /// then take its `state` and `reportPeriodMs`, which are authoritative.
    fn apply_directive(&mut self, d: Directive) {
        let id = self.cfg.sene_id.clone();
        let mut announced = false;
        for c in &d.commands {
            match c {
                Command::Activate { .. } => {
                    info!("SEN2 ACTIVATE received sene={id}");
                    announced = true;
                }
                Command::Deactivate {} => {
                    info!("SEN2 DEACTIVATE received sene={id}");
                    announced = true;
                }
                Command::Params {
                    report_period_ms,
                    max_detections,
                } => {
                    if let Some(n) = max_detections {
                        self.stage
                            .set_max_detections(usize::try_from(*n).unwrap_or(usize::MAX));
                    }
                    info!(
                        "SEN2 PARAMS received sene={id} report_period_ms={} max_detections={}",
                        report_period_ms.map_or_else(|| "-".to_string(), |p| p.to_string()),
                        self.stage.max_detections()
                    );
                }
                Command::Hint { body } => self.on_hint(body),
                Command::Unknown => debug!("SEN2 unknown command ignored"),
            }
        }
        // A lost answer can carry the command that led here; the state still
        // changes, so say so once.
        if !announced && self.state.is_some() && self.state != Some(d.state) {
            info!(
                "SEN2 state {} sene={id} (from the directive)",
                d.state.as_str()
            );
        }
        self.state = Some(d.state);
        self.period_ms = clamp_period(d.report_period_ms);
        self.publish_state();
    }

    /// A HINT: demo D442S's to act on; otherwise counted and ignored, once at
    /// INFO when D442A is on (so mixed enablement is never silent), else at
    /// DEBUG.
    fn on_hint(&mut self, body: &serde_json::Map<String, Value>) {
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        if crate::demo::d442s_active_in(self.d442a_demo) {
            self.d442s_hint(body);
            return;
        }
        let _ = body;
        self.set_status(|s| s.hints_ignored += 1);
        #[cfg(feature = "demo-d442a-senf-tracking")]
        if crate::demo::d442a_active_in(self.d442a_demo) {
            if !self.hint_ignored_logged {
                self.hint_ignored_logged = true;
                nextgsim_demo::demo_log!(
                    info,
                    crate::demo::D442A_KEY,
                    "SEN2 HINT ignored: {} not enabled",
                    crate::demo::D442S_KEY
                );
            }
            return;
        }
        debug!("SEN2 HINT ignored (demo d442s-sense-to-connect not active)");
    }

    /// Demo D442S: link, check and act on one HINT ([`hint::decide`]).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_hint(&mut self, body: &serde_json::Map<String, Value>) {
        use crate::demo::D442S_KEY as KEY;
        use crate::sensing_hints::{Decision, Refusal};
        use hint::Verdict;
        self.d442s.hint_seen = true;
        let Some(hints) = self.d442s.hints.clone() else {
            debug!("SEN2 HINT: no sense-to-connect state yet; ignored");
            return;
        };
        let h = match hint::parse(body) {
            Ok(h) => h,
            Err((why, detail)) => {
                let obj = hint::object_id_of(body);
                nextgsim_demo::demo_log!(
                    info,
                    KEY,
                    "ISAC: SEN2 hint obj={obj} refused reason={} ({detail})",
                    why.as_str()
                );
                hints.note(&obj, None, None, None, Decision::Refused(why));
                return;
            }
        };
        let (obj, in_ms) = (h.object_id.clone(), h.crossing_in_ms);
        let now = tokio::time::Instant::now();
        match hint::decide(&h, &self.d442s.links, &hints, &self.d442s.neighbours, now) {
            Verdict::Refused { ue, cell, why } => {
                match why {
                    Refusal::Unlinked => {
                        nextgsim_demo::demo_log!(info, KEY, "ISAC: SEN2 hint obj={obj} unlinked");
                    }
                    Refusal::ValidationNotPass => nextgsim_demo::demo_log!(
                        info,
                        KEY,
                        "ISAC: SEN2 hint obj={obj} refused validation={} n={}",
                        h.validation.as_str(),
                        h.validation_n
                    ),
                    _ => nextgsim_demo::demo_log!(
                        info,
                        KEY,
                        "ISAC: SEN2 hint obj={obj} refused reason={} (in_ms={in_ms})",
                        why.as_str()
                    ),
                }
                hints.note(&obj, ue, cell, Some(in_ms), Decision::Refused(why));
            }
            Verdict::Waiting { ue, cell } => {
                nextgsim_demo::demo_log!(
                    info,
                    KEY,
                    "ISAC: SEN2 hint obj={obj} waiting (in_ms={in_ms})"
                );
                hints.note(&obj, Some(ue), Some(cell), Some(in_ms), Decision::Waiting);
            }
            Verdict::Go { ue, cell } => {
                let mode = self.d442a_demo.and_then(|d| d.mode(KEY));
                if mode.as_deref() == Some("observe") {
                    nextgsim_demo::demo_log!(
                        info,
                        KEY,
                        "ISAC: SEN2 hint obj={obj} observe (validation=PASS, in_ms={in_ms})"
                    );
                    hints.note(&obj, Some(ue), Some(cell), Some(in_ms), Decision::Observed);
                    return;
                }
                let msg = crate::tasks::RrcMessage::SensingHandoverHint {
                    ue_id: ue,
                    target_cell: cell,
                    object_id: obj.clone(),
                    crossing_in_ms: in_ms,
                };
                let sent = self
                    .d442s
                    .rrc
                    .as_ref()
                    .is_some_and(|rrc| rrc.try_send(msg).is_ok());
                let decision = if sent {
                    debug!("SEN2 hint obj={obj} to RRC: UE {ue} to cell {cell} (in_ms={in_ms})");
                    Decision::Sent
                } else {
                    debug!("SEN2 hint obj={obj} dropped: the RRC queue is full");
                    Decision::Dropped
                };
                hints.note(&obj, Some(ue), Some(cell), Some(in_ms), decision);
            }
        }
    }

    /// Demo D442S: keep `report`'s detection links (each to the UE its scene
    /// point links to, if that UE is linkable now).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_record_links(&mut self, report: &Report) {
        if !crate::demo::d442s_active_in(self.d442a_demo) {
            return;
        }
        let Some(hints) = &self.d442s.hints else {
            return;
        };
        let links = report
            .detections
            .iter()
            .map(|d| {
                d.source
                    .and_then(|s| self.d442s.scene_links.get(s as usize).copied().flatten())
                    .filter(|ue| hints.is_linkable(*ue))
            })
            .collect();
        let evicted = self
            .d442s
            .links
            .record(report.seq, links, tokio::time::Instant::now());
        if evicted > 0 {
            hints.count_links_evicted(evicted);
        }
    }

    /// Demo D442S: one INFO line when no HINT has come
    /// [`crate::sensing_hints::NO_HINT_AFTER`] after the first report that
    /// sensed (is senfd's D442S on?).
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    fn d442s_no_hint_check(&mut self) {
        if !crate::demo::d442s_active_in(self.d442a_demo)
            || self.d442s.hint_seen
            || self.d442s.no_hint_logged
        {
            return;
        }
        let now = tokio::time::Instant::now();
        let first = *self.d442s.first_report_at.get_or_insert(now);
        if now.duration_since(first) >= crate::sensing_hints::NO_HINT_AFTER {
            self.d442s.no_hint_logged = true;
            nextgsim_demo::demo_log!(
                info,
                crate::demo::D442S_KEY,
                "no HINT received yet sene={} (is senfd d442s on?)",
                self.cfg.sene_id
            );
        }
    }

    fn consent(&self) -> Result<(), String> {
        let consumer = SensingConsumer::new(
            TARGET_NF_TYPE,
            true,
            vec![SensingServiceType::ObjectDetection],
        );
        let req = SensingApiRequest::Query {
            consumer: consumer.clone(),
            service_type: SensingServiceType::ObjectDetection,
            target_area: None,
        };
        match self.policy.authorize(&consumer, &req) {
            PolicyDecision::Allow => Ok(()),
            PolicyDecision::Deny { reason } => Err(reason),
        }
    }

    /// Post one report. ACTIVE, it carries this period's detections of
    /// `scene`; IDLE, it is a poll: nothing is sensed and it carries none,
    /// so the answer can bring an ACTIVATE (the gNB opens no listener).
    ///
    /// `seq` moves on for every report posted, whatever the answer: a report
    /// senfd accepted but whose answer was lost must not be repeated, and
    /// senfd accepts a gap.
    async fn post_report(&mut self, scene: &[ScenePoint], t_ms: u64, sense: bool) -> Outcome {
        let detections = if sense {
            if let Err(reason) = self.consent() {
                debug!("SEN2 consent denied sene={}: {reason}", self.cfg.sene_id);
                self.set_status(|s| s.consent_denied += 1);
                return Outcome::ConsentDenied(reason);
            }
            let d = self.stage.detect(self.sensor, scene);
            let cut = self.stage.last_cut() as u64;
            if cut > 0 {
                debug!("SEN2 cut {cut} detections sene={}", self.cfg.sene_id);
                self.set_status(|s| s.detections_cut += cut);
            }
            // sen2/v0 §4.2: what the SenE drops or trims rather than send,
            // counted.
            let range = self.stage.last_range_dropped() as u64;
            let doppler = wire::doppler_omitted(&d, self.cfg.model.carrier_hz) as u64;
            if range + doppler > 0 {
                debug!(
                    "SEN2 dropped {range} detection(s) beyond sensingRangeM, omitted {doppler} \
                     Doppler(s) out of range sene={}",
                    self.cfg.sene_id
                );
                self.set_status(|s| {
                    s.dropped_beyond_range += range;
                    s.doppler_omitted += doppler;
                });
            }
            d
        } else {
            Vec::new()
        };
        // Each detection's scene point, never serialised (demo D442S links it).
        let sources: Vec<Option<usize>> = if sense {
            self.stage.last_sources().to_vec()
        } else {
            Vec::new()
        };
        let senf = match self.senf().await {
            Ok(s) => s,
            Err(e) => return self.not_sent(e),
        };
        #[allow(unused_mut)] // perturbed only by demo D442A
        let mut report = Report::new(
            &self.cfg.sene_id,
            self.seq,
            t_ms,
            &detections,
            self.cfg.model.carrier_hz,
        );
        for (d, s) in report.detections.iter_mut().zip(&sources) {
            d.source = s.and_then(|s| u32::try_from(s).ok());
        }
        #[cfg(feature = "demo-d442a-senf-tracking")]
        self.d442a_perturb(&mut report);
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        if sense {
            self.d442s_record_links(&report);
        }
        self.seq += 1;
        let uri = format!("{senf}{}", wire::REPORTS_PATH);
        let scope = Scope::new(TARGET_NF_TYPE, SERVICE);
        let r = match self.client.post_json(&uri, &report, Some(&scope)).await {
            Ok(r) => r,
            Err(e) => {
                if is_transport(&e) {
                    self.forget_senf();
                }
                let why = match e {
                    SbiError::TokenRefused { .. }
                    | SbiError::TokenInvalid(_)
                    | SbiError::ScopeRequired
                    | SbiError::Key(_) => format!("no access token: {e}"),
                    e => e.to_string(),
                };
                return self.not_sent(why);
            }
        };
        let status = r.status.as_u16();
        if status == 409 {
            self.state = None;
            self.failed("report", "409 SETUP_REQUIRED; setting up again");
            self.set_status(|s| s.reports_failed += 1);
            self.publish_state();
            return Outcome::SetupRequired;
        }
        if !r.status.is_success() {
            // 400/413/429/5xx: the report is dropped, never retried; the
            // session stands until a 409 says otherwise.
            let why = status_text(status, &r.body);
            self.failed("report", &why);
            self.set_status(|s| s.reports_failed += 1);
            return Outcome::Sent {
                status,
                detections: detections.len(),
            };
        }
        self.recovered();
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        if sense {
            self.d442s_no_hint_check();
        }
        if sense && !self.reported_once {
            info!("SEN2 report sent (first) sene={}", self.cfg.sene_id);
            self.reported_once = true;
        } else {
            debug!(
                "SEN2 report sent sene={} seq={} detections={}",
                self.cfg.sene_id,
                report.seq,
                detections.len()
            );
        }
        self.set_status(|s| s.reports_sent += 1);
        match wire::directive_of(&r.body) {
            Ok(d) => self.apply_directive(d),
            Err(e) => debug!("SEN2 report answer: {e}"),
        }
        Outcome::Sent {
            status,
            detections: detections.len(),
        }
    }

    fn not_sent(&mut self, why: String) -> Outcome {
        self.failed("report", &why);
        self.set_status(|s| s.reports_failed += 1);
        Outcome::NotSent(why)
    }

    /// Demo D442A's mode, applied to the report as encoded: the detection
    /// stage's output and the engine are left as they are (nextgsim#469).
    #[cfg(feature = "demo-d442a-senf-tracking")]
    fn d442a_perturb(&mut self, report: &mut Report) {
        let Some(mode) = self.d442a_demo.and_then(|d| d.mode(crate::demo::D442A_KEY)) else {
            return;
        };
        let p = scene::perturb(report, &mode, self.cfg.sensing_range_m);
        if p.dropped > 0 {
            debug!(
                "SEN2 {mode}: {} biased detection(s) beyond sensingRangeM dropped sene={}",
                p.dropped, self.cfg.sene_id
            );
            self.set_status(|s| s.d442a_bias_dropped += p.dropped as u64);
        }
    }

    /// One report period with the targets `scene`, sensed at `t_ms`.
    pub async fn step(&mut self, scene: &[ScenePoint], t_ms: u64) -> Outcome {
        if self.withdrawn {
            return Outcome::Withdrawn;
        }
        match self.state {
            None => self.setup().await,
            Some(SeneState::Idle) => self.post_report(scene, t_ms, false).await,
            Some(SeneState::Active) => self.post_report(scene, t_ms, true).await,
        }
    }

    /// The scene a report at `t_ms` senses: `base` (the scene channel's),
    /// then, with demo D442A built in, the Echo scene moved on to `t_ms`. With
    /// D442S active, each point's UE link is kept for the report's links.
    #[allow(unused_mut)] // extended only by demo D442A
    fn sensed_scene(&mut self, mut base: Vec<ScenePoint>, t_ms: u64) -> Vec<ScenePoint> {
        #[cfg(feature = "demo-d442s-sense-to-connect")]
        if crate::demo::d442s_active_in(self.d442a_demo) {
            let (points, links) = scene::scene_at_linked(&self.echo_scene, t_ms);
            let mut all = vec![None; base.len()];
            all.extend(links);
            self.d442s.scene_links = all;
            base.extend(points);
            return base;
        }
        #[cfg(feature = "demo-d442a-senf-tracking")]
        base.extend(scene::scene_at(&self.echo_scene, t_ms));
        let _ = t_ms;
        base
    }

    /// Run until both the scene and the control channels close: one
    /// [`Self::step`] per report period, with the latest scene.
    pub async fn run(
        mut self,
        scene: watch::Receiver<Vec<ScenePoint>>,
        mut control: mpsc::Receiver<Control>,
    ) {
        self.publish_state();
        let mut period = self.period_ms;
        let mut tick = interval(period);
        let mut last = Instant::now();
        loop {
            tokio::select! {
                c = control.recv() => match c {
                    Some(c) => self.control(c),
                    None => return,
                },
                _ = tick.tick() => {
                    // A tick that came late by a whole period or more means
                    // periods were missed while a report was out.
                    let late = last.elapsed().as_millis() as u64;
                    if late >= 2 * period && !self.withdrawn && self.state == Some(SeneState::Active) {
                        let missed = late / period - 1;
                        self.set_status(|s| s.periods_skipped += missed);
                        debug!("SEN2 skipped {missed} periods sene={}", self.cfg.sene_id);
                    }
                    last = Instant::now();
                    let t_ms = unix_ms();
                    let targets = self.sensed_scene(scene.borrow().clone(), t_ms);
                    let _ = self.step(&targets, t_ms).await;
                    if self.period_ms != period {
                        period = self.period_ms;
                        tick = interval(period);
                        tick.reset();
                    }
                }
            }
        }
    }
}

/// The line `isac-config disable` logs. Demo D442A's story arm matches it
/// (nextgsim#469): `SEN2 withdrawn sene=<id>`.
fn withdrawn_line(sene_id: &str) -> String {
    format!("SEN2 withdrawn sene={sene_id} (isac-config disable)")
}

/// `status` and the `cause` of its ProblemDetails body, if any.
fn status_text(status: u16, body: &[u8]) -> String {
    match wire::cause_of(body) {
        Some(cause) => format!("status {status} {cause}"),
        None => format!("status {status}"),
    }
}

fn interval(period_ms: u64) -> tokio::time::Interval {
    let mut t = tokio::time::interval(Duration::from_millis(period_ms));
    t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    t
}

/// `ms` within [`MIN_REPORT_PERIOD_MS`]..=[`MAX_REPORT_PERIOD_MS`].
pub fn clamp_period(ms: u64) -> u64 {
    ms.clamp(MIN_REPORT_PERIOD_MS, MAX_REPORT_PERIOD_MS)
}

/// `d` plus up to a quarter of it, from the clock's sub-second nanoseconds
/// (not from the detection stage's stream, which stays reproducible).
fn jittered(d: Duration) -> Duration {
    let quarter = u64::try_from(d.as_millis() / 4).unwrap_or(0);
    if quarter == 0 {
        return d;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |t| u64::from(t.subsec_nanos()));
    d + Duration::from_millis(nanos % quarter)
}

fn is_transport(e: &SbiError) -> bool {
    !matches!(
        e,
        SbiError::Unauthorized { .. }
            | SbiError::Forbidden
            | SbiError::TokenRefused { .. }
            | SbiError::TokenInvalid(_)
            | SbiError::ScopeRequired
            | SbiError::Key(_)
    )
}

/// A key file that already exists is used only when it is a regular file,
/// owned by this process's user where that can be checked (Linux), and
/// readable by nobody else; a missing one is created `0600` by
/// `CcaKey::load_or_create`.
fn crate_key_file_check(path: &std::path::Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("sen2 CCA key {}: {e}", path.display())),
        };
        if !meta.file_type().is_file() {
            return Err(format!(
                "sen2 CCA key {} is not a regular file; refusing it",
                path.display()
            ));
        }
        if meta.mode() & 0o077 != 0 {
            return Err(format!(
                "sen2 CCA key {} has mode {:o}; it must be 0600 (owner only)",
                path.display(),
                meta.mode() & 0o777
            ));
        }
        if let Ok(me) = std::fs::metadata("/proc/self") {
            if meta.uid() != me.uid() {
                return Err(format!(
                    "sen2 CCA key {} is owned by uid {}, not by this process (uid {}); refusing it",
                    path.display(),
                    meta.uid(),
                    me.uid()
                ));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Startup's check of the `sen2` block: none is fine; one must validate and
/// its client must build (the CCA key, its JWK). A block with `isac_enabled`
/// off is reported once and ignored.
///
/// # Errors
///
/// An invalid block or an unusable key, as [`Sen2Client::new`].
pub fn prepare_startup(config: &GnbConfig) -> Result<(), String> {
    if config.sen2.is_none() {
        return Ok(());
    }
    if !config.isac_enabled {
        warn!("sen2 block ignored: isac_enabled is false");
        return Ok(());
    }
    link_consent_check(config);
    Sen2Client::new(config).map(|_| ())
}

/// `sen2.link_consent` belongs to demo D442S (nextgsim#451): without it
/// active nothing reads it, and it is ignored with a WARN naming it (a start-up
/// error would stop the demo's off shapes, which keep the rest of the config).
/// Returns whether it was ignored.
pub fn link_consent_check(config: &GnbConfig) -> bool {
    let set = config
        .sen2
        .as_ref()
        .is_some_and(|s| s.link_consent.is_some());
    if set && !crate::demo::d442s_active() {
        warn!(
            "sen2.link_consent ignored: it belongs to demo {}, which is not built or not active",
            crate::demo::D442S_KEY
        );
        return true;
    }
    false
}

// ---- the process's SEN2 handle, for the CLI and the scene source ----------

/// The AF profile the client registered at the NRF, and its heart-beat task.
pub struct Registration {
    nrf: String,
    id: String,
    base: SbiClientConfig,
    beat: tokio::task::JoinHandle<()>,
}

/// Deregister the AF profile in `registration`, if any (TS 29.510 §5.2.2.4,
/// NFDeregister): stop its heart-beat first, so it cannot register the
/// profile again, then DELETE it (2 s timeout). Returns whether a profile was
/// deregistered; a failure is logged and the profile then lapses at the NRF.
pub async fn deregister(registration: &Mutex<Option<Registration>>) -> bool {
    let Some(reg) = registration.lock().ok().and_then(|mut r| r.take()) else {
        return false;
    };
    reg.beat.abort();
    let uri = format!("{}/nnrf-nfm/v1/nf-instances/{}", reg.nrf, reg.id);
    match SbiClient::new(reg.base).delete(&uri, None).await {
        Ok(r) if r.status.is_success() || r.status.as_u16() == 404 => {
            info!("SEN2 deregistered {} from the NRF", reg.id);
            true
        }
        Ok(r) => {
            warn!(
                "SEN2 NRF deregistration of {}: status {}",
                reg.id,
                r.status.as_u16()
            );
            false
        }
        Err(e) => {
            warn!("SEN2 NRF deregistration of {}: {e}", reg.id);
            false
        }
    }
}

/// At gNB shutdown: deregister this process's SEN2 AF profile, if it has one.
/// A gNB with no `sen2` block never registered, and this does nothing.
pub async fn shutdown() {
    if let Some(h) = HANDLE.get() {
        deregister(&h.registration).await;
    }
}

struct Handle {
    status: Arc<Mutex<Status>>,
    registration: Arc<Mutex<Option<Registration>>>,
    control: mpsc::Sender<Control>,
    scene: watch::Sender<Vec<ScenePoint>>,
}

static HANDLE: OnceLock<Handle> = OnceLock::new();

/// Start `client` on its own task and install it as this process's SEN2
/// client. The scene starts empty, so its reports carry no detections until a
/// source ([`set_scene`]) feeds it; with demo D442A built in, the client also
/// senses the process's Echo scene (the UEs this gNB hears).
pub fn spawn(client: Sen2Client) {
    let client = for_process(client);
    let (scene_tx, scene_rx) = watch::channel(Vec::new());
    let (control_tx, control_rx) = mpsc::channel(4);
    let _ = HANDLE.set(Handle {
        status: client.status(),
        registration: client.registration(),
        control: control_tx,
        scene: scene_tx,
    });
    tokio::spawn(client.run(scene_rx, control_rx));
}

/// `client` as this process's SEN2 client: with demo D442A built in, it
/// senses the process's Echo scene ([`scene::shared`]).
fn for_process(#[allow(unused_mut)] mut client: Sen2Client) -> Sen2Client {
    #[cfg(feature = "demo-d442a-senf-tracking")]
    client.set_echo_scene(scene::shared());
    client
}

/// Replace the scene the SEN2 client senses next period. A no-op without a
/// client.
pub fn set_scene(points: Vec<ScenePoint>) {
    if let Some(h) = HANDLE.get() {
        h.scene.send_replace(points);
    }
}

/// Answer `sen2-status` and `isac-config <enable|disable>`; `None` for any
/// other command.
pub fn route_cli(command: &str) -> Option<Result<String, String>> {
    let mut words = command.split_whitespace();
    let verb = words.next()?;
    let arg = words.next();
    match verb {
        "sen2-status" => Some(status_json(HANDLE.get().map(|h| &h.status))),
        "isac-config" => {
            let c = match arg {
                Some("enable") => Control::Enable,
                Some("disable") => Control::Withdraw,
                _ => return Some(Err("usage: isac-config <enable|disable>".into())),
            };
            let Some(h) = HANDLE.get() else {
                return Some(Err("isac-config: this gNB has no sen2 block".into()));
            };
            Some(
                h.control
                    .try_send(c)
                    .map(|()| format!("isac-config: {}", arg.unwrap_or_default()))
                    .map_err(|e| format!("isac-config: {e}")),
            )
        }
        _ => None,
    }
}

fn status_json(status: Option<&Arc<Mutex<Status>>>) -> Result<String, String> {
    let Some(status) = status else {
        return Err("sen2-status: this gNB has no sen2 block".into());
    };
    let s = status.lock().map_err(|_| "sen2-status: poisoned")?.clone();
    serde_json::to_string_pretty(&s).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests;
