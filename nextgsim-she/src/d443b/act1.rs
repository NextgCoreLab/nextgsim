//! The UE's Act 1: an EAS discovery that lets the EES instantiate the EAS it
//! asks for (TS 24.558 EdgeApp_2, `easIntTrigSup`).
//!
//! - `lifecycle`: `request-discovery` (TS 24.558 §5.3.2.2.2) with
//!   `easIntTrigSup: true` and `suppFeat` `"8"` (EdgeApp_2, feature 4 of
//!   `Eees_EASDiscovery`). eesd may hold the answer up to its `wait_ms`
//!   while the EAS starts, so the request waits `wait_ms` + 5 s
//!   ([`request_timeout`]).
//! - `lifecycle-sub`: a discovery subscription for the same AC with
//!   `easIntTrigSup: true` (§5.3.2.3.2 d) 1)); the answer is the
//!   `EAS_AVAILABILITY_CHANGE` notification carrying `easInstInfos`, awaited
//!   `wait_ms` + 1 s ([`notify_wait`]). The subscription is deleted after.
//! - `control`: the request without `easIntTrigSup`.
//!
//! Each run logs [`request_line`] and [`result_line`], both with `req=<r>`,
//! and keeps the raw answer as `req-<r>.json` ([`write_body`]). This module
//! is the wire and the lines; [`super::session::Session::discover`] runs it.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use nextgsim_common::config::{EecAct1Config, EecClientConfig};
use nextgsim_sbi_client::SbiError;
use serde_json::{json, Value};

use super::notify::{self, field, Notification, Status, EAS_AVAILABILITY_CHANGE};
use crate::d443a::{eec, eel, job};

/// eesd's request-discovery route.
pub const DISCOVERY_PATH: &str = "/eees-easdiscovery/v1/eas-profiles/request-discovery";
/// `suppFeat` with EdgeApp_2 (hex `8`, `24558-k00.txt:5594`).
pub const EDGE_APP_2: &str = "8";
/// The label of an Act 1 subscription's callback token.
pub const ACT1_LABEL: &str = "d443b-act1";
/// `wait_ms` bounds: eesd's own.
pub const WAIT_MS: std::ops::RangeInclusive<u64> = 1_000..=60_000;
/// How much longer than `wait_ms` the request waits for eesd's answer.
pub const REQUEST_SLACK: Duration = Duration::from_secs(5);
/// How much longer than `wait_ms` the subscription waits for the
/// notification (the plan's `wait_ms` + 1 s).
pub const NOTIFY_SLACK: Duration = Duration::from_secs(1);
/// The largest answer kept as a body file.
pub const MAX_BODY_FILE: usize = 64 * 1024;

/// Refuse an `eec.act1` block the UE cannot run.
pub fn validate(a: &EecAct1Config) -> Result<(), String> {
    for (what, v) in [("ac_id", &a.ac_id), ("eas_id", &a.eas_id)] {
        if !id_ok(v) {
            return Err(format!(
                "eec.act1.{what} {v:?} must be 1 to 64 of [A-Za-z0-9._-]"
            ));
        }
    }
    if !WAIT_MS.contains(&a.wait_ms) {
        return Err(format!(
            "eec.act1.wait_ms {} must be {}..={} (eesd's ees.eas_instantiation.wait_ms)",
            a.wait_ms,
            WAIT_MS.start(),
            WAIT_MS.end()
        ));
    }
    if let Some(d) = &a.bodies_dir {
        if !d.is_absolute() {
            return Err(format!(
                "eec.act1.bodies_dir {} must be absolute",
                d.display()
            ));
        }
    }
    Ok(())
}

/// eesd's rule for an instantiable easId.
fn id_ok(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// How Act 1 is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Via {
    /// `request-discovery`.
    Request,
    /// A discovery subscription (mode `lifecycle-sub`).
    Subscription,
}

/// What one run asks: the mode's defaults with the command's overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ask {
    pub via: Via,
    /// Send `easIntTrigSup: true` (else the member is left out).
    pub trig: bool,
    /// The `suppFeat` sent.
    pub supp_feat: String,
}

/// The `she-lifecycle act1` usage.
pub const USAGE: &str = "she-lifecycle act1 [trig=on|off] [supp-feat=<hex>]";

/// Parse `act1 [trig=on|off] [supp-feat=<hex>]` in `mode`: `lifecycle-sub`
/// subscribes, any other mode requests; `trig` defaults to on except in
/// `control`; `supp-feat` to [`EDGE_APP_2`].
pub fn ask(mode: &str, args: &[&str]) -> Result<Ask, String> {
    let mut a = Ask {
        via: if mode == super::session::LIFECYCLE_SUB {
            Via::Subscription
        } else {
            Via::Request
        },
        trig: mode != super::session::CONTROL,
        supp_feat: EDGE_APP_2.to_string(),
    };
    for arg in args {
        match arg.split_once('=') {
            Some(("trig", "on")) => a.trig = true,
            Some(("trig", "off")) => a.trig = false,
            Some(("supp-feat", v))
                if (1..=8).contains(&v.len()) && v.bytes().all(|b| b.is_ascii_hexdigit()) =>
            {
                a.supp_feat = v.to_string();
            }
            _ => return Err(format!("{arg:?}: usage: {USAGE}")),
        }
    }
    Ok(a)
}

/// The `easDiscoveryFilter`: the AC, naming the EAS with its `reqComp`
/// (without `eass` every EAS with no `acIds` would match, so there would
/// be no miss).
pub fn filter(a: &EecAct1Config) -> Value {
    json!({ "acChars": [{ "acProf": {
        "acId": a.ac_id,
        "eass": [{
            "easId": a.eas_id,
            "minimumReqSvcKPIs": { "reqComp": a.req_comp.to_string() },
        }],
    }}]})
}

/// The `EasDiscoveryReq`; `requestorId` is an object there (TS 24.558 Table 6.3.5.2.13-1).
pub fn request_body(cfg: &EecClientConfig, a: &EecAct1Config, ask: &Ask) -> Value {
    let mut body = json!({
        "requestorId": { "eecId": cfg.eec_id },
        "easDiscoveryFilter": filter(a),
        "suppFeat": ask.supp_feat,
    });
    if let Some(ue_id) = &cfg.ue_id {
        body["ueId"] = json!(ue_id);
    }
    if ask.trig {
        body["easIntTrigSup"] = json!(true);
    }
    body
}

/// The `EASDiscoverySubscription` of `lifecycle-sub`.
pub fn subscription_body(
    cfg: &EecClientConfig,
    a: &EecAct1Config,
    ask: &Ask,
    destination: &str,
) -> Value {
    let mut body = json!({
        "eecId": cfg.eec_id,
        "easEventType": EAS_AVAILABILITY_CHANGE,
        "easDiscoveryFilter": filter(a),
        "notificationDestination": destination,
        "suppFeat": ask.supp_feat,
    });
    if let Some(ue_id) = &cfg.ue_id {
        body["ueId"] = json!(ue_id);
    }
    if ask.trig {
        body["easIntTrigSup"] = json!(true);
    }
    body
}

/// How long the request waits for eesd's answer: `wait_ms` + 5 s.
pub fn request_timeout(a: &EecAct1Config) -> Duration {
    Duration::from_millis(a.wait_ms) + REQUEST_SLACK
}

/// How long the subscription waits for its notification: `wait_ms` + 1 s.
pub fn notify_wait(a: &EecAct1Config) -> Duration {
    Duration::from_millis(a.wait_ms) + NOTIFY_SLACK
}

/// Why a call to eesd failed: a reason only, never a URI or a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// No connection, or no answer.
    Unreachable,
    /// 401.
    Unauthorized,
    /// 403.
    Forbidden,
    /// Another status.
    Status(u16),
    /// An answer that is not the expected JSON.
    BadBody,
    /// The receiver could not be opened.
    NoReceiver,
    /// The token file could not be written.
    TokenFile,
    /// Any other client error.
    Error,
}

impl Reason {
    /// The reason of an SBI client error.
    pub fn of(e: &SbiError) -> Self {
        match e {
            SbiError::Unauthorized { .. } => Self::Unauthorized,
            SbiError::Forbidden => Self::Forbidden,
            SbiError::Connect { .. } | SbiError::Timeout(_) => Self::Unreachable,
            SbiError::Status { status } => Self::Status(*status),
            _ => Self::Error,
        }
    }
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreachable => f.write_str("ees-unreachable"),
            Self::Unauthorized => f.write_str("ees-401"),
            Self::Forbidden => f.write_str("ees-403"),
            Self::Status(s) => write!(f, "ees-{s}"),
            Self::BadBody => f.write_str("ees-bad-body"),
            Self::NoReceiver => f.write_str("no-receiver"),
            Self::TokenFile => f.write_str("token-file"),
            Self::Error => f.write_str("ees-error"),
        }
    }
}

/// How one Act 1 run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// EASes discovered: by the 200 (`notified` false) or by the
    /// subscription's notification.
    Found {
        discovered: Vec<eel::Selected>,
        inst: BTreeMap<String, String>,
        notified: bool,
    },
    /// 200 with `easInstInfos` and no `discoveredEas`: instantiable, not
    /// (yet) instantiated.
    Instantiable { inst: BTreeMap<String, String> },
    /// 204: no EAS, nothing instantiated.
    NoContent,
    /// No answer within the wait.
    Timeout { waited_ms: u128 },
    /// The mode left Act 1's, or the session closed, during the wait.
    Cancelled,
    /// The call failed.
    Failed(Reason),
}

impl Answer {
    /// The answer to `request-discovery`.
    pub fn of_response(status: u16, body: &[u8]) -> Self {
        match status {
            204 => Self::NoContent,
            200 => {
                let Ok(v) = serde_json::from_slice::<Value>(body) else {
                    return Self::Failed(Reason::BadBody);
                };
                let discovered = eel::selection(&v);
                let inst = notify::inst_infos(&v);
                if !discovered.is_empty() {
                    Self::Found {
                        discovered,
                        inst,
                        notified: false,
                    }
                } else if !inst.is_empty() {
                    Self::Instantiable { inst }
                } else {
                    Self::Failed(Reason::BadBody)
                }
            }
            s => Self::Failed(Reason::Status(s)),
        }
    }

    /// The answer a subscription's notification gives: its ENABLED EASes,
    /// or `None` when it has none (not an answer; the wait goes on).
    pub fn of_notification(n: &Notification) -> Option<Self> {
        let discovered: Vec<eel::Selected> = n
            .events
            .iter()
            .filter(|e| e.status == Status::Enabled)
            .map(|e| eel::Selected {
                eas_id: e.eas_id.clone(),
                ip: e.ip,
                achievable_latency_ms: None,
                budget_src: None,
            })
            .collect();
        (!discovered.is_empty()).then(|| Self::Found {
            discovered,
            inst: n.inst_infos.clone(),
            notified: true,
        })
    }

    /// The counter label: `ready`, `instantiable`, `no-content`,
    /// `timeout`, `cancelled` or `error`.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Found { .. } => "ready",
            Self::Instantiable { .. } => "instantiable",
            Self::NoContent => "no-content",
            Self::Timeout { .. } => "timeout",
            Self::Cancelled => "cancelled",
            Self::Failed(_) => "error",
        }
    }

    /// The EAS the job goes to: the first discovered one with an address.
    pub fn target(&self) -> Option<&eel::Selected> {
        match self {
            Self::Found { discovered, .. } => discovered.iter().find(|s| s.ip.is_some()),
            _ => None,
        }
    }
}

/// Every counter label, in order.
pub const LABELS: &[&str] = &[
    "ready",
    "instantiable",
    "no-content",
    "timeout",
    "cancelled",
    "error",
];

/// `SHE: discovery req=<r> ac=<ac> easIntTrigSup=<true|absent>
/// suppFeat=<hex>[ via=subscription]`, logged before the request.
pub fn request_line(r: u32, a: &EecAct1Config, ask: &Ask) -> String {
    format!(
        "SHE: discovery req={r} ac={} easIntTrigSup={} suppFeat={}{}",
        field(&a.ac_id),
        if ask.trig { "true" } else { "absent" },
        field(&ask.supp_feat),
        match ask.via {
            Via::Request => "",
            Via::Subscription => " via=subscription",
        }
    )
}

fn ids(discovered: &[eel::Selected]) -> String {
    discovered
        .iter()
        .map(|s| field(&s.eas_id))
        .collect::<Vec<_>>()
        .join(",")
}

fn infos(inst: &BTreeMap<String, String>) -> String {
    inst.iter()
        .map(|(k, v)| format!("{}:{}", field(k), field(v)))
        .collect::<Vec<_>>()
        .join(",")
}

/// `SHE: discovery req=<r> result=...`, logged when the answer is known.
pub fn result_line(r: u32, answer: &Answer) -> String {
    let rest = match answer {
        Answer::Found {
            discovered,
            inst,
            notified,
        } => format!(
            "result={} discoveredEas=[{}] easInstInfos={{{}}}",
            if *notified { "notify" } else { "200" },
            ids(discovered),
            infos(inst)
        ),
        Answer::Instantiable { inst } => {
            format!(
                "result=200 discoveredEas=[] easInstInfos={{{}}}",
                infos(inst)
            )
        }
        Answer::NoContent => "result=204".to_string(),
        Answer::Timeout { waited_ms } => format!("result=timeout waited_ms={waited_ms}"),
        Answer::Cancelled => "result=cancelled".to_string(),
        Answer::Failed(why) => format!("result={why}"),
    };
    format!("SHE: discovery req={r} {rest}")
}

/// `SHE: discovery req=<r> subscribed subId=<S> dest=<redacted>`.
pub fn subscribed_line(r: u32, sub_id: &str) -> String {
    format!(
        "SHE: discovery req={r} subscribed subId={} dest=<redacted>",
        field(sub_id)
    )
}

/// `SHE: discovery req=<r> unsubscribed subId=<S>`, or the WARN's
/// `... unsubscribe failed subId=<S> reason=<why>`.
pub fn unsubscribed_line(r: u32, sub_id: &str, failed: Option<Reason>) -> String {
    match failed {
        None => format!(
            "SHE: discovery req={r} unsubscribed subId={}",
            field(sub_id)
        ),
        Some(why) => format!(
            "SHE: discovery req={r} unsubscribe failed subId={} reason={why}",
            field(sub_id)
        ),
    }
}

/// Why a body file was not written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyError {
    /// Over [`MAX_BODY_FILE`].
    TooLarge,
    /// The write failed.
    Io(std::io::ErrorKind),
}

impl fmt::Display for BodyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge => write!(f, "over {MAX_BODY_FILE} B"),
            Self::Io(k) => write!(f, "{k}"),
        }
    }
}

/// Write `body` verbatim as `<dir>/req-<r>.json` (0644): a new file
/// renamed into place, so a link at that name is replaced, not followed.
pub fn write_body(dir: &Path, r: u32, body: &[u8]) -> Result<PathBuf, BodyError> {
    use std::io::Write;
    if body.len() > MAX_BODY_FILE {
        return Err(BodyError::TooLarge);
    }
    let io = |e: std::io::Error| BodyError::Io(e.kind());
    let path = dir.join(format!("req-{r}.json"));
    let tmp = dir.join(format!(".req-{r}.json.tmp-{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o644);
    }
    let mut f = o.open(&tmp).map_err(io)?;
    let written = f.write_all(body).and_then(|()| f.sync_all());
    drop(f);
    if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, &path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(io(e));
    }
    Ok(path)
}

/// Run job `n` on `to`, as D443A runs one on its first selected EAS.
pub async fn run_job(
    cfg: &EecClientConfig,
    a: &EecAct1Config,
    to: &eel::Selected,
    n: u32,
) -> eec::Outcome {
    let Some(ip) = to.ip else {
        return eec::Outcome::OnDevice {
            reason: "eas-without-address".into(),
        };
    };
    let dst = std::net::SocketAddr::new(ip, cfg.job_port);
    let timeout = Duration::from_millis(u64::from(cfg.job_timeout_ms.max(1)));
    match job::run(dst, cfg.device.as_deref(), n, a.req_comp, timeout).await {
        Ok(ans) => eec::Outcome::Offloaded {
            eas_id: to.eas_id.clone(),
            rtt_ms: ans.rtt_ms,
            predicted_ms: None,
            budget_src: None,
            in_time: ans.rtt_ms <= cfg.deadline_ms,
        },
        Err(why) => eec::Outcome::NoAnswer {
            eas_id: to.eas_id.clone(),
            why,
        },
    }
}
