//! The EDGE-1 discovery subscription the UE's EEC makes, and the
//! notification eesd sends back, in the shapes the vendored OpenAPI defines
//! (TS 24.558 `TS24558_Eees_EASDiscovery.yaml`).
//!
//! - `EASDiscoverySubscription`: `eecId` and `easEventType` (mandatory),
//!   `ueId`, `easDiscoveryFilter` (`EASDiscoveryFilter`: `acChars[]` of
//!   `ACCharacteristics` {`acProf`: `ACProfile`}), `notificationDestination`.
//! - `EasDiscoveryNotification`: `subId`, `eventType`, `discoveredEas[]`
//!   (minItems 1) of `DiscoveredEas` {`eas`: `EASProfile`}, and
//!   `easInstInfos` (EdgeApp_2) on the one that answers an Act 1
//!   subscription.

use std::collections::BTreeMap;
use std::net::IpAddr;

use nextgsim_common::config::EecClientConfig;
use serde_json::{json, Value};

use crate::d443a::job;

/// The discovery subscriptions collection.
pub const EASDISC_SUBS_PATH: &str = "/eees-easdiscovery/v1/subscriptions";
/// eesd's OAuth2 scope of `Eees_EASDiscovery`.
pub const SCOPE_EASDISCOVERY: &str = "eees-easdiscovery";
/// The `EASDiscEventIDs` value the UE subscribes to.
pub const EAS_AVAILABILITY_CHANGE: &str = "EAS_AVAILABILITY_CHANGE";
/// The receiver's path prefix; the callback token follows it, so eesd's
/// last-segment redaction hides the token in its own logs.
pub const NOTIFY_PREFIX: &str = "/d443b/notify/";
/// The receiver's body cap: eesd's `DEFAULT_MAX_REQUEST_BODY_SIZE`.
pub const MAX_NOTIFY_BODY: usize = 1024 * 1024;

/// The `EASDiscoverySubscription` body: availability changes of the EASes
/// serving the configured AC, delivered to `destination`.
pub fn subscription_body(cfg: &EecClientConfig, destination: &str) -> Value {
    let mut body = json!({
        "eecId": cfg.eec_id,
        "easEventType": EAS_AVAILABILITY_CHANGE,
        "easDiscoveryFilter": { "acChars": [{ "acProf": { "acId": cfg.ac_id } }] },
        "notificationDestination": destination,
    });
    if let Some(ue_id) = &cfg.ue_id {
        body["ueId"] = json!(ue_id);
    }
    body
}

/// An EAS's availability as notified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// `statusVal` `ENABLED`, or no `statusVal` at all (see [`Event`]).
    Enabled,
    /// `statusVal` `DISABLED`: eesd's report of a removed EAS.
    Disabled,
    /// Any other `statusVal`: logged, not acted on.
    Other(String),
}

impl Status {
    /// The value logged as `status=`.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Enabled => "ENABLED",
            Self::Disabled => "DISABLED",
            Self::Other(s) => s,
        }
    }
}

/// One `discoveredEas` entry of a notification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub eas_id: String,
    pub status: Status,
    /// No `statusVal` was sent; [`Status::Enabled`] is an interpretation:
    /// eesd notifies a registered EAS with its profile as registered, and a
    /// removed one with `DISABLED`.
    pub status_absent: bool,
    /// The first address of `eas.endPt`.
    pub ip: Option<IpAddr>,
    /// The UE's latency estimate for a job there (ms): see [`estimate_ms`].
    pub estimate_ms: Option<u32>,
}

/// A parsed `EasDiscoveryNotification`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notification {
    pub sub_id: String,
    pub events: Vec<Event>,
    /// `easInstInfos` (EdgeApp_2): each EAS's instantiation `status`, by
    /// `easId` (at most [`MAX_INST_INFOS`]). Act 1 reads it; Act 2 does not.
    pub inst_infos: BTreeMap<String, String>,
}

/// The most `easInstInfos` entries kept from one answer.
pub const MAX_INST_INFOS: usize = 8;

/// The `easInstInfos` of an answer or notification: `status` by `easId`.
/// Entries without both are skipped; at most [`MAX_INST_INFOS`].
pub fn inst_infos(v: &Value) -> BTreeMap<String, String> {
    v.get("easInstInfos")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(k, e)| {
            let id = e.get("easId").and_then(Value::as_str).unwrap_or(k);
            let status = e.get("status").and_then(Value::as_str)?;
            Some((id.to_string(), status.to_string()))
        })
        .take(MAX_INST_INFOS)
        .collect()
}

/// The UE's estimate for a job on an EAS it was notified of:
/// `svcKpi.maxRespTime + ceil(reqComp / avlComp)` ms. Non-normative: the
/// UE has no measurement of a new EAS, only its advertised KPIs. `None`
/// without both.
pub fn estimate_ms(
    max_resp_time_ms: Option<u32>,
    avl_comp: Option<u32>,
    req_comp: u32,
) -> Option<u32> {
    let compute = job::compute_ms(req_comp, avl_comp?)?;
    max_resp_time_ms?.checked_add(compute)
}

/// A KPI member as a u32: a JSON number, or a decimal string (TS 24.558
/// carries some KPIs as strings).
fn kpi(v: Option<&Value>) -> Option<u32> {
    let v = v?;
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
        .and_then(|n| u32::try_from(n).ok())
}

/// Parse a notification body. Refused: not JSON, no `subId`, an
/// `eventType` other than [`EAS_AVAILABILITY_CHANGE`], or no usable
/// `discoveredEas` entry.
pub fn parse_notification(body: &[u8], req_comp: u32) -> Result<Notification, String> {
    let v: Value = serde_json::from_slice(body).map_err(|_| "not JSON".to_string())?;
    let sub_id = v
        .get("subId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("no subId")?
        .to_string();
    match v.get("eventType").and_then(Value::as_str) {
        Some(EAS_AVAILABILITY_CHANGE) => {}
        Some(other) => return Err(format!("eventType {other:?} not subscribed")),
        None => return Err("no eventType".into()),
    }
    let events: Vec<Event> = v
        .get("discoveredEas")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|d| {
            let eas = d.get("eas")?;
            let eas_id = eas.get("easId")?.as_str()?.to_string();
            let status_val = eas.get("statusVal").and_then(Value::as_str);
            let status = match status_val {
                None | Some("ENABLED") => Status::Enabled,
                Some("DISABLED") => Status::Disabled,
                Some(other) => Status::Other(other.to_string()),
            };
            let end_pt = eas.get("endPt");
            let ip = ["ipv4Addrs", "ipv6Addrs"]
                .iter()
                .filter_map(|k| end_pt.and_then(|e| e.get(*k)).and_then(Value::as_array))
                .flatten()
                .find_map(|a| a.as_str().and_then(|s| s.parse::<IpAddr>().ok()));
            let kpis = eas.get("svcKpi");
            Some(Event {
                eas_id,
                status,
                status_absent: status_val.is_none(),
                ip,
                estimate_ms: estimate_ms(
                    kpi(kpis.and_then(|k| k.get("maxRespTime"))),
                    kpi(kpis.and_then(|k| k.get("avlComp"))),
                    req_comp,
                ),
            })
        })
        .collect();
    if events.is_empty() {
        return Err("no discoveredEas with an easId".into());
    }
    Ok(Notification {
        sub_id,
        events,
        inst_infos: inst_infos(&v),
    })
}

/// A value from the wire as a log field: as is when it is a plain token
/// (`[A-Za-z0-9._:-]`, 1..=128 characters), else quoted and escaped, so a
/// sender cannot forge or split a line.
pub fn field(s: &str) -> String {
    let plain = (1..=128).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'));
    if plain {
        s.to_string()
    } else {
        format!("{:?}", s.chars().take(128).collect::<String>())
    }
}

/// The receiver's line for one entry, logged before the 204.
pub fn notify_line(sub_id: &str, seq_field: &str, ev: &Event) -> String {
    format!(
        "SHE: discovery notify subId={} {seq_field} eas={} status={}",
        field(sub_id),
        field(&ev.eas_id),
        field(ev.status.as_str())
    )
}
