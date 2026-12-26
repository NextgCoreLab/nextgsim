//! Keeping an AF's NF profile registered at the NRF (#556): NFRegister
//! (TS 29.510 §5.2.2.2) once, then the NF Heart-Beat (§5.2.2.3.2) for the life
//! of the process.
//!
//! The NRF suspends a profile whose heart-beat lapses and then refuses its
//! token requests (nextgcore nrfd: SUSPENDED at 2 x heartBeatTimer,
//! deregistered later; `invalid_client` after). A consumer that registers once
//! and never beats works only until its cached tokens need refreshing.
//!
//! Registration is tokenless, as nextgcore's NRF management API is.

use std::net::IpAddr;
use std::str::FromStr;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderValue, Method, StatusCode};
use serde_json::Value;

use crate::{SbiClient, SbiClientConfig, SbiError, SbiResult};

/// The `heartBeatTimer` (s) an AF registers with. The NRF may answer another
/// (§5.2.2.2.2), which then rules.
pub const HEARTBEAT_SECS: u64 = 60;

/// The interval to beat at for a `heartbeat_s` heartBeatTimer: half of it, at
/// least 1 s, so one lost beat does not lapse the profile.
pub fn beat_every(heartbeat_s: u64) -> Duration {
    Duration::from_millis((heartbeat_s.saturating_mul(1000) / 2).max(1000))
}

fn instance_uri(nrf: &str, id: &str) -> String {
    format!(
        "{}/nnrf-nfm/v1/nf-instances/{id}",
        nrf.trim_end_matches('/')
    )
}

/// The heartBeatTimer in an NFProfile body, if any (and non-zero).
fn heartbeat_of(body: &[u8]) -> Option<u64> {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()?
        .get("heartBeatTimer")?
        .as_u64()
        .filter(|hb| *hb > 0)
}

/// The first producer in a TS 29.510 `SearchResult` offering `service`, at that
/// service's first `ipEndPoints` entry with its `scheme` (http when it names none;
/// port 7777, nextgcore's SBI port, when the entry names none), else at the
/// instance's first IPv4 address on 7777.
pub fn producer_in(result: &Value, service: &str) -> Option<String> {
    for inst in result.get("nfInstances")?.as_array()? {
        let services = inst
            .get("nfServices")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let svc = services
            .iter()
            .find(|s| s.get("serviceName").and_then(Value::as_str) == Some(service));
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

/// Where an NF is reached: the addressing parameter of its NFProfile (TS 29.510
/// §6.1.6.2.2). NOTE 1 there: "At least one of the addressing parameters (fqdn,
/// ipv4address or ipv6adress) shall be included in the NF Profile."
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NfAddress {
    /// An IPv4 or IPv6 address.
    Ip(IpAddr),
    /// A name of at least two labels (TS 29.571 `Fqdn`).
    Fqdn(String),
}

impl FromStr for NfAddress {
    type Err = String;

    /// An IP literal, else a TS 29.571 §5.2.2 `Fqdn`.
    fn from_str(s: &str) -> Result<Self, String> {
        if let Ok(ip) = s.parse() {
            return Ok(Self::Ip(ip));
        }
        let name = s.strip_suffix('.').unwrap_or(s);
        let label = |l: &str| {
            (1..=63).contains(&l.len())
                && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && !l.starts_with('-')
                && !l.ends_with('-')
        };
        let top = name.rsplit('.').next().unwrap_or_default();
        if (4..=253).contains(&s.len())
            && name.contains('.')
            && name.split('.').all(label)
            && top.len() >= 2
            && top.bytes().all(|b| b.is_ascii_alphabetic())
        {
            Ok(Self::Fqdn(s.to_string()))
        } else {
            Err(format!("{s:?} is neither an IP address nor an FQDN"))
        }
    }
}

/// Puts the addressing parameter of the NF into `profile`: `address`, else the local
/// address of `client`'s connection to the NRF.
pub async fn add_address(
    client: &SbiClient,
    nrf: &str,
    address: Option<&NfAddress>,
    profile: &mut Value,
) -> SbiResult<()> {
    let address = match address {
        Some(a) => a.clone(),
        None => NfAddress::Ip(client.local_address(nrf).await?),
    };
    match address {
        NfAddress::Ip(IpAddr::V4(ip)) => profile["ipv4Addresses"] = serde_json::json!([ip]),
        NfAddress::Ip(IpAddr::V6(ip)) => profile["ipv6Addresses"] = serde_json::json!([ip]),
        NfAddress::Fqdn(name) => profile["fqdn"] = name.into(),
    }
    Ok(())
}

/// NFRegister `id` as `nfType: AF` (PUT, §5.2.2.2) at `address`, or without one at the
/// local address of the connection to the NRF. Returns the heartBeatTimer
/// the NRF answered (it may change the requested one), or the requested one
/// if it answered none.
pub async fn register_af(
    nrf: &str,
    id: &str,
    address: Option<&NfAddress>,
    base: SbiClientConfig,
) -> Result<u64, String> {
    let registered = try_register_af(nrf, id, address, base).await;
    registered.map_err(|e| match e {
        SbiError::Status { status } => format!("NRF register: status {status}"),
        e => format!("NRF register: {e}"),
    })
}

/// [`register_af`] with the error itself, for a caller that does not log its text.
pub async fn try_register_af(
    nrf: &str,
    id: &str,
    address: Option<&NfAddress>,
    base: SbiClientConfig,
) -> SbiResult<u64> {
    let plain = SbiClient::new(base);
    let mut profile = serde_json::json!({
        "nfInstanceId": id,
        "nfType": "AF",
        "nfStatus": "REGISTERED",
        "heartBeatTimer": HEARTBEAT_SECS,
    });
    add_address(&plain, nrf, address, &mut profile).await?;
    let r = plain
        .put_json(&instance_uri(nrf, id), &profile, None)
        .await?;
    if !r.status.is_success() {
        return Err(SbiError::Status {
            status: r.status.as_u16(),
        });
    }
    Ok(heartbeat_of(&r.body).unwrap_or(HEARTBEAT_SECS))
}

/// The outcome of one NF Heart-Beat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Beat {
    /// Accepted; `Some` when the NRF answered a profile (200) carrying a
    /// heartBeatTimer, which then rules (§5.2.2.3.2: a changed interval is
    /// returned on the next heart-beat).
    Alive(Option<u64>),
    /// 404: the NRF no longer holds the profile (§5.2.2.3.2 2b), so it must be
    /// registered again.
    NotRegistered,
}

/// One NF Heart-Beat (§5.2.2.3.2): PATCH the instance with a JSON Patch
/// "replace" of `nfStatus` to `REGISTERED`, no If-Match.
pub async fn heartbeat(nrf: &str, id: &str, base: SbiClientConfig) -> Result<Beat, String> {
    let plain = SbiClient::new(base);
    let patch =
        Bytes::from_static(br#"[{"op":"replace","path":"/nfStatus","value":"REGISTERED"}]"#);
    let r = plain
        .request_typed(
            Method::PATCH,
            &instance_uri(nrf, id),
            Some(patch),
            HeaderValue::from_static("application/json-patch+json"),
            None,
        )
        .await
        .map_err(|e| format!("NRF heart-beat: {e}"))?;
    match r.status {
        StatusCode::NOT_FOUND => Ok(Beat::NotRegistered),
        s if s.is_success() => Ok(Beat::Alive(heartbeat_of(&r.body))),
        s => Err(format!("NRF heart-beat: status {}", s.as_u16())),
    }
}

/// Keep `id` registered for the life of the task: every `every` (then at
/// [`beat_every`] of the heartBeatTimer the NRF last answered), one
/// heart-beat; a profile the NRF no longer holds is registered again, at `address` as
/// in [`register_af`]. A failed round is logged and retried at the same interval.
pub async fn keep_registered(
    nrf: String,
    id: String,
    address: Option<NfAddress>,
    base: SbiClientConfig,
    mut every: Duration,
) {
    loop {
        tokio::time::sleep(every).await;
        match heartbeat(&nrf, &id, base.clone()).await {
            Ok(Beat::Alive(Some(hb))) => every = beat_every(hb),
            Ok(Beat::Alive(None)) => {}
            Ok(Beat::NotRegistered) => {
                tracing::info!("NRF no longer holds {id}: registering it again");
                match register_af(&nrf, &id, address.as_ref(), base.clone()).await {
                    Ok(hb) => every = beat_every(hb),
                    Err(e) => tracing::warn!("NRF re-registration of {id}: {e}"),
                }
            }
            Err(e) => tracing::warn!("NRF heart-beat of {id}: {e}"),
        }
    }
}
