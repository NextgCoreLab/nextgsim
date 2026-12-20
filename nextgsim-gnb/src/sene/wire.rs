//! The SEN2 wire contract, `/sen2/v0` (nextgsim#713).
//!
//! **Non-normative.** TS 23.137 §4.3.2 names SEN2 and leaves its definition
//! to RAN3, so `/sen2/v0` is nextgcore's own versioned stand-in, pinned by
//! nextgcore's `docs/sen2-v0.md` and its golden fixtures (vendored under
//! `fixtures/sen2-v0/` for the tests). Every name lives in this file.
//!
//! **Frames and units.** The engine measures azimuth as `atan2(north, east)`
//! (its EKF's convention) and Doppler in Hz, positive approaching. SEN2
//! carries `azDeg` as a bearing from north, clockwise, and `dopplerMps` as the
//! range rate, positive receding; [`WireDetection::from_detection`] converts.
//!
//! **No identity.** Nothing here names a UE: `seneId` names the gNB acting as
//! a Sensing Entity, and a `detectionId` is the detection's index within its
//! own report (the list is shuffled first), so it links nothing across
//! reports. senfd refuses unknown members, so nothing can be added here
//! without a schema change on its side first.

use nextgsim_isac::detection::Detection;
use serde::{Deserialize, Serialize};

/// Where a SenE sets itself up.
pub const SETUP_PATH: &str = "/sen2/v0/setup";
/// Where a SenE posts its reports (and its IDLE polls).
pub const REPORTS_PATH: &str = "/sen2/v0/reports";
/// The `cause` of a 409 for a report with no live session.
pub const SETUP_REQUIRED: &str = "SETUP_REQUIRED";
/// The largest `|dopplerMps|` senfd accepts; a larger one is omitted.
pub const MAX_DOPPLER_MPS: f64 = 300.0;
/// The largest Doppler sigma senfd accepts, m/s.
pub const MAX_SIGMA_DOPPLER_MPS: f64 = 100.0;

/// Speed of light, m/s.
const C: f64 = 299_792_458.0;

/// A point in the shared local ENU frame, metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnuM {
    /// East.
    pub e: f64,
    /// North.
    pub n: f64,
    /// Up.
    pub u: f64,
}

/// A 1-σ set, each in the unit of its member.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Sigma {
    /// Range, metres.
    pub range_m: f64,
    /// Azimuth, degrees.
    pub az_deg: f64,
    /// Elevation, degrees.
    pub el_deg: f64,
    /// Radial velocity, m/s; present if and only if the measurement has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doppler_mps: Option<f64>,
}

/// `POST /sen2/v0/setup`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SetupRequest {
    /// This SenE: 1-64 of `[A-Za-z0-9._-]`.
    pub sene_id: String,
    /// The serving cell, the 36-bit NCI as 9 hex digits (TS 29.571 `Nci`).
    pub nci: String,
    /// Where the sensor stands.
    pub position_enu_m: EnuM,
    /// How far it reports, metres.
    pub sensing_range_m: f64,
    /// Its nominal measurement noise.
    pub sigma: Sigma,
}

/// Whether the SenF wants sensing data from this SenE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SeneState {
    /// Report sensing data.
    Active,
    /// Poll only (`detections: []`); no sensing data crosses.
    Idle,
}

impl SeneState {
    /// The wire spelling, for logs and status.
    pub fn as_str(self) -> &'static str {
        match self {
            SeneState::Active => "ACTIVE",
            SeneState::Idle => "IDLE",
        }
    }
}

/// A command, riding a directive. Unknown members are ignored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Command {
    /// Start reporting.
    #[serde(rename_all = "camelCase")]
    Activate {
        /// The report period, ms.
        #[serde(default)]
        report_period_ms: Option<u64>,
    },
    /// Stop reporting sensing data; poll only.
    Deactivate {},
    /// New sensing parameters, with no state change.
    #[serde(rename_all = "camelCase")]
    Params {
        /// A new report period, ms.
        #[serde(default)]
        report_period_ms: Option<u64>,
        /// The most detections per report, 1-64.
        #[serde(default)]
        max_detections: Option<u64>,
    },
    /// nextgsim#451's mobility hint (nextgcore `docs/sen2-v0.md` §5.4). Its
    /// members are kept as they came and validated only by demo D442S
    /// (`super::hint`), so a malformed HINT never fails the directive it
    /// rides in: an ACTIVATE or PARAMS beside it still applies.
    Hint {
        /// Every member but `type`.
        #[serde(flatten)]
        body: serde_json::Map<String, serde_json::Value>,
    },
    /// Any other type: ignored, so a newer SenF does not break this SenE.
    #[serde(other)]
    Unknown,
}

/// The SenF's answer to every successful setup and report. `state` and
/// `reportPeriodMs` are authoritative; the commands are the transitions that
/// led to them, each sent once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Directive {
    /// The state to be in.
    pub state: SeneState,
    /// The period of the next request, ms.
    pub report_period_ms: u64,
    /// The commands, in order.
    #[serde(default)]
    pub commands: Vec<Command>,
}

/// One detection on the wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct WireDetection {
    /// The detection's index within this report.
    pub detection_id: u32,
    /// Range, metres, in `(0, sensingRangeM]`.
    pub range_m: f64,
    /// Bearing from north, clockwise, degrees in `[-180, 180)`.
    pub az_deg: f64,
    /// Elevation, degrees in `[-90, 90]`.
    pub el_deg: f64,
    /// Radial velocity, m/s, positive receding; absent when not measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doppler_mps: Option<f64>,
    /// This detection's 1-σ.
    pub sigma: Sigma,
    /// The index in the sensed scene of the point this detection is of
    /// ([`nextgsim_isac::detection::DetectionStage::last_sources`]); `None`
    /// for a false alarm or a ghost. Never serialised: demo D442S keeps the
    /// link from it to a UE in the gNB.
    #[serde(skip)]
    pub source: Option<u32>,
}

/// `deg` wrapped into `[-180, 180)`.
pub fn wrap_deg(deg: f64) -> f64 {
    let w = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if w >= 180.0 {
        w - 360.0
    } else {
        w
    }
}

/// The engine's azimuth (`atan2(north, east)`, degrees) as a bearing from
/// north, clockwise, in `[-180, 180)`.
pub fn bearing_deg(engine_az_deg: f64) -> f64 {
    wrap_deg(90.0 - engine_az_deg)
}

/// A Doppler shift at `carrier_hz` (positive approaching) as a range rate in
/// m/s (positive receding).
pub fn doppler_hz_to_mps(doppler_hz: f64, carrier_hz: f64) -> f64 {
    -doppler_hz * C / (2.0 * carrier_hz)
}

/// A Doppler spread at `carrier_hz` as a velocity spread, m/s.
pub fn sigma_hz_to_mps(sigma_hz: f64, carrier_hz: f64) -> f64 {
    sigma_hz * C / (2.0 * carrier_hz)
}

/// A velocity spread as a Doppler spread at `carrier_hz`, Hz.
pub fn sigma_mps_to_hz(sigma_mps: f64, carrier_hz: f64) -> f64 {
    sigma_mps * 2.0 * carrier_hz / C
}

impl WireDetection {
    /// `d`, measured at `carrier_hz`, as detection `index` of its report. A
    /// Doppler senfd would refuse (beyond ±300 m/s, or a sigma outside
    /// (0, 100] m/s) is omitted with its sigma, rather than sent and have the
    /// whole report refused.
    pub fn from_detection(index: u32, d: &Detection, carrier_hz: f64) -> Self {
        let doppler = match (d.doppler_hz, d.sigma_doppler_hz) {
            (Some(f), Some(s)) => {
                let v = doppler_hz_to_mps(f, carrier_hz);
                let sv = sigma_hz_to_mps(s, carrier_hz);
                (v.is_finite()
                    && v.abs() <= MAX_DOPPLER_MPS
                    && sv > 0.0
                    && sv <= MAX_SIGMA_DOPPLER_MPS)
                    .then_some((v, sv))
            }
            _ => None,
        };
        Self {
            detection_id: index,
            range_m: d.range_m,
            az_deg: bearing_deg(d.az_deg),
            el_deg: d.el_deg,
            doppler_mps: doppler.map(|(v, _)| v),
            sigma: Sigma {
                range_m: d.sigma_range_m,
                az_deg: d.sigma_az_deg,
                el_deg: d.sigma_el_deg,
                doppler_mps: doppler.map(|(_, s)| s),
            },
            source: None,
        }
    }
}

/// How many of `detections` carry a Doppler that [`WireDetection::from_detection`]
/// omits (sen2/v0 §4.2: |Doppler| over 300 m/s, or a sigma outside (0, 100]).
pub fn doppler_omitted(detections: &[Detection], carrier_hz: f64) -> usize {
    detections
        .iter()
        .filter(|d| {
            d.doppler_hz.is_some()
                && WireDetection::from_detection(0, d, carrier_hz)
                    .doppler_mps
                    .is_none()
        })
        .count()
}

/// `POST /sen2/v0/reports`: one period's detections, or an IDLE poll.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Report {
    /// This SenE.
    pub sene_id: String,
    /// 0 for the first report after a setup, +1 per report sent (a refused
    /// or lost one leaves a gap, never a repeat).
    pub seq: u64,
    /// Measurement time, Unix-epoch ms.
    pub t_ms: u64,
    /// 0-64 detections; empty for "sensed nothing" and for an IDLE poll.
    pub detections: Vec<WireDetection>,
}

impl Report {
    /// The report of `detections` (measured at `carrier_hz`), each numbered
    /// by its place in the list.
    pub fn new(
        sene_id: &str,
        seq: u64,
        t_ms: u64,
        detections: &[Detection],
        carrier_hz: f64,
    ) -> Self {
        Self {
            sene_id: sene_id.to_string(),
            seq,
            t_ms,
            detections: detections
                .iter()
                .zip(0u32..)
                .map(|(d, i)| WireDetection::from_detection(i, d, carrier_hz))
                .collect(),
        }
    }
}

/// The directive in a success body.
pub fn directive_of(body: &[u8]) -> Result<Directive, String> {
    serde_json::from_slice::<Directive>(body).map_err(|e| format!("not a SEN2 directive: {e}"))
}

/// The `cause` of a `ProblemDetails` error body, if it has one.
pub fn cause_of(body: &[u8]) -> Option<String> {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()?
        .get("cause")?
        .as_str()
        .map(str::to_string)
}
