//! Demo D442A's scene source and its SEN2 perturbations (nextgsim#469 S2b).
//!
//! **The scene.** With `d442a-senf-tracking` active, the RLS task sends the
//! ISAC task an identity-free `Echo {t_ms, sim_pos, velocity}` for each
//! acknowledged UE heartbeat and each motion update, and the ISAC task hands it to [`echo`]. The Echo carries no STI,
//! UE id or address, so the scene keeps *sources*, not UEs: an Echo joins the
//! nearest source it could have come from (within [`MAX_SPEED_MPS`] of travel
//! since that source's last Echo, plus [`GATE_SLACK_M`]), or starts a new one.
//! A source's velocity is the one its newest Echo carries: a UE with a simulated
//! motion says how it moves, and sends a motion update when that changes
//! (nextgsim#825), so a take-off, a turn or a stop is followed at once. For an
//! Echo without one (an older UE), or with one that is not finite or is above
//! [`MAX_SPEED_MPS`], it is the difference between its newest Echo and the
//! latest one at least [`MIN_VELOCITY_SPAN_MS`] older, over their time. The RLS
//! carries millimetres (nextgcore#2582), so one heartbeat period is enough, and
//! a wider span would only lag a start or a turn; a much narrower one would
//! turn two UEs' Echoes a moment apart into a great speed.
//! The first Echo then has no velocity, so its detections carry no Doppler.
//!
//! At each report the SEN2 client asks for the scene at the report's own time
//! ([`scene_at`]): each source is moved on from its last Echo at its velocity,
//! because heartbeats come once a second and the report would otherwise
//! describe where the target was up to a second earlier. A source no Echo has
//! refreshed for [`STALE_MS`] has gone and is dropped.
//!
//! **The link (demo D442S, nextgsim#451).** With `d442s-sense-to-connect`
//! also active, an Echo carries the gNB-internal id of the UE it came from,
//! and a source remembers it, for [`EchoScene::at_linked`]. A source two UEs'
//! Echoes joined is *ambiguous* and links to no UE until it goes stale, so two
//! UEs flying close together are never confused. The id never leaves the gNB:
//! the scene's points carry none, and what the SEN2 client sends is built from
//! the points alone.
//!
//! **The modes.** They perturb what the encoder sends, never the detection
//! stage or anything it records ([`perturb`]): `honest` sends the stage's
//! output, `biased` adds [`BIAS_M`] to every `rangeM`, and `overconfident`
//! halves every sigma. A biased range beyond the SenE's `sensingRangeM` is
//! dropped (the SenF refuses a report with one) and counted.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use nextgsim_isac::detection::ScenePoint;
use nextgsim_isac::Vector3;

use super::wire::Report;

/// The fastest a source may have moved between two Echoes and still be the
/// same source, and the fastest velocity an Echo may tell (m/s).
pub const MAX_SPEED_MPS: f64 = 50.0;

/// Added to the association gate, for position noise and clock jitter (m).
pub const GATE_SLACK_M: f64 = 2.0;

/// A source with no Echo for this long has gone (ms).
pub const STALE_MS: u64 = 3_000;

/// The Echoes a source keeps for its velocity.
pub const VELOCITY_WINDOW: usize = 5;

/// The least time between the two Echoes that make a velocity, if the source
/// has kept one that old, else its oldest is used (ms). Half the UE's
/// heartbeat period, so a late heartbeat does not widen the span to two.
pub const MIN_VELOCITY_SPAN_MS: u64 = 500;

/// At most this many sources at once; a new one past it replaces the one
/// heard from least recently, so the scene stays bounded.
pub const MAX_SOURCES: usize = 16;

/// `biased`'s range offset (m), the plan's 2 m.
pub const BIAS_M: f64 = 2.0;

/// The UE a source's Echoes came from (demo D442S).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Link {
    /// No Echo of it named a UE (D442S off).
    None,
    /// Every Echo that named a UE named this one.
    Ue(i32),
    /// Echoes of two different UEs joined it.
    Ambiguous,
}

impl Link {
    fn of(ue: Option<i32>) -> Self {
        ue.map_or(Self::None, Self::Ue)
    }

    fn join(self, ue: Option<i32>) -> Self {
        match (self, ue) {
            (l, None) => l,
            (Self::None, Some(u)) => Self::Ue(u),
            (Self::Ue(a), Some(u)) if a == u => self,
            _ => Self::Ambiguous,
        }
    }

    fn ue(self) -> Option<i32> {
        match self {
            Self::Ue(u) => Some(u),
            _ => None,
        }
    }
}

/// One target the scene has heard from.
#[derive(Debug, Clone, PartialEq)]
struct Source {
    link: Link,
    t_ms: u64,
    position: Vector3,
    velocity: Option<Vector3>,
    /// The last [`VELOCITY_WINDOW`] Echoes, oldest first (the last is
    /// `t_ms`, `position`).
    history: VecDeque<(u64, Vector3)>,
}

impl Source {
    fn new(t_ms: u64, position: Vector3, velocity: Option<Vector3>, ue: Option<i32>) -> Self {
        Self {
            link: Link::of(ue),
            t_ms,
            position,
            velocity,
            history: VecDeque::from([(t_ms, position)]),
        }
    }

    fn update(&mut self, t_ms: u64, position: Vector3, velocity: Option<Vector3>) {
        if t_ms == self.t_ms {
            // Two Echoes at one millisecond (one UE heard twice): keep the
            // newer position, and the velocity as it was unless told.
            self.position = position;
            self.velocity = velocity.or(self.velocity);
            if let Some(last) = self.history.back_mut() {
                last.1 = position;
            }
            return;
        }
        self.t_ms = t_ms;
        self.position = position;
        self.history.push_back((t_ms, position));
        while self.history.len() > VELOCITY_WINDOW {
            self.history.pop_front();
        }
        if velocity.is_some() {
            self.velocity = velocity;
            return;
        }
        let (t0, p0) = *self
            .history
            .iter()
            .rev()
            .find(|(t, _)| t_ms - t >= MIN_VELOCITY_SPAN_MS)
            .unwrap_or(&self.history[0]);
        let dt_s = (t_ms - t0) as f64 / 1000.0;
        self.velocity = Some(Vector3::new(
            (position.x - p0.x) / dt_s,
            (position.y - p0.y) / dt_s,
            (position.z - p0.z) / dt_s,
        ));
    }
}

/// The targets the gNB has heard Echoes from.
#[derive(Debug, Default)]
pub struct EchoScene {
    sources: Vec<Source>,
}

impl EchoScene {
    /// An empty scene.
    pub fn new() -> Self {
        Self::default()
    }

    /// How many sources the scene holds (stale ones included until the next
    /// [`Self::at`]).
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    /// Whether the scene holds no source.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Take one Echo: a position heard at `t_ms`. An Echo older than every
    /// source it could join is ignored (a late one must not move a source
    /// back in time).
    pub fn echo(&mut self, t_ms: u64, position: Vector3) {
        self.echo_from(t_ms, position, None);
    }

    /// [`Self::echo`], from UE `ue` when demo D442S named one: the source it
    /// joins or starts remembers it (see the module docs).
    pub fn echo_from(&mut self, t_ms: u64, position: Vector3, ue: Option<i32>) {
        self.echo_moving(t_ms, position, None, ue);
    }

    /// [`Self::echo_from`] of a target that says it moves at `velocity`
    /// (nextgsim#825); without one the source's velocity is estimated. A
    /// velocity that is not finite or is above [`MAX_SPEED_MPS`] counts as not
    /// told: the scene would move the source out of its own association gate.
    pub fn echo_moving(
        &mut self,
        t_ms: u64,
        position: Vector3,
        velocity: Option<Vector3>,
        ue: Option<i32>,
    ) {
        if !(position.x.is_finite() && position.y.is_finite() && position.z.is_finite()) {
            return;
        }
        // NaN and infinity fail the comparison too.
        let velocity =
            velocity.filter(|v| distance(v, &Vector3::new(0.0, 0.0, 0.0)) <= MAX_SPEED_MPS);
        let mut best: Option<(usize, f64)> = None;
        for (i, s) in self.sources.iter().enumerate() {
            if t_ms.saturating_sub(s.t_ms) > STALE_MS {
                continue;
            }
            let dt_s = t_ms.abs_diff(s.t_ms) as f64 / 1000.0;
            let d = distance(&position, &s.position);
            if d <= MAX_SPEED_MPS * dt_s + GATE_SLACK_M && best.is_none_or(|(_, b)| d < b) {
                best = Some((i, d));
            }
        }
        match best {
            Some((i, _)) => {
                let s = &mut self.sources[i];
                s.link = s.link.join(ue);
                if t_ms >= s.t_ms {
                    s.update(t_ms, position, velocity);
                }
            }
            None => {
                let new = Source::new(t_ms, position, velocity, ue);
                if self.sources.len() < MAX_SOURCES {
                    self.sources.push(new);
                } else if let Some(oldest) = self.sources.iter_mut().min_by_key(|s| s.t_ms) {
                    *oldest = new;
                }
            }
        }
    }

    /// The scene at `t_ms`: every source heard from within [`STALE_MS`],
    /// moved on from its last Echo at its velocity (not moved back for a
    /// `t_ms` before it). Stale sources are dropped.
    pub fn at(&mut self, t_ms: u64) -> Vec<ScenePoint> {
        self.at_linked(t_ms).0
    }

    /// [`Self::at`], and for each point the UE its source links to (demo
    /// D442S): `None` for a source no Echo named a UE for, or an ambiguous one.
    pub fn at_linked(&mut self, t_ms: u64) -> (Vec<ScenePoint>, Vec<Option<i32>>) {
        let links = {
            self.sources
                .retain(|s| t_ms.saturating_sub(s.t_ms) <= STALE_MS);
            self.sources.iter().map(|s| s.link.ue()).collect()
        };
        (self.points_at(t_ms), links)
    }

    fn points_at(&mut self, t_ms: u64) -> Vec<ScenePoint> {
        self.sources
            .retain(|s| t_ms.saturating_sub(s.t_ms) <= STALE_MS);
        self.sources
            .iter()
            .map(|s| {
                let dt_s = t_ms.saturating_sub(s.t_ms) as f64 / 1000.0;
                let position = match s.velocity {
                    Some(v) => Vector3::new(
                        s.position.x + v.x * dt_s,
                        s.position.y + v.y * dt_s,
                        s.position.z + v.z * dt_s,
                    ),
                    None => s.position,
                };
                ScenePoint {
                    position,
                    velocity: s.velocity,
                }
            })
            .collect()
    }
}

fn distance(a: &Vector3, b: &Vector3) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

static SCENE: OnceLock<Arc<Mutex<EchoScene>>> = OnceLock::new();

/// This process's scene: the one the ISAC task's Echoes feed, and the one the
/// process's SEN2 client (`super::spawn`) senses.
pub fn shared() -> Arc<Mutex<EchoScene>> {
    SCENE
        .get_or_init(|| Arc::new(Mutex::new(EchoScene::new())))
        .clone()
}

/// Give this process's scene one Echo (the ISAC task's `Echo` handler).
pub fn echo(t_ms: u64, position: Vector3) {
    echo_moving(t_ms, position, None, None);
}

/// [`echo`] at `velocity`, from UE `ue` (see [`EchoScene::echo_moving`]).
pub fn echo_moving(t_ms: u64, position: Vector3, velocity: Option<Vector3>, ue: Option<i32>) {
    if let Ok(mut s) = shared().lock() {
        s.echo_moving(t_ms, position, velocity, ue);
    }
}

/// `scene` at `t_ms` (the SEN2 client, once per report). Empty when no Echo
/// has come, as in a gNB with the demo off.
pub fn scene_at(scene: &Mutex<EchoScene>, t_ms: u64) -> Vec<ScenePoint> {
    scene.lock().map(|mut s| s.at(t_ms)).unwrap_or_default()
}

/// [`scene_at`] with each point's UE link ([`EchoScene::at_linked`]).
pub fn scene_at_linked(scene: &Mutex<EchoScene>, t_ms: u64) -> (Vec<ScenePoint>, Vec<Option<i32>>) {
    scene
        .lock()
        .map(|mut s| s.at_linked(t_ms))
        .unwrap_or_default()
}

/// What a mode did to one report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Perturbed {
    /// Biased ranges beyond `sensingRangeM`, dropped.
    pub dropped: usize,
}

/// Apply D442A's `mode` to `report` as encoded, for a SenE whose
/// `sensingRangeM` is `sensing_range_m`. `honest` (or any mode this does not
/// name) leaves it as it is. The detections that remain are numbered again
/// from 0, as the encoder numbers them.
pub fn perturb(report: &mut Report, mode: &str, sensing_range_m: f64) -> Perturbed {
    let mut out = Perturbed::default();
    match mode {
        "biased" => {
            let before = report.detections.len();
            report.detections.retain_mut(|d| {
                d.range_m += BIAS_M;
                d.range_m <= sensing_range_m
            });
            out.dropped = before - report.detections.len();
            for (i, d) in report.detections.iter_mut().enumerate() {
                d.detection_id = i as u32;
            }
        }
        "overconfident" => {
            for d in &mut report.detections {
                d.sigma.range_m /= 2.0;
                d.sigma.az_deg /= 2.0;
                d.sigma.el_deg /= 2.0;
                if let Some(s) = d.sigma.doppler_mps.as_mut() {
                    *s /= 2.0;
                }
            }
        }
        _ => {}
    }
    out
}

#[cfg(test)]
#[path = "scene_tests.rs"]
mod tests;
