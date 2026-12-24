//! What changed, and what the state was at a past instant (nextgsim#491).
//!
//! [`LiveStore`] replaces a fact when a newer one comes in.
//! This keeps the *changes*, for four things a gNB sees during a run:
//!
//! | subject | key | values |
//! |---|---|---|
//! | the cell | `congestion` | the levels of [`congestion_level`] |
//! | the cell | `ues` | how many UEs have a context here |
//! | a UE | `membership` | `present`, `absent` |
//! | an NF instance | `status` | `live`, `expired` |
//!
//! - **Order** is the sequence number's. It never depends on the wall clock.
//! - **Time** is when this gNB learned of a change. That is later than the cause:
//!   an NF expires when the NRF stops listing it, and a congestion level counts
//!   once it was seen in [`Limits::debounce`] windows in a row.
//! - **Nothing is made up.** Before the first record, while recording was off,
//!   and before the oldest change still kept, a state is unknown and is said to
//!   be. A limit drops the oldest changes and counts them.
//!
//! The levels, the debounce and the limits are project-defined.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use serde::Serialize;

use super::route::At;
use super::{congestion_level, rfc3339_millis, Consumer, FactKind, LiveStore};

/// What sort of change a [`Change`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ChangeKind {
    /// A congestion level.
    Level,
    /// An NF instance's status.
    Status,
    /// A UE came or went.
    Membership,
}

impl ChangeKind {
    /// The kind as it is written and asked for.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Level => "level",
            Self::Status => "status",
            Self::Membership => "membership",
        }
    }

    /// Parse [`Self::as_str`]'s values.
    pub fn parse(s: &str) -> Option<Self> {
        [Self::Level, Self::Status, Self::Membership]
            .into_iter()
            .find(|k| k.as_str() == s)
    }
}

/// One recorded change.
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    /// Its number. Later changes have larger ones.
    pub seq: u64,
    /// When this gNB learned of it.
    pub at: At,
    /// The entity, named as its live fact is: `cell-16`, `ue-1`, `nf-<uuid>`.
    pub subject: String,
    /// What sort of change it is.
    pub kind: ChangeKind,
    /// What changed about the entity.
    pub key: &'static str,
    /// The value before, `None` for the first one recorded.
    pub old: Option<String>,
    /// The value from now on.
    pub new: String,
}

impl fmt::Display for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "change seq={} subject={} kind={} {} {}->{} at={}",
            self.seq,
            self.subject,
            self.kind.as_str(),
            self.key,
            self.old.as_deref().unwrap_or("none"),
            self.new,
            rfc3339_millis(self.at.wall_ms),
        )
    }
}

/// How much is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Changes per subject.
    pub per_subject: usize,
    /// Subjects. A new one replaces the one observed longest ago.
    pub subjects: usize,
    /// Windows in a row a congestion level must be seen in to count.
    pub debounce: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            per_subject: 64,
            subjects: 256,
            debounce: 2,
        }
    }
}

/// A past instant, on the clock it was asked in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instant {
    /// Milliseconds since the Unix epoch.
    Wall(u64),
    /// Milliseconds on the monotonic clock.
    Mono(u64),
}

impl Instant {
    /// Whether `at` is not after this instant.
    fn includes(self, at: At) -> bool {
        match self {
            Self::Wall(ms) => at.wall_ms <= ms,
            Self::Mono(ms) => at.mono_ms <= ms,
        }
    }
}

/// The answer to "what was the state of this entity then?".
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateAt {
    /// Nothing was recorded at that instant.
    NotRecorded,
    /// No such entity is known.
    NoSuchSubject,
    /// Each key's value; `None` when it is not known for that instant.
    Values(BTreeMap<&'static str, Option<String>>),
}

#[derive(Debug, Clone)]
struct Subject {
    observed: At,
    current: BTreeMap<&'static str, String>,
    changes: VecDeque<Change>,
    /// When the newest dropped change was recorded.
    dropped_until: Option<At>,
}

/// A stretch of time in which changes were recorded.
#[derive(Debug, Clone, Copy)]
struct Recording {
    from: At,
    to: Option<At>,
}

/// Recordings kept; a state before the oldest one is unknown.
const MAX_RECORDINGS: usize = 16;

/// One gNB's change history.
#[derive(Debug, Clone)]
pub struct History {
    cell: String,
    limits: Limits,
    recordings: VecDeque<Recording>,
    subjects: BTreeMap<String, Subject>,
    /// The UEs with a context here, kept up to date also while not recording.
    present: BTreeSet<i32>,
    /// A congestion level seen but not yet often enough: the level, how often.
    candidate: Option<(&'static str, u32)>,
    last_seq: u64,
    dropped: u64,
    level_changes: u64,
}

impl History {
    /// An empty history for the gNB whose cell is the subject `cell`. It records
    /// from [`Self::set_recording`] on.
    pub fn new(cell: impl Into<String>, limits: Limits) -> Self {
        Self {
            cell: cell.into(),
            limits,
            recordings: VecDeque::new(),
            subjects: BTreeMap::new(),
            present: BTreeSet::new(),
            candidate: None,
            last_seq: 0,
            dropped: 0,
            level_changes: 0,
        }
    }

    /// Whether changes are recorded now.
    pub fn is_recording(&self) -> bool {
        self.recordings.back().is_some_and(|r| r.to.is_none())
    }

    /// Start or stop recording. A start begins anew: what is known then is
    /// recorded as a first value, because what happened before was not seen.
    pub fn set_recording(&mut self, on: bool, at: At) -> Vec<Change> {
        if on == self.is_recording() {
            return Vec::new();
        }
        if !on {
            if let Some(last) = self.recordings.back_mut() {
                last.to = Some(at);
            }
            return Vec::new();
        }
        if self.recordings.len() >= MAX_RECORDINGS {
            self.recordings.pop_front();
        }
        self.recordings.push_back(Recording { from: at, to: None });
        for subject in self.subjects.values_mut() {
            subject.current.clear();
        }
        let present: Vec<i32> = self.present.iter().copied().collect();
        let mut changes: Vec<Change> = present
            .into_iter()
            .filter_map(|ue| self.record_membership(ue, true, at))
            .collect();
        changes.extend(self.record_ues(at));
        changes
    }

    /// The cell carried `throughput_mbps` over the last window.
    pub fn cell_load(&mut self, throughput_mbps: f32, at: At) -> Option<Change> {
        if !self.is_recording() {
            return None;
        }
        let level = congestion_level(throughput_mbps);
        let cell = self.cell.clone();
        let current = self.observe(&cell, at).current.get("congestion");
        // The first level counts at once: there is none it could flap from.
        if current.is_some_and(|c| c == level) {
            self.candidate = None;
            return None;
        }
        if current.is_some() {
            let seen = match self.candidate {
                Some((candidate, seen)) if candidate == level => seen + 1,
                _ => 1,
            };
            self.candidate = Some((level, seen));
            if seen < self.limits.debounce {
                return None;
            }
            self.level_changes += 1;
        }
        self.candidate = None;
        self.record(
            &cell,
            ChangeKind::Level,
            "congestion",
            level.to_string(),
            at,
        )
    }

    /// The NF instance `subject` is listed by the NRF, or no longer.
    pub fn nf(&mut self, subject: &str, live: bool, at: At) -> Option<Change> {
        let status = nf_status(live).into();
        self.record(subject, ChangeKind::Status, "status", status, at)
    }

    /// `ue_id` got a context here, or lost it: the UE's change, then the cell's.
    pub fn ue(&mut self, ue_id: i32, present: bool, at: At) -> Vec<Change> {
        let changed = if present {
            self.present.insert(ue_id)
        } else {
            self.present.remove(&ue_id)
        };
        if !changed {
            return Vec::new();
        }
        let ue = self.record_membership(ue_id, present, at);
        ue.into_iter().chain(self.record_ues(at)).collect()
    }

    fn record_membership(&mut self, ue_id: i32, present: bool, at: At) -> Option<Change> {
        let value = if present { "present" } else { "absent" };
        self.record(
            &format!("ue-{ue_id}"),
            ChangeKind::Membership,
            "membership",
            value.into(),
            at,
        )
    }

    fn record_ues(&mut self, at: At) -> Option<Change> {
        let (cell, ues) = (self.cell.clone(), self.present.len());
        self.record(&cell, ChangeKind::Membership, "ues", ues.to_string(), at)
    }

    /// The subject, new or not, marked as observed at `at`.
    fn observe(&mut self, subject: &str, at: At) -> &mut Subject {
        if !self.subjects.contains_key(subject) && self.subjects.len() >= self.limits.subjects {
            let oldest = self
                .subjects
                .iter()
                .min_by_key(|(_, s)| s.observed.mono_ms)
                .map(|(name, _)| name.clone());
            if let Some(gone) = oldest.and_then(|name| self.subjects.remove(&name)) {
                self.dropped += gone.changes.len() as u64;
            }
        }
        let entry = self
            .subjects
            .entry(subject.to_string())
            .or_insert_with(|| Subject {
                observed: at,
                current: BTreeMap::new(),
                changes: VecDeque::new(),
                dropped_until: None,
            });
        entry.observed = at;
        entry
    }

    /// Record `subject`'s `key` as `new`, if that is a change.
    fn record(
        &mut self,
        subject: &str,
        kind: ChangeKind,
        key: &'static str,
        new: String,
        at: At,
    ) -> Option<Change> {
        if !self.is_recording() {
            return None;
        }
        let (seq, limit) = (self.last_seq + 1, self.limits.per_subject);
        let entry = self.observe(subject, at);
        if entry.current.get(key) == Some(&new) {
            return None;
        }
        let change = Change {
            seq,
            at,
            subject: subject.to_string(),
            kind,
            key,
            old: entry.current.insert(key, new.clone()),
            new,
        };
        entry.changes.push_back(change.clone());
        let mut dropped = 0;
        while entry.changes.len() > limit {
            entry.dropped_until = entry.changes.pop_front().map(|c| c.at);
            dropped += 1;
        }
        self.last_seq = seq;
        self.dropped += dropped;
        Some(change)
    }

    /// The state of `subject` at `then`.
    pub fn state_at(&self, subject: &str, then: Instant) -> StateAt {
        let Some(entry) = self.subjects.get(subject) else {
            return StateAt::NoSuchSubject;
        };
        let recording = self
            .recordings
            .iter()
            .rfind(|r| then.includes(r.from))
            .filter(|r| r.to.is_none_or(|to| !then.includes(to)));
        let Some(recording) = recording else {
            return StateAt::NotRecorded;
        };
        let within = |c: &&Change| {
            c.at.mono_ms >= recording.from.mono_ms
                && recording.to.is_none_or(|to| c.at.mono_ms <= to.mono_ms)
        };
        let dropped_since = entry.dropped_until.is_some_and(|at| !then.includes(at));
        let keys: BTreeSet<&'static str> = entry
            .changes
            .iter()
            .map(|c| c.key)
            .chain(entry.current.keys().copied())
            .collect();
        let value = |key: &'static str| {
            let of_key = || entry.changes.iter().filter(within).filter(|c| c.key == key);
            if let Some(last) = of_key().rfind(|c| then.includes(c.at)) {
                return Some(last.new.clone());
            }
            if dropped_since {
                // One of the dropped changes may have come after `then`.
                return None;
            }
            match of_key().next() {
                Some(next) => next.old.clone(),
                None if recording.to.is_none() => entry.current.get(key).cloned(),
                None => None,
            }
        };
        StateAt::Values(keys.into_iter().map(|k| (k, value(k))).collect())
    }

    /// The changes kept, oldest first, that `wanted` takes.
    pub fn changes(&self, wanted: impl Fn(&Change) -> bool) -> Vec<&Change> {
        let mut changes: Vec<&Change> = self
            .subjects
            .values()
            .flat_map(|s| &s.changes)
            .filter(|c| wanted(c))
            .collect();
        changes.sort_unstable_by_key(|c| c.seq);
        changes
    }

    /// The changes `wanted` takes as `class` may read them, oldest first, each
    /// with its time. A third party gets the congestion of the live cells, by
    /// area, and no numbers: a gap would tell it of the other changes.
    ///
    /// `wanted` is given a change and the name `class` knows its subject by. For
    /// a third party that is the area, so that asking for a cell, a UE or an NF
    /// is answered like asking for something that is not there.
    pub fn lines(
        &self,
        class: Consumer,
        live: &LiveStore,
        wanted: impl Fn(&str, &Change) -> bool,
    ) -> Vec<(At, String)> {
        if class == Consumer::Internal {
            return self
                .changes(|c| wanted(&c.subject, c))
                .into_iter()
                .map(|c| (c.at, c.to_string()))
                .collect();
        }
        self.changes(|c| c.kind == ChangeKind::Level)
            .into_iter()
            .filter_map(|c| {
                let (area, _) = live.areas().find(|(_, f)| f.subject == c.subject)?;
                let area = format!("area-{area}");
                if !wanted(&area, c) {
                    return None;
                }
                let line = format!(
                    "{area} {} {}->{} at={}",
                    c.key,
                    c.old.as_deref().unwrap_or("none"),
                    c.new,
                    rfc3339_millis(c.at.wall_ms)
                );
                Some((c.at, line))
            })
            .collect()
    }

    /// The state of `subject` now, from the live facts alone: what can be said
    /// without a history. `None` when there is no such entity now.
    pub fn state_now(
        &self,
        live: &LiveStore,
        subject: &str,
    ) -> Option<BTreeMap<&'static str, String>> {
        if let Some(cell) = live.get(FactKind::CellLoad, subject) {
            let level = cell
                .attr("throughput_mbps")
                .and_then(|t| t.parse().ok())
                .map(congestion_level);
            let ues = ("ues", self.present.len().to_string());
            return Some(
                level
                    .map(|l| ("congestion", l.to_string()))
                    .into_iter()
                    .chain([ues])
                    .collect(),
            );
        }
        if let Some(nf) = live.get(FactKind::NfInstance, subject) {
            return Some(BTreeMap::from([("status", nf_status(nf.is_live()).into())]));
        }
        let ue = subject.strip_prefix("ue-")?.parse().ok()?;
        self.present
            .contains(&ue)
            .then(|| BTreeMap::from([("membership", "present".to_string())]))
    }

    /// When the recording under way began, or `None` while there is none.
    pub fn recording_since(&self) -> Option<At> {
        self.recordings
            .back()
            .filter(|r| r.to.is_none())
            .map(|r| r.from)
    }

    /// The last change's number, 0 before the first.
    pub fn last_seq(&self) -> u64 {
        self.last_seq
    }

    /// Changes no longer kept.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// How often the congestion level went from one level to another. The first
    /// level of a recording is not counted, a change no longer kept is.
    pub fn level_changes(&self) -> u64 {
        self.level_changes
    }
}

fn nf_status(live: bool) -> &'static str {
    if live {
        "live"
    } else {
        "expired"
    }
}

#[cfg(test)]
mod tests;
