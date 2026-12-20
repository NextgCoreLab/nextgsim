//! Demo D442S (nextgsim#451 S2): the gNB's side of senfd's SEN2 `HINT`.
//!
//! A `HINT` (nextgcore `docs/sen2-v0.md` §5.4) names a tracked object, the
//! detections of one of this SenE's own reports the tracker assigned to it
//! (`reportSeq`, `detectionIds`), the SenE it is about to be nearest to
//! (`nextSenE`), when (`crossingInMs`, from senfd's send time) and senfd's
//! rolling validation verdict. It names no UE: the gNB links the detections to
//! a UE itself, through [`LinkMap`], and only to a UE that consents.
//!
//! [`parse`] checks the members §5.4 pins and nothing else, so a newer senfd's
//! extra member is ignored. [`decide`] then runs the checks in a fixed order,
//! the first failure naming the refusal: the link (`unknown_detection`,
//! `unlinked`, `ambiguous_link`), the verdict (`validation_not_pass`), the
//! target (`unknown_nci`), the hold-off (`duplicate_in_holdoff`), and the time
//! (beyond [`LEAD_MS`]: waiting; before [`LATE_CAP_MS`]: `too_late`).

use std::collections::{BTreeSet, VecDeque};

use nextgsim_common::config::HandoverNeighbourConfig;
use serde_json::{Map, Value};
use tokio::time::Instant;

use crate::sensing_hints::{
    Refusal, SensingHints, LATE_CAP_MS, LEAD_MS, LINK_TTL, MAX_LINKED_REPORTS,
};

/// The low 36 bits: an NR Cell Identity.
const NCI_MASK: u64 = 0xF_FFFF_FFFF;

/// The most `detectionIds` a HINT may carry (a report's most detections).
pub const MAX_DETECTION_IDS: usize = 64;

/// The fewest matched epochs a PASS rests on (sen2/v0 §5.4).
pub const MIN_PASS_N: u64 = 20;

/// senfd's rolling validation verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Validation {
    /// Both binomial floors held.
    Pass,
    /// A floor failed.
    Fail,
    /// Too few matched epochs.
    Unknown,
}

impl Validation {
    /// As on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Unknown => "UNKNOWN",
        }
    }
}

/// A HINT whose members are what §5.4 allows.
#[derive(Debug, Clone, PartialEq)]
pub struct Hint {
    /// senfd's Object Id, a decimal u64 of at least 1, kept as the string.
    pub object_id: String,
    /// The `seq` of this SenE's report `detection_ids` index into.
    pub report_seq: u64,
    /// 1-64 detections of that report.
    pub detection_ids: Vec<u32>,
    /// The next SenE's `seneId`.
    pub next_sene_id: String,
    /// The next SenE's NCI.
    pub next_nci: u64,
    /// When the nearest SenE changes, ms after senfd sent the response.
    pub crossing_in_ms: i64,
    /// The verdict.
    pub validation: Validation,
    /// The matched epochs it rests on, 0-30.
    pub validation_n: u64,
}

/// `objectId` as received, for a log line even when the HINT is malformed.
pub fn object_id_of(body: &Map<String, Value>) -> String {
    match body.get("objectId") {
        Some(Value::String(s)) if s.len() <= 20 && s.bytes().all(|b| b.is_ascii_digit()) => {
            s.clone()
        }
        _ => "?".to_string(),
    }
}

fn malformed(what: impl Into<String>) -> (Refusal, String) {
    (Refusal::Malformed, what.into())
}

fn number(body: &Map<String, Value>, key: &str) -> Result<f64, (Refusal, String)> {
    body.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| malformed(format!("{key} must be a finite number")))
}

/// Check a HINT's members against sen2/v0 §5.4.
///
/// # Errors
///
/// The refusal (`malformed`, `crossing_out_of_range` or `unknown_validation`)
/// and the member at fault.
pub fn parse(body: &Map<String, Value>) -> Result<Hint, (Refusal, String)> {
    let object_id = match body.get("objectId") {
        Some(Value::String(s))
            if !s.is_empty()
                && s.bytes().all(|b| b.is_ascii_digit())
                && !s.starts_with('0')
                && s.parse::<u64>().is_ok() =>
        {
            s.clone()
        }
        Some(Value::String(_)) => {
            return Err(malformed(
                "objectId must be a decimal u64 of at least 1, with no sign or leading zero",
            ))
        }
        Some(_) => return Err(malformed("objectId must be a string, not a number")),
        None => return Err(malformed("objectId is missing")),
    };
    let report_seq = body
        .get("reportSeq")
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed("reportSeq must be an unsigned integer"))?;
    let ids = body
        .get("detectionIds")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("detectionIds must be an array"))?;
    if ids.is_empty() || ids.len() > MAX_DETECTION_IDS {
        return Err(malformed(format!(
            "detectionIds has {} entries, not 1-{MAX_DETECTION_IDS}",
            ids.len()
        )));
    }
    let detection_ids = ids
        .iter()
        .map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect::<Option<Vec<u32>>>()
        .ok_or_else(|| malformed("detectionIds must hold unsigned 32-bit integers"))?;
    let next = body
        .get("nextSenE")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("nextSenE must be an object"))?;
    let next_sene_id = next
        .get("seneId")
        .and_then(Value::as_str)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
        .ok_or_else(|| malformed("nextSenE.seneId must be 1-64 characters of [A-Za-z0-9._-]"))?
        .to_string();
    let next_nci = next
        .get("nci")
        .and_then(Value::as_str)
        .filter(|s| s.len() == 9 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .and_then(|s| u64::from_str_radix(s, 16).ok())
        .ok_or_else(|| malformed("nextSenE.nci must be 9 hex digits"))?;
    let crossing_in_ms = body
        .get("crossingInMs")
        .and_then(Value::as_i64)
        .ok_or_else(|| malformed("crossingInMs must be an integer"))?;
    if !(-1_000..=3_000).contains(&crossing_in_ms) {
        return Err((
            Refusal::CrossingOutOfRange,
            format!("crossingInMs {crossing_in_ms} is outside [-1000, 3000]"),
        ));
    }
    let p = body
        .get("predictedPositionEnuM")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("predictedPositionEnuM must be an object"))?;
    for k in ["e", "n", "u"] {
        number(p, k)
            .map_err(|_| malformed(format!("predictedPositionEnuM.{k} must be a finite number")))?;
    }
    if number(body, "unc95M")? < 0.0 {
        return Err(malformed("unc95M must be at least 0"));
    }
    let validation = match body.get("validation") {
        Some(Value::String(s)) => match s.as_str() {
            "PASS" => Validation::Pass,
            "FAIL" => Validation::Fail,
            "UNKNOWN" => Validation::Unknown,
            other => {
                return Err((
                    Refusal::UnknownValidation,
                    format!("validation {other:?} is not PASS, FAIL or UNKNOWN"),
                ))
            }
        },
        _ => return Err(malformed("validation must be a string")),
    };
    let validation_n = body
        .get("validationN")
        .and_then(Value::as_u64)
        .filter(|n| *n <= 30)
        .ok_or_else(|| malformed("validationN must be an integer in 0-30"))?;
    if validation == Validation::Pass && validation_n < MIN_PASS_N {
        return Err(malformed(format!(
            "validation PASS rests on validationN {validation_n} < {MIN_PASS_N}"
        )));
    }
    Ok(Hint {
        object_id,
        report_seq,
        detection_ids,
        next_sene_id,
        next_nci,
        crossing_in_ms,
        validation,
        validation_n,
    })
}

/// The UE each detection of this SenE's recent reports links to: for report
/// `seq`, entry `detectionId` is `Some(ue)` when the detection is of a scene
/// point whose Echoes came from that UE and the UE was linkable when the
/// report was made. Kept for [`LINK_TTL`] and at most [`MAX_LINKED_REPORTS`]
/// reports, and cleared at every setup, because `seq` starts again at 0.
#[derive(Debug, Default)]
pub struct LinkMap {
    reports: VecDeque<(u64, Instant, Vec<Option<i32>>)>,
}

impl LinkMap {
    /// Forget every report (a new setup).
    pub fn clear(&mut self) {
        self.reports.clear();
    }

    /// How many reports are kept.
    pub fn len(&self) -> usize {
        self.reports.len()
    }

    /// Whether none is.
    pub fn is_empty(&self) -> bool {
        self.reports.is_empty()
    }

    fn prune(&mut self, now: Instant) {
        while self
            .reports
            .front()
            .is_some_and(|(_, t, _)| now.duration_since(*t) > LINK_TTL)
        {
            self.reports.pop_front();
        }
    }

    /// Keep report `seq`'s links, made at `now`. Returns how many reports the
    /// bound evicted before their TTL.
    pub fn record(&mut self, seq: u64, links: Vec<Option<i32>>, now: Instant) -> u64 {
        self.prune(now);
        self.reports.push_back((seq, now, links));
        let mut evicted = 0;
        while self.reports.len() > MAX_LINKED_REPORTS {
            self.reports.pop_front();
            evicted += 1;
        }
        evicted
    }

    /// The one UE detections `ids` of report `seq` link to, among those still
    /// `linkable`.
    ///
    /// # Errors
    ///
    /// `unknown_detection` when the report is not kept or an id is past its
    /// detections; `unlinked` when none links to a linkable UE;
    /// `ambiguous_link` when they link to two or more.
    pub fn link(
        &self,
        seq: u64,
        ids: &[u32],
        now: Instant,
        linkable: impl Fn(i32) -> bool,
    ) -> Result<i32, Refusal> {
        let Some((_, _, links)) = self
            .reports
            .iter()
            .rev()
            .find(|(s, t, _)| *s == seq && now.duration_since(*t) <= LINK_TTL)
        else {
            return Err(Refusal::UnknownDetection);
        };
        let mut ues = BTreeSet::new();
        for id in ids {
            match links.get(*id as usize) {
                None => return Err(Refusal::UnknownDetection),
                Some(Some(ue)) if linkable(*ue) => {
                    ues.insert(*ue);
                }
                Some(_) => {}
            }
        }
        let mut it = ues.into_iter();
        match (it.next(), it.next()) {
            (None, _) => Err(Refusal::Unlinked),
            (Some(ue), None) => Ok(ue),
            (Some(_), Some(_)) => Err(Refusal::AmbiguousLink),
        }
    }
}

/// What [`decide`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Not to be acted on.
    Refused {
        /// The UE, when the link held.
        ue: Option<i32>,
        /// The target cell, when the NCI matched.
        cell: Option<i32>,
        /// Why.
        why: Refusal,
    },
    /// Everything holds, but the crossing is beyond [`LEAD_MS`].
    Waiting {
        /// The UE.
        ue: i32,
        /// The target cell.
        cell: i32,
    },
    /// Hand `ue` over to `cell` (or, in mode `observe`, say it would).
    Go {
        /// The UE.
        ue: i32,
        /// The target cell.
        cell: i32,
    },
}

/// Decide what to do with `hint` (see the module docs for the order).
pub fn decide(
    hint: &Hint,
    links: &LinkMap,
    hints: &SensingHints,
    neighbours: &[HandoverNeighbourConfig],
    now: Instant,
) -> Verdict {
    let ue = match links.link(hint.report_seq, &hint.detection_ids, now, |u| {
        hints.is_linkable(u)
    }) {
        Ok(ue) => ue,
        Err(why) => {
            return Verdict::Refused {
                ue: None,
                cell: None,
                why,
            }
        }
    };
    let refused = |cell, why| Verdict::Refused {
        ue: Some(ue),
        cell,
        why,
    };
    if hint.validation != Validation::Pass {
        return refused(None, Refusal::ValidationNotPass);
    }
    let Some(n) = neighbours
        .iter()
        .find(|n| n.nci & NCI_MASK == hint.next_nci & NCI_MASK)
    else {
        return refused(None, Refusal::UnknownNci);
    };
    // The truncation is execute_handover's own: a target cell is the NCI's
    // low 32 bits as an i32, which a neighbour lookup compares the same way.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let cell = (n.nci & NCI_MASK) as i32;
    if hints.holdoff(ue, now).is_some() {
        return refused(Some(cell), Refusal::DuplicateInHoldoff);
    }
    if hint.crossing_in_ms > LEAD_MS {
        return Verdict::Waiting { ue, cell };
    }
    if hint.crossing_in_ms < LATE_CAP_MS {
        return refused(Some(cell), Refusal::TooLate);
    }
    Verdict::Go { ue, cell }
}

#[cfg(test)]
#[path = "hint_tests.rs"]
mod tests;
