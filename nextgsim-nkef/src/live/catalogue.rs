//! Which knowledge sources there are, retrieval from one of them within a token
//! budget, and what each consumer used (nextgsim#491).
//!
//! This follows the steps of TR 22.870 §6.13.3, a study's use case: a consumer
//! looks at the described sources, names one and the most data it wants, and the
//! retrieval is counted. The sources are what this gNB learned during the run:
//!
//! | source | from |
//! |---|---|
//! | `nrf-profiles` | the NRF's answers to discovery |
//! | `ran-load` | this cell's measured load |
//! | `network-changes` | the [`History`] of this gNB |
//! | `handover-boundary` | the [`RouteStore`]'s boundary facts |
//!
//! The last two are derived here from observed events; they are not NWDAF
//! analytics (TS 23.288).
//!
//! - **Closed by default.** A consumer reads only the sources it was granted, and
//!   an external one can be granted only what shows neither an identity nor a
//!   location (TS 23.502 §4.15.7): the load and the changes, as levels per area.
//! - **A consumer's name is its own claim.** Nothing authenticates it here.
//! - **The budget is a hard cap** on the whole answer, header included.
//! - **An answer says when something may be missing.** Its first line has
//!   `tees_dropped=<n>` once a message to NKEF was lost, unless the source is the
//!   NRF's.
//! - **A retrieval reads what is stored.** It asks no network function anything.
//! - **Usage is counters.** This is not charging.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Serialize;

use super::history::History;
use super::route::RouteStore;
use super::{admit, answer_text, token_cost, Consumer, FactKind, LiveStore};

/// The most bytes an answer may hold: `nr-cli` reads a reply into 8192. An
/// answer cut there would cost fewer tokens than it says.
pub const MAX_ANSWER_BYTES: usize = 7 * 1024;

/// What an answer's first line may take of [`MAX_ANSWER_BYTES`].
const HEADER_BYTES: usize = 256;

/// Consumers a catalogue can have.
pub const MAX_CONSUMERS: usize = 16;

/// A knowledge source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Source {
    /// The NF instances the NRF lists.
    NrfProfiles,
    /// The cell's load.
    RanLoad,
    /// What changed.
    NetworkChanges,
    /// Where handovers happened on a UE's route.
    HandoverBoundary,
}

impl Source {
    /// Every source, in the order they are listed.
    pub const ALL: [Self; 4] = [
        Self::NrfProfiles,
        Self::RanLoad,
        Self::NetworkChanges,
        Self::HandoverBoundary,
    ];

    /// The name a consumer asks for it by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NrfProfiles => "nrf-profiles",
            Self::RanLoad => "ran-load",
            Self::NetworkChanges => "network-changes",
            Self::HandoverBoundary => "handover-boundary",
        }
    }

    /// Parse [`Self::as_str`]'s values.
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|x| x.as_str() == s)
    }

    /// How its content comes about: `static`, `dynamic` or `derived`.
    pub fn nature(self) -> &'static str {
        match self {
            Self::NrfProfiles => "static",
            Self::RanLoad => "dynamic",
            Self::NetworkChanges | Self::HandoverBoundary => "derived",
        }
    }

    /// Who produces it.
    pub fn owner(self) -> &'static str {
        match self {
            Self::NrfProfiles => "nrf",
            Self::RanLoad => "gnb-rls",
            Self::NetworkChanges | Self::HandoverBoundary => "gnb-nkef",
        }
    }

    /// What it holds, for a consumer choosing one.
    pub fn description(self) -> &'static str {
        match self {
            Self::NrfProfiles => "NF instances the NRF lists, and those it stopped listing",
            Self::RanLoad => "Load of this gNB's cell over the last window",
            Self::NetworkChanges => {
                "Changes of congestion, UE presence and NF status, newest first"
            }
            Self::HandoverBoundary => {
                "Where on its route a UE was handed over, and both levels there"
            }
        }
    }

    /// Whether the gNB's own tasks tell NKEF what it holds, or a part of it. They
    /// do not wait, so a message of theirs may be lost. The NRF's answers wait.
    fn told_by_the_gnb(self) -> bool {
        !matches!(self, Self::NrfProfiles)
    }

    /// Whether a third party may be granted it.
    fn may_be_external(self) -> bool {
        matches!(self, Self::RanLoad | Self::NetworkChanges)
    }
}

/// What one consumer may read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    /// The consumer's name: 1 to 32 of `a-z`, `0-9` and `-`.
    pub consumer: String,
    /// Internal or external.
    pub class: Consumer,
    /// The sources it may read.
    pub sources: BTreeSet<Source>,
}

/// A catalogue that cannot be built.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogueError {
    /// The name does not have the form a consumer's name has.
    #[error("consumer {0:?}: a name is 1 to 32 of a-z, 0-9 and '-'")]
    BadName(String),
    /// Two grants name the same consumer.
    #[error("consumer {0:?} is configured twice")]
    Duplicate(String),
    /// More than [`MAX_CONSUMERS`].
    #[error("{0} consumers are configured, at most {MAX_CONSUMERS} are allowed")]
    TooMany(usize),
    /// A third party was granted a source that shows identities or locations.
    #[error("external consumer {consumer:?} cannot be granted {source_name}")]
    NotForExternal {
        /// The consumer.
        consumer: String,
        /// The source.
        source_name: &'static str,
    },
}

/// Why a retrieval was denied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Denied {
    /// No such consumer is configured.
    UnknownConsumer,
    /// There is no such source.
    UnknownSource,
    /// The consumer was not granted the source.
    Restriction,
}

impl Denied {
    /// The reason as it is logged.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnknownConsumer => "unknown-consumer",
            Self::UnknownSource => "unknown-source",
            Self::Restriction => "restriction",
        }
    }
}

/// What the sources read from.
#[derive(Debug, Clone, Copy)]
pub struct Knowledge<'a> {
    /// The live facts.
    pub live: &'a LiveStore,
    /// The change history.
    pub history: &'a History,
    /// The route bins and boundaries.
    pub route: &'a RouteStore,
    /// Set when boundaries are not derived on this gNB: why.
    pub boundary_off: Option<&'a str>,
    /// Messages to NKEF that were lost, so that what it holds may lack something.
    pub tees_dropped: u64,
}

/// The answer to one retrieval.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Retrieval {
    /// Who asked.
    pub consumer: String,
    /// The source.
    pub source: Source,
    /// The header, then one line per entry; empty when the header does not fit.
    #[serde(skip)]
    pub text: String,
    /// Entries in it.
    pub entries: usize,
    /// Whether the source had more than fits.
    pub truncated: bool,
    /// What an answer without entries costs.
    pub header_tokens: usize,
    /// What this answer costs, never more than `budget`.
    pub tokens: usize,
    /// The most the consumer wanted.
    pub budget: usize,
}

impl fmt::Display for Retrieval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "retrieval consumer={} source={} outcome=ok entries={} truncated={} \
             header_tokens={} estimated_tokens={} budget={}",
            self.consumer,
            self.source.as_str(),
            self.entries,
            self.truncated,
            self.header_tokens,
            self.tokens,
            self.budget,
        )
    }
}

/// One consumer's use of one source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Usage {
    /// Retrievals answered.
    pub retrievals: u64,
    /// Retrievals denied.
    pub denials: u64,
    /// Tokens the answers cost.
    pub tokens: u64,
}

/// A source as a consumer sees it before asking.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SourceInfo {
    /// The source.
    pub source: Source,
    /// How its content comes about.
    pub nature: &'static str,
    /// Who produces it.
    pub owner: &'static str,
    /// What it holds.
    pub description: &'static str,
    /// The consumers granted it; not told to a consumer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub consumers: Option<Vec<String>>,
    /// Entries it has now.
    pub entries: usize,
    /// What its costliest entry costs now, for choosing a budget.
    pub max_entry_tokens: usize,
    /// When its content last changed or was confirmed, ms since the Unix epoch.
    pub last_refresh_ms: Option<u64>,
    /// Set when it gives nothing on this gNB: why.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub off: Option<String>,
}

/// The sources, the grants and the usage counters of one gNB. The default one
/// has no consumer, so it denies everyone.
#[derive(Debug, Clone, Default)]
pub struct Catalogue {
    grants: BTreeMap<String, Grant>,
    usage: BTreeMap<(String, Source), Usage>,
    /// Denials that name no known pair of consumer and source.
    unknown: u64,
}

impl Catalogue {
    /// A catalogue open to the consumers of `grants` only.
    pub fn new(grants: impl IntoIterator<Item = Grant>) -> Result<Self, CatalogueError> {
        let mut by_name = BTreeMap::new();
        for grant in grants {
            let name = grant.consumer.clone();
            if !is_name(&name) {
                return Err(CatalogueError::BadName(name));
            }
            if grant.class == Consumer::External {
                if let Some(s) = grant.sources.iter().find(|s| !s.may_be_external()) {
                    return Err(CatalogueError::NotForExternal {
                        consumer: name,
                        source_name: s.as_str(),
                    });
                }
            }
            if by_name.insert(name.clone(), grant).is_some() {
                return Err(CatalogueError::Duplicate(name));
            }
        }
        if by_name.len() > MAX_CONSUMERS {
            return Err(CatalogueError::TooMany(by_name.len()));
        }
        Ok(Self {
            grants: by_name,
            usage: BTreeMap::new(),
            unknown: 0,
        })
    }

    /// The sources `consumer` may read, or all of them when none is named.
    pub fn sources(
        &self,
        consumer: Option<&str>,
        from: Knowledge<'_>,
        now_ms: u64,
    ) -> Result<Vec<SourceInfo>, Denied> {
        let grant = match consumer {
            Some(name) => Some(self.grants.get(name).ok_or(Denied::UnknownConsumer)?),
            None => None,
        };
        let class = grant.map_or(Consumer::Internal, |g| g.class);
        Ok(Source::ALL
            .into_iter()
            .filter(|s| grant.is_none_or(|g| g.sources.contains(s)))
            .map(|source| {
                let (lines, last_refresh_ms) = content(source, class, from, now_ms);
                SourceInfo {
                    source,
                    nature: source.nature(),
                    owner: source.owner(),
                    description: source.description(),
                    consumers: grant.is_none().then(|| self.granted(source)),
                    entries: lines.len(),
                    max_entry_tokens: lines.iter().map(|l| token_cost(l)).max().unwrap_or(0),
                    last_refresh_ms,
                    off: off(source, from).map(str::to_string),
                }
            })
            .collect())
    }

    fn granted(&self, source: Source) -> Vec<String> {
        self.grants
            .values()
            .filter(|g| g.sources.contains(&source))
            .map(|g| g.consumer.clone())
            .collect()
    }

    /// Answer `consumer` from `source` within `budget` tokens, and count it. A
    /// denial is counted as well.
    pub fn retrieve(
        &mut self,
        consumer: &str,
        source: &str,
        budget: usize,
        from: Knowledge<'_>,
        now_ms: u64,
    ) -> Result<Retrieval, Denied> {
        let Some(grant) = self.grants.get(consumer) else {
            self.unknown += 1;
            return Err(Denied::UnknownConsumer);
        };
        let Some(source) = Source::parse(source) else {
            self.unknown += 1;
            return Err(Denied::UnknownSource);
        };
        let usage = self
            .usage
            .entry((grant.consumer.clone(), source))
            .or_default();
        if !grant.sources.contains(&source) {
            usage.denials += 1;
            return Err(Denied::Restriction);
        }
        let (lines, _) = content(source, grant.class, from, now_ms);
        let lost = match from.tees_dropped {
            n if n > 0 && source.told_by_the_gnb() => format!(" tees_dropped={n}"),
            _ => String::new(),
        };
        let header = |entries: usize| {
            format!(
                "NKEF retrieval consumer={consumer} source={} entries={entries}{lost}",
                source.as_str()
            )
        };
        // The count of entries is one word, whatever its value.
        let fits = admit(&header(0), &lines[..fit_bytes(&lines)], budget);
        let (entries, tokens) = fits.unwrap_or((0, 0));
        let answer = Retrieval {
            consumer: grant.consumer.clone(),
            source,
            text: match fits {
                Some(_) => answer_text(&header(entries), &lines[..entries], tokens, budget),
                None => String::new(),
            },
            entries,
            truncated: entries < lines.len(),
            header_tokens: token_cost(&header(0)) + 1,
            tokens,
            budget,
        };
        usage.retrievals += 1;
        usage.tokens += tokens as u64;
        Ok(answer)
    }

    /// What was used so far, by consumer and source; a pair never asked for is
    /// not listed.
    pub fn usage(&self) -> impl Iterator<Item = (&str, Source, Usage)> {
        self.usage.iter().map(|((c, s), u)| (c.as_str(), *s, *u))
    }

    /// Denials for a consumer or source there is none of.
    pub fn unknown_denials(&self) -> u64 {
        self.unknown
    }
}

/// How many of `lines`, from the first on, an answer has room for in bytes.
fn fit_bytes(lines: &[String]) -> usize {
    let mut left = MAX_ANSWER_BYTES - HEADER_BYTES;
    lines
        .iter()
        .take_while(|line| match left.checked_sub(line.len() + 1) {
            Some(rest) => {
                left = rest;
                true
            }
            None => false,
        })
        .count()
}

/// Whether `s` has the form of a consumer's name.
pub fn is_name(s: &str) -> bool {
    (1..=32).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn off<'a>(source: Source, from: Knowledge<'a>) -> Option<&'a str> {
    from.boundary_off
        .filter(|_| source == Source::HandoverBoundary)
}

/// The entries of `source` as `class` may see them, and when it was last
/// refreshed. The policy is applied here, before anything is counted or cut.
fn content(
    source: Source,
    class: Consumer,
    from: Knowledge<'_>,
    now_ms: u64,
) -> (Vec<String>, Option<u64>) {
    if off(source, from).is_some() || (class == Consumer::External && !source.may_be_external()) {
        return (Vec::new(), None);
    }
    let external = class == Consumer::External;
    match source {
        Source::NrfProfiles => facts(from.live, FactKind::NfInstance, now_ms),
        Source::RanLoad => {
            let (lines, last) = facts(from.live, FactKind::CellLoad, now_ms);
            let lines = if external {
                from.live.area_lines(now_ms)
            } else {
                lines
            };
            (lines, last)
        }
        Source::NetworkChanges => {
            let mut changes = from.history.lines(class, from.live, |_, _| true);
            changes.reverse();
            let last = changes.first().map(|(at, _)| at.wall_ms);
            (changes.into_iter().map(|(_, line)| line).collect(), last)
        }
        Source::HandoverBoundary => {
            let mut found: Vec<_> = from.route.boundaries().collect();
            found.reverse();
            let last = found.first().map(|b| b.observed_at_ms);
            (found.iter().map(ToString::to_string).collect(), last)
        }
    }
}

fn facts(live: &LiveStore, kind: FactKind, now_ms: u64) -> (Vec<String>, Option<u64>) {
    let facts = live.newest(kind);
    let last = facts.first().map(|f| f.observed_at_ms);
    (facts.iter().map(|f| f.render(now_ms)).collect(), last)
}

#[cfg(test)]
mod tests;
