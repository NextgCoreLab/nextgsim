//! The `nkef-*` commands of demo d447f-nkef-knowledge (nextgsim#491).

use nextgsim_nkef::live::history::{ChangeKind, Instant};
use nextgsim_nkef::live::parse_rfc3339_millis;
use nextgsim_nkef::live::route::At;
use nextgsim_nkef::live::Consumer;

/// The most a reply may hold: `nr-cli` reads into 8192 bytes.
pub const REPLY_MAX_BYTES: usize = 7 * 1024;

const CHANGES_USAGE: &str = "usage: nkef-changes [--since <n>ms|s|m] [--entity <name>] \
     [--kind level|status|membership] [--as internal|external] [--limit <n>]";
const AT_USAGE: &str = "usage: nkef-at <entity> --t -<n>ms|s|m or an RFC 3339 UTC time";

/// A question to the knowledge demo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ask {
    /// `nkef-changes`: what changed.
    Changes {
        /// Only the changes of the last so many milliseconds.
        since_ms: Option<u64>,
        /// Only this entity's.
        entity: Option<String>,
        /// Only this kind.
        kind: Option<ChangeKind>,
        /// Who asks.
        consumer: Consumer,
        /// At most so many, the newest.
        limit: usize,
    },
    /// `nkef-at`: the state of an entity at a past instant.
    StateAt {
        /// The entity.
        entity: String,
        /// The instant.
        then: Then,
    },
}

/// A past instant as it was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Then {
    /// So many milliseconds ago.
    Ago(u64),
    /// Milliseconds since the Unix epoch.
    Time(u64),
}

impl Then {
    /// The instant, asked at `now`, and its wall-clock time.
    pub fn at(self, now: At) -> (Instant, u64) {
        match self {
            Self::Ago(ms) => (
                // An instant before the start is before every record.
                now.mono_ms
                    .checked_sub(ms)
                    .map_or(Instant::Wall(0), Instant::Mono),
                now.wall_ms.saturating_sub(ms),
            ),
            Self::Time(ms) => (Instant::Wall(ms), ms),
        }
    }
}

/// Parse the command `word` with arguments `rest`; `None` when it is not one of
/// this demo's.
pub fn parse(word: &str, rest: &str) -> Option<Result<Ask, String>> {
    let words: Vec<&str> = rest.split_whitespace().collect();
    match word {
        "nkef-changes" => Some(parse_changes(&words)),
        "nkef-at" => Some(parse_at(&words)),
        _ => None,
    }
}

fn parse_changes(words: &[&str]) -> Result<Ask, String> {
    let (mut since_ms, mut entity, mut kind) = (None, None, None);
    let (mut consumer, mut limit) = (None, None);
    for pair in words.chunks(2) {
        let [flag, value] = pair else {
            return Err(CHANGES_USAGE.to_string());
        };
        let new = match *flag {
            "--since" => set(&mut since_ms, duration_ms(value)),
            "--entity" => set(&mut entity, is_entity(value).then(|| value.to_string())),
            "--kind" => set(&mut kind, ChangeKind::parse(value)),
            "--as" => set(&mut consumer, Consumer::parse(value)),
            "--limit" => set(&mut limit, value.parse().ok().filter(|n| *n > 0)),
            _ => false,
        };
        if !new {
            return Err(CHANGES_USAGE.to_string());
        }
    }
    Ok(Ask::Changes {
        since_ms,
        entity,
        kind,
        consumer: consumer.unwrap_or(Consumer::Internal),
        limit: limit.unwrap_or(usize::MAX),
    })
}

fn parse_at(words: &[&str]) -> Result<Ask, String> {
    let [entity, "--t", time] = words else {
        return Err(AT_USAGE.to_string());
    };
    let then = match time.strip_prefix('-') {
        Some(ago) => duration_ms(ago).map(Then::Ago),
        None => parse_rfc3339_millis(time).map(Then::Time),
    };
    then.filter(|_| is_entity(entity))
        .map(|then| Ask::StateAt {
            entity: (*entity).to_string(),
            then,
        })
        .ok_or_else(|| AT_USAGE.to_string())
}

/// Take `value` unless there is none or the option was given before.
fn set<T>(option: &mut Option<T>, value: Option<T>) -> bool {
    let new = option.is_none() && value.is_some();
    if new {
        *option = value;
    }
    new
}

/// `<n>ms`, `<n>s` or `<n>m` in milliseconds.
fn duration_ms(s: &str) -> Option<u64> {
    let digits = s.trim_end_matches(|c: char| !c.is_ascii_digit());
    let unit = match &s[digits.len()..] {
        "ms" => 1,
        "s" => 1_000,
        "m" => 60_000,
        _ => return None,
    };
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()?.checked_mul(unit)
}

/// The names of cells, UEs and NF instances.
fn is_entity(s: &str) -> bool {
    s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// How many of `lines`, counted from the last one, fit in a reply beside
/// `header_bytes`.
pub fn newest_that_fit(lines: &[String], header_bytes: usize) -> usize {
    let mut left = REPLY_MAX_BYTES.saturating_sub(header_bytes);
    lines
        .iter()
        .rev()
        .take_while(|line| match left.checked_sub(line.len() + 1) {
            Some(rest) => {
                left = rest;
                true
            }
            None => false,
        })
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn changes() -> Ask {
        Ask::Changes {
            since_ms: None,
            entity: None,
            kind: None,
            consumer: Consumer::Internal,
            limit: usize::MAX,
        }
    }

    #[test]
    fn the_commands_parse() {
        assert_eq!(parse("nkef-changes", ""), Some(Ok(changes())));
        assert_eq!(
            parse(
                "nkef-changes",
                "--limit 5 --since 90s --as external --kind level --entity cell-16"
            ),
            Some(Ok(Ask::Changes {
                since_ms: Some(90_000),
                entity: Some("cell-16".into()),
                kind: Some(ChangeKind::Level),
                consumer: Consumer::External,
                limit: 5,
            }))
        );
        for (time, then) in [
            ("-250ms", Then::Ago(250)),
            ("-2m", Then::Ago(120_000)),
            ("2027-01-15T08:00:00.037Z", Then::Time(1_800_000_000_037)),
        ] {
            let entity = "nf-3fa85f64-5717-4562-b3fc-2c963f66afa6".to_string();
            assert_eq!(
                parse("nkef-at", &format!("{entity} --t {time}")),
                Some(Ok(Ask::StateAt { entity, then }))
            );
        }
        for other in ["nkef-query", "nkef-status", "nkef", "ue-list"] {
            assert_eq!(parse(other, ""), None, "{other}");
        }
    }

    #[test]
    fn a_bad_argument_is_a_usage_error() {
        for args in [
            "--since",
            "--since 5",
            "--since s",
            "--since -5s",
            "--since +5s",
            "--since 1.5s",
            "--since 99999999999999999m",
            "--since 1s --since 2s",
            "--kind levels",
            "--as admin",
            "--limit 0",
            "--limit x",
            "--entity cell_16",
            "--json 1",
            "cell-16",
        ] {
            let r = parse("nkef-changes", args).unwrap();
            assert_eq!(r, Err(CHANGES_USAGE.to_string()), "{args}");
        }
        for args in [
            "",
            "cell-16",
            "cell-16 --t",
            "cell-16 --t 5s",
            "cell-16 --t -5",
            "cell-16 --t 2027-01-15",
            "cell/16 --t -5s",
            "cell-16 --t -5s x",
        ] {
            let r = parse("nkef-at", args).unwrap();
            assert_eq!(r, Err(AT_USAGE.to_string()), "{args}");
        }
    }

    #[test]
    fn an_instant_before_the_start_is_before_every_record() {
        let now = At {
            wall_ms: 1_800_000_000_000,
            mono_ms: 5_000,
        };
        let ago = |ms| Then::Ago(ms).at(now);
        assert_eq!(ago(5_000), (Instant::Mono(0), 1_799_999_995_000));
        assert_eq!(ago(5_001), (Instant::Wall(0), 1_799_999_994_999));
    }

    #[test]
    fn a_reply_keeps_the_newest_lines_that_fit() {
        let lines: Vec<String> = (0..100).map(|i| format!("{i:099}")).collect();
        // 100 bytes a line with its line break.
        assert_eq!(newest_that_fit(&lines, REPLY_MAX_BYTES - 300), 3);
        assert_eq!(newest_that_fit(&lines, REPLY_MAX_BYTES - 299), 2);
        assert_eq!(newest_that_fit(&lines, REPLY_MAX_BYTES + 1), 0);
        assert_eq!(newest_that_fit(&lines[..2], 0), 2);
    }
}
