use super::super::history::Limits;
use super::super::route::At;
use super::super::{Domain, Fact};
use super::*;

const T0: u64 = 1_800_000_000_000;
const NOW: u64 = T0 + 10_000;

fn at(ms: u64) -> At {
    At {
        wall_ms: T0 + ms,
        mono_ms: ms,
    }
}

struct Run {
    live: LiveStore,
    history: History,
    route: RouteStore,
}

impl Run {
    /// A run in which every source has something: two NFs of which one expired,
    /// the cell's load, changes, and one handover.
    fn new() -> Self {
        let mut live = LiveStore::new(T0);
        for (nf, ms) in [("nf-a", 1_000), ("nf-b", 2_000)] {
            live.upsert(
                Fact::new(Domain::Sba, FactKind::NfInstance, "nrf", nf, T0 + ms)
                    .with("nfType", "BSF"),
            );
        }
        let present = BTreeSet::from(["nf-b".to_string()]);
        live.expire_missing(FactKind::NfInstance, "nrf", &present, T0 + 3_000);
        live.upsert(
            Fact::new(
                Domain::Ran,
                FactKind::CellLoad,
                "gnb-rls",
                "cell-16",
                T0 + 9_000,
            )
            .with("connected_ues", 1)
            .with("throughput_mbps", "1.500"),
        );
        live.upsert(Fact::new(
            Domain::Ran,
            FactKind::UeRadio,
            "gnb-rls",
            "ue-1",
            T0 + 9_000,
        ));

        let mut history = History::new("cell-16", Limits::default());
        history.set_recording(true, at(0));
        history.cell_load(0.0, at(500));
        history.nf("nf-a", true, at(1_000));
        history.ue(1, true, at(1_500));
        for ms in [2_000, 2_500] {
            history.cell_load(1.5, at(ms));
        }

        let mut route = RouteStore::new(0x10, 10_000);
        route.heartbeat(7, 1, 70.0, -70, at(4_000));
        route.a3_report(1, -70, &[(32, -50)], at(4_100));
        route.handover_command(1, 0x20, 32, at(4_200));
        assert!(route.released(1, true, true, at(6_200)).unwrap().is_ok());
        Self {
            live,
            history,
            route,
        }
    }

    fn knowledge(&self) -> Knowledge<'_> {
        Knowledge {
            live: &self.live,
            history: &self.history,
            route: &self.route,
            boundary_off: None,
            tees_dropped: 0,
        }
    }
}

fn grant(consumer: &str, class: Consumer, sources: &[Source]) -> Grant {
    Grant {
        consumer: consumer.to_string(),
        class,
        sources: sources.iter().copied().collect(),
    }
}

/// `agent-a` reads everything, `agent-b` is a third party, `agent-c` was granted
/// nothing.
fn catalogue() -> Catalogue {
    Catalogue::new([
        grant("agent-a", Consumer::Internal, &Source::ALL),
        grant(
            "agent-b",
            Consumer::External,
            &[Source::RanLoad, Source::NetworkChanges],
        ),
        grant("agent-c", Consumer::Internal, &[]),
    ])
    .unwrap()
}

fn text(consumer: &str, source: &str) -> Vec<String> {
    let run = Run::new();
    let r = catalogue()
        .retrieve(consumer, source, 1_000, run.knowledge(), NOW)
        .unwrap();
    assert_eq!(r.entries + 1, r.text.lines().count());
    r.text.lines().map(str::to_string).collect()
}

#[test]
fn a_source_gives_only_its_own_kind_the_newest_first() {
    assert_eq!(
        text("agent-a", "nrf-profiles"),
        [
            "NKEF retrieval consumer=agent-a source=nrf-profiles entries=2 tokens=19/1000",
            "fact domain=sba producer=nrf subject=nf-b age=8s nfType=BSF",
            "fact domain=sba producer=nrf subject=nf-a age=9s nfType=BSF \
             expired_at=2027-01-15T08:00:03Z",
        ]
    );
    let load = text("agent-a", "ran-load");
    assert_eq!(load.len(), 2);
    assert!(load[1].starts_with("fact domain=ran producer=gnb-rls subject=cell-16 "));
    let changes = text("agent-a", "network-changes");
    assert_eq!(changes.len(), 7);
    assert!(changes[1].starts_with("change seq=6 subject=cell-16 kind=level congestion Low->"));
    let boundary = text("agent-a", "handover-boundary");
    assert_eq!(boundary.len(), 2);
    assert!(boundary[1].starts_with("HandoverBoundary ue=1 x=70.000 "));
}

#[test]
fn a_third_party_sees_levels_per_area_and_nothing_else() {
    assert_eq!(
        text("agent-b", "ran-load")[1..],
        ["area-1 congestion=Medium age=1s"]
    );
    assert_eq!(
        text("agent-b", "network-changes")[1..],
        [
            "area-1 congestion Low->Medium at=2027-01-15T08:00:02.500Z",
            "area-1 congestion none->Low at=2027-01-15T08:00:00.500Z",
        ]
    );
}

/// A cell nobody reports any more is not an area a third party can ask about.
#[test]
fn a_third_party_sees_no_expired_cell() {
    let mut run = Run::new();
    let gone = run
        .live
        .expire_missing(FactKind::CellLoad, "gnb-rls", &BTreeSet::new(), NOW);
    assert_eq!(gone, ["cell-16"]);
    for source in ["ran-load", "network-changes"] {
        let r = catalogue()
            .retrieve("agent-b", source, 1_000, run.knowledge(), NOW)
            .unwrap();
        assert_eq!(r.entries, 0, "{source}: {}", r.text);
    }
}

/// The words of the answer, counted again, are what it says it costs.
#[test]
fn no_answer_costs_more_than_its_budget() {
    let run = Run::new();
    let mut c = catalogue();
    for source in Source::ALL {
        let mut ask = |budget| {
            let r = c
                .retrieve("agent-a", source.as_str(), budget, run.knowledge(), NOW)
                .unwrap();
            assert_eq!(r.text.split_whitespace().count(), r.tokens);
            assert!(r.tokens <= budget, "{source:?} {budget}: {}", r.tokens);
            r
        };
        let full = ask(4_096);
        assert!(full.entries >= 1 && !full.truncated);
        let h = full.header_tokens;
        for budget in 0..=full.tokens + 1 {
            let r = ask(budget);
            match budget {
                b if b < h => assert_eq!((r.tokens, r.entries, r.truncated), (0, 0, true)),
                b if b == h || b == h + 1 => {
                    assert_eq!((r.tokens, r.entries, r.truncated), (h, 0, true));
                }
                b => assert_eq!(r.truncated, b < full.tokens, "{source:?} {b}"),
            }
        }
    }
}

#[test]
fn what_was_not_granted_is_denied_and_counted() {
    let run = Run::new();
    let mut c = catalogue();
    let mut ask = |consumer: &str, source: &str| {
        c.retrieve(consumer, source, 100, run.knowledge(), NOW)
            .map(|r| r.tokens as u64)
    };
    assert_eq!(
        ask("agent-b", "handover-boundary"),
        Err(Denied::Restriction)
    );
    assert_eq!(ask("agent-c", "ran-load"), Err(Denied::Restriction));
    assert_eq!(ask("agent-z", "ran-load"), Err(Denied::UnknownConsumer));
    assert_eq!(ask("agent-a", "ran"), Err(Denied::UnknownSource));
    let a = ask("agent-a", "ran-load").unwrap() + ask("agent-a", "ran-load").unwrap();
    let b = ask("agent-b", "ran-load").unwrap();

    let used = |retrievals, denials, tokens| Usage {
        retrievals,
        denials,
        tokens,
    };
    assert_eq!(
        c.usage().collect::<Vec<_>>(),
        [
            ("agent-a", Source::RanLoad, used(2, 0, a)),
            ("agent-b", Source::RanLoad, used(1, 0, b)),
            ("agent-b", Source::HandoverBoundary, used(0, 1, 0)),
            ("agent-c", Source::RanLoad, used(0, 1, 0)),
        ]
    );
    assert_eq!(c.unknown_denials(), 2);
}

#[test]
fn the_list_shows_a_consumer_its_own_sources() {
    let run = Run::new();
    let c = catalogue();
    let list = |consumer| c.sources(consumer, run.knowledge(), NOW);

    let all = list(None).unwrap();
    assert_eq!(all.len(), 4);
    assert!(all.iter().all(|s| s.last_refresh_ms.is_some()));
    let changes = &all[2];
    assert_eq!((changes.entries, changes.max_entry_tokens), (6, 7));
    assert_eq!(changes.last_refresh_ms, Some(T0 + 2_500));
    assert_eq!(
        changes.consumers.as_deref(),
        Some(&["agent-a".to_string(), "agent-b".to_string()][..])
    );

    let b = list(Some("agent-b")).unwrap();
    let names: Vec<&str> = b.iter().map(|s| s.source.as_str()).collect();
    assert_eq!(names, ["ran-load", "network-changes"]);
    assert_eq!(b[1].entries, 2, "as the third party would get them");
    assert!(b.iter().all(|s| s.consumers.is_none()));
    assert_eq!(list(Some("agent-c")).unwrap(), []);
    assert_eq!(list(Some("agent-z")), Err(Denied::UnknownConsumer));
}

#[test]
fn a_boundary_source_that_is_off_says_so_and_gives_nothing() {
    let run = Run::new();
    let from = Knowledge {
        boundary_off: Some("d441d-predictive-ho"),
        ..run.knowledge()
    };
    let mut c = catalogue();
    let list = c.sources(None, from, NOW).unwrap();
    let off: Vec<_> = list
        .iter()
        .map(|s| (s.off.as_deref(), s.entries > 0))
        .collect();
    assert_eq!(
        off,
        [
            (None, true),
            (None, true),
            (None, true),
            (Some("d441d-predictive-ho"), false)
        ]
    );
    let r = c.retrieve("agent-a", "handover-boundary", 100, from, NOW);
    assert_eq!(r.unwrap().entries, 0);
}

#[test]
fn a_bad_configuration_is_refused() {
    let build = |grants: Vec<Grant>| Catalogue::new(grants).unwrap_err();
    for name in ["", "Agent", "a b", "a_b", "é", &"a".repeat(33)] {
        assert_eq!(
            build(vec![grant(name, Consumer::Internal, &[])]),
            CatalogueError::BadName(name.to_string())
        );
    }
    let a = grant(&"a".repeat(32), Consumer::Internal, &[]);
    assert!(Catalogue::new([a.clone()]).is_ok());
    assert_eq!(
        build(vec![a.clone(), a]),
        CatalogueError::Duplicate("a".repeat(32))
    );
    for source in [Source::NrfProfiles, Source::HandoverBoundary] {
        let e = build(vec![grant("x", Consumer::External, &[source])]);
        assert!(e.to_string().contains(source.as_str()), "{e}");
    }
    let many = |n: usize| (0..n).map(|i| grant(&format!("a{i}"), Consumer::Internal, &[]));
    assert!(Catalogue::new(many(MAX_CONSUMERS)).is_ok());
    assert_eq!(
        build(many(MAX_CONSUMERS + 1).collect()),
        CatalogueError::TooMany(17)
    );
}

#[test]
fn a_retrieval_is_logged_with_its_numbers() {
    let run = Run::new();
    let mut c = catalogue();
    let r = c
        .retrieve("agent-b", "ran-load", 64, run.knowledge(), NOW)
        .unwrap();
    assert_eq!(
        r.to_string(),
        "retrieval consumer=agent-b source=ran-load outcome=ok entries=1 truncated=false \
         header_tokens=6 estimated_tokens=9 budget=64"
    );
    for s in Source::ALL {
        assert_eq!(Source::parse(s.as_str()), Some(s));
        assert_eq!(serde_json::to_value(s).unwrap(), s.as_str());
    }
}

/// `nr-cli` reads 8192 bytes. A longer answer would lose words on the way, and
/// the consumer would count fewer tokens than it was charged.
#[test]
fn an_answer_fits_the_reply_whatever_the_budget() {
    let mut run = Run::new();
    for i in 0..200 {
        run.live.upsert(
            Fact::new(
                Domain::Sba,
                FactKind::NfInstance,
                "nrf",
                format!("nf-{i:036}"),
                T0,
            )
            .with("nfType", "UPF"),
        );
    }
    let a = catalogue()
        .retrieve("agent-a", "nrf-profiles", 1_000_000, run.knowledge(), NOW)
        .unwrap();
    assert!(a.truncated && a.entries > 20, "{a}");
    assert!(a.text.len() <= MAX_ANSWER_BYTES, "{}", a.text.len());
    assert!(a.text.len() > MAX_ANSWER_BYTES - 2 * HEADER_BYTES);
    assert_eq!(token_cost(&a.text), a.tokens);
    assert_eq!(a.text.lines().count(), a.entries + 1);
}

#[test]
fn an_answer_says_that_messages_were_lost() {
    let run = Run::new();
    let mut c = catalogue();
    for source in Source::ALL {
        let name = source.as_str();
        let whole = c
            .retrieve("agent-a", name, 1_000, run.knowledge(), NOW)
            .unwrap();
        assert!(!whole.text.contains("tees_dropped"), "{}", whole.text);

        let from = Knowledge {
            tees_dropped: 3,
            ..run.knowledge()
        };
        let r = c.retrieve("agent-a", name, 1_000, from, NOW).unwrap();
        if source == Source::NrfProfiles {
            assert_eq!(r, whole);
            continue;
        }
        let head = r.text.lines().next().unwrap();
        assert!(
            head.contains(&format!(" entries={} tees_dropped=3 tokens=", r.entries)),
            "{head}"
        );
        // It is paid for as the rest is.
        assert_eq!(r.tokens, whole.tokens + 1);
        assert_eq!(r.text.split_whitespace().count(), r.tokens);
        assert_eq!(r.header_tokens, whole.header_tokens + 1);
        let least = c
            .retrieve("agent-a", name, r.header_tokens, from, NOW)
            .unwrap();
        assert_eq!((least.entries, least.tokens), (0, r.header_tokens));
        let none = c
            .retrieve("agent-a", name, r.header_tokens - 1, from, NOW)
            .unwrap();
        assert!(none.text.is_empty());
    }
    // A third party is told as well.
    let from = Knowledge {
        tees_dropped: 3,
        ..run.knowledge()
    };
    let r = c.retrieve("agent-b", "ran-load", 1_000, from, NOW).unwrap();
    assert!(r.text.contains(" tees_dropped=3 "), "{}", r.text);
}
