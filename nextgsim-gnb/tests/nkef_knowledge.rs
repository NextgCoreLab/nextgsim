//! Demo d447f-nkef-knowledge in a gNB (nextgsim#491): the NGAP task's own UE
//! contexts, load windows and NRF answers become recorded changes, and the
//! `nkef-*` commands answer from them.
//!
//! In a process of its own, because the installed demo state is one per process
//! and D447A's tests in the library install D447A alone.
#![cfg(feature = "nkef-sba")]

use std::time::Duration;

use nextgsim_common::config::{GnbConfig, NkefConsumerConfig};
use nextgsim_common::OctetString;
use nextgsim_gnb::demo::{D447A_KEY, D447F_KEY};
use nextgsim_gnb::nkef::cli::{parse, REPLY_MAX_BYTES};
use nextgsim_gnb::nkef::{live, NkefTask};
use nextgsim_gnb::tasks::{NgapMessage, NkefMessage, Task, TaskHandle, TaskMessage};
use nextgsim_gnb::wiring::GnbWiring;
use nextgsim_nkef::live::{Domain, Fact, FactKind};
use tokio::sync::{mpsc, oneshot};

/// An NG SETUP RESPONSE of nextgcore's AMF (as in the NGAP task's own tests).
const CORE_NG_SETUP_RESPONSE: [u8; 55] = [
    0x20, 0x15, 0x00, 0x33, 0x00, 0x00, 0x04, 0x00, 0x01, 0x00, 0x0f, 0x06, 0x00, 0x6e, 0x65, 0x78,
    0x74, 0x67, 0x63, 0x6f, 0x72, 0x65, 0x2d, 0x61, 0x6d, 0x66, 0x00, 0x60, 0x00, 0x08, 0x00, 0x00,
    0x00, 0xf1, 0x10, 0x02, 0x00, 0x41, 0x00, 0x56, 0x40, 0x01, 0xff, 0x00, 0x50, 0x00, 0x08, 0x00,
    0x00, 0xf1, 0x10, 0x00, 0x00, 0x00, 0x08,
];

type Inbox<T> = mpsc::Receiver<TaskMessage<T>>;

/// Keep an inbox nobody reads open and empty.
fn drain<T: Send + 'static>(mut inbox: Inbox<T>) {
    tokio::spawn(async move { while inbox.recv().await.is_some() {} });
}

struct Gnb {
    ngap: TaskHandle<NgapMessage>,
    nkef: TaskHandle<NkefMessage>,
    base: nextgsim_gnb::tasks::GnbTaskBase,
}

impl Gnb {
    /// The NGAP and NKEF tasks of a gNB, with an AMF that answered NG Setup.
    async fn start(config: GnbConfig) -> Self {
        let mut wiring = GnbWiring::new(config, 256);
        let sixg = wiring.sixg.take().expect("6G receivers");
        let base = wiring.task_base();
        let core = wiring.core;
        drain(core.app_rx);
        drain(core.rrc_rx);
        drain(core.gtp_rx);
        drain(core.rls_rx);
        drain(core.sctp_rx);
        let mut nkef = NkefTask::new(base.clone());
        tokio::spawn(async move { nkef.run(sixg.nkef_rx).await });
        let mut ngap = nextgsim_gnb::ngap::NgapTask::new(base.clone());
        tokio::spawn(async move { ngap.run(core.ngap_rx).await });

        let gnb = Self {
            ngap: base.ngap_tx.clone(),
            nkef: base.sixg.as_ref().expect("handles").nkef_tx.clone(),
            base,
        };
        gnb.ngap(NgapMessage::SctpAssociationUp {
            client_id: 1,
            association_id: 100,
            in_streams: 8,
            out_streams: 8,
        })
        .await;
        gnb.ngap(NgapMessage::ReceiveNgapPdu {
            client_id: 1,
            stream: 0,
            pdu: OctetString::from_slice(&CORE_NG_SETUP_RESPONSE),
        })
        .await;
        gnb
    }

    async fn ngap(&self, message: NgapMessage) {
        self.ngap.send(message).await.unwrap();
    }

    /// A UE's first NAS message, which gives it a context.
    async fn attach(&self, ue_id: i32) {
        self.ngap(NgapMessage::InitialNasDelivery {
            ue_id,
            pdu: OctetString::from_slice(&[0x7e, 0x00, 0x41]),
            redcap: false,
            rrc_establishment_cause: 3,
            registered_amf: None,
            s_nssai_list: vec![],
        })
        .await;
    }

    /// Run a command the way `nr-cli`'s are run.
    async fn cli(&self, command: &str) -> Result<String, String> {
        let (word, rest) = command.split_once(' ').unwrap_or((command, ""));
        let ask = parse(word, rest).expect("one of the demo's commands")?;
        let (reply, answer) = oneshot::channel();
        self.nkef
            .send(NkefMessage::Knowledge { ask, reply })
            .await
            .unwrap();
        answer.await.unwrap()
    }

    /// `command`'s answer once it contains `wanted`.
    async fn wait_for(&self, command: &str, wanted: &str) -> String {
        for _ in 0..500 {
            let answer = self.cli(command).await.unwrap();
            if answer.contains(wanted) {
                return answer;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "no {wanted:?} in {command}: {:?}",
            self.cli(command).await.unwrap()
        );
    }

    async fn status(&self) -> String {
        let (reply, answer) = oneshot::channel();
        self.nkef.send(NkefMessage::Status { reply }).await.unwrap();
        answer.await.unwrap()
    }

    /// A load window at the RLS tee.
    fn load(&self, mbps: f32) {
        live::offer_cell_load(&self.base, 1, Some(mbps));
    }

    /// An answer of the NRF that lists these instances.
    async fn nrf(&self, listed: &[&str]) {
        let fact = |id: &&str| Fact::new(Domain::Sba, FactKind::NfInstance, "nrf", *id, 0);
        self.nkef
            .send(NkefMessage::NrfPoll {
                facts: listed.iter().map(fact).collect(),
                at_ms: 0,
            })
            .await
            .unwrap();
    }
}

/// The changes listed, without their number and time.
fn rows(answer: &str) -> Vec<String> {
    answer
        .lines()
        .skip(1)
        .map(|l| {
            l.split(' ')
                .filter(|w| !w.starts_with("seq=") && !w.starts_with("at="))
                .filter(|w| *w != "change")
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// Held by each test: they share the installed demo state.
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A gNB config with two consumers, and the demo state, both keys in `on`.
fn setup() -> (GnbConfig, &'static nextgsim_demo::DemoRuntime) {
    static DEMO: std::sync::OnceLock<&nextgsim_demo::DemoRuntime> = std::sync::OnceLock::new();
    let mut config = GnbConfig {
        nci: 0x10,
        nkef_enabled: true,
        ..GnbConfig::default()
    };
    config.nkef_live.max_budget_tokens = 500;
    let consumer = |name: &str, class: &str, sources: &[&str]| NkefConsumerConfig {
        name: name.into(),
        class: class.into(),
        sources: sources.iter().map(|s| (*s).to_string()).collect(),
    };
    config.nkef_live.consumers = vec![
        consumer(
            "agent-a",
            "internal",
            &[
                "nrf-profiles",
                "ran-load",
                "network-changes",
                "handover-boundary",
            ],
        ),
        consumer("agent-b", "external", &["ran-load"]),
    ];
    let demo = DEMO.get_or_init(|| install(&config));
    demo.set_mode(D447F_KEY, "on", "test").unwrap();
    (config, demo)
}

fn install(config: &GnbConfig) -> &'static nextgsim_demo::DemoRuntime {
    nextgsim_gnb::demo::init(
        &format!(
            "demo:\n  enabled: true\n  {D447A_KEY}:\n    enabled: true\n    mode: \"on\"\n  \
             {D447F_KEY}:\n    enabled: true\n    mode: \"on\"\n"
        ),
        config,
    )
    .unwrap()
}

/// A message lost at a full inbox is not made up for: `present` stays wrong, in
/// a later recording too. So no state is called complete any more.
#[tokio::test]
async fn an_answer_after_a_dropped_message_is_not_complete() {
    let _lock = ONE_AT_A_TIME.lock().await;
    let (config, demo) = setup();
    let mut wiring = GnbWiring::new(config, 3);
    let nkef_rx = wiring.sixg.take().expect("6G receivers").nkef_rx;
    let base = wiring.task_base();
    // Nobody reads yet: three fit, two are lost.
    live::offer_cell_load(&base, 1, Some(0.0));
    for ue in 1..=4 {
        live::offer_event(&base, ue, live::Event::UeCame);
    }
    let mut task = NkefTask::new(base.clone());
    tokio::spawn(async move { task.run(nkef_rx).await });
    let gnb = Gnb {
        ngap: base.ngap_tx.clone(),
        nkef: base.sixg.as_ref().expect("handles").nkef_tx.clone(),
        base,
    };

    for again in [false, true] {
        if again {
            demo.set_mode(D447F_KEY, "legacy", "test").unwrap();
            gnb.status().await;
            demo.set_mode(D447F_KEY, "on", "test").unwrap();
            gnb.load(0.0);
        }
        let state = gnb.cli("nkef-at cell-16 --t -0s").await.unwrap();
        assert!(
            state.ends_with(" complete=false tees_dropped=2 congestion=Low ues=2"),
            "{again}: {state}"
        );
        let changes = gnb.cli("nkef-changes").await.unwrap();
        assert!(changes.contains(" tees_dropped=2 truncated=false\n"));
    }
    // A consumer is told as well, unless the NRF is the source.
    for (consumer, source, told) in [
        ("agent-a", "ran-load", true),
        ("agent-a", "network-changes", true),
        ("agent-b", "ran-load", true),
        ("agent-a", "nrf-profiles", false),
    ] {
        let answer = gnb
            .cli(&format!(
                "nkef-retrieve --consumer {consumer} --source {source} --budget 500"
            ))
            .await
            .unwrap();
        let head = answer.lines().next().unwrap();
        assert_eq!(head.contains(" tees_dropped=2 tokens="), told, "{head}");
        assert_eq!(answer.split_whitespace().count(), number(head, "tokens"));
    }
    assert!(gnb.status().await.ends_with(" tees_dropped=2"));
}

#[tokio::test]
async fn a_gnb_tells_what_changed_and_what_was() {
    let _lock = ONE_AT_A_TIME.lock().await;
    let (config, demo) = setup();
    let gnb = Gnb::start(config).await;

    // Two UEs come, the cell gets busy, an NF goes, and the AMF is lost, which
    // releases both UEs.
    gnb.nrf(&["nf-a", "nf-b"]).await;
    gnb.load(0.01);
    gnb.attach(1).await;
    gnb.wait_for("nkef-changes", "ues 0->1").await;
    gnb.attach(2).await;
    gnb.wait_for("nkef-changes", "ues 1->2").await;
    gnb.load(1.0);
    gnb.load(1.0);
    gnb.nrf(&["nf-b"]).await;
    let busy = gnb.wait_for("nkef-changes", "live->expired").await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    gnb.ngap(NgapMessage::SctpAssociationDown { client_id: 1 })
        .await;
    let all = gnb.wait_for("nkef-changes", "ues 1->0").await;
    assert_eq!(
        rows(&busy),
        [
            "subject=cell-16 kind=membership ues none->0",
            "subject=nf-a kind=status status none->live",
            "subject=nf-b kind=status status none->live",
            "subject=cell-16 kind=level congestion none->Low",
            "subject=ue-1 kind=membership membership none->present",
            "subject=cell-16 kind=membership ues 0->1",
            "subject=ue-2 kind=membership membership none->present",
            "subject=cell-16 kind=membership ues 1->2",
            "subject=cell-16 kind=level congestion Low->Medium",
            "subject=nf-a kind=status status live->expired",
        ]
    );
    let mut left = rows(&all)[10..].to_vec();
    left.sort();
    assert_eq!(
        left,
        [
            "subject=cell-16 kind=membership ues 1->0",
            "subject=cell-16 kind=membership ues 2->1",
            "subject=ue-1 kind=membership membership present->absent",
            "subject=ue-2 kind=membership membership present->absent",
        ]
    );
    let head = all.lines().next().unwrap();
    assert!(
        head.starts_with("NKEF changes count=14 history=on history_since=20")
            && head.ends_with(" tees_dropped=0 truncated=false"),
        "{head}"
    );

    // The options.
    let few = gnb
        .cli("nkef-changes --entity cell-16 --kind level")
        .await
        .unwrap();
    assert_eq!(rows(&few).len(), 2);
    let last = gnb.cli("nkef-changes --limit 1").await.unwrap();
    assert_eq!(rows(&last), rows(&all)[13..]);
    assert!(last.starts_with("NKEF changes count=1 ") && last.contains(" truncated=true\n"));
    let none = gnb.cli("nkef-changes --since 0ms").await.unwrap();
    assert!(rows(&none).len() < 14);
    let external = gnb.cli("nkef-changes --as external").await.unwrap();
    assert_eq!(
        rows(&external),
        [
            "area-1 congestion none->Low",
            "area-1 congestion Low->Medium"
        ]
    );
    assert!(!external.contains("cell-") && !external.contains("seq="));
    // It may ask for an area. Any other name, and any kind it may not see, is
    // answered as a name that never was.
    let ask = |args: &str| {
        let command = format!("nkef-changes --as external {args}");
        let gnb = &gnb;
        async move { gnb.cli(&command).await.unwrap() }
    };
    assert_eq!(ask("--entity area-1").await, external);
    assert_eq!(ask("--kind level").await, external);
    let nothing = ask("--entity area-9").await;
    assert!(nothing.starts_with("NKEF changes count=0 ") && nothing.lines().count() == 1);
    for args in [
        "--entity cell-16",
        "--entity cell-32",
        "--entity ue-1",
        "--entity nf-a",
        "--kind status",
        "--kind membership",
    ] {
        assert_eq!(ask(args).await, nothing, "{args}");
    }
    // Inside, the area is no name.
    let inside = gnb.cli("nkef-changes --entity area-1").await.unwrap();
    assert!(rows(&inside).is_empty());

    // The state before the UEs went, and now.
    let before = all
        .lines()
        .find(|l| l.contains("Low->Medium"))
        .and_then(|l| l.rsplit_once("at="))
        .unwrap()
        .1;
    let then = gnb.cli(&format!("nkef-at cell-16 --t {before}")).await;
    assert_eq!(
        then.unwrap(),
        format!(
            "NKEF state subject=cell-16 at={before} source=history complete=true \
             tees_dropped=0 congestion=Medium ues=2"
        )
    );
    let now = gnb.cli("nkef-at cell-16 --t -0s").await.unwrap();
    assert!(now.ends_with(" congestion=Medium ues=0"), "{now}");
    let early = gnb.cli("nkef-at cell-16 --t -90m").await.unwrap();
    assert!(
        early.contains(
            " source=history complete=false tees_dropped=0 state=unknown history_since=20"
        ),
        "{early}"
    );
    assert!(gnb.cli("nkef-at cell-32 --t -0s").await.is_err());

    let status = gnb.status().await;
    assert!(
        status.starts_with("NKEF status mode=on ")
            && status.contains(" knowledge=on boundary=on bins_rejected=0 history_since=20")
            && status.ends_with(" last_seq=14 history_dropped=0 level_changes=1 tees_dropped=0"),
        "{status}"
    );

    // The baseline: nothing is recorded, and only the present can be told.
    demo.set_mode(D447F_KEY, "legacy", "test").unwrap();
    assert!(demo.set_mode(D447A_KEY, "baseline", "test").is_err());
    gnb.load(9.0);
    gnb.load(9.0);
    let off = gnb.cli("nkef-changes").await.unwrap();
    assert_eq!(
        off,
        "NKEF changes count=0 history=off history_since=none tees_dropped=0 truncated=false"
    );
    let state = gnb
        .cli(&format!("nkef-at cell-16 --t {before}"))
        .await
        .unwrap();
    assert!(
        state.ends_with(" source=current complete=false tees_dropped=0 congestion=High ues=0"),
        "{state}"
    );
    assert!(gnb.status().await.contains(" knowledge=legacy "));

    // Back on: the history begins anew, and a long one still fits a reply.
    demo.set_mode(D447F_KEY, "on", "test").unwrap();
    let ids: Vec<String> = (0..100).map(|i| format!("nf-{i:036}")).collect();
    gnb.nrf(&ids.iter().map(String::as_str).collect::<Vec<_>>())
        .await;
    let long = gnb.cli("nkef-changes").await.unwrap();
    assert!(long.len() <= REPLY_MAX_BYTES, "{}", long.len());
    assert!(long.contains(" truncated=true\n"));
    assert!(long.lines().last().unwrap().contains(" at=20"));
    assert!(gnb
        .cli("nkef-changes --entity cell-16")
        .await
        .unwrap()
        .contains(" ues none->0 "));
}

/// The value of `key=` in `line`.
fn number(line: &str, key: &str) -> usize {
    line.split(' ')
        .find_map(|w| w.strip_prefix(key)?.strip_prefix('='))
        .and_then(|v| v.split('/').next()?.parse().ok())
        .unwrap_or_else(|| panic!("no {key} in {line:?}"))
}

#[tokio::test]
async fn a_consumer_picks_a_source_and_a_budget_and_is_counted() {
    let _lock = ONE_AT_A_TIME.lock().await;
    let (config, demo) = setup();
    let gnb = Gnb::start(config).await;
    gnb.nrf(&["nf-a", "nf-b"]).await;
    gnb.load(1.0);
    gnb.wait_for("nkef-changes", "congestion none->Medium")
        .await;

    let all = gnb.cli("nkef-sources").await.unwrap();
    let names: Vec<&str> = all
        .lines()
        .skip(1)
        .map(|l| l.split(' ').next().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "source=nrf-profiles",
            "source=ran-load",
            "source=network-changes",
            "source=handover-boundary"
        ]
    );
    assert!(all.starts_with("NKEF sources count=4 consumer=any tees_dropped=0\n"));
    assert!(all.contains(" entries=2 ") && all.contains(" consumers=agent-a,agent-b "));
    assert!(all.lines().last().unwrap().contains(" entries=0 "));
    let own = gnb.cli("nkef-sources --consumer agent-b").await.unwrap();
    assert!(
        own.starts_with("NKEF sources count=1 consumer=agent-b tees_dropped=0\nsource=ran-load ")
    );
    assert!(!own.contains("consumers="));

    // Each answer costs what it says, and no more than was asked for.
    let mut spent = 0;
    let mut ask = async |consumer: &str, source: &str, budget: usize| {
        let a = gnb
            .cli(&format!(
                "nkef-retrieve --consumer {consumer} --source {source} --budget {budget}"
            ))
            .await
            .unwrap();
        let head = a.lines().next().unwrap();
        let tokens = number(head, "tokens");
        assert_eq!(a.split_whitespace().count(), tokens, "{a}");
        assert!(tokens <= budget, "{a}");
        assert_eq!(a.lines().count(), number(head, "entries") + 1);
        if consumer == "agent-a" {
            spent += tokens;
        }
        a
    };
    let both = ask("agent-a", "nrf-profiles", 500).await;
    assert_eq!(both.lines().count(), 3);
    let one = ask("agent-a", "nrf-profiles", number(&both, "tokens") - 1).await;
    assert_eq!(one.lines().count(), 2);
    let outside = ask("agent-b", "ran-load", 60).await;
    assert!(outside.contains("\narea-1 congestion=Medium "), "{outside}");
    assert!(!outside.contains("cell-") && !outside.contains("mbps"));

    // What is refused, and why.
    let refused = |args: &str| {
        let command = format!("nkef-retrieve --consumer {args}");
        let gnb = &gnb;
        async move { gnb.cli(&command).await.unwrap_err() }
    };
    for (args, why) in [
        (
            "agent-b --source nrf-profiles --budget 60",
            "denied: restriction",
        ),
        (
            "agent-c --source ran-load --budget 60",
            "denied: unknown-consumer",
        ),
        (
            "agent-a --source weather --budget 60",
            "denied: unknown-source",
        ),
        (
            "agent-a --source ran-load --budget 501",
            "the budget may be at most 500 tokens",
        ),
    ] {
        assert_eq!(refused(args).await, why, "{args}");
    }
    assert!(refused("agent-a --source ran-load --budget 1")
        .await
        .starts_with("an answer costs at least "));
    assert_eq!(
        gnb.cli("nkef-usage").await.unwrap(),
        format!(
            "NKEF usage count=4 unknown_denials=2\n\
             usage consumer=agent-a source=nrf-profiles retrievals=2 denials=0 tokens={spent}\n\
             usage consumer=agent-a source=ran-load retrievals=1 denials=0 tokens=0\n\
             usage consumer=agent-b source=nrf-profiles retrievals=0 denials=1 tokens=0\n\
             usage consumer=agent-b source=ran-load retrievals=1 denials=0 tokens={}",
            number(&outside, "tokens")
        )
    );

    demo.set_mode(D447F_KEY, "legacy", "test").unwrap();
    for command in [
        "nkef-sources",
        "nkef-usage",
        "nkef-retrieve --consumer agent-a --source ran-load --budget 60",
    ] {
        assert_eq!(
            gnb.cli(command).await.unwrap_err(),
            "there are no knowledge sources in this mode",
            "{command}"
        );
    }
}
