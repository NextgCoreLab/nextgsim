//! #653: the LTE UE programs its default bearer's route and source rule, as
//! the NR UE does for a PDU session (`nextgsim_ue::tun::routing`, #650), moves
//! the rule to a new PDN address, and removes it on detach and on stop.
//!
//! Drives the real `tun_bridge` against the real kernel, so it needs
//! `CAP_NET_ADMIN`, `/dev/net/tun` and iproute2's `ip` (an independent view of
//! what was programmed). It refuses to run in a namespace that has an IPv4
//! route. Ignored by default; CI runs it in a namespace of its own:
//!
//! ```text
//! cargo test -p nextgsim-lte-ue --test tun_bearer_routing --no-run   # prints the binary
//! sudo unshare --net <binary> --ignored
//! ```
#![cfg(target_os = "linux")]

use std::net::Ipv4Addr;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nextgsim_eps_nas::ie::PdnAddress;
use nextgsim_eps_nas::ue::DefaultBearer;
use nextgsim_eps_nas::EmmState;
use nextgsim_lte_ue::config::TunSettings;
use nextgsim_lte_ue::nas::EpsNasStatus;
use nextgsim_lte_ue::tun::tun_bridge;
use nextgsim_ue::tun::routing::RULE_PRIORITY;
use tokio::sync::{mpsc, watch};

const FIRST: Ipv4Addr = Ipv4Addr::new(10, 46, 0, 2);
const SECOND: Ipv4Addr = Ipv4Addr::new(10, 46, 0, 3);
const EBI: u8 = 5;

fn routes() -> Vec<String> {
    std::fs::read_to_string("/proc/thread-self/net/route")
        .expect("/proc/thread-self/net/route")
        .lines()
        .skip(1)
        .map(|line| line.trim_end().to_string())
        .collect()
}

/// The source addresses of the rules at the UE's priority, as `ip` prints
/// them (`<pref>: from <address> lookup <table>`).
fn rule_sources() -> Vec<String> {
    let out = Command::new("ip")
        .args(["-4", "rule", "show"])
        .output()
        .expect("this test needs iproute2's `ip`");
    assert!(out.status.success(), "ip rule show");
    let prefix = format!("{RULE_PRIORITY}:");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            (words.first() == Some(&prefix.as_str()) && words.get(1) == Some(&"from"))
                .then(|| words[2].to_string())
        })
        .collect()
}

fn status_with(address: Option<Ipv4Addr>, state: EmmState) -> EpsNasStatus {
    EpsNasStatus {
        state,
        bearer: address.map(|a| DefaultBearer {
            ebi: EBI,
            apn: "internet".into(),
            pdn_address: PdnAddress::Ipv4(a),
            qci: 9,
            dns_ipv4: Vec::new(),
        }),
        attach_refusal: None,
        tau_attempts: 0,
        m_tmsi: None,
        bearer_outcomes: Vec::new(),
    }
}

/// Whether `dev` has the default route in a table of its own: the kernel
/// flushes it when the interface loses its last address, so a re-address
/// has to program it again.
fn has_default_route(dev: &str) -> bool {
    let out = Command::new("ip")
        .args(["-4", "route", "show", "table", "all", "dev", dev])
        .output()
        .expect("this test needs iproute2's `ip`");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .any(|line| line.starts_with("default ") && line.contains(" table "))
}

/// Waits up to 5 s for the rules at the UE's priority to be `want`.
async fn rules_become(want: &[Ipv4Addr], what: &str) {
    let want: Vec<String> = want.iter().map(ToString::to_string).collect();
    for _ in 0..50 {
        if rule_sources() == want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("{what}: rules {:?}, want {want:?}", rule_sources());
}

struct Bridge {
    status: Arc<Mutex<EpsNasStatus>>,
    stop: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
    _ul_rx: mpsc::Receiver<Vec<u8>>,
    _dl_tx: mpsc::Sender<Vec<u8>>,
}

fn start(name: &str, configure_routing: bool) -> Bridge {
    let status = Arc::new(Mutex::new(status_with(Some(FIRST), EmmState::Registered)));
    let (ul_tx, ul_rx) = mpsc::channel(16);
    let (dl_tx, dl_rx) = mpsc::channel(16);
    let (stop, stop_rx) = watch::channel(false);
    let settings = TunSettings {
        name: Some(name.into()),
        configure_routing,
    };
    let task = tokio::spawn(tun_bridge(settings, status.clone(), ul_tx, dl_rx, stop_rx));
    Bridge {
        status,
        stop,
        task,
        _ul_rx: ul_rx,
        _dl_tx: dl_tx,
    }
}

/// REVERT-VERIFIED (specs/evidence-652): with the bridge programming nothing
/// (main before #653), this fails at "attached"; without the move on a new
/// address, at "re-attached with a new address"; without the removal on stop,
/// at "stopped".
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs CAP_NET_ADMIN, /dev/net/tun and a network namespace of its own (module doc)"]
async fn the_default_bearers_rule_follows_its_pdn_address_653() {
    let present = routes();
    assert!(
        present.is_empty(),
        "this test programs rules, so it runs only in a network namespace of its own \
         (`unshare --net`); this one has routes: {present:?}"
    );

    // Routing off: nothing is programmed.
    let b = start("lteuetest0", false);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(rule_sources().is_empty(), "routing off: no rule");
    b.stop.send(true).expect("bridge");
    b.task.await.expect("bridge task");

    // Routing on: the rule follows the address and goes on stop.
    let b = start("lteuetest1", true);
    rules_become(&[FIRST], "attached").await;
    assert!(
        has_default_route("lteuetest1"),
        "attached: the default route"
    );
    *b.status.lock().unwrap() = status_with(Some(SECOND), EmmState::Registered);
    rules_become(&[SECOND], "re-attached with a new address").await;
    assert!(
        has_default_route("lteuetest1"),
        "re-attached: the default route, programmed again"
    );
    b.stop.send(true).expect("bridge");
    tokio::time::timeout(Duration::from_secs(5), b.task)
        .await
        .expect("the bridge returns on stop")
        .expect("bridge task");
    assert!(rule_sources().is_empty(), "stopped: no rule left behind");

    // A detach takes the rule away too.
    let b = start("lteuetest2", true);
    rules_become(&[FIRST], "attached again").await;
    *b.status.lock().unwrap() = status_with(None, EmmState::Detached);
    tokio::time::timeout(Duration::from_secs(5), b.task)
        .await
        .expect("the bridge returns on detach")
        .expect("bridge task");
    assert!(rule_sources().is_empty(), "detached: no rule");
}
