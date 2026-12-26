//! #650: the kernel delivers a PDU session's downlink to a socket bound to the
//! session's interface, whatever the reverse-path filter, because the UE
//! programs the interface's default route and source rule (`tun/routing.rs`).
//!
//! The namespace of this test is the D443A UE's: the session interface
//! (10.45.0.2/24), no default route, and an answer arriving from an address the
//! namespace has no route to (10.60.0.11, the edge server). With
//! `rp_filter` 2 (loose, what an Ubuntu host hands its containers) or 1
//! (strict), the kernel dropped that answer and counted it in
//! `IPReversePathFilter`; the demo-d443a CI job lost all ten job answers that
//! way.
//!
//! The test drives the real `TunTask` against the real kernel, so it needs
//! `CAP_NET_ADMIN`, `/dev/net/tun`, a writable `/proc/sys/net` and iproute2's
//! `ip` (an independent view of what was programmed). It sets `rp_filter`, so it
//! refuses to run in a namespace that has an IPv4 route: somebody's working
//! network. Ignored by default; run it in a network namespace of its own:
//!
//! ```text
//! cargo test -p nextgsim-ue --test tun_session_routing --no-run   # prints the binary
//! sudo unshare --net <binary> --ignored
//! # or, in a container: docker run --privileged --network none ... <binary> --ignored
//! ```
#![cfg(target_os = "linux")]

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::process::Command;
use std::time::Duration;

use nextgsim_common::OctetString;
use nextgsim_ue::tun::ipv6::{prefix_option, router_advertisement};
use nextgsim_ue::tun::routing::RULE_PRIORITY;
use nextgsim_ue::tun::{TunAppMessage, TunMessage, TunTask, TunTaskConfig};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

const UE: Ipv4Addr = Ipv4Addr::new(10, 45, 0, 2);
const NETMASK: Ipv4Addr = Ipv4Addr::new(255, 255, 255, 0);
/// The edge server: outside every subnet of this namespace.
const EAS: Ipv4Addr = Ipv4Addr::new(10, 60, 0, 11);
const EAS_PORT: u16 = 9471;
const PSI: i32 = 1;

fn set_rp_filter(mode: u8) {
    for conf in ["all", "default"] {
        let path = format!("/proc/sys/net/ipv4/conf/{conf}/rp_filter");
        std::fs::write(&path, format!("{mode}\n")).unwrap_or_else(|e| {
            panic!("cannot write {path} ({e}): needs a writable /proc/sys/net")
        });
    }
}

/// The IPv4 routes of this thread's network namespace, `local` table aside:
/// none in a namespace nobody has configured (a fresh one may still hold the
/// kernel's fallback tunnel devices, down and without an address).
fn routes() -> Vec<String> {
    std::fs::read_to_string("/proc/thread-self/net/route")
        .expect("/proc/thread-self/net/route")
        .lines()
        .skip(1)
        .map(|line| line.trim_end().to_string())
        .collect()
}

/// Packets this namespace's kernel dropped on the reverse-path check.
fn reverse_path_drops() -> u64 {
    let text = std::fs::read_to_string("/proc/thread-self/net/netstat").expect("netstat");
    let mut lines = text.lines();
    while let (Some(names), Some(values)) = (lines.next(), lines.next()) {
        if !names.starts_with("TcpExt:") {
            continue;
        }
        let at = names
            .split_whitespace()
            .position(|n| n == "IPReversePathFilter")
            .expect("TcpExt has IPReversePathFilter");
        return values
            .split_whitespace()
            .nth(at)
            .and_then(|v| v.parse().ok())
            .expect("a counter value");
    }
    panic!("no TcpExt line in /proc/thread-self/net/netstat");
}

fn ip(args: &[&str]) -> String {
    let out = Command::new("ip")
        .args(args)
        .output()
        .expect("this test needs iproute2's `ip` as an independent view of the rules and routes");
    assert!(
        out.status.success(),
        "ip {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The rule of the session address at the UE's priority, as `ip` prints it
/// (`<pref>: from 10.45.0.2 lookup <table>`), and its table.
fn session_rule() -> Option<(String, String)> {
    let prefix = format!("{RULE_PRIORITY}:");
    ip(&["-4", "rule", "show"]).lines().find_map(|line| {
        let words: Vec<&str> = line.split_whitespace().collect();
        (words.first() == Some(&prefix.as_str()) && words.get(1..3) == Some(&["from", "10.45.0.2"]))
            .then(|| {
                let table = words.last().expect("a table").to_string();
                (line.trim().to_string(), table)
            })
    })
}

fn ipv4_checksum(header: &[u8]) -> u16 {
    let mut sum: u32 = header
        .chunks(2)
        .map(|c| u32::from(u16::from_be_bytes([c[0], c[1]])))
        .sum();
    while sum >> 16 != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// The UDP ports of an IPv4 packet from the UE to the edge server's job port.
fn job_ports(packet: &[u8]) -> Option<(u16, u16)> {
    if packet.len() < 28 || packet[0] >> 4 != 4 || packet[9] != 17 {
        return None;
    }
    let ihl = usize::from(packet[0] & 0x0F) * 4;
    if packet[12..16] != UE.octets() || packet[16..20] != EAS.octets() || packet.len() < ihl + 8 {
        return None;
    }
    let source = u16::from_be_bytes([packet[ihl], packet[ihl + 1]]);
    let destination = u16::from_be_bytes([packet[ihl + 2], packet[ihl + 3]]);
    (destination == EAS_PORT).then_some((source, destination))
}

/// The edge server's answer: IPv4/UDP from `EAS:EAS_PORT` to `UE:ue_port`. No
/// UDP checksum (zero: not computed, RFC 768).
fn answer_packet(ue_port: u16, payload: &[u8]) -> Vec<u8> {
    let udp_len = 8 + payload.len();
    let total = 20 + udp_len;
    let mut p = vec![0x45, 0, 0, 0, 0, 1, 0, 0, 64, 17, 0, 0];
    p[2..4].copy_from_slice(&(total as u16).to_be_bytes());
    p.extend_from_slice(&EAS.octets());
    p.extend_from_slice(&UE.octets());
    let checksum = ipv4_checksum(&p);
    p[10..12].copy_from_slice(&checksum.to_be_bytes());
    p.extend_from_slice(&EAS_PORT.to_be_bytes());
    p.extend_from_slice(&ue_port.to_be_bytes());
    p.extend_from_slice(&(udp_len as u16).to_be_bytes());
    p.extend_from_slice(&[0, 0]);
    p.extend_from_slice(payload);
    p
}

/// One PDU session on a fresh `TunTask`, and one job exchange over it.
struct Session {
    tun_tx: mpsc::Sender<TunMessage>,
    app_rx: mpsc::Receiver<TunAppMessage>,
    name: String,
}

impl Session {
    async fn establish(configure_routing: bool) -> Self {
        Self::establish_with(configure_routing, Some(UE), None).await
    }

    async fn establish_with(
        configure_routing: bool,
        address: Option<Ipv4Addr>,
        interface_id: Option<[u8; 8]>,
    ) -> Self {
        let (tun_tx, tun_rx) = mpsc::channel(16);
        let (app_tx, mut app_rx) = mpsc::channel(64);
        let config = TunTaskConfig {
            configure_routing,
            ..TunTaskConfig::default()
        };
        tokio::spawn(async move {
            TunTask::new(config, app_tx).run(tun_rx).await;
        });
        tun_tx
            .send(TunMessage::CreateInterface {
                psi: PSI,
                address,
                netmask: NETMASK,
                interface_id,
            })
            .await
            .expect("TUN task");
        let name = loop {
            match tokio::time::timeout(Duration::from_secs(5), app_rx.recv()).await {
                Ok(Some(TunAppMessage::InterfaceCreated { psi: PSI, name })) => break name,
                Ok(Some(TunAppMessage::Error { message })) => {
                    panic!("no TUN interface ({message}): needs CAP_NET_ADMIN and /dev/net/tun")
                }
                Ok(Some(_)) => {}
                other => panic!("the TUN task did not create the interface: {other:?}"),
            }
        };
        Self {
            tun_tx,
            app_rx,
            name,
        }
    }

    /// The demo's job exchange (`nextgsim-she`'s `job::client_socket`): a UDP
    /// socket bound to the session interface and connected to the edge server
    /// sends a job; the answer comes back down the session. Whether the socket
    /// received the answer.
    async fn job_is_answered(&mut self) -> bool {
        let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
            .await
            .expect("bind");
        socket
            .bind_device(Some(self.name.as_bytes()))
            .expect("SO_BINDTODEVICE");
        socket
            .connect(SocketAddr::from((EAS, EAS_PORT)))
            .await
            .expect("connect: a socket bound to a device needs no route");
        socket.send(b"job").await.expect("send");

        // The uplink: the job leaves through the session interface.
        let ue_port = loop {
            match tokio::time::timeout(Duration::from_secs(5), self.app_rx.recv()).await {
                Ok(Some(TunAppMessage::UplinkData { psi: PSI, data })) => {
                    if let Some((source, _)) = job_ports(data.as_ref()) {
                        break source;
                    }
                }
                Ok(Some(_)) => {}
                other => panic!("the job never left through {}: {other:?}", self.name),
            }
        };

        // The downlink: the answer, written to the interface as the UE writes
        // every downlink packet.
        self.tun_tx
            .send(TunMessage::WriteData {
                psi: PSI,
                data: OctetString::from(answer_packet(ue_port, b"done")),
            })
            .await
            .expect("TUN task");
        let mut buf = [0u8; 64];
        match tokio::time::timeout(Duration::from_millis(500), socket.recv(&mut buf)).await {
            Ok(Ok(n)) => {
                assert_eq!(&buf[..n], b"done");
                true
            }
            Ok(Err(e)) => panic!("receive: {e}"),
            Err(_) => false,
        }
    }

    /// Releases the session and waits until its interface is gone.
    async fn release(mut self) {
        self.tun_tx
            .send(TunMessage::DestroyInterface { psi: PSI })
            .await
            .expect("TUN task");
        loop {
            match tokio::time::timeout(Duration::from_secs(5), self.app_rx.recv()).await {
                Ok(Some(TunAppMessage::InterfaceDestroyed { psi: PSI })) => return,
                Ok(Some(_)) => {}
                other => panic!("the TUN task did not destroy the interface: {other:?}"),
            }
        }
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "needs CAP_NET_ADMIN, /dev/net/tun and a network namespace of its own (module doc)"]
async fn a_session_answer_from_off_link_is_delivered_under_the_reverse_path_filter() {
    let present = routes();
    assert!(
        present.is_empty(),
        "this test sets rp_filter, so it runs only in a network namespace of its own \
         (`unshare --net`, or a container with `--network none`); this one has routes: {present:?}"
    );

    // 1. The UE before #650: no route, no rule. The loose filter drops the answer.
    set_rp_filter(2);
    let mut session = Session::establish(false).await;
    assert_eq!(session_rule(), None, "routing off: no rule");
    let drops = reverse_path_drops();
    assert!(
        !session.job_is_answered().await,
        "with no route to 10.60.0.11 the loose reverse-path filter drops the answer: if it \
         arrived, this namespace does not filter and the test proves nothing"
    );
    assert_eq!(
        reverse_path_drops(),
        drops + 1,
        "the kernel counts the dropped answer in IPReversePathFilter"
    );
    session.release().await;

    // 2. The UE as shipped, loose filter: the answer arrives, nothing is dropped.
    let mut session = Session::establish(true).await;
    let (rule, table) = session_rule().expect("a rule from the session address");
    assert!(
        rule.ends_with(&format!("from {UE} lookup {table}")),
        "{rule}"
    );
    let routes = ip(&["-4", "route", "show", "table", &table]);
    assert_eq!(
        routes.split_whitespace().take(3).collect::<Vec<_>>(),
        ["default", "dev", session.name.as_str()],
        "the table holds the session's default route: {routes:?}"
    );
    let drops = reverse_path_drops();
    assert!(
        session.job_is_answered().await,
        "rp_filter=2 with the route and rule"
    );
    assert_eq!(reverse_path_drops(), drops, "nothing dropped");

    // 3. Released: the rule goes with the session, and the route with the interface.
    session.release().await;
    assert_eq!(session_rule(), None, "the rule is removed with the session");
    assert_eq!(
        ip(&["-4", "route", "show", "table", "all"])
            .lines()
            .filter(|l| l.contains(&format!("table {table}")))
            .count(),
        0,
        "no route left in table {table}"
    );

    // 4. The strict filter: the same, because the rule makes the session
    //    interface the path back for the session's address.
    set_rp_filter(1);
    let mut session = Session::establish(true).await;
    let drops = reverse_path_drops();
    assert!(
        session.job_is_answered().await,
        "rp_filter=1 with the route and rule"
    );
    assert_eq!(reverse_path_drops(), drops, "nothing dropped");
    session.release().await;
    assert_eq!(session_rule(), None);
}

const INTERFACE_ID: [u8; 8] = [0x02, 0, 0, 0, 0, 0, 0, 0x2A];
const LINK_LOCAL: &str = "fe80::200:0:0:2a";
const GLOBAL: &str = "2001:db8:1:2:200::2a";
/// A server outside every prefix of this namespace
const SERVER: Ipv6Addr = Ipv6Addr::new(0x2001, 0xDB8, 0xFFFF, 0, 0, 0, 0, 0x11);

fn global() -> Ipv6Addr {
    GLOBAL.parse().expect("an address")
}

/// IPv6/UDP from the server to the UE's global address.
fn answer_packet_v6(ue_port: u16, payload: &[u8]) -> Vec<u8> {
    let udp_len = (8 + payload.len()) as u16;
    let mut udp = EAS_PORT.to_be_bytes().to_vec();
    udp.extend(ue_port.to_be_bytes());
    udp.extend(udp_len.to_be_bytes());
    udp.extend([0, 0]);
    udp.extend(payload);
    let mut pseudo = [SERVER.octets(), global().octets()].concat();
    pseudo.extend(u32::from(udp_len).to_be_bytes());
    pseudo.extend([0, 0, 0, 17]);
    pseudo.extend(&udp);
    let checksum = ipv4_checksum(&pseudo);
    udp[6..8].copy_from_slice(&checksum.to_be_bytes());
    let mut p = vec![0x60, 0, 0, 0];
    p.extend(udp_len.to_be_bytes());
    p.extend([17, 64]);
    p.extend(SERVER.octets());
    p.extend(global().octets());
    p.extend(udp);
    p
}

impl Session {
    /// The next uplink packet that `wanted` takes.
    async fn uplink(&mut self, wanted: impl Fn(&[u8]) -> bool) -> Vec<u8> {
        loop {
            match tokio::time::timeout(Duration::from_secs(6), self.app_rx.recv()).await {
                Ok(Some(TunAppMessage::UplinkData { psi: PSI, data })) if wanted(data.as_ref()) => {
                    return data.as_ref().to_vec();
                }
                Ok(Some(_)) => {}
                other => panic!("no such uplink packet: {other:?}"),
            }
        }
    }

    async fn downlink(&self, packet: Vec<u8>) {
        self.tun_tx
            .send(TunMessage::WriteData {
                psi: PSI,
                data: OctetString::from(packet),
            })
            .await
            .expect("TUN task");
    }

    /// The IPv6 addresses of the interface, as `ip` prints them.
    fn ipv6_addresses(&self) -> Vec<String> {
        ip(&["-6", "-o", "addr", "show", "dev", &self.name])
            .lines()
            .filter_map(|line| line.split_whitespace().nth(3).map(str::to_string))
            .collect()
    }
}

/// #866: a session with IPv6 gets the link-local address of the network's identifier and,
/// from the Router Advertisement, its global address and default route. A packet goes both
/// ways, for an IPv6 and an IPv4v6 session. The release removes the rules.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs CAP_NET_ADMIN, /dev/net/tun and a network namespace of its own (module doc)"]
async fn a_session_with_ipv6_configures_itself_and_carries_packets_866() {
    let present = routes();
    assert!(
        present.is_empty(),
        "not a namespace of its own: {present:?}"
    );
    for address in [None, Some(UE)] {
        let mut session = Session::establish_with(true, address, Some(INTERFACE_ID)).await;
        let solicitation = session.uplink(|p| p[0] >> 4 == 6 && p[40] == 133).await;
        let source = LINK_LOCAL.parse::<Ipv6Addr>().expect("an address");
        assert_eq!(solicitation[8..24], source.octets());
        assert_eq!(
            session.ipv6_addresses(),
            [format!("{LINK_LOCAL}/64")],
            "none of the kernel's choice"
        );

        let prefix = Ipv6Addr::new(0x2001, 0xDB8, 1, 2, 0, 0, 0, 0);
        let option = prefix_option(64, 0x40, 7200, 3600, prefix);
        session.downlink(router_advertisement(1800, &option)).await;
        let mut addresses = Vec::new();
        for _ in 0..50 {
            addresses = session.ipv6_addresses();
            let rules = ip(&["-6", "rule", "show"]);
            if addresses.len() == 2 && rules.contains(&format!("oif {}", session.name)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        addresses.sort();
        assert_eq!(
            addresses,
            [format!("{GLOBAL}/128"), format!("{LINK_LOCAL}/64")]
        );
        let detail = ip(&["-6", "addr", "show", "dev", &session.name]);
        assert!(!detail.contains("tentative"), "{detail}");
        let priority = format!("{RULE_PRIORITY}:");
        let rules = |text: String| text.lines().filter(|l| l.starts_with(&priority)).count();
        assert_eq!(
            rules(ip(&["-6", "rule", "show"])),
            2,
            "source and interface"
        );

        // Bound to the interface only: the kernel chooses the source address.
        let socket = UdpSocket::bind((Ipv6Addr::UNSPECIFIED, 0))
            .await
            .expect("bind");
        socket
            .bind_device(Some(session.name.as_bytes()))
            .expect("SO_BINDTODEVICE");
        socket
            .connect(SocketAddr::from((SERVER, EAS_PORT)))
            .await
            .expect("connect: the interface has a default route");
        socket.send(b"job").await.expect("send");
        let job = session
            .uplink(|p| p[0] >> 4 == 6 && p[6] == 17 && p[24..40] == SERVER.octets())
            .await;
        assert_eq!(job[8..24], global().octets());
        assert_eq!(job[48..], *b"job");
        let ue_port = u16::from_be_bytes([job[40], job[41]]);
        session.downlink(answer_packet_v6(ue_port, b"done")).await;
        let mut buf = [0u8; 64];
        let n = tokio::time::timeout(Duration::from_secs(5), socket.recv(&mut buf))
            .await
            .expect("the answer arrives")
            .expect("receive");
        assert_eq!(&buf[..n], b"done");
        if address.is_some() {
            assert!(session_rule().is_some(), "IPv4 beside it");
            assert!(session.job_is_answered().await);
        }

        session.release().await;
        assert_eq!(
            rules(ip(&["-6", "rule", "show"])),
            0,
            "removed with the session"
        );
        assert_eq!(session_rule(), None);
    }
}

/// The interface `name` of this network namespace, with its counters. Not from `/sys`, which
/// shows the namespace that it was mounted in.
fn link(name: &str) -> Option<serde_json::Value> {
    let links = ip(&["-s", "-j", "link", "show"]);
    let links: Vec<serde_json::Value> = serde_json::from_str(&links).expect("JSON of `ip`");
    links.into_iter().find(|link| link["ifname"] == name)
}

/// The Ethernet session `psi` of one UE.
struct Tap {
    tun_tx: mpsc::Sender<TunMessage>,
    app_rx: mpsc::Receiver<TunAppMessage>,
    psi: i32,
    name: String,
}

const PEER_MAC: [u8; 6] = [2, 0, 0, 0, 0, 9];

impl Tap {
    async fn establish(psi: i32, payload_mtu: Option<u16>) -> Self {
        let (tun_tx, tun_rx) = mpsc::channel(16);
        let (app_tx, mut app_rx) = mpsc::channel(64);
        tokio::spawn(async move {
            TunTask::new(TunTaskConfig::default(), app_tx)
                .run(tun_rx)
                .await;
        });
        let create = TunMessage::CreateTap { psi, payload_mtu };
        tun_tx.send(create).await.expect("TUN task");
        let name = loop {
            match tokio::time::timeout(Duration::from_secs(5), app_rx.recv()).await {
                Ok(Some(TunAppMessage::InterfaceCreated { name, .. })) => break name,
                Ok(Some(TunAppMessage::Error { message })) => panic!("no TAP: {message}"),
                Ok(Some(_)) => {}
                other => panic!("the TUN task did not create the interface: {other:?}"),
            }
        };
        Self {
            tun_tx,
            app_rx,
            psi,
            name,
        }
    }

    fn link(&self) -> serde_json::Value {
        link(&self.name).unwrap_or_else(|| panic!("no interface {}", self.name))
    }

    fn mac(&self) -> [u8; 6] {
        let link = self.link();
        let octets: Vec<u8> = link["address"]
            .as_str()
            .expect("an address")
            .split(':')
            .map(|o| u8::from_str_radix(o, 16).expect("a MAC address"))
            .collect();
        octets.try_into().expect("six octets")
    }

    /// The next uplink frame with `header` after the addresses.
    async fn uplink(&mut self, header: &[u8]) -> Vec<u8> {
        loop {
            match tokio::time::timeout(Duration::from_secs(5), self.app_rx.recv()).await {
                Ok(Some(TunAppMessage::UplinkFrame { psi, data })) => {
                    assert_eq!(psi, self.psi);
                    if data.data()[12..].starts_with(header) {
                        return data.data().to_vec();
                    }
                }
                other => panic!("no frame with {header:02x?}: {other:?}"),
            }
        }
    }

    /// `rest` from the peer to this interface.
    async fn downlink(&self, rest: &[u8]) {
        let frame = [&self.mac()[..], &PEER_MAC, rest].concat();
        let data = OctetString::from(frame);
        let write = TunMessage::WriteData {
            psi: self.psi,
            data,
        };
        self.tun_tx.send(write).await.expect("TUN task");
    }

    /// Waits until the kernel has got `n` frames from the interface.
    async fn received(&self, n: usize) {
        let count = || self.link()["stats64"]["rx"]["packets"].clone();
        for _ in 0..100 {
            if count() == n {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(count(), n, "{}", self.name);
    }
}

/// #1024: an Ethernet session has a TAP interface with the MTU of the network and no address
/// of the network's. A host on it resolves a peer and talks to it; VLAN tags stay; what is
/// too long is dropped; the other UE gets none of it; and the interface goes with the
/// session.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs CAP_NET_ADMIN, /dev/net/tun and a network namespace of its own (module doc)"]
async fn an_ethernet_session_carries_frames_both_ways_1024() {
    let mut tap = Tap::establish(PSI, Some(1300)).await;
    let other = Tap::establish(PSI, None).await;
    assert_ne!(tap.name, other.name);
    assert_eq!(tap.link()["mtu"], 1300);
    assert_eq!(other.link()["mtu"], 1378);
    assert_eq!(tap.link()["link_type"], "ether");
    let addresses = ip(&["-4", "-o", "addr", "show", "dev", &tap.name]);
    assert_eq!(addresses, "", "the network gives no address");

    // A host with an address of its own asks for its peer, and sends when it has the answer.
    ip(&["addr", "add", "192.0.2.1/24", "dev", &tap.name]);
    let host = UdpSocket::bind("192.0.2.1:7000").await.expect("bind");
    host.send_to(b"ping", "192.0.2.9:7001").await.expect("send");
    let ask = tap.uplink(&[0x08, 0x06]).await;
    assert_eq!((&ask[..6], &ask[6..12]), (&[0xFF; 6][..], &tap.mac()[..]));
    assert_eq!(ask[38..42], [192, 0, 2, 9], "the peer is asked for");
    let mut answer = vec![0x08, 0x06, 0, 1, 0x08, 0, 6, 4, 0, 2];
    answer.extend(PEER_MAC);
    answer.extend([192, 0, 2, 9]);
    answer.extend(tap.mac());
    answer.extend([192, 0, 2, 1]);
    tap.downlink(&answer).await;
    let sent = tap.uplink(&[0x08, 0x00]).await;
    assert_eq!(sent[..6], PEER_MAC);
    assert!(sent.ends_with(b"ping"), "no frame check sequence");

    let mut packet = vec![0x45, 0, 0, 32, 0, 1, 0, 0, 64, 17, 0, 0];
    packet.extend([192, 0, 2, 9, 192, 0, 2, 1]);
    let checksum = ipv4_checksum(&packet);
    packet[10..12].copy_from_slice(&checksum.to_be_bytes());
    packet.extend([0x1B, 0x59, 0x1B, 0x58, 0, 12, 0, 0]);
    packet.extend(b"pong");
    tap.downlink(&[&[0x08, 0x00], &packet[..]].concat()).await;
    let mut buf = [0u8; 16];
    let got = tokio::time::timeout(Duration::from_secs(5), host.recv(&mut buf)).await;
    assert_eq!(&buf[..got.expect("an answer").expect("receive")], b"pong");
    tap.received(2).await;

    // The longest frame, with two tags, and one octet more.
    let tagged = |payload: usize| {
        let tags = [0x88, 0xA8, 0, 9, 0x81, 0x00, 0, 7, 0x88, 0xB5];
        [&tags[..], &vec![0; payload]].concat()
    };
    tap.downlink(&tagged(1301)).await;
    tap.downlink(&tagged(1300)).await;
    tap.received(3).await;
    other.received(0).await;

    // What a VLAN interface sends has its tag.
    let vlan = format!("{}.7", tap.name);
    let add = ["link", "add", "link", &tap.name, "name", &vlan];
    ip(&[&add[..], &["type", "vlan", "id", "7"]].concat());
    ip(&["addr", "add", "198.51.100.1/24", "dev", &vlan]);
    ip(&["link", "set", &vlan, "up"]);
    let host = UdpSocket::bind("198.51.100.1:7000").await.expect("bind");
    let to = "198.51.100.9:7001";
    host.send_to(b"ping", to).await.expect("send");
    tap.uplink(&[0x81, 0x00, 0, 7, 0x08, 0x06]).await;

    let destroy = TunMessage::DestroyInterface { psi: PSI };
    tap.tun_tx.send(destroy).await.expect("TUN task");
    for _ in 0..200 {
        if link(&tap.name).is_none() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(link(&tap.name).is_none() && link(&other.name).is_some());
}
