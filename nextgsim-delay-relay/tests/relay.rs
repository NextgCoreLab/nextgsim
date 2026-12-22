//! Behaviour that is not timing: the lines, the bounds and their counters,
//! TCP half-close, and `--src-map loopback24`.

mod common;

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use common::{ms, probe_udp_from, route, start, udp_echo};
use nextgsim_delay_relay::config::{Proto, SrcMap};
use nextgsim_delay_relay::control;
use nextgsim_delay_relay::relay::{Relay, RelayConfig};

fn wait_until(what: &str, mut ok: impl FnMut() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < ms(3000), "timed out waiting for {what}");
        thread::sleep(ms(5));
    }
}

#[test]
fn every_line_says_how_the_delay_is_made() {
    let echo = udp_echo();
    let mut r = route("eas-local-stamp", Proto::Udp, echo, ms(2), ms(0));
    r.jitter = std::time::Duration::from_micros(500);
    let relay = start(vec![r], SrcMap::Off, true);
    let route = &relay.routes[0];
    assert_eq!(
        route.route_line(),
        format!(
            "relay route name=eas-local-stamp proto=udp listen={} target={echo} delay_ms=2 \
             jitter_ms=0.5 src_map=off (delay emulated in userspace relay)",
            route.local
        )
    );
    let banner = relay.banner();
    assert!(
        banner.starts_with(
            "nr-delay-relay: delay emulated in userspace relay (no tc/netem), routes=1 seed=42 \
             control=127.0.0.1:"
        ),
        "{banner}"
    );
    assert!(banner.ends_with(" src_map=off"), "{banner}");
    assert!(route
        .stats_line()
        .ends_with(" (delay emulated in userspace relay)"));
    let stats = control::request(relay.control.unwrap(), "stats", ms(2000)).unwrap();
    assert!(
        stats.starts_with("ok relay stats name=eas-local-stamp to_target=0 to_client=0 "),
        "{stats}"
    );
    assert!(
        stats.ends_with(" (delay emulated in userspace relay)"),
        "{stats}"
    );
    let err =
        control::request(relay.control.unwrap(), "set nothing-* delay_ms=1", ms(2000)).unwrap();
    assert_eq!(err, "err no route matches \"nothing-*\"");
}

#[test]
fn a_full_udp_queue_drops_and_counts() {
    // A target that never answers, a 200 ms delay and room for 4: of 20
    // datagrams sent at once, 4 are forwarded and 16 dropped.
    let sink = UdpSocket::bind("127.0.0.1:0").unwrap();
    let mut r = route("q", Proto::Udp, sink.local_addr().unwrap(), ms(200), ms(0));
    r.queue_packets = 4;
    let relay = start(vec![r], SrcMap::Off, false);
    let route = relay.routes[0].clone();
    let c = UdpSocket::bind("127.0.0.1:0").unwrap();
    for i in 0..20u8 {
        c.send_to(&[i; 8], route.local).unwrap();
    }
    wait_until("4 forwarded", || {
        route.stats.to_target.load(Ordering::Relaxed) == 4
    });
    assert_eq!(route.stats.dropped_queue.load(Ordering::Relaxed), 16);
    assert_eq!(route.stats.queue_max(), 4);
    assert_eq!(route.stats.queue_depth(), 0);
    let mut buf = [0u8; 16];
    sink.set_read_timeout(Some(ms(500))).unwrap();
    let firsts: Vec<u8> = (0..4)
        .map(|_| {
            let n = sink.recv(&mut buf).unwrap();
            assert_eq!(n, 8);
            buf[0]
        })
        .collect();
    assert_eq!(firsts, vec![0, 1, 2, 3], "the first four, in order");
}

#[test]
fn flows_over_max_flows_are_refused_and_counted() {
    let echo = udp_echo();
    let mut r = route("f", Proto::Udp, echo, ms(1), ms(0));
    r.max_flows = 2;
    let relay = start(vec![r], SrcMap::Off, false);
    let route = relay.routes[0].clone();
    let clients: Vec<UdpSocket> = (0..3)
        .map(|_| UdpSocket::bind("127.0.0.1:0").unwrap())
        .collect();
    for (i, c) in clients.iter().enumerate() {
        c.set_read_timeout(Some(ms(300))).unwrap();
        c.send_to(&[u8::try_from(i).unwrap()], route.local).unwrap();
        thread::sleep(ms(20));
    }
    let mut buf = [0u8; 8];
    assert!(clients[0].recv(&mut buf).is_ok());
    assert!(clients[1].recv(&mut buf).is_ok());
    assert!(
        clients[2].recv(&mut buf).is_err(),
        "the third flow gets nothing"
    );
    assert_eq!(route.stats.dropped_flows.load(Ordering::Relaxed), 1);
    assert_eq!(route.stats.flows.load(Ordering::Relaxed), 2);
}

#[test]
fn tcp_delivers_the_end_of_stream_after_the_data() {
    // The server reads to EOF, answers with the byte count, and closes.
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let target = l.local_addr().unwrap();
    thread::spawn(move || {
        let (mut c, _) = l.accept().unwrap();
        let mut all = Vec::new();
        c.read_to_end(&mut all).unwrap();
        c.write_all(format!("{}", all.len()).as_bytes()).unwrap();
    });
    let relay = start(
        vec![route("t", Proto::Tcp, target, ms(5), ms(1))],
        SrcMap::Off,
        false,
    );
    let mut c = TcpStream::connect(relay.routes[0].local).unwrap();
    let data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    c.write_all(&data).unwrap();
    c.shutdown(Shutdown::Write).unwrap();
    let mut answer = String::new();
    c.set_read_timeout(Some(ms(5000))).unwrap();
    c.read_to_string(&mut answer).unwrap();
    assert_eq!(answer, "200000", "every byte arrived before the EOF");
    let route = &relay.routes[0];
    wait_until("the connection closes", || {
        route.stats.flows.load(Ordering::Relaxed) == 0
    });
    assert_eq!(route.stats.queue_depth(), 0);
}

#[test]
fn a_bind_failure_stops_the_relay_before_it_runs() {
    let taken = UdpSocket::bind("127.0.0.1:0").unwrap();
    let mut r = route("busy", Proto::Udp, udp_echo(), ms(1), ms(0));
    r.listen = taken.local_addr().unwrap();
    let err = Relay::start(RelayConfig {
        routes: vec![r],
        src_map: SrcMap::Off,
        control: None,
        seed: 1,
    })
    .err()
    .unwrap();
    assert!(err.starts_with("route busy: bind udp 127.0.0.1:"), "{err}");
}

/// `--src-map loopback24` needs Linux (any 127/8 address is local on `lo`).
#[cfg(target_os = "linux")]
mod linux {
    use super::common::udp_who;
    use super::*;
    use std::net::SocketAddr;

    /// A non-loopback IPv4 address of this host, if it has one.
    fn host_ipv4() -> Option<std::net::Ipv4Addr> {
        let s = UdpSocket::bind("0.0.0.0:0").ok()?;
        s.connect("192.0.2.1:9").ok()?;
        match s.local_addr().ok()?.ip() {
            std::net::IpAddr::V4(a) if !a.is_loopback() && !a.is_unspecified() => Some(a),
            _ => None,
        }
    }

    #[test]
    fn loopback24_shows_the_client_as_127_and_its_low_octets() {
        let Some(host) = host_ipv4() else {
            eprintln!("SKIP: no non-loopback IPv4 address on this host");
            return;
        };
        let who = udp_who();
        let mut r = route("m", Proto::Udp, who, ms(1), ms(0));
        r.listen = SocketAddr::new(host.into(), 0);
        let relay = start(vec![r], SrcMap::Loopback24, false);
        assert!(relay.routes[0]
            .route_line()
            .contains(" src_map=loopback24 "));
        assert!(relay
            .banner()
            .contains(" src_map=loopback24 src_map_rule=a.b.c.d->127.b.c.d"));
        let c = UdpSocket::bind(SocketAddr::new(host.into(), 0)).unwrap();
        c.set_read_timeout(Some(ms(2000))).unwrap();
        c.send_to(b"?", relay.routes[0].local).unwrap();
        let mut buf = [0u8; 64];
        let n = c.recv(&mut buf).unwrap();
        let [_, b, cc, d] = host.octets();
        assert_eq!(
            std::str::from_utf8(&buf[..n]).unwrap(),
            format!("127.{b}.{cc}.{d}")
        );
    }

    #[test]
    fn loopback24_works_for_tcp_too() {
        let Some(host) = host_ipv4() else {
            eprintln!("SKIP: no non-loopback IPv4 address on this host");
            return;
        };
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let target = l.local_addr().unwrap();
        thread::spawn(move || {
            let (mut c, from) = l.accept().unwrap();
            c.write_all(from.ip().to_string().as_bytes()).unwrap();
        });
        let mut r = route("mt", Proto::Tcp, target, ms(1), ms(0));
        r.listen = SocketAddr::new(host.into(), 0);
        let relay = start(vec![r], SrcMap::Loopback24, false);
        let mut c = TcpStream::connect(relay.routes[0].local).unwrap();
        c.set_read_timeout(Some(ms(2000))).unwrap();
        let mut got = String::new();
        c.read_to_string(&mut got).unwrap();
        let [_, b, cc, d] = host.octets();
        assert_eq!(got, format!("127.{b}.{cc}.{d}"));
    }
}

#[test]
fn udp_from_a_second_client_port_is_a_second_flow() {
    // The same client address with two ports: two flows, each answered.
    let echo = udp_echo();
    let relay = start(
        vec![route("p", Proto::Udp, echo, ms(1), ms(0))],
        SrcMap::Off,
        false,
    );
    let to = relay.routes[0].local;
    let a = probe_udp_from("127.0.0.1:0".parse().unwrap(), to, 20, ms(1));
    let b = probe_udp_from("127.0.0.1:0".parse().unwrap(), to, 20, ms(1));
    assert_eq!((a.lost(), b.lost()), (0, 0));
    assert_eq!(relay.routes[0].stats.flows.load(Ordering::Relaxed), 2);
}
