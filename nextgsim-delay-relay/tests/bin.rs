//! The binary: its start lines, the final stats line on SIGTERM, and its exit
//! statuses.

use std::io::{BufRead, BufReader};
use std::net::UdpSocket;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_nr-delay-relay");

fn free_udp_port() -> u16 {
    UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

#[test]
fn sigterm_logs_the_final_stats_and_exits_0() {
    let echo = UdpSocket::bind("127.0.0.1:0").unwrap();
    let target = echo.local_addr().unwrap();
    let port = free_udp_port();
    let mut child = Command::new(BIN)
        .args([
            "--route",
            &format!("name=r1,proto=udp,listen=127.0.0.1:{port},target={target},delay_ms=1"),
            "--stats-interval-s",
            "1",
            "--seed",
            "7",
        ])
        .env("NO_COLOR", "1")
        .env("RUST_LOG", "info")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let (tx, rx) = mpsc::channel();
    let out = child.stdout.take().unwrap();
    thread::spawn(move || {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            let _ = tx.send(line);
        }
    });
    let next = |what: &str| loop {
        let line = rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|_| panic!("no {what} line"));
        if line.contains(what) {
            return line;
        }
    };
    let banner = next("nr-delay-relay: ");
    assert!(
        banner.ends_with(
            "nr-delay-relay: delay emulated in userspace relay (no tc/netem), routes=1 seed=7 \
             control=off src_map=off"
        ),
        "{banner}"
    );
    let route = next("relay route name=r1");
    assert!(
        route.ends_with(&format!(
            "relay route name=r1 proto=udp listen=127.0.0.1:{port} target={target} delay_ms=1 \
             jitter_ms=0 src_map=off (delay emulated in userspace relay)"
        )),
        "{route}"
    );

    // One datagram through, so the final counters are not all zero.
    let c = UdpSocket::bind("127.0.0.1:0").unwrap();
    c.send_to(b"x", ("127.0.0.1", port)).unwrap();
    echo.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut buf = [0u8; 8];
    assert_eq!(echo.recv(&mut buf).unwrap(), 1);
    // The relay counts a packet after its send returns, so the echo can have it first.
    while !next("relay stats name=r1").contains(" to_target=1 ") {}

    // SAFETY: kill(2) on our own child's pid.
    let rc = unsafe { libc::kill(i32::try_from(child.id()).unwrap(), libc::SIGTERM) };
    assert_eq!(rc, 0);
    // The final stats line is the last one before the stop line.
    let mut stats = None;
    let stop = loop {
        let line = next("");
        if line.contains("nr-delay-relay: stopping on signal") {
            break line;
        }
        if line.contains("relay stats name=r1") {
            stats = Some(line);
        }
    };
    let stats = stats.expect("a final stats line");
    assert!(stats.contains(" to_target=1 to_client=0 "), "{stats}");
    assert!(
        stats.ends_with("(delay emulated in userspace relay)"),
        "{stats}"
    );
    assert!(
        stop.ends_with(&format!(
            "signal {} (delay emulated in userspace relay)",
            libc::SIGTERM
        )),
        "{stop}"
    );
    assert_eq!(child.wait().unwrap().code(), Some(0));
}

#[test]
fn a_bad_route_exits_2_and_a_taken_port_exits_1() {
    let bad = Command::new(BIN)
        .args([
            "--route",
            "name=r,proto=udp,listen=0.0.0.0:1,target=127.0.0.1:2,delay_ms=1",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert_eq!(bad.code(), Some(2), "a wildcard listen address");

    let taken = UdpSocket::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port();
    let busy = Command::new(BIN)
        .args([
            "--route",
            &format!("name=r,proto=udp,listen=127.0.0.1:{port},target=127.0.0.1:2,delay_ms=1"),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert_eq!(busy.code(), Some(1), "the listen port is taken");
}

#[cfg(not(target_os = "linux"))]
#[test]
fn loopback24_is_refused_with_exit_2_off_linux() {
    let out = Command::new(BIN)
        .args([
            "--route",
            "name=r,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:2,delay_ms=1",
            "--src-map",
            "loopback24",
        ])
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("--src-map loopback24 needs Linux"), "{text}");
}

#[test]
fn ctl_without_a_relay_fails_and_a_non_loopback_control_is_refused() {
    let port = free_udp_port();
    let out = Command::new(BIN)
        .args([
            "ctl",
            "--control",
            &format!("127.0.0.1:{port}"),
            "--timeout-ms",
            "200",
            "stats",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let refused = Command::new(BIN)
        .args(["ctl", "--control", "10.0.0.1:9479", "stats"])
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(2));
}
