//! Accuracy on a loopback pair at about 1000 packets per second: the relay
//! adds 2 x delay to the round trip (median within ±1 ms, the gate), keeps
//! every flow in order, and a run-time `set` takes effect.
//!
//! The mean, p95 and max of the added RTT are printed (`--nocapture`) for the
//! evidence but not gated: they measure the host's scheduling as much as the
//! relay. The timing tests run one at a time (`SERIAL`), so they do not
//! compete for the CPU.

mod common;

use std::sync::Mutex;

use common::{
    added, ms, ms_str, probe_tcp, probe_udp, route, start, summary, tcp_echo, udp_echo, Summary,
};
use nextgsim_delay_relay::config::{Proto, SrcMap};
use nextgsim_delay_relay::control;

static SERIAL: Mutex<()> = Mutex::new(());

/// The gate: within ±1 ms (1000 µs).
const TOLERANCE_US: f64 = 1000.0;

fn report(what: &str, add: Summary, expect_us: f64) {
    eprintln!(
        "ACCURACY {what}: added RTT median={} mean={} p95={} max={} ms (expected {} ms)",
        ms_str(add.median),
        ms_str(add.mean),
        ms_str(add.p95),
        ms_str(add.max),
        ms_str(expect_us)
    );
}

#[test]
fn udp_adds_twice_the_delay_to_the_round_trip() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let echo = udp_echo();
    let direct = probe_udp(echo, 1000, ms(1));
    let relay = start(
        vec![route("acc", Proto::Udp, echo, ms(5), ms(0))],
        SrcMap::Off,
        false,
    );
    let via = probe_udp(relay.routes[0].local, 3000, ms(1));

    assert_eq!(via.lost(), 0, "nothing is lost at ~1k pps");
    assert!(via.in_order, "the flow stays in order");
    let add = added(summary(&via.rtt_us), summary(&direct.rtt_us));
    report("udp delay=5 jitter=0 n=3000 1kpps", add, 10_000.0);
    assert!(
        (add.median - 10_000.0).abs() <= TOLERANCE_US,
        "median added RTT {add:?}"
    );
}

#[test]
fn udp_jitter_keeps_the_flow_in_order_and_within_its_bounds() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let echo = udp_echo();
    let direct = summary(&probe_udp(echo, 500, ms(1)).rtt_us);
    let relay = start(
        vec![route("jit", Proto::Udp, echo, ms(5), ms(2))],
        SrcMap::Off,
        false,
    );
    let via = probe_udp(relay.routes[0].local, 2000, ms(1));

    assert_eq!(via.lost(), 0);
    assert!(via.in_order, "jitter never reorders a flow");
    let s = summary(&via.rtt_us);
    let add = added(s, direct);
    report("udp delay=5 jitter=2 n=2000 1kpps", add, 10_000.0);
    // Each way is within [delay - jitter, delay + jitter]: 6..14 ms added.
    // The floor is hard and gated. The p95 is reported, not gated: at 1 ms
    // spacing the ordering clamp lifts most due times toward the flow's
    // previous one, so the distribution sits near the 14 ms bound by design
    // and its p95 measures the host's scheduling (15.99 ms in 1 of 20 loaded
    // Linux runs). The range's centre is gated at 100 pps instead.
    #[allow(clippy::cast_precision_loss)]
    let min_added = *via.rtt_us.iter().min().unwrap() as f64 - direct.median;
    assert!(
        min_added >= 6_000.0 - TOLERANCE_US,
        "no packet beats delay - jitter: {min_added}"
    );
}

#[test]
fn sparse_udp_jitter_is_centred_on_the_delay_and_never_below_its_floor() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let echo = udp_echo();
    let direct = summary(&probe_udp(echo, 300, ms(10)).rtt_us);
    let relay = start(
        vec![route("jit-sparse", Proto::Udp, echo, ms(5), ms(2))],
        SrcMap::Off,
        false,
    );
    // 10 ms apart, longer than delay + jitter: the ordering clamp never
    // lifts a due time, so the low draws show and the floor is a real test
    // of the jitter range (each way 3..7 ms, so 6..14 ms added).
    let via = probe_udp(relay.routes[0].local, 300, ms(10));
    assert_eq!(via.lost(), 0);
    assert!(via.in_order);
    let add = added(summary(&via.rtt_us), direct);
    report("udp delay=5 jitter=2 n=300 100pps", add, 10_000.0);
    // Without the clamp the offsets are symmetric, so the median is 2 x delay:
    // a range shifted or widened upward moves it.
    assert!(
        (add.median - 10_000.0).abs() <= TOLERANCE_US,
        "median at 2 x delay without the ordering clamp: {add:?}"
    );
    #[allow(clippy::cast_precision_loss)]
    let min_added = *via.rtt_us.iter().min().unwrap() as f64 - direct.median;
    assert!(
        min_added >= 6_000.0 - TOLERANCE_US,
        "no packet beats delay - jitter: {min_added}"
    );
}

#[test]
fn a_set_on_the_control_socket_changes_the_delay() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let echo = udp_echo();
    let direct = summary(&probe_udp(echo, 500, ms(1)).rtt_us);
    let relay = start(
        vec![route("eas-local-job", Proto::Udp, echo, ms(5), ms(0))],
        SrcMap::Off,
        true,
    );
    let at = relay.routes[0].local;
    let before = added(summary(&probe_udp(at, 1000, ms(1)).rtt_us), direct);
    assert!(
        (before.median - 10_000.0).abs() <= TOLERANCE_US,
        "{before:?}"
    );

    let answer = control::request(
        relay.control.unwrap(),
        "set eas-local-* delay_ms=15",
        ms(2000),
    )
    .unwrap();
    assert_eq!(
        answer,
        "ok relay route update name=eas-local-job delay_ms=15 jitter_ms=0 was_delay_ms=5 \
         was_jitter_ms=0 (delay emulated in userspace relay)"
    );
    let after = added(summary(&probe_udp(at, 1000, ms(1)).rtt_us), direct);
    report("udp set 5 -> 15", after, 30_000.0);
    assert!((after.median - 30_000.0).abs() <= TOLERANCE_US, "{after:?}");
}

#[test]
fn tcp_adds_twice_the_delay_to_each_round_trip() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let echo = tcp_echo();
    let direct = summary(&probe_tcp(echo, 200));
    let relay = start(
        vec![route("tcp", Proto::Tcp, echo, ms(5), ms(0))],
        SrcMap::Off,
        false,
    );
    let via = summary(&probe_tcp(relay.routes[0].local, 300));
    let add = added(via, direct);
    report("tcp delay=5 jitter=0 n=300 ping-pong", add, 10_000.0);
    assert!((add.median - 10_000.0).abs() <= TOLERANCE_US, "{add:?}");
}
