//! Shared helpers: echo servers, a started relay, and a paced UDP probe.

#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use nextgsim_delay_relay::config::{Proto, RouteSpec, SrcMap};
use nextgsim_delay_relay::relay::{Relay, RelayConfig};

pub fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// A UDP echo server on 127.0.0.1.
pub fn udp_echo() -> SocketAddr {
    let s = UdpSocket::bind("127.0.0.1:0").unwrap();
    let addr = s.local_addr().unwrap();
    thread::spawn(move || {
        let mut buf = [0u8; 2048];
        while let Ok((n, from)) = s.recv_from(&mut buf) {
            let _ = s.send_to(&buf[..n], from);
        }
    });
    addr
}

/// A UDP server on 127.0.0.1 that answers each datagram with its source address.
pub fn udp_who() -> SocketAddr {
    let s = UdpSocket::bind("127.0.0.1:0").unwrap();
    let addr = s.local_addr().unwrap();
    thread::spawn(move || {
        let mut buf = [0u8; 2048];
        while let Ok((_, from)) = s.recv_from(&mut buf) {
            let _ = s.send_to(from.ip().to_string().as_bytes(), from);
        }
    });
    addr
}

/// A TCP echo server on 127.0.0.1.
pub fn tcp_echo() -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    thread::spawn(move || {
        for conn in l.incoming() {
            let Ok(mut c) = conn else { continue };
            let _ = c.set_nodelay(true);
            thread::spawn(move || {
                let mut buf = [0u8; 4096];
                loop {
                    match c.read(&mut buf) {
                        Ok(0) | Err(_) => return,
                        Ok(n) => {
                            if c.write_all(&buf[..n]).is_err() {
                                return;
                            }
                        }
                    }
                }
            });
        }
    });
    addr
}

pub fn route(
    name: &str,
    proto: Proto,
    target: SocketAddr,
    delay: Duration,
    jitter: Duration,
) -> RouteSpec {
    RouteSpec::new(
        name,
        proto,
        "127.0.0.1:0".parse().unwrap(),
        target,
        delay,
        jitter,
    )
}

pub fn start(routes: Vec<RouteSpec>, src_map: SrcMap, control: bool) -> Relay {
    Relay::start(RelayConfig {
        routes,
        src_map,
        control: control.then(|| "127.0.0.1:0".parse().unwrap()),
        seed: 42,
    })
    .unwrap()
}

/// What a probe measured.
#[derive(Debug)]
pub struct Probe {
    /// Round-trip times in µs, in the order the answers arrived.
    pub rtt_us: Vec<u64>,
    pub sent: usize,
    /// Every answer's sequence number was higher than the one before.
    pub in_order: bool,
}

impl Probe {
    pub fn lost(&self) -> usize {
        self.sent - self.rtt_us.len()
    }
}

/// Send `n` numbered datagrams to `to`, one every `every`, from 127.0.0.1,
/// and time each answer.
pub fn probe_udp(to: SocketAddr, n: usize, every: Duration) -> Probe {
    probe_udp_from("127.0.0.1:0".parse().unwrap(), to, n, every)
}

pub fn probe_udp_from(local: SocketAddr, to: SocketAddr, n: usize, every: Duration) -> Probe {
    let sock = UdpSocket::bind(local).unwrap();
    sock.connect(to).unwrap();
    sock.set_read_timeout(Some(ms(50))).unwrap();
    let base = Instant::now();
    let sent_at: Arc<Vec<AtomicU64>> = Arc::new((0..n).map(|_| AtomicU64::new(0)).collect());
    let sender = {
        let (s, sent_at) = (sock.try_clone().unwrap(), sent_at.clone());
        thread::spawn(move || {
            for i in 0..n {
                let next = base + every * u32::try_from(i).unwrap();
                let now = Instant::now();
                if next > now {
                    thread::sleep(next - now);
                }
                let mut pkt = [0u8; 64];
                pkt[..4].copy_from_slice(&u32::try_from(i).unwrap().to_be_bytes());
                sent_at[i].store(
                    u64::try_from(base.elapsed().as_nanos()).unwrap(),
                    Ordering::SeqCst,
                );
                s.send(&pkt).unwrap();
            }
        })
    };
    let mut rtt_us = Vec::with_capacity(n);
    let mut last: Option<u32> = None;
    let mut in_order = true;
    let mut buf = [0u8; 2048];
    let mut quiet_since: Option<Instant> = None;
    while rtt_us.len() < n {
        match sock.recv(&mut buf) {
            Ok(len) if len >= 4 => {
                let got = base.elapsed();
                let seq = u32::from_be_bytes(buf[..4].try_into().unwrap());
                let sent = Duration::from_nanos(sent_at[seq as usize].load(Ordering::SeqCst));
                rtt_us.push(u64::try_from((got - sent).as_micros()).unwrap());
                if last.is_some_and(|l| seq <= l) {
                    in_order = false;
                }
                last = Some(seq);
                quiet_since = None;
            }
            _ => {
                if sender.is_finished() {
                    let q = *quiet_since.get_or_insert_with(Instant::now);
                    if q.elapsed() > ms(1000) {
                        break;
                    }
                }
            }
        }
    }
    sender.join().unwrap();
    Probe {
        rtt_us,
        sent: n,
        in_order,
    }
}

/// `n` request/answer round trips of 32 octets over one TCP connection.
pub fn probe_tcp(to: SocketAddr, n: usize) -> Vec<u64> {
    let mut c = TcpStream::connect(to).unwrap();
    c.set_nodelay(true).unwrap();
    c.set_read_timeout(Some(ms(2000))).unwrap();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let msg = [u8::try_from(i % 251).unwrap(); 32];
        let t = Instant::now();
        c.write_all(&msg).unwrap();
        let mut got = [0u8; 32];
        c.read_exact(&mut got).unwrap();
        out.push(u64::try_from(t.elapsed().as_micros()).unwrap());
        assert_eq!(got, msg, "round trip {i}: the bytes come back intact");
    }
    out
}

/// Median, mean, p95 and max, in µs.
#[derive(Debug, Clone, Copy)]
pub struct Summary {
    pub median: f64,
    pub mean: f64,
    pub p95: f64,
    pub max: f64,
}

pub fn summary(us: &[u64]) -> Summary {
    assert!(!us.is_empty());
    let mut v = us.to_vec();
    v.sort_unstable();
    let pick = |q: f64| {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let i = ((v.len() - 1) as f64 * q).round() as usize;
        v[i] as f64
    };
    #[allow(clippy::cast_precision_loss)]
    let mean = v.iter().sum::<u64>() as f64 / v.len() as f64;
    Summary {
        median: pick(0.5),
        mean,
        p95: pick(0.95),
        #[allow(clippy::cast_precision_loss)]
        max: *v.last().unwrap() as f64,
    }
}

/// What the relay added: every statistic of `via` less the direct path's
/// median, one baseline for all of them (so the added p95 never exceeds the
/// added max), the mean less the direct mean.
pub fn added(via: Summary, direct: Summary) -> Summary {
    Summary {
        median: via.median - direct.median,
        mean: via.mean - direct.mean,
        p95: via.p95 - direct.median,
        max: via.max - direct.median,
    }
}

pub fn ms_str(us: f64) -> String {
    format!("{:.3}", us / 1000.0)
}
