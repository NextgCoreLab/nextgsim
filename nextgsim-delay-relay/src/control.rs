//! The control socket: change a route's delay at run time (D443B Act 2) and
//! read the counters, one command per datagram, one answer back.
//!
//! ```text
//! set <name|prefix*|*> delay_ms=<f> [jitter_ms=<f>]
//! stats [<name|prefix*|*>]
//! ```
//!
//! Every answer line starts with `ok ` (one per matched route) or is a single
//! `err <why>`. The socket is bound to a loopback address only
//! ([`crate::config::parse_control`]).

use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tracing::debug;

use crate::config::{name_matches, parse_ms};
use crate::relay::Route;

/// A parsed control command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Set {
        pattern: String,
        delay: Duration,
        jitter: Option<Duration>,
    },
    Stats {
        pattern: String,
    },
}

/// Parse one command.
pub fn parse(line: &str) -> Result<Command, String> {
    let mut words = line.split_whitespace();
    match words.next() {
        Some("set") => {
            let pattern = words
                .next()
                .ok_or("set needs a route name (or prefix*)")?
                .to_string();
            let (mut delay, mut jitter) = (None, None);
            for kv in words {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| format!("{kv:?} is not key=value"))?;
                match k {
                    "delay_ms" if delay.is_none() => delay = Some(parse_ms(k, v)?),
                    "jitter_ms" if jitter.is_none() => jitter = Some(parse_ms(k, v)?),
                    _ => return Err(format!("set: unexpected {kv:?}")),
                }
            }
            Ok(Command::Set {
                pattern,
                delay: delay.ok_or("set needs delay_ms=")?,
                jitter,
            })
        }
        Some("stats") => {
            let pattern = words.next().unwrap_or("*").to_string();
            if let Some(extra) = words.next() {
                return Err(format!("stats: unexpected {extra:?}"));
            }
            Ok(Command::Stats { pattern })
        }
        Some(other) => Err(format!("unknown command {other:?} (set, stats)")),
        None => Err("empty command".to_string()),
    }
}

/// Run one command against the routes; the answer to send back.
pub fn handle(routes: &[Arc<Route>], line: &str) -> String {
    let cmd = match parse(line) {
        Ok(c) => c,
        Err(e) => return format!("err {e}"),
    };
    let pattern = match &cmd {
        Command::Set { pattern, .. } | Command::Stats { pattern } => pattern.clone(),
    };
    let matched: Vec<&Arc<Route>> = routes
        .iter()
        .filter(|r| name_matches(&pattern, &r.spec.name))
        .collect();
    if matched.is_empty() {
        return format!("err no route matches {pattern:?}");
    }
    matched
        .into_iter()
        .map(|r| match &cmd {
            Command::Set { delay, jitter, .. } => format!("ok {}", r.set(*delay, *jitter)),
            Command::Stats { .. } => format!("ok {}", r.stats_line()),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Answer commands on `sock` until `stop` is set.
pub fn serve(routes: &[Arc<Route>], sock: &UdpSocket, stop: &AtomicBool) {
    let _ = sock.set_read_timeout(Some(Duration::from_millis(200)));
    let mut buf = [0u8; 2048];
    while !stop.load(Ordering::Relaxed) {
        let Ok((n, from)) = sock.recv_from(&mut buf) else {
            continue;
        };
        let line = String::from_utf8_lossy(&buf[..n]);
        let answer = handle(routes, line.trim());
        debug!("relay control from={from} command={:?}", line.trim());
        let _ = sock.send_to(answer.as_bytes(), from);
    }
}

/// Send `command` to the relay at `control`; the answer, or why there is none.
pub fn request(control: SocketAddr, command: &str, timeout: Duration) -> Result<String, String> {
    let local: SocketAddr = if control.is_ipv4() {
        ([127, 0, 0, 1], 0).into()
    } else {
        (std::net::Ipv6Addr::LOCALHOST, 0).into()
    };
    let sock = UdpSocket::bind(local).map_err(|e| format!("bind {local}: {e}"))?;
    sock.connect(control)
        .map_err(|e| format!("connect {control}: {e}"))?;
    sock.set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    sock.send(command.as_bytes())
        .map_err(|e| format!("send to {control}: {e}"))?;
    let mut buf = vec![0u8; 65_536];
    let n = sock
        .recv(&mut buf)
        .map_err(|e| format!("no answer from {control} within {timeout:?}: {e}"))?;
    Ok(String::from_utf8_lossy(&buf[..n]).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_parse() {
        assert_eq!(
            parse("set eas-local-* delay_ms=10").unwrap(),
            Command::Set {
                pattern: "eas-local-*".into(),
                delay: Duration::from_millis(10),
                jitter: None
            }
        );
        assert_eq!(
            parse("set * delay_ms=2.5 jitter_ms=1").unwrap(),
            Command::Set {
                pattern: "*".into(),
                delay: Duration::from_micros(2500),
                jitter: Some(Duration::from_millis(1))
            }
        );
        assert_eq!(
            parse("stats").unwrap(),
            Command::Stats {
                pattern: "*".into()
            }
        );
        assert_eq!(
            parse("stats a").unwrap(),
            Command::Stats {
                pattern: "a".into()
            }
        );
    }

    #[test]
    fn bad_commands_are_refused() {
        for bad in [
            "",
            "reset",
            "set",
            "set a",
            "set a jitter_ms=1",
            "set a delay_ms=1 delay_ms=2",
            "set a delay_ms=-1",
            "set a delay_ms=1 loss=1",
            "stats a b",
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
