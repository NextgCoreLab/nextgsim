//! Routes, the source-address mapping mode and the control address, as given
//! on the command line.

use std::collections::HashSet;
use std::fmt;
use std::net::SocketAddr;
use std::time::Duration;

/// Flows (UDP clients) or connections (TCP) per route, by default.
pub const DEFAULT_MAX_FLOWS: usize = 64;
/// Packets (UDP) or chunks (TCP) queued per route and direction, by default.
pub const DEFAULT_QUEUE_PACKETS: usize = 4096;
/// Bytes queued per route and direction, by default.
pub const DEFAULT_QUEUE_BYTES: usize = 4 << 20;
/// The largest delay or jitter a route accepts.
pub const MAX_MS: f64 = 60_000.0;

/// The transport a route relays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Proto {
    Udp,
    Tcp,
}

impl fmt::Display for Proto {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Udp => "udp",
            Self::Tcp => "tcp",
        })
    }
}

/// How the relay's upstream sockets pick their source address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrcMap {
    /// The system's choice (for a loopback target, 127.0.0.1).
    Off,
    /// `127.<b2>.<b3>.<b4>` of the client's IPv4 address, so the target sees
    /// one distinct, client-derived address per client (Linux only: any 127/8
    /// address is local on `lo` there). See [`crate::srcmap`].
    Loopback24,
}

impl SrcMap {
    /// Parse `off` or `loopback24`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "loopback24" => Ok(Self::Loopback24),
            other => Err(format!(
                "--src-map {other:?} is neither \"off\" nor \"loopback24\""
            )),
        }
    }

    /// Refuse a mode this OS cannot provide.
    pub fn check_supported(self) -> Result<(), String> {
        if self == Self::Loopback24 && !cfg!(target_os = "linux") {
            return Err(
                "--src-map loopback24 needs Linux, where every 127/8 address is local on lo; \
                 it is refused on this OS"
                    .to_string(),
            );
        }
        Ok(())
    }
}

impl fmt::Display for SrcMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Loopback24 => "loopback24",
        })
    }
}

/// One route: `proto` from `listen` to `target`, `delay` plus jitter each way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteSpec {
    pub name: String,
    pub proto: Proto,
    /// Port 0 binds an ephemeral port (tests); the route line names the port
    /// actually bound.
    pub listen: SocketAddr,
    pub target: SocketAddr,
    pub delay: Duration,
    pub jitter: Duration,
    pub max_flows: usize,
    pub queue_packets: usize,
    pub queue_bytes: usize,
}

impl RouteSpec {
    /// A route with the default bounds.
    pub fn new(
        name: &str,
        proto: Proto,
        listen: SocketAddr,
        target: SocketAddr,
        delay: Duration,
        jitter: Duration,
    ) -> Self {
        Self {
            name: name.to_string(),
            proto,
            listen,
            target,
            delay,
            jitter,
            max_flows: DEFAULT_MAX_FLOWS,
            queue_packets: DEFAULT_QUEUE_PACKETS,
            queue_bytes: DEFAULT_QUEUE_BYTES,
        }
    }

    /// Parse one `--route` value: comma-separated `key=value` fields.
    ///
    /// Required: `name`, `proto` (`udp`|`tcp`), `listen`, `target`,
    /// `delay_ms`. Optional: `jitter_ms` (0), `max_flows`, `queue_packets`,
    /// `queue_bytes`. Milliseconds may be fractional (µs resolution).
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut seen = HashSet::new();
        let (mut name, mut proto, mut listen, mut target, mut delay) =
            (None, None, None, None, None);
        let mut jitter = Duration::ZERO;
        let mut max_flows = DEFAULT_MAX_FLOWS;
        let mut queue_packets = DEFAULT_QUEUE_PACKETS;
        let mut queue_bytes = DEFAULT_QUEUE_BYTES;
        for field in s.split(',') {
            let (k, v) = field
                .split_once('=')
                .ok_or_else(|| format!("route field {field:?} is not key=value"))?;
            let (k, v) = (k.trim(), v.trim());
            if !seen.insert(k.to_string()) {
                return Err(format!("route field {k:?} is given twice"));
            }
            match k {
                "name" => name = Some(parse_name(v)?),
                "proto" => {
                    proto = Some(match v {
                        "udp" => Proto::Udp,
                        "tcp" => Proto::Tcp,
                        _ => return Err(format!("proto={v:?} is neither udp nor tcp")),
                    });
                }
                "listen" => listen = Some(parse_addr(k, v)?),
                "target" => target = Some(parse_addr(k, v)?),
                "delay_ms" => delay = Some(parse_ms(k, v)?),
                "jitter_ms" => jitter = parse_ms(k, v)?,
                "max_flows" => max_flows = parse_count(k, v)?,
                "queue_packets" => queue_packets = parse_count(k, v)?,
                "queue_bytes" => queue_bytes = parse_count(k, v)?,
                other => return Err(format!("unknown route field {other:?}")),
            }
        }
        let missing = |what: &str| format!("route {s:?} has no {what}");
        let spec = Self {
            name: name.ok_or_else(|| missing("name"))?,
            proto: proto.ok_or_else(|| missing("proto"))?,
            listen: listen.ok_or_else(|| missing("listen"))?,
            target: target.ok_or_else(|| missing("target"))?,
            delay: delay.ok_or_else(|| missing("delay_ms"))?,
            jitter,
            max_flows,
            queue_packets,
            queue_bytes,
        };
        spec.check()?;
        Ok(spec)
    }

    /// The checks every route must pass, however it was built.
    pub fn check(&self) -> Result<(), String> {
        parse_name(&self.name)?;
        if self.listen.ip().is_unspecified() {
            return Err(format!(
                "route {}: listen={} is a wildcard; give the address the clients use",
                self.name, self.listen
            ));
        }
        if self.target.ip().is_unspecified() || self.target.port() == 0 {
            return Err(format!(
                "route {}: target={} needs a specific address and port",
                self.name, self.target
            ));
        }
        for (what, d) in [("delay_ms", self.delay), ("jitter_ms", self.jitter)] {
            if d.as_secs_f64() * 1000.0 > MAX_MS {
                return Err(format!("route {}: {what} is over {MAX_MS} ms", self.name));
            }
        }
        if self.max_flows == 0 || self.queue_packets == 0 || self.queue_bytes == 0 {
            return Err(format!("route {}: a bound is 0", self.name));
        }
        Ok(())
    }
}

/// Check a whole configuration: at least one route, unique names, unique
/// listeners, and with `loopback24` only loopback IPv4 targets (an upstream
/// socket bound to 127.x reaches nothing else).
pub fn check_routes(routes: &[RouteSpec], src_map: SrcMap) -> Result<(), String> {
    if routes.is_empty() {
        return Err("no --route given".to_string());
    }
    let mut names = HashSet::new();
    let mut listeners = HashSet::new();
    for r in routes {
        r.check()?;
        if !names.insert(r.name.as_str()) {
            return Err(format!("route name {:?} is used twice", r.name));
        }
        if r.listen.port() != 0 && !listeners.insert((r.proto, r.listen)) {
            return Err(format!(
                "{} listen={} is used by two routes",
                r.proto, r.listen
            ));
        }
        if src_map == SrcMap::Loopback24 && !(r.target.is_ipv4() && r.target.ip().is_loopback()) {
            return Err(format!(
                "route {}: --src-map loopback24 needs a loopback IPv4 target, not {}",
                r.name, r.target
            ));
        }
    }
    Ok(())
}

/// The control socket's address: loopback only, so only a process on this
/// host (in a per-EAS netns, only one in that netns) can change a delay.
pub fn parse_control(s: &str) -> Result<SocketAddr, String> {
    let a = parse_addr("--control", s)?;
    if !a.ip().is_loopback() {
        return Err(format!("--control {a} is not a loopback address"));
    }
    if a.port() == 0 {
        return Err("--control needs a port".to_string());
    }
    Ok(a)
}

/// Milliseconds, fractional to µs, within `0..=MAX_MS`.
pub fn parse_ms(field: &str, v: &str) -> Result<Duration, String> {
    let ms: f64 = v
        .parse()
        .map_err(|_| format!("{field}={v:?} is not a number of milliseconds"))?;
    if !ms.is_finite() || !(0.0..=MAX_MS).contains(&ms) {
        return Err(format!("{field}={v} is outside 0..={MAX_MS} ms"));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(Duration::from_micros((ms * 1000.0).round() as u64))
}

/// A duration as milliseconds, as short as exact: `2`, `2.5`, `0.001`.
pub fn fmt_ms(d: Duration) -> String {
    let us = d.as_micros();
    if us.is_multiple_of(1000) {
        format!("{}", us / 1000)
    } else {
        format!("{}.{:03}", us / 1000, us % 1000)
            .trim_end_matches('0')
            .to_string()
    }
}

/// Whether `name` matches `pattern`: `*`, a prefix ending in `*`, or exact.
pub fn name_matches(pattern: &str, name: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => pattern == name,
    }
}

fn parse_name(v: &str) -> Result<String, String> {
    if v.is_empty()
        || v.len() > 64
        || !v
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(format!(
            "route name {v:?} must be 1-64 of A-Z a-z 0-9 - _ ."
        ));
    }
    Ok(v.to_string())
}

fn parse_addr(field: &str, v: &str) -> Result<SocketAddr, String> {
    v.parse()
        .map_err(|_| format!("{field}={v:?} is not IP:port (or [v6]:port)"))
}

fn parse_count(field: &str, v: &str) -> Result<usize, String> {
    match v.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(format!("{field}={v:?} is not a positive count")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: &str =
        "name=eas-local-job,proto=udp,listen=10.60.0.11:9471,target=127.0.0.1:9471,delay_ms=2";

    #[test]
    fn a_route_parses_with_defaults() {
        let r = RouteSpec::parse(R).unwrap();
        assert_eq!(r.name, "eas-local-job");
        assert_eq!(r.proto, Proto::Udp);
        assert_eq!(r.listen, "10.60.0.11:9471".parse().unwrap());
        assert_eq!(r.target, "127.0.0.1:9471".parse().unwrap());
        assert_eq!(r.delay, Duration::from_millis(2));
        assert_eq!(r.jitter, Duration::ZERO);
        assert_eq!(
            (r.max_flows, r.queue_packets, r.queue_bytes),
            (
                DEFAULT_MAX_FLOWS,
                DEFAULT_QUEUE_PACKETS,
                DEFAULT_QUEUE_BYTES
            )
        );
    }

    #[test]
    fn milliseconds_are_fractional_to_the_microsecond() {
        assert_eq!(parse_ms("d", "2.5").unwrap(), Duration::from_micros(2500));
        assert_eq!(parse_ms("d", "0.001").unwrap(), Duration::from_micros(1));
        assert_eq!(parse_ms("d", "0").unwrap(), Duration::ZERO);
        for bad in ["-1", "nan", "inf", "60000.5", "x", ""] {
            assert!(parse_ms("d", bad).is_err(), "{bad}");
        }
        assert_eq!(fmt_ms(Duration::from_millis(20)), "20");
        assert_eq!(fmt_ms(Duration::from_micros(2500)), "2.5");
        assert_eq!(fmt_ms(Duration::from_micros(1)), "0.001");
        assert_eq!(fmt_ms(Duration::ZERO), "0");
    }

    #[test]
    fn a_bad_route_is_refused_by_name() {
        let cases = [
            (
                "name=a,proto=udp,listen=0.0.0.0:1,target=127.0.0.1:2,delay_ms=1",
                "wildcard",
            ),
            (
                "name=a,proto=udp,listen=[::]:1,target=127.0.0.1:2,delay_ms=1",
                "wildcard",
            ),
            (
                "name=a,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:0,delay_ms=1",
                "target",
            ),
            (
                "name=a,proto=sctp,listen=127.0.0.1:1,target=127.0.0.1:2,delay_ms=1",
                "proto",
            ),
            (
                "name=a,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:2",
                "delay_ms",
            ),
            (
                "name=a,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:2,delay_ms=1,delay_ms=2",
                "twice",
            ),
            (
                "name=a,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:2,delay_ms=1,loss=1",
                "unknown",
            ),
            (
                "name=a b,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:2,delay_ms=1",
                "name",
            ),
            (
                "name=a,proto=udp,listen=127.0.0.1:1,target=127.0.0.1:2,delay_ms=1,max_flows=0",
                "positive",
            ),
            (
                "name=a,proto=udp,listen=127.0.0.1,target=127.0.0.1:2,delay_ms=1",
                "IP:port",
            ),
        ];
        for (route, why) in cases {
            let err = RouteSpec::parse(route).expect_err(route);
            assert!(err.contains(why), "{route}: {err}");
        }
    }

    #[test]
    fn a_configuration_needs_unique_names_and_listeners() {
        let a = RouteSpec::parse(R).unwrap();
        let mut b = a.clone();
        b.name = "other".into();
        assert!(check_routes(&[a.clone(), b.clone()], SrcMap::Off)
            .unwrap_err()
            .contains("used by two routes"));
        b.proto = Proto::Tcp; // the same port on the other transport is fine
        check_routes(&[a.clone(), b], SrcMap::Off).unwrap();
        assert!(check_routes(&[a.clone(), a.clone()], SrcMap::Off)
            .unwrap_err()
            .contains("used twice"));
        assert!(check_routes(&[], SrcMap::Off).is_err());
    }

    #[test]
    fn loopback24_needs_a_loopback_ipv4_target() {
        let a = RouteSpec::parse(R).unwrap();
        check_routes(std::slice::from_ref(&a), SrcMap::Loopback24).unwrap();
        let mut far = a;
        far.target = "10.60.0.21:9471".parse().unwrap();
        assert!(check_routes(&[far], SrcMap::Loopback24)
            .unwrap_err()
            .contains("loopback IPv4 target"));
    }

    #[test]
    fn loopback24_is_refused_off_linux() {
        let r = SrcMap::Loopback24.check_supported();
        if cfg!(target_os = "linux") {
            r.unwrap();
        } else {
            assert!(r.unwrap_err().contains("needs Linux"));
        }
        SrcMap::Off.check_supported().unwrap();
        assert!(SrcMap::parse("loopback16").is_err());
    }

    #[test]
    fn the_control_address_is_loopback_only() {
        assert_eq!(
            parse_control("127.0.0.1:9479").unwrap(),
            "127.0.0.1:9479".parse().unwrap()
        );
        parse_control("[::1]:9479").unwrap();
        assert!(parse_control("10.60.0.11:9479")
            .unwrap_err()
            .contains("loopback"));
        assert!(parse_control("0.0.0.0:9479").is_err());
        assert!(parse_control("127.0.0.1:0").is_err());
    }

    #[test]
    fn name_patterns() {
        assert!(name_matches("*", "eas-local-job"));
        assert!(name_matches("eas-local-*", "eas-local-job"));
        assert!(!name_matches("eas-local-*", "eas-regional-job"));
        assert!(name_matches("eas-local-job", "eas-local-job"));
        assert!(!name_matches("eas-local", "eas-local-job"));
    }
}
