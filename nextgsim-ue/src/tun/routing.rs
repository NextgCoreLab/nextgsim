//! Policy routing for a PDU session's TUN interface (#650).
//!
//! A PDU session reaches its whole data network, but the interface the UE
//! creates for it carries only the connected route of its own prefix. An
//! application sends through the session by binding its socket to the
//! interface, and that needs no route. The answer does: before the kernel
//! delivers a packet it checks the route back to the packet's source (reverse
//! path filtering, `net.ipv4.conf.*.rp_filter`, RFC 3704). In the loose mode
//! (2) it drops the packet when the namespace has no route to the source at
//! all: a UE on a network with no default route lost every downlink packet
//! from an address outside its own subnets. In the strict mode (1) it also
//! drops the packet when that route leaves through another interface: a UE
//! whose default route is its `eth0` (a Kubernetes pod) lost the same
//! packets. One mode or the other is the default of several distributions,
//! and so of their containers.
//!
//! So the UE programs, for each session interface, what a UE's IP stack holds
//! for a PDN connection:
//!
//! ```text
//! ip route add default dev <tun> table <T>
//! ip rule  add from <UE address>/32 lookup <T> pref <RULE_PRIORITY>
//! ```
//!
//! with `T = ROUTE_TABLE_BASE + ifindex`. Packets from the session's address
//! leave through the session, and the reverse-path check of a packet to that
//! address finds the session interface, in either mode. Nothing else in the
//! namespace is routed differently: the rule matches only that source address,
//! and the table holds only that default route.
//!
//! A session with IPv6 (#866) gets the same for each of its addresses, and one rule more:
//!
//! ```text
//! ip -6 rule add oif <tun> lookup <T> pref <RULE_PRIORITY>
//! ```
//!
//! because IPv6 needs a route also from a socket that is bound to the interface.
//!
//! The messages are rtnetlink (`NETLINK_ROUTE`), built here octet by octet so
//! the UE needs no `ip` binary in its image. Linux only; elsewhere
//! [`install`] reports that it is unsupported.

use std::io;
use std::net::{IpAddr, Ipv6Addr};

/// The routing table of the interface with index `i` is `ROUTE_TABLE_BASE + i`.
/// An interface index is unique in its network namespace, so the table is too.
/// The base ("NG" in ASCII, shifted) keeps clear of the small table numbers
/// administrators and CNI plugins use.
pub const ROUTE_TABLE_BASE: u32 = 0x4E47_0000;

/// The priority of every rule the UE adds: after the `local` table (0), before
/// `main` (32766). Given explicitly so that a rule can be removed exactly, and
/// so that adding the same rule twice is refused by the kernel rather than
/// stacked.
pub const RULE_PRIORITY: u32 = 0x4E47;

/// What the UE programs for one PDU session's interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRoute {
    /// The interface index of the session's TUN device.
    pub if_index: u32,
    /// The name of the session's TUN device.
    pub if_name: String,
    /// The session's address.
    pub address: IpAddr,
}

/// An IPv6 address of a session's interface, set without duplicate address detection:
/// the network gives every prefix to one UE only (TS 23.501 §5.8.2.2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ipv6Address {
    /// The address
    pub address: Ipv6Addr,
    /// 64 for the link-local address. 128 otherwise, as the prefix is not on the link.
    pub prefix_len: u8,
    /// Valid lifetime in seconds, `u32::MAX` for ever. The kernel removes the address
    /// after it.
    pub valid: u32,
    /// Preferred lifetime in seconds
    pub preferred: u32,
}

impl SessionRoute {
    /// The routing table holding this session's default route.
    #[must_use]
    pub const fn table(&self) -> u32 {
        ROUTE_TABLE_BASE.wrapping_add(self.if_index)
    }
}

/// The rtnetlink messages, built and read as octets. Compiled where they are
/// sent (Linux) and for the tests, which check the octets on any host.
#[cfg(any(target_os = "linux", test))]
mod wire {
    use std::io;

    use std::net::IpAddr;

    use super::{Ipv6Address, SessionRoute, RULE_PRIORITY};

    pub(super) const AF_INET: u8 = 2;
    pub(super) const AF_INET6: u8 = 10;

    pub(super) const NLMSG_ERROR: u16 = 2;
    pub(super) const RTM_NEWADDR: u16 = 20;
    pub(super) const RTM_NEWROUTE: u16 = 24;
    pub(super) const RTM_DELROUTE: u16 = 25;
    pub(super) const RTM_NEWRULE: u16 = 32;
    pub(super) const RTM_DELRULE: u16 = 33;

    pub(super) const NLM_F_REQUEST: u16 = 0x001;
    pub(super) const NLM_F_ACK: u16 = 0x004;
    pub(super) const NLM_F_REPLACE: u16 = 0x100;
    pub(super) const NLM_F_EXCL: u16 = 0x200;
    pub(super) const NLM_F_CREATE: u16 = 0x400;

    pub(super) const RT_TABLE_UNSPEC: u8 = 0;
    pub(super) const RTPROT_STATIC: u8 = 4;
    pub(super) const RT_SCOPE_LINK: u8 = 253;
    pub(super) const RTN_UNICAST: u8 = 1;
    pub(super) const RTA_OIF: u16 = 4;
    pub(super) const RTA_TABLE: u16 = 15;

    pub(super) const FR_ACT_TO_TBL: u8 = 1;
    pub(super) const FRA_SRC: u16 = 2;
    pub(super) const FRA_PRIORITY: u16 = 6;
    pub(super) const FRA_TABLE: u16 = 15;
    pub(super) const FRA_OIFNAME: u16 = 17;

    pub(super) const IFA_F_NODAD: u8 = 0x02;
    pub(super) const IFA_ADDRESS: u16 = 1;
    pub(super) const IFA_LOCAL: u16 = 2;
    pub(super) const IFA_CACHEINFO: u16 = 6;

    /// `struct nlmsghdr`.
    pub(super) const NLMSG_HDRLEN: usize = 16;

    /// Whether a message adds or removes.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Op {
        Add,
        Remove,
    }

    /// A netlink header and a family header (`struct rtmsg` and `struct fib_rule_hdr`
    /// of 12 octets, `struct ifaddrmsg` of 8), length not yet set.
    pub(super) fn header(kind: u16, flags: u16, seq: u32, family_header: &[u8]) -> Vec<u8> {
        let mut m = Vec::with_capacity(64);
        m.extend_from_slice(&0u32.to_ne_bytes()); // nlmsg_len, set by `finish`
        m.extend_from_slice(&kind.to_ne_bytes());
        m.extend_from_slice(&(NLM_F_REQUEST | NLM_F_ACK | flags).to_ne_bytes());
        m.extend_from_slice(&seq.to_ne_bytes());
        m.extend_from_slice(&0u32.to_ne_bytes()); // nlmsg_pid: the kernel fills it
        m.extend_from_slice(family_header);
        m
    }

    /// Appends one attribute (`struct rtattr`), padded to four octets.
    pub(super) fn attribute(m: &mut Vec<u8>, kind: u16, payload: &[u8]) {
        m.extend_from_slice(&(4 + payload.len() as u16).to_ne_bytes());
        m.extend_from_slice(&kind.to_ne_bytes());
        m.extend_from_slice(payload);
        m.resize(m.len().next_multiple_of(4), 0);
    }

    fn family(route: &SessionRoute) -> u8 {
        match route.address {
            IpAddr::V4(_) => AF_INET,
            IpAddr::V6(_) => AF_INET6,
        }
    }

    pub(super) fn finish(mut m: Vec<u8>) -> Vec<u8> {
        let len = u32::try_from(m.len()).unwrap_or(u32::MAX);
        m[0..4].copy_from_slice(&len.to_ne_bytes());
        m
    }

    /// `ip route add|del default dev <if_index> table <table>`: a unicast,
    /// link-scope default route. Adding replaces a route already there.
    pub(super) fn route_message(op: Op, seq: u32, route: &SessionRoute) -> Vec<u8> {
        let (kind, flags) = match op {
            Op::Add => (RTM_NEWROUTE, NLM_F_CREATE | NLM_F_REPLACE),
            Op::Remove => (RTM_DELROUTE, 0),
        };
        // family, dst_len, src_len, tos, table, protocol, scope, type, flags (u32)
        let rtmsg = [
            family(route),
            0,
            0,
            0,
            RT_TABLE_UNSPEC,
            RTPROT_STATIC,
            RT_SCOPE_LINK,
            RTN_UNICAST,
            0,
            0,
            0,
            0,
        ];
        let mut m = header(kind, flags, seq, &rtmsg);
        attribute(&mut m, RTA_OIF, &route.if_index.to_ne_bytes());
        attribute(&mut m, RTA_TABLE, &route.table().to_ne_bytes());
        finish(m)
    }

    /// `ip rule add|del from <address> lookup <table> pref RULE_PRIORITY`.
    pub(super) fn rule_message(op: Op, seq: u32, route: &SessionRoute) -> Vec<u8> {
        match route.address {
            IpAddr::V4(a) => rule(op, seq, route, 32, FRA_SRC, &a.octets()),
            IpAddr::V6(a) => rule(op, seq, route, 128, FRA_SRC, &a.octets()),
        }
    }

    /// `ip -6 rule add|del oif <tun> lookup <table> pref RULE_PRIORITY`.
    pub(super) fn interface_rule_message(op: Op, seq: u32, route: &SessionRoute) -> Vec<u8> {
        let mut name = route.if_name.clone().into_bytes();
        name.push(0);
        rule(op, seq, route, 0, FRA_OIFNAME, &name)
    }

    /// A rule to the session's table, with one selector. Adding is exclusive: the kernel
    /// answers `EEXIST` for a rule already there.
    fn rule(
        op: Op,
        seq: u32,
        route: &SessionRoute,
        src_len: u8,
        selector: u16,
        value: &[u8],
    ) -> Vec<u8> {
        let (kind, flags) = match op {
            Op::Add => (RTM_NEWRULE, NLM_F_CREATE | NLM_F_EXCL),
            Op::Remove => (RTM_DELRULE, 0),
        };
        // family, dst_len, src_len, tos, table, res1, res2, action, flags (u32)
        let frh = [
            family(route),
            0,
            src_len,
            0,
            RT_TABLE_UNSPEC,
            0,
            0,
            FR_ACT_TO_TBL,
            0,
            0,
            0,
            0,
        ];
        let mut m = header(kind, flags, seq, &frh);
        attribute(&mut m, selector, value);
        attribute(&mut m, FRA_TABLE, &route.table().to_ne_bytes());
        attribute(&mut m, FRA_PRIORITY, &RULE_PRIORITY.to_ne_bytes());
        finish(m)
    }

    /// `ip -6 addr replace <address>/<len> dev <if_index> valid_lft .. preferred_lft .. nodad`
    pub(super) fn address_message(seq: u32, if_index: u32, address: &Ipv6Address) -> Vec<u8> {
        // family, prefixlen, flags, scope (the kernel sets it), index (u32)
        let mut ifaddrmsg = vec![AF_INET6, address.prefix_len, IFA_F_NODAD, 0];
        ifaddrmsg.extend_from_slice(&if_index.to_ne_bytes());
        let mut m = header(RTM_NEWADDR, NLM_F_CREATE | NLM_F_REPLACE, seq, &ifaddrmsg);
        attribute(&mut m, IFA_LOCAL, &address.address.octets());
        attribute(&mut m, IFA_ADDRESS, &address.address.octets());
        // struct ifa_cacheinfo: preferred, valid, and two times that the kernel sets
        let lifetimes = [address.preferred, address.valid, 0, 0].map(u32::to_ne_bytes);
        attribute(&mut m, IFA_CACHEINFO, &lifetimes.concat());
        finish(m)
    }

    /// The kernel's verdict on request `seq`, read from one datagram: `Ok` for an
    /// acknowledgement, the kernel's errno otherwise. A datagram without the
    /// acknowledgement of `seq` is an error too.
    pub(super) fn parse_ack(mut datagram: &[u8], seq: u32) -> io::Result<()> {
        while datagram.len() >= NLMSG_HDRLEN {
            let len =
                u32::from_ne_bytes([datagram[0], datagram[1], datagram[2], datagram[3]]) as usize;
            if len < NLMSG_HDRLEN || len > datagram.len() {
                break;
            }
            let kind = u16::from_ne_bytes([datagram[4], datagram[5]]);
            let msg_seq =
                u32::from_ne_bytes([datagram[8], datagram[9], datagram[10], datagram[11]]);
            if kind == NLMSG_ERROR && msg_seq == seq && len >= NLMSG_HDRLEN + 4 {
                let code =
                    i32::from_ne_bytes([datagram[16], datagram[17], datagram[18], datagram[19]]);
                return match code {
                    0 => Ok(()),
                    e => Err(io::Error::from_raw_os_error(e.saturating_neg())),
                };
            }
            // Messages are aligned to four octets.
            let next = (len + 3) & !3;
            if next >= datagram.len() {
                break;
            }
            datagram = &datagram[next..];
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no netlink acknowledgement in the kernel's answer",
        ))
    }
}

/// Programs `route`: the default route in the session's table, then the rule
/// sending the session address's packets to it. Both are idempotent: the route
/// replaces one already there, and a rule already there is success.
///
/// # Errors
///
/// The kernel's error (`EPERM` without `CAP_NET_ADMIN`, `ENETDOWN` while the
/// interface is down), or a socket error.
#[cfg(target_os = "linux")]
pub fn install(route: &SessionRoute) -> io::Result<()> {
    use wire::{interface_rule_message, route_message, rule_message, Op};

    let there_is_ok = |result: io::Result<()>| match result {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        other => other,
    };
    let mut link = linux::RouteSocket::open()?;
    link.request(|seq| route_message(Op::Add, seq, route))?;
    there_is_ok(link.request(|seq| rule_message(Op::Add, seq, route)))?;
    if route.address.is_ipv6() {
        there_is_ok(link.request(|seq| interface_rule_message(Op::Add, seq, route)))?;
    }
    Ok(())
}

/// Sets an IPv6 address of the interface, or its new lifetimes.
///
/// # Errors
///
/// The kernel's error (`EPERM` without `CAP_NET_ADMIN`, `EACCES` where IPv6 is off), or a
/// socket error.
#[cfg(target_os = "linux")]
pub fn set_ipv6_address(if_index: u32, address: &Ipv6Address) -> io::Result<()> {
    linux::RouteSocket::open()?.request(|seq| wire::address_message(seq, if_index, address))
}

/// Removes what [`install`] programmed for `route`. A rule or route already
/// gone is success: the kernel drops the route itself when the interface goes.
///
/// # Errors
///
/// The kernel's error, or a socket error.
#[cfg(target_os = "linux")]
pub fn remove(route: &SessionRoute) -> io::Result<()> {
    use wire::{interface_rule_message, route_message, rule_message, Op};

    let mut link = linux::RouteSocket::open()?;
    if route.address.is_ipv6() {
        gone_is_ok(link.request(|seq| interface_rule_message(Op::Remove, seq, route)))?;
    }
    let rule = gone_is_ok(link.request(|seq| rule_message(Op::Remove, seq, route)));
    let default = gone_is_ok(link.request(|seq| route_message(Op::Remove, seq, route)));
    rule.and(default)
}

/// `ENOENT` (no such rule) and `ESRCH` (no such route) mean it is already gone.
#[cfg(target_os = "linux")]
fn gone_is_ok(result: io::Result<()>) -> io::Result<()> {
    const ESRCH: i32 = 3;
    match result {
        Err(e) if e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(ESRCH) => Ok(()),
        other => other,
    }
}

/// Policy routing is programmed over rtnetlink, which only Linux has.
///
/// # Errors
///
/// Always [`io::ErrorKind::Unsupported`].
#[cfg(not(target_os = "linux"))]
pub fn install(_route: &SessionRoute) -> io::Result<()> {
    Err(unsupported())
}

/// Policy routing is programmed over rtnetlink, which only Linux has.
///
/// # Errors
///
/// Always [`io::ErrorKind::Unsupported`].
#[cfg(not(target_os = "linux"))]
pub fn remove(_route: &SessionRoute) -> io::Result<()> {
    Err(unsupported())
}

/// Addresses with lifetimes are set over rtnetlink, which only Linux has.
///
/// # Errors
///
/// Always [`io::ErrorKind::Unsupported`].
#[cfg(not(target_os = "linux"))]
pub fn set_ipv6_address(_if_index: u32, _address: &Ipv6Address) -> io::Result<()> {
    Err(unsupported())
}

#[cfg(not(target_os = "linux"))]
fn unsupported() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "policy routing for a PDU session's interface needs rtnetlink (Linux)",
    )
}

/// [`install`], run on tokio's blocking pool (#659). An rtnetlink request is
/// a blocking socket call with a read timeout of 2 s; the kernel answers it
/// inside `send`, so it takes microseconds, but an answer that never came would
/// otherwise hold an async worker for the whole timeout.
///
/// # Errors
///
/// As [`install`]; a panic of the blocking task is returned as an error.
pub async fn install_off_runtime(route: SessionRoute) -> io::Result<()> {
    blocking(move || install(&route)).await
}

/// [`remove`], run on tokio's blocking pool, as [`install_off_runtime`].
///
/// # Errors
///
/// As [`remove`]; a panic of the blocking task is returned as an error.
pub async fn remove_off_runtime(route: SessionRoute) -> io::Result<()> {
    blocking(move || remove(&route)).await
}

/// [`set_ipv6_address`], run on tokio's blocking pool, as [`install_off_runtime`].
///
/// # Errors
///
/// As [`set_ipv6_address`]; a panic of the blocking task is returned as an error.
pub async fn set_ipv6_address_off_runtime(if_index: u32, address: Ipv6Address) -> io::Result<()> {
    blocking(move || set_ipv6_address(if_index, &address)).await
}

/// Lets the UE and not the kernel set the IPv6 addresses of the interface: no link-local
/// address of the kernel's choice, no Router Solicitations of its own. It also turns IPv6
/// on where the host has it off for new interfaces. A failure (a read-only `/proc/sys`)
/// is returned after all of it was tried.
///
/// # Errors
///
/// The first error of writing one of the settings.
pub fn take_ipv6_from_kernel(if_name: &str) -> io::Result<()> {
    // Off first: that removes the address the kernel has made already.
    let settings = [
        ("disable_ipv6", "1"),
        ("addr_gen_mode", "1"),
        ("accept_ra", "0"),
        ("disable_ipv6", "0"),
    ];
    let mut result = Ok(());
    for (setting, value) in settings {
        let path = format!("/proc/sys/net/ipv6/conf/{if_name}/{setting}");
        result = result.and(std::fs::write(path, value));
    }
    result
}

async fn blocking(f: impl FnOnce() -> io::Result<()> + Send + 'static) -> io::Result<()> {
    tokio::task::spawn_blocking(f)
        .await
        .unwrap_or_else(|e| Err(io::Error::other(e)))
}

#[cfg(target_os = "linux")]
mod linux {
    use std::io::{self, Read};
    use std::time::Duration;

    use socket2::{Domain, Protocol, Socket, Type};

    use super::wire::parse_ack;

    const AF_NETLINK: i32 = 16;
    const NETLINK_ROUTE: i32 = 0;
    /// The kernel acknowledges a request before `send` returns; the timeout
    /// only bounds a kernel that never answers.
    const ACK_TIMEOUT: Duration = Duration::from_secs(2);

    /// An rtnetlink socket: one request, one acknowledgement.
    pub(super) struct RouteSocket {
        socket: Socket,
        seq: u32,
    }

    impl RouteSocket {
        pub(super) fn open() -> io::Result<Self> {
            // Netlink does not tell datagram sockets from raw ones (netlink(7)).
            let socket = Socket::new(
                Domain::from(AF_NETLINK),
                Type::DGRAM,
                Some(Protocol::from(NETLINK_ROUTE)),
            )?;
            socket.set_read_timeout(Some(ACK_TIMEOUT))?;
            Ok(Self { socket, seq: 0 })
        }

        /// Sends the message `build` makes for the next sequence number and
        /// reads the kernel's verdict on it.
        pub(super) fn request(&mut self, build: impl FnOnce(u32) -> Vec<u8>) -> io::Result<()> {
            self.seq = self.seq.wrapping_add(1);
            let message = build(self.seq);
            let sent = self.socket.send(&message)?;
            if sent != message.len() {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short write on the rtnetlink socket",
                ));
            }
            let mut answer = [0u8; 1024];
            let n = (&self.socket).read(&mut answer)?;
            parse_ack(&answer[..n], self.seq)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::wire::*;
    use super::*;

    const ROUTE: SessionRoute = SessionRoute {
        if_index: 7,
        if_name: String::new(),
        address: IpAddr::V4(std::net::Ipv4Addr::new(10, 45, 0, 2)),
    };

    /// #866: the IPv6 messages octet by octet, against numbers from the Linux uapi headers:
    /// AF_INET6 10, RTM_NEWADDR 20, IFA_ADDRESS 1, IFA_LOCAL 2, IFA_CACHEINFO 6,
    /// IFA_F_NODAD 2, FRA_OIFNAME 17.
    #[test]
    fn the_ipv6_messages_match_the_uapi_numbers_866() {
        fn attribute(kind: u16, payload: &[u8]) -> Vec<u8> {
            let mut m = (4 + payload.len() as u16).to_ne_bytes().to_vec();
            m.extend(kind.to_ne_bytes());
            m.extend(payload);
            while m.len() % 4 != 0 {
                m.push(0);
            }
            m
        }
        fn golden(kind: u16, flags: u16, body: &[Vec<u8>]) -> Vec<u8> {
            let body = body.concat();
            let mut m = (16 + body.len() as u32).to_ne_bytes().to_vec();
            m.extend(kind.to_ne_bytes());
            m.extend(flags.to_ne_bytes());
            m.extend(9u32.to_ne_bytes());
            m.extend([0; 4]);
            m.extend(body);
            m
        }
        let address: Ipv6Addr = "2001:db8::2a".parse().unwrap();
        let route = SessionRoute {
            if_name: "uesimtun0".to_string(),
            address: address.into(),
            ..ROUTE
        };
        let table = attribute(15, &1_313_275_911u32.to_ne_bytes());
        let priority = attribute(6, &20039u32.to_ne_bytes());
        assert_eq!(
            route_message(Op::Add, 9, &route),
            golden(
                24,
                0x505,
                &[
                    vec![10, 0, 0, 0, 0, 4, 253, 1, 0, 0, 0, 0],
                    attribute(4, &7u32.to_ne_bytes()),
                    table.clone()
                ]
            )
        );
        assert_eq!(
            rule_message(Op::Add, 9, &route),
            golden(
                32,
                0x605,
                &[
                    vec![10, 0, 128, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                    attribute(2, &address.octets()),
                    table.clone(),
                    priority.clone()
                ]
            )
        );
        assert_eq!(
            interface_rule_message(Op::Remove, 9, &route),
            golden(
                33,
                0x5,
                &[
                    vec![10, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                    attribute(17, b"uesimtun0\0"),
                    table,
                    priority
                ]
            )
        );
        let mut ifaddrmsg = vec![10, 128, 2, 0];
        ifaddrmsg.extend(7u32.to_ne_bytes());
        let lifetimes = [3600u32, 7200, 0, 0].map(u32::to_ne_bytes).concat();
        let set = Ipv6Address {
            address,
            prefix_len: 128,
            valid: 7200,
            preferred: 3600,
        };
        assert_eq!(
            address_message(9, 7, &set),
            golden(
                20,
                0x505,
                &[
                    ifaddrmsg,
                    attribute(2, &address.octets()),
                    attribute(1, &address.octets()),
                    attribute(6, &lifetimes)
                ]
            )
        );
    }

    fn u16_at(m: &[u8], at: usize) -> u16 {
        u16::from_ne_bytes([m[at], m[at + 1]])
    }

    fn u32_at(m: &[u8], at: usize) -> u32 {
        u32::from_ne_bytes([m[at], m[at + 1], m[at + 2], m[at + 3]])
    }

    /// The attributes after the netlink and family headers, as (type, payload).
    fn attributes(m: &[u8]) -> Vec<(u16, [u8; 4])> {
        let mut out = Vec::new();
        let mut at = NLMSG_HDRLEN + 12;
        while at + 8 <= m.len() {
            assert_eq!(u16_at(m, at), 8, "every attribute here is 8 octets");
            out.push((
                u16_at(m, at + 2),
                [m[at + 4], m[at + 5], m[at + 6], m[at + 7]],
            ));
            at += 8;
        }
        assert_eq!(at, m.len(), "no trailing octets");
        out
    }

    #[test]
    fn the_table_is_the_base_plus_the_interface_index() {
        assert_eq!(ROUTE.table(), 0x4E47_0007);
        assert_ne!(
            ROUTE.table(),
            SessionRoute {
                if_index: 8,
                ..ROUTE
            }
            .table(),
            "two interfaces never share a table"
        );
    }

    /// `ip route add default dev <7> table <T>`: RTM_NEWROUTE, create or
    /// replace, an IPv4 /0 unicast link-scope route with the output interface
    /// and the table as attributes.
    #[test]
    fn the_route_message_is_a_default_route_through_the_interface_in_its_table() {
        let m = route_message(Op::Add, 3, &ROUTE);
        assert_eq!(u32_at(&m, 0) as usize, m.len(), "nlmsg_len");
        assert_eq!(u16_at(&m, 4), RTM_NEWROUTE);
        assert_eq!(
            u16_at(&m, 6),
            NLM_F_REQUEST | NLM_F_ACK | NLM_F_CREATE | NLM_F_REPLACE
        );
        assert_eq!(u32_at(&m, 8), 3, "nlmsg_seq");
        assert_eq!(
            &m[16..28],
            &[
                AF_INET,
                0,
                0,
                0,
                RT_TABLE_UNSPEC,
                RTPROT_STATIC,
                RT_SCOPE_LINK,
                RTN_UNICAST,
                0,
                0,
                0,
                0
            ],
            "rtmsg: an IPv4 default route, dst_len 0"
        );
        assert_eq!(
            attributes(&m),
            vec![
                (RTA_OIF, 7u32.to_ne_bytes()),
                (RTA_TABLE, 0x4E47_0007u32.to_ne_bytes()),
            ]
        );
    }

    /// `ip rule add from 10.45.0.2/32 lookup <T> pref <P>`: RTM_NEWRULE,
    /// exclusive, src_len 32, action "to table".
    #[test]
    fn the_rule_message_sends_the_session_address_to_its_table() {
        let m = rule_message(Op::Add, 4, &ROUTE);
        assert_eq!(u32_at(&m, 0) as usize, m.len(), "nlmsg_len");
        assert_eq!(u16_at(&m, 4), RTM_NEWRULE);
        assert_eq!(
            u16_at(&m, 6),
            NLM_F_REQUEST | NLM_F_ACK | NLM_F_CREATE | NLM_F_EXCL
        );
        assert_eq!(u32_at(&m, 8), 4, "nlmsg_seq");
        assert_eq!(
            &m[16..28],
            &[
                AF_INET,
                0,
                32,
                0,
                RT_TABLE_UNSPEC,
                0,
                0,
                FR_ACT_TO_TBL,
                0,
                0,
                0,
                0
            ],
            "fib_rule_hdr: from a /32, to a table"
        );
        assert_eq!(
            attributes(&m),
            vec![
                (FRA_SRC, [10, 45, 0, 2]),
                (FRA_TABLE, 0x4E47_0007u32.to_ne_bytes()),
                (FRA_PRIORITY, RULE_PRIORITY.to_ne_bytes()),
            ]
        );
    }

    /// **#659** (1): the messages octet by octet against numbers written out
    /// from the Linux uapi headers, not from this module's constants, so a
    /// wrong constant fails here even where the layout tests above agree with
    /// it. `linux/netlink.h`: NLM_F_REQUEST 0x1, NLM_F_ACK 0x4, NLM_F_REPLACE
    /// 0x100, NLM_F_EXCL 0x200, NLM_F_CREATE 0x400, NLMSG_ERROR 2.
    /// `linux/rtnetlink.h`: RTM_NEWROUTE 24, RTM_DELROUTE 25, RTM_NEWRULE 32,
    /// RTM_DELRULE 33, RT_TABLE_UNSPEC 0, RTPROT_STATIC 4, RT_SCOPE_LINK 253,
    /// RTN_UNICAST 1, RTA_OIF 4, RTA_TABLE 15. `linux/fib_rules.h`:
    /// FR_ACT_TO_TBL 1, FRA_SRC 2, FRA_PRIORITY 6, FRA_TABLE 15. AF_INET 2.
    /// The rule is `ip rule add from 10.45.0.2/32 lookup 1313275911 pref
    /// 20039` (table 0x4E47_0007, the interface index 7).
    ///
    /// REVERT-VERIFIED (specs/evidence-652): with FRA_PRIORITY set to 7 (the
    /// wrong uapi value), this fails at "rule add"; the layout tests pass.
    #[test]
    fn the_messages_match_the_uapi_numbers_659() {
        fn ne16(v: u16) -> [u8; 2] {
            v.to_ne_bytes()
        }
        fn ne32(v: u32) -> [u8; 4] {
            v.to_ne_bytes()
        }
        fn golden(
            kind: u16,
            flags: u16,
            seq: u32,
            family: [u8; 12],
            attrs: &[(u16, [u8; 4])],
        ) -> Vec<u8> {
            let len = 16 + 12 + 8 * attrs.len();
            let mut m = Vec::new();
            m.extend(ne32(len as u32));
            m.extend(ne16(kind));
            m.extend(ne16(flags));
            m.extend(ne32(seq));
            m.extend(ne32(0));
            m.extend(family);
            for (kind, payload) in attrs {
                m.extend(ne16(8));
                m.extend(ne16(*kind));
                m.extend(payload);
            }
            m
        }
        let table = ne32(1_313_275_911);
        let rtmsg = [2, 0, 0, 0, 0, 4, 253, 1, 0, 0, 0, 0];
        let frh = [2, 0, 32, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        let route_attrs = [(4, ne32(7)), (15, table)];
        let rule_attrs = [(2, [10, 45, 0, 2]), (15, table), (6, ne32(20039))];
        assert_eq!(
            route_message(Op::Add, 9, &ROUTE),
            golden(24, 0x1 | 0x4 | 0x400 | 0x100, 9, rtmsg, &route_attrs),
            "route add"
        );
        assert_eq!(
            route_message(Op::Remove, 9, &ROUTE),
            golden(25, 0x1 | 0x4, 9, rtmsg, &route_attrs),
            "route del"
        );
        assert_eq!(
            rule_message(Op::Add, 9, &ROUTE),
            golden(32, 0x1 | 0x4 | 0x400 | 0x200, 9, frh, &rule_attrs),
            "rule add"
        );
        assert_eq!(
            rule_message(Op::Remove, 9, &ROUTE),
            golden(33, 0x1 | 0x4, 9, frh, &rule_attrs),
            "rule del"
        );
        assert_eq!(NLMSG_ERROR, 2, "the acknowledgement's type");
        assert_eq!(RULE_PRIORITY, 20039);
    }

    /// **#659** (1), on Linux: the constants `libc` also defines agree with it.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_constants_match_libc_659() {
        assert_eq!(RTM_NEWROUTE, libc::RTM_NEWROUTE);
        assert_eq!(RTM_DELROUTE, libc::RTM_DELROUTE);
        assert_eq!(RTM_NEWRULE, libc::RTM_NEWRULE);
        assert_eq!(RTM_DELRULE, libc::RTM_DELRULE);
        assert_eq!(RT_TABLE_UNSPEC, libc::RT_TABLE_UNSPEC);
        assert_eq!(RTPROT_STATIC, libc::RTPROT_STATIC);
        assert_eq!(RT_SCOPE_LINK, libc::RT_SCOPE_LINK);
        assert_eq!(RTN_UNICAST, libc::RTN_UNICAST);
        assert_eq!(RTA_OIF, libc::RTA_OIF);
        assert_eq!(RTA_TABLE, libc::RTA_TABLE);
        assert_eq!(i32::from(AF_INET), libc::AF_INET);
        assert_eq!(i32::from(AF_INET6), libc::AF_INET6);
        assert_eq!(RTM_NEWADDR, libc::RTM_NEWADDR);
        assert_eq!(IFA_ADDRESS, libc::IFA_ADDRESS);
        assert_eq!(IFA_LOCAL, libc::IFA_LOCAL);
        assert_eq!(IFA_CACHEINFO, libc::IFA_CACHEINFO);
        assert_eq!(u32::from(IFA_F_NODAD), libc::IFA_F_NODAD);
    }

    /// Removal names exactly what was added, with no create flag.
    #[test]
    fn the_remove_messages_name_the_same_route_and_rule() {
        let add = route_message(Op::Add, 1, &ROUTE);
        let del = route_message(Op::Remove, 1, &ROUTE);
        assert_eq!(u16_at(&del, 4), RTM_DELROUTE);
        assert_eq!(u16_at(&del, 6), NLM_F_REQUEST | NLM_F_ACK);
        assert_eq!(&del[8..], &add[8..], "the same route");

        let add = rule_message(Op::Add, 1, &ROUTE);
        let del = rule_message(Op::Remove, 1, &ROUTE);
        assert_eq!(u16_at(&del, 4), RTM_DELRULE);
        assert_eq!(u16_at(&del, 6), NLM_F_REQUEST | NLM_F_ACK);
        assert_eq!(&del[8..], &add[8..], "the same rule");
    }

    /// An NLMSG_ERROR answer for `seq` carrying `code`.
    fn ack(seq: u32, code: i32) -> Vec<u8> {
        let mut m = Vec::new();
        m.extend_from_slice(&36u32.to_ne_bytes());
        m.extend_from_slice(&NLMSG_ERROR.to_ne_bytes());
        m.extend_from_slice(&0u16.to_ne_bytes());
        m.extend_from_slice(&seq.to_ne_bytes());
        m.extend_from_slice(&0u32.to_ne_bytes());
        m.extend_from_slice(&code.to_ne_bytes());
        m.extend_from_slice(&[0u8; 16]); // the request's header, echoed
        m
    }

    #[test]
    fn an_acknowledgement_is_success_and_an_errno_is_that_error() {
        assert!(parse_ack(&ack(5, 0), 5).is_ok());
        // EEXIST 17, ENOENT 2, EPERM 1, as the kernel sends them: negated.
        let exists = parse_ack(&ack(5, -17), 5).unwrap_err();
        assert_eq!(exists.kind(), io::ErrorKind::AlreadyExists);
        let gone = parse_ack(&ack(5, -2), 5).unwrap_err();
        assert_eq!(gone.kind(), io::ErrorKind::NotFound);
        let denied = parse_ack(&ack(5, -1), 5).unwrap_err();
        assert_eq!(denied.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn an_answer_without_the_acknowledgement_is_an_error() {
        assert!(parse_ack(&[], 5).is_err(), "empty");
        assert!(parse_ack(&ack(4, 0), 5).is_err(), "another request's");
        assert!(parse_ack(&ack(5, 0)[..18], 5).is_err(), "cut short");
        // The acknowledgement after another message in the same datagram.
        let mut two = ack(4, -1);
        two.extend_from_slice(&ack(5, 0));
        assert!(parse_ack(&two, 5).is_ok());
    }
}
