//! IPv6 Stateless Address Autoconfiguration of a PDU session (TS 23.501 §5.8.2.2.3,
//! RFC 4862, #866).
//!
//! The network gives an interface identifier for the link-local address in the PDU
//! SESSION ESTABLISHMENT ACCEPT, and the prefix in a Router Advertisement over the
//! session. The UE does this part itself and not the kernel, which would choose
//! another link-local address and may be set to ignore Router Advertisements.

use std::net::Ipv6Addr;
use std::time::{Duration, Instant};

const HEADER_LEN: usize = 40;
const ICMPV6: u8 = 58;
const ROUTER_SOLICITATION: u8 = 133;
const ROUTER_ADVERTISEMENT: u8 = 134;
const PREFIX_INFORMATION: u8 = 3;
/// All routers on the link
const ALL_ROUTERS: Ipv6Addr = Ipv6Addr::new(0xFF02, 0, 0, 0, 0, 0, 0, 2);
/// RFC 7559 §2: the first interval, which doubles up to the longest one
const FIRST_INTERVAL: Duration = Duration::from_secs(4);
const LONGEST_INTERVAL: Duration = Duration::from_secs(3600);

/// The link-local address of an interface identifier.
#[must_use]
pub fn link_local(interface_id: [u8; 8]) -> Ipv6Addr {
    with_prefix([0xFE, 0x80, 0, 0, 0, 0, 0, 0], interface_id)
}

fn with_prefix(prefix: [u8; 8], interface_id: [u8; 8]) -> Ipv6Addr {
    let mut octets = [0; 16];
    octets[..8].copy_from_slice(&prefix);
    octets[8..].copy_from_slice(&interface_id);
    Ipv6Addr::from(octets)
}

/// The ICMPv6 checksum over the pseudo-header and `message` (RFC 8200 §8.1). It is 0
/// for a message with a good checksum in it.
fn checksum(source: &[u8], destination: &[u8], message: &[u8]) -> u16 {
    let length = (message.len() as u32).to_be_bytes();
    let next = [0, 0, 0, ICMPV6];
    let parts = [source, destination, &length, &next, message];
    let mut sum: u32 = parts
        .iter()
        .flat_map(|part| part.chunks(2))
        .map(|c| u32::from(u16::from_be_bytes([c[0], c.get(1).copied().unwrap_or(0)])))
        .sum();
    while sum >> 16 != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// An IPv6 packet with one ICMPv6 message, whose checksum octets are 0.
fn icmpv6_packet(source: Ipv6Addr, destination: Ipv6Addr, mut message: Vec<u8>) -> Vec<u8> {
    let sum = checksum(&source.octets(), &destination.octets(), &message);
    message[2..4].copy_from_slice(&sum.to_be_bytes());
    let mut packet = vec![0x60, 0, 0, 0];
    packet.extend((message.len() as u16).to_be_bytes());
    packet.extend([ICMPV6, 255]);
    packet.extend(source.octets());
    packet.extend(destination.octets());
    packet.extend(message);
    packet
}

/// A prefix for address autoconfiguration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prefix {
    /// The /64 prefix
    pub prefix: [u8; 8],
    /// Valid lifetime in seconds, `u32::MAX` for ever
    pub valid: u32,
    /// Preferred lifetime in seconds
    pub preferred: u32,
}

/// What the UE uses of a Router Advertisement (RFC 4861 §4.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterAdvertisement {
    /// Whether the router is a default router: its lifetime is not 0
    pub default_router: bool,
    /// The prefixes that the UE can make an address of
    pub prefixes: Vec<Prefix>,
}

impl RouterAdvertisement {
    /// Whether `packet` says it is a Router Advertisement, good or not.
    #[must_use]
    pub fn is_one(packet: &[u8]) -> bool {
        packet.len() > HEADER_LEN
            && packet[0] >> 4 == 6
            && packet[6] == ICMPV6
            && packet[HEADER_LEN] == ROUTER_ADVERTISEMENT
    }

    /// Reads one, with the checks of RFC 4861 §6.1.2 and of RFC 4862 §5.5.3.
    #[must_use]
    pub fn parse(packet: &[u8]) -> Option<Self> {
        if !Self::is_one(packet) {
            return None;
        }
        let length = usize::from(u16::from_be_bytes([packet[4], packet[5]]));
        let message = packet.get(HEADER_LEN..HEADER_LEN + length)?;
        let (source, destination) = (&packet[8..24], &packet[24..40]);
        let from_link_local = source[0] == 0xFE && source[1] & 0xC0 == 0x80;
        if packet[7] != 255
            || !from_link_local
            || message.len() < 16
            || message[1] != 0
            || checksum(source, destination, message) != 0
        {
            return None;
        }
        let mut prefixes = Vec::new();
        let mut options = &message[16..];
        while !options.is_empty() {
            let len = usize::from(*options.get(1)?) * 8;
            if len == 0 {
                return None;
            }
            let (option, rest) = options.split_at_checked(len)?;
            options = rest;
            if option[0] == PREFIX_INFORMATION && len == 32 {
                prefixes.extend(Self::autoconfiguration_prefix(option));
            }
        }
        Some(Self {
            default_router: message[6..8] != [0, 0],
            prefixes,
        })
    }

    /// The prefix of a Prefix Information option, if it is for autoconfiguration.
    fn autoconfiguration_prefix(option: &[u8]) -> Option<Prefix> {
        let u32_at = |at: usize| {
            u32::from_be_bytes([option[at], option[at + 1], option[at + 2], option[at + 3]])
        };
        let (valid, preferred) = (u32_at(4), u32_at(8));
        let autonomous = option[3] & 0x40 != 0;
        let link_local = option[16] == 0xFE && option[17] & 0xC0 == 0x80;
        if !autonomous || option[2] != 64 || link_local || valid == 0 || preferred > valid {
            return None;
        }
        let mut prefix = [0; 8];
        prefix.copy_from_slice(&option[16..24]);
        Some(Prefix {
            prefix,
            valid,
            preferred,
        })
    }
}

/// The IPv6 side of one PDU session.
#[derive(Debug)]
pub struct Autoconfiguration {
    interface_id: [u8; 8],
    /// When the next Router Solicitation is due, and the interval after it
    next: Option<(Instant, Duration)>,
    /// Router Solicitations sent
    pub sent: u32,
}

impl Autoconfiguration {
    /// Starts with a Router Solicitation due at `now`.
    #[must_use]
    pub fn new(interface_id: [u8; 8], now: Instant) -> Self {
        Self {
            interface_id,
            next: Some((now, FIRST_INTERVAL)),
            sent: 0,
        }
    }

    /// The link-local address of the session.
    #[must_use]
    pub fn link_local(&self) -> Ipv6Addr {
        link_local(self.interface_id)
    }

    /// The address in `prefix`. The UE uses the identifier of the network here too.
    #[must_use]
    pub fn address(&self, prefix: &Prefix) -> Ipv6Addr {
        with_prefix(prefix.prefix, self.interface_id)
    }

    /// When [`Self::solicitation`] has something to send.
    #[must_use]
    pub fn due(&self) -> Option<Instant> {
        self.next.map(|(at, _)| at)
    }

    /// The Router Solicitation to send if one is due at `now`.
    pub fn solicitation(&mut self, now: Instant) -> Option<Vec<u8>> {
        let (at, interval) = self.next?;
        if now < at {
            return None;
        }
        self.next = Some((now + interval, (interval * 2).min(LONGEST_INTERVAL)));
        self.sent += 1;
        // No source link-layer address: the link has none.
        let message = vec![ROUTER_SOLICITATION, 0, 0, 0, 0, 0, 0, 0];
        Some(icmpv6_packet(self.link_local(), ALL_ROUTERS, message))
    }

    /// An advertisement of a default router ends the solicitations (RFC 7559 §2).
    pub fn on_advertisement(&mut self, advertisement: &RouterAdvertisement) {
        if advertisement.default_router {
            self.next = None;
        }
    }
}

/// A Router Advertisement as an SMF sends it, for tests.
#[doc(hidden)]
#[must_use]
pub fn router_advertisement(router_lifetime: u16, options: &[u8]) -> Vec<u8> {
    let mut message = vec![ROUTER_ADVERTISEMENT, 0, 0, 0, 64, 0];
    message.extend(router_lifetime.to_be_bytes());
    message.extend([0; 8]);
    message.extend(options);
    icmpv6_packet(
        link_local([0, 0, 0, 0, 0, 0, 0, 1]),
        Ipv6Addr::new(0xFF02, 0, 0, 0, 0, 0, 0, 1),
        message,
    )
}

/// A Prefix Information option, for tests.
#[doc(hidden)]
#[must_use]
pub fn prefix_option(
    length: u8,
    flags: u8,
    valid: u32,
    preferred: u32,
    prefix: Ipv6Addr,
) -> Vec<u8> {
    let mut option = vec![PREFIX_INFORMATION, 4, length, flags];
    option.extend(valid.to_be_bytes());
    option.extend(preferred.to_be_bytes());
    option.extend([0; 4]);
    option.extend(prefix.octets());
    option
}

#[cfg(test)]
mod tests {
    use super::*;

    const IID: [u8; 8] = [0x02, 0, 0, 0, 0, 0, 0, 0x2A];
    const DOC: Ipv6Addr = Ipv6Addr::new(0x2001, 0xDB8, 1, 2, 0, 0, 0, 0);

    fn good_prefix() -> Vec<u8> {
        prefix_option(64, 0x40, 7200, 3600, DOC)
    }

    /// #866: fe80::/64 with the identifier of the network, and the octets of a Router
    /// Solicitation, with a checksum computed apart from this code.
    #[test]
    fn a_router_solicitation_comes_from_the_given_identifier_866() {
        let now = Instant::now();
        let mut slaac = Autoconfiguration::new(IID, now);
        assert_eq!(slaac.link_local().to_string(), "fe80::200:0:0:2a");
        let packet = slaac.solicitation(now).unwrap();
        assert_eq!(packet[..8], [0x60, 0, 0, 0, 0, 8, 58, 255]);
        assert_eq!(packet[8..24], slaac.link_local().octets());
        assert_eq!(packet[24..40], ALL_ROUTERS.octets());
        assert_eq!(packet[40..], [133, 0, 0x7B, 0x0D, 0, 0, 0, 0]);
    }

    /// #866, RFC 7559: the solicitations go on at 4, 8, 16 s until a default router
    /// answers.
    #[test]
    fn solicitations_are_repeated_until_a_router_answers_866() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut slaac = Autoconfiguration::new(IID, start);
        for (s, sent) in [
            (0, true),
            (3, false),
            (4, true),
            (11, false),
            (12, true),
            (28, true),
        ] {
            assert_eq!(slaac.solicitation(at(s)).is_some(), sent, "after {s} s");
        }
        for _ in 0..20 {
            let due = slaac.due().unwrap();
            assert!(slaac.solicitation(due).is_some());
            assert!(slaac.due().unwrap() - due <= LONGEST_INTERVAL);
        }
        let mut advertisement = RouterAdvertisement {
            default_router: false,
            prefixes: Vec::new(),
        };
        slaac.on_advertisement(&advertisement);
        assert!(slaac.due().is_some(), "not a default router");
        advertisement.default_router = true;
        slaac.on_advertisement(&advertisement);
        assert_eq!(slaac.due(), None);
    }

    /// #866: the prefix of an advertisement gives the global address.
    #[test]
    fn an_advertisement_gives_the_global_address_866() {
        // An MTU option before the prefix
        let options = [vec![5, 1, 0, 0, 0, 0, 5, 0], good_prefix()].concat();
        let advertisement = RouterAdvertisement::parse(&router_advertisement(1800, &options));
        let prefix = Prefix {
            prefix: [0x20, 0x01, 0x0D, 0xB8, 0, 1, 0, 2],
            valid: 7200,
            preferred: 3600,
        };
        assert_eq!(
            advertisement,
            Some(RouterAdvertisement {
                default_router: true,
                prefixes: vec![prefix]
            })
        );
        let slaac = Autoconfiguration::new(IID, Instant::now());
        assert_eq!(slaac.address(&prefix).to_string(), "2001:db8:1:2:200::2a");
        let no_router = RouterAdvertisement::parse(&router_advertisement(0, &options));
        assert!(!no_router.unwrap().default_router);
    }

    /// #866, RFC 4862 §5.5.3: prefixes that give no address.
    #[test]
    fn a_prefix_that_is_not_for_autoconfiguration_is_left_866() {
        let link_local = Ipv6Addr::new(0xFE80, 0, 0, 0, 0, 0, 0, 0);
        for option in [
            prefix_option(64, 0x80, 7200, 3600, DOC),
            prefix_option(63, 0x40, 7200, 3600, DOC),
            prefix_option(64, 0x40, 0, 0, DOC),
            prefix_option(64, 0x40, 100, 101, DOC),
            prefix_option(64, 0x40, 7200, 3600, link_local),
        ] {
            let packet = router_advertisement(1800, &option);
            let parsed = RouterAdvertisement::parse(&packet).expect("a good message");
            assert!(parsed.prefixes.is_empty(), "{option:02x?}");
        }
    }

    /// #866, RFC 4861 §6.1.2: messages that are discarded.
    #[test]
    fn a_wrong_advertisement_is_discarded_866() {
        let good = router_advertisement(1800, &good_prefix());
        assert!(RouterAdvertisement::parse(&good).is_some());
        // Hop limit, a source that is not link-local, the code, the checksum
        for (at, value) in [(7, 254), (8, 0x20), (41, 1), (43, good[43] ^ 1)] {
            let mut bad = good.clone();
            bad[at] = value;
            assert_eq!(RouterAdvertisement::parse(&bad), None, "octet {at}");
        }
        for len in 0..good.len() {
            assert_eq!(RouterAdvertisement::parse(&good[..len]), None, "{len}");
        }
        // An option of length 0, one past the end, half an option
        for options in [
            &[3, 0, 0, 0, 0, 0, 0, 0][..],
            &[3, 4, 0, 0, 0, 0, 0, 0],
            &[1],
        ] {
            let packet = router_advertisement(1800, options);
            assert_eq!(RouterAdvertisement::parse(&packet), None, "{options:?}");
        }
    }
}
