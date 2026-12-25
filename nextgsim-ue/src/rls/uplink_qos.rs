//! Uplink classification: which QoS flow a packet from the UE belongs to
//! (TS 24.501 §6.2.5.1.3).
//!
//! The QoS rules are tried in increasing order of their precedence value, each with its
//! packet filters for the uplink or for both directions. The first rule with a matching
//! filter gives the QFI. A packet that matches no rule is discarded.

use nextgsim_nas::messages::sm::qos::{PacketFilter, PacketFilterComponent, PacketFilterDirection};
use nextgsim_nas::messages::sm::PduSessionTypeValue;

use crate::nas::sm::qos::AuthorizedQosRule;

const TPID_C_TAG: u16 = 0x8100;
const TPID_S_TAG: u16 = 0x88a8;
const ETHERTYPE_IPV4: u16 = 0x0800;
const ETHERTYPE_IPV6: u16 = 0x86dd;
/// Below this the field after the addresses is a length, not an Ethertype (IEEE 802.3)
const FIRST_ETHERTYPE: u16 = 0x0600;

/// The QoS rules of a PDU session, for its uplink packets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UplinkClassifier {
    session_type: PduSessionTypeValue,
    /// In the order to try them
    rules: Vec<AuthorizedQosRule>,
}

impl UplinkClassifier {
    /// A classifier for a session of `session_type` with these rules.
    pub fn new(session_type: PduSessionTypeValue, mut rules: Vec<AuthorizedQosRule>) -> Self {
        rules.sort_by_key(|r| r.precedence);
        Self {
            session_type,
            rules,
        }
    }

    /// The QFI of an uplink packet; `None` when it is to be discarded.
    pub fn qfi_of(&self, packet: &[u8]) -> Option<u8> {
        let fields = match self.session_type {
            // Only the default QoS rule, which has no packet filter
            PduSessionTypeValue::Unstructured => {
                return self.rules.iter().find(|r| r.is_default).map(|r| r.qfi);
            }
            PduSessionTypeValue::Ethernet => Fields::of_frame(packet),
            _ => Fields {
                ip: Ip::parse(packet),
                ..Fields::default()
            },
        };
        self.rules
            .iter()
            .find(|rule| rule.filters.iter().any(|f| matches_uplink(f, &fields)))
            .map(|rule| rule.qfi)
    }
}

fn matches_uplink(filter: &PacketFilter, fields: &Fields) -> bool {
    filter.direction != PacketFilterDirection::Downlink
        && filter.components.iter().all(|c| fields.matches(c))
}

/// What the packet filter components look at.
#[derive(Debug, Default)]
struct Fields {
    ethernet: Option<Ethernet>,
    ip: Option<Ip>,
}

#[derive(Debug)]
struct Ethernet {
    destination: [u8; 6],
    source: [u8; 6],
    /// Tag control information: PCP, DEI and VID
    s_tag: Option<u16>,
    c_tag: Option<u16>,
    ethertype: Option<u16>,
}

#[derive(Debug, Clone, Copy)]
enum Addresses {
    V4 {
        source: [u8; 4],
        destination: [u8; 4],
    },
    V6 {
        source: [u8; 16],
        destination: [u8; 16],
    },
}

#[derive(Debug)]
struct Ip {
    addresses: Addresses,
    traffic_class: u8,
    /// IPv6 only
    flow_label: Option<u32>,
    /// The protocol, after the IPv6 extension headers
    protocol: u8,
    /// Source and destination port. Not there in a later fragment.
    ports: Option<(u16, u16)>,
    /// Security parameter index of ESP or AH
    spi: Option<u32>,
}

fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    let octets = data.get(at..at + 2)?;
    Some(u16::from_be_bytes(octets.try_into().ok()?))
}

fn array_at<const N: usize>(data: &[u8], at: usize) -> Option<[u8; N]> {
    data.get(at..at + N)?.try_into().ok()
}

impl Fields {
    fn of_frame(frame: &[u8]) -> Self {
        let Some((ethernet, payload)) = Ethernet::parse(frame) else {
            return Self::default();
        };
        let ip = match ethernet.ethertype {
            Some(ETHERTYPE_IPV4 | ETHERTYPE_IPV6) => Ip::parse(payload),
            _ => None,
        };
        Self {
            ethernet: Some(ethernet),
            ip,
        }
    }

    fn matches(&self, component: &PacketFilterComponent) -> bool {
        use PacketFilterComponent as C;
        let ip = |test: &dyn Fn(&Ip) -> bool| self.ip.as_ref().is_some_and(test);
        let frame = |test: &dyn Fn(&Ethernet) -> bool| self.ethernet.as_ref().is_some_and(test);
        let priority = |tag: Option<u16>, pcp: Option<u8>, dei: Option<bool>| {
            tag.is_some_and(|tci| {
                pcp.is_none_or(|p| tci >> 13 == u16::from(p))
                    && dei.is_none_or(|d| (tci & 0x1000 != 0) == d)
            })
        };
        // In the uplink the source is the UE, the local end
        match *component {
            C::MatchAll => true,
            C::Ipv4Local { address, mask } => ip(&|ip| {
                matches!(ip.addresses, Addresses::V4 { source, .. }
                    if same_ipv4_net(source, address, mask))
            }),
            C::Ipv4Remote { address, mask } => ip(&|ip| {
                matches!(ip.addresses, Addresses::V4 { destination, .. }
                    if same_ipv4_net(destination, address, mask))
            }),
            C::Ipv6Local { address, prefix } => ip(&|ip| {
                matches!(ip.addresses, Addresses::V6 { source, .. }
                    if same_ipv6_net(source, address, prefix))
            }),
            C::Ipv6Remote { address, prefix } => ip(&|ip| {
                matches!(ip.addresses, Addresses::V6 { destination, .. }
                    if same_ipv6_net(destination, address, prefix))
            }),
            C::Protocol(protocol) => ip(&|ip| ip.protocol == protocol),
            C::LocalPorts { low, high } => ip(&|ip| {
                ip.ports
                    .is_some_and(|(source, _)| (low..=high).contains(&source))
            }),
            C::RemotePorts { low, high } => ip(&|ip| {
                ip.ports
                    .is_some_and(|(_, destination)| (low..=high).contains(&destination))
            }),
            C::SecurityParameterIndex(spi) => ip(&|ip| ip.spi == Some(spi)),
            C::TrafficClass { value, mask } => ip(&|ip| ip.traffic_class & mask == value & mask),
            C::FlowLabel(label) => ip(&|ip| ip.flow_label == Some(label)),
            C::DestinationMacs { low, high } => frame(&|f| (low..=high).contains(&f.destination)),
            C::SourceMacs { low, high } => frame(&|f| (low..=high).contains(&f.source)),
            C::CTagVid(vid) => frame(&|f| f.c_tag.is_some_and(|tci| tci & 0x0fff == vid)),
            C::STagVid(vid) => frame(&|f| f.s_tag.is_some_and(|tci| tci & 0x0fff == vid)),
            C::CTagPriority { pcp, dei } => frame(&|f| priority(f.c_tag, pcp, dei)),
            C::STagPriority { pcp, dei } => frame(&|f| priority(f.s_tag, pcp, dei)),
            C::EtherType(ethertype) => frame(&|f| f.ethertype == Some(ethertype)),
        }
    }
}

fn same_ipv4_net(a: [u8; 4], b: [u8; 4], mask: [u8; 4]) -> bool {
    (u32::from_be_bytes(a) ^ u32::from_be_bytes(b)) & u32::from_be_bytes(mask) == 0
}

fn same_ipv6_net(a: [u8; 16], b: [u8; 16], prefix: u8) -> bool {
    let mask = match prefix {
        0 => 0,
        1..=127 => u128::MAX << (128 - prefix),
        _ => u128::MAX,
    };
    (u128::from_be_bytes(a) ^ u128::from_be_bytes(b)) & mask == 0
}

impl Ethernet {
    fn parse(frame: &[u8]) -> Option<(Self, &[u8])> {
        let destination = array_at(frame, 0)?;
        let source = array_at(frame, 6)?;
        let (mut s_tag, mut c_tag) = (None, None);
        let mut at = 12;
        let ethertype = loop {
            let value = u16_at(frame, at)?;
            let tag = match value {
                TPID_S_TAG if s_tag.is_none() && c_tag.is_none() => &mut s_tag,
                TPID_C_TAG if c_tag.is_none() => &mut c_tag,
                _ => break value,
            };
            *tag = Some(u16_at(frame, at + 2)?);
            at += 4;
        };
        let ethernet = Self {
            destination,
            source,
            s_tag,
            c_tag,
            ethertype: (ethertype >= FIRST_ETHERTYPE).then_some(ethertype),
        };
        Some((ethernet, &frame[at + 2..]))
    }
}

impl Ip {
    fn parse(packet: &[u8]) -> Option<Self> {
        match packet.first()? >> 4 {
            4 => Self::parse_v4(packet),
            6 => Self::parse_v6(packet),
            _ => None,
        }
    }

    fn parse_v4(packet: &[u8]) -> Option<Self> {
        let header = usize::from(packet[0] & 0x0f) * 4;
        if header < 20 || packet.len() < header {
            return None;
        }
        let first_fragment = u16_at(packet, 6)? & 0x1fff == 0;
        let protocol = packet[9];
        let payload = first_fragment.then_some(&packet[header..]);
        Some(Self {
            addresses: Addresses::V4 {
                source: array_at(packet, 12)?,
                destination: array_at(packet, 16)?,
            },
            traffic_class: packet[1],
            flow_label: None,
            protocol,
            ports: payload.and_then(|p| ports(protocol, p)),
            spi: payload.and_then(|p| spi(protocol, p)),
        })
    }

    fn parse_v6(packet: &[u8]) -> Option<Self> {
        let first = u32::from_be_bytes(array_at(packet, 0)?);
        let source = array_at(packet, 8)?;
        let destination = array_at(packet, 24)?;
        let mut protocol = packet[6];
        let mut payload = Some(&packet[40..]);
        // Hop-by-hop options, routing, fragment and destination options (RFC 8200 §4)
        while let (0 | 43 | 44 | 60, Some(header)) = (protocol, payload) {
            let (Some(&next), Some(&length)) = (header.first(), header.get(1)) else {
                payload = None;
                break;
            };
            let is_fragment = protocol == 44;
            let size = if is_fragment {
                8
            } else {
                (usize::from(length) + 1) * 8
            };
            let later_fragment = is_fragment && u16_at(header, 2).is_none_or(|f| f & 0xfff8 != 0);
            protocol = next;
            payload = if later_fragment {
                None
            } else {
                header.get(size..)
            };
        }
        Some(Self {
            addresses: Addresses::V6 {
                source,
                destination,
            },
            traffic_class: (first >> 20) as u8,
            flow_label: Some(first & 0x000f_ffff),
            protocol,
            ports: payload.and_then(|p| ports(protocol, p)),
            spi: payload.and_then(|p| spi(protocol, p)),
        })
    }
}

/// The ports of TCP, UDP, DCCP, SCTP and UDP-Lite.
fn ports(protocol: u8, payload: &[u8]) -> Option<(u16, u16)> {
    matches!(protocol, 6 | 17 | 33 | 132 | 136)
        .then(|| Some((u16_at(payload, 0)?, u16_at(payload, 2)?)))
        .flatten()
}

/// The SPI of ESP (50) and AH (51).
fn spi(protocol: u8, payload: &[u8]) -> Option<u32> {
    let at = match protocol {
        50 => 0,
        51 => 4,
        _ => return None,
    };
    Some(u32::from_be_bytes(array_at(payload, at)?))
}

#[cfg(test)]
mod tests;
