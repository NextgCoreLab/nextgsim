//! The QoS rules IE (TS 24.501 §9.11.4.13) and the QoS flow descriptions IE
//! (§9.11.4.12).
//!
//! The decoders return an error per rule or description, with its identifier, because
//! the receiver answers an error by what it is in: the default QoS rule or another one
//! (§6.3.2.4, §6.4.1.3). The octets after an item with a wrong length cannot be read,
//! so such an item is the last one.

use std::fmt;

/// Which 5GSM cause a coding error has (TS 24.501 §6.3.2.4 b and d).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QosCodingError {
    /// #84 "syntactical error in the QoS operation"
    Operation(&'static str),
    /// #45 "syntactical errors in packet filter(s)"
    PacketFilter(&'static str),
}

impl fmt::Display for QosCodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operation(what) => write!(f, "QoS operation: {what}"),
            Self::PacketFilter(what) => write!(f, "packet filter: {what}"),
        }
    }
}

impl std::error::Error for QosCodingError {}

/// The rule operation code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QosRuleOperation {
    /// Create new QoS rule
    Create,
    /// Delete existing QoS rule
    Delete,
    /// Modify existing QoS rule and add packet filters
    AddFilters,
    /// Modify existing QoS rule and replace all packet filters
    ReplaceFilters,
    /// Modify existing QoS rule and delete packet filters
    DeleteFilters,
    /// Modify existing QoS rule without modifying packet filters
    KeepFilters,
}

/// One QoS rule of the IE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QosRule {
    /// QoS rule identifier, 1 to 255; 0 is "no QoS rule identifier assigned"
    pub id: u8,
    /// Rule operation code
    pub operation: QosRuleOperation,
    /// DQR bit: this is the default QoS rule
    pub is_default: bool,
    /// The packet filters to create, add or replace the old ones with
    pub filters: Vec<PacketFilter>,
    /// The identifiers of the packet filters to delete
    pub deleted_filters: Vec<u8>,
    /// QoS rule precedence. The lower the value, the earlier the rule is evaluated.
    pub precedence: Option<u8>,
    /// QoS flow identifier
    pub qfi: Option<u8>,
}

/// A QoS rule as it came: what can be known of it, and the rule or its error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceivedQosRule {
    /// QoS rule identifier
    pub id: u8,
    /// DQR bit
    pub is_default: bool,
    /// The rule, or what is wrong in its coding
    pub rule: Result<QosRule, QosCodingError>,
}

/// The direction of a packet filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketFilterDirection {
    /// Downlink only
    Downlink,
    /// Uplink only
    Uplink,
    /// Both directions
    Bidirectional,
}

/// A packet filter of a QoS rule: a packet matches when it matches all components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PacketFilter {
    /// Packet filter identifier, 0 to 15
    pub id: u8,
    /// Packet filter direction
    pub direction: PacketFilterDirection,
    /// The components, at least one
    pub components: Vec<PacketFilterComponent>,
}

/// A packet filter component. "Local" is the UE, "remote" the other end. A single
/// value and a range of one value are the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum PacketFilterComponent {
    MatchAll,
    Ipv4Remote {
        address: [u8; 4],
        mask: [u8; 4],
    },
    Ipv4Local {
        address: [u8; 4],
        mask: [u8; 4],
    },
    Ipv6Remote {
        address: [u8; 16],
        prefix: u8,
    },
    Ipv6Local {
        address: [u8; 16],
        prefix: u8,
    },
    /// IPv4 protocol or IPv6 next header
    Protocol(u8),
    LocalPorts {
        low: u16,
        high: u16,
    },
    RemotePorts {
        low: u16,
        high: u16,
    },
    SecurityParameterIndex(u32),
    /// Type of service (IPv4) or traffic class (IPv6)
    TrafficClass {
        value: u8,
        mask: u8,
    },
    FlowLabel(u32),
    DestinationMacs {
        low: [u8; 6],
        high: [u8; 6],
    },
    SourceMacs {
        low: [u8; 6],
        high: [u8; 6],
    },
    CTagVid(u16),
    STagVid(u16),
    /// `None` when the field is not part of the filter
    CTagPriority {
        pcp: Option<u8>,
        dei: Option<bool>,
    },
    STagPriority {
        pcp: Option<u8>,
        dei: Option<bool>,
    },
    EtherType(u16),
}

/// A value and the octets after it.
type Read<'a, T> = Result<(T, &'a [u8]), QosCodingError>;

impl PacketFilterComponent {
    /// An "IP packet filter component" (Table 9.11.4.13.1).
    fn is_ip(&self) -> bool {
        matches!(
            self,
            Self::Ipv4Remote { .. }
                | Self::Ipv4Local { .. }
                | Self::Ipv6Remote { .. }
                | Self::Ipv6Local { .. }
                | Self::Protocol(_)
                | Self::LocalPorts { .. }
                | Self::RemotePorts { .. }
                | Self::SecurityParameterIndex(_)
                | Self::TrafficClass { .. }
                | Self::FlowLabel(_)
        )
    }

    /// Of the components with the same number at most one is in a packet filter.
    fn kind(&self) -> u8 {
        match self {
            Self::MatchAll => 0,
            Self::Ipv4Remote { .. } | Self::Ipv6Remote { .. } => 1,
            Self::Ipv4Local { .. } | Self::Ipv6Local { .. } => 2,
            Self::Protocol(_) => 3,
            Self::LocalPorts { .. } => 4,
            Self::RemotePorts { .. } => 5,
            Self::SecurityParameterIndex(_) => 6,
            Self::TrafficClass { .. } => 7,
            Self::FlowLabel(_) => 8,
            Self::DestinationMacs { .. } => 9,
            Self::SourceMacs { .. } => 10,
            Self::CTagVid(_) => 11,
            Self::STagVid(_) => 12,
            Self::CTagPriority { .. } => 13,
            Self::STagPriority { .. } => 14,
            Self::EtherType(_) => 15,
        }
    }

    /// Reads the component at the start of `data`; the rest is what follows it.
    fn decode(data: &[u8]) -> Result<(Self, &[u8]), QosCodingError> {
        const SHORT: QosCodingError = QosCodingError::PacketFilter("a component is cut off");
        fn take<const N: usize>(data: &[u8]) -> Result<([u8; N], &[u8]), QosCodingError> {
            let (value, rest) = data.split_first_chunk::<N>().ok_or(SHORT)?;
            Ok((*value, rest))
        }
        fn two<const N: usize>(data: &[u8]) -> Read<'_, ([u8; N], [u8; N])> {
            let (first, rest) = take(data)?;
            let (second, rest) = take(rest)?;
            Ok(((first, second), rest))
        }
        fn number(data: &[u8]) -> Result<(u16, &[u8]), QosCodingError> {
            let (value, rest) = take(data)?;
            Ok((u16::from_be_bytes(value), rest))
        }
        fn ipv6(data: &[u8]) -> Result<([u8; 16], u8, &[u8]), QosCodingError> {
            let (address, rest) = take(data)?;
            let ([prefix], rest) = take(rest)?;
            if prefix > 128 {
                return Err(QosCodingError::PacketFilter("an IPv6 prefix over 128"));
            }
            Ok((address, prefix, rest))
        }
        /// PCP and DEI, each with its presence.
        fn priority(octet: u8, pcp: bool, dei: bool) -> (Option<u8>, Option<bool>) {
            (
                pcp.then_some((octet >> 1) & 0x07),
                dei.then_some(octet & 1 == 1),
            )
        }

        let ([kind], data) = take(data)?;
        Ok(match kind {
            0x01 => (Self::MatchAll, data),
            0x10 | 0x11 => {
                let ((address, mask), rest) = two(data)?;
                let component = if kind == 0x10 {
                    Self::Ipv4Remote { address, mask }
                } else {
                    Self::Ipv4Local { address, mask }
                };
                (component, rest)
            }
            0x21 => {
                let (address, prefix, rest) = ipv6(data)?;
                (Self::Ipv6Remote { address, prefix }, rest)
            }
            0x23 => {
                let (address, prefix, rest) = ipv6(data)?;
                (Self::Ipv6Local { address, prefix }, rest)
            }
            0x30 => {
                let ([protocol], rest) = take(data)?;
                (Self::Protocol(protocol), rest)
            }
            0x40 | 0x50 => {
                let (port, rest) = number(data)?;
                let (low, high) = (port, port);
                let component = if kind == 0x40 {
                    Self::LocalPorts { low, high }
                } else {
                    Self::RemotePorts { low, high }
                };
                (component, rest)
            }
            0x41 | 0x51 => {
                let (low, rest) = number(data)?;
                let (high, rest) = number(rest)?;
                let component = if kind == 0x41 {
                    Self::LocalPorts { low, high }
                } else {
                    Self::RemotePorts { low, high }
                };
                (component, rest)
            }
            0x60 => {
                let (spi, rest) = take(data)?;
                (Self::SecurityParameterIndex(u32::from_be_bytes(spi)), rest)
            }
            0x70 => {
                let ([value, mask], rest) = take(data)?;
                (Self::TrafficClass { value, mask }, rest)
            }
            0x80 => {
                let ([a, b, c], rest) = take(data)?;
                let label = u32::from_be_bytes([0, a & 0x0f, b, c]);
                (Self::FlowLabel(label), rest)
            }
            0x81 | 0x82 => {
                let (mac, rest) = take(data)?;
                let (low, high) = (mac, mac);
                let component = if kind == 0x81 {
                    Self::DestinationMacs { low, high }
                } else {
                    Self::SourceMacs { low, high }
                };
                (component, rest)
            }
            0x83 => {
                let (vid, rest) = number(data)?;
                (Self::CTagVid(vid & 0x0fff), rest)
            }
            0x84 => {
                let (vid, rest) = number(data)?;
                (Self::STagVid(vid & 0x0fff), rest)
            }
            0x85 | 0x86 => {
                let ([octet], rest) = take(data)?;
                let (pcp, dei) = priority(octet, true, true);
                let component = if kind == 0x85 {
                    Self::CTagPriority { pcp, dei }
                } else {
                    Self::STagPriority { pcp, dei }
                };
                (component, rest)
            }
            0x8a | 0x8b => {
                let ([octet], rest) = take(data)?;
                let (pcp, dei) = priority(octet, octet & 0x20 != 0, octet & 0x10 != 0);
                let component = if kind == 0x8a {
                    Self::CTagPriority { pcp, dei }
                } else {
                    Self::STagPriority { pcp, dei }
                };
                (component, rest)
            }
            0x87 => {
                let (ethertype, rest) = number(data)?;
                (Self::EtherType(ethertype), rest)
            }
            0x88 | 0x89 => {
                let ((low, high), rest) = two(data)?;
                let component = if kind == 0x88 {
                    Self::DestinationMacs { low, high }
                } else {
                    Self::SourceMacs { low, high }
                };
                (component, rest)
            }
            // The network uses (S)RTP multiplexed media identification (0x91) only
            // for a UE that says that it supports it.
            _ => return Err(QosCodingError::PacketFilter("a reserved component type")),
        })
    }
}

/// EtherType of IPv4
const ETHERTYPE_IPV4: u16 = 0x0800;
/// EtherType of IPv6
const ETHERTYPE_IPV6: u16 = 0x86dd;

impl PacketFilter {
    fn decode(header: u8, contents: &[u8]) -> Result<Self, QosCodingError> {
        use PacketFilterComponent as C;
        use QosCodingError::PacketFilter as Error;
        let direction = match (header >> 4) & 0x03 {
            1 => PacketFilterDirection::Downlink,
            2 => PacketFilterDirection::Uplink,
            3 => PacketFilterDirection::Bidirectional,
            _ => return Err(Error("a reserved direction")),
        };
        let mut components: Vec<C> = Vec::new();
        let mut rest = contents;
        while !rest.is_empty() {
            let (component, after) = C::decode(rest)?;
            if components.iter().any(|c| c.kind() == component.kind()) {
                return Err(Error("a component type occurs twice"));
            }
            components.push(component);
            rest = after;
        }
        if components.is_empty() {
            return Err(Error("no component"));
        }
        if components.contains(&C::MatchAll)
            && (components.len() > 1 || direction == PacketFilterDirection::Downlink)
        {
            return Err(Error("match-all with another component, or downlink only"));
        }
        let not_ip = components
            .iter()
            .any(|c| matches!(c, C::EtherType(t) if ![ETHERTYPE_IPV4, ETHERTYPE_IPV6].contains(t)));
        if not_ip && components.iter().any(C::is_ip) {
            return Err(Error("an IP component with another Ethertype"));
        }
        Ok(Self {
            id: header & 0x0f,
            direction,
            components,
        })
    }

    /// Whether the filter matches every packet.
    pub fn is_match_all(&self) -> bool {
        self.components.contains(&PacketFilterComponent::MatchAll)
    }

    /// Whether no packet can match, because components exclude each other: a
    /// semantic error in a packet filter (TS 24.501 §6.3.2.4 c).
    pub fn is_ineffective(&self) -> bool {
        use PacketFilterComponent as C;
        let any = |test: fn(&C) -> bool| self.components.iter().any(test);
        let ipv4 = any(|c| {
            matches!(c, C::Ipv4Remote { .. } | C::Ipv4Local { .. })
                || *c == C::EtherType(ETHERTYPE_IPV4)
        });
        let ipv6 = any(|c| {
            matches!(
                c,
                C::Ipv6Remote { .. } | C::Ipv6Local { .. } | C::FlowLabel(_)
            ) || *c == C::EtherType(ETHERTYPE_IPV6)
        });
        let ports = any(|c| matches!(c, C::LocalPorts { .. } | C::RemotePorts { .. }));
        let spi = any(|c| matches!(c, C::SecurityParameterIndex(_)));
        let reversed = any(|c| match c {
            C::LocalPorts { low, high } | C::RemotePorts { low, high } => low > high,
            C::DestinationMacs { low, high } | C::SourceMacs { low, high } => low > high,
            _ => false,
        });
        // The transports that have ports, and the two that have an SPI
        let wrong_protocol = self.components.iter().any(|c| match c {
            C::Protocol(p) => {
                (ports && ![6, 17, 33, 132, 136].contains(p)) || (spi && ![50, 51].contains(p))
            }
            _ => false,
        });
        (ipv4 && ipv6) || (ports && spi) || reversed || wrong_protocol
    }
}

impl QosRule {
    /// The rule that deletes the QoS rule `id`.
    pub fn delete(id: u8) -> Self {
        Self {
            id,
            operation: QosRuleOperation::Delete,
            is_default: false,
            filters: Vec::new(),
            deleted_filters: Vec::new(),
            precedence: None,
            qfi: None,
        }
    }

    /// Reads a rule from the octets after its length.
    fn decode(id: u8, data: &[u8]) -> Result<Self, QosCodingError> {
        use QosCodingError::Operation as Error;
        use QosRuleOperation as Op;
        const MISMATCH: QosCodingError =
            QosCodingError::Operation("the packet filters do not fit their number");
        let (&head, mut data) = data.split_first().ok_or(Error("an empty rule"))?;
        let operation = match head >> 5 {
            1 => Op::Create,
            2 => Op::Delete,
            3 => Op::AddFilters,
            4 => Op::ReplaceFilters,
            5 => Op::DeleteFilters,
            6 => Op::KeepFilters,
            _ => return Err(Error("a reserved rule operation")),
        };
        if id == 0 && operation != Op::Delete {
            return Err(Error("no QoS rule identifier"));
        }
        let count = usize::from(head & 0x0f);
        let mut rule = Self {
            operation,
            is_default: head & 0x10 != 0,
            ..Self::delete(id)
        };
        match operation {
            Op::Delete | Op::KeepFilters if count != 0 => {
                return Err(Error("packet filters where there are none"));
            }
            Op::Delete | Op::KeepFilters => {}
            Op::DeleteFilters => {
                let (ids, rest) = data.split_at_checked(count).ok_or(MISMATCH)?;
                rule.deleted_filters = ids.iter().map(|id| id & 0x0f).collect();
                data = rest;
            }
            Op::Create | Op::AddFilters | Op::ReplaceFilters => {
                for _ in 0..count {
                    let (&[header, length], rest) =
                        data.split_first_chunk::<2>().ok_or(MISMATCH)?;
                    let (contents, rest) =
                        rest.split_at_checked(usize::from(length)).ok_or(MISMATCH)?;
                    rule.filters.push(PacketFilter::decode(header, contents)?);
                    data = rest;
                }
            }
        }
        match (operation, data) {
            (Op::Delete, []) => {}
            (Op::Delete, _) => return Err(Error("more octets than a delete has")),
            (_, &[precedence, qfi]) => {
                rule.precedence = Some(precedence);
                rule.qfi = Some(qfi & 0x3f);
            }
            (Op::Create, _) => return Err(Error("no precedence and QFI in a new rule")),
            (_, []) => {}
            (_, &[precedence]) => rule.precedence = Some(precedence),
            _ => return Err(MISMATCH),
        }
        if rule.qfi == Some(0) {
            return Err(Error("no QoS flow identifier"));
        }
        Ok(rule)
    }
}

/// Decodes the value of a QoS rules IE.
pub fn decode_qos_rules(mut ie: &[u8]) -> Vec<ReceivedQosRule> {
    let mut rules = Vec::new();
    while let Some((&id, rest)) = ie.split_first() {
        let body = rest.split_first_chunk::<2>().and_then(|(length, rest)| {
            rest.split_at_checked(usize::from(u16::from_be_bytes(*length)))
        });
        let is_default = rest.get(2).is_some_and(|head| head & 0x10 != 0);
        let rule = match body {
            Some((body, after)) => {
                ie = after;
                QosRule::decode(id, body)
            }
            None => {
                ie = &[];
                Err(QosCodingError::Operation("a rule longer than the IE"))
            }
        };
        rules.push(ReceivedQosRule {
            id,
            is_default,
            rule,
        });
    }
    rules
}

/// Encodes the value of a Requested QoS rules IE that deletes the rules `ids`.
pub fn encode_qos_rule_deletions(ids: &[u8]) -> Vec<u8> {
    ids.iter().flat_map(|id| [*id, 0, 1, 2 << 5]).collect()
}

/// Encodes a rule that deletes the packet filters `filters` of the default QoS rule
/// `id`. At most 15 filters fit.
pub fn encode_default_rule_filter_deletion(id: u8, filters: &[u8]) -> Vec<u8> {
    let filters = &filters[..filters.len().min(15)];
    let count = filters.len() as u8;
    let mut rule = vec![id, 0, 1 + count, (5 << 5) | 0x10 | count];
    rule.extend_from_slice(filters);
    rule
}

/// The operation of a QoS flow description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QosFlowOperation {
    /// Create new QoS flow description
    Create,
    /// Delete existing QoS flow description
    Delete,
    /// Modify it: the parameters are added, or take the place of the old value
    Extend,
    /// Modify it: the parameters replace all old ones
    Replace,
}

/// The parameters of a QoS flow description, `None` when not given. Rates are in
/// bit/s.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QosFlowParameters {
    /// 5QI
    pub five_qi: Option<u8>,
    /// Guaranteed flow bit rate, uplink
    pub gfbr_uplink: Option<u64>,
    /// Guaranteed flow bit rate, downlink
    pub gfbr_downlink: Option<u64>,
    /// Maximum flow bit rate, uplink
    pub mfbr_uplink: Option<u64>,
    /// Maximum flow bit rate, downlink
    pub mfbr_downlink: Option<u64>,
    /// Averaging window in milliseconds
    pub averaging_window_ms: Option<u16>,
    /// EPS bearer identity
    pub eps_bearer_id: Option<u8>,
}

impl QosFlowParameters {
    /// `self` with the parameters that `newer` has.
    #[must_use]
    pub fn extended_with(self, newer: Self) -> Self {
        Self {
            five_qi: newer.five_qi.or(self.five_qi),
            gfbr_uplink: newer.gfbr_uplink.or(self.gfbr_uplink),
            gfbr_downlink: newer.gfbr_downlink.or(self.gfbr_downlink),
            mfbr_uplink: newer.mfbr_uplink.or(self.mfbr_uplink),
            mfbr_downlink: newer.mfbr_downlink.or(self.mfbr_downlink),
            averaging_window_ms: newer.averaging_window_ms.or(self.averaging_window_ms),
            eps_bearer_id: newer.eps_bearer_id.or(self.eps_bearer_id),
        }
    }

    /// Whether all four bit rates that a GBR flow needs are there.
    pub fn has_gbr_rates(&self) -> bool {
        self.gfbr_uplink.is_some()
            && self.gfbr_downlink.is_some()
            && self.mfbr_uplink.is_some()
            && self.mfbr_downlink.is_some()
    }
}

/// One QoS flow description of the IE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QosFlowDescription {
    /// QoS flow identifier
    pub qfi: u8,
    /// The operation
    pub operation: QosFlowOperation,
    /// The parameters; none for a deletion
    pub parameters: QosFlowParameters,
}

/// A QoS flow description as it came.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceivedQosFlowDescription {
    /// QoS flow identifier
    pub qfi: u8,
    /// The description, or what is wrong in its coding
    pub description: Result<QosFlowDescription, QosCodingError>,
}

/// A bit rate: the unit octet and a value. The units go in steps of four from
/// 1 kbit/s, five to a factor of 1000. Unit 0 is read as 1 kbit/s (NOTE 2 of Table
/// 9.11.4.12.1), units over 25 as 256 Pbit/s.
fn bit_rate(contents: &[u8]) -> Result<u64, QosCodingError> {
    let &[unit, high, low] = contents else {
        return Err(QosCodingError::Operation("a bit rate not of 3 octets"));
    };
    let step = u32::from(unit.clamp(1, 25) - 1);
    let unit = 4u64.pow(step % 5) * 1000u64.pow(step / 5 + 1);
    Ok(u64::from(u16::from_be_bytes([high, low])).saturating_mul(unit))
}

/// Reads the parameters of a description. The octets after them are the next one's.
fn decode_flow_parameters(
    count: u8,
    mut data: &[u8],
) -> (Result<QosFlowParameters, QosCodingError>, &[u8]) {
    use QosCodingError::Operation as Error;
    let mut parameters = QosFlowParameters::default();
    let mut error = None;
    for _ in 0..count {
        let Some((contents, id, rest)) = data.split_first_chunk::<2>().and_then(|(head, rest)| {
            let (contents, rest) = rest.split_at_checked(usize::from(head[1]))?;
            Some((contents, head[0], rest))
        }) else {
            return (Err(Error("a parameter longer than the IE")), &[]);
        };
        data = rest;
        let p = &mut parameters;
        let read = match (id, contents) {
            (1, &[five_qi]) => {
                p.five_qi = Some(five_qi);
                Ok(())
            }
            (2, rate) => bit_rate(rate).map(|r| p.gfbr_uplink = Some(r)),
            (3, rate) => bit_rate(rate).map(|r| p.gfbr_downlink = Some(r)),
            (4, rate) => bit_rate(rate).map(|r| p.mfbr_uplink = Some(r)),
            (5, rate) => bit_rate(rate).map(|r| p.mfbr_downlink = Some(r)),
            (6, &[high, low]) => {
                p.averaging_window_ms = Some(u16::from_be_bytes([high, low]));
                Ok(())
            }
            (7, &[ebi]) => {
                p.eps_bearer_id = Some(ebi >> 4);
                Ok(())
            }
            (1 | 6 | 7, _) => Err(Error("a parameter with a wrong length")),
            // "a parameter identifier that is not supported [...] shall be discarded"
            _ => Ok(()),
        };
        error = error.or(read.err());
    }
    (error.map_or(Ok(parameters), Err), data)
}

/// Decodes the value of a QoS flow descriptions IE.
pub fn decode_qos_flow_descriptions(mut ie: &[u8]) -> Vec<ReceivedQosFlowDescription> {
    use QosCodingError::Operation as Error;
    use QosFlowOperation as Op;
    let mut out = Vec::new();
    while let Some(&first) = ie.first() {
        let qfi = first & 0x3f;
        let Some((&[_, code, head], rest)) = ie.split_first_chunk::<3>() else {
            out.push(ReceivedQosFlowDescription {
                qfi,
                description: Err(Error("a description is cut off")),
            });
            break;
        };
        let (e_bit, count) = (head & 0x40 != 0, head & 0x3f);
        let operation = match (code >> 5, e_bit, count) {
            (1, true, 1..) => Ok(Op::Create),
            (2, false, 0) => Ok(Op::Delete),
            (3, false, 1..) => Ok(Op::Extend),
            (3, true, 1..) => Ok(Op::Replace),
            (1..=3, ..) => Err(Error("the E bit or the number of parameters")),
            _ => Err(Error("a reserved flow description operation")),
        };
        let (parameters, rest) = decode_flow_parameters(count, rest);
        ie = rest;
        let description = operation.and_then(|operation| {
            if qfi == 0 && operation != Op::Delete {
                return Err(Error("no QoS flow identifier"));
            }
            Ok(QosFlowDescription {
                qfi,
                operation,
                parameters: parameters?,
            })
        });
        out.push(ReceivedQosFlowDescription { qfi, description });
    }
    out
}

/// Encodes the value of a Requested QoS flow descriptions IE that deletes the
/// descriptions of the flows `qfis`.
pub fn encode_qos_flow_deletions(qfis: &[u8]) -> Vec<u8> {
    qfis.iter().flat_map(|qfi| [*qfi, 2 << 5, 0]).collect()
}

#[cfg(test)]
mod tests;
