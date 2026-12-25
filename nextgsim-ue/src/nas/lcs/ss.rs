//! Location services messages of the UE (nextgsim#974): the supplementary services
//! messages of TS 24.571 §5.3.1, coded as TS 24.080 says.
//!
//! A message is REGISTER, FACILITY or RELEASE COMPLETE (TS 24.080 §2.2) and carries one
//! component (invoke, return result, return error, reject; §3.6.1) in its Facility IE,
//! or in its ExtendedFacility IE when it is longer than 255 octets. The parameters are
//! BER coded with implicit tags (§4.4.2).

/// The protocol discriminator of call independent supplementary services (§3.2).
const PD_SUPPLEMENTARY_SERVICES: u8 = 0x0b;
const FACILITY_IEI: u8 = 0x1c;
const EXTENDED_FACILITY_IEI: u8 = 0xf1;
/// "The length of the component": what a Facility IE can hold (TS 24.571 §5.3.1).
const MAX_FACILITY: usize = 255;

/// Operation codes (TS 24.080 §4.5).
pub mod operation {
    pub const CANCEL_DEFERRED_LOCATION: i64 = 106;
    pub const EVENT_REPORT: i64 = 107;
    pub const PERIODIC_TRIGGERED_INVOKE: i64 = 108;
}

/// Error codes (TS 24.080 §4.3.2, values of TS 29.002 MAP-Errors).
pub mod error_code {
    pub const FACILITY_NOT_SUPPORTED: i64 = 21;
    pub const DATA_MISSING: i64 = 35;
    pub const UNEXPECTED_DATA_VALUE: i64 = 36;
    pub const RESOURCE_LIMITATION: i64 = 51;
}

/// Problem codes (TS 24.080 §3.6.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Problem {
    General(u8),
    Invoke(u8),
    ReturnResult(u8),
    ReturnError(u8),
}

pub const UNRECOGNIZED_OPERATION: Problem = Problem::Invoke(1);
pub const MISTYPED_PARAMETER: Problem = Problem::Invoke(2);

/// The message type (TS 24.080 Table 3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageType {
    Register,
    Facility,
    ReleaseComplete,
}

/// The transaction of a message (TS 24.007 §11.2.3.1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transaction {
    /// The TI value, 0 to 6.
    pub value: u8,
    /// The TI flag: whether the message is sent to the side that began the transaction.
    pub to_originator: bool,
}

impl Transaction {
    /// The transaction for an answer to a message of this one.
    pub fn answer(self) -> Self {
        Self {
            to_originator: !self.to_originator,
            ..self
        }
    }
}

/// A component (TS 24.080 Tables 3.3 to 3.6). `parameter` is a complete BER value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Component {
    Invoke {
        id: i64,
        operation: i64,
        parameter: Vec<u8>,
    },
    ReturnResult {
        id: i64,
        /// The operation and its result, when the result has parameters.
        result: Option<(i64, Vec<u8>)>,
    },
    ReturnError {
        id: i64,
        error: i64,
    },
    Reject {
        /// `None` when the invoke ID could not be read.
        id: Option<i64>,
        problem: Problem,
    },
}

/// A location services message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub kind: MessageType,
    pub transaction: Transaction,
    pub component: Option<Component>,
}

impl Message {
    /// The octets of the message. `None` when the component is too long for a Facility
    /// IE and `extended_facility` is false, because the receiver does not support the
    /// ExtendedFacility IE (TS 24.571 §5.3.1).
    pub fn encode(&self, extended_facility: bool) -> Option<Vec<u8>> {
        let flag = u8::from(self.transaction.to_originator) << 7;
        let mut out = vec![
            flag | (self.transaction.value & 7) << 4 | PD_SUPPLEMENTARY_SERVICES,
            match self.kind {
                MessageType::ReleaseComplete => 0x2a,
                MessageType::Facility => 0x3a,
                MessageType::Register => 0x3b,
            },
        ];
        let component = self.component.as_ref().map(encode_component);
        let fits = component.as_ref().is_none_or(|c| c.len() <= MAX_FACILITY);
        if !fits && !extended_facility {
            return None;
        }
        // In a FACILITY message the IE is mandatory and has no identifier.
        if self.kind != MessageType::Facility && (component.is_some() || !fits) {
            out.push(FACILITY_IEI);
        }
        match component {
            // §2.5.2: "The Facility IE shall be empty and ignored".
            Some(c) if !fits => {
                out.extend([0, EXTENDED_FACILITY_IEI]);
                out.extend(u16::try_from(c.len()).ok()?.to_be_bytes());
                out.extend(c);
            }
            Some(c) => {
                out.push(c.len() as u8);
                out.extend(c);
            }
            None if self.kind == MessageType::Facility => out.push(0),
            None => {}
        }
        Some(out)
    }

    /// The transaction of a REGISTER from the peer, whatever follows the header.
    pub fn register_transaction(octets: &[u8]) -> Option<Transaction> {
        match octets {
            [first, kind, ..]
                if first & 0x8f == PD_SUPPLEMENTARY_SERVICES && kind & 0x3f == 0x3b =>
            {
                Some(Transaction {
                    value: (first >> 4) & 7,
                    to_originator: false,
                })
            }
            _ => None,
        }
    }

    /// Read a message. `Err` says what is wrong with it.
    pub fn decode(octets: &[u8]) -> Result<Self, &'static str> {
        let [first, kind, ies @ ..] = octets else {
            return Err("shorter than a header");
        };
        if first & 0x0f != PD_SUPPLEMENTARY_SERVICES {
            return Err("not a supplementary services message");
        }
        // Bits 7 and 8 were a sequence number once and are ignored (§3.4).
        let kind = match kind & 0x3f {
            0x2a => MessageType::ReleaseComplete,
            0x3a => MessageType::Facility,
            0x3b => MessageType::Register,
            _ => return Err("an unknown message type"),
        };
        let transaction = Transaction {
            value: (first >> 4) & 7,
            to_originator: first & 0x80 != 0,
        };
        let facility = find_facility(kind, ies)?;
        let component = match facility {
            // "One or more components may be included": the LCS operations have one.
            Some(f) if !f.is_empty() => Some(decode_component(f)?),
            _ => None,
        };
        Ok(Self {
            kind,
            transaction,
            component,
        })
    }
}

/// The components in the IEs of a message: of the ExtendedFacility IE when it is there.
fn find_facility(kind: MessageType, mut ies: &[u8]) -> Result<Option<&[u8]>, &'static str> {
    const SHORT: &str = "an information element is cut off";
    let mut facility = None;
    if kind == MessageType::Facility {
        let (len, rest) = ies.split_first().ok_or(SHORT)?;
        let (value, rest) = rest.split_at_checked(usize::from(*len)).ok_or(SHORT)?;
        facility = Some(value);
        ies = rest;
    }
    while let Some((iei, rest)) = ies.split_first() {
        if *iei == EXTENDED_FACILITY_IEI {
            let ([a, b], rest) = rest.split_first_chunk::<2>().ok_or(SHORT)?;
            let len = usize::from(u16::from_be_bytes([*a, *b]));
            let (value, _) = rest.split_at_checked(len).ok_or(SHORT)?;
            return Ok(Some(value));
        }
        if iei & 0x80 != 0 {
            // A type 1 or type 2 IE of one octet (TS 24.007 §11.2.4).
            ies = rest;
            continue;
        }
        let (len, rest) = rest.split_first().ok_or(SHORT)?;
        let (value, rest) = rest.split_at_checked(usize::from(*len)).ok_or(SHORT)?;
        if *iei == FACILITY_IEI && facility.is_none() {
            facility = Some(value);
        }
        ies = rest;
    }
    Ok(facility)
}

// ---------------------------------------------------------------------------
// BER (ITU-T X.690): tags of one octet, which are all that the operations here use.
// ---------------------------------------------------------------------------

const INTEGER: u8 = 0x02;
const NULL: u8 = 0x05;
const SEQUENCE: u8 = 0x30;

/// The tag of a primitive value with the context tag `n`.
const fn ctx(n: u8) -> u8 {
    0x80 | n
}

/// The tag of a constructed value with the context tag `n`.
const fn ctx_constructed(n: u8) -> u8 {
    0xa0 | n
}

fn put(out: &mut Vec<u8>, tag: u8, value: &[u8]) {
    out.push(tag);
    let len = value.len();
    if len < 0x80 {
        out.push(len as u8);
    } else {
        let octets = len.to_be_bytes();
        let used = octets.iter().skip_while(|o| **o == 0).count();
        out.push(0x80 | used as u8);
        out.extend(&octets[octets.len() - used..]);
    }
    out.extend(value);
}

/// An integer or enumeration in the fewest octets.
fn put_int(out: &mut Vec<u8>, tag: u8, value: i64) {
    let octets = value.to_be_bytes();
    let mut start = 0;
    while start < 7
        && ((octets[start] == 0 && octets[start + 1] < 0x80)
            || (octets[start] == 0xff && octets[start + 1] >= 0x80))
    {
        start += 1;
    }
    put(out, tag, &octets[start..]);
}

fn int(value: &[u8]) -> Result<i64, &'static str> {
    if value.is_empty() || value.len() > 8 {
        return Err("an integer of a wrong length");
    }
    let sign = if value[0] & 0x80 != 0 { -1 } else { 0 };
    Ok(value.iter().fold(sign, |n: i64, o| n << 8 | i64::from(*o)))
}

/// How deep values of indefinite length may be nested.
const MAX_DEPTH: u8 = 16;

/// The next value of `input`: its tag, its content and what follows it.
fn next(input: &[u8]) -> Result<(u8, &[u8], &[u8]), &'static str> {
    next_within(input, MAX_DEPTH)
}

fn next_within(input: &[u8], depth: u8) -> Result<(u8, &[u8], &[u8]), &'static str> {
    const SHORT: &str = "a value is cut off";
    let [tag, first, rest @ ..] = input else {
        return Err(SHORT);
    };
    if tag & 0x1f == 0x1f {
        return Err("a tag of more than one octet");
    }
    let (len, rest) = match *first {
        len if len < 0x80 => (usize::from(len), rest),
        0x80 => {
            // Indefinite: up to the end-of-contents octets (X.690 §8.1.3.6).
            let depth = depth.checked_sub(1).ok_or("values nested too deep")?;
            if tag & 0x20 == 0 {
                return Err("a primitive value of indefinite length");
            }
            let mut left = rest;
            loop {
                if let Some(after) = left.strip_prefix(&[0, 0]) {
                    let content = &rest[..rest.len() - left.len()];
                    return Ok((*tag, content, after));
                }
                left = next_within(left, depth)?.2;
            }
        }
        long => {
            let count = usize::from(long & 0x7f);
            let (octets, rest) = rest.split_at_checked(count).ok_or(SHORT)?;
            if count > 4 {
                return Err("a length of too many octets");
            }
            let len = octets.iter().fold(0, |n, o| n << 8 | usize::from(*o));
            (len, rest)
        }
    };
    let (value, rest) = rest.split_at_checked(len).ok_or(SHORT)?;
    Ok((*tag, value, rest))
}

/// The members of a SEQUENCE.
fn members(parameter: &[u8]) -> Result<Vec<(u8, &[u8])>, &'static str> {
    let (tag, mut content, _) = next(parameter)?;
    if tag != SEQUENCE {
        return Err("not a sequence");
    }
    let mut found = Vec::new();
    while !content.is_empty() {
        let (tag, value, rest) = next(content)?;
        found.push((tag, value));
        content = rest;
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// Components.
// ---------------------------------------------------------------------------

fn encode_component(component: &Component) -> Vec<u8> {
    let mut content = Vec::new();
    let tag = match component {
        Component::Invoke {
            id,
            operation,
            parameter,
        } => {
            put_int(&mut content, INTEGER, *id);
            put_int(&mut content, INTEGER, *operation);
            content.extend(parameter);
            1
        }
        Component::ReturnResult { id, result } => {
            put_int(&mut content, INTEGER, *id);
            if let Some((operation, parameter)) = result {
                let mut sequence = Vec::new();
                put_int(&mut sequence, INTEGER, *operation);
                sequence.extend(parameter);
                put(&mut content, SEQUENCE, &sequence);
            }
            2
        }
        Component::ReturnError { id, error } => {
            put_int(&mut content, INTEGER, *id);
            put_int(&mut content, INTEGER, *error);
            3
        }
        Component::Reject { id, problem } => {
            match id {
                Some(id) => put_int(&mut content, INTEGER, *id),
                None => put(&mut content, NULL, &[]),
            }
            let (tag, code) = match problem {
                Problem::General(c) => (0, c),
                Problem::Invoke(c) => (1, c),
                Problem::ReturnResult(c) => (2, c),
                Problem::ReturnError(c) => (3, c),
            };
            put(&mut content, ctx(tag), &[*code]);
            4
        }
    };
    let mut out = Vec::new();
    put(&mut out, ctx_constructed(tag), &content);
    out
}

fn decode_component(facility: &[u8]) -> Result<Component, &'static str> {
    let integer = |input| match next(input)? {
        (INTEGER, value, rest) => Ok((int(value)?, rest)),
        _ => Err("an integer is missing in the component"),
    };
    let (tag, content, _) = next(facility)?;
    const INVOKE: u8 = ctx_constructed(1);
    const RETURN_RESULT: u8 = ctx_constructed(2);
    const RETURN_ERROR: u8 = ctx_constructed(3);
    const REJECT: u8 = ctx_constructed(4);
    if tag == REJECT {
        let (tag, value, rest) = next(content)?;
        let id = match tag {
            INTEGER => Some(int(value)?),
            NULL => None,
            _ => return Err("a reject without an invoke ID"),
        };
        let (tag, value, _) = next(rest)?;
        let code = *value.first().ok_or("a problem without a code")?;
        let problem = match tag {
            0x80 => Problem::General(code),
            0x81 => Problem::Invoke(code),
            0x82 => Problem::ReturnResult(code),
            0x83 => Problem::ReturnError(code),
            _ => return Err("an unknown kind of problem"),
        };
        return Ok(Component::Reject { id, problem });
    }
    let (id, rest) = integer(content)?;
    match tag {
        INVOKE => {
            // A linked ID may come before the operation code.
            let rest = match next(rest)? {
                (0x80, _, after) => after,
                _ => rest,
            };
            let (operation, parameter) = integer(rest)?;
            Ok(Component::Invoke {
                id,
                operation,
                parameter: parameter.to_vec(),
            })
        }
        RETURN_RESULT => {
            let result = if rest.is_empty() {
                None
            } else {
                let (_, sequence, _) = next(rest)?;
                let (operation, parameter) = integer(sequence)?;
                Some((operation, parameter.to_vec()))
            };
            Ok(Component::ReturnResult { id, result })
        }
        RETURN_ERROR => Ok(Component::ReturnError {
            id,
            error: integer(rest)?.0,
        }),
        _ => Err("an unknown kind of component"),
    }
}

// ---------------------------------------------------------------------------
// LCS-PeriodicTriggeredInvokeArg (TS 24.080 §4.4.2).
// ---------------------------------------------------------------------------

/// Why an argument cannot be used: the error of the answer (TS 24.080 §4.3.2), or `None`
/// when the argument is not what the operation takes ("Mistyped Parameter").
pub type ArgumentError = Option<i64>;

const MISSING: ArgumentError = Some(error_code::DATA_MISSING);
const UNEXPECTED: ArgumentError = Some(error_code::UNEXPECTED_DATA_VALUE);
const NOT_SUPPORTED: ArgumentError = Some(error_code::FACILITY_NOT_SUPPORTED);

/// `maxAreas`.
const MAX_AREAS: usize = 250;

/// An `Area` that a UE on NR can be in. EPS tracking areas and E-UTRA cells of a list
/// are left out: this UE is never in one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Area {
    /// A 5GS tracking area: the PLMN and TAC as in a TAI.
    TrackingArea([u8; 6]),
    /// An NR cell: the PLMN and the 36 bits of the NR cell identity.
    Cell { plmn: [u8; 3], nci: u64 },
}

/// The area events that are asked for. TS 23.273 §4.1a.5.1: "At least one type of area
/// event can be defined".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AreaEvents {
    pub entering: bool,
    pub leaving: bool,
    pub inside: bool,
}

/// What the UE watches for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trigger {
    Periodic {
        /// `reportingAmount`.
        amount: u32,
        /// `reportingInterval`, in seconds.
        interval: u32,
    },
    Area {
        events: AreaEvents,
        areas: Vec<Area>,
    },
    /// The straight line distance in metres.
    Motion { distance: u32 },
}

/// `LCS-PeriodicTriggeredInvokeArg`, the members that the UE uses. Times in seconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriggeredInvoke {
    pub trigger: Trigger,
    pub one_time: bool,
    pub minimum_interval: Option<u32>,
    pub maximum_interval: Option<u32>,
    pub duration: Option<u32>,
    /// `LocationInfo` as it was received: whether each report needs a location.
    pub location_info: Option<Vec<u8>>,
    /// `LCS-QoS` as it was received, for the reports.
    pub qos: Option<Vec<u8>>,
    /// `referenceNumberExt` and `h-gmlc-callBackUri`, which name the request.
    pub reference: Vec<u8>,
    pub hgmlc_uri: Vec<u8>,
    /// `deferredRoutingIdentifier`: the Additional information of the reports.
    pub routing_identifier: Option<Vec<u8>>,
    /// `eventReportAllowedArea`: report only inside it, or only outside of it.
    pub allowed_area: Option<Vec<Area>>,
    pub report_outside: bool,
}

type Members<'a> = [(u8, &'a [u8])];

fn member<'a>(members: &Members<'a>, tag: u8) -> Option<&'a [u8]> {
    members.iter().find(|(t, _)| *t == tag).map(|(_, v)| *v)
}

/// The members of a constructed value that has lost its own tag.
fn members_of(mut content: &[u8]) -> Result<Vec<(u8, &[u8])>, ArgumentError> {
    let mut found = Vec::new();
    while !content.is_empty() {
        let (tag, value, rest) = next(content).map_err(|_| None)?;
        found.push((tag, value));
        content = rest;
    }
    Ok(found)
}

/// An optional integer or enumeration that must be from 1 or 0 up to `max`.
fn number(
    members: &Members<'_>,
    tag: u8,
    range: std::ops::RangeInclusive<i64>,
) -> Result<Option<u32>, ArgumentError> {
    let Some(value) = member(members, tag) else {
        return Ok(None);
    };
    let value = int(value).map_err(|_| None)?;
    if !range.contains(&value) {
        return Err(UNEXPECTED);
    }
    u32::try_from(value).map(Some).map_err(|_| UNEXPECTED)
}

/// Whether bit `n` of a BIT STRING is set. One that is too short has it cleared.
fn bit(value: &[u8], n: u8) -> bool {
    value
        .get(1 + usize::from(n / 8))
        .is_some_and(|octet| octet & (0x80 >> (n % 8)) != 0)
}

fn areas(list: &[u8]) -> Result<Vec<Area>, ArgumentError> {
    let list = members_of(list)?;
    if list.is_empty() || list.len() > MAX_AREAS {
        return Err(UNEXPECTED);
    }
    let mut found = Vec::new();
    for (tag, area) in list {
        if tag != SEQUENCE {
            return Err(None);
        }
        let area = members_of(area)?;
        let kind = number(&area, ctx(0), 0..=i64::from(u32::MAX))?.ok_or(MISSING)?;
        let id = member(&area, ctx(1)).ok_or(MISSING)?;
        match (kind, id) {
            // trackingArea (EPS) and ecgi.
            (0 | 1, _) => {}
            (2, id) => {
                let tai = id.try_into().map_err(|_| UNEXPECTED)?;
                found.push(Area::TrackingArea(tai));
            }
            (3, [a, b, c, cell @ ..]) if cell.len() == 4 => {
                let last = member(&area, ctx(2)).ok_or(MISSING)?;
                let [last] = last else {
                    return Err(UNEXPECTED);
                };
                let first = cell.iter().fold(0, |n, o| n << 8 | u64::from(*o));
                found.push(Area::Cell {
                    plmn: [*a, *b, *c],
                    nci: first << 4 | u64::from(last >> 4),
                });
            }
            _ => return Err(UNEXPECTED),
        }
    }
    Ok(found)
}

/// Read an `LCS-PeriodicTriggeredInvokeArg`.
pub fn decode_triggered_invoke(parameter: &[u8]) -> Result<TriggeredInvoke, ArgumentError> {
    let arg = members(parameter).map_err(|_| None)?;
    // referenceNumber and h-gmlc-address serve a UE that goes on in EPS (TS 24.571
    // §5.2.1.3.2 NOTE 2). A request of the 5GC has the other two (§5.2.2.4.2 NOTE 2).
    let reference = member(&arg, ctx(7)).ok_or(MISSING)?;
    let hgmlc_uri = member(&arg, ctx(8)).ok_or(MISSING)?;
    if reference.is_empty() {
        return Err(UNEXPECTED);
    }

    let events = [4, 5, 6].map(|n| (n, member(&arg, ctx_constructed(n))));
    let mut events = events.iter().filter_map(|(n, v)| v.map(|v| (*n, v)));
    let (kind, event) = events.next().ok_or(MISSING)?;
    if events.next().is_some() {
        // "Only one of periodicLocation, areaEventReporting and motionEventReporting".
        return Err(UNEXPECTED);
    }
    // Reports over a user plane connection (userPlaneReportAFAddr), and periodic ones
    // that begin at a scheduled time.
    let scheduled = kind == 4 && member(&arg, ctx(14)).is_some();
    if member(&arg, ctx_constructed(18)).is_some() || scheduled {
        return Err(NOT_SUPPORTED);
    }
    // ReportingAccessTypes: this UE has only NR, bit 0.
    if member(&arg, ctx(11)).is_some_and(|types| !bit(types, 0)) {
        return Err(NOT_SUPPORTED);
    }

    let event = members_of(event)?;
    // The members that area and motion events share are in motion one place earlier.
    let (trigger, first) = match kind {
        4 => {
            let info = member(&event, ctx_constructed(0)).ok_or(MISSING)?;
            let info = members_of(info)?;
            let [(INTEGER, amount), (INTEGER, interval), ..] = info[..] else {
                return Err(MISSING);
            };
            let read = |value| match int(value) {
                Ok(n @ 1..=8_639_999) => Ok(n as u32),
                Ok(_) => Err(UNEXPECTED),
                Err(_) => Err(None),
            };
            let trigger = Trigger::Periodic {
                amount: read(amount)?,
                interval: read(interval)?,
            };
            (trigger, None)
        }
        5 => {
            let types = member(&event, ctx(0)).ok_or(MISSING)?;
            let events = AreaEvents {
                entering: bit(types, 1),
                leaving: bit(types, 2),
                inside: bit(types, 3),
            };
            if events == AreaEvents::default() {
                return Err(UNEXPECTED);
            }
            let areas = areas(member(&event, ctx_constructed(1)).ok_or(MISSING)?)?;
            if areas.is_empty() {
                // Only areas of EPS.
                return Err(NOT_SUPPORTED);
            }
            (Trigger::Area { events, areas }, Some(2))
        }
        _ => {
            let distance = number(&event, ctx(0), 1..=10_000)?.ok_or(MISSING)?;
            (Trigger::Motion { distance }, Some(1))
        }
    };
    let shared = |place: u8, range| match first {
        Some(first) => number(&event, ctx(first + place), range),
        None => Ok(None),
    };
    let occurrence = shared(0, 0..=1)?;
    let minimum_interval = shared(1, 1..=32_767)?;
    let maximum_interval = shared(2, 1..=86_400)?;
    // The UE looks every second, which is within every maximum sampling interval.
    shared(3, 1..=3_600)?;
    let duration = shared(4, 1..=8_640_000)?;
    // Intervals mean several reports when the occurrence is left out.
    let one_time = match occurrence {
        Some(occurrence) => occurrence == 0,
        None => first.is_some() && minimum_interval.is_none() && maximum_interval.is_none(),
    };
    let several = |interval: Option<u32>| interval.filter(|_| !one_time);

    let allowed_area = member(&arg, ctx_constructed(15)).map(areas).transpose()?;
    let report_outside = number(&arg, ctx(16), 0..=1)? == Some(1);
    Ok(TriggeredInvoke {
        trigger,
        one_time,
        minimum_interval: several(minimum_interval),
        maximum_interval: several(maximum_interval),
        duration,
        location_info: first
            .and_then(|first| member(&event, ctx(first + 5)))
            .map(<[u8]>::to_vec),
        qos: member(&arg, ctx_constructed(2)).map(<[u8]>::to_vec),
        reference: reference.to_vec(),
        hgmlc_uri: hgmlc_uri.to_vec(),
        routing_identifier: member(&arg, ctx(10)).map(<[u8]>::to_vec),
        allowed_area,
        report_outside,
    })
}

/// Read an `LCS-CancelDeferredLocationArg`: the reference and the URI of the H-GMLC.
pub fn decode_cancel(parameter: &[u8]) -> Result<(Vec<u8>, Vec<u8>), ArgumentError> {
    let arg = members(parameter).map_err(|_| None)?;
    let reference = member(&arg, ctx(0)).ok_or(MISSING)?;
    let hgmlc_uri = member(&arg, ctx(2)).ok_or(MISSING)?;
    Ok((reference.to_vec(), hgmlc_uri.to_vec()))
}

// ---------------------------------------------------------------------------
// LCS-EventReportArg and LCS-EventReportRes (TS 24.080 §4.4.2).
// ---------------------------------------------------------------------------

/// `EventType`, the values that this UE reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventType {
    Periodic = 0,
    EnteringArea = 1,
    LeavingArea = 2,
    InsideArea = 3,
    Motion = 4,
    MaximumIntervalExpiration = 5,
}

/// The empty `LCS-PeriodicTriggeredInvokeRes`.
pub fn triggered_invoke_result() -> Vec<u8> {
    vec![SEQUENCE, 0]
}

/// The `LCS-EventReportArg` of an event of `request`. `last`: the UE ends the reporting
/// with this report (`terminationCause` normalTermination).
pub fn event_report(request: &TriggeredInvoke, event: EventType, last: bool) -> Vec<u8> {
    let mut arg = Vec::new();
    put_int(&mut arg, ctx(0), event as i64);
    put(&mut arg, ctx(1), &request.reference);
    put(&mut arg, ctx(2), &request.hgmlc_uri);
    if let Some(info) = &request.location_info {
        put(&mut arg, ctx(3), info);
    }
    if let Some(qos) = &request.qos {
        put(&mut arg, ctx_constructed(5), qos);
    }
    if last {
        put_int(&mut arg, ctx(7), 2);
    }
    let mut out = Vec::new();
    put(&mut out, SEQUENCE, &arg);
    out
}

/// Read an `LCS-EventReportRes`: a new deferred routing identifier, and whether the
/// network ends the reporting.
pub fn decode_event_report_result(result: &[u8]) -> Option<(Option<Vec<u8>>, bool)> {
    let result = members(result).ok()?;
    let routing = member(&result, ctx(0)).map(<[u8]>::to_vec);
    Some((routing, member(&result, ctx(1)).is_some()))
}

#[cfg(test)]
#[path = "ss_tests.rs"]
pub(super) mod tests;
