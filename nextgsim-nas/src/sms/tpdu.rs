//! The messages of the transfer layer (TS 23.040 §9.2): what the UE and the service centre say
//! to each other.

use super::{Address, Reader, SmsError};
use std::fmt;

/// The message type indicators (TS 23.040 §9.2.3.1). Each has one meaning in each direction.
const DELIVER: u8 = 0b00;
const SUBMIT: u8 = 0b01;
const STATUS_REPORT: u8 = 0b10;

/// Bits of the first octet
const BIT_2: u8 = 0x04;
const BIT_3: u8 = 0x08;
const BIT_5: u8 = 0x20;
const USER_DATA_HEADER: u8 = 0x40;
const REPLY_PATH: u8 = 0x80;

/// Bits of the TP-Parameter-Indicator (TS 23.040 §9.2.3.27)
const HAS_PROTOCOL_ID: u8 = 0x01;
const HAS_DATA_CODING: u8 = 0x02;
const HAS_USER_DATA: u8 = 0x04;
const EXTENDED: u8 = 0x80;

/// The most octets of user data (TS 23.040 §9.2.2).
const MAX_USER_DATA: usize = 140;

/// The failure cause "Unspecified error cause" (TS 23.040 §9.2.3.22).
const UNSPECIFIED_FAILURE: u8 = 0xff;

fn flag(set: bool, bit: u8) -> u8 {
    if set {
        bit
    } else {
        0
    }
}

/// How many octets `septets` characters of 7 bits take.
fn packed(septets: u8) -> usize {
    (usize::from(septets) * 7).div_ceil(8)
}

/// The user data as it is sent, with its coding (TS 23.038). `Debug` shows the length only.
#[derive(Clone, PartialEq, Eq)]
pub struct UserData {
    /// TP-DCS
    data_coding: u8,
    /// TP-UDHI: a header is in front of the text
    header: bool,
    /// TP-UDL
    length: u8,
    octets: Vec<u8>,
}

impl fmt::Debug for UserData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UserData(coding {:#04x}, {} octets)",
            self.data_coding,
            self.octets.len()
        )
    }
}

impl UserData {
    /// User data with the coding `data_coding` and, if `header`, a header in front of the text.
    /// `length` counts septets for the 7 bit alphabet and octets for all else (§9.2.3.16).
    pub fn new(
        data_coding: u8,
        header: bool,
        length: u8,
        octets: Vec<u8>,
    ) -> Result<Self, SmsError> {
        if octets.len() > MAX_USER_DATA {
            return Err(SmsError::TooLong("TP-User-Data"));
        }
        if octets.len() != usize::from(length) && octets.len() != packed(length) {
            return Err(SmsError::Invalid("TP-User-Data-Length"));
        }
        Ok(Self {
            data_coding,
            header,
            length,
            octets,
        })
    }

    #[must_use]
    pub fn data_coding(&self) -> u8 {
        self.data_coding
    }

    /// Whether a header is in front of the text, as in a part of a longer message.
    #[must_use]
    pub fn has_header(&self) -> bool {
        self.header
    }

    /// TP-UDL: the number of septets or of octets
    #[must_use]
    pub fn length(&self) -> u8 {
        self.length
    }

    #[must_use]
    pub fn octets(&self) -> &[u8] {
        &self.octets
    }

    fn header_bit(&self) -> u8 {
        flag(self.header, USER_DATA_HEADER)
    }

    /// The coding is not looked at: if fewer octets are left than the length says, it has to be
    /// one in septets.
    fn decode(rest: &mut Reader<'_>, data_coding: u8, header: bool) -> Result<Self, SmsError> {
        let length = rest.octet("TP-User-Data-Length")?;
        let count = match usize::from(length) {
            octets if octets <= rest.remaining() => octets,
            _ => packed(length),
        };
        let octets = rest.take(count, "TP-User-Data")?.to_vec();
        Self::new(data_coding, header, length, octets)
    }

    fn put(&self, out: &mut Vec<u8>) {
        out.push(self.length);
        out.extend_from_slice(&self.octets);
    }
}

/// A point in time as the service centre writes it (TS 23.040 §9.2.3.11), kept as received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timestamp([u8; 7]);

impl Timestamp {
    /// The time `[year, month, day, hour, minute, second]` with two digits each, at a place that
    /// is `quarters` of an hour before GMT (east of it), or behind it if negative.
    #[must_use]
    pub fn new(time: [u8; 6], quarters: i8) -> Self {
        let swapped = |value: u8| (value % 10) << 4 | (value / 10 % 10);
        let mut octets = [0; 7];
        for (octet, value) in octets.iter_mut().zip(time) {
            *octet = swapped(value);
        }
        octets[6] = swapped(quarters.unsigned_abs() % 80) | flag(quarters < 0, BIT_3);
        Self(octets)
    }

    fn decode(rest: &mut Reader<'_>, field: &'static str) -> Result<Self, SmsError> {
        let mut octets = [0; 7];
        octets.copy_from_slice(rest.take(7, field)?);
        Ok(Self(octets))
    }
}

/// The time in the form of RFC 3339. A digit that is none counts as 0 (TS 23.040 §9.2.3.11).
impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digit = |value: u8| if value > 9 { 0 } else { value };
        let number = |octet: u8| digit(octet & 0x0f) * 10 + digit(octet >> 4);
        let [year, month, day, hour, minute, second] =
            [0, 1, 2, 3, 4, 5].map(|n| number(self.0[n]));
        let sign = if self.0[6] & BIT_3 == 0 { '+' } else { '-' };
        let quarters = number(self.0[6] & !BIT_3);
        write!(
            f,
            "20{year:02}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{sign}{:02}:{:02}",
            quarters / 4,
            quarters % 4 * 15
        )
    }
}

/// How long the service centre tries to deliver a message (TS 23.040 §9.2.3.12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidityPeriod {
    Relative(u8),
    Enhanced([u8; 7]),
    Absolute(Timestamp),
}

/// SMS-SUBMIT (TS 23.040 §9.2.2.2): a message that the UE sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmsSubmit {
    /// TP-RD: the service centre need not take the message a second time
    pub reject_duplicates: bool,
    pub reply_path: bool,
    /// TP-SRR: the UE wants an [`StatusReport`]
    pub status_report_request: bool,
    /// TP-MR
    pub reference: u8,
    pub destination: Address,
    pub protocol_id: u8,
    pub validity: Option<ValidityPeriod>,
    pub user_data: UserData,
}

/// SMS-DELIVER (TS 23.040 §9.2.2.1): a message that the UE gets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmsDeliver {
    /// The service centre has more messages for the UE
    pub more_messages: bool,
    pub loop_prevention: bool,
    pub reply_path: bool,
    /// TP-SRI: the sender gets a status report
    pub status_report_indication: bool,
    pub originator: Address,
    pub protocol_id: u8,
    /// TP-SCTS
    pub service_centre_time: Timestamp,
    pub user_data: UserData,
}

/// SMS-STATUS-REPORT (TS 23.040 §9.2.2.3): what became of a message that the UE sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusReport {
    /// The service centre has more messages for the UE
    pub more_messages: bool,
    pub loop_prevention: bool,
    /// TP-SRQ: the report is about an SMS-COMMAND
    pub of_command: bool,
    /// The TP-MR of the message
    pub reference: u8,
    pub recipient: Address,
    pub service_centre_time: Timestamp,
    pub discharge_time: Timestamp,
    /// TP-ST, as received (TS 23.040 §9.2.3.15)
    pub status: u8,
    /// The parameters that follow, if the TP-Parameter-Indicator is there
    pub parameters: Option<Parameters>,
}

impl StatusReport {
    /// Whether the recipient has the message, or the service centre gave it on.
    #[must_use]
    pub fn is_delivered(&self) -> bool {
        matches!(self.status, 0x00 | 0x01)
    }

    /// Whether the service centre still tries to deliver the message.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        matches!(self.status, 0x20..=0x3f)
    }
}

/// The optional parameters of a report, which its TP-Parameter-Indicator names.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Parameters {
    pub protocol_id: Option<u8>,
    pub user_data: Option<UserData>,
}

/// SMS-SUBMIT-REPORT (TS 23.040 §9.2.2.2a): the answer to an [`SmsSubmit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmitReport {
    /// TP-FCS, which is there in an RP-ERROR only
    pub failure_cause: Option<u8>,
    /// Nothing if the report cannot be read beyond its first octet
    pub service_centre_time: Option<Timestamp>,
    pub parameters: Parameters,
}

/// SMS-DELIVER-REPORT (TS 23.040 §9.2.2.1a): the answer to an [`SmsDeliver`] or
/// [`StatusReport`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeliverReport {
    /// TP-FCS, which is there in an RP-ERROR only
    pub failure_cause: Option<u8>,
    pub parameters: Parameters,
}

/// What an RP-DATA to the network holds. An SMS-COMMAND is not known here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TpduFromUe {
    Submit(SmsSubmit),
}

/// What an RP-DATA to the UE holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TpduToUe {
    Deliver(SmsDeliver),
    StatusReport(StatusReport),
}

impl TpduFromUe {
    pub fn decode(octets: &[u8]) -> Result<Self, SmsError> {
        let mut rest = Reader::new(octets);
        let first = rest.octet("the first octet")?;
        if first & 0b11 != SUBMIT {
            return Err(SmsError::Invalid("TP-Message-Type-Indicator"));
        }
        SmsSubmit::decode(first, &mut rest).map(Self::Submit)
    }
}

impl TpduToUe {
    pub fn decode(octets: &[u8]) -> Result<Self, SmsError> {
        let mut rest = Reader::new(octets);
        let first = rest.octet("the first octet")?;
        match first & 0b11 {
            STATUS_REPORT => StatusReport::decode(first, &mut rest).map(Self::StatusReport),
            SUBMIT => Err(SmsError::Invalid("TP-Message-Type-Indicator")),
            // The reserved type counts as an SMS-DELIVER (§9.2.3.1).
            _ => SmsDeliver::decode(first, &mut rest).map(Self::Deliver),
        }
    }
}

impl SmsSubmit {
    fn decode(first: u8, rest: &mut Reader<'_>) -> Result<Self, SmsError> {
        const VALIDITY: &str = "TP-Validity-Period";
        let reference = rest.octet("TP-Message-Reference")?;
        let destination = Address::from_tp(rest, "TP-Destination-Address")?;
        let protocol_id = rest.octet("TP-Protocol-Identifier")?;
        let data_coding = rest.octet("TP-Data-Coding-Scheme")?;
        let validity = match first >> 3 & 0b11 {
            0b00 => None,
            0b10 => Some(ValidityPeriod::Relative(rest.octet(VALIDITY)?)),
            0b01 => {
                let Timestamp(octets) = Timestamp::decode(rest, VALIDITY)?;
                Some(ValidityPeriod::Enhanced(octets))
            }
            _ => Some(ValidityPeriod::Absolute(Timestamp::decode(rest, VALIDITY)?)),
        };
        Ok(Self {
            reject_duplicates: first & BIT_2 != 0,
            reply_path: first & REPLY_PATH != 0,
            status_report_request: first & BIT_5 != 0,
            reference,
            destination,
            protocol_id,
            validity,
            user_data: UserData::decode(rest, data_coding, first & USER_DATA_HEADER != 0)?,
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>, SmsError> {
        let (format, validity) = match &self.validity {
            None => (0b00, vec![]),
            Some(ValidityPeriod::Relative(value)) => (0b10, vec![*value]),
            Some(ValidityPeriod::Enhanced(octets)) => (0b01, octets.to_vec()),
            Some(ValidityPeriod::Absolute(Timestamp(octets))) => (0b11, octets.to_vec()),
        };
        let first = SUBMIT
            | flag(self.reject_duplicates, BIT_2)
            | format << 3
            | flag(self.status_report_request, BIT_5)
            | self.user_data.header_bit()
            | flag(self.reply_path, REPLY_PATH);
        let mut out = vec![first, self.reference];
        out.extend(self.destination.to_tp()?);
        out.extend([self.protocol_id, self.user_data.data_coding]);
        out.extend(validity);
        self.user_data.put(&mut out);
        Ok(out)
    }
}

impl SmsDeliver {
    fn decode(first: u8, rest: &mut Reader<'_>) -> Result<Self, SmsError> {
        let originator = Address::from_tp(rest, "TP-Originating-Address")?;
        let protocol_id = rest.octet("TP-Protocol-Identifier")?;
        let data_coding = rest.octet("TP-Data-Coding-Scheme")?;
        Ok(Self {
            // 0: more messages wait (§9.2.3.2)
            more_messages: first & BIT_2 == 0,
            loop_prevention: first & BIT_3 != 0,
            reply_path: first & REPLY_PATH != 0,
            status_report_indication: first & BIT_5 != 0,
            originator,
            protocol_id,
            service_centre_time: Timestamp::decode(rest, "TP-Service-Centre-Time-Stamp")?,
            user_data: UserData::decode(rest, data_coding, first & USER_DATA_HEADER != 0)?,
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>, SmsError> {
        let first = DELIVER
            | flag(!self.more_messages, BIT_2)
            | flag(self.loop_prevention, BIT_3)
            | flag(self.status_report_indication, BIT_5)
            | self.user_data.header_bit()
            | flag(self.reply_path, REPLY_PATH);
        let mut out = vec![first];
        out.extend(self.originator.to_tp()?);
        out.extend([self.protocol_id, self.user_data.data_coding]);
        out.extend(self.service_centre_time.0);
        self.user_data.put(&mut out);
        Ok(out)
    }
}

impl StatusReport {
    fn decode(first: u8, rest: &mut Reader<'_>) -> Result<Self, SmsError> {
        Ok(Self {
            more_messages: first & BIT_2 == 0,
            loop_prevention: first & BIT_3 != 0,
            of_command: first & BIT_5 != 0,
            reference: rest.octet("TP-Message-Reference")?,
            recipient: Address::from_tp(rest, "TP-Recipient-Address")?,
            service_centre_time: Timestamp::decode(rest, "TP-Service-Centre-Time-Stamp")?,
            discharge_time: Timestamp::decode(rest, "TP-Discharge-Time")?,
            status: rest.octet("TP-Status")?,
            parameters: if rest.is_empty() {
                None
            } else {
                Some(Parameters::decode(rest, first, |_| Ok(()))?.0)
            },
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>, SmsError> {
        let first = STATUS_REPORT
            | flag(!self.more_messages, BIT_2)
            | flag(self.loop_prevention, BIT_3)
            | flag(self.of_command, BIT_5)
            | self.parameters.as_ref().map_or(0, Parameters::header_bit);
        let mut out = vec![first, self.reference];
        out.extend(self.recipient.to_tp()?);
        out.extend(self.service_centre_time.0);
        out.extend(self.discharge_time.0);
        out.push(self.status);
        if let Some(parameters) = &self.parameters {
            parameters.put(&mut out, &[]);
        }
        Ok(out)
    }
}

impl Parameters {
    /// Reads the TP-Parameter-Indicator, then with `between` what a report has behind it, then
    /// the parameters. A reserved bit says that something follows them, which is left out.
    fn decode<T>(
        rest: &mut Reader<'_>,
        first: u8,
        between: impl FnOnce(&mut Reader<'_>) -> Result<T, SmsError>,
    ) -> Result<(Self, T), SmsError> {
        const FIELD: &str = "TP-Parameter-Indicator";
        let indicator = rest.octet(FIELD)?;
        let mut last = indicator;
        while last & EXTENDED != 0 {
            last = rest.octet(FIELD)?;
        }
        let between = between(rest)?;
        let mut optional = |bit: u8, field| {
            (indicator & bit != 0)
                .then(|| rest.octet(field))
                .transpose()
        };
        let protocol_id = optional(HAS_PROTOCOL_ID, "TP-Protocol-Identifier")?;
        // Without a TP-DCS it is the 7 bit alphabet (§9.2.3.27).
        let data_coding = optional(HAS_DATA_CODING, "TP-Data-Coding-Scheme")?.unwrap_or(0);
        let user_data = if indicator & HAS_USER_DATA == 0 {
            None
        } else {
            let header = first & USER_DATA_HEADER != 0;
            Some(UserData::decode(rest, data_coding, header)?)
        };
        let parameters = Self {
            protocol_id,
            user_data,
        };
        Ok((parameters, between))
    }

    fn put(&self, out: &mut Vec<u8>, between: &[u8]) {
        let user_data = self.user_data.is_some();
        out.push(
            flag(self.protocol_id.is_some(), HAS_PROTOCOL_ID)
                | flag(user_data, HAS_DATA_CODING | HAS_USER_DATA),
        );
        out.extend_from_slice(between);
        out.extend(self.protocol_id);
        if let Some(user_data) = &self.user_data {
            out.push(user_data.data_coding);
            user_data.put(out);
        }
    }

    fn header_bit(&self) -> u8 {
        self.user_data.as_ref().map_or(0, UserData::header_bit)
    }
}

/// Reads the first octet of a report, and the failure cause if it is one of an RP-ERROR. Nothing
/// if the rest of the report is not to be looked at: unused bits are set (§9.2.2.1a, §9.2.2.2a).
fn report_start(
    rest: &mut Reader<'_>,
    indicator: u8,
    in_error: bool,
) -> Result<Option<(u8, Option<u8>)>, SmsError> {
    const UNUSED: u8 = 0b1011_1100;
    let first = rest.octet("the first octet")?;
    if first & 0b11 != indicator {
        return Err(SmsError::Invalid("TP-Message-Type-Indicator"));
    }
    if !in_error {
        return Ok(Some((first, None)));
    }
    if first & UNUSED != 0 {
        return Ok(None);
    }
    Ok(Some((first, Some(rest.octet("TP-Failure-Cause")?))))
}

impl SubmitReport {
    /// Reads the report of an RP-ERROR (`in_error`) or an RP-ACK.
    pub fn decode(octets: &[u8], in_error: bool) -> Result<Self, SmsError> {
        let mut rest = Reader::new(octets);
        let Some((first, failure_cause)) = report_start(&mut rest, SUBMIT, in_error)? else {
            return Ok(Self {
                failure_cause: Some(UNSPECIFIED_FAILURE),
                service_centre_time: None,
                parameters: Parameters::default(),
            });
        };
        let (parameters, time) = Parameters::decode(&mut rest, first, |rest| {
            Timestamp::decode(rest, "TP-Service-Centre-Time-Stamp")
        })?;
        Ok(Self {
            failure_cause,
            service_centre_time: Some(time),
            parameters,
        })
    }

    /// The octets of the report, which needs the time of the service centre.
    pub fn encode(&self) -> Result<Vec<u8>, SmsError> {
        let time = self
            .service_centre_time
            .ok_or(SmsError::Invalid("TP-Service-Centre-Time-Stamp"))?;
        let mut out = vec![SUBMIT | self.parameters.header_bit()];
        out.extend(self.failure_cause);
        self.parameters.put(&mut out, &time.0);
        Ok(out)
    }
}

impl DeliverReport {
    /// Reads the report of an RP-ERROR (`in_error`) or an RP-ACK.
    pub fn decode(octets: &[u8], in_error: bool) -> Result<Self, SmsError> {
        let mut rest = Reader::new(octets);
        let Some((first, failure_cause)) = report_start(&mut rest, DELIVER, in_error)? else {
            return Ok(Self {
                failure_cause: Some(UNSPECIFIED_FAILURE),
                parameters: Parameters::default(),
            });
        };
        let (parameters, ()) = Parameters::decode(&mut rest, first, |_| Ok(()))?;
        Ok(Self {
            failure_cause,
            parameters,
        })
    }

    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![DELIVER | self.parameters.header_bit()];
        out.extend(self.failure_cause);
        self.parameters.put(&mut out, &[]);
        out
    }
}
