//! The messages of the short message relay layer (TS 24.011 §7.3 and §8.2).

use super::{put_with_length, Address, Direction, Reader, SmsError};
use thiserror::Error;

/// The identifier of the RP-User Data in an RP-ACK or RP-ERROR.
const USER_DATA_IEI: u8 = 0x41;

/// The most octets of a TPDU (TS 24.011 §8.2.5.3).
const MAX_TPDU: usize = 232;

/// The message type indicators without the bit that says that the network sends the message
/// (TS 24.011 table 8.3).
const DATA: u8 = 0b000;
const ACK: u8 = 0b010;
const ERROR: u8 = 0b100;
const SMMA: u8 = 0b110;

/// The cause of an RP-ERROR (TS 24.011 §8.2.5.4, table 8.4), as it was received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpCause(pub u8);

impl RpCause {
    pub const MEMORY_CAPACITY_EXCEEDED: Self = Self(22);
    pub const TEMPORARY_FAILURE: Self = Self(41);
    pub const INVALID_REFERENCE: Self = Self(81);
    pub const SEMANTICALLY_INCORRECT: Self = Self(95);
    pub const INVALID_MANDATORY_INFORMATION: Self = Self(96);
    pub const UNKNOWN_MESSAGE_TYPE: Self = Self(97);
    pub const NOT_COMPATIBLE_WITH_STATE: Self = Self(98);
    pub const PROTOCOL_ERROR: Self = Self(111);

    /// Whether the cause is a permanent failure of a memory available notification. One that is
    /// not in the table counts as 41, "Temporary failure" (table 8.4, part 3).
    #[must_use]
    pub fn is_permanent(self) -> bool {
        matches!(self.0, 30 | 69 | 95..=99 | 111 | 127)
    }
}

/// What an RP message says.
#[derive(Clone, PartialEq, Eq)]
pub enum RpBody {
    /// RP-DATA
    Data {
        /// The service centre: where the message goes to, or where it comes from
        service_centre: Address,
        tpdu: Vec<u8>,
    },
    /// RP-ACK
    Ack { tpdu: Option<Vec<u8>> },
    /// RP-ERROR
    Error {
        cause: RpCause,
        tpdu: Option<Vec<u8>>,
    },
    /// RP-SMMA: the UE has memory for messages again
    MemoryAvailable,
}

impl std::fmt::Debug for RpBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let octets = |tpdu: &Option<Vec<u8>>| tpdu.as_ref().map_or(0, Vec::len);
        match self {
            Self::Data { tpdu, .. } => write!(f, "Data({} octets)", tpdu.len()),
            Self::Ack { tpdu } => write!(f, "Ack({} octets)", octets(tpdu)),
            Self::Error { cause, tpdu } => {
                write!(f, "Error({}, {} octets)", cause.0, octets(tpdu))
            }
            Self::MemoryAvailable => write!(f, "MemoryAvailable"),
        }
    }
}

/// An RP message: what a CP-DATA holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpMessage {
    /// The message reference, by which an answer belongs to its message
    pub reference: u8,
    pub body: RpBody,
}

/// Why an RP message cannot be read. What the receiver does then is in TS 24.011 §9.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum RpDecodeError {
    /// Too short for a type and a reference: it is ignored
    #[error("not an RP message")]
    NotRp,
    /// A reserved message type
    #[error("unknown RP message type")]
    UnknownType { reference: u8 },
    /// An RP-DATA or RP-ACK that is not complete
    #[error("RP message: {error}")]
    Mandatory { reference: u8, error: SmsError },
}

impl RpDecodeError {
    /// The RP-ERROR that answers the message, if one does (TS 24.011 §9.3).
    #[must_use]
    pub fn answer(&self) -> Option<RpMessage> {
        let (reference, cause) = match *self {
            Self::NotRp => return None,
            Self::UnknownType { reference } => (reference, RpCause::UNKNOWN_MESSAGE_TYPE),
            Self::Mandatory { reference, .. } => {
                (reference, RpCause::INVALID_MANDATORY_INFORMATION)
            }
        };
        Some(RpMessage {
            reference,
            body: RpBody::Error { cause, tpdu: None },
        })
    }
}

impl RpMessage {
    /// Reads an RP message that goes in `direction`.
    pub fn decode(octets: &[u8], direction: Direction) -> Result<Self, RpDecodeError> {
        let &[first, reference, ref rest @ ..] = octets else {
            return Err(RpDecodeError::NotRp);
        };
        let indicator = first & 0b111;
        let from_network = indicator & 1 == 1;
        if from_network != (direction == Direction::ToUe) {
            return Err(RpDecodeError::UnknownType { reference });
        }
        let mut rest = Reader::new(rest);
        let body = match indicator & 0b110 {
            DATA => decode_data(&mut rest, direction),
            ACK => decode_user_data(&mut rest).map(|tpdu| RpBody::Ack { tpdu }),
            // One that cannot be read counts as cause 111 without anything else (§9.3.4).
            ERROR => Ok(decode_error(&mut rest).unwrap_or(RpBody::Error {
                cause: RpCause::PROTOCOL_ERROR,
                tpdu: None,
            })),
            // SMMA, which only the UE sends.
            _ if direction == Direction::ToNetwork => Ok(RpBody::MemoryAvailable),
            _ => return Err(RpDecodeError::UnknownType { reference }),
        };
        body.map(|body| Self { reference, body })
            .map_err(|error| RpDecodeError::Mandatory { reference, error })
    }

    /// The octets of this message, which goes in `direction`.
    pub fn encode(&self, direction: Direction) -> Result<Vec<u8>, SmsError> {
        let indicator = match &self.body {
            RpBody::Data { .. } => DATA,
            RpBody::Ack { .. } => ACK,
            RpBody::Error { .. } => ERROR,
            RpBody::MemoryAvailable if direction == Direction::ToNetwork => SMMA,
            RpBody::MemoryAvailable => return Err(SmsError::Invalid("RP-SMMA to the UE")),
        };
        let mut out = vec![
            indicator | u8::from(direction == Direction::ToUe),
            self.reference,
        ];
        match &self.body {
            RpBody::Data {
                service_centre,
                tpdu,
            } => {
                // The address of the UE's side is there without contents.
                let address = service_centre.to_rp()?;
                match direction {
                    Direction::ToNetwork => {
                        out.push(0);
                        out.extend(address);
                    }
                    Direction::ToUe => {
                        out.extend(address);
                        out.push(0);
                    }
                }
                put_with_length(&mut out, tpdu, MAX_TPDU, "RP-User Data")?;
            }
            RpBody::Ack { tpdu } => encode_user_data(&mut out, tpdu.as_deref())?,
            RpBody::Error { cause, tpdu } => {
                out.extend([1, cause.0 & 0x7f]);
                encode_user_data(&mut out, tpdu.as_deref())?;
            }
            RpBody::MemoryAvailable => {}
        }
        Ok(out)
    }
}

fn decode_data(rest: &mut Reader<'_>, direction: Direction) -> Result<RpBody, SmsError> {
    // An address of the UE's side is not looked at: a message is not refused for it (§7.3.1).
    let originator = rest.with_length("RP-Originator Address")?;
    let destination = rest.with_length("RP-Destination Address")?;
    let service_centre = match direction {
        Direction::ToNetwork => destination,
        Direction::ToUe => originator,
    };
    let tpdu = rest.with_length("RP-User Data")?;
    if tpdu.is_empty() {
        return Err(SmsError::TooShort("RP-User Data"));
    }
    Ok(RpBody::Data {
        service_centre: Address::from_rp(service_centre)?,
        tpdu: tpdu.to_vec(),
    })
}

fn decode_error(rest: &mut Reader<'_>) -> Result<RpBody, SmsError> {
    // A diagnostic may follow the cause.
    let cause = rest.with_length("RP-Cause")?;
    let cause = *cause.first().ok_or(SmsError::TooShort("RP-Cause"))?;
    Ok(RpBody::Error {
        cause: RpCause(cause & 0x7f),
        tpdu: decode_user_data(rest)?,
    })
}

/// The optional RP-User Data of an answer. Another element is not one of this message.
fn decode_user_data(rest: &mut Reader<'_>) -> Result<Option<Vec<u8>>, SmsError> {
    if rest.is_empty() || rest.octet("RP-User Data")? != USER_DATA_IEI {
        return Ok(None);
    }
    Ok(Some(rest.with_length("RP-User Data")?.to_vec()))
}

fn encode_user_data(out: &mut Vec<u8>, tpdu: Option<&[u8]>) -> Result<(), SmsError> {
    let Some(tpdu) = tpdu else { return Ok(()) };
    out.push(USER_DATA_IEI);
    put_with_length(out, tpdu, MAX_TPDU, "RP-User Data")
}
