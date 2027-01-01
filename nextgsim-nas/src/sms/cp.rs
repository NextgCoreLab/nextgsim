//! The messages of the connection management sublayer (TS 24.011 §7.2 and §8.1).

use super::{put_with_length, Reader, SmsError};
use thiserror::Error;

/// The protocol discriminator of the short message service (TS 24.007 §11.2.3.1.1).
const PROTOCOL_DISCRIMINATOR: u8 = 0b1001;

const CP_DATA: u8 = 0x01;
const CP_ACK: u8 = 0x04;
const CP_ERROR: u8 = 0x10;

/// The most octets of an RPDU in a CP-DATA (TS 24.011 §8.1.4.1).
const MAX_RPDU: usize = 248;

/// A transaction identifier (TS 24.007 §11.2.3.1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransactionId {
    /// 0 to 6; 7 is reserved, and the UE ignores a message that has it (TS 24.011 §9.2.2)
    pub value: u8,
    /// The flag: false in a message of the side that began the transaction, true in one to it
    pub to_originator: bool,
}

impl TransactionId {
    /// The value that is reserved.
    pub const RESERVED: u8 = 7;

    /// The identifier that the other side uses for the same transaction.
    #[must_use]
    pub fn of_the_other_side(self) -> Self {
        Self {
            to_originator: !self.to_originator,
            ..self
        }
    }

    fn from_octet(octet: u8) -> Self {
        Self {
            value: octet >> 4 & 0b111,
            to_originator: octet & 0x80 != 0,
        }
    }

    fn to_octet(self) -> u8 {
        u8::from(self.to_originator) << 7 | (self.value & 0b111) << 4 | PROTOCOL_DISCRIMINATOR
    }
}

/// The cause of a CP-ERROR (TS 24.011 §8.1.4.2, table 8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpCause(u8);

impl CpCause {
    pub const NETWORK_FAILURE: Self = Self(17);
    pub const CONGESTION: Self = Self(22);
    pub const INVALID_TRANSACTION_IDENTIFIER: Self = Self(81);
    pub const SEMANTICALLY_INCORRECT: Self = Self(95);
    pub const INVALID_MANDATORY_INFORMATION: Self = Self(96);
    pub const UNKNOWN_MESSAGE_TYPE: Self = Self(97);
    pub const NOT_COMPATIBLE_WITH_STATE: Self = Self(98);
    pub const UNKNOWN_INFORMATION_ELEMENT: Self = Self(99);
    pub const PROTOCOL_ERROR: Self = Self(111);

    /// The cause with this number. One that is not in the table is a protocol error.
    #[must_use]
    pub fn from_number(number: u8) -> Self {
        match number {
            17 | 22 | 81 | 95..=99 => Self(number),
            _ => Self::PROTOCOL_ERROR,
        }
    }

    #[must_use]
    pub fn number(self) -> u8 {
        self.0
    }
}

/// What a CP message says.
#[derive(Clone, PartialEq, Eq)]
pub enum CpBody {
    /// CP-DATA with an RPDU
    Data(Vec<u8>),
    /// CP-ACK
    Ack,
    /// CP-ERROR
    Error(CpCause),
}

impl std::fmt::Debug for CpBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Data(rpdu) => write!(f, "Data({} octets)", rpdu.len()),
            Self::Ack => write!(f, "Ack"),
            Self::Error(cause) => write!(f, "Error({})", cause.0),
        }
    }
}

/// A CP message: the whole of an SMS payload container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpMessage {
    pub transaction: TransactionId,
    pub body: CpBody,
}

/// Why a CP message cannot be read. What the receiver does then is in TS 24.011 §9.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CpDecodeError {
    /// Too short for a message type, or not a message of SMS: it is ignored
    #[error("not a CP message")]
    NotCp,
    /// Answered with cause 97
    #[error("unknown CP message type {message_type:#04x}")]
    UnknownType {
        transaction: TransactionId,
        message_type: u8,
    },
    /// Answered with cause 96, but not if it is a CP-ERROR itself
    #[error("CP message {message_type:#04x}: {error}")]
    Mandatory {
        transaction: TransactionId,
        message_type: u8,
        error: SmsError,
    },
}

impl CpDecodeError {
    /// The CP-ERROR that answers the message, if one does (TS 24.011 §9.2).
    #[must_use]
    pub fn answer(&self) -> Option<CpMessage> {
        let (transaction, cause) = match *self {
            Self::NotCp => return None,
            Self::UnknownType { transaction, .. } => (transaction, CpCause::UNKNOWN_MESSAGE_TYPE),
            Self::Mandatory {
                message_type: CP_ERROR,
                ..
            } => return None,
            Self::Mandatory { transaction, .. } => {
                (transaction, CpCause::INVALID_MANDATORY_INFORMATION)
            }
        };
        (transaction.value != TransactionId::RESERVED).then(|| CpMessage {
            transaction: transaction.of_the_other_side(),
            body: CpBody::Error(cause),
        })
    }
}

impl CpMessage {
    /// Reads a CP message from a payload container.
    pub fn decode(octets: &[u8]) -> Result<Self, CpDecodeError> {
        let &[first, message_type, ref rest @ ..] = octets else {
            return Err(CpDecodeError::NotCp);
        };
        if first & 0x0f != PROTOCOL_DISCRIMINATOR {
            return Err(CpDecodeError::NotCp);
        }
        let transaction = TransactionId::from_octet(first);
        let mut rest = Reader::new(rest);
        let body = match message_type {
            CP_DATA => rest
                .with_length("CP-User data")
                .and_then(|rpdu| match rpdu.len() {
                    0 => Err(SmsError::TooShort("CP-User data")),
                    1..=MAX_RPDU => Ok(CpBody::Data(rpdu.to_vec())),
                    _ => Err(SmsError::TooLong("CP-User data")),
                }),
            CP_ACK => Ok(CpBody::Ack),
            CP_ERROR => rest
                .octet("CP-Cause")
                .map(|cause| CpBody::Error(CpCause::from_number(cause & 0x7f))),
            _ => {
                return Err(CpDecodeError::UnknownType {
                    transaction,
                    message_type,
                })
            }
        };
        body.map(|body| Self { transaction, body })
            .map_err(|error| CpDecodeError::Mandatory {
                transaction,
                message_type,
                error,
            })
    }

    /// The payload container with this message.
    pub fn encode(&self) -> Result<Vec<u8>, SmsError> {
        let mut out = vec![self.transaction.to_octet()];
        match &self.body {
            CpBody::Data(rpdu) => {
                out.push(CP_DATA);
                put_with_length(&mut out, rpdu, MAX_RPDU, "CP-User data")?;
            }
            CpBody::Ack => out.push(CP_ACK),
            CpBody::Error(cause) => out.extend([CP_ERROR, cause.0]),
        }
        Ok(out)
    }
}
