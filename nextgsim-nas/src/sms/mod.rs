//! The short message service over NAS: the messages between the UE and the SMSF.
//!
//! An SMS payload container of an UL or DL NAS TRANSPORT holds three layers, each inside the one
//! before it:
//!
//! - [`cp`]: CP-DATA, CP-ACK and CP-ERROR (TS 24.011 §7.2 and §8.1),
//! - [`rp`]: RP-DATA, RP-SMMA, RP-ACK and RP-ERROR (TS 24.011 §7.3 and §8.2),
//! - [`tpdu`]: SMS-SUBMIT, SMS-DELIVER and their reports (TS 23.040 §9.2), with the [`text`] in
//!   the alphabets of TS 23.038.
//!
//! The text of a message and the numbers are personal data. No error of this module holds a part
//! of them, and the `Debug` of a type that has them shows only lengths.

pub mod address;
pub mod alphabet;
pub mod cp;
pub mod rp;
pub mod text;
pub mod tpdu;

#[cfg(test)]
mod tests;

use thiserror::Error;

pub use address::Address;
pub use alphabet::Coding;
pub use cp::{CpBody, CpCause, CpDecodeError, CpMessage, TransactionId};
pub use rp::{RpBody, RpCause, RpDecodeError, RpMessage};
pub use text::{Part, PartReference};
pub use tpdu::{
    DeliverReport, Parameters, SmsDeliver, SmsSubmit, StatusReport, SubmitReport, Timestamp,
    TpduFromUe, TpduToUe, UserData, ValidityPeriod,
};

/// Which way a message goes. The same octets have another meaning in the other direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// From the UE to the network
    ToNetwork,
    /// From the network to the UE
    ToUe,
}

/// Why a part of a short message cannot be read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SmsError {
    /// The octets end before the field does
    #[error("the message ends inside {0}")]
    TooShort(&'static str),
    /// A field is longer than it may be
    #[error("{0} is too long")]
    TooLong(&'static str),
    /// A field has a value that it cannot have
    #[error("{0} is not valid")]
    Invalid(&'static str),
}

/// Reads the fields of a message one after the other.
pub(crate) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn new(octets: &'a [u8]) -> Self {
        Self(octets)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The next `n` octets, which are (a part of) `field`.
    pub(crate) fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], SmsError> {
        if n > self.0.len() {
            return Err(SmsError::TooShort(field));
        }
        let (octets, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(octets)
    }

    pub(crate) fn octet(&mut self, field: &'static str) -> Result<u8, SmsError> {
        Ok(self.take(1, field)?[0])
    }

    /// A field with an octet for its length before it.
    pub(crate) fn with_length(&mut self, field: &'static str) -> Result<&'a [u8], SmsError> {
        let n = self.octet(field)?;
        self.take(usize::from(n), field)
    }
}

/// Appends `value` with an octet for its length before it, which is at most `max`.
pub(crate) fn put_with_length(
    out: &mut Vec<u8>,
    value: &[u8],
    max: usize,
    field: &'static str,
) -> Result<(), SmsError> {
    let length = u8::try_from(value.len())
        .ok()
        .filter(|_| value.len() <= max);
    out.push(length.ok_or(SmsError::TooLong(field))?);
    out.extend_from_slice(value);
    Ok(())
}
