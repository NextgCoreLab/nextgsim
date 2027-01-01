//! The addresses of the service centre and of the other user (TS 24.011 §8.2.5, TS 23.040
//! §9.1.2.5).

use super::{alphabet, Reader, SmsError};
use std::fmt;
use std::str::FromStr;

/// The most digits of an address: 10 octets of two digits.
const MAX_DIGITS: usize = 20;

/// The type octets that a user can write: an international number, and one of which nothing is
/// known. Both in the numbering plan E.164.
const INTERNATIONAL: u8 = 0x91;
const UNKNOWN: u8 = 0x81;
/// The type of number 111: a second octet has the type of number.
const EXTENDED: u8 = 0x70;
/// The type of number 101: the address is a name.
const ALPHANUMERIC: u8 = 0x50;

const SIGNS: &[u8; 15] = b"0123456789*#abc";

/// An address: a number, or a name in place of it.
///
/// `Display` gives the number or the name, `Debug` does not.
#[derive(Clone, PartialEq, Eq)]
pub struct Address {
    /// The type octet as it was received: type of number and numbering plan
    kind: u8,
    /// The second type octet, with the extended type of number (emergency number)
    extended: Option<u8>,
    value: Value,
}

#[derive(Clone, PartialEq, Eq)]
enum Value {
    Digits(String),
    /// A name in the 7 bit alphabet of TS 23.038, as received, with its length in semi-octets
    Name {
        semi_octets: u8,
        octets: Vec<u8>,
    },
}

impl fmt::Debug for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let signs = match &self.value {
            Value::Digits(digits) => digits.len(),
            Value::Name { semi_octets, .. } => usize::from(*semi_octets),
        };
        write!(f, "Address({:#04x}, {signs} semi-octets)", self.kind)
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.value {
            Value::Digits(digits) => {
                let international = self.kind & 0x70 == INTERNATIONAL & 0x70;
                write!(f, "{}{digits}", if international { "+" } else { "" })
            }
            Value::Name {
                semi_octets,
                octets,
            } => {
                let count = usize::from(*semi_octets) * 4 / 7;
                f.write_str(&alphabet::text(&alphabet::unpack(octets, 0, count)))
            }
        }
    }
}

/// A number as a user writes it: 1 to 20 digits, `*` and `#`, after a `+` if it is international.
impl FromStr for Address {
    type Err = SmsError;

    fn from_str(number: &str) -> Result<Self, SmsError> {
        let (kind, digits) = match number.strip_prefix('+') {
            Some(digits) => (INTERNATIONAL, digits),
            None => (UNKNOWN, number),
        };
        if digits.is_empty() || !digits.bytes().all(|d| SIGNS[..12].contains(&d)) {
            return Err(SmsError::Invalid("the number"));
        }
        if digits.len() > MAX_DIGITS {
            return Err(SmsError::TooLong("the number"));
        }
        Ok(Self {
            kind,
            extended: None,
            value: Value::Digits(digits.to_string()),
        })
    }
}

impl Address {
    /// The address as an address of the relay layer: with the length in octets.
    pub(crate) fn to_rp(&self) -> Result<Vec<u8>, SmsError> {
        let Value::Digits(digits) = &self.value else {
            return Err(SmsError::Invalid("the address of the service centre"));
        };
        let digits = to_semi_octets(digits)?;
        let length = u8::try_from(digits.len() + 1).map_err(|_| SmsError::TooLong("an address"))?;
        Ok([vec![length, self.kind], digits].concat())
    }

    /// Reads the contents of an address of the relay layer.
    pub(crate) fn from_rp(contents: &[u8]) -> Result<Self, SmsError> {
        const FIELD: &str = "the address of the service centre";
        // §8.2.5: 2 to 11 octets
        match contents {
            [] | [_] => Err(SmsError::TooShort(FIELD)),
            [_, digits @ ..] if digits.len() > MAX_DIGITS / 2 => Err(SmsError::TooLong(FIELD)),
            [kind, digits @ ..] => Ok(Self {
                kind: *kind,
                extended: None,
                value: Value::Digits(from_semi_octets(digits, digits.len() * 2)),
            }),
        }
    }

    /// The address as one of the transfer layer: with the length in semi-octets.
    pub(crate) fn to_tp(&self) -> Result<Vec<u8>, SmsError> {
        let (semi_octets, value) = match &self.value {
            Value::Digits(digits) => {
                // `FromStr` and the readers let no more than 20 digits in.
                let count = u8::try_from(digits.len());
                let count = count.map_err(|_| SmsError::TooLong("an address"))?;
                (count, to_semi_octets(digits)?)
            }
            Value::Name {
                semi_octets,
                octets,
            } => (*semi_octets, octets.clone()),
        };
        let mut out = vec![semi_octets, self.kind];
        out.extend(self.extended);
        out.extend(value);
        Ok(out)
    }

    /// Reads an address of the transfer layer.
    pub(crate) fn from_tp(rest: &mut Reader<'_>, field: &'static str) -> Result<Self, SmsError> {
        let semi_octets = rest.octet(field)?;
        let count = usize::from(semi_octets);
        if count > MAX_DIGITS {
            return Err(SmsError::TooLong(field));
        }
        let kind = rest.octet(field)?;
        let extended = match kind & 0x70 {
            EXTENDED => Some(rest.octet(field)?),
            _ => None,
        };
        let octets = rest.take(count.div_ceil(2), field)?;
        let value = if kind & 0x70 == ALPHANUMERIC {
            Value::Name {
                semi_octets,
                octets: octets.to_vec(),
            }
        } else {
            Value::Digits(from_semi_octets(octets, count))
        };
        Ok(Self {
            kind,
            extended,
            value,
        })
    }
}

/// Two digits in each octet, the first in the low half; a last half without a digit is 1111.
fn to_semi_octets(digits: &str) -> Result<Vec<u8>, SmsError> {
    let code = |digit: u8| {
        let at = SIGNS.iter().position(|sign| *sign == digit);
        at.and_then(|at| u8::try_from(at).ok())
            .ok_or(SmsError::Invalid("an address"))
    };
    digits
        .as_bytes()
        .chunks(2)
        .map(|pair| {
            let second = pair.get(1).map_or(Ok(0x0f), |digit| code(*digit))?;
            Ok(second << 4 | code(pair[0])?)
        })
        .collect()
}

/// The digits of `octets`. One that is 1111 is left out (TS 23.040 §9.1.2.3).
fn from_semi_octets(octets: &[u8], count: usize) -> String {
    octets
        .iter()
        .flat_map(|octet| [octet & 0x0f, octet >> 4])
        .take(count)
        .filter_map(|code| SIGNS.get(usize::from(code)).map(|sign| char::from(*sign)))
        .collect()
}
