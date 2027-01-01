//! The text of a short message: from the user data and into it, in parts if it is long
//! (TS 23.038, TS 23.040 §9.2.3.24).

use super::{alphabet, Coding, SmsError, UserData};

/// TP-DCS of the default alphabet and of UCS2, without a message class
const SEVEN_BIT: u8 = 0x00;
const UCS2: u8 = 0x08;

/// The elements of a user data header that number the parts, with an 8 and with a 16 bit reference
const PARTS: u8 = 0x00;
const PARTS_16_BIT: u8 = 0x08;

/// The octets that the header of a part takes: its length and one element.
const PART_HEADER: usize = 6;

/// Which part of a longer message a message is (TS 23.040 §9.2.3.24.1 and §9.2.3.24.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Part {
    pub reference: PartReference,
    /// How many parts there are, 1 at least
    pub count: u8,
    /// Which one this is, from 1 to `count`
    pub number: u8,
}

/// What the parts of one message have in common. The two forms do not mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartReference {
    Short(u8),
    Long(u16),
}

impl UserData {
    /// `text` in the default alphabet, or in UCS2 if it has another character. A text that is
    /// longer than one message comes in parts, all with `reference`.
    pub fn from_text(text: &str, reference: u8) -> Result<Vec<Self>, SmsError> {
        let septets: Option<Vec<_>> = text.chars().map(alphabet::septets).collect();
        // Nothing may be split inside a character: what belongs together stays in one piece.
        let (coding, pieces, most, most_in_part) = match septets {
            Some(septets) => (SEVEN_BIT, septets, 160, 153),
            None => (UCS2, text.chars().map(ucs2).collect(), 140, 134),
        };
        if pieces.iter().map(Vec::len).sum::<usize>() <= most {
            return Ok(vec![Self::whole(coding, &pieces.concat())?]);
        }
        let mut parts = vec![vec![]];
        for piece in pieces {
            if parts.last().map_or(0, Vec::len) + piece.len() > most_in_part {
                parts.push(vec![]);
            }
            if let Some(part) = parts.last_mut() {
                part.extend(piece);
            }
        }
        let count = u8::try_from(parts.len()).map_err(|_| SmsError::TooLong("the text"))?;
        (1..=count)
            .zip(parts)
            .map(|(number, part)| {
                let header = [5, PARTS, 3, reference, count, number];
                Self::with_header(coding, header, &part)
            })
            .collect()
    }

    fn whole(coding: u8, text: &[u8]) -> Result<Self, SmsError> {
        let octets = match Coding::of(coding) {
            Coding::SevenBit => alphabet::pack(text, 0),
            Coding::Octets | Coding::Ucs2 => text.to_vec(),
        };
        Self::new(coding, false, length(text.len())?, octets)
    }

    fn with_header(coding: u8, header: [u8; PART_HEADER], text: &[u8]) -> Result<Self, SmsError> {
        let (count, mut octets) = match Coding::of(coding) {
            Coding::SevenBit => {
                let skipped = septets_before_text(PART_HEADER);
                (skipped + text.len(), alphabet::pack(text, skipped * 7))
            }
            Coding::Octets | Coding::Ucs2 => {
                (PART_HEADER + text.len(), [&[0; PART_HEADER], text].concat())
            }
        };
        octets[..PART_HEADER].copy_from_slice(&header);
        Self::new(coding, true, length(count)?, octets)
    }

    /// The text without the header, or nothing if the data is not a text that can be read here.
    ///
    /// The national language tables of TS 23.038 Annex A are not known: a character of them is
    /// read as the one of the default alphabet that has its code.
    #[must_use]
    pub fn text(&self) -> Option<String> {
        let header = self.header_octets()?;
        match Coding::of(self.data_coding()) {
            Coding::SevenBit => {
                let skipped = septets_before_text(header);
                let count = usize::from(self.length()).checked_sub(skipped)?;
                let septets = alphabet::unpack(self.octets(), skipped * 7, count);
                Some(alphabet::text(&septets))
            }
            Coding::Ucs2 => {
                let units: Vec<u16> = self.octets()[header..]
                    .chunks_exact(2)
                    .map(|unit| u16::from_be_bytes([unit[0], unit[1]]))
                    .collect();
                Some(String::from_utf16_lossy(&units))
            }
            Coding::Octets => None,
        }
    }

    /// Which part of a longer message this is, or nothing if it is a message of its own.
    #[must_use]
    pub fn part(&self) -> Option<Part> {
        let header = self.octets().get(1..self.header_octets()?)?;
        let (mut rest, mut found) = (header, None);
        while let [id, length, after @ ..] = rest {
            // An element that is longer than the header makes the whole header void (§9.2.3.24).
            let (value, next) = after.split_at_checked(usize::from(*length))?;
            // Of elements that exclude each other the last one counts.
            match (*id, value) {
                (PARTS, [reference, count, number]) => {
                    found = Some((PartReference::Short(*reference), *count, *number));
                }
                (PARTS_16_BIT, [high, low, count, number]) => {
                    let reference = u16::from_be_bytes([*high, *low]);
                    found = Some((PartReference::Long(reference), *count, *number));
                }
                _ => {}
            }
            rest = next;
        }
        let (reference, count, number) = found.filter(|_| rest.is_empty())?;
        let part = Part {
            reference,
            count,
            number,
        };
        (1..=count).contains(&number).then_some(part)
    }

    /// How many octets the header takes with its length, or nothing if it is longer than the data.
    fn header_octets(&self) -> Option<usize> {
        if !self.has_header() {
            return Some(0);
        }
        let octets = usize::from(*self.octets().first()?) + 1;
        (octets <= self.octets().len()).then_some(octets)
    }
}

fn ucs2(character: char) -> Vec<u8> {
    let mut units = [0; 2];
    let units = character.encode_utf16(&mut units);
    units.iter().flat_map(|unit| unit.to_be_bytes()).collect()
}

/// The text of 7 bit characters begins at the first septet after the header.
fn septets_before_text(header: usize) -> usize {
    (header * 8).div_ceil(7)
}

fn length(count: usize) -> Result<u8, SmsError> {
    u8::try_from(count).map_err(|_| SmsError::TooLong("the text"))
}
