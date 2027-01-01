//! The characters of a short message (TS 23.038), and how 7 bit characters are packed into octets.

/// The GSM 7 bit default alphabet (TS 23.038 §6.2.1). 0x1b is the escape to [`EXTENSION`].
const DEFAULT: [char; 128] = [
    '@', '£', '$', '¥', 'è', 'é', 'ù', 'ì', 'ò', 'Ç', '\n', 'Ø', 'ø', '\r', 'Å', 'å', //
    'Δ', '_', 'Φ', 'Γ', 'Λ', 'Ω', 'Π', 'Ψ', 'Σ', 'Θ', 'Ξ', '\x1b', 'Æ', 'æ', 'ß', 'É', //
    ' ', '!', '"', '#', '¤', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', //
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', //
    '¡', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', //
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'Ä', 'Ö', 'Ñ', 'Ü', '§', //
    '¿', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', //
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'ä', 'ö', 'ñ', 'ü', 'à',
];

/// The extension table of the default alphabet (TS 23.038 §6.2.1.1): these follow an escape.
const EXTENSION: [(u8, char); 10] = [
    (0x0a, '\x0c'),
    (0x14, '^'),
    (0x28, '{'),
    (0x29, '}'),
    (0x2f, '\\'),
    (0x3c, '['),
    (0x3d, '~'),
    (0x3e, ']'),
    (0x40, '|'),
    (0x65, '€'),
];

const ESCAPE: u8 = 0x1b;

/// How the text of a message is coded, by its TP-DCS (TS 23.038 §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coding {
    /// The GSM 7 bit default alphabet
    SevenBit,
    /// 8 bit data, or a compressed text: octets without a meaning that is known here
    Octets,
    /// UCS2, which is read as UTF-16
    Ucs2,
}

impl Coding {
    /// The coding that `dcs` says. A reserved one counts as the default alphabet. Reserved bits
    /// that are set to 1 in the groups 111x do not change the coding.
    #[must_use]
    pub fn of(dcs: u8) -> Self {
        match dcs >> 4 {
            // General data coding, without and with automatic deletion
            0b0000..=0b0111 => match dcs >> 2 & 0b11 {
                _ if dcs & 0x20 != 0 => Self::Octets,
                0b01 => Self::Octets,
                0b10 => Self::Ucs2,
                _ => Self::SevenBit,
            },
            // Message waiting, with the text in UCS2
            0b1110 => Self::Ucs2,
            // Data coding and message class
            0b1111 if dcs & 0x04 != 0 => Self::Octets,
            _ => Self::SevenBit,
        }
    }

    /// How many octets a TP-User-Data-Length of `length` stands for (TS 23.040 §9.2.3.16).
    pub(crate) fn octets(self, length: u8) -> usize {
        match self {
            Self::SevenBit => (usize::from(length) * 7).div_ceil(8),
            Self::Octets | Self::Ucs2 => usize::from(length),
        }
    }
}

/// The code of `character`, after an escape if it is in the extension table. Nothing if the
/// default alphabet does not have it.
pub(crate) fn septets(character: char) -> Option<Vec<u8>> {
    if let Some((code, _)) = EXTENSION.iter().find(|(_, of)| *of == character) {
        return Some(vec![ESCAPE, *code]);
    }
    let code = DEFAULT.iter().position(|of| *of == character)?;
    let code = u8::try_from(code).ok()?;
    (code != ESCAPE).then(|| vec![code])
}

/// The text of `septets`. An escape before a code without an extension counts for nothing, and the
/// code stands for its character in the default alphabet.
pub(crate) fn text(septets: &[u8]) -> String {
    let mut escaped = false;
    let mut text = String::with_capacity(septets.len());
    for &code in septets {
        let extension = EXTENSION
            .iter()
            .find(|(of, _)| escaped && *of == code)
            .map(|(_, character)| *character);
        escaped = code == ESCAPE && !escaped;
        if !escaped {
            text.push(match extension {
                Some(character) => character,
                // A second escape is kept free for another table, and is shown as a space.
                None if code == ESCAPE => ' ',
                None => DEFAULT[usize::from(code & 0x7f)],
            });
        }
    }
    text
}

/// Packs `septets` into octets after `skip` bits, which are 0 (TS 23.040 §9.1.2.1).
pub(crate) fn pack(septets: &[u8], skip: usize) -> Vec<u8> {
    let mut octets = vec![0; (skip + septets.len() * 7).div_ceil(8)];
    for (n, septet) in septets.iter().enumerate() {
        let at = skip + n * 7;
        let bits = u16::from(septet & 0x7f) << (at % 8);
        let [low, high] = bits.to_le_bytes();
        octets[at / 8] |= low;
        if high != 0 {
            octets[at / 8 + 1] |= high;
        }
    }
    octets
}

/// `count` septets of `octets` after `skip` bits. What is not there is left out.
pub(crate) fn unpack(octets: &[u8], skip: usize, count: usize) -> Vec<u8> {
    (0..count)
        .map(|n| skip + n * 7)
        .take_while(|at| at + 7 <= octets.len() * 8)
        .map(|at| {
            let high = octets.get(at / 8 + 1).copied().unwrap_or(0);
            let bits = u16::from_le_bytes([octets[at / 8], high]);
            (bits >> (at % 8) & 0x7f) as u8
        })
        .collect()
}
