//! Public warning messages: SIB6, SIB7 and SIB8 (TS 38.331 §5.2.2.4.7 to
//! §5.2.2.4.9), duplicates (TS 23.041 §8.2) and the text of the CB data
//! (TS 23.041 §9.4.2.2.5, alphabets and data coding scheme of TS 23.038).

use std::collections::BTreeMap;
use std::time::Duration;

use nextgsim_rrc::procedures::warning::{EtwsPrimaryNotification, WarningSegment};
use serde::{Deserialize, Serialize};
use tokio::time::Instant;
use tracing::debug;

use super::cell_selection::Plmn;

/// A message not complete within this is given up (TS 38.331 §5.2.2.4.8,
/// §5.2.2.4.9).
const ASSEMBLY_TIME: Duration = Duration::from_secs(3 * 3600);

/// SIB8 messages assembled at the same time; the oldest makes room.
const MAX_ASSEMBLIES: usize = 16;

/// Octets of a CBS-Message-Information-Page.
const PAGE_OCTETS: usize = 82;

/// What a warning message came in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WarningKind {
    /// SIB6
    EtwsPrimary,
    /// SIB7
    EtwsSecondary,
    /// SIB8
    Cmas,
}

/// A warning message as shown to the user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct WarningMessage {
    /// What it came in
    pub kind: WarningKind,
    /// Message Identifier
    pub message_identifier: u16,
    /// Serial Number
    pub serial_number: u16,
    /// Warning Type of a primary notification
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning_type: Option<u16>,
    /// The text; absent in a primary notification and when it cannot be read
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Octets of warning area coordinates that came with it
    pub area_coordinates_octets: usize,
}

/// The segments received of one message.
#[derive(Debug)]
struct Assembly {
    message_identifier: u16,
    serial_number: u16,
    segments: BTreeMap<u8, WarningSegment>,
    since: Instant,
}

impl Assembly {
    fn new(segment: &WarningSegment, now: Instant) -> Self {
        Self {
            message_identifier: segment.message_identifier,
            serial_number: segment.serial_number,
            segments: BTreeMap::new(),
            since: now,
        }
    }

    fn is_of(&self, segment: &WarningSegment) -> bool {
        self.message_identifier == segment.message_identifier
            && self.serial_number == segment.serial_number
    }

    /// Whether every segment up to the last one is there.
    fn is_complete(&self) -> bool {
        self.segments
            .values()
            .find(|s| s.last)
            .is_some_and(|last| self.segments.range(..=last.number).count() > last.number.into())
    }

    fn into_message(self, kind: WarningKind) -> WarningMessage {
        let mut contents = Vec::new();
        let mut area_coordinates_octets = 0;
        let mut data_coding_scheme = None;
        for segment in self.segments.into_values() {
            contents.extend(segment.text);
            area_coordinates_octets += segment.area_coordinates.map_or(0, |c| c.len());
            data_coding_scheme = data_coding_scheme.or(segment.data_coding_scheme);
            if segment.last {
                break;
            }
        }
        let text = data_coding_scheme
            .ok_or("no data coding scheme")
            .and_then(|dcs| decode_cb_data(&contents, dcs))
            .inspect_err(|e| {
                debug!(
                    "The text of a warning message ({} octets, data coding scheme \
                     {data_coding_scheme:?}) cannot be read: {e}",
                    contents.len()
                );
            })
            .ok();
        WarningMessage {
            kind,
            message_identifier: self.message_identifier,
            serial_number: self.serial_number,
            warning_type: None,
            text,
            area_coordinates_octets,
        }
    }
}

/// A message that was shown, for duplication detection.
#[derive(Debug)]
struct Shown {
    plmn: Plmn,
    primary: bool,
    message_identifier: u16,
    serial_number: u16,
    at: Instant,
}

/// Receives the warning SIBs of the serving cell.
#[derive(Debug, Default)]
pub struct WarningReceiver {
    /// The cell the segments below are from: another cell may have split the
    /// same message in another way.
    cell_id: Option<i32>,
    sib7: Option<Assembly>,
    sib8: Vec<Assembly>,
    shown: Vec<Shown>,
}

impl WarningReceiver {
    /// A SIB6: the message to show, unless it is a duplicate.
    pub fn on_sib6(
        &mut self,
        plmn: Plmn,
        sib6: &EtwsPrimaryNotification,
        now: Instant,
    ) -> Option<WarningMessage> {
        let (message_identifier, serial_number) = (sib6.message_identifier, sib6.serial_number);
        if self.was_shown(plmn, true, message_identifier, serial_number, now) {
            return None;
        }
        self.remember(plmn, true, message_identifier, serial_number, now);
        Some(WarningMessage {
            kind: WarningKind::EtwsPrimary,
            message_identifier,
            serial_number,
            warning_type: Some(u16::from_be_bytes(sib6.warning_type)),
            text: None,
            area_coordinates_octets: sib6.area_coordinates.as_ref().map_or(0, Vec::len),
        })
    }

    /// A SIB7: the message to show when it is complete with this segment. Only
    /// one message is assembled at a time (TS 38.331 §5.2.2.4.8).
    pub fn on_sib7(
        &mut self,
        cell_id: i32,
        plmn: Plmn,
        segment: &WarningSegment,
        now: Instant,
    ) -> Option<WarningMessage> {
        if !self.is_wanted(cell_id, plmn, segment, now) {
            return None;
        }
        let mut assembly = self
            .sib7
            .take()
            .filter(|a| a.is_of(segment))
            .unwrap_or_else(|| Assembly::new(segment, now));
        assembly.segments.insert(segment.number, segment.clone());
        if !assembly.is_complete() {
            self.sib7 = Some(assembly);
            return None;
        }
        self.finish(plmn, assembly, WarningKind::EtwsSecondary, now)
    }

    /// A SIB8: the message to show when it is complete with this segment.
    /// Several messages are assembled side by side (TS 38.331 §5.2.2.4.9).
    pub fn on_sib8(
        &mut self,
        cell_id: i32,
        plmn: Plmn,
        segment: &WarningSegment,
        now: Instant,
    ) -> Option<WarningMessage> {
        if !self.is_wanted(cell_id, plmn, segment, now) {
            return None;
        }
        let at = match self.sib8.iter().position(|a| a.is_of(segment)) {
            Some(at) => at,
            None => {
                if self.sib8.len() == MAX_ASSEMBLIES {
                    self.sib8.remove(0);
                }
                self.sib8.push(Assembly::new(segment, now));
                self.sib8.len() - 1
            }
        };
        self.sib8[at]
            .segments
            .insert(segment.number, segment.clone());
        if !self.sib8[at].is_complete() {
            return None;
        }
        let assembly = self.sib8.remove(at);
        self.finish(plmn, assembly, WarningKind::Cmas, now)
    }

    /// Whether `segment` belongs to a message not shown yet. Drops what another
    /// cell sent and what was not completed in time.
    fn is_wanted(
        &mut self,
        cell_id: i32,
        plmn: Plmn,
        segment: &WarningSegment,
        now: Instant,
    ) -> bool {
        if self.cell_id.replace(cell_id) != Some(cell_id) {
            self.sib7 = None;
            self.sib8.clear();
        }
        let in_time = |a: &Assembly| now.duration_since(a.since) < ASSEMBLY_TIME;
        self.sib7 = self.sib7.take().filter(in_time);
        self.sib8.retain(in_time);
        !self.was_shown(
            plmn,
            false,
            segment.message_identifier,
            segment.serial_number,
            now,
        )
    }

    fn finish(
        &mut self,
        plmn: Plmn,
        assembly: Assembly,
        kind: WarningKind,
        now: Instant,
    ) -> Option<WarningMessage> {
        self.remember(
            plmn,
            false,
            assembly.message_identifier,
            assembly.serial_number,
            now,
        );
        Some(assembly.into_message(kind))
    }

    /// TS 23.041 §8.2: the same Message Identifier and Serial Number from the
    /// same PLMN within the duplication detection time. Primary notifications
    /// are looked at on their own.
    fn was_shown(
        &mut self,
        plmn: Plmn,
        primary: bool,
        message_identifier: u16,
        serial_number: u16,
        now: Instant,
    ) -> bool {
        self.shown
            .retain(|s| now.duration_since(s.at) < duplication_detection_time(s.plmn));
        self.shown.iter().any(|s| {
            s.plmn == plmn
                && s.primary == primary
                && s.message_identifier == message_identifier
                && s.serial_number == serial_number
        })
    }

    fn remember(
        &mut self,
        plmn: Plmn,
        primary: bool,
        message_identifier: u16,
        serial_number: u16,
        at: Instant,
    ) {
        self.shown.push(Shown {
            plmn,
            primary,
            message_identifier,
            serial_number,
            at,
        });
    }
}

/// One hour in Japan, 24 hours elsewhere (TS 23.041 §8.2).
fn duplication_detection_time(plmn: Plmn) -> Duration {
    Duration::from_secs(if matches!(plmn.mcc, 440 | 441) {
        3600
    } else {
        24 * 3600
    })
}

/// The alphabet of a CBS data coding scheme (TS 23.038 §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Alphabet {
    Gsm7,
    /// After three characters that name the language
    Gsm7AfterLanguage,
    Ucs2,
    /// After two octets that name the language
    Ucs2AfterLanguage,
}

fn alphabet(data_coding_scheme: u8) -> Result<Alphabet, &'static str> {
    let general = |bits| match bits {
        0b01 => Err("8-bit data"),
        0b10 => Ok(Alphabet::Ucs2),
        _ => Ok(Alphabet::Gsm7),
    };
    match data_coding_scheme {
        0x10 => Ok(Alphabet::Gsm7AfterLanguage),
        0x11 => Ok(Alphabet::Ucs2AfterLanguage),
        0x60..=0x7F => Err("compressed text"),
        0x40..=0x5F => general(data_coding_scheme >> 2 & 0b11),
        0x90..=0x9F => Err("a user data header"),
        0xF0..=0xFF if data_coding_scheme & 0b100 != 0 => Err("8-bit data"),
        // The language groups; reserved values are read as the default alphabet
        _ => Ok(Alphabet::Gsm7),
    }
}

/// The text of the Warning Message Contents: the number of pages, then each
/// page of 82 octets with the number of octets used in it.
fn decode_cb_data(contents: &[u8], data_coding_scheme: u8) -> Result<String, &'static str> {
    let alphabet = alphabet(data_coding_scheme)?;
    let (&count, pages) = contents.split_first().ok_or("no contents")?;
    if !(1..=15).contains(&count) || pages.len() != usize::from(count) * (PAGE_OCTETS + 1) {
        return Err("not in the CB data format");
    }
    let mut used = Vec::new();
    for page in pages.chunks_exact(PAGE_OCTETS + 1) {
        let octets = page
            .get(..usize::from(page[PAGE_OCTETS]))
            .filter(|octets| octets.len() <= PAGE_OCTETS)
            .ok_or("a page is longer than 82 octets")?;
        used.push(octets);
    }
    Ok(match alphabet {
        Alphabet::Gsm7 => used.iter().map(|page| decode_gsm7(page)).collect(),
        Alphabet::Gsm7AfterLanguage => {
            let text: String = used.iter().map(|page| decode_gsm7(page)).collect();
            text.chars().skip(3).collect()
        }
        Alphabet::Ucs2 => decode_ucs2(&used.concat()),
        Alphabet::Ucs2AfterLanguage => decode_ucs2(used.concat().get(2..).unwrap_or_default()),
    })
}

fn decode_ucs2(octets: &[u8]) -> String {
    let units = octets
        .chunks_exact(2)
        .map(|pair| u16::from_be_bytes([pair[0], pair[1]]));
    char::decode_utf16(units)
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect::<String>()
        .trim_end_matches('\r')
        .to_string()
}

/// The GSM 7-bit default alphabet (TS 23.038 §6.2.1), 0x00 to 0x7F.
const GSM7: &str = "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞ\u{1b}ÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?\
                    ¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà";

/// The code that announces a character of the extension table.
const GSM7_ESCAPE: u8 = 0x1B;

/// The extension table (TS 23.038 §6.2.1.1).
fn gsm7_extension(code: u8) -> Option<char> {
    Some(match code {
        0x0A => '\u{c}',
        0x14 => '^',
        0x28 => '{',
        0x29 => '}',
        0x2F => '\\',
        0x3C => '[',
        0x3D => '~',
        0x3E => ']',
        0x40 => '|',
        0x65 => '€',
        _ => return None,
    })
}

/// Unpacks 7-bit characters (TS 23.038 §6.1.2.2). The page is filled up with
/// carriage returns, which are not part of the text.
fn decode_gsm7(octets: &[u8]) -> String {
    let code = |n: usize| {
        let (octet, shift) = (n * 7 / 8, n * 7 % 8);
        let next = octets.get(octet + 1).copied().unwrap_or(0);
        (u16::from_le_bytes([octets[octet], next]) >> shift & 0x7F) as u8
    };
    let default = |code: u8| GSM7.chars().nth(code.into()).unwrap_or(' ');
    let mut text = String::new();
    let mut codes = (0..octets.len() * 8 / 7).map(code);
    while let Some(c) = codes.next() {
        if c == GSM7_ESCAPE {
            // A code the extension table does not have is shown as in the
            // default table (§6.2.1.1, note).
            if let Some(c) = codes.next() {
                text.push(gsm7_extension(c).unwrap_or_else(|| default(c)));
            }
        } else {
            text.push(default(c));
        }
    }
    text.trim_end_matches('\r').to_string()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use nextgsim_rrc::procedures::warning::segment_warning;

    const HERE: Plmn = Plmn {
        mcc: 999,
        mnc: 70,
        long_mnc: false,
    };
    const JAPAN: Plmn = Plmn {
        mcc: 440,
        mnc: 10,
        long_mnc: false,
    };

    /// CB data with one page per item of `pages`.
    pub(crate) fn cb_data(pages: &[&[u8]]) -> Vec<u8> {
        let mut contents = vec![pages.len() as u8];
        for page in pages {
            let mut octets = page.to_vec();
            octets.resize(PAGE_OCTETS, 0);
            contents.extend(octets);
            contents.push(page.len() as u8);
        }
        contents
    }

    /// `text` in UCS-2, 40 characters per page.
    fn ucs2(text: &str) -> Vec<u8> {
        let octets: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        cb_data(&octets.chunks(80).collect::<Vec<_>>())
    }

    fn segments(message_identifier: u16, serial_number: u16, text: &str) -> Vec<WarningSegment> {
        segment_warning(message_identifier, serial_number, &ucs2(text), 0x48, None)
            .expect("segments")
    }

    /// "hellohello" is the well-known packing example.
    #[test]
    fn the_7_bit_alphabet_is_unpacked_900() {
        let packed = [0xE8, 0x32, 0x9B, 0xFD, 0x46, 0x97, 0xD9, 0xEC, 0x37];
        assert_eq!(decode_gsm7(&packed), "hellohello");
        assert_eq!(GSM7.chars().count(), 128);
        // Each code by itself, in the first septet; the second one is a CR.
        let one = |code: u8| {
            let two = u16::from(code) | 0x0D << 7;
            decode_gsm7(&two.to_le_bytes())
        };
        for (code, c) in [
            (0x00, "@"),
            (0x20, " "),
            (0x41, "A"),
            (0x7F, "à"),
            (0x5B, "Ä"),
        ] {
            assert_eq!(one(code), c);
        }
        // ESC, then e: the euro sign; ESC, then A: not in the extension table
        let escaped = |code: u16| decode_gsm7(&(0x1B | code << 7).to_le_bytes());
        assert_eq!(escaped(0x65), "€");
        assert_eq!(escaped(0x41), "A");
        assert_eq!(decode_gsm7(&[]), "");
    }

    #[test]
    fn cb_data_is_read_by_its_coding_scheme_900() {
        let hello = [0xE8, 0x32, 0x9B, 0xFD, 0x46, 0x97, 0xD9, 0xEC, 0x37];
        for dcs in [0x00, 0x0F, 0x01, 0x40, 0xF0] {
            assert_eq!(
                decode_cb_data(&cb_data(&[&hello, &hello]), dcs).as_deref(),
                Ok("hellohellohellohello"),
                "{dcs:#x}"
            );
        }
        assert_eq!(
            decode_cb_data(&cb_data(&[&hello]), 0x10).as_deref(),
            Ok("lohello"),
            "the language is not part of the text"
        );
        assert_eq!(
            decode_cb_data(&ucs2("津波 🌊"), 0x48).as_deref(),
            Ok("津波 🌊")
        );
        // A character in two halves, one on each page
        let wave: Vec<u8> = "🌊".encode_utf16().flat_map(u16::to_be_bytes).collect();
        assert_eq!(
            decode_cb_data(&cb_data(&[&wave[..2], &wave[2..]]), 0x48).as_deref(),
            Ok("🌊")
        );
        assert_eq!(
            decode_cb_data(&cb_data(&[&[0x65, 0x37, 0x6D, 0x25]]), 0x11).as_deref(),
            Ok("津")
        );
        for dcs in [0x44, 0x68, 0x90, 0xF4] {
            assert!(
                decode_cb_data(&cb_data(&[&hello]), dcs).is_err(),
                "{dcs:#x}"
            );
        }
    }

    #[test]
    fn malformed_cb_data_has_no_text_900() {
        let good = cb_data(&[b"ab"]);
        assert!(decode_cb_data(&good, 0x0F).is_ok());
        let mut long_page = good.clone();
        long_page[83] = 83;
        for bad in [
            &[][..],
            b"TSUNAMI",
            &[0],
            &good[..83],
            &[&good[..], &[0]].concat(),
            &long_page,
            &cb_data(&[&[][..]; 16]),
        ] {
            assert!(decode_cb_data(bad, 0x0F).is_err(), "{} octets", bad.len());
        }
        assert!(decode_cb_data(&cb_data(&[&[][..]; 15]), 0x0F).is_ok());
    }

    /// Segments of two messages arrive mixed and out of order in SIB8; in SIB7
    /// a second message ends the first one.
    #[test]
    fn segments_make_a_message_in_any_order_900() {
        let now = Instant::now();
        let long = "x".repeat(300);
        let (a, b) = (segments(0x1112, 1, &long), segments(0x1112, 2, &long));
        assert_eq!(a.len(), 3);
        let mut rx = WarningReceiver::default();
        let mut shown = Vec::new();
        for segment in [&a[2], &b[0], &a[0], &b[1], &a[0], &a[1], &b[2]] {
            shown.extend(rx.on_sib8(1, HERE, segment, now));
        }
        let serials: Vec<u16> = shown.iter().map(|m| m.serial_number).collect();
        assert_eq!(serials, [1, 2]);
        assert_eq!(shown[0].text.as_deref(), Some(long.as_str()));
        assert_eq!(shown[0].kind, WarningKind::Cmas);

        let mut rx = WarningReceiver::default();
        for segment in [&a[2], &a[0], &b[0], &a[1], &b[1]] {
            assert_eq!(rx.on_sib7(1, HERE, segment, now), None);
        }
        assert_eq!(rx.on_sib7(1, HERE, &b[0], now), None);
        let done = rx.on_sib7(1, HERE, &b[2], now).expect("complete");
        assert_eq!(
            (done.serial_number, done.kind),
            (2, WarningKind::EtwsSecondary)
        );
    }

    /// Segments of another cell and segments older than three hours do not
    /// complete a message.
    #[test]
    fn old_and_foreign_segments_are_dropped_900() {
        let now = Instant::now();
        let parts = segments(0x1112, 1, &"x".repeat(300));
        for (cell, wait, complete) in [
            (1, ASSEMBLY_TIME - Duration::from_secs(1), true),
            (1, ASSEMBLY_TIME, false),
            (2, Duration::ZERO, false),
        ] {
            let mut rx = WarningReceiver::default();
            let mut etws = WarningReceiver::default();
            for part in &parts[..2] {
                assert_eq!(rx.on_sib8(1, HERE, part, now), None);
                assert_eq!(etws.on_sib7(1, HERE, part, now), None);
            }
            let later = now + wait;
            let done = rx.on_sib8(cell, HERE, &parts[2], later);
            assert_eq!(done.is_some(), complete, "{cell} {wait:?}");
            let done = etws.on_sib7(cell, HERE, &parts[2], later);
            assert_eq!(done.is_some(), complete, "{cell} {wait:?}");
        }
    }

    #[test]
    fn the_number_of_messages_in_assembly_is_limited_900() {
        let now = Instant::now();
        let mut rx = WarningReceiver::default();
        let long = "x".repeat(300);
        for serial_number in 0..=MAX_ASSEMBLIES as u16 {
            let first = &segments(0x1112, serial_number, &long)[0];
            assert_eq!(rx.on_sib8(1, HERE, first, now), None);
        }
        assert_eq!(rx.sib8.len(), MAX_ASSEMBLIES);
        assert_eq!(rx.sib8[0].serial_number, 1, "the oldest made room");
    }

    /// TS 23.041 §8.2.
    #[test]
    fn a_repeated_message_is_shown_once_900() {
        let start = Instant::now();
        let hour = Duration::from_secs(3600);
        for (plmn, time) in [(HERE, 24 * hour), (JAPAN, hour)] {
            let message = &segments(0x1112, 1, "hi")[0];
            let primary = EtwsPrimaryNotification {
                message_identifier: 0x1112,
                serial_number: 1,
                warning_type: [0x05, 0x80],
                area_coordinates: None,
            };
            let mut rx = WarningReceiver::default();
            for (at, shown) in [
                (Duration::ZERO, true),
                (Duration::from_secs(1), false),
                (time - Duration::from_secs(1), false),
                (time, true),
            ] {
                let now = start + at;
                assert_eq!(rx.on_sib8(1, plmn, message, now).is_some(), shown, "{at:?}");
                // Primary and secondary do not hide each other.
                assert_eq!(rx.on_sib6(plmn, &primary, now).is_some(), shown, "{at:?}");
            }
            // Another serial number, identifier or PLMN is another message.
            let now = start + time;
            for other in [&segments(0x1112, 2, "hi")[0], &segments(0x1113, 1, "hi")[0]] {
                assert!(rx.on_sib8(1, plmn, other, now).is_some());
            }
            let other_plmn = Plmn { mnc: 1, ..plmn };
            assert!(rx.on_sib8(1, other_plmn, message, now).is_some());
        }
    }
}
