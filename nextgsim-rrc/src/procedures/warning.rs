//! Public warning system information: SIB6, SIB7 and SIB8 (TS 38.331 §6.3.1).
//!
//! SIB6 carries an ETWS primary notification, SIB7 a segment of an ETWS
//! secondary notification and SIB8 a segment of a CMAS notification (any other
//! warning message). [`segment_warning`] splits a message into the segments a
//! cell broadcasts one after the other.

use crate::codec::generated::*;
use bitvec::prelude::*;

use super::system_information::SystemInformationError;

/// Warning Message Contents octets per segment. With the coordinates and the
/// other fields a `SystemInformation` stays below its limit of 2976 bits
/// (TS 38.331 §5.2.1).
const TEXT_OCTETS_PER_SEGMENT: usize = 240;

/// Warning Area Coordinates octets per segment.
const COORDINATE_OCTETS_PER_SEGMENT: usize = 100;

/// Highest number of segments: warningMessageSegmentNumber is 0..63.
pub const MAX_WARNING_SEGMENTS: usize = 64;

/// SIB6: an ETWS primary notification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EtwsPrimaryNotification {
    /// messageIdentifier
    pub message_identifier: u16,
    /// serialNumber
    pub serial_number: u16,
    /// warningType
    pub warning_type: [u8; 2],
    /// warningAreaCoordinates-r19
    pub area_coordinates: Option<Vec<u8>>,
}

/// SIB7 or SIB8: one segment of a warning message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarningSegment {
    /// messageIdentifier
    pub message_identifier: u16,
    /// serialNumber
    pub serial_number: u16,
    /// warningMessageSegmentNumber, 0..63
    pub number: u8,
    /// Whether warningMessageSegmentType is lastSegment
    pub last: bool,
    /// warningMessageSegment
    pub text: Vec<u8>,
    /// dataCodingScheme, only in segment 0
    pub data_coding_scheme: Option<u8>,
    /// warningAreaCoordinatesSegment
    pub area_coordinates: Option<Vec<u8>>,
}

/// Splits a warning message into its segments, in order.
///
/// `None` when it cannot be sent: there is no content, or it needs more than
/// [`MAX_WARNING_SEGMENTS`]. Coordinates that need more segments than the
/// message has octets are left out, a segment having at least one octet of the
/// message.
pub fn segment_warning(
    message_identifier: u16,
    serial_number: u16,
    contents: &[u8],
    data_coding_scheme: u8,
    area_coordinates: Option<&[u8]>,
) -> Option<Vec<WarningSegment>> {
    let coordinates = area_coordinates
        .filter(|c| c.len().div_ceil(COORDINATE_OCTETS_PER_SEGMENT) <= contents.len())
        .unwrap_or_default();
    let count = contents
        .len()
        .div_ceil(TEXT_OCTETS_PER_SEGMENT)
        .max(coordinates.len().div_ceil(COORDINATE_OCTETS_PER_SEGMENT));
    if contents.is_empty() || count > MAX_WARNING_SEGMENTS {
        return None;
    }
    let part = |octets: &[u8], n: usize| {
        octets[n * octets.len() / count..(n + 1) * octets.len() / count].to_vec()
    };
    Some(
        (0..count)
            .map(|n| WarningSegment {
                message_identifier,
                serial_number,
                number: n as u8,
                last: n + 1 == count,
                text: part(contents, n),
                data_coding_scheme: (n == 0).then_some(data_coding_scheme),
                area_coordinates: Some(part(coordinates, n)).filter(|c| !c.is_empty()),
            })
            .collect(),
    )
}

fn bits16(value: u16) -> BitVec<u8, Msb0> {
    BitVec::from_slice(&value.to_be_bytes())
}

fn value_of(bits: &BitVec<u8, Msb0>) -> u16 {
    bits.iter()
        .fold(0, |value, bit| value << 1 | u16::from(*bit))
}

pub(super) fn build_sib6(p: &EtwsPrimaryNotification) -> SIB6 {
    SIB6 {
        message_identifier: SIB6MessageIdentifier(bits16(p.message_identifier)),
        serial_number: SIB6SerialNumber(bits16(p.serial_number)),
        warning_type: SIB6WarningType(p.warning_type.to_vec()),
        late_non_critical_extension: None,
        extensions: SIB6_ExtAdditions {
            warning_area_coordinates_r19: p
                .area_coordinates
                .clone()
                .map(SIB6WarningAreaCoordinates_r19),
        },
    }
}

pub(super) fn parse_sib6(sib: &SIB6) -> Result<EtwsPrimaryNotification, SystemInformationError> {
    Ok(EtwsPrimaryNotification {
        message_identifier: value_of(&sib.message_identifier.0),
        serial_number: value_of(&sib.serial_number.0),
        warning_type: sib.warning_type.0.as_slice().try_into().map_err(|_| {
            SystemInformationError::InvalidFieldValue("warningType is not 2 octets".to_string())
        })?,
        area_coordinates: sib
            .extensions
            .warning_area_coordinates_r19
            .as_ref()
            .map(|c| c.0.clone()),
    })
}

pub(super) fn build_sib7(p: &WarningSegment) -> SIB7 {
    SIB7 {
        message_identifier: SIB7MessageIdentifier(bits16(p.message_identifier)),
        serial_number: SIB7SerialNumber(bits16(p.serial_number)),
        warning_message_segment_type: SIB7WarningMessageSegmentType(if p.last {
            SIB7WarningMessageSegmentType::LAST_SEGMENT
        } else {
            SIB7WarningMessageSegmentType::NOT_LAST_SEGMENT
        }),
        warning_message_segment_number: SIB7WarningMessageSegmentNumber(p.number),
        warning_message_segment: SIB7WarningMessageSegment(p.text.clone()),
        data_coding_scheme: p
            .data_coding_scheme
            .map(|dcs| SIB7DataCodingScheme(vec![dcs])),
        late_non_critical_extension: None,
        extensions: SIB7_ExtAdditions {
            warning_area_coordinates_segment_r19: p
                .area_coordinates
                .clone()
                .map(SIB7WarningAreaCoordinatesSegment_r19),
        },
    }
}

pub(super) fn parse_sib7(sib: &SIB7) -> WarningSegment {
    WarningSegment {
        message_identifier: value_of(&sib.message_identifier.0),
        serial_number: value_of(&sib.serial_number.0),
        number: sib.warning_message_segment_number.0,
        last: sib.warning_message_segment_type.0 == SIB7WarningMessageSegmentType::LAST_SEGMENT,
        text: sib.warning_message_segment.0.clone(),
        data_coding_scheme: sib
            .data_coding_scheme
            .as_ref()
            .and_then(|dcs| dcs.0.first().copied()),
        area_coordinates: sib
            .extensions
            .warning_area_coordinates_segment_r19
            .as_ref()
            .map(|c| c.0.clone()),
    }
}

pub(super) fn build_sib8(p: &WarningSegment) -> SIB8 {
    SIB8 {
        message_identifier: SIB8MessageIdentifier(bits16(p.message_identifier)),
        serial_number: SIB8SerialNumber(bits16(p.serial_number)),
        warning_message_segment_type: SIB8WarningMessageSegmentType(if p.last {
            SIB8WarningMessageSegmentType::LAST_SEGMENT
        } else {
            SIB8WarningMessageSegmentType::NOT_LAST_SEGMENT
        }),
        warning_message_segment_number: SIB8WarningMessageSegmentNumber(p.number),
        warning_message_segment: SIB8WarningMessageSegment(p.text.clone()),
        data_coding_scheme: p
            .data_coding_scheme
            .map(|dcs| SIB8DataCodingScheme(vec![dcs])),
        warning_area_coordinates_segment: p
            .area_coordinates
            .clone()
            .map(SIB8WarningAreaCoordinatesSegment),
        late_non_critical_extension: None,
    }
}

pub(super) fn parse_sib8(sib: &SIB8) -> WarningSegment {
    WarningSegment {
        message_identifier: value_of(&sib.message_identifier.0),
        serial_number: value_of(&sib.serial_number.0),
        number: sib.warning_message_segment_number.0,
        last: sib.warning_message_segment_type.0 == SIB8WarningMessageSegmentType::LAST_SEGMENT,
        text: sib.warning_message_segment.0.clone(),
        data_coding_scheme: sib
            .data_coding_scheme
            .as_ref()
            .and_then(|dcs| dcs.0.first().copied()),
        area_coordinates: sib
            .warning_area_coordinates_segment
            .as_ref()
            .map(|c| c.0.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedures::system_information::{
        decode_system_information, encode_system_information, SystemInformationParams,
    };

    fn joined(segments: &[WarningSegment]) -> (Vec<u8>, Vec<u8>) {
        let text = segments.iter().flat_map(|s| s.text.clone()).collect();
        let coordinates = segments
            .iter()
            .flat_map(|s| s.area_coordinates.clone().unwrap_or_default())
            .collect();
        (text, coordinates)
    }

    #[test]
    fn a_short_message_is_one_segment_900() {
        let segments = segment_warning(0x1112, 7, b"TSUNAMI", 0x0F, None).expect("segments");
        assert_eq!(
            segments,
            [WarningSegment {
                message_identifier: 0x1112,
                serial_number: 7,
                number: 0,
                last: true,
                text: b"TSUNAMI".to_vec(),
                data_coding_scheme: Some(0x0F),
                area_coordinates: None,
            }]
        );
    }

    /// The largest message and coordinates of TS 38.413 (9600 and 1024 octets),
    /// and the smallest and boundary sizes: nothing is lost, the number and the
    /// "last" mark are right, and every segment fits a SystemInformation.
    #[test]
    fn every_size_is_split_without_loss_and_fits_900() {
        for (text, coordinates) in [
            (1, 0),
            (1, 100),
            (3, 201),
            (240, 100),
            (241, 0),
            (100, 1024),
            (9600, 1024),
        ] {
            let contents: Vec<u8> = (0..text).map(|i| (i % 251) as u8).collect();
            let area: Vec<u8> = (0..coordinates).map(|i| (i % 241) as u8).collect();
            let segments =
                segment_warning(0x1112, 1, &contents, 0x48, Some(&area)).expect("segments");
            assert_eq!(joined(&segments), (contents, area), "{text}+{coordinates}");
            for (n, segment) in segments.iter().enumerate() {
                assert_eq!(usize::from(segment.number), n);
                assert_eq!(segment.last, n + 1 == segments.len());
                assert_eq!(segment.data_coding_scheme.is_some(), n == 0);
                assert!(!segment.text.is_empty());
                for params in [
                    SystemInformationParams {
                        sib7: Some(segment.clone()),
                        ..Default::default()
                    },
                    SystemInformationParams {
                        sib8: Some(segment.clone()),
                        ..Default::default()
                    },
                ] {
                    let octets = encode_system_information(&params).expect("encode");
                    assert!(octets.len() <= 2976 / 8, "{} octets", octets.len());
                }
            }
        }
    }

    #[test]
    fn what_cannot_be_sent_is_refused_900() {
        assert_eq!(segment_warning(1, 1, &[], 0, None), None);
        let most = MAX_WARNING_SEGMENTS * TEXT_OCTETS_PER_SEGMENT;
        assert_eq!(
            segment_warning(1, 1, &vec![0; most], 0, None).map(|s| s.len()),
            Some(MAX_WARNING_SEGMENTS)
        );
        assert_eq!(segment_warning(1, 1, &vec![0; most + 1], 0, None), None);
        // Three segments of coordinates do not fit a message of one octet: the
        // message goes out without them.
        let segments = segment_warning(1, 1, &[1], 0, Some(&[2; 201])).expect("segments");
        assert_eq!(joined(&segments), (vec![1], vec![]));
    }

    #[test]
    fn the_three_warning_sibs_round_trip_900() {
        for coordinates in [None, Some(vec![9; 40])] {
            let segment = WarningSegment {
                message_identifier: 0x1112,
                serial_number: 0xC001,
                number: 63,
                last: false,
                text: b"part".to_vec(),
                data_coding_scheme: None,
                area_coordinates: coordinates.clone(),
            };
            let params = SystemInformationParams {
                sib6: Some(EtwsPrimaryNotification {
                    message_identifier: 0x1100,
                    serial_number: 0x8001,
                    warning_type: [0x05, 0x80],
                    area_coordinates: coordinates,
                }),
                sib7: Some(segment.clone()),
                sib8: Some(WarningSegment {
                    last: true,
                    number: 0,
                    data_coding_scheme: Some(0x48),
                    ..segment
                }),
                ..Default::default()
            };
            let octets = encode_system_information(&params).expect("encode");
            let data = decode_system_information(&octets).expect("decode");
            assert!(!data.is_empty());
            assert_eq!(data.sib6, params.sib6);
            assert_eq!(data.sib7, params.sib7);
            assert_eq!(data.sib8, params.sib8);
        }
    }

    /// A SIB6 in UPER, worked out by hand.
    ///
    /// BCCH-DL-SCH c1 `0`, systemInformation `0`; criticalExtensions `0`;
    /// SystemInformation-IEs with no optional field `00`; one entry, count-1 in
    /// 5 bits `00000`; the CHOICE is extensible `0`, sib6 is alternative 4 of 8
    /// `100`; SIB6 has no extension `0` and no late extension `0`; then
    /// 0x1100, 0x8001 and 0x0580.
    #[test]
    fn a_sib6_is_the_worked_octets_900() {
        let octets = encode_system_information(&SystemInformationParams {
            sib6: Some(EtwsPrimaryNotification {
                message_identifier: 0x1100,
                serial_number: 0x8001,
                warning_type: [0x05, 0x80],
                area_coordinates: None,
            }),
            ..Default::default()
        })
        .expect("encode");
        // 00000000 00010000 | 0001000100000000 1000000000000001 0000010110000000
        assert_eq!(octets, [0x00, 0x10, 0x11, 0x00, 0x80, 0x01, 0x05, 0x80]);
    }
}
