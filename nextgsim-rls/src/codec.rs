//! RLS message encoding/decoding
//!
//! This module provides functions to encode and decode RLS messages
//! for transmission over UDP.

use bytes::{Buf, BufMut, Bytes, BytesMut};
use thiserror::Error;

/// Tag of the optional C-RNTI trailer of a PDU transmission (#355 review).
const C_RNTI_TRAILER_TAG: u8 = 0x01;

/// Tag of the optional trailer with the sequence of a DCCH message (#925).
const SRB_TRAILER_TAG: u8 = 0x02;

use crate::protocol::{
    version, MessageType, Motion, PduType, RlsHeartbeat, RlsHeartbeatAck, RlsMessage,
    RlsPduTransmission, RlsPduTransmissionAck, SimCoord, MAX_OFFSET_MM,
};
use crate::srb_link::SrbSequence;

/// Maximum PDU length allowed (16KB)
const MAX_PDU_LENGTH: usize = 16384;

/// RLS compatibility marker (for old RLS compatibility)
const RLS_COMPAT_MARKER: u8 = 0x03;

/// Errors that can occur during RLS message encoding/decoding
#[derive(Debug, Error)]
pub enum RlsCodecError {
    /// Invalid compatibility marker
    #[error("invalid RLS compatibility marker: expected 0x03, got 0x{0:02X}")]
    InvalidCompatMarker(u8),

    /// Version mismatch
    #[error("RLS version mismatch: expected {}.{}.{}, got {}.{}.{}", 
            version::MAJOR, version::MINOR, version::PATCH, .0, .1, .2)]
    VersionMismatch(u8, u8, u8),

    /// Unknown message type
    #[error("unknown RLS message type: {0}")]
    UnknownMessageType(u8),

    /// Unknown PDU type
    #[error("unknown PDU type: {0}")]
    UnknownPduType(u8),

    /// PDU too large
    #[error("PDU length {0} exceeds maximum allowed {}", MAX_PDU_LENGTH)]
    PduTooLarge(usize),

    /// Buffer too short
    #[error("buffer too short: need {needed} bytes, have {available}")]
    BufferTooShort {
        /// Number of bytes needed
        needed: usize,
        /// Number of bytes available
        available: usize,
    },

    /// A heartbeat's position offset is more than half a metre
    #[error("heartbeat position offset {0} mm is outside ±{MAX_OFFSET_MM} mm")]
    PositionOffset(i16),

    /// Deprecated message type
    #[error("deprecated message type: {0}")]
    DeprecatedMessageType(u8),
}

/// Result type for RLS codec operations
pub type Result<T> = std::result::Result<T, RlsCodecError>;

/// Encodes an RLS message into a byte buffer
pub fn encode(msg: &RlsMessage) -> Bytes {
    let mut buf = BytesMut::with_capacity(256);
    encode_into(msg, &mut buf);
    buf.freeze()
}

/// Encodes an RLS message into an existing buffer
pub fn encode_into(msg: &RlsMessage, buf: &mut BytesMut) {
    // Compatibility marker
    buf.put_u8(RLS_COMPAT_MARKER);

    // Version
    buf.put_u8(version::MAJOR);
    buf.put_u8(version::MINOR);
    buf.put_u8(version::PATCH);

    // Message type
    buf.put_u8(msg.message_type() as u8);

    // STI
    buf.put_u64(msg.sti());

    // Message-specific encoding
    match msg {
        RlsMessage::Heartbeat(m) => {
            buf.put_i32(m.sim_pos.x);
            buf.put_i32(m.sim_pos.y);
            buf.put_i32(m.sim_pos.z);
            // The motion and the place follow the offset, so with one of them the
            // offset is always there.
            if m.offset_mm != [0; 3] || m.motion.is_some() || m.globe_m.is_some() {
                for mm in m.offset_mm {
                    buf.put_i16(mm);
                }
            }
            if let Some(motion) = m.motion {
                for v in motion.velocity_mmps {
                    buf.put_i32(v);
                }
                buf.put_u8(u8::from(motion.update));
            }
            for metres in m.globe_m.into_iter().flatten() {
                buf.put_i32(metres);
            }
        }
        RlsMessage::HeartbeatAck(m) => {
            buf.put_i32(m.dbm);
            if let Some(incarnation) = m.incarnation {
                buf.put_u64(incarnation);
            }
        }
        RlsMessage::PduTransmission(m) => {
            buf.put_u8(m.pdu_type as u8);
            buf.put_u32(m.pdu_id);
            buf.put_u32(m.payload);
            buf.put_u32(m.pdu.len() as u32);
            buf.extend_from_slice(&m.pdu);
            // Optional trailer (#355 review): tag 0x01, then the C-RNTI. A
            // decoder that predates it reads the PDU by its length and stops.
            if let Some(c_rnti) = m.c_rnti {
                buf.put_u8(C_RNTI_TRAILER_TAG);
                buf.put_u16(c_rnti);
            }
            // Optional trailer: tag 0x02, then epoch, number and base (#925)
            if let Some(srb) = m.srb {
                buf.put_u8(SRB_TRAILER_TAG);
                buf.put_u32(srb.epoch);
                buf.put_u32(srb.sn);
                buf.put_u32(srb.base);
            }
        }
        RlsMessage::PduTransmissionAck(m) => {
            buf.put_u32(m.pdu_ids.len() as u32);
            for pdu_id in &m.pdu_ids {
                buf.put_u32(*pdu_id);
            }
        }
    }
}

/// Decodes an RLS message from a byte buffer
pub fn decode(data: &[u8]) -> Result<RlsMessage> {
    let mut buf = data;

    // Check minimum length (marker + version + type + sti = 1 + 3 + 1 + 8 = 13)
    if buf.len() < 13 {
        return Err(RlsCodecError::BufferTooShort {
            needed: 13,
            available: buf.len(),
        });
    }

    // Compatibility marker
    let marker = buf.get_u8();
    if marker != RLS_COMPAT_MARKER {
        return Err(RlsCodecError::InvalidCompatMarker(marker));
    }

    // Version check
    let major = buf.get_u8();
    let minor = buf.get_u8();
    let patch = buf.get_u8();
    if major != version::MAJOR || minor != version::MINOR || patch != version::PATCH {
        return Err(RlsCodecError::VersionMismatch(major, minor, patch));
    }

    // Message type
    let msg_type_byte = buf.get_u8();
    let msg_type = MessageType::from_u8(msg_type_byte)
        .ok_or(RlsCodecError::UnknownMessageType(msg_type_byte))?;

    // STI
    if buf.len() < 8 {
        return Err(RlsCodecError::BufferTooShort {
            needed: 8,
            available: buf.len(),
        });
    }
    let sti = buf.get_u64();

    // Decode based on message type
    match msg_type {
        MessageType::Reserved => Err(RlsCodecError::UnknownMessageType(0)),
        MessageType::Deprecated1 | MessageType::Deprecated2 | MessageType::Deprecated3 => {
            Err(RlsCodecError::DeprecatedMessageType(msg_type_byte))
        }
        MessageType::Heartbeat => decode_heartbeat(sti, buf),
        MessageType::HeartbeatAck => decode_heartbeat_ack(sti, buf),
        MessageType::PduTransmission => decode_pdu_transmission(sti, buf),
        MessageType::PduTransmissionAck => decode_pdu_transmission_ack(sti, buf),
    }
}

fn decode_heartbeat(sti: u64, mut buf: &[u8]) -> Result<RlsMessage> {
    if buf.len() < 12 {
        return Err(RlsCodecError::BufferTooShort {
            needed: 12,
            available: buf.len(),
        });
    }

    let x = buf.get_i32();
    let y = buf.get_i32();
    let z = buf.get_i32();
    let mut heartbeat = RlsHeartbeat::with_position(sti, SimCoord::new(x, y, z));
    // Three trailing optional i16s: an older UE, or one on whole metres, sends
    // none.
    if buf.len() >= 6 {
        let mm = [buf.get_i16(), buf.get_i16(), buf.get_i16()];
        if let Some(bad) = mm
            .into_iter()
            .find(|v| !(-MAX_OFFSET_MM..=MAX_OFFSET_MM).contains(v))
        {
            return Err(RlsCodecError::PositionOffset(bad));
        }
        heartbeat.offset_mm = mm;
    }
    // Then, optionally, the velocity and whether this is a motion update.
    if buf.len() >= 13 {
        heartbeat.motion = Some(Motion {
            velocity_mmps: [buf.get_i32(), buf.get_i32(), buf.get_i32()],
            update: buf.get_u8() != 0,
        });
    }
    // Then, optionally, where the UE is on the globe: 12 octets, which is one less
    // than a motion, so that a heartbeat without a motion can have it.
    if buf.len() >= 12 {
        heartbeat.globe_m = Some([buf.get_i32(), buf.get_i32(), buf.get_i32()]);
    }

    Ok(RlsMessage::Heartbeat(heartbeat))
}

fn decode_heartbeat_ack(sti: u64, mut buf: &[u8]) -> Result<RlsMessage> {
    if buf.len() < 4 {
        return Err(RlsCodecError::BufferTooShort {
            needed: 4,
            available: buf.len(),
        });
    }

    let dbm = buf.get_i32();
    let ack = RlsHeartbeatAck::with_dbm(sti, dbm);
    // The incarnation (#337) is a trailing optional u64: an older gNB sends none.
    let ack = if buf.len() >= 8 {
        ack.with_incarnation(buf.get_u64())
    } else {
        ack
    };

    Ok(RlsMessage::HeartbeatAck(ack))
}

fn decode_pdu_transmission(sti: u64, mut buf: &[u8]) -> Result<RlsMessage> {
    // Need at least: pdu_type(1) + pdu_id(4) + payload(4) + pdu_length(4) = 13
    if buf.len() < 13 {
        return Err(RlsCodecError::BufferTooShort {
            needed: 13,
            available: buf.len(),
        });
    }

    let pdu_type_byte = buf.get_u8();
    let pdu_type =
        PduType::from_u8(pdu_type_byte).ok_or(RlsCodecError::UnknownPduType(pdu_type_byte))?;

    let pdu_id = buf.get_u32();
    let payload = buf.get_u32();
    let pdu_length = buf.get_u32() as usize;

    if pdu_length > MAX_PDU_LENGTH {
        return Err(RlsCodecError::PduTooLarge(pdu_length));
    }

    if buf.len() < pdu_length {
        return Err(RlsCodecError::BufferTooShort {
            needed: pdu_length,
            available: buf.len(),
        });
    }

    let pdu = Bytes::copy_from_slice(&buf[..pdu_length]);
    let mut trailer = &buf[pdu_length..];
    let (mut c_rnti, mut srb) = (None, None);
    loop {
        match trailer {
            [C_RNTI_TRAILER_TAG, value @ ..] if value.len() >= 2 => {
                let mut value = value;
                c_rnti = Some(value.get_u16());
                trailer = value;
            }
            [SRB_TRAILER_TAG, value @ ..] if value.len() >= 12 => {
                let mut value = value;
                srb = Some(SrbSequence {
                    epoch: value.get_u32(),
                    sn: value.get_u32(),
                    base: value.get_u32(),
                });
                trailer = value;
            }
            _ => break,
        }
    }

    Ok(RlsMessage::PduTransmission(RlsPduTransmission {
        sti,
        pdu_type,
        pdu_id,
        payload,
        pdu,
        c_rnti,
        srb,
    }))
}

fn decode_pdu_transmission_ack(sti: u64, mut buf: &[u8]) -> Result<RlsMessage> {
    if buf.len() < 4 {
        return Err(RlsCodecError::BufferTooShort {
            needed: 4,
            available: buf.len(),
        });
    }

    let count = buf.get_u32() as usize;

    if buf.len() < count * 4 {
        return Err(RlsCodecError::BufferTooShort {
            needed: count * 4,
            available: buf.len(),
        });
    }

    let mut pdu_ids = Vec::with_capacity(count);
    for _ in 0..count {
        pdu_ids.push(buf.get_u32());
    }

    Ok(RlsMessage::PduTransmissionAck(
        RlsPduTransmissionAck::with_pdu_ids(sti, pdu_ids),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heartbeat_roundtrip() {
        let msg = RlsMessage::Heartbeat(RlsHeartbeat::with_position(
            0x123456789ABCDEF0,
            SimCoord::new(100, -200, 300),
        ));

        let encoded = encode(&msg);
        let decoded = decode(&encoded).unwrap();

        assert_eq!(msg, decoded);
    }

    /// A position between metres survives the wire to the millimetre; a
    /// whole-metre one keeps the 25 octets it always had.
    #[test]
    fn a_heartbeat_carries_its_position_to_the_millimetre() {
        let whole = RlsHeartbeat::with_position_m(7, [100.0, -200.0, 300.0]);
        assert_eq!(
            whole,
            RlsHeartbeat::with_position(7, SimCoord::new(100, -200, 300))
        );
        assert_eq!(encode(&RlsMessage::Heartbeat(whole)).len(), 25);

        let fine = RlsHeartbeat::with_position_m(7, [48.25, -14.5, 39.9996]);
        assert_eq!(fine.sim_pos, SimCoord::new(48, -15, 40));
        assert_eq!(fine.offset_mm, [250, 500, 0]);
        assert_eq!(fine.position_m(), [48.25, -14.5, 40.0]);
        let msg = RlsMessage::Heartbeat(fine.clone());
        let bytes = encode(&msg);
        assert_eq!(decode(&bytes).unwrap(), msg);

        // The first 25 octets alone are what an older UE sends and all an older
        // gNB reads: the same whole-metre position.
        match decode(&bytes[..25]).unwrap() {
            RlsMessage::Heartbeat(old) => {
                assert_eq!(old.sim_pos, fine.sim_pos);
                assert_eq!(old.position_m(), [48.0, -15.0, 40.0]);
            }
            other => panic!("not a heartbeat: {other:?}"),
        }
    }

    /// The motion trails the position (nextgsim#825): 19 octets more, the offset
    /// included even when it is zero, and what an older gNB reads is unchanged.
    #[test]
    fn a_heartbeat_carries_its_velocity_after_its_position() {
        for (pos, update) in [
            ([100.0, -200.0, 300.0], false),
            ([48.25, -14.5, 40.0], true),
        ] {
            let hb = RlsHeartbeat::with_position_m(7, pos).with_motion([2.5, -0.125, 0.0], update);
            assert_eq!(hb.velocity_mps(), Some([2.5, -0.125, 0.0]));
            let msg = RlsMessage::Heartbeat(hb.clone());
            let bytes = encode(&msg);
            assert_eq!(bytes.len(), 44);
            assert_eq!(decode(&bytes).unwrap(), msg);
            // The octets up to the motion: a heartbeat without one.
            match decode(&bytes[..31]).unwrap() {
                RlsMessage::Heartbeat(old) => {
                    assert_eq!(old.position_m(), pos);
                    assert_eq!(old.motion, None);
                }
                other => panic!("not a heartbeat: {other:?}"),
            }
        }
    }

    /// The place on the globe is last, with and without a motion before it, and what
    /// an older gNB reads is unchanged (nextgsim#1066).
    #[test]
    fn a_heartbeat_carries_the_place_on_the_globe_last() {
        let globe = Some([6_378_137, -1, 42_000_000]);
        let at = RlsHeartbeat::with_position_m(7, [100.0, -200.0, 300.0]);
        for (hb, len) in [
            (at.clone(), 43),
            (at.with_motion([2.5, 0.0, 0.0], true), 56),
        ] {
            let without = encode(&RlsMessage::Heartbeat(hb.clone()));
            let msg = RlsMessage::Heartbeat(RlsHeartbeat {
                globe_m: globe,
                ..hb.clone()
            });
            let bytes = encode(&msg);
            assert_eq!(bytes.len(), len);
            assert_eq!(decode(&bytes).unwrap(), msg);
            assert!(bytes.starts_with(&without));
            assert_eq!(
                decode(&bytes[..len - 12]).unwrap(),
                RlsMessage::Heartbeat(hb)
            );
        }
    }

    #[test]
    fn a_heartbeat_offset_past_half_a_metre_is_refused() {
        for bad in [501i16, -501, i16::MAX, i16::MIN] {
            let mut hb = RlsHeartbeat::with_position(7, SimCoord::new(1, 2, 3));
            hb.offset_mm = [0, bad, 0];
            assert!(
                matches!(
                    decode(&encode(&RlsMessage::Heartbeat(hb))),
                    Err(RlsCodecError::PositionOffset(v)) if v == bad
                ),
                "{bad}"
            );
        }
    }

    #[test]
    fn test_heartbeat_ack_roundtrip() {
        let msg = RlsMessage::HeartbeatAck(RlsHeartbeatAck::with_dbm(0xFEDCBA9876543210, -85));

        let encoded = encode(&msg);
        let decoded = decode(&encoded).unwrap();

        assert_eq!(msg, decoded);
    }

    /// #337: the incarnation rides after the dbm as a u64, and an ack without
    /// one (an older gNB) still decodes, as `None`.
    #[test]
    fn a_heartbeat_ack_carries_its_incarnation_and_an_old_one_still_decodes() {
        let msg = RlsMessage::HeartbeatAck(
            RlsHeartbeatAck::with_dbm(0xFEDCBA9876543210, -85).with_incarnation(0x0102_0304),
        );
        let encoded = encode(&msg);
        assert_eq!(decode(&encoded).unwrap(), msg);
        let old = encode(&RlsMessage::HeartbeatAck(RlsHeartbeatAck::with_dbm(7, -60)));
        assert_eq!(encoded.len(), old.len() + 8, "trailing, 8 octets");
        match decode(&old).unwrap() {
            RlsMessage::HeartbeatAck(ack) => assert_eq!(ack.incarnation, None),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn test_pdu_transmission_roundtrip() {
        let msg = RlsMessage::PduTransmission(RlsPduTransmission {
            sti: 12345,
            pdu_type: PduType::Rrc,
            pdu_id: 42,
            payload: 7,
            pdu: Bytes::from_static(b"test pdu data"),
            c_rnti: None,
            srb: None,
        });

        let encoded = encode(&msg);
        let decoded = decode(&encoded).unwrap();

        assert_eq!(msg, decoded);
    }

    #[test]
    fn a_sequence_trailer_round_trips_with_and_without_a_c_rnti_925() {
        for c_rnti in [None, Some(0x0102)] {
            let mut pdu = RlsPduTransmission::rrc(1, 42, 7, Bytes::from_static(b"rrc"));
            pdu.c_rnti = c_rnti;
            pdu.srb = Some(SrbSequence {
                epoch: 0xAABB_CCDD,
                sn: 5,
                base: 3,
            });
            let encoded = encode(&RlsMessage::PduTransmission(pdu.clone()));
            assert_eq!(
                decode(&encoded).unwrap(),
                RlsMessage::PduTransmission(pdu.clone())
            );
            // A cut trailer is no sequence, and the PDU is still read.
            let RlsMessage::PduTransmission(cut) = decode(&encoded[..encoded.len() - 1]).unwrap()
            else {
                panic!("a PDU transmission");
            };
            assert_eq!((cut.srb, cut.c_rnti, cut.pdu), (None, c_rnti, pdu.pdu));
        }
    }

    /// #355 review: an uplink RRC PDU carries the UE's C-RNTI as an optional
    /// trailer; it round-trips, and the PDU before it is unchanged, so a decoder
    /// that reads the PDU by its length is not disturbed.
    #[test]
    fn a_c_rnti_trailer_round_trips_and_leaves_the_pdu_alone() {
        let with = RlsPduTransmission {
            sti: 12345,
            pdu_type: PduType::Rrc,
            pdu_id: 42,
            payload: 7,
            pdu: Bytes::from_static(b"rrc"),
            c_rnti: Some(0x03E8),
            srb: None,
        };
        let without = RlsPduTransmission {
            c_rnti: None,
            ..with.clone()
        };
        let encoded = encode(&RlsMessage::PduTransmission(with.clone()));
        assert_eq!(decode(&encoded).unwrap(), RlsMessage::PduTransmission(with));
        let plain = encode(&RlsMessage::PduTransmission(without.clone()));
        assert_eq!(
            &encoded[..plain.len()],
            &plain[..],
            "the trailer only appends"
        );
        assert_eq!(&encoded[plain.len()..], &[0x01, 0x03, 0xE8]);
        assert_eq!(
            decode(&plain).unwrap(),
            RlsMessage::PduTransmission(without)
        );
    }

    #[test]
    fn test_pdu_transmission_ack_roundtrip() {
        let msg = RlsMessage::PduTransmissionAck(RlsPduTransmissionAck::with_pdu_ids(
            12345,
            vec![1, 2, 3, 4, 5],
        ));

        let encoded = encode(&msg);
        let decoded = decode(&encoded).unwrap();

        assert_eq!(msg, decoded);
    }

    #[test]
    fn test_empty_pdu_transmission() {
        let msg = RlsMessage::PduTransmission(RlsPduTransmission {
            sti: 12345,
            pdu_type: PduType::Data,
            pdu_id: 1,
            payload: 0,
            pdu: Bytes::new(),
            c_rnti: None,
            srb: None,
        });

        let encoded = encode(&msg);
        let decoded = decode(&encoded).unwrap();

        assert_eq!(msg, decoded);
    }

    #[test]
    fn test_empty_pdu_ack() {
        let msg =
            RlsMessage::PduTransmissionAck(RlsPduTransmissionAck::with_pdu_ids(12345, vec![]));

        let encoded = encode(&msg);
        let decoded = decode(&encoded).unwrap();

        assert_eq!(msg, decoded);
    }

    #[test]
    fn test_invalid_compat_marker() {
        let data = [0x00, 0x03, 0x02, 0x07, 0x04, 0, 0, 0, 0, 0, 0, 0, 0];
        let result = decode(&data);
        assert!(matches!(result, Err(RlsCodecError::InvalidCompatMarker(0))));
    }

    #[test]
    fn test_version_mismatch() {
        let data = [0x03, 0x02, 0x02, 0x07, 0x04, 0, 0, 0, 0, 0, 0, 0, 0];
        let result = decode(&data);
        assert!(matches!(
            result,
            Err(RlsCodecError::VersionMismatch(2, 2, 7))
        ));
    }

    #[test]
    fn test_buffer_too_short() {
        let data = [0x03, 0x03, 0x02];
        let result = decode(&data);
        assert!(matches!(result, Err(RlsCodecError::BufferTooShort { .. })));
    }

    #[test]
    fn test_pdu_too_large() {
        let mut buf = BytesMut::new();
        buf.put_u8(RLS_COMPAT_MARKER);
        buf.put_u8(version::MAJOR);
        buf.put_u8(version::MINOR);
        buf.put_u8(version::PATCH);
        buf.put_u8(MessageType::PduTransmission as u8);
        buf.put_u64(12345);
        buf.put_u8(PduType::Data as u8);
        buf.put_u32(1);
        buf.put_u32(0);
        buf.put_u32(20000); // Too large

        let result = decode(&buf);
        assert!(matches!(result, Err(RlsCodecError::PduTooLarge(20000))));
    }
}
