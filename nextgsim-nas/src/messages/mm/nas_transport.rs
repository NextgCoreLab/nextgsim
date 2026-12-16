//! NAS Transport Messages (3GPP TS 24.501 Section 8.2.10-8.2.11)
//!
//! This module implements the NAS Transport messages:
//! - UL NAS Transport (UE to network, Section 8.2.10)
//! - DL NAS Transport (network to UE, Section 8.2.11)

use bytes::{Buf, BufMut};
use thiserror::Error;

use crate::enums::MmMessageType;
use crate::header::PlainMmHeader;
use crate::ies::ie1::{PayloadContainerType, RequestType};

/// Error type for NAS Transport message encoding/decoding
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NasTransportError {
    /// Buffer too short for decoding
    #[error("Buffer too short: expected at least {expected} bytes, got {actual}")]
    BufferTooShort {
        /// Expected minimum bytes
        expected: usize,
        /// Actual bytes available
        actual: usize,
    },
    /// Invalid IE value
    #[error("Invalid IE value: {0}")]
    InvalidIeValue(String),
    /// Header decoding error
    #[error("Header error: {0}")]
    HeaderError(#[from] crate::header::HeaderError),
}

// ============================================================================
// IEI Constants for NAS Transport Messages
// ============================================================================

/// IEI values for DL NAS Transport optional IEs
#[allow(dead_code)]
mod dl_nas_transport_iei {
    /// PDU session ID
    pub const PDU_SESSION_ID: u8 = 0x12;
    /// Additional information
    pub const ADDITIONAL_INFO: u8 = 0x24;
    /// 5GMM cause
    pub const MM_CAUSE: u8 = 0x58;
    /// Back-off timer value
    pub const BACK_OFF_TIMER_VALUE: u8 = 0x37;
}

/// IEI values for UL NAS Transport optional IEs
#[allow(dead_code)]
mod ul_nas_transport_iei {
    /// PDU session ID
    pub const PDU_SESSION_ID: u8 = 0x12;
    /// Old PDU session ID
    pub const OLD_PDU_SESSION_ID: u8 = 0x59;
    /// Request type (Type 1, IEI high nibble 0x8)
    pub const REQUEST_TYPE_HIGH_NIBBLE: u8 = 0x8;
    /// S-NSSAI
    pub const S_NSSAI: u8 = 0x22;
    /// DNN
    pub const DNN: u8 = 0x25;
    /// Additional information (TS 24.501 Table 8.2.10.1.1)
    pub const ADDITIONAL_INFO: u8 = 0x24;
}

// ============================================================================
// DL NAS Transport (3GPP TS 24.501 Section 8.2.11)
// ============================================================================

/// DL NAS Transport message (network to UE)
///
/// This message is used by the network to transport NAS messages
/// in the downlink direction.
///
/// 3GPP TS 24.501 Section 8.2.11
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlNasTransport {
    /// Payload container type (mandatory, 4 bits)
    pub payload_container_type: PayloadContainerType,
    /// Payload container (mandatory, TLV-E)
    pub payload_container: Vec<u8>,
    /// PDU session ID (optional, Type 3, IEI 0x12)
    pub pdu_session_id: Option<u8>,
    /// Additional information (optional, Type 4, IEI 0x24)
    pub additional_info: Option<Vec<u8>>,
    /// 5GMM cause (optional, Type 3, IEI 0x58)
    pub mm_cause: Option<u8>,
    /// Back-off timer value (optional, Type 4, IEI 0x37)
    pub back_off_timer_value: Option<u8>,
}

impl Default for DlNasTransport {
    fn default() -> Self {
        Self {
            payload_container_type: PayloadContainerType::N1SmInformation,
            payload_container: Vec::new(),
            pdu_session_id: None,
            additional_info: None,
            mm_cause: None,
            back_off_timer_value: None,
        }
    }
}

impl DlNasTransport {
    /// Create a new DL NAS Transport message
    pub fn new(payload_container_type: PayloadContainerType, payload_container: Vec<u8>) -> Self {
        Self {
            payload_container_type,
            payload_container,
            ..Default::default()
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, NasTransportError> {
        // Payload container type (mandatory, 4 bits - lower nibble of next byte)
        if buf.remaining() < 1 {
            return Err(NasTransportError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }
        let pct_byte = buf.get_u8();
        let payload_container_type =
            PayloadContainerType::try_from(pct_byte & 0x0F).map_err(|_| {
                NasTransportError::InvalidIeValue(format!(
                    "Invalid payload container type: 0x{pct_byte:02X}"
                ))
            })?;

        // Payload container (mandatory, TLV-E: IEI(1) + Length(2) + Value)
        // In the mandatory position there is no IEI, just the length-value
        if buf.remaining() < 2 {
            return Err(NasTransportError::BufferTooShort {
                expected: 2,
                actual: buf.remaining(),
            });
        }
        let pc_len = buf.get_u16() as usize;
        if buf.remaining() < pc_len {
            return Err(NasTransportError::BufferTooShort {
                expected: pc_len,
                actual: buf.remaining(),
            });
        }
        let mut payload_container = vec![0u8; pc_len];
        buf.copy_to_slice(&mut payload_container);

        let mut msg = Self::new(payload_container_type, payload_container);

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            match iei {
                dl_nas_transport_iei::PDU_SESSION_ID => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    msg.pdu_session_id = Some(buf.get_u8());
                }
                dl_nas_transport_iei::ADDITIONAL_INFO => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.additional_info = Some(data);
                }
                dl_nas_transport_iei::MM_CAUSE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    msg.mm_cause = Some(buf.get_u8());
                }
                dl_nas_transport_iei::BACK_OFF_TIMER_VALUE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.back_off_timer_value = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                _ => {
                    // Skip unknown IEs
                    buf.advance(1);
                    if buf.remaining() > 0 {
                        let len = buf.get_u8() as usize;
                        if buf.remaining() >= len {
                            buf.advance(len);
                        }
                    }
                }
            }
        }

        Ok(msg)
    }

    /// Decode the entries of a "Multiple payloads" payload container (TS
    /// 24.501 §9.11.3.39, figures 9.11.3.39.2 to 9.11.3.39.4): the number of
    /// entries, then each entry's length, its number of optional IEs with its
    /// payload container type, the optional IEs (type, length, value) and its
    /// contents. `container` is [`Self::payload_container`] of a message whose
    /// type is [`PayloadContainerType::MultiplePayloads`].
    ///
    /// Strict, as the container is network input: an error for no entries, a
    /// count that is not the number of entries there, a truncated entry or
    /// optional IE, optional IEs that overrun their entry, bytes after the
    /// last entry, or an entry type that is reserved or "Multiple payloads"
    /// (only the container's own type, Table 9.11.3.40.1 NOTE). An optional IE
    /// with an unknown IEI is ignored (§9.11.3.39), one with a wrong length is
    /// treated as not present (§7.7.1), and of a repeated one the first counts
    /// (§7.6.3).
    pub fn decode_multiple_payloads(
        container: &[u8],
    ) -> Result<Vec<PayloadContainerEntry>, NasTransportError> {
        let invalid = |what: String| NasTransportError::InvalidIeValue(what);
        let (&count, mut rest) = container
            .split_first()
            .ok_or_else(|| invalid("Multiple payloads: no number of entries".into()))?;
        if count == 0 {
            return Err(invalid("Multiple payloads: no entries".into()));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for i in 0..count {
            if rest.len() < 2 {
                return Err(invalid(format!(
                    "Multiple payloads: entry {} of {count} missing",
                    i + 1
                )));
            }
            let len = u16::from_be_bytes([rest[0], rest[1]]) as usize;
            let body = rest.get(2..2 + len).ok_or_else(|| {
                invalid(format!(
                    "Multiple payloads: entry {} truncated ({len} octets announced, {} there)",
                    i + 1,
                    rest.len() - 2
                ))
            })?;
            rest = &rest[2 + len..];
            entries.push(PayloadContainerEntry::decode(body)?);
        }
        if !rest.is_empty() {
            return Err(invalid(format!(
                "Multiple payloads: {} octets after the last of {count} entries",
                rest.len()
            )));
        }
        Ok(entries)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::DlNasTransport);
        header.encode(buf);

        // Payload container type (mandatory, 4 bits in lower nibble)
        let pct_val: u8 = self.payload_container_type.into();
        buf.put_u8(pct_val & 0x0F);

        // Payload container (mandatory, length-value with 2-byte length)
        buf.put_u16(self.payload_container.len() as u16);
        buf.put_slice(&self.payload_container);

        // Optional IEs
        if let Some(psi) = self.pdu_session_id {
            buf.put_u8(dl_nas_transport_iei::PDU_SESSION_ID);
            buf.put_u8(psi);
        }

        if let Some(ref info) = self.additional_info {
            buf.put_u8(dl_nas_transport_iei::ADDITIONAL_INFO);
            buf.put_u8(info.len() as u8);
            buf.put_slice(info);
        }

        if let Some(cause) = self.mm_cause {
            buf.put_u8(dl_nas_transport_iei::MM_CAUSE);
            buf.put_u8(cause);
        }

        if let Some(timer) = self.back_off_timer_value {
            buf.put_u8(dl_nas_transport_iei::BACK_OFF_TIMER_VALUE);
            buf.put_u8(1);
            buf.put_u8(timer);
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::DlNasTransport
    }
}

/// One entry of a "Multiple payloads" payload container (TS 24.501
/// §9.11.3.39, figure 9.11.3.39.3), from
/// [`DlNasTransport::decode_multiple_payloads`]. The UE handles it "the same
/// as the content of the Payload container IE and the associated optional
/// IEs" (§5.4.5.3.3 n) 3)): [`Self::to_dl_nas_transport`] makes it that.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PayloadContainerEntry {
    /// The entry's payload container type, as received (4 bits): one of
    /// Table 9.11.3.40.1, never "Multiple payloads", and possibly one
    /// [`PayloadContainerType`] does not have.
    pub payload_container_type: u8,
    /// The payload container entry contents.
    pub contents: Vec<u8>,
    /// PDU session ID (optional IE 0x12, length 1).
    pub pdu_session_id: Option<u8>,
    /// Additional information (optional IE 0x24, length 1 or more).
    pub additional_info: Option<Vec<u8>>,
    /// 5GMM cause (optional IE 0x58, length 1).
    pub mm_cause: Option<u8>,
    /// Back-off timer value (optional IE 0x37, GPRS timer 3, length 1).
    pub back_off_timer_value: Option<u8>,
}

impl PayloadContainerEntry {
    /// Decode one entry, without its length field.
    fn decode(body: &[u8]) -> Result<Self, NasTransportError> {
        let invalid = |what: String| NasTransportError::InvalidIeValue(what);
        let (&first, mut rest) = body
            .split_first()
            .ok_or_else(|| invalid("Multiple payloads: an empty entry".into()))?;
        let payload_container_type = first & 0x0F;
        // Table 9.11.3.40.1: 0, 13 and 14 are reserved; "Multiple payloads"
        // is the container's own type only.
        if matches!(payload_container_type, 0b0000 | 0b1101 | 0b1110 | 0b1111) {
            return Err(invalid(format!(
                "Multiple payloads: entry of type {payload_container_type}"
            )));
        }
        let mut entry = Self {
            payload_container_type,
            contents: Vec::new(),
            pdu_session_id: None,
            additional_info: None,
            mm_cause: None,
            back_off_timer_value: None,
        };
        for _ in 0..first >> 4 {
            let [iei, len, ..] = *rest else {
                return Err(invalid("Multiple payloads: optional IE truncated".into()));
            };
            let value = rest.get(2..2 + len as usize).ok_or_else(|| {
                invalid(format!(
                    "Multiple payloads: optional IE 0x{iei:02X} overruns its entry"
                ))
            })?;
            rest = &rest[2 + len as usize..];
            let single = || <[u8; 1]>::try_from(value).ok().map(|[v]| v);
            match iei {
                dl_nas_transport_iei::PDU_SESSION_ID if entry.pdu_session_id.is_none() => {
                    entry.pdu_session_id = single();
                }
                dl_nas_transport_iei::MM_CAUSE if entry.mm_cause.is_none() => {
                    entry.mm_cause = single();
                }
                dl_nas_transport_iei::BACK_OFF_TIMER_VALUE
                    if entry.back_off_timer_value.is_none() =>
                {
                    entry.back_off_timer_value = single();
                }
                dl_nas_transport_iei::ADDITIONAL_INFO
                    if entry.additional_info.is_none() && !value.is_empty() =>
                {
                    entry.additional_info = Some(value.to_vec());
                }
                _ => {}
            }
        }
        entry.contents = rest.to_vec();
        Ok(entry)
    }

    /// The entry as a single DL NAS TRANSPORT, its type and optional IEs in
    /// the message's places (§5.4.5.3.3 n) 3)). `None` for a payload
    /// container type [`PayloadContainerType`] does not have (Location
    /// services, CIoT user data, Event notification, UPP-CMI).
    pub fn to_dl_nas_transport(&self) -> Option<DlNasTransport> {
        let kind = PayloadContainerType::try_from(self.payload_container_type).ok()?;
        Some(DlNasTransport {
            payload_container_type: kind,
            payload_container: self.contents.clone(),
            pdu_session_id: self.pdu_session_id,
            additional_info: self.additional_info.clone(),
            mm_cause: self.mm_cause,
            back_off_timer_value: self.back_off_timer_value,
        })
    }
}

// ============================================================================
// UL NAS Transport (3GPP TS 24.501 Section 8.2.10)
// ============================================================================

/// UL NAS Transport message (UE to network)
///
/// This message is used by the UE to transport NAS messages
/// in the uplink direction.
///
/// 3GPP TS 24.501 Section 8.2.10
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UlNasTransport {
    /// Payload container type (mandatory, 4 bits)
    pub payload_container_type: PayloadContainerType,
    /// Payload container (mandatory, TLV-E)
    pub payload_container: Vec<u8>,
    /// PDU session ID (optional, Type 3, IEI 0x12)
    pub pdu_session_id: Option<u8>,
    /// Old PDU session ID (optional, Type 3, IEI 0x59)
    pub old_pdu_session_id: Option<u8>,
    /// Request type (optional, Type 1, IEI high nibble 0x8)
    pub request_type: Option<RequestType>,
    /// S-NSSAI (optional, Type 4, IEI 0x22)
    pub s_nssai: Option<Vec<u8>>,
    /// DNN (optional, Type 4, IEI 0x25)
    pub dnn: Option<Vec<u8>>,
    /// Additional information (optional, Type 4, IEI 0x24, §9.11.2.1): the
    /// routing information of an LPP or SLPP container (§5.4.5.2.2 c, c1)
    pub additional_info: Option<Vec<u8>>,
}

impl Default for UlNasTransport {
    fn default() -> Self {
        Self {
            payload_container_type: PayloadContainerType::N1SmInformation,
            payload_container: Vec::new(),
            pdu_session_id: None,
            old_pdu_session_id: None,
            request_type: None,
            s_nssai: None,
            dnn: None,
            additional_info: None,
        }
    }
}

impl UlNasTransport {
    /// Create a new UL NAS Transport message
    pub fn new(payload_container_type: PayloadContainerType, payload_container: Vec<u8>) -> Self {
        Self {
            payload_container_type,
            payload_container,
            ..Default::default()
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, NasTransportError> {
        // Payload container type (mandatory, 4 bits)
        if buf.remaining() < 1 {
            return Err(NasTransportError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }
        let pct_byte = buf.get_u8();
        let payload_container_type =
            PayloadContainerType::try_from(pct_byte & 0x0F).map_err(|_| {
                NasTransportError::InvalidIeValue(format!(
                    "Invalid payload container type: 0x{pct_byte:02X}"
                ))
            })?;

        // Payload container (mandatory, length-value with 2-byte length)
        if buf.remaining() < 2 {
            return Err(NasTransportError::BufferTooShort {
                expected: 2,
                actual: buf.remaining(),
            });
        }
        let pc_len = buf.get_u16() as usize;
        if buf.remaining() < pc_len {
            return Err(NasTransportError::BufferTooShort {
                expected: pc_len,
                actual: buf.remaining(),
            });
        }
        let mut payload_container = vec![0u8; pc_len];
        buf.copy_to_slice(&mut payload_container);

        let mut msg = Self::new(payload_container_type, payload_container);

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            // Check for Type 1 IEs (4-bit IEI in high nibble)
            let iei_high = (iei >> 4) & 0x0F;
            if iei_high == ul_nas_transport_iei::REQUEST_TYPE_HIGH_NIBBLE {
                buf.advance(1);
                let rt = RequestType::try_from(iei & 0x07).unwrap_or(RequestType::InitialRequest);
                msg.request_type = Some(rt);
                continue;
            }

            // Full octet IEI
            match iei {
                ul_nas_transport_iei::PDU_SESSION_ID => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    msg.pdu_session_id = Some(buf.get_u8());
                }
                ul_nas_transport_iei::OLD_PDU_SESSION_ID => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    msg.old_pdu_session_id = Some(buf.get_u8());
                }
                ul_nas_transport_iei::S_NSSAI => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.s_nssai = Some(data);
                }
                ul_nas_transport_iei::DNN => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.dnn = Some(data);
                }
                ul_nas_transport_iei::ADDITIONAL_INFO => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.additional_info = Some(data);
                }
                _ => {
                    // Skip unknown IEs
                    buf.advance(1);
                    if buf.remaining() > 0 {
                        let len = buf.get_u8() as usize;
                        if buf.remaining() >= len {
                            buf.advance(len);
                        }
                    }
                }
            }
        }

        Ok(msg)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::UlNasTransport);
        header.encode(buf);

        // Payload container type (mandatory, 4 bits in lower nibble)
        let pct_val: u8 = self.payload_container_type.into();
        buf.put_u8(pct_val & 0x0F);

        // Payload container (mandatory, length-value with 2-byte length)
        buf.put_u16(self.payload_container.len() as u16);
        buf.put_slice(&self.payload_container);

        // Optional IEs
        if let Some(psi) = self.pdu_session_id {
            buf.put_u8(ul_nas_transport_iei::PDU_SESSION_ID);
            buf.put_u8(psi);
        }

        if let Some(old_psi) = self.old_pdu_session_id {
            buf.put_u8(ul_nas_transport_iei::OLD_PDU_SESSION_ID);
            buf.put_u8(old_psi);
        }

        if let Some(rt) = self.request_type {
            let rt_val: u8 = rt.into();
            buf.put_u8((ul_nas_transport_iei::REQUEST_TYPE_HIGH_NIBBLE << 4) | (rt_val & 0x07));
        }

        if let Some(ref nssai) = self.s_nssai {
            buf.put_u8(ul_nas_transport_iei::S_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        if let Some(ref dnn) = self.dnn {
            buf.put_u8(ul_nas_transport_iei::DNN);
            buf.put_u8(dnn.len() as u8);
            buf.put_slice(dnn);
        }

        if let Some(ref info) = self.additional_info {
            buf.put_u8(ul_nas_transport_iei::ADDITIONAL_INFO);
            buf.put_u8(info.len() as u8);
            buf.put_slice(info);
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::UlNasTransport
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ies::service_level_aa::ServiceLevelAaContainer;

    // ========================================================================
    // DL NAS Transport Tests
    // ========================================================================

    #[test]
    fn test_dl_nas_transport_new() {
        let msg = DlNasTransport::new(PayloadContainerType::N1SmInformation, vec![0x01, 0x02]);
        assert_eq!(
            msg.payload_container_type,
            PayloadContainerType::N1SmInformation
        );
        assert_eq!(msg.payload_container, vec![0x01, 0x02]);
        assert!(msg.pdu_session_id.is_none());
    }

    #[test]
    fn test_dl_nas_transport_encode_minimal() {
        let msg = DlNasTransport::new(PayloadContainerType::N1SmInformation, vec![0xAA, 0xBB]);
        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Header (3) + PCT (1) + PC length (2) + PC (2) = 8 bytes
        assert_eq!(buf.len(), 8);
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header
        assert_eq!(buf[2], 0x68); // Message Type (DlNasTransport)
        assert_eq!(buf[3], 0x01); // Payload container type (N1 SM information)
        assert_eq!(buf[4], 0x00); // PC length high
        assert_eq!(buf[5], 0x02); // PC length low
        assert_eq!(buf[6], 0xAA); // Payload
        assert_eq!(buf[7], 0xBB); // Payload
    }

    #[test]
    fn test_dl_nas_transport_encode_decode() {
        let mut msg = DlNasTransport::new(
            PayloadContainerType::N1SmInformation,
            vec![0x01, 0x02, 0x03],
        );
        msg.pdu_session_id = Some(5);
        msg.mm_cause = Some(0x16); // Congestion

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) and decode
        let decoded = DlNasTransport::decode(&mut &buf[3..]).unwrap();
        assert_eq!(
            decoded.payload_container_type,
            PayloadContainerType::N1SmInformation
        );
        assert_eq!(decoded.payload_container, vec![0x01, 0x02, 0x03]);
        assert_eq!(decoded.pdu_session_id, Some(5));
        assert_eq!(decoded.mm_cause, Some(0x16));
    }

    #[test]
    fn test_dl_nas_transport_encode_decode_with_timer() {
        let mut msg = DlNasTransport::new(PayloadContainerType::Sms, vec![0x10]);
        msg.back_off_timer_value = Some(0x21);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        let decoded = DlNasTransport::decode(&mut &buf[3..]).unwrap();
        assert_eq!(decoded.payload_container_type, PayloadContainerType::Sms);
        assert_eq!(decoded.back_off_timer_value, Some(0x21));
    }

    #[test]
    fn test_dl_nas_transport_message_type() {
        assert_eq!(
            DlNasTransport::message_type(),
            MmMessageType::DlNasTransport
        );
    }

    // ========================================================================
    // UL NAS Transport Tests
    // ========================================================================

    #[test]
    fn test_ul_nas_transport_new() {
        let msg = UlNasTransport::new(PayloadContainerType::N1SmInformation, vec![0x01, 0x02]);
        assert_eq!(
            msg.payload_container_type,
            PayloadContainerType::N1SmInformation
        );
        assert_eq!(msg.payload_container, vec![0x01, 0x02]);
        assert!(msg.pdu_session_id.is_none());
        assert!(msg.request_type.is_none());
    }

    #[test]
    fn test_ul_nas_transport_encode_minimal() {
        let msg = UlNasTransport::new(PayloadContainerType::N1SmInformation, vec![0xCC]);
        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Header (3) + PCT (1) + PC length (2) + PC (1) = 7 bytes
        assert_eq!(buf.len(), 7);
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header
        assert_eq!(buf[2], 0x67); // Message Type (UlNasTransport)
        assert_eq!(buf[3], 0x01); // Payload container type
    }

    #[test]
    fn test_ul_nas_transport_encode_decode() {
        let mut msg = UlNasTransport::new(PayloadContainerType::N1SmInformation, vec![0x01, 0x02]);
        msg.pdu_session_id = Some(5);
        msg.request_type = Some(RequestType::InitialRequest);
        msg.s_nssai = Some(vec![0x01]); // SST only
        msg.dnn = Some(vec![0x08, 0x69, 0x6E, 0x74, 0x65, 0x72, 0x6E, 0x65, 0x74]); // "internet"

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        let decoded = UlNasTransport::decode(&mut &buf[3..]).unwrap();
        assert_eq!(
            decoded.payload_container_type,
            PayloadContainerType::N1SmInformation
        );
        assert_eq!(decoded.payload_container, vec![0x01, 0x02]);
        assert_eq!(decoded.pdu_session_id, Some(5));
        assert_eq!(decoded.request_type, Some(RequestType::InitialRequest));
        assert_eq!(decoded.s_nssai, Some(vec![0x01]));
        assert_eq!(
            decoded.dnn,
            Some(vec![0x08, 0x69, 0x6E, 0x74, 0x65, 0x72, 0x6E, 0x65, 0x74])
        );
    }

    #[test]
    fn test_ul_nas_transport_encode_decode_with_old_pdu_session() {
        let mut msg = UlNasTransport::new(PayloadContainerType::N1SmInformation, vec![0xFF]);
        msg.pdu_session_id = Some(3);
        msg.old_pdu_session_id = Some(1);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        let decoded = UlNasTransport::decode(&mut &buf[3..]).unwrap();
        assert_eq!(decoded.pdu_session_id, Some(3));
        assert_eq!(decoded.old_pdu_session_id, Some(1));
    }

    #[test]
    fn test_ul_nas_transport_message_type() {
        assert_eq!(
            UlNasTransport::message_type(),
            MmMessageType::UlNasTransport
        );
    }

    #[test]
    fn test_ul_nas_transport_decode_empty_payload() {
        let msg = UlNasTransport::new(PayloadContainerType::N1SmInformation, vec![]);
        let mut buf = Vec::new();
        msg.encode(&mut buf);

        let decoded = UlNasTransport::decode(&mut &buf[3..]).unwrap();
        assert_eq!(decoded.payload_container.len(), 0);
    }

    // ========================================================================
    // Service-level-AA container transport (UUAA, TS 23.256 §5.2.2)
    // ========================================================================

    /// The reference UL NAS TRANSPORT carrying a UUAA request, byte for byte.
    ///
    /// Derived from the spec rather than captured from a live USS — no external
    /// UUAA capture exists for this tree, and that is recorded rather than
    /// implied. Every octet is attributable:
    ///
    /// | Octets        | Value                    | Reference                     |
    /// |---------------|--------------------------|-------------------------------|
    /// | `7E 00 67`    | plain 5GMM UL NAS TRANSPORT | TS 24.501 §8.2.10, §9.3    |
    /// | `09`          | payload container type = Service-level-AA | §9.11.3.40 |
    /// | `00 09`       | payload container length = 9 (3 + 6)  | §9.11.3.39 (TLV-E) |
    /// | `40 01 01`    | payload type = UUAA payload   | §9.11.2.15               |
    /// | `70 00 03 A1 B2 C3` | payload, type-6 framing | §9.11.2.13              |
    const UUAA_REQUEST_REFERENCE: &[u8] = &[
        0x7E, 0x00, 0x67, 0x09, 0x00, 0x09, 0x40, 0x01, 0x01, 0x70, 0x00, 0x03, 0xA1, 0xB2, 0xC3,
    ];

    #[test]
    fn a_uuaa_request_encodes_to_the_reference_octets() {
        let container = ServiceLevelAaContainer::with_uuaa_payload(vec![0xA1, 0xB2, 0xC3]);
        let msg = UlNasTransport::new(PayloadContainerType::ServiceLevelAa, container.encode());

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        assert_eq!(
            buf, UUAA_REQUEST_REFERENCE,
            "UL NAS TRANSPORT UUAA encoding drifted from the spec-derived reference"
        );
    }

    #[test]
    fn the_reference_uuaa_request_decodes_back_to_its_container() {
        let decoded = UlNasTransport::decode(&mut &UUAA_REQUEST_REFERENCE[3..]).unwrap();
        assert_eq!(
            decoded.payload_container_type,
            PayloadContainerType::ServiceLevelAa
        );

        let container = ServiceLevelAaContainer::decode(&decoded.payload_container);
        assert_eq!(
            container.payload_type,
            Some(crate::ies::service_level_aa::ServiceLevelAaPayloadType::Uuaa)
        );
        assert_eq!(container.payload.as_deref(), Some(&[0xA1, 0xB2, 0xC3][..]));
        assert!(!container.truncated);
    }

    #[test]
    fn a_uuaa_result_travels_downlink_as_container_type_nine() {
        // The direction that matters for the UE: the network's UUAA outcome.
        use crate::ies::service_level_aa::{ServiceLevelAaResponse, ServiceLevelAaResult};

        let container = ServiceLevelAaContainer {
            response: Some(ServiceLevelAaResponse {
                slar: ServiceLevelAaResult::Successful,
                c2ar: ServiceLevelAaResult::Successful,
            }),
            uas_services_enabled: Some(true),
            ..Default::default()
        };
        let msg = DlNasTransport::new(PayloadContainerType::ServiceLevelAa, container.encode());

        let mut buf = Vec::new();
        msg.encode(&mut buf);
        // Octet 3 is the payload container type nibble: 9, not 1.
        assert_eq!(buf[3], 0x09);

        let decoded = DlNasTransport::decode(&mut &buf[3..]).unwrap();
        assert_eq!(
            decoded.payload_container_type,
            PayloadContainerType::ServiceLevelAa
        );
        assert_eq!(
            ServiceLevelAaContainer::decode(&decoded.payload_container),
            container
        );
    }

    #[test]
    fn a_payload_container_over_255_octets_still_fits_the_service_level_aa_transport() {
        // The payload container length is 2 octets (TLV-E) and so is the
        // Service-level-AA payload parameter's, so a 400-octet UUAA payload has
        // to survive both. A 1-octet length anywhere in that chain truncates it.
        let payload = vec![0x33; 400];
        let container = ServiceLevelAaContainer::with_uuaa_payload(payload.clone());
        let msg = UlNasTransport::new(PayloadContainerType::ServiceLevelAa, container.encode());

        let mut buf = Vec::new();
        msg.encode(&mut buf);
        let decoded = UlNasTransport::decode(&mut &buf[3..]).unwrap();

        assert_eq!(
            ServiceLevelAaContainer::decode(&decoded.payload_container)
                .payload
                .as_deref(),
            Some(payload.as_slice())
        );
    }

    #[test]
    fn service_level_aa_is_container_type_nine_on_the_wire() {
        // §9.11.3.40 value 1001. Asserted on the primitive rather than only
        // through a round trip, because both ends of this simulator share the
        // enum and would agree on any wrong number.
        assert_eq!(u8::from(PayloadContainerType::ServiceLevelAa), 0b1001);
        assert_eq!(
            PayloadContainerType::try_from(0b1001u8),
            Ok(PayloadContainerType::ServiceLevelAa)
        );
    }

    /// SLPP message container is §9.11.3.40 value 1100 (Rel-18). Pinned on the
    /// primitive, with the live neighbours as a control, for the same reason as
    /// the Service-level-AA case: both ends here share the enum.
    #[test]
    fn slpp_message_container_is_type_twelve_on_the_wire() {
        assert_eq!(u8::from(PayloadContainerType::SlppMessage), 0b1100);
        assert_eq!(
            PayloadContainerType::try_from(0b1100u8),
            Ok(PayloadContainerType::SlppMessage)
        );
        assert_eq!(u8::from(PayloadContainerType::LppMessage), 0b0011);
        assert_eq!(u8::from(PayloadContainerType::MultiplePayloads), 0b1111);
    }

    /// An UL NAS TRANSPORT carrying a 2-octet SLPP payload, derived by hand from
    /// TS 24.501 §8.2.10: EPD `7E` | security header `00` | message type `67` |
    /// spare and payload container type `0C` | payload container length `00 02`
    /// (LV-E) | the payload.
    #[test]
    fn an_slpp_container_encodes_to_the_reference_octets() {
        let msg = UlNasTransport::new(PayloadContainerType::SlppMessage, vec![0x44, 0x02]);
        let mut buf = Vec::new();
        msg.encode(&mut buf);
        assert_eq!(buf, [0x7E, 0x00, 0x67, 0x0C, 0x00, 0x02, 0x44, 0x02]);
        let decoded = UlNasTransport::decode(&mut &buf[3..]).expect("decodes");
        assert_eq!(
            decoded.payload_container_type,
            PayloadContainerType::SlppMessage
        );
        assert_eq!(decoded.payload_container, [0x44, 0x02]);
    }

    /// The routing information an SLPP container carries (§5.4.5.2.2 c1) is
    /// the Additional information IE, IEI `24`, length, value (§9.11.2.1).
    #[test]
    fn an_slpp_container_carries_its_routing_information_as_iei_24() {
        let mut msg = UlNasTransport::new(PayloadContainerType::SlppMessage, vec![0x44]);
        msg.additional_info = Some(b"c1".to_vec());
        let mut buf = Vec::new();
        msg.encode(&mut buf);
        assert_eq!(
            buf,
            [0x7E, 0x00, 0x67, 0x0C, 0x00, 0x01, 0x44, 0x24, 0x02, b'c', b'1']
        );
        let decoded = UlNasTransport::decode(&mut &buf[3..]).expect("decodes");
        assert_eq!(decoded.additional_info.as_deref(), Some(&b"c1"[..]));
    }

    // ========================================================================
    // "Multiple payloads" (TS 24.501 §9.11.3.39, #688)
    // ========================================================================

    /// One entry: its length, the number of optional IEs with the type, the
    /// optional IEs, the contents.
    fn entry_688(kind: u8, options: &[(u8, &[u8])], contents: &[u8]) -> Vec<u8> {
        let mut body = vec![((options.len() as u8) << 4) | kind];
        for (iei, value) in options {
            body.push(*iei);
            body.push(value.len() as u8);
            body.extend_from_slice(value);
        }
        body.extend_from_slice(contents);
        let mut out = (body.len() as u16).to_be_bytes().to_vec();
        out.extend(body);
        out
    }

    /// **#688**: three entries, N1 SM information with its PDU session ID and
    /// a back-off timer, UE policy, and SOR with no optional IE, are decoded
    /// in order, and each makes the single DL NAS TRANSPORT it stands for. An
    /// optional IE with an unknown IEI is skipped; one with a wrong length is
    /// not present (§7.7.1); of a repeated one the first counts (§7.6.3).
    #[test]
    fn test_multiple_payloads_entries_are_decoded_688() {
        let container = [
            vec![3],
            entry_688(
                0x01,
                &[
                    (0x12, &[0x05]),
                    (0x99, &[0xAA, 0xBB]),
                    (0x12, &[0x06]),
                    (0x37, &[0x21]),
                    (0x58, &[0x16, 0x00]),
                    (0x24, &[0x07]),
                ],
                &[0x2E, 0x05, 0x00, 0xD6, 0x6F],
            ),
            entry_688(0x05, &[], &[0x01, 0x02, 0x03]),
            entry_688(0x04, &[], &[0x10]),
        ]
        .concat();
        let entries = DlNasTransport::decode_multiple_payloads(&container).expect("entries");
        assert_eq!(entries.len(), 3);
        let sm = &entries[0];
        assert_eq!(sm.payload_container_type, 0x01);
        assert_eq!(sm.contents, vec![0x2E, 0x05, 0x00, 0xD6, 0x6F]);
        assert_eq!(sm.pdu_session_id, Some(0x05), "the first of a repeated IE");
        assert_eq!(sm.back_off_timer_value, Some(0x21));
        assert_eq!(sm.mm_cause, None, "a wrong length: not present");
        assert_eq!(sm.additional_info, Some(vec![0x07]));
        let dl = sm.to_dl_nas_transport().expect("N1 SM");
        assert_eq!(
            dl.payload_container_type,
            PayloadContainerType::N1SmInformation
        );
        assert_eq!(dl.pdu_session_id, Some(0x05));
        let mut pdu = Vec::new();
        dl.encode(&mut pdu);
        let back = DlNasTransport::decode(&mut &pdu[3..]).expect("re-decodes");
        assert_eq!(back, dl);

        assert_eq!(
            entries[1]
                .to_dl_nas_transport()
                .map(|d| d.payload_container_type),
            Some(PayloadContainerType::UePolicyContainer)
        );
        assert_eq!(entries[1].contents, vec![0x01, 0x02, 0x03]);
        assert_eq!(
            entries[2]
                .to_dl_nas_transport()
                .map(|d| d.payload_container_type),
            Some(PayloadContainerType::SorTransparentContainer)
        );
        assert_eq!(entries[2].pdu_session_id, None);

        // A valid type this build has no handling for (CIoT user data).
        let entries = DlNasTransport::decode_multiple_payloads(
            &[vec![1], entry_688(0x08, &[], &[1])].concat(),
        )
        .expect("decoded");
        assert_eq!(entries[0].to_dl_nas_transport(), None);
    }

    /// **#688**, abuse cases: each malformed container is an error, never a
    /// panic or a partial list.
    #[test]
    fn test_malformed_multiple_payloads_are_errors_688() {
        let ok = entry_688(0x01, &[(0x12, &[0x05])], &[0x2E]);
        let mut overrun = ok.clone();
        // The optional IE claims 9 octets; the entry has 2 after it.
        overrun[4] = 9;
        let mut long_ie_count = ok.clone();
        // Three optional IEs announced, one there: the second reads the
        // contents octet and runs out.
        long_ie_count[2] = 0x31;
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("empty", vec![]),
            ("no entries", vec![0]),
            ("count above the entries", [vec![2], ok.clone()].concat()),
            (
                "count below the entries",
                [vec![1], ok.clone(), ok.clone()].concat(),
            ),
            ("truncated length", vec![1, 0x00]),
            (
                "truncated entry",
                [vec![1], ok[..ok.len() - 1].to_vec()].concat(),
            ),
            (
                "trailing octets",
                [vec![1], ok.clone(), vec![0xFF]].concat(),
            ),
            ("empty entry", vec![1, 0x00, 0x00]),
            (
                "nested multiple payloads",
                [vec![1], entry_688(0x0F, &[], &[1])].concat(),
            ),
            (
                "reserved type 0",
                [vec![1], entry_688(0x00, &[], &[1])].concat(),
            ),
            (
                "reserved type 13",
                [vec![1], entry_688(0x0D, &[], &[1])].concat(),
            ),
            ("optional IE overruns", [vec![1], overrun].concat()),
            (
                "optional IE count overruns",
                [vec![1], long_ie_count].concat(),
            ),
            ("announced 0xFFFF, little there", vec![1, 0xFF, 0xFF, 0x01]),
            (
                "255 entries announced, one there",
                [vec![255], ok.clone()].concat(),
            ),
        ];
        for (what, container) in cases {
            assert!(
                DlNasTransport::decode_multiple_payloads(&container).is_err(),
                "{what}: {container:02x?}"
            );
        }
        assert!(DlNasTransport::decode_multiple_payloads(&[vec![1], ok].concat()).is_ok());
    }
}
