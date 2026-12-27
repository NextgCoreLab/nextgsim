//! Deregistration Messages (3GPP TS 24.501 Section 8.2.11-8.2.14)
//!
//! This module implements the Deregistration procedure messages:
//! - Deregistration Request (UE originating) - UE to network
//! - Deregistration Accept (UE originating) - network to UE
//! - Deregistration Request (UE terminated) - network to UE
//! - Deregistration Accept (UE terminated) - UE to network

use bytes::{Buf, BufMut};
use thiserror::Error;

use crate::enums::MmMessageType;
use crate::header::PlainMmHeader;
use crate::ies::ie1::{IeDeRegistrationType, InformationElement1};
use crate::messages::mm::registration::{Ie5gMmCause, Ie5gsMobileIdentity, MmCause};
use crate::security::NasKeySetIdentifier;

/// Error type for Deregistration message encoding/decoding
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DeregistrationError {
    /// Buffer too short for decoding
    #[error("Buffer too short: expected at least {expected} bytes, got {actual}")]
    BufferTooShort {
        /// Expected minimum bytes
        expected: usize,
        /// Actual bytes available
        actual: usize,
    },
    /// Invalid message type
    #[error("Invalid message type: expected {expected:?}, got {actual:?}")]
    InvalidMessageType {
        /// Expected message type
        expected: MmMessageType,
        /// Actual message type
        actual: MmMessageType,
    },
    /// Invalid IE value
    #[error("Invalid IE value: {0}")]
    InvalidIeValue(String),
    /// Unknown IEI
    #[error("Unknown IEI: 0x{0:02X}")]
    UnknownIei(u8),
}

// ============================================================================
// IEI values for Deregistration messages
// ============================================================================

/// IEI values for Deregistration Request (UE terminated) optional IEs
#[allow(dead_code)]
mod deregistration_ue_terminated_iei {
    /// 5GMM cause
    pub const MM_CAUSE: u8 = 0x58;
    /// T3346 value (GPRS Timer 2)
    pub const T3346_VALUE: u8 = 0x5F;
    /// Rejected NSSAI
    pub const REJECTED_NSSAI: u8 = 0x6D;
    /// Forbidden TAI(s) for the list of "5GS forbidden tracking areas for roaming". An AMF
    /// of 17.7.0 or 17.8.0 can send it with the old value (Table 8.2.14.1.1 NOTE).
    pub const FORBIDDEN_TAIS_ROAMING: u8 = 0x1D;
    pub const FORBIDDEN_TAIS_ROAMING_OLD: u8 = 0x3B;
    /// Forbidden TAI(s) for the list of "5GS forbidden tracking areas for regional
    /// provision of service", with its old value as above
    pub const FORBIDDEN_TAIS_SERVICE: u8 = 0x1E;
    pub const FORBIDDEN_TAIS_SERVICE_OLD: u8 = 0x3C;
    /// Access technology utilization control
    pub const ACCESS_TECH_UTILIZATION_CONTROL: u8 = 0x63;
}

// ============================================================================
// Deregistration Request (UE Originating) - 3GPP TS 24.501 Section 8.2.11
// ============================================================================

/// Deregistration Request message (UE originating - UE to network)
///
/// 3GPP TS 24.501 Section 8.2.11
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeregistrationRequestUeOriginating {
    /// De-registration type (mandatory, Type 1)
    pub deregistration_type: IeDeRegistrationType,
    /// ngKSI - NAS key set identifier (mandatory, Type 1)
    pub ng_ksi: NasKeySetIdentifier,
    /// 5GS mobile identity (mandatory, Type 6)
    pub mobile_identity: Ie5gsMobileIdentity,
}

impl Default for DeregistrationRequestUeOriginating {
    fn default() -> Self {
        Self {
            deregistration_type: IeDeRegistrationType::default(),
            ng_ksi: NasKeySetIdentifier::no_key(),
            mobile_identity: Ie5gsMobileIdentity::no_identity(),
        }
    }
}

impl DeregistrationRequestUeOriginating {
    /// Create a new Deregistration Request (UE originating) with mandatory fields
    pub fn new(
        deregistration_type: IeDeRegistrationType,
        ng_ksi: NasKeySetIdentifier,
        mobile_identity: Ie5gsMobileIdentity,
    ) -> Self {
        Self {
            deregistration_type,
            ng_ksi,
            mobile_identity,
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, DeregistrationError> {
        if buf.remaining() < 1 {
            return Err(DeregistrationError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }

        // First octet: ngKSI (high nibble) + De-registration type (low nibble)
        let first_octet = buf.get_u8();
        let ng_ksi = NasKeySetIdentifier::decode((first_octet >> 4) & 0x0F)
            .map_err(|e| DeregistrationError::InvalidIeValue(e.to_string()))?;
        let deregistration_type = IeDeRegistrationType::decode(first_octet & 0x0F)
            .map_err(|e| DeregistrationError::InvalidIeValue(e.to_string()))?;

        // 5GS mobile identity (mandatory, Type 6)
        let mobile_identity = Ie5gsMobileIdentity::decode(buf)
            .map_err(|e| DeregistrationError::InvalidIeValue(e.to_string()))?;

        Ok(Self {
            deregistration_type,
            ng_ksi,
            mobile_identity,
        })
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::DeregistrationRequestUeOriginating);
        header.encode(buf);

        // First octet: ngKSI (high nibble) + De-registration type (low nibble)
        let first_octet = (self.ng_ksi.encode() << 4) | (self.deregistration_type.encode() & 0x0F);
        buf.put_u8(first_octet);

        // 5GS mobile identity (mandatory)
        self.mobile_identity.encode(buf);
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::DeregistrationRequestUeOriginating
    }
}

// ============================================================================
// Deregistration Accept (UE Originating) - 3GPP TS 24.501 Section 8.2.12
// ============================================================================

/// Deregistration Accept message (UE originating - network to UE)
///
/// 3GPP TS 24.501 Section 8.2.12
///
/// This message has no information elements beyond the header.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeregistrationAcceptUeOriginating;

impl DeregistrationAcceptUeOriginating {
    /// Create a new Deregistration Accept (UE originating)
    pub fn new() -> Self {
        Self
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(_buf: &mut B) -> Result<Self, DeregistrationError> {
        // No IEs to decode
        Ok(Self)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header only
        let header = PlainMmHeader::new(MmMessageType::DeregistrationAcceptUeOriginating);
        header.encode(buf);
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::DeregistrationAcceptUeOriginating
    }
}

// ============================================================================
// Deregistration Request (UE Terminated) - 3GPP TS 24.501 Section 8.2.13
// ============================================================================

/// Deregistration Request message (UE terminated - network to UE)
///
/// 3GPP TS 24.501 Section 8.2.13
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeregistrationRequestUeTerminated {
    /// De-registration type (mandatory, Type 1)
    pub deregistration_type: IeDeRegistrationType,
    /// 5GMM cause (optional, Type 3, IEI 0x58)
    pub mm_cause: Option<Ie5gMmCause>,
    /// T3346 value (optional, Type 4, IEI 0x5F)
    pub t3346_value: Option<u8>,
    /// Rejected NSSAI value (optional, Type 4, IEI 0x6D, §9.11.3.46)
    pub rejected_nssai: Option<Vec<u8>>,
    /// Value of the forbidden TAIs for roaming (optional, Type 4, IEI 0x1D, §9.11.3.9)
    pub forbidden_tais_roaming: Option<Vec<u8>>,
    /// Value of the forbidden TAIs for regional provision of service (optional, Type 4,
    /// IEI 0x1E, §9.11.3.9)
    pub forbidden_tais_service: Option<Vec<u8>>,
    /// Access technology utilization control value (optional, Type 4, IEI 0x63,
    /// §9.11.3.110)
    pub access_tech_utilization_control: Option<Vec<u8>>,
}

impl DeregistrationRequestUeTerminated {
    /// Create a new Deregistration Request (UE terminated) with mandatory fields
    pub fn new(deregistration_type: IeDeRegistrationType) -> Self {
        Self {
            deregistration_type,
            ..Self::default()
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, DeregistrationError> {
        if buf.remaining() < 1 {
            return Err(DeregistrationError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }

        // First octet: spare (high nibble) + De-registration type (low nibble)
        let first_octet = buf.get_u8();
        let deregistration_type = IeDeRegistrationType::decode(first_octet & 0x0F)
            .map_err(|e| DeregistrationError::InvalidIeValue(e.to_string()))?;

        let mut msg = Self::new(deregistration_type);

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            match iei {
                deregistration_ue_terminated_iei::MM_CAUSE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let cause = MmCause::try_from(buf.get_u8())
                        .map_err(|e| DeregistrationError::InvalidIeValue(e.to_string()))?;
                    msg.mm_cause = Some(Ie5gMmCause::new(cause));
                }
                deregistration_ue_terminated_iei::T3346_VALUE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.t3346_value = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                _ => {
                    buf.advance(1);
                    // By the format of the IEI (TS 24.501 §11.2.4): one octet, or a
                    // length of two octets, or of one.
                    if iei >= 0x80 {
                        continue;
                    }
                    let len = if iei & 0xF0 == 0x70 {
                        if buf.remaining() < 2 {
                            break;
                        }
                        buf.get_u16() as usize
                    } else {
                        if buf.remaining() < 1 {
                            break;
                        }
                        buf.get_u8() as usize
                    };
                    if buf.remaining() < len {
                        break;
                    }
                    let value = buf.copy_to_bytes(len);
                    let field = match iei {
                        deregistration_ue_terminated_iei::REJECTED_NSSAI => &mut msg.rejected_nssai,
                        deregistration_ue_terminated_iei::FORBIDDEN_TAIS_ROAMING
                        | deregistration_ue_terminated_iei::FORBIDDEN_TAIS_ROAMING_OLD => {
                            &mut msg.forbidden_tais_roaming
                        }
                        deregistration_ue_terminated_iei::FORBIDDEN_TAIS_SERVICE
                        | deregistration_ue_terminated_iei::FORBIDDEN_TAIS_SERVICE_OLD => {
                            &mut msg.forbidden_tais_service
                        }
                        deregistration_ue_terminated_iei::ACCESS_TECH_UTILIZATION_CONTROL => {
                            &mut msg.access_tech_utilization_control
                        }
                        // Not known, or not used by this UE
                        _ => continue,
                    };
                    // Of a repeated IE the first counts (§7.6.3)
                    field.get_or_insert(value.to_vec());
                }
            }
        }

        Ok(msg)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::DeregistrationRequestUeTerminated);
        header.encode(buf);

        // First octet: spare (high nibble) + De-registration type (low nibble)
        let first_octet = self.deregistration_type.encode() & 0x0F;
        buf.put_u8(first_octet);

        // Optional IEs
        if let Some(ref cause) = self.mm_cause {
            buf.put_u8(deregistration_ue_terminated_iei::MM_CAUSE);
            cause.encode(buf);
        }

        if let Some(t3346) = self.t3346_value {
            buf.put_u8(deregistration_ue_terminated_iei::T3346_VALUE);
            buf.put_u8(1); // Length
            buf.put_u8(t3346);
        }

        for (iei, value) in [
            (
                deregistration_ue_terminated_iei::REJECTED_NSSAI,
                &self.rejected_nssai,
            ),
            (
                deregistration_ue_terminated_iei::FORBIDDEN_TAIS_ROAMING,
                &self.forbidden_tais_roaming,
            ),
            (
                deregistration_ue_terminated_iei::FORBIDDEN_TAIS_SERVICE,
                &self.forbidden_tais_service,
            ),
            (
                deregistration_ue_terminated_iei::ACCESS_TECH_UTILIZATION_CONTROL,
                &self.access_tech_utilization_control,
            ),
        ] {
            if let Some(value) = value {
                buf.put_u8(iei);
                buf.put_u8(value.len() as u8);
                buf.put_slice(value);
            }
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::DeregistrationRequestUeTerminated
    }
}

// ============================================================================
// Deregistration Accept (UE Terminated) - 3GPP TS 24.501 Section 8.2.14
// ============================================================================

/// Deregistration Accept message (UE terminated - UE to network)
///
/// 3GPP TS 24.501 Section 8.2.14
///
/// This message has no information elements beyond the header.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeregistrationAcceptUeTerminated;

impl DeregistrationAcceptUeTerminated {
    /// Create a new Deregistration Accept (UE terminated)
    pub fn new() -> Self {
        Self
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(_buf: &mut B) -> Result<Self, DeregistrationError> {
        // No IEs to decode
        Ok(Self)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header only
        let header = PlainMmHeader::new(MmMessageType::DeregistrationAcceptUeTerminated);
        header.encode(buf);
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::DeregistrationAcceptUeTerminated
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ies::ie1::{DeRegistrationAccessType, ReRegistrationRequired, SwitchOff};

    /// #1038, TS 24.501 Table 8.2.14.1.1: the rejected NSSAI, the forbidden TAIs and the
    /// access technology utilization control, also behind IEs that this decoder does not keep.
    #[test]
    fn the_lists_of_a_network_deregistration_are_read_1038() {
        type Request = DeregistrationRequestUeTerminated;
        let tai = |tac: u8| vec![0x00, 0x99, 0xF9, 0x07, 0x00, 0x00, tac];
        let want = Request {
            mm_cause: Some(Ie5gMmCause::new(MmCause::NoNetworkSlicesAvailable)),
            t3346_value: Some(0x21),
            rejected_nssai: Some(vec![0x11, 0x01]),
            forbidden_tais_roaming: Some(tai(7)),
            forbidden_tais_service: Some(tai(8)),
            access_tech_utilization_control: Some(vec![0x01, 0x02]),
            ..Request::default()
        };
        let mut sent = Vec::new();
        want.encode(&mut sent);
        assert_eq!(Request::decode(&mut &sent[3..]).unwrap(), want);

        // Before them: a CAG information list of 0x0102 octets (TLV-E), a type 1 IE and a
        // disaster return wait range (TLV). After them: a second rejected NSSAI.
        let mut long = vec![sent[3], 0x75, 0x01, 0x02];
        long.extend([0x6D; 0x0102]);
        long.extend([0x91, 0x2C, 2, 0x5F, 0x5F]);
        long.extend(&sent[4..]);
        long.extend([0x6D, 2, 0x10, 0x05]);
        assert_eq!(Request::decode(&mut long.as_slice()).unwrap(), want);

        // The IEIs of 17.7.0 and 17.8.0
        let mut old = vec![sent[3], 0x3B, 7];
        old.extend(tai(7));
        old.extend([0x3C, 7]);
        old.extend(tai(8));
        let old = Request::decode(&mut old.as_slice()).unwrap();
        assert_eq!(old.forbidden_tais_roaming, want.forbidden_tais_roaming);
        assert_eq!(old.forbidden_tais_service, want.forbidden_tais_service);

        // One that is cut off is not read.
        for cut in [&[0x6D][..], &[0x6D, 3, 0x11, 0x01], &[0x75, 0x00]] {
            let mut short = vec![sent[3]];
            short.extend(cut);
            let read = Request::decode(&mut short.as_slice()).unwrap();
            assert_eq!(read, Request::default(), "{cut:02x?}");
        }
    }

    #[test]
    fn test_deregistration_request_ue_originating_encode_decode() {
        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::NotRequired,
            SwitchOff::NormalDeRegistration,
        );
        let ng_ksi = NasKeySetIdentifier::no_key();
        let mobile_identity = Ie5gsMobileIdentity::no_identity();

        let msg =
            DeregistrationRequestUeOriginating::new(dereg_type, ng_ksi, mobile_identity.clone());

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) for decoding
        let decoded = DeregistrationRequestUeOriginating::decode(&mut &buf[3..]).unwrap();

        assert_eq!(decoded.deregistration_type, dereg_type);
        assert_eq!(decoded.ng_ksi, ng_ksi);
        assert_eq!(decoded.mobile_identity, mobile_identity);
    }

    #[test]
    fn test_deregistration_accept_ue_originating_encode_decode() {
        let msg = DeregistrationAcceptUeOriginating::new();

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Should be header only (3 bytes)
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header type
        assert_eq!(buf[2], 0x46); // Message type

        // Skip header for decoding
        let decoded = DeregistrationAcceptUeOriginating::decode(&mut &buf[3..]).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn test_deregistration_request_ue_terminated_encode_decode() {
        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::Required,
            SwitchOff::NormalDeRegistration,
        );

        let mut msg = DeregistrationRequestUeTerminated::new(dereg_type);
        msg.mm_cause = Some(Ie5gMmCause::new(MmCause::ImplicitlyDeregistered));
        msg.t3346_value = Some(0x21); // Example timer value

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) for decoding
        let decoded = DeregistrationRequestUeTerminated::decode(&mut &buf[3..]).unwrap();

        assert_eq!(decoded.deregistration_type, dereg_type);
        assert_eq!(
            decoded.mm_cause,
            Some(Ie5gMmCause::new(MmCause::ImplicitlyDeregistered))
        );
        assert_eq!(decoded.t3346_value, Some(0x21));
    }

    #[test]
    fn test_deregistration_request_ue_terminated_minimal() {
        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::NonThreeGppAccess,
            ReRegistrationRequired::NotRequired,
            SwitchOff::SwitchOff,
        );

        let msg = DeregistrationRequestUeTerminated::new(dereg_type);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) for decoding
        let decoded = DeregistrationRequestUeTerminated::decode(&mut &buf[3..]).unwrap();

        assert_eq!(decoded.deregistration_type, dereg_type);
        assert_eq!(decoded.mm_cause, None);
        assert_eq!(decoded.t3346_value, None);
    }

    #[test]
    fn test_deregistration_accept_ue_terminated_encode_decode() {
        let msg = DeregistrationAcceptUeTerminated::new();

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Should be header only (3 bytes)
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header type
        assert_eq!(buf[2], 0x48); // Message type

        // Skip header for decoding
        let decoded = DeregistrationAcceptUeTerminated::decode(&mut &buf[3..]).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn test_message_types() {
        assert_eq!(
            DeregistrationRequestUeOriginating::message_type(),
            MmMessageType::DeregistrationRequestUeOriginating
        );
        assert_eq!(
            DeregistrationAcceptUeOriginating::message_type(),
            MmMessageType::DeregistrationAcceptUeOriginating
        );
        assert_eq!(
            DeregistrationRequestUeTerminated::message_type(),
            MmMessageType::DeregistrationRequestUeTerminated
        );
        assert_eq!(
            DeregistrationAcceptUeTerminated::message_type(),
            MmMessageType::DeregistrationAcceptUeTerminated
        );
    }
}
