//! Registration Messages (3GPP TS 24.501 Section 8.2.6)
//!
//! This module implements the Registration procedure messages:
//! - Registration Request (UE to network)
//! - Registration Accept (network to UE)
//! - Registration Reject (network to UE)
//! - Registration Complete (UE to network)

use bytes::{Buf, BufMut};
use thiserror::Error;

use crate::enums::MmMessageType;
use crate::header::PlainMmHeader;
use crate::ies::ie1::{
    Ie5gsRegistrationType, IeMicoIndication, IeNetworkSlicingIndication, InformationElement1,
    NssaiInclusionMode, PayloadContainerType,
};
use crate::ies::service_level_aa::ServiceLevelAaContainer;
use crate::security::NasKeySetIdentifier;

/// Error type for Registration message encoding/decoding
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RegistrationError {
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
    /// Invalid IEI
    #[error("Unknown IEI: 0x{0:02X}")]
    UnknownIei(u8),
}

// ============================================================================
// 5GS Mobile Identity (simplified for Registration messages)
// ============================================================================

/// 5GS Mobile Identity Type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum MobileIdentityType {
    /// No identity
    #[default]
    NoIdentity = 0b000,
    /// SUCI
    Suci = 0b001,
    /// 5G-GUTI
    Guti = 0b010,
    /// IMEI
    Imei = 0b011,
    /// 5G-S-TMSI
    Tmsi = 0b100,
    /// IMEISV
    ImeiSv = 0b101,
    /// MAC address
    MacAddress = 0b110,
    /// EUI-64
    Eui64 = 0b111,
}

impl TryFrom<u8> for MobileIdentityType {
    type Error = RegistrationError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value & 0x07 {
            0b000 => Ok(MobileIdentityType::NoIdentity),
            0b001 => Ok(MobileIdentityType::Suci),
            0b010 => Ok(MobileIdentityType::Guti),
            0b011 => Ok(MobileIdentityType::Imei),
            0b100 => Ok(MobileIdentityType::Tmsi),
            0b101 => Ok(MobileIdentityType::ImeiSv),
            0b110 => Ok(MobileIdentityType::MacAddress),
            0b111 => Ok(MobileIdentityType::Eui64),
            _ => Err(RegistrationError::InvalidIeValue(format!(
                "Invalid mobile identity type: 0x{value:02X}"
            ))),
        }
    }
}

/// 5GS Mobile Identity IE (Type 6 - variable length with 2-byte LI)
///
/// 3GPP TS 24.501 Section 9.11.3.4
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Ie5gsMobileIdentity {
    /// Identity type
    pub identity_type: MobileIdentityType,
    /// Raw identity data (type-specific encoding)
    pub data: Vec<u8>,
}

impl Ie5gsMobileIdentity {
    /// Create a new 5GS Mobile Identity with raw data
    pub fn new(identity_type: MobileIdentityType, data: Vec<u8>) -> Self {
        Self {
            identity_type,
            data,
        }
    }

    /// Create a "no identity" mobile identity
    pub fn no_identity() -> Self {
        Self {
            identity_type: MobileIdentityType::NoIdentity,
            data: vec![0x00], // Type octet only
        }
    }

    /// Decode from bytes (without IEI, with length)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        if buf.remaining() < 2 {
            return Err(RegistrationError::BufferTooShort {
                expected: 2,
                actual: buf.remaining(),
            });
        }

        // Read 2-byte length
        let length = buf.get_u16() as usize;
        if buf.remaining() < length {
            return Err(RegistrationError::BufferTooShort {
                expected: length,
                actual: buf.remaining(),
            });
        }

        if length == 0 {
            return Ok(Self::no_identity());
        }

        // First octet contains identity type in bits 2-0
        let first_octet = buf.chunk()[0];
        let identity_type = MobileIdentityType::try_from(first_octet & 0x07)?;

        // Read the full identity data
        let mut data = vec![0u8; length];
        buf.copy_to_slice(&mut data);

        Ok(Self {
            identity_type,
            data,
        })
    }

    /// Encode to bytes (without IEI, with length)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        let length = self.data.len();
        buf.put_u16(length as u16);
        buf.put_slice(&self.data);
    }

    /// Get encoded length (including 2-byte length field)
    pub fn encoded_len(&self) -> usize {
        2 + self.data.len()
    }
}

// ============================================================================
// 5GMM Cause (Type 3 - fixed length)
// ============================================================================

/// 5GMM Cause values (3GPP TS 24.501 Section 9.11.3.2)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum MmCause {
    /// Illegal UE
    IllegalUe = 3,
    /// PEI not accepted
    PeiNotAccepted = 5,
    /// Illegal ME
    IllegalMe = 6,
    /// 5GS services not allowed
    FiveGsServicesNotAllowed = 7,
    /// UE identity cannot be derived by the network
    UeIdentityCannotBeDerived = 9,
    /// Implicitly de-registered
    ImplicitlyDeregistered = 10,
    /// PLMN not allowed
    PlmnNotAllowed = 11,
    /// Tracking area not allowed
    TrackingAreaNotAllowed = 12,
    /// Roaming not allowed in this tracking area
    RoamingNotAllowedInTa = 13,
    /// No suitable cells in tracking area
    NoSuitableCellsInTa = 15,
    /// MAC failure
    MacFailure = 20,
    /// Synch failure
    SynchFailure = 21,
    /// Congestion
    Congestion = 22,
    /// UE security capabilities mismatch
    UeSecurityCapabilitiesMismatch = 23,
    /// Security mode rejected, unspecified
    SecurityModeRejectedUnspecified = 24,
    /// Non-5G authentication unacceptable
    Non5gAuthenticationUnacceptable = 26,
    /// N1 mode not allowed
    N1ModeNotAllowed = 27,
    /// Restricted service area
    RestrictedServiceArea = 28,
    /// Redirection to EPC required
    RedirectionToEpcRequired = 31,
    /// IAB-node operation not authorized
    IabNodeOperationNotAuthorized = 36,
    /// LADN not available
    LadnNotAvailable = 43,
    /// No network slices available
    NoNetworkSlicesAvailable = 62,
    /// Maximum number of PDU sessions reached
    MaxPduSessionsReached = 65,
    /// Insufficient resources for specific slice and DNN
    InsufficientResourcesForSliceAndDnn = 67,
    /// Insufficient resources for specific slice
    InsufficientResourcesForSlice = 69,
    /// ngKSI already in use
    NgKsiAlreadyInUse = 71,
    /// Non-3GPP access to 5GCN not allowed
    Non3gppAccessTo5gcnNotAllowed = 72,
    /// Serving network not authorized
    ServingNetworkNotAuthorized = 73,
    /// Temporarily not authorized for this SNPN
    TemporarilyNotAuthorizedForSnpn = 74,
    /// Permanently not authorized for this SNPN
    PermanentlyNotAuthorizedForSnpn = 75,
    /// Not authorized for this CAG or authorized for CAG cells only
    NotAuthorizedForCag = 76,
    /// Wireline access area not allowed
    WirelineAccessAreaNotAllowed = 77,
    /// PLMN not allowed to operate at the present UE location
    PlmnNotAllowedAtUeLocation = 78,
    /// Payload was not forwarded
    PayloadNotForwarded = 90,
    /// DNN not supported or not subscribed in the slice
    DnnNotSupportedOrNotSubscribed = 91,
    /// Insufficient user-plane resources for the PDU session
    InsufficientUserPlaneResources = 92,
    /// Semantically incorrect message
    SemanticallyIncorrectMessage = 95,
    /// Invalid mandatory information
    InvalidMandatoryInformation = 96,
    /// Message type non-existent or not implemented
    MessageTypeNonExistent = 97,
    /// Message type not compatible with the protocol state
    MessageTypeNotCompatible = 98,
    /// Information element non-existent or not implemented
    IeNonExistent = 99,
    /// Conditional IE error
    ConditionalIeError = 100,
    /// Message not compatible with the protocol state
    MessageNotCompatible = 101,
    /// Protocol error, unspecified
    #[default]
    ProtocolErrorUnspecified = 111,
}

impl TryFrom<u8> for MmCause {
    type Error = RegistrationError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            3 => Ok(MmCause::IllegalUe),
            5 => Ok(MmCause::PeiNotAccepted),
            6 => Ok(MmCause::IllegalMe),
            7 => Ok(MmCause::FiveGsServicesNotAllowed),
            9 => Ok(MmCause::UeIdentityCannotBeDerived),
            10 => Ok(MmCause::ImplicitlyDeregistered),
            11 => Ok(MmCause::PlmnNotAllowed),
            12 => Ok(MmCause::TrackingAreaNotAllowed),
            13 => Ok(MmCause::RoamingNotAllowedInTa),
            15 => Ok(MmCause::NoSuitableCellsInTa),
            20 => Ok(MmCause::MacFailure),
            21 => Ok(MmCause::SynchFailure),
            22 => Ok(MmCause::Congestion),
            23 => Ok(MmCause::UeSecurityCapabilitiesMismatch),
            24 => Ok(MmCause::SecurityModeRejectedUnspecified),
            26 => Ok(MmCause::Non5gAuthenticationUnacceptable),
            27 => Ok(MmCause::N1ModeNotAllowed),
            28 => Ok(MmCause::RestrictedServiceArea),
            31 => Ok(MmCause::RedirectionToEpcRequired),
            36 => Ok(MmCause::IabNodeOperationNotAuthorized),
            43 => Ok(MmCause::LadnNotAvailable),
            62 => Ok(MmCause::NoNetworkSlicesAvailable),
            65 => Ok(MmCause::MaxPduSessionsReached),
            67 => Ok(MmCause::InsufficientResourcesForSliceAndDnn),
            69 => Ok(MmCause::InsufficientResourcesForSlice),
            71 => Ok(MmCause::NgKsiAlreadyInUse),
            72 => Ok(MmCause::Non3gppAccessTo5gcnNotAllowed),
            73 => Ok(MmCause::ServingNetworkNotAuthorized),
            74 => Ok(MmCause::TemporarilyNotAuthorizedForSnpn),
            75 => Ok(MmCause::PermanentlyNotAuthorizedForSnpn),
            76 => Ok(MmCause::NotAuthorizedForCag),
            77 => Ok(MmCause::WirelineAccessAreaNotAllowed),
            78 => Ok(MmCause::PlmnNotAllowedAtUeLocation),
            90 => Ok(MmCause::PayloadNotForwarded),
            91 => Ok(MmCause::DnnNotSupportedOrNotSubscribed),
            92 => Ok(MmCause::InsufficientUserPlaneResources),
            95 => Ok(MmCause::SemanticallyIncorrectMessage),
            96 => Ok(MmCause::InvalidMandatoryInformation),
            97 => Ok(MmCause::MessageTypeNonExistent),
            98 => Ok(MmCause::MessageTypeNotCompatible),
            99 => Ok(MmCause::IeNonExistent),
            100 => Ok(MmCause::ConditionalIeError),
            101 => Ok(MmCause::MessageNotCompatible),
            111 => Ok(MmCause::ProtocolErrorUnspecified),
            _ => Ok(MmCause::ProtocolErrorUnspecified), // Unknown causes map to protocol error
        }
    }
}

/// 5GMM Cause IE (Type 3 - 1 byte)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ie5gMmCause {
    /// Cause value
    pub value: MmCause,
}

impl Ie5gMmCause {
    /// Create a new 5GMM Cause IE
    pub fn new(value: MmCause) -> Self {
        Self { value }
    }

    /// Decode from bytes
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        if buf.remaining() < 1 {
            return Err(RegistrationError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }
        let value = MmCause::try_from(buf.get_u8())?;
        Ok(Self { value })
    }

    /// Encode to bytes
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        buf.put_u8(self.value as u8);
    }
}

// ============================================================================
// 5GS Registration Result (Type 4 - variable length)
// ============================================================================

/// 5GS Registration Result value
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum RegistrationResultValue {
    /// 3GPP access
    #[default]
    ThreeGppAccess = 0b001,
    /// Non-3GPP access
    NonThreeGppAccess = 0b010,
    /// 3GPP access and non-3GPP access
    ThreeGppAndNonThreeGppAccess = 0b011,
}

impl TryFrom<u8> for RegistrationResultValue {
    type Error = RegistrationError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value & 0x07 {
            0b001 => Ok(RegistrationResultValue::ThreeGppAccess),
            0b010 => Ok(RegistrationResultValue::NonThreeGppAccess),
            0b011 => Ok(RegistrationResultValue::ThreeGppAndNonThreeGppAccess),
            _ => Err(RegistrationError::InvalidIeValue(format!(
                "Invalid registration result: 0x{value:02X}"
            ))),
        }
    }
}

/// SMS over NAS allowed indicator
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SmsOverNasAllowed {
    /// SMS over NAS not allowed
    #[default]
    NotAllowed = 0,
    /// SMS over NAS allowed
    Allowed = 1,
}

/// 5GS Registration Result IE (Type 4)
///
/// 3GPP TS 24.501 Section 9.11.3.6
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ie5gsRegistrationResult {
    /// SMS over NAS allowed
    pub sms_allowed: SmsOverNasAllowed,
    /// Registration result value
    pub result: RegistrationResultValue,
}

impl Ie5gsRegistrationResult {
    /// Create a new 5GS Registration Result IE
    pub fn new(sms_allowed: SmsOverNasAllowed, result: RegistrationResultValue) -> Self {
        Self {
            sms_allowed,
            result,
        }
    }

    /// Decode from bytes (without IEI, with length)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        if buf.remaining() < 1 {
            return Err(RegistrationError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }

        let length = buf.get_u8() as usize;
        if buf.remaining() < length || length < 1 {
            return Err(RegistrationError::BufferTooShort {
                expected: length.max(1),
                actual: buf.remaining(),
            });
        }

        let octet = buf.get_u8();
        let sms_allowed = if (octet >> 3) & 0x01 == 1 {
            SmsOverNasAllowed::Allowed
        } else {
            SmsOverNasAllowed::NotAllowed
        };
        let result = RegistrationResultValue::try_from(octet & 0x07)?;

        // Skip any remaining bytes
        if length > 1 {
            buf.advance(length - 1);
        }

        Ok(Self {
            sms_allowed,
            result,
        })
    }

    /// Encode to bytes (without IEI, with length)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        buf.put_u8(1); // Length
        let octet = ((self.sms_allowed as u8) << 3) | (self.result as u8);
        buf.put_u8(octet);
    }

    /// Get encoded length (including length field)
    pub fn encoded_len(&self) -> usize {
        2 // 1 byte length + 1 byte value
    }
}

// ============================================================================
// Registration Request Message (3GPP TS 24.501 Section 8.2.6)
// ============================================================================

/// IEI values for Registration Request optional IEs
#[allow(dead_code)]
mod registration_request_iei {
    /// Non-current native NAS key set identifier
    pub const NON_CURRENT_NGKSI: u8 = 0xC;
    /// 5GMM capability
    pub const MM_CAPABILITY: u8 = 0x10;
    /// UE security capability
    pub const UE_SECURITY_CAPABILITY: u8 = 0x2E;
    /// Requested NSSAI
    pub const REQUESTED_NSSAI: u8 = 0x2F;
    /// Last visited registered TAI
    pub const LAST_VISITED_TAI: u8 = 0x52;
    /// S1 UE network capability
    pub const S1_UE_NETWORK_CAPABILITY: u8 = 0x17;
    /// Uplink data status
    pub const UPLINK_DATA_STATUS: u8 = 0x40;
    /// PDU session status
    pub const PDU_SESSION_STATUS: u8 = 0x50;
    /// MICO indication
    pub const MICO_INDICATION: u8 = 0xB;
    /// UE status
    pub const UE_STATUS: u8 = 0x2B;
    /// Additional GUTI
    pub const ADDITIONAL_GUTI: u8 = 0x77;
    /// Allowed PDU session status
    pub const ALLOWED_PDU_SESSION_STATUS: u8 = 0x25;
    /// UE's usage setting
    pub const UES_USAGE_SETTING: u8 = 0x18;
    /// Requested DRX parameters
    pub const REQUESTED_DRX_PARAMETERS: u8 = 0x51;
    /// EPS NAS message container
    pub const EPS_NAS_MESSAGE_CONTAINER: u8 = 0x70;
    /// LADN indication
    pub const LADN_INDICATION: u8 = 0x74;
    /// Payload container
    pub const PAYLOAD_CONTAINER: u8 = 0x7B;
    /// UE radio capability ID (RACS, TS 24.501 §8.2.6 Table 8.2.6.1.1,
    /// §9.11.3.68). Type 4 TLV.
    pub const UE_RADIO_CAPABILITY_ID: u8 = 0x67;
    /// Payload container type (Table 8.2.6.1.1 IEI `8-`: a type 1 TV IE, so the
    /// value shares the octet with the IEI in the low nibble)
    pub const PAYLOAD_CONTAINER_TYPE: u8 = 0x8;
    /// Network slicing indication
    pub const NETWORK_SLICING_INDICATION: u8 = 0x9;
    /// 5GS update type
    pub const UPDATE_TYPE: u8 = 0x53;
    /// Requested extended DRX parameters
    pub const REQUESTED_EXTENDED_DRX: u8 = 0x6E;
    /// T3324 value
    pub const T3324_VALUE: u8 = 0x6A;
    /// Requested T3512 value
    pub const REQUESTED_T3512: u8 = 0x3B;
    /// NAS message container
    pub const NAS_MESSAGE_CONTAINER: u8 = 0x71;
    /// N5GC indication (Table 8.2.6.1.1 IEI `A-`, type 1 TV, §9.11.3.72)
    pub const N5GC_INDICATION: u8 = 0xA;
    /// NID (Table 8.2.6.1.1, §8.2.6.36, TLV of 8 octets, §9.11.3.79)
    pub const NID: u8 = 0x32;
    /// UE determined PLMN with disaster condition (Table 8.2.6.1.1, §8.2.6.37,
    /// TLV of 5 octets, PLMN identity of §9.11.3.85)
    pub const DISASTER_PLMN: u8 = 0x16;
    /// Service-level-AA container (Rel-17/18, TS 24.501 §9.11.2.10 / §8.2.6).
    /// Type 6 (TLV-E) IE included when a UAS-capable UE registers for UAS
    /// services; carries the CAA-level UAV ID as the Service-level device ID
    /// parameter (§9.11.2.11, param IEI 0x10, UTF-8) so the AMF can grant and
    /// geofence UAV flight authorization.
    pub const SERVICE_LEVEL_AA_CONTAINER: u8 = 0x72;
}

/// Registration Request message (UE to network)
///
/// 3GPP TS 24.501 Section 8.2.6
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistrationRequest {
    /// 5GS registration type (mandatory, Type 1)
    pub registration_type: Ie5gsRegistrationType,
    /// ngKSI - NAS key set identifier (mandatory, Type 1)
    pub ng_ksi: NasKeySetIdentifier,
    /// 5GS mobile identity (mandatory, Type 6)
    pub mobile_identity: Ie5gsMobileIdentity,
    /// Non-current native NAS key set identifier (optional, Type 1, IEI 0xC)
    pub non_current_ng_ksi: Option<NasKeySetIdentifier>,
    /// UE security capability (optional, Type 4, IEI 0x2E)
    pub ue_security_capability: Option<Vec<u8>>,
    /// Requested NSSAI (optional, Type 4, IEI 0x2F)
    pub requested_nssai: Option<Vec<u8>>,
    /// Last visited registered TAI (optional, Type 3, IEI 0x52)
    pub last_visited_tai: Option<[u8; 6]>,
    /// UE status (optional, Type 4, IEI 0x2B)
    pub ue_status: Option<u8>,
    /// Additional GUTI (optional, Type 6, IEI 0x77)
    pub additional_guti: Option<Ie5gsMobileIdentity>,
    /// Uplink data status (optional, Type 4, IEI 0x40)
    pub uplink_data_status: Option<u16>,
    /// PDU session status (optional, Type 4, IEI 0x50)
    pub pdu_session_status: Option<u16>,
    /// NAS message container (optional, Type 6, IEI 0x71)
    pub nas_message_container: Option<Vec<u8>>,
    /// MICO indication (optional, Type 1, IEI 0xB)
    pub mico_indication: Option<IeMicoIndication>,
    /// LADN indication (optional, Type 6, IEI 0x74)
    pub ladn_indication: Option<Vec<u8>>,
    /// Network slicing indication (optional, Type 1, IEI `9-`, §8.2.6.19): the Requested NSSAI
    /// is made from the default configured NSSAI. A non-cleartext IE (§4.4.6).
    pub network_slicing_indication: Option<IeNetworkSlicingIndication>,
    /// The UE is an N5GC device (optional, Type 1, IEI `A-`, §9.11.3.72)
    pub n5gc_indication: bool,
    /// NID (optional, Type 4, IEI 0x32): the SNPN that assigned the 5G-GUTI in
    /// `mobile_identity`, when that is another SNPN than the one the UE registers
    /// with (§8.2.6.36). It does not name the SNPN of this registration; the gNB
    /// gives that one to the AMF (TS 38.413 §8.6.1.2). 11 hexadecimal digits.
    pub nid: Option<String>,
    /// UE determined PLMN with disaster condition (optional, Type 4, IEI 0x16,
    /// §8.2.6.37), as the three octets of §9.11.3.85
    pub disaster_plmn: Option<[u8; 3]>,
    /// UAV CAA-level ID (optional) — Rel-17/18 (TS 24.501 §9.11.2.10). When
    /// `Some`, the UE registers for UAS services; the value is the CAA-level
    /// UAV ID (may be empty when only the UAS-capability is signalled), carried
    /// on the wire as the Service-level device ID parameter inside the
    /// Service-level-AA container (IEI 0x72). Drives the AMF's UAV
    /// flight-authorization (geofence) context.
    pub uav_indication: Option<String>,
    /// Payload container type (optional, Type 1 TV, IEI `8-`) — TS 24.501
    /// §8.2.6.17A. "This IE shall be included if the UE includes the Payload
    /// container IE", and in this version of the protocol its only value here is
    /// `UePolicyContainer` (§8.2.6.17A NOTE).
    pub payload_container_type: Option<PayloadContainerType>,
    /// Payload container (optional, Type 6 TLV-E, IEI 0x7B) — TS 24.501
    /// §8.2.6.18. Carries the UE STATE INDICATION message when the UE has
    /// stored UE policy sections for the selected PLMN (§5.5.1.2.2).
    pub payload_container: Option<Vec<u8>>,
    /// UE radio capability ID (optional, Type 4 TLV, IEI 0x67) — RACS,
    /// TS 24.501 §8.2.6 / §9.11.3.68, TS 23.501 §5.4.4.1a.
    ///
    /// The network-assigned identifier the UE presents *instead of* a full UE
    /// radio capability, for the network to resolve via the UCMF. A string of
    /// hexadecimal digits per TS 23.003 §29.2; packed low-nibble-first on the
    /// wire by [`encode_ue_radio_capability_id`].
    ///
    /// **A non-cleartext IE** (§4.4.6): it must not appear in an initial
    /// REGISTRATION REQUEST sent without integrity protection, only in the full
    /// request replayed inside the SECURITY MODE COMPLETE NAS message container.
    pub ue_radio_capability_id: Option<String>,
    /// 5GMM capability (optional, Type 4 TLV, IEI 0x10) -- TS 24.501 §9.11.3.1,
    /// the value octets (octet 3 onwards). A non-cleartext IE (§4.4.6).
    pub five_gmm_capability: Option<Vec<u8>>,
    /// The value of the Requested extended DRX parameters (optional, Type 4 TLV, IEI 0x6E,
    /// §9.11.3.26A)
    pub requested_extended_drx: Option<Vec<u8>>,
    /// The requested active time, a GPRS timer 3 (optional, Type 4 TLV, IEI 0x6A)
    pub t3324_value: Option<u8>,
    /// The requested T3512 value, a GPRS timer 3 (optional, Type 4 TLV, IEI 0x3B)
    pub requested_t3512: Option<u8>,
    /// The value octet of the 5GS update type (optional, Type 4 TLV, IEI 0x53, §9.11.3.9A). A
    /// non-cleartext IE (§4.4.6).
    pub update_type: Option<u8>,
    /// The value octet of the UE's usage setting (optional, Type 4 TLV, IEI 0x18, §9.11.3.55). A
    /// non-cleartext IE (§4.4.6).
    pub usage_setting: Option<u8>,
}

/// 5GS update type, bit 1: "SMS over NAS supported", the UE asks for it (TS 24.501 §9.11.3.9A).
pub const UPDATE_TYPE_SMS_REQUESTED: u8 = 0x01;

/// UE's usage setting, bit 1: "data centric" (TS 24.501 §9.11.3.55).
pub const USAGE_SETTING_DATA_CENTRIC: u8 = 0x01;

/// 5GMM capability octet 3, bit 3: "LPP in N1 mode supported" (TS 24.501 §9.11.3.1).
pub const FIVE_GMM_CAPABILITY_OCTET3_LPP: u8 = 0x04;

/// 5GMM capability octet 4, bit 8: "RACS supported" (TS 24.501 §9.11.3.1).
pub const FIVE_GMM_CAPABILITY_OCTET4_RACS: u8 = 0x80;

/// 5GMM capability octet 7, bit 6: "NSAG supported" (TS 24.501 §9.11.3.1).
pub const FIVE_GMM_CAPABILITY_OCTET7_NSAG: u8 = 0x20;

/// The filler nibble of a UE radio capability ID with an odd digit count
/// (TS 24.501 §9.11.3.68).
const RACS_ID_FILLER_NIBBLE: u8 = 0x0F;

/// Pack a UE radio capability ID into the octets of TS 24.501 §9.11.3.68.
///
/// The digits go **low nibble first**: digit 0 in the low nibble of octet 0,
/// digit 1 in its high nibble, and so on. An odd digit count is filled with
/// `1111` in the last high nibble.
///
/// `None` when the string is empty or holds a non-hexadecimal character — an ID
/// that cannot be packed must not go on the wire at all, because a truncated one
/// resolves to some *other* UE's capability set at the UCMF.
///
/// This is the inverse of [`decode_ue_radio_capability_id`] and they live
/// together deliberately: the UE decodes the ID the network assigns in a
/// CONFIGURATION UPDATE COMMAND and encodes the same ID back in a REGISTRATION
/// REQUEST, so a divergence between the two halves would be invisible until an
/// interop run.
pub fn encode_ue_radio_capability_id(id: &str) -> Option<Vec<u8>> {
    if id.is_empty() {
        return None;
    }
    let digits: Vec<u8> = id
        .chars()
        .map(|c| c.to_digit(16).map(|d| d as u8))
        .collect::<Option<Vec<u8>>>()?;

    let mut out = Vec::with_capacity(digits.len().div_ceil(2));
    for pair in digits.chunks(2) {
        let low = pair[0];
        let high = pair.get(1).copied().unwrap_or(RACS_ID_FILLER_NIBBLE);
        out.push((high << 4) | low);
    }
    Some(out)
}

/// Digit count of a UE radio capability ID whose Type Field is `tf`, per the
/// structure of TS 23.003 §29.2: TF (1) + Vendor ID (8) + RCI (11) for a
/// manufacturer-assigned ID, TF (1) + Version ID (2) + RCI (11) for a
/// network-assigned one. `None` for the spare Type Field values 2 to F, whose
/// structure is not defined.
fn racs_id_digit_count(tf: u8) -> Option<usize> {
    match tf {
        0x0 => Some(1 + 8 + 11),
        0x1 => Some(1 + 2 + 11),
        _ => None,
    }
}

/// Read a UE radio capability ID out of the octets of TS 24.501 §9.11.3.68.
///
/// The inverse of [`encode_ue_radio_capability_id`]: low nibble first.
///
/// The IE carries no digit count, so a `1111` in the last high nibble is
/// genuinely ambiguous: it is the odd-count end mark (§9.11.3.68) *or* a final
/// hexadecimal digit `f` — and TS 23.003 §29.2 makes every element "hexadecimal
/// digits only", so `f` is a legal digit anywhere, last position included.
/// The ambiguity is resolved by the identifier's own structure (§29.2): its
/// first digit is the Type Field, which fixes the length at 20 digits
/// (manufacturer-assigned) or 14 (network-assigned) — both even, so a
/// conformant ID never carries the end mark. When the octet count matches the
/// length its Type Field implies, every nibble is a digit. Otherwise (a spare
/// Type Field, or a length §29.2 does not define) the IE's end-mark rule
/// applies to the last high nibble.
///
/// The previous reading applied the end-mark rule unconditionally, so a
/// conformant ID ending in `f` lost its last digit and resolved to a different
/// capability set at the UCMF (nextgsim RACS follow-up, TS 23.003 §29.2).
pub fn decode_ue_radio_capability_id(octets: &[u8]) -> String {
    let conformant_length = octets
        .first()
        .and_then(|first| racs_id_digit_count(first & 0x0F))
        .is_some_and(|digits| digits == octets.len() * 2);

    let mut id = String::with_capacity(octets.len() * 2);
    for (index, octet) in octets.iter().enumerate() {
        id.push(racs_hex_digit(octet & 0x0F));
        let high = octet >> 4;
        let is_last = index + 1 == octets.len();
        if is_last && high == RACS_ID_FILLER_NIBBLE && !conformant_length {
            // Odd number of digits: the end mark is not part of the ID.
            continue;
        }
        id.push(racs_hex_digit(high));
    }
    id
}

fn racs_hex_digit(nibble: u8) -> char {
    char::from_digit(u32::from(nibble), 16).unwrap_or('?')
}

/// The value of the NID IE (TS 24.501 §9.11.3.79, TS 24.502 §9.2.7): the 11
/// hexadecimal digits of TS 23.003 §12.7.1, the assignment mode first, two in an
/// octet with the earlier one in bits 1 to 4. The last four bits are spare. `None`
/// if `nid` is not 11 hexadecimal digits.
fn encode_nid(nid: &str) -> Option<[u8; 6]> {
    let digits = nid
        .chars()
        .map(|c| c.to_digit(16).map(|d| d as u8))
        .collect::<Option<Vec<u8>>>()?;
    if digits.len() != 11 {
        return None;
    }
    let mut out = [0u8; 6];
    for (i, digit) in digits.iter().enumerate() {
        out[i / 2] |= digit << (4 * (i % 2));
    }
    Some(out)
}

/// The NID in a value of [`encode_nid`], in upper-case digits. `None` if the value
/// is too short for one.
fn decode_nid(value: &[u8]) -> Option<String> {
    let digits = value.get(..6)?.iter().flat_map(|o| [o & 0x0F, o >> 4]);
    digits
        .take(11)
        .map(|d| char::from_digit(u32::from(d), 16).map(|c| c.to_ascii_uppercase()))
        .collect()
}

/// Takes a type 4 IE (TLV) from `buf` and returns its value; `None` if the message
/// ends before it does.
fn take_tlv<B: Buf>(buf: &mut B) -> Option<Vec<u8>> {
    if buf.remaining() < 2 {
        return None;
    }
    buf.advance(1);
    let len = usize::from(buf.get_u8());
    if buf.remaining() < len {
        return None;
    }
    let mut value = vec![0u8; len];
    buf.copy_to_slice(&mut value);
    Some(value)
}

/// Skips an IE that this decoder does not know (TS 24.007 §11.2.4): one octet if bit
/// 8 of the IEI is 1, a length of two octets if bits 5 to 8 are 0111, else a length
/// of one octet. A length past the end of the message skips the rest of it.
pub fn skip_unknown_ie<B: Buf>(buf: &mut B) {
    let iei = buf.get_u8();
    let len = match iei >> 4 {
        0x8..=0xF => 0,
        0x7 if buf.remaining() >= 2 => usize::from(buf.get_u16()),
        0x7 => buf.remaining(),
        _ if buf.has_remaining() => usize::from(buf.get_u8()),
        _ => 0,
    };
    buf.advance(len.min(buf.remaining()));
}

/// Encode the *contents* of a Service-level-AA container (TS 24.501 §9.11.2.10)
/// carrying the UAS CAA-level UAV ID as the Service-level device ID parameter
/// (§9.11.2.11, type-4: param-IEI 0x10, 1-octet length, UTF-8 value). The
/// returned bytes are placed after the container IEI + 2-octet TLV-E length.
///
/// A thin wrapper over [`ServiceLevelAaContainer`] rather than its own encoder:
/// the same container type also travels in UL/DL NAS TRANSPORT (payload
/// container type `0b1001`), and two encoders for one wire format is how the
/// registration path and the UUAA path would come to disagree about the bytes.
pub(crate) fn encode_service_level_aa_container(caa_id: &str) -> Vec<u8> {
    ServiceLevelAaContainer::with_device_id(caa_id).encode()
}

/// Parse a Service-level-AA container's contents (TS 24.501 §9.11.2.10) and
/// return the CAA-level UAV ID from the Service-level device ID parameter
/// (param-IEI 0x10, type-4). Unknown parameters are skipped per the spec's
/// "ignore unknown IEI" rule.
///
/// Registration only ever needs the device ID, so this keeps its narrow return
/// type; a caller that needs the other parameters (a UUAA exchange over NAS
/// transport) decodes into [`ServiceLevelAaContainer`] directly.
pub(crate) fn decode_service_level_aa_container(bytes: &[u8]) -> Option<String> {
    ServiceLevelAaContainer::decode(bytes).device_id
}

impl Default for RegistrationRequest {
    fn default() -> Self {
        Self {
            registration_type: Ie5gsRegistrationType::default(),
            ng_ksi: NasKeySetIdentifier::no_key(),
            mobile_identity: Ie5gsMobileIdentity::no_identity(),
            non_current_ng_ksi: None,
            ue_security_capability: None,
            requested_nssai: None,
            last_visited_tai: None,
            ue_status: None,
            additional_guti: None,
            uplink_data_status: None,
            pdu_session_status: None,
            nas_message_container: None,
            mico_indication: None,
            network_slicing_indication: None,
            ladn_indication: None,
            n5gc_indication: false,
            nid: None,
            disaster_plmn: None,
            uav_indication: None,
            payload_container_type: None,
            payload_container: None,
            ue_radio_capability_id: None,
            five_gmm_capability: None,
            requested_extended_drx: None,
            t3324_value: None,
            requested_t3512: None,
            update_type: None,
            usage_setting: None,
        }
    }
}

impl RegistrationRequest {
    /// Create a new Registration Request with mandatory fields
    pub fn new(
        registration_type: Ie5gsRegistrationType,
        ng_ksi: NasKeySetIdentifier,
        mobile_identity: Ie5gsMobileIdentity,
    ) -> Self {
        Self {
            registration_type,
            ng_ksi,
            mobile_identity,
            ..Default::default()
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        if buf.remaining() < 1 {
            return Err(RegistrationError::BufferTooShort {
                expected: 1,
                actual: buf.remaining(),
            });
        }

        // First octet: ngKSI (high nibble) + 5GS registration type (low nibble)
        let first_octet = buf.get_u8();
        let ng_ksi = NasKeySetIdentifier::decode((first_octet >> 4) & 0x0F)
            .map_err(|e| RegistrationError::InvalidIeValue(e.to_string()))?;
        let registration_type = Ie5gsRegistrationType::decode(first_octet & 0x0F)
            .map_err(|e| RegistrationError::InvalidIeValue(e.to_string()))?;

        // 5GS mobile identity (mandatory, Type 6)
        let mobile_identity = Ie5gsMobileIdentity::decode(buf)?;

        let mut msg = Self::new(registration_type, ng_ksi, mobile_identity);

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            // Check for Type 1 IEs (4-bit IEI in high nibble)
            let iei_high = (iei >> 4) & 0x0F;
            match iei_high {
                0xC => {
                    // Non-current native NAS key set identifier
                    buf.advance(1);
                    msg.non_current_ng_ksi = Some(
                        NasKeySetIdentifier::decode(iei & 0x0F)
                            .map_err(|e| RegistrationError::InvalidIeValue(e.to_string()))?,
                    );
                    continue;
                }
                0xB => {
                    // MICO indication (Type 1, IEI 0xB)
                    let val = buf.get_u8() & 0x0F;
                    msg.mico_indication =
                        Some(IeMicoIndication::decode(val).expect("value expected"));
                    continue;
                }
                registration_request_iei::NETWORK_SLICING_INDICATION => {
                    let val = buf.get_u8() & 0x0F;
                    msg.network_slicing_indication = IeNetworkSlicingIndication::decode(val).ok();
                    continue;
                }
                registration_request_iei::N5GC_INDICATION => {
                    msg.n5gc_indication = buf.get_u8() & 0x01 == 0x01;
                    continue;
                }
                registration_request_iei::PAYLOAD_CONTAINER_TYPE => {
                    // Payload container type (Type 1 TV, IEI `8-`)
                    let val = buf.get_u8() & 0x0F;
                    // An unassigned type is skipped rather than fatal: the
                    // container that follows is still length-delimited, so the
                    // rest of the message stays decodable.
                    msg.payload_container_type = PayloadContainerType::try_from(val).ok();
                    continue;
                }
                _ => {}
            }

            // Full octet IEI
            match iei {
                registration_request_iei::MM_CAPABILITY => {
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
                    msg.five_gmm_capability = Some(data);
                }
                registration_request_iei::UE_SECURITY_CAPABILITY => {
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
                    msg.ue_security_capability = Some(data);
                }
                registration_request_iei::REQUESTED_NSSAI => {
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
                    msg.requested_nssai = Some(data);
                }
                registration_request_iei::LAST_VISITED_TAI => {
                    buf.advance(1);
                    if buf.remaining() < 6 {
                        break;
                    }
                    let mut tai = [0u8; 6];
                    buf.copy_to_slice(&mut tai);
                    msg.last_visited_tai = Some(tai);
                }
                registration_request_iei::UE_STATUS => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.ue_status = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                registration_request_iei::ADDITIONAL_GUTI => {
                    buf.advance(1);
                    msg.additional_guti = Some(Ie5gsMobileIdentity::decode(buf)?);
                }
                registration_request_iei::UPLINK_DATA_STATUS => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 2 {
                        break;
                    }
                    msg.uplink_data_status = Some(buf.get_u16_le());
                    if len > 2 {
                        buf.advance(len - 2);
                    }
                }
                registration_request_iei::PDU_SESSION_STATUS => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 2 {
                        break;
                    }
                    msg.pdu_session_status = Some(buf.get_u16_le());
                    if len > 2 {
                        buf.advance(len - 2);
                    }
                }
                registration_request_iei::NAS_MESSAGE_CONTAINER => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.nas_message_container = Some(data);
                }
                registration_request_iei::LADN_INDICATION => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.ladn_indication = Some(data);
                }
                // UE radio capability ID (RACS, TS 24.501 §9.11.3.68). Type 4
                // TLV: one length octet, then the low-nibble-first digits.
                registration_request_iei::UE_RADIO_CAPABILITY_ID => {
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
                    if !data.is_empty() {
                        msg.ue_radio_capability_id = Some(decode_ue_radio_capability_id(&data));
                    }
                }
                registration_request_iei::PAYLOAD_CONTAINER => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.payload_container = Some(data);
                }
                registration_request_iei::NID => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.nid = decode_nid(&value);
                }
                registration_request_iei::REQUESTED_EXTENDED_DRX => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.requested_extended_drx = Some(value).filter(|value| !value.is_empty());
                }
                registration_request_iei::T3324_VALUE => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.t3324_value = value.first().copied();
                }
                registration_request_iei::REQUESTED_T3512 => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.requested_t3512 = value.first().copied();
                }
                registration_request_iei::UPDATE_TYPE => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.update_type = value.first().copied();
                }
                registration_request_iei::UES_USAGE_SETTING => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.usage_setting = value.first().copied();
                }
                registration_request_iei::DISASTER_PLMN => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.disaster_plmn = value.try_into().ok();
                }
                // Service-level-AA container (Rel-17/18, TS 24.501 §9.11.2.10):
                // type-6 (TLV-E, 2-octet length) container carrying the UAS
                // CAA-level UAV ID as the Service-level device ID parameter.
                registration_request_iei::SERVICE_LEVEL_AA_CONTAINER => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.uav_indication = decode_service_level_aa_container(&data);
                }
                _ => skip_unknown_ie(buf),
            }
        }

        Ok(msg)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::RegistrationRequest);
        header.encode(buf);

        // First octet: ngKSI (high nibble) + 5GS registration type (low nibble)
        let first_octet = (self.ng_ksi.encode() << 4) | (self.registration_type.encode() & 0x0F);
        buf.put_u8(first_octet);

        // 5GS mobile identity (mandatory)
        self.mobile_identity.encode(buf);

        // Optional IEs
        if let Some(ref ng_ksi) = self.non_current_ng_ksi {
            buf.put_u8(
                (registration_request_iei::NON_CURRENT_NGKSI << 4) | (ng_ksi.encode() & 0x0F),
            );
        }

        // 5GMM capability (Table 8.2.6.1.1: after Non-current native NAS KSI).
        if let Some(ref cap) = self.five_gmm_capability {
            buf.put_u8(registration_request_iei::MM_CAPABILITY);
            buf.put_u8(cap.len() as u8);
            buf.put_slice(cap);
        }

        if let Some(ref cap) = self.ue_security_capability {
            buf.put_u8(registration_request_iei::UE_SECURITY_CAPABILITY);
            buf.put_u8(cap.len() as u8);
            buf.put_slice(cap);
        }

        if let Some(ref nssai) = self.requested_nssai {
            buf.put_u8(registration_request_iei::REQUESTED_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        if let Some(ref tai) = self.last_visited_tai {
            buf.put_u8(registration_request_iei::LAST_VISITED_TAI);
            buf.put_slice(tai);
        }

        if let Some(status) = self.ue_status {
            buf.put_u8(registration_request_iei::UE_STATUS);
            buf.put_u8(1);
            buf.put_u8(status);
        }

        if let Some(ref guti) = self.additional_guti {
            buf.put_u8(registration_request_iei::ADDITIONAL_GUTI);
            guti.encode(buf);
        }

        if let Some(status) = self.uplink_data_status {
            buf.put_u8(registration_request_iei::UPLINK_DATA_STATUS);
            buf.put_u8(2);
            buf.put_u16_le(status);
        }

        if let Some(status) = self.pdu_session_status {
            buf.put_u8(registration_request_iei::PDU_SESSION_STATUS);
            buf.put_u8(2);
            buf.put_u16_le(status);
        }

        if let Some(ref container) = self.nas_message_container {
            buf.put_u8(registration_request_iei::NAS_MESSAGE_CONTAINER);
            buf.put_u16(container.len() as u16);
            buf.put_slice(container);
        }

        if let Some(ref mico) = self.mico_indication {
            buf.put_u8((registration_request_iei::MICO_INDICATION << 4) | (mico.encode() & 0x0F));
        }

        if let Some(value) = self.usage_setting {
            buf.put_slice(&[registration_request_iei::UES_USAGE_SETTING, 1, value]);
        }

        if let Some(ref ladn) = self.ladn_indication {
            buf.put_u8(registration_request_iei::LADN_INDICATION);
            buf.put_u16(ladn.len() as u16);
            buf.put_slice(ladn);
        }

        if let Some(ref slicing) = self.network_slicing_indication {
            buf.put_u8(
                (registration_request_iei::NETWORK_SLICING_INDICATION << 4)
                    | (slicing.encode() & 0x0F),
            );
        }

        // Payload container type + Payload container (TS 24.501 §8.2.6.17A,
        // §8.2.6.18). The type IE is a type 1 TV: IEI in the high nibble, value
        // in the low one. §8.2.6.17A makes it mandatory whenever the container
        // is present, so it is emitted from the container's own presence rather
        // than independently -- a container with no type is undecodable, and a
        // type with no container tells the AMF to look for something absent.
        if let Some(ref container) = self.payload_container {
            let container_type = self
                .payload_container_type
                .unwrap_or(PayloadContainerType::UePolicyContainer);
            buf.put_u8(
                (registration_request_iei::PAYLOAD_CONTAINER_TYPE << 4)
                    | (u8::from(container_type) & 0x0F),
            );
            buf.put_u8(registration_request_iei::PAYLOAD_CONTAINER);
            buf.put_u16(container.len() as u16);
            buf.put_slice(container);
        }

        if let Some(value) = self.update_type {
            buf.put_slice(&[registration_request_iei::UPDATE_TYPE, 1, value]);
        }

        if let Some(ref drx) = self.requested_extended_drx {
            buf.put_u8(registration_request_iei::REQUESTED_EXTENDED_DRX);
            buf.put_u8(drx.len() as u8);
            buf.put_slice(drx);
        }

        if let Some(value) = self.t3324_value {
            buf.put_slice(&[registration_request_iei::T3324_VALUE, 1, value]);
        }

        // UE radio capability ID (RACS, TS 24.501 §8.2.6 / §9.11.3.68). An ID
        // whose digits cannot be packed is omitted rather than truncated onto the
        // wire: a partial identifier resolves to the wrong capability set at the
        // UCMF, which is worse than the network asking for the full capability.
        if let Some(ref id) = self.ue_radio_capability_id {
            match encode_ue_radio_capability_id(id) {
                Some(octets) => {
                    buf.put_u8(registration_request_iei::UE_RADIO_CAPABILITY_ID);
                    buf.put_u8(octets.len() as u8);
                    buf.put_slice(&octets);
                }
                None => {
                    tracing::warn!(
                        "Omitting UE radio capability ID {:?}: not a packable \
                         hexadecimal identifier (TS 23.003 §29.2)",
                        id
                    );
                }
            }
        }

        if self.n5gc_indication {
            buf.put_u8((registration_request_iei::N5GC_INDICATION << 4) | 0x01);
        }

        // A NID that is not 11 hexadecimal digits is not one, and is left out.
        if let Some(value) = self.nid.as_deref().and_then(encode_nid) {
            buf.put_u8(registration_request_iei::NID);
            buf.put_u8(value.len() as u8);
            buf.put_slice(&value);
        }

        if let Some(ref plmn) = self.disaster_plmn {
            buf.put_u8(registration_request_iei::DISASTER_PLMN);
            buf.put_u8(plmn.len() as u8);
            buf.put_slice(plmn);
        }

        // Service-level-AA container (Rel-17/18, TS 24.501 §9.11.2.10 / §8.2.6):
        // a UAS-capable UE registering for UAS services carries its CAA-level
        // UAV ID as the Service-level device ID parameter (IEI 0x10) inside the
        // type-6 (TLV-E, 2-octet length) container.
        if let Some(ref caa_id) = self.uav_indication {
            let contents = encode_service_level_aa_container(caa_id);
            buf.put_u8(registration_request_iei::SERVICE_LEVEL_AA_CONTAINER);
            buf.put_u16(contents.len() as u16);
            buf.put_slice(&contents);
        }

        if let Some(value) = self.requested_t3512 {
            buf.put_slice(&[registration_request_iei::REQUESTED_T3512, 1, value]);
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::RegistrationRequest
    }
}

// ============================================================================
// Registration Accept Message (3GPP TS 24.501 Section 8.2.7)
// ============================================================================

/// IEI values for Registration Accept optional IEs
#[allow(dead_code)]
mod registration_accept_iei {
    /// 5G-GUTI
    pub const GUTI: u8 = 0x77;
    /// Equivalent PLMNs
    pub const EQUIVALENT_PLMNS: u8 = 0x4A;
    /// TAI list
    pub const TAI_LIST: u8 = 0x54;
    /// Allowed NSSAI
    pub const ALLOWED_NSSAI: u8 = 0x15;
    /// Rejected NSSAI
    pub const REJECTED_NSSAI: u8 = 0x11;
    /// Configured NSSAI
    pub const CONFIGURED_NSSAI: u8 = 0x31;
    /// 5GS network feature support
    pub const NETWORK_FEATURE_SUPPORT: u8 = 0x21;
    /// PDU session status
    pub const PDU_SESSION_STATUS: u8 = 0x50;
    /// PDU session reactivation result
    pub const PDU_SESSION_REACTIVATION_RESULT: u8 = 0x26;
    /// PDU session reactivation result error cause
    pub const PDU_SESSION_REACTIVATION_RESULT_ERROR_CAUSE: u8 = 0x72;
    /// LADN information
    pub const LADN_INFORMATION: u8 = 0x79;
    /// NSAG information
    pub const NSAG_INFORMATION: u8 = 0x7C;
    /// MICO indication
    pub const MICO_INDICATION: u8 = 0xB;
    /// Network slicing indication
    pub const NETWORK_SLICING_INDICATION: u8 = 0x9;
    /// Pending NSSAI (TS 24.501 Table 8.2.7.1.1, IEI 0x39, TLV, 9.11.3.37)
    pub const PENDING_NSSAI: u8 = 0x39;
    /// Service area list
    pub const SERVICE_AREA_LIST: u8 = 0x27;
    /// T3512 value
    pub const T3512_VALUE: u8 = 0x5E;
    /// Non-3GPP de-registration timer value
    pub const NON_3GPP_DEREGISTRATION_TIMER: u8 = 0x5D;
    /// T3502 value
    pub const T3502_VALUE: u8 = 0x16;
    /// Emergency number list
    pub const EMERGENCY_NUMBER_LIST: u8 = 0x34;
    /// Extended emergency number list
    pub const EXTENDED_EMERGENCY_NUMBER_LIST: u8 = 0x7A;
    /// SOR transparent container
    pub const SOR_TRANSPARENT_CONTAINER: u8 = 0x73;
    /// EAP message
    pub const EAP_MESSAGE: u8 = 0x78;
    /// NSSAI inclusion mode
    pub const NSSAI_INCLUSION_MODE: u8 = 0xA;
    /// Operator-defined access category definitions
    pub const OPERATOR_DEFINED_ACCESS_CATEGORY_DEFINITIONS: u8 = 0x76;
    /// Negotiated DRX parameters
    pub const NEGOTIATED_DRX_PARAMETERS: u8 = 0x51;
    /// Negotiated extended DRX parameters
    pub const NEGOTIATED_EXTENDED_DRX: u8 = 0x6E;
    /// T3324 value
    pub const T3324_VALUE: u8 = 0x6A;
    /// UE radio capability ID (RACS, TS 24.501 Table 8.2.7.1.1, IEI 0x67, TLV,
    /// 9.11.3.68)
    pub const UE_RADIO_CAPABILITY_ID: u8 = 0x67;
    /// UE radio capability ID deletion indication (RACS, Type 1, IEI nibble 0xE,
    /// 9.11.3.69)
    pub const UE_RADIO_CAPABILITY_ID_DELETION: u8 = 0xE;
}

/// Registration Accept message (network to UE)
///
/// 3GPP TS 24.501 Section 8.2.7
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RegistrationAccept {
    /// 5GS registration result (mandatory, Type 4)
    pub registration_result: Ie5gsRegistrationResult,
    /// 5G-GUTI (optional, Type 6, IEI 0x77)
    pub guti: Option<Ie5gsMobileIdentity>,
    /// Equivalent PLMNs (optional, Type 4, IEI 0x4A)
    pub equivalent_plmns: Option<Vec<u8>>,
    /// TAI list (optional, Type 4, IEI 0x54)
    pub tai_list: Option<Vec<u8>>,
    /// Allowed NSSAI (optional, Type 4, IEI 0x15)
    pub allowed_nssai: Option<Vec<u8>>,
    /// Rejected NSSAI (optional, Type 4, IEI 0x11)
    pub rejected_nssai: Option<Vec<u8>>,
    /// Configured NSSAI (optional, Type 4, IEI 0x31)
    pub configured_nssai: Option<Vec<u8>>,
    /// SOR transparent container (optional, Type 6, IEI 0x73)
    pub sor_transparent_container: Option<Vec<u8>>,
    /// 5GS network feature support (optional, Type 4, IEI 0x21)
    pub network_feature_support: Option<Vec<u8>>,
    /// PDU session status (optional, Type 4, IEI 0x50)
    pub pdu_session_status: Option<u16>,
    /// PDU session reactivation result (optional, Type 4, IEI 0x26)
    pub pdu_session_reactivation_result: Option<u16>,
    /// T3512 value (optional, Type 4, IEI 0x5E)
    pub t3512_value: Option<u8>,
    /// T3502 value (optional, Type 4, IEI 0x16)
    pub t3502_value: Option<u8>,
    /// EAP message (optional, Type 6, IEI 0x78)
    pub eap_message: Option<Vec<u8>>,
    /// NSSAI inclusion mode (optional, Type 1, IEI 0xA)
    pub nssai_inclusion_mode: Option<NssaiInclusionMode>,
    /// Negotiated DRX parameters (optional, Type 4, IEI 0x51)
    pub negotiated_drx_parameters: Option<u8>,
    /// Pending NSSAI (optional, Type 4, IEI 0x39, TS 24.501 9.11.3.37)
    pub pending_nssai: Option<Vec<u8>>,
    /// Network slicing subscription change indication (NSSCI bit, octet 1 bit 1)
    /// of the Network slicing indication IE (Type 1, IEI nibble 0x9,
    /// TS 24.501 9.11.3.36). `Some(true)` => "Network slicing subscription
    /// changed".
    pub network_slicing_subscription_change: Option<bool>,
    /// MICO indication (optional, Type 1, IEI 0xB)
    pub mico_indication: Option<IeMicoIndication>,
    /// LADN information (optional, Type 6, IEI 0x79)
    pub ladn_information: Option<Vec<u8>>,
    /// NSAG information (optional, Type 6, IEI 0x7C) -- TS 24.501 §9.11.3.87
    pub nsag_information: Option<Vec<u8>>,
    /// UE radio capability ID (optional, Type 4, IEI 0x67) -- RACS, TS 24.501
    /// §8.2.7.32 / §9.11.3.68, as its hexadecimal digits.
    pub ue_radio_capability_id: Option<String>,
    /// UE radio capability ID deletion indication (optional, Type 1, IEI 0xE) --
    /// RACS, TS 24.501 §8.2.7.33 / §9.11.3.69: the 3-bit value (1 = delete the
    /// network-assigned IDs).
    pub ue_radio_capability_id_deletion: Option<u8>,
    /// The value of the Negotiated extended DRX parameters (optional, Type 4, IEI 0x6E,
    /// TS 24.501 §9.11.3.26A)
    pub negotiated_extended_drx: Option<Vec<u8>>,
    /// The active time, a GPRS timer 3 (optional, Type 4, IEI 0x6A)
    pub t3324_value: Option<u8>,
}

impl RegistrationAccept {
    /// Create a new Registration Accept with mandatory fields
    pub fn new(registration_result: Ie5gsRegistrationResult) -> Self {
        Self {
            registration_result,
            ..Default::default()
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        // 5GS registration result (mandatory, Type 4)
        let registration_result = Ie5gsRegistrationResult::decode(buf)?;

        let mut msg = Self::new(registration_result);

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            // Check for Type 1 IEs (4-bit IEI in high nibble)
            let iei_high = (iei >> 4) & 0x0F;
            match iei_high {
                0xB => {
                    // MICO indication (Type 1, IEI 0xB)
                    let val = buf.get_u8() & 0x0F;
                    msg.mico_indication =
                        Some(IeMicoIndication::decode(val).expect("value expected"));
                    continue;
                }
                0x9 => {
                    // Network slicing indication (Type 1, TS 24.501 9.11.3.36).
                    // octet 1 bit 1 = NSSCI (Network slicing subscription change
                    // indication): 1 => "subscription changed". Bit 2 (DCNI) is
                    // spare in the network-to-UE direction.
                    msg.network_slicing_subscription_change = Some((iei & 0x01) != 0);
                    buf.advance(1);
                    continue;
                }
                registration_accept_iei::UE_RADIO_CAPABILITY_ID_DELETION => {
                    // UE radio capability ID deletion indication (Type 1, 9.11.3.69)
                    msg.ue_radio_capability_id_deletion = Some(iei & 0x07);
                    buf.advance(1);
                    continue;
                }
                0xA => {
                    // NSSAI inclusion mode
                    buf.advance(1);
                    msg.nssai_inclusion_mode = Some(
                        NssaiInclusionMode::try_from(iei & 0x03).unwrap_or(NssaiInclusionMode::A),
                    );
                    continue;
                }
                _ => {}
            }

            // Full octet IEI
            match iei {
                registration_accept_iei::GUTI => {
                    buf.advance(1);
                    msg.guti = Some(Ie5gsMobileIdentity::decode(buf)?);
                }
                registration_accept_iei::EQUIVALENT_PLMNS => {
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
                    msg.equivalent_plmns = Some(data);
                }
                registration_accept_iei::TAI_LIST => {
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
                    msg.tai_list = Some(data);
                }
                registration_accept_iei::ALLOWED_NSSAI => {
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
                    msg.allowed_nssai = Some(data);
                }
                registration_accept_iei::REJECTED_NSSAI => {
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
                    msg.rejected_nssai = Some(data);
                }
                registration_accept_iei::CONFIGURED_NSSAI => {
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
                    msg.configured_nssai = Some(data);
                }
                registration_accept_iei::NETWORK_FEATURE_SUPPORT => {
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
                    msg.network_feature_support = Some(data);
                }
                registration_accept_iei::PDU_SESSION_STATUS => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 2 {
                        break;
                    }
                    msg.pdu_session_status = Some(buf.get_u16_le());
                    if len > 2 {
                        buf.advance(len - 2);
                    }
                }
                registration_accept_iei::PDU_SESSION_REACTIVATION_RESULT => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 2 {
                        break;
                    }
                    msg.pdu_session_reactivation_result = Some(buf.get_u16_le());
                    if len > 2 {
                        buf.advance(len - 2);
                    }
                }
                registration_accept_iei::T3512_VALUE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.t3512_value = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                registration_accept_iei::T3502_VALUE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.t3502_value = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                registration_accept_iei::EAP_MESSAGE => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.eap_message = Some(data);
                }
                registration_accept_iei::NEGOTIATED_DRX_PARAMETERS => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.negotiated_drx_parameters = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                registration_accept_iei::PENDING_NSSAI => {
                    // Pending NSSAI (Type 4 TLV, TS 24.501 9.11.3.37)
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
                    msg.pending_nssai = Some(data);
                }
                registration_accept_iei::NEGOTIATED_EXTENDED_DRX => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.negotiated_extended_drx = Some(value).filter(|value| !value.is_empty());
                }
                registration_accept_iei::T3324_VALUE => {
                    let Some(value) = take_tlv(buf) else { break };
                    msg.t3324_value = value.first().copied();
                }
                registration_accept_iei::UE_RADIO_CAPABILITY_ID => {
                    // UE radio capability ID (Type 4 TLV, 9.11.3.68)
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
                    msg.ue_radio_capability_id = Some(decode_ue_radio_capability_id(&data));
                }
                registration_accept_iei::SOR_TRANSPARENT_CONTAINER => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.sor_transparent_container.get_or_insert(data);
                }
                registration_accept_iei::LADN_INFORMATION => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.ladn_information = Some(data);
                }
                registration_accept_iei::NSAG_INFORMATION => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = usize::from(buf.get_u16());
                    if buf.remaining() < len {
                        break;
                    }
                    msg.nsag_information = Some(buf.copy_to_bytes(len).to_vec());
                }
                _ => skip_unknown_ie(buf),
            }
        }

        Ok(msg)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::RegistrationAccept);
        header.encode(buf);

        // 5GS registration result (mandatory)
        self.registration_result.encode(buf);

        // Optional IEs
        if let Some(ref guti) = self.guti {
            buf.put_u8(registration_accept_iei::GUTI);
            guti.encode(buf);
        }

        if let Some(ref plmns) = self.equivalent_plmns {
            buf.put_u8(registration_accept_iei::EQUIVALENT_PLMNS);
            buf.put_u8(plmns.len() as u8);
            buf.put_slice(plmns);
        }

        if let Some(ref tai_list) = self.tai_list {
            buf.put_u8(registration_accept_iei::TAI_LIST);
            buf.put_u8(tai_list.len() as u8);
            buf.put_slice(tai_list);
        }

        if let Some(ref nssai) = self.allowed_nssai {
            buf.put_u8(registration_accept_iei::ALLOWED_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        if let Some(ref nssai) = self.rejected_nssai {
            buf.put_u8(registration_accept_iei::REJECTED_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        if let Some(ref nssai) = self.configured_nssai {
            buf.put_u8(registration_accept_iei::CONFIGURED_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        if let Some(ref support) = self.network_feature_support {
            buf.put_u8(registration_accept_iei::NETWORK_FEATURE_SUPPORT);
            buf.put_u8(support.len() as u8);
            buf.put_slice(support);
        }

        if let Some(status) = self.pdu_session_status {
            buf.put_u8(registration_accept_iei::PDU_SESSION_STATUS);
            buf.put_u8(2);
            buf.put_u16_le(status);
        }

        if let Some(result) = self.pdu_session_reactivation_result {
            buf.put_u8(registration_accept_iei::PDU_SESSION_REACTIVATION_RESULT);
            buf.put_u8(2);
            buf.put_u16_le(result);
        }

        if let Some(value) = self.t3512_value {
            buf.put_u8(registration_accept_iei::T3512_VALUE);
            buf.put_u8(1);
            buf.put_u8(value);
        }

        if let Some(value) = self.t3502_value {
            buf.put_u8(registration_accept_iei::T3502_VALUE);
            buf.put_u8(1);
            buf.put_u8(value);
        }

        if let Some(ref eap) = self.eap_message {
            buf.put_u8(registration_accept_iei::EAP_MESSAGE);
            buf.put_u16(eap.len() as u16);
            buf.put_slice(eap);
        }

        if let Some(mode) = self.nssai_inclusion_mode {
            buf.put_u8((registration_accept_iei::NSSAI_INCLUSION_MODE << 4) | (mode as u8 & 0x03));
        }

        if let Some(drx) = self.negotiated_drx_parameters {
            buf.put_u8(registration_accept_iei::NEGOTIATED_DRX_PARAMETERS);
            buf.put_u8(1);
            buf.put_u8(drx);
        }

        if let Some(ref drx) = self.negotiated_extended_drx {
            buf.put_u8(registration_accept_iei::NEGOTIATED_EXTENDED_DRX);
            buf.put_u8(drx.len() as u8);
            buf.put_slice(drx);
        }

        if let Some(value) = self.t3324_value {
            buf.put_slice(&[registration_accept_iei::T3324_VALUE, 1, value]);
        }

        if let Some(ref nssai) = self.pending_nssai {
            buf.put_u8(registration_accept_iei::PENDING_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        if let Some(changed) = self.network_slicing_subscription_change {
            // Network slicing indication (Type 1, TS 24.501 9.11.3.36):
            // high nibble = IEI, octet 1 bit 1 = NSSCI.
            buf.put_u8(
                (registration_accept_iei::NETWORK_SLICING_INDICATION << 4) | (changed as u8 & 0x01),
            );
        }

        if let Some(ref mico) = self.mico_indication {
            buf.put_u8((registration_accept_iei::MICO_INDICATION << 4) | (mico.encode() & 0x0F));
        }

        if let Some(ref container) = self.sor_transparent_container {
            buf.put_u8(registration_accept_iei::SOR_TRANSPARENT_CONTAINER);
            buf.put_u16(container.len() as u16);
            buf.put_slice(container);
        }

        if let Some(ref ladn) = self.ladn_information {
            buf.put_u8(registration_accept_iei::LADN_INFORMATION);
            buf.put_u16(ladn.len() as u16);
            buf.put_slice(ladn);
        }

        // RACS (Table 8.2.7.1.1): UE radio capability ID, then its deletion
        // indication.
        if let Some(ref id) = self.ue_radio_capability_id {
            if let Some(octets) = encode_ue_radio_capability_id(id) {
                buf.put_u8(registration_accept_iei::UE_RADIO_CAPABILITY_ID);
                buf.put_u8(octets.len() as u8);
                buf.put_slice(&octets);
            }
        }
        if let Some(value) = self.ue_radio_capability_id_deletion {
            buf.put_u8(
                (registration_accept_iei::UE_RADIO_CAPABILITY_ID_DELETION << 4) | (value & 0x07),
            );
        }
        if let Some(ref groups) = self.nsag_information {
            buf.put_u8(registration_accept_iei::NSAG_INFORMATION);
            buf.put_u16(groups.len() as u16);
            buf.put_slice(groups);
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::RegistrationAccept
    }
}

// ============================================================================
// Registration Reject Message (3GPP TS 24.501 Section 8.2.8)
// ============================================================================

/// IEI values for Registration Reject optional IEs
mod registration_reject_iei {
    /// T3346 value
    pub const T3346_VALUE: u8 = 0x5F;
    /// T3502 value
    pub const T3502_VALUE: u8 = 0x16;
    /// EAP message
    pub const EAP_MESSAGE: u8 = 0x78;
    /// Rejected NSSAI
    pub const REJECTED_NSSAI: u8 = 0x69;
    /// Forbidden TAI(s) for the list of "5GS forbidden tracking areas for
    /// roaming" (TLV, TS 24.501 Table 8.2.9.1.1).
    pub const FORBIDDEN_TAIS_ROAMING: u8 = 0x1D;
    /// The IEI AMFs of 17.7.0/17.8.0 may send for it (Table 8.2.9.1.1 NOTE).
    pub const FORBIDDEN_TAIS_ROAMING_OLD: u8 = 0x3B;
    /// Forbidden TAI(s) for the list of "5GS forbidden tracking areas for
    /// regional provision of service" (TLV).
    pub const FORBIDDEN_TAIS_SERVICE: u8 = 0x1E;
    /// The IEI AMFs of 17.7.0/17.8.0 may send for it.
    pub const FORBIDDEN_TAIS_SERVICE_OLD: u8 = 0x3C;
    /// Access technology utilization control (TLV, §9.11.3.110).
    pub const ACCESS_TECH_UTILIZATION_CONTROL: u8 = 0x63;
    /// Extended 5GMM cause (TLV, 3 octets, §9.11.3.109).
    pub const EXTENDED_5GMM_CAUSE: u8 = 0x62;
}

/// Registration Reject message (network to UE)
///
/// 3GPP TS 24.501 Section 8.2.8
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RegistrationReject {
    /// 5GMM cause (mandatory, Type 3)
    pub mm_cause: Ie5gMmCause,
    /// T3346 value (optional, Type 4, IEI 0x5F)
    pub t3346_value: Option<u8>,
    /// T3502 value (optional, Type 4, IEI 0x16)
    pub t3502_value: Option<u8>,
    /// EAP message (optional, Type 6, IEI 0x78)
    pub eap_message: Option<Vec<u8>>,
    /// Rejected NSSAI (optional, Type 4, IEI 0x69)
    pub rejected_nssai: Option<Vec<u8>>,
    /// Forbidden TAI(s) for the "5GS forbidden tracking areas for roaming"
    /// list (optional, TLV, IEI 0x1D, or 0x3B from AMFs of 17.7.0/17.8.0):
    /// the value part, a 5GS TAI list (§9.11.3.9), as received (#707).
    pub forbidden_tais_roaming: Option<Vec<u8>>,
    /// Forbidden TAI(s) for the "5GS forbidden tracking areas for regional
    /// provision of service" list (optional, TLV, IEI 0x1E or 0x3C): the
    /// value part, as received.
    pub forbidden_tais_service: Option<Vec<u8>>,
    /// Access technology utilization control (optional, TLV, IEI 0x63): the
    /// value part. Kept because its presence changes the forbidden-TAI
    /// handling (TS 24.501 §5.5.1.2.5, §5.5.1.3.5).
    pub access_tech_utilization_control: Option<Vec<u8>>,
    /// Extended 5GMM cause (optional, TLV, IEI 0x62, §9.11.3.109): its value
    /// octet (#709). Sent with #15 (§8.2.9.15); see
    /// [`Self::satellite_ng_ran_not_allowed`].
    pub extended_mm_cause: Option<u8>,
}

impl RegistrationReject {
    /// Create a new Registration Reject with mandatory fields
    pub fn new(mm_cause: Ie5gMmCause) -> Self {
        Self {
            mm_cause,
            ..Default::default()
        }
    }

    /// Create a Registration Reject with a cause value
    pub fn with_cause(cause: MmCause) -> Self {
        Self::new(Ie5gMmCause::new(cause))
    }

    /// Whether the reject carries the Extended 5GMM cause "Satellite NG-RAN
    /// not allowed in PLMN": Sat-NR, bit 1 of the value octet, set
    /// (§9.11.3.109). Bits 2 to 8 are spare and not read.
    pub fn satellite_ng_ran_not_allowed(&self) -> bool {
        self.extended_mm_cause.is_some_and(|v| v & 0x01 != 0)
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        // 5GMM cause (mandatory, Type 3)
        let mm_cause = Ie5gMmCause::decode(buf)?;

        let mut msg = Self::new(mm_cause);

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            match iei {
                registration_reject_iei::T3346_VALUE => {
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
                registration_reject_iei::T3502_VALUE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len || len < 1 {
                        break;
                    }
                    msg.t3502_value = Some(buf.get_u8());
                    if len > 1 {
                        buf.advance(len - 1);
                    }
                }
                registration_reject_iei::EAP_MESSAGE => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.eap_message = Some(data);
                }
                registration_reject_iei::REJECTED_NSSAI => {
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
                    msg.rejected_nssai = Some(data);
                }
                registration_reject_iei::FORBIDDEN_TAIS_ROAMING
                | registration_reject_iei::FORBIDDEN_TAIS_ROAMING_OLD
                | registration_reject_iei::FORBIDDEN_TAIS_SERVICE
                | registration_reject_iei::FORBIDDEN_TAIS_SERVICE_OLD
                | registration_reject_iei::ACCESS_TECH_UTILIZATION_CONTROL => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut value = vec![0u8; len];
                    buf.copy_to_slice(&mut value);
                    // TS 24.501 §7.6.3: of an IE repeated where it may not be,
                    // only the first occurrence is handled.
                    let field = match iei {
                        registration_reject_iei::FORBIDDEN_TAIS_ROAMING
                        | registration_reject_iei::FORBIDDEN_TAIS_ROAMING_OLD => {
                            &mut msg.forbidden_tais_roaming
                        }
                        registration_reject_iei::ACCESS_TECH_UTILIZATION_CONTROL => {
                            &mut msg.access_tech_utilization_control
                        }
                        _ => &mut msg.forbidden_tais_service,
                    };
                    field.get_or_insert(value);
                }
                registration_reject_iei::EXTENDED_5GMM_CAUSE => {
                    buf.advance(1);
                    if buf.remaining() < 1 {
                        break;
                    }
                    let len = buf.get_u8() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    // §9.11.3.109: one value octet. With none the IE is
                    // syntactically incorrect, so not present (§7.7.1); octets
                    // past the first are skipped, as for the timer IEs above.
                    // Of a repeated IE the first counts (§7.6.3) (#709).
                    if len >= 1 {
                        let value = buf.get_u8();
                        buf.advance(len - 1);
                        msg.extended_mm_cause.get_or_insert(value);
                    }
                }
                _ => {
                    // Skip an IE this decoder does not keep, by its format
                    // (TS 24.501 §11.2.4): IEIs 0x80 and up are type 1 TV (one
                    // octet), 0x7x are TLV-E (two-octet length), the rest TLV.
                    // Treating a TLV-E (CAG information list, 0x75/0x71) as TLV
                    // used to desynchronise the walk and lose every IE after it.
                    buf.advance(1);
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
                    buf.advance(len);
                }
            }
        }

        Ok(msg)
    }

    /// Encode to bytes (including header)
    pub fn encode<B: BufMut>(&self, buf: &mut B) {
        // Header
        let header = PlainMmHeader::new(MmMessageType::RegistrationReject);
        header.encode(buf);

        // 5GMM cause (mandatory)
        self.mm_cause.encode(buf);

        // Optional IEs
        if let Some(value) = self.t3346_value {
            buf.put_u8(registration_reject_iei::T3346_VALUE);
            buf.put_u8(1);
            buf.put_u8(value);
        }

        if let Some(value) = self.t3502_value {
            buf.put_u8(registration_reject_iei::T3502_VALUE);
            buf.put_u8(1);
            buf.put_u8(value);
        }

        if let Some(ref eap) = self.eap_message {
            buf.put_u8(registration_reject_iei::EAP_MESSAGE);
            buf.put_u16(eap.len() as u16);
            buf.put_slice(eap);
        }

        if let Some(ref nssai) = self.rejected_nssai {
            buf.put_u8(registration_reject_iei::REJECTED_NSSAI);
            buf.put_u8(nssai.len() as u8);
            buf.put_slice(nssai);
        }

        for (iei, value) in [
            (
                registration_reject_iei::FORBIDDEN_TAIS_ROAMING,
                &self.forbidden_tais_roaming,
            ),
            (
                registration_reject_iei::FORBIDDEN_TAIS_SERVICE,
                &self.forbidden_tais_service,
            ),
        ] {
            if let Some(v) = value {
                buf.put_u8(iei);
                buf.put_u8(v.len() as u8);
                buf.put_slice(v);
            }
        }

        if let Some(value) = self.extended_mm_cause {
            buf.put_u8(registration_reject_iei::EXTENDED_5GMM_CAUSE);
            buf.put_u8(1);
            buf.put_u8(value);
        }

        if let Some(ref v) = self.access_tech_utilization_control {
            buf.put_u8(registration_reject_iei::ACCESS_TECH_UTILIZATION_CONTROL);
            buf.put_u8(v.len() as u8);
            buf.put_slice(v);
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::RegistrationReject
    }
}

// ============================================================================
// Registration Complete Message (3GPP TS 24.501 Section 8.2.9)
// ============================================================================

/// IEI values for Registration Complete optional IEs
mod registration_complete_iei {
    /// SOR transparent container
    pub const SOR_TRANSPARENT_CONTAINER: u8 = 0x73;
}

/// Registration Complete message (UE to network)
///
/// 3GPP TS 24.501 Section 8.2.9
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RegistrationComplete {
    /// SOR transparent container (optional, Type 6, IEI 0x73)
    pub sor_transparent_container: Option<Vec<u8>>,
}

impl RegistrationComplete {
    /// Create a new Registration Complete
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a Registration Complete with SOR transparent container
    pub fn with_sor_container(container: Vec<u8>) -> Self {
        Self {
            sor_transparent_container: Some(container),
        }
    }

    /// Decode from bytes (after header has been parsed)
    pub fn decode<B: Buf>(buf: &mut B) -> Result<Self, RegistrationError> {
        let mut msg = Self::new();

        // Parse optional IEs
        while buf.remaining() > 0 {
            let iei = buf.chunk()[0];

            match iei {
                registration_complete_iei::SOR_TRANSPARENT_CONTAINER => {
                    buf.advance(1);
                    if buf.remaining() < 2 {
                        break;
                    }
                    let len = buf.get_u16() as usize;
                    if buf.remaining() < len {
                        break;
                    }
                    let mut data = vec![0u8; len];
                    buf.copy_to_slice(&mut data);
                    msg.sor_transparent_container = Some(data);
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
        let header = PlainMmHeader::new(MmMessageType::RegistrationComplete);
        header.encode(buf);

        // Optional IEs
        if let Some(ref container) = self.sor_transparent_container {
            buf.put_u8(registration_complete_iei::SOR_TRANSPARENT_CONTAINER);
            buf.put_u16(container.len() as u16);
            buf.put_slice(container);
        }
    }

    /// Get the message type
    pub fn message_type() -> MmMessageType {
        MmMessageType::RegistrationComplete
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ies::ie1::{FollowOnRequest, RegistrationType};

    #[test]
    fn test_mobile_identity_no_identity() {
        let mi = Ie5gsMobileIdentity::no_identity();
        assert_eq!(mi.identity_type, MobileIdentityType::NoIdentity);

        let mut buf = Vec::new();
        mi.encode(&mut buf);

        let decoded = Ie5gsMobileIdentity::decode(&mut buf.as_slice()).unwrap();
        assert_eq!(decoded.identity_type, MobileIdentityType::NoIdentity);
    }

    #[test]
    fn test_5gmm_cause_encode_decode() {
        let cause = Ie5gMmCause::new(MmCause::IllegalUe);

        let mut buf = Vec::new();
        cause.encode(&mut buf);
        assert_eq!(buf, vec![3]);

        let decoded = Ie5gMmCause::decode(&mut buf.as_slice()).unwrap();
        assert_eq!(decoded.value, MmCause::IllegalUe);
    }

    #[test]
    fn test_registration_result_encode_decode() {
        let result = Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::Allowed,
            RegistrationResultValue::ThreeGppAccess,
        );

        let mut buf = Vec::new();
        result.encode(&mut buf);
        assert_eq!(buf, vec![1, 0b00001001]); // Length=1, SMS allowed (bit 3) + 3GPP access (bits 2-0)

        let decoded = Ie5gsRegistrationResult::decode(&mut buf.as_slice()).unwrap();
        assert_eq!(decoded.sms_allowed, SmsOverNasAllowed::Allowed);
        assert_eq!(decoded.result, RegistrationResultValue::ThreeGppAccess);
    }

    #[test]
    fn test_registration_request_basic() {
        let reg_type = Ie5gsRegistrationType::new(
            FollowOnRequest::NoPending,
            RegistrationType::InitialRegistration,
        );
        let ng_ksi = NasKeySetIdentifier::no_key();
        let mobile_id = Ie5gsMobileIdentity::no_identity();

        let msg = RegistrationRequest::new(reg_type, ng_ksi, mobile_id);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Verify header
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header type
        assert_eq!(buf[2], 0x41); // Message type (Registration Request)

        // Verify first octet after header: ngKSI (high) + reg type (low)
        assert_eq!(buf[3], 0x71); // ngKSI=7 (no key), reg_type=1 (initial)
    }

    #[test]
    fn test_registration_request_encode_decode() {
        let reg_type = Ie5gsRegistrationType::new(
            FollowOnRequest::Pending,
            RegistrationType::MobilityRegistrationUpdating,
        );
        let ng_ksi = NasKeySetIdentifier::new(crate::security::SecurityContextType::Native, 3);
        let mobile_id = Ie5gsMobileIdentity::new(MobileIdentityType::Suci, vec![0x01, 0x02, 0x03]);

        let mut msg = RegistrationRequest::new(reg_type, ng_ksi, mobile_id);
        msg.ue_security_capability = Some(vec![0xE0, 0xE0]); // EA0, EA1, EA2 + IA0, IA1, IA2

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) and decode
        let decoded = RegistrationRequest::decode(&mut buf[3..].as_ref()).unwrap();

        assert_eq!(
            decoded.registration_type.registration_type,
            RegistrationType::MobilityRegistrationUpdating
        );
        assert_eq!(
            decoded.registration_type.follow_on_request_pending,
            FollowOnRequest::Pending
        );
        assert_eq!(decoded.ng_ksi.ksi, 3);
        assert_eq!(
            decoded.mobile_identity.identity_type,
            MobileIdentityType::Suci
        );
        assert_eq!(decoded.ue_security_capability, Some(vec![0xE0, 0xE0]));
    }

    /// REGISTRATION REQUEST octets up to the optional IEs: registration type 1, no
    /// key, and a 5G-GUTI of 999-70.
    const REQUEST_860: [u8; 17] = [
        0x7E, 0x00, 0x41, 0x71, 0x00, 0x0B, 0xF2, 0x99, 0xF9, 0x07, 0x01, 0x00, 0x40, 0xDE, 0xAD,
        0xBE, 0xEF,
    ];

    /// TS 24.501 §9.11.3.36: the bit for the default configured NSSAI is the second one.
    #[test]
    fn the_network_slicing_indication_of_a_request_1104() {
        use crate::ies::ie1::{
            DefaultConfiguredNssaiIndication::CreatedFromDefault,
            NetworkSlicingSubscriptionChangeIndication as Change,
        };
        let plain = request_860();
        let mut octets = Vec::new();
        plain.encode(&mut octets);
        let mut with = plain.clone();
        let created = IeNetworkSlicingIndication::new(Change::default(), CreatedFromDefault);
        with.network_slicing_indication = Some(created);
        let mut more = Vec::new();
        with.encode(&mut more);
        assert_eq!(more.len(), octets.len() + 1);
        let at = more.iter().zip(&octets).position(|(a, b)| a != b);
        assert_eq!(more[at.unwrap_or(octets.len())], 0x92);
        for request in [plain, with] {
            let mut octets = Vec::new();
            request.encode(&mut octets);
            let got = RegistrationRequest::decode(&mut &octets[3..]).unwrap();
            assert_eq!(
                got.network_slicing_indication,
                request.network_slicing_indication
            );
        }
    }

    fn request_860() -> RegistrationRequest {
        RegistrationRequest::new(
            Ie5gsRegistrationType::new(
                FollowOnRequest::NoPending,
                RegistrationType::InitialRegistration,
            ),
            NasKeySetIdentifier::no_key(),
            Ie5gsMobileIdentity::new(MobileIdentityType::Guti, REQUEST_860[6..].to_vec()),
        )
    }

    /// #860: the NID, the disaster PLMN and the N5GC indication have the IEIs and
    /// the octets of TS 24.501 table 8.2.6.1.1, TS 24.502 figure 9.2.7-2 and TS
    /// 24.501 figure 9.11.3.85.1. The AMF of nextgcore has the same octets in its
    /// tests.
    #[test]
    fn the_nid_and_the_disaster_plmn_have_the_standard_octets_860() {
        let nid = [0x32, 0x06, 0xA7, 0x0B, 0x21, 0x43, 0x65, 0x07];
        let mut with_nid = request_860();
        with_nid.nid = Some("7AB01234567".to_string());

        let mut two_digits = request_860();
        two_digits.disaster_plmn = Some([0x99, 0xF9, 0x07]);

        let mut three_digits = request_860();
        three_digits.disaster_plmn = Some([0x13, 0x00, 0x14]);

        let mut n5gc = request_860();
        n5gc.n5gc_indication = true;

        for (msg, ie) in [
            (request_860(), &[][..]),
            (with_nid, &nid[..]),
            (two_digits, &[0x16, 0x03, 0x99, 0xF9, 0x07][..]),
            (three_digits, &[0x16, 0x03, 0x13, 0x00, 0x14][..]),
            (n5gc, &[0xA1][..]),
        ] {
            let wire = [&REQUEST_860[..], ie].concat();
            let mut encoded = Vec::new();
            msg.encode(&mut encoded);
            assert_eq!(encoded, wire);
            assert_eq!(RegistrationRequest::decode(&mut &wire[3..]).unwrap(), msg);
        }
    }

    /// #860: an octet `A-` is the one-octet N5GC indication, so the IE after it is
    /// read. The private 0xA6 took it for the start of a TLV.
    #[test]
    fn an_n5gc_indication_does_not_hide_the_next_ie_860() {
        for (octet, n5gc) in [(0xA0, false), (0xA1, true), (0xA6, false), (0xA7, true)] {
            let wire = [&REQUEST_860[..], &[octet, 0x2E, 0x02, 0xE0, 0xE0]].concat();
            let msg = RegistrationRequest::decode(&mut &wire[3..]).unwrap();
            assert_eq!(msg.n5gc_indication, n5gc, "{octet:02X}");
            assert_eq!(
                msg.ue_security_capability,
                Some(vec![0xE0, 0xE0]),
                "{octet:02X}"
            );
            assert_eq!((msg.nid, msg.disaster_plmn), (None, None), "{octet:02X}");
        }
    }

    /// #860: a NID or a disaster PLMN of a wrong length, or cut off, is not taken.
    #[test]
    fn a_malformed_nid_or_disaster_plmn_is_not_taken_860() {
        for ie in [
            &[0x32][..],
            &[0x32, 0x06][..],
            &[0x32, 0x06, 0xA7, 0x0B, 0x21, 0x43, 0x65][..],
            &[0x32, 0x05, 0xA7, 0x0B, 0x21, 0x43, 0x65][..],
            &[0x16, 0x03, 0x99, 0xF9][..],
            &[0x16, 0x02, 0x99, 0xF9][..],
            &[0x16, 0x04, 0x99, 0xF9, 0x07, 0x00][..],
        ] {
            let wire = [&REQUEST_860[..], ie].concat();
            let msg = RegistrationRequest::decode(&mut &wire[3..]).unwrap();
            assert_eq!((msg.nid, msg.disaster_plmn), (None, None), "{ie:02X?}");
        }
    }

    /// An unknown IE is skipped by the form that its IEI says (TS 24.007 §11.2.4).
    #[test]
    fn an_unknown_ie_is_skipped_by_its_form_860() {
        for unknown in [
            &[0xD5][..],
            &[0x3E, 0x02, 0x2E, 0x01][..],
            &[0x7F, 0x00, 0x03, 0x2E, 0x01, 0x02][..],
        ] {
            let wire = [&REQUEST_860[..], unknown, &[0x2E, 0x02, 0xE0, 0xE0]].concat();
            let msg = RegistrationRequest::decode(&mut &wire[3..]).unwrap();
            assert_eq!(
                msg.ue_security_capability,
                Some(vec![0xE0, 0xE0]),
                "{unknown:02X?}"
            );
        }
        for cut in [
            &[0x3E][..],
            &[0x7F][..],
            &[0x7F, 0x00][..],
            &[0x3E, 0x09, 0x01][..],
        ] {
            let wire = [&REQUEST_860[..], cut].concat();
            assert_eq!(
                RegistrationRequest::decode(&mut &wire[3..]).unwrap(),
                request_860(),
                "{cut:02X?}"
            );
        }
    }

    /// TS 24.502 §9.2.7: the coding of the NID, and what is not one.
    #[test]
    fn the_nid_value_is_coded_low_nibble_first_860() {
        for (nid, value) in [
            ("7AB01234567", [0xA7, 0x0B, 0x21, 0x43, 0x65, 0x07]),
            ("00000000001", [0x00, 0x00, 0x00, 0x00, 0x00, 0x01]),
            ("FFFFFFFFFFF", [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F]),
        ] {
            assert_eq!(encode_nid(nid), Some(value));
            assert_eq!(encode_nid(&nid.to_lowercase()), Some(value));
            assert_eq!(decode_nid(&value).as_deref(), Some(nid));
        }
        for wrong in ["", "SHORT", "ZZZZZZZZZZ1", "7AB012345678"] {
            assert_eq!(encode_nid(wrong), None, "{wrong}");
        }
        assert_eq!(decode_nid(&[0; 5]), None);
    }

    #[test]
    fn test_registration_request_uav_slaa_container_roundtrip() {
        // UAS (Rel-17/18, TS 24.501 §9.11.2.10): the CAA-level UAV ID rides in
        // the Service-level-AA container (IEI 0x72, TLV-E) as the Service-level
        // device ID parameter (0x10, UTF-8). Must round-trip; emit only when set.
        let reg_type = Ie5gsRegistrationType::new(
            FollowOnRequest::NoPending,
            RegistrationType::InitialRegistration,
        );
        let ng_ksi = NasKeySetIdentifier::no_key();
        let mobile_id = Ie5gsMobileIdentity::new(MobileIdentityType::Suci, vec![0x01, 0x02, 0x03]);

        // Not set: container IEI 0x72 must be absent.
        let mut msg = RegistrationRequest::new(reg_type, ng_ksi, mobile_id.clone());
        msg.ue_security_capability = Some(vec![0xE0, 0xE0]);
        let mut buf = Vec::new();
        msg.encode(&mut buf);
        assert!(!buf.contains(&0x72));

        // Set: container IEI 0x72 + 2-octet length (0x000C=12) + contents
        // [0x10, 10, "FAA-N12345"].
        let mut msg = RegistrationRequest::new(reg_type, ng_ksi, mobile_id);
        msg.ue_security_capability = Some(vec![0xE0, 0xE0]);
        msg.uav_indication = Some("FAA-N12345".to_string());
        let mut buf = Vec::new();
        msg.encode(&mut buf);
        assert!(buf.windows(5).any(|w| w == [0x72, 0x00, 12, 0x10, 10]));
        let decoded = RegistrationRequest::decode(&mut buf[3..].as_ref()).unwrap();
        assert_eq!(decoded.uav_indication.as_deref(), Some("FAA-N12345"));
    }

    #[test]
    fn test_service_level_aa_container_codec() {
        // TS 24.501 §9.11.2.10/§9.11.2.11: Service-level device ID param (0x10).
        let c = encode_service_level_aa_container("FAA-N12345");
        assert_eq!(c[0], 0x10);
        assert_eq!(c[1], 10);
        assert_eq!(&c[2..], b"FAA-N12345");
        assert_eq!(
            decode_service_level_aa_container(&c).as_deref(),
            Some("FAA-N12345")
        );
        // Empty CAA-ID (UAS-capability signalled without an ID) round-trips.
        let e = encode_service_level_aa_container("");
        assert_eq!(decode_service_level_aa_container(&e).as_deref(), Some(""));
        // An unknown leading type-4 parameter is skipped; device ID still found.
        let mixed = [0x30, 0x02, 0xAA, 0xBB, 0x10, 0x03, b'A', b'B', b'C'];
        assert_eq!(
            decode_service_level_aa_container(&mixed).as_deref(),
            Some("ABC")
        );
    }

    #[test]
    fn test_registration_accept_basic() {
        let result = Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::NotAllowed,
            RegistrationResultValue::ThreeGppAccess,
        );
        let msg = RegistrationAccept::new(result);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Verify header
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header type
        assert_eq!(buf[2], 0x42); // Message type (Registration Accept)
    }

    #[test]
    fn test_registration_accept_encode_decode() {
        let result = Ie5gsRegistrationResult::new(
            SmsOverNasAllowed::Allowed,
            RegistrationResultValue::ThreeGppAndNonThreeGppAccess,
        );
        let mut msg = RegistrationAccept::new(result);
        msg.t3512_value = Some(0x21); // Timer value
        msg.allowed_nssai = Some(vec![0x01, 0x02]); // Sample NSSAI

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) and decode
        let decoded = RegistrationAccept::decode(&mut buf[3..].as_ref()).unwrap();

        assert_eq!(
            decoded.registration_result.sms_allowed,
            SmsOverNasAllowed::Allowed
        );
        assert_eq!(
            decoded.registration_result.result,
            RegistrationResultValue::ThreeGppAndNonThreeGppAccess
        );
        assert_eq!(decoded.t3512_value, Some(0x21));
        assert_eq!(decoded.allowed_nssai, Some(vec![0x01, 0x02]));
    }

    /// The IEs of MICO mode and extended DRX (Tables 8.2.6.1.1 and 8.2.7.1.1), and the same
    /// without a value: they are optional, the rest of the message counts.
    #[test]
    fn mico_mode_and_extended_drx_3632() {
        let mut request = request_860();
        request.requested_extended_drx = Some(vec![0x05]);
        request.t3324_value = Some(0x65);
        request.requested_t3512 = Some(0x0C);
        let mut wire = Vec::new();
        request.encode(&mut wire);
        let octets = [0x6E, 1, 0x05, 0x6A, 1, 0x65];
        assert!(wire.windows(6).any(|w| w == octets), "{wire:02X?}");
        assert!(wire.ends_with(&[0x3B, 1, 0x0C]), "{wire:02X?}");
        assert_eq!(RegistrationRequest::decode(&mut &wire[3..]), Ok(request));

        let empty = [&REQUEST_860[..], &[0x6E, 0, 0x6A, 0, 0x3B, 0]].concat();
        let decoded = RegistrationRequest::decode(&mut &empty[3..]);
        assert_eq!(decoded, Ok(request_860()));

        let accept = |ies: &[u8]| {
            let wire = [&[0x7E, 0, 0x42, 1, 0x01][..], ies, &[0x15, 2, 1, 1]].concat();
            let accept = RegistrationAccept::decode(&mut &wire[3..]).expect("decodes");
            assert_eq!(accept.allowed_nssai, Some(vec![1, 1]), "the next IE");
            (accept.negotiated_extended_drx, accept.t3324_value)
        };
        let given = [0x6E, 2, 0x05, 0x0F, 0x6A, 1, 0x65];
        assert_eq!(accept(&given), (Some(vec![0x05, 0x0F]), Some(0x65)));
        assert_eq!(accept(&[0x6E, 0, 0x6A, 0]), (None, None));
    }

    /// The 5GS update type (Table 8.2.6.1.1), and one without a value.
    #[test]
    fn update_type_3865() {
        let mut request = request_860();
        request.update_type = Some(UPDATE_TYPE_SMS_REQUESTED);
        request.requested_extended_drx = Some(vec![0x05]);
        let mut wire = Vec::new();
        request.encode(&mut wire);
        assert!(wire.ends_with(&[0x53, 1, 1, 0x6E, 1, 5]), "{wire:02X?}");
        assert_eq!(RegistrationRequest::decode(&mut &wire[3..]), Ok(request));

        let empty = [&REQUEST_860[..], &[0x53, 0]].concat();
        let decoded = RegistrationRequest::decode(&mut &empty[3..]);
        assert_eq!(decoded, Ok(request_860()));
    }

    /// The UE's usage setting (Table 8.2.6.1.1), and one without a value.
    #[test]
    fn usage_setting_3866() {
        let mut request = request_860();
        request.usage_setting = Some(USAGE_SETTING_DATA_CENTRIC);
        request.update_type = Some(0);
        let mut wire = Vec::new();
        request.encode(&mut wire);
        assert!(wire.ends_with(&[0x18, 1, 1, 0x53, 1, 0]), "{wire:02X?}");
        assert_eq!(RegistrationRequest::decode(&mut &wire[3..]), Ok(request));

        let empty = [&REQUEST_860[..], &[0x18, 0]].concat();
        let decoded = RegistrationRequest::decode(&mut &empty[3..]);
        assert_eq!(decoded, Ok(request_860()));
    }

    #[test]
    fn test_registration_reject_basic() {
        let msg = RegistrationReject::with_cause(MmCause::PlmnNotAllowed);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Verify header
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header type
        assert_eq!(buf[2], 0x44); // Message type (Registration Reject)
        assert_eq!(buf[3], 11); // 5GMM cause (PLMN not allowed)
    }

    #[test]
    fn test_registration_reject_encode_decode() {
        let mut msg = RegistrationReject::with_cause(MmCause::Congestion);
        msg.t3346_value = Some(0x10);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) and decode
        let decoded = RegistrationReject::decode(&mut buf[3..].as_ref()).unwrap();

        assert_eq!(decoded.mm_cause.value, MmCause::Congestion);
        assert_eq!(decoded.t3346_value, Some(0x10));
    }

    #[test]
    fn test_registration_complete_basic() {
        let msg = RegistrationComplete::new();

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Verify header
        assert_eq!(buf[0], 0x7E); // EPD
        assert_eq!(buf[1], 0x00); // Security header type
        assert_eq!(buf[2], 0x43); // Message type (Registration Complete)
        assert_eq!(buf.len(), 3); // No optional IEs
    }

    #[test]
    fn test_registration_complete_with_sor() {
        let msg = RegistrationComplete::with_sor_container(vec![0x01, 0x02, 0x03, 0x04]);

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        // Skip header (3 bytes) and decode
        let decoded = RegistrationComplete::decode(&mut buf[3..].as_ref()).unwrap();

        assert_eq!(
            decoded.sor_transparent_container,
            Some(vec![0x01, 0x02, 0x03, 0x04])
        );
    }

    // ========================================================================
    // UE radio capability ID (RACS, issue #101, TS 24.501 §9.11.3.68)
    // ========================================================================

    /// The packing is low-nibble-first: "123456" is 0x21 0x43 0x65, not
    /// 0x12 0x34 0x56. Asserted on the octets, because a round trip alone passes
    /// against a codec that is consistently wrong in both directions.
    #[test]
    fn a_ue_radio_capability_id_packs_low_nibble_first() {
        assert_eq!(
            encode_ue_radio_capability_id("123456"),
            Some(vec![0x21, 0x43, 0x65])
        );
        assert_eq!(
            encode_ue_radio_capability_id("abcdef"),
            Some(vec![0xBA, 0xDC, 0xFE])
        );
    }

    /// An odd digit count fills the last high nibble with 1111.
    #[test]
    fn an_odd_length_ue_radio_capability_id_is_filled() {
        assert_eq!(encode_ue_radio_capability_id("123"), Some(vec![0x21, 0xF3]));
        assert_eq!(decode_ue_radio_capability_id(&[0x21, 0xF3]), "123");
    }

    /// Encode and decode are inverses over the identifier shapes TS 23.003 §29.2
    /// defines (14 and 20 digits) and the odd/short edges.
    ///
    /// No identifier ending in `f` here, for the reason
    /// `an_identifier_ending_in_f_collides_with_the_odd_length_filler` pins.
    #[test]
    fn the_ue_radio_capability_id_codec_round_trips() {
        for id in [
            "1",
            "12",
            "123",
            "f0",
            "1f23",
            // TS 23.003 §29.2: 1 + 2 + 11 network-assigned
            "01234567890123",
            // 1 + 8 + 11 manufacturer-assigned
            "01234567890123456789",
        ] {
            let octets = encode_ue_radio_capability_id(id)
                .unwrap_or_else(|| panic!("{id} must be packable"));
            assert_eq!(
                decode_ue_radio_capability_id(&octets),
                id,
                "{id} must survive the round trip"
            );
        }
    }

    /// An `f` that is not in the last high nibble is a digit, not a filler.
    #[test]
    fn an_f_that_is_not_the_last_high_nibble_is_a_digit() {
        assert_eq!(decode_ue_radio_capability_id(&[0xF1, 0x32]), "1f23");
    }

    /// **A ceiling of the IE for non-conformant identifiers.** An identifier whose
    /// *last* digit is `f` encodes to the same octets as the same identifier
    /// without it, because `1111` in the last high nibble is the odd-length end
    /// mark (TS 24.501 §9.11.3.68). For an identifier whose length TS 23.003 §29.2
    /// does not define, nothing distinguishes them, so "0f" comes back as "0".
    /// Conformant identifiers are disambiguated by their Type Field — see
    /// `a_conformant_identifier_ending_in_f_keeps_its_last_digit`.
    #[test]
    fn an_identifier_ending_in_f_collides_with_the_odd_length_filler() {
        let with_f = encode_ue_radio_capability_id("0f").expect("packable");
        let without = encode_ue_radio_capability_id("0").expect("packable");
        assert_eq!(with_f, without, "the two encode identically");
        assert_eq!(
            decode_ue_radio_capability_id(&with_f),
            "0",
            "and the end-mark reading wins on decode"
        );
    }

    /// A TS 23.003 §29.2 identifier may end in the hexadecimal digit `f` — every
    /// element is "hexadecimal digits only". Its Type Field fixes its length
    /// (14 digits network-assigned, 20 manufacturer-assigned, both even), so a
    /// final `1111` is that digit, not the odd-count end mark.
    ///
    /// Octets derived by hand from §9.11.3.68's low-nibble-first rule:
    /// "1ab0123456789f" pairs as (1,a)(b,0)(1,2)(3,4)(5,6)(7,8)(9,f) →
    /// A1 0B 21 43 65 87 F9.
    #[test]
    fn a_conformant_identifier_ending_in_f_keeps_its_last_digit() {
        let network = "1ab0123456789f";
        let octets = vec![0xA1, 0x0B, 0x21, 0x43, 0x65, 0x87, 0xF9];
        assert_eq!(encode_ue_radio_capability_id(network), Some(octets.clone()));
        assert_eq!(decode_ue_radio_capability_id(&octets), network);

        // Manufacturer-assigned: TF 0, Vendor ID 00007ED9 (IANA PEN 32473, the
        // §29.2 NOTE's own example), an RCI ending in f.
        let manufacturer = "000007ed90123456789f";
        let packed = encode_ue_radio_capability_id(manufacturer).expect("packable");
        assert_eq!(packed.len(), 10);
        assert_eq!(packed[9], 0xF9, "last octet carries digits 9 and f");
        assert_eq!(decode_ue_radio_capability_id(&packed), manufacturer);
    }

    /// The end-mark reading still applies where §29.2 does not fix the length:
    /// a spare Type Field (2..F), or a TF 0/1 identifier of another length.
    #[test]
    fn the_end_mark_still_applies_outside_the_23003_structure() {
        // TF 2 (spare): no defined length, end mark honoured.
        assert_eq!(decode_ue_radio_capability_id(&[0x22, 0xF3]), "223");
        // TF 1 in 2 octets: not the 14-digit shape, end mark honoured.
        assert_eq!(decode_ue_radio_capability_id(&[0x21, 0xF3]), "123");
        // TF 0 in 7 octets: 14 digits is TF 1's length, not TF 0's (20), so a
        // final 1111 is still the end mark.
        assert_eq!(
            decode_ue_radio_capability_id(&[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xFC]),
            "0123456789abc"
        );
    }

    /// An unpackable identifier yields `None` rather than a truncated one: a
    /// partial ID resolves to some other capability set at the UCMF.
    #[test]
    fn an_unpackable_ue_radio_capability_id_is_rejected() {
        for id in ["", "12g4", "hello", "12 34", "-1"] {
            assert_eq!(
                encode_ue_radio_capability_id(id),
                None,
                "{id:?} must not be packed"
            );
        }
    }

    /// The IE round-trips through the REGISTRATION REQUEST as IEI 0x67 + length.
    #[test]
    fn the_registration_request_carries_the_ue_radio_capability_id_ie() {
        let mut msg = RegistrationRequest::new(
            Ie5gsRegistrationType::new(
                crate::ies::ie1::FollowOnRequest::NoPending,
                crate::ies::ie1::RegistrationType::InitialRegistration,
            ),
            NasKeySetIdentifier::no_key(),
            Ie5gsMobileIdentity::no_identity(),
        );
        msg.ue_radio_capability_id = Some("123456".to_string());

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        assert!(
            buf.windows(5).any(|w| w == [0x67, 0x03, 0x21, 0x43, 0x65]),
            "IEI 0x67, length 3, then the packed digits; got {buf:02X?}"
        );
        assert_eq!(
            RegistrationRequest::decode(&mut &buf[3..])
                .expect("decode")
                .ue_radio_capability_id
                .as_deref(),
            Some("123456")
        );
    }

    /// An unpackable ID is omitted from the encoding rather than emitted broken,
    /// and the rest of the message still encodes.
    #[test]
    fn an_unpackable_ue_radio_capability_id_is_omitted_from_the_wire() {
        let mut msg = RegistrationRequest::new(
            Ie5gsRegistrationType::new(
                crate::ies::ie1::FollowOnRequest::NoPending,
                crate::ies::ie1::RegistrationType::InitialRegistration,
            ),
            NasKeySetIdentifier::no_key(),
            Ie5gsMobileIdentity::no_identity(),
        );
        msg.ue_radio_capability_id = Some("not-hex".to_string());

        let mut buf = Vec::new();
        msg.encode(&mut buf);

        assert!(RegistrationRequest::decode(&mut &buf[3..])
            .expect("the message still decodes")
            .ue_radio_capability_id
            .is_none());
    }

    // ========================================================================
    // REGISTRATION REJECT forbidden-TAI IEs (#707)
    // ========================================================================

    /// **#707**, TS 24.501 Table 8.2.9.1.1: the forbidden-TAI IEs (0x1D,
    /// 0x1E) and the access technology utilization control IE (0x63) survive
    /// a round trip. Before, decode skipped them.
    #[test]
    fn registration_reject_forbidden_tai_ies_round_trip_707() {
        let mut msg = RegistrationReject::with_cause(MmCause::NoSuitableCellsInTa);
        msg.forbidden_tais_roaming = Some(vec![0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x07]);
        msg.forbidden_tais_service = Some(vec![0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x08]);
        msg.access_tech_utilization_control = Some(vec![0x01, 0x02]);
        let mut buf = Vec::new();
        msg.encode(&mut buf);
        let decoded = RegistrationReject::decode(&mut &buf[3..]).unwrap();
        assert_eq!(decoded, msg);
    }

    /// **#707**: the pre-17.9 IEIs (Table 8.2.9.1.1 NOTE) decode into the same
    /// fields; of a repeated IE the first counts (§7.6.3); an unknown TLV-E
    /// IE (an Extended CAG information list, 0x71, longer than 255 octets)
    /// and an unknown TLV IE before them are skipped by their own length.
    #[test]
    fn registration_reject_decodes_old_ieis_repeats_and_skips_by_format_707() {
        let mut body = vec![15u8]; // 5GMM cause #15
        body.extend([0x71, 0x01, 0x2C]);
        body.extend(std::iter::repeat_n(0xAB, 300));
        body.extend([0x2C, 0x02, 0x01, 0x02]); // Disaster return wait range
        body.extend([0x3B, 7, 0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x07]);
        body.extend([0x1D, 7, 0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x09]);
        body.extend([0x3C, 7, 0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x08]);
        let decoded = RegistrationReject::decode(&mut &body[..]).unwrap();
        assert_eq!(
            decoded.forbidden_tais_roaming.as_deref(),
            Some(&[0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x07][..]),
            "the first of the repeated IE"
        );
        assert_eq!(
            decoded.forbidden_tais_service.as_deref(),
            Some(&[0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x08][..])
        );
    }

    /// **#707**, abuse cases: a forbidden-TAI IE whose length runs past the
    /// message, or that is cut after its IEI, ends the walk without a panic,
    /// and the IEs before it stay decoded. The IE's contents are checked by
    /// the UE, not here: an oversized one is kept as received.
    #[test]
    fn registration_reject_truncated_forbidden_tai_ies_707() {
        let body = [15u8, 0x16, 0x01, 0x21, 0x1D, 0x72, 0x00, 0x00];
        let decoded = RegistrationReject::decode(&mut &body[..]).unwrap();
        assert_eq!(decoded.t3502_value, Some(0x21));
        assert_eq!(decoded.forbidden_tais_roaming, None);
        let body = [15u8, 0x1E];
        let decoded = RegistrationReject::decode(&mut &body[..]).unwrap();
        assert_eq!(decoded.forbidden_tais_service, None);
        let mut body = vec![15u8, 0x1D, 0xFF];
        body.extend(std::iter::repeat_n(0x00, 255));
        let decoded = RegistrationReject::decode(&mut &body[..]).unwrap();
        assert_eq!(decoded.forbidden_tais_roaming.map(|v| v.len()), Some(255));
    }

    // ========================================================================
    // REGISTRATION REJECT Extended 5GMM cause (#709)
    // ========================================================================

    /// **#709**, TS 24.501 Table 8.2.9.1.1, §9.11.3.109: the Extended 5GMM
    /// cause (0x62, TLV, one value octet) survives a round trip, beside the
    /// IEs around it. Sat-NR is bit 1: 0x01 is "Satellite NG-RAN not allowed
    /// in PLMN", 0x00 "allowed"; the spare bits 2 to 8 are not read. Before,
    /// decode skipped the IE.
    #[test]
    fn registration_reject_extended_5gmm_cause_round_trip_709() {
        for (value, not_allowed) in [(0x01u8, true), (0x00, false), (0xFF, true), (0xFE, false)] {
            let mut msg = RegistrationReject::with_cause(MmCause::NoSuitableCellsInTa);
            msg.forbidden_tais_roaming = Some(vec![0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x07]);
            msg.extended_mm_cause = Some(value);
            msg.access_tech_utilization_control = Some(vec![0x01, 0x02]);
            let mut buf = Vec::new();
            msg.encode(&mut buf);
            assert!(
                buf.windows(3).any(|w| w == [0x62, 0x01, value]),
                "IEI 0x62, length 1, the value: {buf:02X?}"
            );
            let decoded = RegistrationReject::decode(&mut &buf[3..]).unwrap();
            assert_eq!(decoded, msg, "{value:#04x}");
            assert_eq!(
                decoded.satellite_ng_ran_not_allowed(),
                not_allowed,
                "{value:#04x}"
            );
        }
        assert!(
            !RegistrationReject::with_cause(MmCause::NoSuitableCellsInTa)
                .satellite_ng_ran_not_allowed()
        );
    }

    /// **#709**, abuse cases for the Extended 5GMM cause: an empty one is
    /// syntactically incorrect, so not present (§7.7.1), and the IEs after it
    /// still decode; octets past the first are skipped; of a repeated IE the
    /// first counts (§7.6.3); a length past the end of the message, or an IE
    /// cut after its IEI, ends the walk without a panic, the IEs before it
    /// kept.
    ///
    /// REVERT-VERIFIED (specs/evidence-709): with the last occurrence kept,
    /// this fails at "the first of a repeated IE"; with an empty IE read as a
    /// value, at "empty".
    #[test]
    fn registration_reject_malformed_extended_5gmm_cause_709() {
        let tai_ie = [0x1D, 7, 0x00, 0x00, 0xF1, 0x10, 0x00, 0x00, 0x07];
        let decode = |body: &[u8]| RegistrationReject::decode(&mut &body[..]).unwrap();

        let empty = decode(&[&[15u8, 0x62, 0x00][..], &tai_ie].concat());
        assert_eq!(empty.extended_mm_cause, None, "empty");
        assert!(
            empty.forbidden_tais_roaming.is_some(),
            "empty: the IE after"
        );

        let long = decode(&[&[15u8, 0x62, 0x03, 0x01, 0xAA, 0xBB][..], &tai_ie].concat());
        assert_eq!(
            long.extended_mm_cause,
            Some(0x01),
            "longer: the first octet"
        );
        assert!(
            long.forbidden_tais_roaming.is_some(),
            "longer: the IE after"
        );

        let repeated = decode(&[15u8, 0x62, 0x01, 0x01, 0x62, 0x01, 0x00]);
        assert_eq!(
            repeated.extended_mm_cause,
            Some(0x01),
            "the first of a repeated IE"
        );
        let repeated = decode(&[15u8, 0x62, 0x00, 0x62, 0x01, 0x01]);
        assert_eq!(
            repeated.extended_mm_cause,
            Some(0x01),
            "an empty first one is not present, so the next counts"
        );

        let past_end = decode(&[15u8, 0x16, 0x01, 0x21, 0x62, 0x05, 0x01]);
        assert_eq!(past_end.t3502_value, Some(0x21));
        assert_eq!(past_end.extended_mm_cause, None, "length past the end");
        let cut = decode(&[15u8, 0x16, 0x01, 0x21, 0x62]);
        assert_eq!(cut.t3502_value, Some(0x21));
        assert_eq!(cut.extended_mm_cause, None, "cut after the IEI");
    }
}
