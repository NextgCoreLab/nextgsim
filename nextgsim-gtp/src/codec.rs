//! GTP-U header encoding/decoding
//!
//! Implements GTP-U (GPRS Tunneling Protocol - User Plane) header encoding and decoding
//! according to 3GPP TS 29.281.
//!
//! # Extension Header Chaining
//!
//! GTP-U supports chaining multiple extension headers. Each extension header contains
//! a `next_extension_header_type` field that points to the next header in the chain.
//! The chain is terminated when `next_extension_header_type` is 0x00 (`NoMore`).
//!
//! Supported extension header types:
//! - `UdpPort` (0x40) - UDP port number
//! - `LongPdcpPduNumber` (0x82) - 18-bit PDCP PDU number
//! - `NrRanContainer` (0x84) - NR RAN container data
//! - `PduSessionContainer` (0x85) - PDU Session Container (5GC)
//! - `PdcpPduNumber` (0xC0) - 16-bit PDCP PDU number
//! - `TsnMarker` (0xE1) - 6G Time-Sensitive Networking marker
//! - `InNetworkCompute` (0xE2) - 6G In-Network Computing marker
//!
//! # PDU Session Container
//!
//! The PDU Session Container (type 0x85) is a 5GC-specific extension header that
//! carries PDU session information including `QoS` Flow Identifier (QFI), PDU type
//! (DL/UL), and additional indicators. See [`PduSessionInfo`] for details.
//!
//! # 6G Extensions
//!
//! This module includes forward-looking 6G extensions:
//! - [`TsnMarker`] - Time-Sensitive Networking markers for deterministic networking
//! - [`InNetworkComputeMarker`] - Markers for in-network computing tasks

use bytes::{Buf, BufMut, Bytes, BytesMut};
use std::net::IpAddr;
use thiserror::Error;

/// GTP-U protocol version (always 1)
pub const GTP_VERSION: u8 = 1;

/// GTP-U protocol type (1 for GTP-U, 0 for GTP')
pub const GTP_PROTOCOL_TYPE: u8 = 1;

/// Custom extension header type for TSN markers (6G experimental range)
pub const EXT_HEADER_TYPE_TSN_MARKER: u8 = 0xE1;

/// Custom extension header type for in-network compute markers (6G experimental range)
pub const EXT_HEADER_TYPE_IN_NETWORK_COMPUTE: u8 = 0xE2;

/// Recovery IE type — TV, one octet of restart counter (TS 29.281 §8.2)
pub const IE_RECOVERY: u8 = 14;

/// Tunnel Endpoint Identifier Data I IE type — TV, four octets (TS 29.281 §8.3)
pub const IE_TEID_DATA_I: u8 = 16;

/// GTP-U Peer Address IE type — TLV, 4 or 16 octets (TS 29.281 §8.4)
pub const IE_GTPU_PEER_ADDRESS: u8 = 133;

/// Extension Header Type List IE type (TS 29.281 §8.5). Its length is one octet, the
/// number of types in it, unlike that of the other TLV IEs.
pub const IE_EXT_HEADER_TYPE_LIST: u8 = 141;

/// Walk the (type, value) IEs in a GTP-U signalling message payload.
///
/// GTP-U inherits GTP v1's two IE encodings (TS 29.060 §11.1, referenced by
/// TS 29.281 §8.1): types 1..=127 are **TV** — one type octet then a value whose
/// length is fixed by the type — and types 128..=255 are **TLV**, carrying their own
/// two-octet length. Of the IEs GTP-U uses, only Recovery and Tunnel Endpoint
/// Identifier Data I are TV and so need a length recorded here; GTP-U Peer Address
/// and Private Extension are TLV and carry their own.
///
/// Iteration STOPS at the first TV type whose length this code does not know, and
/// that is deliberate: a TV IE carries no length, so an unknown one makes every
/// following octet unparseable. Guessing would silently produce IEs that were never
/// sent, which is worse than stopping short of one that was.
struct GtpuIeIter<'a> {
    rest: &'a [u8],
}

impl<'a> GtpuIeIter<'a> {
    fn new(payload: &'a [u8]) -> Self {
        Self { rest: payload }
    }

    /// Value length of a known TV IE type, or `None` if this code cannot tell.
    fn tv_len(ie_type: u8) -> Option<usize> {
        match ie_type {
            IE_RECOVERY => Some(1),
            IE_TEID_DATA_I => Some(4),
            _ => None,
        }
    }
}

impl<'a> Iterator for GtpuIeIter<'a> {
    type Item = (u8, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let (&ie_type, tail) = self.rest.split_first()?;
        if ie_type >= 128 {
            // TLV: two-octet length follows the type.
            if tail.len() < 2 {
                self.rest = &[];
                return None;
            }
            let len = u16::from_be_bytes([tail[0], tail[1]]) as usize;
            let value = tail.get(2..2 + len)?;
            self.rest = &tail[2 + len..];
            Some((ie_type, value))
        } else {
            let len = Self::tv_len(ie_type)?;
            let value = tail.get(..len)?;
            self.rest = &tail[len..];
            Some((ie_type, value))
        }
    }
}

/// GTP-U Message Types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GtpMessageType {
    /// Echo Request
    EchoRequest = 1,
    /// Echo Response
    EchoResponse = 2,
    /// Error Indication
    ErrorIndication = 26,
    /// Supported Extension Headers Notification
    SupportedExtHeadersNotification = 31,
    /// End Marker
    EndMarker = 254,
    /// G-PDU (user data)
    GPdu = 255,
}

impl GtpMessageType {
    /// Convert from u8 to `GtpMessageType`
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::EchoRequest),
            2 => Some(Self::EchoResponse),
            26 => Some(Self::ErrorIndication),
            31 => Some(Self::SupportedExtHeadersNotification),
            254 => Some(Self::EndMarker),
            255 => Some(Self::GPdu),
            _ => None,
        }
    }
}

/// Extension Header Types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExtHeaderType {
    /// No more extension headers
    NoMore = 0x00,
    /// UDP Port extension header
    UdpPort = 0x40,
    /// Long PDCP PDU Number extension header
    LongPdcpPduNumber = 0x82,
    /// NR RAN Container extension header
    NrRanContainer = 0x84,
    /// PDU Session Container extension header
    PduSessionContainer = 0x85,
    /// PDCP PDU Number extension header
    PdcpPduNumber = 0xC0,
    /// 6G TSN (Time-Sensitive Networking) marker extension header
    TsnMarker = 0xE1,
    /// 6G In-Network Compute marker extension header
    InNetworkCompute = 0xE2,
}

impl ExtHeaderType {
    /// The types that [`GtpHeader::decode`] reads
    pub const SUPPORTED: [Self; 7] = [
        Self::UdpPort,
        Self::LongPdcpPduNumber,
        Self::NrRanContainer,
        Self::PduSessionContainer,
        Self::PdcpPduNumber,
        Self::TsnMarker,
        Self::InNetworkCompute,
    ];

    /// Whether a receiver that does not know the type `value` has to discard the message
    /// (TS 29.281 §5.2.1): bit 8 is 1. Without it the header is skipped.
    #[must_use]
    pub const fn comprehension_required(value: u8) -> bool {
        value & 0x80 != 0
    }

    /// Convert from u8 to `ExtHeaderType`
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0x00 => Some(Self::NoMore),
            0x40 => Some(Self::UdpPort),
            0x82 => Some(Self::LongPdcpPduNumber),
            0x84 => Some(Self::NrRanContainer),
            0x85 => Some(Self::PduSessionContainer),
            0xC0 => Some(Self::PdcpPduNumber),
            0xE1 => Some(Self::TsnMarker),
            0xE2 => Some(Self::InNetworkCompute),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// PDU Session Container IE (A5.2 - 5GC-specific GTP-U extension header)
// ---------------------------------------------------------------------------

/// PDU Session type (DL or UL) as defined in 3GPP TS 38.415
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PduSessionType {
    /// Downlink PDU Session Information
    Dl = 0,
    /// Uplink PDU Session Information
    Ul = 1,
}

impl PduSessionType {
    /// Convert from u8 to `PduSessionType`
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Dl),
            1 => Some(Self::Ul),
            _ => None,
        }
    }
}

/// Octet 1 of both frames: the QoS Monitoring Packet flag, bit 4 of 1-8 (`0x08`).
const PSC_QMP: u8 = 0x08;
/// UL octet 1: DL Delay Ind. (§5.5.3.13), the presence of the DL Delay Result.
const PSC_UL_DL_DELAY_IND: u8 = 0x04;
/// UL octet 1: UL Delay Ind. (§5.5.3.15), the presence of the UL Delay Result.
const PSC_UL_UL_DELAY_IND: u8 = 0x02;

/// Seconds from the NTP prime epoch (1900-01-01) to the Unix epoch (RFC 5905 §6).
const NTP_UNIX_EPOCH_OFFSET_SECS: u64 = 2_208_988_800;

/// `t` in the 64-bit NTP timestamp format of RFC 5905 §6: 32 bits of seconds since
/// 1900-01-01, then 32 bits of fraction.
///
/// This is the encoding TS 38.415 §5.5.3.9-12 prescribes for every QoS monitoring
/// time stamp. The seconds field wraps at the end of NTP era 0 (2036) exactly as
/// RFC 5905 says it does, so the low 32 bits are kept rather than saturated.
pub fn ntp_timestamp(t: std::time::SystemTime) -> u64 {
    let since_unix = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = (since_unix.as_secs() + NTP_UNIX_EPOCH_OFFSET_SECS) & 0xFFFF_FFFF;
    let frac = (u64::from(since_unix.subsec_nanos()) << 32) / 1_000_000_000;
    (secs << 32) | frac
}

/// The three time stamps an NG-RAN node returns for a QoS Monitoring Packet, in
/// the UL PDU SESSION INFORMATION frame (TS 38.415 §5.5.3.10-12).
///
/// All three are RFC 5905 §6 64-bit timestamps (see [`ntp_timestamp`]). They map
/// onto TS 23.501 §5.33.3.2's T1, T2 and T3: the UPF supplies T4 itself and
/// computes the delays from the four.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QmpTimestamps {
    /// T1: the DL Sending Time Stamp the UPF put in the DL frame, repeated back.
    pub dl_sending_time_stamp_repeated: u64,
    /// T2: when the NG-RAN node received that DL frame.
    pub dl_received_time_stamp: u64,
    /// T3: when the NG-RAN node sent this UL frame.
    pub ul_sending_time_stamp: u64,
}

/// PDU Session Container Information Element
///
/// Carries 5GC-specific PDU session information inside the GTP-U
/// PDU Session Container extension header (type 0x85, TS 29.281 §5.2.2.7) as
/// defined in TS 38.415 §5.5.2.
///
/// # Downlink PDU Session Information (PDU Type 0, Figure 5.5.2.1-1)
///
/// QFI, RQI, PPP/PPI, and for a QoS Monitoring Packet (QMP = 1) the 8-octet DL
/// Sending Time Stamp. SNP/MSNP and the fields they announce are not modelled:
/// they are sent as 0 and, on receive, the fields after the DL Sending Time Stamp
/// are not read.
///
/// # Uplink PDU Session Information (PDU Type 1, Figure 5.5.2.2-1)
///
/// QFI, and for a QoS monitoring response QMP = 1 with the three time stamps of
/// [`QmpTimestamps`], plus the DL/UL Delay Results their Ind. bits announce. The
/// UL frame has no PPP/RQI/PPI: octet 2 bits 8-7 are N3/N9 Delay Ind. and New IE
/// Flag, which this node sends as 0 (it is not an I-UPF, and it sends none of the
/// New IE Flags fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PduSessionInfo {
    /// PDU type: DL (0) or UL (1)
    pub pdu_type: PduSessionType,
    /// `QoS` Flow Identifier (6 bits, 0-63)
    pub qfi: u8,
    /// Reflective `QoS` Indicator (DL only, 1 bit)
    pub rqi: bool,
    /// Paging Policy Presence (DL only, 1 bit)
    pub ppp: bool,
    /// Paging Policy Indicator (DL only, 3 bits, valid when ppp is true)
    pub ppi: u8,
    /// DL only: the DL Sending Time Stamp (§5.5.3.9). `Some` exactly when the
    /// frame is a QoS Monitoring Packet (QMP = 1, §5.5.3.8).
    pub dl_sending_time_stamp: Option<u64>,
    /// UL only: the QoS monitoring response time stamps (§5.5.3.10-12). `Some`
    /// exactly when QMP = 1.
    pub ul_qmp: Option<QmpTimestamps>,
    /// UL only: the DL Delay Result in milliseconds (§5.5.3.14). `Some` exactly
    /// when DL Delay Ind. = 1.
    pub dl_delay_result: Option<u32>,
    /// UL only: the UL Delay Result in milliseconds (§5.5.3.16). `Some` exactly
    /// when UL Delay Ind. = 1.
    pub ul_delay_result: Option<u32>,
}

impl PduSessionInfo {
    fn new(pdu_type: PduSessionType, qfi: u8) -> Self {
        Self {
            pdu_type,
            qfi: qfi & 0x3F,
            rqi: false,
            ppp: false,
            ppi: 0,
            dl_sending_time_stamp: None,
            ul_qmp: None,
            dl_delay_result: None,
            ul_delay_result: None,
        }
    }

    /// Create a downlink PDU session info
    pub fn downlink(qfi: u8) -> Self {
        Self::new(PduSessionType::Dl, qfi)
    }

    /// Create an uplink PDU session info
    pub fn uplink(qfi: u8) -> Self {
        Self::new(PduSessionType::Ul, qfi)
    }

    /// Set the Reflective `QoS` Indicator (DL only)
    pub fn with_rqi(mut self, rqi: bool) -> Self {
        self.rqi = rqi;
        self
    }

    /// Set the Paging Policy Presence and Indicator (DL only)
    pub fn with_paging_policy(mut self, ppi: u8) -> Self {
        self.ppp = true;
        self.ppi = ppi & 0x07;
        self
    }

    /// Make this DL frame a QoS Monitoring Packet carrying `ts` as its DL Sending
    /// Time Stamp (DL only, §5.5.3.8-9).
    pub fn with_dl_sending_time_stamp(mut self, ts: u64) -> Self {
        self.dl_sending_time_stamp = Some(ts);
        self
    }

    /// Make this UL frame a QoS monitoring response (UL only, §5.5.3.8, 10-12).
    pub fn with_qmp_response(mut self, ts: QmpTimestamps) -> Self {
        self.ul_qmp = Some(ts);
        self
    }

    /// Set the RAN-part DL and UL Delay Results in milliseconds (UL only,
    /// §5.5.3.13-16). `None` leaves the matching Ind. bit at 0.
    pub fn with_delay_results(mut self, dl_ms: Option<u32>, ul_ms: Option<u32>) -> Self {
        self.dl_delay_result = dl_ms;
        self.ul_delay_result = ul_ms;
        self
    }

    /// Whether the QoS Monitoring Packet flag is set (§5.5.3.8).
    pub fn qmp(&self) -> bool {
        match self.pdu_type {
            PduSessionType::Dl => self.dl_sending_time_stamp.is_some(),
            PduSessionType::Ul => self.ul_qmp.is_some(),
        }
    }

    /// Encode the PDU Session Info to bytes (content only, without ext header framing)
    ///
    /// Fields of the other direction's frame are not encoded: a DL frame never
    /// carries [`Self::ul_qmp`] or the delay results, and a UL frame never carries
    /// RQI, PPP/PPI or a DL Sending Time Stamp. Padding to the (n*4 - 2) length of
    /// §5.5.3.5 is added by the extension header framing.
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(36);
        let qmp = if self.qmp() { PSC_QMP } else { 0 };
        let pdu_type_val = (self.pdu_type as u8) << 4;

        match self.pdu_type {
            PduSessionType::Dl => {
                // Figure 5.5.2.1-1:
                //   Octet 1: PDU Type (8-5) | QMP (4) | SNP (3) | MSNP (2) | spare (1)
                //   Octet 2: PPP (8) | RQI (7) | QFI (6-1)
                //   Octet 3 (when PPP=1): PPI (8-6) | spare | BSSI | TTNBI
                //   DL Sending Time Stamp (8 octets, when QMP=1)
                buf.put_u8(pdu_type_val | qmp);
                let ppp = if self.ppp { 0x80 } else { 0 };
                let rqi = if self.rqi { 0x40 } else { 0 };
                buf.put_u8(ppp | rqi | (self.qfi & 0x3F));
                if self.ppp {
                    buf.put_u8((self.ppi & 0x07) << 5);
                }
                if let Some(ts) = self.dl_sending_time_stamp {
                    buf.put_u64(ts);
                }
            }
            PduSessionType::Ul => {
                // Figure 5.5.2.2-1:
                //   Octet 1: PDU Type (8-5) | QMP (4) | DL Delay Ind (3) | UL Delay Ind (2) | SNP (1)
                //   Octet 2: N3/N9 Delay Ind (8) | New IE Flag (7) | QFI (6-1)
                //   DL Sending Time Stamp Repeated, DL Received Time Stamp,
                //   UL Sending Time Stamp (8 octets each, when QMP=1)
                //   DL Delay Result, UL Delay Result (4 octets each, per Ind.)
                let dl_ind = if self.dl_delay_result.is_some() {
                    PSC_UL_DL_DELAY_IND
                } else {
                    0
                };
                let ul_ind = if self.ul_delay_result.is_some() {
                    PSC_UL_UL_DELAY_IND
                } else {
                    0
                };
                buf.put_u8(pdu_type_val | qmp | dl_ind | ul_ind);
                buf.put_u8(self.qfi & 0x3F);
                if let Some(ts) = self.ul_qmp {
                    buf.put_u64(ts.dl_sending_time_stamp_repeated);
                    buf.put_u64(ts.dl_received_time_stamp);
                    buf.put_u64(ts.ul_sending_time_stamp);
                }
                if let Some(ms) = self.dl_delay_result {
                    buf.put_u32(ms);
                }
                if let Some(ms) = self.ul_delay_result {
                    buf.put_u32(ms);
                }
            }
        }

        buf.freeze()
    }

    /// Decode PDU Session Info from bytes (content only, without ext header framing)
    ///
    /// Trailing octets after the last field this codec models (sequence numbers,
    /// New IE Flags fields, padding) are not read.
    ///
    /// # Errors
    ///
    /// Returns `GtpError::BufferTooShort` if the data is shorter than 2 bytes, or
    /// shorter than a field its flags announce.
    /// Returns `GtpError::InvalidExtHeaderType` if the PDU type field is invalid.
    pub fn decode(data: &[u8]) -> Result<Self, GtpError> {
        fn take<'a>(data: &'a [u8], offset: &mut usize, n: usize) -> Result<&'a [u8], GtpError> {
            let field = data
                .get(*offset..*offset + n)
                .ok_or(GtpError::BufferTooShort {
                    needed: *offset + n,
                    available: data.len(),
                })?;
            *offset += n;
            Ok(field)
        }
        fn take_u64(data: &[u8], offset: &mut usize) -> Result<u64, GtpError> {
            let f = take(data, offset, 8)?;
            Ok(u64::from_be_bytes([
                f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
            ]))
        }
        fn take_u32(data: &[u8], offset: &mut usize) -> Result<u32, GtpError> {
            let f = take(data, offset, 4)?;
            Ok(u32::from_be_bytes([f[0], f[1], f[2], f[3]]))
        }

        if data.len() < 2 {
            return Err(GtpError::BufferTooShort {
                needed: 2,
                available: data.len(),
            });
        }

        let octet1 = data[0];
        let octet2 = data[1];

        let pdu_type_val = (octet1 >> 4) & 0x0F;
        let pdu_type = PduSessionType::from_u8(pdu_type_val)
            .ok_or(GtpError::InvalidExtHeaderType(pdu_type_val))?;
        let qmp = octet1 & PSC_QMP != 0;
        let mut info = Self::new(pdu_type, octet2 & 0x3F);
        let mut offset = 2;

        match pdu_type {
            PduSessionType::Dl => {
                info.ppp = octet2 & 0x80 != 0;
                info.rqi = octet2 & 0x40 != 0;
                if info.ppp {
                    info.ppi = (take(data, &mut offset, 1)?[0] >> 5) & 0x07;
                }
                if qmp {
                    info.dl_sending_time_stamp = Some(take_u64(data, &mut offset)?);
                }
            }
            PduSessionType::Ul => {
                if qmp {
                    info.ul_qmp = Some(QmpTimestamps {
                        dl_sending_time_stamp_repeated: take_u64(data, &mut offset)?,
                        dl_received_time_stamp: take_u64(data, &mut offset)?,
                        ul_sending_time_stamp: take_u64(data, &mut offset)?,
                    });
                }
                if octet1 & PSC_UL_DL_DELAY_IND != 0 {
                    info.dl_delay_result = Some(take_u32(data, &mut offset)?);
                }
                if octet1 & PSC_UL_UL_DELAY_IND != 0 {
                    info.ul_delay_result = Some(take_u32(data, &mut offset)?);
                }
            }
        }

        Ok(info)
    }
}

// ---------------------------------------------------------------------------
// 6G Extension: TSN Marker (A5.3 - Deterministic Networking)
// ---------------------------------------------------------------------------

/// Time-Sensitive Networking (TSN) marker for 6G deterministic networking
///
/// This is a 6G-forward extension that embeds TSN scheduling information
/// into GTP-U packets, enabling deterministic latency guarantees for
/// time-critical traffic (e.g. industrial automation, XR).
///
/// Encoded as a custom GTP-U extension header (type 0xE1).
///
/// # Wire format (12 bytes content, 16 bytes total with framing)
///
/// ```text
/// +-------+-------+-------+-------+
/// |  stream_id    | sequence_num  |
/// +-------+-------+-------+-------+
/// |          timestamp            |
/// +-------+-------+-------+-------+
/// |priority| reserved (3 bytes)   |
/// +-------+-------+-------+-------+
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TsnMarker {
    /// TSN stream identifier
    pub stream_id: u16,
    /// Sequence number within the stream
    pub sequence_number: u16,
    /// Timestamp in microseconds (relative to TSN epoch)
    pub timestamp: u64,
    /// Priority level (0 = highest, 7 = lowest)
    pub priority: u8,
}

impl TsnMarker {
    /// Create a new TSN marker
    pub fn new(stream_id: u16, sequence_number: u16, timestamp: u64, priority: u8) -> Self {
        Self {
            stream_id,
            sequence_number,
            timestamp,
            priority: priority & 0x07,
        }
    }

    /// Encoded content size (without extension header length/type framing)
    pub const CONTENT_SIZE: usize = 13; // 2+2+8+1

    /// Encode TSN marker content to bytes
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(Self::CONTENT_SIZE);
        buf.put_u16(self.stream_id);
        buf.put_u16(self.sequence_number);
        buf.put_u64(self.timestamp);
        buf.put_u8(self.priority);
        buf.freeze()
    }

    /// Decode TSN marker content from bytes
    ///
    /// # Errors
    ///
    /// Returns `GtpError::BufferTooShort` if the data is shorter than 13 bytes.
    pub fn decode(data: &[u8]) -> Result<Self, GtpError> {
        if data.len() < Self::CONTENT_SIZE {
            return Err(GtpError::BufferTooShort {
                needed: Self::CONTENT_SIZE,
                available: data.len(),
            });
        }
        let stream_id = u16::from_be_bytes([data[0], data[1]]);
        let sequence_number = u16::from_be_bytes([data[2], data[3]]);
        let timestamp = u64::from_be_bytes([
            data[4], data[5], data[6], data[7], data[8], data[9], data[10], data[11],
        ]);
        let priority = data[12] & 0x07;

        Ok(Self {
            stream_id,
            sequence_number,
            timestamp,
            priority,
        })
    }
}

// ---------------------------------------------------------------------------
// 6G Extension: In-Network Compute Marker (A5.4)
// ---------------------------------------------------------------------------

/// Processing hint for in-network computing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProcessingHint {
    /// No specific processing required
    None = 0,
    /// Aggregate data with other packets
    Aggregate = 1,
    /// Apply compression
    Compress = 2,
    /// Apply filtering/sampling
    Filter = 3,
    /// Apply inference/ML model
    Inference = 4,
    /// Apply transcoding (e.g. video)
    Transcode = 5,
    /// Cache the result at this node
    Cache = 6,
}

impl ProcessingHint {
    /// Convert from u8 to `ProcessingHint`
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Aggregate),
            2 => Some(Self::Compress),
            3 => Some(Self::Filter),
            4 => Some(Self::Inference),
            5 => Some(Self::Transcode),
            6 => Some(Self::Cache),
            _ => None,
        }
    }
}

/// Data locality hint for in-network computing
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DataLocality {
    /// No locality preference
    Any = 0,
    /// Process at the edge (closest UPF)
    Edge = 1,
    /// Process at regional node
    Regional = 2,
    /// Process at core network
    Core = 3,
}

impl DataLocality {
    /// Convert from u8 to `DataLocality`
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Any),
            1 => Some(Self::Edge),
            2 => Some(Self::Regional),
            3 => Some(Self::Core),
            _ => None,
        }
    }
}

/// In-Network Compute marker for 6G in-network computing
///
/// This is a 6G-forward extension that embeds compute task metadata
/// into GTP-U packets, enabling UPFs and intermediate nodes to perform
/// in-network processing (aggregation, compression, inference, etc.).
///
/// Encoded as a custom GTP-U extension header (type 0xE2).
///
/// # Wire format (6 bytes content, 8 bytes total with framing)
///
/// ```text
/// +-------+-------+-------+-------+
/// |     compute_task_id           |
/// +-------+-------+-------+-------+
/// | locality| hint  | reserved    |
/// +-------+-------+-------+-------+
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InNetworkComputeMarker {
    /// Compute task identifier (globally unique within the slice)
    pub compute_task_id: u32,
    /// Data locality preference
    pub data_locality: DataLocality,
    /// Processing hint
    pub processing_hint: ProcessingHint,
}

impl InNetworkComputeMarker {
    /// Create a new in-network compute marker
    pub fn new(
        compute_task_id: u32,
        data_locality: DataLocality,
        processing_hint: ProcessingHint,
    ) -> Self {
        Self {
            compute_task_id,
            data_locality,
            processing_hint,
        }
    }

    /// Encoded content size (without extension header framing)
    pub const CONTENT_SIZE: usize = 6; // 4 + 1 + 1

    /// Encode in-network compute marker content to bytes
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(Self::CONTENT_SIZE);
        buf.put_u32(self.compute_task_id);
        buf.put_u8(self.data_locality as u8);
        buf.put_u8(self.processing_hint as u8);
        buf.freeze()
    }

    /// Decode in-network compute marker content from bytes
    ///
    /// # Errors
    ///
    /// Returns `GtpError::BufferTooShort` if the data is shorter than 6 bytes.
    /// Returns `GtpError::InvalidExtHeaderType` if locality or hint values are invalid.
    pub fn decode(data: &[u8]) -> Result<Self, GtpError> {
        if data.len() < Self::CONTENT_SIZE {
            return Err(GtpError::BufferTooShort {
                needed: Self::CONTENT_SIZE,
                available: data.len(),
            });
        }
        let compute_task_id = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let data_locality =
            DataLocality::from_u8(data[4]).ok_or(GtpError::InvalidExtHeaderType(data[4]))?;
        let processing_hint =
            ProcessingHint::from_u8(data[5]).ok_or(GtpError::InvalidExtHeaderType(data[5]))?;

        Ok(Self {
            compute_task_id,
            data_locality,
            processing_hint,
        })
    }
}

/// GTP-U Extension Header
///
/// Represents a single extension header in a GTP-U extension header chain.
/// Multiple extension headers can be chained together; each carries a
/// `next_extension_header_type` field during encoding/decoding.
///
/// Extension header format (per 3GPP TS 29.281):
/// - Length (1 byte): content length in 4-byte units (including length and next-type bytes)
/// - Content (variable): extension-specific data
/// - Next Extension Header Type (1 byte): type of the next header, or 0x00 for end of chain
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GtpExtHeader {
    /// UDP Port extension header
    UdpPort {
        /// UDP port number
        port: u16,
    },
    /// PDCP PDU Number extension header (16-bit)
    PdcpPduNumber {
        /// PDCP PDU number (16-bit)
        pdu_number: u16,
    },
    /// Long PDCP PDU Number extension header (18-bit)
    LongPdcpPduNumber {
        /// PDCP PDU number (18-bit, stored in lower 18 bits)
        pdu_number: u32,
    },
    /// PDU Session Container extension header (raw data)
    PduSessionContainer {
        /// PDU session information data
        data: Bytes,
    },
    /// PDU Session Container extension header (structured, 5GC)
    PduSessionContainerInfo {
        /// Structured PDU session information
        info: PduSessionInfo,
    },
    /// NR RAN Container extension header
    NrRanContainer {
        /// NR RAN container data
        data: Bytes,
    },
    /// 6G TSN (Time-Sensitive Networking) marker extension header
    TsnMarker {
        /// TSN marker data
        marker: TsnMarker,
    },
    /// 6G In-Network Compute marker extension header
    InNetworkCompute {
        /// In-network compute marker data
        marker: InNetworkComputeMarker,
    },
}

/// GTP-U codec errors
#[derive(Debug, Error)]
pub enum GtpError {
    /// Buffer too short for header
    #[error("buffer too short: need {needed} bytes, have {available}")]
    BufferTooShort {
        /// Number of bytes needed
        needed: usize,
        /// Number of bytes available
        available: usize,
    },
    /// Invalid GTP version
    #[error("invalid GTP version: {0}, expected 1")]
    InvalidVersion(u8),
    /// Invalid protocol type
    #[error("invalid protocol type: {0}, expected 1 for GTP-U")]
    InvalidProtocolType(u8),
    /// Invalid message type
    #[error("invalid message type: {0}")]
    InvalidMessageType(u8),
    /// Invalid extension header type
    #[error("invalid extension header type: {0:#x}")]
    InvalidExtHeaderType(u8),
    /// An extension header of unknown type that the receiver has to understand
    /// (TS 29.281 §5.2.1)
    #[error("unknown extension header {ext_type:#x} in {message_type:?}, comprehension required")]
    UnknownExtHeader {
        /// The type
        ext_type: u8,
        /// The message it came in
        message_type: GtpMessageType,
    },
    /// Invalid extension header length
    #[error("invalid extension header length: {0}")]
    InvalidExtHeaderLength(u8),
    /// Payload length mismatch
    #[error("payload length mismatch: header says {header_len}, actual {actual_len}")]
    PayloadLengthMismatch {
        /// Length specified in header
        header_len: usize,
        /// Actual payload length
        actual_len: usize,
    },
    /// Invalid PDU session info
    #[error("invalid PDU session info: {0}")]
    InvalidPduSessionInfo(String),
    /// Extension header chain too long
    #[error("extension header chain too long: {0} headers")]
    ExtHeaderChainTooLong(usize),
}

/// GTP-U Header
///
/// The GTP-U header is at least 8 bytes:
/// - Flags (1 byte): version, PT, E, S, PN
/// - Message Type (1 byte)
/// - Length (2 bytes)
/// - TEID (4 bytes)
///
/// Optional fields (4 bytes if any flag E/S/PN is set):
/// - Sequence Number (2 bytes)
/// - N-PDU Number (1 byte)
/// - Next Extension Header Type (1 byte)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GtpHeader {
    /// Message type
    pub message_type: GtpMessageType,
    /// Tunnel Endpoint Identifier
    pub teid: u32,
    /// Sequence number (optional)
    pub sequence_number: Option<u16>,
    /// N-PDU number (optional)
    pub n_pdu_number: Option<u8>,
    /// Extension headers (optional)
    pub extension_headers: Vec<GtpExtHeader>,
    /// Payload data
    pub payload: Bytes,
}

impl GtpHeader {
    /// Minimum GTP-U header size (without optional fields)
    pub const MIN_HEADER_SIZE: usize = 8;

    /// Maximum number of extension headers allowed in a chain
    pub const MAX_EXT_HEADER_CHAIN: usize = 16;

    /// Create a new GTP-U header with minimal fields
    pub fn new(message_type: GtpMessageType, teid: u32, payload: Bytes) -> Self {
        Self {
            message_type,
            teid,
            sequence_number: None,
            n_pdu_number: None,
            extension_headers: Vec::new(),
            payload,
        }
    }

    /// Create a G-PDU message (user data)
    pub fn g_pdu(teid: u32, payload: Bytes) -> Self {
        Self::new(GtpMessageType::GPdu, teid, payload)
    }

    /// Create an Echo Request message
    pub fn echo_request(teid: u32) -> Self {
        Self::new(GtpMessageType::EchoRequest, teid, Bytes::new())
    }

    /// Create an Echo Response message
    pub fn echo_response(teid: u32) -> Self {
        Self::new(GtpMessageType::EchoResponse, teid, Bytes::new())
    }

    /// Create a GTP-U Error Indication (TS 29.281 §7.3.1).
    ///
    /// Sent when a G-PDU arrives for a TEID with no tunnel context, so the peer can
    /// treat that tunnel as invalid and release it (TS 29.281 §4.4.2.4, TS 23.007).
    ///
    /// - The header TEID is **all zeros**: TS 29.281 §5.1 requires it for Echo
    ///   Request/Response, Error Indication and Supported Extension Headers
    ///   Notification. The offending TEID travels in the IE instead, which is why
    ///   sending it in the header as well would be wrong rather than redundant.
    /// - `teid_data_i` is the TEID from the *received* G-PDU — the one that could
    ///   not be found.
    /// - `peer` is the destination address of that G-PDU: the address of the node
    ///   that sends this Error Indication, as its peer knows it, not the address
    ///   the message goes to. Together the two IEs name the tunnel the receiver
    ///   must invalidate; the TEID alone does not, because TEIDs are only unique
    ///   per node.
    ///
    /// A sequence number is set: §5.1 has the S flag at 1 for these messages, and
    /// says the receiver ignores the value.
    pub fn error_indication(teid_data_i: u32, peer: IpAddr) -> Self {
        let mut payload = BytesMut::with_capacity(24);
        // Tunnel Endpoint Identifier Data I: TV, 4-octet value (TS 29.281 §8.3).
        payload.put_u8(IE_TEID_DATA_I);
        payload.put_u32(teid_data_i);
        // GTP-U Peer Address: TLV, 4 or 16 octets of address (TS 29.281 §8.4).
        payload.put_u8(IE_GTPU_PEER_ADDRESS);
        match peer {
            IpAddr::V4(v4) => {
                payload.put_u16(4);
                payload.put_slice(&v4.octets());
            }
            IpAddr::V6(v6) => {
                payload.put_u16(16);
                payload.put_slice(&v6.octets());
            }
        }
        Self::new(GtpMessageType::ErrorIndication, 0, payload.freeze()).with_sequence_number(0)
    }

    /// Create a Supported Extension Headers Notification (TS 29.281 §7.2.3), the answer to
    /// a G-PDU or a request with [`GtpError::UnknownExtHeader`]. The header TEID is all
    /// zeros and the S flag is set, as in an Error Indication (§5.1).
    pub fn supported_extension_headers_notification() -> Self {
        let types = ExtHeaderType::SUPPORTED;
        let mut payload = BytesMut::with_capacity(2 + types.len());
        payload.put_u8(IE_EXT_HEADER_TYPE_LIST);
        payload.put_u8(types.len() as u8);
        for ext_type in types {
            payload.put_u8(ext_type as u8);
        }
        Self::new(
            GtpMessageType::SupportedExtHeadersNotification,
            0,
            payload.freeze(),
        )
        .with_sequence_number(0)
    }

    /// Append a Recovery IE carrying `restart_counter` (TS 29.281 §8.2).
    ///
    /// Mandatory in an Echo Response (TS 29.281 Table 7.2.2-1). The value is the
    /// sender's restart counter from non-volatile storage, so a peer that sees it
    /// change knows this node restarted and can purge the affected contexts
    /// (TS 23.007). A constant is therefore not a placeholder but a defect: it
    /// makes every restart invisible.
    pub fn with_recovery(mut self, restart_counter: u8) -> Self {
        let mut payload = BytesMut::with_capacity(self.payload.len() + 2);
        payload.put_slice(&self.payload);
        payload.put_u8(IE_RECOVERY);
        payload.put_u8(restart_counter);
        self.payload = payload.freeze();
        self
    }

    /// The Tunnel Endpoint Identifier Data I carried by an Error Indication.
    ///
    /// `None` when this is not an Error Indication or the IE is absent, so a
    /// malformed message cannot be mistaken for one naming TEID 0.
    pub fn error_indication_teid(&self) -> Option<u32> {
        if self.message_type != GtpMessageType::ErrorIndication {
            return None;
        }
        for (ie_type, value) in GtpuIeIter::new(&self.payload) {
            if ie_type == IE_TEID_DATA_I && value.len() == 4 {
                return Some(u32::from_be_bytes([value[0], value[1], value[2], value[3]]));
            }
        }
        None
    }

    /// The GTP-U Peer Address carried by an Error Indication (TS 29.281 §8.4).
    pub fn error_indication_peer(&self) -> Option<IpAddr> {
        if self.message_type != GtpMessageType::ErrorIndication {
            return None;
        }
        for (ie_type, value) in GtpuIeIter::new(&self.payload) {
            if ie_type != IE_GTPU_PEER_ADDRESS {
                continue;
            }
            return match value.len() {
                4 => Some(IpAddr::from([value[0], value[1], value[2], value[3]])),
                16 => {
                    let mut octets = [0u8; 16];
                    octets.copy_from_slice(value);
                    Some(IpAddr::from(octets))
                }
                _ => None,
            };
        }
        None
    }

    /// The peer's restart counter from a Recovery IE, if one is present.
    ///
    /// Read from an Echo Response to detect that the peer restarted (TS 23.007).
    pub fn recovery_restart_counter(&self) -> Option<u8> {
        for (ie_type, value) in GtpuIeIter::new(&self.payload) {
            if ie_type == IE_RECOVERY && value.len() == 1 {
                return Some(value[0]);
            }
        }
        None
    }

    /// Set sequence number
    pub fn with_sequence_number(mut self, seq: u16) -> Self {
        self.sequence_number = Some(seq);
        self
    }

    /// Set N-PDU number
    pub fn with_n_pdu_number(mut self, n_pdu: u8) -> Self {
        self.n_pdu_number = Some(n_pdu);
        self
    }

    /// Add an extension header to the chain
    ///
    /// Extension headers are chained in order: each header's
    /// `next_extension_header_type` field will point to the following header,
    /// and the last header in the chain points to `NoMore` (0x00).
    pub fn with_extension_header(mut self, ext: GtpExtHeader) -> Self {
        self.extension_headers.push(ext);
        self
    }

    /// Add multiple extension headers to the chain at once
    ///
    /// This is a convenience method for building extension header chains.
    /// Headers are appended in the order provided.
    pub fn with_extension_headers(mut self, exts: Vec<GtpExtHeader>) -> Self {
        self.extension_headers.extend(exts);
        self
    }

    /// Add a structured PDU Session Container extension header
    pub fn with_pdu_session_info(self, info: PduSessionInfo) -> Self {
        self.with_extension_header(GtpExtHeader::PduSessionContainerInfo { info })
    }

    /// Add a TSN marker extension header
    pub fn with_tsn_marker(self, marker: TsnMarker) -> Self {
        self.with_extension_header(GtpExtHeader::TsnMarker { marker })
    }

    /// Add an in-network compute marker extension header
    pub fn with_in_network_compute(self, marker: InNetworkComputeMarker) -> Self {
        self.with_extension_header(GtpExtHeader::InNetworkCompute { marker })
    }

    /// Find the first extension header of a given type in the chain
    pub fn find_extension_header(&self, ext_type: ExtHeaderType) -> Option<&GtpExtHeader> {
        self.extension_headers
            .iter()
            .find(|ext| ext.ext_type() == ext_type)
    }

    /// Get the number of extension headers in the chain
    pub fn extension_header_count(&self) -> usize {
        self.extension_headers.len()
    }

    /// Extract the PDU Session Info from the extension header chain, if present
    pub fn pdu_session_info(&self) -> Option<&PduSessionInfo> {
        for ext in &self.extension_headers {
            if let GtpExtHeader::PduSessionContainerInfo { info } = ext {
                return Some(info);
            }
        }
        None
    }

    /// Extract the TSN marker from the extension header chain, if present
    pub fn tsn_marker(&self) -> Option<&TsnMarker> {
        for ext in &self.extension_headers {
            if let GtpExtHeader::TsnMarker { marker } = ext {
                return Some(marker);
            }
        }
        None
    }

    /// Extract the in-network compute marker from the extension header chain, if present
    pub fn in_network_compute_marker(&self) -> Option<&InNetworkComputeMarker> {
        for ext in &self.extension_headers {
            if let GtpExtHeader::InNetworkCompute { marker } = ext {
                return Some(marker);
            }
        }
        None
    }

    /// Check if optional fields are present
    fn has_optional_fields(&self) -> bool {
        self.sequence_number.is_some()
            || self.n_pdu_number.is_some()
            || !self.extension_headers.is_empty()
    }

    /// Calculate the encoded size of this header
    pub fn encoded_size(&self) -> usize {
        let mut size = Self::MIN_HEADER_SIZE;

        if self.has_optional_fields() {
            size += 4; // seq (2) + n_pdu (1) + next_ext_type (1)

            for ext in &self.extension_headers {
                size += ext.encoded_size();
            }
        }

        size + self.payload.len()
    }

    /// Encode the GTP-U header to bytes
    pub fn encode(&self) -> BytesMut {
        let mut buf = BytesMut::with_capacity(self.encoded_size());
        self.encode_to(&mut buf);
        buf
    }

    /// Encode the GTP-U header to an existing buffer
    pub fn encode_to(&self, buf: &mut BytesMut) {
        let has_ext = !self.extension_headers.is_empty();
        let has_seq = self.sequence_number.is_some();
        let has_n_pdu = self.n_pdu_number.is_some();
        let has_optional = has_ext || has_seq || has_n_pdu;

        // Build flags byte: version (3 bits) | PT (1 bit) | reserved (1 bit) | E | S | PN
        let flags: u8 = (GTP_VERSION << 5)
            | (GTP_PROTOCOL_TYPE << 4)
            | (if has_ext { 0x04 } else { 0 })
            | (if has_seq { 0x02 } else { 0 })
            | (if has_n_pdu { 0x01 } else { 0 });

        buf.put_u8(flags);
        buf.put_u8(self.message_type as u8);

        // Calculate length (everything after TEID)
        let length = self.calculate_length();
        buf.put_u16(length as u16);
        buf.put_u32(self.teid);

        if has_optional {
            buf.put_u16(self.sequence_number.unwrap_or(0));
            buf.put_u8(self.n_pdu_number.unwrap_or(0));

            // Encode extension headers
            for ext in &self.extension_headers {
                ext.encode_to(buf);
            }

            // No more extension headers
            buf.put_u8(ExtHeaderType::NoMore as u8);
        }

        buf.put_slice(&self.payload);
    }

    /// Calculate the length field value (bytes after TEID)
    fn calculate_length(&self) -> usize {
        let mut length = 0;

        if self.has_optional_fields() {
            length += 4; // seq (2) + n_pdu (1) + next_ext_type (1)

            for ext in &self.extension_headers {
                length += ext.encoded_size();
            }
        }

        length + self.payload.len()
    }

    /// Decode a GTP-U header from bytes
    ///
    /// The Length field counts the optional fields and the extension headers as
    /// part of the payload (TS 29.281 §5.1), so everything after the mandatory
    /// header is read from the `length` octets that follow it and from nothing
    /// else. Octets of `data` past them are not read.
    ///
    /// # Errors
    ///
    /// Returns a [`GtpError`] if the mandatory header is not a GTP-U one, if
    /// `data` holds fewer octets than Length says, or if the optional fields or
    /// an extension header do not fit in Length.
    pub fn decode(data: &[u8]) -> Result<Self, GtpError> {
        if data.len() < Self::MIN_HEADER_SIZE {
            return Err(GtpError::BufferTooShort {
                needed: Self::MIN_HEADER_SIZE,
                available: data.len(),
            });
        }

        let mut buf = data;

        // Parse flags
        let flags = buf.get_u8();
        let version = (flags >> 5) & 0x07;
        let protocol_type = (flags >> 4) & 0x01;
        let has_ext = (flags & 0x04) != 0;
        let has_seq = (flags & 0x02) != 0;
        let has_n_pdu = (flags & 0x01) != 0;

        if version != GTP_VERSION {
            return Err(GtpError::InvalidVersion(version));
        }

        if protocol_type != GTP_PROTOCOL_TYPE {
            return Err(GtpError::InvalidProtocolType(protocol_type));
        }

        // Parse message type
        let msg_type_raw = buf.get_u8();
        let message_type = GtpMessageType::from_u8(msg_type_raw)
            .ok_or(GtpError::InvalidMessageType(msg_type_raw))?;

        // Parse length and TEID
        let length = buf.get_u16() as usize;
        let teid = buf.get_u32();

        // Validate we have enough data
        let total_needed = Self::MIN_HEADER_SIZE + length;
        if data.len() < total_needed {
            return Err(GtpError::BufferTooShort {
                needed: total_needed,
                available: data.len(),
            });
        }

        // From here on, only the octets Length counts exist.
        let mut buf = &data[Self::MIN_HEADER_SIZE..total_needed];

        let mut sequence_number = None;
        let mut n_pdu_number = None;
        let mut extension_headers = Vec::new();

        // Parse optional fields if any flag is set
        if has_ext || has_seq || has_n_pdu {
            if buf.remaining() < 4 {
                return Err(GtpError::BufferTooShort {
                    needed: 4,
                    available: buf.remaining(),
                });
            }

            let seq = buf.get_u16();
            let n_pdu = buf.get_u8();
            let mut next_ext_type = buf.get_u8();

            if has_seq {
                sequence_number = Some(seq);
            }
            if has_n_pdu {
                n_pdu_number = Some(n_pdu);
            }

            // TS 29.281 §5.1: without the E flag the octet "shall not be interpreted"
            if !has_ext {
                next_ext_type = ExtHeaderType::NoMore as u8;
            }

            // Parse extension header chain
            let mut chain_len = 0;
            while next_ext_type != ExtHeaderType::NoMore as u8 {
                if chain_len >= Self::MAX_EXT_HEADER_CHAIN {
                    return Err(GtpError::ExtHeaderChainTooLong(chain_len));
                }
                chain_len += 1;
                if ExtHeaderType::from_u8(next_ext_type).is_none()
                    && ExtHeaderType::comprehension_required(next_ext_type)
                {
                    return Err(GtpError::UnknownExtHeader {
                        ext_type: next_ext_type,
                        message_type,
                    });
                }
                let (ext, bytes_consumed, next_type) = GtpExtHeader::decode(next_ext_type, buf)?;
                extension_headers.extend(ext);
                buf.advance(bytes_consumed);
                next_ext_type = next_type;
            }
        }

        // What is left of the Length octets is the payload
        let payload = Bytes::copy_from_slice(buf);

        Ok(Self {
            message_type,
            teid,
            sequence_number,
            n_pdu_number,
            extension_headers,
            payload,
        })
    }
}

impl GtpExtHeader {
    /// Get the extension header type identifier for this header
    pub fn ext_type(&self) -> ExtHeaderType {
        match self {
            Self::UdpPort { .. } => ExtHeaderType::UdpPort,
            Self::PdcpPduNumber { .. } => ExtHeaderType::PdcpPduNumber,
            Self::LongPdcpPduNumber { .. } => ExtHeaderType::LongPdcpPduNumber,
            Self::PduSessionContainer { .. } | Self::PduSessionContainerInfo { .. } => {
                ExtHeaderType::PduSessionContainer
            }
            Self::NrRanContainer { .. } => ExtHeaderType::NrRanContainer,
            Self::TsnMarker { .. } => ExtHeaderType::TsnMarker,
            Self::InNetworkCompute { .. } => ExtHeaderType::InNetworkCompute,
        }
    }

    /// Calculate the encoded size of this extension header
    ///
    /// The size includes the type byte (which serves as the previous header's
    /// `next_extension_header_type`), the length byte, content, and any padding
    /// needed to align to a 4-byte boundary.
    pub fn encoded_size(&self) -> usize {
        match self {
            Self::UdpPort { .. } => 4,           // type(1) + len(1) + port(2)
            Self::PdcpPduNumber { .. } => 4,     // type(1) + len(1) + pdu_num(2)
            Self::LongPdcpPduNumber { .. } => 8, // type(1) + len(1) + pdu_num(3) + padding(3)
            Self::PduSessionContainer { data } => {
                // type(1) + len(1) + data + padding to 4-byte boundary
                let content_len = data.len() + 2;
                content_len.div_ceil(4) * 4
            }
            Self::PduSessionContainerInfo { info } => {
                let encoded = info.encode();
                let content_len = encoded.len() + 2;
                content_len.div_ceil(4) * 4
            }
            Self::NrRanContainer { data } => {
                let content_len = data.len() + 2;
                content_len.div_ceil(4) * 4
            }
            Self::TsnMarker { .. } => {
                // type(1) + len(1) + content(13) + padding to 4-byte boundary
                // 13 + 2 = 15, padded to 16
                let content_len = TsnMarker::CONTENT_SIZE + 2;
                content_len.div_ceil(4) * 4
            }
            Self::InNetworkCompute { .. } => {
                // type(1) + len(1) + content(6) = 8, already 4-byte aligned
                let content_len = InNetworkComputeMarker::CONTENT_SIZE + 2;
                content_len.div_ceil(4) * 4
            }
        }
    }

    /// Encode the extension header to a buffer
    ///
    /// Writes the type byte (which the GTP-U framing uses as the previous
    /// header's `next_extension_header_type`), followed by the length in
    /// 4-byte units, content data, and padding.
    pub fn encode_to(&self, buf: &mut BytesMut) {
        match self {
            Self::UdpPort { port } => {
                buf.put_u8(ExtHeaderType::UdpPort as u8);
                buf.put_u8(1); // length in 4-byte units
                buf.put_u16(*port);
            }
            Self::PdcpPduNumber { pdu_number } => {
                buf.put_u8(ExtHeaderType::PdcpPduNumber as u8);
                buf.put_u8(1);
                buf.put_u16(*pdu_number);
            }
            Self::LongPdcpPduNumber { pdu_number } => {
                buf.put_u8(ExtHeaderType::LongPdcpPduNumber as u8);
                buf.put_u8(2); // length in 4-byte units
                               // 18-bit PDU number in 3 bytes
                buf.put_u8(((pdu_number >> 16) & 0x03) as u8);
                buf.put_u8(((pdu_number >> 8) & 0xFF) as u8);
                buf.put_u8((pdu_number & 0xFF) as u8);
                buf.put_u8(0); // padding
                buf.put_u8(0); // padding
                buf.put_u8(0); // padding
            }
            Self::PduSessionContainer { data } => {
                buf.put_u8(ExtHeaderType::PduSessionContainer as u8);
                let len_units = (data.len() + 2).div_ceil(4);
                buf.put_u8(len_units as u8);
                buf.put_slice(data);
                // Add padding to 4-byte boundary
                let padding = (4 - ((data.len() + 2) % 4)) % 4;
                for _ in 0..padding {
                    buf.put_u8(0);
                }
            }
            Self::PduSessionContainerInfo { info } => {
                let encoded = info.encode();
                buf.put_u8(ExtHeaderType::PduSessionContainer as u8);
                let len_units = (encoded.len() + 2).div_ceil(4);
                buf.put_u8(len_units as u8);
                buf.put_slice(&encoded);
                let padding = (4 - ((encoded.len() + 2) % 4)) % 4;
                for _ in 0..padding {
                    buf.put_u8(0);
                }
            }
            Self::NrRanContainer { data } => {
                buf.put_u8(ExtHeaderType::NrRanContainer as u8);
                let len_units = (data.len() + 2).div_ceil(4);
                buf.put_u8(len_units as u8);
                buf.put_slice(data);
                let padding = (4 - ((data.len() + 2) % 4)) % 4;
                for _ in 0..padding {
                    buf.put_u8(0);
                }
            }
            Self::TsnMarker { marker } => {
                let encoded = marker.encode();
                buf.put_u8(ExtHeaderType::TsnMarker as u8);
                let len_units = (encoded.len() + 2).div_ceil(4);
                buf.put_u8(len_units as u8);
                buf.put_slice(&encoded);
                let padding = (4 - ((encoded.len() + 2) % 4)) % 4;
                for _ in 0..padding {
                    buf.put_u8(0);
                }
            }
            Self::InNetworkCompute { marker } => {
                let encoded = marker.encode();
                buf.put_u8(ExtHeaderType::InNetworkCompute as u8);
                let len_units = (encoded.len() + 2).div_ceil(4);
                buf.put_u8(len_units as u8);
                buf.put_slice(&encoded);
                let padding = (4 - ((encoded.len() + 2) % 4)) % 4;
                for _ in 0..padding {
                    buf.put_u8(0);
                }
            }
        }
    }

    /// Decode an extension header from bytes
    ///
    /// Decodes a single extension header from the chain. The `ext_type` parameter
    /// is the `next_extension_header_type` value from the previous header or
    /// the optional fields area.
    ///
    /// Returns (header, `bytes_consumed`, `next_ext_type`) where `next_ext_type`
    /// is the type of the next header in the chain (0x00 = end of chain). The header is
    /// `None` when its type is unknown: only its length is read then.
    fn decode(ext_type: u8, data: &[u8]) -> Result<(Option<Self>, usize, u8), GtpError> {
        if data.is_empty() {
            return Err(GtpError::BufferTooShort {
                needed: 1,
                available: 0,
            });
        }

        let len_units = data[0] as usize;
        if len_units == 0 {
            return Err(GtpError::InvalidExtHeaderLength(0));
        }

        let total_len = len_units * 4;
        if data.len() < total_len {
            return Err(GtpError::BufferTooShort {
                needed: total_len,
                available: data.len(),
            });
        }

        let next_ext_type = data[total_len - 1];

        let ext = match ext_type {
            0x40 => {
                // UDP Port
                if len_units != 1 {
                    return Err(GtpError::InvalidExtHeaderLength(len_units as u8));
                }
                let port = u16::from_be_bytes([data[1], data[2]]);
                Self::UdpPort { port }
            }
            0xC0 => {
                // PDCP PDU Number
                if len_units != 1 {
                    return Err(GtpError::InvalidExtHeaderLength(len_units as u8));
                }
                let pdu_number = u16::from_be_bytes([data[1], data[2]]);
                Self::PdcpPduNumber { pdu_number }
            }
            0x82 => {
                // Long PDCP PDU Number
                if len_units != 2 {
                    return Err(GtpError::InvalidExtHeaderLength(len_units as u8));
                }
                let pdu_number =
                    ((data[1] as u32 & 0x03) << 16) | ((data[2] as u32) << 8) | (data[3] as u32);
                Self::LongPdcpPduNumber { pdu_number }
            }
            0x85 => {
                // PDU Session Container - try structured decode first
                let content_len = total_len - 2; // minus len byte and next_ext_type byte
                let content = &data[1..1 + content_len];
                match PduSessionInfo::decode(content) {
                    Ok(info) => Self::PduSessionContainerInfo { info },
                    Err(_) => {
                        // Fall back to raw data
                        Self::PduSessionContainer {
                            data: Bytes::copy_from_slice(content),
                        }
                    }
                }
            }
            0x84 => {
                // NR RAN Container
                let content_len = total_len - 2;
                let content = Bytes::copy_from_slice(&data[1..1 + content_len]);
                Self::NrRanContainer { data: content }
            }
            0xE1 => {
                // TSN Marker (6G extension)
                let content_len = total_len - 2;
                let content = &data[1..1 + content_len];
                let marker = TsnMarker::decode(content)?;
                Self::TsnMarker { marker }
            }
            0xE2 => {
                // In-Network Compute Marker (6G extension)
                let content_len = total_len - 2;
                let content = &data[1..1 + content_len];
                let marker = InNetworkComputeMarker::decode(content)?;
                Self::InNetworkCompute { marker }
            }
            _ => return Ok((None, total_len, next_ext_type)),
        };

        Ok((Some(ext), total_len, next_ext_type))
    }
}

// ---------------------------------------------------------------------------
// Extension Header Chain builder (A5.1)
// ---------------------------------------------------------------------------

/// Builder for constructing GTP-U extension header chains
///
/// Provides a fluent API for building ordered chains of extension headers.
/// The chain is validated before being applied to a GTP-U header.
///
/// # Example
///
/// ```
/// use nextgsim_gtp::codec::*;
///
/// let chain = ExtHeaderChain::new()
///     .push(GtpExtHeader::UdpPort { port: 2152 })
///     .push(GtpExtHeader::PdcpPduNumber { pdu_number: 0x1234 });
///
/// assert_eq!(chain.len(), 2);
/// assert!(chain.contains(ExtHeaderType::UdpPort));
/// ```
#[derive(Debug, Clone, Default)]
pub struct ExtHeaderChain {
    headers: Vec<GtpExtHeader>,
}

impl ExtHeaderChain {
    /// Create a new empty extension header chain
    pub fn new() -> Self {
        Self {
            headers: Vec::new(),
        }
    }

    /// Add an extension header to the end of the chain
    pub fn push(mut self, ext: GtpExtHeader) -> Self {
        self.headers.push(ext);
        self
    }

    /// Add a PDU Session Container with structured info
    pub fn push_pdu_session_info(self, info: PduSessionInfo) -> Self {
        self.push(GtpExtHeader::PduSessionContainerInfo { info })
    }

    /// Add a TSN marker
    pub fn push_tsn_marker(self, marker: TsnMarker) -> Self {
        self.push(GtpExtHeader::TsnMarker { marker })
    }

    /// Add an in-network compute marker
    pub fn push_in_network_compute(self, marker: InNetworkComputeMarker) -> Self {
        self.push(GtpExtHeader::InNetworkCompute { marker })
    }

    /// Get the number of headers in the chain
    pub fn len(&self) -> usize {
        self.headers.len()
    }

    /// Check if the chain is empty
    pub fn is_empty(&self) -> bool {
        self.headers.is_empty()
    }

    /// Check if the chain contains a header of the given type
    pub fn contains(&self, ext_type: ExtHeaderType) -> bool {
        self.headers.iter().any(|h| h.ext_type() == ext_type)
    }

    /// Find the first header of the given type
    pub fn find(&self, ext_type: ExtHeaderType) -> Option<&GtpExtHeader> {
        self.headers.iter().find(|h| h.ext_type() == ext_type)
    }

    /// Get an iterator over the headers in the chain
    pub fn iter(&self) -> std::slice::Iter<'_, GtpExtHeader> {
        self.headers.iter()
    }

    /// Convert the chain into a vector of extension headers
    pub fn into_headers(self) -> Vec<GtpExtHeader> {
        self.headers
    }

    /// Validate the chain length
    ///
    /// # Errors
    ///
    /// Returns `GtpError::ExtHeaderChainTooLong` if the chain exceeds
    /// `GtpHeader::MAX_EXT_HEADER_CHAIN` headers.
    pub fn validate(&self) -> Result<(), GtpError> {
        if self.headers.len() > GtpHeader::MAX_EXT_HEADER_CHAIN {
            return Err(GtpError::ExtHeaderChainTooLong(self.headers.len()));
        }
        Ok(())
    }

    /// Apply this chain to a GTP-U header, replacing any existing extension headers
    ///
    /// # Errors
    ///
    /// Returns `GtpError::ExtHeaderChainTooLong` if the chain exceeds the maximum length.
    pub fn apply_to(self, mut header: GtpHeader) -> Result<GtpHeader, GtpError> {
        self.validate()?;
        header.extension_headers = self.headers;
        Ok(header)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_decode_minimal_header() {
        let header = GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"hello"));

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.message_type, GtpMessageType::GPdu);
        assert_eq!(decoded.teid, 0x12345678);
        assert_eq!(decoded.sequence_number, None);
        assert_eq!(decoded.n_pdu_number, None);
        assert!(decoded.extension_headers.is_empty());
        assert_eq!(decoded.payload, Bytes::from_static(b"hello"));
    }

    #[test]
    fn test_encode_decode_with_sequence_number() {
        let header =
            GtpHeader::g_pdu(0xABCDEF01, Bytes::from_static(b"test")).with_sequence_number(0x1234);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.sequence_number, Some(0x1234));
        assert_eq!(decoded.n_pdu_number, None);
        assert_eq!(decoded.payload, Bytes::from_static(b"test"));
    }

    #[test]
    fn test_encode_decode_with_n_pdu_number() {
        let header = GtpHeader::g_pdu(0x11223344, Bytes::new()).with_n_pdu_number(0x42);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.n_pdu_number, Some(0x42));
    }

    #[test]
    fn test_encode_decode_with_all_optional_fields() {
        let header = GtpHeader::g_pdu(0xDEADBEEF, Bytes::from_static(b"payload"))
            .with_sequence_number(0x5678)
            .with_n_pdu_number(0xAB);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.teid, 0xDEADBEEF);
        assert_eq!(decoded.sequence_number, Some(0x5678));
        assert_eq!(decoded.n_pdu_number, Some(0xAB));
        assert_eq!(decoded.payload, Bytes::from_static(b"payload"));
    }

    #[test]
    fn test_encode_decode_echo_request() {
        let header = GtpHeader::echo_request(0x00000001);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.message_type, GtpMessageType::EchoRequest);
        assert_eq!(decoded.teid, 0x00000001);
        assert!(decoded.payload.is_empty());
    }

    #[test]
    fn test_encode_decode_echo_response() {
        let header = GtpHeader::echo_response(0x00000002);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.message_type, GtpMessageType::EchoResponse);
        assert_eq!(decoded.teid, 0x00000002);
    }

    #[test]
    fn test_encode_decode_with_udp_port_ext_header() {
        let header = GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"data"))
            .with_extension_header(GtpExtHeader::UdpPort { port: 2152 });

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        match &decoded.extension_headers[0] {
            GtpExtHeader::UdpPort { port } => assert_eq!(*port, 2152),
            _ => panic!("Expected UdpPort extension header"),
        }
    }

    #[test]
    fn test_encode_decode_with_pdcp_pdu_number_ext_header() {
        let header = GtpHeader::g_pdu(0x12345678, Bytes::new())
            .with_extension_header(GtpExtHeader::PdcpPduNumber { pdu_number: 0x1234 });

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        match &decoded.extension_headers[0] {
            GtpExtHeader::PdcpPduNumber { pdu_number } => assert_eq!(*pdu_number, 0x1234),
            _ => panic!("Expected PdcpPduNumber extension header"),
        }
    }

    #[test]
    fn test_encode_decode_with_long_pdcp_pdu_number_ext_header() {
        let header = GtpHeader::g_pdu(0x12345678, Bytes::new()).with_extension_header(
            GtpExtHeader::LongPdcpPduNumber {
                pdu_number: 0x3FFFF,
            },
        );

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        match &decoded.extension_headers[0] {
            GtpExtHeader::LongPdcpPduNumber { pdu_number } => assert_eq!(*pdu_number, 0x3FFFF),
            _ => panic!("Expected LongPdcpPduNumber extension header"),
        }
    }

    #[test]
    fn test_encode_decode_with_pdu_session_container() {
        let container_data = Bytes::from_static(&[0x00, 0x01, 0x02, 0x03]);
        let header = GtpHeader::g_pdu(0x12345678, Bytes::new()).with_extension_header(
            GtpExtHeader::PduSessionContainer {
                data: container_data.clone(),
            },
        );

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        // The decoder will attempt structured decode first; if the raw bytes
        // happen to parse as valid PduSessionInfo, we get PduSessionContainerInfo.
        // Otherwise we get raw PduSessionContainer.
        match &decoded.extension_headers[0] {
            GtpExtHeader::PduSessionContainer { data } => {
                // Data includes padding, so check prefix
                assert!(data.starts_with(&container_data));
            }
            GtpExtHeader::PduSessionContainerInfo { info } => {
                // Structured decode succeeded - this is valid behavior
                assert_eq!(info.pdu_type, PduSessionType::Dl);
            }
            other => {
                panic!("Expected PduSessionContainer or PduSessionContainerInfo, got {other:?}")
            }
        }
    }

    #[test]
    fn test_encode_decode_with_multiple_ext_headers() {
        let header = GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"test"))
            .with_sequence_number(0x0001)
            .with_extension_header(GtpExtHeader::UdpPort { port: 2152 })
            .with_extension_header(GtpExtHeader::PdcpPduNumber { pdu_number: 0x5678 });

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.sequence_number, Some(0x0001));
        assert_eq!(decoded.extension_headers.len(), 2);
    }

    #[test]
    fn test_decode_invalid_version() {
        // Create a buffer with invalid version (0)
        let data = [0x00, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let result = GtpHeader::decode(&data);
        assert!(matches!(result, Err(GtpError::InvalidVersion(0))));
    }

    #[test]
    fn test_decode_invalid_protocol_type() {
        // Create a buffer with invalid protocol type (0 = GTP')
        let data = [0x20, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let result = GtpHeader::decode(&data);
        assert!(matches!(result, Err(GtpError::InvalidProtocolType(0))));
    }

    #[test]
    fn test_decode_buffer_too_short() {
        let data = [0x30, 0xFF, 0x00];
        let result = GtpHeader::decode(&data);
        assert!(matches!(result, Err(GtpError::BufferTooShort { .. })));
    }

    /// A G-PDU with the given flags and Length, followed by `rest`.
    fn raw_g_pdu(flags: u8, length: u16, rest: &[u8]) -> Vec<u8> {
        let mut b = vec![flags, GtpMessageType::GPdu as u8];
        b.extend_from_slice(&length.to_be_bytes());
        b.extend_from_slice(&0x2000u32.to_be_bytes());
        b.extend_from_slice(rest);
        b
    }

    /// TS 29.281 §5.1: Length counts the optional fields. One that does not
    /// cover them is refused, whichever of E, S and PN announces them.
    #[test]
    fn a_length_that_does_not_cover_the_optional_fields_is_an_error() {
        for flags in 0x31..=0x37 {
            for length in 0..4u16 {
                let data = raw_g_pdu(flags, length, &[0; 16]);
                assert!(
                    matches!(
                        GtpHeader::decode(&data),
                        Err(GtpError::BufferTooShort { needed: 4, available })
                            if available == usize::from(length)
                    ),
                    "flags {flags:#x}, length {length}"
                );
            }
            // Exactly the optional fields is a G-PDU with no payload.
            let decoded = GtpHeader::decode(&raw_g_pdu(flags, 4, &[0; 16])).unwrap();
            assert!(decoded.payload.is_empty(), "flags {flags:#x}");
        }
    }

    /// The same for an extension header, the first of a chain or a later one.
    #[test]
    fn a_length_that_does_not_cover_an_extension_header_is_an_error() {
        // Optional fields announcing a PDU Session Container, the container
        // (4 octets) announcing a UDP Port header, that header (4 octets).
        let rest = [
            0, 0, 0, 0x85, 1, 0x00, 0x09, 0x40, 1, 0x08, 0x68, 0, b'd', b'a', b't', b'a',
        ];
        for length in 4..12u16 {
            let result = GtpHeader::decode(&raw_g_pdu(0x34, length, &rest));
            assert!(
                matches!(result, Err(GtpError::BufferTooShort { .. })),
                "length {length}: {result:?}"
            );
        }
        for length in 12..=16u16 {
            let decoded = GtpHeader::decode(&raw_g_pdu(0x34, length, &rest)).unwrap();
            assert_eq!(decoded.extension_header_count(), 2);
            assert_eq!(decoded.payload, rest[12..usize::from(length)]);
        }
    }

    /// Octets after the ones Length counts belong to no field of the message.
    #[test]
    fn octets_past_the_length_are_not_read() {
        let mut data = GtpHeader::g_pdu(0x2000, Bytes::from_static(b"data"))
            .with_sequence_number(7)
            .with_pdu_session_info(PduSessionInfo::downlink(9))
            .encode()
            .to_vec();
        let expected = GtpHeader::decode(&data).unwrap();
        data.extend_from_slice(&[0xAA; 32]);
        assert_eq!(GtpHeader::decode(&data).unwrap(), expected);
    }

    /// No input makes a decoder the N3 socket reaches panic. The inputs come
    /// from a fixed seed, so a failure repeats.
    #[test]
    fn random_input_never_panics_a_decoder() {
        // xorshift64
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let types = [1u8, 2, 26, 31, 254, 255];
        let exts = [0x00u8, 0x40, 0x82, 0x84, 0x85, 0xC0, 0xE1, 0xE2];
        let (mut decoded, mut refused) = (0u32, 0u32);
        for round in 0..200_000u32 {
            let len = (next() % 80) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            // Three rounds in four, if long enough, get a valid mandatory header
            // and a Length the input can hold, so they pass the first checks.
            if round % 4 != 0 && len >= 12 {
                data[0] = 0x30 | (next() % 8) as u8;
                data[1] = types[(next() % 6) as usize];
                let length = (next() % (len as u64 - 7)) as u16;
                data[2..4].copy_from_slice(&length.to_be_bytes());
                data[11] = exts[(next() % 8) as usize];
                if len > 12 {
                    data[12] = (next() % 5) as u8;
                }
            }
            match GtpHeader::decode(&data) {
                Ok(h) => {
                    decoded += 1;
                    assert!(h.payload.len() <= len - GtpHeader::MIN_HEADER_SIZE);
                    let _ = h.error_indication_teid();
                    let _ = h.error_indication_peer();
                    let _ = h.recovery_restart_counter();
                }
                Err(_) => refused += 1,
            }
            let _ = PduSessionInfo::decode(&data);
            let _ = TsnMarker::decode(&data);
            let _ = InNetworkComputeMarker::decode(&data);
            let _ = GtpuIeIter::new(&data).count();
        }
        // Both outcomes are common, or the inputs test little.
        assert!(decoded > 10_000, "{decoded} decoded");
        assert!(refused > 10_000, "{refused} refused");
    }

    #[test]
    fn test_header_size_calculation() {
        // Minimal header
        let header = GtpHeader::g_pdu(0, Bytes::new());
        assert_eq!(header.encoded_size(), 8);

        // With sequence number
        let header = GtpHeader::g_pdu(0, Bytes::new()).with_sequence_number(0);
        assert_eq!(header.encoded_size(), 12);

        // With payload
        let header = GtpHeader::g_pdu(0, Bytes::from_static(b"hello"));
        assert_eq!(header.encoded_size(), 13); // 8 + 5
    }

    #[test]
    fn test_message_type_conversion() {
        assert_eq!(
            GtpMessageType::from_u8(1),
            Some(GtpMessageType::EchoRequest)
        );
        assert_eq!(
            GtpMessageType::from_u8(2),
            Some(GtpMessageType::EchoResponse)
        );
        assert_eq!(
            GtpMessageType::from_u8(26),
            Some(GtpMessageType::ErrorIndication)
        );
        assert_eq!(
            GtpMessageType::from_u8(31),
            Some(GtpMessageType::SupportedExtHeadersNotification)
        );
        assert_eq!(
            GtpMessageType::from_u8(254),
            Some(GtpMessageType::EndMarker)
        );
        assert_eq!(GtpMessageType::from_u8(255), Some(GtpMessageType::GPdu));
        assert_eq!(GtpMessageType::from_u8(100), None);
    }

    #[test]
    fn test_large_payload() {
        let payload = Bytes::from(vec![0xAB; 1500]); // MTU-sized payload
        let header = GtpHeader::g_pdu(0x12345678, payload.clone());

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.payload.len(), 1500);
        assert_eq!(decoded.payload, payload);
    }

    // =======================================================================
    // A5.1: Extension Header Chaining tests
    // =======================================================================

    #[test]
    fn test_extension_header_chain_three_headers() {
        let header = GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"data"))
            .with_sequence_number(1)
            .with_extension_header(GtpExtHeader::UdpPort { port: 2152 })
            .with_extension_header(GtpExtHeader::PdcpPduNumber { pdu_number: 0x5678 })
            .with_extension_header(GtpExtHeader::LongPdcpPduNumber {
                pdu_number: 0x1FFFF,
            });

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_header_count(), 3);
        assert_eq!(decoded.sequence_number, Some(1));

        match &decoded.extension_headers[0] {
            GtpExtHeader::UdpPort { port } => assert_eq!(*port, 2152),
            other => panic!("Expected UdpPort, got {other:?}"),
        }
        match &decoded.extension_headers[1] {
            GtpExtHeader::PdcpPduNumber { pdu_number } => assert_eq!(*pdu_number, 0x5678),
            other => panic!("Expected PdcpPduNumber, got {other:?}"),
        }
        match &decoded.extension_headers[2] {
            GtpExtHeader::LongPdcpPduNumber { pdu_number } => assert_eq!(*pdu_number, 0x1FFFF),
            other => panic!("Expected LongPdcpPduNumber, got {other:?}"),
        }

        assert_eq!(decoded.payload, Bytes::from_static(b"data"));
    }

    #[test]
    fn test_ext_header_chain_builder() {
        let chain = ExtHeaderChain::new()
            .push(GtpExtHeader::UdpPort { port: 2152 })
            .push(GtpExtHeader::PdcpPduNumber { pdu_number: 0x1234 });

        assert_eq!(chain.len(), 2);
        assert!(!chain.is_empty());
        assert!(chain.contains(ExtHeaderType::UdpPort));
        assert!(chain.contains(ExtHeaderType::PdcpPduNumber));
        assert!(!chain.contains(ExtHeaderType::TsnMarker));

        let header = chain
            .apply_to(GtpHeader::g_pdu(0x1000, Bytes::new()))
            .unwrap();
        assert_eq!(header.extension_headers.len(), 2);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();
        assert_eq!(decoded.extension_headers.len(), 2);
    }

    #[test]
    fn test_ext_header_chain_with_multiple_extension_headers() {
        let header = GtpHeader::g_pdu(0xAABBCCDD, Bytes::from_static(b"chain_test"))
            .with_extension_headers(vec![
                GtpExtHeader::UdpPort { port: 8080 },
                GtpExtHeader::PdcpPduNumber { pdu_number: 42 },
            ]);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 2);
        assert_eq!(decoded.payload, Bytes::from_static(b"chain_test"));
    }

    #[test]
    fn test_find_extension_header() {
        let header = GtpHeader::g_pdu(0x1000, Bytes::new())
            .with_extension_header(GtpExtHeader::UdpPort { port: 2152 })
            .with_extension_header(GtpExtHeader::PdcpPduNumber { pdu_number: 0x5678 });

        let found = header.find_extension_header(ExtHeaderType::UdpPort);
        assert!(found.is_some());
        match found.unwrap() {
            GtpExtHeader::UdpPort { port } => assert_eq!(*port, 2152),
            other => panic!("Expected UdpPort, got {other:?}"),
        }

        assert!(header
            .find_extension_header(ExtHeaderType::TsnMarker)
            .is_none());
    }

    #[test]
    fn test_ext_header_type_method() {
        assert_eq!(
            GtpExtHeader::UdpPort { port: 0 }.ext_type(),
            ExtHeaderType::UdpPort
        );
        assert_eq!(
            GtpExtHeader::PdcpPduNumber { pdu_number: 0 }.ext_type(),
            ExtHeaderType::PdcpPduNumber
        );
        assert_eq!(
            GtpExtHeader::TsnMarker {
                marker: TsnMarker::new(0, 0, 0, 0)
            }
            .ext_type(),
            ExtHeaderType::TsnMarker
        );
        assert_eq!(
            GtpExtHeader::InNetworkCompute {
                marker: InNetworkComputeMarker::new(0, DataLocality::Any, ProcessingHint::None)
            }
            .ext_type(),
            ExtHeaderType::InNetworkCompute
        );
    }

    // =======================================================================
    // A5.2: PDU Session Container IE tests
    // =======================================================================

    #[test]
    fn test_pdu_session_info_dl_encode_decode() {
        let info = PduSessionInfo::downlink(42)
            .with_rqi(true)
            .with_paging_policy(3);

        let encoded = info.encode();
        let decoded = PduSessionInfo::decode(&encoded).unwrap();

        assert_eq!(decoded.pdu_type, PduSessionType::Dl);
        assert_eq!(decoded.qfi, 42);
        assert!(decoded.rqi);
        assert!(decoded.ppp);
        assert_eq!(decoded.ppi, 3);
        assert!(decoded.dl_sending_time_stamp.is_none());
    }

    #[test]
    fn test_pdu_session_info_wire_layout_golden() {
        // TS 38.415 §5.5.2.1: DL, QFI=5, no RQI/PPP -> octet1 = 0x00 (PDU Type
        // DL = 0), octet2 = 0x05 (QFI contiguous in bits 6-1). 2 octets only.
        let bytes = PduSessionInfo::downlink(5).encode();
        assert_eq!(&bytes[..], &[0x00, 0x05]);
        // With RQI set: octet2 = RQI(bit7=0x40) | QFI(5) = 0x45.
        let bytes = PduSessionInfo::downlink(5).with_rqi(true).encode();
        assert_eq!(&bytes[..], &[0x00, 0x45]);
        // With PPP+PPI: octet2 = PPP(bit8=0x80) | QFI(5) = 0x85; octet3 carries
        // the PPI in its top three bits (Figure 5.5.2.1-1: PPI | Spare | BSSI |
        // TTNBI), so PPI 2 is 0b010_00000 = 0x40.
        let bytes = PduSessionInfo::downlink(5).with_paging_policy(2).encode();
        assert_eq!(&bytes[..], &[0x00, 0x85, 0x40]);
    }

    /// A PPI octet from a spec-conformant UPF (PPI in bits 8-6, BSSI/TTNBI low)
    /// decodes to its PPI, and the low bits do not leak into it.
    #[test]
    fn a_dl_ppi_is_read_from_the_top_three_bits_of_octet_3() {
        // PPI 5 (0b101 << 5 = 0xA0) with BSSI and TTNBI set (0x03).
        let decoded = PduSessionInfo::decode(&[0x00, 0x89, 0xA3]).unwrap();
        assert!(decoded.ppp);
        assert_eq!(decoded.ppi, 5);
        assert_eq!(decoded.qfi, 9);
    }

    /// Figure 5.5.2.1-1: a DL QoS Monitoring Packet sets QMP (octet 1 bit 4) and
    /// carries the 8-octet DL Sending Time Stamp straight after octet 2 (or after
    /// octet 3 when PPP=1).
    #[test]
    fn a_dl_qmp_frame_carries_the_8_octet_dl_sending_time_stamp() {
        let t1 = 0xE8F0_1234_8000_0000u64;
        let bytes = PduSessionInfo::downlink(9)
            .with_dl_sending_time_stamp(t1)
            .encode();
        assert_eq!(
            &bytes[..],
            &[0x08, 0x09, 0xE8, 0xF0, 0x12, 0x34, 0x80, 0x00, 0x00, 0x00]
        );
        let decoded = PduSessionInfo::decode(&bytes).unwrap();
        assert!(decoded.qmp());
        assert_eq!(decoded.dl_sending_time_stamp, Some(t1));

        // With PPP=1 the time stamp follows octet 3.
        let bytes = [
            0x08, 0x89, 0x40, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        ];
        let decoded = PduSessionInfo::decode(&bytes).unwrap();
        assert_eq!(decoded.ppi, 2);
        assert_eq!(decoded.dl_sending_time_stamp, Some(0x0102_0304_0506_0708));
    }

    /// A DL frame with QMP=0 has no time stamp, however many octets follow (they
    /// are padding or later fields, never a time stamp: §5.5.3.8 ties presence to
    /// QMP).
    #[test]
    fn a_dl_frame_without_qmp_reads_no_time_stamp_from_trailing_octets() {
        let decoded = PduSessionInfo::decode(&[0x00, 0x09, 0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        assert!(!decoded.qmp());
        assert_eq!(decoded.dl_sending_time_stamp, None);
    }

    /// A QMP flag with a truncated time stamp is an error, not a guess.
    #[test]
    fn a_dl_qmp_frame_with_a_short_time_stamp_is_rejected() {
        assert!(PduSessionInfo::decode(&[0x08, 0x09, 0x01, 0x02, 0x03, 0x04]).is_err());
    }

    /// Figure 5.5.2.2-1: the UL response frame sets QMP, DL Delay Ind. and UL
    /// Delay Ind. in octet 1, and carries the three time stamps then the two
    /// delay results, in that order.
    #[test]
    fn a_ul_qmp_response_has_the_figure_5_5_2_2_1_layout() {
        let ts = QmpTimestamps {
            dl_sending_time_stamp_repeated: 0x1111_1111_2222_2222,
            dl_received_time_stamp: 0x3333_3333_4444_4444,
            ul_sending_time_stamp: 0x5555_5555_6666_6666,
        };
        let bytes = PduSessionInfo::uplink(9)
            .with_qmp_response(ts)
            .with_delay_results(Some(7), Some(0x0102_0304))
            .encode();
        let mut expected = vec![0x10 | 0x08 | 0x04 | 0x02, 0x09];
        expected.extend_from_slice(&[0x11, 0x11, 0x11, 0x11, 0x22, 0x22, 0x22, 0x22]);
        expected.extend_from_slice(&[0x33, 0x33, 0x33, 0x33, 0x44, 0x44, 0x44, 0x44]);
        expected.extend_from_slice(&[0x55, 0x55, 0x55, 0x55, 0x66, 0x66, 0x66, 0x66]);
        expected.extend_from_slice(&[0x00, 0x00, 0x00, 0x07]);
        expected.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
        assert_eq!(&bytes[..], &expected[..]);

        let decoded = PduSessionInfo::decode(&bytes).unwrap();
        assert_eq!(decoded.pdu_type, PduSessionType::Ul);
        assert_eq!(decoded.qfi, 9);
        assert_eq!(decoded.ul_qmp, Some(ts));
        assert_eq!(decoded.dl_delay_result, Some(7));
        assert_eq!(decoded.ul_delay_result, Some(0x0102_0304));
    }

    /// Only the UL Delay Result: the Ind. bits are independent, so the UL result
    /// takes the DL result's place on the wire.
    #[test]
    fn a_ul_frame_with_only_the_ul_delay_result_round_trips() {
        let bytes = PduSessionInfo::uplink(3)
            .with_delay_results(None, Some(42))
            .encode();
        assert_eq!(&bytes[..], &[0x12, 0x03, 0x00, 0x00, 0x00, 0x2A]);
        let decoded = PduSessionInfo::decode(&bytes).unwrap();
        assert_eq!(decoded.ul_qmp, None);
        assert_eq!(decoded.dl_delay_result, None);
        assert_eq!(decoded.ul_delay_result, Some(42));
    }

    /// A plain UL frame is the two octets it always was: the wire is unchanged
    /// when QoS monitoring is not in use.
    #[test]
    fn a_plain_ul_frame_is_two_octets() {
        assert_eq!(&PduSessionInfo::uplink(1).encode()[..], &[0x10, 0x01]);
    }

    /// UL octet 2 bits 8-7 are N3/N9 Delay Ind. and New IE Flag, not PPP/RQI.
    #[test]
    fn ul_octet_2_high_bits_are_not_read_as_ppp_or_rqi() {
        let decoded = PduSessionInfo::decode(&[0x10, 0xC5]).unwrap();
        assert_eq!(decoded.qfi, 5);
        assert!(!decoded.ppp);
        assert!(!decoded.rqi);
    }

    /// The response survives full GTP-U framing, including the (n*4 - 2) padding
    /// of §5.5.3.5, as a G-PDU without a T-PDU (a dummy UL packet).
    #[test]
    fn a_dummy_ul_g_pdu_carries_the_qmp_response_through_framing() {
        let ts = QmpTimestamps {
            dl_sending_time_stamp_repeated: 1,
            dl_received_time_stamp: 2,
            ul_sending_time_stamp: 3,
        };
        let info = PduSessionInfo::uplink(9).with_qmp_response(ts);
        let encoded = GtpHeader::g_pdu(0x55, Bytes::new())
            .with_pdu_session_info(info.clone())
            .encode();
        // 26 octets of content + length octet + next-type octet = 28 = 7 units.
        assert_eq!(encoded[11], 0x85);
        assert_eq!(encoded[12], 7);
        let decoded = GtpHeader::decode(&encoded).unwrap();
        assert!(decoded.payload.is_empty());
        assert_eq!(decoded.pdu_session_info(), Some(&info));
    }

    /// RFC 5905 §6: seconds since 1900 in the high 32 bits, fraction in the low.
    #[test]
    fn ntp_timestamp_uses_the_rfc_5905_era_0_layout() {
        let t = std::time::UNIX_EPOCH + std::time::Duration::new(1, 500_000_000);
        assert_eq!(
            ntp_timestamp(t),
            ((2_208_988_800u64 + 1) << 32) | 0x8000_0000
        );
    }

    #[test]
    fn test_pdu_session_info_qfi_range() {
        // QFI should be masked to 6 bits (0-63)
        let info = PduSessionInfo::downlink(63);
        assert_eq!(info.qfi, 63);

        let info = PduSessionInfo::downlink(0xFF); // should mask to 0x3F = 63
        assert_eq!(info.qfi, 63);
    }

    #[test]
    fn test_pdu_session_info_as_ext_header() {
        let info = PduSessionInfo::downlink(10).with_rqi(true);
        let header = GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"5g_data"))
            .with_pdu_session_info(info);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        let pdu_info = decoded.pdu_session_info().unwrap();
        assert_eq!(pdu_info.pdu_type, PduSessionType::Dl);
        assert_eq!(pdu_info.qfi, 10);
        assert!(pdu_info.rqi);
    }

    #[test]
    fn test_pdu_session_container_info_in_chain() {
        let info = PduSessionInfo::uplink(7);
        let header = GtpHeader::g_pdu(0xABCD1234, Bytes::new())
            .with_pdu_session_info(info)
            .with_extension_header(GtpExtHeader::UdpPort { port: 2152 });

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 2);
        assert!(decoded.pdu_session_info().is_some());
        assert_eq!(decoded.pdu_session_info().unwrap().qfi, 7);
    }

    #[test]
    fn test_pdu_session_type_conversion() {
        assert_eq!(PduSessionType::from_u8(0), Some(PduSessionType::Dl));
        assert_eq!(PduSessionType::from_u8(1), Some(PduSessionType::Ul));
        assert_eq!(PduSessionType::from_u8(2), None);
    }

    // =======================================================================
    // A5.3: TSN Marker tests
    // =======================================================================

    #[test]
    fn test_tsn_marker_encode_decode() {
        let marker = TsnMarker::new(42, 100, 1_000_000, 3);

        let encoded = marker.encode();
        let decoded = TsnMarker::decode(&encoded).unwrap();

        assert_eq!(decoded.stream_id, 42);
        assert_eq!(decoded.sequence_number, 100);
        assert_eq!(decoded.timestamp, 1_000_000);
        assert_eq!(decoded.priority, 3);
    }

    #[test]
    fn test_tsn_marker_priority_mask() {
        // Priority should be masked to 3 bits (0-7)
        let marker = TsnMarker::new(1, 1, 1, 0xFF);
        assert_eq!(marker.priority, 7);
    }

    #[test]
    fn test_tsn_marker_as_ext_header() {
        let marker = TsnMarker::new(1, 42, 999_999, 0);
        let header =
            GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"tsn_data")).with_tsn_marker(marker);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        let tsn = decoded.tsn_marker().unwrap();
        assert_eq!(tsn.stream_id, 1);
        assert_eq!(tsn.sequence_number, 42);
        assert_eq!(tsn.timestamp, 999_999);
        assert_eq!(tsn.priority, 0);
    }

    #[test]
    fn test_tsn_marker_in_chain_with_other_headers() {
        let tsn = TsnMarker::new(5, 10, 500_000, 2);
        let header = GtpHeader::g_pdu(0x1000, Bytes::from_static(b"chain"))
            .with_sequence_number(7)
            .with_extension_header(GtpExtHeader::UdpPort { port: 2152 })
            .with_tsn_marker(tsn)
            .with_extension_header(GtpExtHeader::PdcpPduNumber { pdu_number: 0xABCD });

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_header_count(), 3);
        assert_eq!(decoded.sequence_number, Some(7));

        // Verify chain order
        assert_eq!(
            decoded.extension_headers[0].ext_type(),
            ExtHeaderType::UdpPort
        );
        assert_eq!(
            decoded.extension_headers[1].ext_type(),
            ExtHeaderType::TsnMarker
        );
        assert_eq!(
            decoded.extension_headers[2].ext_type(),
            ExtHeaderType::PdcpPduNumber
        );

        let tsn = decoded.tsn_marker().unwrap();
        assert_eq!(tsn.stream_id, 5);
        assert_eq!(tsn.sequence_number, 10);
        assert_eq!(tsn.timestamp, 500_000);
        assert_eq!(tsn.priority, 2);
    }

    #[test]
    fn test_tsn_marker_decode_buffer_too_short() {
        let result = TsnMarker::decode(&[0x00, 0x01]);
        assert!(matches!(result, Err(GtpError::BufferTooShort { .. })));
    }

    // =======================================================================
    // A5.4: In-Network Compute Marker tests
    // =======================================================================

    #[test]
    fn test_in_network_compute_marker_encode_decode() {
        let marker =
            InNetworkComputeMarker::new(0xCAFEBABE, DataLocality::Edge, ProcessingHint::Inference);

        let encoded = marker.encode();
        let decoded = InNetworkComputeMarker::decode(&encoded).unwrap();

        assert_eq!(decoded.compute_task_id, 0xCAFEBABE);
        assert_eq!(decoded.data_locality, DataLocality::Edge);
        assert_eq!(decoded.processing_hint, ProcessingHint::Inference);
    }

    #[test]
    fn test_in_network_compute_as_ext_header() {
        let marker =
            InNetworkComputeMarker::new(42, DataLocality::Regional, ProcessingHint::Aggregate);
        let header = GtpHeader::g_pdu(0x12345678, Bytes::from_static(b"compute"))
            .with_in_network_compute(marker);

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_headers.len(), 1);
        let inc = decoded.in_network_compute_marker().unwrap();
        assert_eq!(inc.compute_task_id, 42);
        assert_eq!(inc.data_locality, DataLocality::Regional);
        assert_eq!(inc.processing_hint, ProcessingHint::Aggregate);
    }

    #[test]
    fn test_in_network_compute_all_hints() {
        let hints = [
            ProcessingHint::None,
            ProcessingHint::Aggregate,
            ProcessingHint::Compress,
            ProcessingHint::Filter,
            ProcessingHint::Inference,
            ProcessingHint::Transcode,
            ProcessingHint::Cache,
        ];
        for hint in hints {
            let marker = InNetworkComputeMarker::new(1, DataLocality::Any, hint);
            let encoded = marker.encode();
            let decoded = InNetworkComputeMarker::decode(&encoded).unwrap();
            assert_eq!(decoded.processing_hint, hint);
        }
    }

    #[test]
    fn test_in_network_compute_all_localities() {
        let localities = [
            DataLocality::Any,
            DataLocality::Edge,
            DataLocality::Regional,
            DataLocality::Core,
        ];
        for locality in localities {
            let marker = InNetworkComputeMarker::new(1, locality, ProcessingHint::None);
            let encoded = marker.encode();
            let decoded = InNetworkComputeMarker::decode(&encoded).unwrap();
            assert_eq!(decoded.data_locality, locality);
        }
    }

    #[test]
    fn test_in_network_compute_decode_buffer_too_short() {
        let result = InNetworkComputeMarker::decode(&[0x00, 0x01]);
        assert!(matches!(result, Err(GtpError::BufferTooShort { .. })));
    }

    #[test]
    fn test_processing_hint_from_u8() {
        assert_eq!(ProcessingHint::from_u8(0), Some(ProcessingHint::None));
        assert_eq!(ProcessingHint::from_u8(4), Some(ProcessingHint::Inference));
        assert_eq!(ProcessingHint::from_u8(7), None);
    }

    #[test]
    fn test_data_locality_from_u8() {
        assert_eq!(DataLocality::from_u8(0), Some(DataLocality::Any));
        assert_eq!(DataLocality::from_u8(3), Some(DataLocality::Core));
        assert_eq!(DataLocality::from_u8(4), None);
    }

    // =======================================================================
    // Combined chain tests (TSN + InNetworkCompute + PDU Session)
    // =======================================================================

    #[test]
    fn test_full_6g_extension_chain() {
        let pdu_info = PduSessionInfo::downlink(30).with_rqi(true);
        let tsn = TsnMarker::new(100, 1, 2_000_000, 1);
        let inc = InNetworkComputeMarker::new(777, DataLocality::Edge, ProcessingHint::Cache);

        let chain = ExtHeaderChain::new()
            .push_pdu_session_info(pdu_info)
            .push_tsn_marker(tsn)
            .push_in_network_compute(inc);

        assert_eq!(chain.len(), 3);
        assert!(chain.contains(ExtHeaderType::PduSessionContainer));
        assert!(chain.contains(ExtHeaderType::TsnMarker));
        assert!(chain.contains(ExtHeaderType::InNetworkCompute));

        let header = chain
            .apply_to(GtpHeader::g_pdu(0xDEAD, Bytes::from_static(b"6g")))
            .unwrap();

        let encoded = header.encode();
        let decoded = GtpHeader::decode(&encoded).unwrap();

        assert_eq!(decoded.extension_header_count(), 3);
        assert_eq!(decoded.pdu_session_info().unwrap().qfi, 30);
        assert_eq!(decoded.tsn_marker().unwrap().stream_id, 100);
        assert_eq!(
            decoded.in_network_compute_marker().unwrap().compute_task_id,
            777
        );
        assert_eq!(decoded.payload, Bytes::from_static(b"6g"));
    }

    #[test]
    fn test_ext_header_type_conversion_new_types() {
        assert_eq!(ExtHeaderType::from_u8(0xE1), Some(ExtHeaderType::TsnMarker));
        assert_eq!(
            ExtHeaderType::from_u8(0xE2),
            Some(ExtHeaderType::InNetworkCompute)
        );
        assert_eq!(ExtHeaderType::from_u8(0xE3), None);
    }

    #[test]
    fn test_ext_header_chain_validate_too_long() {
        let mut chain = ExtHeaderChain::new();
        for i in 0..=GtpHeader::MAX_EXT_HEADER_CHAIN {
            chain = chain.push(GtpExtHeader::UdpPort { port: i as u16 });
        }
        assert!(chain.validate().is_err());
    }

    // -----------------------------------------------------------------------
    // #43: Error Indication and the Recovery IE (TS 29.281 §7.3.1, §8.2)
    // -----------------------------------------------------------------------

    /// The wire form, asserted byte for byte, because the point of the message is that
    /// a *different* implementation can read it.
    #[test]
    fn error_indication_encodes_the_ies_ts_29_281_names() {
        let peer = IpAddr::from([10, 45, 0, 7]);
        let encoded = GtpHeader::error_indication(0xDEAD_BEEF, peer).encode();

        // flags: version 1, PT 1, S flag set -> 0b0011_0010 = 0x32
        assert_eq!(encoded[0], 0x32, "the S flag must be set (TS 29.281 §5.1)");
        assert_eq!(encoded[1], 26, "message type Error Indication");
        // length counts everything after the TEID: 4 optional + 5 TV + 7 TLV = 16
        assert_eq!(u16::from_be_bytes([encoded[2], encoded[3]]), 16);
        assert_eq!(
            u32::from_be_bytes([encoded[4], encoded[5], encoded[6], encoded[7]]),
            0,
            "TS 29.281 §5.1: the header TEID of an Error Indication is all zeros -- the \
             offending TEID travels in the IE"
        );
        // optional block: seq(2) + n_pdu(1) + next-ext(1)
        assert_eq!(&encoded[8..12], &[0x00, 0x00, 0x00, 0x00]);
        // Tunnel Endpoint Identifier Data I: TV, type 16 + 4 octets
        assert_eq!(&encoded[12..17], &[16, 0xDE, 0xAD, 0xBE, 0xEF]);
        // GTP-U Peer Address: TLV, type 133 + length 4 + the address
        assert_eq!(&encoded[17..24], &[133, 0x00, 0x04, 10, 45, 0, 7]);
        assert_eq!(encoded.len(), 24);
    }

    #[test]
    fn error_indication_round_trips_both_ies() {
        for peer in [
            IpAddr::from([192, 168, 1, 1]),
            IpAddr::from([0x2001, 0xdb8, 0, 0, 0, 0, 0, 1]),
        ] {
            let encoded = GtpHeader::error_indication(0x0000_1234, peer).encode();
            let decoded = GtpHeader::decode(&encoded).expect("decode");
            assert_eq!(decoded.message_type, GtpMessageType::ErrorIndication);
            assert_eq!(decoded.error_indication_teid(), Some(0x0000_1234));
            assert_eq!(decoded.error_indication_peer(), Some(peer));
        }
    }

    /// The accessors are typed to the message, so a G-PDU that happens to carry
    /// look-alike bytes cannot be mistaken for an Error Indication naming TEID 0.
    #[test]
    fn error_indication_accessors_reject_other_message_types() {
        let payload = Bytes::from_static(&[16, 0, 0, 0, 9]);
        let gpdu = GtpHeader::g_pdu(0x1000, payload);
        assert_eq!(gpdu.error_indication_teid(), None);
        assert_eq!(gpdu.error_indication_peer(), None);
    }

    /// A G-PDU with the extension headers `chain`, each of the content `content`, and the
    /// payload "data".
    fn g_pdu_with(chain: &[(u8, [u8; 2])]) -> Vec<u8> {
        let mut rest = vec![0, 0, 0];
        for (ext_type, content) in chain {
            rest.extend([*ext_type, 1, content[0], content[1]]);
        }
        rest.push(0);
        rest.extend(b"data");
        let mut packet = vec![0x34, 255, 0, rest.len() as u8, 0, 0, 0x10, 0];
        packet.extend(rest);
        packet
    }

    /// #892, TS 29.281 §5.2.1: bits 7 and 8 of an unknown type say whether the header is
    /// skipped or the message is discarded.
    #[test]
    fn an_unknown_extension_header_is_skipped_or_refused_by_its_type_892() {
        let container = (0x85, [0x00, 0x09]);
        for (ext_type, skipped) in [(0x04, true), (0x60, true), (0x83, false), (0xC5, false)] {
            for chain in [
                vec![(ext_type, [0xFF, 0xFF])],
                vec![(ext_type, [0xFF, 0xFF]), container],
                vec![container, (ext_type, [0xFF, 0xFF])],
            ] {
                let decoded = GtpHeader::decode(&g_pdu_with(&chain));
                if !skipped {
                    let Err(GtpError::UnknownExtHeader {
                        ext_type: refused,
                        message_type: GtpMessageType::GPdu,
                    }) = decoded
                    else {
                        panic!("{ext_type:#x}: {decoded:?}");
                    };
                    assert_eq!(refused, ext_type);
                    continue;
                }
                let decoded = decoded.unwrap();
                assert_eq!(decoded.payload.as_ref(), b"data");
                assert_eq!(decoded.extension_header_count(), chain.len() - 1);
                let qfi = decoded.pdu_session_info().map(|info| info.qfi);
                assert_eq!(qfi, (chain.len() > 1).then_some(9), "{ext_type:#x}");
            }
        }
        for ext_type in ExtHeaderType::SUPPORTED {
            assert_eq!(ExtHeaderType::from_u8(ext_type as u8), Some(ext_type));
        }
    }

    /// #892: the headers that are skipped count for the longest chain, and their length
    /// is checked.
    #[test]
    fn skipped_extension_headers_have_the_limits_of_the_others_892() {
        let chain = |n| vec![(0x04, [0, 0]); n];
        let longest = GtpHeader::MAX_EXT_HEADER_CHAIN;
        assert!(GtpHeader::decode(&g_pdu_with(&chain(longest))).is_ok());
        assert!(matches!(
            GtpHeader::decode(&g_pdu_with(&chain(longest + 1))),
            Err(GtpError::ExtHeaderChainTooLong(_))
        ));
        for length in [0, 3] {
            let mut packet = g_pdu_with(&chain(1));
            packet[12] = length;
            assert!(GtpHeader::decode(&packet).is_err(), "length {length}");
        }
    }

    /// #893, TS 29.281 §5.1: without the E flag the Next Extension Header Type octet
    /// "shall not be interpreted".
    #[test]
    fn the_next_type_is_not_read_without_the_e_flag_893() {
        let mut packet = vec![0x32, 255, 0, 8, 0, 0, 0x10, 0, 0, 7, 0, 0x85];
        packet.extend(b"data");
        let decoded = GtpHeader::decode(&packet).unwrap();
        assert_eq!(decoded.sequence_number, Some(7));
        assert_eq!(decoded.payload.as_ref(), b"data");
        assert_eq!(decoded.extension_header_count(), 0);
        packet[0] |= 0x04;
        assert!(GtpHeader::decode(&packet).is_err(), "with the E flag it is");
    }

    /// #892, TS 29.281 §7.2.3, §8.5
    #[test]
    fn the_supported_headers_are_a_type_list_892() {
        let encoded = GtpHeader::supported_extension_headers_notification().encode();
        assert_eq!(
            encoded.as_ref(),
            [
                0x32, 31, 0, 13, 0, 0, 0, 0, 0, 0, 0, 0, 141, 7, 0x40, 0x82, 0x84, 0x85, 0xC0,
                0xE1, 0xE2
            ]
        );
    }

    #[test]
    fn a_recovery_ie_round_trips_its_restart_counter() {
        for counter in [0u8, 1, 42, 255] {
            let encoded = GtpHeader::echo_response(0).with_recovery(counter).encode();
            let decoded = GtpHeader::decode(&encoded).expect("decode");
            assert_eq!(decoded.recovery_restart_counter(), Some(counter));
        }
        assert_eq!(
            GtpHeader::echo_response(0).recovery_restart_counter(),
            None,
            "absent is distinguishable from 0"
        );
    }

    /// An Echo Response with the Recovery IE is byte-identical to the hardcoded
    /// `[14, 0]` it replaces WHEN the counter is 0 -- so nothing on the wire changed for
    /// a node that has never restarted, and everything changed for one that has.
    #[test]
    fn a_zero_recovery_counter_matches_the_previous_hardcoded_bytes() {
        let with_helper = GtpHeader::echo_response(0)
            .with_sequence_number(7)
            .with_recovery(0)
            .encode();
        let mut hardcoded = GtpHeader::echo_response(0).with_sequence_number(7);
        hardcoded.payload = Bytes::from_static(&[14, 0]);
        assert_eq!(&with_helper[..], &hardcoded.encode()[..]);
    }

    /// A TV IE this code cannot measure stops the walk instead of resyncing onto
    /// whatever follows and inventing IEs that were never sent.
    #[test]
    fn an_unknown_tv_ie_stops_the_ie_walk() {
        // type 3 is a TV IE with a length this code does not record; the Recovery IE
        // that follows is therefore unreachable, by design.
        let payload = Bytes::from_static(&[3, 0xFF, IE_RECOVERY, 9]);
        let mut msg = GtpHeader::echo_response(0);
        msg.payload = payload;
        assert_eq!(msg.recovery_restart_counter(), None);

        // Reversed, the Recovery IE comes first and is read.
        let mut msg = GtpHeader::echo_response(0);
        msg.payload = Bytes::from_static(&[IE_RECOVERY, 9, 3, 0xFF]);
        assert_eq!(msg.recovery_restart_counter(), Some(9));
    }

    /// A truncated TLV must not panic or read past the payload.
    #[test]
    fn a_truncated_tlv_ie_is_ignored_rather_than_panicking() {
        let mut msg = GtpHeader::error_indication(1, IpAddr::from([1, 2, 3, 4]));
        // Claim 16 octets of peer address and supply 2.
        msg.payload = Bytes::from_static(&[16, 0, 0, 0, 1, 133, 0x00, 0x10, 0xAA, 0xBB]);
        assert_eq!(msg.error_indication_teid(), Some(1));
        assert_eq!(msg.error_indication_peer(), None);
    }
}
