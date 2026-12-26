//! RAN Status Transfer Procedures (TS 38.413 §8.4.6, §8.4.7)
//!
//! During an N2 handover the source NG-RAN node sends the PDCP COUNTs of the DRBs with
//! SN status preservation in UPLINK RAN STATUS TRANSFER. The AMF passes the container
//! on to the target in DOWNLINK RAN STATUS TRANSFER.

use crate::codec::generated::*;
use crate::codec::{decode_ngap_pdu, encode_ngap_pdu, NgapCodecError};
use thiserror::Error;

/// Errors of the RAN status transfer messages.
#[derive(Debug, Error)]
pub enum RanStatusTransferError {
    /// Underlying APER codec error.
    #[error("Codec error: {0}")]
    CodecError(#[from] NgapCodecError),
    /// The PDU is another message.
    #[error("not a RAN STATUS TRANSFER")]
    InvalidMessageType,
    /// A mandatory IE is missing.
    #[error("Missing mandatory IE: {0}")]
    MissingMandatoryIe(&'static str),
    /// The DRBs Subject to Status Transfer List holds 1 to 32 items (§9.3.1.108).
    #[error("{0} DRBs in a list of 1 to 32")]
    DrbListSize(usize),
}

/// A COUNT, with the PDCP SN length that says how it is split into HFN and SN
/// (TS 38.413 §9.3.1.109, §9.3.1.110).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdcpCount {
    /// PDCP SN length 12
    Sn12(u32),
    /// PDCP SN length 18
    Sn18(u32),
}

impl PdcpCount {
    fn sn12(count: u32) -> COUNTValueForPDCP_SN12 {
        COUNTValueForPDCP_SN12 {
            pdcp_sn12: COUNTValueForPDCP_SN12PDCP_SN12((count & 0xFFF) as u16),
            hfn_pdcp_sn12: COUNTValueForPDCP_SN12HFN_PDCP_SN12(count >> 12),
            ie_extensions: None,
        }
    }

    fn sn18(count: u32) -> COUNTValueForPDCP_SN18 {
        COUNTValueForPDCP_SN18 {
            pdcp_sn18: COUNTValueForPDCP_SN18PDCP_SN18(count & 0x3_FFFF),
            hfn_pdcp_sn18: COUNTValueForPDCP_SN18HFN_PDCP_SN18((count >> 18) as u16),
            ie_extensions: None,
        }
    }

    fn uplink(self) -> DRBStatusUL {
        match self {
            Self::Sn12(count) => DRBStatusUL::DRBStatusUL12(DRBStatusUL12 {
                ul_count_value: Self::sn12(count),
                receive_status_of_ul_pdcp_sd_us: None,
                ie_extension: None,
            }),
            Self::Sn18(count) => DRBStatusUL::DRBStatusUL18(DRBStatusUL18 {
                ul_count_value: Self::sn18(count),
                receive_status_of_ul_pdcp_sd_us: None,
                ie_extension: None,
            }),
        }
    }

    fn downlink(self) -> DRBStatusDL {
        match self {
            Self::Sn12(count) => DRBStatusDL::DRBStatusDL12(DRBStatusDL12 {
                dl_count_value: Self::sn12(count),
                ie_extension: None,
            }),
            Self::Sn18(count) => DRBStatusDL::DRBStatusDL18(DRBStatusDL18 {
                dl_count_value: Self::sn18(count),
                ie_extension: None,
            }),
        }
    }

    fn from_sn12(value: &COUNTValueForPDCP_SN12) -> Self {
        Self::Sn12((value.hfn_pdcp_sn12.0 << 12) | u32::from(value.pdcp_sn12.0))
    }

    fn from_sn18(value: &COUNTValueForPDCP_SN18) -> Self {
        Self::Sn18((u32::from(value.hfn_pdcp_sn18.0) << 18) | value.pdcp_sn18.0)
    }
}

/// The status of one DRB (TS 38.413 §9.3.1.108).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrbStatus {
    /// DRB ID
    pub drb_id: u8,
    /// The first uplink PDCP SDU that is missing
    pub uplink: PdcpCount,
    /// The next downlink PDCP SDU that gets a PDCP SN
    pub downlink: PdcpCount,
}

/// An UPLINK or DOWNLINK RAN STATUS TRANSFER.
///
/// The optional Receive Status of UL PDCP SDUs is neither sent nor read: it belongs to
/// uplink data forwarding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RanStatusTransfer {
    /// AMF UE NGAP ID
    pub amf_ue_ngap_id: u64,
    /// RAN UE NGAP ID
    pub ran_ue_ngap_id: u32,
    /// The DRBs Subject to Status Transfer List
    pub drbs: Vec<DrbStatus>,
}

impl RanStatusTransfer {
    fn container(&self) -> Result<RANStatusTransfer_TransparentContainer, RanStatusTransferError> {
        if !(1..=32).contains(&self.drbs.len()) {
            return Err(RanStatusTransferError::DrbListSize(self.drbs.len()));
        }
        let items = self
            .drbs
            .iter()
            .map(|drb| DRBsSubjectToStatusTransferItem {
                drb_id: DRB_ID(drb.drb_id),
                drb_status_ul: drb.uplink.uplink(),
                drb_status_dl: drb.downlink.downlink(),
                ie_extension: None,
            })
            .collect();
        Ok(RANStatusTransfer_TransparentContainer {
            dr_bs_subject_to_status_transfer_list: DRBsSubjectToStatusTransferList(items),
            ie_extensions: None,
        })
    }
}

/// The DRBs of a container. One with a status of an unknown kind is left out.
fn drbs_of(container: &RANStatusTransfer_TransparentContainer) -> Vec<DrbStatus> {
    container
        .dr_bs_subject_to_status_transfer_list
        .0
        .iter()
        .filter_map(|item| {
            Some(DrbStatus {
                drb_id: item.drb_id.0,
                uplink: match &item.drb_status_ul {
                    DRBStatusUL::DRBStatusUL12(s) => PdcpCount::from_sn12(&s.ul_count_value),
                    DRBStatusUL::DRBStatusUL18(s) => PdcpCount::from_sn18(&s.ul_count_value),
                    DRBStatusUL::Choice_Extensions(_) => return None,
                },
                downlink: match &item.drb_status_dl {
                    DRBStatusDL::DRBStatusDL12(s) => PdcpCount::from_sn12(&s.dl_count_value),
                    DRBStatusDL::DRBStatusDL18(s) => PdcpCount::from_sn18(&s.dl_count_value),
                    DRBStatusDL::Choice_Extensions(_) => return None,
                },
            })
        })
        .collect()
}

/// The two messages have the same IEs, in types of their own.
macro_rules! ran_status_transfer {
    ($encode:ident, $decode:ident, $what:literal, $code:ident, $message:ident,
     $variant:ident, $ies:ident, $entry:ident, $value:ident) => {
        #[doc = concat!("Encodes ", $what, ".")]
        pub fn $encode(transfer: &RanStatusTransfer) -> Result<Vec<u8>, RanStatusTransferError> {
            let ie = |id, value| $entry {
                id: ProtocolIE_ID(id),
                criticality: Criticality(Criticality::REJECT),
                value,
            };
            let message = $message {
                protocol_i_es: $ies(vec![
                    ie(
                        ID_AMF_UE_NGAP_ID,
                        $value::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(transfer.amf_ue_ngap_id)),
                    ),
                    ie(
                        ID_RAN_UE_NGAP_ID,
                        $value::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(transfer.ran_ue_ngap_id)),
                    ),
                    ie(
                        ID_RAN_STATUS_TRANSFER_TRANSPARENT_CONTAINER,
                        $value::Id_RANStatusTransfer_TransparentContainer(transfer.container()?),
                    ),
                ]),
            };
            Ok(encode_ngap_pdu(&NGAP_PDU::InitiatingMessage(
                InitiatingMessage {
                    procedure_code: ProcedureCode($code),
                    criticality: Criticality(Criticality::IGNORE),
                    value: InitiatingMessageValue::$variant(message),
                },
            ))?)
        }

        #[doc = concat!("Decodes ", $what, ".")]
        pub fn $decode(bytes: &[u8]) -> Result<RanStatusTransfer, RanStatusTransferError> {
            let NGAP_PDU::InitiatingMessage(InitiatingMessage {
                value: InitiatingMessageValue::$variant(message),
                ..
            }) = decode_ngap_pdu(bytes)?
            else {
                return Err(RanStatusTransferError::InvalidMessageType);
            };
            let (mut amf_ue_ngap_id, mut ran_ue_ngap_id, mut drbs) = (None, None, None);
            for ie in &message.protocol_i_es.0 {
                match &ie.value {
                    $value::Id_AMF_UE_NGAP_ID(id) => amf_ue_ngap_id = Some(id.0),
                    $value::Id_RAN_UE_NGAP_ID(id) => ran_ue_ngap_id = Some(id.0),
                    $value::Id_RANStatusTransfer_TransparentContainer(container) => {
                        drbs = Some(drbs_of(container));
                    }
                }
            }
            let missing = RanStatusTransferError::MissingMandatoryIe;
            Ok(RanStatusTransfer {
                amf_ue_ngap_id: amf_ue_ngap_id.ok_or(missing("AMF-UE-NGAP-ID"))?,
                ran_ue_ngap_id: ran_ue_ngap_id.ok_or(missing("RAN-UE-NGAP-ID"))?,
                drbs: drbs.ok_or(missing("RANStatusTransfer-TransparentContainer"))?,
            })
        }
    };
}

ran_status_transfer!(
    encode_uplink_ran_status_transfer,
    decode_uplink_ran_status_transfer,
    "an UPLINK RAN STATUS TRANSFER",
    ID_UPLINK_RAN_STATUS_TRANSFER,
    UplinkRANStatusTransfer,
    Id_UplinkRANStatusTransfer,
    UplinkRANStatusTransferProtocolIEs,
    UplinkRANStatusTransferProtocolIEs_Entry,
    UplinkRANStatusTransferProtocolIEs_EntryValue
);

ran_status_transfer!(
    encode_downlink_ran_status_transfer,
    decode_downlink_ran_status_transfer,
    "a DOWNLINK RAN STATUS TRANSFER",
    ID_DOWNLINK_RAN_STATUS_TRANSFER,
    DownlinkRANStatusTransfer,
    Id_DownlinkRANStatusTransfer,
    DownlinkRANStatusTransferProtocolIEs,
    DownlinkRANStatusTransferProtocolIEs_Entry,
    DownlinkRANStatusTransferProtocolIEs_EntryValue
);

#[cfg(test)]
mod tests {
    use super::*;

    fn transfer() -> RanStatusTransfer {
        RanStatusTransfer {
            amf_ue_ngap_id: 0x12_3456_789A,
            ran_ue_ngap_id: 7,
            drbs: vec![
                DrbStatus {
                    drb_id: 1,
                    uplink: PdcpCount::Sn12(0x0000_1001),
                    downlink: PdcpCount::Sn12(u32::MAX),
                },
                DrbStatus {
                    drb_id: 32,
                    uplink: PdcpCount::Sn18(u32::MAX),
                    downlink: PdcpCount::Sn18(0x0004_0002),
                },
            ],
        }
    }

    #[test]
    fn both_messages_keep_the_counts() {
        let sent = transfer();
        let up = encode_uplink_ran_status_transfer(&sent).unwrap();
        assert_eq!(decode_uplink_ran_status_transfer(&up).unwrap(), sent);
        let down = encode_downlink_ran_status_transfer(&sent).unwrap();
        assert_eq!(decode_downlink_ran_status_transfer(&down).unwrap(), sent);
        assert!(decode_downlink_ran_status_transfer(&up).is_err());
        assert!(decode_uplink_ran_status_transfer(&down).is_err());
    }

    #[test]
    fn hfn_and_sn_are_where_the_sn_length_says() {
        let count = PdcpCount::sn12(0x0000_1001);
        assert_eq!((count.hfn_pdcp_sn12.0, count.pdcp_sn12.0), (1, 1));
        let count = PdcpCount::sn18(0x0004_0002);
        assert_eq!((count.hfn_pdcp_sn18.0, count.pdcp_sn18.0), (1, 2));
    }

    #[test]
    fn a_list_holds_1_to_32_drbs() {
        let mut sent = transfer();
        sent.drbs = vec![sent.drbs[0]; 32];
        assert!(encode_uplink_ran_status_transfer(&sent).is_ok());
        sent.drbs.push(sent.drbs[0]);
        assert!(encode_uplink_ran_status_transfer(&sent).is_err());
        sent.drbs.clear();
        assert!(encode_uplink_ran_status_transfer(&sent).is_err());
    }
}
