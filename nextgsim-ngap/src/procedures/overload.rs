//! Overload Start / Overload Stop Procedures
//!
//! Implements the AMF-overload signalling of 3GPP TS 38.413 Section 8.7.7
//! (Overload Start) and Section 8.7.8 (Overload Stop). Both are AMF-initiated;
//! the NG-RAN node only ever receives them, so a parse/decode path is the
//! primary surface. Build/encode helpers are also provided for tests and interop
//! symmetry.
//!
//! OVERLOAD START may carry an AMF Traffic Load Reduction Indication (a
//! percentage) and per-slice overload information; OVERLOAD STOP carries no IEs.

use crate::codec::generated::*;
use crate::codec::{decode_ngap_pdu, encode_ngap_pdu, NgapCodecError};
use crate::procedures::ng_setup::SNssai;
use thiserror::Error;

/// Errors that can occur while handling Overload messages.
#[derive(Debug, Error)]
pub enum OverloadError {
    /// Underlying APER codec error.
    #[error("Codec error: {0}")]
    CodecError(#[from] NgapCodecError),
    /// The PDU was not the expected Overload procedure.
    #[error("Invalid message type: expected {expected}, got {actual}")]
    InvalidMessageType {
        /// What was expected.
        expected: String,
        /// What was actually decoded.
        actual: String,
    },
}

/// Overload Action IE (TS 38.413 §9.3.1.105).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverloadActionValue {
    /// Reject RRC connection establishments for non-emergency mobile originated
    /// data transfer
    RejectNonEmergencyMoData,
    /// Reject RRC connection establishments for signalling
    RejectSignalling,
    /// Permit emergency sessions and mobile terminated services only
    PermitEmergencyAndMobileTerminated,
    /// Permit high priority sessions and mobile terminated services only
    PermitHighPriorityAndMobileTerminated,
}

impl OverloadActionValue {
    /// `None` for a value of a later release.
    fn from_response(response: &OverloadResponse) -> Option<Self> {
        let OverloadResponse::OverloadAction(action) = response else {
            return None;
        };
        match action.0 {
            OverloadAction::REJECT_NON_EMERGENCY_MO_DT => Some(Self::RejectNonEmergencyMoData),
            OverloadAction::REJECT_RRC_CR_SIGNALLING => Some(Self::RejectSignalling),
            OverloadAction::PERMIT_EMERGENCY_SESSIONS_AND_MOBILE_TERMINATED_SERVICES_ONLY => {
                Some(Self::PermitEmergencyAndMobileTerminated)
            }
            OverloadAction::PERMIT_HIGH_PRIORITY_SESSIONS_AND_MOBILE_TERMINATED_SERVICES_ONLY => {
                Some(Self::PermitHighPriorityAndMobileTerminated)
            }
            _ => None,
        }
    }

    fn to_response(self) -> OverloadResponse {
        OverloadResponse::OverloadAction(OverloadAction(match self {
            Self::RejectNonEmergencyMoData => OverloadAction::REJECT_NON_EMERGENCY_MO_DT,
            Self::RejectSignalling => OverloadAction::REJECT_RRC_CR_SIGNALLING,
            Self::PermitEmergencyAndMobileTerminated => {
                OverloadAction::PERMIT_EMERGENCY_SESSIONS_AND_MOBILE_TERMINATED_SERVICES_ONLY
            }
            Self::PermitHighPriorityAndMobileTerminated => {
                OverloadAction::PERMIT_HIGH_PRIORITY_SESSIONS_AND_MOBILE_TERMINATED_SERVICES_ONLY
            }
        }))
    }
}

/// One item of the Overload Start NSSAI List IE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceOverload {
    /// Slice Overload List
    pub slices: Vec<SNssai>,
    /// Slice Overload Response
    pub action: Option<OverloadActionValue>,
    /// Slice Traffic Load Reduction Indication (percentage, 1..=99)
    pub traffic_load_reduction: Option<u8>,
}

/// Parsed OVERLOAD START data.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OverloadData {
    /// AMF Overload Response
    pub action: Option<OverloadActionValue>,
    /// AMF Traffic Load Reduction Indication (percentage, 1..=99) if present.
    pub traffic_load_reduction: Option<u8>,
    /// Overload Start NSSAI List
    pub slices: Vec<SliceOverload>,
}

/// Parse an OVERLOAD START from an already-decoded NGAP PDU.
pub fn parse_overload_start(pdu: &NGAP_PDU) -> Result<OverloadData, OverloadError> {
    let initiating = match pdu {
        NGAP_PDU::InitiatingMessage(m) => m,
        _ => {
            return Err(OverloadError::InvalidMessageType {
                expected: "InitiatingMessage".to_string(),
                actual: format!("{pdu:?}"),
            })
        }
    };
    let start = match &initiating.value {
        InitiatingMessageValue::Id_OverloadStart(s) => s,
        _ => {
            return Err(OverloadError::InvalidMessageType {
                expected: "OverloadStart".to_string(),
                actual: format!("{:?}", initiating.value),
            })
        }
    };

    let mut data = OverloadData::default();
    for ie in &start.protocol_i_es.0 {
        match &ie.value {
            OverloadStartProtocolIEs_EntryValue::Id_AMFOverloadResponse(response) => {
                data.action = OverloadActionValue::from_response(response);
            }
            OverloadStartProtocolIEs_EntryValue::Id_AMFTrafficLoadReductionIndication(t) => {
                data.traffic_load_reduction = Some(t.0);
            }
            OverloadStartProtocolIEs_EntryValue::Id_OverloadStartNSSAIList(list) => {
                data.slices = list.0.iter().map(parse_slice_overload).collect();
            }
        }
    }
    Ok(data)
}

fn parse_slice_overload(item: &OverloadStartNSSAIItem) -> SliceOverload {
    SliceOverload {
        slices: item
            .slice_overload_list
            .0
            .iter()
            .map(|slice| SNssai {
                sst: slice.s_nssai.sst.0.first().copied().unwrap_or(0),
                sd: slice
                    .s_nssai
                    .sd
                    .as_ref()
                    .and_then(|sd| sd.0.as_slice().try_into().ok()),
            })
            .collect(),
        action: item
            .slice_overload_response
            .as_ref()
            .and_then(OverloadActionValue::from_response),
        traffic_load_reduction: item
            .slice_traffic_load_reduction_indication
            .as_ref()
            .map(|t| t.0),
    }
}

/// Decode + parse an OVERLOAD START from bytes.
pub fn decode_overload_start(bytes: &[u8]) -> Result<OverloadData, OverloadError> {
    parse_overload_start(&decode_ngap_pdu(bytes)?)
}

/// Validate that a decoded PDU is an OVERLOAD STOP (which carries no IEs).
pub fn parse_overload_stop(pdu: &NGAP_PDU) -> Result<(), OverloadError> {
    match pdu {
        NGAP_PDU::InitiatingMessage(m)
            if matches!(m.value, InitiatingMessageValue::Id_OverloadStop(_)) =>
        {
            Ok(())
        }
        _ => Err(OverloadError::InvalidMessageType {
            expected: "OverloadStop".to_string(),
            actual: format!("{pdu:?}"),
        }),
    }
}

/// Decode + validate an OVERLOAD STOP from bytes.
pub fn decode_overload_stop(bytes: &[u8]) -> Result<(), OverloadError> {
    parse_overload_stop(&decode_ngap_pdu(bytes)?)
}

/// Returns `true` if the PDU is an OVERLOAD START.
pub fn is_overload_start(pdu: &NGAP_PDU) -> bool {
    matches!(
        pdu,
        NGAP_PDU::InitiatingMessage(m)
            if matches!(m.value, InitiatingMessageValue::Id_OverloadStart(_))
    )
}

/// Returns `true` if the PDU is an OVERLOAD STOP.
pub fn is_overload_stop(pdu: &NGAP_PDU) -> bool {
    matches!(
        pdu,
        NGAP_PDU::InitiatingMessage(m)
            if matches!(m.value, InitiatingMessageValue::Id_OverloadStop(_))
    )
}

/// Build an OVERLOAD START PDU (AMF/peer side; provided for tests and interop).
pub fn build_overload_start(data: &OverloadData) -> Result<NGAP_PDU, OverloadError> {
    let mut ies = Vec::new();
    if let Some(action) = data.action {
        ies.push(OverloadStartProtocolIEs_Entry {
            id: ProtocolIE_ID(ID_AMF_OVERLOAD_RESPONSE),
            criticality: Criticality(Criticality::REJECT),
            value: OverloadStartProtocolIEs_EntryValue::Id_AMFOverloadResponse(
                action.to_response(),
            ),
        });
    }
    if let Some(t) = data.traffic_load_reduction {
        ies.push(OverloadStartProtocolIEs_Entry {
            id: ProtocolIE_ID(ID_AMF_TRAFFIC_LOAD_REDUCTION_INDICATION),
            criticality: Criticality(Criticality::IGNORE),
            value: OverloadStartProtocolIEs_EntryValue::Id_AMFTrafficLoadReductionIndication(
                TrafficLoadReductionIndication(t),
            ),
        });
    }
    if !data.slices.is_empty() {
        let items = data
            .slices
            .iter()
            .map(|item| OverloadStartNSSAIItem {
                slice_overload_list: SliceOverloadList(
                    item.slices
                        .iter()
                        .map(|slice| SliceOverloadItem {
                            s_nssai: S_NSSAI {
                                sst: SST(vec![slice.sst]),
                                sd: slice.sd.map(|sd| SD(sd.to_vec())),
                                ie_extensions: None,
                            },
                            ie_extensions: None,
                        })
                        .collect(),
                ),
                slice_overload_response: item.action.map(OverloadActionValue::to_response),
                slice_traffic_load_reduction_indication: item
                    .traffic_load_reduction
                    .map(TrafficLoadReductionIndication),
                ie_extensions: None,
            })
            .collect();
        ies.push(OverloadStartProtocolIEs_Entry {
            id: ProtocolIE_ID(ID_OVERLOAD_START_NSSAI_LIST),
            criticality: Criticality(Criticality::IGNORE),
            value: OverloadStartProtocolIEs_EntryValue::Id_OverloadStartNSSAIList(
                OverloadStartNSSAIList(items),
            ),
        });
    }
    let start = OverloadStart {
        protocol_i_es: OverloadStartProtocolIEs(ies),
    };
    Ok(NGAP_PDU::InitiatingMessage(InitiatingMessage {
        procedure_code: ProcedureCode(ID_OVERLOAD_START),
        criticality: Criticality(Criticality::IGNORE),
        value: InitiatingMessageValue::Id_OverloadStart(start),
    }))
}

/// Build + encode an OVERLOAD START to bytes.
pub fn encode_overload_start(data: &OverloadData) -> Result<Vec<u8>, OverloadError> {
    Ok(encode_ngap_pdu(&build_overload_start(data)?)?)
}

/// Build an OVERLOAD STOP PDU (AMF/peer side; provided for tests and interop).
pub fn build_overload_stop() -> Result<NGAP_PDU, OverloadError> {
    let stop = OverloadStop {
        protocol_i_es: OverloadStopProtocolIEs(Vec::new()),
    };
    Ok(NGAP_PDU::InitiatingMessage(InitiatingMessage {
        procedure_code: ProcedureCode(ID_OVERLOAD_STOP),
        criticality: Criticality(Criticality::IGNORE),
        value: InitiatingMessageValue::Id_OverloadStop(stop),
    }))
}

/// Build + encode an OVERLOAD STOP to bytes.
pub fn encode_overload_stop() -> Result<Vec<u8>, OverloadError> {
    Ok(encode_ngap_pdu(&build_overload_stop()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overload_start_roundtrip_carries_reduction() {
        let bytes = encode_overload_start(&OverloadData {
            traffic_load_reduction: Some(80),
            ..Default::default()
        })
        .expect("encode");
        let pdu = decode_ngap_pdu(&bytes).expect("decode");
        assert!(is_overload_start(&pdu));
        assert!(!is_overload_stop(&pdu));
        let data = parse_overload_start(&pdu).expect("parse");
        assert_eq!(data.traffic_load_reduction, Some(80));
        // Byte-level determinism.
        let re = encode_ngap_pdu(&pdu).expect("re-encode");
        assert_eq!(bytes, re);
    }

    #[test]
    fn overload_start_without_reduction() {
        let empty = OverloadData::default();
        let data = decode_overload_start(&encode_overload_start(&empty).unwrap()).unwrap();
        assert_eq!(data, empty);
    }

    /// #875: the action and the slice list arrive, each with its own values.
    #[test]
    fn the_action_and_the_slice_list_round_trip_875() {
        for action in [
            OverloadActionValue::RejectNonEmergencyMoData,
            OverloadActionValue::RejectSignalling,
            OverloadActionValue::PermitEmergencyAndMobileTerminated,
            OverloadActionValue::PermitHighPriorityAndMobileTerminated,
        ] {
            let start = OverloadData {
                action: Some(action),
                traffic_load_reduction: Some(99),
                slices: vec![
                    SliceOverload {
                        slices: vec![
                            SNssai { sst: 1, sd: None },
                            SNssai {
                                sst: 2,
                                sd: Some([0, 0, 7]),
                            },
                        ],
                        action: Some(action),
                        traffic_load_reduction: Some(1),
                    },
                    SliceOverload {
                        slices: vec![SNssai { sst: 3, sd: None }],
                        action: None,
                        traffic_load_reduction: None,
                    },
                ],
            };
            let bytes = encode_overload_start(&start).expect("encode");
            assert_eq!(decode_overload_start(&bytes).expect("decode"), start);
        }
    }

    /// An action of a later release is no action this node knows.
    #[test]
    fn an_unknown_action_is_left_out_875() {
        let response = OverloadResponse::OverloadAction(OverloadAction(4));
        assert_eq!(OverloadActionValue::from_response(&response), None);
    }

    #[test]
    fn overload_stop_roundtrip() {
        let bytes = encode_overload_stop().expect("encode");
        let pdu = decode_ngap_pdu(&bytes).expect("decode");
        assert!(is_overload_stop(&pdu));
        assert!(decode_overload_stop(&bytes).is_ok());
        // An OVERLOAD START must not parse as STOP and vice-versa.
        assert!(decode_overload_start(&bytes).is_err());
    }
}
