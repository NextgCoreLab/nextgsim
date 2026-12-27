//! NG Removal (TS 38.413 §8.7.9, §9.2.6.16 to §9.2.6.18): the NG-RAN node asks the AMF to
//! remove the interface between them.

use thiserror::Error;

use super::error_indication::build_cause;
use super::ng_setup::{build_global_ran_node_id, parse_cause, parse_global_gnb_id};
use super::{GnbId, NgSetupFailureCause};
use crate::codec::generated::*;
use crate::codec::{decode_ngap_pdu, encode_ngap_pdu, NgapCodecError};

const ID_NG_REMOVAL: u8 = 81;
const ID_AMF_NAME: u16 = 1;
const ID_CAUSE: u16 = 15;
const ID_GLOBAL_RAN_NODE_ID: u16 = 27;

/// Why a message is not one of NG Removal.
#[derive(Debug, Error)]
pub enum NgRemovalError {
    /// Underlying APER codec error.
    #[error("Codec error: {0}")]
    CodecError(#[from] NgapCodecError),
    /// Another message
    #[error("Not a message of NG Removal")]
    OtherMessage,
    /// A mandatory IE is not there
    #[error("Missing mandatory IE: {0}")]
    MissingMandatoryIe(&'static str),
}

/// What the AMF answers to an NG REMOVAL REQUEST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NgRemovalAnswer {
    /// NG REMOVAL RESPONSE
    Removed,
    /// NG REMOVAL FAILURE
    Refused(NgSetupFailureCause),
}

/// The NG REMOVAL REQUEST of the gNB `gnb_id`.
pub fn encode_ng_removal_request(gnb_id: &GnbId) -> Result<Vec<u8>, NgRemovalError> {
    let ies = vec![NGRemovalRequestProtocolIEs_Entry {
        id: ProtocolIE_ID(ID_GLOBAL_RAN_NODE_ID),
        criticality: Criticality(Criticality::REJECT),
        value: NGRemovalRequestProtocolIEs_EntryValue::Id_GlobalRANNodeID(
            build_global_ran_node_id(gnb_id),
        ),
    }];
    Ok(encode_ngap_pdu(&NGAP_PDU::InitiatingMessage(
        InitiatingMessage {
            procedure_code: ProcedureCode(ID_NG_REMOVAL),
            criticality: Criticality(Criticality::REJECT),
            value: InitiatingMessageValue::Id_NGRemoval(NGRemovalRequest {
                protocol_i_es: NGRemovalRequestProtocolIEs(ies),
            }),
        },
    ))?)
}

/// The gNB that an NG REMOVAL REQUEST names.
pub fn decode_ng_removal_request(bytes: &[u8]) -> Result<GnbId, NgRemovalError> {
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        value: InitiatingMessageValue::Id_NGRemoval(request),
        ..
    }) = decode_ngap_pdu(bytes)?
    else {
        return Err(NgRemovalError::OtherMessage);
    };
    let node = request.protocol_i_es.0.iter().find_map(|ie| {
        let NGRemovalRequestProtocolIEs_EntryValue::Id_GlobalRANNodeID(id) = &ie.value;
        parse_global_gnb_id(id)
    });
    node.ok_or(NgRemovalError::MissingMandatoryIe("Global RAN Node ID"))
}

/// An NG REMOVAL RESPONSE of the AMF `amf_name`.
pub fn encode_ng_removal_response(amf_name: &str) -> Result<Vec<u8>, NgRemovalError> {
    let ies = vec![NGRemovalResponseProtocolIEs_Entry {
        id: ProtocolIE_ID(ID_AMF_NAME),
        criticality: Criticality(Criticality::REJECT),
        value: NGRemovalResponseProtocolIEs_EntryValue::Id_AMFName(AMFName(amf_name.to_string())),
    }];
    Ok(encode_ngap_pdu(&NGAP_PDU::SuccessfulOutcome(
        SuccessfulOutcome {
            procedure_code: ProcedureCode(ID_NG_REMOVAL),
            criticality: Criticality(Criticality::REJECT),
            value: SuccessfulOutcomeValue::Id_NGRemoval(NGRemovalResponse {
                protocol_i_es: NGRemovalResponseProtocolIEs(ies),
            }),
        },
    ))?)
}

/// An NG REMOVAL FAILURE with `cause`.
pub fn encode_ng_removal_failure(cause: &NgSetupFailureCause) -> Result<Vec<u8>, NgRemovalError> {
    let ies = vec![NGRemovalFailureProtocolIEs_Entry {
        id: ProtocolIE_ID(ID_CAUSE),
        criticality: Criticality(Criticality::IGNORE),
        value: NGRemovalFailureProtocolIEs_EntryValue::Id_Cause(build_cause(cause)),
    }];
    Ok(encode_ngap_pdu(&NGAP_PDU::UnsuccessfulOutcome(
        UnsuccessfulOutcome {
            procedure_code: ProcedureCode(ID_NG_REMOVAL),
            criticality: Criticality(Criticality::REJECT),
            value: UnsuccessfulOutcomeValue::Id_NGRemoval(NGRemovalFailure {
                protocol_i_es: NGRemovalFailureProtocolIEs(ies),
            }),
        },
    ))?)
}

/// The answer of the AMF. The AMF name in a RESPONSE changes nothing, so it is not read.
pub fn decode_ng_removal_answer(bytes: &[u8]) -> Result<NgRemovalAnswer, NgRemovalError> {
    match decode_ngap_pdu(bytes)? {
        NGAP_PDU::SuccessfulOutcome(SuccessfulOutcome {
            value: SuccessfulOutcomeValue::Id_NGRemoval(_),
            ..
        }) => Ok(NgRemovalAnswer::Removed),
        NGAP_PDU::UnsuccessfulOutcome(UnsuccessfulOutcome {
            value: UnsuccessfulOutcomeValue::Id_NGRemoval(failure),
            ..
        }) => {
            let cause = failure
                .protocol_i_es
                .0
                .iter()
                .find_map(|ie| match &ie.value {
                    NGRemovalFailureProtocolIEs_EntryValue::Id_Cause(cause) => {
                        Some(parse_cause(cause))
                    }
                    NGRemovalFailureProtocolIEs_EntryValue::Id_CriticalityDiagnostics(_) => None,
                });
            let cause = cause.ok_or(NgRemovalError::MissingMandatoryIe("Cause"))?;
            Ok(NgRemovalAnswer::Refused(cause))
        }
        _ => Err(NgRemovalError::OtherMessage),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedures::ProtocolCause;

    /// The octets of each message, written by hand from TS 38.413 §9.4 and X.691.
    #[test]
    fn the_messages_octet_by_octet_1042() {
        // id-GlobalRANNodeID 27, reject: PLMN 001/01 and a gNB ID of 32 bits.
        let request = [
            0x00, 81, 0x00, 16, 0, 0, 1, 0, 27, 0x00, 9, 0x00, 0x00, 0xF1, 0x10, 0x50, 0xDE, 0xAD,
            0xBE, 0xEF,
        ];
        let gnb_id = GnbId {
            plmn_identity: [0x00, 0xF1, 0x10],
            gnb_id_value: 0xDEAD_BEEF,
            gnb_id_length: 32,
        };
        assert_eq!(encode_ng_removal_request(&gnb_id).unwrap(), request);
        let read = decode_ng_removal_request(&request).unwrap();
        assert_eq!(
            (read.plmn_identity, read.gnb_id_value, read.gnb_id_length),
            (gnb_id.plmn_identity, 0xDEAD_BEEF, 32)
        );

        // id-AMFName 1, reject: "AMF".
        let response = [
            0x20, 81, 0x00, 12, 0, 0, 1, 0, 1, 0x00, 5, 0x01, 0x00, 0x41, 0x4D, 0x46,
        ];
        assert_eq!(encode_ng_removal_response("AMF").unwrap(), response);
        let answer = decode_ng_removal_answer(&response).unwrap();
        assert_eq!(answer, NgRemovalAnswer::Removed);

        // id-Cause 15, ignore: protocol, semantic-error.
        let failure = [0x40, 81, 0x00, 8, 0, 0, 1, 0, 15, 0x40, 1, 0x68];
        let cause = NgSetupFailureCause::Protocol(ProtocolCause::SemanticError);
        assert_eq!(encode_ng_removal_failure(&cause).unwrap(), failure);
        let answer = decode_ng_removal_answer(&failure).unwrap();
        assert_eq!(answer, NgRemovalAnswer::Refused(cause));

        assert!(decode_ng_removal_answer(&request).is_err());
        assert!(decode_ng_removal_request(&response).is_err());
        assert!(decode_ng_removal_answer(&failure[..11]).is_err());
        // Without the mandatory cause
        assert!(decode_ng_removal_answer(&[0x40, 81, 0x00, 3, 0, 0, 0]).is_err());
    }
}
