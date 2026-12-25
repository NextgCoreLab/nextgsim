//! Warning Message Transmission Procedures
//!
//! Implements the public warning signalling of 3GPP TS 38.413 §8.9:
//! Write-Replace Warning (§8.9.1), PWS Cancel (§8.9.2) and PWS Restart
//! Indication (§8.9.3), with the messages of §9.2.8.
//!
//! The AMF sends the two requests; the NG-RAN node parses them and builds the
//! two responses and the restart indication. The other direction of each
//! message is here too, for tests and tools.

use crate::codec::generated::*;
use crate::codec::{decode_ngap_pdu, encode_ngap_pdu, NgapCodecError};
use crate::procedures::initial_ue_message::{
    build_nr_cgi, build_tai, parse_nr_cgi, parse_tai, NrCgi, Tai,
};
use crate::procedures::ng_setup::{build_global_ran_node_id, GnbId};
use bitvec::prelude::*;
use thiserror::Error;

/// Errors of the warning message procedures.
#[derive(Debug, Error)]
pub enum WarningError {
    /// Underlying APER codec error.
    #[error("Codec error: {0}")]
    CodecError(#[from] NgapCodecError),
    /// The PDU was not the expected message.
    #[error("Invalid message type: expected {expected}")]
    InvalidMessageType {
        /// What was expected.
        expected: &'static str,
    },
    /// A mandatory IE is not in the message.
    #[error("Missing mandatory IE {ie_id} in procedure {procedure_code}")]
    MissingMandatoryIe {
        /// Procedure Code of the message.
        procedure_code: u8,
        /// The IE's identity.
        ie_id: u16,
    },
}

/// Message Identifier and Serial Number, which together name one warning
/// message (TS 38.413 §9.3.1.35, §9.3.1.36).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WarningMessageId {
    /// Message Identifier
    pub message_identifier: u16,
    /// Serial Number
    pub serial_number: u16,
}

/// Emergency Area ID (TS 38.413 §9.3.1.48).
pub type EmergencyAreaIdValue = [u8; 3];

/// Warning Area List IE (TS 38.413 §9.3.1.37).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WarningArea {
    /// NR CGI List for Warning
    Cells(Vec<NrCgi>),
    /// TAI List for Warning
    TrackingAreas(Vec<Tai>),
    /// Emergency Area ID List
    EmergencyAreas(Vec<EmergencyAreaIdValue>),
    /// E-UTRA cells, or a list type of a later release: no NR cell is in it.
    NotNr,
}

/// WRITE-REPLACE WARNING REQUEST (TS 38.413 §9.2.8.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteReplaceWarningRequestData {
    /// Message Identifier and Serial Number
    pub id: WarningMessageId,
    /// Warning Area List
    pub area: Option<WarningArea>,
    /// Repetition Period in seconds
    pub repetition_period_s: u32,
    /// Number of Broadcasts Requested
    pub broadcasts_requested: u16,
    /// Warning Type (ETWS primary notification)
    pub warning_type: Option<[u8; 2]>,
    /// Data Coding Scheme
    pub data_coding_scheme: Option<u8>,
    /// Warning Message Contents
    pub contents: Option<Vec<u8>>,
    /// Concurrent Warning Message Indicator
    pub concurrent: bool,
    /// Warning Area Coordinates
    pub area_coordinates: Option<Vec<u8>>,
}

/// PWS CANCEL REQUEST (TS 38.413 §9.2.8.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PwsCancelRequestData {
    /// Message Identifier and Serial Number
    pub id: WarningMessageId,
    /// Warning Area List
    pub area: Option<WarningArea>,
    /// Cancel-All Warning Messages Indicator
    pub cancel_all: bool,
}

/// The NR part of the Broadcast Completed Area List (TS 38.413 §9.3.1.43) and
/// the Broadcast Cancelled Area List (§9.3.1.44); `C` is what is told of a cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BroadcastArea<C> {
    /// Cell ID Broadcast / Cancelled NR
    Cells(Vec<C>),
    /// TAI Broadcast / Cancelled NR
    TrackingAreas(Vec<(Tai, Vec<C>)>),
    /// Emergency Area ID Broadcast / Cancelled NR
    EmergencyAreas(Vec<(EmergencyAreaIdValue, Vec<C>)>),
}

/// A cell of the Broadcast Cancelled Area List.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CancelledCell {
    /// NR CGI
    pub cell: NrCgi,
    /// Number of Broadcasts
    pub broadcasts: u16,
}

/// PWS RESTART INDICATION (TS 38.413 §9.2.8.5).
#[derive(Debug, Clone)]
pub struct PwsRestartIndicationParams {
    /// NR Cell List for Restart
    pub cells: Vec<NrCgi>,
    /// Global RAN Node ID
    pub gnb_id: GnbId,
    /// TAI List for Restart
    pub tracking_areas: Vec<Tai>,
    /// Emergency Area ID List for Restart
    pub emergency_areas: Vec<EmergencyAreaIdValue>,
}

fn bits16(value: u16) -> BitVec<u8, Msb0> {
    BitVec::from_slice(&value.to_be_bytes())
}

fn value_of(bits: &BitVec<u8, Msb0>) -> u16 {
    bits.iter()
        .fold(0, |value, bit| value << 1 | u16::from(*bit))
}

/// `IE!(entry type, id constant, criticality, value)`: one protocol IE.
macro_rules! ie {
    ($entry:ident, $id:ident, $criticality:ident, $value:expr) => {
        $entry {
            id: ProtocolIE_ID($id),
            criticality: Criticality(Criticality::$criticality),
            value: $value,
        }
    };
}

/// The two IEs that start all four Write-Replace and Cancel messages.
macro_rules! message_id_ies {
    ($entry:ident, $values:ident, $message:expr) => {
        vec![
            ie!(
                $entry,
                ID_MESSAGE_IDENTIFIER,
                REJECT,
                $values::Id_MessageIdentifier(MessageIdentifier(bits16(
                    $message.message_identifier
                )))
            ),
            ie!(
                $entry,
                ID_SERIAL_NUMBER,
                REJECT,
                $values::Id_SerialNumber(SerialNumber(bits16($message.serial_number)))
            ),
        ]
    };
}

fn required<T>(value: Option<T>, procedure_code: u8, ie_id: u16) -> Result<T, WarningError> {
    value.ok_or(WarningError::MissingMandatoryIe {
        procedure_code,
        ie_id,
    })
}

fn parse_id(
    message_identifier: Option<u16>,
    serial_number: Option<u16>,
    procedure_code: u8,
) -> Result<WarningMessageId, WarningError> {
    Ok(WarningMessageId {
        message_identifier: required(message_identifier, procedure_code, ID_MESSAGE_IDENTIFIER)?,
        serial_number: required(serial_number, procedure_code, ID_SERIAL_NUMBER)?,
    })
}

fn parse_emergency_area(id: &EmergencyAreaID) -> Option<EmergencyAreaIdValue> {
    id.0.as_slice().try_into().ok()
}

fn parse_warning_area(list: &WarningAreaList) -> WarningArea {
    match list {
        WarningAreaList::NR_CGIListForWarning(cells) => {
            WarningArea::Cells(cells.0.iter().map(parse_nr_cgi).collect())
        }
        WarningAreaList::TAIListForWarning(tais) => {
            WarningArea::TrackingAreas(tais.0.iter().map(parse_tai).collect())
        }
        WarningAreaList::EmergencyAreaIDList(ids) => {
            WarningArea::EmergencyAreas(ids.0.iter().filter_map(parse_emergency_area).collect())
        }
        WarningAreaList::EUTRA_CGIListForWarning(_) | WarningAreaList::Choice_Extensions(_) => {
            WarningArea::NotNr
        }
    }
}

fn build_warning_area(area: &WarningArea) -> WarningAreaList {
    match area {
        WarningArea::Cells(cells) => WarningAreaList::NR_CGIListForWarning(NR_CGIListForWarning(
            cells.iter().map(build_nr_cgi).collect(),
        )),
        WarningArea::TrackingAreas(tais) => WarningAreaList::TAIListForWarning(TAIListForWarning(
            tais.iter().map(build_tai).collect(),
        )),
        WarningArea::EmergencyAreas(ids) => WarningAreaList::EmergencyAreaIDList(
            EmergencyAreaIDList(ids.iter().map(|id| EmergencyAreaID(id.to_vec())).collect()),
        ),
        // One E-UTRA cell of the test PLMN 001/01.
        WarningArea::NotNr => {
            WarningAreaList::EUTRA_CGIListForWarning(EUTRA_CGIListForWarning(vec![EUTRA_CGI {
                plmn_identity: PLMNIdentity(vec![0x00, 0xF1, 0x10]),
                eutra_cell_identity: EUTRACellIdentity(BitVec::repeat(false, 28)),
                ie_extensions: None,
            }]))
        }
    }
}

/// Parse a WRITE-REPLACE WARNING REQUEST from a decoded NGAP PDU.
pub fn parse_write_replace_warning_request(
    pdu: &NGAP_PDU,
) -> Result<WriteReplaceWarningRequestData, WarningError> {
    use WriteReplaceWarningRequestProtocolIEs_EntryValue as Ie;
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        value: InitiatingMessageValue::Id_WriteReplaceWarning(request),
        ..
    }) = pdu
    else {
        return Err(WarningError::InvalidMessageType {
            expected: "WriteReplaceWarningRequest",
        });
    };
    let (mut message_identifier, mut serial_number) = (None, None);
    let (mut period, mut broadcasts) = (None, None);
    let (mut area, mut warning_type, mut data_coding_scheme) = (None, None, None);
    let (mut contents, mut concurrent, mut area_coordinates) = (None, false, None);
    for ie in &request.protocol_i_es.0 {
        match &ie.value {
            Ie::Id_MessageIdentifier(v) => message_identifier = Some(value_of(&v.0)),
            Ie::Id_SerialNumber(v) => serial_number = Some(value_of(&v.0)),
            Ie::Id_WarningAreaList(v) => area = Some(parse_warning_area(v)),
            Ie::Id_RepetitionPeriod(v) => period = Some(v.0),
            Ie::Id_NumberOfBroadcastsRequested(v) => broadcasts = Some(v.0),
            Ie::Id_WarningType(v) => warning_type = v.0.as_slice().try_into().ok(),
            // "not used in the specification. If received, the IE is ignored."
            Ie::Id_WarningSecurityInfo(_) => {}
            Ie::Id_DataCodingScheme(v) => data_coding_scheme = Some(value_of(&v.0) as u8),
            Ie::Id_WarningMessageContents(v) => contents = Some(v.0.clone()),
            Ie::Id_ConcurrentWarningMessageInd(_) => concurrent = true,
            Ie::Id_WarningAreaCoordinates(v) => area_coordinates = Some(v.0.clone()),
        }
    }
    Ok(WriteReplaceWarningRequestData {
        id: parse_id(message_identifier, serial_number, ID_WRITE_REPLACE_WARNING)?,
        area,
        repetition_period_s: required(period, ID_WRITE_REPLACE_WARNING, ID_REPETITION_PERIOD)?,
        broadcasts_requested: required(
            broadcasts,
            ID_WRITE_REPLACE_WARNING,
            ID_NUMBER_OF_BROADCASTS_REQUESTED,
        )?,
        warning_type,
        data_coding_scheme,
        contents,
        concurrent,
        area_coordinates,
    })
}

/// Encode a WRITE-REPLACE WARNING REQUEST (AMF side).
pub fn encode_write_replace_warning_request(
    data: &WriteReplaceWarningRequestData,
) -> Result<Vec<u8>, WarningError> {
    use WriteReplaceWarningRequestProtocolIEs_Entry as Entry;
    use WriteReplaceWarningRequestProtocolIEs_EntryValue as Ie;
    let mut ies = message_id_ies!(Entry, Ie, data.id);
    if let Some(area) = &data.area {
        ies.push(ie!(
            Entry,
            ID_WARNING_AREA_LIST,
            IGNORE,
            Ie::Id_WarningAreaList(build_warning_area(area))
        ));
    }
    ies.push(ie!(
        Entry,
        ID_REPETITION_PERIOD,
        REJECT,
        Ie::Id_RepetitionPeriod(RepetitionPeriod(data.repetition_period_s))
    ));
    ies.push(ie!(
        Entry,
        ID_NUMBER_OF_BROADCASTS_REQUESTED,
        REJECT,
        Ie::Id_NumberOfBroadcastsRequested(NumberOfBroadcastsRequested(data.broadcasts_requested))
    ));
    if let Some(warning_type) = data.warning_type {
        ies.push(ie!(
            Entry,
            ID_WARNING_TYPE,
            IGNORE,
            Ie::Id_WarningType(WarningType(warning_type.to_vec()))
        ));
    }
    if let Some(dcs) = data.data_coding_scheme {
        ies.push(ie!(
            Entry,
            ID_DATA_CODING_SCHEME,
            IGNORE,
            Ie::Id_DataCodingScheme(DataCodingScheme(BitVec::from_slice(&[dcs])))
        ));
    }
    if let Some(contents) = &data.contents {
        ies.push(ie!(
            Entry,
            ID_WARNING_MESSAGE_CONTENTS,
            IGNORE,
            Ie::Id_WarningMessageContents(WarningMessageContents(contents.clone()))
        ));
    }
    if data.concurrent {
        ies.push(ie!(
            Entry,
            ID_CONCURRENT_WARNING_MESSAGE_IND,
            REJECT,
            Ie::Id_ConcurrentWarningMessageInd(ConcurrentWarningMessageInd(
                ConcurrentWarningMessageInd::TRUE
            ))
        ));
    }
    if let Some(coordinates) = &data.area_coordinates {
        ies.push(ie!(
            Entry,
            ID_WARNING_AREA_COORDINATES,
            IGNORE,
            Ie::Id_WarningAreaCoordinates(WarningAreaCoordinates(coordinates.clone()))
        ));
    }
    Ok(encode_ngap_pdu(&NGAP_PDU::InitiatingMessage(
        InitiatingMessage {
            procedure_code: ProcedureCode(ID_WRITE_REPLACE_WARNING),
            criticality: Criticality(Criticality::REJECT),
            value: InitiatingMessageValue::Id_WriteReplaceWarning(WriteReplaceWarningRequest {
                protocol_i_es: WriteReplaceWarningRequestProtocolIEs(ies),
            }),
        },
    ))?)
}

/// Parse a PWS CANCEL REQUEST from a decoded NGAP PDU.
pub fn parse_pws_cancel_request(pdu: &NGAP_PDU) -> Result<PwsCancelRequestData, WarningError> {
    use PWSCancelRequestProtocolIEs_EntryValue as Ie;
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        value: InitiatingMessageValue::Id_PWSCancel(request),
        ..
    }) = pdu
    else {
        return Err(WarningError::InvalidMessageType {
            expected: "PWSCancelRequest",
        });
    };
    let (mut message_identifier, mut serial_number) = (None, None);
    let (mut area, mut cancel_all) = (None, false);
    for ie in &request.protocol_i_es.0 {
        match &ie.value {
            Ie::Id_MessageIdentifier(v) => message_identifier = Some(value_of(&v.0)),
            Ie::Id_SerialNumber(v) => serial_number = Some(value_of(&v.0)),
            Ie::Id_WarningAreaList(v) => area = Some(parse_warning_area(v)),
            Ie::Id_CancelAllWarningMessages(_) => cancel_all = true,
        }
    }
    Ok(PwsCancelRequestData {
        id: parse_id(message_identifier, serial_number, ID_PWS_CANCEL)?,
        area,
        cancel_all,
    })
}

/// Encode a PWS CANCEL REQUEST (AMF side).
pub fn encode_pws_cancel_request(data: &PwsCancelRequestData) -> Result<Vec<u8>, WarningError> {
    use PWSCancelRequestProtocolIEs_Entry as Entry;
    use PWSCancelRequestProtocolIEs_EntryValue as Ie;
    let mut ies = message_id_ies!(Entry, Ie, data.id);
    if let Some(area) = &data.area {
        ies.push(ie!(
            Entry,
            ID_WARNING_AREA_LIST,
            IGNORE,
            Ie::Id_WarningAreaList(build_warning_area(area))
        ));
    }
    if data.cancel_all {
        ies.push(ie!(
            Entry,
            ID_CANCEL_ALL_WARNING_MESSAGES,
            REJECT,
            Ie::Id_CancelAllWarningMessages(CancelAllWarningMessages(
                CancelAllWarningMessages::TRUE
            ))
        ));
    }
    Ok(encode_ngap_pdu(&NGAP_PDU::InitiatingMessage(
        InitiatingMessage {
            procedure_code: ProcedureCode(ID_PWS_CANCEL),
            criticality: Criticality(Criticality::REJECT),
            value: InitiatingMessageValue::Id_PWSCancel(PWSCancelRequest {
                protocol_i_es: PWSCancelRequestProtocolIEs(ies),
            }),
        },
    ))?)
}

fn build_completed_area(area: &BroadcastArea<NrCgi>) -> BroadcastCompletedAreaList {
    match area {
        BroadcastArea::Cells(cells) => {
            BroadcastCompletedAreaList::CellIDBroadcastNR(CellIDBroadcastNR(
                cells
                    .iter()
                    .map(|cell| CellIDBroadcastNR_Item {
                        nr_cgi: build_nr_cgi(cell),
                        ie_extensions: None,
                    })
                    .collect(),
            ))
        }
        BroadcastArea::TrackingAreas(areas) => {
            BroadcastCompletedAreaList::TAIBroadcastNR(TAIBroadcastNR(
                areas
                    .iter()
                    .map(|(tai, cells)| TAIBroadcastNR_Item {
                        tai: build_tai(tai),
                        completed_cells_in_tai_nr: CompletedCellsInTAI_NR(
                            cells
                                .iter()
                                .map(|cell| CompletedCellsInTAI_NR_Item {
                                    nr_cgi: build_nr_cgi(cell),
                                    ie_extensions: None,
                                })
                                .collect(),
                        ),
                        ie_extensions: None,
                    })
                    .collect(),
            ))
        }
        BroadcastArea::EmergencyAreas(areas) => {
            BroadcastCompletedAreaList::EmergencyAreaIDBroadcastNR(EmergencyAreaIDBroadcastNR(
                areas
                    .iter()
                    .map(|(id, cells)| EmergencyAreaIDBroadcastNR_Item {
                        emergency_area_id: EmergencyAreaID(id.to_vec()),
                        completed_cells_in_eai_nr: CompletedCellsInEAI_NR(
                            cells
                                .iter()
                                .map(|cell| CompletedCellsInEAI_NR_Item {
                                    nr_cgi: build_nr_cgi(cell),
                                    ie_extensions: None,
                                })
                                .collect(),
                        ),
                        ie_extensions: None,
                    })
                    .collect(),
            ))
        }
    }
}

fn build_cancelled_area(area: &BroadcastArea<CancelledCell>) -> BroadcastCancelledAreaList {
    match area {
        BroadcastArea::Cells(cells) => {
            BroadcastCancelledAreaList::CellIDCancelledNR(CellIDCancelledNR(
                cells
                    .iter()
                    .map(|c| CellIDCancelledNR_Item {
                        nr_cgi: build_nr_cgi(&c.cell),
                        number_of_broadcasts: NumberOfBroadcasts(c.broadcasts),
                        ie_extensions: None,
                    })
                    .collect(),
            ))
        }
        BroadcastArea::TrackingAreas(areas) => {
            BroadcastCancelledAreaList::TAICancelledNR(TAICancelledNR(
                areas
                    .iter()
                    .map(|(tai, cells)| TAICancelledNR_Item {
                        tai: build_tai(tai),
                        cancelled_cells_in_tai_nr: CancelledCellsInTAI_NR(
                            cells
                                .iter()
                                .map(|c| CancelledCellsInTAI_NR_Item {
                                    nr_cgi: build_nr_cgi(&c.cell),
                                    number_of_broadcasts: NumberOfBroadcasts(c.broadcasts),
                                    ie_extensions: None,
                                })
                                .collect(),
                        ),
                        ie_extensions: None,
                    })
                    .collect(),
            ))
        }
        BroadcastArea::EmergencyAreas(areas) => {
            BroadcastCancelledAreaList::EmergencyAreaIDCancelledNR(EmergencyAreaIDCancelledNR(
                areas
                    .iter()
                    .map(|(id, cells)| EmergencyAreaIDCancelledNR_Item {
                        emergency_area_id: EmergencyAreaID(id.to_vec()),
                        cancelled_cells_in_eai_nr: CancelledCellsInEAI_NR(
                            cells
                                .iter()
                                .map(|c| CancelledCellsInEAI_NR_Item {
                                    nr_cgi: build_nr_cgi(&c.cell),
                                    number_of_broadcasts: NumberOfBroadcasts(c.broadcasts),
                                    ie_extensions: None,
                                })
                                .collect(),
                        ),
                        ie_extensions: None,
                    })
                    .collect(),
            ))
        }
    }
}

/// Encode a WRITE-REPLACE WARNING RESPONSE. Without `completed` the AMF
/// considers the broadcast unsuccessful in all cells of this node (§8.9.1.2).
pub fn encode_write_replace_warning_response(
    id: WarningMessageId,
    completed: Option<&BroadcastArea<NrCgi>>,
) -> Result<Vec<u8>, WarningError> {
    use WriteReplaceWarningResponseProtocolIEs_Entry as Entry;
    use WriteReplaceWarningResponseProtocolIEs_EntryValue as Ie;
    let mut ies = message_id_ies!(Entry, Ie, id);
    if let Some(area) = completed {
        ies.push(ie!(
            Entry,
            ID_BROADCAST_COMPLETED_AREA_LIST,
            IGNORE,
            Ie::Id_BroadcastCompletedAreaList(build_completed_area(area))
        ));
    }
    Ok(encode_ngap_pdu(&NGAP_PDU::SuccessfulOutcome(
        SuccessfulOutcome {
            procedure_code: ProcedureCode(ID_WRITE_REPLACE_WARNING),
            criticality: Criticality(Criticality::REJECT),
            value: SuccessfulOutcomeValue::Id_WriteReplaceWarning(WriteReplaceWarningResponse {
                protocol_i_es: WriteReplaceWarningResponseProtocolIEs(ies),
            }),
        },
    ))?)
}

/// Encode a PWS CANCEL RESPONSE. Without `cancelled` the AMF considers that
/// this node had no ongoing broadcast of the message (§8.9.2.2).
pub fn encode_pws_cancel_response(
    id: WarningMessageId,
    cancelled: Option<&BroadcastArea<CancelledCell>>,
) -> Result<Vec<u8>, WarningError> {
    use PWSCancelResponseProtocolIEs_Entry as Entry;
    use PWSCancelResponseProtocolIEs_EntryValue as Ie;
    let mut ies = message_id_ies!(Entry, Ie, id);
    if let Some(area) = cancelled {
        ies.push(ie!(
            Entry,
            ID_BROADCAST_CANCELLED_AREA_LIST,
            IGNORE,
            Ie::Id_BroadcastCancelledAreaList(build_cancelled_area(area))
        ));
    }
    Ok(encode_ngap_pdu(&NGAP_PDU::SuccessfulOutcome(
        SuccessfulOutcome {
            procedure_code: ProcedureCode(ID_PWS_CANCEL),
            criticality: Criticality(Criticality::REJECT),
            value: SuccessfulOutcomeValue::Id_PWSCancel(PWSCancelResponse {
                protocol_i_es: PWSCancelResponseProtocolIEs(ies),
            }),
        },
    ))?)
}

/// Encode a PWS RESTART INDICATION.
pub fn encode_pws_restart_indication(
    params: &PwsRestartIndicationParams,
) -> Result<Vec<u8>, WarningError> {
    use PWSRestartIndicationProtocolIEs_Entry as Entry;
    use PWSRestartIndicationProtocolIEs_EntryValue as Ie;
    let mut ies = vec![
        ie!(
            Entry,
            ID_CELL_ID_LIST_FOR_RESTART,
            REJECT,
            Ie::Id_CellIDListForRestart(CellIDListForRestart::NR_CGIListforRestart(NR_CGIList(
                params.cells.iter().map(build_nr_cgi).collect()
            )))
        ),
        ie!(
            Entry,
            ID_GLOBAL_RAN_NODE_ID,
            REJECT,
            Ie::Id_GlobalRANNodeID(build_global_ran_node_id(&params.gnb_id))
        ),
        ie!(
            Entry,
            ID_TAI_LIST_FOR_RESTART,
            REJECT,
            Ie::Id_TAIListForRestart(TAIListForRestart(
                params.tracking_areas.iter().map(build_tai).collect()
            ))
        ),
    ];
    if !params.emergency_areas.is_empty() {
        ies.push(ie!(
            Entry,
            ID_EMERGENCY_AREA_ID_LIST_FOR_RESTART,
            REJECT,
            Ie::Id_EmergencyAreaIDListForRestart(EmergencyAreaIDListForRestart(
                params
                    .emergency_areas
                    .iter()
                    .map(|id| EmergencyAreaID(id.to_vec()))
                    .collect()
            ))
        ));
    }
    Ok(encode_ngap_pdu(&NGAP_PDU::InitiatingMessage(
        InitiatingMessage {
            procedure_code: ProcedureCode(ID_PWS_RESTART_INDICATION),
            criticality: Criticality(Criticality::IGNORE),
            value: InitiatingMessageValue::Id_PWSRestartIndication(PWSRestartIndication {
                protocol_i_es: PWSRestartIndicationProtocolIEs(ies),
            }),
        },
    ))?)
}

/// Decode a WRITE-REPLACE WARNING RESPONSE (AMF side): the message and the
/// Broadcast Completed Area List, when it has one of NR cells.
pub fn decode_write_replace_warning_response(
    bytes: &[u8],
) -> Result<(WarningMessageId, Option<BroadcastArea<NrCgi>>), WarningError> {
    use WriteReplaceWarningResponseProtocolIEs_EntryValue as Ie;
    let NGAP_PDU::SuccessfulOutcome(SuccessfulOutcome {
        value: SuccessfulOutcomeValue::Id_WriteReplaceWarning(response),
        ..
    }) = decode_ngap_pdu(bytes)?
    else {
        return Err(WarningError::InvalidMessageType {
            expected: "WriteReplaceWarningResponse",
        });
    };
    let (mut message_identifier, mut serial_number, mut area) = (None, None, None);
    for ie in &response.protocol_i_es.0 {
        match &ie.value {
            Ie::Id_MessageIdentifier(v) => message_identifier = Some(value_of(&v.0)),
            Ie::Id_SerialNumber(v) => serial_number = Some(value_of(&v.0)),
            Ie::Id_BroadcastCompletedAreaList(v) => area = parse_completed_area(v),
            Ie::Id_CriticalityDiagnostics(_) => {}
        }
    }
    let id = parse_id(message_identifier, serial_number, ID_WRITE_REPLACE_WARNING)?;
    Ok((id, area))
}

fn parse_completed_area(list: &BroadcastCompletedAreaList) -> Option<BroadcastArea<NrCgi>> {
    match list {
        BroadcastCompletedAreaList::CellIDBroadcastNR(cells) => Some(BroadcastArea::Cells(
            cells.0.iter().map(|c| parse_nr_cgi(&c.nr_cgi)).collect(),
        )),
        BroadcastCompletedAreaList::TAIBroadcastNR(areas) => Some(BroadcastArea::TrackingAreas(
            areas
                .0
                .iter()
                .map(|area| {
                    let cells = &area.completed_cells_in_tai_nr.0;
                    (
                        parse_tai(&area.tai),
                        cells.iter().map(|c| parse_nr_cgi(&c.nr_cgi)).collect(),
                    )
                })
                .collect(),
        )),
        BroadcastCompletedAreaList::EmergencyAreaIDBroadcastNR(areas) => {
            Some(BroadcastArea::EmergencyAreas(
                areas
                    .0
                    .iter()
                    .filter_map(|area| {
                        let cells = &area.completed_cells_in_eai_nr.0;
                        Some((
                            parse_emergency_area(&area.emergency_area_id)?,
                            cells.iter().map(|c| parse_nr_cgi(&c.nr_cgi)).collect(),
                        ))
                    })
                    .collect(),
            ))
        }
        _ => None,
    }
}

/// Decode a PWS CANCEL RESPONSE (AMF side): the message and the Broadcast
/// Cancelled Area List, when it has one of NR cells.
pub fn decode_pws_cancel_response(
    bytes: &[u8],
) -> Result<(WarningMessageId, Option<BroadcastArea<CancelledCell>>), WarningError> {
    use PWSCancelResponseProtocolIEs_EntryValue as Ie;
    let NGAP_PDU::SuccessfulOutcome(SuccessfulOutcome {
        value: SuccessfulOutcomeValue::Id_PWSCancel(response),
        ..
    }) = decode_ngap_pdu(bytes)?
    else {
        return Err(WarningError::InvalidMessageType {
            expected: "PWSCancelResponse",
        });
    };
    let (mut message_identifier, mut serial_number, mut area) = (None, None, None);
    for ie in &response.protocol_i_es.0 {
        match &ie.value {
            Ie::Id_MessageIdentifier(v) => message_identifier = Some(value_of(&v.0)),
            Ie::Id_SerialNumber(v) => serial_number = Some(value_of(&v.0)),
            Ie::Id_BroadcastCancelledAreaList(v) => area = parse_cancelled_area(v),
            Ie::Id_CriticalityDiagnostics(_) => {}
        }
    }
    let id = parse_id(message_identifier, serial_number, ID_PWS_CANCEL)?;
    Ok((id, area))
}

fn parse_cancelled_area(list: &BroadcastCancelledAreaList) -> Option<BroadcastArea<CancelledCell>> {
    fn cell(cgi: &NR_CGI, broadcasts: &NumberOfBroadcasts) -> CancelledCell {
        CancelledCell {
            cell: parse_nr_cgi(cgi),
            broadcasts: broadcasts.0,
        }
    }
    match list {
        BroadcastCancelledAreaList::CellIDCancelledNR(cells) => Some(BroadcastArea::Cells(
            cells
                .0
                .iter()
                .map(|c| cell(&c.nr_cgi, &c.number_of_broadcasts))
                .collect(),
        )),
        BroadcastCancelledAreaList::TAICancelledNR(areas) => Some(BroadcastArea::TrackingAreas(
            areas
                .0
                .iter()
                .map(|area| {
                    let cells = &area.cancelled_cells_in_tai_nr.0;
                    (
                        parse_tai(&area.tai),
                        cells
                            .iter()
                            .map(|c| cell(&c.nr_cgi, &c.number_of_broadcasts))
                            .collect(),
                    )
                })
                .collect(),
        )),
        BroadcastCancelledAreaList::EmergencyAreaIDCancelledNR(areas) => {
            Some(BroadcastArea::EmergencyAreas(
                areas
                    .0
                    .iter()
                    .filter_map(|area| {
                        let cells = &area.cancelled_cells_in_eai_nr.0;
                        Some((
                            parse_emergency_area(&area.emergency_area_id)?,
                            cells
                                .iter()
                                .map(|c| cell(&c.nr_cgi, &c.number_of_broadcasts))
                                .collect(),
                        ))
                    })
                    .collect(),
            ))
        }
        _ => None,
    }
}

/// Whether the PDU is a PWS RESTART INDICATION.
pub fn is_pws_restart_indication(pdu: &NGAP_PDU) -> bool {
    matches!(
        pdu,
        NGAP_PDU::InitiatingMessage(InitiatingMessage {
            value: InitiatingMessageValue::Id_PWSRestartIndication(_),
            ..
        })
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLMN: [u8; 3] = [0x00, 0xF1, 0x10];

    fn cell(nci: u64) -> NrCgi {
        NrCgi {
            plmn_identity: PLMN,
            nr_cell_identity: nci,
        }
    }

    fn tai(tac: u8) -> Tai {
        Tai {
            plmn_identity: PLMN,
            tac: [0, 0, tac],
        }
    }

    fn id(message_identifier: u16, serial_number: u16) -> WarningMessageId {
        WarningMessageId {
            message_identifier,
            serial_number,
        }
    }

    fn tsunami() -> WriteReplaceWarningRequestData {
        WriteReplaceWarningRequestData {
            id: id(0x1234, 0x5678),
            area: None,
            repetition_period_s: 32,
            broadcasts_requested: 3,
            warning_type: None,
            data_coding_scheme: Some(0x01),
            contents: Some(b"TSUNAMI".to_vec()),
            concurrent: false,
            area_coordinates: None,
        }
    }

    /// The octets are worked out by hand from X.691, not taken from this encoder.
    #[test]
    fn a_write_replace_warning_request_is_read_from_its_octets_900() {
        let octets = [
            0x00, 0x33, 0x00, 0x2d, // initiatingMessage, 51, reject, length 45
            0x00, 0x00, 0x06, // six IEs
            0x00, 0x23, 0x00, 0x02, 0x12, 0x34, // MessageIdentifier
            0x00, 0x5f, 0x00, 0x02, 0x56, 0x78, // SerialNumber
            0x00, 0x57, 0x00, 0x02, 0x00, 0x20, // RepetitionPeriod 32
            0x00, 0x2f, 0x00, 0x02, 0x00, 0x03, // NumberOfBroadcastsRequested
            0x00, 0x14, 0x40, 0x01, 0x01, // DataCodingScheme, ignore
            0x00, 0x7b, 0x40, 0x09, 0x00, 0x06, // WarningMessageContents, 7 octets
            b'T', b'S', b'U', b'N', b'A', b'M', b'I',
        ];
        let pdu = decode_ngap_pdu(&octets).expect("decode");
        assert_eq!(
            parse_write_replace_warning_request(&pdu).expect("parse"),
            tsunami()
        );
        assert_eq!(
            encode_write_replace_warning_request(&tsunami()).expect("encode"),
            octets
        );
        assert!(parse_pws_cancel_request(&pdu).is_err());
    }

    /// Each optional IE and each kind of Warning Area List arrives.
    #[test]
    fn every_ie_of_a_write_replace_warning_request_is_read_900() {
        for area in [
            WarningArea::Cells(vec![cell(1), cell(0xF_FFFF_FFFF)]),
            WarningArea::TrackingAreas(vec![tai(1), tai(2)]),
            WarningArea::EmergencyAreas(vec![[1, 2, 3], [4, 5, 6]]),
            WarningArea::NotNr,
        ] {
            let request = WriteReplaceWarningRequestData {
                area: Some(area),
                repetition_period_s: 131_071,
                broadcasts_requested: 65_535,
                warning_type: Some([0x05, 0x80]),
                contents: Some(vec![0xA5; 9600]),
                concurrent: true,
                area_coordinates: Some(vec![0x5A; 1024]),
                ..tsunami()
            };
            let octets = encode_write_replace_warning_request(&request).expect("encode");
            let pdu = decode_ngap_pdu(&octets).expect("decode");
            assert_eq!(
                parse_write_replace_warning_request(&pdu).expect("parse"),
                request
            );
        }
    }

    #[test]
    fn a_missing_mandatory_ie_is_named_900() {
        for (ie_id, left_out) in [
            (ID_MESSAGE_IDENTIFIER, 0),
            (ID_SERIAL_NUMBER, 1),
            (ID_REPETITION_PERIOD, 2),
            (ID_NUMBER_OF_BROADCASTS_REQUESTED, 3),
        ] {
            let octets = encode_write_replace_warning_request(&tsunami()).expect("encode");
            let mut pdu = decode_ngap_pdu(&octets).expect("decode");
            if let NGAP_PDU::InitiatingMessage(InitiatingMessage {
                value: InitiatingMessageValue::Id_WriteReplaceWarning(request),
                ..
            }) = &mut pdu
            {
                request.protocol_i_es.0.remove(left_out);
            }
            let missing = parse_write_replace_warning_request(&pdu);
            assert!(
                matches!(
                    missing,
                    Err(WarningError::MissingMandatoryIe { procedure_code: 51, ie_id: named })
                        if named == ie_id
                ),
                "{missing:?}"
            );
        }
        let cancel = PwsCancelRequestData {
            id: id(1, 2),
            area: None,
            cancel_all: false,
        };
        for (ie_id, left_out) in [(ID_MESSAGE_IDENTIFIER, 0), (ID_SERIAL_NUMBER, 1)] {
            let octets = encode_pws_cancel_request(&cancel).expect("encode");
            let mut pdu = decode_ngap_pdu(&octets).expect("decode");
            if let NGAP_PDU::InitiatingMessage(InitiatingMessage {
                value: InitiatingMessageValue::Id_PWSCancel(request),
                ..
            }) = &mut pdu
            {
                request.protocol_i_es.0.remove(left_out);
            }
            assert!(matches!(
                parse_pws_cancel_request(&pdu),
                Err(WarningError::MissingMandatoryIe { procedure_code: 32, ie_id: named })
                    if named == ie_id
            ));
        }
    }

    #[test]
    fn a_pws_cancel_request_is_read_from_its_octets_900() {
        let octets = [
            0x00, 0x20, 0x00, 0x14, // initiatingMessage, 32, reject, length 20
            0x00, 0x00, 0x03, //
            0x00, 0x23, 0x00, 0x02, 0xa3, 0x96, //
            0x00, 0x5f, 0x00, 0x02, 0xc3, 0x96, //
            0x00, 0x0e, 0x00, 0x01, 0x00, // CancelAllWarningMessages true
        ];
        let pdu = decode_ngap_pdu(&octets).expect("decode");
        assert_eq!(
            parse_pws_cancel_request(&pdu).expect("parse"),
            PwsCancelRequestData {
                id: id(0xA396, 0xC396),
                area: None,
                cancel_all: true,
            }
        );
        let one_area = PwsCancelRequestData {
            id: id(1, 2),
            area: Some(WarningArea::TrackingAreas(vec![tai(7)])),
            cancel_all: false,
        };
        let pdu = decode_ngap_pdu(&encode_pws_cancel_request(&one_area).expect("encode"))
            .expect("decode");
        assert_eq!(parse_pws_cancel_request(&pdu).expect("parse"), one_area);
        assert!(parse_write_replace_warning_request(&pdu).is_err());
    }

    #[test]
    fn a_write_replace_warning_response_is_the_worked_octets_900() {
        let cells = BroadcastArea::Cells(vec![cell(0x399)]);
        assert_eq!(
            encode_write_replace_warning_response(id(0xE396, 0x1397), Some(&cells))
                .expect("encode"),
            [
                0x20, 0x33, 0x00, 0x1f, // successfulOutcome, 51, reject, length 31
                0x00, 0x00, 0x03, //
                0x00, 0x23, 0x00, 0x02, 0xe3, 0x96, //
                0x00, 0x5f, 0x00, 0x02, 0x13, 0x97, //
                0x00, 0x0d, 0x40, 0x0c, // BroadcastCompletedAreaList, ignore, length 12
                0x60, 0x00, 0x00, // cellIDBroadcastNR `011`, count-1 0
                0x00, 0x00, 0xf1, 0x10, 0x00, 0x00, 0x00, 0x39, 0x90, // item + NR-CGI
            ]
        );
    }

    #[test]
    fn a_pws_cancel_response_without_an_area_is_the_worked_octets_900() {
        assert_eq!(
            encode_pws_cancel_response(id(0xB399, 0xC399), None).expect("encode"),
            [
                0x20, 0x20, 0x00, 0x0f, 0x00, 0x00, 0x02, // successfulOutcome, 32, reject
                0x00, 0x23, 0x00, 0x02, 0xb3, 0x99, //
                0x00, 0x5f, 0x00, 0x02, 0xc3, 0x99,
            ]
        );
    }

    /// Each kind of area list, in both responses.
    #[test]
    fn the_areas_of_both_responses_round_trip_900() {
        let message = id(0x1112, 0x4001);
        for area in [
            None,
            Some(BroadcastArea::Cells(vec![cell(1), cell(2)])),
            Some(BroadcastArea::TrackingAreas(vec![(tai(1), vec![cell(1)])])),
            Some(BroadcastArea::EmergencyAreas(vec![
                ([1, 2, 3], vec![cell(1)]),
                ([4, 5, 6], vec![cell(1), cell(2)]),
            ])),
        ] {
            let octets =
                encode_write_replace_warning_response(message, area.as_ref()).expect("encode");
            assert_eq!(
                decode_write_replace_warning_response(&octets).expect("decode"),
                (message, area)
            );
        }
        let ended = |nci, broadcasts| CancelledCell {
            cell: cell(nci),
            broadcasts,
        };
        for area in [
            None,
            Some(BroadcastArea::Cells(vec![ended(1, 0), ended(2, 65_535)])),
            Some(BroadcastArea::TrackingAreas(vec![(
                tai(1),
                vec![ended(1, 3)],
            )])),
            Some(BroadcastArea::EmergencyAreas(vec![(
                [1, 2, 3],
                vec![ended(1, 4)],
            )])),
        ] {
            let octets = encode_pws_cancel_response(message, area.as_ref()).expect("encode");
            assert_eq!(
                decode_pws_cancel_response(&octets).expect("decode"),
                (message, area)
            );
        }
    }

    #[test]
    fn a_pws_restart_indication_is_the_worked_octets_900() {
        let mut params = PwsRestartIndicationParams {
            cells: vec![cell(0x686)],
            gnb_id: GnbId {
                plmn_identity: PLMN,
                gnb_id_value: 0x686,
                gnb_id_length: 32,
            },
            tracking_areas: vec![tai(0x74)],
            emergency_areas: Vec::new(),
        };
        let octets = encode_pws_restart_indication(&params).expect("encode");
        assert_eq!(
            octets,
            [
                0x00, 0x22, 0x40, 0x2d, 0x00, 0x00, 0x03, // initiatingMessage, 34, ignore, 45
                // CellIDListForRestart (reject, 12): nR `01`, count-1 0, NR-CGI
                0x00, 0x10, 0x00, 0x0c, 0x40, 0x00, 0x00, 0x00, 0x00, 0xf1, 0x10, 0x00, 0x00, 0x00,
                0x68, 0x60, //
                // GlobalRANNodeID (reject, 9): gNB-ID of 32 bits
                0x00, 0x1b, 0x00, 0x09, 0x00, 0x00, 0xf1, 0x10, 0x50, 0x00, 0x00, 0x06, 0x86,
                // TAIListForRestart (reject, 9): count-1 0, PLMN, TAC
                0x00, 0x68, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0xf1, 0x10, 0x00, 0x00, 0x74,
            ]
        );
        params.emergency_areas = vec![[1, 2, 3]];
        let with_area = encode_pws_restart_indication(&params).expect("encode");
        let pdu = decode_ngap_pdu(&with_area).expect("decode");
        assert!(is_pws_restart_indication(&pdu));
        assert!(with_area.ends_with(&[1, 2, 3]));
    }
}
