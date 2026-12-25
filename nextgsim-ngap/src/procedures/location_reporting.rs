//! Location Reporting Procedures (TS 38.413 §8.12)
//!
//! The AMF asks the NG-RAN node for the location of a UE with LOCATION REPORTING
//! CONTROL (§8.12.1), or with the same request type IE in INITIAL CONTEXT SETUP
//! REQUEST and HANDOVER REQUEST. The node answers with LOCATION REPORT (§8.12.3)
//! or with LOCATION REPORTING FAILURE INDICATION (§8.12.2).

use crate::codec::generated::*;
use crate::codec::{decode_ngap_pdu, encode_ngap_pdu, NgapCodecError};
use crate::procedures::initial_ue_message::UserLocationInfoNr;
use crate::procedures::nas_transport::build_user_location_info;
use crate::procedures::ng_setup::GnbId;
use crate::procedures::ue_context_release::{build_cause, UeContextReleaseCause};
use bitvec::prelude::*;
use thiserror::Error;

/// Errors of the location reporting messages.
#[derive(Debug, Error)]
pub enum LocationReportingError {
    /// Underlying APER codec error.
    #[error("Codec error: {0}")]
    CodecError(#[from] NgapCodecError),
    /// The PDU is another message.
    #[error("not a LOCATION REPORTING CONTROL")]
    InvalidMessageType,
    /// A mandatory IE is missing.
    #[error("Missing mandatory IE: {0}")]
    MissingMandatoryIe(&'static str),
}

/// The Event Type of a Location Reporting Request Type (TS 38.413 §9.3.1.65).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocationEvent {
    /// One report now
    Direct,
    /// Report now and at each change of the serving cell
    ChangeOfServingCell,
    /// Report the presence in the areas of interest
    PresenceInArea,
    /// Stop [`Self::ChangeOfServingCell`]
    StopChangeOfServingCell,
    /// Stop [`Self::PresenceInArea`] for one area
    StopPresenceInArea,
    /// Cancel all location reporting for the UE
    Cancel,
    /// [`Self::ChangeOfServingCell`] and [`Self::PresenceInArea`] in one request
    ChangeOfServingCellAndPresence,
    /// A value this node does not support
    Other(u8),
}

impl LocationEvent {
    /// The first extension value, newer than the ASN.1 module of this crate.
    const CHANGE_AND_PRESENCE: u8 = EventType::CANCEL_LOCATION_REPORTING_FOR_THE_UE + 1;

    fn value(self) -> u8 {
        match self {
            Self::Direct => EventType::DIRECT,
            Self::ChangeOfServingCell => EventType::CHANGE_OF_SERVE_CELL,
            Self::PresenceInArea => EventType::UE_PRESENCE_IN_AREA_OF_INTEREST,
            Self::StopChangeOfServingCell => EventType::STOP_CHANGE_OF_SERVE_CELL,
            Self::StopPresenceInArea => EventType::STOP_UE_PRESENCE_IN_AREA_OF_INTEREST,
            Self::Cancel => EventType::CANCEL_LOCATION_REPORTING_FOR_THE_UE,
            Self::ChangeOfServingCellAndPresence => Self::CHANGE_AND_PRESENCE,
            Self::Other(value) => value,
        }
    }

    /// Whether the Area of Interest List belongs to this event type (§8.12.1.3).
    pub fn has_areas(self) -> bool {
        matches!(
            self,
            Self::PresenceInArea | Self::ChangeOfServingCellAndPresence
        )
    }
}

impl From<u8> for LocationEvent {
    fn from(value: u8) -> Self {
        match value {
            EventType::DIRECT => Self::Direct,
            EventType::CHANGE_OF_SERVE_CELL => Self::ChangeOfServingCell,
            EventType::UE_PRESENCE_IN_AREA_OF_INTEREST => Self::PresenceInArea,
            EventType::STOP_CHANGE_OF_SERVE_CELL => Self::StopChangeOfServingCell,
            EventType::STOP_UE_PRESENCE_IN_AREA_OF_INTEREST => Self::StopPresenceInArea,
            EventType::CANCEL_LOCATION_REPORTING_FOR_THE_UE => Self::Cancel,
            Self::CHANGE_AND_PRESENCE => Self::ChangeOfServingCellAndPresence,
            other => Self::Other(other),
        }
    }
}

/// An area of interest (TS 38.413 §9.3.1.66) and the reference ID of its request.
///
/// The area keeps its received form, because a report carries it back.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestedArea {
    /// Location Reporting Reference ID
    pub reference_id: u8,
    /// The area
    pub area: AreaOfInterest,
}

impl RequestedArea {
    /// Whether the cell at `location` of the gNB `gnb` is in this area.
    pub fn contains(&self, gnb: &GnbId, location: &UserLocationInfoNr) -> bool {
        let area = &self.area;
        area.area_of_interest_tai_list
            .iter()
            .flat_map(|list| &list.0)
            .any(|item| {
                item.tai.plmn_identity.0 == location.tai.plmn_identity
                    && item.tai.tac.0 == location.tai.tac
            })
            || area
                .area_of_interest_cell_list
                .iter()
                .flat_map(|list| &list.0)
                .any(|item| {
                    matches!(&item.ngran_cgi, NGRAN_CGI::NR_CGI(cgi)
                        if cgi.plmn_identity.0 == location.nr_cgi.plmn_identity
                            && cgi.nr_cell_identity.0.load_be::<u64>()
                                == location.nr_cgi.nr_cell_identity)
                })
            || area
                .area_of_interest_ran_node_list
                .iter()
                .flat_map(|list| &list.0)
                .any(|item| is_gnb(&item.global_ran_node_id, gnb))
    }
}

fn is_gnb(node: &GlobalRANNodeID, gnb: &GnbId) -> bool {
    let GlobalRANNodeID::GlobalGNB_ID(node) = node else {
        return false;
    };
    let GNB_ID::GNB_ID(id) = &node.gnb_id else {
        return false;
    };
    node.plmn_identity.0 == gnb.plmn_identity
        && id.0.len() == usize::from(gnb.gnb_id_length)
        && id.0.load_be::<u32>() == gnb.gnb_id_value
}

/// A Location Reporting Request Type IE (TS 38.413 §9.3.1.65).
#[derive(Debug, Clone, PartialEq)]
pub struct LocationReportingRequest {
    /// Event Type
    pub event: LocationEvent,
    /// Area of Interest List; empty when absent
    pub areas: Vec<RequestedArea>,
    /// Location Reporting Reference ID to be Cancelled
    pub cancelled_reference_id: Option<u8>,
}

/// A parsed LOCATION REPORTING CONTROL.
#[derive(Debug, Clone)]
pub struct LocationReportingControlData {
    /// AMF UE NGAP ID
    pub amf_ue_ngap_id: u64,
    /// RAN UE NGAP ID
    pub ran_ue_ngap_id: u32,
    /// What the AMF asks for
    pub request: LocationReportingRequest,
}

/// Whether the UE is in an area of interest (TS 38.413 §9.3.1.67).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AreaPresence {
    /// Inside the area
    In,
    /// Outside the area
    Out,
}

/// Parameters of a LOCATION REPORT.
#[derive(Debug, Clone)]
pub struct LocationReportParams {
    /// AMF UE NGAP ID
    pub amf_ue_ngap_id: u64,
    /// RAN UE NGAP ID
    pub ran_ue_ngap_id: u32,
    /// The location; with a time stamp when it is the last known one
    pub location: UserLocationInfoNr,
    /// The event type the report refers to
    pub event: LocationEvent,
    /// The areas the report refers to, each with the presence of the UE
    pub areas: Vec<(RequestedArea, AreaPresence)>,
}

/// Reads a Location Reporting Request Type IE.
pub(crate) fn parse_location_reporting_request(
    ie: &LocationReportingRequestType,
) -> LocationReportingRequest {
    LocationReportingRequest {
        event: ie.event_type.0.into(),
        areas: ie
            .area_of_interest_list
            .iter()
            .flat_map(|list| &list.0)
            .map(|item| RequestedArea {
                reference_id: item.location_reporting_reference_id.0,
                area: item.area_of_interest.clone(),
            })
            .collect(),
        cancelled_reference_id: ie
            .location_reporting_reference_id_to_be_cancelled
            .as_ref()
            .map(|id| id.0),
    }
}

/// Builds a Location Reporting Request Type IE.
pub fn build_location_reporting_request(
    request: &LocationReportingRequest,
) -> LocationReportingRequestType {
    let areas: Vec<_> = request
        .areas
        .iter()
        .map(|area| AreaOfInterestItem {
            area_of_interest: area.area.clone(),
            location_reporting_reference_id: LocationReportingReferenceID(area.reference_id),
            ie_extensions: None,
        })
        .collect();
    LocationReportingRequestType {
        event_type: EventType(request.event.value()),
        report_area: ReportArea(ReportArea::CELL),
        area_of_interest_list: (!areas.is_empty()).then_some(AreaOfInterestList(areas)),
        location_reporting_reference_id_to_be_cancelled: request
            .cancelled_reference_id
            .map(LocationReportingReferenceID),
        ie_extensions: None,
    }
}

/// Reads a LOCATION REPORTING CONTROL from an NGAP PDU.
pub fn parse_location_reporting_control(
    pdu: &NGAP_PDU,
) -> Result<LocationReportingControlData, LocationReportingError> {
    use LocationReportingControlProtocolIEs_EntryValue as Value;
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        value: InitiatingMessageValue::Id_LocationReportingControl(control),
        ..
    }) = pdu
    else {
        return Err(LocationReportingError::InvalidMessageType);
    };
    let (mut amf_ue_ngap_id, mut ran_ue_ngap_id, mut request) = (None, None, None);
    for ie in &control.protocol_i_es.0 {
        match &ie.value {
            Value::Id_AMF_UE_NGAP_ID(id) => amf_ue_ngap_id = Some(id.0),
            Value::Id_RAN_UE_NGAP_ID(id) => ran_ue_ngap_id = Some(id.0),
            Value::Id_LocationReportingRequestType(ie) => {
                request = Some(parse_location_reporting_request(ie));
            }
        }
    }
    let missing = LocationReportingError::MissingMandatoryIe;
    Ok(LocationReportingControlData {
        amf_ue_ngap_id: amf_ue_ngap_id.ok_or(missing("AMF-UE-NGAP-ID"))?,
        ran_ue_ngap_id: ran_ue_ngap_id.ok_or(missing("RAN-UE-NGAP-ID"))?,
        request: request.ok_or(missing("LocationReportingRequestType"))?,
    })
}

/// Decodes a LOCATION REPORTING CONTROL.
pub fn decode_location_reporting_control(
    bytes: &[u8],
) -> Result<LocationReportingControlData, LocationReportingError> {
    parse_location_reporting_control(&decode_ngap_pdu(bytes)?)
}

/// Encodes a LOCATION REPORTING CONTROL, as an AMF sends it.
pub fn encode_location_reporting_control(
    control: &LocationReportingControlData,
) -> Result<Vec<u8>, LocationReportingError> {
    use LocationReportingControlProtocolIEs_EntryValue as Value;
    let ie = |id, criticality, value| LocationReportingControlProtocolIEs_Entry {
        id: ProtocolIE_ID(id),
        criticality: Criticality(criticality),
        value,
    };
    let ies = vec![
        ie(
            ID_AMF_UE_NGAP_ID,
            Criticality::REJECT,
            Value::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(control.amf_ue_ngap_id)),
        ),
        ie(
            ID_RAN_UE_NGAP_ID,
            Criticality::REJECT,
            Value::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(control.ran_ue_ngap_id)),
        ),
        ie(
            ID_LOCATION_REPORTING_REQUEST_TYPE,
            Criticality::IGNORE,
            Value::Id_LocationReportingRequestType(build_location_reporting_request(
                &control.request,
            )),
        ),
    ];
    encode(
        ID_LOCATION_REPORTING_CONTROL,
        InitiatingMessageValue::Id_LocationReportingControl(LocationReportingControl {
            protocol_i_es: LocationReportingControlProtocolIEs(ies),
        }),
    )
}

/// Encodes a LOCATION REPORT (TS 38.413 §9.2.11.3).
pub fn encode_location_report(
    params: &LocationReportParams,
) -> Result<Vec<u8>, LocationReportingError> {
    use LocationReportProtocolIEs_EntryValue as Value;
    let ie = |id, criticality, value| LocationReportProtocolIEs_Entry {
        id: ProtocolIE_ID(id),
        criticality: Criticality(criticality),
        value,
    };
    let mut ies = vec![
        ie(
            ID_AMF_UE_NGAP_ID,
            Criticality::REJECT,
            Value::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(params.amf_ue_ngap_id)),
        ),
        ie(
            ID_RAN_UE_NGAP_ID,
            Criticality::REJECT,
            Value::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(params.ran_ue_ngap_id)),
        ),
        ie(
            ID_USER_LOCATION_INFORMATION,
            Criticality::IGNORE,
            Value::Id_UserLocationInformation(build_user_location_info(&params.location)),
        ),
    ];
    if !params.areas.is_empty() {
        let presence = params
            .areas
            .iter()
            .map(|(area, presence)| UEPresenceInAreaOfInterestItem {
                location_reporting_reference_id: LocationReportingReferenceID(area.reference_id),
                ue_presence: UEPresence(match presence {
                    AreaPresence::In => UEPresence::IN,
                    AreaPresence::Out => UEPresence::OUT,
                }),
                ie_extensions: None,
            })
            .collect();
        ies.push(ie(
            ID_UE_PRESENCE_IN_AREA_OF_INTEREST_LIST,
            Criticality::IGNORE,
            Value::Id_UEPresenceInAreaOfInterestList(UEPresenceInAreaOfInterestList(presence)),
        ));
    }
    let request = LocationReportingRequest {
        event: params.event,
        areas: params.areas.iter().map(|(area, _)| area.clone()).collect(),
        cancelled_reference_id: None,
    };
    ies.push(ie(
        ID_LOCATION_REPORTING_REQUEST_TYPE,
        Criticality::IGNORE,
        Value::Id_LocationReportingRequestType(build_location_reporting_request(&request)),
    ));
    encode(
        ID_LOCATION_REPORT,
        InitiatingMessageValue::Id_LocationReport(LocationReport {
            protocol_i_es: LocationReportProtocolIEs(ies),
        }),
    )
}

/// Encodes a LOCATION REPORTING FAILURE INDICATION (TS 38.413 §9.2.11.2).
pub fn encode_location_reporting_failure_indication(
    amf_ue_ngap_id: u64,
    ran_ue_ngap_id: u32,
    cause: &UeContextReleaseCause,
) -> Result<Vec<u8>, LocationReportingError> {
    use LocationReportingFailureIndicationProtocolIEs_EntryValue as Value;
    let ie = |id, criticality, value| LocationReportingFailureIndicationProtocolIEs_Entry {
        id: ProtocolIE_ID(id),
        criticality: Criticality(criticality),
        value,
    };
    let ies = vec![
        ie(
            ID_AMF_UE_NGAP_ID,
            Criticality::REJECT,
            Value::Id_AMF_UE_NGAP_ID(AMF_UE_NGAP_ID(amf_ue_ngap_id)),
        ),
        ie(
            ID_RAN_UE_NGAP_ID,
            Criticality::REJECT,
            Value::Id_RAN_UE_NGAP_ID(RAN_UE_NGAP_ID(ran_ue_ngap_id)),
        ),
        ie(
            ID_CAUSE,
            Criticality::IGNORE,
            Value::Id_Cause(build_cause(cause)),
        ),
    ];
    encode(
        ID_LOCATION_REPORTING_FAILURE_INDICATION,
        InitiatingMessageValue::Id_LocationReportingFailureIndication(
            LocationReportingFailureIndication {
                protocol_i_es: LocationReportingFailureIndicationProtocolIEs(ies),
            },
        ),
    )
}

/// All three messages have criticality ignore (TS 38.413 §9.4.3).
fn encode(
    procedure_code: u8,
    value: InitiatingMessageValue,
) -> Result<Vec<u8>, LocationReportingError> {
    Ok(encode_ngap_pdu(&NGAP_PDU::InitiatingMessage(
        InitiatingMessage {
            procedure_code: ProcedureCode(procedure_code),
            criticality: Criticality(Criticality::IGNORE),
            value,
        },
    ))?)
}

#[cfg(test)]
#[path = "location_reporting_tests.rs"]
mod tests;
