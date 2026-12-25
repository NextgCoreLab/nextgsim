use super::*;
use crate::procedures::initial_ue_message::{build_nr_cgi, build_tai, NrCgi, Tai};
use crate::procedures::ng_setup::{build_global_ran_node_id, RadioNetworkCause};

const PLMN: [u8; 3] = [0x00, 0xF1, 0x10];

fn gnb() -> GnbId {
    GnbId {
        plmn_identity: PLMN,
        gnb_id_value: 1,
        gnb_id_length: 32,
    }
}

fn location() -> UserLocationInfoNr {
    UserLocationInfoNr {
        nr_cgi: NrCgi {
            plmn_identity: PLMN,
            nr_cell_identity: 0x10,
        },
        tai: Tai {
            plmn_identity: PLMN,
            tac: [0, 0, 1],
        },
        time_stamp: None,
        nid: None,
    }
}

fn area(
    reference_id: u8,
    tais: &[Tai],
    cells: &[NrCgi],
    nodes: Vec<GlobalRANNodeID>,
) -> RequestedArea {
    let tais: Vec<_> = tais
        .iter()
        .map(|tai| AreaOfInterestTAIItem {
            tai: build_tai(tai),
            ie_extensions: None,
        })
        .collect();
    let cells: Vec<_> = cells
        .iter()
        .map(|cell| AreaOfInterestCellItem {
            ngran_cgi: NGRAN_CGI::NR_CGI(build_nr_cgi(cell)),
            ie_extensions: None,
        })
        .collect();
    let nodes: Vec<_> = nodes
        .into_iter()
        .map(|global_ran_node_id| AreaOfInterestRANNodeItem {
            global_ran_node_id,
            ie_extensions: None,
        })
        .collect();
    RequestedArea {
        reference_id,
        area: AreaOfInterest {
            area_of_interest_tai_list: (!tais.is_empty()).then_some(AreaOfInterestTAIList(tais)),
            area_of_interest_cell_list: (!cells.is_empty())
                .then_some(AreaOfInterestCellList(cells)),
            area_of_interest_ran_node_list: (!nodes.is_empty())
                .then_some(AreaOfInterestRANNodeList(nodes)),
            ie_extensions: None,
        },
    }
}

/// LOCATION REPORTING CONTROL octets derived by hand from X.691. The request type is
/// `0` ext, three optional bits, the event as `0` ext and 3 bits, and `0` ext of the
/// report area; a reference ID is `0` ext and 6 bits.
#[test]
fn a_control_message_is_read_from_its_octets() {
    let control = |value: &[u8]| {
        let mut bytes = vec![
            0x00,
            0x10,
            0x40,
            0x13 + value.len() as u8,
            0x00,
            0x00,
            0x03, // three IEs
            0x00,
            0x0A,
            0x00,
            0x02,
            0x00,
            0x05, // AMF UE NGAP ID 5
            0x00,
            0x55,
            0x00,
            0x02,
            0x00,
            0x07, // RAN UE NGAP ID 7
            0x00,
            0x21,
            0x40,
            value.len() as u8,
        ];
        bytes.extend(value);
        bytes
    };
    for (value, event, cancelled) in [
        // 0 000 0000 0
        (&[0x00, 0x00][..], LocationEvent::Direct, None),
        // 0 000 0001 0
        (&[0x01, 0x00], LocationEvent::ChangeOfServingCell, None),
        // 0 010 0100 0 0 000100
        (&[0x24, 0x04], LocationEvent::StopPresenceInArea, Some(5)),
        (&[0x05, 0x00], LocationEvent::Cancel, None),
        // The extension values: 1 and the 7 bits of a small number (0 and 6 bits)
        (
            &[0x08, 0x00],
            LocationEvent::ChangeOfServingCellAndPresence,
            None,
        ),
        (&[0x08, 0x10], LocationEvent::Other(7), None),
    ] {
        let bytes = control(value);
        let data = decode_location_reporting_control(&bytes).expect("decode");
        assert_eq!((data.amf_ue_ngap_id, data.ran_ue_ngap_id), (5, 7));
        assert_eq!(data.request.event, event);
        assert_eq!(data.request.cancelled_reference_id, cancelled);
        assert!(data.request.areas.is_empty());
        assert_eq!(
            encode_location_reporting_control(&data).expect("encode"),
            bytes
        );
    }
}

#[test]
fn a_control_message_without_a_mandatory_ie_or_another_message_is_refused() {
    let mut pdu = decode_ngap_pdu(
        &encode_location_reporting_control(&LocationReportingControlData {
            amf_ue_ngap_id: 1,
            ran_ue_ngap_id: 2,
            request: LocationReportingRequest {
                event: LocationEvent::Direct,
                areas: Vec::new(),
                cancelled_reference_id: None,
            },
        })
        .unwrap(),
    )
    .unwrap();
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        value: InitiatingMessageValue::Id_LocationReportingControl(control),
        ..
    }) = &mut pdu
    else {
        panic!("a LOCATION REPORTING CONTROL");
    };
    control.protocol_i_es.0.pop();
    assert!(matches!(
        parse_location_reporting_control(&pdu),
        Err(LocationReportingError::MissingMandatoryIe(
            "LocationReportingRequestType"
        ))
    ));
    let failure = encode_location_reporting_failure_indication(
        1,
        2,
        &UeContextReleaseCause::RadioNetwork(RadioNetworkCause::Unspecified),
    )
    .unwrap();
    assert!(matches!(
        decode_location_reporting_control(&failure),
        Err(LocationReportingError::InvalidMessageType)
    ));
}

/// The areas come back unchanged in the report, with the presence for each.
#[test]
fn a_report_carries_the_location_and_the_presence_in_each_area() {
    let here = location();
    let areas = vec![
        area(1, std::slice::from_ref(&here.tai), &[], vec![]),
        area(64, &[], std::slice::from_ref(&here.nr_cgi), vec![]),
    ];
    let bytes = encode_location_report(&LocationReportParams {
        amf_ue_ngap_id: 5,
        ran_ue_ngap_id: 7,
        location: UserLocationInfoNr {
            time_stamp: Some([1, 2, 3, 4]),
            nid: None,
            ..here
        },
        event: LocationEvent::PresenceInArea,
        areas: vec![
            (areas[0].clone(), AreaPresence::In),
            (areas[1].clone(), AreaPresence::Out),
        ],
    })
    .expect("encode");
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        procedure_code,
        criticality,
        value: InitiatingMessageValue::Id_LocationReport(report),
    }) = decode_ngap_pdu(&bytes).expect("decode")
    else {
        panic!("a LOCATION REPORT");
    };
    assert_eq!((procedure_code.0, criticality.0), (18, Criticality::IGNORE));
    let ies: Vec<_> = report
        .protocol_i_es
        .0
        .iter()
        .map(|ie| (ie.id.0, ie.criticality.0))
        .collect();
    let (reject, ignore) = (Criticality::REJECT, Criticality::IGNORE);
    assert_eq!(
        ies,
        [
            (10, reject),
            (85, reject),
            (121, ignore),
            (116, ignore),
            (33, ignore)
        ]
    );
    use LocationReportProtocolIEs_EntryValue as Value;
    for ie in report.protocol_i_es.0 {
        match ie.value {
            Value::Id_AMF_UE_NGAP_ID(id) => assert_eq!(id.0, 5),
            Value::Id_RAN_UE_NGAP_ID(id) => assert_eq!(id.0, 7),
            Value::Id_UserLocationInformation(
                UserLocationInformation::UserLocationInformationNR(nr),
            ) => {
                assert_eq!(nr.nr_cgi.nr_cell_identity.0.load_be::<u64>(), 0x10);
                assert_eq!(nr.tai.tac.0, [0, 0, 1]);
                assert_eq!(nr.time_stamp, Some(TimeStamp(vec![1, 2, 3, 4])));
            }
            Value::Id_UEPresenceInAreaOfInterestList(list) => {
                let list: Vec<_> = list
                    .0
                    .iter()
                    .map(|item| (item.location_reporting_reference_id.0, item.ue_presence.0))
                    .collect();
                assert_eq!(list, [(1, UEPresence::IN), (64, UEPresence::OUT)]);
            }
            Value::Id_LocationReportingRequestType(request) => {
                let request = parse_location_reporting_request(&request);
                assert_eq!(request.event, LocationEvent::PresenceInArea);
                assert_eq!(request.areas, areas);
            }
            other => panic!("{other:?}"),
        }
    }
}

/// One match in any of the three lists is enough; each part of an identity counts.
#[test]
fn an_area_contains_the_cell_by_tai_cell_or_node() {
    let here = location();
    let other_plmn = [0x99, 0xF9, 0x07];
    let tai = |plmn_identity, tac| Tai {
        plmn_identity,
        tac: [0, 0, tac],
    };
    let cell = |plmn_identity, nr_cell_identity| NrCgi {
        plmn_identity,
        nr_cell_identity,
    };
    let node = |plmn_identity, gnb_id_value, gnb_id_length| {
        build_global_ran_node_id(&GnbId {
            plmn_identity,
            gnb_id_value,
            gnb_id_length,
        })
    };
    let away = [tai(PLMN, 9)];
    for (area, expected) in [
        (area(1, &[tai(PLMN, 2), tai(PLMN, 1)], &[], vec![]), true),
        (area(1, &[tai(PLMN, 2)], &[], vec![]), false),
        (area(1, &[tai(other_plmn, 1)], &[], vec![]), false),
        (area(1, &away, &[cell(PLMN, 0x10)], vec![]), true),
        (area(1, &away, &[cell(PLMN, 0x11)], vec![]), false),
        (area(1, &away, &[cell(other_plmn, 0x10)], vec![]), false),
        (area(1, &away, &[], vec![node(PLMN, 1, 32)]), true),
        (area(1, &away, &[], vec![node(PLMN, 2, 32)]), false),
        (area(1, &away, &[], vec![node(PLMN, 1, 24)]), false),
        (area(1, &away, &[], vec![node(other_plmn, 1, 32)]), false),
        (area(1, &[], &[], vec![]), false),
    ] {
        assert_eq!(area.contains(&gnb(), &here), expected, "{area:?}");
    }
}
