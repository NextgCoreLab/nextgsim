//! Location reporting (TS 38.413 §8.12, TS 23.502 §4.10), #899: the test plays the
//! AMF and reads what the gNB sends.

use super::*;
use nextgsim_ngap::codec::generated::*;
use nextgsim_ngap::procedures::initial_ue_message::build_tai;
use nextgsim_ngap::procedures::location_reporting::{
    build_location_reporting_request, encode_location_reporting_control, LocationEvent,
    LocationReportingControlData, RequestedArea,
};
use tokio::sync::mpsc::Receiver;

const UE: i32 = 61;
const AMF_UE_ID: u64 = 4242;
const DUPLICATE_REFERENCE_ID: Cause = Cause::RadioNetwork(CauseRadioNetwork(
    CauseRadioNetwork::MULTIPLE_LOCATION_REPORTING_REFERENCE_ID_INSTANCES,
));
const IN: u8 = UEPresence::IN;
const OUT: u8 = UEPresence::OUT;

/// What the gNB sent, in order.
#[derive(Debug, Clone, PartialEq)]
enum Sent {
    /// LOCATION REPORT: event type, TAC, time stamp, presence by reference ID
    Report(u8, u8, Option<Vec<u8>>, Vec<(u8, u8)>),
    /// LOCATION REPORTING FAILURE INDICATION
    Failure(Cause),
    /// Another message, by procedure code
    Other(u8),
}

fn report(event: u8, presence: &[(u8, u8)]) -> Sent {
    Sent::Report(event, 1, None, presence.to_vec())
}

fn sent(rx: &mut Receiver<TaskMessage<SctpMessage>>) -> Vec<Sent> {
    drain_sctp(rx).iter().map(|bytes| read(bytes)).collect()
}

fn read(bytes: &[u8]) -> Sent {
    let code = bytes[1];
    let NGAP_PDU::InitiatingMessage(msg) = decode_ngap_pdu(bytes).expect("NGAP") else {
        return Sent::Other(code);
    };
    match msg.value {
        InitiatingMessageValue::Id_LocationReport(msg) => {
            use LocationReportProtocolIEs_EntryValue as Value;
            let (mut event, mut place, mut presence) = (None, None, Vec::new());
            for ie in msg.protocol_i_es.0 {
                match ie.value {
                    Value::Id_UserLocationInformation(
                        UserLocationInformation::UserLocationInformationNR(nr),
                    ) => place = Some((nr.tai.tac.0[2], nr.time_stamp.map(|time| time.0))),
                    Value::Id_UEPresenceInAreaOfInterestList(list) => {
                        presence = list
                            .0
                            .iter()
                            .map(|item| {
                                (item.location_reporting_reference_id.0, item.ue_presence.0)
                            })
                            .collect();
                    }
                    Value::Id_LocationReportingRequestType(ie) => event = Some(ie.event_type.0),
                    _ => {}
                }
            }
            let (tac, time) = place.expect("a location");
            Sent::Report(event.expect("a request type"), tac, time, presence)
        }
        InitiatingMessageValue::Id_LocationReportingFailureIndication(msg) => {
            use LocationReportingFailureIndicationProtocolIEs_EntryValue as Value;
            let cause = msg
                .protocol_i_es
                .0
                .into_iter()
                .find_map(|ie| match ie.value {
                    Value::Id_Cause(cause) => Some(cause),
                    _ => None,
                });
            Sent::Failure(cause.expect("a cause"))
        }
        _ => Sent::Other(code),
    }
}

/// The area of tracking area `tac`.
fn area(reference_id: u8, tac: u8) -> RequestedArea {
    RequestedArea {
        reference_id,
        area: AreaOfInterest {
            area_of_interest_tai_list: Some(AreaOfInterestTAIList(vec![AreaOfInterestTAIItem {
                tai: build_tai(&Tai {
                    plmn_identity: test_config().plmn.to_ran_octets(),
                    tac: [0, 0, tac],
                }),
                ie_extensions: None,
            }])),
            area_of_interest_cell_list: None,
            area_of_interest_ran_node_list: None,
            ie_extensions: None,
        },
    }
}

fn request(event: LocationEvent, areas: &[RequestedArea]) -> LocationReportingRequest {
    LocationReportingRequest {
        event,
        areas: areas.to_vec(),
        cancelled_reference_id: None,
    }
}

fn stop_area(reference_id: u8) -> LocationReportingRequest {
    LocationReportingRequest {
        cancelled_reference_id: Some(reference_id),
        ..request(LocationEvent::StopPresenceInArea, &[])
    }
}

/// Sends the request to the gNB and returns the answers.
async fn ask(
    task: &mut NgapTask,
    rx: &mut Receiver<TaskMessage<SctpMessage>>,
    request: LocationReportingRequest,
) -> Vec<Sent> {
    let control = encode_location_reporting_control(&LocationReportingControlData {
        amf_ue_ngap_id: AMF_UE_ID,
        ran_ue_ngap_id: task.ue_contexts[&UE].ran_ue_ngap_id as u32,
        request,
    })
    .expect("encode");
    task.handle_ngap_pdu(1, 1, OctetString::from_slice(&control))
        .await;
    sent(rx)
}

/// What is reported when the UE arrives by handover: all that is active.
async fn arrive(
    task: &mut NgapTask,
    rx: &mut Receiver<TaskMessage<SctpMessage>>,
    ue_id: i32,
) -> Vec<Sent> {
    task.handle_handover_access_completed(ue_id).await;
    let mut sent = sent(rx);
    assert_eq!(sent.remove(0), Sent::Other(ID_HANDOVER_NOTIFICATION));
    sent
}

#[tokio::test]
async fn a_direct_request_is_answered_once() {
    let (mut task, mut rx) = task_with_ue(UE).await;
    let answer = ask(&mut task, &mut rx, request(LocationEvent::Direct, &[])).await;
    assert_eq!(answer, [report(EventType::DIRECT, &[])]);
    assert_eq!(arrive(&mut task, &mut rx, UE).await, []);
}

/// §8.12.1.2: "shall send a report immediately and shall send a report whenever the
/// UE's location changes", until it is stopped.
#[tokio::test]
async fn a_change_of_the_serving_cell_is_reported_until_it_is_stopped() {
    let (mut task, mut rx) = task_with_ue(UE).await;
    let start = request(LocationEvent::ChangeOfServingCell, &[]);
    let expected = [report(EventType::CHANGE_OF_SERVE_CELL, &[])];
    assert_eq!(ask(&mut task, &mut rx, start).await, expected);
    assert_eq!(arrive(&mut task, &mut rx, UE).await, expected);
    let stop = request(LocationEvent::StopChangeOfServingCell, &[]);
    assert_eq!(ask(&mut task, &mut rx, stop).await, []);
    assert_eq!(arrive(&mut task, &mut rx, UE).await, []);
}

/// Each area has its own reference ID, start and end; the same ID in a later message
/// replaces the area.
#[tokio::test]
async fn the_presence_is_reported_for_each_area_until_it_is_stopped() {
    let presence = EventType::UE_PRESENCE_IN_AREA_OF_INTEREST;
    let (mut task, mut rx) = task_with_ue(UE).await;
    let first = request(LocationEvent::PresenceInArea, &[area(1, 1), area(2, 9)]);
    assert_eq!(
        ask(&mut task, &mut rx, first).await,
        [report(presence, &[(1, IN), (2, OUT)])]
    );
    let more = request(LocationEvent::PresenceInArea, &[area(2, 1), area(3, 9)]);
    assert_eq!(
        ask(&mut task, &mut rx, more).await,
        [report(presence, &[(2, IN), (3, OUT)])]
    );
    assert_eq!(
        arrive(&mut task, &mut rx, UE).await,
        [report(presence, &[(1, IN), (2, IN), (3, OUT)])]
    );
    // An unknown reference ID stops nothing
    for id in [2, 40] {
        assert_eq!(ask(&mut task, &mut rx, stop_area(id)).await, []);
    }
    assert_eq!(
        arrive(&mut task, &mut rx, UE).await,
        [report(presence, &[(1, IN), (3, OUT)])]
    );
}

/// One request for both has one report; stopping one keeps the other.
#[tokio::test]
async fn both_kinds_of_one_request_share_a_report() {
    let both = LocationEvent::ChangeOfServingCellAndPresence;
    let expected = [report(6, &[(1, IN)])];
    for (stop, left) in [
        (
            request(LocationEvent::StopChangeOfServingCell, &[]),
            report(EventType::UE_PRESENCE_IN_AREA_OF_INTEREST, &[(1, IN)]),
        ),
        (stop_area(1), report(EventType::CHANGE_OF_SERVE_CELL, &[])),
    ] {
        let (mut task, mut rx) = task_with_ue(UE).await;
        let start = request(both, &[area(1, 1)]);
        assert_eq!(ask(&mut task, &mut rx, start).await, expected);
        assert_eq!(arrive(&mut task, &mut rx, UE).await, expected);
        assert_eq!(ask(&mut task, &mut rx, stop).await, []);
        assert_eq!(arrive(&mut task, &mut rx, UE).await, [left]);
    }
}

#[tokio::test]
async fn cancel_ends_all_reporting() {
    let (mut task, mut rx) = task_with_ue(UE).await;
    for (event, areas) in [
        (LocationEvent::ChangeOfServingCell, vec![]),
        (LocationEvent::PresenceInArea, vec![area(1, 1)]),
    ] {
        assert_eq!(
            ask(&mut task, &mut rx, request(event, &areas)).await.len(),
            1
        );
    }
    assert_eq!(arrive(&mut task, &mut rx, UE).await.len(), 2);
    let cancel = request(LocationEvent::Cancel, &[]);
    assert_eq!(ask(&mut task, &mut rx, cancel).await, []);
    assert_eq!(arrive(&mut task, &mut rx, UE).await, []);
}

/// A refused request changes nothing. §8.12.1.3 has the repeated reference ID.
#[tokio::test]
async fn a_request_that_cannot_be_met_gets_a_failure_indication() {
    let presence = LocationEvent::PresenceInArea;
    let protocol = |cause| Cause::Protocol(CauseProtocol(cause));
    let unspecified = Cause::RadioNetwork(CauseRadioNetwork(CauseRadioNetwork::UNSPECIFIED));
    let all_but_one: Vec<_> = (2..=64).map(|id| area(id, 9)).collect();
    let (mut task, mut rx) = task_with_ue(UE).await;
    let first = request(presence, &[area(65, 1)]);
    assert_eq!(ask(&mut task, &mut rx, first).await.len(), 1);
    for (refused, cause) in [
        (
            request(presence, &[area(7, 1), area(8, 1), area(7, 9)]),
            DUPLICATE_REFERENCE_ID,
        ),
        (
            request(presence, &[]),
            protocol(CauseProtocol::SEMANTIC_ERROR),
        ),
        (
            request(LocationEvent::StopPresenceInArea, &[]),
            protocol(CauseProtocol::ABSTRACT_SYNTAX_ERROR_FALSELY_CONSTRUCTED_MESSAGE),
        ),
        // Report of the flight information of an aerial UE
        (request(LocationEvent::Other(7), &[]), unspecified.clone()),
        // 65 areas with the stored one
        (
            request(presence, &[&all_but_one[..], &[area(1, 9)]].concat()),
            unspecified,
        ),
    ] {
        assert_eq!(
            ask(&mut task, &mut rx, refused).await,
            [Sent::Failure(cause)]
        );
        assert_eq!(
            arrive(&mut task, &mut rx, UE).await,
            [report(2, &[(65, IN)])]
        );
    }
    // 64 areas are possible
    let answer = ask(&mut task, &mut rx, request(presence, &all_but_one)).await;
    assert!(matches!(&answer[..], [Sent::Report(2, 1, None, areas)] if areas.len() == 63));
    let all = arrive(&mut task, &mut rx, UE).await;
    assert!(matches!(&all[..], [Sent::Report(2, 1, None, areas)] if areas.len() == 64));
}

/// §8.12.1.3: the areas of another event type are ignored, the repeated ID as well.
#[tokio::test]
async fn areas_of_another_event_type_are_ignored() {
    let (mut task, mut rx) = task_with_ue(UE).await;
    let odd = request(
        LocationEvent::ChangeOfServingCell,
        &[area(1, 1), area(1, 9)],
    );
    let expected = [report(EventType::CHANGE_OF_SERVE_CELL, &[])];
    assert_eq!(ask(&mut task, &mut rx, odd).await, expected);
    assert_eq!(arrive(&mut task, &mut rx, UE).await, expected);
}

/// TS 23.502 §4.10: in RRC_INACTIVE the last known location has a time stamp.
#[tokio::test]
async fn an_inactive_ue_is_reported_with_the_time_of_its_location() {
    let now = || (nextgsim_gtp::ntp_timestamp(std::time::SystemTime::now()) >> 32) as u32;
    let (mut task, mut rx) = task_with_ue(UE).await;
    let before = now();
    task.handle_ue_inactivity(UE, true).await;
    let answer = ask(&mut task, &mut rx, request(LocationEvent::Direct, &[])).await;
    let [Sent::Report(EventType::DIRECT, 1, Some(time), _)] = &answer[..] else {
        panic!("a report with a time stamp: {answer:?}");
    };
    let time = u32::from_be_bytes(time[..].try_into().expect("4 octets"));
    assert!((before..=now()).contains(&time));
    task.handle_ue_inactivity(UE, false).await;
    let answer = ask(&mut task, &mut rx, request(LocationEvent::Direct, &[])).await;
    assert_eq!(answer, [report(EventType::DIRECT, &[])]);
}

/// The reporting ends with the UE context: the next UE with this id has none.
#[tokio::test]
async fn the_requests_end_with_the_ue_context() {
    let (mut task, mut rx) = task_with_ue(UE).await;
    let start = request(LocationEvent::ChangeOfServingCell, &[]);
    assert_eq!(ask(&mut task, &mut rx, start).await.len(), 1);
    task.delete_ue_context(UE).await;
    task.create_ue_context(UE, 1).await.expect("ue context");
    task.find_ue_context_mut(UE).unwrap().amf_ue_ngap_id = Some(AMF_UE_ID as i64);
    assert_eq!(arrive(&mut task, &mut rx, UE).await, []);
}

/// A HANDOVER REQUEST with `request` at a gNB in tracking area `tac`: what the gNB
/// sends before the UE arrives, and after.
async fn hand_over(tac: u32, request: LocationReportingRequest) -> (Vec<Sent>, Vec<Sent>) {
    let config = GnbConfig {
        tac,
        ..test_config()
    };
    let (task_base, _app, _ngap, _rrc, _gtp, _rls, mut rx) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let mut task = NgapTask::new(task_base);
    task.create_amf_context(1);
    let amf = task.find_amf_context_mut(1).unwrap();
    amf.on_association_up(100, 8, 8);
    amf.state = AmfState::Ready;
    let mut pdu = handover_request(&[5], Some(test_security_context()));
    let NGAP_PDU::InitiatingMessage(InitiatingMessage {
        value: InitiatingMessageValue::Id_HandoverResourceAllocation(msg),
        ..
    }) = &mut pdu
    else {
        panic!("a HANDOVER REQUEST");
    };
    msg.protocol_i_es.0.push(HandoverRequestProtocolIEs_Entry {
        id: ProtocolIE_ID(ID_LOCATION_REPORTING_REQUEST_TYPE),
        criticality: Criticality(Criticality::IGNORE),
        value: HandoverRequestProtocolIEs_EntryValue::Id_LocationReportingRequestType(
            build_location_reporting_request(&request),
        ),
    });
    let ho_req = nextgsim_ngap::procedures::handover::parse_handover_request(&pdu).expect("parse");
    task.handle_handover_request(1, 1, ho_req).await;
    let before = sent(&mut rx);
    let ue_id = handover_ue_id(&task);
    (before, arrive(&mut task, &mut rx, ue_id).await)
}

/// A UE enters the area with a handover to a gNB inside and leaves it with one to a
/// gNB outside. The target gets the request from the AMF and reports on arrival.
#[tokio::test]
async fn an_area_is_entered_and_left_by_handover() {
    let acknowledge = [Sent::Other(ID_HANDOVER_RESOURCE_ALLOCATION)];
    for (tac, expected) in [(5, IN), (6, OUT)] {
        let request = request(LocationEvent::PresenceInArea, &[area(3, 5)]);
        let (before, after) = hand_over(tac, request).await;
        assert_eq!(before, acknowledge);
        assert_eq!(
            after,
            [Sent::Report(2, tac as u8, None, vec![(3, expected)])]
        );
    }
    let (before, after) = hand_over(5, request(LocationEvent::Direct, &[])).await;
    assert_eq!(before, acknowledge);
    assert_eq!(after, [Sent::Report(0, 5, None, vec![])]);
}

/// §8.12.2.1: a request in a HANDOVER REQUEST can fail as well; the handover goes on.
#[tokio::test]
async fn a_bad_request_in_a_handover_request_is_reported_after_the_acknowledge() {
    let twice = request(LocationEvent::PresenceInArea, &[area(3, 5), area(3, 6)]);
    let (before, after) = hand_over(5, twice).await;
    assert_eq!(
        before,
        [
            Sent::Other(ID_HANDOVER_RESOURCE_ALLOCATION),
            Sent::Failure(DUPLICATE_REFERENCE_ID)
        ]
    );
    assert_eq!(after, []);
}

/// The request of an INITIAL CONTEXT SETUP REQUEST is carried out after the response.
#[tokio::test]
async fn a_request_in_the_initial_context_setup_is_carried_out() {
    /// As nextgcore's AMF encodes it (see the capture tests of `nextgsim-ngap`), for
    /// AMF UE NGAP ID 1 and RAN UE NGAP ID 1
    const ICS_REQUEST: [u8; 99] = [
        0x00, 0x0e, 0x00, 0x5f, 0x00, 0x00, 0x07, 0x00, 0x0a, 0x00, 0x02, 0x00, 0x01, 0x00, 0x55,
        0x00, 0x02, 0x00, 0x01, 0x00, 0x1c, 0x00, 0x07, 0x00, 0x00, 0xf1, 0x10, 0x02, 0x00, 0x41,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00, 0x77, 0x00, 0x09, 0x10, 0x00, 0x08, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x5e, 0x00, 0x20, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
        0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x00, 0x6e, 0x00, 0x0a, 0x0c,
        0x3b, 0x9a, 0xca, 0x00, 0x30, 0x1d, 0xcd, 0x65, 0x00,
    ];
    for (areas, expected) in [
        (vec![area(1, 1)], report(2, &[(1, IN)])),
        (
            vec![area(1, 1), area(1, 2)],
            Sent::Failure(DUPLICATE_REFERENCE_ID),
        ),
    ] {
        let (mut task, mut rx) = task_with_ue(UE).await;
        let ctx = task.find_ue_context_mut(UE).unwrap();
        ctx.amf_ue_ngap_id = Some(1);
        ctx.ran_ue_ngap_id = 1;
        let mut pdu = decode_ngap_pdu(&ICS_REQUEST).unwrap();
        let NGAP_PDU::InitiatingMessage(InitiatingMessage {
            value: InitiatingMessageValue::Id_InitialContextSetup(msg),
            ..
        }) = &mut pdu
        else {
            panic!("an INITIAL CONTEXT SETUP REQUEST");
        };
        msg.protocol_i_es
            .0
            .push(InitialContextSetupRequestProtocolIEs_Entry {
            id: ProtocolIE_ID(ID_LOCATION_REPORTING_REQUEST_TYPE),
            criticality: Criticality(Criticality::IGNORE),
            value:
                InitialContextSetupRequestProtocolIEs_EntryValue::Id_LocationReportingRequestType(
                    build_location_reporting_request(&request(
                        LocationEvent::PresenceInArea,
                        &areas,
                    )),
                ),
        });
        let bytes = encode_ngap_pdu(&pdu).unwrap();
        task.handle_ngap_pdu(1, 1, OctetString::from_slice(&bytes))
            .await;
        assert_eq!(
            sent(&mut rx),
            [Sent::Other(ID_INITIAL_CONTEXT_SETUP), expected]
        );
    }
}
