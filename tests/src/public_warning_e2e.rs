//! Public warnings from the AMF to the user of a UE (TS 38.413 §8.9, TS 38.331
//! §5.2.2.4.7 to §5.2.2.4.9, TS 23.041), #900.
//!
//! The gNB's NGAP and RRC tasks run as in the gNB and the UE's RRC task reads
//! what they broadcast. The test plays the AMF and the radio link. Time is
//! paused: tokio moves it on when every task waits.

use std::time::Duration;

use nextgsim_common::config::{GnbConfig, UeConfig};
use nextgsim_common::{OctetString, Plmn};
use nextgsim_gnb::tasks::{
    GnbTaskBase, NgapMessage, RlsMessage, SctpMessage, TaskHandle, TaskMessage,
};
use nextgsim_gnb::Task;
use nextgsim_ngap::codec::{decode_ngap_pdu, InitiatingMessageValue, NGAP_PDU};
use nextgsim_ngap::procedures::error_indication::decode_error_indication;
use nextgsim_ngap::procedures::initial_ue_message::{NrCgi, Tai};
use nextgsim_ngap::procedures::warning::*;
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::procedures::system_information::{
    decode_system_information, SystemInformationData,
};
use nextgsim_ue::rrc::warning::{WarningKind, WarningMessage};
use nextgsim_ue::rrc::RrcTask as UeRrcTask;
use nextgsim_ue::tasks::{AppMessage, UeStatusUpdate};
use nextgsim_ue::{TaskMessage as UeTaskMessage, UeTaskBase};
use tokio::sync::mpsc;
use tokio::time::{timeout, timeout_at, Instant};

/// The NG SETUP RESPONSE of nextgcore's AMF, as in the NGAP capture tests.
const NG_SETUP_RESPONSE: [u8; 55] = [
    0x20, 0x15, 0x00, 0x33, 0x00, 0x00, 0x04, 0x00, 0x01, 0x00, 0x0f, 0x06, 0x00, 0x6e, 0x65, 0x78,
    0x74, 0x67, 0x63, 0x6f, 0x72, 0x65, 0x2d, 0x61, 0x6d, 0x66, 0x00, 0x60, 0x00, 0x08, 0x00, 0x00,
    0x00, 0xf1, 0x10, 0x02, 0x00, 0x41, 0x00, 0x56, 0x40, 0x01, 0xff, 0x00, 0x50, 0x00, 0x08, 0x00,
    0x00, 0xf1, 0x10, 0x00, 0x00, 0x00, 0x08,
];
const PLMN: [u8; 3] = [0x00, 0xF1, 0x10];
const AMF: i32 = 1;
/// UCS-2 (TS 23.038 §5)
const UCS2: u8 = 0x48;

fn this_cell() -> NrCgi {
    NrCgi {
        plmn_identity: PLMN,
        nr_cell_identity: 0x10,
    }
}

fn tai(tac: u8) -> Tai {
    Tai {
        plmn_identity: PLMN,
        tac: [0, 0, tac],
    }
}

/// `text` as CB data in UCS-2, 41 characters per page (TS 23.041 §9.4.2.2.5).
fn cb_data(text: &str) -> Vec<u8> {
    let octets: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
    let mut contents = vec![octets.len().div_ceil(82) as u8];
    for page in octets.chunks(82) {
        contents.extend(page);
        contents.resize(contents.len() + 82 - page.len(), 0);
        contents.push(page.len() as u8);
    }
    contents
}

fn cmas(serial_number: u16, text: &str) -> WriteReplaceWarningRequestData {
    WriteReplaceWarningRequestData {
        id: WarningMessageId {
            message_identifier: 0x1112,
            serial_number,
        },
        area: None,
        repetition_period_s: 10,
        broadcasts_requested: 6,
        warning_type: None,
        data_coding_scheme: Some(UCS2),
        contents: Some(cb_data(text)),
        concurrent: false,
        area_coordinates: None,
    }
}

/// A gNB with its NGAP and RRC tasks, and a UE camped on its cell.
struct Net {
    ngap: TaskHandle<NgapMessage>,
    sctp_rx: mpsc::Receiver<TaskMessage<SctpMessage>>,
    rls_rx: mpsc::Receiver<TaskMessage<RlsMessage>>,
    ue: UeRrcTask,
    ue_app_rx: mpsc::Receiver<UeTaskMessage<AppMessage>>,
    _ue_queues: Box<dyn std::any::Any>,
}

/// Warning SIBs of one broadcast; `None` stands for a Short Message.
type OnAir = Vec<(u64, Option<SystemInformationData>)>;

impl Net {
    async fn start(emergency_area_ids: Vec<u32>) -> Self {
        let config = GnbConfig {
            nci: 0x10,
            gnb_id_length: 32,
            plmn: Plmn::new(1, 1, false),
            tac: 1,
            emergency_area_ids,
            ..Default::default()
        };
        let (base, app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, sctp_rx) = GnbTaskBase::new(config, 64);
        drain(app_rx);
        drain(gtp_rx);
        let ngap = base.ngap_tx.clone();
        let mut ngap_task = nextgsim_gnb::NgapTask::new(base.clone());
        let mut rrc_task = nextgsim_gnb::RrcTask::new(base);
        tokio::spawn(async move { ngap_task.run(ngap_rx).await });
        tokio::spawn(async move { rrc_task.run(rrc_rx).await });

        let (ue_base, ue_app_rx, nas_rx, ue_rrc_rx, ue_rls_rx) =
            UeTaskBase::new(UeConfig::default(), 256);
        let mut net = Self {
            ngap,
            sctp_rx,
            rls_rx,
            ue: UeRrcTask::new(ue_base),
            ue_app_rx,
            _ue_queues: Box::new((nas_rx, ue_rrc_rx, ue_rls_rx)),
        };
        net.associate().await;
        net
    }

    /// SCTP association and NG Setup.
    async fn associate(&mut self) {
        self.to_ngap(NgapMessage::SctpAssociationUp {
            client_id: AMF,
            association_id: 1,
            in_streams: 8,
            out_streams: 8,
        })
        .await;
        let request = decode_ngap_pdu(&self.next_from_gnb().await).expect("an NGAP PDU");
        assert!(matches!(
            request,
            NGAP_PDU::InitiatingMessage(m) if matches!(m.value, InitiatingMessageValue::Id_NGSetup(_))
        ));
        self.to_gnb(NG_SETUP_RESPONSE.to_vec()).await;
    }

    async fn to_ngap(&self, msg: NgapMessage) {
        self.ngap.send(msg).await.expect("the NGAP task runs");
    }

    async fn to_gnb(&self, pdu: Vec<u8>) {
        self.to_ngap(NgapMessage::ReceiveNgapPdu {
            client_id: AMF,
            stream: 0,
            pdu: OctetString::from_slice(&pdu),
        })
        .await;
    }

    /// The next NGAP PDU of the gNB; warnings go on stream 0.
    async fn next_from_gnb(&mut self) -> Vec<u8> {
        loop {
            let msg = timeout(Duration::from_secs(5), self.sctp_rx.recv())
                .await
                .expect("the gNB answers");
            match msg {
                Some(TaskMessage::Message(SctpMessage::SendMessage {
                    client_id,
                    stream,
                    buffer,
                })) => {
                    assert_eq!((client_id, stream), (AMF, 0));
                    return buffer.data().to_vec();
                }
                Some(_) => {}
                None => panic!("the NGAP task runs"),
            }
        }
    }

    /// Sends a WRITE-REPLACE WARNING REQUEST, returns the area of the response.
    async fn warn(
        &mut self,
        request: &WriteReplaceWarningRequestData,
    ) -> Option<BroadcastArea<NrCgi>> {
        self.to_gnb(encode_write_replace_warning_request(request).expect("a request"))
            .await;
        let (id, completed) =
            decode_write_replace_warning_response(&self.next_from_gnb().await).expect("a response");
        assert_eq!(id, request.id);
        completed
    }

    /// Sends a PWS CANCEL REQUEST, returns the area of the response.
    async fn cancel(
        &mut self,
        request: &PwsCancelRequestData,
    ) -> Option<BroadcastArea<CancelledCell>> {
        self.to_gnb(encode_pws_cancel_request(request).expect("a request"))
            .await;
        let (id, cancelled) =
            decode_pws_cancel_response(&self.next_from_gnb().await).expect("a response");
        assert_eq!(id, request.id);
        cancelled
    }

    /// Lets `seconds` go by. The UE hears every broadcast; the warnings among
    /// them are returned with the second they came in.
    async fn listen(&mut self, seconds: u64) -> OnAir {
        let start = Instant::now();
        let end = start + Duration::from_secs(seconds);
        let mut on_air = Vec::new();
        while let Ok(Some(msg)) = timeout_at(end, self.rls_rx.recv()).await {
            let TaskMessage::Message(RlsMessage::BroadcastRrc {
                rrc_channel, data, ..
            }) = msg
            else {
                continue;
            };
            let second = start.elapsed().as_secs();
            if rrc_channel == RrcChannel::ShortMessage {
                assert_eq!(data.data(), [0x40], "etwsAndCmasIndication");
                on_air.push((second, None));
            } else if rrc_channel == RrcChannel::BcchDlSch {
                let si = decode_system_information(data.data())
                    .ok()
                    .filter(|si| si.sib6.is_some() || si.sib7.is_some() || si.sib8.is_some());
                on_air.extend(si.map(|si| (second, Some(si))));
            }
            self.ue.handle_downlink_rrc(1, rrc_channel, data).await;
        }
        on_air
    }

    /// The messages the UE showed since the last call.
    fn shown(&mut self) -> Vec<WarningMessage> {
        let mut shown = Vec::new();
        while let Ok(msg) = self.ue_app_rx.try_recv() {
            if let UeTaskMessage::Message(AppMessage::StatusUpdate(
                UeStatusUpdate::WarningReceived(message),
            )) = msg
            {
                shown.push(message);
            }
        }
        shown
    }

    fn shown_texts(&mut self) -> Vec<String> {
        let shown = self.shown().into_iter();
        shown.map(|m| m.text.expect("a text")).collect()
    }
}

fn drain<T: Send + 'static>(mut rx: mpsc::Receiver<TaskMessage<T>>) {
    tokio::spawn(async move { while rx.recv().await.is_some() {} });
}

fn cells() -> Option<BroadcastArea<NrCgi>> {
    Some(BroadcastArea::Cells(vec![this_cell()]))
}

/// The seconds of the Short Messages in `on_air`.
fn announced(on_air: &OnAir) -> Vec<u64> {
    let short = on_air.iter().filter(|(_, si)| si.is_none());
    short.map(|(second, _)| *second).collect()
}

/// A gNB that has just started tells the AMF, once.
#[tokio::test(start_paused = true)]
async fn a_started_gnb_sends_a_pws_restart_indication_once_900() {
    let mut net = Net::start(vec![]).await;
    let restart = decode_ngap_pdu(&net.next_from_gnb().await).expect("an NGAP PDU");
    assert!(is_pws_restart_indication(&restart));

    net.to_ngap(NgapMessage::SctpAssociationDown { client_id: AMF })
        .await;
    net.associate().await;
    assert_eq!(net.warn(&cmas(1, "x")).await, cells(), "the next PDU");
}

/// Start: the text of a long message reaches the user of the UE, once, however
/// often it is repeated.
#[tokio::test(start_paused = true)]
async fn a_warning_reaches_the_user_of_the_ue_900() {
    let mut net = Net::start(vec![]).await;
    net.next_from_gnb().await;
    let text = "Earthquake 地震. Move to higher ground at once. ".repeat(8);
    assert_eq!(net.warn(&cmas(0x4001, &text)).await, cells());
    let on_air = net.listen(120).await;
    assert_eq!(announced(&on_air), [0, 10, 20, 30, 40, 50]);
    let segments = on_air.iter().filter(|(_, si)| si.is_some()).count();
    assert!(
        segments > 6,
        "{segments}: one segment per broadcast is no test"
    );
    let shown = net.shown();
    assert_eq!(
        shown,
        [WarningMessage {
            kind: WarningKind::Cmas,
            message_identifier: 0x1112,
            serial_number: 0x4001,
            warning_type: None,
            text: Some(text),
            area_coordinates_octets: 0,
        }]
    );
}

/// Replace and concurrent (§8.9.1.2): a new message ends the ongoing one unless
/// the AMF asks for both.
#[tokio::test(start_paused = true)]
async fn a_warning_is_replaced_or_joined_900() {
    let mut net = Net::start(vec![]).await;
    net.next_from_gnb().await;
    let serials = |on_air: &OnAir| -> Vec<(u64, u16)> {
        let sibs = on_air
            .iter()
            .filter_map(|(second, si)| Some((*second, si.as_ref()?.sib8.as_ref()?.serial_number)));
        sibs.collect()
    };
    assert_eq!(net.warn(&cmas(1, "one")).await, cells());
    assert_eq!(serials(&net.listen(5).await), [(0, 1)]);
    assert_eq!(net.warn(&cmas(2, "two")).await, cells());
    assert_eq!(serials(&net.listen(15).await), [(0, 2), (10, 2)]);
    let both = WriteReplaceWarningRequestData {
        concurrent: true,
        ..cmas(3, "three")
    };
    assert_eq!(net.warn(&both).await, cells());
    assert_eq!(
        serials(&net.listen(12).await),
        [(0, 3), (5, 2), (10, 3)],
        "the second message goes on"
    );
    // The same request again: no new broadcast, the same answer.
    assert_eq!(net.warn(&both).await, cells());
    assert_eq!(serials(&net.listen(5).await), [(3, 2)]);
    assert_eq!(net.shown_texts(), ["one", "two", "three"]);
}

/// Cancel (§8.9.2.2), with the number of broadcasts, and cancel of all.
#[tokio::test(start_paused = true)]
async fn a_cancelled_warning_goes_off_the_air_900() {
    let mut net = Net::start(vec![]).await;
    net.next_from_gnb().await;
    let cancel = |serial_number, cancel_all| PwsCancelRequestData {
        id: cmas(serial_number, "").id,
        area: None,
        cancel_all,
    };
    let stopped = |broadcasts| {
        Some(BroadcastArea::Cells(vec![CancelledCell {
            cell: this_cell(),
            broadcasts,
        }]))
    };
    net.warn(&cmas(1, "one")).await;
    assert_eq!(announced(&net.listen(25).await).len(), 3);
    assert_eq!(net.cancel(&cancel(2, false)).await, None, "not ongoing");
    let elsewhere = PwsCancelRequestData {
        area: Some(WarningArea::TrackingAreas(vec![tai(2)])),
        ..cancel(1, true)
    };
    assert_eq!(net.cancel(&elsewhere).await, None);
    assert_eq!(announced(&net.listen(10).await).len(), 1, "still ongoing");
    assert_eq!(net.cancel(&cancel(1, false)).await, stopped(4));
    assert_eq!(announced(&net.listen(100).await).len(), 0);
    assert_eq!(net.cancel(&cancel(1, false)).await, None);

    for serial_number in [3, 4] {
        let both = WriteReplaceWarningRequestData {
            concurrent: true,
            ..cmas(serial_number, "x")
        };
        net.warn(&both).await;
    }
    net.listen(5).await;
    assert_eq!(net.cancel(&cancel(9, true)).await, stopped(0));
    assert_eq!(announced(&net.listen(100).await).len(), 0);
}

/// A warning for areas this gNB does not serve is answered without an area and
/// not broadcast; one for its emergency area is.
#[tokio::test(start_paused = true)]
async fn a_warning_for_another_area_is_not_broadcast_900() {
    let mut net = Net::start(vec![0x01_02_03]).await;
    net.next_from_gnb().await;
    let foreign = NrCgi {
        nr_cell_identity: 0x20,
        ..this_cell()
    };
    for area in [
        WarningArea::Cells(vec![foreign]),
        WarningArea::TrackingAreas(vec![tai(2)]),
        WarningArea::EmergencyAreas(vec![[9, 9, 9]]),
        WarningArea::NotNr,
    ] {
        let request = WriteReplaceWarningRequestData {
            area: Some(area),
            ..cmas(1, "one")
        };
        assert_eq!(net.warn(&request).await, None);
    }
    assert_eq!(announced(&net.listen(60).await).len(), 0);
    assert_eq!(net.shown(), []);

    let here = WriteReplaceWarningRequestData {
        area: Some(WarningArea::EmergencyAreas(vec![[9, 9, 9], [1, 2, 3]])),
        ..cmas(1, "one")
    };
    let served = BroadcastArea::EmergencyAreas(vec![([1, 2, 3], vec![this_cell()])]);
    assert_eq!(net.warn(&here).await, Some(served));
    net.listen(1).await;
    assert_eq!(net.shown_texts(), ["one"]);
}

/// ETWS: the primary notification in SIB6, the text in SIB7.
#[tokio::test(start_paused = true)]
async fn an_etws_warning_has_two_notifications_900() {
    let mut net = Net::start(vec![]).await;
    net.next_from_gnb().await;
    let mut etws = cmas(1, "Tsunami 津波");
    etws.id.message_identifier = 0x1101;
    etws.warning_type = Some([0x03, 0x80]);
    assert_eq!(net.warn(&etws).await, cells());
    net.listen(3).await;
    let shown = net.shown();
    let seen: Vec<_> = shown
        .iter()
        .map(|m| (m.kind, m.warning_type, m.text.as_deref()))
        .collect();
    assert_eq!(
        seen,
        [
            (WarningKind::EtwsPrimary, Some(0x0380), None),
            (WarningKind::EtwsSecondary, None, Some("Tsunami 津波")),
        ]
    );
}

/// A request without a mandatory IE is refused with an ERROR INDICATION that
/// names it, and nothing goes on the air.
#[tokio::test(start_paused = true)]
async fn a_request_without_a_mandatory_ie_is_refused_900() {
    let mut net = Net::start(vec![]).await;
    net.next_from_gnb().await;
    // The Message Identifier alone.
    let octets = [
        0x00, 0x33, 0x00, 0x09, 0x00, 0x00, 0x01, 0x00, 0x23, 0x00, 0x02, 0x11, 0x12,
    ];
    net.to_gnb(octets.to_vec()).await;
    let refusal = decode_error_indication(&net.next_from_gnb().await).expect("an ERROR INDICATION");
    let diagnostics = refusal.criticality_diagnostics.expect("diagnostics");
    assert_eq!(diagnostics.procedure_code, Some(51));
    assert_eq!(diagnostics.ies_criticality_diagnostics[0].ie_id, 95);
    assert_eq!(announced(&net.listen(30).await).len(), 0);
}

/// #336: a cell with no AMF is off the air. A warning goes on when the AMF is
/// back, and what was missed is not made up for.
#[tokio::test(start_paused = true)]
async fn a_warning_pauses_while_the_cell_is_off_the_air_900() {
    let mut net = Net::start(vec![]).await;
    net.next_from_gnb().await;
    net.warn(&cmas(1, "one")).await;
    assert_eq!(announced(&net.listen(15).await), [0, 10]);
    net.to_ngap(NgapMessage::SctpAssociationDown { client_id: AMF })
        .await;
    assert_eq!(announced(&net.listen(35).await).len(), 0);
    net.associate().await;
    assert_eq!(announced(&net.listen(100).await), [0, 10, 20, 30]);
}
