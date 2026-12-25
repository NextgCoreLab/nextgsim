//! 100 UEs lose their radio link, and nothing of them stays in the gNB (#915).
//!
//! The RLS, RRC, NGAP and GTP tasks run as in the gNB. The UEs are on the wire, and
//! the test plays the AMF.

use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use nextgsim_common::config::GnbConfig;
use nextgsim_common::OctetString;
use nextgsim_ngap::procedures::ng_setup::{NasCause, NgSetupFailureCause, RadioNetworkCause};
use nextgsim_ngap::procedures::ue_context_release::{
    decode_ue_context_release_request, encode_ue_context_release_command,
    UeContextReleaseCommandParams, UeContextReleaseRequestData, UeNgapIds,
};
use nextgsim_rls::{codec, PduType, RlsHeartbeat, RlsMessage as Wire, RlsPduTransmission};
use nextgsim_rrc::procedures::rrc_release::decode_rrc_release;
use tokio::net::UdpSocket;
use tokio::time::timeout;

use crate::gtp::GtpTask;
use crate::ngap::NgapTask;
use crate::rls::RlsTask;
use crate::rrc::RrcTask;
use crate::tasks::{
    AppMessage, GnbTaskBase, NgapMessage, SctpMessage, Task, TaskMessage, DEFAULT_CHANNEL_CAPACITY,
};

const UES: i32 = 100;
const STOPPED: Duration = Duration::from_secs(20);

/// What a UE has when its link is lost: `ue_id % 4`.
const ANSWERED: i32 = 0; // an AMF id; the AMF answers the request
const UNANSWERED: i32 = 1; // an AMF id; the AMF stays silent
const NO_AMF_ID: i32 = 2; // an NGAP context without an AMF id
                          // 3: only an RRC connection

fn sti(ue_id: i32) -> u64 {
    0x9150_0000 + ue_id as u64
}

/// One uplink PDU of `ue_id` on DRB 1.
fn uplink(ue_id: i32) -> Bytes {
    let rlc = nextgsim_rlc::RlcUmPdu {
        si: nextgsim_rlc::SegmentationInfo::FullSdu,
        sn: 0,
        so: None,
        data: vec![0x80, 0, 0, 0x45, 0, 0, 0],
    };
    codec::encode(&Wire::PduTransmission(RlsPduTransmission {
        sti: sti(ue_id),
        pdu_type: PduType::Data,
        pdu_id: 0,
        payload: 1,
        pdu: Bytes::from(rlc.encode_sn12()),
        c_rnti: None,
        srb: None,
    }))
}

/// All UEs on one socket: UE `ue_id` is the one the cell hears as number `ue_id`.
async fn ues_on_the_cell(gnb: SocketAddr) -> UdpSocket {
    let socket = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
    let mut buf = [0u8; 2048];
    for ue_id in 0..UES {
        let heartbeat = codec::encode(&Wire::Heartbeat(RlsHeartbeat::new(sti(ue_id))));
        loop {
            // Again until the cell has bound its socket.
            let _ = socket.send_to(&heartbeat, gnb).await;
            if let Ok(Ok(_)) = timeout(Duration::from_millis(200), socket.recv(&mut buf)).await {
                break;
            }
        }
        // So that the UE has L2 entities.
        socket.send_to(&uplink(ue_id), gnb).await.expect("uplink");
    }
    socket
}

/// The AMF's answer to `request`.
fn release_command(request: &UeContextReleaseRequestData) -> NgapMessage {
    let command = encode_ue_context_release_command(&UeContextReleaseCommandParams {
        ue_ngap_ids: UeNgapIds::Pair {
            amf_ue_ngap_id: request.amf_ue_ngap_id,
            ran_ue_ngap_id: request.ran_ue_ngap_id,
        },
        cause: NgSetupFailureCause::Nas(NasCause::NormalRelease),
    })
    .expect("a command");
    NgapMessage::ReceiveNgapPdu {
        client_id: 1,
        stream: 1,
        pdu: OctetString::from_slice(&command),
    }
}

#[tokio::test]
async fn a_hundred_losses_leave_nothing_behind() {
    let config = GnbConfig {
        link_ip: "127.0.0.1".parse().unwrap(),
        ngap_ip: "127.0.0.1".parse().unwrap(),
        gtp_ip: "127.0.0.1".parse().unwrap(),
        radio_link_loss_guard_secs: 1,
        ngap_tngreloc_overall_secs: 1,
        ..Default::default()
    };
    let (base, mut app_rx, ngap_rx, rrc_rx, gtp_rx, rls_rx, mut sctp_rx) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let gnb = {
        let probe = UdpSocket::bind("127.0.0.1:0").await.expect("probe");
        probe.local_addr().unwrap()
    };
    // The App task: says when a context is gone.
    let (gone_tx, mut gone) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(msg) = app_rx.recv().await {
            if let TaskMessage::Message(AppMessage::UeContextRemove { ue_id }) = msg {
                let _ = gone_tx.send(ue_id);
            }
        }
    });

    let upf: SocketAddr = "127.0.0.1:9".parse().unwrap();
    let mut rls = RlsTask::with_bind_address(base.clone(), gnb);
    let mut rrc = RrcTask::new(base.clone());
    let mut ngap = NgapTask::new(base.clone());
    let (mut gtp, _) = GtpTask::with_test_session(base.clone(), 5000, upf).await;
    ngap.seed_ready_amf();
    for ue_id in 0..UES {
        rrc.seed_connected_ue(ue_id);
        gtp.seed_ue_with_session(ue_id, upf);
        match ue_id % 4 {
            ANSWERED | UNANSWERED => ngap.seed_ue(ue_id, Some(1000 + i64::from(ue_id))).await,
            NO_AMF_ID => ngap.seed_ue(ue_id, None).await,
            _ => {}
        }
    }
    let rls = tokio::spawn(async move {
        rls.run(rls_rx).await;
        rls
    });
    let rrc = tokio::spawn(async move {
        rrc.run(rrc_rx).await;
        rrc
    });
    let ngap = tokio::spawn(async move {
        ngap.run(ngap_rx).await;
        ngap
    });
    let gtp = tokio::spawn(async move {
        gtp.run(gtp_rx).await;
        gtp
    });

    // The AMF.
    let ngap_tx = base.ngap_tx.clone();
    let amf = tokio::spawn(async move {
        let mut asked = Vec::new();
        while let Some(msg) = sctp_rx.recv().await {
            let TaskMessage::Message(SctpMessage::SendMessage { buffer, .. }) = msg else {
                break;
            };
            let Ok(request) = decode_ue_context_release_request(buffer.data()) else {
                continue; // a Release Complete
            };
            assert_eq!(
                request.cause,
                NgSetupFailureCause::RadioNetwork(RadioNetworkCause::RadioConnectionWithUeLost)
            );
            let ue_id = request.amf_ue_ngap_id as i32 - 1000;
            asked.push(ue_id);
            if ue_id % 4 == UNANSWERED {
                continue;
            }
            let msg = release_command(&request);
            ngap_tx.send(msg).await.expect("the NGAP task runs");
        }
        asked.sort_unstable();
        asked
    });

    let _silent = ues_on_the_cell(gnb).await;
    // From here on no UE sends anything.
    let with_context = (0..UES).filter(|id| id % 4 != 3).count();
    for n in 0..with_context {
        timeout(STOPPED, gone.recv())
            .await
            .unwrap_or_else(|_| panic!("only {n} of {with_context} UEs were released"));
    }

    // Each task first handles what the one before it has sent.
    base.ngap_tx.shutdown().await.expect("runs");
    let ngap = timeout(STOPPED, ngap).await.expect("ends").expect("ends");
    base.rrc_tx.shutdown().await.expect("runs");
    let rrc = timeout(STOPPED, rrc).await.expect("ends").expect("ends");
    base.gtp_tx.shutdown().await.expect("runs");
    let gtp = timeout(STOPPED, gtp).await.expect("ends").expect("ends");
    base.rls_tx.shutdown().await.expect("runs");
    let rls = timeout(STOPPED, rls).await.expect("ends").expect("ends");
    base.sctp_tx.shutdown().await.expect("runs");
    let asked = timeout(STOPPED, amf).await.expect("ends").expect("ends");

    let known: Vec<i32> = (0..UES).filter(|id| id % 4 <= UNANSWERED).collect();
    assert_eq!(asked, known, "one request for each UE the AMF knows");
    let left: Vec<_> = [
        ngap.per_ue_entries(),
        rrc.per_ue_entries(),
        gtp.per_ue_entries(),
        rls.per_ue_entries(),
    ]
    .concat()
    .into_iter()
    .filter(|(name, entries)| *entries > usize::from(*name == "tunnels"))
    .collect();
    assert!(left.is_empty(), "left behind: {left:?}");
    for ue_id in 0..UES {
        assert_eq!(base.ue_distances.get(ue_id), None);
    }
}

/// A UE is heard again within the guard, from another address, but sends nothing: it
/// may have gone to RRC_IDLE, so it is released. The RRCRelease reaches it at the new
/// address, so a UE that was still connected goes to RRC_IDLE as well.
#[tokio::test]
async fn a_returned_ue_that_stays_silent_receives_the_release() {
    returned_ue_is_released(false, STOPPED)
        .await
        .expect("the RRCRelease must reach the UE where it is now");
}

/// The same UE is not released if it sends user data.
#[tokio::test]
async fn a_returned_ue_that_sends_data_is_not_released() {
    // The guard ends 4 to 4.5 s after the last heartbeat, 2.7 s of which are over.
    returned_ue_is_released(true, Duration::from_secs(4))
        .await
        .expect_err("a UE that uses its connection must keep it");
}

/// A connected UE falls silent until the cell has lost it, and comes back on another
/// address with heartbeats and, if `sends_data`, one uplink PDU. Waits for an
/// RRCRelease there for `limit`.
async fn returned_ue_is_released(
    sends_data: bool,
    limit: Duration,
) -> Result<(), tokio::time::error::Elapsed> {
    let config = GnbConfig {
        link_ip: "127.0.0.1".parse().unwrap(),
        ngap_ip: "127.0.0.1".parse().unwrap(),
        gtp_ip: "127.0.0.1".parse().unwrap(),
        radio_link_loss_guard_secs: 2,
        ..Default::default()
    };
    let (base, _app_rx, ngap_rx, rrc_rx, _gtp_rx, rls_rx, mut sctp_rx) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let gnb = {
        let probe = UdpSocket::bind("127.0.0.1:0").await.expect("probe");
        probe.local_addr().unwrap()
    };
    let mut rls = RlsTask::with_bind_address(base.clone(), gnb);
    let mut rrc = RrcTask::new(base.clone());
    let mut ngap = NgapTask::new(base.clone());
    ngap.seed_ready_amf();
    ngap.seed_ue(0, Some(1000)).await;
    rrc.seed_connected_ue(0);
    tokio::spawn(async move { rls.run(rls_rx).await });
    tokio::spawn(async move { rrc.run(rrc_rx).await });
    tokio::spawn(async move { ngap.run(ngap_rx).await });

    // Heard once, then silent until the cell has lost it (2 to 2.5 s).
    let heartbeat = codec::encode(&Wire::Heartbeat(RlsHeartbeat::new(sti(0))));
    let mut buf = [0u8; 2048];
    let before = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
    let heard = async {
        loop {
            let _ = before.send_to(&heartbeat, gnb).await;
            if let Ok(Ok(_)) = timeout(Duration::from_millis(200), before.recv(&mut buf)).await {
                break;
            }
        }
    };
    timeout(STOPPED, heard).await.expect("the cell runs");
    tokio::time::sleep(Duration::from_millis(2700)).await;

    // Back, from another address, with heartbeats only.
    let after = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
    after.send_to(&heartbeat, gnb).await.expect("heartbeat");
    if sends_data {
        after.send_to(&uplink(0), gnb).await.expect("uplink");
    }
    let released = async {
        let mut beat = tokio::time::interval(Duration::from_millis(500));
        loop {
            tokio::select! {
                _ = beat.tick() => {
                    after.send_to(&heartbeat, gnb).await.expect("heartbeat");
                }
                Some(msg) = sctp_rx.recv() => {
                    let TaskMessage::Message(SctpMessage::SendMessage { buffer, .. }) = msg else {
                        continue;
                    };
                    let Ok(request) = decode_ue_context_release_request(buffer.data()) else {
                        continue;
                    };
                    base.ngap_tx.send(release_command(&request)).await.expect("runs");
                }
                Ok(len) = after.recv(&mut buf) => {
                    let pdu = codec::decode(&Bytes::copy_from_slice(&buf[..len]));
                    if let Ok(Wire::PduTransmission(pdu)) = pdu {
                        if decode_rrc_release(&pdu.pdu).is_ok() {
                            break;
                        }
                    }
                }
            }
        }
    };
    timeout(limit, released).await
}

/// A UE that has gone to RRC_IDLE by itself asks for a new connection while the cell
/// still has the old one (#916). It is set up at once under a new id, its first NAS
/// message reaches the AMF, and the AMF is asked to release the old connection.
#[tokio::test]
async fn a_new_connection_replaces_the_one_the_ue_has_left() {
    use nextgsim_ngap::procedures::initial_ue_message::decode_initial_ue_message;
    use nextgsim_rls::RrcChannel;
    use nextgsim_rrc::procedures::rrc_setup::{
        decode_rrc_setup, encode_rrc_setup_complete, encode_rrc_setup_request,
        RrcEstablishmentCause, RrcSetupCompleteParams, RrcSetupRequestParams, UeIdentity,
    };

    let config = GnbConfig {
        link_ip: "127.0.0.1".parse().unwrap(),
        ngap_ip: "127.0.0.1".parse().unwrap(),
        gtp_ip: "127.0.0.1".parse().unwrap(),
        ..Default::default()
    };
    let (base, _app_rx, ngap_rx, rrc_rx, _gtp_rx, rls_rx, mut sctp_rx) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let gnb = {
        let probe = UdpSocket::bind("127.0.0.1:0").await.expect("probe");
        probe.local_addr().unwrap()
    };
    let mut rls = RlsTask::with_bind_address(base.clone(), gnb);
    let mut rrc = RrcTask::new(base.clone());
    let mut ngap = NgapTask::new(base.clone());
    ngap.seed_ready_amf();
    ngap.seed_ue(0, Some(1000)).await;
    rrc.handle_radio_power_on();
    rrc.seed_connected_ue(0);
    tokio::spawn(async move { rls.run(rls_rx).await });
    tokio::spawn(async move { rrc.run(rrc_rx).await });
    tokio::spawn(async move { ngap.run(ngap_rx).await });

    let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
    let heartbeat = codec::encode(&Wire::Heartbeat(RlsHeartbeat::new(sti(0))));
    let mut buf = [0u8; 2048];
    loop {
        let _ = ue.send_to(&heartbeat, gnb).await;
        if let Ok(Ok(_)) = timeout(Duration::from_millis(200), ue.recv(&mut buf)).await {
            break;
        }
    }
    let rrc_pdu = |channel: RrcChannel, pdu: Vec<u8>| {
        codec::encode(&Wire::PduTransmission(RlsPduTransmission {
            sti: sti(0),
            pdu_type: PduType::Rrc,
            pdu_id: 0,
            payload: channel as u32,
            pdu: Bytes::from(pdu),
            c_rnti: None,
            srb: None,
        }))
    };
    let request = encode_rrc_setup_request(&RrcSetupRequestParams {
        ue_identity: UeIdentity::RandomValue(0x916),
        establishment_cause: RrcEstablishmentCause::MoSignalling,
    })
    .expect("a request");
    ue.send_to(&rrc_pdu(RrcChannel::UlCcch, request), gnb)
        .await
        .expect("sent");

    let nas = vec![0x7E, 0x00, 0x4C];
    let (mut asked, mut initial) = (None, None);
    let both = async {
        while asked.is_none() || initial.is_none() {
            tokio::select! {
                Ok(len) = ue.recv(&mut buf) => {
                    let Ok(Wire::PduTransmission(pdu)) =
                        codec::decode(&Bytes::copy_from_slice(&buf[..len]))
                    else {
                        continue;
                    };
                    let Ok(setup) = decode_rrc_setup(&pdu.pdu) else {
                        continue;
                    };
                    let complete = encode_rrc_setup_complete(&RrcSetupCompleteParams {
                        rrc_transaction_id: setup.rrc_transaction_id,
                        selected_plmn_identity: 1,
                        registered_amf: None,
                        guami_type: None,
                        s_nssai_list: None,
                        dedicated_nas_message: nas.clone(),
                        ng_5g_s_tmsi_value: None,
                    })
                    .expect("a Complete");
                    ue.send_to(&rrc_pdu(RrcChannel::UlDcch, complete), gnb)
                        .await
                        .expect("sent");
                }
                Some(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) =
                    sctp_rx.recv() =>
                {
                    if let Ok(request) = decode_ue_context_release_request(buffer.data()) {
                        asked = Some(request);
                    } else if let Ok(message) = decode_initial_ue_message(buffer.data()) {
                        initial = Some(message);
                    }
                }
            }
        }
    };
    timeout(STOPPED, both).await.expect("both messages");
    let (asked, initial) = (asked.unwrap(), initial.unwrap());
    assert_eq!(asked.amf_ue_ngap_id, 1000);
    assert_eq!(
        asked.cause,
        NgSetupFailureCause::RadioNetwork(RadioNetworkCause::RadioConnectionWithUeLost)
    );
    assert_eq!(initial.nas_pdu, nas);
    assert_ne!(
        initial.ran_ue_ngap_id, asked.ran_ue_ngap_id,
        "the old connection keeps its id until it is released"
    );
}
