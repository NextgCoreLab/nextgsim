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
    UeContextReleaseCommandParams, UeNgapIds,
};
use nextgsim_rls::{codec, PduType, RlsHeartbeat, RlsMessage as Wire, RlsPduTransmission};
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
        // One uplink PDU on DRB 1, so that the UE has L2 entities.
        let rlc = nextgsim_rlc::RlcUmPdu {
            si: nextgsim_rlc::SegmentationInfo::FullSdu,
            sn: 0,
            so: None,
            data: vec![0x80, 0, 0, 0x45, 0, 0, 0],
        };
        let data = codec::encode(&Wire::PduTransmission(RlsPduTransmission {
            sti: sti(ue_id),
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: 1,
            pdu: Bytes::from(rlc.encode_sn12()),
            c_rnti: None,
        }));
        socket.send_to(&data, gnb).await.expect("uplink");
    }
    socket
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
            let command = encode_ue_context_release_command(&UeContextReleaseCommandParams {
                ue_ngap_ids: UeNgapIds::Pair {
                    amf_ue_ngap_id: request.amf_ue_ngap_id,
                    ran_ue_ngap_id: request.ran_ue_ngap_id,
                },
                cause: NgSetupFailureCause::Nas(NasCause::NormalRelease),
            })
            .expect("a command");
            let msg = NgapMessage::ReceiveNgapPdu {
                client_id: 1,
                stream: 1,
                pdu: OctetString::from_slice(&command),
            };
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
