//! The gNB's tasks with queues of one place: none of them stops for good (#902).
//!
//! The tasks under test run as in the gNB. The test plays the others and reads what they
//! are sent at once.

use std::collections::BTreeSet;
use std::future::Future;
use std::time::Duration;

use nextgsim_common::config::GnbConfig;
use nextgsim_common::OctetString;
use nextgsim_gtp::codec::GtpHeader;
use nextgsim_ngap::procedures::nas_transport::decode_uplink_nas_transport;
use nextgsim_ngap::procedures::ng_setup::{NasCause, NgSetupFailureCause};
use nextgsim_ngap::procedures::pdu_session_resource_notify::decode_pdu_session_resource_notify;
use nextgsim_ngap::procedures::ue_context_release::{
    encode_ue_context_release_command, UeContextReleaseCommandParams, UeNgapIds,
};
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::procedures::information_transfer::{
    encode_ul_information_transfer, UlInformationTransferParams,
};
use nextgsim_rrc::procedures::rrc_release::decode_rrc_release;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::timeout;

use crate::app::AppTask;
use crate::gtp::GtpTask;
use crate::ngap::NgapTask;
use crate::queues::OUTBOX_LIMIT;
use crate::rrc::RrcTask;
use crate::tasks::{
    AppMessage, CliCommand, GnbCliCommandType, GnbTaskBase, NgapMessage, RlsMessage, RrcMessage,
    SctpMessage, Task, TaskHandle, TaskMessage,
};

/// More than an `Outbox` takes before it is full.
const UES: i32 = OUTBOX_LIMIT as i32 + 44;
/// The GTP task reports 10 lost sessions per period.
const UPF_UES: i32 = 30;
const STOPPED: Duration = Duration::from_secs(20);

fn config() -> GnbConfig {
    GnbConfig {
        link_ip: "127.0.0.1".parse().unwrap(),
        ngap_ip: "127.0.0.1".parse().unwrap(),
        gtp_ip: "127.0.0.1".parse().unwrap(),
        ..Default::default()
    }
}

fn run<T: Task + 'static>(
    mut task: T,
    rx: mpsc::Receiver<TaskMessage<T::Message>>,
) -> JoinHandle<T> {
    tokio::spawn(async move {
        task.run(rx).await;
        task
    })
}

async fn ended<T>(task: JoinHandle<T>) -> T {
    timeout(STOPPED, task)
        .await
        .expect("the task ends")
        .expect("no panic")
}

async fn in_time<F: Future>(what: &str, work: F) -> F::Output {
    timeout(STOPPED, work)
        .await
        .unwrap_or_else(|_| panic!("the tasks wait for each other: {what}"))
}

async fn next<T>(rx: &mut mpsc::Receiver<TaskMessage<T>>) -> T {
    match rx.recv().await {
        Some(TaskMessage::Message(msg)) => msg,
        _ => panic!("the tasks run"),
    }
}

/// Reads a queue nobody looks at.
fn drain<T: Send + 'static>(mut rx: mpsc::Receiver<TaskMessage<T>>) {
    tokio::spawn(async move { while rx.recv().await.is_some() {} });
}

/// Hands on what `rx` gets to `to`, and reports the UE contexts that were removed.
fn removals(
    mut rx: mpsc::Receiver<TaskMessage<AppMessage>>,
    to: Option<TaskHandle<AppMessage>>,
) -> mpsc::UnboundedReceiver<i32> {
    let (removed_tx, removed) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(TaskMessage::Message(msg)) = rx.recv().await {
            let gone = match &msg {
                AppMessage::UeContextRemove { ue_id } => Some(*ue_id),
                _ => None,
            };
            if let Some(to) = &to {
                to.send(msg).await.expect("the App task runs");
            }
            if let Some(ue_id) = gone {
                let _ = removed_tx.send(ue_id);
            }
        }
    });
    removed
}

fn uplink_nas(ue_id: i32) -> RrcMessage {
    let pdu = encode_ul_information_transfer(&UlInformationTransferParams {
        dedicated_nas_message: Some(vec![0x7E, 0x00, 0x67]),
    })
    .expect("an uplink PDU");
    RrcMessage::UplinkRrc {
        ue_id,
        rrc_channel: RrcChannel::UlDcch,
        data: OctetString::from_slice(&pdu),
        c_rnti: None,
    }
}

/// The AMF is lost while all its UEs send NAS messages: NGAP has a release for RRC for each
/// UE, and RRC has uplink NAS for NGAP.
#[tokio::test]
async fn an_amf_is_lost_while_uplink_nas_arrives() {
    let (base, app_rx, ngap_rx, rrc_rx, gtp_rx, mut rls_rx, mut sctp_rx) =
        GnbTaskBase::new(config(), 1);
    drain(gtp_rx);
    let mut removed = removals(app_rx, None);
    let mut rrc = RrcTask::new(base.clone());
    let mut ngap = NgapTask::new(base.clone());
    ngap.seed_ready_amf();
    for ue_id in 0..UES {
        rrc.seed_connected_ue(ue_id);
        ngap.seed_ue(ue_id, Some(1000 + i64::from(ue_id))).await;
    }
    let (rrc, ngap) = (run(rrc, rrc_rx), run(ngap, ngap_rx));

    let (nas_tx, mut nas) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(TaskMessage::Message(msg)) = sctp_rx.recv().await {
            if let SctpMessage::SendMessage { buffer, .. } = msg {
                if decode_uplink_nas_transport(buffer.data()).is_ok() {
                    let _ = nas_tx.send(());
                }
            }
        }
    });
    let (released_tx, mut released) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(TaskMessage::Message(msg)) = rls_rx.recv().await {
            if let RlsMessage::DownlinkRrc { ue_id, data, .. } = msg {
                if decode_rrc_release(data.data()).is_ok() {
                    let _ = released_tx.send(ue_id);
                }
            }
        }
    });

    let to_rrc = base.rrc_tx.clone();
    let uplink = tokio::spawn(async move {
        for n in 0.. {
            if to_rrc.send(uplink_nas(n % UES)).await.is_err() {
                break;
            }
        }
    });
    in_time("before the loss", nas.recv()).await;
    let down = NgapMessage::SctpAssociationDown { client_id: 1 };
    in_time("the loss", base.ngap_tx.send(down))
        .await
        .expect("runs");

    let mut seen = (BTreeSet::new(), BTreeSet::new());
    for _ in 0..UES {
        seen.0.insert(
            in_time("the RRCReleases", released.recv())
                .await
                .expect("runs"),
        );
        seen.1.insert(
            in_time("the App's updates", removed.recv())
                .await
                .expect("runs"),
        );
    }
    let all: BTreeSet<i32> = (0..UES).collect();
    assert_eq!(
        seen,
        (all.clone(), all),
        "each UE is released, on the air and for the CLI"
    );

    uplink.abort();
    base.ngap_tx.shutdown().await.expect("runs");
    base.rrc_tx.shutdown().await.expect("runs");
    let left: usize = ended(ngap)
        .await
        .per_ue_entries()
        .iter()
        .chain(&ended(rrc).await.per_ue_entries())
        .map(|(_, entries)| entries)
        .sum();
    assert_eq!(left, 0);
    assert!(base.signalling_backlogs.count() > 0, "`status` shows it");
}

/// `ue-release` commands arrive while NGAP tells the App task about many UEs that go.
#[tokio::test]
async fn ues_are_released_from_the_cli_while_an_amf_is_lost() {
    let (mut base, app_rx, ngap_rx, rrc_rx, gtp_rx, _rls_rx, sctp_rx) =
        GnbTaskBase::new(config(), 1);
    drain(rrc_rx);
    drain(gtp_rx);
    drain(sctp_rx);
    let app = run(AppTask::new_without_cli(base.clone()), app_rx);
    let to_app = base.app_tx.clone();
    // NGAP's messages to the App task pass through the test, which counts them.
    let (tx, rx) = mpsc::channel(1);
    base.app_tx = TaskHandle::new(tx);
    let mut removed = removals(rx, Some(to_app.clone()));

    let mut ngap = NgapTask::new(base.clone());
    ngap.seed_ready_amf();
    for ue_id in 0..UES {
        ngap.seed_ue(ue_id, Some(1000 + i64::from(ue_id))).await;
    }
    let ngap = run(ngap, ngap_rx);

    let commands = to_app.clone();
    let cli = tokio::spawn(async move {
        for n in 0.. {
            let command = AppMessage::CliCommand(CliCommand {
                command: GnbCliCommandType::UeRelease { ue_id: n % UES },
                response_addr: None,
            });
            if commands.send(command).await.is_err() {
                break;
            }
        }
    });
    let down = NgapMessage::SctpAssociationDown { client_id: 1 };
    in_time("the loss", base.ngap_tx.send(down))
        .await
        .expect("runs");
    for _ in 0..UES {
        in_time("the App's updates", removed.recv())
            .await
            .expect("runs");
    }

    cli.abort();
    in_time("NGAP reads", base.ngap_tx.shutdown())
        .await
        .expect("runs");
    assert_eq!(ended(ngap).await.per_ue_entries()[0], ("NGAP contexts", 0));
    in_time("App reads", to_app.shutdown()).await.expect("runs");
    assert_eq!(
        ended(app).await.listed_ues(),
        0,
        "the CLI lists no UE that is gone"
    );
}

/// A UPF restarts: GTP has a lost session of each UE for NGAP, while NGAP has work for GTP.
#[tokio::test]
async fn a_upf_restarts_while_other_ues_are_released() {
    let (base, app_rx, ngap_rx, rrc_rx, gtp_rx, _rls_rx, mut sctp_rx) =
        GnbTaskBase::new(config(), 1);
    drain(app_rx);
    drain(rrc_rx);
    let upf = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let upf_addr = upf.local_addr().unwrap();
    let (mut gtp, gnb) = GtpTask::with_test_session(base.clone(), 5000, upf_addr).await;
    let mut ngap = NgapTask::new(base.clone());
    ngap.seed_ready_amf();
    for ue_id in 0..2 * UPF_UES {
        ngap.seed_ue(ue_id, Some(1000 + i64::from(ue_id))).await;
        if ue_id < UPF_UES {
            gtp.seed_ue_with_session(ue_id, upf_addr);
        }
    }
    let _tasks = (run(gtp, gtp_rx), run(ngap, ngap_rx));

    for counter in [7, 8] {
        let echo = GtpHeader::echo_response(0).with_recovery(counter);
        upf.send_to(&echo.encode(), gnb).await.unwrap();
    }
    let to_ngap = base.ngap_tx.clone();
    tokio::spawn(async move {
        for ue_id in UPF_UES..2 * UPF_UES {
            let command = encode_ue_context_release_command(&UeContextReleaseCommandParams {
                ue_ngap_ids: UeNgapIds::AmfOnly(1000 + ue_id as u64),
                cause: NgSetupFailureCause::Nas(NasCause::NormalRelease),
            })
            .expect("a command");
            let msg = NgapMessage::ReceiveNgapPdu {
                client_id: 1,
                stream: 1,
                pdu: OctetString::from_slice(&command),
            };
            to_ngap.send(msg).await.expect("runs");
        }
    });

    let (mut notified, mut others) = (BTreeSet::new(), 0);
    while notified.len() < UPF_UES as usize || others < UPF_UES {
        let msg = in_time("the messages to the AMF", next(&mut sctp_rx)).await;
        let SctpMessage::SendMessage { buffer, .. } = msg else {
            panic!("only NGAP messages");
        };
        match decode_pdu_session_resource_notify(buffer.data()) {
            Ok(notify) => assert!(notified.insert(notify.amf_ue_ngap_id)),
            Err(_) => others += 1, // a Release Complete
        }
    }
    assert_eq!(others, UPF_UES);
}
