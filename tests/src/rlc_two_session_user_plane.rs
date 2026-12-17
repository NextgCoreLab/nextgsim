//! #34 — two-PDU-session user plane over the real RLS transport.
//!
//! Runs the REAL gNB and UE RLS tasks in one process over loopback UDP, with
//! real cell discovery, and carries user data on two PDU sessions at once:
//!
//! ```text
//! gNB RlsMessage::DownlinkData{psi 1}  ──┐
//! gNB RlsMessage::DownlinkData{psi 5}  ──┤ per-(UE, bearer) RLC entities
//!                                        ▼
//!                              UDP (RLS PduTransmission)
//!                                        ▼
//!                        UE per-PSI RLC entities → reassembly
//!                                        ▼
//!                     NasMessage::UplinkDataDelivery{psi, data}
//! ```
//!
//! Before this landed the gNB kept ONE RLC entity per UE while the UE kept one
//! per PSI, so both sessions shared a single sequence-number space and a single
//! reassembly buffer on the gNB side — TS 38.322 §4.2.1 gives each radio bearer
//! its own entity precisely so that cannot happen. The per-bearer SN assertion
//! lives in `nextgsim-gnb`'s unit tests (`two_pdu_sessions_get_independent_
//! sequence_number_spaces`); this test is the end-to-end half: both sessions
//! carry their own payload, segmented and unsegmented, with no cross-delivery.
//!
//! The Docker/E2E job (`workflow_dispatch`) covers the same path against
//! nextgcore; this one runs on every push.

use std::net::SocketAddr;
use std::time::Duration;

use nextgsim_common::config::{GnbConfig, UeConfig};
use nextgsim_common::{OctetString, Plmn};
use nextgsim_gnb::tasks::{
    GnbTaskBase, RlsMessage as GnbRlsMessage, RrcMessage as GnbRrcMessage,
    TaskMessage as GnbTaskMessage,
};
use nextgsim_gnb::RlsTask as GnbRlsTask;
use nextgsim_gnb::Task as GnbTask;
use nextgsim_ue::rls::{RlsTask as UeRlsTask, RlsTaskConfig};
use nextgsim_ue::{
    NasMessage, RlsMessage as UeRlsMessage, Task as UeTask, TaskMessage as UeTaskMessage,
    UeTaskBase,
};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

const PSI_A: i32 = 1;
const PSI_B: i32 = 5;
/// The QoS flow every payload here rides (issue #44). 5QI 9 is best-effort non-GBR,
/// so it is a flow the policy maps to a session's **default** DRB — the only bearer
/// either session has in this test.
///
/// Both sessions name the same QFI because a QFI is scoped to its PDU session
/// (TS 23.501 §5.7.1.1): QFI 9 on PSI 1 and QFI 9 on PSI 5 are two different flows,
/// so nothing about the two-session split is made ambiguous by sharing the number.
const QFI_NON_GBR: u8 = 9;
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(10);

fn gnb_config() -> GnbConfig {
    GnbConfig {
        nci: 0x000000010,
        gnb_id_length: 32,
        plmn: Plmn::new(1, 1, false),
        tac: 1,
        ..Default::default()
    }
}

/// A loopback address with a port the OS has just confirmed free.
///
/// The gNB RLS task binds a fixed address and the UE has to be told that address
/// up front, so the port cannot be left to the OS at bind time.
async fn free_loopback_addr() -> SocketAddr {
    let probe = UdpSocket::bind("127.0.0.1:0")
        .await
        .expect("probe socket for a free port");
    probe.local_addr().expect("probe local address")
}

/// The running two-sided harness: both real RLS tasks, plus the channels their
/// handlers emit on.
struct Harness {
    gnb_rls_tx: nextgsim_gnb::tasks::TaskHandle<GnbRlsMessage>,
    ue_rls_tx: nextgsim_ue::TaskHandle<UeRlsMessage>,
    gnb_rrc_rx: mpsc::Receiver<GnbTaskMessage<GnbRrcMessage>>,
    ue_nas_rx: mpsc::Receiver<UeTaskMessage<NasMessage>>,
    ue_rrc_rx: mpsc::Receiver<UeTaskMessage<nextgsim_ue::RrcMessage>>,
}

async fn start_harness() -> Harness {
    start_harness_with(gnb_config(), UeConfig::default()).await
}

async fn start_harness_with(gnb_config: GnbConfig, ue_config: UeConfig) -> Harness {
    let gnb_addr = free_loopback_addr().await;

    let (gnb_base, _gnb_app_rx, _gnb_ngap_rx, gnb_rrc_rx, _gnb_gtp_rx, gnb_rls_rx, _gnb_sctp_rx) =
        GnbTaskBase::new(gnb_config, 64);
    let gnb_rls_tx = gnb_base.rls_tx.clone();
    let mut gnb_rls = GnbRlsTask::with_bind_address(gnb_base, gnb_addr);
    tokio::spawn(async move { gnb_rls.run(gnb_rls_rx).await });

    let (ue_base, _ue_app_rx, ue_nas_rx, ue_rrc_rx, ue_rls_rx) = UeTaskBase::new(ue_config, 64);
    let ue_rls_tx = ue_base.rls_tx.clone();
    let mut ue_rls = UeRlsTask::new(
        ue_base,
        RlsTaskConfig {
            gnb_search_list: vec![gnb_addr],
            bind_address: Some("127.0.0.1:0".parse().expect("UE bind address")),
            heartbeat_interval: Duration::from_millis(100),
            heartbeat_threshold: Duration::from_millis(2000),
            ..Default::default()
        },
    );
    tokio::spawn(async move { ue_rls.run(ue_rls_rx).await });

    Harness {
        gnb_rls_tx,
        ue_rls_tx,
        gnb_rrc_rx,
        ue_nas_rx,
        ue_rrc_rx,
    }
}

/// Waits until the gNB has discovered the UE and the UE has discovered the cell,
/// then makes that cell the UE's serving cell — the step the UE RRC task
/// normally performs, and the one that lets the UE accept user-plane PDUs.
///
/// Returns the UE id the gNB assigned; it is the cell tracker's own numbering,
/// so the test takes it from the gNB rather than assuming a value.
async fn complete_discovery(h: &mut Harness) -> i32 {
    let gnb_saw_ue = tokio::time::timeout(DISCOVERY_TIMEOUT, async {
        while let Some(msg) = h.gnb_rrc_rx.recv().await {
            if let GnbTaskMessage::Message(GnbRrcMessage::SignalDetected { ue_id }) = msg {
                return ue_id;
            }
        }
        panic!("gNB RRC channel closed before the UE was detected");
    })
    .await
    .expect("the gNB must discover the UE");

    let cell_id = tokio::time::timeout(DISCOVERY_TIMEOUT, async {
        while let Some(msg) = h.ue_rrc_rx.recv().await {
            if let UeTaskMessage::Message(nextgsim_ue::RrcMessage::SignalChanged {
                cell_id, ..
            }) = msg
            {
                return cell_id;
            }
        }
        panic!("UE RRC channel closed before a cell was found");
    })
    .await
    .expect("the UE must discover the cell");

    h.ue_rls_tx
        .send(UeRlsMessage::AssignCurrentCell { cell_id })
        .await
        .expect("UE RLS task alive");

    gnb_saw_ue
}

/// What the gNB's RLS task expects in `DownlinkData.pdu`.
///
/// # Why a test about RLC has to know about SDAP
///
/// `RlsMessage::DownlinkData` is the boundary BELOW the SDAP sublayer: on the live
/// path the gNB's GTP task has already prepended the one-octet header (TS 37.324
/// §6.2.2) by the time it sends one. So with `sdap-dataplane` the field carries an
/// SDAP Data PDU and without it a bare SDU, and a test that injects here is standing
/// in for the GTP task — it owes the same framing.
///
/// Sending a bare SDU feature-on is not "testing the old path", it is sending a
/// malformed PDU: `decode_dl_pdu` reads the payload's first octet as the header, and
/// every octet is a valid downlink header (bit 8 is RDI, TS 37.324 §6.2.2.2, #729),
/// so the UE strips it and delivers each SDU one byte short. That is the UE being
/// right, not wrong (issue #44).
///
/// Built with the SHIPPED encoder, so a change to the octet layout moves this helper
/// rather than leaving it encoding a stale format.
#[cfg(feature = "sdap-dataplane")]
fn framed(qfi: u8, sdu: &[u8]) -> Vec<u8> {
    use nextgsim_pdcp::sdap::{build_dl_pdu, SdapHeader};
    // RQI clear: reflective QoS (TS 23.501 §5.7.5.3) has nothing to do with the
    // per-bearer RLC split this file is about, and setting it would have the UE log a
    // flow property the test never established.
    build_dl_pdu(
        SdapHeader {
            qfi,
            rqi: false,
            rdi: false,
        },
        sdu,
    )
    .expect("a legal QFI")
}

/// Without the feature the field is the bare SDU, exactly as before #44 — so what
/// this test puts on the wire is byte-identical to what it always did.
#[cfg(not(feature = "sdap-dataplane"))]
fn framed(_qfi: u8, sdu: &[u8]) -> Vec<u8> {
    sdu.to_vec()
}

/// Collects `count` downlink SDUs the UE handed up to NAS, as `(psi, bytes)`.
async fn collect_delivered(
    rx: &mut mpsc::Receiver<UeTaskMessage<NasMessage>>,
    count: usize,
) -> Vec<(i32, Vec<u8>)> {
    let mut out = Vec::with_capacity(count);
    tokio::time::timeout(Duration::from_secs(10), async {
        while out.len() < count {
            match rx.recv().await {
                Some(UeTaskMessage::Message(NasMessage::UplinkDataDelivery { psi, data })) => {
                    out.push((psi, data.data().to_vec()));
                }
                Some(_) => continue,
                None => panic!("UE NAS channel closed after {} SDU(s)", out.len()),
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("expected {count} SDU(s), got {}", out.len()));
    out
}

#[tokio::test]
async fn two_pdu_sessions_carry_their_own_traffic_end_to_end() {
    let mut h = start_harness().await;
    let ue_id = complete_discovery(&mut h).await;

    // Payloads chosen so a swap between the two sessions cannot look correct.
    let small_a = vec![0xA1u8; 32];
    let small_b = vec![0xB2u8; 48];
    // Larger than the 1500-byte grant, so this one is segmented across PDUs and
    // has to be reassembled by the receiving bearer's own entity.
    let large_a: Vec<u8> = (0..3000u32).map(|i| (i % 251) as u8).collect();

    for (psi, payload) in [
        (PSI_A, small_a.clone()),
        (PSI_B, small_b.clone()),
        (PSI_A, large_a.clone()),
    ] {
        h.gnb_rls_tx
            .send(GnbRlsMessage::DownlinkData {
                ue_id,
                psi,
                // The session's default DRB, whose identity is the PSI
                // (`nextgsim_gtp::qfi_drb::allocate_drbs`) — so this test describes the
                // same two bearers with `sdap-dataplane` on or off (issue #44). It is
                // also why no `InstallSdapMapping` is needed: the UE's `psi_for_drb`
                // falls back to the DRB identity, which IS the PSI for a default DRB,
                // so both sessions' SDUs already reach NAS under the right PSI.
                drb_id: psi,
                pdu: OctetString::from_slice(&framed(QFI_NON_GBR, &payload)),
            })
            .await
            .expect("gNB RLS task alive");
    }

    let delivered = collect_delivered(&mut h.ue_nas_rx, 3).await;

    let on_a: Vec<&Vec<u8>> = delivered
        .iter()
        .filter(|(psi, _)| *psi == PSI_A)
        .map(|(_, data)| data)
        .collect();
    let on_b: Vec<&Vec<u8>> = delivered
        .iter()
        .filter(|(psi, _)| *psi == PSI_B)
        .map(|(_, data)| data)
        .collect();

    assert_eq!(
        on_a,
        vec![&small_a, &large_a],
        "PSI 1 must receive exactly its own two SDUs, the segmented one intact"
    );
    assert_eq!(
        on_b,
        vec![&small_b],
        "PSI 5 must receive exactly its own SDU and nothing from PSI 1"
    );
}

/// #681: the gNB is configured for RLC AM on a session that the UE's own
/// configuration does not list, so on its own the UE would run UM. The UE is
/// given the `rlc-Config` the gNB's DRB setup states for the bearer, as its RRC
/// task passes it on from the RRCReconfiguration, and builds its entity from
/// that: both ends run AM, and a segmented SDU arrives whole. Before, the UE ran
/// UM from its own `rlc_am_psis` and read the gNB's AMD PDUs with the UM header.
#[tokio::test]
async fn a_one_sided_rlc_am_setting_still_yields_matching_entities_681() {
    use nextgsim_rrc::procedures::{drb_rlc_config, received_rlc_config, DrbRlcMode};

    let gnb_config = GnbConfig {
        rlc_am_psis: vec![PSI_A as u8],
        ..gnb_config()
    };
    let ue_config = UeConfig::default();
    assert!(
        ue_config.rlc_am_psis.is_empty(),
        "the UE lists no session for AM"
    );
    let mut h = start_harness_with(gnb_config, ue_config).await;

    // Before any traffic, as the DRB setup precedes the bearer's first PDU.
    let rlc = received_rlc_config(&drb_rlc_config(DrbRlcMode::Acknowledged).expect("stated"))
        .expect("received");
    h.ue_rls_tx
        .send(UeRlsMessage::ConfigureDrbL2 {
            drb_id: PSI_A,
            pdcp: None,
            rlc: Some(rlc),
            logical_channel: None,
        })
        .await
        .expect("UE RLS task alive");
    let ue_id = complete_discovery(&mut h).await;

    let small: Vec<u8> = vec![0xA1u8; 32];
    // Larger than the 1500-byte grant, so the AMD PDUs carry SI and SO.
    let large: Vec<u8> = (0..3000u32).map(|i| (i % 251) as u8).collect();
    for payload in [&small, &large] {
        h.gnb_rls_tx
            .send(GnbRlsMessage::DownlinkData {
                ue_id,
                psi: PSI_A,
                drb_id: PSI_A,
                pdu: OctetString::from_slice(&framed(QFI_NON_GBR, payload)),
            })
            .await
            .expect("gNB RLS task alive");
    }

    let delivered = collect_delivered(&mut h.ue_nas_rx, 2).await;
    assert_eq!(delivered, vec![(PSI_A, small), (PSI_A, large)]);
}
