//! AS security with the shipped configuration files (#923).
//!
//! `config/gnb.yaml` and `config/ue.yaml` have `as_security_enabled: true`. These
//! tests load both files and take a UE through registration, a PDU session, a
//! Service Request from idle, a suspend and resume, and a re-establishment. The
//! gNB's NGAP and RRC tasks run their own loops and the UE's RRC task is driven
//! through its message handlers; the test carries the RRC PDUs between them
//! without reading them, and plays the AMF. The N2 handover under AS security is
//! `an_n2_handover_under_as_security_agrees_end_to_end` in `rrc_handshake.rs`.

use std::path::Path;
use std::time::Duration;

use nextgsim_common::config::{GnbConfig, UeConfig};
use nextgsim_common::OctetString;
use nextgsim_crypto::kdf::{derive_kgnb, derive_kgnb_star};
use nextgsim_gnb::app::load_and_validate_gnb_config;
use nextgsim_gnb::tasks::{
    GnbTaskBase, NgapMessage, RlsMessage as GnbRlsMessage, RrcMessage as GnbRrcMessage,
    SctpMessage, Task, TaskMessage, DEFAULT_CHANNEL_CAPACITY,
};
use nextgsim_gnb::{NgapTask, RrcTask as GnbRrcTask, TaskHandle};
use nextgsim_ngap::procedures::initial_context_setup::decode_initial_context_setup_failure;
use nextgsim_ngap::procedures::initial_ue_message::decode_initial_ue_message;
use nextgsim_ngap::procedures::nas_transport::decode_uplink_nas_transport;
use nextgsim_ngap::procedures::ue_context_release::{
    decode_ue_context_release_request, encode_ue_context_release_command, UeContextReleaseCause,
    UeContextReleaseCommandParams, UeNgapIds,
};
use nextgsim_rls::RrcChannel;
use nextgsim_rrc::procedures::rrc_reestablishment::phys_cell_id_from_nci;
use nextgsim_rrc::procedures::system_information::decode_sib1;
use nextgsim_ue::app::load_and_validate_ue_config;
use nextgsim_ue::tasks::{NasMessage, RlfCause, RlsMessage as UeRlsMessage};
use nextgsim_ue::{RrcTask as UeRrcTask, TaskMessage as UeTaskMessage, UeTaskBase};
use tokio::sync::mpsc::Receiver;

const UE_ID: i32 = 3;
const AMF: i32 = 1;
const CELL: i32 = 1;
const KAMF: [u8; 32] = [0x5A; 32];

/// NG SETUP RESPONSE of the core's codec (see `rrc_inactive_resume.rs`), for the
/// shipped PLMN 999-70, S-NSSAI SST 1.
const NG_SETUP_RESPONSE: [u8; 55] = [
    0x20, 0x15, 0x00, 0x33, 0x00, 0x00, 0x04, 0x00, 0x01, 0x00, 0x0f, 0x06, 0x00, 0x6e, 0x65, 0x78,
    0x74, 0x67, 0x63, 0x6f, 0x72, 0x65, 0x2d, 0x61, 0x6d, 0x66, 0x00, 0x60, 0x00, 0x08, 0x00, 0x00,
    0x99, 0xf9, 0x07, 0x02, 0x00, 0x41, 0x00, 0x56, 0x40, 0x01, 0xff, 0x00, 0x50, 0x00, 0x08, 0x00,
    0x99, 0xf9, 0x07, 0x00, 0x00, 0x00, 0x08,
];

/// `PDUSessionResourceSetupRequestTransfer` of the core's SMF (QFI 1, 5QI 9).
const SETUP_REQUEST_TRANSFER: [u8; 33] = [
    0x00, 0x00, 0x03, 0x00, 0x8b, 0x00, 0x0a, 0x01, 0xf0, 0x0a, 0x2d, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x86, 0x00, 0x01, 0x00, 0x00, 0x88, 0x00, 0x07, 0x00, 0x01, 0x00, 0x00, 0x09, 0x1c,
    0x00,
];

/// One NGAP initiating message whose first two IEs are the UE NGAP IDs, both
/// `id`; `ies` are the others as (id, criticality octet, value).
fn ngap_request(procedure: u8, id: u8, ies: &[(u8, u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = vec![0, 0, 2 + ies.len() as u8];
    body.extend([0, 0x0a, 0, 2, 0, id, 0, 0x55, 0, 2, 0, id]);
    for (ie, criticality, value) in ies {
        body.extend([0, *ie, *criticality, value.len() as u8]);
        body.extend(value);
    }
    let mut pdu = vec![0, procedure, 0, body.len() as u8];
    pdu.extend(body);
    pdu
}

/// INITIAL CONTEXT SETUP REQUEST with `kgnb` as Security Key. The UE Security
/// Capabilities have NEA1, NEA2, NIA1 and NIA2.
fn initial_context_setup(id: u8, kgnb: &[u8; 32]) -> Vec<u8> {
    context_setup_with(id, kgnb, [0x18, 0, 0x0c, 0, 0, 0, 0, 0, 0])
}

/// The UE Security Capabilities of a UE without authentication: the null algorithms only
/// (TS 33.501 §6.7.3.6).
const NULL_ONLY: [u8; 9] = [0; 9];

fn context_setup_with(id: u8, kgnb: &[u8; 32], capabilities: [u8; 9]) -> Vec<u8> {
    ngap_request(
        14,
        id,
        &[
            (0x1c, 0, vec![0, 0x99, 0xf9, 0x07, 0x02, 0x00, 0x41]),
            (0x00, 0, vec![0, 1]),
            (0x77, 0, capabilities.to_vec()),
            (0x5e, 0, kgnb.to_vec()),
        ],
    )
}

/// UE CONTEXT MODIFICATION REQUEST with `kgnb` as Security Key.
fn ue_context_modification(id: u8, kgnb: &[u8; 32]) -> Vec<u8> {
    let caps = vec![0x18, 0, 0x0c, 0, 0, 0, 0, 0, 0];
    ngap_request(40, id, &[(0x5e, 0, kgnb.to_vec()), (0x77, 0, caps)])
}

fn downlink_nas_transport(id: u8, nas: &[u8]) -> Vec<u8> {
    let mut value = vec![nas.len() as u8];
    value.extend(nas);
    ngap_request(4, id, &[(0x26, 0, value)])
}

fn pdu_session_setup(id: u8, psi: u8) -> Vec<u8> {
    let mut value = vec![0, 0, psi, 0, 0x20, SETUP_REQUEST_TRANSFER.len() as u8];
    value.extend(SETUP_REQUEST_TRANSFER);
    ngap_request(29, id, &[(0x4a, 0, value)])
}

fn release_command(id: u8) -> Vec<u8> {
    encode_ue_context_release_command(&UeContextReleaseCommandParams {
        ue_ngap_ids: UeNgapIds::Pair {
            amf_ue_ngap_id: id.into(),
            ran_ue_ngap_id: id.into(),
        },
        cause: UeContextReleaseCause::Nas(
            nextgsim_ngap::procedures::ng_setup::NasCause::NormalRelease,
        ),
    })
    .expect("encode")
}

/// The two shipped configurations, as the programs load them.
fn shipped() -> (GnbConfig, UeConfig) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let gnb = load_and_validate_gnb_config(root.join("config/gnb.yaml")).expect("gnb.yaml");
    let ue = load_and_validate_ue_config(root.join("config/ue.yaml")).expect("ue.yaml");
    (gnb, ue)
}

struct Stack {
    nci: u64,
    dl_arfcn: u32,
    ue: UeRrcTask,
    ue_rls_rx: Receiver<UeTaskMessage<UeRlsMessage>>,
    ue_nas_rx: Receiver<UeTaskMessage<NasMessage>>,
    ngap_tx: TaskHandle<NgapMessage>,
    gnb_rrc_tx: TaskHandle<GnbRrcMessage>,
    gnb_rls_rx: Receiver<TaskMessage<GnbRlsMessage>>,
    sctp_rx: Receiver<TaskMessage<SctpMessage>>,
    /// What the gNB sent the AMF, not taken yet.
    to_amf: Vec<Vec<u8>>,
    /// The DL-DCCH and UL-DCCH PDUs that went over the air.
    on_air: Vec<(RrcChannel, Vec<u8>)>,
    /// NAS PDUs and user plane indications the UE's RRC gave its NAS.
    to_ue_nas: Vec<NasMessage>,
    /// Keeps the other receivers open.
    _open: Vec<Box<dyn std::any::Any + Send>>,
}

impl Stack {
    async fn start(gnb: GnbConfig, ue: UeConfig) -> Self {
        let (nci, dl_arfcn) = (gnb.nci, gnb.dl_arfcn);
        let (base, app_rx, ngap_rx, rrc_rx, gtp_rx, gnb_rls_rx, sctp_rx) =
            GnbTaskBase::new(gnb, DEFAULT_CHANNEL_CAPACITY);
        let ngap_tx = base.ngap_tx.clone();
        let gnb_rrc_tx = base.rrc_tx.clone();
        let mut ngap = NgapTask::new(base.clone());
        tokio::spawn(async move { ngap.run(ngap_rx).await });
        let mut rrc = GnbRrcTask::new(base);
        tokio::spawn(async move { rrc.run(rrc_rx).await });
        let (ue_base, ue_app_rx, ue_nas_rx, ue_rrc_rx, ue_rls_rx) =
            UeTaskBase::new(ue, DEFAULT_CHANNEL_CAPACITY);
        let mut stack = Self {
            nci,
            dl_arfcn,
            ue: UeRrcTask::new(ue_base),
            ue_rls_rx,
            ue_nas_rx,
            ngap_tx,
            gnb_rrc_tx,
            gnb_rls_rx,
            sctp_rx,
            to_amf: Vec::new(),
            on_air: Vec::new(),
            to_ue_nas: Vec::new(),
            _open: vec![
                Box::new(app_rx),
                Box::new(gtp_rx),
                Box::new(ue_app_rx),
                Box::new(ue_rrc_rx),
            ],
        };
        stack
            .ngap_tx
            .send(NgapMessage::SctpAssociationUp {
                client_id: AMF,
                association_id: 1,
                in_streams: 4,
                out_streams: 4,
            })
            .await
            .expect("sent");
        stack.settle().await;
        stack.amf_sends(NG_SETUP_RESPONSE.to_vec()).await;
        stack
            .gnb_rrc_tx
            .send(GnbRrcMessage::RadioPowerOn)
            .await
            .expect("sent");
        stack.ue.handle_signal_changed(CELL, -60).await;
        // SIB1, so that both ends use this cell's identity in the key derivations.
        // `settle` drops broadcasts, so the first one here can be another SIB.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let msg = tokio::time::timeout_at(deadline, stack.gnb_rls_rx.recv())
                .await
                .expect("the gNB broadcasts SIB1");
            if let Some(TaskMessage::Message(GnbRlsMessage::BroadcastRrc {
                rrc_channel,
                data,
                ..
            })) = msg
            {
                let sib1 = rrc_channel == RrcChannel::BcchDlSch && decode_sib1(data.data()).is_ok();
                stack.ue.handle_downlink_rrc(CELL, rrc_channel, data).await;
                if sib1 {
                    break;
                }
            }
        }
        stack.ue.perform_cycle().await;
        stack.settle().await;
        stack.to_amf.clear();
        stack
    }

    /// Carries PDUs between the two ends until nothing moves for a while.
    async fn settle(&mut self) {
        let mut quiet = tokio::time::Instant::now() + Duration::from_millis(200);
        loop {
            while let Ok(msg) = self.ue_rls_rx.try_recv() {
                if let UeTaskMessage::Message(UeRlsMessage::RrcPduDelivery {
                    channel, pdu, ..
                }) = msg
                {
                    if channel.is_ul_dcch() {
                        self.on_air.push((channel, pdu.data().to_vec()));
                    }
                    self.gnb_rrc_tx
                        .send(GnbRrcMessage::UplinkRrc {
                            ue_id: UE_ID,
                            rrc_channel: channel,
                            data: pdu,
                            c_rnti: None,
                        })
                        .await
                        .expect("sent");
                }
            }
            while let Ok(msg) = self.ue_nas_rx.try_recv() {
                if let UeTaskMessage::Message(msg) = msg {
                    self.to_ue_nas.push(msg);
                }
            }
            tokio::select! {
                biased;
                msg = self.gnb_rls_rx.recv() => {
                    let Some(TaskMessage::Message(GnbRlsMessage::DownlinkRrc {
                        rrc_channel, data, ..
                    })) = msg else { continue };
                    if rrc_channel.is_dl_dcch() {
                        self.on_air.push((rrc_channel, data.data().to_vec()));
                    }
                    Box::pin(self.ue.handle_downlink_rrc(CELL, rrc_channel, data)).await;
                }
                msg = self.sctp_rx.recv() => {
                    if let Some(TaskMessage::Message(SctpMessage::SendMessage { buffer, .. })) = msg {
                        self.to_amf.push(buffer.data().to_vec());
                    }
                }
                () = tokio::time::sleep_until(quiet) => return,
            }
            quiet = tokio::time::Instant::now() + Duration::from_millis(200);
        }
    }

    async fn amf_sends(&mut self, pdu: Vec<u8>) {
        self.ngap_tx
            .send(NgapMessage::ReceiveNgapPdu {
                client_id: AMF,
                stream: 1,
                pdu: OctetString::from_slice(&pdu),
            })
            .await
            .expect("sent");
        self.settle().await;
    }

    async fn uplink_nas(&mut self, nas: &[u8]) {
        self.ue
            .handle_uplink_nas_delivery(1, OctetString::from_slice(nas))
            .await;
        self.settle().await;
    }

    /// The UE connects with `nas` and the AMF sets up its context with the KgNB
    /// of `count`, which both ends derive from KAMF. The AMF UE NGAP ID and the
    /// RAN UE NGAP ID are both `id`.
    async fn connect(&mut self, id: u8, nas: &[u8], count: u32) {
        self.uplink_nas(nas).await;
        let initial: Vec<_> = self
            .to_amf
            .drain(..)
            .filter_map(|pdu| decode_initial_ue_message(&pdu).ok())
            .collect();
        assert_eq!(initial.len(), 1, "one INITIAL UE MESSAGE");
        assert_eq!(initial[0].ran_ue_ngap_id, u32::from(id));
        assert_eq!(initial[0].nas_pdu, nas);
        let kgnb = derive_kgnb(&KAMF, count, 1);
        self.ue.set_pending_kgnb(kgnb);
        self.ue.set_kamf(KAMF);
        self.on_air.clear();
        self.amf_sends(initial_context_setup(id, &kgnb)).await;
        assert!(self.ue.as_security().is_some(), "AS security is active");
    }

    /// The channels of the PDUs that went over the air.
    fn channels(&self) -> Vec<RrcChannel> {
        self.on_air.iter().map(|(channel, _)| *channel).collect()
    }

    /// A NAS message each way reaches the other end, and neither is readable on
    /// the air. Each end discards a PDU that fails integrity, so arrival shows
    /// that both have the same keys and COUNTs.
    async fn both_ways_protected(&mut self, id: u8, mark: u8) {
        let nas = [0x7e, 0x02, mark, 0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6];
        self.on_air.clear();
        self.to_ue_nas.clear();
        self.to_amf.clear();
        self.amf_sends(downlink_nas_transport(id, &nas)).await;
        assert!(
            self.to_ue_nas
                .iter()
                .any(|m| matches!(m, NasMessage::NasDelivery { pdu } if pdu.data() == nas)),
            "downlink {mark:#x}: {:?}",
            self.to_ue_nas
        );
        self.uplink_nas(&nas).await;
        let up: Vec<_> = self
            .to_amf
            .iter()
            .filter_map(|pdu| decode_uplink_nas_transport(pdu).ok())
            .collect();
        assert_eq!(up.len(), 1, "uplink {mark:#x}");
        assert_eq!(up[0].nas_pdu, nas);
        assert_eq!(up[0].ran_ue_ngap_id, u32::from(id));
        assert!(self.on_air.len() >= 2);
        // The NAS message is not octet aligned in UPER, so look at every shift.
        for (_, pdu) in &self.on_air {
            assert!(!holds(pdu, &nas), "readable on the air: {pdu:02x?}");
        }
    }
}

/// What a NAS message each way was on (#937).
const ON_SRB1: [RrcChannel; 2] = [RrcChannel::DlDcch, RrcChannel::UlDcch];
const ON_SRB2: [RrcChannel; 2] = [RrcChannel::DlDcchSrb2, RrcChannel::UlDcchSrb2];

/// Whether the bits of `needle` are in `hay` at any bit position.
fn holds(hay: &[u8], needle: &[u8]) -> bool {
    (0..8).any(|shift| {
        let shifted: Vec<u8> = hay
            .windows(2)
            .map(|w| ((u16::from_be_bytes([w[0], w[1]]) << shift) >> 8) as u8)
            .collect();
        shifted.windows(needle.len()).any(|w| w == needle)
    })
}

const REGISTRATION: [u8; 6] = [0x7e, 0x00, 0x41, 0x79, 0x00, 0x0d];
const SERVICE_REQUEST: [u8; 6] = [0x7e, 0x00, 0x4c, 0x11, 0x22, 0x33];

#[tokio::test]
async fn a_registration_a_session_and_a_service_request_run_protected() {
    let (gnb, ue) = shipped();
    let mut s = Stack::start(gnb, ue).await;
    s.connect(1, &REGISTRATION, 0).await;
    s.both_ways_protected(1, 0x10).await;
    assert_eq!(s.channels(), ON_SRB1, "no SRB2 before the first DRB (#937)");

    s.to_ue_nas.clear();
    s.amf_sends(pdu_session_setup(1, 5)).await;
    assert!(
        s.to_ue_nas.iter().any(|m| matches!(
            m,
            NasMessage::UserPlaneIndication {
                psi: 5,
                established: true
            }
        )),
        "the UE has the session's DRB: {:?}",
        s.to_ue_nas
    );
    s.both_ways_protected(1, 0x11).await;
    assert_eq!(s.channels(), ON_SRB2);

    // To idle and back with a Service Request: a new KgNB, from COUNT 7
    s.amf_sends(release_command(1)).await;
    assert!(s.ue.as_security().is_none(), "RRC_IDLE keeps no AS keys");
    s.to_amf.clear();
    s.connect(2, &SERVICE_REQUEST, 7).await;
    s.both_ways_protected(2, 0x12).await;
    assert_eq!(s.channels(), ON_SRB1, "a new connection has no SRB2");
}

#[tokio::test]
async fn a_suspend_a_resume_and_a_re_establishment_run_protected() {
    let (gnb, ue) = shipped();
    let mut s = Stack::start(gnb, ue).await;
    s.connect(1, &REGISTRATION, 0).await;
    // SRB2 and a DRB, without which a UE does not re-establish (#937)
    s.amf_sends(pdu_session_setup(1, 5)).await;

    s.to_ue_nas.clear();
    s.gnb_rrc_tx
        .send(GnbRrcMessage::SuspendUe {
            ue_id: UE_ID,
            t380_minutes: Some(20),
        })
        .await
        .expect("sent");
    s.settle().await;
    assert!(
        s.to_ue_nas
            .iter()
            .any(|m| matches!(m, NasMessage::RrcConnectionSuspended)),
        "{:?}",
        s.to_ue_nas
    );
    s.to_amf.clear();
    s.uplink_nas(&SERVICE_REQUEST).await;
    let up: Vec<_> = s
        .to_amf
        .iter()
        .filter_map(|pdu| decode_uplink_nas_transport(pdu).ok())
        .collect();
    assert_eq!(
        up.len(),
        1,
        "the resume brings the NAS on the old connection"
    );
    assert_eq!(up[0].nas_pdu, SERVICE_REQUEST);
    assert_eq!(up[0].ran_ue_ngap_id, 1);
    s.both_ways_protected(1, 0x20).await;
    assert_eq!(s.channels(), ON_SRB2);

    let before = s.ue.as_security().expect("active").k_rrc_int;
    s.ue.handle_radio_link_failure(RlfCause::MaxRetransmissions)
        .await;
    // T311: cell selection finds the same cell
    s.ue.perform_cycle().await;
    s.settle().await;
    let after = s.ue.as_security().expect("still active").k_rrc_int;
    assert_ne!(before, after, "the re-establishment took new keys");
    s.both_ways_protected(1, 0x21).await;
    assert_eq!(s.channels(), ON_SRB2);
}

/// #994: after a new authentication the AMF gives the gNB a K_gNB of the new K_AMF.
/// The gNB changes the key with the UE in an intra-cell handover (TS 33.501
/// §6.9.4.4), and the connection goes on: signalling both ways, no re-establishment,
/// and the PDU session keeps its DRB. A handover after it is from the new key.
#[tokio::test]
async fn a_new_kgnb_of_the_amf_is_taken_into_use_by_both_ends_994() {
    let (gnb, ue) = shipped();
    let mut s = Box::pin(Stack::start(gnb, ue)).await;
    s.connect(1, &REGISTRATION, 0).await;
    s.amf_sends(pdu_session_setup(1, 5)).await;
    s.both_ways_protected(1, 0x30).await;

    for (mark, kamf) in [(0x31, [0x6B; 32]), (0x32, [0x7C; 32])] {
        // NAS security mode procedure with the new K_AMF, at uplink COUNT 0
        let kgnb = derive_kgnb(&kamf, 0, 1);
        s.ue.set_pending_kgnb(kgnb);
        s.ue.set_kamf(kamf);
        s.ue.set_security_mode_kgnb(Some(kgnb));
        s.to_ue_nas.clear();
        s.to_amf.clear();
        // The AMF sends the REGISTRATION ACCEPT right behind it
        let accept = [0x7e, 0x02, mark, 0x42, 0x01];
        for pdu in [
            ue_context_modification(1, &kgnb),
            downlink_nas_transport(1, &accept),
        ] {
            let msg = NgapMessage::ReceiveNgapPdu {
                client_id: AMF,
                stream: 1,
                pdu: OctetString::from_slice(&pdu),
            };
            s.ngap_tx.send(msg).await.expect("sent");
        }
        s.settle().await;
        assert!(
            s.to_ue_nas
                .iter()
                .any(|m| matches!(m, NasMessage::NasDelivery { pdu } if pdu.data() == accept)),
            "{:?}",
            s.to_ue_nas
        );

        let response = s.to_amf.iter().any(|pdu| pdu[..2] == [0x20, 40]);
        assert!(response, "UE CONTEXT MODIFICATION RESPONSE");
        let star = derive_kgnb_star(&kgnb, phys_cell_id_from_nci(s.nci), s.dl_arfcn);
        assert_eq!(s.ue.as_security().expect("active").kgnb, star);
        assert!(
            !s.to_ue_nas.iter().any(|m| matches!(
                m,
                NasMessage::UserPlaneIndication {
                    established: false,
                    ..
                }
            )),
            "the session keeps its DRB: {:?}",
            s.to_ue_nas
        );
        s.both_ways_protected(1, mark).await;
        assert_eq!(s.channels(), ON_SRB2);
    }

    // The NCC and the K_gNB that both ends keep are of the new key
    s.ue.handle_radio_link_failure(RlfCause::MaxRetransmissions)
        .await;
    s.ue.perform_cycle().await;
    s.settle().await;
    s.both_ways_protected(1, 0x33).await;
    assert_eq!(s.channels(), ON_SRB2);
}

/// #994: a UE that cannot take the new key, here because it has none of a NAS security
/// mode procedure, re-establishes on the key of before, which the gNB has kept. The AMF
/// gets a FAILURE, and the connection goes on.
#[tokio::test]
async fn a_new_kgnb_that_the_ue_does_not_take_is_refused_to_the_amf_994() {
    let (gnb, ue) = shipped();
    let mut s = Box::pin(Stack::start(gnb, ue)).await;
    s.connect(1, &REGISTRATION, 0).await;
    s.amf_sends(pdu_session_setup(1, 5)).await;
    s.ue.set_security_mode_kgnb(None);
    s.to_amf.clear();
    s.amf_sends(ue_context_modification(1, &[0x6B; 32])).await;
    let answers = |s: &Stack, kind| {
        let is = |pdu: &&Vec<u8>| pdu[..2] == [kind, 40];
        s.to_amf.iter().filter(is).count()
    };
    assert_eq!((answers(&s, 0x20), answers(&s, 0x40)), (0, 0));
    // T311: cell selection finds the same cell
    s.ue.perform_cycle().await;
    s.settle().await;
    assert_eq!((answers(&s, 0x20), answers(&s, 0x40)), (0, 1));
    s.both_ways_protected(1, 0x51).await;
}

/// #994: a UE in RRC_INACTIVE is paged for the new key, and gets it when it is back.
/// The AMF has no answer until then. Of two keys that waited the UE ends on the second,
/// and each request has its answer.
#[tokio::test]
async fn a_new_kgnb_waits_for_a_suspended_ue_994() {
    let (gnb, ue) = shipped();
    let mut s = Box::pin(Stack::start(gnb, ue)).await;
    s.connect(1, &REGISTRATION, 0).await;
    s.amf_sends(pdu_session_setup(1, 5)).await;
    let suspend = GnbRrcMessage::SuspendUe {
        ue_id: UE_ID,
        t380_minutes: Some(20),
    };
    s.gnb_rrc_tx.send(suspend).await.expect("sent");
    s.settle().await;

    let kamf = [0x6B; 32];
    let kgnb = derive_kgnb(&kamf, 0, 1);
    s.ue.set_kamf(kamf);
    s.ue.set_security_mode_kgnb(Some(kgnb));
    s.on_air.clear();
    s.to_amf.clear();
    for key in [[0x5A; 32], kgnb] {
        s.amf_sends(ue_context_modification(1, &key)).await;
    }
    assert!(s.on_air.is_empty(), "nothing on SRB1 of a suspended UE");
    let answers = |s: &Stack| -> Vec<u8> {
        let answers = s.to_amf.iter().filter(|pdu| pdu[1] == 40);
        answers.map(|pdu| pdu[0]).collect()
    };
    assert!(answers(&s).is_empty(), "no answer while the keys wait");

    s.uplink_nas(&SERVICE_REQUEST).await;
    // The sweep of the gNB's RRC task
    let mut key = None;
    for _ in 0..20 {
        s.settle().await;
        key = s.ue.as_security().map(|keys| keys.kgnb);
        let star = derive_kgnb_star(&kgnb, phys_cell_id_from_nci(s.nci), s.dl_arfcn);
        if key == Some(star) {
            assert_eq!(answers(&s), [0x40, 0x20], "FAILURE, RESPONSE");
            s.both_ways_protected(1, 0x41).await;
            return;
        }
    }
    panic!("the UE has not got the new key: {}", key.is_some());
}

/// With only one end on, the activation fails. A gNB that has it on asks the AMF
/// to release the UE; a gNB that has it off goes on without protection.
#[tokio::test]
async fn with_one_end_off_the_activation_fails() {
    for gnb_on in [true, false] {
        let (mut gnb, mut ue) = shipped();
        gnb.as_security_enabled = gnb_on;
        ue.as_security_enabled = !gnb_on;
        let mut s = Stack::start(gnb, ue).await;
        s.uplink_nas(&REGISTRATION).await;
        let kgnb = derive_kgnb(&KAMF, 0, 1);
        s.ue.set_pending_kgnb(kgnb);
        s.amf_sends(initial_context_setup(1, &kgnb)).await;
        assert!(s.ue.as_security().is_none());
        let mut release = false;
        // An unanswered command fails after the gNB's guard time.
        for _ in 0..40 {
            release |= s
                .to_amf
                .iter()
                .any(|pdu| decode_ue_context_release_request(pdu).is_ok());
            if release || !gnb_on {
                break;
            }
            s.settle().await;
        }
        assert_eq!(release, gnb_on, "gNB on: {gnb_on}");
    }
}

/// The AMF admits a UE for emergency services without authentication: it sends the null
/// algorithms only. `nas_has_nia0` is what the UE's NAS says of its own SECURITY MODE COMMAND.
async fn admitted_without_authentication(
    gnb: GnbConfig,
    ue: UeConfig,
    nas_has_nia0: bool,
) -> Stack {
    let mut s = Stack::start(gnb, ue).await;
    s.uplink_nas(&REGISTRATION).await;
    s.to_amf.clear();
    let kgnb = derive_kgnb(&KAMF, 0, 1);
    s.ue.set_pending_kgnb(kgnb);
    s.ue.set_nia0_allowed(nas_has_nia0);
    s.amf_sends(context_setup_with(1, &kgnb, NULL_ONLY)).await;
    s
}

/// #1080, TS 33.501 §6.7.3.6: with AS security on, both ends take NIA0 and NEA0, the UE stays
/// connected, and NAS messages get through each way. Before, the gNB took NIA2.
#[tokio::test]
async fn an_emergency_registration_without_authentication_runs_with_null_algorithms_1080() {
    let (gnb, ue) = shipped();
    let mut s = admitted_without_authentication(gnb, ue, true).await;
    let keys = s.ue.as_security().expect("AS security is active");
    let algorithms = (keys.ciphering_algorithm.id(), keys.integrity_algorithm.id());
    assert_eq!(algorithms, (0, 0));
    let asked_for_release = |s: &Stack| {
        let mut sent = s.to_amf.iter();
        sent.any(|pdu| decode_ue_context_release_request(pdu).is_ok())
    };
    assert!(!asked_for_release(&s));

    let nas = [0x7e, 0x02, 0, 0, 0, 0, 0x01, 0x7e, 0x00, 0x42];
    s.to_ue_nas.clear();
    s.amf_sends(downlink_nas_transport(1, &nas)).await;
    let mut to_ue = s.to_ue_nas.iter();
    assert!(to_ue.any(|m| matches!(m, NasMessage::NasDelivery { pdu } if pdu.data() == nas)));
    s.to_amf.clear();
    s.uplink_nas(&nas).await;
    let mut to_amf = s
        .to_amf
        .iter()
        .filter_map(|p| decode_uplink_nas_transport(p).ok());
    assert_eq!(to_amf.next().expect("UPLINK NAS TRANSPORT").nas_pdu, nas);
    assert!(!asked_for_release(&s));
}

/// #1080: "The UE shall under no other circumstances accept selection of null integrity
/// algorithm as the AS integrity protection algorithm" (TS 33.501 §6.7.3.6).
#[tokio::test]
async fn a_ue_whose_nas_is_protected_refuses_nia0_of_the_gnb_1080() {
    let (gnb, ue) = shipped();
    let mut s = admitted_without_authentication(gnb, ue, false).await;
    assert!(s.ue.as_security().is_none());
    let mut sent = s.to_amf.drain(..);
    assert!(sent.any(|pdu| decode_ue_context_release_request(&pdu).is_ok()));
}

/// #1080, TS 33.501 §6.7.3.6: with NIA0 disabled "the gNB shall reject the session".
#[tokio::test]
async fn a_gnb_without_nia0_refuses_the_context_of_such_a_ue_1080() {
    let (mut gnb, ue) = shipped();
    gnb.nia0_enabled = false;
    let s = admitted_without_authentication(gnb, ue, true).await;
    assert!(s.ue.as_security().is_none());
    assert!(!s.channels().contains(&RrcChannel::DlDcch), "no command");
    let mut failures = s.to_amf.iter();
    let failure = failures.find_map(|pdu| decode_initial_context_setup_failure(pdu).ok());
    let cause = format!(
        "{:?}",
        failure.expect("INITIAL CONTEXT SETUP FAILURE").cause
    );
    // encryption-and-or-integrity-protection-algorithms-not-supported (TS 38.413 §9.4.5), value 30
    assert_eq!(cause, "RadioNetwork(Other(30))");
}
