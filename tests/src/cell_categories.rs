//! The cells a UE takes, and the registration it starts in them (#1079, #1081).
//!
//! The gNB side is the MIB and the SIB1 that the gNB broadcasts with its configuration
//! file; the UE's RRC task runs its own loop, and reports the cell it camps on to the
//! NAS, which the test plays with the UE's own orchestrator.

use std::path::Path;
use std::time::Duration;

use nextgsim_common::config::{GnbConfig, UeConfig};
use nextgsim_common::OctetString;
use nextgsim_gnb::app::load_and_validate_gnb_config;
use nextgsim_gnb::rrc::system_info::{encode_cell_mib, encode_cell_sib1};
use nextgsim_nas::ies::RegistrationType;
use nextgsim_nas::messages::mm::{Ie5gMmCause, MmCause, RegistrationReject};
use nextgsim_rls::RrcChannel;
use nextgsim_ue::app::load_and_validate_ue_config;
use nextgsim_ue::nas::mm::{
    registration_type_for_cell_category, MmOrchestrator, MmOutput, MmUeIdentity,
};
use nextgsim_ue::rrc::cell_selection::{plmn_from_bcd, CellCategory, Tai};
use nextgsim_ue::tasks::{NasMessage, RlsMessage, RrcMessage, Task};
use nextgsim_ue::{RrcTask, TaskHandle, TaskMessage, UeTaskBase};
use tokio::sync::mpsc::Receiver;

const OWN: i32 = 1;
const OTHER: i32 = 2;

fn gnb(file: &str) -> GnbConfig {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../config");
    load_and_validate_gnb_config(config.join(file)).expect(file)
}

fn ue(file: &str) -> UeConfig {
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../config");
    let config = load_and_validate_ue_config(config.join(file)).expect(file);
    assert!(config.as_security_enabled, "{file}: waits for the SIB1");
    config
}

struct Ue {
    rrc_tx: TaskHandle<RrcMessage>,
    nas_rx: Receiver<TaskMessage<NasMessage>>,
    _rls_rx: Receiver<TaskMessage<RlsMessage>>,
}

impl Ue {
    fn start(config: UeConfig) -> Self {
        let (base, _, nas_rx, rrc_rx, rls_rx) = UeTaskBase::new(config, 64);
        let rrc_tx = base.rrc_tx.clone();
        let mut task = RrcTask::new(base);
        tokio::spawn(async move { task.run(rrc_rx).await });
        Self {
            rrc_tx,
            nas_rx,
            _rls_rx: rls_rx,
        }
    }

    async fn rrc(&self, message: RrcMessage) {
        self.rrc_tx.send(message).await.expect("the RRC task runs");
    }

    /// The UE hears `cell_id`, the cell of `gnb`, with `dbm`.
    async fn hears(&self, cell_id: i32, gnb: &GnbConfig, dbm: i32) {
        self.rrc(RrcMessage::SignalChanged { cell_id, dbm }).await;
        for (channel, pdu) in [
            (RrcChannel::BcchBch, encode_cell_mib()),
            (RrcChannel::BcchDlSch, encode_cell_sib1(gnb)),
        ] {
            let pdu = OctetString::from_slice(&pdu.expect("encodes"));
            self.rrc(RrcMessage::DownlinkRrcDelivery {
                cell_id,
                channel,
                pdu,
            })
            .await;
        }
    }

    /// The category and the TAI of the next cell that the NAS hears of, `None` after three
    /// rounds of the cell selection.
    async fn camps(&mut self) -> Option<(CellCategory, [u8; 6])> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(8);
        loop {
            let message = tokio::time::timeout_at(deadline, self.nas_rx.recv()).await;
            if let TaskMessage::Message(NasMessage::ActiveCellChanged {
                cell_category,
                serving_tai,
                ..
            }) = message.ok()?.expect("the RRC task runs")
            {
                return Some((cell_category, serving_tai.encode()));
            }
        }
    }
}

/// The registration the UE of `config` starts when it hears `cells`.
async fn registration<const N: usize>(
    config: UeConfig,
    cells: [(&GnbConfig, i32); N],
) -> Option<RegistrationType> {
    let mut ue = Ue::start(config);
    for (cell_id, (gnb, dbm)) in (1..).zip(cells) {
        ue.hears(cell_id, gnb, dbm).await;
    }
    let (category, _) = ue.camps().await?;
    Some(registration_type_for_cell_category(category))
}

/// #1079, TS 38.304 §4.5: a UE in SNPN access mode registers normally in the cell of its
/// SNPN, and takes neither another SNPN nor the PLMN with the same identity as suitable.
#[tokio::test]
async fn an_snpn_ue_registers_in_its_own_snpn_1079() {
    let ue = || ue("features/ue-snpn-accept.yaml");
    let own = gnb("features/gnb-snpn-accept.yaml");
    let other = gnb("features/gnb-snpn-reject.yaml");
    let public = gnb("gnb.yaml");
    assert_eq!((own.plmn, own.plmn), (other.plmn, public.plmn));

    let normal = Some(RegistrationType::InitialRegistration);
    let limited = Some(RegistrationType::EmergencyRegistration);
    let three = [(&other, -50), (&public, -55), (&own, -65)];
    let (alone, among_others, elsewhere, on_a_plmn) = tokio::join!(
        registration(ue(), [(&own, -60)]),
        registration(ue(), three),
        registration(ue(), [(&other, -60)]),
        registration(ue(), [(&public, -60)]),
    );
    assert_eq!(alone, normal);
    assert_eq!(among_others, normal, "the weakest cell is its own");
    assert_eq!(elsewhere, limited);
    assert_eq!(on_a_plmn, limited);
}

/// #1079, TS 38.304 §5.3.1: an NPN-only cell is barred for a UE that is not in SNPN access
/// mode, for limited service too.
#[tokio::test]
async fn a_plmn_ue_does_not_use_the_cell_of_an_snpn_1079() {
    let snpn = gnb("features/gnb-snpn-accept.yaml");
    let public = gnb("gnb.yaml");
    let (alone, beside_a_plmn) = tokio::join!(
        registration(ue("ue.yaml"), [(&snpn, -50)]),
        registration(ue("ue.yaml"), [(&snpn, -50), (&public, -65)]),
    );
    assert_eq!(alone, None);
    assert_eq!(beside_a_plmn, Some(RegistrationType::InitialRegistration));
}

/// #1081, TS 38.304 §4.5: after a rejection with 5GMM cause #15 the cell is an acceptable
/// one: no normal registration there, but one for emergency services. It is suitable again
/// when its tracking area is no longer forbidden.
#[tokio::test]
async fn a_cell_in_a_forbidden_tracking_area_gives_limited_service_1081() {
    let gnb = gnb("gnb.yaml");
    let config = ue("ue.yaml");
    let mut nas = MmOrchestrator::new(MmUeIdentity::from_config(&config));
    let mut ue = Ue::start(config);
    ue.hears(OWN, &gnb, -60).await;
    let (category, tai) = ue.camps().await.expect("a cell");
    assert_eq!(category, CellCategory::SuitableCell);

    nas.set_serving_tai(tai);
    nas.start_registration(registration_type_for_cell_category(category));
    let mut reject = Vec::new();
    RegistrationReject::new(Ie5gMmCause::new(MmCause::NoSuitableCellsInTa)).encode(&mut reject);
    let forbidden = nas.handle_downlink(&reject).into_iter().find_map(|out| {
        let MmOutput::ForbiddenTaisChanged { roaming, .. } = out else {
            return None;
        };
        Some(roaming)
    });
    assert_eq!(forbidden, Some(vec![tai]));
    let forbidden_tai = Tai::new(
        plmn_from_bcd(&[tai[0], tai[1], tai[2]]),
        u32::from_be_bytes([0, tai[3], tai[4], tai[5]]),
    );
    let forbids = |roaming| RrcMessage::SetForbiddenTais {
        roaming,
        regional_service: Vec::new(),
    };
    ue.rrc(forbids(vec![forbidden_tai])).await;

    // The UE hears another cell of the tracking area, and no longer the first one.
    ue.hears(OTHER, &gnb, -60).await;
    let lost = RrcMessage::SignalChanged {
        cell_id: OWN,
        dbm: -140,
    };
    ue.rrc(lost).await;
    let (category, tai) = ue.camps().await.expect("limited service in the cell");
    assert_eq!(category, CellCategory::AcceptableCell);
    nas.set_serving_tai(tai);
    assert!(nas.initial_registration_on_cell_change());
    let registration = registration_type_for_cell_category(category);
    assert_eq!(registration, RegistrationType::EmergencyRegistration);
    let outputs = nas.start_registration(registration);
    let is_request = |out: &MmOutput| matches!(out, MmOutput::SendNasPdu(_));
    assert!(outputs.iter().any(is_request), "{outputs:?}");

    ue.rrc(forbids(Vec::new())).await;
    let camp = ue.camps().await;
    assert_eq!(camp, Some((CellCategory::SuitableCell, tai)));
    assert_eq!(ue.camps().await, None, "reported once");
}
