//! RLS Task Implementation
//!
//! This module implements the RLS (Radio Link Simulation) task for the gNB,
//! handling UE discovery, RRC message relay, and user plane data relay.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio::time::interval;
use tracing::{debug, error, info, trace, warn};

use super::space_link::SpaceLink;
use crate::queues::{Outbox, UserDataSender};
use crate::tasks::{
    AgentMessage, GnbTaskBase, GtpMessage, NwdafMessage, RlsMessage, RrcMessage, Task, TaskFailure,
    TaskId, TaskMessage,
};
use nextgsim_common::config::GnbConfig;
use nextgsim_common::OctetString;
#[cfg(feature = "drb-pdcp")]
use nextgsim_pdcp::{Pdcp, PdcpConfig, PdcpSnSize};
use nextgsim_rlc::{RlcEntity, RlcMode};
use nextgsim_rls::{
    codec, DistanceModel, GnbCellTracker, GnbTrackerEvent, PduType, RlsHeartbeatAck,
    RlsMessage as RlsProtocolMessage, RlsPduTransmission, RlsPduTransmissionAck, RrcChannel,
    ShadowedModel, Shadowing, SimCoord, SrbPoll, SrbReceived, SrbReceiver, SrbSender, SrbSequence,
};
use nextgsim_rrc::procedures::counter_check::CountInfo;
use nextgsim_rrc::procedures::drb_l2_config::{DrbRlcMode, DRB_RLC_SN_SIZE};

/// Default RLS port for gNB
pub const DEFAULT_RLS_PORT: u16 = 4997;

/// Heartbeat check interval in milliseconds
const HEARTBEAT_CHECK_INTERVAL_MS: u64 = 500;
/// How often unacknowledged DCCH messages are looked at (#925).
const SRB_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Maximum UDP receive buffer size
const UDP_BUFFER_SIZE: usize = 65535;

/// MAC grant size handed to RLC when building PDUs, for a UE under no
/// capability-derived restriction.
///
/// This simulator has no MAC scheduler; a 1500-byte grant stands in for one so a
/// typical IP packet fits in a single PDU. It is the *cell* budget: the whole of
/// what a normal FR1 UE (100 MHz / 273 PRB at 30 kHz SCS, TS 38.101-1
/// Table 5.3.2-1) may be handed in one transmission here.
///
/// A RedCap UE gets less, and gets it through [`RlsTask::mac_grant_for`] rather
/// than by reading this constant directly — see that function for why the ceiling
/// is applied on this value and not on a resource grid.
///
/// `pub(crate)` so the RRC task can scale a per-UE ceiling *off this value* when it
/// derives one (issue #57). Writing 1500 there instead would make the cell budget
/// two constants that must be changed together, and the ceiling would silently stop
/// matching the grant it is supposed to bound.
pub(crate) const MAC_GRANT_BYTES: usize = 1500;

/// The shortest gap between two "NWDAF inbox full" warnings.
const NWDAF_DROP_LOG_INTERVAL: Duration = Duration::from_secs(10);

/// RLS Task for managing radio link simulation
pub struct RlsTask {
    /// Task base for inter-task communication
    task_base: GnbTaskBase,
    /// Uplink user data to the GTP task: dropped when its queue is full (#868).
    to_gtp: UserDataSender<GtpMessage>,
    /// Signalling to the RRC task: kept while its queue is full (#868).
    to_rrc: Outbox<RrcMessage>,
    /// Cell tracker for UE discovery
    cell_tracker: GnbCellTracker,
    /// Mapping from UE ID to socket address
    ue_addresses: HashMap<i32, SocketAddr>,
    /// Mapping from STI to UE ID
    sti_to_ue_id: HashMap<u64, i32>,
    /// The delay of the link while the cell is on a satellite (#1066)
    space: SpaceLink,
    /// Pending acknowledgments per UE (UE ID -> list of PDU IDs)
    pending_acks: HashMap<i32, Vec<u32>>,
    /// The DL-DCCH messages each UE has not acknowledged (#925)
    srb_senders: HashMap<i32, SrbSender>,
    /// The UL-DCCH sequence of each UE (#925)
    srb_receivers: HashMap<i32, SrbReceiver<RlsPduTransmission>>,
    /// gNB STI (Simulated Transmission Identifier)
    sti: u64,
    /// UDP socket for RLS communication
    socket: Option<Arc<UdpSocket>>,
    /// Local bind address
    bind_address: SocketAddr,
    /// RLC entities keyed by `(UE ID, DRB identity)` — one per radio bearer, as
    /// TS 38.322 §4.2.1 requires, so each bearer owns its sequence-number space
    /// and reassembly buffer.
    ///
    /// Keyed on the DRB identity and not the PSI since issue #44: with
    /// `sdap-dataplane` one PDU session has two DRBs, and a PSI key would make them
    /// share an entity — interleaving two flows into one sequence-number space while
    /// the UE demultiplexed them into two entities each expecting a contiguous
    /// sequence, which is silent corruption rather than a clean failure. Without the
    /// feature the DRB identity IS the PSI, so the keys are exactly as they were.
    rlc_entities: HashMap<(i32, i32), RlcEntity>,
    /// PDCP entities keyed by `(UE ID, DRB identity)` -- one per DRB (TS 38.323 §5.2,
    /// issue #33). Keyed the same way as the RLC entities, because a PDCP entity
    /// and its RLC entity serve the same bearer.
    #[cfg(feature = "drb-pdcp")]
    pdcp_entities: HashMap<(i32, i32), Pdcp>,
    /// The PDU session each `(UE ID, DRB identity)` belongs to (issue #44).
    ///
    /// Needed because the radio side is per-DRB while GTP-U is per-session: an uplink
    /// SDU arrives on a DRB and has to leave on that session's N3 tunnel, so the
    /// forwarding needs the PSI back. Recorded when NGAP sets the bearer up
    /// (`RegisterSessionDrbs`, #683), and again by each downlink SDU, rather than
    /// recomputed, because DRB→PSI is not a function this side can evaluate:
    /// `allocate_drbs` wraps two identities into 1..=32, so inverting it would take a
    /// search that can match the wrong session.
    drb_to_psi: HashMap<(i32, i32), i32>,
    /// The released DRBs, as `(ue_id, drb_id)`, until they are set up again (#988)
    released_drbs: std::collections::HashSet<(i32, i32)>,
    /// The DRBs whose status went to the target of an N2 handover, `(ue_id, drb_id)`
    /// (#901). They give no PDCP SN to a downlink packet any more.
    frozen_drbs: std::collections::HashSet<(i32, i32)>,
    /// When this task started, the origin for the PDCP timers.
    #[cfg(feature = "drb-pdcp")]
    started_at: Instant,
    /// User-plane octets moved since the last cell-load report (uplink plus
    /// downlink). Counted here because the RLS task is the only place in the gNB
    /// that sees every user-plane PDU on the radio side, so it is the only
    /// producer that can report a *measured* load rather than a guessed one.
    load_window_octets: u64,
    /// When the current cell-load reporting window opened. The report is a rate,
    /// so the elapsed time has to be measured rather than assumed from the timer
    /// period -- a busy task ticks late and would otherwise overstate throughput.
    load_window_start: Instant,
    /// Reports to NWDAF dropped because its inbox was full (see
    /// [`RlsTask::offer_to_nwdaf`]).
    nwdaf_dropped: u64,
    /// UE ids NWDAF has not been told yet that they are gone (see
    /// [`RlsTask::forget_in_nwdaf`]).
    nwdaf_lost_ues: Vec<i32>,
    /// When a full-inbox drop was last logged, for rate limiting.
    nwdaf_drop_logged_at: Option<Instant>,
    /// Agent observations dropped because its inbox was full (#459).
    agent_dropped: u64,
    /// Off the air (nextgsim#483): no heartbeat is answered, so no UE detects the
    /// cell. Set by an energy-saving agent's switch-off, never cleared.
    off_air: bool,
    /// Heartbeats dropped while off the air.
    off_air_dropped: u64,
    /// Demo D442A's state (nextgsim#469): while it is active, each
    /// acknowledged heartbeat sends the ISAC task an identity-free Echo.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    d442a_demo: Option<&'static nextgsim_demo::DemoRuntime>,
    /// Demo D442A: Echoes the ISAC task's full queue turned away.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    echo_dropped: u64,
    /// When an Agent drop was last logged, for rate limiting.
    agent_drop_logged_at: Option<Instant>,
    /// The MAC grant ceiling in force for one UE, in octets, for those UEs whose
    /// declared capabilities bound them below the cell budget (issue #57).
    ///
    /// Absent means unrestricted, which is every UE until RRC says otherwise: a
    /// normal UE has no capability-derived ceiling to record, so the map stays
    /// empty in the common case rather than holding `MAC_GRANT_BYTES` per UE.
    ///
    /// Populated from [`RlsMessage::SetUeGrantCeiling`], which the RRC task sends
    /// when it learns a UE is RedCap from `supportOfRedCap-r17`
    /// (TS 38.331 §6.3.3). Read by [`RlsTask::mac_grant_for`] at every point a
    /// grant is handed to RLC, which is what makes the ceiling enforced rather
    /// than merely stored -- the defect issue #57 was filed about.
    ue_grant_ceiling: HashMap<i32, usize>,
    /// Tracker UE id -> the id the upper tasks know the UE by, for a UE that
    /// arrived on a handover-in (#324, `RlsMessage::RebindUe`).
    ue_alias: HashMap<i32, i32>,
    /// Tracker ids whose upper-layer identity moved to another tracker by a
    /// rebind: an RRC re-establishment heard under a new RLS id while the old
    /// incarnation's tracker had not timed out yet. Their eventual loss is the
    /// stale incarnation's, not the UE's, and is not reported.
    retired_trackers: std::collections::HashSet<i32>,
    /// STI of each lost UE that may still come back -> the id it had (#915). The
    /// tracker gives a UE that is heard again a new id, but if only this cell missed
    /// its heartbeats, the UE knows of no loss and goes on with its connection.
    ///
    /// An entry ends when it is used, when the RRC task awaits the UE no longer, when
    /// the UE is released, and when another UE is bound to the id.
    lost_ues: HashMap<u64, i32>,
    /// STI -> tracker id of each UE that is back under its old id but has sent no
    /// uplink yet, so that it is not known whether it still has its connection.
    returned_ues: HashMap<u64, i32>,
    /// The UEs in RRC_INACTIVE, each with the downlink packets that wait for it (#929).
    inactive_ues: HashMap<i32, VecDeque<WaitingPacket>>,
    /// The UEs whose key changes (#994). Their downlink waits in `inactive_ues`.
    key_changes: HashMap<i32, WaitingUplink>,
    /// Demo D441A (nextgsim#465): the capacity-C downlink queue and its
    /// measurement window. `None` unless that demo is active.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    congestion: Option<crate::congestion::CellState>,
}

/// Downlink packets that wait for one UE in RRC_INACTIVE at most. More are dropped.
const INACTIVE_UE_PACKETS: usize = 64;

/// A downlink packet that waits for a UE in RRC_INACTIVE.
struct WaitingPacket {
    psi: i32,
    drb_id: i32,
    data: OctetString,
}

/// The uplink user data of a UE whose key changes. After the UE's next UL-DCCH message,
/// the RRCReconfigurationComplete, it is on the new key, which the DRBs here get later.
#[derive(Default)]
struct WaitingUplink {
    completed: bool,
    pdus: Vec<RlsPduTransmission>,
}

/// The RLC mode of PDU session `psi`'s DRBs: AM when the session is listed in
/// `rlc_am_psis`, UM otherwise (issue #15).
///
/// One function for the RLC entity this task creates and for the `rlc-Config` the
/// NGAP task's DRB-setup RRCReconfiguration states (issue #616), so the message
/// cannot tell the UE one mode while the gNB's entity runs the other.
pub(crate) fn drb_rlc_mode(config: &GnbConfig, psi: u8) -> DrbRlcMode {
    if config.rlc_am_psis.contains(&psi) {
        DrbRlcMode::Acknowledged
    } else {
        DrbRlcMode::Unacknowledged
    }
}

/// The cell tracker for this gNB: the default distance model, with seeded
/// log-normal shadowing on top when `shadowing.sigma_db > 0` (nextgsim#467).
///
/// The shadowing is keyed by the NCI (the tracker's STI, stable across starts),
/// so one seed gives each gNB its own reproducible field. With the block absent
/// the tracker is exactly what it always was.
fn build_cell_tracker(config: &GnbConfig, sti: u64, phy_location: SimCoord) -> GnbCellTracker {
    let s = config.shadowing;
    if !s.is_enabled() {
        return GnbCellTracker::new(sti, phy_location);
    }
    info!(
        "RLS: seeded log-normal shadowing on: sigma={} dB seed={} decorrelation={} m \
         (non-normative simulator model)",
        s.sigma_db, s.seed, s.decorrelation_m
    );
    let shadowing = Shadowing::new(s.sigma_db, s.seed, s.decorrelation_m, sti);
    GnbCellTracker::with_channel_model(
        sti,
        phy_location,
        Box::new(ShadowedModel::new(Box::new(DistanceModel), shadowing)),
    )
}

impl RlsTask {
    /// Creates a new RLS task
    pub fn new(task_base: GnbTaskBase) -> Self {
        // Generate STI from gNB NCI
        let sti = task_base.config.nci;
        // The configured antenna position (#324). Fixed at the origin before, so
        // every gNB measured the same to every UE and no handover could trigger.
        let pos = task_base.config.sim_position;
        let phy_location = SimCoord::new(pos.x, pos.y, pos.z);
        let cell_tracker = build_cell_tracker(&task_base.config, sti, phy_location);

        // Get bind address from config
        let bind_address = SocketAddr::new(task_base.config.link_ip, DEFAULT_RLS_PORT);

        Self {
            space: SpaceLink::new(task_base.site.clone()),
            to_gtp: task_base.user_plane_drops.uplink_sender(&task_base.gtp_tx),
            to_rrc: Outbox::new("RRC", &task_base.rrc_tx, &task_base.signalling_backlogs),
            task_base,
            cell_tracker,
            ue_addresses: HashMap::new(),
            sti_to_ue_id: HashMap::new(),
            pending_acks: HashMap::new(),
            srb_senders: HashMap::new(),
            srb_receivers: HashMap::new(),
            sti,
            socket: None,
            bind_address,
            rlc_entities: HashMap::new(),
            #[cfg(feature = "drb-pdcp")]
            pdcp_entities: HashMap::new(),
            drb_to_psi: HashMap::new(),
            released_drbs: Default::default(),
            frozen_drbs: Default::default(),
            #[cfg(feature = "drb-pdcp")]
            started_at: Instant::now(),
            load_window_octets: 0,
            load_window_start: Instant::now(),
            nwdaf_dropped: 0,
            nwdaf_lost_ues: Vec::new(),
            nwdaf_drop_logged_at: None,
            agent_dropped: 0,
            off_air: false,
            off_air_dropped: 0,
            #[cfg(feature = "demo-d442a-senf-tracking")]
            d442a_demo: nextgsim_demo::installed(),
            #[cfg(feature = "demo-d442a-senf-tracking")]
            echo_dropped: 0,
            agent_drop_logged_at: None,
            ue_grant_ceiling: HashMap::new(),
            ue_alias: HashMap::new(),
            retired_trackers: std::collections::HashSet::new(),
            lost_ues: HashMap::new(),
            returned_ues: HashMap::new(),
            inactive_ues: HashMap::new(),
            key_changes: HashMap::new(),
            #[cfg(feature = "demo-d441a-congestion-loop")]
            congestion: None,
        }
    }

    /// A task on a free port of the loopback address, and that address. The socket is
    /// bound already, so that no other test can take the port.
    #[cfg(test)]
    pub(crate) async fn on_free_port(task_base: GnbTaskBase) -> (Self, SocketAddr) {
        let any = SocketAddr::from(([127, 0, 0, 1], 0));
        let mut task = Self::with_bind_address(task_base, any);
        let address = task.bind().await.expect("a free port");
        (task, address)
    }

    /// Creates a new RLS task with custom bind address
    pub fn with_bind_address(task_base: GnbTaskBase, bind_address: SocketAddr) -> Self {
        let sti = task_base.config.nci;
        // The configured antenna position (#324). Fixed at the origin before, so
        // every gNB measured the same to every UE and no handover could trigger.
        let pos = task_base.config.sim_position;
        let phy_location = SimCoord::new(pos.x, pos.y, pos.z);
        let cell_tracker = build_cell_tracker(&task_base.config, sti, phy_location);

        Self {
            space: SpaceLink::new(task_base.site.clone()),
            to_gtp: task_base.user_plane_drops.uplink_sender(&task_base.gtp_tx),
            to_rrc: Outbox::new("RRC", &task_base.rrc_tx, &task_base.signalling_backlogs),
            task_base,
            cell_tracker,
            ue_addresses: HashMap::new(),
            sti_to_ue_id: HashMap::new(),
            pending_acks: HashMap::new(),
            srb_senders: HashMap::new(),
            srb_receivers: HashMap::new(),
            sti,
            socket: None,
            bind_address,
            rlc_entities: HashMap::new(),
            #[cfg(feature = "drb-pdcp")]
            pdcp_entities: HashMap::new(),
            drb_to_psi: HashMap::new(),
            released_drbs: Default::default(),
            frozen_drbs: Default::default(),
            #[cfg(feature = "drb-pdcp")]
            started_at: Instant::now(),
            load_window_octets: 0,
            load_window_start: Instant::now(),
            nwdaf_dropped: 0,
            nwdaf_lost_ues: Vec::new(),
            nwdaf_drop_logged_at: None,
            agent_dropped: 0,
            off_air: false,
            off_air_dropped: 0,
            #[cfg(feature = "demo-d442a-senf-tracking")]
            d442a_demo: nextgsim_demo::installed(),
            #[cfg(feature = "demo-d442a-senf-tracking")]
            echo_dropped: 0,
            agent_drop_logged_at: None,
            ue_grant_ceiling: HashMap::new(),
            ue_alias: HashMap::new(),
            retired_trackers: std::collections::HashSet::new(),
            lost_ues: HashMap::new(),
            returned_ues: HashMap::new(),
            inactive_ues: HashMap::new(),
            key_changes: HashMap::new(),
            #[cfg(feature = "demo-d441a-congestion-loop")]
            congestion: None,
        }
    }

    /// Drop every DRB entity (RLC and, with `drb-pdcp`, PDCP) of `ue_id` and its
    /// DRB-to-session record (#315). The next DRB for this UE is created fresh,
    /// at COUNT 0, as TS 38.323 §5.1.1 establishes it.
    fn release_ue_drbs(&mut self, ue_id: i32) {
        let before = self.rlc_entities.len();
        self.rlc_entities.retain(|(u, _), _| *u != ue_id);
        #[cfg(feature = "drb-pdcp")]
        self.pdcp_entities.retain(|(u, _), _| *u != ue_id);
        self.drb_to_psi.retain(|(u, _), _| *u != ue_id);
        self.released_drbs.retain(|(u, _)| *u != ue_id);
        self.frozen_drbs.retain(|(u, _)| *u != ue_id);
        self.inactive_ues.remove(&ue_id);
        self.key_changes.remove(&ue_id);
        self.forget_lost_ue(ue_id);
        let released = before - self.rlc_entities.len();
        if released > 0 {
            debug!("UE[{ue_id}]: released the L2 entities of {released} DRB(s)");
        }
    }

    /// Record the PDU session of each DRB NGAP set up for it (#683).
    ///
    /// Before, the record was written by the first downlink SDU on the bearer
    /// ([`Self::rlc_entity_for`]) or, with `up-security`, by the keys. A bearer
    /// whose first packet was uplink was attributed by [`Self::psi_for_drb`]'s
    /// fallback, the DRB identity. Under `sdap-dataplane` a session's GBR DRB is
    /// not its PSI (`allocate_drbs`), so the SDU went to another session's tunnel
    /// and the RLC entity was created for that session's mode, not the one the DRB
    /// setup stated (TS 38.331 §5.3.5.5: the RLC bearer is established from the
    /// received RLC-BearerConfig).
    ///
    /// The DRBs are new: entities that are still there under their identities go, and
    /// the next use creates them at COUNT 0 (TS 38.323 §5.1.1, #988).
    fn register_session_drbs(&mut self, ue_id: i32, psi: i32, drb_ids: &[i32]) {
        for &drb_id in drb_ids {
            self.drop_drb(ue_id, drb_id);
            self.released_drbs.remove(&(ue_id, drb_id));
            self.frozen_drbs.remove(&(ue_id, drb_id));
            self.drb_to_psi.insert((ue_id, drb_id), psi);
        }
        debug!("UE[{ue_id}]: PDU session {psi} has DRB(s) {drb_ids:?}");
    }

    /// Release `drb_ids` of `ue_id` (TS 38.331 §5.3.5.6.4, #988). PDCP would deliver what
    /// it holds (TS 38.323 §5.1.3), but the N3 tunnel of the session has gone before.
    fn release_session_drbs(&mut self, ue_id: i32, drb_ids: &[i32]) {
        for &drb_id in drb_ids {
            self.drop_drb(ue_id, drb_id);
            self.released_drbs.insert((ue_id, drb_id));
        }
        debug!("UE[{ue_id}]: DRB(s) {drb_ids:?} released");
    }

    /// The COUNTs of the last packet each DRB of `ue_id` sent and received (#938).
    /// Without `drb-pdcp` a DRB has no PDCP entity, so there are none.
    #[cfg_attr(not(feature = "drb-pdcp"), allow(unused_variables))]
    fn drb_counts(&self, ue_id: i32) -> Vec<CountInfo> {
        #[cfg(feature = "drb-pdcp")]
        {
            self.pdcp_entities
                .iter()
                .filter(|((ue, _), _)| *ue == ue_id)
                .filter_map(|((_, drb_id), pdcp)| {
                    Some(CountInfo {
                        drb_id: u8::try_from(*drb_id).ok()?,
                        uplink: pdcp.rx_next().saturating_sub(1),
                        downlink: pdcp.tx_count_for_next_sdu().saturating_sub(1),
                    })
                })
                .collect()
        }
        #[cfg(not(feature = "drb-pdcp"))]
        {
            Vec::new()
        }
    }

    /// UE `ue_id` goes to the target of an N2 handover (TS 38.413 §8.4.6.2, #901). SN
    /// status preservation is for DRBs in RLC AM (TS 38.300 §9.2.3.2.1). Without
    /// `drb-pdcp` there is no SN to preserve.
    fn freeze_drbs(&mut self, ue_id: i32) {
        #[cfg(not(feature = "drb-pdcp"))]
        debug!("UE[{ue_id}]: its DRBs have no PDCP entity, so no status to transfer");
        #[cfg(feature = "drb-pdcp")]
        {
            use nextgsim_ngap::procedures::ran_status_transfer::{DrbStatus, PdcpCount};
            let mut drbs = Vec::new();
            for (&(ue, drb_id), pdcp) in &self.pdcp_entities {
                let psi = self.psi_for_drb(ue, drb_id);
                if ue != ue_id
                    || drb_rlc_mode(&self.task_base.config, psi as u8) != DrbRlcMode::Acknowledged
                {
                    continue;
                }
                let Ok(id) = u8::try_from(drb_id) else {
                    continue;
                };
                let count = match pdcp.config().sn_size {
                    PdcpSnSize::Sn12 => PdcpCount::Sn12,
                    PdcpSnSize::Sn18 => PdcpCount::Sn18,
                };
                drbs.push(DrbStatus {
                    drb_id: id,
                    uplink: count(pdcp.rx_deliv()),
                    downlink: count(pdcp.tx_count_for_next_sdu()),
                });
            }
            if drbs.is_empty() {
                return;
            }
            drbs.sort_unstable_by_key(|drb| drb.drb_id);
            self.frozen_drbs
                .extend(drbs.iter().map(|drb| (ue_id, i32::from(drb.drb_id))));
            self.to_rrc.send(RrcMessage::DrbsFrozen { ue_id, drbs });
        }
    }

    /// Drop the L2 entities of one DRB, with the keys, and its record.
    fn drop_drb(&mut self, ue_id: i32, drb_id: i32) {
        let key = (ue_id, drb_id);
        self.frozen_drbs.remove(&key);
        self.rlc_entities.remove(&key);
        #[cfg(feature = "drb-pdcp")]
        self.pdcp_entities.remove(&key);
        self.drb_to_psi.remove(&key);
    }

    /// Whether `drb_id` is released, so that a PDU on it is discarded.
    fn is_released(&self, ue_id: i32, drb_id: i32) -> bool {
        let released = self.released_drbs.contains(&(ue_id, drb_id));
        if released {
            debug!("UE[{ue_id}] DRB {drb_id} is released; PDU discarded");
        }
        released
    }

    /// The PDCP entity for one UE's DRB, created on first use (issue #33).
    ///
    /// Keyed on `drb_id`, not the PSI: TS 38.323 §5.2 gives every DRB its own entity,
    /// and with `sdap-dataplane` a session has two of them. Sharing one would have the
    /// two bearers share a COUNT, which under `up-security` means two flows ciphered
    /// with the same keystream.
    #[cfg(feature = "drb-pdcp")]
    fn pdcp_entity_for(&mut self, ue_id: i32, drb_id: i32) -> &mut Pdcp {
        self.pdcp_entities
            .entry((ue_id, drb_id))
            .or_insert_with(|| Pdcp::new(PdcpConfig::default()))
    }

    /// Install (or remove) user-plane security on one UE's DRB (issue #32).
    ///
    /// Applied to the entity for `(ue_id, drb_id)`, creating it if the DRB has not
    /// carried a packet yet — the keys arrive from NGAP before the first G-PDU does,
    /// and an entity created later with no security would leave the first packets
    /// unprotected.
    ///
    /// `drb_id` and not the PSI since issue #44, and the distinction is load-bearing
    /// under `up-security`: the `PdcpSecurity` NGAP builds binds BEARER to the DRB
    /// identity minus one (TS 33.501 Annex D.3.1.2), so installing it on a
    /// PSI-keyed entity would put the right BEARER on the wrong bearer's entity and
    /// every MAC-I would fail with no other symptom.
    #[cfg(feature = "up-security")]
    fn install_drb_security(
        &mut self,
        ue_id: i32,
        drb_id: i32,
        security: Option<nextgsim_pdcp::PdcpSecurity>,
        reestablish: bool,
    ) {
        let protected = security.is_some();
        self.pdcp_entity_for(ue_id, drb_id).set_security(security);
        info!(
            "DRB user-plane security {} for UE[{}] DRB {}",
            if protected { "installed" } else { "removed" },
            ue_id,
            drb_id
        );
        if reestablish {
            self.reestablish_drbs(ue_id, Some(drb_id));
        }
    }

    /// Re-establish the DRBs of `ue_id`, or `only` one, after a reconfiguration with
    /// sync, as the UE does (#994). The RLC entity is created anew on its next use
    /// (TS 38.322 §5.1.2). PDCP keeps its keys and restarts its COUNTs, and delivers
    /// what it held (TS 38.323 §5.1.2).
    fn reestablish_drbs(&mut self, ue_id: i32, only: Option<i32>) {
        let concerned =
            |&(ue, drb): &(i32, i32)| ue == ue_id && only.is_none_or(|only| only == drb);
        self.rlc_entities.retain(|key, _| !concerned(key));
        self.frozen_drbs.retain(|key| !concerned(key));
        #[cfg(feature = "drb-pdcp")]
        {
            let mut delivered = Vec::new();
            for (key, pdcp) in &mut self.pdcp_entities {
                if concerned(key) {
                    delivered.extend(
                        pdcp.reestablish()
                            .into_iter()
                            .map(|sdu| (key.0, key.1, sdu)),
                    );
                }
            }
            self.deliver_held_sdus(delivered);
        }
        debug!("UE[{ue_id}]: DRB L2 entities re-established");
    }

    /// Milliseconds since the task started, for the PDCP timers.
    #[cfg(feature = "drb-pdcp")]
    fn pdcp_now_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    /// Returns the RLC entity for one UE's radio bearer, creating a UM entity on
    /// first use.
    ///
    /// Keyed on `(ue_id, drb_id)` because TS 38.322 §4.2.1 gives every radio bearer
    /// its own RLC entity, and therefore its own sequence-number space and
    /// reassembly buffer. Keying on the UE alone interleaved every PDU session
    /// into one SN counter while the UE demultiplexed them into per-bearer entities
    /// each expecting a contiguous sequence — so a second PDU session corrupted
    /// both sessions' numbering rather than failing cleanly. Keying on the PSI has
    /// the same failure one level down once `sdap-dataplane` gives a session two DRBs.
    ///
    /// `psi` comes along even though it is not the key, for two reasons. The RLC
    /// **mode** is configured per PDU session (`rlc_am_psis` is a list of PSIs), so
    /// the AM decision can only be made from the PSI; and the uplink has to find its
    /// way back to a GTP-U tunnel, which is per session, so [`Self::drb_to_psi`] is
    /// recorded here — the one place every bearer passes through.
    fn rlc_entity_for(&mut self, ue_id: i32, drb_id: i32, psi: i32) -> &mut RlcEntity {
        // The mode and SN length the DRB-setup RRCReconfiguration states for this
        // bearer (issue #616): both come from the same place as the message's.
        let mode = RlcMode::from(drb_rlc_mode(&self.task_base.config, psi as u8));
        self.drb_to_psi.insert((ue_id, drb_id), psi);
        self.rlc_entities
            .entry((ue_id, drb_id))
            .or_insert_with(|| RlcEntity::new(mode, DRB_RLC_SN_SIZE))
    }

    /// The PDU session a `(ue_id, drb_id)` bearer belongs to (issue #44).
    ///
    /// Falls back to the DRB identity when the bearer has not been recorded, which is
    /// the identity mapping the pre-SDAP path had and the right answer for the DEFAULT
    /// DRB in every case (`allocate_drbs` keeps `default_drb_id == psi.clamp(1, 32)`).
    /// A fallback rather than a drop because losing an uplink SDU to a bookkeeping gap
    /// would be worse than sending it to the session it almost certainly belongs to.
    fn psi_for_drb(&self, ue_id: i32, drb_id: i32) -> i32 {
        self.drb_to_psi
            .get(&(ue_id, drb_id))
            .copied()
            .unwrap_or(drb_id)
    }

    /// The MAC grant, in octets, that this UE may be handed in one transmission.
    ///
    /// [`MAC_GRANT_BYTES`] for an unrestricted UE, and the recorded ceiling for a UE
    /// whose declared capabilities bound it below that — today only a RedCap UE, whose
    /// maximum bandwidth is 20 MHz in FR1 (TS 38.306 §4.2.21.1, vendored at
    /// `6g_docs/specs/38306-j30.txt:29939-29942`: *"The maximum bandwidth is 20 MHz for
    /// FR1 [...] UE features and corresponding capabilities related to UE bandwidths
    /// wider than 20 MHz in FR1 [...] are not supported by RedCap UEs"*).
    ///
    /// # What is enforced here, and what is not
    ///
    /// This clamps the **transport-block-sized grant** handed to
    /// [`RlcEntity::build_pdu`], which is the only per-UE resource quantity this
    /// simulator actually allocates. It is NOT a PRB-level allocation on a resource
    /// grid: there is no resource grid, and issue #164 recorded the decision not to
    /// invent one. The grant is proportional to bandwidth (a narrower carrier carries
    /// fewer bits per transmission), so scaling it by the same ratio as the PRB ceiling
    /// is the faithful reduction available at this layer — and unlike the stored-and-
    /// unread ceiling #57 was filed about, a UE's traffic demonstrably changes shape
    /// when it is applied: an SDU over the ceiling is segmented into more, smaller RLC
    /// PDUs. UM and AM both segment (TS 38.322 §5.2.2), so a smaller grant reduces
    /// per-transmission throughput without stalling the bearer.
    ///
    /// Called at every `build_pdu` site rather than baked into the entity at
    /// construction, because the RedCap declaration arrives in UE capability transfer —
    /// after `RRCSetup`, and so potentially after a bearer already exists.
    fn mac_grant_for(&self, ue_id: i32) -> usize {
        Self::grant_from(&self.ue_grant_ceiling, ue_id)
    }

    /// [`Self::mac_grant_for`] over a borrowed ceiling map rather than `&self`.
    ///
    /// Separate so [`Self::poll_rlc_timers`] can consult the ceilings while it holds
    /// `rlc_entities` mutably: a `&self` method would borrow the whole task and
    /// conflict, whereas two disjoint field borrows do not. The alternative — copying
    /// the map every tick — would allocate on a timer path to avoid a borrow that is
    /// provably fine.
    fn grant_from(ceilings: &HashMap<i32, usize>, ue_id: i32) -> usize {
        ceilings
            .get(&ue_id)
            .copied()
            .map_or(MAC_GRANT_BYTES, |ceiling| ceiling.min(MAC_GRANT_BYTES))
    }

    /// Records (or lifts) the MAC grant ceiling for one UE, from
    /// [`RlsMessage::SetUeGrantCeiling`].
    ///
    /// A ceiling of zero is refused rather than stored: `build_pdu(0)` yields no PDU at
    /// all, so it would silence the bearer entirely instead of narrowing it — a UE with
    /// a very small bandwidth still has *some* capacity (the same reason
    /// `redcap_prb_ceiling` floors to 1 rather than 0).
    fn set_ue_grant_ceiling(&mut self, ue_id: i32, grant_octets: Option<usize>) {
        match grant_octets {
            Some(0) => {
                warn!(
                    "Refusing a zero MAC grant ceiling for UE[{ue_id}]: it would stop the \
                     bearer rather than narrow it; leaving the previous ceiling in force"
                );
            }
            Some(octets) => {
                info!(
                    "UE[{ue_id}]: MAC grant ceiling set to {octets} octets (was {}) -- \
                     enforced on every RLC grant (TS 38.306 §4.2.21.1)",
                    self.mac_grant_for(ue_id)
                );
                self.ue_grant_ceiling.insert(ue_id, octets);
            }
            None => {
                if self.ue_grant_ceiling.remove(&ue_id).is_some() {
                    info!(
                        "UE[{ue_id}]: MAC grant ceiling lifted, back to the cell budget of \
                         {MAC_GRANT_BYTES} octets"
                    );
                }
            }
        }
    }

    /// Drives the RLC timers on every entity and transmits whatever they
    /// produce: a UM `t-Reassembly` expiry discards a stranded SDU
    /// (TS 38.322 §5.2.2.2.4), an AM `t-Reassembly` expiry triggers a STATUS
    /// report (§5.2.3.2.4), and an AM `t-PollRetransmit` expiry re-offers an
    /// unacknowledged PDU (§5.3.3.4).
    ///
    /// Also tells RRC of each UE for which an SDU of an AM bearer reached
    /// `maxRetxThreshold` (§5.3.2, #921).
    async fn poll_rlc_timers(&mut self) {
        let now = Instant::now();
        // `(ue_id, drb_id, pdu)`: the entity map is keyed by DRB identity since
        // issue #44, and a re-offered PDU has to go back out on the bearer it came
        // from -- a PSI here would put a retransmission on the wrong DRB when a
        // session has two.
        let mut outbound: Vec<(i32, i32, Vec<u8>)> = Vec::new();
        let mut failed = std::collections::BTreeSet::new();
        // Disjoint borrow: the loop holds `rlc_entities` mutably, so the ceilings are
        // read through a separate field reference rather than `self.mac_grant_for`.
        let ceilings = &self.ue_grant_ceiling;
        for ((ue_id, drb_id), rlc) in &mut self.rlc_entities {
            // A lost UE has no address: retransmissions wait for its return, or
            // go with the entity when it is released (#915).
            if !self.ue_addresses.contains_key(ue_id) {
                continue;
            }
            if rlc.poll_timers(now) {
                debug!(
                    "RLC timer expired: ue_id={}, drb_id={}, rx_next_reassembly={}",
                    ue_id,
                    drb_id,
                    rlc.rx_next_reassembly()
                );
            }
            if let Some(status) = rlc.build_status_pdu() {
                outbound.push((*ue_id, *drb_id, status));
            }
            // A retransmission is re-segmented against the grant in force NOW, so a UE
            // that declared RedCap after the original transmission gets the narrower
            // grant on the re-offer too (TS 38.306 §4.2.21.1).
            while let Some(retx) = rlc.build_pdu(Self::grant_from(ceilings, *ue_id)) {
                outbound.push((*ue_id, *drb_id, retx));
            }
            while let Some(sn) = rlc.take_max_retx_reached() {
                warn!(
                    "UE[{ue_id}] DRB {drb_id}: RLC SDU {sn} is not acknowledged after the last \
                     repetition"
                );
                failed.insert(*ue_id);
            }
        }
        for (ue_id, drb_id, pdu) in outbound {
            self.send_rlc_pdu(ue_id, drb_id, pdu).await;
        }
        for ue_id in failed {
            self.to_rrc.send(RrcMessage::MaxRetransmissions { ue_id });
        }
    }

    /// Drive every PDCP entity's `t-Reordering` and deliver whatever expires
    /// (TS 38.323 §5.2.2.2, issue #33).
    ///
    /// Needed because the timer is otherwise only evaluated when a PDU arrives, so
    /// a gap at the END of a flow would hold the SDUs behind it indefinitely -- the
    /// very case reordering exists to bound. Ticked from the same timer that drives
    /// the RLC timers.
    #[cfg(feature = "drb-pdcp")]
    fn poll_pdcp_timers(&mut self) {
        let now_ms = self.pdcp_now_ms();
        let mut delivered: Vec<(i32, i32, Vec<u8>)> = Vec::new();
        for ((ue_id, drb_id), pdcp) in &mut self.pdcp_entities {
            for sdu in pdcp.poll_t_reordering(now_ms) {
                delivered.push((*ue_id, *drb_id, sdu));
            }
        }
        self.deliver_held_sdus(delivered);
    }

    /// Hands the uplink SDUs (UE, DRB, SDU) that PDCP held for reordering to GTP-U.
    #[cfg(feature = "drb-pdcp")]
    fn deliver_held_sdus(&mut self, delivered: Vec<(i32, i32, Vec<u8>)>) {
        for (ue_id, drb_id, sdu) in delivered {
            debug!(
                "PDCP released a held SDU: ue_id={ue_id}, drb_id={drb_id}, len={}",
                sdu.len()
            );
            // This is the SAME uplink SDU `handle_uplink_data` would have forwarded had
            // t-Reordering not held it, so it owes the same SDAP strip (issue #44).
            // Missing it here is the subtle half: only SDUs that arrived out of order
            // take this path, so the header octet would leak into the UPF for exactly
            // the packets a reordering bug is hardest to attribute to.
            #[cfg(feature = "sdap-dataplane")]
            let (qfi, sdu) = match nextgsim_pdcp::sdap::decode_ul_pdu(&sdu) {
                Ok((qfi, payload)) => (Some(qfi), payload.to_vec()),
                Err(e) => {
                    warn!("Dropped a reordered uplink SDU with an undecodable SDAP header: {e}");
                    continue;
                }
            };
            #[cfg(not(feature = "sdap-dataplane"))]
            let qfi = None;
            // GTP-U is per PDU session, so the DRB the SDU was reordered on has to be
            // resolved back to its PSI: the tunnel is named by the session, and a DRB
            // identity here would miss the tunnel entirely once the two differ.
            let msg = GtpMessage::DataPduDelivery {
                ue_id,
                psi: self.psi_for_drb(ue_id, drb_id),
                qfi,
                pdu: OctetString::from_slice(&sdu),
            };
            self.to_gtp.offer(msg);
        }
    }

    /// Sends one RLC PDU (data or STATUS) to a UE over RLS.
    ///
    /// `drb_id` goes on the wire in `payload`, which is what the UE demultiplexes its
    /// own per-bearer entities on — so this is the field that has to name the DRB and
    /// not the session, or the two ends key their entity maps differently.
    async fn send_rlc_pdu(&mut self, ue_id: i32, drb_id: i32, pdu: Vec<u8>) {
        let Some(&dest) = self.ue_addresses.get(&ue_id) else {
            warn!("RLC PDU for unknown UE[{}] dropped", ue_id);
            return;
        };
        // Cell load (issue #18): this path carries the RLC STATUS PDUs and AM
        // retransmissions `poll_rlc_timers` and `send_pending_am_pdus` produce,
        // which occupy the downlink as much as first transmissions do. First
        // transmissions of user data are counted in `handle_downlink_data`,
        // which sends without coming through here, so nothing is counted twice.
        self.load_window_octets += pdu.len() as u64;
        let transmission = RlsPduTransmission {
            sti: self.sti,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: drb_id as u32,
            pdu: Bytes::from(pdu),
            c_rnti: None,
            srb: None,
        };
        self.send_rls_message(dest, &RlsProtocolMessage::PduTransmission(transmission))
            .await;
    }

    /// Sends what an AM bearer has to send after a PDU from its peer: the STATUS
    /// report it owes, if one is due (TS 38.322 §5.3.4), and, when that PDU was a
    /// STATUS report, the SDUs it NACKed and the ones it opened the transmitting
    /// window for (§5.3.2, §5.2.3.1.1, #919). A no-op for a UM bearer, which has
    /// no STATUS PDU and sends all it has at once.
    async fn send_pending_am_pdus(&mut self, ue_id: i32, drb_id: i32) {
        let grant = self.mac_grant_for(ue_id);
        let Some(rlc) = self.rlc_entities.get_mut(&(ue_id, drb_id)) else {
            return;
        };
        let mut pdus: Vec<Vec<u8>> = rlc.build_status_pdu().into_iter().collect();
        pdus.extend(std::iter::from_fn(|| rlc.build_pdu(grant)));
        for pdu in pdus {
            self.send_rlc_pdu(ue_id, drb_id, pdu).await;
        }
    }

    /// Binds the socket before the task runs, and returns its address: with port 0
    /// the operating system chooses the port.
    pub async fn bind(&mut self) -> Result<SocketAddr, std::io::Error> {
        let socket = UdpSocket::bind(self.bind_address).await?;
        self.bind_address = socket.local_addr()?;
        info!("RLS task bound to {}", self.bind_address);
        self.socket = Some(Arc::new(socket));
        Ok(self.bind_address)
    }

    /// Binds the socket, unless [`Self::bind`] has done it.
    async fn init_socket(&mut self) -> Result<(), std::io::Error> {
        if self.socket.is_some() {
            return Ok(());
        }
        self.bind().await.map(|_| ())
    }

    /// Handles a received RLS message from the network
    async fn handle_receive_rls_message(&mut self, data: OctetString, source: SocketAddr) {
        let bytes = Bytes::copy_from_slice(data.data());

        match codec::decode(&bytes) {
            Ok(msg) => {
                self.process_rls_message(msg, source).await;
            }
            Err(e) => {
                warn!("Failed to decode RLS message from {}: {}", source, e);
            }
        }
    }

    /// Processes a decoded RLS protocol message
    async fn process_rls_message(&mut self, msg: RlsProtocolMessage, source: SocketAddr) {
        match msg {
            RlsProtocolMessage::Heartbeat(heartbeat) => {
                self.handle_heartbeat(heartbeat.sti, source, &heartbeat)
                    .await;
            }
            RlsProtocolMessage::PduTransmission(pdu) => {
                self.handle_pdu_transmission(pdu.sti, source, &pdu).await;
            }
            RlsProtocolMessage::PduTransmissionAck(ack) => {
                self.handle_pdu_ack(&ack);
            }
            RlsProtocolMessage::HeartbeatAck(_) => {
                // gNB doesn't process heartbeat acks (it sends them)
                debug!("Ignoring heartbeat ack from {}", source);
            }
        }
    }

    /// Handles a heartbeat message from a UE
    async fn handle_heartbeat(
        &mut self,
        sti: u64,
        source: SocketAddr,
        heartbeat: &nextgsim_rls::RlsHeartbeat,
    ) {
        if self.off_air {
            // Not even tracked: a cell that is off the air hears nothing.
            self.off_air_dropped += 1;
            if self.off_air_dropped == 1 || self.off_air_dropped.is_multiple_of(20) {
                info!(
                    "[demo:d446a-agent-conflict] off the air: {} heartbeat(s) dropped",
                    self.off_air_dropped
                );
            }
            return;
        }
        if heartbeat.motion.is_some_and(|m| m.update) {
            // The UE took off, turned or stopped between two heartbeats
            // (nextgsim#825). Only sensing takes it: no answer and no
            // measurement, so mobility keeps the heartbeats' pace.
            #[cfg(feature = "demo-d442a-senf-tracking")]
            if self.cell_tracker.hears_update(sti, source, heartbeat) {
                self.offer_echo(sti, heartbeat);
            }
            return;
        }
        let (ack, events) = self.cell_tracker.process_heartbeat(sti, source, heartbeat);

        // Process tracker events
        for event in events {
            match event {
                GnbTrackerEvent::UeDetected { ue_id, sti } => {
                    info!("UE detected: ue_id={}, sti={}", ue_id, sti);
                    let ue_id_i32 = ue_id as i32;
                    self.ue_addresses.insert(ue_id_i32, source);
                    self.sti_to_ue_id.insert(sti, ue_id_i32);

                    if let Some(old_id) = self.lost_ues.remove(&sti) {
                        info!(
                            "UE[{old_id}] is heard again, as tracked UE[{ue_id}]: it keeps its id"
                        );
                        self.rebind_ue(ue_id_i32, old_id);
                        self.returned_ues.insert(sti, ue_id_i32);
                        continue;
                    }

                    // Notify RRC task about signal detection
                    self.to_rrc
                        .send(RrcMessage::SignalDetected { ue_id: ue_id_i32 });
                }
                GnbTrackerEvent::UeLost { ue_id } => {
                    info!("UE lost: ue_id={}", ue_id);
                    let ue_id_i32 = self.external_ue_id(ue_id as i32);
                    self.ue_addresses.remove(&ue_id_i32);
                    // Note: sti_to_ue_id cleanup happens in check_lost_ues
                }
            }
        }

        // Where the UE is, for the NRPPa gNB Rx-Tx measurement (#347).
        if ack.is_some() {
            if let Some(ue_id) = self.sti_to_ue_id.get(&sti) {
                self.task_base
                    .ue_distances
                    .set(*ue_id, self.cell_tracker.distance_m(&heartbeat.sim_pos));
            }
        }

        // Send heartbeat acknowledgment
        if let Some(ack) = ack {
            // Demo D442A (#469): where and when, not who.
            #[cfg(feature = "demo-d442a-senf-tracking")]
            self.offer_echo(sti, heartbeat);
            self.forward_measurement_to_nwdaf(sti, &ack, heartbeat)
                .await;
            self.send_heartbeat_ack(source, &ack).await;
        }
    }

    /// Demo D442A (nextgsim#469 S2b): while the demo is active, give the ISAC
    /// task an Echo of the position and velocity a heartbeat carried, for the
    /// SEN2 scene: each acknowledged one, and each motion update heard. It is
    /// built from the motion and the clock alone, so it carries no STI, UE id or address, and it is offered
    /// with `try_send`: a full ISAC queue drops it (counted, DEBUG) and the
    /// RLS loop never waits on sensing.
    ///
    /// With demo D442S also active (nextgsim#451), the Echo carries the
    /// gNB-internal id of the UE `sti` names, so a detection can be linked to
    /// a consenting UE. The id stays in the gNB: nothing the SEN2 client sends
    /// is built from it.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    fn offer_echo(&mut self, sti: u64, heartbeat: &nextgsim_rls::RlsHeartbeat) {
        if !crate::demo::d442a_active_in(self.d442a_demo) {
            return;
        }
        let Some(sixg) = &self.task_base.sixg else {
            return;
        };
        let msg = crate::tasks::IsacMessage::Echo {
            t_ms: crate::sene::unix_ms(),
            sim_pos: heartbeat.position_m().into(),
            velocity: heartbeat.velocity_mps().map(Into::into),
            #[cfg(feature = "demo-d442s-sense-to-connect")]
            ue_id: if crate::demo::d442s_active_in(self.d442a_demo) {
                self.sti_to_ue_id.get(&sti).copied()
            } else {
                None
            },
        };
        #[cfg(not(feature = "demo-d442s-sense-to-connect"))]
        let _ = sti;
        if sixg.isac_tx.try_send(msg).is_err() {
            self.echo_dropped += 1;
            debug!(
                "[demo:d442a-senf-tracking] Echo dropped: the ISAC queue is full ({} so far)",
                self.echo_dropped
            );
        }
    }

    /// Forward a UE's radio measurement to NWDAF (issue #18).
    ///
    /// This is the gNB's only source of *real* per-UE radio data. The heartbeat
    /// ack's `dbm` is what the cell tracker's channel model computed for this
    /// UE's position, and `sim_pos` is the position the UE reported -- so both
    /// values are observed rather than assumed. Before this, the only producer
    /// was the ISAC task, which has a fused position but no RSRP at all, so the
    /// analytics engine never saw a radio measurement.
    ///
    /// RSRQ stays `None`: the RLS channel model produces a single received-power
    /// figure and models no interference, so there is nothing to derive a
    /// quality ratio from. Sending a number would be inventing one.
    async fn forward_measurement_to_nwdaf(
        &mut self,
        sti: u64,
        ack: &RlsHeartbeatAck,
        heartbeat: &nextgsim_rls::RlsHeartbeat,
    ) {
        if self.task_base.sixg.is_none() {
            return;
        }
        // The UE id is assigned when the tracker first sees the STI, so a
        // heartbeat from a UE the tracker has not admitted has no id to report
        // under. Skipped rather than reported under a placeholder id, which
        // would merge two UEs' measurement histories.
        let Some(&ue_id) = self.sti_to_ue_id.get(&sti) else {
            return;
        };
        #[cfg(feature = "nextgsim-nkef")]
        {
            crate::nkef::live::offer_ue_radio(&self.task_base, ue_id, ack.dbm);
            crate::nkef::live::offer_heartbeat(&self.task_base, ue_id, heartbeat, ack.dbm);
        }

        let msg = NwdafMessage::UeMeasurement {
            ue_id,
            rsrp: Some(ack.dbm as f32),
            rsrq: None,
            position: (
                heartbeat.sim_pos.x as f32,
                heartbeat.sim_pos.y as f32,
                heartbeat.sim_pos.z as f32,
            ),
        };
        self.offer_to_nwdaf(msg);
    }

    /// Report the cell's measured load to NWDAF and open a new window (issue #18).
    ///
    /// `connected_ues` is the number of UEs with a live radio association, which
    /// the RLS task knows first-hand. `throughput_mbps` is derived from the
    /// octets actually moved over the elapsed window, so the series varies with
    /// real traffic -- which is the point: a constant load series is invisible to
    /// the z-score anomaly detector and is extrapolated as fact by load
    /// prediction.
    ///
    /// `prb_usage` is `None` because this simulator has no PRB scheduler; see the
    /// field's own documentation on [`NwdafMessage::CellLoad`].
    async fn report_cell_load_to_nwdaf(&mut self) {
        let elapsed = self.load_window_start.elapsed();
        let octets = self.load_window_octets;
        // Open the next window before any early return, so a window whose report
        // is dropped does not have its traffic counted twice in the next one.
        self.load_window_octets = 0;
        self.load_window_start = Instant::now();

        if self.task_base.sixg.is_none() {
            return;
        }

        // A zero-length window would divide by zero; a window with no traffic is
        // a real measurement of zero and is reported as such.
        let seconds = elapsed.as_secs_f32();
        let throughput_mbps = if seconds > 0.0 {
            Some((octets as f32 * 8.0) / seconds / 1_000_000.0)
        } else {
            None
        };

        let cell_id = self.task_base.config.cell_id() as i32;
        let connected_ues = self.ue_addresses.len() as u32;
        // RLS tee of demo d447a-nkef-live (nextgsim#488): the same measured window.
        #[cfg(feature = "nextgsim-nkef")]
        crate::nkef::live::offer_cell_load(&self.task_base, connected_ues, throughput_mbps);
        let msg = NwdafMessage::CellLoad {
            cell_id,
            prb_usage: None,
            connected_ues,
            throughput_mbps,
        };
        self.offer_to_nwdaf(msg);
        // The same measured window is the Agent's periodic observation (#459):
        // its production producer, on the same tick.
        // Served UEs: those with a user-plane bearer (an RLC entity). Every UE in
        // radio range heartbeats this cell, so `connected_ues` counts UEs that
        // merely hear it; an agent that asks "does this cell carry anyone?" needs
        // the served ones (#483).
        let mut served_ue_ids: Vec<i32> = self.rlc_entities.keys().map(|(ue, _)| *ue).collect();
        served_ue_ids.sort_unstable();
        served_ue_ids.dedup();
        self.offer_to_agent(AgentMessage::CellObservation {
            cell_id,
            connected_ues,
            throughput_mbps,
            served_ue_ids,
        });
    }

    /// Hands `msg` to the Agent task without waiting, on the same terms as
    /// [`RlsTask::offer_to_nwdaf`]: a full inbox drops and counts it (logged at
    /// most once per [`NWDAF_DROP_LOG_INTERVAL`]), and a closed one -- no Agent
    /// task listening -- is neither counted nor logged.
    fn offer_to_agent(&mut self, msg: AgentMessage) {
        let result = match &self.task_base.sixg {
            Some(sixg) => sixg.agent_tx.try_send(msg),
            None => return,
        };
        if let Err(mpsc::error::TrySendError::Full(_)) = result {
            self.agent_dropped += 1;
            let due = self
                .agent_drop_logged_at
                .is_none_or(|at| at.elapsed() >= NWDAF_DROP_LOG_INTERVAL);
            if due {
                self.agent_drop_logged_at = Some(Instant::now());
                warn!(
                    "RLS: Agent inbox full, observation dropped ({} dropped so far)",
                    self.agent_dropped
                );
            }
        }
    }

    /// Tells NWDAF that `ue_id` is gone, so that it drops the state it keeps for it
    /// (#905). A report can be dropped when the inbox is full, this cannot: it goes
    /// with the next report then.
    fn forget_in_nwdaf(&mut self, ue_id: i32) {
        self.nwdaf_lost_ues.push(ue_id);
        self.tell_nwdaf_lost_ues();
    }

    fn tell_nwdaf_lost_ues(&mut self) {
        let Some(sixg) = &self.task_base.sixg else {
            self.nwdaf_lost_ues.clear();
            return;
        };
        self.nwdaf_lost_ues.retain(|&ue_id| {
            matches!(
                sixg.nwdaf_tx.try_send(NwdafMessage::UeLost { ue_id }),
                Err(mpsc::error::TrySendError::Full(_))
            )
        });
    }

    /// Hands `msg` to the NWDAF task without waiting.
    ///
    /// This task relays the user plane and answers heartbeats, so it must never
    /// wait on analytics: a full NWDAF inbox drops the report, counts it in
    /// `nwdaf_dropped`, and logs at most once per [`NWDAF_DROP_LOG_INTERVAL`].
    /// A closed inbox means no NWDAF task is listening (another 6G task is on
    /// without it, or it is not compiled in), which is not a drop and is not
    /// logged.
    fn offer_to_nwdaf(&mut self, msg: NwdafMessage) {
        // First, so that a measurement of a UE that is back is not dropped with the
        // state of before
        self.tell_nwdaf_lost_ues();
        let result = match &self.task_base.sixg {
            Some(sixg) => sixg.nwdaf_tx.try_send(msg),
            None => return,
        };
        match result {
            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.nwdaf_dropped += 1;
                let due = self
                    .nwdaf_drop_logged_at
                    .is_none_or(|at| at.elapsed() >= NWDAF_DROP_LOG_INTERVAL);
                if due {
                    self.nwdaf_drop_logged_at = Some(Instant::now());
                    warn!(
                        "RLS: NWDAF inbox full, report dropped ({} dropped so far)",
                        self.nwdaf_dropped
                    );
                }
            }
        }
    }

    /// Sends a heartbeat acknowledgment to a UE
    async fn send_heartbeat_ack(&mut self, dest: SocketAddr, ack: &RlsHeartbeatAck) {
        let msg = RlsProtocolMessage::HeartbeatAck(ack.clone());
        self.send_rls_message(dest, &msg).await;
    }

    /// Handles a PDU transmission from a UE
    async fn handle_pdu_transmission(
        &mut self,
        sti: u64,
        source: SocketAddr,
        pdu: &RlsPduTransmission,
    ) {
        self.settle_returned_ue(sti, pdu);

        // Get UE ID from STI
        let ue_id = match self.sti_to_ue_id.get(&sti) {
            Some(&id) => id,
            None => {
                warn!("PDU from unknown STI {}", sti);
                return;
            }
        };

        // Update UE address if changed
        self.ue_addresses.insert(ue_id, source);

        let on_ccch = RrcChannel::from_u32(pdu.payload).is_some_and(|c| c.is_ul_ccch());
        if pdu.pdu_type == PduType::Rrc && on_ccch {
            // The UE starts a connection or establishes it again: what its old
            // SRB1 had not delivered is not awaited any more (#925).
            if let Some(sender) = self.srb_senders.get_mut(&ue_id) {
                sender.discard();
            }
        }
        if let (PduType::Rrc, Some(at)) = (pdu.pdu_type, pdu.srb) {
            self.receive_srb_message(ue_id, source, at, pdu).await;
            return;
        }

        // Queue acknowledgment if PDU ID is non-zero
        if pdu.pdu_id != 0 {
            self.pending_acks.entry(ue_id).or_default().push(pdu.pdu_id);
        }

        match pdu.pdu_type {
            PduType::Rrc => {
                self.handle_uplink_rrc(ue_id, pdu);
            }
            PduType::Data => {
                self.handle_uplink_data(ue_id, pdu).await;
            }
            PduType::Reserved => {
                warn!("Received reserved PDU type from UE[{}]", ue_id);
            }
        }
    }

    /// A numbered UL-DCCH message (#925): acknowledged at once, and handed to RRC
    /// with those that waited for it.
    async fn receive_srb_message(
        &mut self,
        ue_id: i32,
        source: SocketAddr,
        at: SrbSequence,
        pdu: &RlsPduTransmission,
    ) {
        let receiver = self.srb_receivers.entry(ue_id).or_default();
        let SrbReceived::Accepted(messages) = receiver.receive(at, pdu.clone()) else {
            warn!("UE[{ue_id}]: too many DCCH messages wait for an earlier one; not kept");
            return;
        };
        let ack = RlsPduTransmissionAck::with_pdu_ids(self.sti, vec![pdu.pdu_id]);
        self.send_rls_message(source, &RlsProtocolMessage::PduTransmissionAck(ack))
            .await;
        for message in messages {
            self.handle_uplink_rrc(ue_id, &message);
        }
    }

    /// Repeats the DL-DCCH messages that are not acknowledged in time (#925). A
    /// UE that does not answer at all is found by its missing heartbeats.
    async fn poll_srb_senders(&mut self) {
        let now = Instant::now();
        let mut repeat = Vec::new();
        for (ue_id, sender) in &mut self.srb_senders {
            let dest = self.ue_addresses.get(ue_id);
            let round_trip = dest.map_or(Duration::ZERO, |dest| self.space.round_trip(dest));
            match sender.poll(now, round_trip) {
                SrbPoll::Repeat(messages) => {
                    if let Some(&dest) = dest {
                        repeat.extend(messages.into_iter().map(|m| (dest, m)));
                    }
                }
                SrbPoll::Failed(lost) => {
                    warn!("UE[{ue_id}] acknowledges no DL-DCCH message; {lost} given up");
                }
            }
        }
        for (dest, message) in repeat {
            debug!("DL-DCCH message {} sent again", message.pdu_id);
            self.send_rls_message(dest, &RlsProtocolMessage::PduTransmission(message))
                .await;
        }
    }

    /// Forgets the DCCH sequences of UE `ue_id`.
    fn forget_srb_link(&mut self, ue_id: i32) {
        self.srb_senders.remove(&ue_id);
        self.srb_receivers.remove(&ue_id);
    }

    /// The first uplink of a UE that is back under its old id says whether it still
    /// has the connection it had (#915).
    ///
    /// On a dedicated channel it does, and the RRC task ends the guard. A heartbeat
    /// does not say so: a UE that went to RRC_IDLE meanwhile sends those too, and the
    /// guard must still release its old context. On UL-CCCH the UE sets up,
    /// re-establishes or resumes, which RRC answers under an id without a context, so
    /// the UE goes on under the tracker's new id.
    fn settle_returned_ue(&mut self, sti: u64, pdu: &RlsPduTransmission) {
        let on_ccch = match pdu.pdu_type {
            PduType::Data => false,
            PduType::Rrc => match RrcChannel::from_u32(pdu.payload) {
                Some(channel) if channel.is_ul_ccch() => true,
                Some(channel) if channel.is_ul_dcch() => false,
                _ => return,
            },
            PduType::Reserved => return,
        };
        let Some(tracker_id) = self.returned_ues.remove(&sti) else {
            return;
        };
        let old_id = self.external_ue_id(tracker_id);
        if !on_ccch {
            self.to_rrc
                .send(RrcMessage::SignalRestored { ue_id: old_id });
            return;
        }
        self.ue_alias.remove(&tracker_id);
        self.leave_old_id(sti, old_id, tracker_id);
    }

    /// The UE with `sti` goes on as `new_id`. Nothing that RLS holds for `old_id` is its
    /// any more, except the DRB entities, which end with `ReleaseUeDrbs`.
    fn leave_old_id(&mut self, sti: u64, old_id: i32, new_id: i32) {
        info!("UE[{old_id}] starts anew, as UE[{new_id}]");
        self.sti_to_ue_id.insert(sti, new_id);
        self.ue_addresses.remove(&old_id);
        self.pending_acks.remove(&old_id);
        self.forget_srb_link(old_id);
        self.ue_grant_ceiling.remove(&old_id);
        self.task_base.ue_distances.remove(old_id);
        self.to_rrc
            .send(RrcMessage::SignalDetected { ue_id: new_id });
    }

    /// `RlsMessage::UeStartsAnew` (#916).
    fn ue_starts_anew(&mut self, old_id: i32, rrc_channel: RrcChannel, data: OctetString) {
        let sti = self
            .sti_to_ue_id
            .iter()
            .find(|(_, id)| **id == old_id)
            .map(|(sti, _)| *sti);
        let address = self.ue_addresses.get(&old_id).copied();
        let (Some(sti), Some(address)) = (sti, address) else {
            debug!("UE[{old_id}] is gone; its new connection is not started");
            return;
        };
        let Some(new_id) = self.cell_tracker.renumber_ue(sti).map(|id| id as i32) else {
            debug!("UE[{old_id}] is not tracked; its new connection is not started");
            return;
        };
        self.ue_alias.retain(|_, id| *id != old_id);
        self.returned_ues.remove(&sti);
        self.leave_old_id(sti, old_id, new_id);
        self.ue_addresses.insert(new_id, address);
        self.to_rrc.send(RrcMessage::UplinkRrc {
            ue_id: new_id,
            rrc_channel,
            data,
            c_rnti: None,
        });
    }

    /// `RlsMessage::ForgetLostUe`: UE `ue_id` is not awaited any more.
    fn forget_lost_ue(&mut self, ue_id: i32) {
        let before = self.lost_ues.len();
        self.lost_ues.retain(|_, id| *id != ue_id);
        if self.lost_ues.len() < before {
            // Kept for its return (see `handle_tracker_ue_lost`).
            self.ue_grant_ceiling.remove(&ue_id);
        }
    }

    /// Handles uplink RRC message from UE
    fn handle_uplink_rrc(&mut self, ue_id: i32, pdu: &RlsPduTransmission) {
        let channel = match RrcChannel::from_u32(pdu.payload) {
            Some(ch) => ch,
            None => {
                warn!("Invalid RRC channel {} from UE[{}]", pdu.payload, ue_id);
                return;
            }
        };

        debug!(
            "Uplink RRC: ue_id={}, channel={:?}, len={}",
            ue_id,
            channel,
            pdu.pdu.len()
        );

        if channel == RrcChannel::UlDcch {
            if let Some(change) = self.key_changes.get_mut(&ue_id) {
                change.completed = true;
            }
        }

        // Forward to RRC task
        let data = OctetString::from_slice(&pdu.pdu);
        let msg = RrcMessage::UplinkRrc {
            ue_id,
            rrc_channel: channel,
            data,
            c_rnti: pdu.c_rnti,
        };

        self.to_rrc.send(msg);
    }

    /// Handles uplink user plane data from UE.
    ///
    /// The raw bytes arriving over RLS are an RLC PDU (UM, SN12).  They are
    /// fed into the per-bearer RLC entity for reassembly; only complete SDUs are
    /// forwarded to the GTP task.
    async fn handle_uplink_data(&mut self, ue_id: i32, pdu: &RlsPduTransmission) {
        if let Some(change) = self.key_changes.get_mut(&ue_id).filter(|c| c.completed) {
            if change.pdus.len() < INACTIVE_UE_PACKETS {
                change.pdus.push(pdu.clone());
            } else {
                debug!("UE[{ue_id}]: too much uplink waits for its new key; PDU dropped");
            }
            return;
        }
        // `payload` is the DRB identity the UE transmitted on (see `send_rlc_pdu` for
        // the downlink half), so it keys the entity maps. Without `sdap-dataplane`
        // that number IS the PSI, which is what this line meant before issue #44.
        let drb_id = pdu.payload as i32;
        if self.is_released(ue_id, drb_id) {
            return;
        }
        // The PDU session the bearer belongs to, which is what GTP-U needs: the N3
        // tunnel is per session, and the radio bearer is not.
        let psi = self.psi_for_drb(ue_id, drb_id);

        // DEBUG, not TRACE like the other per-packet lines (#602): it is the
        // evidence two demo checks assert at the gNB's debug filter, nextgsim's
        // scripts/demo/d446a-check.sh (the uplink burst, before lb-1) and
        // nextgcore's deploy/eks/overlays/demo-d446a-agent-conflict/scenario.sh.
        debug!(
            "Uplink data (RLC): ue_id={}, drb_id={}, psi={}, len={}",
            ue_id,
            drb_id,
            psi,
            pdu.pdu.len()
        );

        // Count the octets on the wire, not the reassembled SDU: the load being
        // measured is radio occupancy, which the RLC header and a discarded
        // duplicate both consume (issue #18).
        self.load_window_octets += pdu.pdu.len() as u64;

        // Feed the RLC PDU into the entity and collect any reassembled SDUs,
        // releasing the mutable borrow before the async send below.
        let reassembled_sdus = {
            let rlc = self.rlc_entity_for(ue_id, drb_id, psi);
            rlc.receive_pdu(&pdu.pdu);
            let mut sdus = Vec::new();
            while let Some(sdu) = rlc.poll_reassembled() {
                sdus.push(sdu);
            }
            sdus
        };

        // An AM bearer answers a poll (or a detected gap) with a STATUS report
        // (TS 38.322 §5.3.4); without this the peer's ARQ never learns anything
        // and its t-PollRetransmit fires forever.
        self.send_pending_am_pdus(ue_id, drb_id).await;

        // PDCP receive (issue #33): what RLC reassembled is a PDCP PDU, so it goes
        // through the reordering entity and only in-order SDUs reach GTP-U. Without
        // the feature the reassembled bytes go straight up, as before.
        #[cfg(feature = "drb-pdcp")]
        let to_gtp: Vec<Vec<u8>> = {
            let now_ms = self.pdcp_now_ms();
            let pdcp = self.pdcp_entity_for(ue_id, drb_id);
            let mut delivered = Vec::new();
            for sdu in reassembled_sdus {
                match pdcp.receive_pdu(&sdu, now_ms) {
                    Ok(sdus) => delivered.extend(sdus),
                    Err(e) => {
                        debug!("PDCP discarded an uplink PDU on ue {ue_id} DRB {drb_id}: {e:?}")
                    }
                }
            }
            delivered.extend(pdcp.poll_t_reordering(now_ms));
            delivered
        };
        #[cfg(not(feature = "drb-pdcp"))]
        let to_gtp: Vec<Vec<u8>> = reassembled_sdus;

        for sdu in to_gtp {
            // SDAP receive (TS 37.324 §5.2.2, issue #44): with the feature the UE
            // prepends a one-octet UL header, and it MUST be stripped here. GTP-U
            // encapsulates what it is handed verbatim, so leaving the octet on would
            // send the UPF an IP packet whose first byte is an SDAP header -- a
            // corrupt version/IHL nibble, which is a silent black hole rather than a
            // failure. The UL QFI goes with the SDU: TS 38.415 §5.5.3.3 has the gNB
            // name the packet's QoS flow in the uplink PDU Session Container (#870).
            #[cfg(feature = "sdap-dataplane")]
            let (qfi, sdu) = match nextgsim_pdcp::sdap::decode_ul_pdu(&sdu) {
                Ok((qfi, payload)) => {
                    debug!("SDAP UL: ue_id={ue_id}, drb_id={drb_id}, qfi={qfi}");
                    (Some(qfi), payload.to_vec())
                }
                Err(e) => {
                    // A malformed header means the peer is not speaking this sublayer
                    // (a UE built without the feature) or sent a Control PDU, which
                    // carries no user data at all. Dropped rather than forwarded,
                    // because the alternative is handing the UPF the header octet.
                    warn!("Dropped an uplink SDU with an undecodable SDAP header: {e}");
                    continue;
                }
            };

            #[cfg(not(feature = "sdap-dataplane"))]
            let qfi = None;

            trace!(
                "DRB SDU for GTP: ue_id={}, psi={}, len={}",
                ue_id,
                psi,
                sdu.len()
            );
            let data = OctetString::from_slice(&sdu);
            let msg = GtpMessage::DataPduDelivery {
                ue_id,
                psi,
                qfi,
                pdu: data,
            };
            self.to_gtp.offer(msg);
        }
    }

    /// Handles PDU transmission acknowledgment
    fn handle_pdu_ack(&mut self, ack: &RlsPduTransmissionAck) {
        debug!("PDU ack received: {} PDUs acknowledged", ack.pdu_ids.len());
        // An ack carries the UE's STI, and PDU identifiers are unique in this gNB
        if let Some(sender) = self
            .sti_to_ue_id
            .get(&ack.sti)
            .and_then(|ue_id| self.srb_senders.get_mut(ue_id))
        {
            sender.acknowledge(&ack.pdu_ids);
        }
    }

    /// Handles downlink RRC message from RRC task
    async fn handle_downlink_rrc(
        &mut self,
        ue_id: i32,
        rrc_channel: RrcChannel,
        pdu_id: u32,
        data: OctetString,
    ) {
        let dest = match self.ue_addresses.get(&ue_id) {
            Some(&addr) => addr,
            None => {
                warn!("Downlink RRC for unknown UE[{}]", ue_id);
                return;
            }
        };

        debug!(
            "Downlink RRC: ue_id={}, channel={:?}, pdu_id={}, len={}",
            ue_id,
            rrc_channel,
            pdu_id,
            data.len()
        );

        let mut pdu = RlsPduTransmission {
            sti: self.sti,
            pdu_type: PduType::Rrc,
            pdu_id,
            payload: rrc_channel as u32,
            pdu: Bytes::copy_from_slice(data.data()),
            c_rnti: None,
            srb: None,
        };
        let sender = self.srb_senders.entry(ue_id).or_default();
        match rrc_channel {
            _ if rrc_channel.is_dl_dcch() && pdu_id != 0 => {
                sender.send(&mut pdu, Instant::now());
            }
            // The RRCSetup or RRCReject of a new connection
            RrcChannel::DlCcch => sender.discard(),
            _ => {}
        }

        let msg = RlsProtocolMessage::PduTransmission(pdu);
        self.send_rls_message(dest, &msg).await;
    }

    /// Broadcasts an RRC PDU on a downlink common channel to every UE the cell
    /// has discovered (TS 38.331 §5.3.2.2 for PCCH paging).
    ///
    /// The real air interface has one transmission that every camped UE can
    /// receive; RLS is a unicast UDP transport, so the cell-wide broadcast is
    /// simulated by sending the same PDU to each discovered UE address. Distinct
    /// addresses are sent to once even when several UE IDs share one (a single
    /// `nr-ue` process holding several UEs), because the receiving RLS layer
    /// dispatches on the cell, not on the UE ID.
    ///
    /// Delivery is best-effort and unacknowledged, matching PCCH: there is no
    /// per-UE ack, no retransmission and no queueing for a UE that is not
    /// currently discovered.
    async fn handle_broadcast_rrc(
        &mut self,
        rrc_channel: RrcChannel,
        pdu_id: u32,
        data: OctetString,
    ) {
        if !rrc_channel.is_downlink() {
            warn!("Refusing to broadcast on uplink channel {rrc_channel:?}");
            return;
        }

        let mut destinations: Vec<SocketAddr> = self.ue_addresses.values().copied().collect();
        destinations.sort_unstable();
        destinations.dedup();

        if destinations.is_empty() {
            debug!(
                "Broadcast RRC on {:?} dropped: no UE discovered on this cell",
                rrc_channel
            );
            return;
        }

        trace!(
            "Broadcast RRC: channel={:?}, pdu_id={}, len={}, destinations={}",
            rrc_channel,
            pdu_id,
            data.len(),
            destinations.len()
        );

        let pdu = RlsPduTransmission {
            sti: self.sti,
            pdu_type: PduType::Rrc,
            pdu_id,
            payload: rrc_channel as u32,
            pdu: Bytes::copy_from_slice(data.data()),
            c_rnti: None,
            srb: None,
        };
        let msg = RlsProtocolMessage::PduTransmission(pdu);

        for dest in destinations {
            self.send_rls_message(dest, &msg).await;
        }
    }

    /// Handles downlink user plane data from GTP task.
    ///
    /// The SDU from GTP is submitted to the PDCP and RLC entities of the bearer
    /// `drb_id` names (UM, SN12). One or more RLC PDUs are then built and sent over
    /// RLS to the UE. The MAC grant size comes from [`Self::mac_grant_for`]: a
    /// 1500-byte MTU for an unrestricted UE, so typical IP packets fit in a single
    /// PDU, and the narrower capability-derived ceiling for a RedCap UE.
    ///
    /// Takes BOTH `psi` and `drb_id` because they answer different questions and are
    /// only the same number without `sdap-dataplane`: `drb_id` selects the entities and
    /// goes on the wire, while `psi` is what the RLC mode is configured per
    /// (`rlc_am_psis`) and what an uplink SDU on this bearer will need to reach its
    /// GTP-U tunnel. Dropping `psi` would silently move every AM bearer to UM.
    async fn handle_downlink_data(&mut self, ue_id: i32, psi: i32, drb_id: i32, data: OctetString) {
        if let Some(waiting) = self.inactive_ues.get_mut(&ue_id) {
            if waiting.len() >= INACTIVE_UE_PACKETS {
                debug!("UE[{ue_id}] is in RRC_INACTIVE: too much waits; packet dropped");
                self.task_base.user_plane_drops.add_downlink(1);
                return;
            }
            waiting.push_back(WaitingPacket { psi, drb_id, data });
            if waiting.len() == 1 {
                self.to_rrc.send(RrcMessage::DownlinkDataWaiting { ue_id });
            }
            return;
        }
        if self.is_released(ue_id, drb_id) {
            return;
        }
        if self.frozen_drbs.contains(&(ue_id, drb_id)) {
            debug!("UE[{ue_id}] has gone to another gNB: packet of DRB {drb_id} dropped");
            self.task_base.user_plane_drops.add_downlink(1);
            return;
        }
        let dest = match self.ue_addresses.get(&ue_id) {
            Some(&addr) => addr,
            None => {
                warn!("Downlink data for unknown UE[{}]", ue_id);
                return;
            }
        };

        trace!(
            "Downlink data (RLC): ue_id={}, psi={}, drb_id={}, len={}",
            ue_id,
            psi,
            drb_id,
            data.len()
        );

        // Submit SDU to RLC and collect all resulting PDUs before releasing
        // the mutable borrow so that self.sti and self.socket are accessible
        // again for transmission.
        let rlc_pdus = {
            // PDCP first (issue #33): the GTP-delivered SDU gets a PDCP header, an
            // SN and a discardTimer, and it is the PDCP PDU that RLC segments. With
            // `sdap-dataplane` that SDU already carries its SDAP header, which GTP
            // prepended -- SDAP is above PDCP (TS 37.324 §4.2), so the header is
            // inside what PDCP protects and what RLC segments.
            #[cfg(feature = "drb-pdcp")]
            let to_rlc: Vec<Vec<u8>> = {
                let now_ms = self.pdcp_now_ms();
                let pdcp = self.pdcp_entity_for(ue_id, drb_id);
                pdcp.submit_sdu(data.data(), now_ms);
                pdcp.take_transmittable(now_ms)
            };
            #[cfg(not(feature = "drb-pdcp"))]
            let to_rlc: Vec<Vec<u8>> = vec![data.data().to_vec()];

            // Resolved before the entity is borrowed mutably, and per UE rather than
            // from the constant: this is the point at which issue #57's ceiling becomes
            // enforcement instead of a stored number.
            let grant = self.mac_grant_for(ue_id);
            let rlc = self.rlc_entity_for(ue_id, drb_id, psi);
            for sdu in to_rlc {
                rlc.submit_sdu(sdu);
            }
            let mut pdus = Vec::new();
            while let Some(rlc_pdu) = rlc.build_pdu(grant) {
                pdus.push(rlc_pdu);
            }
            pdus
        };

        let sti = self.sti;
        for rlc_pdu in rlc_pdus {
            // Downlink half of the cell-load measurement (#455), in the same unit
            // as the uplink half in `handle_uplink_data`: RLC PDU octets including
            // the header, counted per PDU so a segmented SDU counts as the PDUs
            // the radio carries rather than as the SDU GTP delivered.
            self.load_window_octets += rlc_pdu.len() as u64;
            let transmission = RlsPduTransmission {
                sti,
                pdu_type: PduType::Data,
                pdu_id: 0, // Data PDUs don't require RLS acknowledgment
                // The DRB identity, matching `send_rlc_pdu`: this is what the UE keys
                // its own entity maps on, so the two ends have to name the same thing.
                payload: drb_id as u32,
                pdu: Bytes::from(rlc_pdu),
                c_rnti: None,
                srb: None,
            };
            let msg = RlsProtocolMessage::PduTransmission(transmission);
            // D441A (#465): through the cell's capacity-C FIFO instead of
            // straight to the socket, charged the RLC PDU's octets.
            #[cfg(feature = "demo-d441a-congestion-loop")]
            if let Some(cell) = &mut self.congestion {
                let octets = match &msg {
                    RlsProtocolMessage::PduTransmission(t) => t.pdu.len(),
                    _ => 0,
                };
                if !cell.queue.enqueue(dest, codec::encode(&msg), octets) {
                    debug!(
                        "[demo:d441a-congestion-loop] downlink queue full: dropped a {octets}-octet PDU for UE[{ue_id}]"
                    );
                }
                continue;
            }
            self.send_rls_message(dest, &msg).await;
        }
    }

    /// `RlsMessage::UeInactivity`: the downlink of a UE in RRC_INACTIVE waits until the UE
    /// is back (#929).
    async fn handle_ue_inactivity(&mut self, ue_id: i32, inactive: bool) {
        if inactive {
            self.inactive_ues.entry(ue_id).or_default();
            return;
        }
        for packet in self.inactive_ues.remove(&ue_id).unwrap_or_default() {
            self.handle_downlink_data(ue_id, packet.psi, packet.drb_id, packet.data)
                .await;
        }
    }

    /// Holds the user data of a UE while its key changes, and lets it go after that.
    async fn handle_ue_key_change(&mut self, ue_id: i32, runs: bool) {
        if runs {
            self.key_changes.insert(ue_id, WaitingUplink::default());
            self.handle_ue_inactivity(ue_id, true).await;
            return;
        }
        let Some(change) = self.key_changes.remove(&ue_id) else {
            return;
        };
        for pdu in change.pdus {
            self.handle_uplink_data(ue_id, &pdu).await;
        }
        self.handle_ue_inactivity(ue_id, false).await;
    }

    /// Sends an RLS message to a destination
    async fn send_rls_message(&mut self, dest: SocketAddr, msg: &RlsProtocolMessage) {
        self.transmit(dest, codec::encode(msg)).await;
    }

    /// Sends an encoded RLS message to `dest`, which gets it after the delay of the
    /// link to the satellite if the cell is on one (#1066).
    async fn transmit(&mut self, dest: SocketAddr, encoded: Bytes) {
        if let Some(encoded) = self.space.take_downlink(dest, encoded, Instant::now()) {
            self.write_socket(dest, &encoded).await;
        }
    }

    async fn write_socket(&self, dest: SocketAddr, encoded: &[u8]) {
        let Some(socket) = &self.socket else {
            error!("Cannot send RLS message: socket not initialized");
            return;
        };
        if let Err(e) = socket.send_to(encoded, dest).await {
            error!("Failed to send RLS message to {}: {}", dest, e);
        }
    }

    /// Demo D441A (#465): install the capacity-C queue and its window, feeding
    /// `exporter`. Called at start-up when the demo is active, and by tests.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    pub(crate) fn enable_congestion(
        &mut self,
        exporter: Option<mpsc::Sender<crate::congestion::WindowSample>>,
    ) {
        // Never a rate-0 queue: a caller that skipped startup's checks gets no
        // queue rather than one that blackholes the downlink.
        if let Err(e) = crate::congestion::validate_config(&self.task_base.config) {
            error!("[demo:d441a-congestion-loop] RLS: no downlink queue: {e}");
            return;
        }
        let cell = crate::congestion::CellState::new(&self.task_base.config, exporter);
        info!(
            "[demo:d441a-congestion-loop] RLS: downlink served through one FIFO at C={} Mbps \
             (limit {} octets, window {} ms)",
            self.task_base
                .config
                .congestion_export
                .cell_capacity_mbps
                .unwrap_or(0.0),
            self.task_base.config.congestion_export.queue_limit_bytes,
            cell.window.as_millis()
        );
        self.congestion = Some(cell);
    }

    /// Demo D441A (#465): the gate. With D441A active in `demo`, install the
    /// queue, feed it to the exporter startup built ([`crate::congestion::take_prepared`])
    /// and return the 1 ms drain tick; otherwise change nothing and return
    /// `None`, so the downlink goes straight to the socket.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    pub(crate) fn congestion_setup(
        &mut self,
        demo: Option<&nextgsim_demo::DemoRuntime>,
    ) -> Option<tokio::time::Interval> {
        if !crate::congestion::active_in(demo) {
            return None;
        }
        let exporter = match crate::congestion::take_prepared() {
            Some(ex) => Some(crate::congestion::exporter::spawn(ex)),
            None => {
                error!(
                    "[demo:d441a-congestion-loop] RLS: no exporter was prepared at startup; the \
                     queue runs but nothing is exported"
                );
                None
            }
        };
        self.enable_congestion(exporter);
        self.congestion.as_ref()?;
        let mut t = interval(Duration::from_millis(1));
        t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        Some(t)
    }

    /// Demo D441A (#465): send what the token bucket allows now, and close the
    /// measurement window when it is due.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    async fn on_congestion_tick(&mut self) {
        let now = Instant::now();
        let connected_ues = self.ue_addresses.len() as u32;
        let Some(cell) = &mut self.congestion else {
            return;
        };
        let out = cell.queue.drain(now);
        let sample = cell.close_window(now, connected_ues);
        if let (Some(sample), Some(tx)) = (sample, &cell.exporter) {
            if tx.try_send(sample).is_err() {
                debug!("[demo:d441a-congestion-loop] exporter busy: a window was not exported");
            }
        }
        for (dest, encoded) in out {
            self.transmit(dest, encoded).await;
        }
    }

    /// Sends pending acknowledgments to UEs
    async fn send_pending_acks(&mut self) {
        let pending = std::mem::take(&mut self.pending_acks);

        for (ue_id, pdu_ids) in pending {
            if pdu_ids.is_empty() {
                continue;
            }

            let dest = match self.ue_addresses.get(&ue_id) {
                Some(&addr) => addr,
                None => continue,
            };

            let ack = RlsPduTransmissionAck::with_pdu_ids(self.sti, pdu_ids);
            let msg = RlsProtocolMessage::PduTransmissionAck(ack);
            self.send_rls_message(dest, &msg).await;
        }
    }

    /// The id the upper tasks know tracker UE `tracker_id` by (#324).
    fn external_ue_id(&self, tracker_id: i32) -> i32 {
        self.ue_alias
            .get(&tracker_id)
            .copied()
            .unwrap_or(tracker_id)
    }

    /// `RlsMessage::RebindUe` (#324): the UE known here as `from` is the one a
    /// handover-in admitted as `to`. Its address, STI mapping, pending
    /// acknowledgements, grant ceiling and any L2 entities move to `to`, and the
    /// tracker id is aliased, so a later loss is reported as `to` as well.
    fn rebind_ue(&mut self, from: i32, to: i32) {
        if from == to {
            return;
        }
        let tracker = self
            .ue_alias
            .iter()
            .find(|(_, ext)| **ext == from)
            .map(|(t, _)| *t)
            .unwrap_or(from);
        // A re-establishment can rebind to an id whose old incarnation is still
        // tracked (heard under a new RLS id before the old one timed out). That
        // tracker, and the STIs that named the old incarnation, no longer stand
        // for the UE: retire the tracker so its loss is not reported as the
        // UE's, and drop the old STI mappings (the new one is remapped below).
        let old_tracker = self
            .ue_alias
            .iter()
            .find(|(_, ext)| **ext == to)
            .map(|(t, _)| *t)
            .or_else(|| (self.cell_tracker.get_ue(to as u32).is_some()).then_some(to));
        if let Some(old) = old_tracker.filter(|old| *old != tracker) {
            self.ue_alias.remove(&old);
            self.returned_ues.retain(|_, id| *id != old);
            self.retired_trackers.insert(old);
        }
        self.sti_to_ue_id.retain(|_, id| *id != to);
        self.lost_ues.retain(|_, id| *id != to);
        self.ue_alias.insert(tracker, to);
        if let Some(addr) = self.ue_addresses.remove(&from) {
            self.ue_addresses.insert(to, addr);
        }
        for id in self.sti_to_ue_id.values_mut() {
            if *id == from {
                *id = to;
            }
        }
        self.forget_srb_link(to);
        if let Some(sender) = self.srb_senders.remove(&from) {
            self.srb_senders.insert(to, sender);
        }
        if let Some(receiver) = self.srb_receivers.remove(&from) {
            self.srb_receivers.insert(to, receiver);
        }
        if let Some(acks) = self.pending_acks.remove(&from) {
            self.pending_acks.insert(to, acks);
        }
        if let Some(c) = self.ue_grant_ceiling.remove(&from) {
            self.ue_grant_ceiling.insert(to, c);
        }
        let moved: Vec<(i32, i32)> = self
            .rlc_entities
            .keys()
            .filter(|(u, _)| *u == from)
            .copied()
            .collect();
        for key in moved {
            if let Some(e) = self.rlc_entities.remove(&key) {
                self.rlc_entities.insert((to, key.1), e);
            }
        }
        #[cfg(feature = "drb-pdcp")]
        {
            let moved: Vec<(i32, i32)> = self
                .pdcp_entities
                .keys()
                .filter(|(u, _)| *u == from)
                .copied()
                .collect();
            for key in moved {
                if let Some(e) = self.pdcp_entities.remove(&key) {
                    self.pdcp_entities.insert((to, key.1), e);
                }
            }
        }
        self.drb_to_psi.retain(|(u, _), _| *u != from);
        self.released_drbs.retain(|(u, _)| *u != from);
        self.frozen_drbs.retain(|(u, _)| *u != from);
        self.forget_in_nwdaf(from);
        self.to_rrc.send(RrcMessage::UeRebound { from });
        info!("UE[{from}] is the handover arrival UE[{to}]: rebound");
    }

    /// Checks for lost UEs and handles cleanup
    async fn check_lost_ues(&mut self) {
        let events = self.cell_tracker.check_lost_ues();

        for event in events {
            if let GnbTrackerEvent::UeLost { ue_id } = event {
                self.handle_tracker_ue_lost(ue_id);
            }
        }
    }

    /// The tracker lost UE `ue_id` (heartbeat timeout): drop what RLS holds for
    /// the UE it stands for. A retired tracker, a rebound UE's stale
    /// incarnation, stands for nobody.
    fn handle_tracker_ue_lost(&mut self, ue_id: u32) {
        if self.retired_trackers.remove(&(ue_id as i32)) {
            debug!("Tracker UE[{ue_id}] lost: a stale incarnation of a rebound UE, not reported");
            return;
        }
        let ue_id_i32 = self.external_ue_id(ue_id as i32);
        self.ue_alias.remove(&(ue_id as i32));
        info!("UE[{}] lost due to heartbeat timeout", ue_id_i32);

        self.ue_addresses.remove(&ue_id_i32);
        self.pending_acks.remove(&ue_id_i32);
        self.forget_srb_link(ue_id_i32);
        self.task_base.ue_distances.remove(ue_id_i32);
        self.forget_in_nwdaf(ue_id_i32);
        // Find and remove STI mapping
        let sti_to_remove: Vec<u64> = self
            .sti_to_ue_id
            .iter()
            .filter(|(_, &id)| id == ue_id_i32)
            .map(|(&sti, _)| sti)
            .collect();

        // A capability-derived ceiling belongs to the UE, not to the id. It stays for
        // the UE's return and goes with `lost_ues`: left behind, it would narrow the
        // grants of whichever UE is allocated this id next -- which may not be RedCap
        // at all.
        if sti_to_remove.is_empty() {
            self.ue_grant_ceiling.remove(&ue_id_i32);
        }
        for sti in sti_to_remove {
            self.sti_to_ue_id.remove(&sti);
            self.returned_ues.remove(&sti);
            self.lost_ues.insert(sti, ue_id_i32);
        }

        // RRC knows whether the UE has a connection here, and guards it (#915).
        self.to_rrc
            .send(RrcMessage::SignalLost { ue_id: ue_id_i32 });
    }

    /// Receives data from the UDP socket
    #[allow(dead_code)]
    async fn receive_udp(&self) -> Option<(OctetString, SocketAddr)> {
        let socket = self.socket.as_ref()?;
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];

        match socket.recv_from(&mut buf).await {
            Ok((len, addr)) => {
                buf.truncate(len);
                Some((OctetString::from_slice(&buf), addr))
            }
            Err(e) => {
                error!("UDP receive error: {}", e);
                None
            }
        }
    }
}

/// Waits until `due`, or forever when nothing is due.
async fn until(due: Option<Instant>) {
    match due {
        Some(due) => tokio::time::sleep_until(due.into()).await,
        None => std::future::pending().await,
    }
}

/// Wait for `timer`'s next tick, or forever when there is none.
async fn maybe_tick(timer: Option<&mut tokio::time::Interval>) {
    match timer {
        Some(t) => {
            t.tick().await;
        }
        None => std::future::pending().await,
    }
}

#[async_trait::async_trait]
impl Task for RlsTask {
    type Message = RlsMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("RLS task starting");

        // Initialize UDP socket
        if let Err(e) = self.init_socket().await {
            self.task_base.task_failures.report(TaskFailure::NotStarted(
                TaskId::Rls,
                format!("cannot bind the RLS socket to {}: {e}", self.bind_address),
            ));
            return;
        }

        let Some(socket) = self.socket.clone() else {
            return;
        };

        info!("RLS task started on {}", self.bind_address);

        let mut heartbeat_timer = interval(Duration::from_millis(HEARTBEAT_CHECK_INTERVAL_MS));
        // `interval` fires its first tick immediately, and at start-up there is
        // nothing for it to do: no UE is known, no ack is pending and no RLC
        // entity exists. Consuming it here also makes the periodic work land at
        // predictable multiples of the period — otherwise the immediate tick
        // races the first received packet, so whether periodic work runs before
        // or after it is chance.
        heartbeat_timer.tick().await;
        let mut srb_timer = interval(SRB_POLL_INTERVAL);
        srb_timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        // Demo D441A (#465): the capacity-C queue is drained on a 1 ms tick, and
        // only exists while the demo is active. Otherwise this branch never fires.
        #[cfg(feature = "demo-d441a-congestion-loop")]
        let mut congestion_tick = self.congestion_setup(nextgsim_demo::installed());
        #[cfg(not(feature = "demo-d441a-congestion-loop"))]
        let mut congestion_tick: Option<tokio::time::Interval> = None;

        loop {
            tokio::select! {
                // Demo D441A's queue drain and window (#465).
                _ = maybe_tick(congestion_tick.as_mut()) => {
                    #[cfg(feature = "demo-d441a-congestion-loop")]
                    self.on_congestion_tick().await;
                }

                // Handle messages from other tasks
                Some(msg) = rx.recv() => {
                    match msg {
                        TaskMessage::Message(rls_msg) => {
                            match rls_msg {
                                RlsMessage::ReceiveRlsMessage { data, source } => {
                                    self.handle_receive_rls_message(data, source).await;
                                }
                                RlsMessage::DownlinkRrc { ue_id, rrc_channel, pdu_id, data } => {
                                    self.handle_downlink_rrc(ue_id, rrc_channel, pdu_id, data).await;
                                }
                                RlsMessage::BroadcastRrc { rrc_channel, pdu_id, data } => {
                                    self.handle_broadcast_rrc(rrc_channel, pdu_id, data).await;
                                }
                                RlsMessage::DownlinkData { ue_id, psi, drb_id, pdu } => {
                                    self.handle_downlink_data(ue_id, psi, drb_id, pdu).await;
                                }
                                #[cfg(feature = "up-security")]
                                RlsMessage::InstallDrbSecurity { ue_id, psi, drb_id, security, reestablish } => {
                                    // The PSI is recorded alongside the entity so an
                                    // uplink SDU on this bearer can find its GTP-U
                                    // tunnel even when the keys arrive before any
                                    // traffic does -- which is the normal order.
                                    self.drb_to_psi.insert((ue_id, drb_id), psi);
                                    self.install_drb_security(ue_id, drb_id, security.map(|b| *b), reestablish);
                                }
                                RlsMessage::ReestablishUeDrbs { ue_id } => {
                                    self.reestablish_drbs(ue_id, None);
                                }
                                RlsMessage::ReleaseUeDrbs { ue_id } => {
                                    self.release_ue_drbs(ue_id);
                                }
                                RlsMessage::UeInactivity { ue_id, inactive } => {
                                    self.handle_ue_inactivity(ue_id, inactive).await;
                                }
                                RlsMessage::UeKeyChange { ue_id, runs } => {
                                    self.handle_ue_key_change(ue_id, runs).await;
                                }
                                RlsMessage::ForgetLostUe { ue_id } => self.forget_lost_ue(ue_id),
                                RlsMessage::UeStartsAnew { ue_id, rrc_channel, pdu } => {
                                    self.ue_starts_anew(ue_id, rrc_channel, pdu);
                                }
                                RlsMessage::ReleaseSessionDrbs { ue_id, drb_ids } => {
                                    self.release_session_drbs(ue_id, &drb_ids);
                                }
                                RlsMessage::ReadDrbCounts { ue_id } => {
                                    let counts = self.drb_counts(ue_id);
                                    self.to_rrc.send(RrcMessage::DrbCounts { ue_id, counts });
                                }
                                RlsMessage::FreezeDrbs { ue_id } => self.freeze_drbs(ue_id),
                                RlsMessage::RegisterSessionDrbs { ue_id, psi, drb_ids } => {
                                    self.register_session_drbs(ue_id, psi, &drb_ids);
                                }
                                RlsMessage::SetUeGrantCeiling { ue_id, grant_octets } => {
                                    self.set_ue_grant_ceiling(ue_id, grant_octets);
                                }
                                RlsMessage::RebindUe { from, to } => self.rebind_ue(from, to),
                                RlsMessage::SetOffAir => {
                                    warn!("[demo:d446a-agent-conflict] RLS: off the air, UE heartbeats are no longer answered");
                                    self.off_air = true;
                                }
                                RlsMessage::SignalDetected { ue_id } => {
                                    debug!("Signal detected notification for UE[{}]", ue_id);
                                }
                                RlsMessage::SignalLost { ue_id } => {
                                    debug!("Signal lost notification for UE[{}]", ue_id);
                                    self.ue_addresses.remove(&ue_id);
                                }
                                RlsMessage::UplinkRrc { ue_id, rrc_channel, data } => {
                                    // Internal uplink RRC (forwarded from receive handler)
                                    let msg = RrcMessage::UplinkRrc { ue_id, rrc_channel, data, c_rnti: None };
                                    self.to_rrc.send(msg);
                                }
                                RlsMessage::UplinkData { ue_id, psi, pdu } => {
                                    // Internal uplink data (forwarded from receive handler)
                                    let msg = GtpMessage::DataPduDelivery { ue_id, psi, qfi: None, pdu };
                                    self.to_gtp.offer(msg);
                                }
                                RlsMessage::RadioLinkFailure { ue_id, cause } => {
                                    warn!("Radio link failure for UE[{}]: {:?}", ue_id, cause);
                                }
                                RlsMessage::TransmissionFailure { pdu_list } => {
                                    warn!("Transmission failure: {} PDUs failed", pdu_list.len());
                                }
                            }
                        }
                        TaskMessage::Shutdown => {
                            info!("RLS task received shutdown signal");
                            break;
                        }
                    }
                }

                // Signalling the RRC task had no room for (#868).
                () = self.to_rrc.deliver_next() => {}

                // Handle incoming UDP packets. While too much signalling waits for
                // the RRC task, they wait in the socket's own buffer.
                result = async {
                    let mut buf = vec![0u8; UDP_BUFFER_SIZE];
                    socket.recv_from(&mut buf).await.ok().map(|(len, addr)| {
                        buf.truncate(len);
                        (OctetString::from_slice(&buf), addr)
                    })
                }, if !self.to_rrc.is_full() => {
                    if let Some((data, source)) = result {
                        let data = self.space.take_uplink(source, data, Instant::now());
                        if let Some(data) = data {
                            self.handle_receive_rls_message(data, source).await;
                        }
                    }
                }

                // What has come all the way from the satellite (#1066), to the UEs and
                // from them. The latter waits for room as the socket does.
                () = until(self.space.next_downlink()) => {
                    while let Some((dest, data)) = self.space.arrived_downlink(Instant::now()) {
                        self.write_socket(dest, &data).await;
                    }
                }
                () = until(self.space.next_uplink()), if !self.to_rrc.is_full() => {
                    if let Some((source, data)) = self.space.arrived_uplink(Instant::now()) {
                        self.handle_receive_rls_message(data, source).await;
                    }
                }

                _ = srb_timer.tick() => self.poll_srb_senders().await,

                // Periodic heartbeat check and ack sending
                _ = heartbeat_timer.tick() => {
                    self.check_lost_ues().await;
                    self.send_pending_acks().await;
                    self.poll_rlc_timers().await;
                    #[cfg(feature = "drb-pdcp")]
                    self.poll_pdcp_timers();
                    // Cell load rides the same tick rather than owning a timer:
                    // it is a rate over the elapsed window, which is measured,
                    // so the period only sets the reporting granularity.
                    self.report_cell_load_to_nwdaf().await;
                }
            }
        }

        info!(
            "RLS task stopped with {} tracked UEs",
            self.cell_tracker.ue_count()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::Plmn;
    use nextgsim_rlc::SnSize;

    fn test_config() -> GnbConfig {
        GnbConfig {
            nci: 0x000000010,
            gnb_id_length: 32,
            plmn: Plmn::new(1, 1, false),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: "127.0.0.1".parse().unwrap(),
            ngap_ip: "127.0.0.1".parse().unwrap(),
            gtp_ip: "127.0.0.1".parse().unwrap(),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        }
    }

    #[test]
    fn test_rls_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let task = RlsTask::new(task_base);

        assert_eq!(task.sti, 0x000000010);
        assert!(task.ue_addresses.is_empty());
        assert!(task.sti_to_ue_id.is_empty());
    }

    #[test]
    fn test_rls_task_with_custom_address() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);

        let bind_addr: SocketAddr = "127.0.0.1:5000".parse().unwrap();
        let task = RlsTask::with_bind_address(task_base, bind_addr);

        assert_eq!(task.bind_address, bind_addr);
    }

    // ========================================================================
    // Broadcast fan-out (#35): PCCH reaches every discovered UE, once each
    // ========================================================================

    /// A cell-side RLS task bound to an ephemeral port, with a live socket.
    async fn broadcasting_task() -> RlsTask {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task =
            RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind address"));
        task.init_socket().await.expect("RLS socket");
        task
    }

    /// Receives one datagram (with a bounded wait so a missing broadcast fails
    /// the test instead of hanging) and returns the RRC channel and payload it
    /// carries.
    async fn recv_rrc_pdu(socket: &UdpSocket) -> Option<(RrcChannel, Vec<u8>)> {
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        let len = tokio::time::timeout(Duration::from_millis(500), socket.recv(&mut buf))
            .await
            .ok()?
            .ok()?;
        buf.truncate(len);
        match codec::decode(&Bytes::from(buf)).ok()? {
            RlsProtocolMessage::PduTransmission(pdu) => {
                Some((RrcChannel::from_u32(pdu.payload)?, pdu.pdu.to_vec()))
            }
            _ => None,
        }
    }

    #[tokio::test]
    async fn a_pcch_broadcast_reaches_every_discovered_ue() {
        let ue_a = UdpSocket::bind("127.0.0.1:0").await.expect("UE A socket");
        let ue_b = UdpSocket::bind("127.0.0.1:0").await.expect("UE B socket");

        let mut task = broadcasting_task().await;
        task.ue_addresses.insert(1, ue_a.local_addr().unwrap());
        task.ue_addresses.insert(2, ue_b.local_addr().unwrap());

        let payload = OctetString::from_slice(&[0x20, 0x00, 0x48]);
        task.handle_broadcast_rrc(RrcChannel::Pcch, 0, payload)
            .await;

        for (name, socket) in [("A", &ue_a), ("B", &ue_b)] {
            let (channel, data) = recv_rrc_pdu(socket)
                .await
                .unwrap_or_else(|| panic!("UE {name} received no broadcast"));
            assert_eq!(channel, RrcChannel::Pcch);
            assert_eq!(data, vec![0x20, 0x00, 0x48]);
        }
    }

    /// Two UE IDs behind one address (one `nr-ue` process holding several UEs)
    /// must get ONE transmission, not one per UE: the receiving RLS layer
    /// dispatches the PDU on the cell, so a duplicate would be processed twice
    /// and a UE paged twice would start two service requests.
    #[tokio::test]
    async fn ue_ids_sharing_an_address_receive_one_transmission() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let addr = ue.local_addr().unwrap();

        let mut task = broadcasting_task().await;
        task.ue_addresses.insert(1, addr);
        task.ue_addresses.insert(2, addr);

        task.handle_broadcast_rrc(RrcChannel::Pcch, 0, OctetString::from_slice(&[0x20]))
            .await;

        assert!(
            recv_rrc_pdu(&ue).await.is_some(),
            "the shared address must receive the broadcast"
        );
        assert!(
            recv_rrc_pdu(&ue).await.is_none(),
            "and must not receive it a second time"
        );
    }

    /// An uplink channel is not broadcastable; the guard exists so a wiring
    /// mistake is refused rather than transmitted.
    #[tokio::test]
    async fn a_broadcast_on_an_uplink_channel_is_refused() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");

        let mut task = broadcasting_task().await;
        task.ue_addresses.insert(1, ue.local_addr().unwrap());

        task.handle_broadcast_rrc(RrcChannel::UlDcch, 0, OctetString::from_slice(&[0x01]))
            .await;

        assert!(recv_rrc_pdu(&ue).await.is_none());
    }

    /// System information must survive the transport, not just the codec: the
    /// MIB and SIB1 are broadcast through the real RLS path and decoded on the
    /// far side, on the BCCH channels TS 38.331 §5.2.1 assigns them.
    #[tokio::test]
    async fn system_information_reaches_a_ue_over_the_rls_transport() {
        use crate::rrc::system_info::{encode_cell_mib, encode_cell_sib1};
        use nextgsim_rrc::procedures::system_information::{decode_mib, decode_sib1};

        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let config = test_config();
        let (nci, tac) = (config.nci, config.tac);
        let mib = encode_cell_mib().expect("MIB");
        let sib1 = encode_cell_sib1(&config).expect("SIB1");

        let mut task = broadcasting_task().await;
        task.ue_addresses.insert(1, ue.local_addr().unwrap());

        task.handle_broadcast_rrc(RrcChannel::BcchBch, 0, OctetString::from_slice(&mib))
            .await;
        task.handle_broadcast_rrc(RrcChannel::BcchDlSch, 0, OctetString::from_slice(&sib1))
            .await;

        let (mib_channel, mib_bytes) = recv_rrc_pdu(&ue).await.expect("the MIB must arrive");
        assert_eq!(mib_channel, RrcChannel::BcchBch);
        decode_mib(&mib_bytes).expect("the MIB must decode after the transport");

        let (sib1_channel, sib1_bytes) = recv_rrc_pdu(&ue).await.expect("SIB1 must arrive");
        assert_eq!(sib1_channel, RrcChannel::BcchDlSch);
        let decoded = decode_sib1(&sib1_bytes).expect("SIB1 must decode after the transport");
        let info = &decoded.plmn_identity_info_list[0];
        assert_eq!(
            (info.cell_identity, info.tracking_area_code),
            (nci, Some(tac)),
            "the cell's own identity survives the round trip"
        );
    }

    // ========================================================================
    // Per-bearer RLC entities (#34, TS 38.322 §4.2.1)
    // ========================================================================

    /// Receives one datagram and returns the PSI it was sent on plus the decoded
    /// UM PDU.
    async fn recv_um_pdu(socket: &UdpSocket) -> Option<(u32, nextgsim_rlc::RlcUmPdu)> {
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        let len = tokio::time::timeout(Duration::from_millis(500), socket.recv(&mut buf))
            .await
            .ok()?
            .ok()?;
        buf.truncate(len);
        match codec::decode(&Bytes::from(buf)).ok()? {
            RlsProtocolMessage::PduTransmission(pdu) => Some((
                pdu.payload,
                nextgsim_rlc::RlcUmPdu::decode_sn12(&pdu.pdu).ok()?,
            )),
            _ => None,
        }
    }

    /// Collects every datagram the task has already sent, returning each PDU's length
    /// on the wire.
    ///
    /// Drains rather than waiting for a fixed count, because the number of PDUs is
    /// exactly what the grant ceiling changes — a helper that asked for *n* PDUs would
    /// have to know the answer the test is measuring. The short timeout ends the drain
    /// once the socket is quiet; `handle_downlink_data` has already sent everything it
    /// is going to before it returns, so nothing is still in flight.
    async fn drain_pdu_payload_lengths(socket: &UdpSocket) -> Vec<usize> {
        let mut lengths = Vec::new();
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        while let Ok(Ok(len)) =
            tokio::time::timeout(Duration::from_millis(150), socket.recv(&mut buf)).await
        {
            let datagram = Bytes::copy_from_slice(&buf[..len]);
            if let Ok(RlsProtocolMessage::PduTransmission(pdu)) = codec::decode(&datagram) {
                lengths.push(pdu.pdu.len());
            }
        }
        lengths
    }

    /// A RedCap UE's grants are clamped to its 20 MHz FR1 ceiling; a normal UE in the
    /// same cell keeps the full budget (issue #57).
    ///
    /// # Why this is the test the issue asks for
    ///
    /// #57's live defect was a ceiling that was computed, stored and never read: the
    /// getter exposing it had zero callers, so a RedCap UE was granted the whole cell
    /// budget anyway. A test that only asserted the ceiling was *stored* would have
    /// passed against that defect. So this drives the real downlink path
    /// ([`RlsTask::handle_downlink_data`], the same function the `DownlinkData` arm of
    /// the task loop calls) and measures the PDUs that actually leave the socket.
    ///
    /// # Why it is a contrast pair, and asserts equality
    ///
    /// Both UEs are given the SAME SDU on the SAME kind of bearer, differing only in
    /// whether a ceiling was installed. The RedCap UE's largest PDU must equal its
    /// ceiling and the normal UE's must equal the cell grant — positive assertions on
    /// both sides. "Not more than 1500" would be satisfied by a path that sent nothing
    /// at all, and by the pre-#57 code for the normal UE; "fewer PDUs" alone would not
    /// show *which* UE was restricted. The pair is what distinguishes "the clamp is
    /// applied to RedCap UEs" from "the grant got smaller for everyone".
    ///
    /// # Revert-verification
    ///
    /// Verified, not asserted: restoring `handle_downlink_data`'s `build_pdu(grant)` to
    /// `build_pdu(MAC_GRANT_BYTES)` fails this test on the RedCap assertion with
    /// `left: 1500, right: 300` — the UE takes the whole cell grant in 3 PDUs instead of
    /// its ceiling — while the normal-UE assertion still passes. That asymmetry is what
    /// shows the clamp, and not merely the plumbing, is what is being measured.
    #[tokio::test]
    async fn a_redcap_ues_grants_are_clamped_while_a_normal_ues_are_not() {
        let redcap_ue = UdpSocket::bind("127.0.0.1:0").await.expect("RedCap socket");
        let normal_ue = UdpSocket::bind("127.0.0.1:0").await.expect("normal socket");
        let mut task = broadcasting_task().await;

        const REDCAP_ID: i32 = 1;
        const NORMAL_ID: i32 = 2;
        task.ue_addresses
            .insert(REDCAP_ID, redcap_ue.local_addr().unwrap());
        task.ue_addresses
            .insert(NORMAL_ID, normal_ue.local_addr().unwrap());

        // A ceiling well under the cell grant, so the clamp is unambiguous in the PDU
        // lengths. Installed through the same entry point the RRC task uses, so this
        // test cannot pass against a ceiling the message handler ignores.
        const CEILING: usize = 300;
        task.set_ue_grant_ceiling(REDCAP_ID, Some(CEILING));
        assert_eq!(
            task.mac_grant_for(REDCAP_ID),
            CEILING,
            "precondition: the ceiling must be in force for the RedCap UE"
        );
        assert_eq!(
            task.mac_grant_for(NORMAL_ID),
            MAC_GRANT_BYTES,
            "precondition: the normal UE must be unrestricted, or the contrast is void"
        );

        // Big enough that BOTH UEs segment, so neither side's result is "it fitted in
        // one PDU" -- which would make the two indistinguishable.
        let payload = OctetString::from_slice(&[0x7Eu8; 4000]);

        task.handle_downlink_data(REDCAP_ID, 1, 1, payload.clone())
            .await;
        let redcap_pdus = drain_pdu_payload_lengths(&redcap_ue).await;

        task.handle_downlink_data(NORMAL_ID, 1, 1, payload).await;
        let normal_pdus = drain_pdu_payload_lengths(&normal_ue).await;

        let redcap_largest = *redcap_pdus.iter().max().expect("RedCap UE got PDUs");
        let normal_largest = *normal_pdus.iter().max().expect("normal UE got PDUs");

        // Equality, not an upper bound: the RLC fills each grant before it segments, so
        // the largest PDU of a segmented SDU IS the grant. An inequality here would also
        // hold if the path sent one tiny PDU and dropped the rest.
        assert_eq!(
            redcap_largest,
            CEILING,
            "the RedCap UE's largest PDU must be exactly its {CEILING}-octet ceiling \
             (TS 38.306 §4.2.21.1); got {redcap_largest} from {} PDU(s)",
            redcap_pdus.len()
        );
        assert_eq!(
            normal_largest, MAC_GRANT_BYTES,
            "the normal UE must still get the full {MAC_GRANT_BYTES}-octet cell grant -- \
             a clamp that narrowed every UE would be a regression, not a RedCap \
             restriction; got {normal_largest}"
        );
        assert!(
            redcap_pdus.len() > normal_pdus.len(),
            "the same SDU under a narrower grant must take MORE PDUs: RedCap {} vs \
             normal {}",
            redcap_pdus.len(),
            normal_pdus.len()
        );
    }

    /// The ceiling belongs to the UE, not to the id it was allocated: a lost UE's
    /// ceiling must not narrow the grants of whoever gets that id next.
    ///
    /// Asserted positively on both sides of the lift -- clamped first, then back to the
    /// full cell grant -- because `mac_grant_for` returning the cell grant is also what
    /// it does when nothing was ever installed, so only the transition distinguishes a
    /// lift from a ceiling that never took effect.
    #[test]
    fn lifting_a_grant_ceiling_restores_the_full_cell_grant() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);

        task.set_ue_grant_ceiling(7, Some(300));
        assert_eq!(task.mac_grant_for(7), 300, "the ceiling is in force");

        task.set_ue_grant_ceiling(7, None);
        assert_eq!(
            task.mac_grant_for(7),
            MAC_GRANT_BYTES,
            "lifting the ceiling returns the UE to the cell grant"
        );
    }

    /// #324: a handover arrival heard as UE 9 and admitted as UE 1000 is addressed,
    /// acknowledged, granted and reported lost as 1000 once rebound, because 1000 is
    /// the id every upper task holds its contexts under.
    #[test]
    fn a_rebound_ue_is_known_by_its_admitted_id() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);
        let addr: SocketAddr = "127.0.0.1:4997".parse().unwrap();
        task.ue_addresses.insert(9, addr);
        task.sti_to_ue_id.insert(0xABC, 9);
        task.pending_acks.insert(9, vec![3]);
        task.set_ue_grant_ceiling(9, Some(300));

        task.rebind_ue(9, 1000);

        assert_eq!(task.ue_addresses.get(&1000), Some(&addr));
        assert!(!task.ue_addresses.contains_key(&9));
        assert_eq!(task.sti_to_ue_id.get(&0xABC), Some(&1000));
        assert_eq!(task.pending_acks.get(&1000), Some(&vec![3]));
        assert_eq!(task.mac_grant_for(1000), 300);
        assert_eq!(
            task.external_ue_id(9),
            1000,
            "a loss of tracker UE 9 is UE 1000's"
        );
        assert_eq!(task.external_ue_id(8), 8, "other UEs keep their ids");
        // #1121: RRC hears that no message with the old id comes any more.
        assert!(matches!(
            rrc_rx.try_recv(),
            Ok(TaskMessage::Message(RrcMessage::UeRebound { from: 9 }))
        ));
    }

    /// A rebind onto an id whose old incarnation is still tracked (a
    /// re-establishment heard under a new RLS id before the old one timed out)
    /// retires the old tracker: its later loss is not reported as the UE's and
    /// does not remove the UE's new address or STI, and the old STI no longer
    /// names the UE.
    #[test]
    fn a_rebind_retires_the_old_incarnations_tracker() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);
        let old_addr: SocketAddr = "127.0.0.1:4001".parse().unwrap();
        let new_addr: SocketAddr = "127.0.0.1:4002".parse().unwrap();
        // The old incarnation: tracker 1, STI 0xA.
        task.cell_tracker
            .process_heartbeat(0xA, old_addr, &nextgsim_rls::RlsHeartbeat::new(0xA));
        let old_id = task.cell_tracker.get_ue_by_sti(0xA).unwrap().ue_id as i32;
        task.sti_to_ue_id.insert(0xA, old_id);
        task.ue_addresses.insert(old_id, old_addr);
        // The UE again, under a new tracker and STI 0xB.
        task.cell_tracker
            .process_heartbeat(0xB, new_addr, &nextgsim_rls::RlsHeartbeat::new(0xB));
        let new_id = task.cell_tracker.get_ue_by_sti(0xB).unwrap().ue_id as i32;
        task.sti_to_ue_id.insert(0xB, new_id);
        task.ue_addresses.insert(new_id, new_addr);

        task.rebind_ue(new_id, old_id);
        assert_eq!(task.ue_addresses.get(&old_id), Some(&new_addr));
        assert_eq!(task.sti_to_ue_id.get(&0xB), Some(&old_id));
        assert_eq!(task.sti_to_ue_id.get(&0xA), None, "the old STI is gone");
        assert!(task.retired_trackers.contains(&old_id));

        // The old tracker times out: nothing of the UE goes with it.
        task.handle_tracker_ue_lost(old_id as u32);
        assert_eq!(task.ue_addresses.get(&old_id), Some(&new_addr));
        assert_eq!(task.sti_to_ue_id.get(&0xB), Some(&old_id));
        assert!(!task.retired_trackers.contains(&old_id));

        // Heard yet again, under a third tracker: the second one, aliased to the
        // context's id by the first rebind, is retired and loses its alias.
        let third_addr: SocketAddr = "127.0.0.1:4003".parse().unwrap();
        task.cell_tracker
            .process_heartbeat(0xC, third_addr, &nextgsim_rls::RlsHeartbeat::new(0xC));
        let third_id = task.cell_tracker.get_ue_by_sti(0xC).unwrap().ue_id as i32;
        task.sti_to_ue_id.insert(0xC, third_id);
        task.ue_addresses.insert(third_id, third_addr);
        task.rebind_ue(third_id, old_id);
        assert_eq!(
            task.external_ue_id(new_id),
            new_id,
            "the stale alias is gone"
        );
        assert_eq!(task.external_ue_id(third_id), old_id);
        assert!(task.retired_trackers.contains(&new_id));
        assert_eq!(task.ue_addresses.get(&old_id), Some(&third_addr));
    }

    /// A zero ceiling is refused, because `build_pdu(0)` yields nothing at all: it would
    /// silence the bearer rather than narrow it. The previously installed ceiling stays
    /// in force, which is the safe answer -- a UE with a tiny carrier still has capacity.
    #[test]
    fn a_zero_grant_ceiling_is_refused_rather_than_silencing_the_bearer() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);

        task.set_ue_grant_ceiling(7, Some(300));
        task.set_ue_grant_ceiling(7, Some(0));
        assert_eq!(
            task.mac_grant_for(7),
            300,
            "a zero ceiling must be refused and the previous one kept, not stored"
        );
    }

    /// Each PDU session is its own radio bearer, so each owns its sequence-number
    /// space: the first SDU of BOTH sessions must be SN 0. Keyed on the UE alone,
    /// the second session's first SDU went out as SN 1 into a UE entity that was
    /// waiting for SN 0 — silent corruption rather than a clean failure.
    #[tokio::test]
    async fn two_pdu_sessions_get_independent_sequence_number_spaces() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let mut task = broadcasting_task().await;
        task.ue_addresses.insert(1, ue.local_addr().unwrap());

        // `drb_id == psi`: each session's default DRB keeps the identity the PSI
        // produced, so this is the same pair of bearers with the feature on or off.
        task.handle_downlink_data(1, 1, 1, OctetString::from_slice(&[0x11; 16]))
            .await;
        task.handle_downlink_data(1, 5, 5, OctetString::from_slice(&[0x55; 16]))
            .await;

        let (first_psi, first) = recv_um_pdu(&ue).await.expect("PSI 1 PDU");
        let (second_psi, second) = recv_um_pdu(&ue).await.expect("PSI 5 PDU");

        assert_eq!((first_psi, second_psi), (1, 5));
        assert_eq!(first.sn, 0, "PSI 1 starts its own SN space at 0");
        assert_eq!(
            second.sn, 0,
            "PSI 5 must start at 0 too, not continue PSI 1's counter"
        );
        assert_eq!(
            task.rlc_entities.len(),
            2,
            "one RLC entity per (UE, bearer)"
        );
    }

    /// The same property one level down, for the split issue #44 introduced: the TWO
    /// DRBs of ONE PDU session must get independent sequence-number spaces, because
    /// TS 38.322 §4.2.1 gives every radio bearer its own RLC entity and the session is
    /// no longer the bearer.
    ///
    /// # Why this is a unit test and not an end-to-end one
    ///
    /// The corruption a shared entity causes needs both streams to be IN FLIGHT at
    /// once: two segment streams interleaved into one SN counter, which the peer
    /// demultiplexes into two entities each expecting a contiguous sequence. The
    /// end-to-end harness cannot produce that, because
    /// [`RlsTask::handle_downlink_data`] submits one SDU and then drains
    /// `build_pdu` to exhaustion before it returns — so two sequential
    /// `DownlinkData` messages segment, transmit and reassemble one at a time and
    /// the two streams never coexist. `tests/src/sdap_user_plane.rs`'s
    /// `two_drbs_of_one_session_carry_their_own_traffic` therefore covers addressing
    /// and routing, and this test covers the numbering.
    ///
    /// Here the SDUs go to both entities BEFORE either is drained, and the drain then
    /// takes one PDU per bearer per round the way a MAC scheduler would interleave
    /// them. Keyed on the PSI both submissions land in one entity, so the second SDU
    /// queues behind the first and goes out as SN 1 while the PDUs attributed to the
    /// two bearers are whichever ones happened to be pulled on their turn — which is
    /// what "reassembles into neither payload" means at the peer.
    ///
    /// Both payloads are segmented (over the 1500-byte grant) and of DIFFERENT
    /// lengths, so a wholesale swap between the bearers cannot look correct either.
    #[cfg(feature = "sdap-dataplane")]
    #[test]
    fn two_drbs_of_one_session_get_independent_sequence_number_spaces() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);

        // The identities the live path uses, taken from the allocator rather than
        // written out, so a change to the numbering moves this test with it.
        let psi = 1;
        let alloc = nextgsim_gtp::qfi_drb::allocate_drbs(psi as u8);
        let (default_drb, gbr_drb) = (i32::from(alloc.default_drb_id), i32::from(alloc.gbr_drb_id));
        assert_ne!(
            default_drb, gbr_drb,
            "precondition: the session's two DRBs must be distinct, or this test is \
             asserting about one bearer twice"
        );

        // Distinct fills and distinct lengths, both over `MAC_GRANT_BYTES` so each is
        // segmented -- segmentation is what makes an interleave possible at all.
        let on_default = vec![0xA5u8; 2000];
        let on_gbr = vec![0x5Au8; 2400];

        // BOTH bearers loaded before EITHER is drained. This is the state the
        // end-to-end harness cannot reach, and the only state in which sharing an
        // entity corrupts rather than merely renumbers.
        //
        // `psi` is the same for both calls on purpose: it is one PDU session, so the
        // PSI cannot be what separates these two bearers.
        task.rlc_entity_for(1, default_drb, psi)
            .submit_sdu(on_default.clone());
        task.rlc_entity_for(1, gbr_drb, psi)
            .submit_sdu(on_gbr.clone());

        // One PDU per bearer per round, until both bearers are empty -- the
        // interleave a MAC scheduler would produce.
        let mut produced: HashMap<i32, Vec<nextgsim_rlc::RlcUmPdu>> = HashMap::new();
        loop {
            let mut any = false;
            for drb_id in [default_drb, gbr_drb] {
                if let Some(bytes) = task
                    .rlc_entity_for(1, drb_id, psi)
                    .build_pdu(MAC_GRANT_BYTES)
                {
                    any = true;
                    let pdu = nextgsim_rlc::RlcUmPdu::decode_sn12(&bytes)
                        .expect("the entity's own PDU must decode");
                    produced.entry(drb_id).or_default().push(pdu);
                }
            }
            if !any {
                break;
            }
        }

        for (drb_id, expected) in [(default_drb, &on_default), (gbr_drb, &on_gbr)] {
            let pdus = produced
                .get(&drb_id)
                .unwrap_or_else(|| panic!("DRB {drb_id} produced no PDU at all"));
            assert!(
                pdus.len() >= 2,
                "DRB {drb_id}'s payload must be segmented, or the interleave this test \
                 is about never happens -- got {} PDU(s)",
                pdus.len()
            );
            // The first SDU of a bearer is SN 0, and all segments of one SDU share
            // that SN (TS 38.322 §5.2.2.1), so EVERY PDU here is SN 0. A bearer that
            // shared the other's entity would carry the other bearer's SN instead.
            let sns: Vec<u16> = pdus.iter().map(|p| p.sn).collect();
            assert!(
                sns.iter().all(|&sn| sn == 0),
                "DRB {drb_id} must number in its OWN sequence-number space, so its \
                 first SDU's segments are all SN 0 -- got {sns:?}, which means the two \
                 DRBs of PSI {psi} are sharing one counter"
            );
            // And the segments attributed to this bearer really are this bearer's SDU:
            // a shared entity hands out the other flow's segments on this bearer's
            // turn, and the peer then reassembles bytes belonging to neither payload.
            let reassembled: Vec<u8> = pdus.iter().flat_map(|p| p.data.clone()).collect();
            assert_eq!(
                &reassembled, expected,
                "DRB {drb_id}'s segments must reassemble into ITS payload"
            );
        }

        assert_eq!(
            task.rlc_entities.len(),
            2,
            "one RLC entity per (UE, DRB), so one PDU session's two DRBs are two \
             entities -- a PSI key would make this 1"
        );
    }

    /// The `t-Reassembly` tick is wired into the task's run loop, not just
    /// implemented on the entity: a partial SDU abandoned by the timer must NOT
    /// be resurrected by a segment that arrives late.
    ///
    /// Drives the real run loop over loopback UDP with a test socket standing in
    /// for the UE's radio, because the tick lives in the loop's periodic arm and
    /// nothing else would exercise it.
    /// The QFI the simulated UE puts in its uplink SDAP headers.
    ///
    /// Any value in 0..=63 does: the gNB logs the uplink QFI but does not route on it
    /// (the PDU session already names the tunnel), so no assertion in this module
    /// depends on which one. 1 matches the QFI the GTP task's auto-created sessions
    /// use, so a reader is not led to think the number is arbitrary in the gNB too.
    #[cfg(feature = "sdap-dataplane")]
    const TEST_QFI: u8 = 1;

    /// What a conformant peer puts in an RLC SDU on a DRB.
    ///
    /// With the `drb-pdcp` feature the DRB carries PDCP PDUs, so a test that
    /// simulates a peer has to send one -- a bare payload would have its first two
    /// octets read as a PDCP header. Without the feature it is the payload itself,
    /// which is what the peer sent before issue #33.
    ///
    /// With `sdap-dataplane` it additionally carries a one-octet UL SDAP header
    /// (TS 37.324 §6.2.2.3), because that is what a conformant UE transmits and the
    /// gNB's uplink path strips one. A helper that skipped it would have the gNB read
    /// the payload's first octet as the header — which is not even a clean failure:
    /// a first byte with the D/C bit set decodes as a plausible header and the SDU
    /// arrives one octet short, while one with it clear is discarded as a Control PDU.
    ///
    /// `sn` is the PDCP SN, and it matters: PDCP delivers in order, so two SDUs
    /// sent with the same SN would be a duplicate and the second discarded.
    // `sn` is read only by the PDCP branch, so it is unused whenever that feature is
    // off -- regardless of `sdap-dataplane`, which does not carry a sequence number.
    #[cfg_attr(not(feature = "drb-pdcp"), allow(unused_variables))]
    fn drb_sdu(payload: Vec<u8>, sn: u32) -> Vec<u8> {
        // SDAP first, and PDCP second, because SDAP is ABOVE PDCP (TS 37.324 §4.2):
        // the header has to end up INSIDE what PDCP protects, which is the order the
        // gNB's own downlink path uses in `handle_downlink_data`.
        #[cfg(feature = "sdap-dataplane")]
        let payload = nextgsim_pdcp::sdap::build_ul_pdu(TEST_QFI, &payload)
            .expect("a test QFI must fit the 6-bit SDAP field");
        #[cfg(feature = "drb-pdcp")]
        {
            let mut pdcp = nextgsim_pdcp::Pdcp::new(nextgsim_pdcp::PdcpConfig::default());
            // Advance TX_NEXT to the requested SN so the PDU carries it.
            for _ in 0..sn {
                pdcp.submit_sdu(&[], 0);
            }
            pdcp.submit_sdu(&payload, 0);
            pdcp.take_transmittable(0)
                .pop()
                .expect("one PDCP PDU per SDU")
        }
        #[cfg(not(feature = "drb-pdcp"))]
        {
            payload
        }
    }

    // ========================================================================
    // Full queues between the tasks (#868)
    // ========================================================================

    /// No step of the tests below takes this long unless a task has stopped.
    const STOPPED: Duration = Duration::from_secs(10);

    /// A UE on the wire with one bearer, DRB 1, and what it sends on it.
    struct TestUe {
        socket: Arc<UdpSocket>,
        gnb: SocketAddr,
        sn: u16,
        #[cfg(feature = "drb-pdcp")]
        pdcp: nextgsim_pdcp::Pdcp,
        /// The task that sends its heartbeats, once the cell has found it.
        heartbeats: Option<tokio::task::AbortHandle>,
    }

    impl TestUe {
        const STI: u64 = 0x0868;

        /// Runs an RLS task on the queues of `task_base` and lets it find the UE.
        /// Returns the UE and its id, from the RRC task's queue. From then on the UE
        /// sends heartbeats, as a real one does: the cell forgets a silent UE after
        /// two seconds, which is less than a bearer with PDCP may need to go on
        /// after an overload.
        async fn on_a_running_cell(
            task_base: &GnbTaskBase,
            rls_rx: mpsc::Receiver<TaskMessage<RlsMessage>>,
            rrc_rx: &mut mpsc::Receiver<TaskMessage<RrcMessage>>,
        ) -> (Self, i32) {
            let (mut task, gnb) = RlsTask::on_free_port(task_base.clone()).await;
            tokio::spawn(async move { task.run(rls_rx).await });
            let socket = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
            let mut ue = Self {
                socket: Arc::new(socket),
                gnb,
                sn: 0,
                #[cfg(feature = "drb-pdcp")]
                pdcp: nextgsim_pdcp::Pdcp::new(nextgsim_pdcp::PdcpConfig::default()),
                heartbeats: None,
            };
            let heartbeat = RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
                sti: Self::STI,
                sim_pos: SimCoord::new(0, 0, 0),
                offset_mm: [0; 3],
                motion: None,
                globe_m: None,
            });
            let heartbeat = codec::encode(&heartbeat);
            let found = async {
                loop {
                    // Again until the task has bound its socket.
                    let _ = ue.socket.send_to(&heartbeat, gnb).await;
                    let wait = Duration::from_millis(100);
                    if let Ok(msg) = tokio::time::timeout(wait, rrc_rx.recv()).await {
                        return msg;
                    }
                }
            };
            match tokio::time::timeout(STOPPED, found).await {
                Ok(Some(TaskMessage::Message(RrcMessage::SignalDetected { ue_id }))) => {
                    let socket = ue.socket.clone();
                    let heartbeats = tokio::spawn(async move {
                        loop {
                            tokio::time::sleep(Duration::from_millis(200)).await;
                            let _ = socket.send_to(&heartbeat, gnb).await;
                        }
                    });
                    ue.heartbeats = Some(heartbeats.abort_handle());
                    (ue, ue_id)
                }
                other => panic!("the cell must find the UE, got {other:?}"),
            }
        }

        /// Sends no heartbeat from here on.
        fn fall_silent(&self) {
            if let Some(heartbeats) = &self.heartbeats {
                heartbeats.abort();
            }
        }

        /// The next uplink PDU on the bearer, carrying `payload`.
        fn uplink_pdu(&mut self, payload: &[u8]) -> Bytes {
            #[cfg(feature = "sdap-dataplane")]
            let payload = &nextgsim_pdcp::sdap::build_ul_pdu(TEST_QFI, payload).expect("SDAP")[..];
            #[cfg(feature = "drb-pdcp")]
            let data = {
                self.pdcp.submit_sdu(payload, 0);
                self.pdcp.take_transmittable(0).pop().expect("a PDCP PDU")
            };
            #[cfg(not(feature = "drb-pdcp"))]
            let data = payload.to_vec();
            let rlc = nextgsim_rlc::RlcUmPdu {
                si: nextgsim_rlc::SegmentationInfo::FullSdu,
                sn: self.sn,
                so: None,
                data,
            };
            self.sn = (self.sn + 1) % 4096;
            self.framed(PduType::Data, 1, rlc.encode_sn12())
        }

        fn framed(&self, pdu_type: PduType, payload: u32, pdu: Vec<u8>) -> Bytes {
            codec::encode(&RlsProtocolMessage::PduTransmission(RlsPduTransmission {
                sti: Self::STI,
                pdu_type,
                pdu_id: 0,
                payload,
                pdu: Bytes::from(pdu),
                c_rnti: None,
                srb: None,
            }))
        }

        async fn send_data(&mut self, payload: &[u8]) {
            let pdu = self.uplink_pdu(payload);
            self.socket.send_to(&pdu, self.gnb).await.expect("uplink");
        }

        async fn send_rrc(&self, pdu: Vec<u8>) {
            let framed = self.framed(PduType::Rrc, RrcChannel::UlDcch as u32, pdu);
            self.socket.send_to(&framed, self.gnb).await.expect("RRC");
        }
    }

    /// The payload of the next user data packet in the GTP task's queue.
    async fn next_uplink(rx: &mut mpsc::Receiver<TaskMessage<GtpMessage>>) -> Vec<u8> {
        match tokio::time::timeout(STOPPED, rx.recv()).await {
            Ok(Some(TaskMessage::Message(GtpMessage::DataPduDelivery { pdu, .. }))) => {
                pdu.into_vec()
            }
            other => panic!("expected uplink user data, got {other:?}"),
        }
    }

    /// The QoS flow of what [`drb_sdu`] builds, as the GTP task gets it.
    fn sent_qfi() -> Option<u8> {
        #[cfg(feature = "sdap-dataplane")]
        return Some(TEST_QFI);
        #[cfg(not(feature = "sdap-dataplane"))]
        return None;
    }

    /// The PDU of the next uplink RRC message in the RRC task's queue.
    async fn next_uplink_rrc(rx: &mut mpsc::Receiver<TaskMessage<RrcMessage>>) -> Vec<u8> {
        match tokio::time::timeout(STOPPED, rx.recv()).await {
            Ok(Some(TaskMessage::Message(RrcMessage::UplinkRrc { data, .. }))) => data.into_vec(),
            other => panic!("expected uplink RRC, got {other:?}"),
        }
    }

    /// #925: uplink DCCH messages that are lost, repeated or swapped reach RRC once
    /// and in order, each acknowledged at once. A downlink one is sent again until
    /// the UE acknowledges it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dcch_messages_survive_loss_repetition_and_reordering_925() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let (ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        // The next message that is no heartbeat acknowledgement
        async fn received(ue: &TestUe) -> RlsProtocolMessage {
            let mut buf = vec![0u8; UDP_BUFFER_SIZE];
            loop {
                let len = tokio::time::timeout(STOPPED, ue.socket.recv(&mut buf))
                    .await
                    .expect("a datagram")
                    .unwrap();
                match codec::decode(&buf[..len]).unwrap() {
                    RlsProtocolMessage::HeartbeatAck(_) => {}
                    message => return message,
                }
            }
        }

        let mut sender = SrbSender::default();
        let messages: Vec<RlsPduTransmission> = (1..=3u8)
            .map(|id| {
                let dcch = RrcChannel::UlDcch as u32;
                let pdu = Bytes::from(vec![id]);
                let mut m = RlsPduTransmission::rrc(TestUe::STI, u32::from(id), dcch, pdu);
                sender.send(&mut m, Instant::now());
                m
            })
            .collect();
        for index in [0, 2, 2, 1, 0] {
            let message = codec::encode(&RlsProtocolMessage::PduTransmission(
                messages[index].clone(),
            ));
            ue.socket.send_to(&message, ue.gnb).await.unwrap();
            let RlsProtocolMessage::PduTransmissionAck(ack) = received(&ue).await else {
                panic!("an acknowledgement");
            };
            assert_eq!(ack.pdu_ids, [messages[index].pdu_id]);
        }
        for id in 1..=3u8 {
            assert_eq!(next_uplink_rrc(&mut rrc_rx).await, [id]);
        }

        let downlink = RlsMessage::DownlinkRrc {
            ue_id,
            rrc_channel: RrcChannel::DlDcch,
            pdu_id: 77,
            data: OctetString::from_slice(&[9]),
        };
        task_base.rls_tx.send(downlink).await.unwrap();
        for _ in 0..2 {
            let RlsProtocolMessage::PduTransmission(m) = received(&ue).await else {
                panic!("the downlink message");
            };
            assert_eq!((m.pdu_id, &m.pdu[..]), (77, &[9u8][..]));
        }
        let ack = RlsPduTransmissionAck::with_pdu_ids(TestUe::STI, vec![77]);
        let ack = codec::encode(&RlsProtocolMessage::PduTransmissionAck(ack));
        ue.socket.send_to(&ack, ue.gnb).await.unwrap();
        // Past any repetition that was on its way
        tokio::time::sleep(Duration::from_millis(100)).await;
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        while ue.socket.try_recv(&mut buf).is_ok() {}
        tokio::time::sleep(Duration::from_millis(900)).await;
        while let Ok(len) = ue.socket.try_recv(&mut buf) {
            assert!(
                matches!(
                    codec::decode(&buf[..len]),
                    Ok(RlsProtocolMessage::HeartbeatAck(_))
                ),
                "acknowledged, so not sent again"
            );
        }
    }

    async fn wait_for_uplink_drops(task_base: &GnbTaskBase, expected: u64) {
        let drops = &task_base.user_plane_drops;
        let reached = async {
            while drops.uplink() < expected {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let reached = tokio::time::timeout(STOPPED, reached).await;
        assert!(
            reached.is_ok(),
            "{} packet(s) dropped, expected {expected}",
            drops.uplink()
        );
    }

    /// The GTP and RLS tasks together, with room for one message in each queue and
    /// more traffic in both directions than they can take: neither stops, and
    /// packets sent afterwards arrive on both sides.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_overload_in_both_directions_does_not_stop_the_user_plane() {
        use nextgsim_gtp::codec::{GtpHeader, PduSessionInfo};
        // Fewer than half of the 12-bit PDCP SNs: with more, the COUNT of a later
        // packet is ambiguous when all of these are lost (TS 38.323 §5.2.1 NOTE 1).
        const FLOOD: usize = 1500;
        const LATER: &[u8] = b"after the overload";

        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let (mut ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        let upf = Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let (mut gtp, gnb_n3) = crate::gtp::GtpTask::with_test_session(
            task_base.clone(),
            ue_id as u32,
            upf.local_addr().unwrap(),
        )
        .await;
        tokio::spawn(async move { gtp.run(gtp_rx).await });

        // Whoever sees `LATER` in a datagram is done.
        let arrival = |socket: Arc<UdpSocket>| {
            tokio::spawn(async move {
                let mut buf = vec![0u8; UDP_BUFFER_SIZE];
                loop {
                    let len = socket.recv(&mut buf).await.expect("recv");
                    if buf[..len].windows(LATER.len()).any(|w| w == LATER) {
                        return;
                    }
                }
            })
        };
        let at_ue = arrival(ue.socket.clone());
        let at_upf = arrival(upf.clone());

        let downlink = |payload: &'static [u8]| {
            GtpHeader::g_pdu(0x2000, Bytes::from_static(payload))
                .with_pdu_session_info(PduSessionInfo::downlink(9))
                .encode()
        };
        let down = {
            let (upf, gpdu) = (upf.clone(), downlink(b"flood"));
            tokio::spawn(async move {
                for _ in 0..FLOOD {
                    let _ = upf.send_to(&gpdu, gnb_n3).await;
                }
            })
        };
        for _ in 0..FLOOD {
            let pdu = ue.uplink_pdu(b"flood");
            let _ = ue.socket.send_to(&pdu, ue.gnb).await;
        }
        down.await.unwrap();

        let later = async {
            while !(at_ue.is_finished() && at_upf.is_finished()) {
                ue.send_data(LATER).await;
                upf.send_to(&downlink(LATER), gnb_n3).await.unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let arrived = tokio::time::timeout(STOPPED, later).await;
        assert!(
            arrived.is_ok(),
            "a later packet must get through; at the UE: {}, at the UPF: {}",
            at_ue.is_finished(),
            at_upf.is_finished()
        );
        at_ue.await.unwrap();
        at_upf.await.unwrap();
    }

    /// Traffic that fits the queues loses nothing and counts nothing.
    #[tokio::test]
    async fn traffic_that_fits_the_queues_is_not_dropped() {
        use nextgsim_gtp::codec::{GtpHeader, PduSessionInfo};
        const PACKETS: usize = 100;

        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), crate::tasks::DEFAULT_CHANNEL_CAPACITY);
        let (mut ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        let upf = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (mut gtp, gnb_n3) = crate::gtp::GtpTask::with_test_session(
            task_base.clone(),
            ue_id as u32,
            upf.local_addr().unwrap(),
        )
        .await;
        tokio::spawn(async move { gtp.run(gtp_rx).await });
        let gpdu = GtpHeader::g_pdu(0x2000, Bytes::from_static(b"down"))
            .with_pdu_session_info(PduSessionInfo::downlink(9))
            .encode();
        for _ in 0..PACKETS {
            ue.send_data(b"up").await;
            upf.send_to(&gpdu, gnb_n3).await.unwrap();
        }

        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        let all = async {
            for _ in 0..PACKETS {
                upf.recv(&mut buf).await.unwrap();
            }
            let mut at_ue = 0;
            while at_ue < PACKETS {
                let len = ue.socket.recv(&mut buf).await.unwrap();
                at_ue += usize::from(buf[..len].ends_with(b"down"));
            }
        };
        tokio::time::timeout(STOPPED, all)
            .await
            .expect("every packet arrives");
        let drops = &task_base.user_plane_drops;
        assert_eq!((drops.uplink(), drops.downlink()), (0, 0));
    }

    /// With the GTP queue full, uplink user data is dropped and counted while
    /// signalling arrives: from the UE to the RRC task, and from another task to
    /// the GTP task, ahead of user data that comes later.
    #[tokio::test]
    async fn signalling_arrives_while_uplink_user_data_is_dropped() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let (mut ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        for n in 0..10u8 {
            ue.send_data(&[n; 8]).await;
        }
        wait_for_uplink_drops(&task_base, 9).await;

        for n in 0..3u8 {
            ue.send_rrc(vec![n]).await;
            assert_eq!(next_uplink_rrc(&mut rrc_rx).await, [n]);
        }

        let gtp_tx = task_base.gtp_tx.clone();
        let release = tokio::spawn(async move {
            gtp_tx
                .send(GtpMessage::SessionRelease { ue_id, psi: 1 })
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        for n in 10..15u8 {
            ue.send_data(&[n; 8]).await;
        }
        wait_for_uplink_drops(&task_base, 14).await;
        assert_eq!(next_uplink(&mut gtp_rx).await, [0; 8]);
        assert!(matches!(
            tokio::time::timeout(STOPPED, gtp_rx.recv()).await,
            Ok(Some(TaskMessage::Message(GtpMessage::SessionRelease {
                psi: 1,
                ..
            })))
        ));
        release.await.unwrap().unwrap();
        assert_eq!(task_base.user_plane_drops.downlink(), 0);

        // The internal form of an uplink packet is user data too.
        for n in 0..3u8 {
            let msg = RlsMessage::UplinkData {
                ue_id,
                psi: 1,
                pdu: vec![n].into(),
            };
            tokio::time::timeout(STOPPED, task_base.rls_tx.send(msg))
                .await
                .expect("the RLS task reads its queue")
                .unwrap();
        }
        wait_for_uplink_drops(&task_base, 16).await;
        assert_eq!(next_uplink(&mut gtp_rx).await, [0]);
    }

    /// An RRC task that does not read, and more uplink RRC than the RLS task keeps
    /// for it: the RLS task still handles its own queue, and every message arrives
    /// in order once the RRC task reads again.
    #[tokio::test]
    async fn a_full_rrc_queue_does_not_stop_the_task_and_loses_nothing() {
        const MESSAGES: u16 = crate::queues::OUTBOX_LIMIT as u16 + 30;
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let (mut ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        for n in 0..MESSAGES {
            ue.send_rrc(n.to_be_bytes().to_vec()).await;
            if n % 16 == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
        // With so many messages kept, the task leaves the rest in the socket, this
        // packet included, until RRC has taken some.
        ue.send_data(&[7; 8]).await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(gtp_rx.try_recv().is_err(), "the socket must not be read on");

        for n in 0..5u8 {
            let msg = RlsMessage::DownlinkRrc {
                ue_id,
                rrc_channel: RrcChannel::DlDcch,
                pdu_id: 0,
                data: OctetString::from_slice(&[n]),
            };
            tokio::time::timeout(STOPPED, task_base.rls_tx.send(msg))
                .await
                .expect("the RLS task reads its queue")
                .unwrap();
        }
        let mut downlink = Vec::new();
        while downlink.len() < 5 {
            let mut buf = vec![0u8; UDP_BUFFER_SIZE];
            let len = tokio::time::timeout(STOPPED, ue.socket.recv(&mut buf))
                .await
                .expect("the downlink RRC reaches the UE")
                .unwrap();
            buf.truncate(len);
            if let Ok(RlsProtocolMessage::PduTransmission(pdu)) = codec::decode(&Bytes::from(buf)) {
                downlink.push(pdu.pdu[0]);
            }
        }
        assert_eq!(downlink, [0, 1, 2, 3, 4]);

        for n in 0..MESSAGES {
            assert_eq!(next_uplink_rrc(&mut rrc_rx).await, n.to_be_bytes());
        }
        assert_eq!(next_uplink(&mut gtp_rx).await, [7; 8]);
    }

    /// Packets PDCP held for reordering and releases at once, more than the GTP
    /// queue has room for: those that are not dropped keep their order.
    #[cfg(feature = "drb-pdcp")]
    #[tokio::test]
    async fn reordered_sdus_keep_their_order_when_some_are_dropped() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 2);
        let (mut ue, _) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        // The first PDU is lost, so the others wait for t-Reordering. They also
        // arrive out of order.
        let pdus: Vec<Bytes> = (0..=4u8).map(|n| ue.uplink_pdu(&[n; 8])).collect();
        for n in [3, 1, 4, 2] {
            ue.socket.send_to(&pdus[n], ue.gnb).await.unwrap();
        }
        wait_for_uplink_drops(&task_base, 2).await;
        assert_eq!(next_uplink(&mut gtp_rx).await, [1; 8]);
        assert_eq!(next_uplink(&mut gtp_rx).await, [2; 8]);
        ue.send_data(&[5; 8]).await;
        assert_eq!(next_uplink(&mut gtp_rx).await, [5; 8]);
        assert_eq!(task_base.user_plane_drops.uplink(), 2);
    }

    /// #347: the RLS records how far each UE it hears is, from the position in
    /// its heartbeat, for the NRPPa gNB Rx-Tx measurement.
    #[tokio::test]
    async fn a_heartbeat_records_the_ue_distance() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let distances = task_base.ue_distances.clone();
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
            sti: 0xFEED,
            sim_pos: SimCoord::new(30, 40, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        }));
        let measured = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");
                if let Some(d) = distances.get(0) {
                    return d;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the heartbeat's UE gets a distance");
        assert!((measured - 50.0).abs() < 1e-9, "{measured}");
    }

    /// #1066: a heartbeat goes up to a GEO satellite and its answer comes down again,
    /// 119.4 ms each way. On the ground after that, there is no way to wait for.
    #[tokio::test]
    async fn a_heartbeat_takes_the_way_to_the_satellite_and_back_1066() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let site = task_base.site.clone();
        site.switch_on(Some(nextgsim_common::satellite::Orbit::Geo));
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(
            nextgsim_rls::RlsHeartbeat::new(0xFEED),
        ));
        let answer = || async {
            let mut buf = [0u8; 256];
            let sent = Instant::now();
            ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");
            tokio::time::timeout(Duration::from_secs(10), ue.recv_from(&mut buf))
                .await
                .expect("an answer")
                .unwrap();
            sent.elapsed()
        };
        let way = answer().await;
        assert!(way >= Duration::from_millis(238), "{way:?}");

        // Sent while the cell is on the satellite, and heard on the ground: what is on
        // its way stays there, and what is sent later does not come before it.
        ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");
        let sent = Instant::now();
        tokio::time::sleep(Duration::from_millis(20)).await;
        site.switch_off();
        answer().await;
        assert!(sent.elapsed() >= Duration::from_millis(119));
    }

    /// nextgsim#483: once an energy-saving switch-off put the cell off the air,
    /// a UE heartbeat is neither tracked nor answered, and each one is counted.
    #[tokio::test]
    async fn an_off_air_cell_answers_no_heartbeat() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RlsTask::new(task_base);
        let hb = |sti| nextgsim_rls::RlsHeartbeat {
            sti,
            sim_pos: SimCoord::new(30, 40, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        };
        let src: SocketAddr = "127.0.0.1:4997".parse().unwrap();
        task.handle_heartbeat(0xA1, src, &hb(0xA1)).await;
        assert_eq!(task.ue_addresses.len(), 1, "on the air: the UE is detected");

        task.off_air = true;
        let other: SocketAddr = "127.0.0.1:4998".parse().unwrap();
        task.handle_heartbeat(0xB2, other, &hb(0xB2)).await;
        task.handle_heartbeat(0xB2, other, &hb(0xB2)).await;
        assert_eq!(
            task.ue_addresses.len(),
            1,
            "off the air: no new UE detected"
        );
        assert_eq!(task.off_air_dropped, 2);
    }

    /// Demo D442A (nextgsim#469 S2b): an acknowledged heartbeat gives the
    /// ISAC task an Echo of where the UE is and when, and nothing else, only
    /// while the demo is active (both gates on): none with no demo state, with
    /// the kill switch off, or off the air.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    #[tokio::test]
    async fn an_acknowledged_heartbeat_echoes_only_while_d442a_is_active() {
        use crate::tasks::IsacMessage;
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut sixg = task_base.init_6g_tasks(32);
        let mut task = RlsTask::new(task_base);
        let hb = |sti| nextgsim_rls::RlsHeartbeat::with_position_m(sti, [30.25, -40.0, 24.9]);
        let src: SocketAddr = "127.0.0.1:4997".parse().unwrap();

        task.d442a_demo = None;
        task.handle_heartbeat(0xA1, src, &hb(0xA1)).await;
        task.d442a_demo = Some(crate::demo::d442a_test_runtime(false, "honest"));
        task.handle_heartbeat(0xA1, src, &hb(0xA1)).await;
        assert!(sixg.isac_rx.try_recv().is_err(), "demo off: no Echo");

        task.d442a_demo = Some(crate::demo::d442a_test_runtime(true, "biased"));
        let before = crate::sene::unix_ms();
        task.handle_heartbeat(0xA1, src, &hb(0xA1)).await;
        let after = crate::sene::unix_ms();
        match sixg.isac_rx.try_recv() {
            Ok(TaskMessage::Message(IsacMessage::Echo {
                t_ms,
                sim_pos,
                velocity,
                #[cfg(feature = "demo-d442s-sense-to-connect")]
                ue_id,
            })) => {
                assert_eq!(velocity, None, "the heartbeat carried none");
                assert_eq!(sim_pos, (30.25, -40.0, 24.9), "to the millimetre");
                assert!((before..=after).contains(&t_ms), "{t_ms}");
                #[cfg(feature = "demo-d442s-sense-to-connect")]
                assert_eq!(ue_id, None, "D442S off: no UE id");
            }
            other => panic!("expected one Echo, got {other:?}"),
        }
        assert!(sixg.isac_rx.try_recv().is_err(), "one Echo per heartbeat");

        task.off_air = true;
        task.handle_heartbeat(0xA1, src, &hb(0xA1)).await;
        assert!(sixg.isac_rx.try_recv().is_err(), "off the air: no Echo");
    }

    /// nextgsim#491: the knowledge demo gets each answered heartbeat with its
    /// position to the millimetre, and no motion update.
    #[cfg(feature = "nextgsim-nkef")]
    #[tokio::test]
    async fn an_answered_heartbeat_reaches_the_knowledge_demo_with_its_position() {
        use crate::nkef::live::{Event, KnowledgeModeInTest};
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut sixg = task_base.init_6g_tasks(32);
        let mut task = RlsTask::new(task_base);
        let source = "127.0.0.1:9".parse().unwrap();
        let mut hear = async |update: bool| {
            let heartbeat = nextgsim_rls::RlsHeartbeat::with_position_m(0xAB, [62.375, 0.0, 0.0])
                .with_motion([2.5, 0.0, 0.0], update);
            task.handle_heartbeat(0xAB, source, &heartbeat).await;
            // D447A's own facts come here too while another test has it on.
            while let Ok(TaskMessage::Message(message)) = sixg.nkef_rx.try_recv() {
                if let crate::tasks::NkefMessage::Saw { event, .. } = message {
                    return Some(event);
                }
            }
            None
        };
        assert!(hear(false).await.is_none(), "the demo is off");
        let _mode = KnowledgeModeInTest::new("legacy");
        let Some(Event::Heartbeat { sti, x_m, rsrp_dbm }) = hear(false).await else {
            panic!("no heartbeat for NKEF");
        };
        assert_eq!((sti, x_m), (0xAB, 62.375));
        assert!(rsrp_dbm < 0);
        assert!(hear(true).await.is_none(), "a motion update");
    }

    /// nextgsim#825: a motion update gives sensing one Echo with the velocity,
    /// and nothing else: no answer to the UE, no measurement to the NWDAF, and
    /// no Echo from a UE the cell does not track or while off the air.
    #[cfg(feature = "demo-d442a-senf-tracking")]
    #[tokio::test]
    async fn a_motion_update_only_echoes() {
        use crate::tasks::IsacMessage;
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut sixg = task_base.init_6g_tasks(32);
        let mut task = RlsTask::new(task_base);
        task.d442a_demo = Some(crate::demo::d442a_test_runtime(true, "honest"));
        let gnb = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        task.socket = Some(Arc::new(gnb));
        let ue = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let src = ue.local_addr().unwrap();
        let hb = |update| {
            nextgsim_rls::RlsHeartbeat::with_position_m(0xA1, [30.0, -40.0, 25.0])
                .with_motion([2.5, 0.0, -0.5], update)
        };

        task.handle_heartbeat(0xA1, src, &hb(true)).await;
        assert!(task.ue_addresses.is_empty(), "an update detects no UE");
        assert!(sixg.isac_rx.try_recv().is_err(), "not a tracked UE");

        for update in [false, true] {
            task.handle_heartbeat(0xA1, src, &hb(update)).await;
            match sixg.isac_rx.try_recv() {
                Ok(TaskMessage::Message(IsacMessage::Echo {
                    sim_pos, velocity, ..
                })) => {
                    assert_eq!(sim_pos, (30.0, -40.0, 25.0));
                    assert_eq!(velocity, Some((2.5, 0.0, -0.5)));
                }
                other => panic!("expected one Echo, got {other:?}"),
            }
            assert!(sixg.isac_rx.try_recv().is_err(), "one Echo each");
        }
        let mut measured = 0;
        while sixg.nwdaf_rx.try_recv().is_ok() {
            measured += 1;
        }
        assert_eq!(measured, 1, "the heartbeat alone is a measurement");
        let mut buf = [0u8; 256];
        let wait = Duration::from_millis(200);
        assert!(tokio::time::timeout(wait, ue.recv_from(&mut buf))
            .await
            .is_ok());
        assert!(
            tokio::time::timeout(wait, ue.recv_from(&mut buf))
                .await
                .is_err(),
            "the heartbeat alone is answered"
        );

        task.off_air = true;
        task.handle_heartbeat(0xA1, src, &hb(true)).await;
        assert!(sixg.isac_rx.try_recv().is_err(), "off the air: no Echo");
    }

    /// Demo D442S (nextgsim#451): with D442S active too, the Echo carries the
    /// gNB-internal id of the UE heard, the one the RLS knows by its STI.
    #[cfg(feature = "demo-d442s-sense-to-connect")]
    #[tokio::test]
    async fn with_d442s_the_echo_names_the_ue_heard() {
        use crate::tasks::IsacMessage;
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut sixg = task_base.init_6g_tasks(32);
        let mut task = RlsTask::new(task_base);
        task.d442a_demo = Some(crate::demo::d442s_test_runtime("act"));
        let src: SocketAddr = "127.0.0.1:4997".parse().unwrap();
        for sti in [0xA1, 0xB2] {
            let hb = nextgsim_rls::RlsHeartbeat {
                sti,
                sim_pos: SimCoord::new(30, -40, 25),
                offset_mm: [0; 3],
                motion: None,
                globe_m: None,
            };
            task.handle_heartbeat(sti, src, &hb).await;
            let want = task.sti_to_ue_id.get(&sti).copied();
            assert!(want.is_some(), "the RLS knows STI {sti:#x}");
            match sixg.isac_rx.try_recv() {
                Ok(TaskMessage::Message(IsacMessage::Echo { ue_id, .. })) => {
                    assert_eq!(ue_id, want, "STI {sti:#x}");
                }
                other => panic!("expected one Echo, got {other:?}"),
            }
        }
    }

    /// Demo D442A: a full ISAC queue drops the Echo and counts it; the
    /// heartbeat is still answered (the RLS never waits on sensing).
    #[cfg(feature = "demo-d442a-senf-tracking")]
    #[tokio::test]
    async fn a_full_isac_queue_drops_the_echo() {
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let _sixg = task_base.init_6g_tasks(1);
        let mut task = RlsTask::new(task_base);
        task.d442a_demo = Some(crate::demo::d442a_test_runtime(true, "honest"));
        let hb = nextgsim_rls::RlsHeartbeat {
            sti: 0xA1,
            sim_pos: SimCoord::new(1, 2, 3),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        };
        let src: SocketAddr = "127.0.0.1:4997".parse().unwrap();
        for _ in 0..3 {
            task.handle_heartbeat(0xA1, src, &hb).await;
        }
        assert_eq!(task.echo_dropped, 2);
        assert_eq!(task.ue_addresses.len(), 1);
    }

    #[tokio::test]
    async fn a_late_segment_cannot_complete_an_sdu_t_reassembly_abandoned() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        // A heartbeat makes the cell tracker discover this "UE".
        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
            sti: 0xDEAD_BEEF,
            sim_pos: SimCoord::new(0, 0, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        }));
        ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");

        let data_pdu = |pdu: Vec<u8>| {
            codec::encode(&RlsProtocolMessage::PduTransmission(RlsPduTransmission {
                sti: 0xDEAD_BEEF,
                pdu_type: PduType::Data,
                pdu_id: 0,
                payload: 1, // PSI 1
                pdu: Bytes::from(pdu),
                c_rnti: None,
                srb: None,
            }))
        };
        let um = |si: nextgsim_rlc::SegmentationInfo, sn: u16, so: Option<u16>, data: Vec<u8>| {
            nextgsim_rlc::RlcUmPdu { si, sn, so, data }.encode_sn12()
        };

        // POSITIVE CONTROL first: a complete SDU must arrive at GTP. Without it
        // the negative assertion below would also pass if the heartbeat were
        // rejected or the data path were broken for an unrelated reason.
        ue.send_to(
            &data_pdu(um(
                nextgsim_rlc::SegmentationInfo::FullSdu,
                0,
                None,
                drb_sdu(vec![0xEE; 4], 0),
            )),
            gnb_addr,
        )
        .await
        .expect("complete SDU");
        let delivered = tokio::time::timeout(Duration::from_secs(2), gtp_rx.recv())
            .await
            .expect("the data path must deliver a complete SDU");
        assert!(
            matches!(
                delivered,
                Some(TaskMessage::Message(GtpMessage::DataPduDelivery { .. }))
            ),
            "expected the complete SDU at GTP, got {delivered:?}"
        );

        // Now only the FIRST segment of SN 1: the rest never arrives.
        ue.send_to(
            &data_pdu(um(
                nextgsim_rlc::SegmentationInfo::FirstSegment,
                1,
                None,
                vec![1, 2, 3, 4],
            )),
            gnb_addr,
        )
        .await
        .expect("first segment");

        // The run loop's periodic arm ticks every 500 ms and t-Reassembly is
        // 50 ms, so one tick is enough; two are allowed for scheduling slack.
        tokio::time::sleep(Duration::from_millis(1200)).await;

        // The last segment arrives after the SDU was abandoned.
        ue.send_to(
            &data_pdu(um(
                nextgsim_rlc::SegmentationInfo::LastSegment,
                1,
                Some(4),
                vec![5, 6],
            )),
            gnb_addr,
        )
        .await
        .expect("last segment");
        tokio::time::sleep(Duration::from_millis(200)).await;

        assert!(
            gtp_rx.try_recv().is_err(),
            "an SDU t-Reassembly abandoned must not be delivered by a late segment"
        );
    }

    /// nextgsim#467: no `shadowing:` block keeps the plain distance model; a
    /// block with σ > 0 shadows the tracker's level, keyed by this gNB's NCI.
    #[test]
    fn the_shadowing_block_decides_the_trackers_channel_model() {
        let origin = SimCoord::new(0, 0, 0);
        let off = build_cell_tracker(&test_config(), 0x10, origin);
        for x in [31, 62, 85, 119] {
            assert_eq!(off.estimate_dbm(&SimCoord::new(x, 0, 0)), -x, "σ 0: x={x}");
        }

        let mut cfg = test_config();
        cfg.shadowing = nextgsim_common::config::ShadowingConfig {
            sigma_db: 8.0,
            seed: 42,
            decorrelation_m: 20.0,
        };
        let on = build_cell_tracker(&cfg, 0x10, origin);
        let again = build_cell_tracker(&cfg, 0x10, origin);
        let other_gnb = build_cell_tracker(&cfg, 0x20, origin);
        let field = Shadowing::new(8.0, 42, 20.0, 0x10);
        let (mut moved, mut differs) = (0, 0);
        for x in 31..120 {
            let p = SimCoord::new(x, 0, 0);
            let level = on.estimate_dbm(&p);
            assert_eq!(level, (f64::from(-x) + field.offset_db(&p)).round() as i32);
            assert_eq!(level, again.estimate_dbm(&p), "a restart reproduces x={x}");
            moved += i32::from(level != -x);
            differs += i32::from(level != other_gnb.estimate_dbm(&p));
        }
        assert!(moved > 40, "σ 8 dB moved only {moved} levels");
        assert!(
            differs > 40,
            "another NCI is another field; {differs} differ"
        );
    }

    // ========================================================================
    // AM ARQ through the real task (#15)
    // ========================================================================

    /// A gNB RLS task whose PSI 5 bearer is RLC AM, bound and running its loop.
    fn am_config() -> GnbConfig {
        GnbConfig {
            rlc_am_psis: vec![5],
            ..test_config()
        }
    }

    /// #921, TS 38.322 §5.3.2: RRC hears once of a UE that acknowledges nothing on its AM
    /// bearers, and nothing of one that is lost: its retransmissions wait.
    #[tokio::test]
    async fn a_ue_that_acknowledges_nothing_is_reported_once_921() {
        use nextgsim_rlc::RlcAmConfig;
        let config = GnbConfig {
            rlc_am_psis: vec![1, 2],
            ..test_config()
        };
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task =
            RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind address"));
        task.ue_addresses.insert(1, "127.0.0.1:9".parse().unwrap());
        for (ue_id, drb_id) in [(1, 1), (1, 2), (2, 1)] {
            let rlc = task.rlc_entity_for(ue_id, drb_id, drb_id);
            rlc.apply_am_config(RlcAmConfig {
                t_poll_retransmit: Some(Duration::from_millis(1)),
                max_retx_threshold: 2.try_into().unwrap(),
                ..Default::default()
            });
            rlc.submit_sdu(vec![0x45; 20]);
            while rlc.build_pdu(MAC_GRANT_BYTES).is_some() {}
        }
        let mut reported = Vec::new();
        for _ in 0..6 {
            tokio::time::sleep(Duration::from_millis(3)).await;
            task.poll_rlc_timers().await;
            while let Ok(TaskMessage::Message(msg)) = rrc_rx.try_recv() {
                if let RrcMessage::MaxRetransmissions { ue_id } = msg {
                    reported.push(ue_id);
                }
            }
        }
        assert_eq!(reported, [1]);
    }

    #[test]
    fn only_a_configured_psi_gets_an_acknowledged_mode_entity() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(am_config(), 16);
        let mut task = RlsTask::new(task_base);

        // `(ue_id, drb_id, psi)`: the mode is decided by the PSI even though the entity
        // is keyed by the DRB identity, because `rlc_am_psis` is a list of sessions.
        assert_eq!(
            task.rlc_entity_for(1, 5, 5).mode,
            RlcMode::AcknowledgedMode,
            "PSI 5 is configured for AM"
        );
        assert_eq!(
            task.rlc_entity_for(1, 1, 1).mode,
            RlcMode::UnacknowledgedMode,
            "an unlisted PSI keeps the UM default"
        );
    }

    /// #994, TS 38.322 §5.1.2, TS 38.323 §5.1.2: a reconfiguration with sync restarts
    /// the DRBs of that UE, as at the UE, and of no other.
    #[test]
    fn a_reconfiguration_with_sync_restarts_the_drbs_of_the_ue_994() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);
        for ue in [1, 2] {
            task.register_session_drbs(ue, 5, &[5]);
            task.rlc_entity_for(ue, 5, 5);
            #[cfg(feature = "drb-pdcp")]
            {
                let pdcp = task.pdcp_entity_for(ue, 5);
                pdcp.submit_sdu(b"packet", 0);
                pdcp.take_transmittable(0);
            }
        }
        task.reestablish_drbs(1, None);
        assert!(!task.rlc_entities.contains_key(&(1, 5)));
        assert!(task.rlc_entities.contains_key(&(2, 5)));
        assert_eq!(task.psi_for_drb(1, 5), 5, "the DRB stays");
        #[cfg(feature = "drb-pdcp")]
        {
            assert_eq!(task.pdcp_entity_for(1, 5).tx_count_for_next_sdu(), 0);
            assert_eq!(task.pdcp_entity_for(2, 5).tx_count_for_next_sdu(), 1);
        }
    }

    /// **#683**: a GBR DRB whose first packet is uplink goes to its own PDU
    /// session, with the RLC mode the DRB setup stated. The session's second DRB
    /// is `allocate_drbs`' GBR identity (PSI + 16 with `sdap-dataplane`), not the
    /// PSI. Before, an unregistered bearer fell back to its DRB identity as the
    /// PSI: the SDU went to "PDU session 17", and the RLC entity was created UM
    /// (17 is not in `rlc_am_psis`) while the setup had told the UE AM.
    #[tokio::test]
    async fn a_gbr_drbs_first_uplink_packet_reaches_its_own_session_683() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(
                GnbConfig {
                    rlc_am_psis: vec![1],
                    ..test_config()
                },
                16,
            );
        let mut task =
            RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind address"));
        task.init_socket().await.expect("RLS socket");
        let gbr = i32::from(nextgsim_gtp::qfi_drb::allocate_drbs(1).gbr_drb_id);
        assert_ne!(gbr, 1, "precondition: the GBR DRB is not the PSI");
        task.register_session_drbs(1, 1, &[1, gbr]);

        // What the UE sends on the GBR DRB: an AM PDU, as the setup stated.
        let mut ue_rlc = RlcEntity::new(RlcMode::AcknowledgedMode, DRB_RLC_SN_SIZE);
        ue_rlc.submit_sdu(drb_sdu(vec![0x45; 20], 0));
        let pdu = RlsPduTransmission {
            sti: 0,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: gbr as u32,
            pdu: Bytes::from(ue_rlc.build_pdu(MAC_GRANT_BYTES).expect("an AM PDU")),
            c_rnti: None,
            srb: None,
        };
        task.handle_uplink_data(1, &pdu).await;

        assert_eq!(
            task.rlc_entities[&(1, gbr)].mode,
            RlcMode::AcknowledgedMode,
            "the mode the DRB setup stated for PDU session 1"
        );
        match gtp_rx.try_recv() {
            Ok(TaskMessage::Message(GtpMessage::DataPduDelivery {
                ue_id,
                psi,
                qfi,
                pdu,
            })) => {
                assert_eq!((ue_id, psi), (1, 1), "PDU session 1's tunnel");
                assert_eq!(qfi, sent_qfi(), "the flow of the SDAP header (#870)");
                assert_eq!(pdu.data(), &[0x45; 20][..]);
            }
            other => panic!("expected the SDU at GTP, got {other:?}"),
        }
    }

    /// #938: the COUNTs of the last packets, seen from the UE: its uplink is what this
    /// gNB received. Only the DRBs of the UE asked for.
    #[cfg(feature = "drb-pdcp")]
    #[tokio::test]
    async fn the_counts_of_a_ues_drbs_938() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);
        let mut ue = Pdcp::new(PdcpConfig::default());
        for _ in 0..3 {
            ue.submit_sdu(&[0x45; 20], 0);
        }
        for pdu in ue.take_transmittable(0) {
            task.pdcp_entity_for(1, 1)
                .receive_pdu(&pdu, 0)
                .expect("a PDU");
        }
        for _ in 0..5 {
            task.pdcp_entity_for(1, 1).submit_sdu(&[0x45; 20], 0);
        }
        task.pdcp_entity_for(2, 4);
        let count = |drb_id, uplink, downlink| CountInfo {
            drb_id,
            uplink,
            downlink,
        };
        assert_eq!(task.drb_counts(1), [count(1, 2, 4)]);
        assert_eq!(task.drb_counts(2), [count(4, 0, 0)], "nothing carried yet");
        assert!(task.drb_counts(3).is_empty());
    }

    /// #901: with the command of an N2 handover the DRBs in RLC AM stop, and their status
    /// goes to RRC once. The others go on. A re-establishment or a release ends it.
    #[cfg(feature = "drb-pdcp")]
    #[tokio::test]
    async fn the_drbs_of_a_leaving_ue_stop_and_give_their_status_901() {
        use nextgsim_ngap::procedures::ran_status_transfer::{DrbStatus, PdcpCount};
        for returned in [true, false] {
            let config = GnbConfig {
                rlc_am_psis: vec![1],
                ..test_config()
            };
            let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let drops = task_base.user_plane_drops.clone();
            let mut task = RlsTask::new(task_base);
            let address = "127.0.0.1:9".parse().expect("address");
            task.ue_addresses.insert(1, address);
            task.freeze_drbs(1);
            assert!(rrc_rx.try_recv().is_err(), "no DRB, so no status");
            for ue in [1, 2] {
                task.register_session_drbs(ue, 1, &[1]);
                task.register_session_drbs(ue, 2, &[2]);
            }
            let packet = || OctetString::from_slice(&[0x45; 20]);
            let next = |task: &RlsTask, drb| task.pdcp_entities[&(1, drb)].tx_count_for_next_sdu();
            for drb in [1, 1, 1, 2] {
                task.handle_downlink_data(1, drb, drb, packet()).await;
            }
            let mut ue = Pdcp::new(PdcpConfig::default());
            for _ in 0..2 {
                ue.submit_sdu(&[0x45; 20], 0);
            }
            for pdu in ue.take_transmittable(0) {
                let entity = task.pdcp_entity_for(1, 1);
                entity.receive_pdu(&pdu, 0).expect("a PDU");
            }
            task.pdcp_entity_for(2, 1);

            task.freeze_drbs(1);
            match rrc_rx.try_recv() {
                Ok(TaskMessage::Message(RrcMessage::DrbsFrozen { ue_id: 1, drbs })) => {
                    let status = DrbStatus {
                        drb_id: 1,
                        uplink: PdcpCount::Sn12(2),
                        downlink: PdcpCount::Sn12(3),
                    };
                    assert_eq!(drbs, [status]);
                }
                other => panic!("{other:?}"),
            }
            for drb in [1, 2] {
                task.handle_downlink_data(1, drb, drb, packet()).await;
            }
            assert_eq!(drops.downlink(), 1);
            assert_eq!(next(&task, 1), 3, "no SN after the status");
            assert_eq!(next(&task, 2), 2, "RLC UM: no status, and it goes on");

            if returned {
                task.reestablish_drbs(1, None);
                let before = next(&task, 1);
                task.handle_downlink_data(1, 1, 1, packet()).await;
                assert_eq!(next(&task, 1), before + 1);
                assert_eq!(drops.downlink(), 1);
            } else {
                task.release_ue_drbs(1);
            }
            assert!(task.frozen_drbs.is_empty());
        }
    }

    /// #988: a released DRB has no entity any more, and what still comes on it makes
    /// none, until it is set up again. The other DRBs of the UE stay.
    #[tokio::test]
    async fn a_released_drb_has_no_entities_until_it_is_set_up_again_988() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);
        task.ue_addresses
            .insert(1, "127.0.0.1:9".parse().expect("address"));
        task.register_session_drbs(1, 1, &[1]);
        task.register_session_drbs(1, 2, &[2]);
        for drb in [1, 2] {
            task.handle_downlink_data(1, drb, drb, OctetString::from_slice(&[0x45; 20]))
                .await;
        }
        assert_eq!(task.rlc_entities.len(), 2);

        task.release_session_drbs(1, &[1]);
        assert!(!task.drb_to_psi.contains_key(&(1, 1)));
        let mut ue_rlc = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        ue_rlc.submit_sdu(vec![0x45; 20]);
        let late = RlsPduTransmission {
            sti: 0,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: 1,
            pdu: Bytes::from(ue_rlc.build_pdu(MAC_GRANT_BYTES).expect("a PDU")),
            c_rnti: None,
            srb: None,
        };
        task.handle_uplink_data(1, &late).await;
        task.handle_downlink_data(1, 1, 1, OctetString::from_slice(&[0x45; 20]))
            .await;
        assert!(gtp_rx.try_recv().is_err());
        let left: Vec<_> = task.rlc_entities.keys().copied().collect();
        assert_eq!(left, vec![(1, 2)]);
        #[cfg(feature = "drb-pdcp")]
        assert!(!task.pdcp_entities.contains_key(&(1, 1)));

        task.register_session_drbs(1, 3, &[1]);
        assert!(!task.is_released(1, 1));
        assert_eq!(task.psi_for_drb(1, 1), 3);
        task.release_session_drbs(1, &[1]);
        task.release_ue_drbs(1);
        assert!(!task.is_released(1, 1), "the id can be another UE's");
    }

    /// **#683**, **#988**: a DRB that is set up starts with a new RLC entity, in the
    /// session's mode, whatever was there under its identity.
    #[test]
    fn a_drb_setup_replaces_an_entity_of_the_bearers_previous_use_683() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) = GnbTaskBase::new(
            GnbConfig {
                rlc_am_psis: vec![1],
                ..test_config()
            },
            16,
        );
        let mut task = RlsTask::new(task_base);
        let gbr = i32::from(nextgsim_gtp::qfi_drb::allocate_drbs(1).gbr_drb_id);

        // DRB `gbr` carried "its own" session before (the fallback's UM entity),
        // and DRB 1 already carries PDU session 1.
        task.rlc_entity_for(1, gbr, gbr);
        task.rlc_entity_for(1, 1, 1).submit_sdu(vec![1, 2, 3]);
        task.register_session_drbs(1, 1, &[1, gbr]);

        assert!(task.rlc_entities.is_empty());
        assert_eq!(task.psi_for_drb(1, gbr), 1);
        assert_eq!(
            task.rlc_entity_for(1, gbr, task.psi_for_drb(1, gbr)).mode,
            RlcMode::AcknowledgedMode,
            "the next packet creates it in the session's mode"
        );
    }

    /// A poll must be answered from the receive path, not by waiting for the run
    /// loop's periodic tick: the tick is 500 ms and the sender's
    /// `t-PollRetransmit` is 45 ms, so a tick-only answer would have the sender
    /// re-poll ten times before hearing anything.
    #[tokio::test]
    async fn a_poll_is_answered_without_waiting_for_the_timer_tick() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(am_config(), 32);
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
            sti: 0x0BAD_CAFE,
            sim_pos: SimCoord::new(0, 0, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        }));
        ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");

        let mut ue_rlc = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        ue_rlc.submit_sdu(vec![0xD1u8; 16]);
        let polled = ue_rlc.build_pdu(64).expect("a polled AM PDU");
        let framed = codec::encode(&RlsProtocolMessage::PduTransmission(RlsPduTransmission {
            sti: 0x0BAD_CAFE,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: 5,
            pdu: Bytes::from(polled),
            c_rnti: None,
            srb: None,
        }));
        ue.send_to(&framed, gnb_addr).await.unwrap();

        // 150 ms: far above loopback latency, far below the 500 ms tick.
        let status = tokio::time::timeout(Duration::from_millis(150), async {
            loop {
                let mut buf = vec![0u8; UDP_BUFFER_SIZE];
                let len = ue.recv(&mut buf).await.expect("recv");
                buf.truncate(len);
                if let Ok(RlsProtocolMessage::PduTransmission(pdu)) =
                    codec::decode(&Bytes::from(buf))
                {
                    if pdu.pdu_type == PduType::Data && (pdu.pdu[0] & 0x80) == 0 {
                        return pdu.pdu.to_vec();
                    }
                }
            }
        })
        .await
        .expect("the poll must be answered from the receive path");

        let decoded = nextgsim_rlc::RlcStatusPdu::decode_sn12(&status).unwrap();
        assert_eq!(decoded.ack_sn, 1, "the polled SDU is acknowledged");
    }

    /// #919: a STATUS report that NACKs an SDU is acted on at once, not at the
    /// next 500 ms tick. The SDUs a full transmitting window held back go out the
    /// same way when a report opens it.
    #[tokio::test]
    async fn a_status_report_is_acted_on_from_the_receive_path_919() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(am_config(), 32);
        let mut task = RlsTask::new(task_base);
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        let ue = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        task.ue_addresses.insert(1, ue.local_addr().unwrap());

        for _ in 0..2 {
            task.handle_downlink_data(1, 5, 5, OctetString::from_slice(&[0x45; 20]))
                .await;
        }
        let nack =
            nextgsim_rlc::RlcStatusPdu::with_nacks(2, vec![nextgsim_rlc::RlcStatusNack::sdu(0)]);
        let pdu = RlsPduTransmission {
            sti: 0,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: 5,
            pdu: Bytes::from(nack.encode_sn12()),
            c_rnti: None,
            srb: None,
        };
        task.handle_uplink_data(1, &pdu).await;

        let mut sns = Vec::new();
        for _ in 0..3 {
            let mut buf = vec![0u8; UDP_BUFFER_SIZE];
            let len = tokio::time::timeout(Duration::from_secs(2), ue.recv(&mut buf))
                .await
                .expect("two SDUs and one retransmission")
                .unwrap();
            buf.truncate(len);
            let Ok(RlsProtocolMessage::PduTransmission(sent)) = codec::decode(&Bytes::from(buf))
            else {
                panic!("not a PDU transmission");
            };
            sns.push(nextgsim_rlc::RlcAmPdu::decode_sn12(&sent.pdu).unwrap().sn);
        }
        assert_eq!(sns, [0, 1, 0]);
    }

    /// The AM loop end to end through the running task, with a PDU dropped on
    /// purpose: the gNB must NACK it, the peer must resend it on the strength of
    /// that NACK alone, and the SDU must then reach GTP.
    ///
    /// The "UE" here is a plain socket plus its own `RlcEntity`, so both sides of
    /// the ARQ exchange are real RLC code and only the loss is simulated.
    #[tokio::test]
    async fn an_am_bearer_recovers_a_dropped_pdu_through_the_task() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(am_config(), 32);
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        // Discovery, so the gNB knows where to send the STATUS report back.
        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
            sti: 0x0BAD_F00D,
            sim_pos: SimCoord::new(0, 0, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        }));
        ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");

        // The UE side of the AM bearer, with its own entity.
        let mut ue_rlc = RlcEntity::new(RlcMode::AcknowledgedMode, SnSize::Sn12);
        // Each RLC SDU is what a DRB carries: a PDCP PDU with the feature on, the
        // bare payload without it. Their PDCP SNs are 0, 1, 2, so PDCP delivers
        // them in order rather than treating the second as a duplicate.
        let sdus: Vec<Vec<u8>> = (0..3u8)
            .map(|i| drb_sdu(vec![0xC0 + i; 20], u32::from(i)))
            .collect();
        for sdu in &sdus {
            ue_rlc.submit_sdu(sdu.clone());
        }
        let pdus: Vec<Vec<u8>> = std::iter::from_fn(|| ue_rlc.build_pdu(64)).collect();
        assert_eq!(pdus.len(), 3);

        let wrap = |pdu: Vec<u8>| {
            codec::encode(&RlsProtocolMessage::PduTransmission(RlsPduTransmission {
                sti: 0x0BAD_F00D,
                pdu_type: PduType::Data,
                pdu_id: 0,
                payload: 5, // PSI 5 — the AM bearer
                pdu: Bytes::from(pdu),
                c_rnti: None,
                srb: None,
            }))
        };

        // Drop SN 1 on the way up.
        ue.send_to(&wrap(pdus[0].clone()), gnb_addr).await.unwrap();
        ue.send_to(&wrap(pdus[2].clone()), gnb_addr).await.unwrap();

        // WITHOUT `drb-pdcp` two SDUs arrive now and the lost one follows after the
        // retransmission -- so the upper layer sees 0, 2, 1, which is exactly the
        // out-of-order delivery issue #33 exists to fix.
        //
        // WITH the feature PDCP delivers in COUNT order, so only SDU 0 arrives now
        // and SDUs 1 and 2 both follow once the retransmission fills the gap.
        //
        // Rather than asserting a different count per configuration, the payloads
        // are collected and their ORDER asserted at the end: that is the property
        // that actually differs, and asserting it is the point.
        let mut delivered_payloads: Vec<Vec<u8>> = Vec::new();
        let expected_now = if cfg!(feature = "drb-pdcp") { 1 } else { 2 };
        for _ in 0..expected_now {
            let delivered = tokio::time::timeout(Duration::from_secs(3), gtp_rx.recv())
                .await
                .expect("the received SDUs must reach GTP");
            match delivered {
                Some(TaskMessage::Message(GtpMessage::DataPduDelivery { pdu, .. })) => {
                    delivered_payloads.push(pdu.data().to_vec());
                }
                other => panic!("expected an SDU at GTP, got {other:?}"),
            }
        }

        // The poll on SN 2 is answered with an ACK-only report first: TS 38.322
        // §5.2.3.2.3 advances RX_Highest_Status only over SDUs that ARE received,
        // so the gap is not reported until the gNB's t-Reassembly declares it
        // lost (§5.2.3.2.4) and the run loop's tick sends the second report.
        let (reports, status) = tokio::time::timeout(Duration::from_secs(3), async {
            let mut reports = 0usize;
            loop {
                let mut buf = vec![0u8; UDP_BUFFER_SIZE];
                let len = ue.recv(&mut buf).await.expect("recv");
                buf.truncate(len);
                let Ok(RlsProtocolMessage::PduTransmission(pdu)) = codec::decode(&Bytes::from(buf))
                else {
                    continue;
                };
                if pdu.pdu_type != PduType::Data || (pdu.pdu[0] & 0x80) != 0 {
                    continue;
                }
                reports += 1;
                let decoded = nextgsim_rlc::RlcStatusPdu::decode_sn12(&pdu.pdu)
                    .expect("a decodable STATUS report");
                if !decoded.nacks.is_empty() {
                    return (reports, pdu.pdu.to_vec());
                }
            }
        })
        .await
        .expect("the gNB must send a STATUS report naming the gap");
        assert!(
            reports >= 2,
            "the poll should be answered before the timer reports the gap, got {reports} report(s)"
        );

        let decoded = nextgsim_rlc::RlcStatusPdu::decode_sn12(&status).unwrap();
        assert_eq!(
            decoded.nacks.iter().map(|n| n.nack_sn).collect::<Vec<_>>(),
            vec![1],
            "the STATUS report must NACK exactly the dropped SN"
        );

        // The NACK alone drives the retransmission — no manual request.
        ue_rlc.receive_pdu(&status);
        let retx = ue_rlc
            .build_pdu(64)
            .expect("the NACK must schedule the retransmission");
        ue.send_to(&wrap(retx), gnb_addr).await.unwrap();

        // The retransmission releases the rest: one SDU without the feature, two
        // with it (the recovered one plus the one that was waiting behind it).
        let expected_after = if cfg!(feature = "drb-pdcp") { 2 } else { 1 };
        for _ in 0..expected_after {
            let recovered = tokio::time::timeout(Duration::from_secs(3), gtp_rx.recv())
                .await
                .expect("the retransmitted SDU must reach GTP");
            match recovered {
                Some(TaskMessage::Message(GtpMessage::DataPduDelivery { psi, pdu, .. })) => {
                    assert_eq!(psi, 5);
                    delivered_payloads.push(pdu.data().to_vec());
                }
                other => panic!("expected the recovered SDU at GTP, got {other:?}"),
            }
        }

        // Every SDU arrived intact, in both configurations.
        assert_eq!(delivered_payloads.len(), 3);
        let payload_of = |i: u8| vec![0xC0 + i; 20];
        let mut sorted = delivered_payloads.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            vec![payload_of(0), payload_of(1), payload_of(2)],
            "all three payloads must arrive intact"
        );

        // AND THE ORDER IS THE POINT OF ISSUE #33.
        #[cfg(feature = "drb-pdcp")]
        assert_eq!(
            delivered_payloads,
            vec![payload_of(0), payload_of(1), payload_of(2)],
            "PDCP must deliver in COUNT order even though SN 1 arrived last"
        );
        #[cfg(not(feature = "drb-pdcp"))]
        assert_eq!(
            delivered_payloads,
            vec![payload_of(0), payload_of(2), payload_of(1)],
            "without PDCP the upper layer sees the recovered SDU last -- the \
             out-of-order delivery this feature fixes"
        );
    }

    /// A gap at the END of a flow is released by the periodic PDCP tick, not by
    /// the arrival of another PDU (issue #33).
    ///
    /// The case that needs a tick at all: PDCP's `t-Reordering` is otherwise only
    /// evaluated inside `receive_pdu`, so an SDU stuck behind a lost one with no
    /// traffic following it would be held forever -- the very thing the reordering
    /// timer exists to bound.
    #[cfg(feature = "drb-pdcp")]
    #[tokio::test]
    async fn a_trailing_reordering_gap_is_released_by_the_periodic_tick() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
            sti: 0x0C0F_FEE0,
            sim_pos: SimCoord::new(0, 0, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        }));
        ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");

        // Send PDCP SN 1 only, and then nothing at all. SN 0 never arrives, so
        // in-order delivery cannot release SN 1 until the timer gives up.
        let rlc = nextgsim_rlc::RlcUmPdu {
            si: nextgsim_rlc::SegmentationInfo::FullSdu,
            sn: 0,
            so: None,
            data: drb_sdu(vec![0x7F; 16], 1),
        }
        .encode_sn12();
        let framed = codec::encode(&RlsProtocolMessage::PduTransmission(RlsPduTransmission {
            sti: 0x0C0F_FEE0,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: 1, // PSI 1
            pdu: Bytes::from(rlc),
            c_rnti: None,
            srb: None,
        }));
        ue.send_to(&framed, gnb_addr).await.expect("the lone PDU");

        // Nothing may arrive before t-Reordering expires: the SDU is behind a gap.
        assert!(
            tokio::time::timeout(Duration::from_millis(300), gtp_rx.recv())
                .await
                .is_err(),
            "an SDU behind a gap must NOT be delivered before t-Reordering expires"
        );

        // The default t-Reordering is 1 s and the task ticks every 500 ms, so the
        // release lands within about 1.5 s.
        let released = tokio::time::timeout(Duration::from_secs(4), gtp_rx.recv())
            .await
            .expect("the periodic tick must release the SDU t-Reordering gave up on");
        match released {
            Some(TaskMessage::Message(GtpMessage::DataPduDelivery { qfi, pdu, .. })) => {
                assert_eq!(pdu.data(), &vec![0x7F; 16][..], "released intact");
                assert_eq!(qfi, sent_qfi(), "the flow of the SDAP header (#870)");
            }
            other => panic!("expected the released SDU at GTP, got {other:?}"),
        }
    }

    /// #614: a UE PDCP entity configured with `sn-GapReport` discards COUNT 0
    /// while COUNT 1 is held, and sends a PDCP SN gap report (TS 38.323 §5.16.1)
    /// ahead of COUNT 1. The gNB delivers COUNT 1 to GTP as it arrives (§5.16.2)
    /// rather than after `t-Reordering`, the ~1.5 s the test above waits.
    #[cfg(feature = "drb-pdcp")]
    #[tokio::test]
    async fn an_sn_gap_report_releases_the_sdu_behind_a_ue_discard_at_once_614() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let (mut task, gnb_addr) = RlsTask::on_free_port(task_base).await;
        tokio::spawn(async move { task.run(rls_rx).await });

        let heartbeat = codec::encode(&RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat {
            sti: 0x0C0F_FEE0,
            sim_pos: SimCoord::new(0, 0, 0),
            offset_mm: [0; 3],
            motion: None,
            globe_m: None,
        }));
        ue.send_to(&heartbeat, gnb_addr).await.expect("heartbeat");

        let payload = vec![0x6E; 16];
        #[cfg(feature = "sdap-dataplane")]
        let sdu = nextgsim_pdcp::sdap::build_ul_pdu(TEST_QFI, &payload)
            .expect("a test QFI must fit the 6-bit SDAP field");
        #[cfg(not(feature = "sdap-dataplane"))]
        let sdu = payload.clone();
        let mut ue_pdcp = nextgsim_pdcp::Pdcp::new(nextgsim_pdcp::PdcpConfig {
            discard_timer_ms: Some(10),
            sn_gap_report: true,
            ..nextgsim_pdcp::PdcpConfig::default()
        });
        ue_pdcp.submit_sdu(b"discarded", 0);
        ue_pdcp.submit_sdu(&sdu, 5);
        let sent = ue_pdcp.take_transmittable(10);
        assert_eq!(sent.len(), 2, "the gap report, then COUNT 1");

        for (sn, pdcp_pdu) in (0u16..).zip(sent) {
            let rlc = nextgsim_rlc::RlcUmPdu {
                si: nextgsim_rlc::SegmentationInfo::FullSdu,
                sn,
                so: None,
                data: pdcp_pdu,
            }
            .encode_sn12();
            let framed = codec::encode(&RlsProtocolMessage::PduTransmission(RlsPduTransmission {
                sti: 0x0C0F_FEE0,
                pdu_type: PduType::Data,
                pdu_id: u32::from(sn),
                payload: 1, // PSI 1
                pdu: Bytes::from(rlc),
                c_rnti: None,
                srb: None,
            }));
            ue.send_to(&framed, gnb_addr).await.expect("an uplink PDU");
        }

        // Well inside t-Reordering (1 s) and the 500 ms tick.
        let delivered = tokio::time::timeout(Duration::from_millis(300), gtp_rx.recv())
            .await
            .expect("COUNT 1 must reach GTP on arrival, not after t-Reordering");
        match delivered {
            Some(TaskMessage::Message(GtpMessage::DataPduDelivery { pdu, .. })) => {
                assert_eq!(pdu.data(), &payload[..], "delivered intact");
            }
            other => panic!("expected COUNT 1 at GTP, got {other:?}"),
        }
    }

    /// The uplink direction keys the same way, so two sessions reassembling at
    /// once do not share one buffer: both hold their own SN 0 partial SDU.
    #[tokio::test]
    async fn two_pdu_sessions_reassemble_in_separate_buffers() {
        let mut task = broadcasting_task().await;

        let first_segment = nextgsim_rlc::RlcUmPdu {
            si: nextgsim_rlc::SegmentationInfo::FirstSegment,
            sn: 0,
            so: None,
            data: vec![1, 2, 3, 4],
        }
        .encode_sn12();

        for psi in [1u32, 5u32] {
            let pdu = RlsPduTransmission {
                sti: 0,
                pdu_type: PduType::Data,
                pdu_id: 0,
                payload: psi,
                pdu: Bytes::from(first_segment.clone()),
                c_rnti: None,
                srb: None,
            };
            task.handle_uplink_data(1, &pdu).await;
        }

        assert_eq!(task.rlc_entities.len(), 2, "one entity per (UE, bearer)");
        for (key, entity) in &task.rlc_entities {
            assert_eq!(
                entity.reassembly_buffer_len(),
                1,
                "{key:?} must hold its own partial SDU"
            );
        }
    }

    // ------------------------------------------------------------------------
    // NWDAF forwarding (issue #18)
    // ------------------------------------------------------------------------

    /// An RLS task with 6G handles wired, plus the NWDAF receiver to observe.
    fn rls_task_with_nwdaf() -> (RlsTask, mpsc::Receiver<TaskMessage<NwdafMessage>>) {
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let sixg = task_base.init_6g_tasks(16);
        (RlsTask::new(task_base), sixg.nwdaf_rx)
    }

    #[tokio::test]
    async fn a_heartbeat_forwards_a_real_rsrp_and_position_to_nwdaf() {
        let (mut task, mut nwdaf_rx) = rls_task_with_nwdaf();
        // The UE has to be known to the tracker before its measurement has an id
        // to be reported under.
        task.sti_to_ue_id.insert(0xABCD, 7);

        let heartbeat =
            nextgsim_rls::RlsHeartbeat::with_position(0xABCD, SimCoord::new(10, 20, 30));
        let ack = RlsHeartbeatAck::with_dbm(0xABCD, -87);
        task.forward_measurement_to_nwdaf(0xABCD, &ack, &heartbeat)
            .await;

        let Some(TaskMessage::Message(NwdafMessage::UeMeasurement {
            ue_id,
            rsrp,
            rsrq,
            position,
        })) = nwdaf_rx.recv().await
        else {
            panic!("a heartbeat must produce a UE measurement");
        };
        assert_eq!(ue_id, 7);
        // The channel model's dBm, not a placeholder: -87 is what the ack carried.
        assert_eq!(rsrp, Some(-87.0));
        // RSRQ stays absent rather than invented -- RLS models no interference.
        assert_eq!(rsrq, None);
        assert_eq!(position, (10.0, 20.0, 30.0));
    }

    /// #524 review: with shadowing on, the NWDAF is fed exactly the shadowed
    /// level the ack carries, not a level recomputed from the distance. The real
    /// heartbeat path, from the tracker to the NWDAF channel.
    #[tokio::test]
    async fn with_shadowing_the_nwdaf_feed_is_the_shadowed_ack_level() {
        let mut cfg = test_config();
        cfg.shadowing = nextgsim_common::config::ShadowingConfig {
            sigma_db: 8.0,
            seed: 42,
            decorrelation_m: 20.0,
        };
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(cfg.clone(), 16);
        let sixg = task_base.init_6g_tasks(16);
        let mut nwdaf_rx = sixg.nwdaf_rx;
        let mut task = RlsTask::new(task_base);
        let expected_tracker = build_cell_tracker(&cfg, task.sti, SimCoord::new(0, 0, 0));

        let mut shadowed = 0;
        for x in (35..100).step_by(5) {
            let pos = SimCoord::new(x, 0, 0);
            let (ack, _) = task.cell_tracker.process_heartbeat(
                0xABCD,
                "127.0.0.1:5000".parse().unwrap(),
                &nextgsim_rls::RlsHeartbeat::with_position(0xABCD, pos),
            );
            let ack = ack.expect("in range");
            task.sti_to_ue_id.insert(0xABCD, 7);
            let heartbeat = nextgsim_rls::RlsHeartbeat::with_position(0xABCD, pos);
            task.forward_measurement_to_nwdaf(0xABCD, &ack, &heartbeat)
                .await;
            let Some(TaskMessage::Message(NwdafMessage::UeMeasurement { rsrp, .. })) =
                nwdaf_rx.recv().await
            else {
                panic!("a heartbeat must produce a UE measurement");
            };
            let level = expected_tracker.estimate_dbm(&pos);
            assert_eq!(
                ack.dbm, level,
                "the ack carries the shadowed level at x={x}"
            );
            assert_eq!(
                rsrp,
                Some(level as f32),
                "the NWDAF gets the ack's level at x={x}"
            );
            shadowed += i32::from(level != -x);
        }
        assert!(
            shadowed > 5,
            "σ 8 dB must shadow the feed; {shadowed} of 13 differ"
        );
    }

    #[tokio::test]
    async fn a_heartbeat_from_an_unadmitted_ue_reports_nothing() {
        // Reporting under a placeholder id would merge two UEs' histories.
        let (mut task, mut nwdaf_rx) = rls_task_with_nwdaf();
        let heartbeat = nextgsim_rls::RlsHeartbeat::with_position(0x1111, SimCoord::new(1, 2, 3));
        let ack = RlsHeartbeatAck::with_dbm(0x1111, -70);
        task.forward_measurement_to_nwdaf(0x1111, &ack, &heartbeat)
            .await;

        assert!(nwdaf_rx.try_recv().is_err(), "no id, no measurement");
    }

    #[tokio::test]
    async fn a_cell_load_report_carries_the_measured_traffic_and_the_live_ue_count() {
        let (mut task, mut nwdaf_rx) = rls_task_with_nwdaf();
        task.ue_addresses
            .insert(1, "127.0.0.1:1000".parse().unwrap());
        task.ue_addresses
            .insert(2, "127.0.0.1:1001".parse().unwrap());
        task.load_window_octets = 125_000; // 1 Mbit
        task.load_window_start = Instant::now() - Duration::from_secs(1);

        task.report_cell_load_to_nwdaf().await;

        let Some(TaskMessage::Message(NwdafMessage::CellLoad {
            cell_id,
            prb_usage,
            connected_ues,
            throughput_mbps,
        })) = nwdaf_rx.recv().await
        else {
            panic!("the load timer must produce a cell load report");
        };
        assert_eq!(cell_id, test_config().cell_id() as i32);
        // No PRB scheduler exists, so this must NOT carry a fabricated figure.
        assert_eq!(prb_usage, None);
        assert_eq!(connected_ues, 2);
        // 125 000 octets over ~1 s is ~1 Mbps. Bounded rather than exact because
        // the window is real elapsed time.
        let mbps = throughput_mbps.expect("measured throughput");
        assert!(
            (0.9..1.2).contains(&mbps),
            "expected ~1 Mbps from 125 000 octets in ~1 s, got {mbps}"
        );
    }

    #[tokio::test]
    async fn a_reported_window_is_not_counted_again_in_the_next_one() {
        let (mut task, mut nwdaf_rx) = rls_task_with_nwdaf();
        task.load_window_octets = 100_000;
        task.load_window_start = Instant::now() - Duration::from_secs(1);
        task.report_cell_load_to_nwdaf().await;
        let _ = nwdaf_rx.recv().await;

        // Second window, no traffic: the counter must have been reset, so this
        // reports zero rather than re-reporting the first window's octets.
        task.load_window_start = Instant::now() - Duration::from_secs(1);
        task.report_cell_load_to_nwdaf().await;

        let Some(TaskMessage::Message(NwdafMessage::CellLoad {
            throughput_mbps, ..
        })) = nwdaf_rx.recv().await
        else {
            panic!("a second report is due");
        };
        assert_eq!(throughput_mbps, Some(0.0), "the window must have reset");
    }

    /// Receives every RLS PDU transmission that reaches `socket` until it goes
    /// quiet, and returns the RLC PDU octets each one carried.
    async fn recv_rlc_pdu_lens(socket: &UdpSocket) -> Vec<u64> {
        let mut lens = Vec::new();
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        while let Ok(Ok(len)) =
            tokio::time::timeout(Duration::from_millis(500), socket.recv(&mut buf)).await
        {
            if let Ok(RlsProtocolMessage::PduTransmission(pdu)) =
                codec::decode(&Bytes::copy_from_slice(&buf[..len]))
            {
                lens.push(pdu.pdu.len() as u64);
            }
        }
        lens
    }

    #[tokio::test]
    async fn uplink_rlc_pdu_octets_are_counted() {
        let (mut task, _nwdaf_rx) = rls_task_with_nwdaf();
        assert_eq!(task.load_window_octets, 0);

        let psi = 1;
        let mut rlc = RlcEntity::new(RlcMode::UnacknowledgedMode, SnSize::Sn12);
        rlc.submit_sdu(vec![0x42; 40]);
        let pdu_bytes = rlc.build_pdu(MAC_GRANT_BYTES).expect("a PDU to send");
        let uplink_len = pdu_bytes.len() as u64;
        let pdu = RlsPduTransmission {
            sti: 0,
            pdu_type: PduType::Data,
            pdu_id: 0,
            payload: psi as u32,
            pdu: Bytes::from(pdu_bytes),
            c_rnti: None,
            srb: None,
        };
        task.handle_uplink_data(1, &pdu).await;
        assert_eq!(task.load_window_octets, uplink_len);
    }

    /// #455: downlink user data, driven through `handle_downlink_data` (the
    /// `DownlinkData` arm's handler), grows the window by exactly the RLC PDU
    /// octets that reached the UE. The SDU is three and a bit grants long, so it
    /// is segmented, and the expected sum comes from the PDUs on the wire, header
    /// octets included, rather than from the SDU length.
    #[tokio::test]
    async fn downlink_rlc_pdu_octets_are_counted_once_each() {
        let ue = UdpSocket::bind("127.0.0.1:0").await.expect("UE socket");
        let mut task = broadcasting_task().await;
        task.ue_addresses.insert(1, ue.local_addr().unwrap());

        let sdu_len = 3 * MAC_GRANT_BYTES + 100;
        task.handle_downlink_data(1, 1, 1, OctetString::from_slice(&vec![0x5A; sdu_len]))
            .await;

        let on_the_wire = recv_rlc_pdu_lens(&ue).await;
        assert!(
            on_the_wire.len() >= 4,
            "the SDU must have been segmented, got {} PDU(s)",
            on_the_wire.len()
        );
        let sent: u64 = on_the_wire.iter().sum();
        assert!(
            sent > sdu_len as u64,
            "the RLC headers are part of what the radio carries"
        );
        // Equal, not at least: a second count on another path would double it.
        assert_eq!(task.load_window_octets, sent);
    }

    #[tokio::test]
    async fn downlink_data_for_an_unknown_ue_is_not_counted() {
        let mut task = broadcasting_task().await;

        task.handle_downlink_data(99, 1, 1, OctetString::from_slice(&[0x11; 64]))
            .await;

        assert_eq!(task.load_window_octets, 0);
    }

    /// STATUS PDUs and AM retransmissions go out through `send_rlc_pdu`, which
    /// counts them; to an unknown UE nothing is sent and nothing is counted.
    #[tokio::test]
    async fn status_and_retransmission_pdus_are_counted_when_sent() {
        let (mut task, _nwdaf_rx) = rls_task_with_nwdaf();

        task.send_rlc_pdu(1, 1, vec![0x00; 3]).await;
        assert_eq!(task.load_window_octets, 0, "unknown UE: nothing sent");

        task.ue_addresses
            .insert(1, "127.0.0.1:1000".parse().unwrap());
        task.send_rlc_pdu(1, 1, vec![0x00; 3]).await;
        assert_eq!(task.load_window_octets, 3);
    }

    /// The RLS task relays the user plane, so a full NWDAF inbox must not stall
    /// it: the report is dropped and counted, and the call returns at once.
    #[tokio::test]
    async fn a_full_nwdaf_inbox_drops_the_report_instead_of_blocking() {
        // Capacity 16, never drained.
        let (mut task, mut nwdaf_rx) = rls_task_with_nwdaf();
        task.sti_to_ue_id.insert(0xABCD, 7);
        for _ in 0..16 {
            task.report_cell_load_to_nwdaf().await;
        }
        assert_eq!(task.nwdaf_dropped, 0, "16 reports fit");

        let heartbeat =
            nextgsim_rls::RlsHeartbeat::with_position(0xABCD, SimCoord::new(10, 20, 30));
        let ack = RlsHeartbeatAck::with_dbm(0xABCD, -87);
        tokio::time::timeout(Duration::from_secs(1), async {
            task.report_cell_load_to_nwdaf().await;
            task.forward_measurement_to_nwdaf(0xABCD, &ack, &heartbeat)
                .await;
        })
        .await
        .expect("a full NWDAF inbox must not block the RLS task");
        assert_eq!(task.nwdaf_dropped, 2, "both reports dropped and counted");

        // Draining one slot lets the next report through again.
        let _ = nwdaf_rx.recv().await;
        task.report_cell_load_to_nwdaf().await;
        assert_eq!(task.nwdaf_dropped, 2);
    }

    /// #905: NWDAF learns that a UE is gone or has another id. With a full inbox it
    /// learns it before the next report. Without NWDAF nothing is kept for it.
    #[tokio::test]
    async fn nwdaf_learns_which_ue_ids_are_gone_905() {
        fn lost(rx: &mut mpsc::Receiver<TaskMessage<NwdafMessage>>) -> Vec<i32> {
            let mut ids = Vec::new();
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    TaskMessage::Message(NwdafMessage::UeLost { ue_id }) => ids.push(ue_id),
                    TaskMessage::Message(NwdafMessage::CellLoad { .. }) => ids.push(-1),
                    other => panic!("not expected: {other:?}"),
                }
            }
            ids
        }
        let (mut task, mut nwdaf_rx) = rls_task_with_nwdaf();
        task.handle_tracker_ue_lost(3);
        task.rebind_ue(4, 40);
        task.rebind_ue(5, 5);
        assert_eq!(lost(&mut nwdaf_rx), [3, 4]);
        // The tracker still knows the rebound UE as 4
        task.handle_tracker_ue_lost(4);
        assert_eq!(lost(&mut nwdaf_rx), [40]);

        // Capacity 16
        for _ in 0..16 {
            task.report_cell_load_to_nwdaf().await;
        }
        task.handle_tracker_ue_lost(6);
        task.handle_tracker_ue_lost(7);
        assert_eq!(task.nwdaf_lost_ues, [6, 7]);
        assert_eq!(lost(&mut nwdaf_rx), [-1; 16]);
        task.report_cell_load_to_nwdaf().await;
        assert_eq!(lost(&mut nwdaf_rx), [6, 7, -1]);
        assert!(task.nwdaf_lost_ues.is_empty());

        drop(nwdaf_rx);
        task.handle_tracker_ue_lost(8);
        assert!(task.nwdaf_lost_ues.is_empty());
        let (task_base, ..) = GnbTaskBase::new(test_config(), 16);
        let mut without = RlsTask::new(task_base);
        without.handle_tracker_ue_lost(9);
        assert!(without.nwdaf_lost_ues.is_empty());
    }

    /// Another 6G task can be enabled without NWDAF, or NWDAF can be enabled
    /// without its feature: the wiring then drops the NWDAF receiver. That is
    /// not a drop -- nobody is listening -- so nothing is counted.
    #[tokio::test]
    async fn a_closed_nwdaf_inbox_is_not_counted_as_a_drop() {
        let (mut task, nwdaf_rx) = rls_task_with_nwdaf();
        drop(nwdaf_rx);
        task.sti_to_ue_id.insert(0xABCD, 7);
        let heartbeat =
            nextgsim_rls::RlsHeartbeat::with_position(0xABCD, SimCoord::new(10, 20, 30));
        let ack = RlsHeartbeatAck::with_dbm(0xABCD, -87);

        task.report_cell_load_to_nwdaf().await;
        task.forward_measurement_to_nwdaf(0xABCD, &ack, &heartbeat)
            .await;

        assert_eq!(task.nwdaf_dropped, 0);
    }

    /// #459: each cell-load tick also hands the Agent task its periodic cell
    /// observation, with the same measured window, and a full Agent inbox does
    /// not block the RLS task.
    #[tokio::test]
    async fn the_load_tick_observes_the_cell_for_the_agent() {
        let (mut task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut sixg = task_base.init_6g_tasks(1);
        let mut task = RlsTask::new(task_base);
        task.ue_addresses
            .insert(1, "127.0.0.1:1000".parse().unwrap());
        task.load_window_octets = 125_000;
        task.load_window_start = Instant::now() - Duration::from_secs(1);

        task.report_cell_load_to_nwdaf().await;

        let Some(TaskMessage::Message(AgentMessage::CellObservation {
            cell_id,
            connected_ues,
            throughput_mbps,
            served_ue_ids,
        })) = sixg.agent_rx.try_recv().ok()
        else {
            panic!("the load tick must observe the cell for the Agent");
        };
        assert_eq!(cell_id, test_config().cell_id() as i32);
        assert_eq!(connected_ues, 1);
        assert!(
            served_ue_ids.is_empty(),
            "#483: heard, but no bearer: not served"
        );
        let mbps = throughput_mbps.expect("measured throughput");
        assert!((0.9..1.2).contains(&mbps), "got {mbps}");

        // Capacity 1: fill it, then a further tick must return and count a drop.
        task.report_cell_load_to_nwdaf().await;
        tokio::time::timeout(Duration::from_secs(1), task.report_cell_load_to_nwdaf())
            .await
            .expect("a full Agent inbox must not block the RLS task");
        assert_eq!(task.agent_dropped, 1);
    }

    #[tokio::test]
    async fn without_6g_handles_nothing_is_forwarded_and_the_window_still_resets() {
        // The default build has no 6G tasks; the counters must not grow without
        // bound just because nobody is listening.
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base);
        task.load_window_octets = 500_000;

        task.report_cell_load_to_nwdaf().await;

        assert_eq!(task.load_window_octets, 0);
    }

    /// The demo runtime a D441A gate test runs under: the gNB's real registry.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    fn d441a_runtime(yaml: &str) -> nextgsim_demo::DemoRuntime {
        nextgsim_demo::DemoRuntime::from_root(
            &serde_yaml::from_str(yaml).expect("yaml"),
            crate::demo::registry(),
        )
        .expect("valid demo block")
    }

    /// Demo D441A off (#465), review MAJOR 2: the gate itself. Under each of the
    /// three demo-off shapes `congestion_setup` installs nothing and returns no
    /// tick, and the downlink goes straight to the socket.
    ///
    /// REVERT-VERIFIED: making `congestion_setup` ignore `active_in` (always
    /// enable) fails the first assertion.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    #[tokio::test]
    async fn with_the_demo_off_the_gate_installs_no_downlink_queue() {
        for yaml in [
            "nci: 16\n",
            "demo:\n  enabled: false\n",
            "demo:\n  enabled: false\n  d441a-congestion-loop:\n    enabled: true\n    mode: statistics\n",
        ] {
            let rt = d441a_runtime(yaml);
            let ue = UdpSocket::bind("127.0.0.1:0").await.unwrap();
            let mut config = test_config();
            config.congestion_export.cell_capacity_mbps = Some(5.0);
            config.congestion_export.nrf_uri = Some("http://127.0.0.1:1".into());
            let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(config, 16);
            let mut task =
                RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind"));
            task.init_socket().await.expect("RLS socket");
            assert!(task.congestion_setup(Some(&rt)).is_none(), "{yaml}");
            assert!(task.congestion.is_none(), "{yaml}");
            assert!(task.congestion_setup(None).is_none());
            task.ue_addresses.insert(1, ue.local_addr().unwrap());
            task.handle_downlink_data(1, 1, 1, OctetString::from_slice(&[0x45u8; 100]))
                .await;
            assert_eq!(drain_pdu_payload_lengths(&ue).await.len(), 1, "{yaml}");
        }
    }

    /// Demo D441A on (#465): under a `statistics` runtime the gate installs the
    /// capacity-C queue and returns the drain tick. With an invalid block (no
    /// capacity) it installs no rate-0 queue (review MINOR 9).
    ///
    /// REVERT-VERIFIED: making `congestion_setup` return `None` unconditionally
    /// fails the first assertion.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    #[tokio::test]
    async fn with_the_demo_on_the_gate_installs_the_queue() {
        let rt = d441a_runtime(
            "demo:\n  enabled: true\n  d441a-congestion-loop:\n    enabled: true\n    mode: statistics\n",
        );
        let mut config = test_config();
        config.congestion_export.cell_capacity_mbps = Some(5.0);
        config.congestion_export.nrf_uri = Some("http://127.0.0.1:1".into());
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task = RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind"));
        assert!(task.congestion_setup(Some(&rt)).is_some());
        assert!(task.congestion.is_some(), "the queue is installed");

        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind"));
        assert!(
            task.congestion_setup(Some(&rt)).is_none(),
            "no capacity: no rate-0 queue"
        );
        assert!(task.congestion.is_none());
    }

    /// Demo D441A (#465): with the capacity-C queue in place, a protected UE's
    /// packet sent behind a best-effort UE's burst leaves the cell only after
    /// the burst has been served at C, and the window reports what was served.
    ///
    /// Revert-verified: sending straight to the socket instead of enqueueing
    /// (the pre-demo path) makes the ping arrive at once and fails the delay
    /// assertion.
    #[cfg(feature = "demo-d441a-congestion-loop")]
    #[tokio::test]
    async fn the_capacity_queue_delays_a_packet_behind_a_burst() {
        let ue_b = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let ue_v = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let mut config = test_config();
        config.congestion_export.cell_capacity_mbps = Some(5.0);
        config.congestion_export.nrf_uri = Some("http://127.0.0.1:1".into());
        config.congestion_export.window_ms = 100;
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 16);
        let mut task =
            RlsTask::with_bind_address(task_base, "127.0.0.1:0".parse().expect("bind address"));
        task.init_socket().await.expect("RLS socket");
        let (tx, mut rx) = mpsc::channel(16);
        task.enable_congestion(Some(tx));
        task.ue_addresses.insert(1, ue_b.local_addr().unwrap());
        task.ue_addresses.insert(2, ue_v.local_addr().unwrap());

        // 100 x 1200-octet SDUs for UE-B (one PDU each), then one ping for UE-V.
        for _ in 0..100 {
            task.handle_downlink_data(1, 1, 1, OctetString::from_slice(&[0x45u8; 1200]))
                .await;
        }
        task.handle_downlink_data(2, 1, 1, OctetString::from_slice(&[0x45u8; 84]))
            .await;
        let start = Instant::now();
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        assert!(
            tokio::time::timeout(Duration::from_millis(20), ue_v.recv(&mut buf))
                .await
                .is_err(),
            "the ping is queued, not sent at once"
        );
        let mut arrived = None;
        while start.elapsed() < Duration::from_secs(2) {
            task.on_congestion_tick().await;
            if let Ok(Ok(_)) =
                tokio::time::timeout(Duration::from_millis(1), ue_v.recv(&mut buf)).await
            {
                arrived = Some(start.elapsed());
                break;
            }
        }
        let at = arrived.expect("the ping is eventually served");
        // About 120 000 octets ahead of it at 625 000 octets/s: ~190 ms.
        assert!(
            at >= Duration::from_millis(150),
            "the ping waited only {at:?} behind the burst"
        );
        // The windows closed meanwhile carry what was served.
        let mut served = 0u64;
        while let Ok(sample) = rx.try_recv() {
            assert_eq!(sample.connected_ues, 2);
            served += sample.served_octets;
        }
        assert!(served > 80_000, "windows reported {served} served octets");
    }

    // ========================================================================
    // A lost radio link (#915)
    // ========================================================================

    /// A UE the cell no longer hears is reported to the RRC task: nobody else
    /// can start the release of TS 23.502 §4.2.6 for it.
    #[tokio::test]
    async fn a_ue_that_falls_silent_is_reported_to_rrc() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let (ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;

        // Lost after 2 s, looked at every 500 ms.
        ue.fall_silent();
        let report = tokio::time::timeout(STOPPED, rrc_rx.recv()).await;
        assert!(
            matches!(
                report,
                Ok(Some(TaskMessage::Message(RrcMessage::SignalLost { ue_id: lost })))
                    if lost == ue_id
            ),
            "UE[{ue_id}] fell silent and the RRC task was told: {report:?}"
        );
    }

    /// The report never waits for the RRC task: with that task's queue full, the
    /// cell goes on, and the report arrives once there is room.
    #[tokio::test]
    async fn a_loss_is_reported_past_a_full_rrc_queue() {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let (ue, ue_id) = TestUe::on_a_running_cell(&task_base, rls_rx, &mut rrc_rx).await;
        task_base
            .rrc_tx
            .try_send(RrcMessage::RadioPowerOn)
            .expect("the only place in the queue");
        ue.fall_silent();
        tokio::time::sleep(Duration::from_secs(3)).await;

        // Another UE is answered, so the task did not stop on the report.
        let other = UdpSocket::bind("127.0.0.1:0").await.expect("socket");
        let hb = RlsProtocolMessage::Heartbeat(nextgsim_rls::RlsHeartbeat::new(0x0915));
        other
            .send_to(&codec::encode(&hb), ue.gnb)
            .await
            .expect("heartbeat");
        let mut buf = [0u8; 256];
        tokio::time::timeout(STOPPED, other.recv(&mut buf))
            .await
            .expect("the cell must go on")
            .expect("an acknowledgment");

        let mut seen = Vec::new();
        for _ in 0..3 {
            let msg = tokio::time::timeout(STOPPED, rrc_rx.recv()).await;
            seen.push(msg.expect("a message in time").expect("the task runs"));
        }
        assert!(
            matches!(seen[1], TaskMessage::Message(RrcMessage::SignalLost { ue_id: lost }) if lost == ue_id),
            "{seen:?}"
        );
    }

    impl RlsTask {
        /// How many entries each per-UE store holds (#915).
        pub(crate) fn per_ue_entries(&self) -> Vec<(&'static str, usize)> {
            vec![
                ("tracked UEs", self.cell_tracker.ue_count()),
                ("addresses", self.ue_addresses.len()),
                ("STIs", self.sti_to_ue_id.len()),
                ("pending acks", self.pending_acks.len()),
                ("RLC entities", self.rlc_entities.len()),
                #[cfg(feature = "drb-pdcp")]
                ("PDCP entities", self.pdcp_entities.len()),
                ("DRB sessions", self.drb_to_psi.len()),
                ("frozen DRBs", self.frozen_drbs.len()),
                ("grant ceilings", self.ue_grant_ceiling.len()),
                ("aliases", self.ue_alias.len()),
                ("retired trackers", self.retired_trackers.len()),
                ("lost UEs", self.lost_ues.len()),
                ("returned UEs", self.returned_ues.len()),
            ]
        }
    }

    /// A cell that has just lost its only UE, `STI`, which had id `LOST` and a grant
    /// ceiling. The queue is the RRC task's.
    async fn cell_with_a_lost_ue() -> (RlsTask, mpsc::Receiver<TaskMessage<RrcMessage>>) {
        let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RlsTask::new(task_base);
        hear(&mut task).await;
        task.set_ue_grant_ceiling(LOST, Some(300));
        task.cell_tracker.set_heartbeat_threshold(Duration::ZERO);
        tokio::time::sleep(Duration::from_millis(2)).await;
        task.check_lost_ues().await;
        task.cell_tracker
            .set_heartbeat_threshold(Duration::from_secs(60));
        assert_eq!(to_rrc(&mut rrc_rx), ["detected 0", "lost 0"]);
        (task, rrc_rx)
    }

    const STI: u64 = 0x0915;
    const LOST: i32 = 0;

    fn ue_addr() -> SocketAddr {
        "127.0.0.1:4915".parse().unwrap()
    }

    async fn hear(task: &mut RlsTask) {
        let hb = nextgsim_rls::RlsHeartbeat::new(STI);
        task.handle_heartbeat(STI, ue_addr(), &hb).await;
    }

    async fn uplink(task: &mut RlsTask, pdu_type: PduType, payload: u32) {
        let pdu = RlsPduTransmission {
            sti: STI,
            pdu_type,
            pdu_id: 0,
            payload,
            pdu: Bytes::from_static(&[0, 0, 0]),
            c_rnti: None,
            srb: None,
        };
        task.handle_pdu_transmission(STI, ue_addr(), &pdu).await;
    }

    /// What RRC hears, without the answers to `RebindUe`.
    fn to_rrc(rrc_rx: &mut mpsc::Receiver<TaskMessage<RrcMessage>>) -> Vec<String> {
        std::iter::from_fn(|| rrc_rx.try_recv().ok())
            .filter(|msg| !matches!(msg, TaskMessage::Message(RrcMessage::UeRebound { .. })))
            .map(|msg| match msg {
                TaskMessage::Message(RrcMessage::SignalDetected { ue_id }) => {
                    format!("detected {ue_id}")
                }
                TaskMessage::Message(RrcMessage::SignalLost { ue_id }) => format!("lost {ue_id}"),
                TaskMessage::Message(RrcMessage::SignalRestored { ue_id }) => {
                    format!("restored {ue_id}")
                }
                TaskMessage::Message(RrcMessage::UplinkRrc { ue_id, .. }) => {
                    format!("uplink {ue_id}")
                }
                other => panic!("unexpected {other:?}"),
            })
            .collect()
    }

    /// A UE that only this cell lost goes on under its id: it is reachable there at
    /// once, and its first uplink on a dedicated channel says so to RRC, once.
    #[tokio::test]
    async fn a_lost_ue_heard_again_keeps_its_id() {
        let dcch = (PduType::Rrc, RrcChannel::UlDcch as u32);
        for (channel, first, second) in [
            (dcch, vec!["restored 0", "uplink 0"], vec!["uplink 0"]),
            ((PduType::Data, 1), vec!["restored 0"], vec![]),
        ] {
            let (mut task, mut rrc_rx) = cell_with_a_lost_ue().await;
            hear(&mut task).await;
            assert_eq!(task.sti_to_ue_id.get(&STI), Some(&LOST));
            assert_eq!(task.ue_addresses.get(&LOST), Some(&ue_addr()));
            assert_eq!(task.ue_addresses.len(), 1, "no second id");
            assert_eq!(task.mac_grant_for(LOST), 300, "its ceiling is kept");
            assert!(task.lost_ues.is_empty(), "the entry is used up");
            assert!(
                to_rrc(&mut rrc_rx).is_empty(),
                "a heartbeat does not say whether the UE still has its connection"
            );
            uplink(&mut task, channel.0, channel.1).await;
            assert_eq!(to_rrc(&mut rrc_rx), first);
            uplink(&mut task, channel.0, channel.1).await;
            assert_eq!(to_rrc(&mut rrc_rx), second);
        }
    }

    /// A UE that starts on UL-CCCH does not use its old connection. It goes on under
    /// a new id, and nothing leads to the old one.
    #[tokio::test]
    async fn a_returned_ue_that_starts_anew_gets_a_new_id() {
        for channel in [
            RrcChannel::UlCcch,
            RrcChannel::UlCcch1,
            RrcChannel::UlCcchRedCap,
            RrcChannel::UlCcch1RedCap,
        ] {
            let (mut task, mut rrc_rx) = cell_with_a_lost_ue().await;
            hear(&mut task).await;
            uplink(&mut task, PduType::Rrc, channel as u32).await;
            assert_eq!(to_rrc(&mut rrc_rx), ["detected 1", "uplink 1"]);
            assert_eq!(task.external_ue_id(1), 1);
            assert_eq!(task.ue_addresses.get(&1), Some(&ue_addr()));
            assert!(!task.ue_addresses.contains_key(&LOST));
            assert!(!task.ue_grant_ceiling.contains_key(&LOST));
            uplink(&mut task, PduType::Rrc, RrcChannel::UlDcch as u32).await;
            assert_eq!(to_rrc(&mut rrc_rx), ["uplink 1"], "and stays there");
        }
    }

    /// The old id is kept only as long as the UE is awaited. After the guard's end,
    /// a release, or a re-establishment under another id, the same STI is a new UE
    /// and gets nothing of the old one.
    #[tokio::test]
    async fn a_ue_heard_too_late_is_a_new_ue() {
        for end in ["guard", "release", "rebind"] {
            let (mut task, mut rrc_rx) = cell_with_a_lost_ue().await;
            match end {
                "guard" => task.forget_lost_ue(LOST),
                "release" => task.release_ue_drbs(LOST),
                _ => task.rebind_ue(77, LOST),
            }
            assert!(task.lost_ues.is_empty(), "{end}");
            hear(&mut task).await;
            uplink(&mut task, PduType::Rrc, RrcChannel::UlDcch as u32).await;
            assert_eq!(
                to_rrc(&mut rrc_rx),
                ["detected 1", "uplink 1"],
                "{end}: under a new id"
            );
            assert_eq!(task.external_ue_id(1), 1, "{end}");
            assert!(!task.ue_addresses.contains_key(&LOST), "{end}");
            if end != "rebind" {
                assert!(task.ue_grant_ceiling.is_empty(), "{end}");
            }
        }
    }

    /// The UE re-establishes under another STI after its old one was heard again: the
    /// old incarnation stands for nobody, and nothing of it is kept.
    #[tokio::test]
    async fn a_returned_ue_that_is_replaced_leaves_nothing() {
        let (mut task, _rrc_rx) = cell_with_a_lost_ue().await;
        hear(&mut task).await;
        assert_eq!(task.returned_ues.get(&STI), Some(&1));
        task.rebind_ue(77, LOST);
        assert!(task.returned_ues.is_empty());
        assert!(task.retired_trackers.contains(&1));
    }

    /// Lost again before it sent anything: still the same UE.
    #[tokio::test]
    async fn a_returned_ue_can_be_lost_again() {
        let (mut task, mut rrc_rx) = cell_with_a_lost_ue().await;
        hear(&mut task).await;
        task.cell_tracker.set_heartbeat_threshold(Duration::ZERO);
        tokio::time::sleep(Duration::from_millis(2)).await;
        task.check_lost_ues().await;
        assert_eq!(to_rrc(&mut rrc_rx), ["lost 0"]);
        assert!(task.returned_ues.is_empty());
        assert_eq!(task.lost_ues.get(&STI), Some(&LOST));
    }

    /// #916: a UE in range that starts a new connection gets a new id, also when it had
    /// its id from a handover. RRC gets the message again, and a loss is reported for the
    /// new id only.
    #[tokio::test]
    async fn a_connected_ue_that_starts_anew_gets_a_new_id() {
        for old in [0, 77] {
            let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 32);
            let mut task = RlsTask::new(task_base);
            hear(&mut task).await;
            task.rebind_ue(0, old);
            task.set_ue_grant_ceiling(old, Some(300));
            let request = OctetString::from_slice(&[1, 2, 3]);
            task.ue_starts_anew(old, RrcChannel::UlCcch, request.clone());
            assert_eq!(
                to_rrc(&mut rrc_rx),
                ["detected 0", "detected 1", "uplink 1"]
            );
            assert_eq!(task.ue_addresses.get(&1), Some(&ue_addr()));
            assert_eq!(task.ue_addresses.len(), 1, "the old id leads nowhere");
            assert!(task.ue_grant_ceiling.is_empty());

            hear(&mut task).await;
            uplink(&mut task, PduType::Rrc, RrcChannel::UlDcch as u32).await;
            assert_eq!(to_rrc(&mut rrc_rx), ["uplink 1"], "and it stays there");

            // The old id stands for no UE any more.
            task.ue_starts_anew(old, RrcChannel::UlCcch, request);
            assert!(to_rrc(&mut rrc_rx).is_empty());

            task.cell_tracker.set_heartbeat_threshold(Duration::ZERO);
            tokio::time::sleep(Duration::from_millis(2)).await;
            task.check_lost_ues().await;
            assert_eq!(to_rrc(&mut rrc_rx), ["lost 1"]);
        }
    }

    /// #994: while the key of a UE changes its downlink waits, and its uplink from the
    /// next UL-DCCH message on, the Complete. Both go on in order after the change.
    #[tokio::test]
    async fn user_data_waits_for_the_new_key_of_a_ue_994() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, mut gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 32);
        let mut task = RlsTask::new(task_base);
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        let ue = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        task.ue_addresses.insert(1, ue.local_addr().unwrap());
        task.register_session_drbs(1, 5, &[5]);
        let mut ue_rlc = RlcEntity::new(RlcMode::UnacknowledgedMode, DRB_RLC_SN_SIZE);
        let mut count = 0;
        let mut uplink = |pdu_type, payload| {
            ue_rlc.submit_sdu(drb_sdu(vec![0x45; 20], count));
            count += 1;
            RlsPduTransmission {
                sti: 0,
                pdu_type,
                pdu_id: 0,
                payload,
                pdu: Bytes::from(ue_rlc.build_pdu(MAC_GRANT_BYTES).expect("a PDU")),
                c_rnti: None,
                srb: None,
            }
        };
        let mut delivered = || {
            let mut packets = 0;
            while gtp_rx.try_recv().is_ok() {
                packets += 1;
            }
            packets
        };

        task.handle_ue_key_change(1, true).await;
        task.handle_downlink_data(1, 5, 5, OctetString::from_slice(&[7; 20]))
            .await;
        task.handle_uplink_data(1, &uplink(PduType::Data, 5)).await;
        assert_eq!(delivered(), 1, "still on the old key");
        let complete = RlsPduTransmission {
            sti: 0,
            pdu_type: PduType::Rrc,
            pdu_id: 0,
            payload: RrcChannel::UlDcch as u32,
            pdu: Bytes::from_static(&[0; 8]),
            c_rnti: None,
            srb: None,
        };
        task.handle_uplink_rrc(1, &complete);
        for _ in 0..2 {
            task.handle_uplink_data(1, &uplink(PduType::Data, 5)).await;
        }
        assert_eq!(delivered(), 0);
        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
        assert!(ue.try_recv(&mut buf).is_err(), "nothing is sent yet");

        task.handle_ue_key_change(1, false).await;
        assert_eq!(delivered(), 2);
        let len = tokio::time::timeout(Duration::from_secs(2), ue.recv(&mut buf))
            .await
            .expect("the packet that waited")
            .unwrap();
        assert_eq!(buf[len - 20..len], [7; 20]);
        assert!(task.key_changes.is_empty() && task.inactive_ues.is_empty());

        // The end of a change that was released with the DRBs lets nothing go
        task.handle_ue_key_change(1, true).await;
        task.release_ue_drbs(1);
        assert!(task.key_changes.is_empty());
        task.handle_ue_inactivity(1, true).await;
        task.handle_ue_key_change(1, false).await;
        assert!(task.inactive_ues.contains_key(&1));
    }

    /// #929: the downlink packets of a UE in RRC_INACTIVE wait, up to a limit, and RRC hears
    /// of them once. After the resume they go out in order. A release drops them.
    #[tokio::test]
    async fn the_downlink_of_an_inactive_ue_waits_for_its_resume() {
        for released in [false, true] {
            let (task_base, _app_rx, _ngap_rx, mut rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 32);
            let drops = task_base.user_plane_drops.clone();
            let mut task = RlsTask::new(task_base);
            task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
            let ue = UdpSocket::bind("127.0.0.1:0").await.unwrap();
            task.ue_addresses.insert(1, ue.local_addr().unwrap());

            task.handle_ue_inactivity(1, true).await;
            let packets = u8::try_from(INACTIVE_UE_PACKETS).unwrap() + 2;
            for octet in 0..packets {
                task.handle_downlink_data(1, 5, 5, OctetString::from_slice(&[octet; 20]))
                    .await;
            }
            assert_eq!(drops.downlink(), 2);
            let mut told = 0;
            while let Ok(TaskMessage::Message(msg)) = rrc_rx.try_recv() {
                assert!(matches!(msg, RrcMessage::DownlinkDataWaiting { ue_id: 1 }));
                told += 1;
            }
            assert_eq!(told, 1);
            let mut buf = vec![0u8; UDP_BUFFER_SIZE];
            assert!(ue.try_recv(&mut buf).is_err(), "nothing is sent yet");

            if released {
                task.release_ue_drbs(1);
                assert!(task.inactive_ues.is_empty());
                continue;
            }
            task.handle_ue_inactivity(1, false).await;
            assert!(task.inactive_ues.is_empty());
            for octet in 0..packets - 2 {
                let len = tokio::time::timeout(Duration::from_secs(2), ue.recv(&mut buf))
                    .await
                    .expect("a packet that waited")
                    .unwrap();
                assert_eq!(buf[len - 20..len], [octet; 20]);
            }
        }
    }
}
