//! GTP Task Implementation
//!
//! Implements the GTP-U task for user plane data forwarding.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tracing::{debug, error, info, trace, warn};

use nextgsim_common::config::N3RelayConfig;
use nextgsim_gtp::codec::{
    ntp_timestamp, GtpError, GtpHeader, GtpMessageType, PduSessionInfo, QmpTimestamps,
};
use nextgsim_gtp::path::{EchoOutcome, PathSupervisor};
use nextgsim_gtp::qfi_drb::allocate_drbs;
#[cfg(feature = "sdap-dataplane")]
use nextgsim_gtp::qfi_drb::{DrbChoice, QfiDrbMap};
use nextgsim_gtp::qos::Dscp;
#[cfg(feature = "sdap-dataplane")]
use nextgsim_gtp::qos::QosFlowEnforcer;
use nextgsim_gtp::restart::RestartCounter;
use nextgsim_gtp::tunnel::{
    DecapsulatedDownlink, GtpTunnel, PduSession, TunnelError, TunnelManager, GTP_U_PORT,
};

use nextgsim_ngap::procedures::pdu_session_resource_notify::NotifyCause;
use nextgsim_ngap::procedures::transfer::{DlForwarding, QosMonitoringRequest};

use super::forwarding::{Downlink, Forwarding};
use super::qos::{Direction, QosState};
use crate::ngap::drb_identities::SessionDrbs;
use crate::queues::{Outbox, UserDataSender};
#[cfg(any(test, feature = "sdap-dataplane"))]
use crate::tasks::QosFlow;
use crate::tasks::UeReleaseRequestCause;
use crate::tasks::{
    GnbTaskBase, GtpMessage, GtpUeContextUpdate, NgapMessage, PduSessionResource, RlsMessage, Task,
    TaskFailure, TaskHandle, TaskId, TaskMessage,
};

/// GTP-U UE context
#[derive(Debug)]
#[allow(dead_code)]
struct GtpUeContext {
    /// UE ID
    ue_id: i32,
    /// AMF UE NGAP ID (if assigned)
    amf_ue_ngap_id: Option<i64>,
}

impl GtpUeContext {
    fn new(ue_id: i32) -> Self {
        Self {
            ue_id,
            amf_ue_ngap_id: None,
        }
    }
}

/// The SDAP entity's per-PDU-session state (TS 37.324 §5.1, issue #44).
///
/// One struct rather than two maps so the mapping and the enforcement cannot fall
/// out of step: both are populated from the same `QosFlowSetupInfo` and both are
/// meaningless for a session the other does not know about. A downlink packet whose
/// QFI the mapping knew but the enforcer did not would be forwarded with no DSCP
/// resolved, which is the silent half-configured state this shape rules out.
#[cfg(feature = "sdap-dataplane")]
#[derive(Debug, Default)]
struct SdapSessionState {
    /// Which DRB each admitted QFI maps to — the SDAP entity §5.1 requires.
    qfi_drb: QfiDrbMap,
    /// Per-flow DSCP resolution and MBR policing (TS 23.501 §5.7.2.6).
    enforcer: QosFlowEnforcer,
}

/// One QoS flow the SMF asked this gNB to monitor (TS 38.413 §9.3.1.12,
/// TS 23.501 §5.33.3.2, nextgsim#509).
#[derive(Debug, Clone, Copy)]
struct MonitoredQosFlow {
    /// Which RAN-part delays the SMF asked for; decides the Delay Results sent.
    request: QosMonitoringRequest,
    /// A received QoS Monitoring Packet not answered yet.
    pending: Option<PendingQmp>,
}

/// A DL QoS Monitoring Packet awaiting its UL response (TS 23.501 §5.33.3.2).
#[derive(Debug, Clone, Copy)]
struct PendingQmp {
    /// T1: the UPF's DL Sending Time Stamp.
    t1: u64,
    /// T2: when this gNB received the packet.
    t2: u64,
    /// When the response goes out in a dummy UL G-PDU if no uplink packet of the
    /// flow has carried it by then.
    due: tokio::time::Instant,
}

/// After the first, an uplink PDU dropped for want of a PDU session is logged once
/// per this many drops (#293).
const UPLINK_WITHOUT_SESSION_LOG_EVERY: u64 = 1000;

/// The shortest time between two notifications of an extension header that this gNB does
/// not know, and between their log lines (#892).
const UNKNOWN_EXT_HEADER_PERIOD: std::time::Duration = std::time::Duration::from_secs(10);

/// How many UEs' lost sessions are reported to the AMF per [`NOTIFY_PERIOD`]
/// (#889). A UPF that goes takes the sessions of all its UEs at once, and one PDU
/// SESSION RESOURCE NOTIFY per UE would otherwise go to the AMF in one burst.
const NOTIFIES_PER_PERIOD: usize = 10;

/// See [`NOTIFIES_PER_PERIOD`].
const NOTIFY_PERIOD: std::time::Duration = std::time::Duration::from_millis(100);

/// GTP Task
///
/// Handles GTP-U tunnel management and user plane data forwarding.
pub struct GtpTask {
    /// Task base with handles to other tasks
    task_base: GnbTaskBase,
    /// Downlink user data to the RLS task: dropped when its queue is full (#868).
    to_rls: UserDataSender<RlsMessage>,
    /// Signalling to the NGAP task: kept while its queue is full (#868).
    to_ngap: Outbox<NgapMessage>,
    /// UDP socket for GTP-U
    udp_socket: Option<Arc<UdpSocket>>,
    /// UE contexts indexed by UE ID
    ue_contexts: HashMap<i32, GtpUeContext>,
    /// Tunnel manager for PDU sessions
    tunnel_manager: TunnelManager,
    /// Receive buffer size
    recv_buffer_size: usize,
    /// Enable loopback mode (for testing without UPF)
    loopback_mode: bool,
    /// Uplink PDUs dropped because their PDU session has no N3 tunnel (#293).
    uplink_without_session_drops: u64,
    /// Uplink PDUs dropped because their session has no such QoS flow (#870).
    uplink_without_flow_drops: u64,
    /// Packets dropped for an extension header that this gNB has to know (#892).
    unknown_ext_header_drops: u64,
    /// When the last of them was answered; see [`UNKNOWN_EXT_HEADER_PERIOD`].
    unknown_ext_header_answered: Option<tokio::time::Instant>,
    /// This node's GTP-U restart counter, advertised in every Echo Response
    /// Recovery IE (TS 29.281 §8.2, TS 23.007).
    restart_counter: RestartCounter,
    /// N3 path supervision state (TS 29.281 §7.2.1). Present regardless of whether
    /// the prober runs: it also records peer restart counters seen in Echo Responses,
    /// which arrive whether or not this node probes.
    path_supervisor: PathSupervisor,
    /// SDAP state keyed by `(ue_id, psi)` — one entity per PDU session, which is
    /// what TS 37.324 §5.1 asks for (issue #44).
    ///
    /// Held here and not in `TunnelManager`'s `PduSession` because it is a RAN
    /// decision about the *radio* side: the tunnel is the N3 leg and knows nothing
    /// about DRBs. Keyed on the pair and not on the session key so the reader does
    /// not have to round-trip through `make_session_key` to look a flow up on the
    /// hot downlink path.
    #[cfg(feature = "sdap-dataplane")]
    sdap_sessions: HashMap<(i32, u8), SdapSessionState>,
    /// The DRBs of each PDU session, by `(ue_id, psi)`, from NGAP (#988)
    session_drbs: HashMap<(i32, u8), SessionDrbs>,
    /// When each UE with a PDU session last had a user-plane packet forwarded,
    /// in either direction (#352). Kept only while `inactivity_timer_secs` is
    /// set; see [`GtpTask::take_inactive_ues`].
    last_user_plane_activity: HashMap<i32, tokio::time::Instant>,
    /// Per QoS flow QoS monitoring, keyed by `(ue_id, psi)` then QFI (#509).
    ///
    /// Held here and not on the tunnel's `PduSession` because a modify rebuilds the
    /// tunnel, and the monitoring the SMF asked for must survive that. Empty
    /// unless `qos_monitoring.enabled`.
    qos_monitoring: HashMap<(i32, u8), HashMap<u8, MonitoredQosFlow>>,
    /// Demo D443A: the relay N3 runs behind (#795). `None` unless that demo is
    /// active.
    n3_relay: Option<N3RelayConfig>,
    /// The sessions' QoS flows, the UE-AMBRs and the DSCP map (#870, #890, #891).
    qos: QosState,
    /// The DSCP that the N3 socket marks its packets with now (#890).
    marked_dscp: AtomicU8,
    /// Whether marking failed once, which is logged once.
    marking_failed: AtomicBool,
    /// Lost sessions not reported to the AMF yet, per UE (#889).
    pending_notifies: VecDeque<(i32, Vec<(u8, NotifyCause)>)>,
    /// How many reports may still go out in this [`NOTIFY_PERIOD`].
    notify_budget: usize,
    /// The downlink data forwarding of N2 handovers (#901).
    forwarding: Forwarding,
}

impl GtpTask {
    /// Create a new GTP task
    pub fn new(task_base: GnbTaskBase) -> Self {
        // Determine loopback mode from config - if upf_addr is set, disable loopback
        let loopback_mode = task_base.config.upf_addr.is_none();
        if loopback_mode {
            info!("GTP-U loopback mode enabled (no UPF configured)");
        } else {
            info!(
                "GTP-U forwarding to UPF at {}:{}",
                task_base.config.upf_addr.as_deref().unwrap_or_default(),
                task_base.config.upf_port
            );
        }
        Self::build(task_base, loopback_mode)
    }

    /// Create a new GTP task with loopback mode setting
    pub fn with_loopback(task_base: GnbTaskBase, loopback_mode: bool) -> Self {
        Self::build(task_base, loopback_mode)
    }

    fn build(task_base: GnbTaskBase, loopback_mode: bool) -> Self {
        // TS 23.007: the restart counter comes from non-volatile storage and advances
        // once per process start, so a peer can tell this node restarted. Loaded here,
        // at construction, so the very first Echo Response already carries it.
        let restart_counter = match task_base.config.gtpu_restart_counter_path.as_ref() {
            Some(path) => match RestartCounter::load_and_advance(path) {
                Ok(counter) => {
                    info!(
                        "GTP-U restart counter {} (from {})",
                        counter.value(),
                        path.display()
                    );
                    counter
                }
                Err(e) => {
                    // Named rather than swallowed: with no storage the counter is a
                    // fixed 0, so no peer will ever detect a restart of this node.
                    warn!(
                        "GTP-U restart counter at {} unusable ({e}); advertising a fixed 0, so \
                         peers cannot detect a restart of this gNB",
                        path.display()
                    );
                    RestartCounter::in_memory()
                }
            },
            None => RestartCounter::in_memory(),
        };
        // Checked at startup (`demo::d443a_startup`), so an error here cannot
        // happen in the binary; it leaves N3 as without the demo.
        let n3_relay = crate::demo::d443a_n3_relay(&task_base.config).unwrap_or_else(|e| {
            error!("{e}");
            None
        });
        let path_supervisor = PathSupervisor::new(task_base.config.gtpu_echo_max_misses);
        let qos = QosState::new(task_base.config.n3_dscp.clone());
        Self {
            to_rls: task_base
                .user_plane_drops
                .downlink_sender(&task_base.rls_tx),
            to_ngap: Outbox::new("NGAP", &task_base.ngap_tx, &task_base.signalling_backlogs),
            task_base,
            udp_socket: None,
            ue_contexts: HashMap::new(),
            tunnel_manager: TunnelManager::new(),
            recv_buffer_size: 65535,
            loopback_mode,
            uplink_without_session_drops: 0,
            uplink_without_flow_drops: 0,
            unknown_ext_header_drops: 0,
            unknown_ext_header_answered: None,
            restart_counter,
            path_supervisor,
            #[cfg(feature = "sdap-dataplane")]
            sdap_sessions: HashMap::new(),
            session_drbs: HashMap::new(),
            last_user_plane_activity: HashMap::new(),
            qos_monitoring: HashMap::new(),
            n3_relay,
            qos,
            marked_dscp: AtomicU8::new(0),
            marking_failed: AtomicBool::new(false),
            pending_notifies: VecDeque::new(),
            notify_budget: NOTIFIES_PER_PERIOD,
            forwarding: Forwarding::default(),
        }
    }

    /// The address the GTP-U socket binds: `gtp_ip`, or behind D443A's relay
    /// (#795), which owns `gtp_ip:2152`, the relay's downlink target.
    fn n3_bind_addr(&self) -> SocketAddr {
        let ip = self
            .n3_relay
            .map_or(self.task_base.config.gtp_ip, |r| r.bind_ip);
        SocketAddr::new(ip, GTP_U_PORT)
    }

    /// Where a G-PDU for the uplink tunnel endpoint `upf` is sent: there, or
    /// behind D443A's relay (#795) to the relay, which forwards it to the UPF.
    fn n3_uplink_dest(&self, upf: SocketAddr) -> SocketAddr {
        self.n3_relay.map_or(upf, |r| r.uplink)
    }

    /// Initialize the UDP socket for GTP-U
    async fn init_udp_socket(&mut self) -> Result<(), std::io::Error> {
        let bind_addr = self.n3_bind_addr();

        let socket = UdpSocket::bind(bind_addr).await?;
        info!("GTP-U socket bound to {}", bind_addr);

        self.udp_socket = Some(Arc::new(socket));
        Ok(())
    }

    /// Send a GTP-U message on N3, marked with `dscp` (TS 38.414 §5.4, #890).
    async fn send_n3(
        &self,
        socket: &UdpSocket,
        message: &[u8],
        dest: SocketAddr,
        dscp: Dscp,
    ) -> std::io::Result<usize> {
        // Only this task sends on the socket, so its mark can be set per packet.
        if self.marked_dscp.swap(dscp, Ordering::Relaxed) != dscp {
            if let Err(e) = mark_socket(socket, dscp) {
                // Not with the mark of another flow.
                let _ = mark_socket(socket, 0);
                if !self.marking_failed.swap(true, Ordering::Relaxed) {
                    warn!("N3 packets cannot be marked with DSCP {dscp}: {e}");
                }
            }
        }
        socket.send_to(message, dest).await
    }

    /// The DRBs of a PDU session. One that NGAP did not set up has those that its
    /// identity gives.
    fn drbs_of(&self, ue_id: i32, psi: u8) -> SessionDrbs {
        self.session_drbs
            .get(&(ue_id, psi))
            .copied()
            .unwrap_or_else(|| {
                let drbs = allocate_drbs(psi);
                SessionDrbs {
                    default_drb: drbs.default_drb_id,
                    gbr_drb: Some(drbs.gbr_drb_id),
                }
            })
    }

    /// Drop what this task keeps of a PDU session next to its tunnel.
    fn forget_session(&mut self, ue_id: i32, psi: u8) {
        #[cfg(feature = "sdap-dataplane")]
        self.sdap_sessions.remove(&(ue_id, psi));
        self.session_drbs.remove(&(ue_id, psi));
        self.qos_monitoring.remove(&(ue_id, psi));
        self.qos.remove_session(ue_id, psi);
        self.forwarding.forget_session(ue_id, psi);
        // With no PDU session left there is no user plane to be inactive (#352)
        if self
            .tunnel_manager
            .get_sessions_for_ue(ue_id as u32)
            .is_empty()
        {
            self.last_user_plane_activity.remove(&ue_id);
        }
    }

    /// Handle UE context update from NGAP
    fn handle_ue_context_update(&mut self, ue_id: i32, update: GtpUeContextUpdate) {
        let context = self
            .ue_contexts
            .entry(ue_id)
            .or_insert_with(|| GtpUeContext::new(ue_id));

        if let Some(amf_id) = update.amf_ue_ngap_id {
            context.amf_ue_ngap_id = Some(amf_id);
        }
        if let Some(ambr) = update.ue_ambr {
            self.qos.set_ue_ambr(ue_id, ambr);
        }

        debug!("UE context updated: ue_id={}", ue_id);
    }

    /// The user-inactivity timer (#352), if configured.
    fn inactivity_timer(&self) -> Option<std::time::Duration> {
        self.task_base
            .config
            .inactivity_timer_secs
            .filter(|s| *s > 0)
            .map(std::time::Duration::from_secs)
    }

    /// A user-plane packet was forwarded for `ue_id` (#352).
    fn note_user_plane_activity(&mut self, ue_id: i32) {
        if self.inactivity_timer().is_some() {
            self.last_user_plane_activity
                .insert(ue_id, tokio::time::Instant::now());
        }
    }

    /// The UEs whose user plane has been idle for the inactivity timer, as of
    /// `now` (TS 23.502 §4.2.6, #352). Each is reported once: its entry is
    /// dropped, and only new traffic arms it again.
    fn take_inactive_ues(&mut self, now: tokio::time::Instant) -> Vec<i32> {
        let Some(timer) = self.inactivity_timer() else {
            return Vec::new();
        };
        let mut idle: Vec<i32> = self
            .last_user_plane_activity
            .iter()
            .filter(|(_, last)| now.saturating_duration_since(**last) >= timer)
            .map(|(ue, _)| *ue)
            .collect();
        idle.sort_unstable();
        for ue in &idle {
            self.last_user_plane_activity.remove(ue);
        }
        idle
    }

    /// Ask the AMF to release each UE whose user plane has been inactive for
    /// the inactivity timer: UE CONTEXT RELEASE REQUEST, cause user-inactivity
    /// (TS 38.413 §8.3.2, §9.3.1.2). The AMF's UE CONTEXT RELEASE COMMAND then
    /// releases RRC through the existing path, and the UE goes to CM-IDLE.
    fn release_inactive_ues(&mut self) {
        for ue_id in self.take_inactive_ues(tokio::time::Instant::now()) {
            info!(
                "UE[{ue_id}]: no user-plane activity for {:?}; requesting a release \
                 (user-inactivity)",
                self.inactivity_timer().unwrap_or_default()
            );
            let msg = NgapMessage::UeContextReleaseRequest {
                ue_id,
                cause: UeReleaseRequestCause::UserInactivity,
            };
            self.to_ngap.send(msg);
        }
    }

    /// Handle UE context release from NGAP
    fn handle_ue_context_release(&mut self, ue_id: i32) {
        self.last_user_plane_activity.remove(&ue_id);
        // Delete all PDU sessions for this UE
        let deleted = self.tunnel_manager.delete_sessions_for_ue(ue_id as u32);
        debug!("Deleted {} PDU sessions for UE {}", deleted.len(), ue_id);

        // The SDAP entities go with the sessions they belong to (issue #44). Dropped
        // rather than left to be overwritten because `ue_id`s are reallocated: the
        // next UE handed this id would inherit this one's QFI→DRB mapping, and a
        // downlink packet could be steered onto a GBR bearer nobody established.
        #[cfg(feature = "sdap-dataplane")]
        self.sdap_sessions.retain(|(id, _), _| *id != ue_id);
        self.session_drbs.retain(|(id, _), _| *id != ue_id);
        // Monitoring goes too, for the same reason: a reallocated id must not
        // inherit it.
        self.qos_monitoring.retain(|(id, _), _| *id != ue_id);
        self.qos.remove_ue(ue_id);
        self.forwarding.forget_ue(ue_id);
        self.pending_notifies.retain(|(id, _)| *id != ue_id);

        // Remove UE context
        self.ue_contexts.remove(&ue_id);
        debug!("UE context released: ue_id={}", ue_id);
    }

    /// Handle PDU session create from NGAP
    fn handle_session_create(&mut self, ue_id: i32, resource: PduSessionResource) {
        let created = self.create_tunnel_session(ue_id, &resource);
        // A session with this PSI that was lost is replaced: its loss, if not
        // reported yet, is not news any more, and would end the new one (#889).
        for (id, sessions) in &mut self.pending_notifies {
            if *id == ue_id {
                sessions.retain(|(psi, _)| i32::from(*psi) != resource.psi);
            }
        }
        self.pending_notifies.retain(|(_, s)| !s.is_empty());
        // A new session starts the inactivity clock (#352)
        if created {
            self.note_user_plane_activity(ue_id);
            self.qos.install_session(
                ue_id,
                resource.psi as u8,
                &resource.qos_flows,
                resource.session_ambr,
            );
        }

        // Stand up the session's SDAP entity from the flows the core admitted
        // (issue #44), but only for a session that actually exists -- an entity for a
        // session the tunnel layer refused would map flows onto bearers no downlink
        // packet can reach, and would outlive the failed setup.
        //
        // Done here and not lazily on the first downlink packet because the mapping is
        // a function of the 5QIs, and the 5QIs only ever arrive on this message -- a
        // G-PDU carries a QFI and nothing else, so an entity built from downlink
        // traffic would map every flow to the default DRB, and the GBR bearer the UE
        // was just told to build would never carry anything.
        #[cfg(feature = "sdap-dataplane")]
        if created {
            self.install_sdap_session(ue_id, resource.psi as u8, &resource.qos_flows);
        }
        if created {
            self.install_qos_monitoring(ue_id, resource.psi as u8, &resource.qos_monitoring);
        }
    }

    /// Create the N3 tunnel half of a PDU session; `false` if it could not be made.
    ///
    /// Split out from [`Self::handle_session_create`] because create and modify share
    /// the tunnel work but must NOT share what they do to the SDAP entity: a create
    /// states the session's whole flow set, while a Modify Request's
    /// `qosFlowAddOrModifyRequestList` names only the flows it touches, so treating
    /// the two alike would have a modify silently release every flow it did not
    /// mention.
    fn create_tunnel_session(&mut self, ue_id: i32, resource: &PduSessionResource) -> bool {
        if !self.ue_contexts.contains_key(&ue_id) {
            error!(
                "PDU session create failed: UE context not found for ue_id={}",
                ue_id
            );
            return false;
        }

        let gtp_ip = self.task_base.config.gtp_ip;
        let upf_addr = SocketAddr::new(resource.upf_address, GTP_U_PORT);
        let gnb_addr = SocketAddr::new(gtp_ip, GTP_U_PORT);

        let session = PduSession::new(
            ue_id as u32,
            resource.psi as u8,
            GtpTunnel::new(resource.uplink_teid, upf_addr),
            GtpTunnel::new(resource.downlink_teid, gnb_addr),
        );

        let session = if let Some(qfi) = resource.qfi {
            session.with_qfi(qfi)
        } else {
            session
        };

        match self.tunnel_manager.create_session(session) {
            Ok(()) => {
                info!(
                    "PDU session created: ue_id={}, psi={}, ul_teid={:#x}, dl_teid={:#x}",
                    ue_id, resource.psi, resource.uplink_teid, resource.downlink_teid
                );
            }
            Err(e) => {
                error!("PDU session create failed: {}", e);
            }
        }
        true
    }

    /// Build the SDAP entity for one PDU session from its admitted QoS flows
    /// (TS 37.324 §5.1, issue #44).
    ///
    /// Replaces any previous entity for the same `(ue_id, psi)` outright: this is
    /// called for a *create*, which states the session's whole flow set, and a flow
    /// left over from a previous session on the same id would otherwise keep a DRB
    /// assignment nothing established. See [`Self::amend_sdap_session`] for the
    /// modify case, which must not replace.
    #[cfg(feature = "sdap-dataplane")]
    fn install_sdap_session(&mut self, ue_id: i32, psi: u8, qos_flows: &[QosFlow]) {
        let mut state = SdapSessionState::default();
        Self::admit_flows(&mut state, qos_flows);
        debug!(
            "SDAP entity for ue_id={ue_id} psi={psi}: {} QoS flow(s) admitted {qos_flows:?}",
            qos_flows.len()
        );
        self.sdap_sessions.insert((ue_id, psi), state);
    }

    /// Add or update the named flows on an existing session's SDAP entity, leaving
    /// the flows it does not name alone (issue #44).
    ///
    /// What a Modify Request means: `qosFlowAddOrModifyRequestList` (TS 38.413
    /// §9.3.4.3) is a delta, not a restatement, so flows absent from it are still
    /// admitted. Rebuilding the entity from the delta would release them — and since
    /// `QfiDrbMap` answers `Default` for an unknown QFI, the release would be silent:
    /// a GBR flow would quietly start taking the default bearer instead of the GBR one
    /// the UE is still configured for.
    #[cfg(feature = "sdap-dataplane")]
    fn amend_sdap_session(&mut self, ue_id: i32, psi: u8, qos_flows: &[QosFlow]) {
        let state = self.sdap_sessions.entry((ue_id, psi)).or_default();
        Self::admit_flows(state, qos_flows);
        debug!(
            "SDAP entity for ue_id={ue_id} psi={psi} amended with {} QoS flow(s) {qos_flows:?}",
            qos_flows.len()
        );
    }

    /// Drop the flows a Modify Request's QoS Flow to Release List names from an
    /// existing session's SDAP entity (TS 38.413 §8.2.3.2: "de-associate the QoS
    /// flow with the previously associated DRB"; TS 37.324 §5.3; nextgsim#522).
    ///
    /// From both halves, for the reason [`Self::admit_flows`] gives. A released
    /// QFI then answers `Default` from `QfiDrbMap::drb_for`, the §5.3.1 rule for a
    /// flow with no mapping, rather than keeping a GBR DRB it no longer holds.
    #[cfg(feature = "sdap-dataplane")]
    fn release_sdap_flows(&mut self, ue_id: i32, psi: u8, qfis: &[u8]) {
        if qfis.is_empty() {
            return;
        }
        let Some(state) = self.sdap_sessions.get_mut(&(ue_id, psi)) else {
            return;
        };
        for &qfi in qfis {
            state.qfi_drb.release_flow(qfi);
            state.enforcer.remove_flow(qfi);
        }
        debug!("SDAP entity for ue_id={ue_id} psi={psi}: QoS flow(s) {qfis:?} released");
    }

    /// Admit `qos_flows` into both halves of one session's SDAP state.
    ///
    /// Shared so the mapping and the enforcer can never be given different flow sets:
    /// a QFI in one and not the other is the half-configured state
    /// [`SdapSessionState`] exists to prevent.
    #[cfg(feature = "sdap-dataplane")]
    fn admit_flows(state: &mut SdapSessionState, qos_flows: &[QosFlow]) {
        for &QosFlow { qfi, five_qi, .. } in qos_flows {
            state.qfi_drb.admit_flow(qfi, five_qi);
            // `mbr_kbps` 0 is unlimited, which is deliberate: NGAP's
            // `QosFlowLevelQosParameters` carries the GBR/MBR only for a GBR flow
            // (TS 38.413 §9.3.1.12) and this gNB does not plumb it through yet, so a
            // made-up ceiling would police traffic the core never capped. With no
            // limiter the enforcer resolves the DSCP and admits every packet, which
            // is the honest behaviour -- and the drop path is still live for the day
            // a real MBR is configured.
            //
            // 9 stands in for a dynamic 5QI (non-GBR, default-bearer best effort,
            // TS 23.501 Table 5.7.4-1): the enforcer keys its DSCP lookup on a 5QI
            // and has no "unknown" value, and refusing to configure the flow at all
            // would make `enforce` return `None` for a flow the core DID admit.
            state
                .enforcer
                .configure_flow(qfi, five_qi.unwrap_or(9), 0, 0);
        }
    }

    /// Handle PDU session modify from NGAP (updated tunnel endpoints)
    fn handle_session_modify(&mut self, ue_id: i32, resource: PduSessionResource) {
        // Delete existing session and recreate with updated tunnel info
        let _ = self
            .tunnel_manager
            .delete_session(ue_id as u32, resource.psi as u8);
        let created = self.create_tunnel_session(ue_id, &resource);

        // The SDAP entity survives the tunnel being rebuilt, and only the named flows
        // change (issue #44). Deliberately NOT `install_sdap_session`: the modify's
        // flow list is a delta and a replace would release every flow the SMF did not
        // restate -- and because the tunnel endpoints are all that usually change, the
        // common modify names no flows at all and must leave the mapping untouched.
        #[cfg(feature = "sdap-dataplane")]
        if created {
            self.amend_sdap_session(ue_id, resource.psi as u8, &resource.qos_flows);
            self.release_sdap_flows(ue_id, resource.psi as u8, &resource.qos_flows_to_release);
        }
        #[cfg(not(feature = "sdap-dataplane"))]
        let _ = created;
        // Checked on the tunnel itself rather than `created`, which is also true when
        // `create_session` refused the rebuild: a session left with no tunnel has
        // nothing to monitor (#509).
        if self
            .tunnel_manager
            .has_session(ue_id as u32, resource.psi as u8)
        {
            self.amend_qos_monitoring(ue_id, resource.psi as u8, &resource.qos_monitoring);
            self.qos.amend_session(
                ue_id,
                resource.psi as u8,
                &resource.qos_flows,
                &resource.qos_flows_to_release,
                resource.session_ambr,
            );
        } else {
            self.forget_session(ue_id, resource.psi as u8);
        }
    }

    /// Store the flows a session create asks this gNB to monitor (TS 38.413
    /// §8.2.1.2: "store this information, and, if supported, perform delay
    /// measurement"). A create states the whole set, so it replaces.
    fn install_qos_monitoring(
        &mut self,
        ue_id: i32,
        psi: u8,
        requests: &[(u8, QosMonitoringRequest)],
    ) {
        self.qos_monitoring.remove(&(ue_id, psi));
        self.amend_qos_monitoring(ue_id, psi, requests);
    }

    /// Apply a modify's QoS Monitoring Requests (TS 38.413 §8.2.3.2): a named flow
    /// is (re)configured, `Stop` ends its monitoring, and an unnamed flow keeps
    /// what it had.
    fn amend_qos_monitoring(
        &mut self,
        ue_id: i32,
        psi: u8,
        requests: &[(u8, QosMonitoringRequest)],
    ) {
        if requests.is_empty() {
            return;
        }
        if !self.task_base.config.qos_monitoring.enabled {
            // "if supported": this node is configured not to support it.
            debug!(
                "QoS Monitoring Request for ue_id={ue_id} psi={psi} {requests:?} not \
                 acted on: qos_monitoring.enabled is false"
            );
            return;
        }
        let flows = self.qos_monitoring.entry((ue_id, psi)).or_default();
        for &(qfi, request) in requests {
            if request == QosMonitoringRequest::Stop {
                flows.remove(&qfi);
                info!("QoS monitoring stopped: ue_id={ue_id} psi={psi} qfi={qfi}");
                continue;
            }
            flows
                .entry(qfi)
                .and_modify(|f| f.request = request)
                .or_insert(MonitoredQosFlow {
                    request,
                    pending: None,
                });
            info!("QoS monitoring {request:?}: ue_id={ue_id} psi={psi} qfi={qfi}");
        }
        if flows.is_empty() {
            self.qos_monitoring.remove(&(ue_id, psi));
        }
    }

    /// A DL QoS Monitoring Packet arrived: record T1 and T2 for the flow's
    /// response (TS 23.501 §5.33.3.2), or ignore it for a flow nobody asked this
    /// gNB to monitor (TS 38.415 §5.5.3.8).
    async fn note_qos_monitoring_packet(&mut self, ue_id: i32, psi: u8, qfi: u8, t1: u64) {
        let cfg = &self.task_base.config.qos_monitoring;
        let wait = std::time::Duration::from_millis(cfg.dummy_response_after_ms);
        let Some(flow) = self
            .qos_monitoring
            .get_mut(&(ue_id, psi))
            .and_then(|flows| flows.get_mut(&qfi))
        else {
            debug!(
                "QMP for ue_id={ue_id} psi={psi} qfi={qfi} ignored: QoS monitoring is not \
                 configured for the flow (TS 38.415 §5.5.3.8)"
            );
            return;
        };
        let t2 = ntp_timestamp(std::time::SystemTime::now());
        let request = flow.request;
        let pending = PendingQmp {
            t1,
            t2,
            due: tokio::time::Instant::now() + wait,
        };
        // An older packet still unanswered is answered now rather than dropped:
        // otherwise a UPF probing faster than the dummy wait would never hear back.
        if let Some(older) = flow.pending.replace(pending) {
            self.send_dummy_qmp_response(ue_id, psi, qfi, older, request)
                .await;
        }
        if wait.is_zero() {
            self.flush_due_qmp_responses().await;
        }
    }

    /// Take the flow's unanswered QoS Monitoring Packet, if it has one.
    fn take_pending_qmp(
        &mut self,
        ue_id: i32,
        psi: u8,
        qfi: u8,
    ) -> Option<(PendingQmp, QosMonitoringRequest)> {
        let flow = self.qos_monitoring.get_mut(&(ue_id, psi))?.get_mut(&qfi)?;
        Some((flow.pending.take()?, flow.request))
    }

    /// The UL PDU SESSION INFORMATION frame answering `pending` (TS 38.415
    /// §5.5.2.2): QMP with T1, T2 and T3 (taken now, as the frame is about to be
    /// sent), and the configured RAN-part Delay Results the request asked for.
    fn qmp_response(
        &self,
        qfi: u8,
        pending: PendingQmp,
        request: QosMonitoringRequest,
    ) -> PduSessionInfo {
        let cfg = &self.task_base.config.qos_monitoring;
        PduSessionInfo::uplink(qfi)
            .with_qmp_response(QmpTimestamps {
                dl_sending_time_stamp_repeated: pending.t1,
                dl_received_time_stamp: pending.t2,
                ul_sending_time_stamp: ntp_timestamp(std::time::SystemTime::now()),
            })
            .with_delay_results(
                cfg.ran_dl_delay_ms.filter(|_| request.wants_dl()),
                cfg.ran_ul_delay_ms.filter(|_| request.wants_ul()),
            )
    }

    /// Send `pending`'s response in a dummy UL G-PDU, one without a T-PDU
    /// (TS 23.501 §5.33.3.2, TS 29.281 §5.2.2.7).
    async fn send_dummy_qmp_response(
        &mut self,
        ue_id: i32,
        psi: u8,
        qfi: u8,
        pending: PendingQmp,
        request: QosMonitoringRequest,
    ) {
        let Some(socket) = self.udp_socket.clone() else {
            return;
        };
        let info = self.qmp_response(qfi, pending, request);
        match self.tunnel_manager.encapsulate_uplink_with_info(
            ue_id as u32,
            psi,
            Bytes::new(),
            info,
        ) {
            Ok((header, dest)) => {
                let dest = self.n3_uplink_dest(dest);
                let dscp = self.qos.dscp(ue_id, psi, qfi);
                if let Err(e) = self.send_n3(&socket, &header.encode(), dest, dscp).await {
                    error!("Failed to send dummy UL G-PDU (QMP response): {e}");
                } else {
                    debug!("Sent dummy UL G-PDU (QMP response): ue_id={ue_id} psi={psi} qfi={qfi}");
                }
            }
            Err(e) => {
                // The tunnel went (a purge or an Error Indication) while the packet
                // waited; its monitoring goes with it.
                debug!("QMP response for ue_id={ue_id} psi={psi} dropped: {e}");
                self.qos_monitoring.remove(&(ue_id, psi));
            }
        }
    }

    /// The earliest moment a pending QMP response falls due, if any is pending.
    fn next_qmp_deadline(&self) -> Option<tokio::time::Instant> {
        self.qos_monitoring
            .values()
            .flat_map(|flows| flows.values())
            .filter_map(|f| f.pending.map(|p| p.due))
            .min()
    }

    /// Send a dummy UL G-PDU for every QMP response whose wait for an uplink
    /// packet has run out.
    async fn flush_due_qmp_responses(&mut self) {
        let now = tokio::time::Instant::now();
        let mut due = Vec::new();
        for (&(ue_id, psi), flows) in &mut self.qos_monitoring {
            for (&qfi, flow) in flows.iter_mut() {
                if flow.pending.is_some_and(|p| p.due <= now) {
                    if let Some(p) = flow.pending.take() {
                        due.push((ue_id, psi, qfi, p, flow.request));
                    }
                }
            }
        }
        for (ue_id, psi, qfi, pending, request) in due {
            self.send_dummy_qmp_response(ue_id, psi, qfi, pending, request)
                .await;
        }
    }

    /// Handle PDU session release from NGAP
    fn handle_session_release(&mut self, ue_id: i32, psi: i32) {
        match self.tunnel_manager.delete_session(ue_id as u32, psi as u8) {
            Ok(_) => {
                info!("PDU session released: ue_id={}, psi={}", ue_id, psi);
            }
            // Released here first, on the loss of its tunnel (#888).
            Err(TunnelError::SessionNotFound { .. }) => {
                debug!("PDU session ue_id={ue_id} psi={psi} is already released");
            }
            Err(e) => {
                error!("PDU session release failed: {}", e);
            }
        }
        // See `handle_ue_context_release` for why this is dropped and not left.
        self.forget_session(ue_id, psi as u8);
    }

    /// Handle uplink data PDU from RLS (UE -> UPF), of the QoS flow `qfi`, or of the
    /// session's default flow when the SDAP sublayer told none.
    async fn handle_uplink_data(&mut self, ue_id: i32, psi: i32, qfi: Option<u8>, pdu: Vec<u8>) {
        // N3 carries the PDU session's payload whatever its PDU session type --
        // IPv4, IPv6, IPv4v6, Ethernet or Unstructured (TS 23.501 §5.6.10, TS 29.281
        // §5.1) -- so the gNB does not look inside it. Before #340 every non-IPv4
        // SDU was dropped here, and IPv6 / Ethernet sessions had no uplink. Only the
        // loopback echo below recognises IPv4 (ICMPv4 test mode).
        if pdu.is_empty() {
            debug!("Ignoring an empty uplink SDU");
            return;
        }

        if !self.tunnel_manager.has_session(ue_id as u32, psi as u8) {
            if self.loopback_mode {
                // Loopback mode (no `upf_addr`): there is no core and no UPF, so the
                // session is a local echo and nothing leaves this node.
                self.auto_create_loopback_session(ue_id, psi);
            } else {
                // No N3 tunnel without NGAP: a session's uplink TEID is the UPF's,
                // allocated by the SMF and signalled in PDU Session Resource Setup
                // (or Initial Context Setup / Handover Request), TS 38.413 §8.2.1,
                // TS 23.502 §4.3.2.2.1. Inventing one sent traffic the UPF cannot
                // attribute, and hid a missing user-plane activation behind a
                // tunnel that looked up (#293). The packet is dropped.
                self.drop_uplink_without_session(ue_id, psi);
                return;
            }
        }

        // In loopback mode, echo the packet back to the UE
        if self.loopback_mode {
            self.handle_loopback_data(ue_id, psi, pdu).await;
            return;
        }

        // Normal mode: send to UPF
        let socket = match self.udp_socket.clone() {
            Some(s) => s,
            None => {
                error!("Uplink data failed: UDP socket not initialized");
                return;
            }
        };

        // The PDU Session Container names the packet's QoS flow (TS 38.415
        // §5.5.3.3): the one of its SDAP header (#870), else the default flow.
        let qfi = match qfi {
            Some(qfi) if !self.qos.may_be_flow(ue_id, psi as u8, qfi) => {
                self.drop_uplink_without_flow(ue_id, psi, qfi);
                return;
            }
            Some(qfi) => qfi,
            None => match self.tunnel_manager.uplink_qfi(ue_id as u32, psi as u8) {
                Ok(qfi) => qfi,
                Err(e) => {
                    error!("Uplink encapsulation failed: {}", e);
                    return;
                }
            },
        };
        if !self
            .qos
            .admit(ue_id, psi as u8, qfi, Direction::Uplink, pdu.len())
        {
            return;
        }

        // Encapsulate in GTP-U. An unanswered QoS Monitoring Packet of the flow
        // this packet goes on rides on it (TS 23.501 §5.33.3.2, #509).
        let info = match self.take_pending_qmp(ue_id, psi as u8, qfi) {
            Some((pending, request)) => self.qmp_response(qfi, pending, request),
            None => PduSessionInfo::uplink(qfi),
        };
        let encapsulated = self.tunnel_manager.encapsulate_uplink_with_info(
            ue_id as u32,
            psi as u8,
            Bytes::from(pdu),
            info,
        );
        match encapsulated {
            Ok((header, dest_addr)) => {
                let encoded = header.encode();
                let dest_addr = self.n3_uplink_dest(dest_addr);
                let dscp = self.qos.dscp(ue_id, psi as u8, qfi);
                if let Err(e) = self.send_n3(&socket, &encoded, dest_addr, dscp).await {
                    error!("Failed to send GTP-U uplink: {}", e);
                } else {
                    self.note_user_plane_activity(ue_id);
                    trace!(
                        "Sent uplink GTP-U: ue_id={}, psi={}, teid={:#x}, {} bytes",
                        ue_id,
                        psi,
                        header.teid,
                        encoded.len()
                    );
                }
            }
            Err(e) => {
                error!("Uplink encapsulation failed: {}", e);
            }
        }
    }

    /// Auto-create a loopback PDU session for testing
    fn auto_create_loopback_session(&mut self, ue_id: i32, psi: i32) {
        // Ensure UE context exists
        self.ue_contexts.entry(ue_id).or_insert_with(|| {
            info!("Auto-creating UE context for loopback: ue_id={}", ue_id);
            GtpUeContext::new(ue_id)
        });

        // Create a loopback session with dummy TEIDs
        // TEID format: 0xFFUUPP0X where FF=loopback marker, UU=ue_id (lower 8 bits), PP=psi, X=direction
        let teid_base = 0xFF000000u32;
        let uplink_teid =
            teid_base | ((ue_id as u32 & 0xFF) << 16) | ((psi as u32 & 0xFF) << 8) | 0x01;
        let downlink_teid =
            teid_base | ((ue_id as u32 & 0xFF) << 16) | ((psi as u32 & 0xFF) << 8) | 0x02;

        let gtp_ip = self.task_base.config.gtp_ip;
        let local_addr = SocketAddr::new(gtp_ip, GTP_U_PORT);

        let session = PduSession::new(
            ue_id as u32,
            psi as u8,
            GtpTunnel::new(uplink_teid, local_addr), // Loopback to self
            GtpTunnel::new(downlink_teid, local_addr),
        )
        .with_qfi(1);

        match self.tunnel_manager.create_session(session) {
            Ok(()) => {
                info!(
                    "Loopback PDU session created: ue_id={}, psi={}, ul_teid={:#x}, dl_teid={:#x}",
                    ue_id, psi, uplink_teid, downlink_teid
                );
            }
            Err(e) => {
                error!("Failed to create loopback session: {}", e);
            }
        }

        // One invented flow matching the `with_qfi(1)` this session stamps on its
        // uplink container: nothing told loopback mode a QoS flow, so a dynamic 5QI.
        #[cfg(feature = "sdap-dataplane")]
        self.install_sdap_session(ue_id, psi as u8, &[QosFlow::new(1, None)]);
    }

    /// Count, and log at a bounded rate, an uplink PDU dropped because its PDU
    /// session has no N3 tunnel (#293).
    ///
    /// The first drop is a warning: in a working network it means the UE sends on a
    /// DRB the gNB never set up a session for, typically after a gNB restart or an
    /// AMF loss that took the session's resources (TS 24.501 §5.6.1: the UE must
    /// Service Request them back). Later drops are logged once every
    /// `UPLINK_WITHOUT_SESSION_LOG_EVERY` PDUs, so a UE sending at line rate
    /// cannot flood the log.
    fn drop_uplink_without_session(&mut self, ue_id: i32, psi: i32) {
        self.uplink_without_session_drops = self.uplink_without_session_drops.saturating_add(1);
        let n = self.uplink_without_session_drops;
        if n == 1 || n.is_multiple_of(UPLINK_WITHOUT_SESSION_LOG_EVERY) {
            warn!(
                "Uplink dropped: UE[{ue_id}] PSI {psi} has no PDU session resources \
                 (no PDU Session Resource Setup); {n} such PDU(s) dropped so far"
            );
        } else {
            debug!("Uplink dropped: UE[{ue_id}] PSI {psi} has no PDU session resources");
        }
    }

    /// Count, and log at a bounded rate, an uplink PDU dropped because its SDAP
    /// header names a QoS flow that the session does not have (#870). The core knows
    /// no such flow, and sending the packet on another one would report it wrongly.
    fn drop_uplink_without_flow(&mut self, ue_id: i32, psi: i32, qfi: u8) {
        self.uplink_without_flow_drops = self.uplink_without_flow_drops.saturating_add(1);
        let n = self.uplink_without_flow_drops;
        if n == 1 || n.is_multiple_of(UPLINK_WITHOUT_SESSION_LOG_EVERY) {
            warn!(
                "Uplink dropped: UE[{ue_id}] PSI {psi} has no QoS flow with QFI {qfi}; {n} such \
                 PDU(s) dropped so far"
            );
        } else {
            debug!("Uplink dropped: UE[{ue_id}] PSI {psi} has no QoS flow with QFI {qfi}");
        }
    }

    /// Handle loopback data - echo packet back to UE
    ///
    /// `&mut self` since issue #44: with `sdap-dataplane` the echo is a downlink SDU
    /// like any other and goes through the SDAP transmit operation, which advances the
    /// flow's token bucket.
    async fn handle_loopback_data(&mut self, ue_id: i32, psi: i32, pdu: Vec<u8>) {
        // For ICMP echo request, swap source and destination and change type to echo reply
        let mut response = pdu.clone();

        // Only an IPv4 ICMP echo request is answered as such; any other SDU (IPv6,
        // Ethernet, Unstructured) is echoed back unchanged (#340).
        if response.len() >= 20 && response[0] >> 4 == 4 {
            // Extract IP header fields
            let ip_header_len = ((response[0] & 0x0F) * 4) as usize;

            if response.len() >= ip_header_len + 8 {
                // Check if it's ICMP (protocol = 1)
                let protocol = response[9];
                if protocol == 1 {
                    // Swap source and destination IP addresses
                    let src_ip: [u8; 4] = response[12..16].try_into().expect("value expected");
                    let dst_ip: [u8; 4] = response[16..20].try_into().expect("value expected");
                    response[12..16].copy_from_slice(&dst_ip);
                    response[16..20].copy_from_slice(&src_ip);

                    // Check if it's ICMP Echo Request (type = 8)
                    let icmp_offset = ip_header_len;
                    if response[icmp_offset] == 8 {
                        // Change to Echo Reply (type = 0)
                        response[icmp_offset] = 0;

                        // Recalculate ICMP checksum
                        // First, zero out the old checksum
                        response[icmp_offset + 2] = 0;
                        response[icmp_offset + 3] = 0;

                        // Calculate new checksum over ICMP message
                        let icmp_data = &response[icmp_offset..];
                        let checksum = self.calculate_icmp_checksum(icmp_data);
                        response[icmp_offset + 2] = (checksum >> 8) as u8;
                        response[icmp_offset + 3] = (checksum & 0xFF) as u8;

                        // Recalculate IP header checksum
                        response[10] = 0;
                        response[11] = 0;
                        let ip_checksum = self.calculate_ip_checksum(&response[..ip_header_len]);
                        response[10] = (ip_checksum >> 8) as u8;
                        response[11] = (ip_checksum & 0xFF) as u8;

                        info!(
                            "Loopback ICMP: {} -> {} (echo reply), {} bytes",
                            format!("{}.{}.{}.{}", dst_ip[0], dst_ip[1], dst_ip[2], dst_ip[3]),
                            format!("{}.{}.{}.{}", src_ip[0], src_ip[1], src_ip[2], src_ip[3]),
                            response.len()
                        );
                    }
                }
            }
        }

        // The loopback echo is a downlink SDU, so it takes the same SDAP path a real
        // one does -- otherwise the loopback mode would be the one configuration in
        // which the UE receives a bearer's PDUs without the header it was told to
        // strip, and every loopback ping would lose its first payload octet.
        //
        // The session's own default QFI, because a locally generated echo has no PDU
        // Session Container to read one from, and no RQI: reflective QoS is the core's
        // instruction to the UE (TS 23.501 §5.7.5) and this packet never saw the core.
        #[cfg(feature = "sdap-dataplane")]
        let (drb_id, response) = {
            let qfi = self
                .tunnel_manager
                .get_session(ue_id as u32, psi as u8)
                .and_then(|s| s.qfi)
                .unwrap_or(0);
            let Some(resolved) = self.sdap_downlink(ue_id, psi as u8, qfi, false, &response) else {
                return;
            };
            resolved
        };
        // Without the feature the session has one bearer, and the payload is the bare IP
        // packet.
        #[cfg(not(feature = "sdap-dataplane"))]
        let drb_id = i32::from(self.drbs_of(ue_id, psi as u8).default_drb);

        // Send the response back to the UE via RLS
        let msg = RlsMessage::DownlinkData {
            ue_id,
            psi,
            drb_id,
            pdu: response.into(),
        };

        if self.to_rls.offer(msg) {
            debug!(
                "Sent loopback data: ue_id={}, psi={}, drb_id={}",
                ue_id, psi, drb_id
            );
        }
    }

    /// Calculate ICMP checksum
    fn calculate_icmp_checksum(&self, data: &[u8]) -> u16 {
        self.calculate_checksum(data)
    }

    /// Calculate IP header checksum
    fn calculate_ip_checksum(&self, header: &[u8]) -> u16 {
        self.calculate_checksum(header)
    }

    /// Calculate internet checksum (RFC 1071)
    fn calculate_checksum(&self, data: &[u8]) -> u16 {
        let mut sum: u32 = 0;
        let mut i = 0;

        // Sum 16-bit words
        while i + 1 < data.len() {
            sum += ((data[i] as u32) << 8) | (data[i + 1] as u32);
            i += 2;
        }

        // Add odd byte if present
        if i < data.len() {
            sum += (data[i] as u32) << 8;
        }

        // Fold 32-bit sum to 16 bits
        while (sum >> 16) != 0 {
            sum = (sum & 0xFFFF) + (sum >> 16);
        }

        // Return one's complement
        !sum as u16
    }

    /// Handle received GTP-U packet from network (UPF -> UE)
    async fn handle_udp_receive(&mut self, data: &[u8], _source: SocketAddr) {
        // Decode GTP-U header
        let header = match GtpHeader::decode(data) {
            Ok(h) => h,
            Err(GtpError::UnknownExtHeader {
                ext_type,
                message_type,
            }) => {
                self.drop_unknown_ext_header(ext_type, message_type, _source)
                    .await;
                return;
            }
            Err(e) => {
                error!("Failed to decode GTP-U: {}", e);
                return;
            }
        };

        match header.message_type {
            GtpMessageType::GPdu => {
                self.handle_downlink_gpdu(&header, _source).await;
            }
            GtpMessageType::EchoRequest => {
                self.handle_echo_request(&header, _source).await;
            }
            GtpMessageType::EchoResponse => {
                self.handle_echo_response(&header, _source).await;
            }
            GtpMessageType::ErrorIndication => {
                self.handle_error_indication(&header, _source).await;
            }
            GtpMessageType::EndMarker => {
                self.handle_end_marker(&header).await;
            }
            other => {
                warn!("Unhandled GTP-U message type: {:?}", other);
            }
        }
    }

    /// Handle downlink G-PDU (user data from UPF)
    async fn handle_downlink_gpdu(&mut self, header: &GtpHeader, source: SocketAddr) {
        // Packets that the source of a handover forwards have a tunnel of their own (#901).
        let forwarded_for = self.forwarding.session_of(header.teid);
        let forwarded = forwarded_for.is_some();
        let decapsulated = match forwarded_for {
            Some((ue_id, psi)) => Ok(DecapsulatedDownlink::new(header, ue_id as u32, psi)),
            None => self.tunnel_manager.decapsulate_downlink(header),
        };
        match decapsulated {
            Ok(dl) => {
                let ue_id = dl.ue_id as i32;
                let psi = dl.psi as i32;

                // The packet's QoS flow; without a PDU Session Container the session's
                // default one.
                let qfi = dl.qfi.or_else(|| {
                    self.tunnel_manager
                        .get_session(dl.ue_id, dl.psi)
                        .and_then(|s| s.qfi)
                });
                if self.forward_downlink(header, &dl, qfi.unwrap_or(0)).await {
                    return;
                }
                // Not a G-PDU to measure with here: the UPF sent it to the source.
                if forwarded && dl.payload.is_empty() {
                    return;
                }

                // A QoS Monitoring Packet (TS 38.415 §5.5.3.8, #509). It is acted on
                // only for a flow being monitored; a dummy one (no T-PDU) is never
                // delivered to the UE (TS 29.244 §5.24.4.3 NOTE), whether or not it
                // was acted on.
                if let Some(t1) = dl.dl_sending_time_stamp.filter(|_| !forwarded) {
                    self.note_qos_monitoring_packet(ue_id, dl.psi, dl.qfi.unwrap_or(0), t1)
                        .await;
                    if dl.payload.is_empty() {
                        debug!(
                            "Dummy DL G-PDU (QMP, no T-PDU) for ue_id={ue_id} psi={psi} \
                             qfi={:?} not delivered to the UE",
                            dl.qfi
                        );
                        return;
                    }
                }

                // TS 23.501 §5.7.2.6: the (R)AN enforces the UE-AMBR (#891).
                if !self.qos.admit(
                    ue_id,
                    dl.psi,
                    qfi.unwrap_or(0),
                    Direction::Downlink,
                    dl.payload.len(),
                ) {
                    return;
                }

                // amfg-09: the DL QFI/RQI arrive in the PDU Session Container
                // (TS 38.415 §5.5.2.1) and are what selects the QoS flow toward the
                // UE. Without `sdap-dataplane` there is no SDAP sublayer to act on
                // them: the session has one radio bearer, and the metadata only
                // reaches the log.
                #[cfg(not(feature = "sdap-dataplane"))]
                let (drb_id, pdu) = (
                    i32::from(self.drbs_of(ue_id, dl.psi).default_drb),
                    dl.payload.to_vec(),
                );

                // With the feature the QFI does the two jobs TS 37.324 gives it: §5.1
                // picks the DRB, and §6.2.2.2 puts the QFI and RQI on the wire so the
                // UE can attribute the SDU to a flow (and act on reflective QoS)
                // rather than inferring it from the bearer. Returns `None` for a
                // packet the enforcer policed away, which must not be forwarded.
                #[cfg(feature = "sdap-dataplane")]
                let (drb_id, pdu) = {
                    // A G-PDU may arrive with no PDU Session Container at all, and a
                    // header still has to carry SOME QFI. The session's default flow
                    // is the honest answer -- it is the flow the core set the session
                    // up with -- and 0 only if even that is unknown, which keeps the
                    // SDU on the default DRB per §5.3.1 rather than dropping it.
                    let Some(resolved) =
                        self.sdap_downlink(ue_id, dl.psi, qfi.unwrap_or(0), dl.rqi, dl.payload)
                    else {
                        return;
                    };
                    resolved
                };

                self.note_user_plane_activity(ue_id);
                let msg = RlsMessage::DownlinkData {
                    ue_id,
                    psi,
                    drb_id,
                    pdu: pdu.into(),
                };

                if self.deliver_in_order(ue_id, dl.psi, forwarded, msg) {
                    trace!(
                        "Forwarded downlink data: ue_id={}, psi={}, drb_id={}, qfi={:?}, rqi={}, \
                         {} bytes",
                        dl.ue_id,
                        dl.psi,
                        drb_id,
                        dl.qfi,
                        dl.rqi,
                        dl.payload.len()
                    );
                }
            }
            Err(TunnelError::TunnelNotFound(teid)) => {
                // TS 29.281 §7.3.1: discard the G-PDU and, for a non-zero TEID, tell
                // the sender the tunnel is invalid so it can release it. An all-zeros
                // TEID names no tunnel, so there is nothing to invalidate and the
                // spec explicitly excludes it -- answering one would ask a peer to
                // release a tunnel that does not exist.
                if teid == 0 {
                    debug!(
                        "Discarded G-PDU on the all-zeros TEID from {source}: no Error \
                            Indication is owed (TS 29.281 §7.3.1)"
                    );
                    return;
                }
                self.send_error_indication(teid, source).await;
            }
            Err(e) => {
                error!("Downlink decapsulation failed: {}", e);
            }
        }
    }

    /// Sends a downlink packet of the flow `qfi` to the target of the UE's handover, as it
    /// came from the UPF (TS 38.300 §9.2.3.2.3). `false` if it is not to be forwarded.
    async fn forward_downlink(
        &mut self,
        received: &GtpHeader,
        dl: &DecapsulatedDownlink<'_>,
        qfi: u8,
    ) -> bool {
        let ue_id = dl.ue_id as i32;
        let Some(tunnel) = self.forwarding.tunnel_for(ue_id, dl.psi, qfi) else {
            return false;
        };
        // One without user data measures the path to this gNB.
        if dl.payload.is_empty() {
            return true;
        }
        // The UPF finds the forwarding rule by the QFI. The time stamp of a QoS
        // Monitoring Packet stays here.
        let container = received.pdu_session_info().map_or_else(
            || PduSessionInfo::downlink(qfi),
            |info| PduSessionInfo {
                dl_sending_time_stamp: None,
                ..info.clone()
            },
        );
        let message =
            GtpHeader::g_pdu(tunnel.teid, dl.payload.clone()).with_pdu_session_info(container);
        let dest = self.n3_uplink_dest(tunnel.address);
        let Some(socket) = self.udp_socket.clone() else {
            return true;
        };
        let dscp = self.qos.dscp(ue_id, dl.psi, qfi);
        match self.send_n3(&socket, &message.encode(), dest, dscp).await {
            Ok(_) => self.note_user_plane_activity(ue_id),
            Err(e) => error!("Failed to forward a downlink packet of UE[{ue_id}]: {e}"),
        }
        true
    }

    /// Handle an End Marker: no more packets come on its tunnel (TS 29.281 §7.3.2). The
    /// source of a handover passes it on after the packets it forwarded, and the target
    /// goes on with those of the new path. One for an unknown TEID is discarded.
    async fn handle_end_marker(&mut self, header: &GtpHeader) {
        let forwarded_for = self.forwarding.session_of(header.teid);
        let session = forwarded_for.or_else(|| {
            let session = self.tunnel_manager.find_by_downlink_teid(header.teid)?;
            Some((session.ue_id as i32, session.psi))
        });
        let Some((ue_id, psi)) = session else {
            debug!(
                "End Marker for the unknown TEID {:#x} discarded",
                header.teid
            );
            return;
        };
        debug!(
            "End Marker for UE[{ue_id}] PDU session {psi}, TEID {:#x}",
            header.teid
        );
        if forwarded_for.is_some() {
            self.forwarding.end_marker(ue_id, psi);
            self.deliver_held();
        } else if let (Some((tunnel, qfi)), Some(socket)) = (
            self.forwarding.tunnel_of_session(ue_id, psi),
            self.udp_socket.clone(),
        ) {
            let mut message = GtpHeader::new(GtpMessageType::EndMarker, tunnel.teid, Bytes::new());
            if let Some(info) = header.pdu_session_info() {
                message = message.with_pdu_session_info(info.clone());
            }
            let dest = self.n3_uplink_dest(tunnel.address);
            // Marked as the packets before it, so that it does not overtake them.
            let dscp = self.qos.dscp(ue_id, psi, qfi);
            if let Err(e) = self.send_n3(&socket, &message.encode(), dest, dscp).await {
                error!("Failed to forward the End Marker of UE[{ue_id}]: {e}");
            }
        }
    }

    /// Gives a downlink packet to the RLS task, or keeps it while the UE has to get
    /// others first (#901). `false` if it was not given to the RLS task now.
    fn deliver_in_order(
        &mut self,
        ue_id: i32,
        psi: u8,
        forwarded: bool,
        packet: RlsMessage,
    ) -> bool {
        let now = tokio::time::Instant::now();
        match self.forwarding.sort(ue_id, psi, forwarded, packet, now) {
            Downlink::Deliver(packet) => self.to_rls.offer(packet),
            Downlink::Held => false,
            Downlink::Dropped => {
                debug!("UE[{ue_id}] PDU session {psi}: too much waits; packet dropped");
                self.task_base.user_plane_drops.add_downlink(1);
                false
            }
        }
    }

    /// Gives the RLS task the held packets that can go now, as many as it has room for.
    /// The rest follows from [`Self::run`].
    fn deliver_held(&mut self) {
        while self.forwarding.has_ready() {
            let permit = match self.task_base.rls_tx.try_reserve() {
                Ok(permit) => Some(permit),
                Err(mpsc::error::TrySendError::Full(())) => return,
                Err(mpsc::error::TrySendError::Closed(())) => None,
            };
            match (permit, self.forwarding.next_ready()) {
                (Some(permit), Some(packet)) => permit.send(TaskMessage::Message(packet)),
                _ => self.task_base.user_plane_drops.add_downlink(1),
            }
        }
    }

    /// Forward the downlink of `sessions` to the target of the UE's handover (#901).
    fn start_forwarding(&mut self, ue_id: i32, sessions: Vec<(u8, DlForwarding)>) {
        for (psi, DlForwarding { tunnel, qfis }) in sessions {
            info!(
                "UE[{ue_id}] PDU session {psi}: downlink of QFIs {qfis:?} forwarded to {} \
                 TEID {:#x}",
                tunnel.address, tunnel.teid
            );
            let address = SocketAddr::new(tunnel.address, GTP_U_PORT);
            self.forwarding
                .start(ue_id, psi, GtpTunnel::new(tunnel.teid, address), qfis);
        }
    }

    /// The SDAP downlink transmit operation: police the flow, pick its DRB, and
    /// prepend the header (TS 37.324 §5.2.1/§5.1/§6.2.2.2, issue #44).
    ///
    /// Returns the `(drb_id, sdap_pdu)` to forward, or `None` when the packet must be
    /// discarded. The two decisions are made together because they read the same
    /// per-session state, and splitting them would let a caller forward a packet the
    /// enforcer refused.
    #[cfg(feature = "sdap-dataplane")]
    fn sdap_downlink(
        &mut self,
        ue_id: i32,
        psi: u8,
        qfi: u8,
        rqi: bool,
        payload: &[u8],
    ) -> Option<(i32, Vec<u8>)> {
        // The identities that the UE was told (#988)
        let drbs = self.drbs_of(ue_id, psi);

        // Enforcement before the header, so a policed packet costs no allocation.
        //
        // `None` from `enforce` means this QFI was never configured -- an unadmitted
        // flow, or a session created on a path that carried no `QosFlowSetupInfo`.
        // Forwarded, deliberately: the core is the authority on what it admitted, and
        // dropping here would lose traffic the UPF accepted and already billed. The
        // same reasoning is why `QfiDrbMap::drb_for` answers `Default` rather than
        // erroring for an unknown QFI.
        let (drb_choice, dscp) = match self.sdap_sessions.get_mut(&(ue_id, psi)) {
            Some(state) => {
                let choice = state.qfi_drb.drb_for(qfi);
                match state.enforcer.enforce(qfi, payload.len()) {
                    Some((false, _)) => {
                        // Over the flow's MBR (TS 23.501 §5.7.2.6). Dropped at the
                        // gNB rather than passed to RLC, because the point of a
                        // per-flow ceiling is that the excess never reaches the air
                        // interface -- forwarding it and letting the radio shed it
                        // would police nothing.
                        warn!(
                            "Dropped a downlink SDU over its MBR: ue_id={ue_id}, psi={psi}, \
                             qfi={qfi}, {} bytes",
                            payload.len()
                        );
                        return None;
                    }
                    Some((true, dscp)) => (choice, Some(dscp)),
                    None => (choice, None),
                }
            }
            // No SDAP entity for this session at all: a session the auto-create
            // paths stood up, or a downlink packet that beat its SessionCreate.
            // Everything goes to the default DRB, which is §5.3.1's rule and keeps
            // the SDU moving.
            None => {
                debug!(
                    "No SDAP entity for ue_id={ue_id} psi={psi}; QFI {qfi} takes the default \
                     DRB (TS 37.324 §5.3.1)"
                );
                (DrbChoice::Default, None)
            }
        };

        let drb_id = match drb_choice {
            DrbChoice::Default => drbs.default_drb,
            // A session without a GBR DRB has every flow on the default one.
            DrbChoice::Gbr => drbs.gbr_drb.unwrap_or(drbs.default_drb),
        };
        // A QFI wider than the six-bit field cannot be signalled at all
        // (TS 38.413 caps `QosFlowIdentifier` at 63, so this needs a non-conformant
        // peer). Dropped rather than truncated: a truncated QFI would have the UE
        // attribute the SDU to a DIFFERENT flow, which is worse than losing it.
        // RDI clear (TS 37.324 §6.2.2.2): this gNB signals the UE's uplink
        // QoS-flow-to-DRB mapping by RRC and never asks for the reflective one
        // (§5.3.2), so every downlink header is the ordinary RDI = 0 one (#729).
        let pdu = match nextgsim_pdcp::sdap::build_dl_pdu(
            nextgsim_pdcp::SdapHeader {
                qfi,
                rqi,
                rdi: false,
            },
            payload,
        ) {
            Ok(pdu) => pdu,
            Err(e) => {
                warn!("Dropped a downlink SDU with an unencodable SDAP header: {e}");
                return None;
            }
        };

        debug!(
            "SDAP DL: ue_id={ue_id}, psi={psi}, qfi={qfi}, rqi={rqi} -> DRB {drb_id} \
             ({drb_choice:?}), dscp={}",
            dscp.map_or_else(|| "unconfigured".to_string(), |d| d.to_string())
        );
        Some((drb_id as i32, pdu))
    }

    /// Send a GTP-U Error Indication naming `teid` to `dest` (TS 29.281 §7.3.1).
    ///
    /// The GTP-U Peer Address is the destination address of the G-PDU that had no
    /// tunnel: the N3 address this gNB announced (nextgsim#826). It is not read
    /// from the socket, because behind a NAT or a relay the socket's address is not
    /// the one the sender has for the tunnel.
    async fn send_error_indication(&self, teid: u32, dest: SocketAddr) {
        let Some(socket) = &self.udp_socket else {
            return;
        };
        let indication = GtpHeader::error_indication(teid, self.task_base.config.n3_address());
        let encoded = indication.encode();
        if let Err(e) = self.send_n3(socket, &encoded, dest, 0).await {
            error!("Failed to send Error Indication to {dest}: {e}");
        } else {
            debug!(
                "Sent Error Indication for unknown TEID {teid:#x} to {dest} \
                 (TS 29.281 §7.3.1)"
            );
        }
    }

    /// Counts a message dropped for an extension header of unknown type that this gNB has
    /// to know. Logs an error and, for a G-PDU or a request, tells the sender the types it
    /// knows (TS 29.281 §5.2.1), both once per [`UNKNOWN_EXT_HEADER_PERIOD`].
    async fn drop_unknown_ext_header(
        &mut self,
        ext_type: u8,
        message_type: GtpMessageType,
        source: SocketAddr,
    ) {
        self.unknown_ext_header_drops = self.unknown_ext_header_drops.saturating_add(1);
        let now = tokio::time::Instant::now();
        if self
            .unknown_ext_header_answered
            .is_some_and(|last| now.duration_since(last) < UNKNOWN_EXT_HEADER_PERIOD)
        {
            return;
        }
        self.unknown_ext_header_answered = Some(now);
        error!(
            "{message_type:?} from {source} dropped: it has an extension header of the unknown \
             type {ext_type:#x}, which must be understood; {} such message(s) so far",
            self.unknown_ext_header_drops
        );
        if !matches!(
            message_type,
            GtpMessageType::GPdu | GtpMessageType::EchoRequest
        ) {
            return;
        }
        let Some(socket) = &self.udp_socket else {
            return;
        };
        // To the user plane port, whatever port the message came from (§4.4.2.5)
        let dest = SocketAddr::new(source.ip(), self.task_base.config.upf_port);
        let encoded = GtpHeader::supported_extension_headers_notification().encode();
        if let Err(e) = self.send_n3(socket, &encoded, dest, 0).await {
            error!("Failed to send Supported Extension Headers Notification to {dest}: {e}");
        }
    }

    /// Handle a received GTP-U Error Indication (TS 29.281 §4.4.2.4, TS 23.007).
    ///
    /// The peer could not match a G-PDU **this node sent**, so the tunnel is gone at
    /// the far end and keeping it here only black-holes traffic. Release it.
    async fn handle_error_indication(&mut self, header: &GtpHeader, source: SocketAddr) {
        let Some(teid) = header.error_indication_teid() else {
            warn!(
                "Error Indication from {source} carries no Tunnel Endpoint Identifier \
                   Data I; nothing to release"
            );
            return;
        };
        // The GTP-U Peer Address IE names the tunnel together with the TEID. Prefer it
        // over the datagram source: they agree on a direct path, and where they do not
        // (a relay), the IE is the one that identifies the tunnel.
        let peer = header
            .error_indication_peer()
            .unwrap_or_else(|| source.ip());

        if self.forwarding.tunnel_lost(teid, peer) {
            info!("The forwarding tunnel {teid:#x} at {peer} has ended (TS 29.281 §7.3.1)");
            return;
        }

        let Some(session) = self.tunnel_manager.find_by_uplink_teid(teid, peer) else {
            debug!(
                "Error Indication from {source} names uplink TEID {teid:#x} at {peer}, \
                 which this gNB holds no session for; nothing to release"
            );
            return;
        };
        let (ue_id, psi) = (session.ue_id, session.psi);
        match self.tunnel_manager.delete_session(ue_id, psi) {
            Ok(_) => {
                self.forget_session(ue_id as i32, psi);
                info!(
                    "Released PDU session ue_id={ue_id} psi={psi} on an Error Indication for \
                     uplink TEID {teid:#x} from {peer} (TS 29.281 §4.4.2.4)"
                );
                // Report it northbound as well (#91). Releasing locally and saying
                // nothing leaves the AMF and SMF holding a session the RAN has dropped,
                // which is the same one-sided state this release exists to end -- just in
                // the other direction. Added here rather than left for the restart path
                // alone, because a module where one purge reports and its neighbour does
                // not is worse than either behaviour on its own.
                self.report_released_sessions(vec![(ue_id, psi)], "an Error Indication");
            }
            Err(e) => error!("Failed to release ue_id={ue_id} psi={psi}: {e}"),
        }
    }

    /// Handle a received GTP-U Echo Response: the path is alive.
    ///
    /// Required by path supervision, not optional bookkeeping -- without it every
    /// answered Echo Request stays outstanding and a live path is counted as missing.
    async fn handle_echo_response(&mut self, response: &GtpHeader, source: SocketAddr) {
        match self
            .path_supervisor
            .note_echo_response(source, response.recovery_restart_counter())
        {
            EchoOutcome::Alive => {
                debug!("GTP-U path to {source} confirmed alive");
            }
            EchoOutcome::Recovered => {
                info!("GTP-U path to {source} recovered");
            }
            EchoOutcome::PeerRestarted { previous, current } => {
                warn!(
                    "GTP-U peer {source} restarted: Recovery counter {previous:?} -> \
                     {current}; purging this gNB's tunnels toward it (TS 23.007 §20)"
                );
                // TS 23.007 §20: the peer of a restarted node purges the contexts it held
                // for it. A restarted UPF has lost its side of every tunnel, so uplink
                // G-PDUs into them are answered with an Error Indication at best and
                // dropped silently at worst -- #43 made the inbound Error Indication
                // converge the state one tunnel at a time, and only if the UPF bothers to
                // answer. This is the same convergence in one step.
                //
                // Scoped to the restarted peer by uplink tunnel address: a gNB with
                // sessions on two UPFs must not lose the healthy one's.
                self.purge_peer_tunnels(source.ip(), "a peer restart").await;
            }
        }
    }

    /// Release every PDU session whose uplink tunnel points at `peer`, and report them
    /// (TS 23.007 §20).
    ///
    /// The session list is collected before anything is deleted: `delete_session` needs
    /// `&mut self` and the iterator from `all_sessions` borrows it immutably.
    async fn purge_peer_tunnels(&mut self, peer: IpAddr, reason: &str) {
        let doomed: Vec<(u32, u8)> = self
            .tunnel_manager
            .all_sessions()
            .filter(|session| session.uplink_tunnel.address.ip() == peer)
            .map(|session| (session.ue_id, session.psi))
            .collect();

        if doomed.is_empty() {
            info!(
                "GTP-U peer {peer}: {reason}, and this gNB holds no tunnels toward it; \
                 nothing to purge"
            );
            return;
        }

        let mut released = Vec::with_capacity(doomed.len());
        for (ue_id, psi) in doomed {
            match self.tunnel_manager.delete_session(ue_id, psi) {
                Ok(_) => {
                    self.forget_session(ue_id as i32, psi);
                    released.push((ue_id, psi));
                }
                // Kept going rather than returned: one session that cannot be deleted
                // must not leave the rest of a restarted peer's tunnels in place.
                Err(e) => error!(
                    "Failed to purge ue_id={ue_id} psi={psi} toward {peer} after {reason}: {e}"
                ),
            }
        }
        info!(
            "Purged {} PDU session(s) toward {peer} after {reason} (TS 23.007 §20)",
            released.len()
        );
        self.report_released_sessions(released, reason);
    }

    /// Tell the AMF about PDU sessions this gNB has already released, so the 5GC stops
    /// believing otherwise (TS 38.413 §8.3.5, PDU SESSION RESOURCE NOTIFY).
    ///
    /// This is the answer to #91's first criterion: **notify, do not release locally and
    /// stay quiet**. The sessions exist in the 5GC too, so a purely local delete leaves
    /// the AMF and SMF holding them -- the mirror image of the stale state being cleaned
    /// up. `PDU SESSION RESOURCE NOTIFY` is the NG-RAN-initiated procedure for exactly
    /// this, and unlike `UE CONTEXT RELEASE REQUEST` it has per-session granularity, so a
    /// UE with a second session on a healthy UPF keeps it.
    ///
    /// `TransportResourceUnavailable` (TS 38.413 §9.3.1.2, `CauseTransport`) is the cause,
    /// because that is what actually happened: the GTP-U path's state is gone. Reporting a
    /// radio-network cause would tell the SMF the radio failed.
    ///
    /// Grouped per UE because the procedure is UE-associated -- one Notify per UE, however
    /// many of its sessions were on the restarted peer. `BTreeMap` rather than `HashMap`
    /// so the order is deterministic: a test reading two Notifies off a channel would
    /// otherwise be asserting on hash iteration order.
    ///
    /// Delivery is best-effort and there is no retry: the procedure has no response
    /// message, so an AMF that is down when this is sent never learns. That ceiling is
    /// `send_pdu_session_resource_notify`'s and is recorded there; it is not made worse
    /// here.
    ///
    /// The NGAP task releases the sessions in the UE context and over Uu with it
    /// (#888). At most [`NOTIFIES_PER_PERIOD`] go out per [`NOTIFY_PERIOD`], the rest
    /// waits (#889).
    fn report_released_sessions(&mut self, released: Vec<(u32, u8)>, reason: &str) {
        let mut per_ue: BTreeMap<u32, Vec<(u8, NotifyCause)>> = BTreeMap::new();
        for (ue_id, psi) in released {
            per_ue
                .entry(ue_id)
                .or_default()
                .push((psi, NotifyCause::TransportResourceUnavailable));
        }

        for (ue_id, released_sessions) in per_ue {
            debug!("Reporting the sessions released for ue_id={ue_id} after {reason}");
            self.pending_notifies
                .push_back((ue_id as i32, released_sessions));
        }
        self.send_pending_notifies();
    }

    /// Send the reports that this period still allows.
    fn send_pending_notifies(&mut self) {
        while self.notify_budget > 0 {
            let Some((ue_id, released_sessions)) = self.pending_notifies.pop_front() else {
                return;
            };
            self.notify_budget -= 1;
            self.to_ngap.send(NgapMessage::PduSessionResourceNotify {
                ue_id,
                released_sessions,
                // No surviving-session QoS changes to report: every session named here is
                // gone, not degraded.
                notified_sessions: Vec::new(),
            });
        }
    }

    /// A [`NOTIFY_PERIOD`] is over.
    fn start_notify_period(&mut self) {
        self.notify_budget = NOTIFIES_PER_PERIOD;
        self.send_pending_notifies();
    }

    /// Handle GTP-U Echo Request
    async fn handle_echo_request(&self, request: &GtpHeader, source: SocketAddr) {
        let socket = match &self.udp_socket {
            Some(s) => s,
            None => return,
        };

        // Build Echo Response
        let mut response = GtpHeader::echo_response(request.teid);
        if let Some(seq) = request.sequence_number {
            response = response.with_sequence_number(seq);
        }
        // Recovery IE, mandatory in an Echo Response (TS 29.281 Table 7.2.2-1),
        // carrying this node's real restart counter. It used to be a hardcoded
        // `[14, 0]`, which encodes correctly and defeats the mechanism: a constant
        // makes every restart of this gNB invisible to its peers (TS 23.007).
        let response = response.with_recovery(self.restart_counter.value());

        let encoded = response.encode();
        if let Err(e) = self.send_n3(socket, &encoded, source, 0).await {
            error!("Failed to send Echo Response: {}", e);
        } else {
            debug!("Sent Echo Response to {}", source);
        }
    }

    /// The peers whose N3 path is worth supervising: every distinct UPF address an
    /// active uplink tunnel points at.
    ///
    /// Derived from live sessions rather than from config, so a path is probed exactly
    /// while there is traffic that depends on it.
    fn supervised_peers(&self) -> Vec<SocketAddr> {
        let mut peers: Vec<SocketAddr> = Vec::new();
        for session in self.tunnel_manager.all_sessions() {
            let peer = session.uplink_tunnel.address;
            if !peers.contains(&peer) {
                peers.push(peer);
            }
        }
        peers
    }

    /// One supervision period: close the previous one, then probe every peer.
    ///
    /// Closing first is what makes a miss a miss: anything still outstanding from the
    /// last period went unanswered, and TS 23.007 §20.3.1 counts consecutive periods,
    /// not elapsed wall-clock. Guarding on elapsed time alone would declare a path down
    /// on liveness rather than on missed responses -- the defect nextgcore#61 records
    /// on the UPF side.
    async fn run_echo_supervision_period(&mut self) {
        let mut peers = self.supervised_peers();
        let mut down = Vec::new();
        for peer in &peers {
            if self.path_supervisor.note_period_elapsed(*peer) {
                warn!(
                    "GTP-U path to {peer} declared DOWN after {} consecutive unanswered \
                     Echo Requests (TS 23.007 §20.3.1)",
                    self.path_supervisor.consecutive_misses(peer)
                );
                down.push(*peer);
            }
        }
        // TS 23.527 §5.4.2: on a user plane path failure the NG-RAN node releases the
        // PDU sessions on the path and tells the 5GC, which can then set them up on
        // another one (#889). The peer is forgotten: it has no session here now, and a
        // new session on a path that is still dead has to be found out again.
        for peer in &down {
            self.purge_peer_tunnels(peer.ip(), "a user plane path failure")
                .await;
            self.path_supervisor.forget(peer);
        }
        peers.retain(|p| !down.contains(p));

        let Some(socket) = self.udp_socket.clone() else {
            return;
        };
        for peer in peers {
            let seq = self.path_supervisor.next_sequence();
            // TS 29.281 §5.1: TEID all zeros and the S flag set for an Echo Request.
            let request = GtpHeader::echo_request(0).with_sequence_number(seq);
            match self.send_n3(&socket, &request.encode(), peer, 0).await {
                Ok(_) => {
                    self.path_supervisor.note_echo_sent(peer, seq);
                    debug!("Sent GTP-U Echo Request seq={seq} to {peer}");
                }
                // Not recorded as outstanding: nothing was put on the wire, so counting
                // it as a missed RESPONSE would blame the peer for a local failure.
                Err(e) => error!("Failed to send Echo Request to {peer}: {e}"),
            }
        }
    }
}

/// Waits until the queue of the RLS task has room. This task is the only one that offers it
/// user data, but others may take the room before it is used; then it waits again.
async fn room_for_one(rls: &TaskHandle<RlsMessage>) {
    // An error means that the task has ended: the packets are then dropped and counted.
    drop(rls.clone().reserve_owned().await);
}

/// Have the packets that `socket` sends carry `dscp`, in the Differentiated Services
/// field of their IPv4 or IPv6 header (RFC 2474).
fn mark_socket(socket: &UdpSocket, dscp: Dscp) -> std::io::Result<()> {
    let ds_field = u32::from(dscp) << 2;
    let options = socket2::SockRef::from(socket);
    if socket.local_addr()?.is_ipv4() {
        options.set_tos(ds_field)
    } else {
        options.set_tclass_v6(ds_field)
    }
}

#[async_trait::async_trait]
impl Task for GtpTask {
    type Message = GtpMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<GtpMessage>>) {
        // Initialize UDP socket, unless the task was given one
        if self.udp_socket.is_none() {
            if let Err(e) = self.init_udp_socket().await {
                self.task_base.task_failures.report(TaskFailure::NotStarted(
                    TaskId::Gtp,
                    format!(
                        "cannot bind the GTP-U socket to {}: {e}",
                        self.n3_bind_addr()
                    ),
                ));
                return;
            }
        }

        let socket = self.udp_socket.clone().expect("value expected");
        let mut recv_buf = vec![0u8; self.recv_buffer_size];

        // Log mode
        if self.loopback_mode {
            info!("GTP-U loopback mode enabled (no UPF configured)");
        } else if let Some(upf_addr) = self.task_base.config.upf_addr.as_deref() {
            info!(
                "GTP-U forwarding to UPF at {}:{}",
                upf_addr, self.task_base.config.upf_port
            );
        }

        // TS 29.281 §7.2.1 path supervision. A period of 0 disables it, and that is
        // the default: the prober is opt-in so the shipped datapath is unchanged.
        // `far_future` rather than an Option<Interval> because a `select!` branch must
        // still be a valid expression when supervision is off; the branch then simply
        // never fires.
        let echo_period = self.task_base.config.gtpu_echo_period_secs;
        let mut echo_interval = match echo_period {
            0 => {
                info!("GTP-U Echo path supervision disabled (gtpu_echo_period_secs = 0)");
                tokio::time::interval_at(
                    tokio::time::Instant::now() + std::time::Duration::from_secs(86_400 * 365),
                    std::time::Duration::from_secs(86_400 * 365),
                )
            }
            secs => {
                info!(
                    "GTP-U Echo path supervision every {secs}s, path down after {} misses",
                    self.task_base.config.gtpu_echo_max_misses
                );
                let mut i = tokio::time::interval(std::time::Duration::from_secs(secs));
                // The first tick fires immediately; skip probing before any session
                // exists rather than sending to nobody.
                i.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                i
            }
        };

        // User-inactivity release (#352): checked once a second, never when the
        // timer is not configured.
        let inactivity_enabled = self.inactivity_timer().is_some();
        if let Some(t) = self.inactivity_timer() {
            info!("User-inactivity release after {t:?} without user-plane traffic");
        }
        let mut inactivity_check = tokio::time::interval(std::time::Duration::from_secs(1));
        inactivity_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        if self.task_base.config.qos_monitoring.enabled {
            info!(
                "Per QoS flow QoS monitoring supported (TS 23.501 §5.33.3.2): dummy UL \
                 response after {} ms",
                self.task_base.config.qos_monitoring.dummy_response_after_ms
            );
        }

        let mut notify_period = tokio::time::interval(NOTIFY_PERIOD);
        notify_period.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        info!("GTP task started");

        let rls_tx = self.task_base.rls_tx.clone();
        loop {
            let qmp_deadline = self.next_qmp_deadline();
            let end_marker_deadline = self.forwarding.next_deadline();
            tokio::select! {
                // The End Marker of a handover did not come (#901).
                () = tokio::time::sleep_until(
                    end_marker_deadline.unwrap_or_else(tokio::time::Instant::now)
                ), if end_marker_deadline.is_some() => {
                    for (ue_id, psi) in self.forwarding.expire(tokio::time::Instant::now()) {
                        warn!(
                            "UE[{ue_id}] PDU session {psi}: no End Marker on the forwarding \
                             tunnel; the packets of the new path go on without it"
                        );
                    }
                    self.deliver_held();
                }

                // Held packets, as the RLS task gets room for them.
                () = room_for_one(&rls_tx), if self.forwarding.has_ready() => {
                    self.deliver_held();
                }

                // A QoS Monitoring Packet's response waited long enough for an
                // uplink packet to carry it (#509). Never armed with nothing pending.
                _ = tokio::time::sleep_until(
                    qmp_deadline.unwrap_or_else(tokio::time::Instant::now)
                ), if qmp_deadline.is_some() => {
                    self.flush_due_qmp_responses().await;
                }

                // Signalling the NGAP task had no room for (#868).
                () = self.to_ngap.deliver_next() => {}

                // The reports of lost sessions go out at a bounded rate (#889).
                _ = notify_period.tick(), if self.notify_budget < NOTIFIES_PER_PERIOD => {
                    self.start_notify_period();
                }

                // Not while earlier signalling waits, so that a stuck NGAP task
                // does not make it grow.
                _ = inactivity_check.tick(), if inactivity_enabled && self.to_ngap.is_empty() => {
                    self.release_inactive_ues();
                }

                // GTP-U Echo path supervision (never fires when disabled)
                _ = echo_interval.tick(), if echo_period > 0 => {
                    self.run_echo_supervision_period().await;
                }

                // Handle incoming messages from other tasks
                msg = rx.recv() => {
                    match msg {
                        Some(TaskMessage::Message(gtp_msg)) => {
                            match gtp_msg {
                                GtpMessage::UeContextUpdate { ue_id, update } => {
                                    self.handle_ue_context_update(ue_id, update);
                                }
                                GtpMessage::UeContextRelease { ue_id } => {
                                    self.handle_ue_context_release(ue_id);
                                }
                                GtpMessage::SessionDrbs { ue_id, psi, drbs } => {
                                    self.session_drbs.insert((ue_id, psi), drbs);
                                }
                                GtpMessage::SessionCreate { ue_id, resource } => {
                                    self.handle_session_create(ue_id, resource);
                                }
                                GtpMessage::SessionModify { ue_id, resource } => {
                                    self.handle_session_modify(ue_id, resource);
                                }
                                GtpMessage::SessionRelease { ue_id, psi } => {
                                    self.handle_session_release(ue_id, psi);
                                }
                                GtpMessage::AcceptForwarding { ue_id, psi, teid } => {
                                    self.forwarding.accept(ue_id, psi, teid);
                                }
                                GtpMessage::HandoverArrived { ue_id } => {
                                    self.forwarding
                                        .ue_arrived(ue_id, tokio::time::Instant::now());
                                    self.deliver_held();
                                }
                                GtpMessage::StartForwarding { ue_id, sessions, started } => {
                                    self.start_forwarding(ue_id, sessions);
                                    let _ = started.send(());
                                }
                                GtpMessage::StopForwarding { ue_id } => {
                                    self.forwarding.stop(ue_id);
                                }
                                GtpMessage::DataPduDelivery { ue_id, psi, qfi, pdu } => {
                                    self.handle_uplink_data(ue_id, psi, qfi, pdu.into_vec())
                                        .await;
                                }
                            }
                        }
                        Some(TaskMessage::Shutdown) | None => {
                            info!("GTP task shutting down");
                            break;
                        }
                    }
                }

                // Handle incoming UDP packets
                result = socket.recv_from(&mut recv_buf) => {
                    match result {
                        Ok((len, source)) => {
                            self.handle_udp_receive(&recv_buf[..len], source).await;
                        }
                        Err(e) => {
                            error!("UDP receive error: {}", e);
                        }
                    }
                }
            }
        }

        info!("GTP task stopped");
    }
}

#[cfg(test)]
mod tests {
    mod data_forwarding;
    mod user_plane_qos;

    use super::*;
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;
    use tokio::net::UdpSocket;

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
            pqc_config: nextgsim_common::config::PqcConfig::default(),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        }
    }

    #[test]
    fn test_ue_context_create() {
        let context = GtpUeContext::new(1);
        assert_eq!(context.ue_id, 1);
        assert!(context.amf_ue_ngap_id.is_none());
    }

    #[test]
    fn test_gtp_task_new() {
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let task = GtpTask::new(task_base);

        assert!(task.udp_socket.is_none());
        assert!(task.ue_contexts.is_empty());
        assert_eq!(task.tunnel_manager.session_count(), 0);
    }

    #[test]
    fn test_handle_ue_context_update() {
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);

        let update = GtpUeContextUpdate {
            ue_id: 1,
            amf_ue_ngap_id: Some(12345),
            ue_ambr: None,
        };

        task.handle_ue_context_update(1, update);

        assert!(task.ue_contexts.contains_key(&1));
        assert_eq!(task.ue_contexts[&1].amf_ue_ngap_id, Some(12345));
    }

    /// #293: with a UPF configured (not loopback), uplink for a PDU session the
    /// gNB never got NGAP resources for is DROPPED -- no session is invented and no
    /// G-PDU leaves toward the UPF. Before, `auto_create_upf_session` created one
    /// with a TEID made up from `ue_id`/`psi` and tunnelled the packet.
    #[tokio::test]
    async fn uplink_without_a_signalled_session_is_dropped_not_tunnelled() {
        let upf = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let mut config = test_config();
        config.upf_addr = Some("127.0.0.1".to_string());
        config.upf_port = upf.local_addr().unwrap().port();
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(config, 16);
        let mut task = GtpTask::new(task_base);
        assert!(!task.loopback_mode);
        task.udp_socket = Some(Arc::new(
            tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap(),
        ));
        // A minimal IPv4 header: version 4, IHL 5.
        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;

        for _ in 0..3 {
            task.handle_uplink_data(0, 1, None, ip.clone()).await;
        }

        assert_eq!(
            task.tunnel_manager.session_count(),
            0,
            "no invented session"
        );
        assert!(task.ue_contexts.is_empty(), "no invented UE context");
        assert_eq!(
            task.uplink_without_session_drops, 3,
            "each PDU counted as dropped"
        );
        let mut buf = [0u8; 64];
        let got = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            upf.recv_from(&mut buf),
        )
        .await;
        assert!(got.is_err(), "nothing reached the UPF");

        // The same packet IS tunnelled once a session exists (what NGAP's PDU Session
        // Resource Setup installs, here pointed at the stand-in UPF's port), so the
        // drop above is the missing session and not a broken uplink path.
        let session = PduSession::new(
            0,
            1,
            GtpTunnel::new(0xABCD, upf.local_addr().unwrap()),
            GtpTunnel::new(
                0x2000,
                SocketAddr::new(IpAddr::from([127, 0, 0, 1]), GTP_U_PORT),
            ),
        )
        .with_qfi(1);
        task.tunnel_manager.create_session(session).unwrap();
        task.handle_uplink_data(0, 1, None, ip).await;
        let (n, _) =
            tokio::time::timeout(std::time::Duration::from_secs(2), upf.recv_from(&mut buf))
                .await
                .expect("the signalled session's uplink reaches the UPF")
                .unwrap();
        assert!(n > 8);
        assert_eq!(
            &buf[4..8],
            &0xABCDu32.to_be_bytes(),
            "the signalled UPF TEID"
        );
        assert_eq!(task.uplink_without_session_drops, 3);
    }

    /// A session for UE `ue_id`, PSI 1, pointing at `upf` (#352 tests).
    fn session_for(ue_id: u32, upf: SocketAddr) -> PduSession {
        PduSession::new(
            ue_id,
            1,
            GtpTunnel::new(0xABCD + ue_id, upf),
            GtpTunnel::new(
                0x2000 + ue_id,
                SocketAddr::new(IpAddr::from([127, 0, 0, 1]), GTP_U_PORT),
            ),
        )
        .with_qfi(1)
    }

    /// Pretend UE `ue`'s last user-plane packet was `ago` before now (#352 tests).
    fn last_activity_ago(task: &mut GtpTask, ue: i32, ago: std::time::Duration) {
        task.last_user_plane_activity
            .insert(ue, tokio::time::Instant::now() - ago);
    }

    /// #352: with `inactivity_timer_secs` set, a UE whose user plane carried
    /// nothing for that long is reported once; uplink restarts the clock. With
    /// the timer absent (the default) nothing is tracked or reported.
    #[tokio::test]
    async fn an_idle_user_plane_is_reported_once_after_the_inactivity_timer() {
        use std::time::Duration;
        let upf = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let mut config = test_config();
        config.upf_addr = Some("127.0.0.1".to_string());
        config.upf_port = upf.local_addr().unwrap().port();
        config.inactivity_timer_secs = Some(10);
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(config, 16);
        let mut task = GtpTask::new(task_base);
        task.udp_socket = Some(Arc::new(
            tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap(),
        ));
        for ue in [1u32, 2] {
            task.tunnel_manager
                .create_session(session_for(ue, upf.local_addr().unwrap()))
                .unwrap();
        }
        last_activity_ago(&mut task, 1, Duration::from_secs(20));
        last_activity_ago(&mut task, 2, Duration::from_secs(20));
        assert!(
            task.take_inactive_ues(tokio::time::Instant::now() - Duration::from_secs(11))
                .is_empty(),
            "idle 9 s: not yet"
        );
        // UE 2 sends uplink: its clock restarts
        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;
        task.handle_uplink_data(2, 1, None, ip).await;
        let now = tokio::time::Instant::now();
        assert_eq!(
            task.take_inactive_ues(now),
            vec![1],
            "UE 1 idle 20 s, UE 2 just sent"
        );
        assert!(task.take_inactive_ues(now).is_empty(), "reported once");
        assert_eq!(
            task.take_inactive_ues(now + Duration::from_secs(11)),
            vec![2]
        );

        // Off by default: nothing is tracked or reported
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let mut off = GtpTask::new(task_base);
        off.note_user_plane_activity(1);
        assert!(off.last_user_plane_activity.is_empty());
        assert!(off
            .take_inactive_ues(tokio::time::Instant::now() + Duration::from_secs(3600))
            .is_empty());
    }

    /// #352: downlink traffic restarts the clock too, and a released session is
    /// no longer tracked.
    #[tokio::test]
    async fn downlink_restarts_the_inactivity_clock_and_a_release_stops_it() {
        use std::time::Duration;
        let mut config = test_config();
        config.inactivity_timer_secs = Some(10);
        let (task_base, _, _, _, _, mut rls_rx, _) = GnbTaskBase::new(config, 16);
        let mut task = GtpTask::new(task_base);
        let upf: SocketAddr = "127.0.0.1:2152".parse().unwrap();
        task.tunnel_manager
            .create_session(session_for(1, upf))
            .unwrap();
        last_activity_ago(&mut task, 1, Duration::from_secs(20));
        // A downlink G-PDU on the session's downlink TEID
        let mut ip = vec![0u8; 20];
        ip[0] = 0x45;
        let gpdu = GtpHeader::g_pdu(0x2001, Bytes::from(ip));
        task.handle_downlink_gpdu(&gpdu, upf).await;
        assert!(rls_rx.try_recv().is_ok(), "the downlink was forwarded");
        let now = tokio::time::Instant::now();
        assert!(
            task.take_inactive_ues(now + Duration::from_secs(5))
                .is_empty(),
            "idle only 5 s since the downlink"
        );
        task.handle_session_release(1, 1);
        assert!(
            task.take_inactive_ues(now + Duration::from_secs(60))
                .is_empty(),
            "no session, no user plane to be idle"
        );
    }

    /// #352: the release goes to NGAP as UE CONTEXT RELEASE REQUEST with the
    /// user-inactivity cause.
    #[tokio::test]
    async fn an_inactive_ue_is_released_through_ngap() {
        let mut config = test_config();
        config.inactivity_timer_secs = Some(1);
        let (task_base, _, mut ngap_rx, _, _, _, _) = GnbTaskBase::new(config, 16);
        let mut task = GtpTask::new(task_base);
        task.tunnel_manager
            .create_session(session_for(3, "127.0.0.1:2152".parse().unwrap()))
            .unwrap();
        last_activity_ago(&mut task, 3, std::time::Duration::from_secs(2));
        task.release_inactive_ues();
        match ngap_rx.try_recv() {
            Ok(TaskMessage::Message(NgapMessage::UeContextReleaseRequest {
                ue_id: 3,
                cause: UeReleaseRequestCause::UserInactivity,
            })) => {}
            other => panic!("expected a user-inactivity release request, got {other:?}"),
        }
    }

    /// #340: the uplink of a signalled session is tunnelled whatever the SDU is.
    /// An IPv6 packet, an Ethernet frame and an Unstructured payload each reach
    /// the stand-in UPF unchanged as the G-PDU's T-PDU (TS 29.281 §5.1); only an
    /// empty SDU is dropped.
    #[tokio::test]
    async fn a_non_ipv4_uplink_sdu_on_a_signalled_session_reaches_the_upf() {
        let upf = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let mut config = test_config();
        config.upf_addr = Some("127.0.0.1".to_string());
        config.upf_port = upf.local_addr().unwrap().port();
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(config, 16);
        let mut task = GtpTask::new(task_base);
        task.udp_socket = Some(Arc::new(
            tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap(),
        ));
        let session = PduSession::new(
            0,
            1,
            GtpTunnel::new(0xABCD, upf.local_addr().unwrap()),
            GtpTunnel::new(
                0x2000,
                SocketAddr::new(IpAddr::from([127, 0, 0, 1]), GTP_U_PORT),
            ),
        )
        .with_qfi(1);
        task.tunnel_manager.create_session(session).unwrap();

        // IPv6: version 6, next header 58 (ICMPv6), hop limit 64, ::1 -> ::1
        let mut ipv6 = vec![0x60, 0, 0, 0, 0, 8, 58, 64];
        ipv6.extend_from_slice(&[0u8; 15]);
        ipv6.push(1);
        ipv6.extend_from_slice(&[0u8; 15]);
        ipv6.push(1);
        ipv6.extend_from_slice(&[128, 0, 0, 0, 0, 1, 0, 1]);
        // Ethernet: dst, src, EtherType 0x0800, payload
        let mut ethernet = vec![0x02, 0, 0, 0, 0, 1, 0x02, 0, 0, 0, 0, 2, 0x08, 0x00];
        ethernet.extend_from_slice(b"frame");
        let unstructured = vec![0xFF, 0x00, 0x13, 0x37];

        let mut buf = [0u8; 256];
        for sdu in [ipv6, ethernet, unstructured] {
            task.handle_uplink_data(0, 1, None, sdu.clone()).await;
            let (n, _) =
                tokio::time::timeout(std::time::Duration::from_secs(2), upf.recv_from(&mut buf))
                    .await
                    .expect("the uplink reaches the UPF")
                    .unwrap();
            let gpdu = GtpHeader::decode(&buf[..n]).expect("a G-PDU");
            assert_eq!(gpdu.teid, 0xABCD);
            assert_eq!(gpdu.payload.as_ref(), sdu.as_slice(), "T-PDU unchanged");
        }

        task.handle_uplink_data(0, 1, None, Vec::new()).await;
        let got = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            upf.recv_from(&mut buf),
        )
        .await;
        assert!(got.is_err(), "an empty SDU is not tunnelled");
    }

    // -----------------------------------------------------------------------
    // #509: per QoS flow QoS monitoring (TS 23.501 §5.33.3.2, TS 38.415 §5.5.2)
    // -----------------------------------------------------------------------

    /// A forwarding (non-loopback) task with QoS monitoring configured by
    /// `qm`, one session (UE 1, PSI 1, QFI 9) tunnelled to a test UPF socket, and
    /// the RLS receiver kept so a test can see what reaches the UE.
    async fn qmp_task(
        qm: nextgsim_common::config::QosMonitoringConfig,
    ) -> (GtpTask, UdpSocket, mpsc::Receiver<TaskMessage<RlsMessage>>) {
        let mut config = test_config();
        config.qos_monitoring = qm;
        let (task_base, _, _, _, _, rls_rx, _) = GnbTaskBase::new(config, 16);
        let upf = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (task, _) = GtpTask::with_test_session(task_base, 1, upf.local_addr().unwrap()).await;
        (task, upf, rls_rx)
    }

    impl GtpTask {
        /// A task on an ephemeral port with one session, for `ue_id` and PSI 1, to
        /// the UPF at `upf` (TEID 0x1000 up, 0x2000 down), and that port's address.
        pub(crate) async fn with_test_session(
            task_base: GnbTaskBase,
            ue_id: u32,
            upf: SocketAddr,
        ) -> (Self, SocketAddr) {
            let mut task = GtpTask::with_loopback(task_base, false);
            let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
            let addr = socket.local_addr().unwrap();
            task.udp_socket = Some(Arc::new(socket));
            let gnb_addr = SocketAddr::new(task.task_base.config.gtp_ip, GTP_U_PORT);
            task.tunnel_manager
                .create_session(
                    PduSession::new(
                        ue_id,
                        1,
                        GtpTunnel::new(0x1000, upf),
                        GtpTunnel::new(0x2000, gnb_addr),
                    )
                    .with_qfi(9),
                )
                .unwrap();
            (task, addr)
        }
    }

    /// Waits, for a limited time, until `count` reaches `expected`.
    async fn wait_for_drops(count: impl Fn() -> u64, expected: u64) {
        let reached = async {
            while count() < expected {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), reached)
            .await
            .unwrap_or_else(|_| panic!("{} packet(s) dropped, expected {expected}", count()));
    }

    /// #868: with the RLS queue full, downlink packets are dropped and counted, and
    /// the task goes on: signalling to it and the uplink are handled.
    #[tokio::test]
    async fn a_full_rls_queue_drops_the_downlink_and_nothing_else() {
        let limit = std::time::Duration::from_secs(5);
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, gtp_rx, mut rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let upf = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (mut task, gnb) =
            GtpTask::with_test_session(task_base.clone(), 1, upf.local_addr().unwrap()).await;
        tokio::spawn(async move { task.run(gtp_rx).await });

        for _ in 0..10 {
            let gpdu = GtpHeader::g_pdu(0x2000, Bytes::from_static(b"down"))
                .with_pdu_session_info(PduSessionInfo::downlink(9))
                .encode();
            upf.send_to(&gpdu, gnb).await.unwrap();
        }
        let drops = &task_base.user_plane_drops;
        wait_for_drops(|| drops.downlink(), 9).await;

        let work = async {
            for pdu in [&b"up 1"[..], b"up 2", b"up 3"] {
                let msg = GtpMessage::DataPduDelivery {
                    qfi: None,
                    ue_id: 1,
                    psi: 1,
                    pdu: pdu.to_vec().into(),
                };
                task_base.gtp_tx.send(msg).await.unwrap();
                let sent = recv_gpdu(&upf, limit).await.expect("the uplink goes on");
                assert_eq!(sent.payload.as_ref(), pdu);
            }
            let release = GtpMessage::SessionRelease { ue_id: 1, psi: 1 };
            task_base.gtp_tx.send(release).await.unwrap();
        };
        tokio::time::timeout(limit, work)
            .await
            .expect("the GTP task reads its queue");
        assert_eq!((drops.uplink(), drops.downlink()), (0, 9));
        assert!(matches!(
            rls_rx.try_recv(),
            Ok(TaskMessage::Message(RlsMessage::DownlinkData { .. }))
        ));
    }

    /// #868: the loopback echo is user data on the same queue.
    #[tokio::test]
    async fn a_full_rls_queue_drops_the_loopback_echo() {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let drops = task_base.user_plane_drops.clone();
        let mut task = GtpTask::with_loopback(task_base, true);
        for _ in 0..3 {
            let echo = task.handle_uplink_data(1, 1, None, vec![0x60; 40]);
            tokio::time::timeout(std::time::Duration::from_secs(5), echo)
                .await
                .expect("the echo does not wait for the RLS task");
        }
        assert_eq!((drops.uplink(), drops.downlink()), (0, 2));
    }

    /// #868: sessions the UPF no longer knows and idle UEs give the NGAP task more
    /// messages than its queue holds while it reads none. The GTP task goes on, and all of them
    /// arrive, in order, once it reads.
    #[tokio::test]
    async fn a_full_ngap_queue_does_not_stop_the_task_and_loses_nothing() {
        let limit = std::time::Duration::from_secs(5);
        let mut config = test_config();
        config.inactivity_timer_secs = Some(3600);
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, 1);
        let upf = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (mut task, gnb) =
            GtpTask::with_test_session(task_base.clone(), 1, upf.local_addr().unwrap()).await;
        for ue_id in 2..=5 {
            session_on_peer(&mut task, ue_id, 1, upf.local_addr().unwrap());
        }
        // Idle for longer than the timer when the loop first looks.
        let idle_since = tokio::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(3601))
            .expect("a clock that reaches back an hour");
        for ue_id in 6..=8 {
            task.last_user_plane_activity.insert(ue_id, idle_since);
        }
        tokio::spawn(async move { task.run(gtp_rx).await });
        for ue_id in 2..=5 {
            // The uplink TEID `session_on_peer` gave it.
            let teid = 0x1100 + ue_id;
            let indication = GtpHeader::error_indication(teid, upf.local_addr().unwrap().ip());
            upf.send_to(&indication.encode(), gnb).await.unwrap();
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        for _ in 0..3 {
            let msg = GtpMessage::DataPduDelivery {
                qfi: None,
                ue_id: 1,
                psi: 1,
                pdu: b"up".to_vec().into(),
            };
            tokio::time::timeout(limit, task_base.gtp_tx.send(msg))
                .await
                .expect("the GTP task reads its queue")
                .unwrap();
            recv_gpdu(&upf, limit).await.expect("the uplink goes on");
        }

        let (mut released, mut idle) = (Vec::new(), Vec::new());
        for _ in 0..7 {
            match tokio::time::timeout(limit, ngap_rx.recv()).await {
                Ok(Some(TaskMessage::Message(NgapMessage::PduSessionResourceNotify {
                    ue_id,
                    ..
                }))) => released.push(ue_id),
                Ok(Some(TaskMessage::Message(NgapMessage::UeContextReleaseRequest {
                    ue_id,
                    ..
                }))) => idle.push(ue_id),
                other => panic!("expected signalling to NGAP, got {other:?}"),
            }
        }
        assert_eq!((released, idle), (vec![2, 3, 4, 5], vec![6, 7, 8]));
    }

    fn monitoring_on(dummy_after_ms: u64) -> nextgsim_common::config::QosMonitoringConfig {
        nextgsim_common::config::QosMonitoringConfig {
            enabled: true,
            dummy_response_after_ms: dummy_after_ms,
            ran_dl_delay_ms: Some(3),
            ran_ul_delay_ms: Some(4),
        }
    }

    /// The bytes a UPF sends: a DL G-PDU on the session's TEID whose PDU Session
    /// Container is a QoS Monitoring Packet for QFI 9 with DL Sending Time Stamp
    /// `t1` (Figure 5.5.2.1-1), carrying `payload` (empty: a dummy G-PDU).
    fn dl_qmp_bytes(t1: u64, payload: &'static [u8]) -> Vec<u8> {
        // flags E=1, G-PDU, length, TEID 0x2000, seq/N-PDU, next ext 0x85,
        // ext length 3 (12 octets): content QMP|QFI|T1 is 10 octets, already the
        // (n*4 - 2) of §5.5.3.5, so no padding; then next ext 0.
        let mut ext = vec![0x03, 0x08, 0x09];
        ext.extend_from_slice(&t1.to_be_bytes());
        ext.push(0x00); // next extension header type: none
        let mut b = vec![0x34, 0xFF];
        let len = 4 + ext.len() + payload.len();
        b.extend_from_slice(&(len as u16).to_be_bytes());
        b.extend_from_slice(&0x2000u32.to_be_bytes());
        b.extend_from_slice(&[0x00, 0x00, 0x00, 0x85]);
        b.extend_from_slice(&ext);
        b.extend_from_slice(payload);
        b
    }

    async fn recv_gpdu(upf: &UdpSocket, within: std::time::Duration) -> Option<GtpHeader> {
        let mut buf = [0u8; 512];
        let (n, _) = tokio::time::timeout(within, upf.recv_from(&mut buf))
            .await
            .ok()?
            .ok()?;
        Some(GtpHeader::decode(&buf[..n]).expect("a G-PDU"))
    }

    fn src() -> SocketAddr {
        "127.0.0.1:2152".parse().unwrap()
    }

    /// Criterion 2: a QMP G-PDU for a monitored flow is delivered (it has a
    /// T-PDU), and the next uplink packet of that flow carries QMP = 1 with T1
    /// repeated, T2, T3 and the configured RAN-part Delay Results.
    #[tokio::test]
    async fn a_qmp_for_a_monitored_flow_rides_on_the_next_uplink_packet() {
        let (mut task, upf, mut rls_rx) = qmp_task(monitoring_on(60_000)).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        let before = nextgsim_gtp::ntp_timestamp(std::time::SystemTime::now());
        let t1 = 0xE8F0_0000_1234_5678;

        task.handle_udp_receive(&dl_qmp_bytes(t1, b"payload"), src())
            .await;
        match rls_rx.try_recv() {
            Ok(TaskMessage::Message(RlsMessage::DownlinkData { pdu, .. })) => {
                // With the SDAP sublayer the T-PDU follows the 1-octet DL SDAP
                // header `nextgsim_pdcp::sdap::encode_dl_header` builds for QFI 9,
                // RQI 0, RDI 0 (TS 37.324 §6.2.2.2, #729): 0x09.
                #[cfg(feature = "sdap-dataplane")]
                assert_eq!(
                    pdu.data(),
                    b"\x09payload",
                    "SDAP header + the T-PDU reach the UE"
                );
                #[cfg(not(feature = "sdap-dataplane"))]
                assert_eq!(pdu.data(), b"payload", "the T-PDU reaches the UE");
            }
            other => panic!("expected the T-PDU to reach the UE, got {other:?}"),
        }

        task.handle_uplink_data(1, 1, None, b"uplink".to_vec())
            .await;
        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .expect("the uplink reaches the UPF");
        assert_eq!(ul.payload.as_ref(), b"uplink");
        let info = ul.pdu_session_info().expect("UL PDU SESSION INFORMATION");
        assert_eq!(info.qfi, 9);
        let ts = info.ul_qmp.expect("QMP = 1 with the three time stamps");
        assert_eq!(ts.dl_sending_time_stamp_repeated, t1);
        assert!(
            ts.dl_received_time_stamp >= before,
            "T2 is this gNB's receive time"
        );
        assert!(
            ts.ul_sending_time_stamp >= ts.dl_received_time_stamp,
            "T3 >= T2"
        );
        assert_eq!(info.dl_delay_result, Some(3));
        assert_eq!(info.ul_delay_result, Some(4));

        // Answered once: the packet after carries a plain container again.
        task.handle_uplink_data(1, 1, None, b"again".to_vec()).await;
        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(ul.pdu_session_info(), Some(&PduSessionInfo::uplink(9)));
    }

    /// The running task drops a datagram whose Length does not cover its header
    /// fields (TS 29.281 §5.1) and still forwards the good G-PDU after it.
    #[tokio::test]
    async fn a_malformed_datagram_does_not_stop_the_task() {
        let (mut task, upf, mut rls_rx) = qmp_task(monitoring_on(0)).await;
        let gnb = task.udp_socket.as_ref().unwrap().local_addr().unwrap();
        let (tx, rx) = mpsc::channel(4);
        let running = tokio::spawn(async move { task.run(rx).await });

        let good = GtpHeader::g_pdu(0x2000, Bytes::from_static(b"payload"))
            .with_pdu_session_info(PduSessionInfo::downlink(9))
            .encode();
        // The same G-PDU with a Length short of the optional fields, then short
        // of the PDU Session Container.
        for length in [0u16, 4] {
            let mut bad = good.to_vec();
            bad[2..4].copy_from_slice(&length.to_be_bytes());
            upf.send_to(&bad, gnb).await.unwrap();
        }
        upf.send_to(&good, gnb).await.unwrap();

        let forwarded = tokio::time::timeout(std::time::Duration::from_secs(5), rls_rx.recv())
            .await
            .expect("the good G-PDU is forwarded");
        match forwarded {
            Some(TaskMessage::Message(RlsMessage::DownlinkData {
                ue_id, psi, pdu, ..
            })) => {
                assert_eq!((ue_id, psi), (1, 1));
                assert!(pdu.data().ends_with(b"payload"));
            }
            other => panic!("expected the good G-PDU, got {other:?}"),
        }
        assert!(rls_rx.try_recv().is_err(), "the malformed ones are dropped");
        tx.send(TaskMessage::Shutdown).await.unwrap();
        running.await.expect("the task ends without a panic");
    }

    /// #795: with no relay the socket binds `gtp_ip` and the uplink goes to the
    /// tunnel's address; behind one, to the relay's. What the config announces
    /// and the session's tunnels stay the same.
    #[tokio::test]
    async fn the_n3_relay_changes_only_the_bind_and_the_uplink_destination_795() {
        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        let upf_addr = upf.local_addr().unwrap();
        assert_eq!(task.n3_relay, None, "no demo, no relay");
        assert_eq!(task.n3_bind_addr(), "127.0.0.1:2152".parse().unwrap());
        assert_eq!(task.n3_uplink_dest(upf_addr), upf_addr);
        task.n3_relay = Some(N3RelayConfig {
            bind_ip: "127.0.0.2".parse().unwrap(),
            uplink: "127.0.0.1:2153".parse().unwrap(),
        });
        assert_eq!(task.n3_bind_addr(), "127.0.0.2:2152".parse().unwrap());
        assert_eq!(
            task.n3_uplink_dest(upf_addr),
            "127.0.0.1:2153".parse().unwrap()
        );
        let session = task.tunnel_manager.get_session(1, 1).unwrap();
        assert_eq!(session.uplink_tunnel.address, upf_addr);
        assert_eq!(task.task_base.config.gtp_ip, test_config().gtp_ip);
    }

    /// #795, through a real `nr-delay-relay` in front of the gNB: the UPF's QoS
    /// Monitoring Packet and its answer each take the relay's delay, so the
    /// round trip TS 23.501 §5.33.3.2 computes, (T2-T1) + (T4-T3), grows by
    /// twice it; the TEIDs are the session's, and a user packet goes the same way.
    #[tokio::test]
    async fn an_n3_relay_delays_both_directions_and_the_qmp_round_trip_shows_it_795() {
        use nextgsim_delay_relay::config::{Proto, RouteSpec, SrcMap};
        use nextgsim_delay_relay::relay::{Relay, RelayConfig};
        use nextgsim_gtp::ntp_timestamp;
        use std::time::{Duration, SystemTime};
        const EACH_WAY: Duration = Duration::from_millis(40);

        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        let gnb = task.udp_socket.clone().unwrap();
        let any = "127.0.0.1:0".parse().unwrap();
        let route =
            |name, target| RouteSpec::new(name, Proto::Udp, any, target, EACH_WAY, Duration::ZERO);
        let relay = Relay::start(RelayConfig {
            routes: vec![
                route("n3-dl", gnb.local_addr().unwrap()),
                route("n3-ul", upf.local_addr().unwrap()),
            ],
            src_map: SrcMap::Off,
            control: None,
            seed: 1,
        })
        .unwrap();
        task.n3_relay = Some(N3RelayConfig {
            bind_ip: gnb.local_addr().unwrap().ip(),
            uplink: relay.route("n3-ul").unwrap().local,
        });

        let t1 = ntp_timestamp(SystemTime::now());
        upf.send_to(&dl_qmp_bytes(t1, b""), relay.route("n3-dl").unwrap().local)
            .await
            .unwrap();
        let mut buf = [0u8; 512];
        let (n, from) = tokio::time::timeout(Duration::from_secs(5), gnb.recv_from(&mut buf))
            .await
            .expect("the relay forwards the downlink")
            .unwrap();
        task.handle_udp_receive(&buf[..n], from).await;
        task.flush_due_qmp_responses().await;
        let ul = recv_gpdu(&upf, Duration::from_secs(5))
            .await
            .expect("the answer reaches the UPF");
        let t4 = ntp_timestamp(SystemTime::now());

        assert_eq!(ul.teid, 0x1000, "the UPF's own TEID");
        let ts = ul.pdu_session_info().unwrap().ul_qmp.expect("a QMP answer");
        assert_eq!(ts.dl_sending_time_stamp_repeated, t1);
        // NTP: 32 bits of seconds, 32 of fraction.
        let ms = |later: u64, earlier: u64| (later - earlier) as f64 * 1000.0 / 2f64.powi(32);
        let (dl, ul_ms) = (
            ms(ts.dl_received_time_stamp, t1),
            ms(t4, ts.ul_sending_time_stamp),
        );
        assert!(dl >= 39.0 && ul_ms >= 39.0, "dl {dl} ms, ul {ul_ms} ms");

        let sent = std::time::Instant::now();
        task.handle_uplink_data(1, 1, None, b"uplink".to_vec())
            .await;
        let ul = recv_gpdu(&upf, Duration::from_secs(5)).await.unwrap();
        assert_eq!((ul.teid, ul.payload.as_ref()), (0x1000, &b"uplink"[..]));
        assert!(sent.elapsed() >= Duration::from_millis(39));
    }

    /// Criteria 2 and 3: with no uplink traffic the response goes in a dummy UL
    /// G-PDU (no T-PDU), and the dummy DL G-PDU is not delivered to the UE.
    #[tokio::test]
    async fn with_no_uplink_traffic_a_dummy_ul_g_pdu_answers_and_the_dummy_dl_is_not_delivered() {
        let (mut task, upf, mut rls_rx) = qmp_task(monitoring_on(0)).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Dl)]);

        task.handle_udp_receive(&dl_qmp_bytes(42, b""), src()).await;
        assert!(
            rls_rx.try_recv().is_err(),
            "a dummy DL G-PDU never reaches the UE"
        );

        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .expect("a dummy UL G-PDU answers");
        assert_eq!(ul.teid, 0x1000);
        assert!(ul.payload.is_empty(), "the dummy carries no T-PDU");
        let info = ul.pdu_session_info().unwrap();
        assert_eq!(info.ul_qmp.unwrap().dl_sending_time_stamp_repeated, 42);
        // A DL-only request reports the DL Delay Result only.
        assert_eq!(info.dl_delay_result, Some(3));
        assert_eq!(info.ul_delay_result, None);
    }

    /// The dummy waits for `dummy_response_after_ms`, then goes out on its own.
    #[tokio::test]
    async fn a_pending_response_falls_due_after_the_configured_wait() {
        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(30)).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Ul)]);
        task.handle_udp_receive(&dl_qmp_bytes(7, b""), src()).await;
        assert!(
            recv_gpdu(&upf, std::time::Duration::from_millis(10))
                .await
                .is_none(),
            "nothing is sent before the wait runs out"
        );
        let due = task.next_qmp_deadline().expect("a response is pending");
        tokio::time::sleep_until(due).await;
        task.flush_due_qmp_responses().await;
        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .unwrap();
        let info = ul.pdu_session_info().unwrap();
        assert_eq!(info.ul_qmp.unwrap().dl_sending_time_stamp_repeated, 7);
        assert_eq!(info.dl_delay_result, None);
        assert_eq!(info.ul_delay_result, Some(4));
        assert!(task.next_qmp_deadline().is_none(), "answered once");
    }

    /// A second QMP arriving before the first was answered does not silently
    /// replace it: the first is answered at once in a dummy, so a UPF probing
    /// faster than the dummy wait still hears back.
    #[tokio::test]
    async fn an_unanswered_qmp_is_answered_when_the_next_one_arrives() {
        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(60_000)).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        task.handle_udp_receive(&dl_qmp_bytes(1, b""), src()).await;
        task.handle_udp_receive(&dl_qmp_bytes(2, b""), src()).await;
        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .expect("the first QMP is answered");
        let ts = ul.pdu_session_info().unwrap().ul_qmp.unwrap();
        assert_eq!(ts.dl_sending_time_stamp_repeated, 1);
        task.handle_uplink_data(1, 1, None, b"up".to_vec()).await;
        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(
            ul.pdu_session_info()
                .unwrap()
                .ul_qmp
                .unwrap()
                .dl_sending_time_stamp_repeated,
            2,
            "the second rides on the uplink packet"
        );
    }

    /// Monitoring goes with its tunnel: an Error Indication release and a peer
    /// purge both drop it, so a later session on the same ids starts clean.
    #[tokio::test]
    async fn monitoring_is_dropped_when_the_tunnel_is_released_from_the_n3_side() {
        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        let upf_addr = upf.local_addr().unwrap();
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        let ei = GtpHeader::error_indication(0x1000, upf_addr.ip());
        task.handle_error_indication(&ei, upf_addr).await;
        assert!(
            task.tunnel_manager.get_session(1, 1).is_none(),
            "precondition"
        );
        assert!(
            task.qos_monitoring.is_empty(),
            "Error Indication release drops it"
        );

        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        task.purge_peer_tunnels(upf.local_addr().unwrap().ip(), "test restart")
            .await;
        assert!(task.qos_monitoring.is_empty(), "a peer purge drops it");
    }

    /// #522, TS 38.413 §8.2.3.2: a flow in a Modify's QoS Flow to Release List is
    /// de-associated from its DRB. The GBR flow released here stops mapping to
    /// the GBR DRB and loses its enforcer entry; the flow the modify did not name
    /// keeps both.
    #[cfg(feature = "sdap-dataplane")]
    #[tokio::test]
    async fn a_modify_releases_its_released_flows_from_the_sdap_mapping() {
        use nextgsim_gtp::qfi_drb::DrbChoice;
        let (task_base, _, _, _, _, _rls_rx, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::with_loopback(task_base, false);
        task.ue_contexts.insert(1, GtpUeContext::new(1));
        let upf: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let resource = |qos_flows: Vec<QosFlow>, released: Vec<u8>| PduSessionResource {
            psi: 1,
            qfi: Some(1),
            qos_flows,
            session_ambr: None,
            qos_monitoring: Vec::new(),
            qos_flows_to_release: released,
            uplink_teid: 0x1000,
            downlink_teid: 0x2000,
            upf_address: upf,
        };
        // QFI 1 on 5QI 9 (non-GBR), QFI 2 on 5QI 1 (GBR).
        task.handle_session_create(
            1,
            resource(
                vec![QosFlow::new(1, Some(9)), QosFlow::new(2, Some(1))],
                Vec::new(),
            ),
        );
        let state = task.sdap_sessions.get(&(1, 1)).expect("SDAP entity");
        assert_eq!(state.qfi_drb.drb_for(2), DrbChoice::Gbr, "precondition");
        assert_eq!(state.qfi_drb.flow_count(), 2);

        task.handle_session_modify(1, resource(Vec::new(), vec![2]));
        let state = task
            .sdap_sessions
            .get(&(1, 1))
            .expect("SDAP entity survives");
        assert_eq!(
            state.qfi_drb.drb_for(2),
            DrbChoice::Default,
            "a released GBR flow no longer maps to the GBR DRB"
        );
        assert_eq!(state.qfi_drb.flow_count(), 1, "only QFI 1 stays mapped");
        assert!(state.enforcer.get_dscp(2).is_none(), "nor is it enforced");
        assert!(
            state.enforcer.get_dscp(1).is_some(),
            "the unnamed flow keeps its entry"
        );

        // A release naming a flow the session never had changes nothing.
        task.handle_session_modify(1, resource(Vec::new(), vec![7]));
        assert_eq!(task.sdap_sessions[&(1, 1)].qfi_drb.flow_count(), 1);
    }

    /// A modify whose tunnel rebuild is refused leaves the session with no tunnel,
    /// and its monitoring goes with it rather than lingering.
    #[tokio::test]
    async fn a_refused_modify_rebuild_drops_the_sessions_monitoring() {
        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        task.ue_contexts.insert(1, GtpUeContext::new(1));
        // A second session holds downlink TEID 0x3000.
        let gnb_addr = SocketAddr::new(task.task_base.config.gtp_ip, GTP_U_PORT);
        task.tunnel_manager
            .create_session(PduSession::new(
                1,
                2,
                GtpTunnel::new(0x1001, upf.local_addr().unwrap()),
                GtpTunnel::new(0x3000, gnb_addr),
            ))
            .unwrap();
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        // Rebuilding PSI 1 on TEID 0x3000 collides, so `create_session` refuses it.
        task.handle_session_modify(
            1,
            PduSessionResource {
                psi: 1,
                qfi: Some(9),
                qos_flows: Vec::new(),
                session_ambr: None,
                qos_monitoring: Vec::new(),
                qos_flows_to_release: Vec::new(),
                uplink_teid: 0x1000,
                downlink_teid: 0x3000,
                upf_address: upf.local_addr().unwrap().ip(),
            },
        );
        assert!(
            task.tunnel_manager.get_session(1, 1).is_none(),
            "precondition"
        );
        assert!(!task.qos_monitoring.contains_key(&(1, 1)));
    }

    /// TS 38.415 §5.5.3.8: a QMP for a flow nobody asked this gNB to monitor is
    /// ignored -- no response, and the uplink container is the plain one.
    #[tokio::test]
    async fn a_qmp_for_an_unmonitored_flow_is_ignored() {
        let (mut task, upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        task.handle_udp_receive(&dl_qmp_bytes(42, b"x"), src())
            .await;
        assert!(
            recv_gpdu(&upf, std::time::Duration::from_millis(200))
                .await
                .is_none(),
            "no dummy UL G-PDU for an unmonitored flow"
        );
        task.handle_uplink_data(1, 1, None, b"up".to_vec()).await;
        let ul = recv_gpdu(&upf, std::time::Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(ul.pdu_session_info(), Some(&PduSessionInfo::uplink(9)));
    }

    /// Criterion 4: with `qos_monitoring.enabled` false (the default) even an
    /// SMF request is not acted on, and the uplink wire is byte-identical to the
    /// plain encapsulation.
    #[tokio::test]
    async fn with_monitoring_off_the_uplink_wire_is_unchanged() {
        assert!(!test_config().qos_monitoring.enabled, "off by default");
        let (mut task, upf, mut rls_rx) = qmp_task(Default::default()).await;
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Both)]);
        task.handle_udp_receive(&dl_qmp_bytes(42, b"x"), src())
            .await;
        assert!(
            matches!(
                rls_rx.try_recv(),
                Ok(TaskMessage::Message(RlsMessage::DownlinkData { .. }))
            ),
            "the T-PDU is delivered as before"
        );
        task.handle_uplink_data(1, 1, None, b"up".to_vec()).await;
        let mut buf = [0u8; 512];
        let (n, _) =
            tokio::time::timeout(std::time::Duration::from_secs(2), upf.recv_from(&mut buf))
                .await
                .unwrap()
                .unwrap();
        let (plain, _) = task
            .tunnel_manager
            .encapsulate_uplink(1, 1, Bytes::from_static(b"up"))
            .unwrap();
        assert_eq!(&buf[..n], &plain.encode()[..]);
        assert!(task.next_qmp_deadline().is_none());
    }

    /// `Stop` ends a flow's monitoring (TS 38.413 QosMonitoringRequest `stop`), and
    /// a modify naming no flow keeps what the session had.
    #[tokio::test]
    async fn stop_ends_monitoring_and_an_empty_modify_keeps_it() {
        let (mut task, _upf, _rls_rx) = qmp_task(monitoring_on(0)).await;
        task.install_qos_monitoring(
            1,
            1,
            &[
                (9, QosMonitoringRequest::Both),
                (5, QosMonitoringRequest::Ul),
            ],
        );
        task.amend_qos_monitoring(1, 1, &[]);
        assert_eq!(task.qos_monitoring[&(1, 1)].len(), 2);
        task.amend_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Stop)]);
        assert!(!task.qos_monitoring[&(1, 1)].contains_key(&9));
        task.amend_qos_monitoring(1, 1, &[(5, QosMonitoringRequest::Stop)]);
        assert!(!task.qos_monitoring.contains_key(&(1, 1)));
        // A create replaces the whole set.
        task.install_qos_monitoring(1, 1, &[(5, QosMonitoringRequest::Ul)]);
        task.install_qos_monitoring(1, 1, &[(9, QosMonitoringRequest::Dl)]);
        assert_eq!(
            task.qos_monitoring[&(1, 1)]
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![9]
        );
        task.handle_session_release(1, 1);
        assert!(task.qos_monitoring.is_empty(), "released with the session");
    }

    /// #340: in loopback mode a non-IPv4 SDU is echoed back unchanged; only an
    /// IPv4 ICMP echo request is turned into a reply. Before, a non-IPv4 SDU never
    /// got this far, and the ICMPv4 rewrite did not check the IP version.
    #[tokio::test]
    async fn loopback_echoes_a_non_ipv4_sdu_unchanged() {
        let (task_base, _, _, _, _, mut rls_rx, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);
        assert!(task.loopback_mode);
        // An IPv6 packet whose octets 9 / 20 would read as "ICMP echo request"
        // to an IPv4 parser
        // octets 12..20 would be swapped as IPv4 source/destination addresses
        let mut ipv6 = vec![0x60, 0, 0, 0, 0, 8, 58, 64, 0, 1, 0, 0];
        ipv6.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        ipv6.extend_from_slice(&[8, 0, 0, 0, 0, 1, 0, 1]);
        ipv6.extend_from_slice(&[0u8; 30]);
        task.handle_uplink_data(0, 1, None, ipv6.clone()).await;
        let echo = tokio::time::timeout(std::time::Duration::from_secs(2), rls_rx.recv())
            .await
            .expect("a loopback echo");
        let Some(TaskMessage::Message(RlsMessage::DownlinkData { pdu, .. })) = echo else {
            panic!("a loopback echo: {echo:?}");
        };
        assert!(
            pdu.data().ends_with(&ipv6),
            "echoed unchanged (after any SDAP header)"
        );
    }

    #[test]
    fn test_handle_session_create_without_context() {
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);

        let resource = PduSessionResource {
            psi: 1,
            qfi: Some(1),
            qos_flows: vec![QosFlow::new(1, None)],
            session_ambr: None,
            qos_monitoring: Vec::new(),
            qos_flows_to_release: Vec::new(),
            uplink_teid: 0x1000,
            downlink_teid: 0x2000,
            upf_address: IpAddr::from([10, 0, 0, 1]),
        };

        // Should fail because UE context doesn't exist
        task.handle_session_create(1, resource);
        assert_eq!(task.tunnel_manager.session_count(), 0);
    }

    #[test]
    fn test_handle_session_create_with_context() {
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);

        // First create UE context
        let update = GtpUeContextUpdate {
            ue_id: 1,
            amf_ue_ngap_id: None,
            ue_ambr: None,
        };
        task.handle_ue_context_update(1, update);

        // Now create session
        let resource = PduSessionResource {
            psi: 1,
            qfi: Some(1),
            qos_flows: vec![QosFlow::new(1, None)],
            session_ambr: None,
            qos_monitoring: Vec::new(),
            qos_flows_to_release: Vec::new(),
            uplink_teid: 0x1000,
            downlink_teid: 0x2000,
            upf_address: IpAddr::from([10, 0, 0, 1]),
        };

        task.handle_session_create(1, resource);
        assert_eq!(task.tunnel_manager.session_count(), 1);
        assert!(task.tunnel_manager.has_session(1, 1));
    }

    #[test]
    fn test_handle_session_release() {
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);

        // Create UE context and session
        let update = GtpUeContextUpdate {
            ue_id: 1,
            amf_ue_ngap_id: None,
            ue_ambr: None,
        };
        task.handle_ue_context_update(1, update);

        let resource = PduSessionResource {
            psi: 1,
            qfi: Some(1),
            qos_flows: vec![QosFlow::new(1, None)],
            session_ambr: None,
            qos_monitoring: Vec::new(),
            qos_flows_to_release: Vec::new(),
            uplink_teid: 0x1000,
            downlink_teid: 0x2000,
            upf_address: IpAddr::from([10, 0, 0, 1]),
        };
        task.handle_session_create(1, resource);

        // Release session
        task.handle_session_release(1, 1);
        assert_eq!(task.tunnel_manager.session_count(), 0);
    }

    #[test]
    fn test_handle_ue_context_release() {
        let (task_base, _, _, _, _, _, _) = GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);

        // Create UE context and multiple sessions
        let update = GtpUeContextUpdate {
            ue_id: 1,
            amf_ue_ngap_id: None,
            ue_ambr: None,
        };
        task.handle_ue_context_update(1, update);

        for psi in 1..=3 {
            let resource = PduSessionResource {
                psi,
                qfi: Some(1),
                qos_flows: vec![QosFlow::new(1, None)],
                session_ambr: None,
                qos_monitoring: Vec::new(),
                qos_flows_to_release: Vec::new(),
                uplink_teid: 0x1000 + psi as u32,
                downlink_teid: 0x2000 + psi as u32,
                upf_address: IpAddr::from([10, 0, 0, 1]),
            };
            task.handle_session_create(1, resource);
        }

        assert_eq!(task.tunnel_manager.session_count(), 3);

        // Release UE context (should delete all sessions)
        task.handle_ue_context_release(1);

        assert!(!task.ue_contexts.contains_key(&1));
        assert_eq!(task.tunnel_manager.session_count(), 0);
    }

    // -----------------------------------------------------------------------
    // #43: Error Indication, Recovery counter, path supervision
    // -----------------------------------------------------------------------

    /// Bind a gNB socket into the task and hand back a second socket standing in for
    /// the UPF, so the assertions are about what actually leaves the process.
    async fn task_with_sockets() -> (GtpTask, UdpSocket, SocketAddr) {
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);
        let gnb = UdpSocket::bind("127.0.0.1:0").await.expect("bind gnb");
        task.udp_socket = Some(Arc::new(gnb));
        let upf = UdpSocket::bind("127.0.0.1:0").await.expect("bind upf");
        let upf_addr = upf.local_addr().expect("upf addr");
        (task, upf, upf_addr)
    }

    /// A session whose uplink tunnel points at EXACTLY `upf_addr`, port included.
    ///
    /// The production path (`handle_session_create`) pins the peer port to the
    /// well-known 2152, which no test socket can bind, so a socket-level test of the
    /// prober has to build the session directly. `find_by_uplink_teid` matches on the
    /// IP, which is why the Error Indication tests can use the production path.
    fn live_session_to(task: &mut GtpTask, upf_addr: SocketAddr) {
        let gnb_addr = SocketAddr::new(task.task_base.config.gtp_ip, GTP_U_PORT);
        task.tunnel_manager
            .create_session(PduSession::new(
                1,
                1,
                GtpTunnel::new(0x1000, upf_addr),
                GtpTunnel::new(0x2000, gnb_addr),
            ))
            .expect("create session");
        assert_eq!(task.tunnel_manager.session_count(), 1, "precondition");
    }

    /// A task whose NGAP receiver is KEPT, so a test can read the PDU Session Resource
    /// Notify the purge sends (#91).
    ///
    /// `task_with_sockets` drops it, which is why the pre-#91 release paths could not be
    /// observed northbound at all: the message went into a channel whose receiver had been
    /// dropped, and `send` on a closed channel is an `Err` this code logs and moves past.
    async fn task_with_ngap_channel() -> (
        GtpTask,
        mpsc::Receiver<TaskMessage<NgapMessage>>,
        SocketAddr,
    ) {
        // `GnbTaskBase::new` returns its receivers in declaration order:
        // app, ngap, rrc, gtp, rls, sctp.
        let (task_base, _app_rx, ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 16);
        let mut task = GtpTask::new(task_base);
        let gnb = UdpSocket::bind("127.0.0.1:0").await.expect("bind gnb");
        task.udp_socket = Some(Arc::new(gnb));
        let upf = UdpSocket::bind("127.0.0.1:0").await.expect("bind upf");
        let upf_addr = upf.local_addr().expect("upf addr");
        // The socket itself is not needed -- these tests read the NGAP channel, not the
        // wire -- but binding it is what makes `upf_addr` a real, unique address.
        drop(upf);
        (task, ngap_rx, upf_addr)
    }

    /// A session for `ue_id`/`psi` whose uplink tunnel points at `peer`.
    ///
    /// TEIDs are derived from the ids so two sessions never collide, which matters because
    /// `create_session` keys on (ue_id, psi) but `find_by_uplink_teid` keys on (TEID, peer).
    fn session_on_peer(task: &mut GtpTask, ue_id: u32, psi: u8, peer: SocketAddr) {
        let gnb_addr = SocketAddr::new(task.task_base.config.gtp_ip, GTP_U_PORT);
        let base = (u32::from(psi) << 8) | ue_id;
        task.tunnel_manager
            .create_session(PduSession::new(
                ue_id,
                psi,
                GtpTunnel::new(0x1000 + base, peer),
                GtpTunnel::new(0x2000 + base, gnb_addr),
            ))
            .expect("create session");
    }

    /// Drives two Echo Responses from `peer`: the first records `counter`, the second
    /// reports the restart. One counter alone is `Alive`, never `PeerRestarted`.
    async fn observe_restart(task: &mut GtpTask, peer: SocketAddr, before: u8, after: u8) {
        let first = GtpHeader::echo_response(0).with_recovery(before);
        task.handle_udp_receive(&first.encode(), peer).await;
        let second = GtpHeader::echo_response(0).with_recovery(after);
        task.handle_udp_receive(&second.encode(), peer).await;
    }

    /// Collects every PDU Session Resource Notify waiting on the NGAP channel.
    fn drain_notifies(
        rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> Vec<(i32, Vec<(u8, NotifyCause)>)> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let TaskMessage::Message(NgapMessage::PduSessionResourceNotify {
                ue_id,
                released_sessions,
                ..
            }) = msg
            {
                out.push((ue_id, released_sessions));
            }
        }
        out
    }

    fn live_session(task: &mut GtpTask, upf_addr: SocketAddr) {
        task.handle_ue_context_update(
            1,
            GtpUeContextUpdate {
                ue_id: 1,
                amf_ue_ngap_id: None,
                ue_ambr: None,
            },
        );
        task.handle_session_create(
            1,
            PduSessionResource {
                psi: 1,
                qfi: Some(1),
                qos_flows: vec![QosFlow::new(1, None)],
                session_ambr: None,
                qos_monitoring: Vec::new(),
                qos_flows_to_release: Vec::new(),
                uplink_teid: 0x1000,
                downlink_teid: 0x2000,
                upf_address: upf_addr.ip(),
            },
        );
        assert_eq!(task.tunnel_manager.session_count(), 1, "precondition");
    }

    /// Criterion 1: an unknown, non-zero TEID must produce an Error Indication naming
    /// that TEID and this gNB's own N3 address, sent to the source of the G-PDU.
    #[tokio::test]
    async fn an_unknown_teid_gpdu_returns_an_error_indication() {
        let (mut task, upf, upf_addr) = task_with_sockets().await;
        Arc::make_mut(&mut task.task_base.config).gtp_ip = IpAddr::from([172, 23, 0, 100]);
        let gnb_addr = task
            .udp_socket
            .as_ref()
            .expect("socket")
            .local_addr()
            .expect("addr");

        let gpdu = GtpHeader::g_pdu(0x0BAD_F00D, Bytes::from_static(b"payload"));
        task.handle_udp_receive(&gpdu.encode(), upf_addr).await;

        let mut buf = [0u8; 256];
        let (len, from) =
            tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                .await
                .expect("an Error Indication must be sent for an unknown non-zero TEID")
                .expect("recv");
        assert_eq!(from, gnb_addr, "it must come from the gNB GTP-U socket");

        let decoded = GtpHeader::decode(&buf[..len]).expect("decode");
        assert_eq!(decoded.message_type, GtpMessageType::ErrorIndication);
        assert_eq!(
            decoded.error_indication_teid(),
            Some(0x0BAD_F00D),
            "the Tunnel Endpoint Identifier Data I must name the TEID that was not found"
        );
        assert_eq!(
            decoded.error_indication_peer(),
            Some(IpAddr::from([172, 23, 0, 100])),
            "the GTP-U Peer Address must be the G-PDU's destination, this gNB (#826)"
        );
        assert_eq!(decoded.teid, 0, "TS 29.281 §5.1: header TEID all zeros");
    }

    /// #892, TS 29.281 §5.2.1: a G-PDU with an extension header that the gNB has to know
    /// and does not is answered with the types it knows, on the user plane port, but not
    /// once per packet. A header that may be skipped changes nothing.
    #[tokio::test]
    async fn an_unknown_extension_header_is_answered_at_a_limited_rate_892() {
        let (mut task, upf, upf_addr) = task_with_sockets().await;
        Arc::make_mut(&mut task.task_base.config).upf_port = upf_addr.port();
        let from = SocketAddr::new(upf_addr.ip(), 40_000);
        let packet = |message_type, ext_type| {
            [
                0x34,
                message_type,
                0,
                8,
                0,
                0,
                0x43,
                0x21,
                0,
                0,
                0,
                ext_type,
                1,
                0,
                0,
                0,
            ]
        };
        let mut buf = [0u8; 256];
        for answer in 0..2 {
            for _ in 0..3 {
                task.handle_udp_receive(&packet(255, 0x83), from).await;
            }
            let (len, _) =
                tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                    .await
                    .expect("a notification")
                    .expect("recv");
            let expected = GtpHeader::supported_extension_headers_notification().encode();
            assert_eq!(buf[..len], expected[..]);
            assert_eq!(task.unknown_ext_header_drops, 3 * (answer + 1));
            let earlier = tokio::time::Instant::now().checked_sub(UNKNOWN_EXT_HEADER_PERIOD);
            task.unknown_ext_header_answered = earlier;
        }
        // End Marker: neither a G-PDU nor a request
        task.handle_udp_receive(&packet(254, 0x83), from).await;
        assert_eq!(task.unknown_ext_header_drops, 7);
        // Skipped, so its unknown TEID is what is answered, and to the sender
        task.handle_udp_receive(&packet(255, 0x04), upf_addr).await;
        let (len, _) =
            tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                .await
                .expect("an Error Indication")
                .expect("recv");
        let decoded = GtpHeader::decode(&buf[..len]).expect("decode");
        assert_eq!(decoded.error_indication_teid(), Some(0x4321));
    }

    /// nextgsim#826: the GTP-U Peer Address is the N3 address the gNB announced over
    /// NGAP, in its own family: `gtp_advertise_ip`, else `gtp_ip`. The UPF and the
    /// gNB's socket are at other addresses, and neither may appear.
    #[tokio::test]
    async fn the_error_indication_names_the_announced_n3_address_826() {
        let ip = |s: &str| s.parse::<IpAddr>().expect("an address");
        for (gtp_ip, advertised, expected) in [
            ("172.23.0.100", None, "172.23.0.100"),
            ("172.23.0.100", Some("203.0.113.7"), "203.0.113.7"),
            ("2001:db8::100", None, "2001:db8::100"),
            ("2001:db8::100", Some("2001:db8:f::7"), "2001:db8:f::7"),
        ] {
            let (mut task, upf, upf_addr) = task_with_sockets().await;
            let config = Arc::make_mut(&mut task.task_base.config);
            config.gtp_ip = ip(gtp_ip);
            config.gtp_advertise_ip = advertised.map(ip);

            let gpdu = GtpHeader::g_pdu(0x0BAD_F00D, Bytes::from_static(b"payload"));
            task.handle_udp_receive(&gpdu.encode(), upf_addr).await;

            let mut buf = [0u8; 256];
            let (len, _) =
                tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                    .await
                    .expect("an Error Indication")
                    .expect("recv");
            let decoded = GtpHeader::decode(&buf[..len]).expect("decode");
            assert_eq!(decoded.error_indication_teid(), Some(0x0BAD_F00D));
            assert_eq!(
                decoded.error_indication_peer(),
                Some(ip(expected)),
                "gtp_ip {gtp_ip}, gtp_advertise_ip {advertised:?}"
            );
        }
    }

    /// Criterion 2: an all-zeros TEID names no tunnel, so nothing is owed and nothing
    /// is sent.
    ///
    /// The non-zero case is driven FIRST in the same test, against the same socket and
    /// the same timeout, so the silence that follows is calibrated: a bug that stopped
    /// the sender working entirely would fail the first half rather than pass here by
    /// never arriving.
    #[tokio::test]
    async fn an_all_zeros_teid_gpdu_is_discarded_silently() {
        let (mut task, upf, upf_addr) = task_with_sockets().await;
        let mut buf = [0u8; 256];

        let nonzero = GtpHeader::g_pdu(0x4321, Bytes::from_static(b"x"));
        task.handle_udp_receive(&nonzero.encode(), upf_addr).await;
        tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
            .await
            .expect("calibration: a non-zero unknown TEID DOES answer")
            .expect("recv");

        let zero = GtpHeader::g_pdu(0, Bytes::from_static(b"x"));
        task.handle_udp_receive(&zero.encode(), upf_addr).await;
        let quiet = tokio::time::timeout(
            std::time::Duration::from_millis(300),
            upf.recv_from(&mut buf),
        )
        .await;
        assert!(
            quiet.is_err(),
            "TS 29.281 §7.3.1 excludes the all-zeros TEID: it names no tunnel to invalidate"
        );
    }

    /// Criterion 3: a received Error Indication releases the referenced session.
    #[tokio::test]
    async fn a_received_error_indication_releases_the_referenced_session() {
        let (mut task, _upf, upf_addr) = task_with_sockets().await;
        live_session(&mut task, upf_addr);

        // The UPF could not match the UPLINK TEID we send to, so that is what it names.
        let indication = GtpHeader::error_indication(0x1000, upf_addr.ip());
        task.handle_udp_receive(&indication.encode(), upf_addr)
            .await;

        assert_eq!(
            task.tunnel_manager.session_count(),
            0,
            "the session must be released: keeping it only black-holes traffic \
             (TS 29.281 §4.4.2.4, TS 23.007)"
        );
    }

    /// The same message naming a TEID this gNB does not hold must not release anything.
    /// A handler that released "the first session it found" would pass the test above.
    #[tokio::test]
    async fn an_error_indication_for_an_unknown_teid_releases_nothing() {
        let (mut task, _upf, upf_addr) = task_with_sockets().await;
        live_session(&mut task, upf_addr);

        let indication = GtpHeader::error_indication(0x7777, upf_addr.ip());
        task.handle_udp_receive(&indication.encode(), upf_addr)
            .await;
        assert_eq!(task.tunnel_manager.session_count(), 1);

        // And the right TEID from the WRONG peer must not match either: TEIDs are only
        // unique per node.
        let other_peer = GtpHeader::error_indication(0x1000, IpAddr::from([203, 0, 113, 9]));
        task.handle_udp_receive(&other_peer.encode(), upf_addr)
            .await;
        assert_eq!(
            task.tunnel_manager.session_count(),
            1,
            "the (TEID, peer) pair identifies the tunnel, not the TEID alone"
        );
    }

    // ====================================================================
    // #91: acting on a detected peer restart (TS 23.007 §20)
    // ====================================================================

    /// **#91**, the whole point: a detected peer restart purges that peer's tunnels AND
    /// reports them to the AMF.
    ///
    /// #43 detected the restart and logged it. The reaction was missing, so the gNB kept
    /// every PDU session pointing at a UPF that had demonstrably lost its side of them --
    /// uplink G-PDUs into tunnels the UPF answers with an Error Indication at best and
    /// drops silently at worst.
    ///
    /// Both halves are asserted because either alone is a defect. Purging without reporting
    /// leaves the AMF and SMF holding sessions the RAN has dropped, which is the mirror
    /// image of the stale state being cleaned up (#91's first criterion). Reporting without
    /// purging leaves the black hole in place.
    #[tokio::test]
    async fn a_peer_restart_purges_that_peers_tunnels_and_reports_them() {
        let (mut task, mut ngap_rx, upf_addr) = task_with_ngap_channel().await;
        session_on_peer(&mut task, 1, 1, upf_addr);
        assert_eq!(task.tunnel_manager.session_count(), 1, "precondition");

        observe_restart(&mut task, upf_addr, 7, 8).await;

        assert_eq!(
            task.tunnel_manager.session_count(),
            0,
            "TS 23.007 §20: the peer of a restarted node purges the contexts it held for \
             it; before #91 the restart was logged and nothing else"
        );
        let notifies = drain_notifies(&mut ngap_rx);
        assert_eq!(
            notifies,
            vec![(1, vec![(1, NotifyCause::TransportResourceUnavailable)])],
            "and the AMF is told, per session, with the cause that actually happened: the \
             GTP-U transport resource is gone (TS 38.413 §9.3.1.2). A radio-network cause \
             would tell the SMF the radio failed"
        );
    }

    /// **#91** criterion 3: a restart of peer A leaves peer B's sessions alone.
    ///
    /// The purge is scoped by uplink tunnel address. A gNB with sessions on two UPFs that
    /// dropped both on one restart would be worse than the defect: it would turn one peer's
    /// restart into an outage for the other's traffic.
    #[tokio::test]
    async fn a_peer_restart_leaves_another_peers_sessions_alone() {
        let (mut task, mut ngap_rx, restarted) = task_with_ngap_channel().await;
        let healthy = SocketAddr::new(IpAddr::from([203, 0, 113, 9]), GTP_U_PORT);
        session_on_peer(&mut task, 1, 1, restarted);
        session_on_peer(&mut task, 2, 1, healthy);
        assert_eq!(task.tunnel_manager.session_count(), 2, "precondition");

        observe_restart(&mut task, restarted, 3, 4).await;

        assert_eq!(
            task.tunnel_manager.session_count(),
            1,
            "only the restarted peer's session may go"
        );
        assert!(
            task.tunnel_manager.has_session(2, 1),
            "and it must be the OTHER one that survives -- a purge that dropped the wrong \
             session would leave the same count"
        );
        assert_eq!(
            drain_notifies(&mut ngap_rx),
            vec![(1, vec![(1, NotifyCause::TransportResourceUnavailable)])],
            "and only the released session is reported: telling the AMF that a live session \
             is gone would make the SMF tear it down"
        );
    }

    /// **#91** criterion 4: the FIRST counter seen from a peer is not a restart.
    ///
    /// `EchoOutcome` already distinguishes this -- a first sighting is `Alive` -- and a
    /// regression here would purge every session the first time supervision runs, which is
    /// the worst possible failure mode for this feature: it would break a healthy network
    /// the moment `gtpu_echo_period_secs` was set.
    #[tokio::test]
    async fn a_first_sighting_of_a_peers_counter_purges_nothing() {
        let (mut task, mut ngap_rx, upf_addr) = task_with_ngap_channel().await;
        session_on_peer(&mut task, 1, 1, upf_addr);

        // One Echo Response, carrying a counter this gNB has never seen.
        let first = GtpHeader::echo_response(0).with_recovery(9);
        task.handle_udp_receive(&first.encode(), upf_addr).await;
        assert_eq!(
            task.tunnel_manager.session_count(),
            1,
            "a first counter is a baseline, not a restart"
        );

        // And the SAME counter again is not a restart either.
        let repeat = GtpHeader::echo_response(0).with_recovery(9);
        task.handle_udp_receive(&repeat.encode(), upf_addr).await;
        assert_eq!(
            task.tunnel_manager.session_count(),
            1,
            "an unchanged counter means the peer did not restart"
        );
        assert!(
            drain_notifies(&mut ngap_rx).is_empty(),
            "and nothing is reported to the AMF either"
        );

        // The control: a CHANGED counter does purge, so this test cannot pass by the
        // purge never working at all.
        let changed = GtpHeader::echo_response(0).with_recovery(10);
        task.handle_udp_receive(&changed.encode(), upf_addr).await;
        assert_eq!(
            task.tunnel_manager.session_count(),
            0,
            "calibration: a changed counter IS a restart"
        );
    }

    /// **#91**: every session of one UE on the restarted peer is reported in ONE Notify.
    ///
    /// The procedure is UE-associated, so one message carries the whole released list.
    /// Sending one Notify per session would be conformant but wasteful, and — more to the
    /// point — a per-session loop is where a `HashMap` iteration order becomes visible;
    /// the grouping is a `BTreeMap` so the order is deterministic.
    #[tokio::test]
    async fn every_session_of_one_ue_on_the_restarted_peer_is_reported_in_one_notify() {
        let (mut task, mut ngap_rx, upf_addr) = task_with_ngap_channel().await;
        session_on_peer(&mut task, 1, 1, upf_addr);
        session_on_peer(&mut task, 1, 5, upf_addr);
        assert_eq!(task.tunnel_manager.session_count(), 2, "precondition");

        observe_restart(&mut task, upf_addr, 1, 2).await;

        assert_eq!(task.tunnel_manager.session_count(), 0);
        let notifies = drain_notifies(&mut ngap_rx);
        assert_eq!(notifies.len(), 1, "one UE, one Notify");
        let (ue_id, mut released) = notifies.into_iter().next().expect("the Notify");
        assert_eq!(ue_id, 1);
        released.sort_by_key(|(psi, _)| *psi);
        assert_eq!(
            released,
            vec![
                (1, NotifyCause::TransportResourceUnavailable),
                (5, NotifyCause::TransportResourceUnavailable),
            ],
            "and it names BOTH sessions: a Notify listing one of the two would leave the \
             SMF holding the other"
        );
    }

    /// **#91**: the Error Indication release is reported northbound too.
    ///
    /// #43 released the session locally and said nothing, so the AMF and SMF kept holding
    /// it — the same one-sided state the release exists to end, in the other direction.
    /// Folded in here rather than filed, because a module where the restart purge reports
    /// and its neighbour does not is worse than either behaviour on its own.
    #[tokio::test]
    async fn an_error_indication_release_is_reported_northbound() {
        let (mut task, mut ngap_rx, upf_addr) = task_with_ngap_channel().await;
        session_on_peer(&mut task, 1, 1, upf_addr);
        // `session_on_peer` derives the uplink TEID from (ue_id, psi): 0x1000 + (1<<8 | 1).
        let uplink_teid = 0x1000 + ((1u32 << 8) | 1);

        let indication = GtpHeader::error_indication(uplink_teid, upf_addr.ip());
        task.handle_udp_receive(&indication.encode(), upf_addr)
            .await;

        assert_eq!(
            task.tunnel_manager.session_count(),
            0,
            "precondition: #43's local release still happens"
        );
        assert_eq!(
            drain_notifies(&mut ngap_rx),
            vec![(1, vec![(1, NotifyCause::TransportResourceUnavailable)])],
            "and it is now reported, so the SMF stops believing the session is up"
        );
    }

    /// Criterion 4, the wire half: the Echo Response carries the task's restart counter.
    #[tokio::test]
    async fn the_echo_response_carries_the_restart_counter() {
        let (mut task, upf, upf_addr) = task_with_sockets().await;
        // A NON-ZERO counter, and that is the whole point: the value this replaces was a
        // hardcoded `[14, 0]`, so a counter of 0 would satisfy the assertion below
        // whether or not the fix is present. The revert-verify pass caught exactly that
        // -- the first version of this test used `in_memory()` (value 0) and passed
        // against the hardcoded bytes.
        let seed = std::env::temp_dir().join(format!(
            "nextgsim-echo-recovery-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&seed, "41").expect("seed the counter storage");
        task.restart_counter = RestartCounter::load_and_advance(&seed).expect("load");
        let _ = std::fs::remove_file(&seed);
        assert_eq!(
            task.restart_counter.value(),
            42,
            "precondition: the counter must differ from the 0 the old code hardcoded"
        );

        let request = GtpHeader::echo_request(0).with_sequence_number(99);
        task.handle_udp_receive(&request.encode(), upf_addr).await;

        let mut buf = [0u8; 256];
        let (len, _) =
            tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                .await
                .expect("an Echo Response must be sent")
                .expect("recv");
        let decoded = GtpHeader::decode(&buf[..len]).expect("decode");
        assert_eq!(decoded.message_type, GtpMessageType::EchoResponse);
        assert_eq!(
            decoded.sequence_number,
            Some(99),
            "the request's sequence is echoed"
        );
        assert_eq!(
            decoded.recovery_restart_counter(),
            Some(task.restart_counter.value()),
            "the Recovery IE is mandatory and must carry the real counter"
        );
    }

    /// Criterion 6: with `gtpu_echo_period_secs` at its default of 0 the prober is off,
    /// so a supervision period sends nothing even when sessions exist.
    #[tokio::test]
    async fn path_supervision_is_off_by_default() {
        assert_eq!(
            test_config().gtpu_echo_period_secs,
            0,
            "the shipped default must leave the datapath unchanged"
        );

        let (mut task, upf, upf_addr) = task_with_sockets().await;
        live_session_to(&mut task, upf_addr);

        // The period function itself is what the disabled interval never calls; calling
        // it directly proves the prober WOULD probe, so the default's silence is a
        // property of the switch rather than of an unimplemented sender.
        task.run_echo_supervision_period().await;
        let mut buf = [0u8; 256];
        let (len, _) =
            tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                .await
                .expect("the prober must send when it runs")
                .expect("recv");
        let decoded = GtpHeader::decode(&buf[..len]).expect("decode");
        assert_eq!(decoded.message_type, GtpMessageType::EchoRequest);
        assert_eq!(
            decoded.teid, 0,
            "TS 29.281 §5.1: Echo Request TEID all zeros"
        );
        assert!(decoded.sequence_number.is_some(), "the S flag must be set");
    }

    /// Criterion 5, the end-to-end half: a non-responding peer is declared down after
    /// the configured number of periods, while a responding one stays alive.
    #[tokio::test]
    async fn a_silent_peer_is_declared_down_and_a_responding_one_is_not() {
        let (mut task, upf, upf_addr) = task_with_sockets().await;
        live_session_to(&mut task, upf_addr);
        let misses = test_config().gtpu_echo_max_misses;
        assert!(misses >= 2, "the default threshold must be worth testing");

        let mut buf = [0u8; 256];
        for _ in 0..misses {
            task.run_echo_supervision_period().await;
            // Drain the request without answering it: this is the silent peer.
            tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                .await
                .expect("a request per period")
                .expect("recv");
        }
        // The transition happens when the NEXT period closes on the last unanswered
        // request, and releases the session (#889).
        assert_eq!(task.tunnel_manager.session_count(), 1);
        task.run_echo_supervision_period().await;
        assert_eq!(
            task.tunnel_manager.session_count(),
            0,
            "a peer that answered none of {misses} requests must be declared down"
        );

        // The same with a peer that answers.
        live_session_to(&mut task, upf_addr);
        for _ in 0..=misses {
            task.run_echo_supervision_period().await;
            tokio::time::timeout(std::time::Duration::from_secs(5), upf.recv_from(&mut buf))
                .await
                .expect("a request per period")
                .expect("recv");
            let response = GtpHeader::echo_response(0).with_recovery(3);
            task.handle_udp_receive(&response.encode(), upf_addr).await;
        }
        assert!(task.path_supervisor.is_alive(&upf_addr));
        assert_eq!(task.tunnel_manager.session_count(), 1, "stays");
    }

    impl GtpTask {
        /// Adds a context for `ue_id`, and PSI 1 of it to the UPF at `upf` (#915).
        pub(crate) fn seed_ue_with_session(&mut self, ue_id: i32, upf: SocketAddr) {
            self.handle_ue_context_update(
                ue_id,
                GtpUeContextUpdate {
                    ue_id,
                    amf_ue_ngap_id: None,
                    ue_ambr: None,
                },
            );
            let gnb = SocketAddr::new(self.task_base.config.gtp_ip, GTP_U_PORT);
            self.tunnel_manager
                .create_session(PduSession::new(
                    ue_id as u32,
                    1,
                    GtpTunnel::new(0x10_0000 + ue_id as u32, upf),
                    GtpTunnel::new(0x20_0000 + ue_id as u32, gnb),
                ))
                .expect("a session");
        }

        /// How many entries each per-UE store holds (#915).
        pub(crate) fn per_ue_entries(&self) -> Vec<(&'static str, usize)> {
            vec![
                ("GTP contexts", self.ue_contexts.len()),
                ("tunnels", self.tunnel_manager.session_count()),
                #[cfg(feature = "sdap-dataplane")]
                ("SDAP entities", self.sdap_sessions.len()),
                ("activity clocks", self.last_user_plane_activity.len()),
                ("monitored flows", self.qos_monitoring.len()),
                ("QoS state", self.qos.entries()),
                ("lost sessions to report", self.pending_notifies.len()),
            ]
        }
    }
}
