//! RLS Task Implementation for UE
//!
//! This module implements the RLS (Radio Link Simulation) task for the UE,
//! handling cell search, gNB connection, RRC message transport, and user plane data.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio::net::UdpSocket;
use tokio::sync::mpsc;
use tokio::time::interval;
use tracing::{debug, error, info, trace, warn};

use nextgsim_rrc::procedures::counter_check::CountInfo;

use crate::rrc::drb_sessions::DrbChanges;
use crate::tasks::{NasMessage, RlfCause, RlsMessage, RrcMessage, Task, TaskMessage, UeTaskBase};

/// The level reported to RRC for a cell that stopped answering: below
/// `rrc::cell_selection::CELL_LOST_THRESHOLD_DBM`, which is what makes the cell
/// selector drop the cell.
const CELL_SIGNAL_LOST_DBM: i32 = i32::MIN;

/// The SN length of a DRB's RLC entity when the UE received no `rlc-Config` for
/// it: 12 bits, legal in both modes, and what this simulator's gNB states.
const UNCONFIGURED_DRB_SN_SIZE: SnSize = SnSize::Sn12;

/// Whether `sn_size` is an SN length of `mode` (TS 38.322 §6.2.3.3): UM has 6
/// and 12 bits, AM 12 and 18. `RlcEntity::new` panics on any other pairing.
fn sn_size_valid_for(mode: RlcMode, sn_size: SnSize) -> bool {
    !matches!(
        (mode, sn_size),
        (RlcMode::UnacknowledgedMode, SnSize::Sn18) | (RlcMode::AcknowledgedMode, SnSize::Sn6)
    )
}

/// What the network configured for one DRB's L2 entities (#681).
#[derive(Debug, Clone, Copy, Default)]
struct DrbL2Config {
    /// From the DRB's `pdcp-Config`. Only a PDCP entity reads it, and there is
    /// none without `drb-pdcp`.
    #[cfg_attr(not(feature = "drb-pdcp"), allow(dead_code))]
    pdcp: Option<nextgsim_pdcp::PdcpConfig>,
    /// From the `rlc-Config` of the RLC bearer serving the DRB.
    rlc: Option<RlcBearer>,
}

/// The RLC entity of one DRB: its mode, SN length and parameters.
#[derive(Debug, Clone, Copy)]
struct RlcBearer {
    mode: RlcMode,
    sn_size: SnSize,
    parameters: RlcAmConfig,
}

impl RlcBearer {
    /// The entity of a DRB whose `rlc-Config` was not received: UM, or AM when
    /// its session is listed in `rlc_am_psis`, at 12 bits with the defaults.
    fn unconfigured(listed_for_am: bool) -> Self {
        Self {
            mode: if listed_for_am {
                RlcMode::AcknowledgedMode
            } else {
                RlcMode::UnacknowledgedMode
            },
            sn_size: UNCONFIGURED_DRB_SN_SIZE,
            parameters: RlcAmConfig::default(),
        }
    }

    fn new_entity(&self) -> RlcEntity {
        let mut entity = RlcEntity::new(self.mode, self.sn_size);
        self.apply_to(&mut entity);
        entity
    }

    /// The parameters, to an entity of this mode. UM has only `t-Reassembly`.
    fn apply_to(&self, entity: &mut RlcEntity) {
        match self.mode {
            RlcMode::AcknowledgedMode => entity.apply_am_config(self.parameters),
            _ => entity.set_t_reassembly(self.parameters.t_reassembly),
        }
    }
}
use nextgsim_common::OctetString;
#[cfg(feature = "drb-pdcp")]
use nextgsim_pdcp::Pdcp;
use nextgsim_rlc::{RlcAmConfig, RlcEntity, RlcMode, SnSize};
use nextgsim_rls::{
    codec, CellSearchEvent, RlsMessage as RlsProtocolMessage, RlsTransport, RrcChannel, SrbPoll,
    SrbReceived, SrbReceiver, SrbSender, SrbSequence, TransportEvent, UeCellSearch,
};
use nextgsim_rrc::procedures::{
    ReceivedLogicalChannelConfig, ReceivedPdcpConfig, ReceivedRlcConfig,
};

use super::uplink_qos::UplinkClassifier;
use nextgsim_common::peer_addr::PeerAddr;

/// Default RLS port for gNB
pub const DEFAULT_RLS_PORT: u16 = 4997;

/// Parse one `gnb_search_list` entry.
///
/// Accepts a bare IP or hostname (port defaults to [`DEFAULT_RLS_PORT`]), or
/// `IP:port` / `host:port`. A hostname (issue #286; e.g. a Kubernetes Service
/// name) is not resolved here: the RLS task resolves it, and keeps re-resolving
/// it, so a gNB that restarts at a new address is found again. It used to be
/// rejected, which forced deployments to pin a literal IP once at startup. The
/// error names the offending entry so a misconfiguration is actionable from the
/// message alone.
pub fn parse_gnb_search_entry(entry: &str) -> Result<PeerAddr, String> {
    PeerAddr::parse(entry, DEFAULT_RLS_PORT)
}

/// How often hostnames in `gnb_search_list` are re-resolved (issue #286). A
/// serving-cell loss also re-resolves at once.
pub const GNB_SEARCH_RERESOLVE_INTERVAL: Duration = Duration::from_secs(5);

const HEARTBEAT_INTERVAL_MS: u64 = 1000;
const LOST_CELL_CHECK_INTERVAL_MS: u64 = 500;
/// How often unacknowledged DCCH messages are looked at (#925).
const SRB_POLL_INTERVAL: Duration = Duration::from_millis(100);
const UDP_BUFFER_SIZE: usize = 65535;

/// MAC grant size handed to RLC when building PDUs.
///
/// This simulator has no MAC scheduler; a 1500-byte grant stands in for one so a
/// typical IP packet fits in a single PDU.
const MAC_GRANT_BYTES: usize = 1500;

/// RLS task configuration
#[derive(Debug, Clone)]
pub struct RlsTaskConfig {
    /// Literal gNB addresses.
    pub gnb_search_list: Vec<SocketAddr>,
    /// gNBs named by hostname, resolved and re-resolved by the task (#286).
    pub gnb_search_hosts: Vec<PeerAddr>,
    /// How often `gnb_search_hosts` are re-resolved.
    pub reresolve_interval: Duration,
    pub bind_address: Option<SocketAddr>,
    pub heartbeat_interval: Duration,
    pub heartbeat_threshold: Duration,
}

impl Default for RlsTaskConfig {
    fn default() -> Self {
        Self {
            gnb_search_list: Vec::new(),
            gnb_search_hosts: Vec::new(),
            reresolve_interval: GNB_SEARCH_RERESOLVE_INTERVAL,
            bind_address: None,
            heartbeat_interval: Duration::from_millis(HEARTBEAT_INTERVAL_MS),
            heartbeat_threshold: Duration::from_millis(2000),
        }
    }
}

/// One round of gNB hostname resolutions, in `gnb_search_hosts` order (#311).
type HostResolutions = Vec<(PeerAddr, std::io::Result<Vec<SocketAddr>>)>;

/// How many user data packets wait in each direction while DRBs change (#988). More are
/// dropped.
const HELD_DRB_PACKETS: usize = 64;

/// The user data that waits while DRBs change ([`RlsMessage::HoldDrbs`]).
#[derive(Default)]
struct HeldDrbData {
    /// The PDU session and the packet
    uplink: VecDeque<(i32, OctetString)>,
    /// The sender and the PDU, as received
    downlink: VecDeque<(SocketAddr, nextgsim_rls::RlsPduTransmission)>,
}

/// RLS Task for managing radio link simulation on UE side
pub struct RlsTask {
    task_base: UeTaskBase,
    cell_search: UeCellSearch,
    transport: RlsTransport,
    cell_addresses: HashMap<i32, SocketAddr>,
    /// The UL-DCCH messages each cell has not acknowledged (#925)
    srb_senders: HashMap<i32, SrbSender>,
    /// The DL-DCCH sequence of each cell (#925)
    srb_receivers: HashMap<i32, SrbReceiver<(RrcChannel, OctetString)>>,
    serving_cell: Option<i32>,
    /// The C-RNTI a handover assigned in the serving cell, stamped on uplink RRC
    /// PDUs (`RlsMessage::SetCRnti`, #355 review).
    serving_c_rnti: Option<u16>,
    socket: Option<Arc<UdpSocket>>,
    config: RlsTaskConfig,
    /// The last successful resolution of each `gnb_search_hosts` entry (#286).
    /// A failed lookup keeps the previous answer rather than emptying it.
    resolved_hosts: HashMap<PeerAddr, Vec<SocketAddr>>,
    /// Whether a re-resolution round is in flight; at most one (#311).
    resolving: bool,
    resolve_tx: mpsc::UnboundedSender<HostResolutions>,
    resolve_rx: mpsc::UnboundedReceiver<HostResolutions>,
    /// Test seam: hostname lookups never answer, as against an unreachable DNS.
    #[cfg(test)]
    resolve_hang: bool,
    /// Test seam: when set, a round answers each hostname from this map instead
    /// of DNS, and a hostname missing from it fails as a lookup would (#786).
    #[cfg(test)]
    resolve_answers: Option<HashMap<PeerAddr, Vec<SocketAddr>>>,
    /// Test seam: how many re-resolution rounds were spawned (#342 review).
    #[cfg(test)]
    resolve_rounds: usize,
    /// Rate limiter for the "PDU from unknown source" warning. Bounded (#314).
    unknown_sources: UnknownSourceWarner,
    /// The same, for HeartbeatAcks from addresses outside the search space (#345)
    unknown_ack_sources: UnknownSourceWarner,
    sti: u64,
    /// RLC entities keyed by DRB identity, one per bearer for its user-plane
    /// data: built from the DRB's received `rlc-Config` (#681), or a UM SN12
    /// entity when none was received.
    ///
    /// Keyed on the DRB identity and not the PSI since issue #44: with
    /// `sdap-dataplane` one PDU session has two DRBs, and a PSI key would make them
    /// share an entity — interleaving two flows into one sequence-number space while
    /// the gNB demultiplexed them into two entities each expecting a contiguous
    /// sequence, which is silent corruption rather than a clean failure. Without the
    /// feature the DRB identity IS the PSI, so the keys are exactly as they were.
    rlc_entities: HashMap<i32, RlcEntity>,
    /// PDCP entities keyed by DRB identity -- one per DRB (TS 38.323 §5.2,
    /// issue #33). Keyed the same way as the RLC entities, because a PDCP entity and
    /// its RLC entity serve the same bearer.
    #[cfg(feature = "drb-pdcp")]
    pdcp_entities: HashMap<i32, Pdcp>,
    /// The PDU session each DRB belongs to (issue #44).
    ///
    /// Needed because the radio side is per-DRB while NAS is per-session: a received
    /// SDU arrives on a DRB and has to be handed up as
    /// `NasMessage::UplinkDataDelivery { psi, .. }`, so the delivery needs the PSI
    /// back. Recorded when the bearer is first seen rather than recomputed, because
    /// DRB→PSI is not a function this side can evaluate: `allocate_drbs` wraps two
    /// identities into 1..=32, so inverting it would take a search that can match the
    /// wrong session.
    drb_to_psi: HashMap<i32, i32>,
    /// The DRB of each PDU session that the network set up first (#988): the one its
    /// uplink leaves on, when no QoS flow to DRB mapping tells another.
    session_drb: HashMap<i32, i32>,
    /// `Some` while DRBs change: no user data is sent or received then (#988).
    held_drb_data: Option<HeldDrbData>,
    /// What the network configured for each DRB's L2 entities (#681), from
    /// [`RlsMessage::ConfigureDrbL2`], keyed by DRB identity.
    ///
    /// Kept apart from the entities, because an entity is created on first use
    /// and RLC entities are re-created after a re-establishment: each is built
    /// from this, and the configuration has to outlive the entity to be there.
    drb_l2: HashMap<i32, DrbL2Config>,
    /// Which DRB each PDU session's uplink leaves on, and the QFI it is stamped with
    /// (issue #44, TS 37.324 §5.1).
    ///
    /// Populated from [`RlsMessage::InstallSdapMapping`], i.e. from the
    /// `mappedQoS-FlowsToAdd` the network signalled — never from a local recomputation
    /// of the gNB's policy, which would be a second copy of it.
    #[cfg(feature = "sdap-dataplane")]
    sdap_uplink: HashMap<i32, SdapUplinkBinding>,
    /// The stored QoS flow to DRB mapping rules (TS 37.324 §5.3.1), by DRB
    /// (#704): every QFI the network mapped to each DRB and has not remapped
    /// or released since. [`Self::sdap_uplink`] is derived from these, so a
    /// release of the flows a binding names moves or drops the binding rather
    /// than leaving it on a QFI the network no longer maps.
    #[cfg(feature = "sdap-dataplane")]
    sdap_rules: HashMap<i32, SdapDrbRules>,
    /// The QoS rules of each PDU session, by PSI (TS 24.501 §6.2.5.1.3).
    uplink_qos: HashMap<i32, UplinkClassifier>,
    /// Uplink packets that matched no QoS rule and were discarded
    uplink_unmatched: u64,
    /// When this task started: the origin for the PDCP timers and for the
    /// UE's `sim_movement` (#324) and `sim_route` (#462).
    started_at: std::time::Instant,
    /// Whether `Simulated motion started` was logged (#462): once per run.
    motion_started: bool,
    /// The `sim_truth_log` (nextgsim#469): one line per heartbeat round with
    /// the position the heartbeats carry. Opened by [`Self::from_ue_config`]
    /// when the config names one; `None` otherwise.
    truth_log: Option<crate::sim_truth::SimTruthLog>,
    /// The NTN uplink pre-compensation in force, derived from SIB19
    /// (TS 38.300 §16.14.2.2, issue #56).
    ///
    /// `None` on a terrestrial cell, and on an NTN cell before the UE has both a
    /// valid ephemeris and a GNSS position — in which case no shift is applied and
    /// the uplink leaves at the nominal instant, exactly as it did before this
    /// issue. Installed by [`RlsMessage::ApplyNtnPrecompensation`] and READ by
    /// [`Self::apply_ntn_uplink_timing`], which every uplink transmission passes
    /// through. That read is what criterion 2 of issue #56 asks for.
    ntn_precompensation: Option<NtnUplinkPrecompensation>,
    /// The uplink transmit timing offset, in microseconds, that the last uplink
    /// transmission actually went out with (issue #56).
    ///
    /// Recorded by [`Self::apply_ntn_uplink_timing`] on the transmit path, so it is
    /// the APPLIED value rather than a restatement of the configuration: if the read
    /// site were removed this would stay `None` and the end-to-end test would fail.
    /// `None` until an uplink has been sent.
    last_uplink_timing_offset_us: Option<f64>,
}

/// The NTN uplink pre-compensation a UE applies to its transmitter
/// (TS 38.300 §16.14.2.2, issue #56).
///
/// Public so an end-to-end test can assert the value that was **applied**, rather
/// than a log line saying it was — see `RlsTask::ntn_precompensation_applied`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NtnUplinkPrecompensation {
    /// `T_TA` in microseconds: how much EARLIER than the nominal instant every
    /// uplink transmission leaves.
    pub ta_us: f64,
    /// The Doppler pre-compensation in Hz applied to the transmitter.
    pub doppler_hz: f64,
    /// `cellSpecificKoffset` in slots (TS 38.300 §16.14.2.1).
    pub k_offset: u16,
}

/// Where the uplink of a PDU session goes while NAS has given no QoS rules for it
/// (issue #44): the session's default DRB, as a flow mapped to it. With QoS rules each
/// packet has its own flow, see [`UplinkClassifier`].
#[cfg(feature = "sdap-dataplane")]
#[derive(Debug, Clone, Copy)]
struct SdapUplinkBinding {
    /// The DRB the uplink rides, which keys the entities and goes on the wire.
    drb_id: i32,
    /// The QFI stamped into every uplink SDAP header on this session.
    ///
    /// The lowest QFI the network mapped to the default DRB. Lowest rather than
    /// arbitrary so the choice is deterministic: `mappedQoS-FlowsToAdd` order is not
    /// something the UE should depend on, and two reconfigurations listing the same
    /// flows differently must not move the session's traffic to another flow.
    qfi: u8,
}

/// The QoS flow to DRB mapping rules stored for one DRB (TS 37.324 §5.3.1,
/// #704).
#[cfg(feature = "sdap-dataplane")]
#[derive(Debug, Clone)]
struct SdapDrbRules {
    /// The PDU session the DRB belongs to.
    psi: i32,
    /// The QFIs mapped to the DRB, ascending.
    qfis: std::collections::BTreeSet<u8>,
    /// Whether the DRB is the session's default DRB.
    default_drb: bool,
}

impl RlsTask {
    pub fn new(task_base: UeTaskBase, config: RlsTaskConfig) -> Self {
        let sti = rand::random::<u64>();
        let search_space: Vec<SocketAddr> = config
            .gnb_search_list
            .iter()
            .map(|addr| {
                if addr.port() == 0 {
                    SocketAddr::new(addr.ip(), DEFAULT_RLS_PORT)
                } else {
                    *addr
                }
            })
            .collect();

        let mut cell_search = UeCellSearch::new(sti, search_space);
        cell_search.set_heartbeat_interval(config.heartbeat_interval);
        cell_search.set_heartbeat_threshold(config.heartbeat_threshold);

        let (resolve_tx, resolve_rx) = mpsc::unbounded_channel();
        Self {
            task_base,
            cell_search,
            transport: RlsTransport::new(sti),
            cell_addresses: HashMap::new(),
            srb_senders: HashMap::new(),
            srb_receivers: HashMap::new(),
            serving_cell: None,
            serving_c_rnti: None,
            socket: None,
            config,
            resolved_hosts: HashMap::new(),
            resolving: false,
            resolve_tx,
            resolve_rx,
            #[cfg(test)]
            resolve_hang: false,
            #[cfg(test)]
            resolve_answers: None,
            #[cfg(test)]
            resolve_rounds: 0,
            unknown_sources: UnknownSourceWarner::new(Instant::now()),
            unknown_ack_sources: UnknownSourceWarner::with_what(
                "HeartbeatAck",
                "not in the gNB search list",
                Instant::now(),
            ),
            sti,
            rlc_entities: HashMap::new(),
            #[cfg(feature = "drb-pdcp")]
            pdcp_entities: HashMap::new(),
            drb_to_psi: HashMap::new(),
            session_drb: HashMap::new(),
            held_drb_data: None,
            drb_l2: HashMap::new(),
            #[cfg(feature = "sdap-dataplane")]
            sdap_uplink: HashMap::new(),
            #[cfg(feature = "sdap-dataplane")]
            sdap_rules: HashMap::new(),
            uplink_qos: HashMap::new(),
            uplink_unmatched: 0,
            started_at: std::time::Instant::now(),
            truth_log: None,
            motion_started: false,
            // No pre-compensation until a SIB19 says otherwise (issue #56). A
            // terrestrial UE never leaves this state, which is what keeps every
            // non-NTN scenario timed exactly as it was.
            ntn_precompensation: None,
            last_uplink_timing_offset_us: None,
        }
    }

    pub fn from_ue_config(task_base: UeTaskBase) -> Self {
        // Entries that do not parse are logged rather than dropped in silence.
        // A bad entry used to vanish here, leaving an empty search space and a
        // UE that never finds a cell with nothing in the log to explain why.
        // `parse_gnb_search_entry` is also called from the UE's startup
        // validation, so a malformed list normally fails before reaching this
        // point; the warning covers callers that build a config directly.
        let mut gnb_search_list = Vec::new();
        let mut gnb_search_hosts = Vec::new();
        for entry in &task_base.config.gnb_search_list {
            match parse_gnb_search_entry(entry) {
                Ok(PeerAddr::Literal(addr)) => gnb_search_list.push(addr),
                Ok(host) => gnb_search_hosts.push(host),
                Err(e) => warn!("ignoring gnb_search_list entry {entry:?}: {e}"),
            }
        }
        if gnb_search_list.is_empty()
            && gnb_search_hosts.is_empty()
            && !task_base.config.gnb_search_list.is_empty()
        {
            error!(
                "no usable gNB addresses: all {} gnb_search_list entries were rejected. \
                 The UE cannot find a cell.",
                task_base.config.gnb_search_list.len()
            );
        }
        let config = RlsTaskConfig {
            gnb_search_list,
            gnb_search_hosts,
            ..Default::default()
        };
        // nextgsim#469: the UE binary has already created this file once at
        // start-up, so a path it cannot write fails there; this second open
        // (truncating the still-empty file) can only fail if the path changed
        // in between, and then the UE runs on without a truth log.
        let truth_log = task_base.config.sim_truth_log.as_deref().and_then(|path| {
            crate::sim_truth::SimTruthLog::create(std::path::Path::new(path))
                .map_err(|e| error!("sim_truth_log {path}: cannot open ({e}); no truth lines"))
                .ok()
        });
        let mut task = Self::new(task_base, config);
        task.truth_log = truth_log;
        task
    }

    /// The literal addresses plus the latest resolution of every hostname.
    fn effective_search_space(&self) -> Vec<SocketAddr> {
        let mut space: Vec<SocketAddr> = self
            .config
            .gnb_search_list
            .iter()
            .map(|addr| {
                if addr.port() == 0 {
                    SocketAddr::new(addr.ip(), DEFAULT_RLS_PORT)
                } else {
                    *addr
                }
            })
            .collect();
        for host in &self.config.gnb_search_hosts {
            for addr in self.resolved_hosts.get(host).into_iter().flatten() {
                if !space.contains(addr) {
                    space.push(*addr);
                }
            }
        }
        space
    }

    /// Re-resolve every gNB named by hostname and update the heartbeat search
    /// space if any answer changed (issue #286). A gNB pod that restarts comes
    /// back at a new address; the cell at the old one stops answering and is
    /// lost as usual, and the new one is discovered by the next heartbeat.
    /// Start a round of resolving every `gnb_search_hosts` entry, off the task
    /// loop (#311). The answers arrive through `resolve_rx` and are applied by
    /// [`Self::apply_resolutions`].
    ///
    /// This loop also carries the user plane and the RLS heartbeats; a lookup
    /// against an unreachable DNS server used to stall it for up to 2 s per
    /// hostname every 5 s, which risks a spurious radio link failure. One round
    /// at a time: a round still waiting on DNS is not stacked on.
    fn start_reresolve(&mut self) {
        if self.resolving || self.config.gnb_search_hosts.is_empty() {
            return;
        }
        self.resolving = true;
        let hosts = self.config.gnb_search_hosts.clone();
        // An empty round if the task ends without reporting, so `resolving` is
        // cleared whatever happens to it (#342 review).
        let report =
            nextgsim_common::outcome_guard::OutcomeGuard::new(self.resolve_tx.clone(), Vec::new());
        #[cfg(test)]
        let hang = self.resolve_hang;
        #[cfg(test)]
        let answers = self.resolve_answers.clone();
        #[cfg(test)]
        {
            self.resolve_rounds += 1;
        }
        tokio::spawn(async move {
            #[cfg(test)]
            if hang {
                std::future::pending::<()>().await;
            }
            let mut out = Vec::with_capacity(hosts.len());
            for host in hosts {
                #[cfg(test)]
                let result = match &answers {
                    Some(answers) => answers.get(&host).cloned().ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            format!("{host} has no injected answer"),
                        )
                    }),
                    None => host.resolve().await,
                };
                #[cfg(not(test))]
                let result = host.resolve().await;
                out.push((host, result));
            }
            report.send(out);
        });
    }

    /// Apply one round of resolutions (#286): a changed answer replaces the
    /// host's addresses in the search space; a failed lookup keeps the old one.
    fn apply_resolutions(&mut self, results: HostResolutions) {
        self.resolving = false;
        let mut changed = false;
        for (host, result) in results {
            match result {
                Ok(addrs) => {
                    if self.resolved_hosts.get(&host) != Some(&addrs) {
                        info!("gNB {host} resolves to {addrs:?}");
                        self.resolved_hosts.insert(host, addrs);
                        changed = true;
                    }
                }
                Err(e) => debug!("gNB {host} does not resolve now: {e}"),
            }
        }
        if changed {
            let space = self.effective_search_space();
            self.cell_search.set_search_space(space);
        }
    }

    pub fn cell_count(&self) -> usize {
        self.cell_search.cell_count()
    }
    pub fn serving_cell(&self) -> Option<i32> {
        self.serving_cell
    }

    /// The PDCP entity for one DRB, created on first use (issue #33).
    ///
    /// Only compiled with the `drb-pdcp` feature: interposing a sublayer changes
    /// the live data path, so the default build keeps RLC wired straight to NAS
    /// exactly as before.
    ///
    /// Keyed on `drb_id`, not the PSI: TS 38.323 §5.2 gives every DRB its own entity,
    /// and with `sdap-dataplane` a session has two of them. Sharing one would have the
    /// two bearers share a COUNT, which under `up-security` means two flows ciphered
    /// with the same keystream.
    ///
    /// A new entity takes the DRB's received `pdcp-Config` (TS 38.331
    /// §5.3.5.6.5, #681), or this simulator's defaults when none was received.
    #[cfg(feature = "drb-pdcp")]
    fn pdcp_entity_for(&mut self, drb_id: i32) -> &mut Pdcp {
        let config = self
            .drb_l2
            .get(&drb_id)
            .and_then(|c| c.pdcp)
            .unwrap_or_default();
        self.pdcp_entities
            .entry(drb_id)
            .or_insert_with(|| Pdcp::new(config))
    }

    /// Install (or remove) user-plane security on one DRB (issue #32).
    ///
    /// Applied to the entity for `drb_id`, creating it if the DRB has not carried a
    /// packet yet — the keys arrive from RRC before the first uplink packet does, and
    /// an entity created later with no security would send the first packets in the
    /// clear.
    ///
    /// `drb_id` and not the PSI since issue #44, and the distinction is load-bearing:
    /// `PdcpSecurity::bearer` is the DRB identity minus one (TS 33.501 Annex D.3.1.2),
    /// so installing a binding on a PSI-keyed entity would put the right BEARER on the
    /// wrong bearer's entity and every MAC-I would fail with no other symptom.
    #[cfg(feature = "up-security")]
    fn install_drb_security(&mut self, drb_id: i32, security: Option<nextgsim_pdcp::PdcpSecurity>) {
        let protected = security.is_some();
        self.pdcp_entity_for(drb_id).set_security(security);
        info!(
            "DRB user-plane security {} for DRB {}",
            if protected { "installed" } else { "removed" },
            drb_id
        );
    }

    /// Record the QoS-flow-to-DRB mapping the network signalled for one DRB
    /// (issue #44, TS 37.324 §5.1, §5.3.1): `qfis` are mapped to it, and
    /// `released_qfis` are not any more (#704). The session's uplink binding is
    /// then derived again, see [`Self::rebind_sdap_uplink`]. A non-default DRB is
    /// still noted in [`Self::drb_to_psi`] so its *downlink* SDUs reach NAS under
    /// the right PSI — dropping it there would strand every SDU the gNB sent on the
    /// second bearer.
    #[cfg(feature = "sdap-dataplane")]
    fn install_sdap_mapping(
        &mut self,
        psi: i32,
        drb_id: i32,
        qfis: &[u8],
        released_qfis: &[u8],
        default_drb: bool,
    ) {
        // Both directions need this regardless of which bearer it is: a downlink SDU
        // on the GBR DRB has to be delivered under its session's PSI too.
        self.drb_to_psi.insert(drb_id, psi);

        // TS 37.324 §5.3.1: storing a rule for a QFI replaces the one stored for
        // it, so a QFI mapped here leaves any other DRB of the session (a remap),
        // and a released QFI leaves this one (#704).
        for (other, rules) in self.sdap_rules.iter_mut() {
            if *other != drb_id && rules.psi == psi {
                for qfi in qfis {
                    rules.qfis.remove(qfi);
                }
                // At most one default DRB per session (TS 38.331 SDAP-Config).
                if default_drb {
                    rules.default_drb = false;
                }
            }
        }
        let rules = self
            .sdap_rules
            .entry(drb_id)
            .or_insert_with(|| SdapDrbRules {
                psi,
                qfis: std::collections::BTreeSet::new(),
                default_drb,
            });
        rules.psi = psi;
        rules.default_drb = default_drb;
        rules.qfis.extend(qfis.iter().copied());
        for qfi in released_qfis {
            rules.qfis.remove(qfi);
        }
        self.rebind_sdap_uplink(psi);
    }

    /// The DRB for the uplink of flow `qfi` of session `psi`: the one it is mapped to,
    /// else the session's default DRB, which has the PSI as its identity as long as the
    /// network has mapped nothing.
    #[cfg(feature = "sdap-dataplane")]
    fn drb_of_flow(&self, psi: i32, qfi: u8) -> i32 {
        let drb = |test: &dyn Fn(&SdapDrbRules) -> bool| {
            self.sdap_rules
                .iter()
                .find(|(_, rules)| rules.psi == psi && test(rules))
                .map(|(drb_id, _)| *drb_id)
        };
        drb(&|rules| rules.qfis.contains(&qfi))
            .or_else(|| drb(&|rules| rules.default_drb))
            .or_else(|| self.drb_of_session(psi))
            .unwrap_or(psi)
    }

    /// Forget the mapping rules of released DRBs, `None` for every DRB
    /// (TS 38.331 §5.3.5.6.4, §5.3.5.11; TS 37.324 §5.3.3; #704), and rebind
    /// the uplink of each session that had one.
    #[cfg(feature = "sdap-dataplane")]
    fn release_sdap_rules(&mut self, drb_ids: Option<&[i32]>) {
        let mut sessions: Vec<i32> = Vec::new();
        self.sdap_rules.retain(|drb_id, rules| {
            let released = drb_ids.is_none_or(|ids| ids.contains(drb_id));
            if released {
                sessions.push(rules.psi);
            }
            !released
        });
        sessions.sort_unstable();
        sessions.dedup();
        for psi in sessions {
            self.rebind_sdap_uplink(psi);
        }
    }

    /// Derive where session `psi`'s uplink goes from the stored rules (#44,
    /// #704): its default DRB, stamped with the lowest QFI mapped to it.
    ///
    /// This is used only without QoS rules from NAS (see [`SdapUplinkBinding`]), when
    /// nothing tells which flow a packet belongs to. No binding when the default DRB maps no flow -- the gNB
    /// sends that when the core admitted nothing on the session, and a modify
    /// that releases every flow of the DRB leaves it so (#704): a QFI would have
    /// to be invented, and an invented one, or the released one, names a flow
    /// the network does not map. Uplink then falls back to the pre-SDAP
    /// behaviour for that session (see `handle_data_pdu_delivery`). Before #704
    /// the binding was kept on the released QFI.
    #[cfg(feature = "sdap-dataplane")]
    fn rebind_sdap_uplink(&mut self, psi: i32) {
        let binding = self
            .sdap_rules
            .iter()
            .filter(|(_, rules)| rules.psi == psi && rules.default_drb)
            .find_map(|(drb_id, rules)| {
                rules.qfis.first().map(|&qfi| SdapUplinkBinding {
                    drb_id: *drb_id,
                    qfi,
                })
            });
        match binding {
            Some(binding) => {
                info!(
                    "SDAP: PSI {psi} uplink rides DRB {} as QFI {}",
                    binding.drb_id, binding.qfi
                );
                self.sdap_uplink.insert(psi, binding);
            }
            None => {
                if self.sdap_uplink.remove(&psi).is_some() {
                    warn!(
                        "SDAP: PSI {psi}'s default DRB maps no QoS flow any more; uplink on \
                         this session cannot be stamped with a QFI the network maps"
                    );
                } else {
                    warn!(
                        "SDAP: PSI {psi} has no default DRB with a mapped QoS flow; uplink on \
                         this session cannot be stamped with a QFI the network admitted"
                    );
                }
            }
        }
    }

    /// The PDU session a DRB belongs to (issue #44).
    ///
    /// Falls back to the DRB identity when the bearer has not been recorded, which is
    /// the identity mapping the pre-SDAP path had and the right answer for the DEFAULT
    /// DRB in every case (`allocate_drbs` keeps `default_drb_id == psi.clamp(1, 32)`).
    /// A fallback rather than a drop because losing a received SDU to a bookkeeping gap
    /// would be worse than delivering it to the session it almost certainly belongs to.
    fn psi_for_drb(&self, drb_id: i32) -> i32 {
        self.drb_to_psi.get(&drb_id).copied().unwrap_or(drb_id)
    }

    /// Milliseconds since the task started, for the PDCP timers.
    ///
    /// A monotonic elapsed time rather than a wall clock: the PDCP timers measure
    /// durations, and a wall-clock step would move them.
    #[cfg(feature = "drb-pdcp")]
    fn pdcp_now_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    /// Drop every DRB's L2 entities and DRB-to-session records (#315): no DRB
    /// outlives its RRC connection (TS 38.331 §5.3.11).
    fn release_drbs(&mut self) {
        self.held_drb_data = None;
        let n = self.rlc_entities.len();
        self.rlc_entities.clear();
        #[cfg(feature = "drb-pdcp")]
        self.pdcp_entities.clear();
        self.drb_to_psi.clear();
        self.session_drb.clear();
        self.drb_l2.clear();
        #[cfg(feature = "sdap-dataplane")]
        {
            self.sdap_uplink.clear();
            self.sdap_rules.clear();
        }
        if n > 0 {
            debug!("Released the L2 entities of {n} DRB(s)");
        }
    }

    /// See [`RlsMessage::ResumeDrbs`]. A downlink PDU of a cell that is not the serving
    /// cell any more is discarded by the transport.
    async fn resume_drbs(&mut self) {
        let Some(held) = self.held_drb_data.take() else {
            return;
        };
        for (source, pdu) in held.downlink {
            self.handle_pdu_transmission(source, &pdu).await;
        }
        for (psi, pdu) in held.uplink {
            self.handle_data_pdu_delivery(psi, pdu).await;
        }
    }

    /// See [`RlsMessage::ChangeDrbs`]. A released PDCP entity delivers what it holds
    /// (TS 38.323 §5.1.3).
    async fn change_drbs(&mut self, changes: DrbChanges) {
        for &drb_id in &changes.released {
            #[cfg(feature = "drb-pdcp")]
            if let Some(mut pdcp) = self.pdcp_entities.remove(&drb_id) {
                let held = pdcp.reestablish();
                self.deliver_held_sdus(held.into_iter().map(|sdu| (drb_id, sdu)).collect())
                    .await;
            }
            self.drop_drb(drb_id);
        }
        for &(drb_id, psi) in &changes.established {
            // Of a packet that came before the DRB
            self.drop_drb(drb_id);
            self.drb_to_psi.insert(drb_id, psi);
            self.session_drb.entry(psi).or_insert(drb_id);
        }
        debug!("DRBs changed: {changes:?}");
    }

    /// Drop the L2 entities of one DRB, with its keys, its configuration and its record.
    fn drop_drb(&mut self, drb_id: i32) {
        self.rlc_entities.remove(&drb_id);
        #[cfg(feature = "drb-pdcp")]
        self.pdcp_entities.remove(&drb_id);
        self.drb_l2.remove(&drb_id);
        self.drb_to_psi.remove(&drb_id);
        self.session_drb.retain(|_, drb| *drb != drb_id);
    }

    /// The DRB that carries the uplink of session `psi` without a QoS flow to DRB
    /// mapping. A session for which the network has set up none has the DRB of its own
    /// number, unless that is another session's: then `None`.
    fn drb_of_session(&self, psi: i32) -> Option<i32> {
        if let Some(drb_id) = self.session_drb.get(&psi) {
            return Some(*drb_id);
        }
        let own = self.drb_to_psi.get(&psi).is_none_or(|other| *other == psi);
        own.then_some(psi)
    }

    /// Re-establish every DRB (#315) after a handover: RLC entities are dropped
    /// (re-created on next use, which is RLC re-establishment for UM, TS 38.322
    /// §5.1.2, from the DRB's stored configuration, #681), PDCP entities
    /// re-established in place so their keys stay (TS 38.323 §5.1.2), and the
    /// SDUs the PDCP reception buffers held are delivered.
    async fn reestablish_drbs(&mut self) {
        if let Some(held) = &mut self.held_drb_data {
            // Of the entities that end here
            held.downlink.clear();
        }
        self.rlc_entities.clear();
        #[cfg(feature = "drb-pdcp")]
        {
            let mut delivered = Vec::new();
            for (drb_id, pdcp) in &mut self.pdcp_entities {
                for sdu in pdcp.reestablish() {
                    delivered.push((*drb_id, sdu));
                }
            }
            self.deliver_held_sdus(delivered).await;
        }
        debug!("DRB L2 entities re-established (reconfiguration with sync)");
    }

    /// Returns the RLC entity for one radio bearer, creating it on first use from
    /// the DRB's received `rlc-Config` (TS 38.331 §5.3.5.5.4, #681).
    ///
    /// One entity per bearer (TS 38.322 §4.2.1), so each DRB has its own
    /// sequence-number space and reassembly buffer. Keyed on `drb_id` since issue #44:
    /// keying on the PSI interleaved a session's two DRBs into one SN counter while
    /// the gNB demultiplexed them into per-bearer entities each expecting a contiguous
    /// sequence, so a second bearer corrupted both rather than failing cleanly.
    ///
    /// `psi` comes along even though it is not the key, for two reasons. A DRB
    /// whose `rlc-Config` the UE has not received (a gNB that sent none) takes
    /// UM SN12, or AM when its session is listed in `rlc_am_psis`, which is
    /// configured per PDU session; and a received SDU has to be handed to NAS
    /// under its session, so [`Self::drb_to_psi`] is recorded here, the one place
    /// every bearer passes through.
    ///
    /// The received configuration wins over `rlc_am_psis`: the gNB built its own
    /// entity from what it sent, so that is the entity this one has to match.
    fn rlc_entity_for(&mut self, drb_id: i32, psi: i32) -> &mut RlcEntity {
        let bearer = self
            .drb_l2
            .get(&drb_id)
            .and_then(|c| c.rlc)
            .unwrap_or_else(|| {
                RlcBearer::unconfigured(self.task_base.config.rlc_am_psis.contains(&(psi as u8)))
            });
        self.drb_to_psi.insert(drb_id, psi);
        self.rlc_entities
            .entry(drb_id)
            .or_insert_with(|| bearer.new_entity())
    }

    /// Configure one DRB's L2 entities from what the network sent for it
    /// (TS 38.331 §5.3.5.6.5, §5.3.5.5.4, #681).
    ///
    /// The configuration is stored, and an entity not yet created is built from
    /// it. An RLC entity that exists is reconfigured in place (its timers and AM
    /// parameters), or dropped when the mode or SN length changed, so the next use
    /// creates the entity the configuration names: an entity of the wrong mode
    /// would parse every PDU of its peer with the wrong header. A PDCP entity
    /// that exists keeps running as it is (a warning names the difference): the
    /// network does not change a running DRB's PDCP configuration in this
    /// simulator, and replacing the entity would restart its COUNT.
    fn configure_drb_l2(
        &mut self,
        drb_id: i32,
        pdcp: Option<ReceivedPdcpConfig>,
        rlc: Option<ReceivedRlcConfig>,
        logical_channel: Option<ReceivedLogicalChannelConfig>,
    ) {
        let stored = self.drb_l2.entry(drb_id).or_default();
        if let Some(received) = pdcp {
            let config = received.apply_to(stored.pdcp.unwrap_or_default());
            stored.pdcp = Some(config);
            debug!("DRB {drb_id}: PDCP configured: {config:?}");
            #[cfg(feature = "drb-pdcp")]
            if let Some(entity) = self.pdcp_entities.get(&drb_id) {
                if *entity.config() != config {
                    warn!(
                        "DRB {drb_id}: the running PDCP entity keeps {:?}; the received \
                         {config:?} applies when the entity is next created",
                        entity.config()
                    );
                }
            }
        }
        if let Some(received) = rlc {
            let mode = RlcMode::from(received.mode);
            // `sn-FieldLength` is mandatory at RLC bearer setup and may be left out
            // of a modification, which keeps the length in force.
            let in_force = stored.rlc;
            let sn_size = received
                .sn_size
                .or(in_force.map(|b| b.sn_size))
                .unwrap_or(UNCONFIGURED_DRB_SN_SIZE);
            if !sn_size_valid_for(mode, sn_size) {
                warn!(
                    "DRB {drb_id}: an {sn_size:?} SN is not valid for {mode:?} \
                     (TS 38.322 §6.2.3.3); the RLC configuration is not applied"
                );
            } else {
                let bearer = RlcBearer {
                    mode,
                    sn_size,
                    parameters: received.parameters,
                };
                stored.rlc = Some(bearer);
                debug!("DRB {drb_id}: RLC configured: {bearer:?}");
                // The entity in force was built from `in_force`, or unconfigured.
                let built_sn = in_force.map_or(UNCONFIGURED_DRB_SN_SIZE, |b| b.sn_size);
                if let Some(entity) = self.rlc_entities.get_mut(&drb_id) {
                    if entity.mode != mode || built_sn != sn_size {
                        self.rlc_entities.remove(&drb_id);
                        debug!(
                            "DRB {drb_id}: RLC entity dropped for the new mode or SN length; \
                             the next use creates it"
                        );
                    } else {
                        bearer.apply_to(entity);
                    }
                }
            }
        }
        // Recorded, not applied: RLS stands in for the MAC, so there is no logical
        // channel prioritisation for these to drive.
        if let Some(lch) = logical_channel {
            debug!(
                "DRB {drb_id}: logical channel priority {}, prioritisedBitRate {:?} kBps, \
                 bucketSizeDuration {} ms, group {:?} (not applied: no MAC)",
                lch.priority,
                lch.prioritised_bit_rate_kbps,
                lch.bucket_size_duration_ms,
                lch.logical_channel_group
            );
        }
    }

    /// Drive every PDCP entity's `t-Reordering` and deliver whatever expires
    /// (TS 38.323 §5.2.2.2, issue #33).
    ///
    /// Needed because the timer is otherwise only evaluated when a PDU arrives, so
    /// a gap at the END of a flow would hold the SDUs behind it indefinitely -- the
    /// very case reordering exists to bound.
    #[cfg(feature = "drb-pdcp")]
    async fn poll_pdcp_timers(&mut self) {
        let now_ms = self.pdcp_now_ms();
        // `(drb_id, sdu)`: the entity map is keyed by DRB identity since issue #44,
        // and the PSI the SDU is delivered under is resolved from it below.
        let mut delivered: Vec<(i32, Vec<u8>)> = Vec::new();
        for (drb_id, pdcp) in &mut self.pdcp_entities {
            for sdu in pdcp.poll_t_reordering(now_ms) {
                delivered.push((*drb_id, sdu));
            }
        }
        self.deliver_held_sdus(delivered).await;
    }

    /// Deliver downlink SDUs a PDCP entity held (t-Reordering expiry, or a
    /// re-establishment, #315) to NAS under their session, stripping SDAP.
    #[cfg(feature = "drb-pdcp")]
    async fn deliver_held_sdus(&mut self, delivered: Vec<(i32, Vec<u8>)>) {
        for (drb_id, sdu) in delivered {
            debug!(
                "PDCP t-Reordering released an SDU: drb_id={drb_id}, len={}",
                sdu.len()
            );
            // This is the SAME downlink SDU `handle_pdu_transmission` would have
            // forwarded had t-Reordering not held it, so it owes the same SDAP strip
            // (issue #44). Missing it here is the subtle half: only SDUs that arrived
            // out of order take this path, so the header octet would leak into NAS for
            // exactly the packets a reordering bug is hardest to attribute to.
            #[cfg(feature = "sdap-dataplane")]
            let sdu = match nextgsim_pdcp::sdap::decode_dl_pdu(&sdu) {
                Ok((header, payload)) => {
                    debug!(
                        "SDAP DL (reordered): drb_id={drb_id}, qfi={}, rqi={}, rdi={}",
                        header.qfi, header.rqi, header.rdi
                    );
                    payload.to_vec()
                }
                Err(e) => {
                    warn!("Dropped a reordered downlink SDU with an undecodable SDAP header: {e}");
                    continue;
                }
            };
            // NAS is per session, so the DRB the SDU was reordered on has to be
            // resolved back to its PSI: `UplinkDataDelivery` is keyed by PSI, and a DRB
            // identity here would attribute the packet to the wrong session once the
            // two differ.
            let _ = self
                .task_base
                .nas_tx
                .send(NasMessage::UplinkDataDelivery {
                    psi: self.psi_for_drb(drb_id),
                    data: OctetString::from_slice(&sdu),
                })
                .await;
        }
    }

    /// Sends one RLC PDU (data or STATUS) to the serving cell.
    ///
    /// `drb_id` goes on the wire in `payload`, which is what the gNB demultiplexes its
    /// own per-bearer entities on — so this is the field that has to name the DRB and
    /// not the session, or the two ends key their entity maps differently.
    async fn send_rlc_pdu(&mut self, drb_id: i32, pdu: Vec<u8>) {
        let Some(dest) = self
            .serving_cell
            .and_then(|id| self.cell_addresses.get(&id).copied())
        else {
            warn!("Cannot send RLC PDU for drb_id={}: no serving cell", drb_id);
            return;
        };
        let transmission = self
            .transport
            .create_data_transmission(drb_id as u32, Bytes::from(pdu));
        self.send_rls_message(dest, &RlsProtocolMessage::PduTransmission(transmission))
            .await;
    }

    /// Sends what an AM bearer has to send after a PDU from its peer: the STATUS
    /// report it owes, if one is due (TS 38.322 §5.3.4), and, when that PDU was a
    /// STATUS report, the SDUs it NACKed and the ones it opened the transmitting
    /// window for (§5.3.2, §5.2.3.1.1, #919). A no-op for a UM bearer, which has
    /// no STATUS PDU and sends all it has at once.
    async fn send_pending_am_pdus(&mut self, drb_id: i32) {
        let Some(rlc) = self.rlc_entities.get_mut(&drb_id) else {
            return;
        };
        let mut pdus: Vec<Vec<u8>> = rlc.build_status_pdu().into_iter().collect();
        pdus.extend(std::iter::from_fn(|| rlc.build_pdu(MAC_GRANT_BYTES)));
        for pdu in pdus {
            self.send_rlc_pdu(drb_id, pdu).await;
        }
    }

    /// Drives `t-Reassembly` on every RLC entity (TS 38.322 §5.2.2.2.4), so a
    /// partially received SDU whose missing segment never arrives is discarded
    /// instead of occupying the reassembly buffer forever.
    ///
    /// Also tells RRC when an SDU of an AM bearer reached `maxRetxThreshold` (§5.3.2,
    /// #921): once, however many SDUs and bearers did.
    async fn poll_rlc_timers(&mut self) {
        let now = Instant::now();
        // `(drb_id, pdu)`: the entity map is keyed by DRB identity since issue #44, and
        // a re-offered PDU has to go back out on the bearer it came from -- a PSI here
        // would put a retransmission on the wrong DRB when a session has two.
        let mut outbound: Vec<(i32, Vec<u8>)> = Vec::new();
        let mut failed = false;
        for (drb_id, rlc) in &mut self.rlc_entities {
            if rlc.poll_timers(now) {
                debug!(
                    "RLC timer expired: drb_id={}, rx_next_reassembly={}",
                    drb_id,
                    rlc.rx_next_reassembly()
                );
            }
            if let Some(status) = rlc.build_status_pdu() {
                outbound.push((*drb_id, status));
            }
            while let Some(retx) = rlc.build_pdu(MAC_GRANT_BYTES) {
                outbound.push((*drb_id, retx));
            }
            while let Some(sn) = rlc.take_max_retx_reached() {
                warn!("DRB {drb_id}: RLC SDU {sn} is not acknowledged after the last repetition");
                failed = true;
            }
        }
        for (drb_id, pdu) in outbound {
            self.send_rlc_pdu(drb_id, pdu).await;
        }
        if failed {
            let _ = self
                .task_base
                .rrc_tx
                .send(RrcMessage::RadioLinkFailure {
                    cause: RlfCause::MaxRetransmissions,
                })
                .await;
        }
    }

    async fn init_socket(&mut self) -> Result<(), std::io::Error> {
        let bind_addr = self
            .config
            .bind_address
            .unwrap_or_else(|| "0.0.0.0:0".parse().expect("value expected"));
        let socket = UdpSocket::bind(bind_addr).await?;
        info!("RLS task bound to {}", socket.local_addr()?);
        self.socket = Some(Arc::new(socket));
        Ok(())
    }

    async fn send_heartbeats(&mut self) {
        // Paced solely by `heartbeat_timer` (1 s tokio interval). The previous
        // `should_send_heartbeats()` wall-clock gate double-rate-limited against
        // that timer: under scheduling jitter (e.g. the registration RRC burst) a
        // tick could land <1 s after the last send, get gated out, and push the
        // next heartbeat ~2 s out — exceeding the 2 s cell-lost threshold and
        // spuriously dropping the serving cell (SignalLostToConnectedCell) right
        // after registration, before the PDU session could complete.
        // The UE's simulated position now (#324): its configured start, moved
        // along `sim_movement` if one is set. Each gNB derives this UE's received
        // level from it, so a moving UE's measurements change and a handover can
        // be driven. Carried in every heartbeat.
        // #462: or along `sim_route`, a route through waypoints.
        let elapsed = self.started_at.elapsed();
        let pos = self.motion_position(elapsed);
        // Between waypoints it goes out to the millimetre: rounded to whole
        // metres it gave every sensing report of a second the same error, which
        // a tracker cannot tell from motion (nextgcore#2582).
        self.cell_search.set_position_m(pos);
        self.cell_search
            .set_velocity_mps(self.task_base.config.sim_velocity_mps_at(elapsed));
        // How far the UE is from a satellite cell (#1066).
        self.cell_search
            .set_globe_m(self.task_base.whereabouts.position_m());
        // nextgsim#469: the truth a sensing demo scores against, once per
        // round, whatever the number of cells this round reaches.
        if let Some(log) = self.truth_log.as_mut() {
            log.record(crate::sim_truth::unix_ms(std::time::SystemTime::now()), pos);
        }
        for (addr, heartbeat) in self.cell_search.create_heartbeats() {
            self.send_rls_message(addr, &RlsProtocolMessage::Heartbeat(heartbeat))
                .await;
        }
    }

    /// Tell the gNBs that the UE's velocity changed (nextgsim#825): it took off,
    /// turned or stopped. Without this a sensing gNB moves the UE on at its old
    /// velocity until the next heartbeat, up to a second, and then corrects
    /// metres in one step. Returns when it was sent, after start-up.
    ///
    /// The truth log gets the same line, so the truth between two lines is a
    /// straight one.
    async fn send_motion_update(&mut self) -> Duration {
        let elapsed = self.started_at.elapsed();
        let cfg = &self.task_base.config;
        let pos = cfg.sim_position_m_at(elapsed);
        self.cell_search.set_position_m(pos);
        self.cell_search
            .set_velocity_mps(cfg.sim_velocity_mps_at(elapsed));
        if let Some(log) = self.truth_log.as_mut() {
            log.record(crate::sim_truth::unix_ms(std::time::SystemTime::now()), pos);
        }
        for (addr, update) in self.cell_search.create_motion_updates() {
            self.send_rls_message(addr, &RlsProtocolMessage::Heartbeat(update))
                .await;
        }
        elapsed
    }

    /// The UE's simulated position `elapsed` after start-up (#324, #462), and the
    /// one-time `Simulated motion started` line when its route or movement first
    /// leaves `sim_position`. That line is what the D440A M0 harness orders the
    /// CM-IDLE release against, so a slow run cannot let the UE start moving while
    /// still connected and pass for the wrong reason.
    fn motion_position(&mut self, elapsed: std::time::Duration) -> [f64; 3] {
        let cfg = &self.task_base.config;
        if !self.motion_started && cfg.sim_motion_started(elapsed) {
            self.motion_started = true;
            let kind = if cfg.sim_route.is_some() {
                "sim_route"
            } else {
                "sim_movement"
            };
            info!(
                "Simulated motion started: {kind} from ({}, {}, {}) at {:.1} s after start-up",
                cfg.sim_position.x,
                cfg.sim_position.y,
                cfg.sim_position.z,
                elapsed.as_secs_f64()
            );
        }
        cfg.sim_position_m_at(elapsed)
    }

    /// A cell stopped answering heartbeats. Losing the serving cell is a radio
    /// link failure (TS 38.331 §5.3.10.3). Every lost cell, serving or not, is
    /// then reported to RRC as gone, so its cell selector stops offering it
    /// (issue #264). It used to hear only the RLF, so the dead cell stayed
    /// selectable forever.
    ///
    /// The RLF goes first: RRC handles it with the failed cell still as its
    /// serving cell, which the re-establishment request names.
    async fn on_cell_lost(&mut self, cell_id: u32) {
        info!("Cell lost: cell_id={}", cell_id);
        let cell_id = cell_id as i32;
        self.cell_addresses.remove(&cell_id);
        self.srb_senders.remove(&cell_id);
        self.srb_receivers.remove(&cell_id);
        if self.serving_cell == Some(cell_id) {
            self.serving_cell = None;
            self.transport.clear_serving_endpoint();
            // The serving gNB may have restarted at a new address (#286).
            self.start_reresolve();
            let _ = self
                .task_base
                .rrc_tx
                .send(RrcMessage::RadioLinkFailure {
                    cause: RlfCause::SignalLostToConnectedCell,
                })
                .await;
        }
        let _ = self
            .task_base
            .rrc_tx
            .send(RrcMessage::SignalChanged {
                cell_id,
                dbm: CELL_SIGNAL_LOST_DBM,
            })
            .await;
    }

    async fn check_lost_cells(&mut self) {
        for event in self.cell_search.check_lost_cells() {
            if let CellSearchEvent::CellLost { cell_id } = event {
                self.on_cell_lost(cell_id).await;
            }
        }
    }

    async fn send_pending_acks(&mut self) {
        for (endpoint_id, ack) in self.transport.create_pending_acks() {
            if let Some(&addr) = self.cell_addresses.get(&(endpoint_id as i32)) {
                self.send_rls_message(addr, &RlsProtocolMessage::PduTransmissionAck(ack))
                    .await;
            }
        }
    }

    async fn check_expired_pdus(&mut self) {
        for event in self.transport.check_expired_pdus() {
            if let TransportEvent::TransmissionFailure { pdus } = event {
                warn!("Transmission failure: {} PDUs expired", pdus.len());
            }
        }
    }

    async fn send_rls_message(&self, dest: SocketAddr, msg: &RlsProtocolMessage) {
        if let Some(socket) = &self.socket {
            if let Err(e) = socket.send_to(&codec::encode(msg), dest).await {
                error!("Failed to send RLS message to {}: {}", dest, e);
            }
        }
    }

    /// The NTN pre-compensation in force, or `None` on a terrestrial cell.
    ///
    /// Exposed so a test can assert the value that was **applied** to the uplink
    /// rather than a log line claiming it was (issue #56, criterion 5).
    pub fn ntn_precompensation_applied(&self) -> Option<NtnUplinkPrecompensation> {
        self.ntn_precompensation
    }

    /// The uplink transmit timing of the last uplink this task sent, in
    /// microseconds relative to the downlink frame boundary it is referenced to
    /// (issue #56).
    ///
    /// Negative under an NTN timing advance, because the UE transmits `T_TA`
    /// microseconds EARLIER than the downlink frame boundary so its signal arrives
    /// at the uplink time synchronisation reference point frame aligned
    /// (TS 38.300 §16.14.2.1). Exactly `0.0` on a terrestrial cell.
    ///
    /// `None` until the task has sent an uplink, so a test cannot mistake "not yet
    /// transmitted" for "transmitted with no advance".
    pub fn last_uplink_timing_offset_us(&self) -> Option<f64> {
        self.last_uplink_timing_offset_us
    }

    /// Applies the NTN uplink pre-compensation to the transmission about to go out,
    /// and returns the transmit timing offset it produced
    /// (TS 38.300 §16.14.2.2, issue #56).
    ///
    /// **This is the read site criterion 2 asks for.** Every uplink RLS transmission
    /// calls it, so `self.ntn_precompensation` is consulted on the transmit path
    /// rather than merely stored.
    ///
    /// # What "applying" means on this simulated air interface
    ///
    /// A timing advance is a shift of the UE's uplink frame timing: the UE transmits
    /// `T_TA` earlier than the downlink frame boundary it synchronised to, so that
    /// after the propagation delay its signal is frame aligned at the reference point
    /// (§16.14.2.1). The quantity that IS the timing advance is therefore the uplink
    /// transmit instant relative to that boundary, and that is what this computes and
    /// records — it is observable, it is derived from the ephemeris, and a receiver
    /// with a slot grid would see it directly.
    ///
    /// It does not make the datagram leave earlier: the gNB holds it for the way to the
    /// satellite (#1066), and there is no slot grid for which it could be late.
    ///
    /// The Doppler pre-compensation is applied to the transmitter's carrier
    /// (`doppler_hz`), which likewise has no byte on a wire that carries no carrier.
    /// Both applied values are readable via [`Self::ntn_precompensation_applied`] and
    /// [`Self::last_uplink_timing_offset_us`], which is what the end-to-end test
    /// asserts rather than a log line.
    fn apply_ntn_uplink_timing(&mut self) -> f64 {
        let offset_us = match self.ntn_precompensation {
            // Negated: an ADVANCE moves the transmission earlier than the reference
            // boundary, so the offset is negative. A positive number here would be a
            // delay, which is the opposite pre-compensation.
            Some(pre) => -pre.ta_us,
            // A terrestrial UE transmits on the boundary: no NTN advance to apply.
            None => 0.0,
        };
        self.last_uplink_timing_offset_us = Some(offset_us);
        offset_us
    }

    async fn handle_receive_rls_message(&mut self, data: &[u8], source: SocketAddr) {
        match codec::decode(&Bytes::copy_from_slice(data)) {
            Ok(msg) => self.process_rls_message(msg, source).await,
            Err(e) => warn!("Failed to decode RLS message from {}: {}", source, e),
        }
    }

    async fn process_rls_message(&mut self, msg: RlsProtocolMessage, source: SocketAddr) {
        match msg {
            RlsProtocolMessage::HeartbeatAck(ack) => self.handle_heartbeat_ack(source, &ack).await,
            RlsProtocolMessage::PduTransmission(pdu) => {
                self.handle_pdu_transmission(source, &pdu).await
            }
            RlsProtocolMessage::PduTransmissionAck(ack) => {
                self.transport.process_pdu_ack(&ack);
                for sender in self.srb_senders.values_mut() {
                    sender.acknowledge(&ack.pdu_ids);
                }
            }
            RlsProtocolMessage::Heartbeat(_) => debug!("Ignoring heartbeat from {}", source),
        }
    }

    /// A numbered DL-DCCH message (#925): acknowledged at once, and handed to RRC
    /// with those that waited for it.
    async fn receive_srb_message(
        &mut self,
        cell_id: i32,
        source: SocketAddr,
        at: SrbSequence,
        channel: RrcChannel,
        pdu: &nextgsim_rls::RlsPduTransmission,
    ) {
        let message = (channel, OctetString::from_slice(&pdu.pdu));
        let receiver = self.srb_receivers.entry(cell_id).or_default();
        let SrbReceived::Accepted(messages) = receiver.receive(at, message) else {
            warn!("Too many DCCH messages wait for an earlier one; the last one is not kept");
            return;
        };
        let ack = nextgsim_rls::RlsPduTransmissionAck::with_pdu_ids(self.sti, vec![pdu.pdu_id]);
        self.send_rls_message(source, &RlsProtocolMessage::PduTransmissionAck(ack))
            .await;
        for (channel, pdu) in messages {
            let _ = self
                .task_base
                .rrc_tx
                .send(RrcMessage::DownlinkRrcDelivery {
                    cell_id,
                    channel,
                    pdu,
                })
                .await;
        }
    }

    /// Repeats the UL-DCCH messages that are not acknowledged in time (#925).
    /// When the serving cell does not acknowledge any more, that is a radio link
    /// failure (TS 38.331 §5.3.10.3).
    async fn poll_srb_senders(&mut self) {
        let now = Instant::now();
        let mut repeat = Vec::new();
        let mut failed = false;
        // The timing advance is the round trip to a satellite cell (#1066).
        let round_trip = self.ntn_precompensation.map_or(Duration::ZERO, |ntn| {
            Duration::from_secs_f64((ntn.ta_us / 1e6).clamp(0.0, 1.0))
        });
        for (cell_id, sender) in &mut self.srb_senders {
            match sender.poll(now, round_trip) {
                SrbPoll::Repeat(messages) => {
                    if let Some(&dest) = self.cell_addresses.get(cell_id) {
                        repeat.extend(messages.into_iter().map(|m| (dest, m)));
                    }
                }
                SrbPoll::Failed(lost) => {
                    warn!("Cell {cell_id} acknowledges no UL-DCCH message; {lost} given up");
                    failed |= self.serving_cell == Some(*cell_id);
                }
            }
        }
        for (dest, message) in repeat {
            debug!("UL-DCCH message {} sent again", message.pdu_id);
            self.send_rls_message(dest, &RlsProtocolMessage::PduTransmission(message))
                .await;
        }
        if failed {
            let _ = self
                .task_base
                .rrc_tx
                .send(RrcMessage::RadioLinkFailure {
                    cause: RlfCause::MaxRetransmissions,
                })
                .await;
        }
    }

    async fn handle_heartbeat_ack(
        &mut self,
        source: SocketAddr,
        ack: &nextgsim_rls::RlsHeartbeatAck,
    ) {
        // #345: only an address this UE searches may be a cell. Warned once per
        // source with bounded memory, like PDUs from unknown sources (#314).
        if !self.cell_search.admits(&source) {
            self.unknown_ack_sources.on_pdu(source, Instant::now());
            return;
        }
        for event in self.cell_search.process_heartbeat_ack(ack.sti, source, ack) {
            match event {
                CellSearchEvent::CellDiscovered {
                    cell_id,
                    sti: _,
                    dbm,
                } => {
                    info!("Cell discovered: cell_id={}, dbm={}", cell_id, dbm);
                    self.cell_addresses.insert(cell_id as i32, source);
                    let _ = self
                        .task_base
                        .rrc_tx
                        .send(RrcMessage::SignalChanged {
                            cell_id: cell_id as i32,
                            dbm,
                        })
                        .await;
                }
                CellSearchEvent::SignalChanged {
                    cell_id,
                    old_dbm: _,
                    new_dbm,
                } => {
                    let _ = self
                        .task_base
                        .rrc_tx
                        .send(RrcMessage::SignalChanged {
                            cell_id: cell_id as i32,
                            dbm: new_dbm,
                        })
                        .await;
                }
                CellSearchEvent::CellLost { cell_id } => {
                    self.on_cell_lost(cell_id).await;
                }
            }
        }
    }

    async fn handle_pdu_transmission(
        &mut self,
        source: SocketAddr,
        pdu: &nextgsim_rls::RlsPduTransmission,
    ) {
        let cell_id = match self
            .cell_addresses
            .iter()
            .find(|(_, addr)| **addr == source)
            .map(|(id, _)| *id)
        {
            Some(id) => id,
            None => {
                // Expected while two gNB incarnations share an STI (a pod
                // restart's overlap, #292): the one not adopted as a cell still
                // broadcasts to this UE. Warned once per source, not per PDU, and
                // with bounded memory: anything that can reach the RLS port can
                // vary its source address (#314).
                self.unknown_sources.on_pdu(source, Instant::now());
                return;
            }
        };

        if let (Some(at), Some(channel)) = (pdu.srb, RrcChannel::from_u32(pdu.payload)) {
            self.receive_srb_message(cell_id, source, at, channel, pdu)
                .await;
            return;
        }

        if let Some(held) = self.held_drb_data.as_mut() {
            if pdu.pdu_type == nextgsim_rls::PduType::Data {
                if held.downlink.len() < HELD_DRB_PACKETS {
                    held.downlink.push_back((source, pdu.clone()));
                } else {
                    debug!("DRBs change: too much waits; downlink PDU dropped");
                }
                return;
            }
        }

        // Set when an AM bearer received data and may owe a STATUS report; the
        // send happens after the loop so the entity borrow is released first. Names the
        // DRB since issue #44, because that is what `send_pending_am_pdus` keys and what
        // a STATUS report has to go back out on.
        let mut pending_status_drb: Option<i32> = None;

        // Collect events first so the transport borrow is released before we
        // mutate self.rlc_entities below.
        let events: Vec<TransportEvent> =
            self.transport.process_pdu_transmission(cell_id as u32, pdu);

        for event in events {
            match event {
                TransportEvent::RrcReceived { channel, data, .. } => {
                    let pdu = OctetString::from_slice(&data);
                    let _ = self
                        .task_base
                        .rrc_tx
                        .send(RrcMessage::DownlinkRrcDelivery {
                            cell_id,
                            channel,
                            pdu,
                        })
                        .await;
                }
                // `psi` here is `msg.payload` off the wire, which the gNB sets to the
                // DRB identity (see its `send_rlc_pdu`) — so it is bound as `drb_id`.
                // Without `sdap-dataplane` that number IS the PSI, which is what this
                // field meant before issue #44.
                TransportEvent::DataReceived { psi: drb_id, data } => {
                    // Feed the received RLC PDU into the per-bearer entity and
                    // forward any fully-reassembled SDUs up to NAS.
                    // Collect reassembled SDUs first so the mutable borrow on
                    // self.rlc_entities is released before the async send.
                    let drb_id = drb_id as i32;
                    // The session the bearer belongs to, which is what NAS needs: the
                    // delivery is per session and the radio bearer is not. Resolved
                    // rather than derived -- see `psi_for_drb`.
                    let psi = self.psi_for_drb(drb_id);
                    trace!(
                        "Downlink data (RLC): drb_id={}, psi={}, len={}",
                        drb_id,
                        psi,
                        data.len()
                    );
                    let reassembled = {
                        let rlc = self.rlc_entity_for(drb_id, psi);
                        rlc.receive_pdu(&data);
                        let mut sdus = Vec::new();
                        while let Some(sdu) = rlc.poll_reassembled() {
                            sdus.push(sdu);
                        }
                        sdus
                    };
                    // An AM bearer answers a poll (or a detected gap) with a
                    // STATUS report (TS 38.322 §5.3.4); without it the gNB's ARQ
                    // never learns anything and re-polls forever.
                    pending_status_drb = Some(drb_id);

                    // PDCP receive (issue #33): what RLC reassembled is a PDCP
                    // PDU, so it goes through the reordering entity and only
                    // in-order SDUs reach NAS. Without the feature the reassembled
                    // bytes go straight up, as before.
                    #[cfg(feature = "drb-pdcp")]
                    let to_nas: Vec<Vec<u8>> = {
                        let now_ms = self.pdcp_now_ms();
                        let pdcp = self.pdcp_entity_for(drb_id);
                        let mut delivered = Vec::new();
                        for sdu in reassembled {
                            match pdcp.receive_pdu(&sdu, now_ms) {
                                Ok(sdus) => delivered.extend(sdus),
                                Err(e) => {
                                    debug!("PDCP discarded a downlink PDU on DRB {drb_id}: {e:?}")
                                }
                            }
                        }
                        delivered.extend(pdcp.poll_t_reordering(now_ms));
                        delivered
                    };
                    #[cfg(not(feature = "drb-pdcp"))]
                    let to_nas: Vec<Vec<u8>> = reassembled;

                    for sdu in to_nas {
                        // SDAP receive (TS 37.324 §5.2.2, issue #44): the gNB prepends a
                        // one-octet DL header, and it MUST come off here. NAS writes what
                        // it is handed to the TUN verbatim, so leaving the octet on would
                        // deliver an IP packet whose first byte is an SDAP header -- a
                        // corrupt version/IHL nibble, which the kernel drops silently
                        // rather than reporting. Stripped AFTER PDCP because SDAP is
                        // above it (TS 37.324 §4.2): the header is inside what PDCP
                        // protected, so it is only in the clear once PDCP is done.
                        #[cfg(feature = "sdap-dataplane")]
                        let sdu = match nextgsim_pdcp::sdap::decode_dl_pdu(&sdu) {
                            Ok((header, payload)) => {
                                // The QFI, RQI and RDI are logged and not acted on. The
                                // QFI does not re-route anything -- the DRB already
                                // reached the right entities and the PSI names the
                                // session -- and reflective QoS (RQI, TS 23.501
                                // §5.7.5.3) would have the UE derive an uplink packet
                                // filter from the downlink flow, which needs the URSP
                                // machinery this UE does not have. RDI asks for the
                                // reflective QoS-flow-to-DRB mapping of TS 37.324
                                // §5.3.2, which this UE does not implement either: its
                                // uplink mapping comes from RRC only (#729). Logging
                                // them is honest; silently ignoring them would not be.
                                debug!(
                                    "SDAP DL: drb_id={drb_id}, psi={psi}, qfi={}, rqi={}, rdi={}",
                                    header.qfi, header.rqi, header.rdi
                                );
                                payload.to_vec()
                            }
                            Err(e) => {
                                // Only an empty SDU fails to decode: every octet is a
                                // downlink header, and there is no downlink Control PDU
                                // (TS 37.324 §6.2.3, #729). DISCARDED rather than
                                // delivered, because there is nothing to deliver.
                                warn!(
                                    "Dropped a downlink SDU with an undecodable SDAP header on \
                                     DRB {drb_id}: {e}"
                                );
                                continue;
                            }
                        };

                        trace!(
                            "DRB SDU for NAS: drb_id={}, psi={}, len={}",
                            drb_id,
                            psi,
                            sdu.len()
                        );
                        let octet = OctetString::from_slice(&sdu);
                        let _ = self
                            .task_base
                            .nas_tx
                            .send(NasMessage::UplinkDataDelivery { psi, data: octet })
                            .await;
                    }
                }
                TransportEvent::TransmissionFailure { pdus } => {
                    warn!("Transmission failure: {} PDUs", pdus.len())
                }
                TransportEvent::RadioLinkFailure { cause } => {
                    let rlf_cause = match cause {
                        nextgsim_rls::RlfCause::PduIdExists => RlfCause::PduIdExists,
                        nextgsim_rls::RlfCause::PduIdFull => RlfCause::PduIdFull,
                        nextgsim_rls::RlfCause::SignalLostToConnectedCell => {
                            RlfCause::SignalLostToConnectedCell
                        }
                    };
                    let _ = self
                        .task_base
                        .rrc_tx
                        .send(RrcMessage::RadioLinkFailure { cause: rlf_cause })
                        .await;
                }
            }
        }

        if let Some(drb_id) = pending_status_drb {
            self.send_pending_am_pdus(drb_id).await;
        }
    }

    fn handle_assign_current_cell(&mut self, cell_id: i32) {
        if self.cell_search.get_cell(cell_id as u32).is_some() {
            info!("Assigning serving cell: cell_id={}", cell_id);
            // SRB1 of the cell that is left is gone, with what it had not delivered
            for (cell, sender) in &mut self.srb_senders {
                if *cell != cell_id {
                    sender.discard();
                }
            }
            self.serving_cell = Some(cell_id);
            self.serving_c_rnti = None;
            self.transport.set_serving_endpoint(cell_id as u32);
        } else {
            warn!("Cannot assign unknown cell as serving: cell_id={}", cell_id);
        }
    }

    fn handle_reset_sti(&mut self) {
        info!("Resetting STI");
        self.sti = rand::random::<u64>();
        self.serving_cell = None;
        self.cell_addresses.clear();
        self.srb_senders.clear();
        self.srb_receivers.clear();
        self.transport = RlsTransport::new(self.sti);
        let search_space: Vec<SocketAddr> = self.effective_search_space();
        self.cell_search = UeCellSearch::new(self.sti, search_space);
        self.cell_search
            .set_heartbeat_interval(self.config.heartbeat_interval);
        self.cell_search
            .set_heartbeat_threshold(self.config.heartbeat_threshold);
    }

    async fn handle_rrc_pdu_delivery(
        &mut self,
        channel: RrcChannel,
        pdu_id: u32,
        pdu: OctetString,
    ) {
        let (cell_id, dest) = match (
            self.serving_cell,
            self.serving_cell
                .and_then(|id| self.cell_addresses.get(&id).copied()),
        ) {
            (Some(id), Some(addr)) => (id, addr),
            _ => {
                warn!("Cannot send uplink RRC: no serving cell");
                return;
            }
        };

        // Apply the NTN uplink timing advance and Doppler pre-compensation before the
        // transmission leaves (TS 38.300 §16.14.2.2, issue #56). Zero on a
        // terrestrial cell, so a non-NTN uplink is unchanged.
        let ntn_offset_us = self.apply_ntn_uplink_timing();
        debug!(
            "Uplink RRC: cell_id={}, channel={:?}, pdu_id={}, len={}, \
             ntn_transmit_offset={}us",
            cell_id,
            channel,
            pdu_id,
            pdu.len(),
            ntn_offset_us
        );
        let require_ack = pdu_id != 0;
        match self.transport.create_rrc_transmission(
            cell_id as u32,
            channel,
            Bytes::copy_from_slice(pdu.data()),
            require_ack,
        ) {
            Ok(mut transmission) => {
                transmission.c_rnti = self.serving_c_rnti;
                let sender = self.srb_senders.entry(cell_id).or_default();
                match channel {
                    // One sequence for both SRBs, so their messages stay in order
                    _ if channel.is_ul_dcch() && require_ack => {
                        sender.send(&mut transmission, Instant::now());
                    }
                    // A new connection starts, or this one is established again:
                    // the old SRB1 has nothing more to deliver.
                    _ if channel.is_ul_ccch() => sender.discard(),
                    _ => {}
                }
                self.send_rls_message(dest, &RlsProtocolMessage::PduTransmission(transmission))
                    .await
            }
            Err(cause) => {
                let rlf_cause = match cause {
                    nextgsim_rls::RlfCause::PduIdExists => RlfCause::PduIdExists,
                    nextgsim_rls::RlfCause::PduIdFull => RlfCause::PduIdFull,
                    nextgsim_rls::RlfCause::SignalLostToConnectedCell => {
                        RlfCause::SignalLostToConnectedCell
                    }
                };
                let _ = self
                    .task_base
                    .rrc_tx
                    .send(RrcMessage::RadioLinkFailure { cause: rlf_cause })
                    .await;
            }
        }
    }

    /// Send uplink user-plane data from NAS/TUN to the gNB.
    ///
    /// The SDU is first submitted to the bearer's RLC entity (UM, SN12) which
    /// segments it if necessary.  Each resulting RLC PDU is then wrapped in an
    /// RLS frame and sent to the serving gNB.
    ///
    /// The session's QoS rules give the packet its QoS flow, and a packet that matches
    /// none is discarded. With `sdap-dataplane` the flow is in the SDAP header, and the
    /// packet leaves on the DRB the flow is mapped to; without it there is one DRB per
    /// session.
    async fn handle_data_pdu_delivery(&mut self, psi: i32, pdu: OctetString) {
        if let Some(held) = self.held_drb_data.as_mut() {
            if held.uplink.len() < HELD_DRB_PACKETS {
                held.uplink.push_back((psi, pdu));
            } else {
                debug!("DRBs change: too much waits; uplink packet dropped");
            }
            return;
        }
        let dest = match self
            .serving_cell
            .and_then(|id| self.cell_addresses.get(&id).copied())
        {
            Some(addr) => addr,
            None => {
                warn!("Cannot send uplink data: no serving cell");
                return;
            }
        };

        // The QoS flow of this packet (TS 24.501 §6.2.5.1.3). `None` when NAS gave no
        // rules for the session.
        let qfi = match self.uplink_qos.get(&psi).map(|c| c.qfi_of(pdu.data())) {
            Some(None) => {
                self.uplink_unmatched += 1;
                // The 1st, 2nd, 4th, 8th ... so that a flood does not fill the log
                if self.uplink_unmatched.is_power_of_two() {
                    warn!(
                        "Discarded an uplink packet of PDU session {psi} that matches no QoS \
                         rule ({} so far)",
                        self.uplink_unmatched
                    );
                }
                return;
            }
            Some(qfi) => qfi,
            None => None,
        };
        #[cfg(not(feature = "sdap-dataplane"))]
        let _ = qfi;

        // Which bearer this session's uplink rides, and what goes on the wire.
        let Some(session_drb) = self.drb_of_session(psi) else {
            debug!("PDU session {psi} has no DRB; uplink packet discarded");
            return;
        };
        // Without the feature there is one DRB per session.
        #[cfg(not(feature = "sdap-dataplane"))]
        let drb_id = session_drb;
        // With it, the network told the UE which DRB carries the session's default flow
        // and which QFI names that flow. `None` when no mapping has arrived yet -- a
        // packet that beat its RRCReconfiguration -- and then the SDU goes out
        // unstamped on the session's first bearer, and a gNB with the feature on will
        // discard the headerless SDU rather than mis-deliver it.
        #[cfg(feature = "sdap-dataplane")]
        let (drb_id, sdap_qfi) = match (qfi, self.sdap_uplink.get(&psi)) {
            // TS 37.324 §5.2.1: the DRB that the flow is mapped to, else the default DRB
            (Some(qfi), _) => (self.drb_of_flow(psi, qfi), Some(qfi)),
            (None, Some(binding)) => (binding.drb_id, Some(binding.qfi)),
            (None, None) => {
                debug!(
                    "No SDAP uplink mapping for PSI {psi} yet; sending on DRB {session_drb} \
                     without a header"
                );
                (session_drb, None)
            }
        };

        // Apply the NTN uplink timing advance and Doppler pre-compensation
        // (TS 38.300 §16.14.2.2, issue #56). The user plane gets it as well as the
        // control plane, because §16.14.2.2 pre-compensates "the uplink
        // transmissions" -- a UE that advanced its SRB but not its DRB would have the
        // two arrive at the reference point in different frames. Zero on a
        // terrestrial cell.
        let ntn_offset_us = self.apply_ntn_uplink_timing();
        trace!(
            "Uplink data (RLC): psi={}, drb_id={}, len={}, ntn_transmit_offset={}us",
            psi,
            drb_id,
            pdu.len(),
            ntn_offset_us
        );

        // SDAP transmit (TS 37.324 §5.2.1, issue #44): the one-octet UL header goes on
        // FIRST, before PDCP and therefore before RLC, because SDAP is above PDCP
        // (§4.2) -- the header has to end up inside what PDCP protects and what RLC
        // segments, which is also the order the gNB's receive path unwinds.
        #[cfg(feature = "sdap-dataplane")]
        let pdu = match sdap_qfi {
            // A QFI wider than the six-bit field cannot be signalled at all
            // (TS 38.413 caps `QosFlowIdentifier` at 63), so this needs a
            // non-conformant network. The SDU is dropped rather than sent unstamped: a
            // gNB with the feature on would discard it anyway, and truncating the QFI
            // would attribute the traffic to a DIFFERENT flow.
            Some(qfi) => match nextgsim_pdcp::sdap::build_ul_pdu(qfi, pdu.data()) {
                Ok(sdap_pdu) => OctetString::from_slice(&sdap_pdu),
                Err(e) => {
                    warn!("Dropped an uplink SDU with an unencodable SDAP header: {e}");
                    return;
                }
            },
            None => pdu,
        };

        // Submit SDU to RLC and collect all resulting PDUs before releasing
        // the mutable borrow so that self.transport and self.socket are
        // accessible again for transmission.
        let rlc_pdus = {
            // PDCP next (issue #33): the SDU gets a PDCP header, an SN and a
            // discardTimer, and it is the PDCP PDU -- not the raw IP packet -- that
            // RLC segments. Without the feature the IP packet goes to RLC directly,
            // as before. Keyed by DRB since issue #44, matching the entity the gNB
            // will verify against.
            #[cfg(feature = "drb-pdcp")]
            let to_rlc: Vec<Vec<u8>> = {
                let now_ms = self.pdcp_now_ms();
                let pdcp = self.pdcp_entity_for(drb_id);
                pdcp.submit_sdu(pdu.data(), now_ms);
                pdcp.take_transmittable(now_ms)
            };
            #[cfg(not(feature = "drb-pdcp"))]
            let to_rlc: Vec<Vec<u8>> = vec![pdu.data().to_vec()];

            let rlc = self.rlc_entity_for(drb_id, psi);
            for sdu in to_rlc {
                rlc.submit_sdu(sdu);
            }
            let mut pdus = Vec::new();
            while let Some(rlc_pdu) = rlc.build_pdu(MAC_GRANT_BYTES) {
                pdus.push(rlc_pdu);
            }
            pdus
        };

        for rlc_pdu in rlc_pdus {
            // The DRB identity, not the PSI: this is what the gNB keys its own RLC and
            // PDCP entities on, so the two ends have to name the same thing.
            let transmission = self
                .transport
                .create_data_transmission(drb_id as u32, Bytes::from(rlc_pdu));
            self.send_rls_message(dest, &RlsProtocolMessage::PduTransmission(transmission))
                .await;
        }
    }

    /// The COUNTs of the last packet each DRB sent and received (TS 38.331 §5.3.6.3).
    /// Without `drb-pdcp` a DRB has no PDCP entity, so there are none.
    fn drb_counts(&self) -> Vec<CountInfo> {
        #[cfg(feature = "drb-pdcp")]
        {
            self.pdcp_entities
                .iter()
                .filter_map(|(&drb_id, pdcp)| {
                    Some(CountInfo {
                        drb_id: u8::try_from(drb_id).ok()?,
                        uplink: pdcp.tx_count_for_next_sdu().saturating_sub(1),
                        downlink: pdcp.rx_next().saturating_sub(1),
                    })
                })
                .collect()
        }
        #[cfg(not(feature = "drb-pdcp"))]
        {
            Vec::new()
        }
    }

    async fn handle_rls_message(&mut self, msg: RlsMessage) {
        match msg {
            RlsMessage::AssignCurrentCell { cell_id } => self.handle_assign_current_cell(cell_id),
            RlsMessage::SetCRnti { c_rnti } => {
                debug!("Serving cell C-RNTI {c_rnti:#06x}");
                self.serving_c_rnti = Some(c_rnti);
            }
            #[cfg(feature = "up-security")]
            RlsMessage::InstallDrbSecurity {
                psi,
                drb_id,
                security,
            } => {
                // The PSI is recorded alongside the entity so a downlink SDU on this
                // bearer can be delivered under the right session even when the keys
                // arrive before any traffic does -- which is the normal order.
                self.drb_to_psi.insert(drb_id, psi);
                self.install_drb_security(drb_id, security.map(|b| *b));
            }
            #[cfg(feature = "sdap-dataplane")]
            RlsMessage::InstallSdapMapping {
                psi,
                drb_id,
                qfis,
                default_drb,
                released_qfis,
            } => self.install_sdap_mapping(psi, drb_id, &qfis, &released_qfis, default_drb),
            #[cfg(feature = "sdap-dataplane")]
            RlsMessage::ReleaseSdapRules { drb_ids } => self.release_sdap_rules(drb_ids.as_deref()),
            // Install the pre-compensation the RRC task derived from SIB19
            // (TS 38.300 §16.14.2.2, issue #56). Applied by
            // `apply_ntn_uplink_timing` on every subsequent uplink.
            RlsMessage::ApplyNtnPrecompensation {
                ta_us,
                doppler_hz,
                k_offset,
            } => {
                debug!(
                    "NTN uplink pre-compensation installed: T_TA={ta_us:.3} us, \
                     Doppler={doppler_hz:.1} Hz, K_offset={k_offset} slots \
                     (TS 38.300 §16.14.2.2)"
                );
                self.ntn_precompensation = Some(NtnUplinkPrecompensation {
                    ta_us,
                    doppler_hz,
                    k_offset,
                });
            }
            RlsMessage::ClearNtnPrecompensation => self.ntn_precompensation = None,
            RlsMessage::RrcPduDelivery {
                channel,
                pdu_id,
                pdu,
            } => self.handle_rrc_pdu_delivery(channel, pdu_id, pdu).await,
            RlsMessage::ResetSti => self.handle_reset_sti(),
            RlsMessage::ConfigureDrbL2 {
                drb_id,
                pdcp,
                rlc,
                logical_channel,
            } => self.configure_drb_l2(drb_id, pdcp, rlc, logical_channel),
            RlsMessage::ReleaseDrbs => self.release_drbs(),
            RlsMessage::ChangeDrbs(changes) => self.change_drbs(changes).await,
            RlsMessage::HoldDrbs => {
                self.held_drb_data.get_or_insert_default();
            }
            RlsMessage::ResumeDrbs => self.resume_drbs().await,
            RlsMessage::ReestablishDrbs => self.reestablish_drbs().await,
            RlsMessage::ReadDrbCounts { check, established } => {
                let msg = RrcMessage::DrbCounts {
                    check,
                    established,
                    counts: self.drb_counts(),
                };
                if let Err(e) = self.task_base.rrc_tx.send(msg).await {
                    error!("The COUNTs of the DRBs do not reach RRC: {e}");
                }
            }
            RlsMessage::SetUplinkQos { psi, classifier } => {
                match classifier {
                    Some(classifier) => self.uplink_qos.insert(psi, classifier),
                    None => self.uplink_qos.remove(&psi),
                };
            }
            RlsMessage::DataPduDelivery { psi, pdu } => {
                self.handle_data_pdu_delivery(psi, pdu).await
            }
            RlsMessage::ReceiveRlsMessage { data, .. } => {
                debug!("Received internal RLS message, len={}", data.len())
            }
            RlsMessage::SignalChanged { cell_id, dbm } => {
                debug!("Signal changed: cell_id={}, dbm={}", cell_id, dbm)
            }
            RlsMessage::UplinkData { psi, data } => self.handle_data_pdu_delivery(psi, data).await,
            RlsMessage::UplinkRrc {
                channel,
                pdu_id,
                data,
                ..
            } => self.handle_rrc_pdu_delivery(channel, pdu_id, data).await,
            RlsMessage::DownlinkData { psi, data } => {
                let _ = self
                    .task_base
                    .nas_tx
                    .send(NasMessage::UplinkDataDelivery { psi, data })
                    .await;
            }
            RlsMessage::DownlinkRrc {
                cell_id,
                channel,
                data,
            } => {
                let _ = self
                    .task_base
                    .rrc_tx
                    .send(RrcMessage::DownlinkRrcDelivery {
                        cell_id,
                        channel,
                        pdu: data,
                    })
                    .await;
            }
            RlsMessage::RadioLinkFailure { cause } => warn!("Radio link failure: {:?}", cause),
            RlsMessage::TransmissionFailure { pdu_list } => {
                warn!("Transmission failure: {} PDUs", pdu_list.len())
            }
        }
    }
}

#[async_trait::async_trait]
impl Task for RlsTask {
    type Message = RlsMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("RLS task starting");
        if let Err(e) = self.init_socket().await {
            error!("Failed to initialize RLS socket: {}", e);
            return;
        }
        // Hostnames are resolved off the loop (#311): the first heartbeats go to
        // the literal addresses, and a hostname joins the search space as soon as
        // it answers. One that does not resolve yet is retried on
        // `resolve_timer` (#286).
        self.start_reresolve();
        info!(
            "RLS task started with {} gNB address(es) and {} gNB hostname(s) in search list",
            self.config.gnb_search_list.len(),
            self.config.gnb_search_hosts.len()
        );
        let mut resolve_timer = interval(self.config.reresolve_interval);
        resolve_timer.tick().await;
        let has_hosts = !self.config.gnb_search_hosts.is_empty();

        let mut heartbeat_timer = interval(Duration::from_millis(HEARTBEAT_INTERVAL_MS));
        let mut lost_cell_timer = interval(Duration::from_millis(LOST_CELL_CHECK_INTERVAL_MS));
        // `interval` fires its first tick immediately; for this timer there is
        // nothing to do at start-up (no cell known, no PDU pending, no RLC
        // entity), and consuming it keeps the periodic work at predictable
        // multiples of the period instead of racing the first packet. The
        // heartbeat timer above deliberately keeps its immediate tick: that one
        // starts cell discovery.
        lost_cell_timer.tick().await;
        let mut srb_timer = interval(SRB_POLL_INTERVAL);
        srb_timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // The next motion update (nextgsim#825), after start-up. A change before
        // now is in the first heartbeat.
        let mut motion_due = self
            .task_base
            .config
            .next_motion_update(self.started_at.elapsed(), None);

        loop {
            let motion_at = motion_due
                .and_then(|due| self.started_at.checked_add(due))
                .map(tokio::time::Instant::from_std);
            tokio::select! {
                Some(msg) = rx.recv() => {
                    match msg {
                        TaskMessage::Message(rls_msg) => self.handle_rls_message(rls_msg).await,
                        TaskMessage::Shutdown => { info!("RLS task received shutdown signal"); break; }
                    }
                }
                result = async {
                    if let Some(socket) = &self.socket {
                        let mut buf = vec![0u8; UDP_BUFFER_SIZE];
                        socket.recv_from(&mut buf).await.ok().map(|(len, addr)| { buf.truncate(len); (buf, addr) })
                    } else { None }
                } => {
                    if let Some((data, source)) = result {
                        self.handle_receive_rls_message(&data, source).await;
                    }
                }
                _ = heartbeat_timer.tick() => self.send_heartbeats().await,
                () = async {
                    match motion_at {
                        Some(at) => tokio::time::sleep_until(at).await,
                        None => std::future::pending().await,
                    }
                } => {
                    let sent = self.send_motion_update().await;
                    motion_due = self.task_base.config.next_motion_update(sent, Some(sent));
                }
                _ = resolve_timer.tick(), if has_hosts => self.start_reresolve(),
                Some(results) = self.resolve_rx.recv() => self.apply_resolutions(results),
                _ = srb_timer.tick() => self.poll_srb_senders().await,
                _ = lost_cell_timer.tick() => {
                    self.check_lost_cells().await;
                    self.send_pending_acks().await;
                    self.check_expired_pdus().await;
                    self.poll_rlc_timers().await;
                    #[cfg(feature = "drb-pdcp")]
                    self.poll_pdcp_timers().await;
                }
            }
        }
        info!(
            "RLS task stopped with {} discovered cells",
            self.cell_search.cell_count()
        );
    }
}

/// Most distinct unknown sources remembered for warn-once suppression.
///
/// The warn-once set used to grow by one entry per distinct source address and was
/// never cleared, so a scanner or a peer sending from ephemeral ports could grow
/// the UE's memory without bound (#314). Legitimate unknown sources are a handful:
/// the non-adopted gNB incarnation during a restart overlap (#292).
const UNKNOWN_SOURCE_WARN_CAP: usize = 64;

/// How often a summary of suppressed unknown-source PDUs is logged, and how often
/// the remembered set is forgotten once it has filled up.
const UNKNOWN_SOURCE_SUMMARY_INTERVAL: Duration = Duration::from_secs(60);

/// Rate-limited, memory-bounded "PDU from unknown source" warning.
///
/// The first PDU from each of up to [`UNKNOWN_SOURCE_WARN_CAP`] distinct sources
/// is warned about individually, as before. Past the cap no new source is
/// remembered: its PDUs are counted, and at most one summary line per
/// [`UNKNOWN_SOURCE_SUMMARY_INTERVAL`] reports the count, after which the set is
/// forgotten so per-source warnings resume. Memory is bounded by the cap whatever
/// the sender does.
#[derive(Debug)]
struct UnknownSourceWarner {
    /// What is dropped ("PDU", "HeartbeatAck") and why, for the log lines
    what: &'static str,
    why: &'static str,
    warned: std::collections::HashSet<SocketAddr>,
    /// PDUs dropped from sources not in `warned` because it was full.
    suppressed_pdus: u64,
    /// When the last summary was logged (or the warner was created).
    last_summary: Instant,
}

impl UnknownSourceWarner {
    fn new(now: Instant) -> Self {
        Self::with_what("PDU", "not a discovered cell", now)
    }

    fn with_what(what: &'static str, why: &'static str, now: Instant) -> Self {
        Self {
            what,
            why,
            warned: std::collections::HashSet::new(),
            suppressed_pdus: 0,
            last_summary: now,
        }
    }

    /// Records a PDU from `source`, which is not a discovered cell, and logs as
    /// the policy above says. Returns what was logged, for tests.
    fn on_pdu(&mut self, source: SocketAddr, now: Instant) -> UnknownSourceLog {
        if self.warned.contains(&source) {
            return UnknownSourceLog::Silent;
        }
        if self.warned.len() < UNKNOWN_SOURCE_WARN_CAP {
            self.warned.insert(source);
            warn!(
                "{} from unknown source {} ({}); further ones from it are dropped silently",
                self.what, source, self.why
            );
            return UnknownSourceLog::Warned;
        }
        self.suppressed_pdus = self.suppressed_pdus.saturating_add(1);
        if now.saturating_duration_since(self.last_summary) < UNKNOWN_SOURCE_SUMMARY_INTERVAL {
            return UnknownSourceLog::Silent;
        }
        warn!(
            "Dropped {} {}(s) from unknown sources beyond the first {} in the last {:?} \
             ({}); latest from {}",
            self.suppressed_pdus,
            self.what,
            UNKNOWN_SOURCE_WARN_CAP,
            UNKNOWN_SOURCE_SUMMARY_INTERVAL,
            self.why,
            source
        );
        self.suppressed_pdus = 0;
        self.last_summary = now;
        self.warned.clear();
        UnknownSourceLog::Summary
    }
}

/// What [`UnknownSourceWarner::on_pdu`] logged.
#[derive(Debug, PartialEq, Eq)]
enum UnknownSourceLog {
    Silent,
    Warned,
    Summary,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use nextgsim_common::config::UeConfig;

    /// An RLS task with two cells, for the tests that give it what the RRC task sends
    /// (#988). It is not running: a test gives it one message after the other.
    #[cfg(feature = "up-security")]
    pub(crate) struct RadioSide {
        task: RlsTask,
        cells: [UdpSocket; 2],
    }

    #[cfg(feature = "up-security")]
    impl RadioSide {
        pub(crate) async fn new() -> Self {
            let cells = [
                UdpSocket::bind("127.0.0.1:0").await.unwrap(),
                UdpSocket::bind("127.0.0.1:0").await.unwrap(),
            ];
            let addresses = cells.each_ref().map(|c| c.local_addr().unwrap());
            let (task_base, ..) = UeTaskBase::new(test_config(), 16);
            let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
            task.cell_search.set_search_space(addresses.to_vec());
            task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
            for (sti, address) in (0x10..).zip(addresses) {
                let ack = nextgsim_rls::RlsHeartbeatAck::with_dbm(sti, -60);
                task.handle_heartbeat_ack(address, &ack).await;
            }
            assert_eq!(task.cell_addresses.len(), 2);
            Self { task, cells }
        }

        pub(crate) async fn give(&mut self, msg: RlsMessage) {
            self.task.handle_rls_message(msg).await;
        }

        /// The user data PDUs that arrived in the two cells, first those of cell 1: the
        /// DRB and the PDCP PDU of each.
        pub(crate) async fn arrived(&self) -> Vec<(u32, Vec<u8>)> {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let mut out = Vec::new();
            let mut buf = [0u8; 2048];
            for cell in &self.cells {
                while let Ok((n, _)) = cell.try_recv_from(&mut buf) {
                    match codec::decode(&Bytes::copy_from_slice(&buf[..n])) {
                        Ok(RlsProtocolMessage::PduTransmission(pdu))
                            if pdu.pdu_type == nextgsim_rls::PduType::Data =>
                        {
                            // One octet of UM header: a whole SDU (TS 38.322 §6.2.2.3)
                            out.push((pdu.payload, pdu.pdu[1..].to_vec()));
                        }
                        _ => {}
                    }
                }
            }
            out
        }
    }

    fn test_config() -> UeConfig {
        UeConfig {
            gnb_search_list: vec!["127.0.0.1".to_string()],
            ..Default::default()
        }
    }

    #[test]
    fn test_rls_task_config_default() {
        let config = RlsTaskConfig::default();
        assert!(config.gnb_search_list.is_empty());
        assert!(config.bind_address.is_none());
    }

    #[test]
    fn test_rls_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let rls_config = RlsTaskConfig {
            gnb_search_list: vec!["127.0.0.1:4997".parse().unwrap()],
            ..Default::default()
        };
        let task = RlsTask::new(task_base, rls_config);
        assert!(task.serving_cell.is_none());
        assert_eq!(task.cell_count(), 0);
    }

    /// #704: the session's uplink binding, as `(drb, qfi)`.
    #[cfg(feature = "sdap-dataplane")]
    fn binding_704(task: &RlsTask, psi: i32) -> Option<(i32, u8)> {
        task.sdap_uplink.get(&psi).map(|b| (b.drb_id, b.qfi))
    }

    /// #704, TS 37.324 §5.3.1: the uplink binding follows the stored QoS flow to
    /// DRB rules. A modify that releases every flow of the default DRB drops it,
    /// where it used to stay on the released QFI; a flow mapped back restores it,
    /// on the lowest QFI; a remap of that flow to another DRB takes it from the
    /// default DRB; and a released DRB's rules are forgotten. Another session's
    /// binding is untouched throughout.
    #[cfg(feature = "sdap-dataplane")]
    #[test]
    fn the_uplink_binding_follows_the_stored_mapping_rules_704() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.install_sdap_mapping(7, 3, &[9, 5], &[], true);
        task.install_sdap_mapping(8, 4, &[1], &[], true);
        assert_eq!(binding_704(&task, 7), Some((3, 5)), "the lowest QFI");

        task.install_sdap_mapping(7, 3, &[], &[5], true);
        assert_eq!(
            binding_704(&task, 7),
            Some((3, 9)),
            "QFI 5 released, QFI 9 left"
        );
        task.install_sdap_mapping(7, 3, &[], &[9], true);
        assert_eq!(
            binding_704(&task, 7),
            None,
            "every flow of the default DRB released"
        );

        task.install_sdap_mapping(7, 3, &[12, 10], &[], true);
        assert_eq!(binding_704(&task, 7), Some((3, 10)));
        task.install_sdap_mapping(7, 5, &[10], &[], false);
        assert_eq!(
            binding_704(&task, 7),
            Some((3, 12)),
            "QFI 10 remapped to the non-default DRB 5 leaves DRB 3"
        );
        assert_eq!(
            task.drb_to_psi.get(&5),
            Some(&7),
            "DRB 5 still reaches NAS as PSI 7"
        );

        task.release_sdap_rules(Some(&[3]));
        assert_eq!(binding_704(&task, 7), None, "the default DRB released");
        assert_eq!(binding_704(&task, 8), Some((4, 1)), "PSI 8 untouched");
        task.release_sdap_rules(None);
        assert_eq!(
            binding_704(&task, 8),
            None,
            "a full configuration forgets all"
        );
        assert!(task.sdap_rules.is_empty());
    }

    /// The classifier with one rule: UDP goes to flow 5
    fn udp_only() -> UplinkClassifier {
        use crate::nas::sm::qos::AuthorizedQosRule;
        use nextgsim_nas::messages::sm::qos::{
            PacketFilter, PacketFilterComponent, PacketFilterDirection,
        };
        let rule = AuthorizedQosRule {
            id: 2,
            is_default: false,
            filters: vec![PacketFilter {
                id: 1,
                direction: PacketFilterDirection::Uplink,
                components: vec![PacketFilterComponent::Protocol(17)],
            }],
            precedence: 10,
            qfi: 5,
        };
        UplinkClassifier::new(
            nextgsim_nas::messages::sm::PduSessionTypeValue::Ipv4,
            vec![rule],
        )
    }

    /// TS 24.501 §6.2.5.1.3: a packet that matches no QoS rule does not leave the UE;
    /// a session without rules sends all.
    #[tokio::test]
    async fn an_uplink_packet_that_matches_no_qos_rule_is_discarded() {
        let gnb = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        task.serving_cell = Some(1);
        task.cell_addresses.insert(1, gnb.local_addr().unwrap());
        let set = |classifier| RlsMessage::SetUplinkQos { psi: 1, classifier };
        let packet = |protocol: u8| {
            let mut packet = vec![0u8; 28];
            (packet[0], packet[9]) = (0x45, protocol);
            OctetString::from_slice(&packet)
        };
        let sent = || {
            let mut buf = [0u8; 256];
            let mut count = 0;
            while gnb.try_recv_from(&mut buf).is_ok() {
                count += 1;
            }
            count
        };
        let settle = || tokio::time::sleep(Duration::from_millis(50));

        task.handle_rls_message(set(Some(udp_only()))).await;
        task.handle_data_pdu_delivery(1, packet(6)).await;
        settle().await;
        assert_eq!(
            (sent(), task.uplink_unmatched),
            (0, 1),
            "TCP matches no rule"
        );
        task.handle_data_pdu_delivery(1, packet(17)).await;
        settle().await;
        assert_eq!((sent(), task.uplink_unmatched), (1, 1), "UDP does");
        task.handle_rls_message(set(None)).await;
        task.handle_data_pdu_delivery(1, packet(6)).await;
        settle().await;
        assert_eq!((sent(), task.uplink_unmatched), (1, 1), "no rules");
    }

    /// TS 37.324 §5.2.1: a flow leaves on the DRB it is mapped to, else on the default
    /// DRB.
    #[cfg(feature = "sdap-dataplane")]
    #[test]
    fn a_flow_leaves_on_the_drb_it_is_mapped_to() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        assert_eq!(task.drb_of_flow(1, 5), 1, "nothing mapped yet");
        task.install_sdap_mapping(1, 3, &[9], &[], true);
        task.install_sdap_mapping(1, 4, &[5], &[], false);
        task.install_sdap_mapping(2, 7, &[6], &[], true);
        assert_eq!(task.drb_of_flow(1, 5), 4);
        assert_eq!(task.drb_of_flow(1, 9), 3);
        assert_eq!(task.drb_of_flow(1, 6), 3, "not mapped in this session");
    }

    /// #462: the heartbeat position follows `sim_route`, and the motion start is
    /// flagged once, when the route first leaves `sim_position`.
    #[test]
    fn the_heartbeat_position_follows_the_sim_route() {
        use nextgsim_common::config::{SimPosition, SimRoute};
        use std::time::Duration;
        let config = UeConfig {
            sim_position: SimPosition { x: 35, y: 0, z: 0 },
            sim_route: Some(SimRoute {
                waypoints: vec![SimPosition { x: 35, y: 40, z: 0 }],
                speed_mps: 10.0,
                start_after_secs: 5.0,
            }),
            ..test_config()
        };
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RlsTask::from_ue_config(task_base);
        assert_eq!(
            task.motion_position(Duration::from_secs(5)),
            [35.0, 0.0, 0.0]
        );
        assert!(!task.motion_started, "not before the delay");
        assert_eq!(
            task.motion_position(Duration::from_secs(7)),
            [35.0, 20.0, 0.0],
            "the route, not the start"
        );
        assert_eq!(
            task.motion_position(Duration::from_millis(7_125)),
            [35.0, 21.25, 0.0],
            "not rounded to a metre (nextgcore#2582)"
        );
        assert!(task.motion_started);
    }

    /// nextgsim#825: the running task sends a motion update at the take-off, the
    /// turn and the stop, between regular heartbeats that keep their second, and
    /// writes the truth for each. A UE without a motion sends neither.
    #[tokio::test]
    async fn the_task_tells_the_gnb_each_change_of_velocity() {
        use nextgsim_common::config::{SimPosition, SimRoute};
        let at = |x, y| SimPosition { x, y, z: 0 };
        for moves in [true, false] {
            let gnb = UdpSocket::bind("127.0.0.1:0").await.unwrap();
            let path = std::env::temp_dir().join(format!(
                "nextgsim-rls-motion-{}-{}",
                std::process::id(),
                rand::random::<u64>()
            ));
            let config = UeConfig {
                sim_position: at(0, 0),
                sim_route: moves.then(|| SimRoute {
                    waypoints: vec![at(3, 0), at(3, 3)],
                    speed_mps: 3.0,
                    start_after_secs: 0.4,
                }),
                sim_truth_log: Some(path.display().to_string()),
                ..test_config()
            };
            let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
            let mut task = RlsTask::from_ue_config(task_base);
            task.config.gnb_search_list = vec![gnb.local_addr().unwrap()];
            task.cell_search
                .set_search_space(vec![gnb.local_addr().unwrap()]);
            let (tx, rx) = mpsc::channel(4);
            let run = tokio::spawn(async move { task.run(rx).await });

            let mut regular = Vec::new();
            let mut updates = Vec::new();
            let mut buf = [0u8; 256];
            while regular.len() < 4 {
                let (n, _) = tokio::time::timeout(Duration::from_secs(10), gnb.recv_from(&mut buf))
                    .await
                    .expect("a heartbeat every second")
                    .unwrap();
                let Ok(RlsProtocolMessage::Heartbeat(hb)) = codec::decode(&buf[..n]) else {
                    panic!("a heartbeat");
                };
                if hb.motion.is_some_and(|m| m.update) {
                    updates.push(hb);
                } else {
                    regular.push(hb);
                }
            }
            tx.send(TaskMessage::Shutdown).await.unwrap();
            run.await.unwrap();
            let truth = std::fs::read_to_string(&path).expect("read");
            let _ = std::fs::remove_file(&path);
            assert_eq!(truth.lines().count(), regular.len() + updates.len());
            if !moves {
                assert!(updates.is_empty());
                assert!(regular.iter().all(|hb| hb.motion.is_none()));
                continue;
            }
            let velocities: Vec<_> = updates.iter().map(|u| u.velocity_mps().unwrap()).collect();
            assert_eq!(
                velocities,
                [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0]]
            );
            assert_eq!(updates[2].position_m(), [3.0, 3.0, 0.0]);
            assert_eq!(regular[0].velocity_mps(), Some([0.0; 3]), "hovering");
            assert_eq!(regular[3].velocity_mps(), Some([0.0; 3]), "stopped");
        }
    }

    /// #1066: the heartbeat says where the UE is now.
    #[tokio::test]
    async fn a_heartbeat_says_where_the_ue_is_1066() {
        let gnb = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let whereabouts = task_base.whereabouts.clone();
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        task.cell_search
            .set_search_space(vec![gnb.local_addr().unwrap()]);
        let equator = nextgsim_common::geo::GeoLocation::new(0.0, 0.0, Some(0.0));
        for (place, want) in [(None, None), (Some(equator), Some([6_378_137, 0, 0]))] {
            if let Some(place) = place {
                whereabouts.move_to(place).unwrap();
            }
            task.send_heartbeats().await;
            let mut buf = [0u8; 256];
            let n = tokio::time::timeout(Duration::from_secs(10), gnb.recv(&mut buf))
                .await
                .expect("a heartbeat")
                .unwrap();
            let Ok(RlsProtocolMessage::Heartbeat(hb)) = codec::decode(&buf[..n]) else {
                panic!("a heartbeat");
            };
            assert_eq!(hb.globe_m, want);
        }
    }

    /// #1066: on a satellite cell the UE waits for the round trip, too, before it sends
    /// a message again; back on the ground it does not.
    #[tokio::test]
    async fn a_message_waits_for_the_round_trip_to_the_satellite_1066() {
        let gnb = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        task.cell_addresses.insert(1, gnb.local_addr().unwrap());
        let dcch = RrcChannel::UlDcch as u32;
        let mut message =
            nextgsim_rls::RlsPduTransmission::rrc(1, 1, dcch, Bytes::from_static(&[1]));
        let waited = nextgsim_rls::srb_link::INITIAL_RETRANSMIT;
        let sent = Instant::now().checked_sub(waited).unwrap();
        let sender = task.srb_senders.entry(1).or_default();
        sender.send(&mut message, sent);

        task.handle_rls_message(RlsMessage::ApplyNtnPrecompensation {
            ta_us: 1e6,
            doppler_hz: 0.0,
            k_offset: 1000,
        })
        .await;
        task.poll_srb_senders().await;
        // It arrives after whatever the task has sent.
        let socket = task.socket.clone().unwrap();
        let marker = b"marker";
        socket
            .send_to(marker, gnb.local_addr().unwrap())
            .await
            .unwrap();

        task.handle_rls_message(RlsMessage::ClearNtnPrecompensation)
            .await;
        assert!(task.ntn_precompensation_applied().is_none());
        task.poll_srb_senders().await;
        let mut buf = [0u8; 256];
        for is_marker in [true, false] {
            let n = tokio::time::timeout(Duration::from_secs(10), gnb.recv(&mut buf))
                .await
                .expect("the marker, then the message again")
                .unwrap();
            assert_eq!(&buf[..n] == marker, is_marker);
        }
    }

    /// nextgsim#469 S1, off: a config without `sim_truth_log` gives the task
    /// no truth log, so heartbeat rounds write nothing.
    #[tokio::test]
    async fn no_truth_log_by_default() {
        let config = test_config();
        assert!(config.sim_truth_log.is_none());
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RlsTask::from_ue_config(task_base);
        assert!(task.truth_log.is_none());
        task.send_heartbeats().await;
        assert!(task.truth_log.is_none());
    }

    /// nextgsim#469 S1, on: each heartbeat round writes one line with the
    /// round's Unix-epoch ms and the position the heartbeats carry.
    #[tokio::test]
    async fn each_heartbeat_round_writes_one_truth_line() {
        use nextgsim_common::config::{SimPosition, SimRoute};
        let path = std::env::temp_dir().join(format!(
            "nextgsim-rls-truth-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        let config = UeConfig {
            sim_position: SimPosition { x: 15, y: 0, z: 30 },
            sim_route: Some(SimRoute {
                waypoints: vec![SimPosition {
                    x: 105,
                    y: 0,
                    z: 30,
                }],
                speed_mps: 1.0,
                start_after_secs: 20.0,
            }),
            sim_truth_log: Some(path.display().to_string()),
            ..test_config()
        };
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RlsTask::from_ue_config(task_base);
        assert!(task.truth_log.is_some(), "the config's path is opened");
        let before = crate::sim_truth::unix_ms(std::time::SystemTime::now());
        task.send_heartbeats().await;
        // Two rounds in one millisecond have one line.
        let first = crate::sim_truth::unix_ms(std::time::SystemTime::now());
        while crate::sim_truth::unix_ms(std::time::SystemTime::now()) <= first {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        task.send_heartbeats().await;
        let after = crate::sim_truth::unix_ms(std::time::SystemTime::now());
        let text = std::fs::read_to_string(&path).expect("read");
        let _ = std::fs::remove_file(&path);
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("JSON"))
            .collect();
        assert_eq!(lines.len(), 2, "one line per round: {text}");
        for line in &lines {
            let t = line["t_ms"].as_u64().expect("t_ms");
            assert!(
                (before..=after).contains(&t),
                "{t} not in {before}..={after}"
            );
            assert_eq!(
                (&line["x"], &line["y"], &line["z"]),
                (&15.into(), &0.into(), &30.into())
            );
            let keys: Vec<&String> = line.as_object().expect("object").keys().collect();
            assert_eq!(
                keys.len(),
                4,
                "t_ms and the position only, no identity: {line}"
            );
        }
        let carried = task.cell_search.create_heartbeats();
        assert!(!carried.is_empty(), "test_config searches one gNB");
        for (_, hb) in carried {
            assert_eq!(
                (hb.sim_pos.x, hb.sim_pos.y, hb.sim_pos.z),
                (15, 0, 30),
                "the line is what the heartbeats carry"
            );
        }
    }

    #[test]
    fn test_rls_task_from_ue_config() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let task = RlsTask::from_ue_config(task_base);
        assert!(task.serving_cell.is_none());
        assert_eq!(task.config.gnb_search_list.len(), 1);
    }

    fn src(port: u16) -> SocketAddr {
        SocketAddr::from(([10, 0, 0, 1], port))
    }

    /// #314: a sender varying its source port must not grow the warn-once set
    /// past the cap, and once it is full the drops are summarised, at most once
    /// per interval, after which the set is forgotten.
    #[test]
    fn the_unknown_source_warn_set_is_bounded() {
        let t0 = Instant::now();
        let mut w = UnknownSourceWarner::new(t0);
        for port in 0..UNKNOWN_SOURCE_WARN_CAP as u16 {
            assert_eq!(w.on_pdu(src(port), t0), UnknownSourceLog::Warned);
        }
        // A repeat of a remembered source stays silent, as before #314.
        assert_eq!(w.on_pdu(src(0), t0), UnknownSourceLog::Silent);
        // Ten thousand further distinct sources: none is remembered.
        for port in 0..10_000u16 {
            let p = UNKNOWN_SOURCE_WARN_CAP as u16 + port;
            assert_eq!(w.on_pdu(src(p), t0), UnknownSourceLog::Silent);
        }
        assert_eq!(w.warned.len(), UNKNOWN_SOURCE_WARN_CAP);
        assert_eq!(w.suppressed_pdus, 10_000);
        // After the interval, one summary, and the set is forgotten.
        let later = t0 + UNKNOWN_SOURCE_SUMMARY_INTERVAL;
        assert_eq!(w.on_pdu(src(60_000), later), UnknownSourceLog::Summary);
        assert!(w.warned.is_empty());
        assert_eq!(w.suppressed_pdus, 0);
        // Per-source warnings resume.
        assert_eq!(w.on_pdu(src(60_001), later), UnknownSourceLog::Warned);
    }

    /// The overlap case #292 warns once per source and never summarises.
    #[test]
    fn a_few_unknown_sources_are_each_warned_once() {
        let t0 = Instant::now();
        let mut w = UnknownSourceWarner::new(t0);
        assert_eq!(w.on_pdu(src(4997), t0), UnknownSourceLog::Warned);
        let later = t0 + UNKNOWN_SOURCE_SUMMARY_INTERVAL * 10;
        for _ in 0..100 {
            assert_eq!(w.on_pdu(src(4997), later), UnknownSourceLog::Silent);
        }
        assert_eq!(w.warned.len(), 1);
    }

    fn lit(s: &str) -> PeerAddr {
        PeerAddr::Literal(s.parse().unwrap())
    }

    #[test]
    fn test_parse_gnb_search_entry_bare_ip_gets_default_port() {
        let addr = parse_gnb_search_entry("10.0.0.1").expect("bare IP must parse");
        assert_eq!(addr, lit(&format!("10.0.0.1:{DEFAULT_RLS_PORT}")));
    }

    #[test]
    fn test_parse_gnb_search_entry_explicit_port_is_preserved() {
        // Previously dropped: the old filter_map only tried IpAddr, so an
        // explicit IP:port never parsed and vanished.
        let addr = parse_gnb_search_entry("10.0.0.1:5000").expect("IP:port must parse");
        assert_eq!(addr.port(), 5000);
    }

    /// #286: a hostname is accepted (it used to be rejected, and before that
    /// silently dropped) and kept as a name for the RLS task to resolve.
    #[test]
    fn test_parse_gnb_search_entry_accepts_a_hostname() {
        assert_eq!(
            parse_gnb_search_entry("gnb.nextg-system.svc.cluster.local"),
            Ok(PeerAddr::Host(
                "gnb.nextg-system.svc.cluster.local".into(),
                DEFAULT_RLS_PORT
            ))
        );
        assert_eq!(
            parse_gnb_search_entry("gnb:5000"),
            Ok(PeerAddr::Host("gnb".into(), 5000))
        );
    }

    #[test]
    fn test_parse_gnb_search_entry_rejects_empty_and_garbage() {
        assert!(parse_gnb_search_entry("").is_err());
        assert!(parse_gnb_search_entry("   ").is_err());
        let err = parse_gnb_search_entry("not an ip").unwrap_err();
        assert!(
            err.contains("not an ip"),
            "error must name the entry: {err}"
        );
    }

    #[test]
    fn test_parse_gnb_search_entry_tolerates_surrounding_whitespace() {
        let addr = parse_gnb_search_entry("  10.0.0.1  ").expect("whitespace must be trimmed");
        assert_eq!(addr, lit(&format!("10.0.0.1:{DEFAULT_RLS_PORT}")));
    }

    #[test]
    fn test_from_ue_config_splits_literals_and_hostnames() {
        let mut config = test_config();
        config.gnb_search_list = vec![
            "gnb.example.svc.cluster.local".to_string(),
            "10.0.0.7".to_string(),
            "not an ip".to_string(),
        ];
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let task = RlsTask::from_ue_config(task_base);
        assert_eq!(task.config.gnb_search_list.len(), 1);
        assert_eq!(task.config.gnb_search_list[0].ip().to_string(), "10.0.0.7");
        assert_eq!(
            task.config.gnb_search_hosts,
            vec![PeerAddr::Host(
                "gnb.example.svc.cluster.local".into(),
                DEFAULT_RLS_PORT
            )]
        );
    }

    /// #311: with DNS unreachable, the RLS loop keeps running -- heartbeats keep
    /// going to the literal gNB at their interval -- and a second round is not
    /// stacked on the first. Before, the lookup ran inline in the loop.
    #[tokio::test]
    async fn a_hanging_resolver_does_not_stall_the_rls_loop() {
        let gnb = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, rls_rx) = UeTaskBase::new(test_config(), 16);
        let rls_config = RlsTaskConfig {
            gnb_search_list: vec![gnb.local_addr().unwrap()],
            gnb_search_hosts: vec![PeerAddr::Host("gnb.test".into(), 4997)],
            reresolve_interval: Duration::from_millis(50),
            bind_address: Some("127.0.0.1:0".parse().unwrap()),
            ..Default::default()
        };
        let mut task = RlsTask::new(task_base, rls_config);
        task.resolve_hang = true;
        task.start_reresolve();
        assert!(task.resolving);
        task.start_reresolve(); // not stacked: still one round in flight
        assert!(task.resolving);
        assert_eq!(
            task.resolve_rounds, 1,
            "a second round is not spawned (#342 review)"
        );
        let runner = tokio::spawn(async move { task.run(rls_rx).await });

        let mut buf = [0u8; 2048];
        let mut heartbeats = 0;
        // The loop heartbeats every HEARTBEAT_INTERVAL_MS (1 s), starting at once.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(2500);
        while heartbeats < 3 {
            match tokio::time::timeout_at(deadline, gnb.recv_from(&mut buf)).await {
                Ok(Ok(_)) => heartbeats += 1,
                _ => break,
            }
        }
        runner.abort();
        assert!(
            heartbeats >= 3,
            "heartbeats kept flowing while every lookup hung: {heartbeats}"
        );
    }

    /// A UE searching the literal `10.0.0.7` and the hostname `gnb.test:4321`,
    /// whose last resolution of the name is the dead `192.0.2.1:4321`, with
    /// that address in the search space.
    fn task_with_a_stale_hostname() -> (RlsTask, PeerAddr, SocketAddr) {
        let mut config = test_config();
        config.gnb_search_list = vec!["10.0.0.7".to_string(), "gnb.test:4321".to_string()];
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RlsTask::from_ue_config(task_base);
        let host = PeerAddr::Host("gnb.test".into(), 4321);
        assert_eq!(task.config.gnb_search_hosts, vec![host.clone()]);
        let stale: SocketAddr = "192.0.2.1:4321".parse().unwrap();
        task.resolved_hosts.insert(host.clone(), vec![stale]);
        let space = task.effective_search_space();
        task.cell_search.set_search_space(space);
        assert!(task.cell_search.search_space().contains(&stale));
        (task, host, stale)
    }

    /// Run one re-resolution round as the task loop does: spawned, reported
    /// through `resolve_rx`, then applied.
    async fn run_one_round(task: &mut RlsTask) {
        task.start_reresolve();
        assert!(task.resolving);
        let results = tokio::time::timeout(Duration::from_secs(5), task.resolve_rx.recv())
            .await
            .expect("the round reports")
            .expect("the channel is open");
        task.apply_resolutions(results);
        assert!(!task.resolving, "the round is over");
    }

    /// #286: re-resolving a gNB hostname replaces the address heartbeats go
    /// to. The UE last resolved the name to a dead address (the gNB pod that
    /// restarted); the name now resolves elsewhere, and the search space
    /// follows it, while literals stay. The answer is injected, so the test
    /// does not depend on the host's resolver (#786).
    #[tokio::test]
    async fn a_gnb_hostname_is_re_resolved_into_the_search_space() {
        let (mut task, host, stale) = task_with_a_stale_hostname();
        let new: SocketAddr = "10.0.0.9:4321".parse().unwrap();
        task.resolve_answers = Some(HashMap::from([(host.clone(), vec![new])]));

        run_one_round(&mut task).await;

        assert_eq!(task.resolved_hosts.get(&host), Some(&vec![new]));
        let space = task.cell_search.search_space();
        assert!(
            !space.contains(&stale),
            "the dead address must go: {space:?}"
        );
        assert!(
            space.contains(&new),
            "the new address must be searched: {space:?}"
        );
        assert!(
            space.contains(&"10.0.0.7:4997".parse().unwrap()),
            "literals stay: {space:?}"
        );
    }

    /// #286, #786: a failed lookup keeps the last answer. A resolver that is
    /// briefly unreachable must not empty the search space of a gNB that may
    /// still be up.
    #[tokio::test]
    async fn a_failed_lookup_keeps_the_last_resolution() {
        let (mut task, host, stale) = task_with_a_stale_hostname();
        task.resolve_answers = Some(HashMap::new());

        run_one_round(&mut task).await;

        assert_eq!(task.resolved_hosts.get(&host), Some(&vec![stale]));
        let space = task.cell_search.search_space();
        assert!(space.contains(&stale), "the last answer stays: {space:?}");
        assert!(
            space.contains(&"10.0.0.7:4997".parse().unwrap()),
            "literals stay: {space:?}"
        );
    }

    #[test]
    fn test_assign_current_cell() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let rls_config = RlsTaskConfig {
            gnb_search_list: vec!["127.0.0.1:4997".parse().unwrap()],
            ..Default::default()
        };
        let mut task = RlsTask::new(task_base, rls_config);
        task.handle_assign_current_cell(1);
        assert!(task.serving_cell.is_none()); // Unknown cell
    }

    /// Issue #264: losing a cell must reach RRC as the cell being gone, after
    /// the RLF for a serving cell. RRC heard only the RLF, so its cell selector
    /// kept offering the dead cell.
    #[tokio::test]
    async fn a_lost_serving_cell_reaches_rrc_as_an_rlf_then_as_gone() {
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.serving_cell = Some(3);

        task.on_cell_lost(3).await;

        assert!(task.serving_cell.is_none());
        assert!(matches!(
            rrc_rx.try_recv(),
            Ok(TaskMessage::Message(RrcMessage::RadioLinkFailure {
                cause: RlfCause::SignalLostToConnectedCell
            }))
        ));
        match rrc_rx.try_recv() {
            Ok(TaskMessage::Message(RrcMessage::SignalChanged { cell_id, dbm })) => {
                assert_eq!(cell_id, 3);
                assert!(dbm < crate::rrc::cell_selection::CELL_LOST_THRESHOLD_DBM);
            }
            other => panic!("expected the cell reported gone, got {other:?}"),
        }
    }

    /// A non-serving cell's loss is no RLF, but RRC still learns it is gone.
    #[tokio::test]
    async fn a_lost_neighbour_reaches_rrc_as_gone_only() {
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.serving_cell = Some(1);
        task.on_cell_lost(4).await;
        assert_eq!(task.serving_cell, Some(1));
        assert!(matches!(
            rrc_rx.try_recv(),
            Ok(TaskMessage::Message(RrcMessage::SignalChanged {
                cell_id: 4,
                ..
            }))
        ));
        assert!(rrc_rx.try_recv().is_err());
    }

    // ── RLC mode selector (#15) ──────────────────────────────────────────────

    /// A bearer listed in `rlc_am_psis` gets an AM entity; everything else keeps
    /// the UM SN12 default, so a deployment that configures nothing is unchanged.
    #[test]
    fn only_a_configured_psi_gets_an_acknowledged_mode_entity() {
        let config = UeConfig {
            rlc_am_psis: vec![5],
            ..test_config()
        };
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());

        // `(drb_id, psi)`: the mode is decided by the PSI even though the entity is
        // keyed by the DRB identity, because `rlc_am_psis` is a list of sessions.
        assert_eq!(
            task.rlc_entity_for(5, 5).mode,
            RlcMode::AcknowledgedMode,
            "PSI 5 is configured for AM"
        );
        assert_eq!(
            task.rlc_entity_for(1, 1).mode,
            RlcMode::UnacknowledgedMode,
            "an unlisted PSI keeps the UM default"
        );
    }

    // ── DRB L2 configuration from the network (#681) ─────────────────────────

    /// What the gNB's DRB setup states for a bearer, as this UE's RRC task reads
    /// it: the gNB builder's `rlc-Config`, decoded.
    fn stated_rlc(
        mode: nextgsim_rrc::procedures::DrbRlcMode,
    ) -> nextgsim_rrc::procedures::ReceivedRlcConfig {
        use nextgsim_rrc::procedures::{drb_rlc_config, received_rlc_config};
        received_rlc_config(&drb_rlc_config(mode).expect("stated")).expect("received")
    }

    fn configure_rlc(task: &mut RlsTask, drb_id: i32, rlc: ReceivedRlcConfig) {
        task.configure_drb_l2(drb_id, None, Some(rlc), None);
    }

    /// #681: a gNB configured for AM on a session the UE's own configuration lists
    /// as UM still yields matching AM entities. The UE's entity is the one the
    /// received `rlc-Config` names, and it is the gNB's: an SDU the gNB's entity
    /// segments arrives whole, and the UE owes the STATUS report an AM peer polls
    /// for. Before, the UE ran UM from its own `rlc_am_psis` and read the gNB's
    /// AMD PDUs with the UM header.
    #[test]
    fn a_gnb_configured_for_am_on_a_session_the_ue_lists_as_um_yields_matching_am_entities_681() {
        use nextgsim_rrc::procedures::{DrbRlcMode, DRB_RLC_SN_SIZE};

        // The UE lists no session for AM: on its own it would build UM for PSI 1.
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        configure_rlc(&mut task, 1, stated_rlc(DrbRlcMode::Acknowledged));

        // The gNB's entity for the same bearer, as its RLS task builds it.
        let mut gnb = RlcEntity::new(RlcMode::from(DrbRlcMode::Acknowledged), DRB_RLC_SN_SIZE);
        let sdu: Vec<u8> = (0..400u32).map(|i| (i % 251) as u8).collect();
        gnb.submit_sdu(sdu.clone());

        let ue = task.rlc_entity_for(1, 1);
        assert_eq!(
            ue.mode,
            RlcMode::AcknowledgedMode,
            "the gNB's mode, not rlc_am_psis"
        );
        assert_eq!(
            ue.am_config(),
            RlcAmConfig::default(),
            "the stated parameters"
        );
        // Segmented, so the SI and SO fields of the AMD header are read too.
        while let Some(pdu) = gnb.build_pdu(150) {
            ue.receive_pdu_checked(&pdu)
                .expect("an AMD PDU the UE's entity parses");
        }
        assert_eq!(ue.poll_reassembled(), Some(sdu), "the SDU arrives whole");
        assert!(
            ue.build_status_pdu().is_some(),
            "the gNB polled, so the UE owes a STATUS report"
        );
    }

    /// #681: an entity that exists when the configuration arrives. One of another
    /// mode is dropped, and the next use creates the configured one; one of the
    /// same mode and SN length is kept, with the received parameters applied.
    #[test]
    fn a_running_rlc_entity_is_rebuilt_for_a_new_mode_and_reconfigured_otherwise_681() {
        use nextgsim_rrc::procedures::DrbRlcMode;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());

        // Created before any configuration, from the UE's own defaults: UM.
        task.rlc_entity_for(4, 1).submit_sdu(vec![1; 10]);
        configure_rlc(&mut task, 4, stated_rlc(DrbRlcMode::Acknowledged));
        let rebuilt = task.rlc_entity_for(4, 1);
        assert_eq!(rebuilt.mode, RlcMode::AcknowledgedMode);
        assert!(rebuilt.tx_buffer.is_empty(), "a new entity, not the UM one");

        // The same mode again, with other timers: reconfigured in place.
        rebuilt.submit_sdu(vec![2; 10]);
        let mut changed = stated_rlc(DrbRlcMode::Acknowledged);
        changed.parameters.t_status_prohibit = Some(Duration::from_millis(35));
        changed.parameters.poll_pdu = std::num::NonZeroU32::new(64);
        configure_rlc(&mut task, 4, changed);
        let kept = task.rlc_entity_for(4, 1);
        assert_eq!(kept.tx_buffer.len(), 1, "the running entity is kept");
        assert_eq!(
            kept.am_config(),
            changed.parameters,
            "with the new parameters"
        );

        // A modification without sn-FieldLength keeps the length in force; a
        // pairing RlcEntity::new would panic on is refused, not applied.
        let mut um = stated_rlc(DrbRlcMode::Unacknowledged);
        um.sn_size = None;
        task.drb_l2
            .get_mut(&4)
            .and_then(|c| c.rlc.as_mut())
            .expect("stored")
            .sn_size = SnSize::Sn18;
        configure_rlc(&mut task, 4, um);
        assert_eq!(
            task.rlc_entity_for(4, 1).mode,
            RlcMode::AcknowledgedMode,
            "UM at 18 bits is not applied"
        );
    }

    /// #681: the configuration outlives a re-establishment, which re-creates the
    /// RLC entities from it, and not a release, after which a DRB is new.
    #[tokio::test]
    async fn the_drb_configuration_survives_a_reestablishment_and_not_a_release_681() {
        use nextgsim_rrc::procedures::DrbRlcMode;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.handle_rls_message(RlsMessage::ConfigureDrbL2 {
            drb_id: 2,
            pdcp: None,
            rlc: Some(stated_rlc(DrbRlcMode::Acknowledged)),
            logical_channel: None,
        })
        .await;
        task.rlc_entity_for(2, 1);

        task.handle_rls_message(RlsMessage::ReestablishDrbs).await;
        assert_eq!(task.rlc_entity_for(2, 1).mode, RlcMode::AcknowledgedMode);

        task.handle_rls_message(RlsMessage::ReleaseDrbs).await;
        assert_eq!(
            task.rlc_entity_for(2, 1).mode,
            RlcMode::UnacknowledgedMode,
            "after a release the DRB has no configuration, and PSI 1 is not in rlc_am_psis"
        );
    }

    /// #938: RRC gets the COUNTs of the last packets with the CounterCheck they are for.
    /// Without `drb-pdcp` there are none.
    #[tokio::test]
    async fn rrc_gets_the_counts_of_the_drbs_938() {
        use nextgsim_rrc::procedures::counter_check::{CountMsb, CounterCheckData};
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        #[cfg(feature = "drb-pdcp")]
        {
            let mut gnb = Pdcp::new(nextgsim_pdcp::PdcpConfig::default());
            gnb.submit_sdu(&[0x45; 20], 0);
            gnb.submit_sdu(&[0x45; 20], 0);
            for pdu in gnb.take_transmittable(0) {
                task.pdcp_entity_for(3).receive_pdu(&pdu, 0).expect("a PDU");
            }
            for _ in 0..4 {
                task.pdcp_entity_for(3).submit_sdu(&[0x45; 20], 0);
            }
        }
        let asked = CounterCheckData {
            rrc_transaction_id: 1,
            drbs: vec![CountMsb {
                drb_id: 3,
                uplink: 0,
                downlink: 0,
            }],
        };
        task.handle_rls_message(RlsMessage::ReadDrbCounts {
            check: asked.clone(),
            established: vec![3],
        })
        .await;
        let Ok(TaskMessage::Message(RrcMessage::DrbCounts {
            check,
            established,
            counts,
        })) = rrc_rx.try_recv()
        else {
            panic!("no answer");
        };
        assert_eq!((check, established), (asked, vec![3]));
        let expected = CountInfo {
            drb_id: 3,
            uplink: 3,
            downlink: 1,
        };
        let expected = cfg!(feature = "drb-pdcp").then_some(expected);
        assert_eq!(counts, Vec::from_iter(expected));
    }

    /// #988: a released DRB loses its entities and configuration, one that is set up
    /// starts without those of before, and the session's uplink goes on its new DRB.
    #[tokio::test]
    async fn drbs_that_change_get_new_entities_988() {
        use nextgsim_rrc::procedures::DrbRlcMode;
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        let change = |released: &[i32], established: &[(i32, i32)]| {
            RlsMessage::ChangeDrbs(DrbChanges {
                released: released.to_vec(),
                established: established.to_vec(),
            })
        };
        task.handle_rls_message(change(&[], &[(1, 1), (17, 1), (2, 2)]))
            .await;
        task.configure_drb_l2(1, None, Some(stated_rlc(DrbRlcMode::Acknowledged)), None);
        for (drb, psi) in [(1, 1), (2, 2), (29, 29)] {
            task.rlc_entity_for(drb, psi).submit_sdu(vec![1]);
            #[cfg(feature = "drb-pdcp")]
            task.pdcp_entity_for(drb).submit_sdu(&[1], 0);
        }
        assert_eq!(task.drb_of_session(1), Some(1), "the first one");

        task.handle_rls_message(change(&[1, 17], &[(29, 1)])).await;
        let left: Vec<i32> = task.rlc_entities.keys().copied().collect();
        assert_eq!(left, vec![2], "DRB 29 is new too");
        #[cfg(feature = "drb-pdcp")]
        assert_eq!(task.pdcp_entities.keys().copied().collect::<Vec<_>>(), [2]);
        assert!(!task.drb_l2.contains_key(&1));
        assert_eq!(
            (task.psi_for_drb(29), task.drb_of_session(1)),
            (1, Some(29))
        );

        // DRB 1 is another session's now: session 1 does not fall back to it.
        task.handle_rls_message(change(&[29], &[(1, 3)])).await;
        assert_eq!(task.drb_of_session(1), None);
        assert_eq!(task.drb_of_session(3), Some(1));
        task.handle_rls_message(RlsMessage::ReleaseDrbs).await;
        assert_eq!(task.drb_of_session(1), Some(1));
    }

    /// #988: a downlink PDU that comes before the keys of its DRB waits for them, and
    /// makes no entity without keys. What waits is bounded, a PDU of the entities before
    /// a handover does not reach the new ones, and a release ends the hold.
    #[cfg(feature = "up-security")]
    #[tokio::test]
    async fn downlink_waits_for_the_keys_of_its_drb_988() {
        use nextgsim_pdcp::{
            Pdcp, PdcpConfig, PdcpSecurity, UpSecurity, DIRECTION_DOWNLINK, DIRECTION_UPLINK,
        };
        let keys = |tx_direction| PdcpSecurity {
            security: UpSecurity::new([1; 16], [2; 16], 2, Some(2)).expect("legal"),
            bearer: 2,
            tx_direction,
        };
        let install = || RlsMessage::InstallDrbSecurity {
            psi: 7,
            drb_id: 3,
            security: Some(Box::new(keys(DIRECTION_UPLINK))),
        };
        let set_up = || {
            RlsMessage::ChangeDrbs(DrbChanges {
                released: vec![3],
                established: vec![(3, 7)],
            })
        };
        let gnb: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let downlink = |n: u8| {
            let mut pdcp = Pdcp::new(PdcpConfig::default());
            pdcp.set_security(Some(keys(DIRECTION_DOWNLINK)));
            pdcp.submit_sdu(&[n; 20], 0);
            let mut rlc = vec![0u8];
            rlc.extend(pdcp.take_transmittable(0).remove(0));
            RlsTransport::new(1).create_data_transmission(3, Bytes::from(rlc))
        };
        let (task_base, _app_rx, mut nas_rx, _rrc_rx, _rls_rx) =
            UeTaskBase::new(test_config(), 256);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.cell_addresses.insert(1, gnb);
        task.transport.set_serving_endpoint(1);
        let mut to_nas = move || {
            let mut out = Vec::new();
            while let Ok(TaskMessage::Message(msg)) = nas_rx.try_recv() {
                if let NasMessage::UplinkDataDelivery { psi, data } = msg {
                    out.push((psi, *data.data().last().expect("a payload")));
                }
            }
            out
        };

        for msg in [RlsMessage::HoldDrbs, set_up()] {
            task.handle_rls_message(msg).await;
        }
        task.handle_pdu_transmission(gnb, &downlink(1)).await;
        assert!(task.pdcp_entities.is_empty() && task.rlc_entities.is_empty());
        task.handle_rls_message(install()).await;
        assert!(to_nas().is_empty(), "not before the end of the change");
        task.handle_rls_message(RlsMessage::ResumeDrbs).await;
        assert_eq!(to_nas(), [(7, 1)]);

        // A handover: a PDU of the source is not for the new entities
        task.handle_rls_message(RlsMessage::HoldDrbs).await;
        task.handle_pdu_transmission(gnb, &downlink(2)).await;
        for msg in [RlsMessage::ReestablishDrbs, set_up(), install()] {
            task.handle_rls_message(msg).await;
        }
        for n in 0..=HELD_DRB_PACKETS {
            task.handle_pdu_transmission(gnb, &downlink(3)).await;
            task.handle_data_pdu_delivery(7, OctetString::from_slice(&[n as u8]))
                .await;
        }
        let held = task.held_drb_data.as_ref().expect("held");
        assert_eq!(
            (held.uplink.len(), held.downlink.len()),
            (HELD_DRB_PACKETS, HELD_DRB_PACKETS)
        );
        task.handle_rls_message(RlsMessage::HoldDrbs).await;
        task.handle_rls_message(RlsMessage::ResumeDrbs).await;
        assert_eq!(to_nas(), [(7, 3)], "the same COUNT again is discarded");
        assert!(task.held_drb_data.is_none());

        task.handle_rls_message(RlsMessage::HoldDrbs).await;
        task.handle_pdu_transmission(gnb, &downlink(4)).await;
        task.handle_rls_message(RlsMessage::ReleaseDrbs).await;
        task.handle_rls_message(RlsMessage::ResumeDrbs).await;
        assert!(to_nas().is_empty() && task.pdcp_entities.is_empty());
    }

    /// #681 with `drb-pdcp`: the DRB's PDCP entity is created from the received
    /// `pdcp-Config`, here one that differs from the defaults in every field.
    #[cfg(feature = "drb-pdcp")]
    #[test]
    fn a_drb_pdcp_entity_is_created_from_the_received_configuration_681() {
        use nextgsim_pdcp::{PdcpConfig, PdcpSnSize};
        use nextgsim_rrc::procedures::rrc_reconfiguration::DrbIntegrityProtection;
        use nextgsim_rrc::procedures::{drb_pdcp_config, received_pdcp_config};

        let stated = PdcpConfig {
            sn_size: PdcpSnSize::Sn18,
            discard_timer_ms: Some(100),
            t_reordering_ms: Some(40),
            sn_gap_report: true,
        };
        let received = received_pdcp_config(
            &drb_pdcp_config(&stated, DrbIntegrityProtection::Disabled).expect("stated"),
        )
        .expect("received");
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        task.configure_drb_l2(3, received, None, None);
        assert_eq!(*task.pdcp_entity_for(3).config(), stated);
        assert_eq!(
            *task.pdcp_entity_for(4).config(),
            PdcpConfig::default(),
            "a DRB with no received configuration keeps the defaults"
        );
    }

    #[test]
    fn with_no_configuration_every_bearer_is_unacknowledged_mode() {
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        for psi in [1, 5, 15] {
            // The default DRB keeps the identity the PSI produced, so the two arguments
            // are the same number for every session this simulator sets up.
            assert_eq!(
                task.rlc_entity_for(psi, psi).mode,
                RlcMode::UnacknowledgedMode
            );
        }
    }

    /// #292 (seen on devtest1): the UE is attached to gNB A; A's pod is
    /// replaced by gNB B with the SAME STI (the NCI) at a new address. B's
    /// heartbeat ack must end the A cell (radio link failure to RRC) and map
    /// B as a new cell, so B's PDUs are accepted. Before, the cell was
    /// re-pointed inside the cell search only, the link layer stayed bound to
    /// A, and every PDU from B was dropped as "from unknown source".
    #[tokio::test]
    async fn a_serving_gnb_restarted_at_a_new_address_is_a_new_cell() {
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let a: SocketAddr = "10.0.0.1:4997".parse().unwrap();
        let b: SocketAddr = "10.0.0.2:4997".parse().unwrap();
        let mut task = RlsTask::new(
            task_base,
            RlsTaskConfig {
                gnb_search_list: vec![a],
                ..Default::default()
            },
        );
        let ack = nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60);
        task.handle_heartbeat_ack(a, &ack).await;
        task.handle_assign_current_cell(0);
        assert_eq!(task.serving_cell, Some(0));
        while rrc_rx.try_recv().is_ok() {}

        // The name now resolves to B only (what re-resolution installs).
        task.cell_search.set_search_space(vec![b]);
        task.handle_heartbeat_ack(b, &ack).await;

        assert_eq!(task.serving_cell, None, "the A cell is gone");
        assert_eq!(task.cell_addresses.get(&1), Some(&b), "B is a new cell");
        assert!(!task.cell_addresses.values().any(|addr| *addr == a));
        let mut rlf = false;
        while let Ok(msg) = rrc_rx.try_recv() {
            if matches!(
                msg,
                TaskMessage::Message(RrcMessage::RadioLinkFailure { .. })
            ) {
                rlf = true;
            }
        }
        assert!(rlf, "losing the serving cell is a radio link failure");
    }

    /// #345: a HeartbeatAck from an address outside the gNB search list, here
    /// bytes off the wire, is no cell: nothing reaches RRC and no address is
    /// learnt. The same ack from the searched address is a cell.
    #[tokio::test]
    async fn a_heartbeat_ack_from_outside_the_search_list_is_no_cell() {
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let gnb: SocketAddr = "10.0.0.1:4997".parse().unwrap();
        let stranger: SocketAddr = "10.9.9.9:4997".parse().unwrap();
        let mut task = RlsTask::new(
            task_base,
            RlsTaskConfig {
                gnb_search_list: vec![gnb],
                ..Default::default()
            },
        );
        while rrc_rx.try_recv().is_ok() {}
        let bytes = codec::encode(&RlsProtocolMessage::HeartbeatAck(
            nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60),
        ));
        task.handle_receive_rls_message(&bytes, stranger).await;
        assert!(task.cell_addresses.is_empty());
        assert_eq!(task.cell_search.cell_count(), 0);
        assert!(rrc_rx.try_recv().is_err(), "nothing reaches RRC");
        assert!(
            task.unknown_ack_sources.warned.contains(&stranger),
            "warned once"
        );

        task.handle_receive_rls_message(&bytes, gnb).await;
        assert_eq!(task.cell_addresses.get(&0), Some(&gnb));
        assert!(rrc_rx.try_recv().is_ok(), "the searched gNB is a cell");
    }

    /// #355 review: after `SetCRnti`, uplink RRC PDUs to the serving cell carry
    /// the C-RNTI on RLS, which is how a handover target recognises the arriving
    /// UE. A new serving cell clears it.
    #[tokio::test]
    async fn uplink_rrc_carries_the_handover_c_rnti_until_the_cell_changes() {
        let gnb = UdpSocket::bind("127.0.0.1:0").await.expect("gNB socket");
        let gnb_addr = gnb.local_addr().unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(
            task_base,
            RlsTaskConfig {
                gnb_search_list: vec![gnb_addr],
                ..Default::default()
            },
        );
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        let ack = nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60);
        task.handle_heartbeat_ack(gnb_addr, &ack).await;
        task.handle_rls_message(RlsMessage::AssignCurrentCell { cell_id: 0 })
            .await;
        task.handle_rls_message(RlsMessage::SetCRnti { c_rnti: 0x03E8 })
            .await;

        let mut buf = [0u8; 2048];
        let pdu = || OctetString::from_slice(&[0x10, 0x00]);
        task.handle_rrc_pdu_delivery(RrcChannel::UlDcch, 0, pdu())
            .await;
        let n = tokio::time::timeout(std::time::Duration::from_secs(2), gnb.recv(&mut buf))
            .await
            .expect("an uplink datagram")
            .unwrap();
        let Ok(RlsProtocolMessage::PduTransmission(t)) = nextgsim_rls::codec::decode(&buf[..n])
        else {
            panic!("not a PDU transmission");
        };
        assert_eq!(t.c_rnti, Some(0x03E8));

        task.handle_rls_message(RlsMessage::AssignCurrentCell { cell_id: 0 })
            .await;
        task.handle_rrc_pdu_delivery(RrcChannel::UlDcch, 0, pdu())
            .await;
        let n = tokio::time::timeout(std::time::Duration::from_secs(2), gnb.recv(&mut buf))
            .await
            .expect("an uplink datagram")
            .unwrap();
        let Ok(RlsProtocolMessage::PduTransmission(t)) = nextgsim_rls::codec::decode(&buf[..n])
        else {
            panic!("not a PDU transmission");
        };
        assert_eq!(t.c_rnti, None, "a new serving cell clears it");
    }

    /// #925: DCCH messages that are lost, repeated or swapped on the way. In the
    /// downlink RRC gets each one once and in order, and each is acknowledged at
    /// once. In the uplink an unacknowledged one is sent again.
    #[tokio::test]
    async fn dcch_messages_survive_loss_repetition_and_reordering_925() {
        use nextgsim_rls::RlsPduTransmission;
        let gnb = UdpSocket::bind("127.0.0.1:0").await.expect("gNB socket");
        let gnb_addr = gnb.local_addr().unwrap();
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let config = RlsTaskConfig {
            gnb_search_list: vec![gnb_addr],
            ..Default::default()
        };
        let mut task = RlsTask::new(task_base, config);
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        let ack = nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60);
        task.handle_heartbeat_ack(gnb_addr, &ack).await;
        task.handle_rls_message(RlsMessage::AssignCurrentCell { cell_id: 0 })
            .await;
        while rrc_rx.try_recv().is_ok() {}
        async fn received(gnb: &UdpSocket) -> RlsProtocolMessage {
            let mut buf = [0u8; 2048];
            let n = tokio::time::timeout(Duration::from_secs(2), gnb.recv(&mut buf))
                .await
                .expect("a datagram")
                .unwrap();
            nextgsim_rls::codec::decode(&buf[..n]).unwrap()
        }

        let mut sender = SrbSender::default();
        let messages: Vec<RlsPduTransmission> = (1..=3u8)
            .map(|id| {
                let dcch = RrcChannel::DlDcch as u32;
                let mut m =
                    RlsPduTransmission::rrc(0x10, u32::from(id), dcch, Bytes::from(vec![id]));
                sender.send(&mut m, Instant::now());
                m
            })
            .collect();
        for index in [0, 2, 2, 1, 0] {
            let message = RlsProtocolMessage::PduTransmission(messages[index].clone());
            task.process_rls_message(message, gnb_addr).await;
            let RlsProtocolMessage::PduTransmissionAck(ack) = received(&gnb).await else {
                panic!("an acknowledgement");
            };
            assert_eq!(ack.pdu_ids, [messages[index].pdu_id]);
        }
        let mut delivered = Vec::new();
        while let Ok(TaskMessage::Message(m)) = rrc_rx.try_recv() {
            if let RrcMessage::DownlinkRrcDelivery { pdu, .. } = m {
                delivered.extend_from_slice(pdu.data());
            }
        }
        assert_eq!(delivered, [1, 2, 3]);

        for octet in [7u8, 8] {
            task.handle_rrc_pdu_delivery(RrcChannel::UlDcch, 1, OctetString::from_slice(&[octet]))
                .await;
        }
        let mut sent = Vec::new();
        for _ in 0..2 {
            match received(&gnb).await {
                RlsProtocolMessage::PduTransmission(m) => sent.push(m),
                other => panic!("an uplink message, got {other:?}"),
            }
        }
        // The first one is lost, the second is acknowledged.
        let ack = nextgsim_rls::RlsPduTransmissionAck::with_pdu_ids(0x10, vec![sent[1].pdu_id]);
        task.process_rls_message(RlsProtocolMessage::PduTransmissionAck(ack), gnb_addr)
            .await;
        tokio::time::sleep(nextgsim_rls::srb_link::INITIAL_RETRANSMIT).await;
        task.poll_srb_senders().await;
        let RlsProtocolMessage::PduTransmission(again) = received(&gnb).await else {
            panic!("the first message again");
        };
        assert_eq!((again.pdu_id, &again.pdu[..]), (sent[0].pdu_id, &[7u8][..]));

        // A new connection request ends the wait for the old connection.
        task.handle_rrc_pdu_delivery(RrcChannel::UlCcch, 1, OctetString::from_slice(&[0]))
            .await;
        assert!(!task.srb_senders[&0].is_waiting());
    }

    /// #921, TS 38.322 §5.3.2: SDUs that are never acknowledged on an AM bearer are one
    /// radio link failure to RRC, not one for each SDU or each poll.
    #[tokio::test]
    async fn an_am_bearer_without_acknowledgements_is_one_radio_link_failure_921() {
        use nextgsim_rlc::RlcAmConfig;
        let config = UeConfig {
            rlc_am_psis: vec![1, 2],
            ..test_config()
        };
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let mut task = RlsTask::new(task_base, RlsTaskConfig::default());
        for drb_id in [1, 2] {
            let rlc = task.rlc_entity_for(drb_id, drb_id);
            rlc.apply_am_config(RlcAmConfig {
                t_poll_retransmit: Some(Duration::from_millis(1)),
                max_retx_threshold: 2.try_into().unwrap(),
                ..Default::default()
            });
            rlc.submit_sdu(vec![0x45; 20]);
            while rlc.build_pdu(MAC_GRANT_BYTES).is_some() {}
        }
        let mut failures = Vec::new();
        for _ in 0..6 {
            tokio::time::sleep(Duration::from_millis(3)).await;
            task.poll_rlc_timers().await;
            let mut now = 0;
            while let Ok(msg) = rrc_rx.try_recv() {
                assert!(matches!(
                    msg,
                    TaskMessage::Message(RrcMessage::RadioLinkFailure {
                        cause: RlfCause::MaxRetransmissions
                    })
                ));
                now += 1;
            }
            failures.push(now);
        }
        // Sent again for the first time with RETX_COUNT 0
        assert_eq!(failures, [0, 0, 1, 0, 0, 0]);
    }

    /// #919: a STATUS report that NACKs an SDU is acted on at once, not at the
    /// next 500 ms tick. The SDUs a full transmitting window held back go out the
    /// same way when a report opens it.
    #[tokio::test]
    async fn a_status_report_is_acted_on_from_the_receive_path_919() {
        use nextgsim_rrc::procedures::DrbRlcMode;
        let gnb = UdpSocket::bind("127.0.0.1:0").await.expect("gNB socket");
        let gnb_addr = gnb.local_addr().unwrap();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let mut task = RlsTask::new(
            task_base,
            RlsTaskConfig {
                gnb_search_list: vec![gnb_addr],
                ..Default::default()
            },
        );
        task.socket = Some(Arc::new(UdpSocket::bind("127.0.0.1:0").await.unwrap()));
        let ack = nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60);
        task.handle_heartbeat_ack(gnb_addr, &ack).await;
        task.handle_rls_message(RlsMessage::AssignCurrentCell { cell_id: 0 })
            .await;
        configure_rlc(&mut task, 1, stated_rlc(DrbRlcMode::Acknowledged));

        // Two SDUs of the bearer have gone out, and the first is lost.
        let rlc = task.rlc_entity_for(1, 1);
        rlc.submit_sdu(vec![0x45; 20]);
        rlc.submit_sdu(vec![0x46; 20]);
        while rlc.build_pdu(MAC_GRANT_BYTES).is_some() {}

        let nack =
            nextgsim_rlc::RlcStatusPdu::with_nacks(2, vec![nextgsim_rlc::RlcStatusNack::sdu(0)]);
        rlc.receive_pdu(&nack.encode_sn12());
        task.send_pending_am_pdus(1).await;

        let mut buf = [0u8; 2048];
        let n = tokio::time::timeout(std::time::Duration::from_secs(2), gnb.recv(&mut buf))
            .await
            .expect("the retransmission")
            .unwrap();
        let Ok(RlsProtocolMessage::PduTransmission(t)) = nextgsim_rls::codec::decode(&buf[..n])
        else {
            panic!("not a PDU transmission");
        };
        assert_eq!(nextgsim_rlc::RlcAmPdu::decode_sn12(&t.pdu).unwrap().sn, 0);
    }

    /// #337: a serving gNB that restarted at the SAME address (same NCI, so the
    /// same STI) answers with a new incarnation. That ends the serving cell with a
    /// radio link failure, as a real radio's missing grants would, and the
    /// restarted gNB is a new cell at the same address. Before, the UE never
    /// noticed and sent uplink to a gNB with no context for it, forever.
    #[tokio::test]
    async fn a_serving_gnb_restarted_at_the_same_address_is_a_radio_link_failure() {
        let (task_base, _app_rx, _nas_rx, mut rrc_rx, _rls_rx) = UeTaskBase::new(test_config(), 16);
        let a: SocketAddr = "10.0.0.1:4997".parse().unwrap();
        let mut task = RlsTask::new(
            task_base,
            RlsTaskConfig {
                gnb_search_list: vec![a],
                ..Default::default()
            },
        );
        let before = nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60).with_incarnation(1);
        task.handle_heartbeat_ack(a, &before).await;
        task.handle_assign_current_cell(0);
        while rrc_rx.try_recv().is_ok() {}
        task.handle_heartbeat_ack(a, &before).await;
        assert_eq!(
            task.serving_cell,
            Some(0),
            "same incarnation: nothing happens"
        );

        let after = nextgsim_rls::RlsHeartbeatAck::with_dbm(0x10, -60).with_incarnation(2);
        task.handle_heartbeat_ack(a, &after).await;
        assert_eq!(
            task.serving_cell, None,
            "the old incarnation's cell is gone"
        );
        assert_eq!(
            task.cell_addresses.get(&1),
            Some(&a),
            "a new cell, same address"
        );
        let mut rlf = false;
        while let Ok(msg) = rrc_rx.try_recv() {
            rlf |= matches!(
                msg,
                TaskMessage::Message(RrcMessage::RadioLinkFailure { .. })
            );
        }
        assert!(rlf, "losing the serving cell is a radio link failure");
    }

    #[test]
    fn test_reset_sti() {
        let config = test_config();
        let (task_base, _app_rx, _nas_rx, _rrc_rx, _rls_rx) = UeTaskBase::new(config, 16);
        let rls_config = RlsTaskConfig {
            gnb_search_list: vec!["127.0.0.1:4997".parse().unwrap()],
            ..Default::default()
        };
        let mut task = RlsTask::new(task_base, rls_config);
        let old_sti = task.sti;
        task.handle_reset_sti();
        assert_ne!(task.sti, old_sti);
        assert!(task.serving_cell.is_none());
        assert_eq!(task.cell_count(), 0);
    }
}
