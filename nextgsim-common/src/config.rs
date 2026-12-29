//! Configuration structures for gNB and UE
//!
//! This module provides configuration types for the nextgsim simulator,
//! including gNB (gNodeB) and UE (User Equipment) configurations.

use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config_keys::{self, WithoutEffect};
use crate::geo::{GeoLocation, Place};
use crate::types::{NetworkSlice, Plmn, SNssai, Supi};

/// AMF (Access and Mobility Management Function) configuration.
///
/// Defines the connection parameters for an AMF that the gNB connects to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmfConfig {
    /// The AMF: a literal IP address, or a hostname (issue #286).
    ///
    /// A hostname (e.g. a Kubernetes Service name) is resolved when the gNB
    /// connects and again on every reconnect, and is re-checked while the
    /// association is up, so an AMF that restarts at a new address is found
    /// again without restarting the gNB. See [`AmfConfig::peer`].
    pub address: String,
    /// SCTP port of the AMF (typically 38412)
    pub port: u16,
    /// The further IP addresses of an AMF that has several (SCTP multi-homing, TS 38.412 §7),
    /// such as `["192.168.1.2"]`. The kernel transport names them all when it connects, and the
    /// kernel moves the association to another one when a path fails: NGAP and the UEs do not
    /// notice. The userspace transport has one path, so a gNB that uses it does not start with
    /// this set. See [`AmfConfig::secondary_socket_addrs`].
    #[serde(default)]
    pub secondary_addresses: Vec<String>,
    /// With DTLS on N2: the DNS name in the certificate of this AMF, in place of
    /// [`N2SecurityConfig::amf_name`]. For a gNB with several AMFs.
    #[serde(default)]
    pub certificate_name: Option<String>,
}

impl AmfConfig {
    /// [`Self::secondary_addresses`] with their port, or why one cannot be used. SCTP has one
    /// port for all addresses of an endpoint (RFC 9260 §1.3), so another one than [`Self::port`]
    /// is refused, as is the other IP version than that of `local`, the gNB's N2 address.
    pub fn secondary_socket_addrs(&self, local: IpAddr) -> Result<Vec<SocketAddr>, String> {
        self.secondary_addresses
            .iter()
            .map(|text| {
                let address = match text.parse::<IpAddr>() {
                    Ok(ip) => SocketAddr::new(ip, self.port),
                    Err(_) => text
                        .parse::<SocketAddr>()
                        .map_err(|_| format!("secondary address {text:?} is not an IP address"))?,
                };
                if address.port() != self.port {
                    return Err(format!(
                        "secondary address {text:?} has another port than the AMF ({})",
                        self.port
                    ));
                }
                if address.is_ipv4() != local.is_ipv4() {
                    return Err(format!(
                        "secondary address {text:?} is not of the IP version of ngap_ip {local}"
                    ));
                }
                Ok(address)
            })
            .collect()
    }

    /// Creates a new AMF configuration.
    ///
    /// # Arguments
    /// * `address` - IP address or hostname of the AMF
    /// * `port` - SCTP port of the AMF
    pub fn new(address: impl std::fmt::Display, port: u16) -> Self {
        Self {
            address: address.to_string(),
            port,
            secondary_addresses: Vec::new(),
            certificate_name: None,
        }
    }

    /// The AMF endpoint as a [`crate::peer_addr::PeerAddr`] on `port`.
    pub fn peer(&self) -> Result<crate::peer_addr::PeerAddr, String> {
        match crate::peer_addr::PeerAddr::parse(&self.address, self.port)? {
            // `address` carries no port of its own; `port` is authoritative.
            crate::peer_addr::PeerAddr::Literal(sa) => Ok(crate::peer_addr::PeerAddr::Literal(
                std::net::SocketAddr::new(sa.ip(), self.port),
            )),
            crate::peer_addr::PeerAddr::Host(h, _) => {
                Ok(crate::peer_addr::PeerAddr::Host(h, self.port))
            }
        }
    }
}

/// Default downlink ARFCN: `absoluteFrequencySSB` of a 3.5 GHz n78 cell.
///
/// Named rather than `Default::default()`'s zero, because ARFCN 0 is a legal value that
/// would bind every `KgNB*` to a frequency nobody configured — and both ends would
/// still agree, so nothing would notice.
fn default_dl_arfcn() -> u32 {
    632_448
}

/// Serving-cell SS-RSRP the gNB reports in an NRPPa E-CID measurement result.
///
/// -85 dBm, a healthy mid-cell reading. Named rather than left to `i32`'s zero,
/// because 0 dBm is above `ValueRSRP-NR`'s -31 dBm ceiling and would be clamped
/// to the maximum — telling an LMF the UE is effectively on top of the antenna.
fn default_nrppa_serving_rsrp_dbm() -> i32 {
    -85
}

/// TRP identities the gNB reports for TRP Information Exchange.
///
/// One TRP, id 1: this simulator radiates a single cell from a single logical
/// point. Id 1 and not 0 because `TRP-ID ::= INTEGER (1..maxnoTRPs, ...)` excludes
/// 0 (TS 38.455 §9.2.23) — an id of 0 cannot be encoded at all. And not
/// `Vec::default()`'s empty list, which would encode a node with no reference
/// points, a claim about the deployment rather than an absence of configuration.
fn default_nrppa_trp_ids() -> Vec<u16> {
    vec![1]
}

/// The NKEF live tees' settings (nextgsim#488).
///
/// - `supi`: the subscriber NKEF asks amfd about. It comes from this config, not
///   from the network: an AMF answer about it is a round trip, not an
///   independent identification (the demo's echo caveat).
/// - `amf_sbi_uri`: amfd's SBI root (`http://host:port`, h2c). Unset: no `sba`
///   domain at all, the NRF poll included.
/// - `nrf_uri`: the NRF's SBI root, polled every `nrf_poll_secs` for
///   `nf_types`. `https://` uses the `NEXTGCORE_NRF_TLS_*` settings
///   (nextgcore#1617, `nextgsim_sbi_client::tls`).
/// - `budget_tokens`: the hard cap on one bundle.
/// - `history_max`, `history_subjects_max` and `congestion_debounce_windows`:
///   what demo `d447f-nkef-knowledge` (nextgsim#491) keeps of what changed.
/// - `consumers` and `max_budget_tokens`: who may read which knowledge source in
///   that demo, and the largest budget a retrieval may ask for. Nobody reads a
///   source that is not listed for them.
///
/// NKEF opens no listener: amfd's notify URI points at a closed loopback port,
/// because only the subscribe answer's `reportList` is read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct NkefLiveConfig {
    /// The subscriber NKEF asks amfd about.
    pub supi: Option<String>,
    /// amfd's SBI root.
    pub amf_sbi_uri: Option<String>,
    /// The NRF's SBI root.
    pub nrf_uri: Option<String>,
    /// Seconds between NRF discovery polls.
    pub nrf_poll_secs: u64,
    /// The NF types the NRF poll discovers.
    pub nf_types: Vec<String>,
    /// The hard token cap on one bundle.
    pub budget_tokens: usize,
    /// Changes kept per cell, UE or NF instance; the oldest go first.
    pub history_max: usize,
    /// Cells, UEs and NF instances whose changes are kept.
    pub history_subjects_max: usize,
    /// Load windows in a row a congestion level must be seen in to count.
    pub congestion_debounce_windows: u32,
    /// Who may read which knowledge source.
    pub consumers: Vec<NkefConsumerConfig>,
    /// The largest token budget of one retrieval.
    pub max_budget_tokens: usize,
}

/// One consumer of the knowledge sources (nextgsim#491). Its name is its own
/// claim: nothing authenticates it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NkefConsumerConfig {
    /// 1 to 32 of `a-z`, `0-9` and `-`.
    pub name: String,
    /// `internal` or `external`.
    pub class: String,
    /// Any of `nrf-profiles`, `ran-load`, `network-changes` and
    /// `handover-boundary`; an external consumer only `ran-load` and
    /// `network-changes`.
    pub sources: Vec<String>,
}

impl Default for NkefLiveConfig {
    fn default() -> Self {
        Self {
            supi: None,
            amf_sbi_uri: None,
            nrf_uri: None,
            nrf_poll_secs: 5,
            nf_types: ["AMF", "SMF", "AUSF", "UDM", "PCF", "NSSF", "BSF"]
                .map(String::from)
                .to_vec(),
            budget_tokens: 400,
            history_max: 64,
            history_subjects_max: 256,
            congestion_debounce_windows: 2,
            consumers: Vec::new(),
            max_budget_tokens: 4096,
        }
    }
}

/// The D441A RAN congestion exporter's settings (nextgsim#465, demo
/// `d441a-congestion-loop`).
///
/// Read only while that demo is active (the `demo-d441a-congestion-loop` gNB
/// build with the `demo:` block on); otherwise ignored, so the block is inert in a
/// default build and a default config. While the demo is active,
/// `cell_capacity_mbps` and `nrf_uri` are required and startup fails without them.
///
/// - `cell_capacity_mbps`: the cell's downlink capacity C. **A simulator
///   construct**: the gNB has no PHY or scheduler, so C is configured, and the
///   downlink is served through one FIFO drained at C bps.
/// - `queue_limit_bytes`: the FIFO's drop-tail limit.
/// - `window_ms`: the measurement and export window.
/// - `prediction_horizon_ms`: how far ahead mode `prediction` extrapolates.
/// - `nrf_uri`: the NRF's SBI root; the exporter registers there as an AF and
///   takes its access tokens from it. `https://` uses the `NEXTGCORE_NRF_TLS_*`
///   settings and presents this gNB's certificate (nextgcore#1617).
/// - `nwdaf_uri`: nwdafd's SBI root, skipping NRF discovery when set.
/// - `nf_instance_id`: the AF instance id the exporter registers under.
/// - `cca_key_file`: the ES256 client-assertion key (hex scalar), created when
///   absent.
/// - `cca_public_jwk_dir`: when set, the public JWK is written there as
///   `<nf_instance_id>.jwk` for an NRF that reads its trusted keys from a directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CongestionExportConfig {
    /// Cell downlink capacity C, Mbps.
    pub cell_capacity_mbps: Option<f64>,
    /// Drop-tail limit of the downlink FIFO, octets.
    pub queue_limit_bytes: usize,
    /// Measurement and export window, ms.
    pub window_ms: u64,
    /// Prediction horizon, ms.
    pub prediction_horizon_ms: u64,
    /// The NRF's SBI root.
    pub nrf_uri: Option<String>,
    /// nwdafd's SBI root (skips discovery).
    pub nwdaf_uri: Option<String>,
    /// The AF instance id registered at the NRF.
    pub nf_instance_id: String,
    /// The CCA signing key file.
    pub cca_key_file: std::path::PathBuf,
    /// Where to publish the public JWK, if anywhere.
    pub cca_public_jwk_dir: Option<std::path::PathBuf>,
}

impl Default for CongestionExportConfig {
    fn default() -> Self {
        Self {
            cell_capacity_mbps: None,
            queue_limit_bytes: 200_000,
            window_ms: 1000,
            prediction_horizon_ms: 5000,
            nrf_uri: None,
            nwdaf_uri: None,
            nf_instance_id: "6b1d7e3c-0000-4000-8000-00000000441a".to_string(),
            cca_key_file: std::path::PathBuf::from("/tmp/nextgsim-d441a-cca.key"),
            cca_public_jwk_dir: None,
        }
    }
}

/// The gNB's per QoS flow QoS monitoring (TS 23.501 §5.33.3.2, TS 38.415
/// §5.4.1.1 / §5.4.2.1, nextgsim#509).
///
/// **Off by default.** With `enabled: false` the gNB is a node that does not
/// support QoS monitoring: a QoS Monitoring Packet (QMP = 1) is ignored as
/// TS 38.415 §5.5.3.8 says, and nothing on N3 changes. With it on, the gNB answers
/// a QMP only for a QoS flow the SMF asked it to monitor (the NGAP QoS Monitoring
/// Request, TS 38.413 §9.3.1.12): the 3GPP gate, which this switch does not
/// bypass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct QosMonitoringConfig {
    /// Whether this gNB supports QoS monitoring at all.
    pub enabled: bool,
    /// How long, in milliseconds, a QMP response waits for an uplink packet of the
    /// same QoS flow to ride on before the gNB sends it in a dummy UL G-PDU (no
    /// T-PDU). TS 23.501 §5.33.3.2 NOTE 1 leaves the moment to the NG-RAN; 0 sends
    /// the dummy at once.
    pub dummy_response_after_ms: u64,
    /// The RAN part of the DL packet delay to report in the DL Delay Result
    /// (TS 38.415 §5.5.3.14), in milliseconds. The simulator does not measure its
    /// own radio delay, so this is a stated value, not a measurement. Unset: no
    /// DL Delay Result is sent.
    pub ran_dl_delay_ms: Option<u32>,
    /// The RAN part of the UL packet delay for the UL Delay Result (§5.5.3.16),
    /// in milliseconds; a stated value like `ran_dl_delay_ms`. Unset: none sent.
    pub ran_ul_delay_ms: Option<u32>,
}

impl Default for QosMonitoringConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dummy_response_after_ms: 10,
            ran_dl_delay_ms: None,
            ran_ul_delay_ms: None,
        }
    }
}

/// A Network Slice AS Group (NSAG, TS 23.501 §5.15.14): slices that a UE treats alike when it
/// chooses a cell or a random access resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SliceGroup {
    /// The NSAG ID.
    pub id: u8,
    /// At least one S-NSSAI.
    pub slices: Vec<SNssai>,
}

/// gNB (gNodeB) configuration.
///
/// Contains all configuration parameters for a 5G base station.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GnbConfig {
    /// NR Cell Identity (36-bit value)
    pub nci: u64,
    /// gNB ID length in bits (22-32)
    pub gnb_id_length: u8,
    /// Public Land Mobile Network identifier
    pub plmn: Plmn,
    /// Tracking Area Code (24-bit)
    pub tac: u32,
    /// Network Slice Selection Assistance Information
    pub nssai: Vec<SNssai>,
    /// The slice groups (NSAG) of the tracking area, which the gNB names to the AMF in the NG
    /// SETUP REQUEST and the RAN CONFIGURATION UPDATE. Their slices are of `nssai`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slice_groups: Vec<SliceGroup>,
    /// List of AMF configurations
    pub amf_configs: Vec<AmfConfig>,
    /// IP address for RLS link layer
    pub link_ip: IpAddr,
    /// IP address for NGAP interface
    pub ngap_ip: IpAddr,
    /// IP address for GTP-U interface
    pub gtp_ip: IpAddr,
    /// Advertised GTP IP address (for NAT scenarios)
    pub gtp_advertise_ip: Option<IpAddr>,
    /// TNGRELOCoverall in seconds. Two guards use it:
    /// - at the source of an N2 handover, from the HANDOVER COMMAND being forwarded
    ///   to the UE until the AMF's UE Context Release Command (TS 38.413 §8.4.1.2,
    ///   §8.3.3.4). On expiry the gNB requests the release of the UE context. The
    ///   value must cover UE synchronisation at the target, Handover Notify, the
    ///   SMF path switch and the source release;
    /// - after a UE Context Release Request, how long the gNB waits for the UE
    ///   Context Release Command before releasing the context locally.
    ///
    /// TS 38.413 names the timer and leaves the value to the operator; 5 s is
    /// the default here.
    #[serde(default = "default_tngreloc_overall_secs")]
    pub ngap_tngreloc_overall_secs: u64,
    /// TNGRELOCprep in seconds: how long handover preparation may stay in flight before
    /// it is cancelled and the UE stays on the source cell (TS 38.413 §8.4.1.2).
    #[serde(default = "default_tngreloc_prep_secs")]
    pub ngap_tngreloc_prep_secs: u64,
    /// How long, in seconds, a UE the cell no longer hears may take to come back
    /// before the gNB asks the AMF to release it (TS 23.502 §4.2.6 step 1, cause
    /// radio-connection-with-ue-lost). It counts from the loss itself, which is
    /// noticed 2 to 2.5 s after the UE's last heartbeat.
    ///
    /// The value must cover the UE's own recovery, an RRC re-establishment within
    /// T311 and T301 (TS 38.331 §5.3.7). 0 is refused.
    #[serde(default = "default_radio_link_loss_guard_secs")]
    pub radio_link_loss_guard_secs: u64,
    /// UPF GTP-U address for data plane forwarding (if None, uses loopback mode).
    ///
    /// An IP address or a hostname (issue #286). Only the presence of a value
    /// and the fallback session path read it: a PDU session's uplink goes to
    /// the UPF transport address the AMF signals in PDU Session Resource Setup,
    /// so a UPF that restarts at a new address is followed without this.
    #[serde(default)]
    pub upf_addr: Option<String>,
    /// UPF GTP-U port (default: 2152)
    #[serde(default = "default_gtp_port")]
    pub upf_port: u16,
    /// GTP-U Echo Request period in seconds for N3 path supervision
    /// (TS 29.281 §7.2.1). **0, the default, disables the prober**, so the
    /// datapath is byte-for-byte unchanged until an operator asks for it.
    ///
    /// A runtime switch and not a cargo feature, deliberately: CI runs
    /// `cargo test --workspace` with default features, so a feature-gated prober
    /// would ship without ever being compiled by the gate that is supposed to
    /// cover it.
    #[serde(default)]
    pub gtpu_echo_period_secs: u64,
    /// The DSCP of uplink G-PDUs on N3 by the 5QI of their QoS flow (TS 38.414
    /// §5.4). A 5QI that is not listed has the default DSCP: 46 for voice and
    /// signalling (1, 5, 65, 69), 34, 26 or 18 for the other GBR 5QIs up to 75, 40
    /// for 7 and the delay-critical ones, 10 for 6 and 8, and 0 otherwise. `{}`,
    /// the default, uses the default for every 5QI.
    #[serde(default)]
    pub n3_dscp: std::collections::BTreeMap<u16, u8>,
    /// Per QoS flow QoS monitoring on N3 (nextgsim#509). Off by default; see
    /// [`QosMonitoringConfig`].
    #[serde(default)]
    pub qos_monitoring: QosMonitoringConfig,
    /// The userspace delay relay the gNB's N3 runs through in demo D443A
    /// (nextgsim#795). Read only by a gNB built with the
    /// `demo-d443a-edge-budget` feature and with that demo active; otherwise
    /// ignored. Absent by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n3_relay: Option<N3RelayConfig>,
    /// Consecutive unanswered Echo supervision periods after which the N3 path is
    /// declared down (TS 23.007 §20.3.1 N3-REQUESTS). Default 3.
    #[serde(default = "default_gtpu_echo_max_misses")]
    pub gtpu_echo_max_misses: u32,
    /// User-inactivity release (TS 23.502 §4.2.6, TS 38.413 §8.3.2): when no
    /// user-plane packet has been forwarded for a UE with a PDU session, in
    /// either direction, for this many seconds, the gNB sends UE CONTEXT RELEASE
    /// REQUEST with cause "user-inactivity" (§9.3.1.2) and the UE goes to
    /// CM-IDLE through the AMF's release. **Absent (the default) disables it**:
    /// a UE then reaches CM-IDLE only through `ue-release` or a lost radio link,
    /// as before #352.
    #[serde(default)]
    pub inactivity_timer_secs: Option<u64>,
    /// Period in milliseconds at which the gNB broadcasts system information on
    /// BCCH: the MIB every period and SIB1 every second period, matching the
    /// TS 38.331 §5.2.1 default cadence (MIB 80 ms, SIB1 160 ms).
    ///
    /// **0 disables the broadcast**, which is the pre-#21 behaviour: no BCCH
    /// traffic at all and UEs discovering cells from RLS heartbeats only. A UE
    /// with AS security on does not use such a cell (#972).
    #[serde(default = "default_si_broadcast_period_ms")]
    pub si_broadcast_period_ms: u64,
    /// Accept a raw NAS PDU on UL-DCCH from a UE that never sent an
    /// `RRCSetupComplete`, auto-creating its context and forwarding the NAS as an
    /// Initial UE Message (issue #30, criterion 6).
    ///
    /// **`false`, the default, is strict**: TS 38.331 §5.3.3 carries the initial
    /// NAS inside `RRCSetupComplete`, so a UE that skips the establishment
    /// handshake fails to attach rather than being helped along. This gNB's own UE
    /// performs the real handshake since #30 wired the library `RrcTask` into the
    /// binary, so the leniency no longer serves the matched pair — it only hides a
    /// non-conformant peer, which is exactly what a conformance simulator must not
    /// do.
    ///
    /// Set it to `true` for interop with a third-party UE simulator that sends
    /// bare NAS on DCCH. A transitional switch: the honest reading of a UE that
    /// needs it is that the UE has a defect.
    ///
    /// A runtime switch rather than a cargo feature, for the reason recorded for
    /// `gtpu_echo_period_secs`: CI compiles default features only.
    #[serde(default)]
    pub accept_raw_nas_on_dcch: bool,
    /// `physCellId` of a secondary cell to configure on each UE
    /// (`sCellToAddModList`, TS 38.331 §5.3.5.5.9), sent once per UE after its
    /// first RRCReconfiguration.
    ///
    /// **`None`, the default, adds no SCell**, which is the pre-#112 behaviour.
    /// The only thing the UE does with an SCell is measure event A6 against it
    /// (§5.5.4.7): carrier aggregation itself — per-SCell BWP, MAC/PHY
    /// aggregation, `sCellState` activation, PUCCH SCell — is not modelled, so
    /// this configures a measurement reference and not a second carrier. Point it
    /// at the `physCellId` of another cell the UE can hear; pointing it at the
    /// UE's own serving cell configures nothing, since no cell is its own SCell.
    ///
    /// A runtime switch rather than a cargo feature, for the reason already
    /// recorded for `gtpu_echo_period_secs`: CI compiles default features only.
    #[serde(default)]
    pub scell_phys_cell_id: Option<u16>,
    /// Arm conditional handover: nominate the configured intra-frequency neighbours as
    /// CHO candidates (TS 38.331 §5.3.5.13, issue #160).
    ///
    /// Off by default, and a runtime switch rather than a cargo feature for the reason
    /// already recorded for `scell_phys_cell_id`: CI compiles default features only.
    /// Arming CHO changes what the UE does on its own -- it executes a handover with no
    /// further signalling -- so it must be asked for.
    ///
    /// The candidates come from `reselection.intra_freq_neighbours`, the neighbours this
    /// gNB already broadcasts in SIB3. A second list would let the two disagree about
    /// which neighbours exist.
    #[serde(default)]
    pub conditional_handover: bool,
    /// Whether this gNB's network configuration supports IMS voice over NR.
    ///
    /// The input to the UE Radio Capability Check (TS 38.413 §8.14.2): the gNB
    /// answers the AMF's IMS Voice Support Indicator "supported" only when this is
    /// set AND the UE's radio capability declares `voiceOverNR` (TS 38.331 §6.3.3,
    /// `IMS-ParametersFRX-Diff`). Off by default: a deployment without an IMS that
    /// can carry voice must not tell the AMF that voice over PS is possible.
    #[serde(default)]
    pub ims_voice_over_nr: bool,
    /// Emergency areas this cell is in (Emergency Area ID, 24 bits, TS 38.413
    /// §9.3.1.48). A public warning whose Warning Area List names one of them is
    /// broadcast here. Empty by default: the cell is then reached by its cell
    /// identity, its tracking area, or a warning without an area.
    #[serde(default)]
    pub emergency_area_ids: Vec<u32>,
    /// The ARP priority level (1 to 15) that the core gives the QoS flows of emergency
    /// services. While a UE has such a flow, no roaming and no access restriction applies
    /// to it (TS 38.413 §8.3.1.2, TS 23.501 §5.16.4.3). `None`: no flow lifts them.
    #[serde(default)]
    pub emergency_arp_priority_level: Option<u8>,
    /// `a3-Offset` in dB for the CHO execution condition (TS 38.331 §5.5.4.4).
    ///
    /// The neighbour must beat the serving cell by this much. Defaults to 3 dB, the
    /// value the UE's own A3 measurement configuration uses, so an armed candidate and
    /// a measurement report agree about what "better" means.
    ///
    /// Signalled in `a3-Offset` as 0.5 dB units (TS 38.331 §6.3.2), so -15..15 dB
    /// in 0.5 dB steps can reach the UE's measurement configuration (#359).
    #[serde(default = "default_cho_a3_offset_db")]
    pub cho_a3_offset_db: f64,
    /// Hysteresis in dB for the CHO execution condition. Defaults to 1 dB.
    #[serde(default = "default_cho_hysteresis_db")]
    pub cho_hysteresis_db: f64,
    /// Where this gNB's antenna stands in the simulation, in metres (#324).
    ///
    /// The RLS link derives every UE's received level from the distance between
    /// this and the UE's own `sim_position`. Before #324 it was fixed at the
    /// origin for every gNB, so all cells measured the same and no measurement
    /// could ever favour one. Default: the origin.
    #[serde(default)]
    pub sim_position: SimPosition,
    /// Seeded log-normal shadowing on this gNB's received levels (nextgsim#467).
    /// Non-normative simulator model; off (`sigma_db: 0`) by default, so every
    /// existing scenario measures exactly as before.
    #[serde(default)]
    pub shadowing: ShadowingConfig,
    /// The neighbouring gNBs' cells a measurement-triggered handover may target
    /// (#324): a reported `physCellId` is matched against `nci % 1008` of each
    /// entry, and the match names the target gNB and TAI for HANDOVER REQUIRED
    /// (TS 38.413 §8.4.1). A PCI matching none is not handed over to.
    ///
    /// Empty (the default) keeps measurement reports from starting an inter-gNB
    /// handover at all.
    #[serde(default)]
    pub handover_neighbours: Vec<HandoverNeighbourConfig>,
    /// Default paging cycle in radio frames (TS 38.331
    /// `PCCH-Config.defaultPagingCycle`), used when the AMF's NGAP
    /// `(default)PagingDRX` does not supply one. Must be 32, 64, 128 or 256.
    ///
    /// This is the `T` of TS 38.304 §7.1, so it bounds how long a paged UE waits:
    /// up to `T` x 10 ms of mobile-terminated latency. 128 frames (1.28 s) matches
    /// the `PagingDrx::V128` the gNB already advertises in NG Setup.
    #[serde(default = "default_paging_cycle_frames")]
    pub paging_default_cycle_frames: u16,
    /// Whether a UE may use extended DRX in RRC_IDLE in this cell (`eDRX-AllowedIdle` of
    /// SIB1, TS 38.304 §7.4, nextgcore #3632). The gNB then pages such a UE as the NR Paging
    /// eDRX Information of the AMF says. With `false` it ignores that, and the UE listens as
    /// usual.
    #[serde(default = "default_true")]
    pub edrx_allowed_idle: bool,
    /// PDU sessions whose DRB uses RLC **Acknowledged Mode** instead of the
    /// default Unacknowledged Mode (TS 38.322 §4.2.1): AM adds STATUS
    /// reporting, selective retransmission and the ARQ timers, at the cost of
    /// feedback traffic and head-of-line blocking (AM delivers in order).
    ///
    /// Empty (the default) leaves every bearer on UM SN12, byte-for-byte as
    /// before. The gNB states the mode in each DRB's `rlc-Config` (issue #616),
    /// and the UE builds its entity from that (#681), so only the gNB's list
    /// decides; the UE's own `rlc_am_psis` applies only to a DRB whose
    /// `rlc-Config` it did not receive.
    #[serde(default)]
    pub rlc_am_psis: Vec<u8>,
    /// File holding the GTP-U restart counter across restarts (TS 23.007).
    ///
    /// `None` (the default) means the Recovery IE advertises a fixed 0: honest,
    /// because without storage this node genuinely cannot tell a peer it restarted.
    #[serde(default)]
    pub gtpu_restart_counter_path: Option<std::path::PathBuf>,
    /// Post-quantum cryptography configuration.
    ///
    /// Deserialised from the `pqc` key. Without the rename the field name
    /// `pqc_config` would be the expected key, and because nothing in this
    /// config sets `deny_unknown_fields`, a `pqc:` block would be silently
    /// dropped instead of rejected.
    #[serde(default, rename = "pqc", alias = "pqc_config")]
    pub pqc_config: PqcConfig,
    /// Whether the cell is on a satellite (#1066). Left out, it is if there is an
    /// `ntn_config`. `nr-cli` changes it at run time (`satellite on|off`).
    #[serde(default)]
    pub satellite: Option<bool>,
    /// Where the antenna is: on the ground, or with `satellite` that of the satellite
    /// (#1066). `nr-cli` changes it at run time (`location`). It has nothing to do with
    /// `sim_position`, which gives the received level.
    #[serde(default)]
    pub location: Option<GeoLocation>,
    /// The details of a satellite cell (NTN), for values other than the defaults
    #[serde(default)]
    pub ntn_config: Option<NtnConfig>,
    /// AS (Access Stratum) security: SRB1 PDCP integrity protection and ciphering
    /// (TS 33.501 §6.5, TS 38.331 §5.3.4).
    ///
    /// **`true` by default** (#923): TS 33.501 §5.3.3 has all RRC signalling
    /// integrity protected "except those explicitly listed in TS 38.331 as
    /// exceptions". The gNB integrity-protects the SecurityModeCommand and does
    /// not cipher it (TS 38.331 §5.3.4.2), the UE verifies it before replying, and
    /// every later SRB1 PDU is integrity protected and ciphered in both
    /// directions. A PDU failing integrity is discarded.
    ///
    /// `false` is for debugging, and the program logs a warning at start. Both the
    /// gNB and the UE must be set the same way: with only one end on, the
    /// activation fails.
    #[serde(default = "default_true")]
    pub as_security_enabled: bool,

    /// Downlink `ARFCN-ValueNR` of this cell (0..3279165).
    ///
    /// Bound into the `KgNB*` derivation on handover alongside the target `physCellId`
    /// (TS 33.501 Annex A.11, issue #39), so **both ends must hold the same value** or
    /// every PDCP MAC on the target fails with no indication that a key, rather than the
    /// radio, was the problem.
    ///
    /// Config rather than signalled, and that is a deliberate trade: carrying it in
    /// `reconfigurationWithSync` means filling `FrequencyInfoDL`'s three other mandatory
    /// fields — `frequencyBandList`, `absoluteFrequencyPointA` and
    /// `scs-SpecificCarrierList` — none of which a simulator with no PHY has a real
    /// value for. Inventing three fields to signal one is worse than a coupling the RLS
    /// already has: it is single-carrier, so there is exactly one downlink frequency and
    /// both ends are configured for the same cell.
    ///
    /// 632448 is the `absoluteFrequencySSB` of a 3.5 GHz n78 cell.
    #[serde(default = "default_dl_arfcn")]
    pub dl_arfcn: u32,

    /// Serving-cell SS-RSRP this gNB reports in an NRPPa E-CID measurement
    /// result, in dBm (issue #45, TS 38.455 §9.2.2 `E-CID-MeasurementResult`).
    ///
    /// **Configured, not measured, and it has to be**: the measurement an E-CID
    /// result carries is the one the NG-RAN node made of the target UE, and this
    /// simulator has no PHY — RLS carries no per-UE signal strength up to NGAP, and
    /// the only RSRP anywhere in the stack is the value a UE puts in its own RRC
    /// `MeasurementReport`, which is the UE's measurement of the cell rather than
    /// the cell's of the UE. So the node has to be told what it measures, exactly
    /// as the UE side had to be told its `lpp_arfcn_eutra` for issue #46.
    ///
    /// Encoded on the wire as `ValueRSRP-NR ::= INTEGER (0..127)`, which maps
    /// -156..-31 dBm in 1 dB steps (TS 38.133 §10.1.6). A configured value outside
    /// that window is clamped to it rather than wrapped, because a wrapped RSRP
    /// names a signal strength the operator did not ask for.
    ///
    /// The default of -85 dBm is a healthy mid-cell reading, so a run that
    /// configures nothing still produces a plausible fix rather than a cell-edge one.
    #[serde(default = "default_nrppa_serving_rsrp_dbm")]
    pub nrppa_serving_rsrp_dbm: i32,

    /// TRP identities this gNB reports for TRP Information Exchange (issue #45,
    /// TS 38.455 §8.2.8).
    ///
    /// A TRP is a transmission-reception point: an antenna panel the LMF can treat
    /// as a distinct reference point when it multilaterates. This simulator
    /// radiates one cell from one logical point, so the honest default is a single
    /// TRP — not an empty list, because `TRPInformationListTRPResp` is mandatory
    /// and a node reporting no TRP at all tells the LMF it has no reference
    /// points, which is a different and false claim.
    ///
    /// **Ids start at 1**: `TRP-ID ::= INTEGER (1..maxnoTRPs, ...)`, so 0 is not
    /// an encodable TRP id. A configured 0 is dropped rather than shifted to 1,
    /// because renumbering an operator's TRP would silently rename the reference
    /// point an LMF correlates its measurements against.
    ///
    /// Configure several to exercise an LMF's multi-TRP path.
    #[serde(default = "default_nrppa_trp_ids")]
    pub nrppa_trp_ids: Vec<u16>,

    /// Idle-mode cell reselection parameters this cell broadcasts in SIB2/SIB3/
    /// SIB4 (TS 38.331 §6.3.1, TS 38.304 §5.2.4.6). Issue #50.
    ///
    /// Deserialised from the `reselection` key. Defaults are the values the UE
    /// previously hardcoded, so a config that says nothing broadcasts what the UE
    /// used to assume — the point of the issue being that the UE should learn
    /// them rather than assume them, not that they should change.
    #[serde(default, rename = "reselection", alias = "reselection_config")]
    pub reselection: CellReselectionBroadcastConfig,
    /// Access barring that this cell broadcasts in SIB1 for the unified access control of
    /// the UEs (TS 38.331 §5.3.14, `uac-BarringInfo`). Absent (the default): no access is barred.
    #[serde(default)]
    pub uac_barring: Option<UacBarringConfig>,
    /// SNPN (Standalone Non-Public Network) configuration
    #[serde(default)]
    pub snpn_config: Option<SnpnConfig>,
    /// Energy saving features enabled (Rel-18)
    #[serde(default)]
    pub energy_saving_enabled: bool,
    // =================================================================    // Rel-20 6G feature flags
    //
    // NOTE: "Rel-20" here is a research label, not a conformance claim — 3GPP
    // Rel-20 (6G) has no frozen stage-3 spec. The flags below gate non-normative
    // prototypes (design informed by TR 22.870 use cases); disabled by default.
    // =================================================================    /// Service Hosting Environment (SHE) task enabled (Rel-20)
    #[serde(default)]
    pub she_enabled: bool,
    /// Network Data Analytics Function (NWDAF) task enabled (Rel-20)
    #[serde(default)]
    pub nwdaf_enabled: bool,
    /// Path to an ONNX trajectory-prediction model for the NWDAF task.
    ///
    /// Unset (the default) leaves the predictor on its documented linear
    /// extrapolation fallback. No `.onnx` ships with this repository, so a
    /// deployment that wants genuine inference supplies its own file — which is
    /// why this is a path and not a bundled default.
    ///
    /// A path that does not load is reported and the task continues on the
    /// fallback rather than failing to start: an analytics task that refuses to
    /// run costs more than one running in a documented degraded mode.
    #[serde(default)]
    pub nwdaf_model_path: Option<std::path::PathBuf>,
    /// Network Knowledge Exposure Function (NKEF) task enabled (Rel-20)
    #[serde(default)]
    pub nkef_enabled: bool,
    /// What the NKEF task's live tees read (nextgsim#488, demo d447a-nkef-live).
    ///
    /// Read only while that demo is active in mode `on`; otherwise ignored, so
    /// the block is inert in a default build and a default config.
    #[serde(default)]
    pub nkef_live: NkefLiveConfig,
    /// What the D441A congestion exporter and downlink queue use (nextgsim#465,
    /// demo d441a-congestion-loop). Read only while that demo is active.
    #[serde(default)]
    pub congestion_export: CongestionExportConfig,
    /// Integrated Sensing and Communication (ISAC) task enabled (Rel-20)
    #[serde(default)]
    pub isac_enabled: bool,
    /// Track sensed objects with the Extended Kalman Filter instead of the
    /// scalar-gain position smoother (issue #27).
    ///
    /// **`false`, the default, keeps the smoother**, so existing tracking
    /// behaviour is unchanged. The EKF carries a real covariance and estimates
    /// velocity as a state rather than differencing two noisy positions, and it
    /// gates outliers on their normalised innovation -- better on a manoeuvring
    /// or noisily-measured target, at the cost of needing a process-noise figure
    /// that matches the target's dynamics.
    ///
    /// A runtime switch rather than a cargo feature, for the reason recorded for
    /// `gtpu_echo_period_secs`: CI compiles default features only.
    #[serde(default)]
    pub isac_ekf_tracking: bool,
    /// Acceleration process-noise spectral density for the ISAC EKF, in
    /// (m/s^2)^2. `None` uses `nextgsim_isac::DEFAULT_EKF_PROCESS_NOISE_ACCEL`.
    ///
    /// Only consulted when `isac_ekf_tracking` is set. Too small and the filter
    /// lags a manoeuvre; too large and it follows the measurement noise.
    #[serde(default)]
    pub isac_ekf_process_noise_accel: Option<f64>,
    /// ISAC anchor positions in metres [x, y, z].
    ///
    /// Defaults to a 100 m equilateral triangle at 10 m height:
    /// `(0,0,10)`, `(100,0,10)`, `(50,87,10)`.
    #[serde(default = "default_isac_anchors")]
    pub isac_anchors: Vec<[f64; 3]>,
    /// The gNB as a Sensing Entity reporting to a SenF over SEN2 (nextgsim#713,
    /// TS 23.137 §4.3.2). `None`, the default: no SEN2 client, and the gNB's
    /// behaviour and logs are unchanged. Read only by a gNB built with `6g` and
    /// `sbi-client`, with `isac_enabled` set.
    #[serde(default)]
    pub sen2: Option<Sen2Config>,
    /// AI Agent Framework task enabled (Rel-20)
    #[serde(default)]
    pub agent_enabled: bool,
    /// The rule-based agents the Agent task runs (nextgsim#483, demo D446A;
    /// nextgsim#484, demo D446B).
    ///
    /// Each demo reads only its own kinds (`load-balancing` and `energy-saving`
    /// for D446A, `fair-share` and `premium-qos` for D446B), and only in a gNB
    /// built with its feature and with it active (`demo.enabled` and
    /// `demo.<key>.enabled`); otherwise the list is ignored. Empty by default.
    #[serde(default)]
    pub agents: Vec<AgentRuleConfig>,
    /// Demo D446B's Npcf_PolicyAuthorization target (nextgsim#484). Read only by
    /// a gNB built with the `demo-d446b-agent-mbr` feature and with that demo
    /// active; otherwise ignored. Absent by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_authorization: Option<PolicyAuthorizationConfig>,
    /// Demo D446C's NRF and agents (nextgsim#485). Read only by a gNB built with
    /// the `demo-d446c-agent-oauth` feature and with that demo active; otherwise
    /// ignored. Absent by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_oauth: Option<AgentOauthConfig>,
    /// The neighbouring gNBs' cells a D440A paging recommendation may name, with
    /// where each stands (nextgsim#462): the "grid map" a trajectory prediction
    /// is resolved against, since [`Self::handover_neighbours`] carries no
    /// position. This gNB itself is implicit (its own NCI and `sim_position`).
    ///
    /// Read only by a gNB built with the `demo-d440a-ai-paging` feature and with
    /// that demo active (`demo.enabled` and `demo.d440a-ai-paging.enabled`);
    /// otherwise ignored. Always validated at startup
    /// ([`Self::validate_paging_grid`]), so a malformed grid cannot hide behind
    /// a disabled demo. Empty by default.
    #[serde(default)]
    pub paging_grid: Vec<PagingGridEntry>,
    /// Removed (nextgsim#480): the gNB has no Federated Learning aggregator any
    /// more. Federated learning is an application-layer AF (`nr-fl-server`) on
    /// the N6 side, reached over the UEs' PDU sessions. The field is kept so an
    /// old config with `false` still loads; `true` fails gNB startup
    /// (`ConfigValidationError::FlAggregatorRemoved`) rather than being ignored.
    #[serde(default)]
    pub federated_learning_enabled: bool,
    /// Use QUIC transport instead of SCTP for NGAP (6G forward-looking, Rel-20+).
    ///
    /// When `true` the gNB will attempt to use `QuicTransport` for the AMF
    /// connection.  QUIC provides built-in TLS 1.3, connection migration, and
    /// multiplexed streams — capabilities that align with 6G requirements.
    ///
    /// **Note**: full QUIC transport selection is scaffolded here; the runtime
    /// wiring logs a warning and falls back to SCTP until the path is fully
    /// integrated.
    #[serde(default)]
    pub quic_enabled: bool,
    /// NGAP SCTP transport backend: `"userspace"` (default) or `"kernel"`.
    ///
    /// * `"userspace"` — the in-process `sctp-proto`-over-UDP transport. This
    ///   is the default and interoperates with the matching nextgcore
    ///   simulator, but not with a real AMF (the wire is UDP, not SCTP).
    /// * `"kernel"` — real kernel SCTP (IP protocol 132) via lksctp/libsctp,
    ///   which is what lets the gNB associate with a real / Open5GS AMF. Only
    ///   effective on a Linux build compiled with the gNB `kernel-sctp`
    ///   feature; otherwise the connection fails loud at runtime.
    #[serde(default)]
    pub sctp_backend: SctpBackendKind,
    /// What protects N2 (TS 33.501 §9.2, #896).
    #[serde(default)]
    pub n2_security: N2SecurityConfig,
    /// What protects N3 (TS 33.501 §9.3, #896).
    #[serde(default)]
    pub n3_security: LinkSecurityConfig,
    /// When the userspace transport gives up an AMF that does not answer.
    #[serde(default)]
    pub sctp_failure_detection: SctpFailureDetection,
    /// Allow the test-fault CLI commands (nextgsim#609), such as
    /// `up-setup-fail <psi>`. Default `false`: a gNB refuses them unless its
    /// configuration opts in, so a production gNB cannot be told to fail
    /// sessions it could set up.
    #[serde(default)]
    pub test_faults: bool,
}

/// gNB NGAP SCTP transport backend selector (deserialized from
/// `sctp_backend: "userspace"|"kernel"` in the gNB YAML).
///
/// Defaults to [`SctpBackendKind::Userspace`] so existing configs and behavior
/// are unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SctpBackendKind {
    /// Userspace `sctp-proto` over UDP (default; sim-to-sim only).
    #[default]
    Userspace,
    /// Kernel SCTP (IP proto 132) via lksctp/libsctp (Linux + `kernel-sctp`).
    Kernel,
}

/// When the userspace SCTP transport gives up an AMF that does not answer (RFC 9260 §8.1, §8.3):
/// it repeats its data, and with nothing to send it sends a HEARTBEAT; after more than
/// [`Self::max_retransmissions`] of them in a row without an answer the association is lost, the
/// UEs are released and the gNB connects again.
///
/// The defaults are those of the core. They find a silent AMF in about 60 s when idle (at most
/// 82 s) and in 22 s to 28 s with data outstanding. The kernel transport uses the host's
/// `net.sctp` settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SctpFailureDetection {
    /// HB.interval: the wait before a HEARTBEAT, added to the retransmission time-out.
    pub heartbeat_interval_ms: u64,
    /// RTO.Initial: the retransmission time-out before the first round trip is measured.
    pub rto_initial_ms: u64,
    /// RTO.Min.
    pub rto_min_ms: u64,
    /// RTO.Max: the bound of the doubling.
    pub rto_max_ms: u64,
    /// Association.Max.Retrans.
    pub max_retransmissions: u32,
}

impl Default for SctpFailureDetection {
    fn default() -> Self {
        Self {
            heartbeat_interval_ms: 5_000,
            rto_initial_ms: 3_000,
            rto_min_ms: 1_000,
            rto_max_ms: 5_000,
            max_retransmissions: 5,
        }
    }
}

impl SctpFailureDetection {
    /// An hour: more than any useful value, and far from an overflow of the timers.
    const LONGEST_MS: u64 = 3_600_000;

    /// Why these values cannot work, if they cannot.
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("heartbeat_interval_ms", self.heartbeat_interval_ms),
            ("rto_initial_ms", self.rto_initial_ms),
            ("rto_min_ms", self.rto_min_ms),
            ("rto_max_ms", self.rto_max_ms),
        ] {
            if !(1..=Self::LONGEST_MS).contains(&value) {
                return Err(format!(
                    "{name} is {value}, not between 1 and {}",
                    Self::LONGEST_MS
                ));
            }
        }
        if self.max_retransmissions == 0 {
            return Err("max_retransmissions must be at least 1".to_string());
        }
        if self.rto_max_ms < self.rto_min_ms {
            return Err(format!(
                "rto_max_ms ({}) is below rto_min_ms ({})",
                self.rto_max_ms, self.rto_min_ms
            ));
        }
        if !(self.rto_min_ms..=self.rto_max_ms).contains(&self.rto_initial_ms) {
            return Err(format!(
                "rto_initial_ms ({}) is not between rto_min_ms ({}) and rto_max_ms ({})",
                self.rto_initial_ms, self.rto_min_ms, self.rto_max_ms
            ));
        }
        Ok(())
    }
}

/// `b1-ThresholdEUTRA` default for the UE's default B1 measId, in dBm.
/// Around the edge of a usable LTE level.
fn default_eutra_b1_threshold_dbm() -> i32 {
    -110
}

/// A network-assigned UE radio capability ID is kept by default since #101 gave
/// it a consumer (the RACS IE of the REGISTRATION REQUEST).
fn default_racs_store_assigned_id() -> bool {
    true
}

fn default_si_broadcast_period_ms() -> u64 {
    80
}

fn default_paging_cycle_frames() -> u16 {
    128
}

fn default_gtp_port() -> u16 {
    2152
}

fn default_gtpu_echo_max_misses() -> u32 {
    3
}

fn default_tngreloc_overall_secs() -> u64 {
    5
}

fn default_tngreloc_prep_secs() -> u64 {
    10
}

fn default_radio_link_loss_guard_secs() -> u64 {
    5
}

/// `n3_relay` (demo D443A, nextgsim#795): where the gNB's GTP-U socket sits
/// behind an `nr-delay-relay` in the same network namespace, which owns
/// `gtp_ip:2152` toward the UPF.
///
/// The gNB still announces `gtp_ip` (or `gtp_advertise_ip`) and its own TEIDs
/// over NGAP, and still takes the UPF's address and TEID from NGAP: only the
/// address its socket binds and the address its uplink G-PDUs are sent to change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct N3RelayConfig {
    /// The loopback address the gNB binds, port 2152, instead of `gtp_ip`: the
    /// target of the relay's downlink route.
    pub bind_ip: IpAddr,
    /// The loopback listener of the relay's uplink route, whose target is the
    /// UPF. Every uplink G-PDU goes there.
    pub uplink: SocketAddr,
}

/// The gNB's SEN2 client: the gNB as a Sensing Entity (SenE) sending
/// detections to a SenF (TS 23.137 §4.3.2) over nextgcore's `/sen2/v0`
/// (nextgsim#713).
///
/// **SEN2 is non-normative.** TS 23.137 names the reference point and leaves its
/// definition to RAN3; the routes and JSON are nextgcore's versioned stand-in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sen2Config {
    /// The NRF's SBI root: registration, discovery and access tokens.
    pub nrf_uri: String,
    /// The SenF's SBI root. Unset: discovered at the NRF (nfType `SENF`).
    #[serde(default)]
    pub senf_uri: Option<String>,
    /// The AF instance id the gNB registers at the NRF.
    #[serde(default = "default_sen2_nf_instance_id")]
    pub nf_instance_id: String,
    /// The address in the AF's profile at the NRF (TS 29.510 §6.1.6.2.2 NOTE 1): an IPv4
    /// or IPv6 address, or an FQDN. Unset: the local address of the connection to the NRF.
    #[serde(default)]
    pub nf_address: Option<String>,
    /// This SenE's id on SEN2. It names the gNB, never a UE.
    pub sene_id: String,
    /// Where the sensor stands, local ENU metres `[x, y, z]`.
    pub position_enu_m: [f64; 3],
    /// How far the sensor sees, metres: nothing beyond it is detected.
    pub sensing_range_m: f64,
    /// The detection stage's noise and detection model.
    #[serde(default)]
    pub model: Sen2ModelConfig,
    /// XORed with the NCI to seed the detection stage, so two gNBs with one
    /// config draw different streams and a rerun draws the same.
    #[serde(default)]
    pub seed: u64,
    /// The AF's CCA signing key file (created `0600` when absent).
    #[serde(default = "default_sen2_cca_key_file")]
    pub cca_key_file: std::path::PathBuf,
    /// Where to publish the public JWK, if anywhere.
    #[serde(default)]
    pub cca_public_jwk_dir: Option<std::path::PathBuf>,
    /// Demo D442S (nextgsim#451): whether a UE's detections may be linked to
    /// it for a sensing-hinted handover. A gNB-local stand-in for the
    /// TS 33.501 Annex V consent the UDM/UDR stores. Read only while demo
    /// `d442s-sense-to-connect` is active; otherwise ignored with a WARN.
    #[serde(default)]
    pub link_consent: Option<Sen2LinkConsent>,
}

/// `sen2.link_consent` (demo D442S, nextgsim#451): the consent every UE has
/// until `nr-cli <gnb> isac-consent <ue> on|off` overrides it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sen2LinkConsent {
    /// The consent of a UE with no override. Off unless set.
    #[serde(default)]
    pub default: bool,
}

/// The SEN2 detection stage's model (`nextgsim_isac::detection`). Every rate is
/// per report period.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Sen2ModelConfig {
    /// Range noise standard deviation, metres.
    pub sigma_range_m: f64,
    /// Azimuth noise standard deviation, degrees.
    pub sigma_az_deg: f64,
    /// Elevation noise standard deviation, degrees.
    pub sigma_el_deg: f64,
    /// Radial-velocity (Doppler) noise standard deviation, m/s.
    pub sigma_doppler_mps: f64,
    /// Carrier frequency the Doppler is computed at, Hz.
    pub carrier_hz: f64,
    /// Probability of detecting an in-range target.
    pub pd: f64,
    /// Mean number of false alarms.
    pub fa_rate: f64,
    /// Probability of a multipath ghost per target detection.
    pub ghost_rate: f64,
    /// A ghost's extra path length is this times `1 + U`, metres.
    pub ghost_extra_range_m: f64,
}

impl Default for Sen2ModelConfig {
    /// The #469 plan's figures: σ_r 0.5 m, σ_az = σ_el 0.3°, Pd 0.98, a 2 %
    /// false-alarm rate, no ghosts; Doppler at 3.5 GHz with σ 0.2 m/s.
    fn default() -> Self {
        Self {
            sigma_range_m: 0.5,
            sigma_az_deg: 0.3,
            sigma_el_deg: 0.3,
            sigma_doppler_mps: 0.2,
            carrier_hz: 3.5e9,
            pd: 0.98,
            fa_rate: 0.02,
            ghost_rate: 0.0,
            ghost_extra_range_m: 5.0,
        }
    }
}

fn default_sen2_nf_instance_id() -> String {
    "6b1d7e3c-0000-4000-8000-000000000713".to_string()
}

fn default_sen2_cca_key_file() -> std::path::PathBuf {
    std::path::PathBuf::from("/tmp/nextgsim-sen2-cca.key")
}

fn default_isac_anchors() -> Vec<[f64; 3]> {
    // 100 m equilateral triangle at 10 m height
    vec![[0.0, 0.0, 10.0], [100.0, 0.0, 10.0], [50.0, 87.0, 10.0]]
}

/// What protects N2. An unknown key is refused, see [`LinkSecurityConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct N2SecurityConfig {
    /// Whether the gNB uses DTLS over SCTP (RFC 6083).
    #[serde(default)]
    pub mode: N2SecurityMode,
    /// IPsec or a closed network protects N2. It ends the warning at the start and protects
    /// nothing itself.
    #[serde(default)]
    pub external_protection: bool,
    /// The gNB's certificate with its chain, PEM.
    #[serde(default)]
    pub certificate: Option<PathBuf>,
    /// The key of the certificate, PEM (PKCS#8).
    #[serde(default)]
    pub private_key: Option<PathBuf>,
    /// The CA certificates that the AMF's certificate may come from, PEM.
    #[serde(default)]
    pub ca: Option<PathBuf>,
    /// The DNS name that the certificate of each AMF must have, unless the AMF has its own
    /// [`AmfConfig::certificate_name`]. Without this check another host with a certificate of
    /// the CA, such as a gNB, could be the AMF.
    #[serde(default)]
    pub amf_name: Option<String>,
}

/// Whether N2 has DTLS. There is no "if the AMF can": whoever is on the path could then make the
/// gNB send NGAP without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum N2SecurityMode {
    /// NGAP over plain SCTP.
    #[default]
    Off,
    /// NGAP over DTLS only. An AMF without it is not used.
    Required,
}

/// What protects a link to the core. An unknown key is refused: a setting that promises
/// protection must not be passed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct LinkSecurityConfig {
    /// IPsec or a closed network protects the link. It ends the warning at the start and
    /// protects nothing itself.
    #[serde(default)]
    pub external_protection: bool,
}

impl GnbConfig {
    /// A warning for each link to the core that leaves this host and that nothing is
    /// known to protect (TS 33.501 §9.2 and §9.3, #896), and for settings of DTLS that do not
    /// protect what they should. The gNB itself has no IPsec.
    pub fn link_security_warnings(&self) -> Vec<String> {
        let open = |ip: IpAddr, external_protection: bool| {
            !external_protection && !ip.to_canonical().is_loopback()
        };
        let mut warnings = Vec::new();
        let n2 = &self.n2_security;
        if n2.mode == N2SecurityMode::Off {
            if open(self.ngap_ip, n2.external_protection) {
                warnings.push(format!(
                    "N2 from {} is not protected by the gNB: NGAP with the K_gNB and the UE \
                     identities goes over plain SCTP, and the AMF is not authenticated (TS 33.501 \
                     §9.2). Use DTLS (n2_security.mode: required), or IPsec and then set \
                     n2_security.external_protection: true",
                    self.ngap_ip
                ));
            }
            let files = [&n2.certificate, &n2.private_key, &n2.ca];
            let names = self.amf_configs.iter().map(|amf| &amf.certificate_name);
            if files.iter().any(|file| file.is_some())
                || names.chain([&n2.amf_name]).any(Option::is_some)
            {
                warnings.push(
                    "The configuration has settings for DTLS on N2, but n2_security.mode is off: \
                     they do nothing"
                        .to_string(),
                );
            }
        } else if let Some(key) = n2.private_key.as_ref().filter(|key| readable_by_all(key)) {
            warnings.push(format!(
                "{}: every user of this host can read the private key of N2",
                key.display()
            ));
        }
        if open(self.gtp_ip, self.n3_security.external_protection) {
            warnings.push(format!(
                "N3 from {} is not protected by the gNB: user data goes over plain GTP-U (TS \
                 33.501 §9.3). Use IPsec, then set n3_security.external_protection: true",
                self.gtp_ip
            ));
        }
        warnings
    }
}

#[cfg(unix)]
fn readable_by_all(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|file| file.permissions().mode() & 0o004 != 0)
}

#[cfg(not(unix))]
fn readable_by_all(_: &Path) -> bool {
    false
}

impl Default for GnbConfig {
    fn default() -> Self {
        Self {
            nci: 0,
            gnb_id_length: 24,
            plmn: Plmn::default(),
            tac: 0,
            nssai: Vec::new(),
            slice_groups: Vec::new(),
            amf_configs: Vec::new(),
            link_ip: IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            ngap_ip: IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            gtp_ip: IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            gtp_advertise_ip: None,
            ngap_tngreloc_overall_secs: default_tngreloc_overall_secs(),
            ngap_tngreloc_prep_secs: default_tngreloc_prep_secs(),
            radio_link_loss_guard_secs: default_radio_link_loss_guard_secs(),
            upf_addr: None,
            upf_port: 2152,
            gtpu_echo_period_secs: 0,
            n3_dscp: std::collections::BTreeMap::new(),
            qos_monitoring: QosMonitoringConfig::default(),
            n3_relay: None,
            gtpu_echo_max_misses: default_gtpu_echo_max_misses(),
            inactivity_timer_secs: None,
            gtpu_restart_counter_path: None,
            uac_barring: None,
            paging_default_cycle_frames: default_paging_cycle_frames(),
            edrx_allowed_idle: true,
            rlc_am_psis: Vec::new(),
            si_broadcast_period_ms: default_si_broadcast_period_ms(),
            accept_raw_nas_on_dcch: false,
            scell_phys_cell_id: None,
            ims_voice_over_nr: false,
            emergency_area_ids: Vec::new(),
            emergency_arp_priority_level: None,
            conditional_handover: false,
            cho_a3_offset_db: default_cho_a3_offset_db(),
            cho_hysteresis_db: default_cho_hysteresis_db(),
            sim_position: SimPosition::default(),
            shadowing: ShadowingConfig::default(),
            handover_neighbours: Vec::new(),
            pqc_config: PqcConfig::default(),
            satellite: None,
            location: None,
            ntn_config: None,
            as_security_enabled: true,
            dl_arfcn: default_dl_arfcn(),
            nrppa_serving_rsrp_dbm: default_nrppa_serving_rsrp_dbm(),
            nrppa_trp_ids: default_nrppa_trp_ids(),
            reselection: CellReselectionBroadcastConfig::default(),
            snpn_config: None,
            energy_saving_enabled: false,
            she_enabled: false,
            nwdaf_enabled: false,
            nwdaf_model_path: None,
            nkef_enabled: false,
            nkef_live: NkefLiveConfig::default(),
            congestion_export: CongestionExportConfig::default(),
            isac_enabled: false,
            isac_ekf_tracking: false,
            isac_ekf_process_noise_accel: None,
            isac_anchors: default_isac_anchors(),
            sen2: None,
            agent_enabled: false,
            agents: Vec::new(),
            policy_authorization: None,
            agent_oauth: None,
            paging_grid: Vec::new(),
            federated_learning_enabled: false,
            quic_enabled: false,
            sctp_backend: SctpBackendKind::Userspace,
            n2_security: N2SecurityConfig::default(),
            n3_security: LinkSecurityConfig::default(),
            sctp_failure_detection: SctpFailureDetection::default(),
            test_faults: false,
        }
    }
}

impl GnbConfig {
    /// Returns the gNB ID extracted from the NCI.
    ///
    /// The gNB ID is the upper bits of the NCI, with the number of bits
    /// determined by `gnb_id_length`.
    pub fn gnb_id(&self) -> u32 {
        let shift = 36 - self.gnb_id_length as i64;
        ((self.nci & 0xFFFFFFFFF) >> shift) as u32
    }

    /// The N3 address this gNB announces to the core over NGAP, and names itself
    /// by in GTP-U: [`Self::gtp_advertise_ip`], else [`Self::gtp_ip`].
    pub fn n3_address(&self) -> IpAddr {
        self.gtp_advertise_ip.unwrap_or(self.gtp_ip)
    }

    /// Why [`Self::paging_grid`] is unusable, if it is (nextgsim#462): an NCI
    /// wider than 36 bits, a gNB ID length outside 22..32, a cell listed twice,
    /// this gNB's own cell, or more than [`PAGING_GRID_MAX_ENTRIES`] entries.
    pub fn validate_paging_grid(&self) -> Result<(), String> {
        if self.paging_grid.len() > PAGING_GRID_MAX_ENTRIES {
            return Err(format!(
                "paging_grid has {} entries; at most {PAGING_GRID_MAX_ENTRIES}",
                self.paging_grid.len()
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for (i, e) in self.paging_grid.iter().enumerate() {
            if e.nci > 0xF_FFFF_FFFF {
                return Err(format!(
                    "paging_grid[{i}].nci {:#x} is wider than 36 bits",
                    e.nci
                ));
            }
            if let Some(len) = e.gnb_id_length {
                if !(22..=32).contains(&len) {
                    return Err(format!(
                        "paging_grid[{i}].gnb_id_length {len} is outside 22..32 (TS 38.413 §9.3.1.6)"
                    ));
                }
            }
            if e.nci == (self.nci & 0xF_FFFF_FFFF) {
                return Err(format!(
                    "paging_grid[{i}] is this gNB's own cell {:#x}; the grid lists neighbours",
                    e.nci
                ));
            }
            if !seen.insert(e.nci) {
                return Err(format!("paging_grid lists cell {:#x} twice", e.nci));
            }
        }
        Ok(())
    }

    /// Why [`Self::n3_dscp`] is unusable, if it is: a 5QI outside 1..=255 or a DSCP
    /// wider than its six bits.
    pub fn validate_n3_dscp(&self) -> Result<(), String> {
        match self
            .n3_dscp
            .iter()
            .find(|(five_qi, dscp)| !(1..=255).contains(*five_qi) || **dscp > 63)
        {
            Some((five_qi, dscp)) => Err(format!(
                "n3_dscp: {five_qi}: {dscp} is not a 5QI (1 to 255) with a DSCP (0 to 63)"
            )),
            None => Ok(()),
        }
    }

    /// Why [`Self::emergency_area_ids`] is unusable, if it is: an identity wider
    /// than its 24 bits, or more of them than a PWS RESTART INDICATION can list
    /// (TS 38.413 §9.2.8.5).
    pub fn validate_emergency_area_ids(&self) -> Result<(), String> {
        if self.emergency_area_ids.len() > 256 {
            return Err(format!(
                "emergency_area_ids has {} entries; at most 256",
                self.emergency_area_ids.len()
            ));
        }
        match self.emergency_area_ids.iter().find(|id| **id > 0xFF_FFFF) {
            Some(id) => Err(format!("emergency_area_ids: {id:#x} is wider than 24 bits")),
            None => Ok(()),
        }
    }

    /// Why [`Self::emergency_arp_priority_level`] is unusable, if it is.
    pub fn validate_emergency_arp(&self) -> Result<(), String> {
        match self.emergency_arp_priority_level {
            Some(level) if !(1..=15).contains(&level) => Err(format!(
                "emergency_arp_priority_level: {level} is not 1 to 15"
            )),
            _ => Ok(()),
        }
    }

    /// Returns the Cell ID extracted from the NCI.
    ///
    /// The Cell ID is the lower bits of the NCI, with the number of bits
    /// being (36 - `gnb_id_length`).
    pub fn cell_id(&self) -> u32 {
        let cell_id_bits = 36 - self.gnb_id_length;
        let mask = (1u64 << cell_id_bits) - 1;
        (self.nci & mask) as u32
    }
}

/// A point in the simulation, in metres (#324). `z` may be omitted; any other
/// key is refused (#462), so a misspelt `Z:` cannot silently become `z: 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimPosition {
    /// X, metres.
    pub x: i32,
    /// Y, metres.
    pub y: i32,
    /// Z, metres.
    #[serde(default)]
    pub z: i32,
}

impl SimPosition {
    /// This position in metres.
    pub fn metres(self) -> [f64; 3] {
        [f64::from(self.x), f64::from(self.y), f64::from(self.z)]
    }

    /// The whole-metre position nearest to `p` metres, halves away from zero.
    pub fn nearest(p: [f64; 3]) -> Self {
        Self {
            x: p[0].round() as i32,
            y: p[1].round() as i32,
            z: p[2].round() as i32,
        }
    }
}

/// A UE's route through waypoints (nextgsim#462): after `start_after_secs` it
/// moves from its `sim_position` through each waypoint in order, along straight
/// segments at `speed_mps`, and stops at the last one.
///
/// [`SimMovement`] is the one-waypoint case. A route is what a curved trajectory
/// needs: D440A's predicted paging (#462), and the mobility demos that reuse it
/// (#467, #469). A UE config sets one of the two, never both.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimRoute {
    /// The points the UE visits after `sim_position`, in order. At least one.
    pub waypoints: Vec<SimPosition>,
    /// Speed in metres per second along every segment. Must be finite and
    /// positive: a route that cannot be travelled is a configuration error.
    pub speed_mps: f64,
    /// Seconds after start-up before the UE leaves `sim_position`.
    #[serde(default)]
    pub start_after_secs: f64,
}

/// The most waypoints a route may have. A route this long already covers any
/// simulated grid; a longer list is far more likely a generated config gone wrong.
pub const SIM_ROUTE_MAX_WAYPOINTS: usize = 1024;

impl SimRoute {
    /// Why this route cannot be travelled, if it cannot.
    pub fn validate(&self) -> Result<(), String> {
        if self.waypoints.is_empty() {
            return Err("sim_route.waypoints must name at least one point".into());
        }
        if self.waypoints.len() > SIM_ROUTE_MAX_WAYPOINTS {
            return Err(format!(
                "sim_route.waypoints has {} points; at most {SIM_ROUTE_MAX_WAYPOINTS}",
                self.waypoints.len()
            ));
        }
        if !self.speed_mps.is_finite() || self.speed_mps <= 0.0 {
            return Err(format!(
                "sim_route.speed_mps must be a finite number above 0, not {}",
                self.speed_mps
            ));
        }
        if !self.start_after_secs.is_finite() || self.start_after_secs < 0.0 {
            return Err(format!(
                "sim_route.start_after_secs must be a finite number of seconds, at least 0, not {}",
                self.start_after_secs
            ));
        }
        Ok(())
    }

    /// The position `elapsed` after start-up, for a UE that started at `start`:
    /// `start` until `start_after_secs`, then along the segments start ->
    /// waypoint 1 -> ... at `speed_mps`, then the last waypoint for good.
    ///
    /// A route that fails [`Self::validate`] keeps the UE at `start` (the UE
    /// binary refuses such a config at startup; this is the defensive answer).
    pub fn position_at(&self, start: SimPosition, elapsed: std::time::Duration) -> SimPosition {
        SimPosition::nearest(self.position_m_at(start, elapsed))
    }

    /// [`Self::position_at`] in metres, not rounded to whole ones.
    pub fn position_m_at(&self, start: SimPosition, elapsed: std::time::Duration) -> [f64; 3] {
        if self.validate().is_err() {
            return start.metres();
        }
        let moving_for = elapsed.as_secs_f64() - self.start_after_secs;
        if moving_for <= 0.0 {
            return start.metres();
        }
        let mut left = self.speed_mps * moving_for;
        let mut from = start;
        for &to in &self.waypoints {
            let (dx, dy, dz) = (
                f64::from(to.x) - f64::from(from.x),
                f64::from(to.y) - f64::from(from.y),
                f64::from(to.z) - f64::from(from.z),
            );
            let length = (dx * dx + dy * dy + dz * dz).sqrt();
            if left < length {
                let f = left / length;
                return [
                    f64::from(from.x) + dx * f,
                    f64::from(from.y) + dy * f,
                    f64::from(from.z) + dz * f,
                ];
            }
            left -= length;
            from = to;
        }
        from.metres()
    }
}

/// The least time between two motion updates of a UE (nextgsim#825): however
/// often its velocity changes, it sends at most ten a second.
pub const MIN_MOTION_UPDATE_GAP: std::time::Duration = std::time::Duration::from_millis(100);

/// When the velocity of a UE changes, and to what (m/s), along `points` from
/// `start` at `speed_mps`, leaving after `start_after_secs`: at the start, at
/// each turn and at the stop. A point on the way that changes nothing is left
/// out. Empty for a UE that never moves.
fn velocity_changes(
    start: SimPosition,
    points: &[SimPosition],
    speed_mps: f64,
    start_after_secs: f64,
) -> Vec<(std::time::Duration, [f64; 3])> {
    if !speed_mps.is_finite() || speed_mps <= 0.0 {
        return Vec::new();
    }
    let mut changes = Vec::new();
    let mut velocity = [0.0; 3];
    let mut at = start_after_secs;
    let mut change = |at: f64, to: [f64; 3]| {
        if to.iter().zip(&velocity).any(|(a, b)| (a - b).abs() > 1e-6) {
            if let Ok(at) = std::time::Duration::try_from_secs_f64(at) {
                changes.push((at, to));
            }
            velocity = to;
        }
    };
    let mut from = start.metres();
    for to in points.iter().map(|p| p.metres()) {
        let d: [f64; 3] = std::array::from_fn(|i| to[i] - from[i]);
        let length = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        if length > 0.0 {
            change(at, d.map(|v| v / length * speed_mps));
            at += length / speed_mps;
        }
        from = to;
    }
    change(at, [0.0; 3]);
    changes
}

#[cfg(test)]
mod motion_update_tests {
    use super::*;
    use std::time::Duration;

    fn at(x: i32, y: i32) -> SimPosition {
        SimPosition { x, y, z: 0 }
    }

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    /// Hover 2.5 s, 10 m east with a point on the way, 6 m north, stop, at 2 m/s.
    fn route() -> UeConfig {
        UeConfig {
            sim_position: at(0, 0),
            sim_route: Some(SimRoute {
                waypoints: vec![at(4, 0), at(4, 0), at(10, 0), at(10, 6)],
                speed_mps: 2.0,
                start_after_secs: 2.5,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn a_route_changes_velocity_at_the_start_each_turn_and_the_stop() {
        let c = route();
        for (t, v) in [
            (0, [0.0, 0.0, 0.0]),
            (2_499, [0.0, 0.0, 0.0]),
            (2_500, [2.0, 0.0, 0.0]),
            (7_499, [2.0, 0.0, 0.0]),
            (7_501, [0.0, 2.0, 0.0]),
            (10_501, [0.0, 0.0, 0.0]),
        ] {
            assert_eq!(c.sim_velocity_mps_at(ms(t)), Some(v), "{t} ms");
        }
        // Three updates: the point on the straight line is none.
        let mut due = c.next_motion_update(Duration::ZERO, None);
        let mut seen = Vec::new();
        while let Some(d) = due {
            seen.push(d.as_millis());
            due = c.next_motion_update(d, Some(d));
        }
        assert_eq!(seen, [2_500, 7_500, 10_500]);
    }

    #[test]
    fn a_movement_changes_velocity_twice_and_a_still_ue_never() {
        let mut c = UeConfig {
            sim_position: at(0, 0),
            sim_movement: Some(SimMovement {
                target: at(0, 3),
                speed_mps: 1.5,
                start_after_secs: 1.0,
            }),
            ..Default::default()
        };
        assert_eq!(c.next_motion_update(Duration::ZERO, None), Some(ms(1_000)));
        assert_eq!(c.sim_velocity_mps_at(ms(1_500)), Some([0.0, 1.5, 0.0]));
        assert_eq!(
            c.next_motion_update(ms(1_000), Some(ms(1_000))),
            Some(ms(3_000))
        );
        assert_eq!(c.next_motion_update(ms(3_000), Some(ms(3_000))), None);
        // A movement that goes nowhere stands still; no movement has no velocity.
        for speed in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            c.sim_movement.as_mut().unwrap().speed_mps = speed;
            assert_eq!(c.next_motion_update(Duration::ZERO, None), None);
            assert_eq!(c.sim_velocity_mps_at(ms(9_000)), Some([0.0; 3]));
        }
        c.sim_movement = None;
        assert_eq!(c.sim_velocity_mps_at(ms(9_000)), None);
        assert_eq!(c.next_motion_update(Duration::ZERO, None), None);
    }

    /// A route that turns every 10 ms gives at most ten updates a second, and
    /// the last one still tells the stop.
    #[test]
    fn motion_updates_are_at_least_100_ms_apart() {
        let c = UeConfig {
            sim_position: at(0, 0),
            sim_route: Some(SimRoute {
                waypoints: (1..=1_000).map(|i| at((i + 1) / 2, i / 2)).collect(),
                speed_mps: 100.0,
                start_after_secs: 0.05,
            }),
            ..Default::default()
        };
        let mut sent: Vec<Duration> = Vec::new();
        let mut due = c.next_motion_update(Duration::ZERO, None);
        while let Some(d) = due {
            sent.push(d);
            due = c.next_motion_update(d, Some(d));
        }
        assert!(sent
            .windows(2)
            .all(|w| w[1] - w[0] >= MIN_MOTION_UPDATE_GAP));
        assert!((95..=102).contains(&sent.len()), "{} in 10 s", sent.len());
        assert_eq!(c.sim_velocity_mps_at(*sent.last().unwrap()), Some([0.0; 3]));
    }
}

/// The gNB's `shadowing:` block (nextgsim#467): seeded, spatially consistent
/// log-normal shadowing added to the RLS received level, applied once where the
/// gNB computes the heartbeat ack, so the UE's A3 evaluation and the gNB's own
/// NWDAF feed see the same levels. Non-normative: a simulator model.
///
/// The field is keyed by `seed`, the gNB's NCI and the UE's position, so a run
/// with the same seed and route reproduces every level.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowingConfig {
    /// Standard deviation in dB. 0 (the default) is off.
    #[serde(default)]
    pub sigma_db: f64,
    /// Seed of the shadowing field. Use the same value on every gNB of a run;
    /// each gNB's field still differs, because its NCI is part of the key.
    #[serde(default)]
    pub seed: u64,
    /// Lattice spacing of the field in metres, in
    /// [`MIN_SHADOWING_DECORRELATION_M`]..=[`MAX_SHADOWING_DECORRELATION_M`].
    /// The field is trilinear between lattice points, so its spatial
    /// correlation is compact-support, not exponential: about 0.3 on average at
    /// one spacing, and exactly zero from two spacings on. It is comparable to,
    /// but not the same as, a TR 38.901 `d_cor` (Gudmundson) value.
    #[serde(default = "default_shadowing_decorrelation_m")]
    pub decorrelation_m: f64,
}

/// Largest accepted `shadowing.sigma_db`: far above any realistic shadow-fading
/// spread, so a value beyond it is a typo rather than a scenario.
pub const MAX_SHADOWING_SIGMA_DB: f64 = 30.0;

/// Smallest accepted `shadowing.decorrelation_m`. Positions are integer
/// metres, so a finer lattice is just independent per-metre draws, and below it
/// the lattice index arithmetic leaves the range of an `i64`.
pub const MIN_SHADOWING_DECORRELATION_M: f64 = 1.0;

/// Largest accepted `shadowing.decorrelation_m`: beyond it the field is
/// constant across any simulated scenario, which is a typo rather than a model.
pub const MAX_SHADOWING_DECORRELATION_M: f64 = 10_000.0;

fn default_shadowing_decorrelation_m() -> f64 {
    20.0
}

impl Default for ShadowingConfig {
    fn default() -> Self {
        Self {
            sigma_db: 0.0,
            seed: 0,
            decorrelation_m: default_shadowing_decorrelation_m(),
        }
    }
}

impl ShadowingConfig {
    /// Whether shadowing changes any level (`sigma_db > 0`).
    pub fn is_enabled(&self) -> bool {
        self.sigma_db > 0.0
    }

    /// Rejects a block that cannot describe a field: a non-finite or negative
    /// `sigma_db`, one above [`MAX_SHADOWING_SIGMA_DB`], or a `decorrelation_m`
    /// outside [`MIN_SHADOWING_DECORRELATION_M`]..=[`MAX_SHADOWING_DECORRELATION_M`]
    /// (NaN included).
    pub fn validate(&self) -> Result<(), String> {
        if !self.sigma_db.is_finite()
            || self.sigma_db < 0.0
            || self.sigma_db > MAX_SHADOWING_SIGMA_DB
        {
            return Err(format!(
                "shadowing.sigma_db {} must be in 0..={MAX_SHADOWING_SIGMA_DB} dB",
                self.sigma_db
            ));
        }
        if !(MIN_SHADOWING_DECORRELATION_M..=MAX_SHADOWING_DECORRELATION_M)
            .contains(&self.decorrelation_m)
        {
            return Err(format!(
                "shadowing.decorrelation_m {} must be in \
                 {MIN_SHADOWING_DECORRELATION_M}..={MAX_SHADOWING_DECORRELATION_M} m",
                self.decorrelation_m
            ));
        }
        Ok(())
    }
}

/// A UE's straight-line movement (#324): after `start_after_secs` it moves from
/// its `sim_position` toward `target` at `speed_mps`, and stops there.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimMovement {
    /// Where the movement ends.
    pub target: SimPosition,
    /// Speed in metres per second. Zero or negative: the UE does not move.
    pub speed_mps: f64,
    /// Seconds after start-up before the UE starts moving.
    #[serde(default)]
    pub start_after_secs: f64,
}

impl SimMovement {
    /// The position `elapsed` after start-up, for a UE that started at `start`.
    pub fn position_at(&self, start: SimPosition, elapsed: std::time::Duration) -> SimPosition {
        SimPosition::nearest(self.position_m_at(start, elapsed))
    }

    /// [`Self::position_at`] in metres, not rounded to whole ones.
    pub fn position_m_at(&self, start: SimPosition, elapsed: std::time::Duration) -> [f64; 3] {
        let moving_for = elapsed.as_secs_f64() - self.start_after_secs.max(0.0);
        // A NaN speed is "not moving" as well (clippy::neg_cmp_op_on_partial_ord:
        // spelled out rather than hidden in `!(speed > 0.0)`).
        if moving_for <= 0.0 || self.speed_mps.is_nan() || self.speed_mps <= 0.0 {
            return start.metres();
        }
        let (dx, dy, dz) = (
            f64::from(self.target.x) - f64::from(start.x),
            f64::from(self.target.y) - f64::from(start.y),
            f64::from(self.target.z) - f64::from(start.z),
        );
        let length = (dx * dx + dy * dy + dz * dz).sqrt();
        let travelled = self.speed_mps * moving_for;
        if length == 0.0 || travelled >= length {
            return self.target.metres();
        }
        let f = travelled / length;
        [
            f64::from(start.x) + dx * f,
            f64::from(start.y) + dy * f,
            f64::from(start.z) + dz * f,
        ]
    }
}

/// What a configured rule-based agent optimises (nextgsim#483).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentRuleKind {
    /// Moves a UE off this gNB's loaded cell into `cell` (a neighbour's), with
    /// cause "Reduce load in serving cell" (TS 38.413 §9.3.1.2).
    LoadBalancing,
    /// Switches this gNB's own `cell` off the air once it has carried no UE for
    /// `grace_s` (TS 38.300 §15.4.2.1 context; the policy is non-normative).
    EnergySaving,
    /// Demo D446B (nextgsim#484): asks for the configured UE's downlink to be
    /// capped at `mar_bw_dl`, so that the cell's UEs share it.
    FairShare,
    /// Demo D446B (nextgsim#484): asks for the configured UE's downlink at
    /// `mar_bw_dl`, more than its fair share.
    PremiumQos,
}

/// A remote agent whose inbound handovers this gNB can name in its audit
/// (nextgsim#483): the HANDOVER REQUEST names only a cause, so the source gNB ID
/// (from the UE History Information) is mapped to the agent configured for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentPeerConfig {
    /// The source gNB ID.
    pub gnb_id: u32,
    /// The agent on that gNB, e.g. `lb-1`.
    pub agent: String,
}

/// One rule-based agent of the Agent task (nextgsim#483).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRuleConfig {
    /// The agent's id, e.g. `lb-1`, `energy-1`.
    pub id: String,
    /// What it optimises.
    pub kind: AgentRuleKind,
    /// The NR Cell Identity it acts on: the target cell for `load-balancing`,
    /// this gNB's own cell for `energy-saving`.
    pub cell: u64,
    /// Intent priority (1..10). Absent: 8 for load balancing, 5 for energy saving.
    #[serde(default)]
    pub priority: Option<u8>,
    /// `load-balancing`: the connected-UE count at which the serving cell counts
    /// as loaded (load is measured as a UE count).
    #[serde(default = "default_agent_load_threshold_ues")]
    pub load_threshold_ues: u32,
    /// `energy-saving`: seconds the switch-off stays Pending before it executes.
    #[serde(default = "default_agent_grace_s")]
    pub grace_s: u64,
    /// `energy-saving`: seconds an admitted load-balancing UE is not handed back
    /// to its source cell by an A3 report.
    #[serde(default = "default_agent_handback_hold_s")]
    pub handback_hold_s: u64,
    /// `energy-saving`: remote agents its inbound handovers come from.
    #[serde(default)]
    pub peers: Vec<AgentPeerConfig>,
    /// `fair-share` and `premium-qos` (D446B, nextgsim#484): the downlink bit rate
    /// the agent asks for, as a TS 29.571 `BitRate` (`"1 Mbps"`); see
    /// [`bit_rate_bps`]. Absent for the other kinds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mar_bw_dl: Option<String>,
}

fn default_agent_load_threshold_ues() -> u32 {
    1
}
fn default_agent_grace_s() -> u64 {
    20
}
fn default_agent_handback_hold_s() -> u64 {
    60
}

impl AgentRuleConfig {
    /// The intent priority: the configured one, else the kind's default.
    pub fn priority(&self) -> u8 {
        self.priority.unwrap_or(match self.kind {
            AgentRuleKind::LoadBalancing | AgentRuleKind::FairShare => 8,
            AgentRuleKind::EnergySaving | AgentRuleKind::PremiumQos => 5,
        })
    }
}

/// Where demo D446B's agents send their decision (nextgsim#484): the PCF's
/// Npcf_PolicyAuthorization service, for one UE's downlink flow. The gNB acts as
/// a trusted AF; the UE's address comes from this config, not from the network.
///
/// Read only by a gNB built with the `demo-d446b-agent-mbr` feature and with that
/// demo active; otherwise ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyAuthorizationConfig {
    /// The PCF's apiRoot, e.g. `http://pcf.nextgcore:7777`; the request goes to
    /// `{pcf_uri}/npcf-policyauthorization/v1/app-sessions`.
    pub pcf_uri: String,
    /// The UE's IPv4 address on its PDU session (`ueIpv4`, TS 29.514).
    pub ue_ipv4: std::net::Ipv4Addr,
    /// The IPFilterRule of the media sub-component (`fDescs`, TS 29.514), e.g.
    /// `permit out 17 from 10.45.0.1 to 10.45.0.2`: downlink only.
    pub flow_description: String,
    /// The AF's notification URI (`notifUri`), mandatory in the request. The gNB
    /// serves nothing there; the PCF's notifications to it fail and are logged.
    pub notif_uri: String,
}

/// Demo D446C's agents and the NRF that authorises them (nextgsim#485).
///
/// Read only by a gNB built with the `demo-d446c-agent-oauth` feature and with
/// that demo active; otherwise ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentOauthConfig {
    /// The NRF's apiRoot. `https://`: only over TLS can the NRF tie an agent's
    /// NF instance ID to its certificate.
    pub nrf_uri: String,
    /// The CA the NRF's certificate must chain to (PEM).
    pub nrf_ca_cert: std::path::PathBuf,
    /// The name in the NRF's certificate, when it is not the host of `nrf_uri`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nrf_server_name: Option<String>,
    /// Where each agent's public CCA key goes, as `<nf_instance_id>.jwk`. The
    /// NRF trusts it only once it is in the NRF's own trusted-keys directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cca_public_jwk_dir: Option<std::path::PathBuf>,
    /// How long the agents wait for an NWDAF at the NRF, in seconds.
    #[serde(default = "default_agent_oauth_wait_s")]
    pub discovery_timeout_s: u64,
    /// How long an agent goes on when the NRF does not know its key yet
    /// (`invalid_client`) or does not take its registration, in seconds. 0: one
    /// attempt.
    #[serde(default = "default_agent_oauth_wait_s")]
    pub trust_timeout_s: u64,
    /// The time between two such attempts, in seconds.
    #[serde(default = "default_agent_oauth_retry_s")]
    pub retry_interval_s: u64,
    /// The agents.
    pub agents: Vec<OauthAgentConfig>,
}

fn default_agent_oauth_wait_s() -> u64 {
    120
}

fn default_agent_oauth_retry_s() -> u64 {
    3
}

/// One agent of demo D446C.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OauthAgentConfig {
    /// Its name in the log and the audit.
    pub id: String,
    /// Its NF instance ID: a lower-case UUID, the one its certificate names.
    pub nf_instance_id: String,
    /// How it asks for the analytics.
    pub behaviour: OauthAgentBehaviour,
    /// The file of its CCA signing key, created when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cca_key_file: Option<std::path::PathBuf>,
    /// Its certificate chain (PEM), presented to the NRF.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_cert: Option<std::path::PathBuf>,
    /// The certificate's private key (PEM).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_key: Option<std::path::PathBuf>,
}

/// How an agent of demo D446C asks for the analytics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OauthAgentBehaviour {
    /// Registers at the NRF as an AF, asks it for an access token and calls the
    /// NWDAF with that token. Without a token it calls nothing.
    ClientCredentials,
    /// Never asks the NRF: calls the NWDAF with a token it signed itself.
    ForgedBearer,
}

impl AgentOauthConfig {
    /// Whether the block is usable; the error names the field.
    pub fn validate(&self) -> Result<(), String> {
        match self.nrf_uri.strip_prefix("https://") {
            Some(rest) if !rest.is_empty() && !rest.starts_with('/') => {}
            _ => {
                return Err(format!(
                    "nrf_uri {:?}: an https:// URI with a host is required (the NRF ties an \
                     agent's NF instance ID to its certificate only over TLS)",
                    self.nrf_uri
                ))
            }
        }
        for (field, value, range) in [
            ("discovery_timeout_s", self.discovery_timeout_s, 1..=600),
            ("trust_timeout_s", self.trust_timeout_s, 0..=600),
            ("retry_interval_s", self.retry_interval_s, 1..=60),
        ] {
            if !range.contains(&value) {
                return Err(format!(
                    "{field} {value}: {}..={} is allowed",
                    range.start(),
                    range.end()
                ));
            }
        }
        for (i, a) in self.agents.iter().enumerate() {
            let name_ok = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-';
            if a.id.is_empty() || a.id.len() > 32 || !a.id.bytes().all(name_ok) {
                return Err(format!(
                    "agents[{i}].id {:?}: 1 to 32 of a-z, 0-9 and '-' are allowed",
                    a.id
                ));
            }
            let id = &a.id;
            if !is_lower_case_uuid(&a.nf_instance_id) {
                return Err(format!(
                    "agents[{id}].nf_instance_id {:?} is not a lower-case UUID",
                    a.nf_instance_id
                ));
            }
            // Two agents with one key file would be one identity to the NRF.
            for b in &self.agents[..i] {
                if b.id == a.id {
                    return Err(format!("agents[{id}] is there twice"));
                }
                if b.nf_instance_id == a.nf_instance_id {
                    return Err(format!("agents[{id}] has the nf_instance_id of {}", b.id));
                }
                if a.cca_key_file.is_some() && a.cca_key_file == b.cca_key_file {
                    return Err(format!("agents[{id}] has the cca_key_file of {}", b.id));
                }
            }
            for (field, value) in [
                ("cca_key_file", &a.cca_key_file),
                ("client_cert", &a.client_cert),
                ("client_key", &a.client_key),
            ] {
                match (a.behaviour, value) {
                    (OauthAgentBehaviour::ClientCredentials, None) => {
                        return Err(format!("agents[{id}].{field} is required"))
                    }
                    (OauthAgentBehaviour::ForgedBearer, Some(_)) => {
                        return Err(format!(
                            "agents[{id}].{field}: a forged-bearer agent has no identity at the NRF"
                        ))
                    }
                    _ => {}
                }
            }
        }
        // A client-credentials agent's certificate is what discovery uses.
        if !self
            .agents
            .iter()
            .any(|a| a.behaviour == OauthAgentBehaviour::ClientCredentials)
        {
            return Err("agents: no client-credentials agent".into());
        }
        Ok(())
    }
}

fn is_lower_case_uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_digit() || (b'a'..=b'f').contains(&b),
        })
}

/// A TS 29.571 `BitRate` (`"<number> <unit>"`, the unit one of bps, Kbps, Mbps,
/// Gbps or Tbps, the number with at most one decimal point) in bit/s. Zero and a
/// rate past `u64::MAX` are refused: a zero MBR would black-hole the flow.
pub fn bit_rate_bps(rate: &str) -> Result<u64, String> {
    let bad = || format!("{rate:?} is not a BitRate such as \"1 Mbps\" (TS 29.571)");
    let (number, unit) = rate.split_once(' ').ok_or_else(bad)?;
    let scale: u64 = match unit {
        "bps" => 1,
        "Kbps" => 1_000,
        "Mbps" => 1_000_000,
        "Gbps" => 1_000_000_000,
        "Tbps" => 1_000_000_000_000,
        _ => return Err(bad()),
    };
    let (whole, frac) = number.split_once('.').unwrap_or((number, ""));
    let digits = |d: &str| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit());
    if !digits(whole) || (number.contains('.') && !digits(frac)) {
        return Err(bad());
    }
    let whole: u64 = whole.parse().map_err(|_| bad())?;
    let mut bps = whole.checked_mul(scale).ok_or_else(bad)?;
    let mut place = scale;
    for d in frac.bytes() {
        place /= 10;
        bps = bps
            .checked_add(u64::from(d - b'0') * place)
            .ok_or_else(bad)?;
    }
    if bps == 0 {
        return Err(format!("{rate:?} is zero: an MBR of 0 would carry nothing"));
    }
    Ok(bps)
}

/// One neighbouring gNB cell of the D440A paging grid (nextgsim#462).
///
/// The identity is what TS 38.413 needs to name the cell and its node in
/// *Information on Recommended Cells and RAN Nodes for Paging* (§9.3.1.100):
/// in *Recommended Cells for Paging* (§9.3.1.71), the NR CGI (§9.3.1.7, this
/// gNB's PLMN plus `nci`); in *Recommended RAN Nodes for Paging* (§9.3.1.101),
/// the Global gNB ID (§9.3.1.6, the leftmost `gnb_id_length` bits of `nci`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PagingGridEntry {
    /// The neighbour cell's NR Cell Identity (36 bits).
    pub nci: u64,
    /// The neighbour's gNB ID length in bits (22..32). Absent: this gNB's own.
    #[serde(default)]
    pub gnb_id_length: Option<u8>,
    /// Where the neighbour's antenna stands, in metres (its own `sim_position`).
    pub position: SimPosition,
}

/// The most entries a paging grid may hold.
pub const PAGING_GRID_MAX_ENTRIES: usize = 256;

impl PagingGridEntry {
    /// The neighbour's gNB ID, given this gNB's own ID length as the default.
    pub fn gnb_id(&self, own_gnb_id_length: u8) -> u32 {
        let len = self.gnb_id_length.unwrap_or(own_gnb_id_length);
        ((self.nci & 0xF_FFFF_FFFF) >> (36 - u32::from(len.clamp(22, 32)))) as u32
    }
}

/// One neighbouring gNB cell a handover may target (#324).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoverNeighbourConfig {
    /// The neighbour cell's NR Cell Identity (36 bits). Its PCI is `nci % 1008`,
    /// this tree's convention (#37), and its gNB ID the top `gnb_id_length` bits.
    pub nci: u64,
    /// The neighbour cell's Tracking Area Code.
    pub tac: u32,
    /// The neighbour cell's PLMN. Absent: this gNB's own.
    #[serde(default)]
    pub plmn: Option<Plmn>,
    /// The neighbour's gNB ID length in bits (22..32). Absent: this gNB's own.
    #[serde(default)]
    pub gnb_id_length: Option<u8>,
    /// Where the neighbour's antenna stands, in metres (its own `sim_position`).
    ///
    /// Read only by a gNB built with the `demo-d441d-predictive-ho` feature and
    /// with that demo active (nextgsim#467): its predictor and its shadow A3
    /// evaluator need to know where a target cell is, which an A3 report never
    /// says. Ignored otherwise, so absent (the default) changes nothing.
    #[serde(default)]
    pub position: Option<SimPosition>,
}

impl HandoverNeighbourConfig {
    /// The neighbour cell's `physCellId` (`nci % 1008`).
    pub fn phys_cell_id(&self) -> u16 {
        (self.nci % 1008) as u16
    }

    /// The neighbour's gNB ID, given this gNB's own ID length as the default.
    pub fn gnb_id(&self, own_gnb_id_length: u8) -> u32 {
        let len = self
            .gnb_id_length
            .unwrap_or(own_gnb_id_length)
            .clamp(22, 32);
        ((self.nci & 0xF_FFFF_FFFF) >> (36 - u32::from(len))) as u32
    }
}

/// Operator key type for authentication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OpType {
    /// Operator key (OP) - needs to be converted to `OPc`
    Op,
    /// Operator key derived (`OPc`) - used directly
    #[default]
    Opc,
}

/// Supported NAS security algorithms.
///
/// Defines which integrity and ciphering algorithms the UE supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupportedAlgs {
    /// NIA1 (SNOW3G-based integrity)
    pub nia1: bool,
    /// NIA2 (AES-based integrity)
    pub nia2: bool,
    /// NIA3 (ZUC-based integrity)
    pub nia3: bool,
    /// NEA1 (SNOW3G-based ciphering)
    pub nea1: bool,
    /// NEA2 (AES-based ciphering)
    pub nea2: bool,
    /// NEA3 (ZUC-based ciphering)
    pub nea3: bool,
}

impl Default for SupportedAlgs {
    fn default() -> Self {
        Self {
            nia1: true,
            nia2: true,
            nia3: true,
            nea1: true,
            nea2: true,
            nea3: true,
        }
    }
}

// =====================================================================// 6G Post-Quantum Cryptography (PQC) Configuration
// =====================================================================
/// Post-quantum Key Encapsulation Mechanism (KEM) algorithm.
///
/// Only algorithms `nextgsim-crypto` actually implements are selectable. The
/// backing implementation is RustCrypto `ml-kem` (FIPS 203), whose parameter
/// sets are ML-KEM-512/768/1024; the `Kyber*` names here are the pre-
/// standardisation spelling of exactly those three.
///
/// `Ntru` and `Saber` were previously offered here with no implementation
/// behind them, so selecting one silently produced no PQC at all. They are
/// removed rather than left as traps: NIST did not standardise either, and
/// SABER was not selected in the PQC process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum KemAlgorithm {
    /// No post-quantum KEM (classical only)
    #[default]
    None,
    /// ML-KEM-512 (FIPS 203; formerly CRYSTALS-Kyber-512)
    Kyber512,
    /// ML-KEM-768 (FIPS 203; formerly CRYSTALS-Kyber-768)
    Kyber768,
    /// ML-KEM-1024 (FIPS 203; formerly CRYSTALS-Kyber-1024)
    Kyber1024,
}

impl fmt::Display for KemAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KemAlgorithm::None => write!(f, "none"),
            KemAlgorithm::Kyber512 => write!(f, "kyber512"),
            KemAlgorithm::Kyber768 => write!(f, "kyber768"),
            KemAlgorithm::Kyber1024 => write!(f, "kyber1024"),
        }
    }
}

/// Post-quantum signature algorithm.
///
/// Only algorithms `nextgsim-crypto` actually implements are selectable. The
/// backing implementation is RustCrypto `ml-dsa` (FIPS 204), whose parameter
/// sets are ML-DSA-44/65/87; the `Dilithium*` names here are the pre-
/// standardisation spelling of exactly those three.
///
/// `Falcon512`, `Falcon1024` and `SphincsSha256` were previously offered here
/// with no implementation behind them, so selecting one silently produced no
/// PQC signatures at all. FN-DSA (Falcon) and SLH-DSA (SPHINCS+) are real NIST
/// selections, so these can come back — but as variants with code behind them,
/// not as config values that quietly do nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SignAlgorithm {
    /// No post-quantum signatures (classical only)
    #[default]
    None,
    /// ML-DSA-44 (FIPS 204; formerly CRYSTALS-Dilithium-2)
    Dilithium2,
    /// ML-DSA-65 (FIPS 204; formerly CRYSTALS-Dilithium-3)
    Dilithium3,
    /// ML-DSA-87 (FIPS 204; formerly CRYSTALS-Dilithium-5)
    Dilithium5,
}

impl fmt::Display for SignAlgorithm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SignAlgorithm::None => write!(f, "none"),
            SignAlgorithm::Dilithium2 => write!(f, "dilithium2"),
            SignAlgorithm::Dilithium3 => write!(f, "dilithium3"),
            SignAlgorithm::Dilithium5 => write!(f, "dilithium5"),
        }
    }
}

/// Hybrid mode for combining classical and post-quantum cryptography.
///
/// Defines how classical and PQC algorithms are combined for transitional security.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HybridMode {
    /// Classical cryptography only (no PQC)
    #[default]
    ClassicalOnly,
    /// Post-quantum cryptography only (no classical)
    PqcOnly,
    /// Hybrid: use both classical and PQC in parallel
    HybridParallel,
    /// Hybrid: concatenate outputs of classical and PQC
    HybridConcatenate,
    /// Hybrid: XOR outputs of classical and PQC
    HybridXor,
}

impl fmt::Display for HybridMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HybridMode::ClassicalOnly => write!(f, "classical-only"),
            HybridMode::PqcOnly => write!(f, "pqc-only"),
            HybridMode::HybridParallel => write!(f, "hybrid-parallel"),
            HybridMode::HybridConcatenate => write!(f, "hybrid-concatenate"),
            HybridMode::HybridXor => write!(f, "hybrid-xor"),
        }
    }
}

/// Post-quantum cryptography configuration.
///
/// Defines the PQC algorithms and modes to use for quantum-resistant security.
///
/// Every field is `#[serde(default)]` so a partial `pqc:` block is accepted —
/// which the shipped `config/ue.yaml` relies on, since it sets only `enabled`.
/// Without these, correcting the block's YAML key turned a silently-ignored
/// section into a hard startup failure ("missing field `kem_algorithm`").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PqcConfig {
    /// Whether PQC is enabled
    #[serde(default)]
    pub enabled: bool,
    /// KEM algorithm for key exchange
    #[serde(default)]
    pub kem_algorithm: KemAlgorithm,
    /// Signature algorithm for authentication
    #[serde(default)]
    pub sign_algorithm: SignAlgorithm,
    /// Hybrid mode for combining classical and PQC
    #[serde(default)]
    pub hybrid_mode: HybridMode,
}

impl PqcConfig {
    /// Creates a new PQC configuration with specified algorithms.
    pub fn new(kem: KemAlgorithm, sign: SignAlgorithm, mode: HybridMode) -> Self {
        Self {
            enabled: kem != KemAlgorithm::None || sign != SignAlgorithm::None,
            kem_algorithm: kem,
            sign_algorithm: sign,
            hybrid_mode: mode,
        }
    }
}

/// NTN (Non-Terrestrial Network) configuration.
///
/// The details of a cell on a satellite (3GPP TS 38.300 §16.14). Every key has a
/// default. The delay of the radio link is not one of them: it comes from the distance.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NtnConfig {
    /// Satellite type (LEO, MEO, GEO, HAPS): its altitude, when no other is given.
    pub satellite_type: String,
    /// Common timing advance in microseconds: the round trip of the feeder link,
    /// between the satellite and the gNB on the ground (TS 38.300 §16.14.2.1).
    pub common_ta_us: u64,
    /// K-offset for HARQ timing, in slots of 1 ms. Left out, it is calculated from
    /// the altitude.
    pub k_offset: Option<u16>,
    /// The satellite's ECEF position and velocity (issue #56), in place of
    /// [`GnbConfig::location`]. SIB19 carries them as `ephemerisInfo`, from which the
    /// UE computes its RTT (TS 38.300 §16.14.2.2). This satellite does not move,
    /// whatever its velocity says.
    pub ephemeris: Option<NtnEphemerisConfig>,
    /// `ntn-UlSyncValidityDuration` in seconds: how long the UE may keep applying
    /// this configuration before it must re-acquire (TS 38.331 `NTN-Config-r17`).
    ///
    /// Must be one of the values the ENUMERATED defines — 5..60 in 5 s steps, then
    /// 120, 180, 240, 900. A value outside the set fails the SIB19 build rather
    /// than being rounded to a validity the network never chose.
    pub ul_sync_validity_s: u16,
}

impl Default for NtnConfig {
    fn default() -> Self {
        Self {
            satellite_type: "LEO".to_string(),
            common_ta_us: 0,
            k_offset: None,
            ephemeris: None,
            // s30: long enough that a simulator run does not spend its time
            // re-acquiring, short enough to be a plausible LEO value (a 600 km pass
            // lasts minutes).
            ul_sync_validity_s: 30,
        }
    }
}

/// The satellite ephemeris an NTN cell broadcasts in SIB19 (issue #56).
///
/// ECEF metres and metres per second, converted to the wire's 1.3 m / 0.06 m/s
/// steps by `nextgsim_rrc`'s `EphemerisStateVector::from_ecef`. Configured in SI
/// units rather than in raw steps because an operator writing a satellite position
/// should not have to divide by 1.3, and a mis-scaled ephemeris is exactly the
/// defect that would make every derived timing advance wrong while every
/// round-trip test stayed green.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NtnEphemerisConfig {
    /// ECEF position in metres, `[x, y, z]`.
    pub position_m: [f64; 3],
    /// ECEF velocity in metres per second, `[vx, vy, vz]`.
    pub velocity_m_s: [f64; 3],
}

impl Default for NtnEphemerisConfig {
    fn default() -> Self {
        // A 600 km LEO satellite on the equator at longitude 0, receding radially
        // at 1 km/s. WGS84 equatorial radius 6 378 137 m.
        Self {
            position_m: [6_378_137.0 + 600_000.0, 0.0, 0.0],
            velocity_m_s: [1000.0, 0.0, 0.0],
        }
    }
}

/// S-band, the frequency range the 3GPP NTN work items target. See
/// [`UeConfig::ntn_uplink_carrier_hz`].
fn default_ntn_uplink_carrier_hz() -> f64 {
    2e9
}

/// What the gNB and the UE log at start when `as_security_enabled` is `false`.
pub const AS_SECURITY_OFF_WARNING: &str = "AS security is OFF (as_security_enabled: false): \
     RRC messages go without integrity protection and ciphering, against TS 33.501 §5.3.3. \
     Use this for debugging only, with the same setting on the gNB and the UE";

/// What the gNB logs at start when it has AS security on and broadcasts no SIB1.
pub const NO_SIB1_WITH_AS_SECURITY_WARNING: &str = "This gNB broadcasts no SIB1 \
     (si_broadcast_period_ms: 0): a UE with as_security_enabled does not use the cell, because \
     its keys and MACs are computed over the cell identity in SIB1";

/// Keys of a gNB file that nothing read when they were removed (#913).
const GNB_KEYS_WITHOUT_EFFECT: &[WithoutEffect] = &[
    WithoutEffect::new("ignore_stream_ids"),
    WithoutEffect::new("mbs_enabled"),
    WithoutEffect::new("prose_enabled"),
    WithoutEffect::new("lcs_enabled"),
    WithoutEffect::new("xr_qos_enabled"),
    WithoutEffect::new("ai_ml_nr_enabled"),
    WithoutEffect::new("ambient_iot_enabled"),
    WithoutEffect::new("uav_enabled"),
    WithoutEffect::new("ranging_enabled"),
    WithoutEffect::new("ntn_config.propagation_delay_us"),
    WithoutEffect::new("ntn_config.satellite_id"),
    WithoutEffect::new("ntn_config.cell_center_lat"),
    WithoutEffect::new("ntn_config.cell_center_lon"),
    WithoutEffect::new("ntn_config.cell_radius_km"),
    WithoutEffect::unless("ntn_config.earth_fixed", "true"),
    WithoutEffect::new("ntn_config.autonomous_ta"),
    WithoutEffect::unless("ntn_config.max_doppler_hz", "0.0"),
    WithoutEffect::new("snpn_config.cag_ids"),
    WithoutEffect::new("snpn_config.onboarding_enabled"),
];

/// Keys of a UE file that nothing read when they were removed (#913).
const UE_KEYS_WITHOUT_EFFECT: &[WithoutEffect] = &[
    WithoutEffect::unless("amf", "[128, 0]"),
    WithoutEffect::new("pin_role"),
    WithoutEffect::new("xr_config"),
    WithoutEffect::new("ambient_iot_config"),
    WithoutEffect::new("redcap_r18"),
    WithoutEffect::new("v2x_config"),
    WithoutEffect::new("uav_config.uss_address"),
    WithoutEffect::new("uav_config.c2_link_required"),
    WithoutEffect::new("prose_config.peer_timeout_ms"),
    WithoutEffect::new("ranging_config.target_accuracy_meters"),
    WithoutEffect::new("snpn_config.cag_ids"),
    WithoutEffect::new("snpn_config.onboarding_enabled"),
];

fn default_true() -> bool {
    true
}

/// SNPN (Standalone Non-Public Network) configuration (Rel-17, TS 23.501).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnpnConfig {
    /// Network Identifier (NID) for the SNPN
    pub nid: String,
}

impl SnpnConfig {
    /// The NID as a 44-bit value; `None` unless `nid` is 11 hexadecimal digits
    /// (TS 23.003 §12.7.1).
    pub fn nid_value(&self) -> Option<u64> {
        let digits = self.nid.len() == 11 && self.nid.bytes().all(|b| b.is_ascii_hexdigit());
        digits
            .then(|| u64::from_str_radix(&self.nid, 16).ok())
            .flatten()
    }
}

/// One configured inter-RAT (E-UTRA) neighbour cell, the measurement source for
/// events B1 and B2 (TS 38.331 §5.5.4.8, §5.5.4.9).
///
/// This is a **static stand-in, not a modelled radio.** RLS carries NR cells
/// exclusively — an `RlsHeartbeatAck` reports one dBm per NR cell — so nothing in
/// the simulator can produce a measured E-UTRA level. Configuring one says "an
/// LTE cell of this strength is there", which is enough to exercise the inter-RAT
/// trigger logic and honest about not being a propagation result: the level never
/// changes with distance, fading or the channel model.
/// Idle-mode cell reselection parameters a cell broadcasts (issue #50).
///
/// These are the inputs to the TS 38.304 §5.2.4.6 R-criterion. The UE used to
/// take `q_hyst_db` and `t_reselection_s` from compile-time constants
/// (`DEFAULT_Q_HYST_DB`, `CELL_RESELECTION_TIME_TO_TRIGGER_MS`) and had no
/// concept of the others; broadcasting them is what lets a cell decide its own
/// mobility behaviour.
///
/// The defaults reproduce the constants the UE previously hardcoded, so an
/// existing config broadcasts what the UE used to assume.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellReselectionBroadcastConfig {
    /// Whether to broadcast SIB2/SIB3/SIB4 at all.
    ///
    /// **`true` by default.** Unlike the switches this tree usually defaults off,
    /// broadcasting these is what makes the UE's reselection parameters come from
    /// the network instead of from a constant, and defaulting it off would leave
    /// the headline defect unfixed in the shipped configuration. A cell that
    /// genuinely wants the pre-#50 behaviour sets this to `false`, and the UE
    /// then falls back to its constants with a log line saying so.
    #[serde(default = "default_true")]
    pub broadcast: bool,
    /// `q-Hyst` in dB — added to the SERVING cell's level in `R_s`, so it is the
    /// margin a neighbour must beat.
    ///
    /// Must be one of the values TS 38.331 enumerates (0-6 in 1 dB steps, then
    /// 8-24 in 2 dB steps); anything else fails the SIB2 build rather than being
    /// rounded, because a silently adjusted hysteresis surfaces as a flaky
    /// margin comparison rather than as a configuration error.
    #[serde(default = "default_q_hyst_db")]
    pub q_hyst_db: i32,
    /// `t-ReselectionNR` in seconds (0..7) — how long a neighbour must stay
    /// better ranked before the UE reselects.
    ///
    /// The UE's old constant was 1000 ms, so the default is 1 s.
    #[serde(default = "default_t_reselection_s")]
    pub t_reselection_s: u8,
    /// `cellReselectionPriority` of this cell's own frequency (0..7).
    #[serde(default = "default_cell_reselection_priority")]
    pub cell_reselection_priority: u8,
    /// `s-IntraSearchP` in units of 2 dB (0..31) — the threshold below which the
    /// UE starts measuring intra-frequency neighbours. The default of 31 (62 dB)
    /// means "always measure", which is what the UE did before this existed.
    #[serde(default = "default_s_intra_search_p")]
    pub s_intra_search_p: u8,
    /// `threshServingLowP` in units of 2 dB (0..31).
    #[serde(default = "default_thresh_serving_low_p")]
    pub thresh_serving_low_p: u8,
    /// Intra-frequency neighbours and their per-cell `q-OffsetCell`, broadcast in
    /// SIB3. Up to 16 (the `IntraFreqNeighCellList` bound).
    ///
    /// Empty (the default) means SIB3 carries no neighbour list, and every
    /// neighbour is then ranked with `Qoffset = 0`.
    #[serde(default)]
    pub intra_freq_neighbours: Vec<IntraFreqNeighbourConfig>,
    /// Other carriers and their reselection priorities, broadcast in SIB4.
    ///
    /// Empty (the default) means no SIB4 is broadcast at all, rather than a SIB4
    /// with an empty list: `interFreqCarrierFreqList` is `SIZE (1..maxFreq)` and
    /// a zero-length list is not encodable.
    #[serde(default)]
    pub inter_freq_carriers: Vec<InterFreqCarrierConfig>,
}

/// The access barring of a cell (TS 38.331 §6.3.2 `uac-BarringInfo`), in the values of the
/// specification.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UacBarringConfig {
    /// `uac-BarringInfoSetList`, 1 to 8 entries. The entries of the other lists name one by its
    /// place, from 1.
    pub info_sets: Vec<UacBarringInfoSetConfig>,
    /// `uac-BarringForCommon`: the barred access categories, for each PLMN without an entry of
    /// its own.
    #[serde(default)]
    pub common: Vec<UacCategoryBarringConfig>,
    /// `uac-BarringPerPLMN-List`: an entry replaces `common` for its PLMN.
    #[serde(default)]
    pub per_plmn: Vec<UacPlmnBarringConfig>,
}

/// One `UAC-BarringInfoSet` (TS 38.331 §6.3.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UacBarringInfoSetConfig {
    /// `uac-BarringFactor`: how many percent of the access attempts are allowed. One of 0, 5,
    /// 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90 and 95.
    pub factor_percent: u8,
    /// `uac-BarringTime` in seconds: 4, 8, 16, 32, 64, 128, 256 or 512. T390 of a barred UE is
    /// 0.7 to 1.3 times this.
    pub time_s: u16,
    /// The access identities (1, 2, 11 to 15) that this set bars like identity 0
    /// (`uac-BarringForAccessIdentity`). Those not listed are always allowed.
    #[serde(default)]
    pub checked_identities: Vec<u8>,
}

/// One `UAC-BarringPerCat` (TS 38.331 §6.3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UacCategoryBarringConfig {
    /// Access category (1 to 63, TS 24.501 table 4.5.2.2), such as 3 for signalling and 7 for
    /// data
    pub access_category: u8,
    /// Which of the `info_sets` applies, from 1
    pub info_set: u8,
}

/// One `UAC-BarringPerPLMN` (TS 38.331 §6.3.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UacPlmnBarringConfig {
    /// `plmn-IdentityIndex`: the place of the PLMN in SIB1, from 1. This gNB broadcasts one.
    pub plmn_index: u8,
    /// The barred access categories of the PLMN; empty bars nothing in it.
    #[serde(default)]
    pub categories: Vec<UacCategoryBarringConfig>,
}

impl Default for CellReselectionBroadcastConfig {
    fn default() -> Self {
        Self {
            broadcast: default_true(),
            q_hyst_db: default_q_hyst_db(),
            t_reselection_s: default_t_reselection_s(),
            cell_reselection_priority: default_cell_reselection_priority(),
            s_intra_search_p: default_s_intra_search_p(),
            thresh_serving_low_p: default_thresh_serving_low_p(),
            intra_freq_neighbours: Vec::new(),
            inter_freq_carriers: Vec::new(),
        }
    }
}

/// One SIB3 `intraFreqNeighCellList` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntraFreqNeighbourConfig {
    /// `physCellId` (0..1007) of the neighbour.
    ///
    /// This tree derives a cell's PCI from its NR Cell Identity
    /// (`phys_cell_id_from_nci`, the convention recorded for #37, because a real
    /// PCI comes from the SSB and there is no PHY here). So the value to put
    /// here for a neighbouring gNB is `nci % 1008` of that gNB's `nci`.
    pub phys_cell_id: u16,
    /// `q-OffsetCell` in dB — SUBTRACTED from this neighbour's level in `R_n`,
    /// so POSITIVE makes the neighbour less attractive.
    ///
    /// Must be one of the values TS 38.331 enumerates (-24..-6 and 6..24 in 2 dB
    /// steps, -5..5 in 1 dB steps).
    #[serde(default)]
    pub q_offset_db: i32,
}

/// One SIB4 `interFreqCarrierFreqList` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterFreqCarrierConfig {
    /// `dl-CarrierFreq` (ARFCN) of the other carrier
    pub dl_carrier_freq: u32,
    /// `cellReselectionPriority` for this carrier (0..7)
    pub cell_reselection_priority: u8,
    /// `threshX-HighP` in units of 2 dB (0..31)
    #[serde(default = "default_thresh_x_high_p")]
    pub thresh_x_high_p: u8,
    /// `threshX-LowP` in units of 2 dB (0..31)
    #[serde(default = "default_thresh_x_low_p")]
    pub thresh_x_low_p: u8,
    /// `q-RxLevMin` in units of 2 dBm
    #[serde(default = "default_inter_freq_q_rx_lev_min")]
    pub q_rx_lev_min: i8,
    /// `t-ReselectionNR` for this carrier, in seconds (0..7)
    #[serde(default = "default_t_reselection_s")]
    pub t_reselection_s: u8,
}

/// 4 dB, the UE's former `DEFAULT_Q_HYST_DB`.
fn default_q_hyst_db() -> i32 {
    4
}

/// 1 s, the UE's former `CELL_RESELECTION_TIME_TO_TRIGGER_MS` of 1000 ms.
fn default_t_reselection_s() -> u8 {
    1
}

/// Mid-range. TS 38.304 §5.2.4.1 never reselects to a LOWER-priority frequency
/// while the serving one is good enough, so a cell that gave itself 0 could not
/// be left for an equal-priority neighbour under the priority rules.
/// 3 dB: the same A3 offset the UE's default measurement configuration uses, so an
/// armed CHO candidate and a measurement report agree about what "better" means.
fn default_cho_a3_offset_db() -> f64 {
    3.0
}
/// 1 dB, matching the UE's default A3 hysteresis.
fn default_cho_hysteresis_db() -> f64 {
    1.0
}
fn default_cell_reselection_priority() -> u8 {
    4
}

/// 31 (62 dB), the maximum: "always measure intra-frequency neighbours", which is
/// what the UE did before `s-IntraSearchP` existed here.
fn default_s_intra_search_p() -> u8 {
    31
}

fn default_thresh_serving_low_p() -> u8 {
    4
}

fn default_thresh_x_high_p() -> u8 {
    8
}

fn default_thresh_x_low_p() -> u8 {
    4
}

/// -70 in units of 2 dBm, i.e. -140 dBm: the most permissive the range allows,
/// matching the gNB's SIB1 `Q_RX_LEV_MIN` for the same reason.
fn default_inter_freq_q_rx_lev_min() -> i8 {
    -70
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EutraNeighbourConfig {
    /// E-UTRA carrier frequency (EARFCN). `measObjectEUTRA` is per carrier, and
    /// the physical cell identity is unique within one.
    pub earfcn: u32,
    /// E-UTRA physical cell identity (0-503)
    pub pci: u16,
    /// The level the UE reports for this cell, in dBm
    pub rsrp_dbm: i32,
    /// Ocn, the cell specific offset (`cellIndividualOffset`), in dB. Part of
    /// the B1/B2 inequalities.
    #[serde(default)]
    pub cell_individual_offset_db: i32,
    /// Ofn, the offset of the carrier frequency (`eutra-Q-OffsetRange`), in dB.
    /// Applies to every configured cell on the same EARFCN; the last entry for a
    /// given EARFCN wins, so keep it consistent across cells of one carrier.
    #[serde(default)]
    pub frequency_offset_db: i32,
}

/// UE Route Selection Policy rule (Rel-17, TS 24.526).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrspRule {
    /// Rule precedence (lower = higher priority)
    pub precedence: u8,
    /// Traffic descriptor (app ID or IP descriptor)
    pub traffic_descriptor: String,
    /// Route selection descriptors
    pub route_descriptors: Vec<RouteDescriptor>,
}

/// Route selection descriptor for URSP.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteDescriptor {
    /// Preferred S-NSSAI
    pub s_nssai: Option<SNssai>,
    /// Preferred DNN
    pub dnn: Option<String>,
    /// PDU session type preference
    pub session_type: Option<PduSessionType>,
    /// SSC mode preference (1, 2, or 3)
    pub ssc_mode: Option<u8>,
}

// =====================================================================// Rel-18 UAV (Unmanned Aerial Vehicle) Configuration (TS 23.256)
// =====================================================================
/// UAV UE configuration for aerial vehicle identification and tracking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UavConfig {
    /// Whether this UE is a UAV (aerial UE)
    #[serde(default)]
    pub is_aerial_ue: bool,
    /// UAV ID (Civil Aviation Authority assigned)
    pub uav_id: Option<String>,
    /// Maximum flight altitude (meters)
    #[serde(default = "default_uav_alt")]
    pub max_altitude_meters: f64,
    /// Put the UAV's Remote ID (`uav_id`) in the UE's UAV tracking report
    /// (#599). Off, the report carries the position alone. Direct Remote ID
    /// broadcast (ASTM F3411 over PC5) is not implemented.
    #[serde(default)]
    pub remote_id_enabled: bool,
    /// Opaque UUAA payload the UE sends when the network asks for the
    /// service-level authentication and authorization procedure
    /// (TS 24.501 §9.11.2.13, carried in a Service-level-AA container over
    /// UL NAS TRANSPORT). Hex, e.g. `"a1b2c3"`.
    ///
    /// There is no default and none is synthesised: TS 23.256 puts the UUAA
    /// credential exchange in the application layer between the UE's UAS
    /// application and the USS, which this simulator does not model, so a
    /// fabricated payload would look like a working UUAA while authenticating
    /// nothing. Unset means the UE records a pending indication and does not
    /// answer it.
    #[serde(default)]
    pub uuaa_payload_hex: Option<String>,
}

impl UavConfig {
    /// The configured UUAA payload as bytes. `None` when unset, empty, or not
    /// valid hex -- a half-decoded payload is not a payload.
    pub fn uuaa_payload(&self) -> Option<Vec<u8>> {
        let hex = self.uuaa_payload_hex.as_deref()?.trim();
        if hex.is_empty() || !hex.len().is_multiple_of(2) {
            return None;
        }
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).ok())
            .collect()
    }
}

fn default_uav_alt() -> f64 {
    120.0
}

impl Default for UavConfig {
    fn default() -> Self {
        Self {
            is_aerial_ue: false,
            uav_id: None,
            max_altitude_meters: 120.0,
            remote_id_enabled: false,
            uuaa_payload_hex: None,
        }
    }
}

// =====================================================================// Rel-18 Ranging/Sidelink Positioning (TS 23.586)
// =====================================================================
/// Ranging method for UE-to-UE positioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RangingMethod {
    /// RTT (Round-Trip Time) based ranging
    Rtt,
    /// RSRP (Reference Signal Received Power) based
    Rsrp,
    /// `AoA` (Angle of Arrival) based
    AoA,
    /// Carrier phase based (high precision)
    CarrierPhase,
    /// Multi-RTT (triangulation with multiple UEs)
    MultiRtt,
}

/// A peer or anchor UE this UE ranges against, and where it is.
///
/// The position is the source of truth the SL-PRS occasion measures against
/// (issue #136). This simulator has no PC5 radio, so the propagation delay is
/// **modelled** from geometry rather than observed: `RangingConfig::own_position`
/// and this position give a true range, which becomes the round-trip time an
/// SL-PRS exchange would have measured. Stated here rather than left implicit,
/// because the accuracy a test reads back is the accuracy of that model and not
/// of a radio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangingAnchor {
    /// The peer UE's sidelink identifier, as reported to the ranging session.
    pub ue_id: u64,
    /// Position in metres, local east/north/up.
    pub position: [f64; 3],
}

/// ProSe / PC5 sidelink parameters (TS 23.304), issue #141.
///
/// Read by the UE's sidelink task when `UeConfig::prose_enabled` is set. Before issue
/// #141 there was no such struct and `prose_enabled` was read by nothing at all: the PC5
/// surface had no configuration because it had no behaviour to configure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProseConfig {
    /// This UE's 24-bit ProSe Layer-2 ID, the `Source User Info` of every PC5-S message
    /// it sends (TS 23.304 §5.8.2.1).
    ///
    /// Bits above 24 are discarded when it reaches `sidelink::ProseL2Id`, which masks at
    /// construction — so a configuration that sets a wider value gets its low 24 bits
    /// rather than a silently different identity.
    #[serde(default = "default_prose_l2_id")]
    pub local_l2_id: u32,
    /// The `ProSe Application Code` this UE announces and filters on
    /// (TS 23.304 §5.8.1).
    ///
    /// Both ends of a discovery exchange must agree on it, or the monitor's filter never
    /// matches and no peer is ever discovered — which is the correct outcome for two UEs
    /// running different services, and the reason the default is shared.
    #[serde(default = "default_prose_app_code")]
    pub prose_app_code: u32,
    /// Which discovery model to run: `"a"` for Model A announcing (TS 23.304 §6.3.1.2),
    /// `"b"` for Model B soliciting (§6.3.1.3).
    ///
    /// Model A by default: it is the one-message case, so a UE that is merely present
    /// becomes discoverable without needing a peer to ask first.
    #[serde(default = "default_discovery_model")]
    pub discovery_model: String,
    /// The Relay Service Code this UE serves, when it is acting as a relay
    /// (TS 23.304 §5.4.2).
    ///
    /// `None` means this UE is not a relay: it announces no RSC, and a remote UE's
    /// `select_relay` will not pick it. Setting it makes the UE announce the code and
    /// accept `Direct Communication Request`s that name it.
    #[serde(default)]
    pub relay_service_code: Option<u32>,
    /// Whether a relay UE is an **L2 UE-to-Network** relay rather than a UE-to-UE one
    /// (TS 23.304 §5.4.2, TS 38.300 §16.12.2.1; issue #190).
    ///
    /// Read only when [`Self::relay_service_code`] is set — a UE serving no RSC is not a
    /// relay of either kind. The two architectures differ in **where the traffic goes**,
    /// which is why this is a separate field rather than inferred:
    ///
    /// * `false` (the default) is **UE-to-UE**: the relay forwards onto another PC5 link and
    ///   the network is not in the path. This is what issue #141 implemented, and stays the
    ///   default so an existing configuration keeps its behaviour.
    /// * `true` is **UE-to-Network**: the relay adapts a remote UE's end-to-end bearers
    ///   through the TS 38.351 SRAP sublayer and carries them on its own Uu connection. It
    ///   also makes the UE declare `ue-Type-r17 = relayUE` to the gNB, which is what gets it
    ///   the bearer mapping and the local Remote UE IDs it needs.
    ///
    /// Defaulting to `true` would silently change what every configured relay does with its
    /// traffic, so it defaults to `false`.
    #[serde(default)]
    pub ue_to_network_relay: bool,
    /// The sidelink carrier indices this UE asks to receive on, each `1..=8`
    /// (`SL-InterestedFreqList-r16`, TS 38.331 §6.3.5).
    ///
    /// These are what the `SidelinkUEInformation` carries. Defaults to carrier 1, the
    /// one the gNB's `SL_MAX_GRANTED_FREQ_INDEX` grants: a default that asked for a
    /// carrier the cell refuses would leave every UE ungranted.
    #[serde(default = "default_prose_rx_freqs")]
    pub rx_interested_freqs: Vec<u8>,
}

/// Layer-2 ID 1, the lowest non-zero value. Zero is avoided because it is also what an
/// uninitialised field holds, and "the peer that never set its ID" and "the peer whose
/// ID is 0" should not be the same peer.
fn default_prose_l2_id() -> u32 {
    1
}
/// A ProSe Application Code both ends of the shipped configurations share, so two UEs
/// discover each other out of the box rather than filtering each other out.
fn default_prose_app_code() -> u32 {
    0x0000_1000
}
fn default_discovery_model() -> String {
    "a".to_string()
}
/// Carrier 1: the one the gNB grants (see `nextgsim-gnb`'s `SL_MAX_GRANTED_FREQ_INDEX`).
fn default_prose_rx_freqs() -> Vec<u8> {
    vec![1]
}
impl Default for ProseConfig {
    fn default() -> Self {
        Self {
            local_l2_id: default_prose_l2_id(),
            prose_app_code: default_prose_app_code(),
            discovery_model: default_discovery_model(),
            relay_service_code: None,
            // UE-to-UE by default, so an existing relay configuration keeps its behaviour
            // (issue #190).
            ue_to_network_relay: false,
            rx_interested_freqs: default_prose_rx_freqs(),
        }
    }
}

/// Ranging/sidelink positioning configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangingConfig {
    /// Whether ranging is enabled
    #[serde(default)]
    pub enabled: bool,
    /// Ranging method
    pub method: RangingMethod,
    /// Maximum ranging distance (meters)
    #[serde(default = "default_ranging_distance")]
    pub max_distance_meters: f64,
    /// Ranging interval (ms)
    #[serde(default = "default_ranging_interval")]
    pub interval_ms: u32,
    /// This UE's own position in metres, local east/north/up (issue #136).
    ///
    /// Together with each [`RangingAnchor`]'s position this is what an SL-PRS
    /// occasion measures. Defaults to the origin.
    #[serde(default)]
    pub own_position: [f64; 3],
    /// The peers or anchors SL-PRS occasions measure against.
    ///
    /// Empty by default: a UE with ranging enabled but no anchors takes no
    /// measurements, which is the honest outcome for "nothing to range against"
    /// rather than an invented peer.
    #[serde(default)]
    pub anchors: Vec<RangingAnchor>,
    /// Carrier frequencies in MHz used for carrier-phase measurement.
    ///
    /// **At least two are needed**, and they must differ: the widelane
    /// combination that resolves the integer ambiguity is built from the
    /// difference of two phases (`RangingSession::resolve_carrier_phase_ambiguity`),
    /// so one frequency yields an RTT-only estimate. Defaults to the n78 pair
    /// used by the ranging tests.
    #[serde(default = "default_ranging_carrier_frequencies_mhz")]
    pub carrier_frequencies_mhz: Vec<f64>,
}

fn default_ranging_distance() -> f64 {
    200.0
}
fn default_ranging_interval() -> u32 {
    100
}
/// Two n78 carriers 100 MHz apart. The gap sets the widelane wavelength
/// (`c / Δf` = 3 m here), which bounds how far the RTT estimate may be off
/// before the integer ambiguity resolves to the wrong cycle.
fn default_ranging_carrier_frequencies_mhz() -> Vec<f64> {
    vec![3500.0, 3600.0]
}

impl Default for RangingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            method: RangingMethod::Rtt,
            max_distance_meters: 200.0,
            interval_ms: 100,
            own_position: [0.0, 0.0, 0.0],
            anchors: Vec::new(),
            carrier_frequencies_mhz: default_ranging_carrier_frequencies_mhz(),
        }
    }
}

// =====================================================================// Rel-18 MINT (Multi-IMSI/Multi-USIM) Configuration (TS 23.761)
// =====================================================================
/// MINT (Multi-IMSI) configuration for UEs with multiple subscriptions.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MintConfig {
    /// Whether MINT is enabled (dual-SIM/multi-USIM)
    #[serde(default)]
    pub enabled: bool,
    /// Secondary SUPIs for additional subscriptions
    #[serde(default)]
    pub secondary_supis: Vec<String>,
    /// The subscription this UE instance is (0 = primary; i = the SUPI
    /// `secondary_supis[i - 1]`). Each subscription runs as its own UE
    /// instance (#419), whose configuration [`UeConfig::subscription_configs`]
    /// derives with this set.
    #[serde(default)]
    pub active_subscription: u8,
    /// Allow simultaneous registration on multiple PLMNs
    #[serde(default)]
    pub simultaneous_registration: bool,
    /// DNN → subscription-index routing. A PDU session whose DNN matches an
    /// entry's `dnn` is established on the named subscription's SUPI (e.g. an
    /// "enterprise" DNN on secondary SUPI index 1). DNNs absent from this map
    /// default to the primary subscription (index 0). (TS 23.761 §4.2: the UE
    /// selects which subscription serves a given service/DNN.)
    #[serde(default)]
    pub dnn_subscription_map: Vec<DnnSubscription>,
    /// The secondary subscriptions register for disaster roaming services: their
    /// initial registration has the 5GS registration type "disaster roaming initial
    /// registration" (TS 24.501 §5.5.1.2.1).
    #[serde(default)]
    pub disaster_roaming: bool,
    /// The PLMN with disaster condition that the UE has determined (TS 23.122).
    /// `None`: not determined, and the UE does not name one. With one, the UE puts
    /// it in the REGISTRATION REQUEST where TS 24.501 §5.5.1.2.2 asks for it: not
    /// when it is the home PLMN and the UE sends its SUCI.
    #[serde(default)]
    pub disaster_plmn: Option<Plmn>,
}

/// Maps a DNN to the MINT subscription index that should serve it.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DnnSubscription {
    /// Data Network Name (e.g. "enterprise")
    pub dnn: String,
    /// Subscription index (0 = primary SUPI, 1 = first secondary SUPI, ...)
    pub subscription_index: u8,
}

impl MintConfig {
    /// Resolve which subscription index serves the given DNN. DNNs not present
    /// in `dnn_subscription_map` default to the primary subscription (0).
    pub fn subscription_for_dnn(&self, dnn: Option<&str>) -> u8 {
        let Some(dnn) = dnn else { return 0 };
        self.dnn_subscription_map
            .iter()
            .find(|m| m.dnn.eq_ignore_ascii_case(dnn))
            .map_or(0, |m| m.subscription_index)
    }

    /// The SUPI string for a subscription index (0 = primary). Index 1 maps to
    /// `secondary_supis[0]`, etc. Returns `None` for an out-of-range index.
    pub fn supi_for_index(&self, primary: &str, index: u8) -> Option<String> {
        if index == 0 {
            return Some(primary.to_string());
        }
        self.secondary_supis.get((index - 1) as usize).cloned()
    }
}

/// PDU session type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PduSessionType {
    /// IPv4 PDU session
    #[default]
    Ipv4,
    /// IPv6 PDU session
    Ipv6,
    /// `IPv4v6` (dual-stack) PDU session
    Ipv4v6,
    /// Unstructured PDU session
    Unstructured,
    /// Ethernet PDU session
    Ethernet,
}

/// PDU session configuration.
///
/// Defines the parameters for establishing a PDU session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionConfig {
    /// PDU session type
    #[serde(rename = "type")]
    pub session_type: PduSessionType,
    /// S-NSSAI for the session (optional)
    pub s_nssai: Option<SNssai>,
    /// Access Point Name (optional)
    pub apn: Option<String>,
    /// Whether this is an emergency session
    pub is_emergency: bool,
    /// Who the UE is for the DN-AAA server of the DNN (TS 33.501 §11.1.2). Absent: the UE has
    /// no credentials for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_auth: Option<SecondaryAuthConfig>,
}

/// The credentials of the UE for the secondary authentication by a DN-AAA server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondaryAuthConfig {
    /// The DN-specific identity, a network access identifier (RFC 7542)
    pub identity: String,
    /// The file with the password
    pub password_file: std::path::PathBuf,
    /// Whether the PDU SESSION ESTABLISHMENT REQUEST has the identity (TS 24.501 §6.4.1.2).
    /// `false`: the UE gives it only when the network asks for it.
    #[serde(default = "default_true")]
    pub identity_in_request: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            session_type: PduSessionType::Ipv4,
            s_nssai: None,
            apn: None,
            is_emergency: false,
            secondary_auth: None,
        }
    }
}

/// The power saving that the UE asks the network for in each registration (nextgcore #3632).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PowerSavingConfig {
    /// MICO mode (TS 24.501 §5.3.6): in 5GMM-IDLE mode the UE does not listen for a page
    pub mico: bool,
    /// The active time (T3324) in seconds: with MICO mode the UE listens for so long after it
    /// entered 5GMM-IDLE mode. Rounded up to a value of the GPRS timer 3
    pub active_time_secs: Option<u32>,
    /// The periodic registration timer (T3512) in seconds, together with an active time only.
    /// Rounded up to a value of the GPRS timer 3
    pub periodic_timer_secs: Option<u32>,
    /// The strictly periodic registration timer, with MICO mode
    pub strictly_periodic: bool,
    /// The extended DRX cycle in milliseconds (TS 24.501 §5.3.16): 2560 doubled up to twelve
    /// times
    pub edrx_cycle_ms: Option<u32>,
}

/// The longest time in a GPRS timer 3 (TS 24.008 §10.5.7.4a), 31 times 320 hours.
const GPRS_TIMER_3_MAX_SECS: u32 = 31 * 320 * 3600;

impl PowerSavingConfig {
    /// Why the UE cannot ask for it, if so.
    pub fn validate(&self) -> Result<(), String> {
        if !self.mico && (self.active_time_secs.is_some() || self.strictly_periodic) {
            return Err("active_time_secs and strictly_periodic need mico: true".into());
        }
        if self.periodic_timer_secs.is_some() && self.active_time_secs.is_none() {
            return Err("periodic_timer_secs needs active_time_secs".into());
        }
        for (name, secs) in [
            ("active_time_secs", self.active_time_secs),
            ("periodic_timer_secs", self.periodic_timer_secs),
        ] {
            if secs.is_some_and(|secs| !(1..=GPRS_TIMER_3_MAX_SECS).contains(&secs)) {
                return Err(format!("{name} is not from 1 to {GPRS_TIMER_3_MAX_SECS}"));
            }
        }
        match self.edrx_cycle_ms {
            Some(ms) if !(0..=12).any(|n| 2_560 << n == ms) => Err(format!(
                "edrx_cycle_ms is {ms}, not 2560 doubled up to twelve times"
            )),
            _ => Ok(()),
        }
    }
}

/// UE (User Equipment) configuration.
///
/// Contains all configuration parameters for a 5G UE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UeConfig {
    /// Subscription Permanent Identifier (optional)
    pub supi: Option<Supi>,
    /// SUCI protection scheme (0: null, 1: Profile A, 2: Profile B)
    pub protection_scheme: u8,
    /// Home network public key identifier
    pub home_network_public_key_id: u8,
    /// Home network public key for SUCI calculation
    pub home_network_public_key: Vec<u8>,
    /// Routing indicator (optional)
    pub routing_indicator: Option<String>,
    /// Home PLMN
    pub hplmn: Plmn,
    /// Subscriber key K (128-bit)
    pub key: [u8; 16],
    /// Operator key OP or `OPc` (128-bit)
    pub op: [u8; 16],
    /// Type of operator key (OP or `OPc`)
    pub op_type: OpType,
    /// International Mobile Equipment Identity (optional)
    pub imei: Option<String>,
    /// IMEI Software Version (optional)
    pub imei_sv: Option<String>,
    /// Supported NAS security algorithms
    pub supported_algs: SupportedAlgs,
    /// List of gNB addresses to search for
    pub gnb_search_list: Vec<String>,
    /// Where the UE starts in the simulation, in metres (#324). Each gNB derives
    /// the UE's received level from the distance to its own `sim_position`.
    /// Default: the origin.
    #[serde(default)]
    pub sim_position: SimPosition,
    /// Optional straight-line movement from `sim_position` (#324), so a
    /// measurement-triggered handover can be driven deterministically.
    #[serde(default)]
    pub sim_movement: Option<SimMovement>,
    /// Optional route through waypoints from `sim_position` (nextgsim#462), for a
    /// curved trajectory. Exclusive with `sim_movement`: the UE binary refuses a
    /// config that sets both. Absent: the UE does not follow a route.
    #[serde(default)]
    pub sim_route: Option<SimRoute>,
    /// Where to write the UE's simulated ground truth (nextgsim#469): one JSON
    /// line per heartbeat round, `{"t_ms":<Unix-epoch ms>,"x":..,"y":..,"z":..}`,
    /// the position that round's heartbeats carry. Created with mode 0600 and
    /// capped at 10 MB. Absent (the default): nothing is written. The UE binary
    /// allows it only when it runs a single UE instance.
    #[serde(default)]
    pub sim_truth_log: Option<String>,
    /// Default PDU sessions to establish
    pub sessions: Vec<SessionConfig>,
    /// Configured NSSAI (network slices)
    pub configured_nssai: NetworkSlice,
    /// TUN interface name (optional)
    pub tun_name: Option<String>,
    /// Whether URSP rules are EVALUATED to steer PDU session parameters
    /// (TS 24.526 §5.2), rather than only decoded and stored.
    ///
    /// `false` (the default) keeps session establishment byte-for-byte as before:
    /// DNN, S-NSSAI, SSC mode and PDU session type come from `sessions` alone.
    /// With it on, a matching URSP rule's route selection descriptor overrides
    /// those, which is a behaviour change for any deployment that has both
    /// `sessions` and `ursp_rules` configured -- hence off by default.
    ///
    /// A RUNTIME switch and not a cargo feature, deliberately: CI runs
    /// `cargo test --workspace` with default features, so a feature-gated engine
    /// would ship without ever being compiled by the gate meant to cover it.
    #[serde(default)]
    pub ursp_evaluation: bool,
    /// Whether a configured PDU session (one of `sessions`) that the network
    /// released by synchronising the UE's session state is established again
    /// (#608). Such a release is the UE's local release of a session the network
    /// no longer holds: a PDU session status IE in a REGISTRATION ACCEPT, SERVICE
    /// ACCEPT or SERVICE REJECT that marks it inactive (TS 24.501 §5.5.1.3.4,
    /// §5.6.1.4.1, §5.6.1.5), or a PDU SESSION MODIFICATION REJECT with #43
    /// "invalid PDU session identity" (§6.4.2.5 b)).
    ///
    /// The UE-requested establishment (§6.4.1) goes out after the UE's own wait
    /// (2 s, doubled while each re-established session is released again within
    /// 64 s of its establishment, up to 64 s) and after any back-off timer the
    /// network started. A session the UE released itself (`ps-release`) is not
    /// re-established. One the network released with a PDU SESSION RELEASE
    /// COMMAND follows the command's cause instead (§6.3.3.3: #39 re-establishes
    /// it, a congestion cause after its back-off timer, any other cause not).
    ///
    /// `true` by default: a UE configured with sessions keeps them. `false`
    /// leaves a released session down until it is asked for again.
    #[serde(default = "default_true")]
    pub reestablish_configured_sessions: bool,
    /// Default paging cycle in radio frames (TS 38.331
    /// `PCCH-Config.defaultPagingCycle`): the `T` of TS 38.304 §7.1 this UE uses
    /// to work out its own paging occasion. Must be 32, 64, 128 or 256.
    ///
    /// **It has to match the gNB's** `paging_default_cycle_frames`. This UE never
    /// receives `PCCH-Config`, because SIB1's `pcch-Config` is not modelled, so the
    /// two ends agree by configuration rather than by signalling -- and a mismatch
    /// shows up as paging being dropped rather than as a configuration error.
    #[serde(default = "default_paging_cycle_frames")]
    pub paging_default_cycle_frames: u16,
    /// MICO mode and extended DRX. By default the UE asks for neither.
    #[serde(default)]
    pub power_saving: PowerSavingConfig,
    /// `arfcnEUTRA` this UE puts in an LPP E-CID measurement report (issue #46,
    /// TS 37.355 `MeasuredResultsElement`), an `ARFCN-ValueEUTRA` in 0..65535.
    ///
    /// **Configured, not measured, and it has to be**: the field is a MANDATORY
    /// member of the report, while this is an NR UE with no E-UTRA carrier to
    /// measure -- RLS carries NR cells exclusively. So the report has to name some
    /// carrier and only the operator knows which. The default of 0 is a legal EARFCN
    /// (band 1 starts there), not a "none" marker, so a run whose LMF cares about the
    /// carrier must set this rather than read the default as "unknown".
    ///
    /// A value above 65535 cannot be encoded and the report is dropped rather than
    /// truncated, because a truncated ARFCN names a different carrier.
    #[serde(default)]
    pub lpp_arfcn_eutra: u32,
    /// OS App Id this UE reports to URSP evaluation, as a UTF-8 string
    /// (issue #97). `None` means no `OsIdOsAppId` component can match.
    ///
    /// A "pretend this app is running" hook, and named as one: the simulator has
    /// no OS and detects no applications, so an `OsIdOsAppId` traffic descriptor
    /// can only match something the operator declared. Deriving one from a packet
    /// would be inventing an application identity.
    #[serde(default)]
    pub ursp_os_app_id: Option<String>,
    /// OS Id this UE reports to URSP evaluation, as a 32-character hex string
    /// (an RFC 4122 UUID without dashes). `None` means the OS Id is not reported,
    /// and a component that names one then matches on the App Id alone.
    #[serde(default)]
    pub ursp_os_id: Option<String>,
    /// User-controlled preferred PLMN list, highest priority first, each as
    /// `"<mcc>-<mnc>"` (TS 23.122 §4.4.3.1.1, issue #49).
    ///
    /// Consulted by automatic PLMN selection ahead of the operator list. Empty (the
    /// default) leaves the selector's behaviour exactly as before.
    #[serde(default)]
    pub plmn_user_preferred: Vec<String>,
    /// Operator-controlled preferred PLMN list, highest priority first, same
    /// spelling as `plmn_user_preferred`.
    #[serde(default)]
    pub plmn_operator_preferred: Vec<String>,
    /// Higher-priority PLMN search interval in seconds -- timer T of
    /// TS 23.122 §4.4.3.3. `None` keeps the selector's own default.
    ///
    /// The selector clamps this to the spec's 6-minute-to-8-hour range, so a value
    /// outside it is corrected rather than honoured.
    #[serde(default)]
    pub plmn_hp_search_interval_secs: Option<u32>,
    /// PDU sessions whose DRB uses RLC **Acknowledged Mode** instead of the
    /// default Unacknowledged Mode (TS 38.322 §4.2.1): AM adds STATUS
    /// reporting, selective retransmission and the ARQ timers, at the cost of
    /// feedback traffic and head-of-line blocking (AM delivers in order).
    ///
    /// Empty (the default) leaves every bearer on UM SN12, byte-for-byte as
    /// before. Only a fallback: this UE builds a DRB's RLC entity from the
    /// `rlc-Config` the gNB sends for it (issue #681), and this list applies
    /// only to a DRB whose `rlc-Config` it did not receive. Listing the same
    /// PSIs as the gNB keeps the two ends agreeing even then.
    #[serde(default)]
    pub rlc_am_psis: Vec<u8>,
    /// Arm conditional handover (CHO): store the candidate target
    /// configurations an `RRCReconfiguration` carries and execute one when its
    /// execution condition holds (TS 38.331 §5.3.5.13).
    ///
    /// `false` (the default) leaves the container decoded and logged but not
    /// stored, so no measurement can move the UE without a network handover
    /// command — mobility behaves exactly as before. With it on, the UE may hand
    /// itself over the moment a candidate's condition has held for its
    /// time-to-trigger, which is a behaviour change for any scenario that expects
    /// the network to order every handover.
    ///
    /// A RUNTIME switch and not a cargo feature: CI runs `cargo test
    /// --workspace` with default features, so a feature-gated runtime would ship
    /// without ever being compiled by the gate meant to cover it.
    #[serde(default)]
    pub conditional_handover: bool,
    /// The UE is configured for high priority access in the selected PLMN
    /// (access identity 1, 2 or 11..15 in a real USIM, TS 24.501 §4.5.2). Such a
    /// UE is exempt from T3346 (§5.6.1.7 c) 4)) and from the non-allowed-area
    /// bar (§5.3.5). Default `false`.
    #[serde(default)]
    pub high_priority_access: bool,
    /// The access identities that the USIM configures (TS 24.501 §4.5.2, table 4.5.2.1): 1
    /// (multimedia priority service), 2 (mission critical service) and 11 to 15 (access
    /// classes). They count in the PLMNs where the table makes them valid: 11 and 15 in the
    /// home PLMN, the others in each PLMN of the home country. Empty (the default) is access
    /// identity 0. A UE with a valid one is also configured for high priority access.
    #[serde(default)]
    pub access_identities: Vec<u8>,
    /// Require a decoded broadcast SIB1 before a cell is selectable.
    ///
    /// With `as_security_enabled` the UE always waits for it, whatever is set here:
    /// keys and MACs are computed over the cell identity in SIB1 (#972).
    ///
    /// `false` (the default) keeps the pre-#21 behaviour: on detecting a cell the
    /// UE fabricates its system information from its own configuration (the
    /// PLMN it wants, TAC 1, the cell id as the NCI), so heartbeat-only
    /// discovery still selects a cell. That is convenient and dishonest — it
    /// cannot fail to match, because the UE invented the values it is checking.
    ///
    /// `true` makes the UE wait for the gNB's real BCCH broadcast and select on
    /// what the cell actually advertises. Requires the gNB's
    /// `si_broadcast_period_ms` to be non-zero, or no cell ever becomes
    /// selectable.
    #[serde(default)]
    pub require_broadcast_sib1: bool,
    /// Where the UE is on the globe (#1066). `nr-cli` changes it at run time
    /// (`location`). It has nothing to do with `sim_position`, which gives the
    /// received level.
    ///
    /// TS 38.300 §16.14.2.2 requires the UE to "have valid GNSS position as well as
    /// ephemeris and Common TA before connecting to an NTN cell", and to compute its
    /// RTT and Doppler from them. This is that position: the simulator has no GNSS
    /// receiver. Without it (the default) the UE applies no pre-compensation and
    /// logs that, and the satellite cell takes it as standing right below.
    #[serde(default)]
    pub location: Option<GeoLocation>,
    /// The same place in ECEF metres, `[x, y, z]` (issue #56). One of the two.
    #[serde(default)]
    pub gnss_position_ecef_m: Option<[f64; 3]>,
    /// The uplink carrier frequency in Hz, used for the NTN Doppler
    /// pre-compensation (issue #56).
    ///
    /// `f_d = -(range rate / c) x f_c` needs a carrier to scale by, and this
    /// simulator has no PHY that would otherwise establish one. Defaults to 2 GHz,
    /// the S-band the 3GPP NTN work items use (TS 38.101-5 band n256 neighbourhood),
    /// which is also what `ntn_link_sim`'s `s_band_ntn` link budget assumes.
    ///
    /// Only read by a UE that knows where it is.
    #[serde(default = "default_ntn_uplink_carrier_hz")]
    pub ntn_uplink_carrier_hz: f64,
    /// Inter-RAT (E-UTRA) neighbour cells the UE measures, the source for
    /// measurement events B1 and B2 (TS 38.331 §5.5.4.8, §5.5.4.9).
    ///
    /// **Empty (the default) means the UE measures no E-UTRA cell**, so a B1/B2
    /// event can never enter — the pre-#113 behaviour. See
    /// [`EutraNeighbourConfig`] for why these are configured rather than
    /// measured.
    ///
    /// A non-empty list also installs a default B1 `measId` (see
    /// `eutra_b1_threshold_dbm`), because a measurement source with nothing
    /// evaluating it is inert.
    #[serde(default)]
    pub eutra_neighbours: Vec<EutraNeighbourConfig>,
    /// `b1-ThresholdEUTRA` for the default B1 `measId`, in dBm: an E-UTRA
    /// neighbour whose Mn + Ofn + Ocn beats this (plus the hysteresis) triggers a
    /// report.
    ///
    /// Only consulted when `eutra_neighbours` is non-empty. The default of
    /// -110 dBm is around the edge of a usable LTE level, so a configured
    /// neighbour worth going to crosses it and a marginal one does not.
    #[serde(default = "default_eutra_b1_threshold_dbm")]
    pub eutra_b1_threshold_dbm: i32,
    /// AS (Access Stratum) security: SRB1 PDCP integrity protection and ciphering
    /// (TS 33.501 §6.5, TS 38.331 §5.3.4).
    ///
    /// **`true` by default** (#923): TS 33.501 §5.3.3 has all RRC signalling
    /// integrity protected "except those explicitly listed in TS 38.331 as
    /// exceptions". The gNB integrity-protects the SecurityModeCommand and does
    /// not cipher it (TS 38.331 §5.3.4.2), the UE verifies it before replying, and
    /// every later SRB1 PDU is integrity protected and ciphered in both
    /// directions. A PDU failing integrity is discarded.
    ///
    /// `false` is for debugging, and the program logs a warning at start. Both the
    /// gNB and the UE must be set the same way: with only one end on, the
    /// activation fails.
    #[serde(default = "default_true")]
    pub as_security_enabled: bool,

    /// Downlink `ARFCN-ValueNR` of this cell (0..3279165).
    ///
    /// Bound into the `KgNB*` derivation on handover alongside the target `physCellId`
    /// (TS 33.501 Annex A.11, issue #39), so **both ends must hold the same value** or
    /// every PDCP MAC on the target fails with no indication that a key, rather than the
    /// radio, was the problem.
    ///
    /// Config rather than signalled, and that is a deliberate trade: carrying it in
    /// `reconfigurationWithSync` means filling `FrequencyInfoDL`'s three other mandatory
    /// fields — `frequencyBandList`, `absoluteFrequencyPointA` and
    /// `scs-SpecificCarrierList` — none of which a simulator with no PHY has a real
    /// value for. Inventing three fields to signal one is worse than a coupling the RLS
    /// already has: it is single-carrier, so there is exactly one downlink frequency and
    /// both ends are configured for the same cell.
    ///
    /// 632448 is the `absoluteFrequencySSB` of a 3.5 GHz n78 cell.
    #[serde(default = "default_dl_arfcn")]
    pub dl_arfcn: u32,

    /// Keep the network-assigned UE radio capability ID (RACS, Rel-16
    /// TS 23.003 §29 / TS 24.501 §9.11.3.68) that a CONFIGURATION UPDATE
    /// COMMAND assigns.
    ///
    /// **`true` since #101**, because the ID now has a consumer: a stored ID is
    /// presented back to the network in the UE radio capability ID IE of the next
    /// REGISTRATION REQUEST (TS 24.501 §8.2.6), which is the whole point of RACS
    /// — the UE offers an identifier and the network resolves the capability set
    /// from the UCMF instead of asking for the full capability. It defaulted to
    /// `false` while there was no consumer, when storing it would only have added
    /// state no code reads.
    ///
    /// Set it to `false` to go back to decode-and-discard: the CONFIGURATION
    /// UPDATE COMMAND is still acknowledged and the rest of it applied, and no
    /// REGISTRATION REQUEST carries the IE.
    ///
    /// **Scope of what is modelled**: the UE side only. There is no UCMF in
    /// nextgcore and no NGAP UE Radio Capability ID Mapping (TS 38.413 §8.9.5), so
    /// the only way an ID arrives is an operator sending a CONFIGURATION UPDATE
    /// COMMAND by hand. The UE's half is complete and testable; the network's
    /// half is a cross-repo issue.
    ///
    /// A RUNTIME switch and not a cargo feature: CI runs `cargo test
    /// --workspace` with default features, so a feature-gated store would ship
    /// without ever being compiled by the gate meant to cover it.
    #[serde(default = "default_racs_store_assigned_id")]
    pub racs_store_assigned_id: bool,
    /// The UE says that it supports slice groups (NSAG, TS 23.501 §5.15.14) and stores the ones
    /// that the network gives it. It names them in the log and does not use them to choose a cell.
    #[serde(default)]
    pub slice_groups: bool,
    /// Path to the file holding the 5GMM parameters TS 24.501 Annex C.1 wants
    /// kept in non-volatile memory: the 5G-GUTI, last visited registered TAI,
    /// 5GS update status and native 5G NAS security context.
    ///
    /// `None` (the default) disables persistence entirely — nothing is read or
    /// written and the UE registers with a SUCI after every restart, exactly as
    /// before. Setting it is an explicit operator choice because the file holds
    /// K_AMF and the NAS keys derived from it; it is created `0600` on Unix.
    #[serde(default)]
    pub state_file: Option<std::path::PathBuf>,
    /// Post-quantum cryptography configuration.
    ///
    /// Deserialised from the `pqc` key, which is what `config/ue.yaml` has
    /// always used. Without this rename the expected key was `pqc_config`, so
    /// the shipped `pqc:` block was silently discarded and setting
    /// `enabled: true` had no effect whatsoever.
    #[serde(default, rename = "pqc", alias = "pqc_config")]
    pub pqc_config: PqcConfig,
    /// `RedCap` (Reduced Capability) UE indication (Rel-17, TS 38.101)
    #[serde(default)]
    pub redcap: bool,
    /// SNPN access configuration
    #[serde(default)]
    pub snpn_config: Option<SnpnConfig>,
    /// ProSe/Sidelink capability.
    ///
    /// **Read since issue #141**, having been written and never read before it: the flag
    /// gates whether the sidelink task runs PC5 at all, so a UE with the `sidelink`
    /// feature compiled in but `prose_enabled: false` announces nothing, opens no unicast
    /// link and requests no sidelink resources. That is the second half of the gating #54
    /// began — the Cargo feature decides whether the code exists, this decides whether it
    /// runs.
    #[serde(default)]
    pub prose_enabled: bool,
    /// ProSe/PC5 parameters (TS 23.304), read when `prose_enabled` (issue #141).
    ///
    /// `None` falls back to [`ProseConfig::default`], so a configuration that enables
    /// ProSe without detailing it still gets a usable Layer-2 ID and application code
    /// rather than silently doing nothing.
    #[serde(default)]
    pub prose_config: Option<ProseConfig>,
    /// UE Route Selection Policy rules
    #[serde(default)]
    pub ursp_rules: Vec<UrspRule>,
    /// UAV (aerial UE) configuration (Rel-18, TS 23.256)
    #[serde(default)]
    pub uav_config: Option<UavConfig>,
    /// Ranging/sidelink positioning configuration (Rel-18, TS 23.586)
    #[serde(default)]
    pub ranging_config: Option<RangingConfig>,
    /// MINT (Multi-IMSI) configuration (Rel-18, TS 23.761)
    #[serde(default)]
    pub mint_config: Option<MintConfig>,
    // =================================================================    // Rel-20 6G feature flags
    //
    // NOTE: "Rel-20" here is a research label, not a conformance claim — 3GPP
    // Rel-20 (6G) has no frozen stage-3 spec. The flags below gate non-normative
    // prototypes (design informed by TR 22.870 use cases); disabled by default.
    // =================================================================    /// Service Hosting Environment (SHE) client task enabled (Rel-20)
    #[serde(default)]
    pub she_enabled: bool,
    /// AI/ML NWDAF reporter task enabled (Rel-20)
    #[serde(default)]
    pub ai_ml_enabled: bool,
    /// Integrated Sensing and Communication (ISAC) sensor task enabled (Rel-20)
    #[serde(default)]
    pub isac_enabled: bool,
    /// Federated Learning participant task enabled (Rel-20)
    #[serde(default)]
    pub federated_learning_enabled: bool,
    /// Semantic Communication codec task enabled (Rel-20)
    #[serde(default)]
    pub semantic_comm_enabled: bool,
    /// The UL feature stream of demo D444A (nextgsim#477). Read only by a UE
    /// built with `demo-d444a-ambr-adapt` whose `demo:` block enables it, and
    /// only with `semantic_comm_enabled`; ignored otherwise.
    #[serde(default)]
    pub semantic_stream: Option<SemanticStreamConfig>,
    /// The FL client of demo D445A (nextgsim#480). Read only by a UE built with
    /// `demo-d445a-fl-t8` whose `demo:` block enables it, and only with
    /// `federated_learning_enabled`; ignored otherwise.
    #[serde(default)]
    pub fl: Option<FlClientConfig>,
    /// The EEC client of demo D443A (nextgsim#471). Read only by a UE built
    /// with `demo-d443a-edge-budget` whose `demo:` block enables it, and only
    /// with `she_enabled`; ignored otherwise.
    #[serde(default)]
    pub eec: Option<EecClientConfig>,
}

/// NRF OAuth2 client credentials for a demo client that calls a nextgcore NF
/// (TS 33.501 §13.4.1, the CCA of §13.3.8): the shape D445A's AF uses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NrfOAuth2Config {
    /// The NRF's API root, e.g. `http://172.23.0.10:7777`, or `https://`
    /// with the `NEXTGCORE_NRF_TLS_*` settings (nextgcore#1617).
    pub nrf: String,
    /// This client's nfInstanceId (the CCA's `sub`/`iss`).
    pub nf_instance_id: String,
    /// Its CCA signing key (created on first use).
    pub cca_key_file: std::path::PathBuf,
    /// Where to publish the public JWK for the NRF, if anywhere.
    #[serde(default)]
    pub public_jwk_dir: Option<std::path::PathBuf>,
    /// Register at the NRF at startup as `nfType: AF` (tokenless, as
    /// nextgcore's NRF management API is).
    #[serde(default)]
    pub register: bool,
}

/// Demo D443A's UE EEC client (nextgsim#471, non-normative): which EES it
/// registers at (TS 24.558 `Eees_EECRegistration`), over which PDU session,
/// with which AC profile, and the UE's own deadline for a job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EecClientConfig {
    /// The EES API root (`http://host:port`, h2c), reached through the PDU
    /// session.
    pub ees: String,
    /// The interface every socket of the client is bound to
    /// (`SO_BINDTODEVICE`): the PDU session's TUN, e.g. `uesimtun0`. `None`
    /// connects by the routing table, i.e. possibly around the session (the
    /// `bind_device: eth0` / unbound revert arm).
    #[serde(default)]
    pub device: Option<String>,
    /// `eecId` (TS 24.558 `EECRegistration`).
    pub eec_id: String,
    /// `ueId`, a GPSI, if the EEC states one.
    #[serde(default)]
    pub ue_id: Option<String>,
    /// The `acId` of the one AC profile.
    #[serde(default = "EecClientConfig::default_ac_id")]
    pub ac_id: String,
    /// The `easId`s the AC profile names (`acProfs[0].eass[].easId`), in order.
    pub eass: Vec<String>,
    /// `minimumReqSvcKPIs.reqComp` of each named EAS: the job's compute demand
    /// (a string in TS 24.558; an integer here, labelled).
    #[serde(default = "EecClientConfig::default_req_comp")]
    pub req_comp: u32,
    /// The UE's own deadline for a job (ms): a job slower than this is a
    /// `deadline-miss`.
    #[serde(default = "EecClientConfig::default_deadline_ms")]
    pub deadline_ms: u32,
    /// The UDP port of the EAS job listener (the demo's; TS 29.558 `EndPoint`
    /// has no port member).
    #[serde(default = "EecClientConfig::default_job_port")]
    pub job_port: u16,
    /// How long to wait for a job's answer (ms) before it is a miss.
    #[serde(default = "EecClientConfig::default_job_timeout_ms")]
    pub job_timeout_ms: u32,
    /// NRF OAuth2 for the EEC's calls. Absent: calls carry no token, which
    /// eesd refuses (401), and the job falls back on-device.
    #[serde(default)]
    pub oauth2: Option<NrfOAuth2Config>,
    /// The EES's nfInstanceId: the EEC's `eees-eecregistration` token is
    /// requested for this instance (`targetNfInstanceId`, nextgsim#596).
    /// Absent: for the type "EES", which nextgcore's NRF refuses since
    /// nextgcore#1753.
    #[serde(default)]
    pub ees_nf_instance_id: Option<String>,
    /// The receiver of demo D443B's EAS discovery notifications
    /// (nextgsim#472). Read only by a UE built with
    /// `demo-d443b-eas-lifecycle` whose `demo:` block enables it; ignored
    /// otherwise, so a D443A UE is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notify: Option<EecNotifyConfig>,
    /// Demo D443B's Act 1 (nextgsim#472): the AC and EAS of the discovery
    /// that asks the EES to instantiate an EAS. Read only by a UE built with
    /// `demo-d443b-eas-lifecycle` whose `demo:` block enables it; ignored
    /// otherwise, so a D443A UE is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act1: Option<EecAct1Config>,
    /// Demo D443A's cascade run (nextgsim#474). Absent: `she-offload cascade`
    /// answers that it is not configured, and nothing is loaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cascade: Option<EecCascadeConfig>,
}

/// Demo D443A's cascade run at the UE (nextgsim#474, non-normative): when a
/// sample the UE's small model is unsure about goes to the selected EAS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EecCascadeConfig {
    /// The SHA-256 the compiled-in small model must have (hexadecimal). With
    /// another one no batch runs.
    pub small_sha256: String,
    /// Below this confidence (percent) the UE wants a second opinion.
    pub tau_percent: u32,
    /// The largest `achievableLatency` (ms) at which the UE still sends a
    /// sample. It judges eesd's prediction, not the answer's round trip.
    #[serde(default = "EecCascadeConfig::default_deadline_ms")]
    pub deadline_ms: u32,
    /// The UDP port of the EASes' infer listener.
    #[serde(default = "EecCascadeConfig::default_infer_port")]
    pub infer_port: u16,
    /// How long to wait for an EAS's answer (ms).
    #[serde(default = "EecCascadeConfig::default_answer_timeout_ms")]
    pub answer_timeout_ms: u32,
}

impl EecCascadeConfig {
    fn default_deadline_ms() -> u32 {
        25
    }
    fn default_infer_port() -> u16 {
        9474
    }
    fn default_answer_timeout_ms() -> u32 {
        1000
    }
}

/// Demo D443B's Act 1 (nextgsim#472, non-normative): the EAS discovery with
/// `easIntTrigSup` (TS 24.558 §5.3.2.2.2 e) 1)) and where its answers are
/// kept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EecAct1Config {
    /// The `acProf.acId` asked for.
    pub ac_id: String,
    /// The `acProf.eass[].easId` asked for: the EAS the EES may instantiate.
    pub eas_id: String,
    /// `minimumReqSvcKPIs.reqComp`, sent as a string.
    #[serde(default = "EecAct1Config::default_req_comp")]
    pub req_comp: u32,
    /// The EES's instantiation wait (ms); must equal eesd's
    /// `ees.eas_instantiation.wait_ms`. The discovery request waits this
    /// plus 5 s, the subscription's notification this plus 1 s.
    #[serde(default = "EecAct1Config::default_wait_ms")]
    pub wait_ms: u64,
    /// Where each answer body is written as `req-<r>.json`, if anywhere.
    #[serde(default)]
    pub bodies_dir: Option<std::path::PathBuf>,
}

impl EecAct1Config {
    fn default_req_comp() -> u32 {
        100
    }
    fn default_wait_ms() -> u64 {
        15_000
    }
}

/// Demo D443B's receiver for the EES's EAS discovery notifications
/// (nextgsim#472, non-normative): where it listens, what the EES is told to
/// call, and which sources may deliver.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EecNotifyConfig {
    /// The address the receiver binds: the UE's core-side (pod or
    /// container) address, not the PDU session's.
    pub listen: std::net::SocketAddr,
    /// The `host:port` the EES is given in `notificationDestination`, when it
    /// differs from `listen` (a k8s Service name). Default: `listen`.
    #[serde(default)]
    pub advertise: Option<String>,
    /// Who may deliver: the EES's IP literals, or names (a compose service,
    /// a k8s headless Service) re-resolved when an unlisted source shows up.
    /// At least one.
    pub ees_sources: Vec<String>,
    /// Where the callback token is written (mode 0600), if anywhere. The
    /// token is never logged.
    #[serde(default)]
    pub token_file: Option<std::path::PathBuf>,
    /// How often the subscription is refreshed by PUT (s).
    #[serde(default = "EecNotifyConfig::default_liveness_s")]
    pub liveness_s: u64,
}

impl EecNotifyConfig {
    fn default_liveness_s() -> u64 {
        10
    }
}

impl EecClientConfig {
    fn default_ac_id() -> String {
        "ac-d443a".to_string()
    }
    fn default_req_comp() -> u32 {
        100
    }
    fn default_deadline_ms() -> u32 {
        15
    }
    fn default_job_port() -> u16 {
        9471
    }
    fn default_job_timeout_ms() -> u32 {
        1000
    }
}

/// Demo D445A's UE FL client (nextgsim#480, non-normative): which AF it trains
/// with, over which PDU session, and which member of the synthetic task it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlClientConfig {
    /// The AF (`nr-fl-server`) FL listener, a DN address reached through the
    /// PDU session (behind the UPF, with no NAT toward it).
    pub server: std::net::SocketAddr,
    /// The interface the TCP socket is bound to (`SO_BINDTODEVICE`): the PDU
    /// session's TUN, e.g. `uesimtun0`. `None` connects by the routing table,
    /// i.e. possibly around the session (the "client on eth0" revert arm).
    #[serde(default)]
    pub device: Option<String>,
    /// This UE's member number, 1-based: it says Hello as `ue<member>`, trains
    /// on that member's region of the task, and member 5 is the attacker in
    /// `poisoned-ue`.
    pub member: u32,
    /// The run seed (the AF uses the same one).
    #[serde(default = "FlClientConfig::default_seed")]
    pub seed: u64,
    /// The task's member count (3 in `t8-exclusion`, 5 in `poisoned-ue`).
    #[serde(default = "FlClientConfig::default_clients")]
    pub clients: u32,
    /// Training rows of this member.
    #[serde(default = "FlClientConfig::default_samples")]
    pub samples: usize,
    /// Connect at startup. `false` waits for `nr-cli <ue> fl-train`.
    #[serde(default = "FlClientConfig::default_autostart")]
    pub autostart: bool,
    /// Reconnect after this many seconds without a global model.
    #[serde(default = "FlClientConfig::default_idle")]
    pub idle_timeout_s: u64,
    /// Revert arm `leak-raw` (`revert-hooks` builds only; refused otherwise):
    /// append a training row to every update.
    #[serde(default)]
    pub leak_raw: bool,
    /// Demo D445D (nextgsim#481): keep back the update of this round until
    /// `nr-cli <ue> fl-release <round>`. Refused unless that demo is enabled.
    #[serde(default)]
    pub hold_submit_round: Option<u32>,
    /// Send a held update after this many seconds without a release. Keep it
    /// below the AF's `round_deadline_ms`.
    #[serde(default = "FlClientConfig::default_hold_timeout")]
    pub hold_timeout_s: u64,
}

impl FlClientConfig {
    fn default_hold_timeout() -> u64 {
        75
    }
    fn default_seed() -> u64 {
        480
    }
    fn default_clients() -> u32 {
        3
    }
    fn default_samples() -> usize {
        240
    }
    fn default_autostart() -> bool {
        true
    }
    fn default_idle() -> u64 {
        600
    }
}

/// Demo D444A's UL feature stream (nextgsim#477, non-normative): where the UE
/// application sends its feature datagrams and how it reacts to the network's
/// Session-AMBR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticStreamConfig {
    /// The sink, a DN address reached through the PDU session (behind the UPF).
    pub sink: std::net::SocketAddr,
    /// The interface the socket is bound to (`SO_BINDTODEVICE`): the PDU
    /// session's TUN, e.g. `uesimtun0`. `None` sends by the routing table,
    /// i.e. around the session (the demo's routing revert arm).
    #[serde(default)]
    pub device: Option<String>,
    /// The PDU session whose Session-AMBR the stream follows.
    #[serde(default = "SemanticStreamConfig::default_psi")]
    pub psi: u8,
    /// Datagrams per second.
    #[serde(default = "SemanticStreamConfig::default_rate_hz")]
    pub rate_hz: u32,
    /// Datagrams per scoring epoch (the sink uses the same number). A mode
    /// switch applies from the next epoch.
    #[serde(default = "SemanticStreamConfig::default_epoch_datagrams")]
    pub epoch_datagrams: u64,
    /// The generator seed (the sink uses the same one).
    #[serde(default = "SemanticStreamConfig::default_seed")]
    pub seed: u64,
    /// Whether the application adapts to the uplink Session-AMBR in mode
    /// `semantic`. `false` is the demo's revert arm: the NAS still applies the
    /// AMBR, the application keeps 128 features.
    #[serde(default = "SemanticStreamConfig::default_follow")]
    pub follow_session_ambr: bool,
}

impl SemanticStreamConfig {
    fn default_psi() -> u8 {
        1
    }
    fn default_rate_hz() -> u32 {
        50
    }
    fn default_epoch_datagrams() -> u64 {
        500
    }
    fn default_seed() -> u64 {
        444
    }
    fn default_follow() -> bool {
        true
    }
}

impl Default for UeConfig {
    fn default() -> Self {
        Self {
            supi: None,
            protection_scheme: 0,
            home_network_public_key_id: 0,
            home_network_public_key: Vec::new(),
            routing_indicator: None,
            hplmn: Plmn::default(),
            key: [0u8; 16],
            op: [0u8; 16],
            op_type: OpType::default(),
            imei: None,
            imei_sv: None,
            supported_algs: SupportedAlgs::default(),
            gnb_search_list: Vec::new(),
            sim_position: SimPosition::default(),
            sim_movement: None,
            sim_route: None,
            sim_truth_log: None,
            sessions: Vec::new(),
            configured_nssai: NetworkSlice::new(),
            tun_name: None,
            ursp_evaluation: false,
            reestablish_configured_sessions: true,
            ursp_os_app_id: None,
            ursp_os_id: None,
            plmn_user_preferred: Vec::new(),
            plmn_operator_preferred: Vec::new(),
            plmn_hp_search_interval_secs: None,
            as_security_enabled: true,
            dl_arfcn: default_dl_arfcn(),
            racs_store_assigned_id: default_racs_store_assigned_id(),
            slice_groups: false,
            require_broadcast_sib1: false,
            // No GNSS position by default: a non-NTN UE has nothing to
            // pre-compensate, and TS 38.300 §16.14.2.2 makes the absence
            // meaningful rather than a missing default (issue #56).
            location: None,
            gnss_position_ecef_m: None,
            ntn_uplink_carrier_hz: default_ntn_uplink_carrier_hz(),
            eutra_neighbours: Vec::new(),
            eutra_b1_threshold_dbm: default_eutra_b1_threshold_dbm(),
            conditional_handover: false,
            high_priority_access: false,
            access_identities: Vec::new(),
            paging_default_cycle_frames: default_paging_cycle_frames(),
            power_saving: PowerSavingConfig::default(),
            lpp_arfcn_eutra: 0,
            rlc_am_psis: Vec::new(),
            state_file: None,
            pqc_config: PqcConfig::default(),
            redcap: false,
            snpn_config: None,
            prose_enabled: false,
            // `None` means "use the ProseConfig defaults if prose is ever enabled";
            // `prose_enabled: false` above means it is not (issue #141).
            prose_config: None,
            ursp_rules: Vec::new(),
            uav_config: None,
            ranging_config: None,
            mint_config: None,
            she_enabled: false,
            ai_ml_enabled: false,
            isac_enabled: false,
            federated_learning_enabled: false,
            semantic_comm_enabled: false,
            semantic_stream: None,
            fl: None,
            eec: None,
        }
    }
}

// =====================================================================// YAML Configuration Parsing
// =====================================================================
use crate::error::Error;
use std::fs;

impl GnbConfig {
    /// Parses a gNB configuration from a YAML string.
    ///
    /// # Arguments
    /// * `yaml` - YAML string containing the gNB configuration
    ///
    /// # Returns
    /// * `Ok(GnbConfig)` - Successfully parsed configuration
    /// * `Err(Error)` - YAML parsing error
    ///
    /// # Example
    /// ```
    /// use nextgsim_common::GnbConfig;
    ///
    /// let yaml = r#"
    /// nci: 16
    /// gnb_id_length: 24
    /// plmn:
    ///   mcc: 310
    ///   mnc: 410
    ///   long_mnc: true
    /// tac: 1
    /// nssai: []
    /// amf_configs: []
    /// link_ip: 127.0.0.1
    /// ngap_ip: 127.0.0.1
    /// gtp_ip: 127.0.0.1
    /// "#;
    ///
    /// let config = GnbConfig::from_yaml(yaml).expect("value expected");
    /// assert_eq!(config.tac, 1);
    /// ```
    pub fn from_yaml(yaml: &str) -> Result<Self, Error> {
        Ok(serde_yaml::from_str(yaml)?)
    }

    /// As [`Self::from_yaml`], with a warning for each key of the file that has no
    /// effect: it is unknown (#912) or no code reads it (#913).
    ///
    /// # Errors
    /// The YAML does not parse as this configuration.
    pub fn from_yaml_with_warnings(yaml: &str) -> Result<(Self, Vec<String>), serde_yaml::Error> {
        config_keys::parse_with_warnings(yaml, GNB_KEYS_WITHOUT_EFFECT)
    }

    /// Loads a gNB configuration from a YAML file.
    ///
    /// # Arguments
    /// * `path` - Path to the YAML configuration file
    ///
    /// # Returns
    /// * `Ok(GnbConfig)` - Successfully loaded configuration
    /// * `Err(Error)` - File I/O or YAML parsing error
    ///
    /// # Example
    /// ```no_run
    /// use nextgsim_common::GnbConfig;
    ///
    /// let config = GnbConfig::from_yaml_file("config/gnb.yaml").expect("value expected");
    /// ```
    pub fn from_yaml_file<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let contents = fs::read_to_string(path)?;
        Self::from_yaml(&contents)
    }

    /// Serializes the gNB configuration to a YAML string.
    ///
    /// # Returns
    /// * `Ok(String)` - YAML representation of the configuration
    /// * `Err(Error)` - Serialization error
    pub fn to_yaml(&self) -> Result<String, Error> {
        Ok(serde_yaml::to_string(self)?)
    }
}

impl GnbConfig {
    /// Whether the cell starts on a satellite: `satellite`, or with a file from
    /// before that key, an `ntn_config` block.
    #[must_use]
    pub fn is_satellite(&self) -> bool {
        self.satellite.unwrap_or(self.ntn_config.is_some())
    }
}

impl UeConfig {
    /// Where the UE is on the globe at start, or why the file does not say it.
    pub fn place(&self) -> Result<Option<Place>, String> {
        match (self.location, self.gnss_position_ecef_m) {
            (Some(_), Some(_)) => {
                Err("location and gnss_position_ecef_m are both set; set one of them".to_string())
            }
            (Some(location), None) => {
                location.validate().map_err(|e| format!("location: {e}"))?;
                Ok(Some(Place::Location(location, std::time::Instant::now())))
            }
            (None, Some(position)) => Ok(Some(Place::Ecef(position, [0.0; 3]))),
            (None, None) => Ok(None),
        }
    }

    /// The UE's simulated position `elapsed` after start-up: along `sim_route`
    /// (#462) or `sim_movement` (#324), whichever is set, else `sim_position`.
    /// When both are set (a config the UE binary refuses) the route wins.
    pub fn sim_position_at(&self, elapsed: std::time::Duration) -> SimPosition {
        SimPosition::nearest(self.sim_position_m_at(elapsed))
    }

    /// [`Self::sim_position_at`] in metres, not rounded to whole ones.
    pub fn sim_position_m_at(&self, elapsed: std::time::Duration) -> [f64; 3] {
        if let Some(route) = &self.sim_route {
            return route.position_m_at(self.sim_position, elapsed);
        }
        match self.sim_movement {
            Some(movement) => movement.position_m_at(self.sim_position, elapsed),
            None => self.sim_position.metres(),
        }
    }

    /// [`velocity_changes`] of the configured route or movement; `None` with
    /// neither.
    fn sim_velocity_changes(&self) -> Option<Vec<(std::time::Duration, [f64; 3])>> {
        if let Some(route) = &self.sim_route {
            if route.validate().is_err() {
                return Some(Vec::new());
            }
            return Some(velocity_changes(
                self.sim_position,
                &route.waypoints,
                route.speed_mps,
                route.start_after_secs,
            ));
        }
        self.sim_movement.map(|m| {
            velocity_changes(
                self.sim_position,
                &[m.target],
                m.speed_mps,
                m.start_after_secs.max(0.0),
            )
        })
    }

    /// The UE's simulated velocity `elapsed` after start-up, m/s (nextgsim#825):
    /// zero before the start and after the stop, `None` for a UE with neither
    /// `sim_route` nor `sim_movement`.
    pub fn sim_velocity_mps_at(&self, elapsed: std::time::Duration) -> Option<[f64; 3]> {
        let changes = self.sim_velocity_changes()?;
        let last = changes.iter().rev().find(|(at, _)| *at <= elapsed);
        Some(last.map_or([0.0; 3], |(_, v)| *v))
    }

    /// When the UE's next motion update is due (nextgsim#825), after start-up:
    /// at the first change of velocity after `sent`, when it last told the gNBs
    /// its motion, and at least [`MIN_MOTION_UPDATE_GAP`] after its last update.
    /// `None` once the velocity changes no more.
    pub fn next_motion_update(
        &self,
        sent: std::time::Duration,
        last_update: Option<std::time::Duration>,
    ) -> Option<std::time::Duration> {
        let changes = self.sim_velocity_changes()?;
        let (at, _) = changes.iter().find(|(at, _)| *at > sent)?;
        Some(last_update.map_or(*at, |u| (*at).max(u + MIN_MOTION_UPDATE_GAP)))
    }

    /// Whether the configured route or movement has left `sim_position` by
    /// `elapsed` after start-up (#462): its delay has passed. False with neither.
    pub fn sim_motion_started(&self, elapsed: std::time::Duration) -> bool {
        let start_after = match (&self.sim_route, &self.sim_movement) {
            (Some(route), _) => route.start_after_secs,
            (None, Some(movement)) => movement.start_after_secs.max(0.0),
            (None, None) => return false,
        };
        elapsed.as_secs_f64() > start_after
    }

    /// Why the simulated motion config is unusable, if it is: both `sim_route`
    /// and `sim_movement` set, or a route that cannot be travelled (#462).
    pub fn validate_sim_motion(&self) -> Result<(), String> {
        if self.sim_route.is_some() && self.sim_movement.is_some() {
            return Err("set sim_route or sim_movement, not both".into());
        }
        match &self.sim_route {
            Some(route) => route.validate(),
            None => Ok(()),
        }
    }

    /// The MINT subscription this configuration is (0 = primary, or with no
    /// MINT configuration), see [`MintConfig::active_subscription`].
    pub fn subscription_index(&self) -> u8 {
        self.mint_config
            .as_ref()
            .filter(|m| m.enabled)
            .map_or(0, |m| m.active_subscription)
    }

    /// One configuration per MINT subscription (Rel-18, TS 23.761, #419): the
    /// primary as it is, then one per secondary SUPI. Each is run as its own
    /// UE instance -- its own RLS identity, RRC connection, NAS and TUN -- as
    /// two UEs would be, each USIM registering on its own (TS 23.501 §5.38).
    /// The secondaries run only with `simultaneous_registration`: without it,
    /// only the primary subscription is registered.
    /// A secondary keeps the keys, PLMN and gNB search list; its SUPI is the
    /// secondary one and `active_subscription` names it, so its sessions are
    /// those the DNN map routes to it. Without MINT, or for a configuration
    /// that already is one subscription's, just this one.
    pub fn subscription_configs(&self) -> Vec<UeConfig> {
        let Some(mint) = self.mint_config.as_ref().filter(|m| {
            m.enabled
                && m.active_subscription == 0
                && m.simultaneous_registration
                && !m.secondary_supis.is_empty()
        }) else {
            return vec![self.clone()];
        };
        let mut out = vec![self.clone()];
        for (i, supi) in mint.secondary_supis.iter().enumerate() {
            let mut sub = self.clone();
            sub.supi = Some(Supi::imsi(supi.clone()));
            if let Some(m) = sub.mint_config.as_mut() {
                m.active_subscription = (i + 1) as u8;
            }
            // The aerial-UE identity and its tracking reports are the
            // device's, registered by the primary (TS 23.256) (#427 review)
            sub.uav_config = None;
            out.push(sub);
        }
        out
    }

    /// Parses a UE configuration from a YAML string.
    ///
    /// # Arguments
    /// * `yaml` - YAML string containing the UE configuration
    ///
    /// # Returns
    /// * `Ok(UeConfig)` - Successfully parsed configuration
    /// * `Err(Error)` - YAML parsing error
    ///
    /// # Example
    /// ```
    /// use nextgsim_common::UeConfig;
    ///
    /// let yaml = r#"
    /// protection_scheme: 0
    /// home_network_public_key_id: 0
    /// home_network_public_key: []
    /// hplmn:
    ///   mcc: 310
    ///   mnc: 410
    ///   long_mnc: true
    /// key: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    /// op: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    /// op_type: Opc
    /// supported_algs:
    ///   nia1: true
    ///   nia2: true
    ///   nia3: true
    ///   nea1: true
    ///   nea2: true
    ///   nea3: true
    /// gnb_search_list: []
    /// sessions: []
    /// configured_nssai:
    ///   slices: []
    /// "#;
    ///
    /// let config = UeConfig::from_yaml(yaml).expect("value expected");
    /// assert_eq!(config.protection_scheme, 0);
    /// ```
    pub fn from_yaml(yaml: &str) -> Result<Self, Error> {
        Ok(serde_yaml::from_str(yaml)?)
    }

    /// As [`Self::from_yaml`], with a warning for each key of the file that has no
    /// effect: it is unknown (#912) or no code reads it (#913).
    ///
    /// # Errors
    /// The YAML does not parse as this configuration.
    pub fn from_yaml_with_warnings(yaml: &str) -> Result<(Self, Vec<String>), serde_yaml::Error> {
        config_keys::parse_with_warnings(yaml, UE_KEYS_WITHOUT_EFFECT)
    }

    /// Loads a UE configuration from a YAML file.
    ///
    /// # Arguments
    /// * `path` - Path to the YAML configuration file
    ///
    /// # Returns
    /// * `Ok(UeConfig)` - Successfully loaded configuration
    /// * `Err(Error)` - File I/O or YAML parsing error
    ///
    /// # Example
    /// ```no_run
    /// use nextgsim_common::UeConfig;
    ///
    /// let config = UeConfig::from_yaml_file("config/ue.yaml").expect("value expected");
    /// ```
    pub fn from_yaml_file<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let contents = fs::read_to_string(path)?;
        Self::from_yaml(&contents)
    }

    /// Serializes the UE configuration to a YAML string.
    ///
    /// # Returns
    /// * `Ok(String)` - YAML representation of the configuration
    /// * `Err(Error)` - Serialization error
    pub fn to_yaml(&self) -> Result<String, Error> {
        Ok(serde_yaml::to_string(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    /// #896: each link that leaves the host and that nothing is known to protect.
    #[test]
    fn a_link_that_nothing_protects_is_warned_about_896() {
        let gnb = |ngap: &str, gtp: &str, n2, n3| {
            let config = GnbConfig {
                ngap_ip: ngap.parse().unwrap(),
                gtp_ip: gtp.parse().unwrap(),
                n2_security: N2SecurityConfig {
                    external_protection: n2,
                    ..Default::default()
                },
                n3_security: LinkSecurityConfig {
                    external_protection: n3,
                },
                ..Default::default()
            };
            let warnings = config.link_security_warnings();
            warnings
                .iter()
                .map(|w| w.split(" is ").next().unwrap().to_string())
                .collect::<Vec<_>>()
        };
        let both = ["N2 from 10.0.0.2", "N3 from fd00::3"];
        assert_eq!(gnb("10.0.0.2", "fd00::3", false, false), both);
        assert_eq!(gnb("10.0.0.2", "fd00::3", true, false), both[1..]);
        assert_eq!(gnb("10.0.0.2", "fd00::3", false, true), both[..1]);
        assert!(gnb("10.0.0.2", "fd00::3", true, true).is_empty());
        assert!(gnb("127.0.0.1", "::1", false, false).is_empty());
        assert!(gnb("::ffff:127.0.0.1", "127.0.0.9", false, false).is_empty());
    }

    #[test]
    fn a_misspelt_link_security_key_is_refused_896() {
        let parse = serde_yaml::from_str::<LinkSecurityConfig>;
        assert!(
            parse("external_protection: true")
                .unwrap()
                .external_protection
        );
        assert!(!parse("{}").unwrap().external_protection);
        for bad in ["external_protecton: true", "mode: required"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let parse = serde_yaml::from_str::<N2SecurityConfig>;
        assert_eq!(parse("{}").unwrap(), N2SecurityConfig::default());
        assert_eq!(parse("mode: off").unwrap(), N2SecurityConfig::default());
        let required = parse("mode: required").unwrap();
        assert_eq!(required.mode, N2SecurityMode::Required);
        // Only the AMF has `allowed`.
        for bad in ["external_protecton: true", "mode: allowed", "key: /k.pem"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    /// #896: DTLS ends the warning for N2 and not the one for N3; settings that do nothing and a
    /// key for everybody are named.
    #[test]
    fn dtls_on_n2_has_its_own_warnings_896() {
        let gnb = |text: &str| {
            let config = GnbConfig {
                ngap_ip: "10.0.0.2".parse().unwrap(),
                gtp_ip: "10.0.0.3".parse().unwrap(),
                n2_security: serde_yaml::from_str(text).unwrap(),
                ..Default::default()
            };
            config.link_security_warnings()
        };
        let required = gnb("{mode: required, private_key: /nowhere}");
        assert_eq!(required.len(), 1, "{required:?}");
        assert!(required[0].starts_with("N3 "), "{required:?}");
        for unused in ["ca: /ca.pem", "amf_name: amf.example"] {
            let warnings = gnb(&format!("{{external_protection: true, {unused}}}"));
            assert!(warnings[0].contains("they do nothing"), "{warnings:?}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let key = std::env::temp_dir().join(format!("n2-key-{}", std::process::id()));
            std::fs::write(&key, "").unwrap();
            for (mode, warned) in [(0o600, false), (0o640, false), (0o644, true)] {
                std::fs::set_permissions(&key, std::fs::Permissions::from_mode(mode)).unwrap();
                let warnings = gnb(&format!(
                    "{{mode: required, private_key: {}}}",
                    key.display()
                ));
                let is_warned = warnings
                    .iter()
                    .any(|w| w.contains("can read the private key"));
                assert_eq!(is_warned, warned, "{mode:o}");
            }
            std::fs::remove_file(&key).unwrap();
        }
    }

    #[test]
    fn test_amf_config_new() {
        let config = AmfConfig::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1)), 38412);
        assert_eq!(config.address, "192.168.1.1");
        assert_eq!(config.port, 38412);
    }

    /// nextgsim#467: no `shadowing:` block is off; a block parses with the
    /// default decorrelation distance; out-of-range values and misspelt keys are
    /// rejected.
    #[test]
    fn a_gnb_shadowing_block_parses_defaults_and_validates() {
        let off = GnbConfig::default().shadowing;
        assert_eq!(off, ShadowingConfig::default());
        assert!(!off.is_enabled());
        assert!(off.validate().is_ok());
        let empty: ShadowingConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(empty, off);

        let on: ShadowingConfig = serde_yaml::from_str("{sigma_db: 6, seed: 42}").unwrap();
        assert!(on.is_enabled());
        assert_eq!((on.sigma_db, on.seed, on.decorrelation_m), (6.0, 42, 20.0));
        assert!(on.validate().is_ok());

        for bad in [
            "{sigma_db: -1}",
            "{sigma_db: 31}",
            "{sigma_db: .nan}",
            "{sigma_db: 4, decorrelation_m: 0}",
            "{sigma_db: 4, decorrelation_m: -5}",
            "{sigma_db: 4, decorrelation_m: .inf}",
            "{sigma_db: 4, decorrelation_m: .nan}",
            // #524 review: tiny positive spacings overflowed the lattice index.
            "{sigma_db: 8, decorrelation_m: 1.0e-12}",
            "{sigma_db: 8, decorrelation_m: 1.0e-320}",
            "{sigma_db: 8, decorrelation_m: 0.5}",
            "{sigma_db: 8, decorrelation_m: 10001}",
        ] {
            let c: ShadowingConfig = serde_yaml::from_str(bad).unwrap();
            assert!(c.validate().is_err(), "{bad} must be rejected");
        }
        for edge in [
            "{sigma_db: 8, decorrelation_m: 1}",
            "{sigma_db: 8, decorrelation_m: 10000}",
        ] {
            let c: ShadowingConfig = serde_yaml::from_str(edge).unwrap();
            assert!(c.validate().is_ok(), "{edge} is in range");
        }
        // A misspelt key is an error, not a silently ignored field.
        assert!(serde_yaml::from_str::<ShadowingConfig>("{sigma: 6}").is_err());
    }

    /// #324: a UE moves in a straight line toward its target at the configured
    /// speed, after the configured delay, and stops there.
    #[test]
    fn sim_movement_moves_in_a_line_and_stops_at_the_target() {
        use std::time::Duration;
        let start = SimPosition { x: 35, y: 0, z: 0 };
        let m = SimMovement {
            target: SimPosition { x: 85, y: 0, z: 0 },
            speed_mps: 5.0,
            start_after_secs: 10.0,
        };
        assert_eq!(m.position_at(start, Duration::from_secs(0)), start);
        assert_eq!(m.position_at(start, Duration::from_secs(10)), start);
        assert_eq!(m.position_at(start, Duration::from_secs(12)).x, 45);
        assert_eq!(m.position_at(start, Duration::from_secs(20)).x, 85);
        assert_eq!(m.position_at(start, Duration::from_secs(3600)), m.target);
        let still = SimMovement {
            speed_mps: 0.0,
            ..m
        };
        assert_eq!(still.position_at(start, Duration::from_secs(3600)), start);
        // Neither a negative nor a NaN speed moves the UE.
        for speed_mps in [-5.0, f64::NAN] {
            let still = SimMovement { speed_mps, ..m };
            assert_eq!(
                still.position_at(start, Duration::from_secs(3600)),
                start,
                "speed {speed_mps}"
            );
        }
        let diagonal = SimMovement {
            target: SimPosition { x: 30, y: 40, z: 0 },
            speed_mps: 25.0,
            start_after_secs: 0.0,
        };
        assert_eq!(
            diagonal.position_at(SimPosition::default(), Duration::from_secs(1)),
            SimPosition { x: 15, y: 20, z: 0 },
            "half of the 50 m"
        );
    }

    /// #462: a paging grid entry names its neighbour's cell, gNB ID and
    /// position; a grid with a malformed, duplicate or own cell is refused.
    #[test]
    fn a_paging_grid_validates_its_cells() {
        let entry: PagingGridEntry =
            serde_yaml::from_str("nci: 0x000000020\nposition: { x: 120, y: 0 }\n").expect("parses");
        assert_eq!(entry.gnb_id(32), 2, "the top 32 of 36 bits");
        let wide = PagingGridEntry {
            nci: 0x2000,
            ..entry
        };
        assert_eq!(
            wide.gnb_id(32),
            0x200,
            "this gNB's 32-bit length by default"
        );
        assert_eq!(wide.gnb_id(28), 0x20);
        assert_eq!(
            PagingGridEntry {
                gnb_id_length: Some(28),
                ..wide
            }
            .gnb_id(32),
            0x20,
            "the entry's own length wins over this gNB's"
        );
        assert_eq!(entry.position, SimPosition { x: 120, y: 0, z: 0 });
        let own = GnbConfig {
            nci: 0x10,
            gnb_id_length: 32,
            ..GnbConfig::default()
        };
        assert_eq!(own.validate_paging_grid(), Ok(()), "empty is valid");
        let with = |grid: Vec<PagingGridEntry>| GnbConfig {
            paging_grid: grid,
            ..own.clone()
        };
        assert_eq!(with(vec![entry]).validate_paging_grid(), Ok(()));
        for (why, grid) in [
            ("twice", vec![entry, entry]),
            ("own cell", vec![PagingGridEntry { nci: 0x10, ..entry }]),
            (
                "37 bits",
                vec![PagingGridEntry {
                    nci: 1 << 36,
                    ..entry
                }],
            ),
            (
                "length 21",
                vec![PagingGridEntry {
                    gnb_id_length: Some(21),
                    ..entry
                }],
            ),
        ] {
            assert!(
                with(grid).validate_paging_grid().is_err(),
                "{why} must be refused"
            );
        }
        // The cap, on DISTINCT cells (a repeated one is refused as a duplicate):
        // exactly the maximum is accepted, one more is not.
        let distinct = |n: usize| -> Vec<PagingGridEntry> {
            (0..n as u64)
                .map(|i| PagingGridEntry {
                    nci: 0x100 + i,
                    ..entry
                })
                .collect()
        };
        assert_eq!(
            with(distinct(PAGING_GRID_MAX_ENTRIES)).validate_paging_grid(),
            Ok(()),
            "{PAGING_GRID_MAX_ENTRIES} distinct cells are accepted"
        );
        let err = with(distinct(PAGING_GRID_MAX_ENTRIES + 1))
            .validate_paging_grid()
            .expect_err("one over the cap is refused");
        assert!(err.contains("at most"), "{err}");
        assert!(
            serde_yaml::from_str::<PagingGridEntry>("nci: 1\nposition: {x: 0, y: 0}\ntac: 1\n")
                .is_err(),
            "an unknown field is refused"
        );
    }

    /// #462: a route visits its waypoints in order at constant speed along
    /// straight segments, after its delay, and stops at the last one.
    #[test]
    fn sim_route_follows_its_waypoints_and_stops_at_the_last() {
        use std::time::Duration;
        let start = SimPosition { x: 0, y: 0, z: 0 };
        // An L: 30 m east, then 40 m north, at 10 m/s after 5 s.
        let route = SimRoute {
            waypoints: vec![
                SimPosition { x: 30, y: 0, z: 0 },
                SimPosition { x: 30, y: 40, z: 0 },
            ],
            speed_mps: 10.0,
            start_after_secs: 5.0,
        };
        let at = |secs: f64| route.position_at(start, Duration::from_secs_f64(secs));
        assert_eq!(at(0.0), start, "before the delay");
        assert_eq!(at(5.0), start, "at the delay");
        assert_eq!(at(6.5), SimPosition { x: 15, y: 0, z: 0 }, "mid first leg");
        assert_eq!(at(8.0), SimPosition { x: 30, y: 0, z: 0 }, "at the corner");
        assert_eq!(
            at(10.0),
            SimPosition { x: 30, y: 20, z: 0 },
            "the second leg starts at the corner, not at the start"
        );
        assert_eq!(at(12.0), SimPosition { x: 30, y: 40, z: 0 }, "the end");
        assert_eq!(at(3600.0), SimPosition { x: 30, y: 40, z: 0 }, "and stays");

        // A repeated point is a zero-length segment: skipped, not a divide by zero.
        let repeated = SimRoute {
            waypoints: vec![
                SimPosition { x: 0, y: 0, z: 0 },
                SimPosition { x: 10, y: 0, z: 0 },
            ],
            speed_mps: 10.0,
            start_after_secs: 0.0,
        };
        assert_eq!(
            repeated.position_at(start, Duration::from_millis(500)),
            SimPosition { x: 5, y: 0, z: 0 }
        );
    }

    /// #462: a route with no waypoint, a speed that is not finite and positive,
    /// or a bad delay is refused, and an unusable route keeps the UE put.
    #[test]
    fn an_untravellable_sim_route_is_refused() {
        let ok = SimRoute {
            waypoints: vec![SimPosition { x: 10, y: 0, z: 0 }],
            speed_mps: 1.0,
            start_after_secs: 0.0,
        };
        assert_eq!(ok.validate(), Ok(()));
        let bad = [
            SimRoute {
                waypoints: vec![],
                ..ok.clone()
            },
            SimRoute {
                speed_mps: 0.0,
                ..ok.clone()
            },
            SimRoute {
                speed_mps: -1.0,
                ..ok.clone()
            },
            SimRoute {
                speed_mps: f64::NAN,
                ..ok.clone()
            },
            SimRoute {
                speed_mps: f64::INFINITY,
                ..ok.clone()
            },
            SimRoute {
                start_after_secs: -1.0,
                ..ok.clone()
            },
            SimRoute {
                waypoints: vec![SimPosition::default(); SIM_ROUTE_MAX_WAYPOINTS + 1],
                ..ok.clone()
            },
        ];
        assert_eq!(
            SimRoute {
                waypoints: vec![SimPosition::default(); SIM_ROUTE_MAX_WAYPOINTS],
                ..ok.clone()
            }
            .validate(),
            Ok(()),
            "exactly {SIM_ROUTE_MAX_WAYPOINTS} waypoints are accepted"
        );
        for route in bad {
            assert!(route.validate().is_err(), "{route:?} must be refused");
            assert_eq!(
                route.position_at(SimPosition::default(), std::time::Duration::from_secs(60)),
                SimPosition::default()
            );
        }
    }

    /// #462: `sim_route` parses from YAML, is exclusive with `sim_movement`, and
    /// drives `UeConfig::sim_position_at`; with neither the UE stays put.
    #[test]
    fn a_ue_config_takes_sim_route_or_sim_movement_not_both() {
        use std::time::Duration;
        let base = UeConfig::default();
        assert_eq!(base.validate_sim_motion(), Ok(()));
        assert_eq!(
            base.sim_position_at(Duration::from_secs(60)),
            base.sim_position,
            "no motion configured: the UE stays put"
        );
        let route: SimRoute = serde_yaml::from_str(
            "waypoints:\n  - { x: 20, y: 0 }\n  - { x: 20, y: 20 }\nspeed_mps: 10\n",
        )
        .expect("a route parses");
        let routed = UeConfig {
            sim_route: Some(route),
            ..UeConfig::default()
        };
        assert_eq!(routed.validate_sim_motion(), Ok(()));
        assert_eq!(
            routed.sim_position_at(Duration::from_secs(3)),
            SimPosition { x: 20, y: 10, z: 0 }
        );
        let both = UeConfig {
            sim_movement: Some(SimMovement {
                target: SimPosition { x: 5, y: 0, z: 0 },
                speed_mps: 1.0,
                start_after_secs: 0.0,
            }),
            ..routed.clone()
        };
        assert!(both.validate_sim_motion().is_err());
        assert!(
            serde_yaml::from_str::<SimRoute>(
                "waypoints: [{x: 1, y: 0}]\nspeed_mps: 1\nloop: true\n"
            )
            .is_err(),
            "a misspelt or unknown field is refused, not ignored"
        );
        assert!(
            serde_yaml::from_str::<SimRoute>("waypoints: [{x: 1, y: 0, Z: 3}]\nspeed_mps: 1\n")
                .is_err(),
            "a misspelt waypoint key is refused, not read as z: 0"
        );
        // The motion start: after the delay, never with no motion configured.
        assert!(!routed.sim_motion_started(Duration::from_secs(0)));
        assert!(routed.sim_motion_started(Duration::from_millis(100)));
        assert!(!base.sim_motion_started(Duration::from_secs(3600)));
    }

    /// #467: a handover neighbour may say where it stands; absent, it does not,
    /// and a misspelt coordinate is refused (`SimPosition` denies unknown keys).
    #[test]
    fn a_handover_neighbour_position_is_optional() {
        let n: HandoverNeighbourConfig =
            serde_yaml::from_str("nci: 0x20\ntac: 1\nposition: { x: 120, y: 0 }\n").unwrap();
        assert_eq!(n.position, Some(SimPosition { x: 120, y: 0, z: 0 }));
        let n: HandoverNeighbourConfig = serde_yaml::from_str("nci: 0x20\ntac: 1\n").unwrap();
        assert_eq!(n.position, None);
        assert!(serde_yaml::from_str::<HandoverNeighbourConfig>(
            "nci: 0x20\ntac: 1\nposition: { x: 120, Y: 0 }\n"
        )
        .is_err());
    }

    /// #324: a handover neighbour's PCI is `nci % 1008` and its gNB ID the top
    /// `gnb_id_length` bits, defaulting to this gNB's length.
    #[test]
    fn a_handover_neighbour_derives_its_pci_and_gnb_id() {
        let n = HandoverNeighbourConfig {
            nci: 0x000000020,
            tac: 1,
            plmn: None,
            gnb_id_length: None,
            position: None,
        };
        assert_eq!(n.phys_cell_id(), 32);
        assert_eq!(n.gnb_id(32), 2);
        let n = HandoverNeighbourConfig {
            nci: 0x123456789,
            tac: 1,
            plmn: None,
            gnb_id_length: Some(24),
            position: None,
        };
        assert_eq!(n.gnb_id(32), 0x123456);
        assert_eq!(n.phys_cell_id(), (0x123456789u64 % 1008) as u16);
    }

    /// #324: the new keys parse from YAML, and configs without them still do.
    #[test]
    fn position_movement_and_neighbours_parse_from_yaml() {
        let pos: SimPosition = serde_yaml::from_str("{x: 120, y: -5}").unwrap();
        assert_eq!(
            pos,
            SimPosition {
                x: 120,
                y: -5,
                z: 0
            }
        );
        let m: SimMovement = serde_yaml::from_str("{target: {x: 85, y: 0}, speed_mps: 5}").unwrap();
        assert_eq!(m.start_after_secs, 0.0);
        let n: HandoverNeighbourConfig = serde_yaml::from_str("{nci: 0x20, tac: 1}").unwrap();
        assert_eq!(n.gnb_id_length, None);
    }

    /// #1022: no emergency ARP by default, else a level of 1 to 15.
    #[test]
    fn the_emergency_arp_is_checked_1022() {
        let mut config = GnbConfig::default();
        assert_eq!(config.emergency_arp_priority_level, None);
        for (level, ok) in [(0, false), (1, true), (15, true), (16, false)] {
            config.emergency_arp_priority_level = Some(level);
            assert_eq!(config.validate_emergency_arp().is_ok(), ok, "{level}");
        }
    }

    /// #900: no emergency areas by default, at most 256 of 24 bits each.
    #[test]
    fn emergency_area_ids_are_checked_900() {
        let mut config = GnbConfig::default();
        assert!(config.emergency_area_ids.is_empty());
        for (ids, ok) in [
            (vec![], true),
            (vec![0, 0xFF_FFFF], true),
            (vec![1, 0x100_0000], false),
            (vec![7; 256], true),
            (vec![7; 257], false),
        ] {
            config.emergency_area_ids = ids;
            assert_eq!(config.validate_emergency_area_ids().is_ok(), ok);
        }
    }

    /// #890: the DSCP map is empty by default, read by 5QI, and refused when a 5QI
    /// or a DSCP is out of range.
    #[test]
    fn the_n3_dscp_map_is_checked_890() {
        let mut config = GnbConfig::default();
        assert!(config.n3_dscp.is_empty());
        for (map, ok) in [
            ("{}", true),
            ("{1: 46, 255: 63, 9: 0}", true),
            ("{0: 1}", false),
            ("{256: 1}", false),
            ("{9: 64}", false),
        ] {
            config.n3_dscp = serde_yaml::from_str(map).expect(map);
            assert_eq!(config.validate_n3_dscp().is_ok(), ok, "{map}");
        }
    }

    #[test]
    fn test_gnb_config_gnb_id() {
        let config = GnbConfig {
            nci: 0x000000001, // NCI with gnb_id in upper bits
            gnb_id_length: 24,
            plmn: Plmn::new(310, 410, true),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            ngap_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            pqc_config: PqcConfig::default(),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        };
        // With gnb_id_length=24, cell_id is 12 bits
        // NCI = 0x000000001, gnb_id = upper 24 bits = 0, cell_id = lower 12 bits = 1
        assert_eq!(config.gnb_id(), 0);
        assert_eq!(config.cell_id(), 1);
    }

    #[test]
    fn test_gnb_config_gnb_id_with_value() {
        let config = GnbConfig {
            nci: 0x123456789, // 36-bit NCI
            gnb_id_length: 24,
            plmn: Plmn::new(310, 410, true),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            ngap_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            pqc_config: PqcConfig::default(),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        };
        // gnb_id_length=24, so gnb_id is upper 24 bits, cell_id is lower 12 bits
        // NCI = 0x123456789
        // gnb_id = 0x123456789 >> 12 = 0x123456
        // cell_id = 0x123456789 & 0xFFF = 0x789
        assert_eq!(config.gnb_id(), 0x123456);
        assert_eq!(config.cell_id(), 0x789);
    }

    #[test]
    fn test_op_type_default() {
        assert_eq!(OpType::default(), OpType::Opc);
    }

    #[test]
    fn test_supported_algs_default() {
        let algs = SupportedAlgs::default();
        assert!(algs.nia1);
        assert!(algs.nia2);
        assert!(algs.nia3);
        assert!(algs.nea1);
        assert!(algs.nea2);
        assert!(algs.nea3);
    }

    #[test]
    fn test_pdu_session_type_default() {
        assert_eq!(PduSessionType::default(), PduSessionType::Ipv4);
    }

    #[test]
    fn test_session_config_default() {
        let config = SessionConfig::default();
        assert_eq!(config.session_type, PduSessionType::Ipv4);
        assert!(config.s_nssai.is_none());
        assert!(config.apn.is_none());
        assert!(!config.is_emergency);
    }

    #[test]
    fn test_ue_config_default() {
        let config = UeConfig::default();
        assert!(config.supi.is_none());
        assert_eq!(config.protection_scheme, 0);
        assert_eq!(config.home_network_public_key_id, 0);
        assert!(config.home_network_public_key.is_empty());
        assert!(config.routing_indicator.is_none());
        assert_eq!(config.hplmn, Plmn::default());
        assert_eq!(config.key, [0u8; 16]);
        assert_eq!(config.op, [0u8; 16]);
        assert_eq!(config.op_type, OpType::Opc);
        assert!(config.imei.is_none());
        assert!(config.imei_sv.is_none());
        assert!(config.gnb_search_list.is_empty());
        assert!(config.sessions.is_empty());
        assert!(config.configured_nssai.is_empty());
        assert!(config.tun_name.is_none());
    }

    // YAML parsing tests

    #[test]
    fn test_gnb_config_from_yaml() {
        let yaml = r#"
nci: 16
gnb_id_length: 24
plmn:
  mcc: 310
  mnc: 410
  long_mnc: true
tac: 1
nssai:
  - sst: 1
    sd: [0, 0, 1]
amf_configs:
  - address: 127.0.0.1
    port: 38412
link_ip: 127.0.0.1
ngap_ip: 127.0.0.1
gtp_ip: 127.0.0.1
"#;
        let config = GnbConfig::from_yaml(yaml).unwrap();
        assert_eq!(config.nci, 16);
        assert_eq!(config.gnb_id_length, 24);
        assert_eq!(config.plmn.mcc, 310);
        assert_eq!(config.plmn.mnc, 410);
        assert_eq!(config.tac, 1);
        assert_eq!(config.nssai.len(), 1);
        assert_eq!(config.amf_configs.len(), 1);
        assert_eq!(config.amf_configs[0].port, 38412);
    }

    #[test]
    fn test_gnb_config_to_yaml() {
        let config = GnbConfig {
            nci: 16,
            gnb_id_length: 24,
            plmn: Plmn::new(310, 410, true),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![AmfConfig::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 38412)],
            link_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            ngap_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            pqc_config: PqcConfig::default(),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        };
        let yaml = config.to_yaml().unwrap();
        assert!(yaml.contains("nci: 16"));
        assert!(yaml.contains("gnb_id_length: 24"));
        assert!(yaml.contains("tac: 1"));
    }

    #[test]
    fn test_gnb_config_roundtrip() {
        let original = GnbConfig {
            nci: 0x123456789,
            gnb_id_length: 24,
            plmn: Plmn::new(310, 410, true),
            tac: 100,
            nssai: vec![SNssai::with_sd_u32(1, 0x010203)],
            amf_configs: vec![AmfConfig::new(
                IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1)),
                38412,
            )],
            link_ip: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
            ngap_ip: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
            gtp_ip: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 3)),
            gtp_advertise_ip: Some(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 1))),
            upf_addr: None,
            upf_port: 2152,
            pqc_config: PqcConfig::default(),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        };
        let yaml = original.to_yaml().unwrap();
        let parsed = GnbConfig::from_yaml(&yaml).unwrap();
        assert_eq!(original.nci, parsed.nci);
        assert_eq!(original.gnb_id_length, parsed.gnb_id_length);
        assert_eq!(original.tac, parsed.tac);
    }

    #[test]
    fn test_ue_config_from_yaml() {
        let yaml = r#"
protection_scheme: 0
home_network_public_key_id: 1
home_network_public_key: [1, 2, 3, 4]
hplmn:
  mcc: 310
  mnc: 410
  long_mnc: true
key: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
op: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
op_type: Opc
amf: [128, 0]
supported_algs:
  nia1: true
  nia2: true
  nia3: false
  nea1: true
  nea2: true
  nea3: false
gnb_search_list:
  - 127.0.0.1
sessions: []
configured_nssai:
  slices:
    - sst: 1
      sd: [0, 0, 1]
"#;
        let config = UeConfig::from_yaml(yaml).unwrap();
        assert_eq!(config.protection_scheme, 0);
        assert_eq!(config.home_network_public_key_id, 1);
        assert_eq!(config.home_network_public_key, vec![1, 2, 3, 4]);
        assert_eq!(config.hplmn.mcc, 310);
        assert_eq!(config.op_type, OpType::Opc);
        assert!(config.supported_algs.nia1);
        assert!(!config.supported_algs.nia3);
        assert_eq!(config.gnb_search_list.len(), 1);
    }

    /// #608: re-establishing configured sessions is on unless the config turns
    /// it off.
    #[test]
    fn reestablish_configured_sessions_defaults_on_608() {
        let yaml = |extra: &str| {
            format!(
                "protection_scheme: 0\nhome_network_public_key_id: 1\n\
                 home_network_public_key: []\nhplmn: {{mcc: 1, mnc: 1, long_mnc: false}}\n\
                 key: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]\n\
                 op: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]\nop_type: Opc\namf: [128, 0]\n\
                 supported_algs: {{nia1: true, nia2: true, nia3: false, nea1: true, \
                 nea2: true, nea3: false}}\ngnb_search_list: [127.0.0.1]\nsessions: []\n\
                 configured_nssai: {{slices: []}}\n{extra}"
            )
        };
        assert!(UeConfig::default().reestablish_configured_sessions);
        assert!(
            UeConfig::from_yaml(&yaml(""))
                .unwrap()
                .reestablish_configured_sessions
        );
        assert!(
            !UeConfig::from_yaml(&yaml("reestablish_configured_sessions: false\n"))
                .unwrap()
                .reestablish_configured_sessions
        );
    }

    #[test]
    fn test_ue_config_to_yaml() {
        let config = UeConfig::default();
        let yaml = config.to_yaml().unwrap();
        assert!(yaml.contains("protection_scheme: 0"));
        assert!(yaml.contains("op_type: Opc"));
    }

    #[test]
    fn test_ue_config_roundtrip() {
        let original = UeConfig {
            supi: Some(Supi::imsi("310410123456789")),
            protection_scheme: 1,
            home_network_public_key_id: 2,
            home_network_public_key: vec![0xAB, 0xCD],
            routing_indicator: Some("1234".to_string()),
            hplmn: Plmn::new(310, 410, true),
            key: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            op: [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
            op_type: OpType::Op,
            imei: Some("123456789012345".to_string()),
            imei_sv: Some("1234567890123456".to_string()),
            supported_algs: SupportedAlgs::default(),
            gnb_search_list: vec!["192.168.1.1".to_string()],
            sessions: vec![SessionConfig::default()],
            configured_nssai: NetworkSlice::new(),
            tun_name: Some("tun0".to_string()),
            ursp_evaluation: false,
            reestablish_configured_sessions: true,
            ursp_os_app_id: None,
            ursp_os_id: None,
            plmn_user_preferred: Vec::new(),
            plmn_operator_preferred: Vec::new(),
            plmn_hp_search_interval_secs: None,
            racs_store_assigned_id: default_racs_store_assigned_id(),
            slice_groups: false,
            require_broadcast_sib1: false,
            eutra_neighbours: Vec::new(),
            eutra_b1_threshold_dbm: default_eutra_b1_threshold_dbm(),
            conditional_handover: false,
            high_priority_access: false,
            access_identities: Vec::new(),
            rlc_am_psis: Vec::new(),
            state_file: None,
            pqc_config: PqcConfig::default(),
            redcap: false,
            snpn_config: None,
            ursp_rules: vec![],
            ..Default::default()
        };
        let yaml = original.to_yaml().unwrap();
        let parsed = UeConfig::from_yaml(&yaml).unwrap();
        assert_eq!(original.protection_scheme, parsed.protection_scheme);
        assert_eq!(
            original.home_network_public_key_id,
            parsed.home_network_public_key_id
        );
        assert_eq!(original.key, parsed.key);
        assert_eq!(original.op, parsed.op);
        assert_eq!(original.op_type, parsed.op_type);
    }

    #[test]
    fn test_gnb_config_from_yaml_invalid() {
        let yaml = "invalid: yaml: content: [";
        let result = GnbConfig::from_yaml(yaml);
        assert!(result.is_err());
    }

    #[test]
    fn test_ue_config_from_yaml_invalid() {
        let yaml = "not valid yaml at all {{{";
        let result = UeConfig::from_yaml(yaml);
        assert!(result.is_err());
    }

    #[test]
    fn test_gnb_config_from_yaml_file_not_found() {
        let result = GnbConfig::from_yaml_file("/nonexistent/path/config.yaml");
        assert!(result.is_err());
    }

    #[test]
    fn test_ue_config_from_yaml_file_not_found() {
        let result = UeConfig::from_yaml_file("/nonexistent/path/config.yaml");
        assert!(result.is_err());
    }

    // PQC configuration tests

    #[test]
    fn test_kem_algorithm_display() {
        // Only the ML-KEM parameter sets nextgsim-crypto implements. The Ntru
        // assertion this replaced covered a variant with no implementation.
        assert_eq!(KemAlgorithm::None.to_string(), "none");
        assert_eq!(KemAlgorithm::Kyber512.to_string(), "kyber512");
        assert_eq!(KemAlgorithm::Kyber768.to_string(), "kyber768");
        assert_eq!(KemAlgorithm::Kyber1024.to_string(), "kyber1024");
    }

    #[test]
    fn test_sign_algorithm_display() {
        // Only the ML-DSA parameter sets nextgsim-crypto implements. The
        // Falcon512 / SphincsSha256 assertions this replaced covered variants
        // with no implementation.
        assert_eq!(SignAlgorithm::None.to_string(), "none");
        assert_eq!(SignAlgorithm::Dilithium2.to_string(), "dilithium2");
        assert_eq!(SignAlgorithm::Dilithium3.to_string(), "dilithium3");
        assert_eq!(SignAlgorithm::Dilithium5.to_string(), "dilithium5");
    }

    #[test]
    fn test_hybrid_mode_display() {
        assert_eq!(HybridMode::ClassicalOnly.to_string(), "classical-only");
        assert_eq!(HybridMode::PqcOnly.to_string(), "pqc-only");
        assert_eq!(HybridMode::HybridParallel.to_string(), "hybrid-parallel");
    }

    #[test]
    fn test_pqc_config_default() {
        let config = PqcConfig::default();
        assert!(!config.enabled);
        assert_eq!(config.kem_algorithm, KemAlgorithm::None);
        assert_eq!(config.sign_algorithm, SignAlgorithm::None);
        assert_eq!(config.hybrid_mode, HybridMode::ClassicalOnly);
    }

    /// A full `pqc:` block body for embedding in a YAML fixture.
    fn pqc_yaml_block(kem: &str, sign: &str, hybrid: &str) -> String {
        format!(
            "  enabled: true\n  kem_algorithm: {kem}\n  \
             sign_algorithm: {sign}\n  hybrid_mode: {hybrid}\n"
        )
    }

    #[test]
    fn test_shipped_ue_yaml_parses_and_its_pqc_block_is_honoured() {
        // Two regressions in one, both about the same block.
        //
        // 1. The field is `pqc_config` while every shipped YAML writes `pqc:`,
        //    and nothing here sets deny_unknown_fields -- so the block was
        //    silently discarded and `enabled: true` did nothing at all.
        // 2. PqcConfig's fields were not individually #[serde(default)], so once
        //    the key was corrected the shipped file (which sets only `enabled`)
        //    stopped parsing outright: "missing field `kem_algorithm`".
        //
        // Parsing the REAL config/ue.yaml is what catches (2). A hand-rolled
        // fixture with all four fields present passes either way, which is
        // precisely how the second defect could have shipped behind a fix for
        // the first. The sibling test_ue_config_with_pqc builds UeConfig
        // struct-literally and so never exercises serde at all.
        let shipped = include_str!("../../config/ue.yaml");
        let config: UeConfig =
            serde_yaml::from_str(shipped).expect("the shipped config/ue.yaml must parse");

        // The shipped file sets enabled: false and omits the algorithm fields,
        // which must fall back to their defaults rather than failing.
        assert!(!config.pqc_config.enabled);
        assert_eq!(config.pqc_config.kem_algorithm, KemAlgorithm::None);
        assert_eq!(config.pqc_config.sign_algorithm, SignAlgorithm::None);
        assert_eq!(config.pqc_config.hybrid_mode, HybridMode::ClassicalOnly);
    }

    #[test]
    fn test_ue_config_pqc_yaml_key_reaches_the_field() {
        // The `pqc:` key must actually populate pqc_config. Uses the shipped
        // file as the base with the PQC block overridden, so the assertion is
        // about the real document shape.
        // Strip the shipped `pqc:` block (its body is the indented lines that
        // follow it) and substitute a fully-populated one. Appending a second
        // `pqc:` key would be a duplicate-key parse error, not an override.
        let shipped = include_str!("../../config/ue.yaml");
        let without_pqc: String = {
            let mut out = String::new();
            let mut skipping = false;
            for line in shipped.lines() {
                if line.trim_start().starts_with("pqc:") {
                    skipping = true;
                    continue;
                }
                // The block ends at the next line that is neither indented nor
                // blank nor a comment.
                if skipping {
                    let is_body = line.starts_with(' ') || line.trim().is_empty();
                    if is_body {
                        continue;
                    }
                    skipping = false;
                }
                out.push_str(line);
                out.push('\n');
            }
            out
        };
        assert!(
            !without_pqc.contains("pqc:"),
            "the shipped pqc block must have been stripped"
        );
        let overridden = format!(
            "{without_pqc}\npqc:\n{}",
            pqc_yaml_block("Kyber768", "Dilithium3", "HybridParallel")
        );

        let config: UeConfig = serde_yaml::from_str(&overridden).expect("UE config must parse");
        assert!(
            config.pqc_config.enabled,
            "the `pqc:` YAML key must populate pqc_config, not be dropped"
        );
        assert_eq!(config.pqc_config.kem_algorithm, KemAlgorithm::Kyber768);
        assert_eq!(config.pqc_config.sign_algorithm, SignAlgorithm::Dilithium3);
        assert_eq!(config.pqc_config.hybrid_mode, HybridMode::HybridParallel);
    }

    #[test]
    fn test_pqc_algorithms_are_limited_to_implemented_ones() {
        // The enums used to offer Ntru, Saber, Falcon512, Falcon1024 and
        // SphincsSha256, none of which nextgsim-crypto implements: selecting one
        // silently produced no PQC. They must not deserialize.
        for bad in ["Ntru", "Saber"] {
            let yaml = pqc_yaml_block(bad, "Dilithium3", "HybridParallel");
            assert!(
                serde_yaml::from_str::<PqcConfig>(&yaml).is_err(),
                "KEM {bad} must not be selectable: it has no implementation"
            );
        }
        for bad in ["Falcon512", "Falcon1024", "SphincsSha256"] {
            let yaml = pqc_yaml_block("Kyber768", bad, "HybridParallel");
            assert!(
                serde_yaml::from_str::<PqcConfig>(&yaml).is_err(),
                "signature {bad} must not be selectable: it has no implementation"
            );
        }
        // The implemented ones must still parse.
        for good in ["Kyber512", "Kyber768", "Kyber1024"] {
            let yaml = pqc_yaml_block(good, "Dilithium3", "HybridParallel");
            serde_yaml::from_str::<PqcConfig>(&yaml)
                .unwrap_or_else(|e| panic!("KEM {good} must parse: {e}"));
        }
        for good in ["Dilithium2", "Dilithium3", "Dilithium5"] {
            let yaml = pqc_yaml_block("Kyber768", good, "HybridParallel");
            serde_yaml::from_str::<PqcConfig>(&yaml)
                .unwrap_or_else(|e| panic!("signature {good} must parse: {e}"));
        }
    }

    #[test]
    fn test_pqc_config_new() {
        let config = PqcConfig::new(
            KemAlgorithm::Kyber768,
            SignAlgorithm::Dilithium3,
            HybridMode::HybridParallel,
        );
        assert!(config.enabled);
        assert_eq!(config.kem_algorithm, KemAlgorithm::Kyber768);
        assert_eq!(config.sign_algorithm, SignAlgorithm::Dilithium3);
        assert_eq!(config.hybrid_mode, HybridMode::HybridParallel);
    }

    #[test]
    fn test_pqc_config_new_no_algorithms() {
        let config = PqcConfig::new(
            KemAlgorithm::None,
            SignAlgorithm::None,
            HybridMode::ClassicalOnly,
        );
        assert!(!config.enabled);
    }

    #[test]
    fn test_gnb_config_with_pqc() {
        let config = GnbConfig {
            nci: 16,
            gnb_id_length: 24,
            plmn: Plmn::new(310, 410, true),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            ngap_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_ip: IpAddr::V4(Ipv4Addr::LOCALHOST),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            pqc_config: PqcConfig::new(
                KemAlgorithm::Kyber512,
                SignAlgorithm::Dilithium2,
                HybridMode::HybridParallel,
            ),
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        };
        assert!(config.pqc_config.enabled);
        assert_eq!(config.pqc_config.kem_algorithm, KemAlgorithm::Kyber512);
    }

    #[test]
    fn test_ue_config_with_pqc() {
        let config = UeConfig {
            supi: None,
            protection_scheme: 0,
            home_network_public_key_id: 0,
            home_network_public_key: Vec::new(),
            routing_indicator: None,
            hplmn: Plmn::default(),
            key: [0u8; 16],
            op: [0u8; 16],
            op_type: OpType::default(),
            imei: None,
            imei_sv: None,
            supported_algs: SupportedAlgs::default(),
            gnb_search_list: Vec::new(),
            sim_position: SimPosition::default(),
            sim_movement: None,
            sim_route: None,
            sim_truth_log: None,
            sessions: Vec::new(),
            configured_nssai: NetworkSlice::new(),
            tun_name: None,
            ursp_evaluation: false,
            reestablish_configured_sessions: true,
            ursp_os_app_id: None,
            ursp_os_id: None,
            plmn_user_preferred: Vec::new(),
            plmn_operator_preferred: Vec::new(),
            plmn_hp_search_interval_secs: None,
            racs_store_assigned_id: default_racs_store_assigned_id(),
            slice_groups: false,
            require_broadcast_sib1: false,
            eutra_neighbours: Vec::new(),
            eutra_b1_threshold_dbm: default_eutra_b1_threshold_dbm(),
            conditional_handover: false,
            high_priority_access: false,
            access_identities: Vec::new(),
            rlc_am_psis: Vec::new(),
            state_file: None,
            pqc_config: PqcConfig::new(
                KemAlgorithm::Kyber1024,
                SignAlgorithm::Dilithium5,
                HybridMode::HybridConcatenate,
            ),
            redcap: false,
            snpn_config: None,
            prose_enabled: false,
            ursp_rules: vec![],
            ..Default::default()
        };
        assert!(config.pqc_config.enabled);
        assert_eq!(config.pqc_config.kem_algorithm, KemAlgorithm::Kyber1024);
        assert_eq!(config.pqc_config.sign_algorithm, SignAlgorithm::Dilithium5);
    }

    /// #419: one configuration per MINT subscription. The secondary has its
    /// SUPI and names itself, and keeps everything else; a configuration that
    /// already is one subscription's, or one without MINT, is just itself.
    #[test]
    fn mint_subscriptions_get_a_configuration_each() {
        let mut config = UeConfig {
            supi: Some(Supi::imsi("999700000000001".to_string())),
            mint_config: Some(MintConfig {
                enabled: true,
                secondary_supis: vec!["999700000000002".to_string()],
                active_subscription: 0,
                simultaneous_registration: true,
                dnn_subscription_map: vec![DnnSubscription {
                    dnn: "enterprise".to_string(),
                    subscription_index: 1,
                }],
                disaster_roaming: true,
                disaster_plmn: Some(Plmn::new(1, 1, false)),
            }),
            uav_config: Some(UavConfig {
                is_aerial_ue: true,
                uav_id: Some("uav-1".to_string()),
                max_altitude_meters: 120.0,
                remote_id_enabled: true,
                uuaa_payload_hex: None,
            }),
            ..UeConfig::default()
        };
        let subs = config.subscription_configs();
        assert_eq!(subs.len(), 2);
        assert_eq!(subs[0].subscription_index(), 0);
        assert_eq!(subs[0].supi, config.supi);
        assert_eq!(subs[1].subscription_index(), 1);
        assert_eq!(
            subs[1].supi.as_ref().map(ToString::to_string).as_deref(),
            Some("imsi-999700000000002")
        );
        assert_eq!(subs[1].hplmn.mcc, config.hplmn.mcc);
        assert_eq!(subs[1].subscription_configs().len(), 1, "already one");
        assert!(
            subs[1].uav_config.is_none(),
            "the UAV identity is the primary's"
        );

        // Without simultaneous registration only the primary registers
        config
            .mint_config
            .as_mut()
            .unwrap()
            .simultaneous_registration = false;
        assert_eq!(config.subscription_configs().len(), 1);
        config
            .mint_config
            .as_mut()
            .unwrap()
            .simultaneous_registration = true;
        config.mint_config.as_mut().unwrap().enabled = false;
        assert_eq!(config.subscription_configs().len(), 1);
        assert_eq!(UeConfig::default().subscription_configs().len(), 1);
    }

    #[test]
    fn test_mint_dnn_subscription_routing() {
        // MINT (Rel-18, TS 23.761): a DNN in the map routes to its subscription
        // index; unmapped DNNs and None default to the primary subscription.
        let mint = MintConfig {
            enabled: true,
            secondary_supis: vec!["999700000000002".to_string()],
            active_subscription: 0,
            simultaneous_registration: true,
            dnn_subscription_map: vec![DnnSubscription {
                dnn: "enterprise".to_string(),
                subscription_index: 1,
            }],
            disaster_roaming: true,
            disaster_plmn: None,
        };

        assert_eq!(mint.subscription_for_dnn(Some("enterprise")), 1);
        // Case-insensitive match
        assert_eq!(mint.subscription_for_dnn(Some("ENTERPRISE")), 1);
        // Unmapped / absent DNN → primary
        assert_eq!(mint.subscription_for_dnn(Some("internet")), 0);
        assert_eq!(mint.subscription_for_dnn(None), 0);

        // supi_for_index: 0 = primary, 1 = first secondary, out-of-range = None
        assert_eq!(
            mint.supi_for_index("999700000000001", 0).as_deref(),
            Some("999700000000001")
        );
        assert_eq!(
            mint.supi_for_index("999700000000001", 1).as_deref(),
            Some("999700000000002")
        );
        assert_eq!(mint.supi_for_index("999700000000001", 2), None);
    }

    /// #451 S0: the d442s drone UEs fly the plan's §5 route, are the n2ho UE in
    /// everything else, and log their ground truth.
    ///
    /// - A 30 s hover at (35,-30,40), then 2.5 m/s (P1) or 1.5 m/s (P2).
    /// - The point equidistant from gnb-west (0,0,0) and gnb-east (120,0,0) is
    ///   crossed at t_c = 44.25 s (P1) or 53.74 s (P2) after start-up.
    /// - The flight ends at (85,0,40).
    ///
    /// Positions are whole metres, so the crossing is checked 1 s either side.
    #[test]
    fn the_d442s_drone_configs_fly_the_plan_route_451() {
        use serde_yaml::Value;
        use std::time::Duration;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        let read = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).unwrap();
        let dist = |p: SimPosition, gx: f64| {
            let (x, y, z) = (f64::from(p.x) - gx, f64::from(p.y), f64::from(p.z));
            (x * x + y * y + z * z).sqrt()
        };
        // d_west - d_east: negative while west is nearer.
        let lead = |p: SimPosition| dist(p, 0.0) - dist(p, 120.0);
        let at = |cfg: &UeConfig, secs: f64| cfg.sim_position_at(Duration::from_secs_f64(secs));
        let motionless = |mut v: Value| {
            let m = v.as_mapping_mut().unwrap();
            for key in ["sim_position", "sim_movement", "sim_route", "sim_truth_log"] {
                m.remove(key);
            }
            v
        };
        let base: Value = serde_yaml::from_str(&read("ue-n2ho.yaml")).unwrap();
        for (file, speed, t_c) in [
            ("demo-d442s/ue-drone.yaml", 2.5, 44.25),
            ("demo-d442s/ue-drone-slow.yaml", 1.5, 53.74),
        ] {
            let text = read(file);
            let cfg: UeConfig = serde_yaml::from_str(&text).unwrap();
            let route = cfg.sim_route.as_ref().expect(file);
            route.validate().unwrap();
            assert_eq!(
                (route.speed_mps, route.start_after_secs),
                (speed, 30.0),
                "{file}"
            );
            assert_eq!(
                cfg.sim_truth_log.as_deref(),
                Some("/tmp/d442s-truth.jsonl"),
                "{file}"
            );
            let hover = SimPosition {
                x: 35,
                y: -30,
                z: 40,
            };
            assert_eq!((at(&cfg, 0.0), at(&cfg, 29.9)), (hover, hover), "{file}");
            assert!(lead(at(&cfg, t_c - 1.0)) < 0.0, "{file}: west still nearer");
            assert!(lead(at(&cfg, t_c + 1.0)) > 0.0, "{file}: east nearer");
            assert_eq!(
                at(&cfg, 200.0),
                SimPosition { x: 85, y: 0, z: 40 },
                "{file}"
            );
            assert_eq!(
                motionless(serde_yaml::from_str(&text).unwrap()),
                motionless(base.clone()),
                "{file} differs from ue-n2ho.yaml only in its motion and truth log"
            );
        }
    }

    // ---- nextgsim#484 S484-1: demo D446B's config ----

    const D446B_GNB: &str = r#"
agents:
  - { id: fair-1, kind: fair-share, cell: 16, mar_bw_dl: "1 Mbps" }
  - { id: premium-1, kind: premium-qos, cell: 16, mar_bw_dl: "100 Mbps" }
policy_authorization:
  pcf_uri: http://pcf.nextgcore:7777
  ue_ipv4: 10.45.0.2
  flow_description: permit out 17 from 10.45.0.1 to 10.45.0.2
  notif_uri: http://10.100.200.11:9/npcf-af
"#;

    fn d446b_part() -> GnbConfig {
        let base = serde_yaml::to_value(GnbConfig::default()).unwrap();
        let mut map = base.as_mapping().unwrap().clone();
        let part: serde_yaml::Value = serde_yaml::from_str(D446B_GNB).unwrap();
        for (k, v) in part.as_mapping().unwrap() {
            map.insert(k.clone(), v.clone());
        }
        serde_yaml::from_value(serde_yaml::Value::Mapping(map)).unwrap()
    }

    #[test]
    fn the_d446b_agents_and_policy_authorization_parse_484() {
        let c = d446b_part();
        assert_eq!(c.agents[0].kind, AgentRuleKind::FairShare);
        assert_eq!(c.agents[0].mar_bw_dl.as_deref(), Some("1 Mbps"));
        assert_eq!(c.agents[0].priority(), 8);
        assert_eq!(c.agents[1].kind, AgentRuleKind::PremiumQos);
        assert_eq!(c.agents[1].priority(), 5);
        let pa = c.policy_authorization.as_ref().unwrap();
        assert_eq!(pa.ue_ipv4, Ipv4Addr::new(10, 45, 0, 2));
        assert_eq!(pa.pcf_uri, "http://pcf.nextgcore:7777");
        // And back: the same config after a round trip.
        let again: GnbConfig = serde_yaml::from_str(&c.to_yaml().unwrap()).unwrap();
        assert_eq!(again.agents, c.agents);
        assert_eq!(again.policy_authorization, c.policy_authorization);
    }

    /// A config without D446B writes neither key, so its YAML is as before.
    #[test]
    fn a_config_without_d446b_serialises_as_before_484() {
        let yaml = GnbConfig::default().to_yaml().unwrap();
        assert!(!yaml.contains("policy_authorization"), "{yaml}");
        let lb = AgentRuleConfig {
            id: "lb-1".into(),
            kind: AgentRuleKind::LoadBalancing,
            cell: 16,
            priority: None,
            load_threshold_ues: 1,
            grace_s: 20,
            handback_hold_s: 60,
            peers: vec![],
            mar_bw_dl: None,
        };
        let yaml = serde_yaml::to_string(&lb).unwrap();
        assert!(!yaml.contains("mar_bw_dl"), "{yaml}");
        assert_eq!(serde_yaml::from_str::<AgentRuleConfig>(&yaml).unwrap(), lb);
    }

    #[test]
    fn the_policy_authorization_block_refuses_unknown_and_bad_fields_484() {
        let ok = "pcf_uri: x\nue_ipv4: 10.45.0.2\nflow_description: f\nnotif_uri: n\n";
        assert!(serde_yaml::from_str::<PolicyAuthorizationConfig>(ok).is_ok());
        let unknown = format!("{ok}oauth2: true\n");
        let e = serde_yaml::from_str::<PolicyAuthorizationConfig>(&unknown).unwrap_err();
        assert!(e.to_string().contains("unknown field `oauth2`"), "{e}");
        let bad_ip = ok.replace("10.45.0.2", "10.45.0");
        assert!(serde_yaml::from_str::<PolicyAuthorizationConfig>(&bad_ip).is_err());
        let missing = ok.replace("notif_uri: n\n", "");
        let e = serde_yaml::from_str::<PolicyAuthorizationConfig>(&missing).unwrap_err();
        assert!(e.to_string().contains("notif_uri"), "{e}");
        let kind = "id: a\nkind: fairshare\ncell: 1\n";
        assert!(serde_yaml::from_str::<AgentRuleConfig>(kind).is_err());
    }

    #[test]
    fn a_bit_rate_is_read_as_ts_29_571_writes_it_484() {
        for (rate, bps) in [
            ("1 Mbps", 1_000_000),
            ("1.5 Mbps", 1_500_000),
            ("100 Kbps", 100_000),
            ("2 Gbps", 2_000_000_000),
            ("1 Tbps", 1_000_000_000_000),
            ("64 bps", 64),
            ("0.25 Kbps", 250),
            ("18446744073709551615 bps", u64::MAX),
        ] {
            assert_eq!(bit_rate_bps(rate), Ok(bps), "{rate}");
        }
        for rate in [
            "0 bps",
            "0.0 Mbps",
            "fast",
            "1Mbps",
            "1 mbps",
            "1  Mbps",
            "1. Mbps",
            ".5 Mbps",
            "-1 Mbps",
            "1 Mbps ",
            "18446744073709551616 bps",
            "20000000 Tbps",
            "",
        ] {
            assert!(bit_rate_bps(rate).is_err(), "{rate:?} accepted");
        }
    }

    // ---- nextgsim#485 S485-1: demo D446C's config ----

    const D446C: &str = r#"
nrf_uri: https://nrf.nextgcore:7777
nrf_ca_cert: /etc/nextgsim/tls/ca.crt
agents:
  - id: agent-a
    nf_instance_id: 0446c000-0000-4000-8000-00000000000a
    behaviour: client-credentials
    cca_key_file: /run/agents/a.key
    client_cert: /tls/a/tls.crt
    client_key: /tls/a/tls.key
  - id: agent-c
    nf_instance_id: 0446c000-0000-4000-8000-00000000000c
    behaviour: forged-bearer
"#;

    #[test]
    fn the_agent_oauth_block_parses_with_its_defaults_485() {
        let c: AgentOauthConfig = serde_yaml::from_str(D446C).unwrap();
        c.validate().unwrap();
        assert_eq!(
            (c.discovery_timeout_s, c.trust_timeout_s, c.retry_interval_s),
            (120, 120, 3)
        );
        assert_eq!(c.agents[1].behaviour, OauthAgentBehaviour::ForgedBearer);
        let again: AgentOauthConfig =
            serde_yaml::from_str(&serde_yaml::to_string(&c).unwrap()).unwrap();
        assert_eq!(again, c);
        assert!(serde_yaml::from_str::<AgentOauthConfig>(&format!("{D446C}token: x\n")).is_err());
        let yaml = GnbConfig::default().to_yaml().unwrap();
        assert!(!yaml.contains("agent_oauth"), "{yaml}");
    }

    #[test]
    fn a_bad_agent_oauth_block_is_refused_by_field_485() {
        let long = "a".repeat(33);
        let long = format!("id: {long}");
        for (from, to, want) in [
            ("https://nrf", "http://nrf", "nrf_uri"),
            ("https://nrf.nextgcore:7777", "https://", "nrf_uri"),
            (
                "nrf_ca_cert",
                "discovery_timeout_s: 0\nnrf_ca_cert",
                "1..=600",
            ),
            (
                "nrf_ca_cert",
                "trust_timeout_s: 601\nnrf_ca_cert",
                "0..=600",
            ),
            ("nrf_ca_cert", "retry_interval_s: 0\nnrf_ca_cert", "1..=60"),
            ("id: agent-a", "id: \"agent a\"", "agents[0].id"),
            ("id: agent-a", long.as_str(), "agents[0].id"),
            ("id: agent-c", "id: agent-a", "there twice"),
            (
                "00000000000c",
                "00000000000C",
                "agents[agent-c].nf_instance_id",
            ),
            ("00000000000c", "00000000000a", "nf_instance_id of agent-a"),
            (
                "    cca_key_file: /run/agents/a.key\n",
                "",
                "agents[agent-a].cca_key_file is required",
            ),
            (
                "    client_key: /tls/a/tls.key\n",
                "",
                "agents[agent-a].client_key is required",
            ),
            (
                "behaviour: forged-bearer",
                "behaviour: forged-bearer\n    client_cert: /x",
                "agents[agent-c].client_cert",
            ),
        ] {
            assert!(D446C.contains(from), "{from}");
            let c: AgentOauthConfig = serde_yaml::from_str(&D446C.replacen(from, to, 1)).unwrap();
            let e = c.validate().unwrap_err();
            assert!(e.contains(want), "{to:?}: {e}");
        }
        let mut c: AgentOauthConfig = serde_yaml::from_str(D446C).unwrap();
        let mut twin = c.agents[0].clone();
        twin.id = "agent-b".into();
        twin.nf_instance_id = twin.nf_instance_id.replace("0000a", "0000b");
        c.agents.push(twin);
        let e = c.validate().unwrap_err();
        assert!(e.contains("cca_key_file of agent-a"), "{e}");
        c.agents.retain(|a| a.id == "agent-c");
        let e = c.validate().unwrap_err();
        assert!(e.contains("no client-credentials agent"), "{e}");
    }

    /// Every YAML document in `dir` and its sub-directories, with its path.
    fn shipped_documents(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                shipped_documents(&path, out);
            } else if path.extension().is_some_and(|e| e == "yaml") {
                let text = std::fs::read_to_string(&path).unwrap();
                out.push((path.display().to_string(), text));
            }
        }
    }

    /// #923: AS security is on when a file does not name it, and every shipped
    /// gNB and UE file says so itself.
    #[test]
    fn as_security_is_on_by_default_and_in_every_shipped_file_923() {
        assert!(GnbConfig::default().as_security_enabled);
        assert!(UeConfig::default().as_security_enabled);

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut documents = Vec::new();
        for dir in ["config", "docker/exit-gate"] {
            shipped_documents(&root.join(dir), &mut documents);
        }
        let map = std::fs::read_to_string(root.join("k8s/configmap.yaml")).unwrap();
        let map: serde_yaml::Value = serde_yaml::from_str(&map).unwrap();
        for file in ["gnb.yaml", "ue.yaml"] {
            let text = map["data"][file].as_str().unwrap().to_string();
            documents.push((format!("k8s/configmap.yaml {file}"), text));
        }

        let (mut gnbs, mut ues) = (0, 0);
        for (path, text) in documents {
            let value: serde_yaml::Value =
                serde_yaml::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
            // The LTE files configure other programs, which have no such switch,
            // and a scenario file only names some settings of its gNBs.
            let is_gnb = value.get("amf_configs").is_some();
            let is_ue = value.get("configured_nssai").is_some();
            if !is_gnb && !is_ue {
                continue;
            }
            assert_eq!(
                value.get("as_security_enabled"),
                Some(&serde_yaml::Value::Bool(true)),
                "{path}"
            );
            let line = "as_security_enabled: true";
            for (text, want) in [
                (text.clone(), true),
                (text.replace(line, ""), true),
                (text.replace(line, "as_security_enabled: false"), false),
            ] {
                let on = if is_gnb {
                    serde_yaml::from_str::<GnbConfig>(&text).map(|c| c.as_security_enabled)
                } else {
                    serde_yaml::from_str::<UeConfig>(&text).map(|c| c.as_security_enabled)
                };
                assert_eq!(on.map_err(|e| format!("{path}: {e}")), Ok(want), "{path}");
            }
            if is_gnb {
                gnbs += 1;
            } else {
                ues += 1;
            }
        }
        assert!(gnbs > 10 && ues > 10, "{gnbs} gNB and {ues} UE files read");
    }

    #[test]
    fn what_a_ue_asks_for_to_save_power_3632() {
        let read = |yaml: &str| {
            let config: PowerSavingConfig =
                serde_yaml::from_str(yaml).map_err(|e| e.to_string())?;
            config.validate().map(|()| config)
        };
        assert_eq!(read("{}"), Ok(PowerSavingConfig::default()));
        for right in [
            "{mico: true}",
            "{mico: true, strictly_periodic: true}",
            "{mico: true, active_time_secs: 1, periodic_timer_secs: 35712000}",
            "{edrx_cycle_ms: 2560}",
            "{edrx_cycle_ms: 10485760}",
        ] {
            assert!(read(right).is_ok(), "{right}");
        }
        for wrong in [
            "{active_time_secs: 10}",
            "{strictly_periodic: true}",
            "{mico: true, periodic_timer_secs: 60}",
            "{mico: true, active_time_secs: 0}",
            "{mico: true, active_time_secs: 35712001}",
            "{mico: true, active_time_secs: 10, periodic_timer_secs: 0}",
            "{edrx_cycle_ms: 0}",
            "{edrx_cycle_ms: 5000}",
            "{edrx_cycle_ms: 20971520}",
            "{edrx_cycle: 2560}",
        ] {
            assert!(read(wrong).is_err(), "{wrong}");
        }
    }
}
