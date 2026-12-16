//! TUN task implementation
//!
//! Manages TUN interface lifecycle and IP packet handling for PDU sessions.

use std::collections::HashMap;
use std::net::Ipv4Addr;

use tokio::sync::mpsc;
use tracing::{debug, error, info, trace, warn};

use nextgsim_common::OctetString;

use super::config::TunConfig;
use super::interface::{TunInterface, TunWriter};
use super::packet::{is_valid_ip_packet, IpPacket};
use super::routing::{self, SessionRoute};

/// The `<prefix><N>` interface indices in use in this process, across every UE
/// instance's TUN task (#419): a MINT subscription, like each `--num-ue` UE,
/// is its own instance with its own TUN task, and they share the host's
/// interface namespace. Before, every interface was named the bare prefix, so
/// a second one failed with EBUSY.
static TUN_INDICES: std::sync::Mutex<std::collections::BTreeSet<u32>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// The lowest free interface index, now in use.
fn allocate_tun_index() -> u32 {
    let mut used = TUN_INDICES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let index = (0..).find(|i| !used.contains(i)).unwrap_or(0);
    used.insert(index);
    index
}

/// The interface name for index `index`: `<prefix><index>` (#419). `tun_name`
/// is this prefix, so a config naming the interface in full (`uesimtun0`) gets
/// `uesimtun00` (#432).
fn interface_name(prefix: &str, index: u32) -> String {
    format!("{prefix}{index}")
}

/// Gives interface index `index` back.
fn release_tun_index(index: u32) {
    TUN_INDICES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&index);
}

/// TUN task configuration
#[derive(Debug, Clone)]
pub struct TunTaskConfig {
    /// Interface name prefix
    pub name_prefix: String,
    /// Default MTU
    pub mtu: u16,
    /// Whether each session interface gets its default route and source rule
    /// ([`routing`], #650). On unless the UE runs with `--no-routing-config`.
    pub configure_routing: bool,
}

impl Default for TunTaskConfig {
    fn default() -> Self {
        Self {
            name_prefix: "uesimtun".to_string(),
            mtu: 1400,
            configure_routing: true,
        }
    }
}

/// Messages for the TUN task
#[derive(Debug)]
pub enum TunMessage {
    /// Create a TUN interface for a PDU session
    CreateInterface {
        /// PDU session ID
        psi: i32,
        /// IPv4 address assigned to the session
        address: Ipv4Addr,
        /// Network mask
        netmask: Ipv4Addr,
    },
    /// Destroy a TUN interface
    DestroyInterface {
        /// PDU session ID
        psi: i32,
    },
    /// Write data to TUN interface (downlink)
    WriteData {
        /// PDU session ID
        psi: i32,
        /// IP packet data
        data: OctetString,
    },
}

/// Messages sent from TUN task to App task
#[derive(Debug, Clone)]
pub enum TunAppMessage {
    /// TUN interface created successfully
    InterfaceCreated {
        /// PDU session ID
        psi: i32,
        /// Interface name
        name: String,
    },
    /// TUN interface destroyed
    InterfaceDestroyed {
        /// PDU session ID
        psi: i32,
    },
    /// Uplink data from TUN interface
    UplinkData {
        /// PDU session ID
        psi: i32,
        /// IP packet data
        data: OctetString,
    },
    /// Error occurred
    Error {
        /// Error message
        message: String,
    },
}

/// TUN task for managing TUN interfaces and IP packet handling
///
/// This task:
/// - Creates/destroys TUN interfaces for PDU sessions
/// - Reads IP packets from TUN interfaces (uplink)
/// - Writes IP packets to TUN interfaces (downlink)
pub struct TunTask {
    /// Task configuration
    config: TunTaskConfig,
    /// Handle to send messages to App task
    app_tx: mpsc::Sender<TunAppMessage>,
    /// Active TUN interface writers indexed by PSI (readers are spawned as separate tasks)
    interfaces: HashMap<i32, TunWriter>,
    /// The reader task of each interface. Each holds the read half (and so the
    /// device) open, so destroying an interface must stop its reader: otherwise
    /// the device outlived the session, and re-creating it for the next session
    /// failed with EBUSY (nextgsim #272).
    readers: HashMap<i32, tokio::task::JoinHandle<()>>,
    /// Each interface's index in its `<prefix><N>` name (#419).
    indices: HashMap<i32, u32>,
    /// The route and rule programmed for each interface (#650), removed with it.
    routes: HashMap<i32, SessionRoute>,
}

impl TunTask {
    /// Create a new TUN task
    pub fn new(config: TunTaskConfig, app_tx: mpsc::Sender<TunAppMessage>) -> Self {
        Self {
            config,
            app_tx,
            interfaces: HashMap::new(),
            readers: HashMap::new(),
            indices: HashMap::new(),
            routes: HashMap::new(),
        }
    }

    /// Run the TUN task
    ///
    /// Processes messages and handles TUN interface I/O.
    pub async fn run(&mut self, mut rx: mpsc::Receiver<TunMessage>) {
        info!("TUN task started");

        loop {
            // Use tokio::select! to handle both messages and TUN reads
            tokio::select! {
                // Handle incoming messages
                msg = rx.recv() => {
                    match msg {
                        Some(tun_msg) => {
                            self.handle_message(tun_msg).await;
                        }
                        None => {
                            info!("TUN task channel closed");
                            break;
                        }
                    }
                }
            }
        }

        // Cleanup all interfaces
        self.cleanup().await;
        info!("TUN task stopped");
    }

    /// Handle a TUN message
    async fn handle_message(&mut self, msg: TunMessage) {
        match msg {
            TunMessage::CreateInterface {
                psi,
                address,
                netmask,
            } => {
                self.create_interface(psi, address, netmask).await;
            }
            TunMessage::DestroyInterface { psi } => {
                self.destroy_interface(psi).await;
            }
            TunMessage::WriteData { psi, data } => {
                self.write_data(psi, data.as_ref()).await;
            }
        }
    }

    /// Create a TUN interface for a PDU session
    async fn create_interface(&mut self, psi: i32, address: Ipv4Addr, netmask: Ipv4Addr) {
        // Check if interface already exists
        if self.interfaces.contains_key(&psi) {
            warn!("TUN interface for PSI {} already exists", psi);
            return;
        }

        let index = allocate_tun_index();
        let config = TunConfig::builder()
            .name_prefix(&self.config.name_prefix)
            .name(interface_name(&self.config.name_prefix, index))
            .address(address)
            .netmask(netmask)
            .mtu(self.config.mtu)
            .psi(psi as u8)
            .build();

        match TunInterface::create_and_configure(&config, psi).await {
            Ok(interface) => {
                let name = interface.name().to_string();
                // The allocated name, not the prefix (#432): the app logs it as
                // the interface to use.
                let created_name = name.clone();
                info!(
                    "Created TUN interface {} for PSI {} with address {}/{}",
                    name, psi, address, netmask
                );
                if self.config.configure_routing {
                    let what = format!("PSI {psi}");
                    if let Some(route) = program_session_route(&interface, &what, address).await {
                        self.routes.insert(psi, route);
                    }
                }

                // Split interface into reader and writer
                let (reader, writer) = interface.into_split();

                // Store the writer for downlink data
                self.interfaces.insert(psi, writer);
                self.indices.insert(psi, index);

                // Spawn reader task for uplink data
                let app_tx = self.app_tx.clone();
                let reader_task = tokio::spawn(async move {
                    info!("TUN reader started for interface {} (PSI {})", name, psi);

                    loop {
                        match reader.recv().await {
                            Ok(buf) if buf.is_empty() => {
                                // EOF - interface closed
                                info!("TUN interface {} closed (EOF)", name);
                                break;
                            }
                            Ok(buf) => {
                                // Validate and parse the packet
                                if let Some(packet) = IpPacket::parse(&buf) {
                                    trace!(
                                        "Read {:?} packet ({} bytes) from TUN interface for PSI {}",
                                        packet.version(),
                                        buf.len(),
                                        psi
                                    );

                                    // Send to App task for GTP encapsulation
                                    let data = OctetString::from(buf);
                                    if let Err(e) =
                                        app_tx.send(TunAppMessage::UplinkData { psi, data }).await
                                    {
                                        error!("Failed to send TUN data to App task: {}", e);
                                        break;
                                    }
                                } else {
                                    warn!("Invalid IP packet from TUN interface for PSI {}", psi);
                                }
                            }
                            Err(e) => {
                                error!("TUN read error for PSI {}: {}", psi, e);
                                let _ = app_tx
                                    .send(TunAppMessage::Error {
                                        message: format!("TUN read error: {e}"),
                                    })
                                    .await;
                                break;
                            }
                        }
                    }

                    info!("TUN reader stopped for interface {} (PSI {})", name, psi);
                });
                self.readers.insert(psi, reader_task);

                // Notify App task of session establishment
                let _ = self
                    .app_tx
                    .send(TunAppMessage::InterfaceCreated {
                        psi,
                        name: created_name,
                    })
                    .await;
            }
            Err(e) => {
                release_tun_index(index);
                error!("Failed to create TUN interface for PSI {}: {}", psi, e);
                let _ = self
                    .app_tx
                    .send(TunAppMessage::Error {
                        message: format!("Failed to create TUN interface: {e}"),
                    })
                    .await;
            }
        }
    }

    /// Destroy a TUN interface
    async fn destroy_interface(&mut self, psi: i32) {
        if let Some(index) = self.indices.remove(&psi) {
            release_tun_index(index);
        }
        // The rule first, while the interface still exists: the kernel drops the
        // route with the interface, but a rule stays until it is removed.
        if let Some(route) = self.routes.remove(&psi) {
            remove_session_route(route, &format!("PSI {psi}")).await;
        }
        if let Some(interface) = self.interfaces.remove(&psi) {
            // Stop the reader and wait for it, so its half of the device is
            // dropped and the device is closed before this returns.
            if let Some(reader_task) = self.readers.remove(&psi) {
                reader_task.abort();
                let _ = reader_task.await;
            }
            info!(
                "Destroyed TUN interface {} for PSI {}",
                interface.name(),
                psi
            );

            // Notify App task of session release
            let _ = self
                .app_tx
                .send(TunAppMessage::InterfaceDestroyed { psi })
                .await;
        } else {
            warn!("TUN interface for PSI {} not found", psi);
        }
    }

    /// Write data to a TUN interface (downlink)
    async fn write_data(&mut self, psi: i32, data: &[u8]) {
        let writer = match self.interfaces.get(&psi) {
            Some(w) => w,
            None => {
                warn!("TUN interface for PSI {} not found, dropping packet", psi);
                return;
            }
        };

        // Validate the IP packet
        if !is_valid_ip_packet(data) {
            warn!("Invalid IP packet for PSI {}, dropping", psi);
            return;
        }

        match writer.send(data).await {
            Ok(n) => {
                trace!("Wrote {} bytes to TUN interface for PSI {}", n, psi);
            }
            Err(e) => {
                error!("Failed to write to TUN interface for PSI {}: {}", psi, e);
                let _ = self
                    .app_tx
                    .send(TunAppMessage::Error {
                        message: format!("TUN write error: {e}"),
                    })
                    .await;
            }
        }
    }

    /// Cleanup all TUN interfaces
    async fn cleanup(&mut self) {
        let psis: Vec<i32> = self.interfaces.keys().copied().collect();
        for psi in psis {
            self.destroy_interface(psi).await;
        }
    }
}

/// Programs the session interface's default route and source rule
/// ([`routing`], #650) and returns what was programmed. `what` names the
/// session in the log ("PSI 1", "EBI 5"). A failure is logged with its
/// consequence and the session stays up: the interface still carries every
/// packet in a namespace that does not filter on the reverse path. Where
/// policy routing is unsupported (not Linux) that is logged at debug level
/// only: there is no `rp_filter` to warn about (#659).
///
/// The rtnetlink requests run on the blocking pool
/// ([`routing::install_off_runtime`], #659).
pub async fn program_session_route(
    interface: &TunInterface,
    what: &str,
    address: Ipv4Addr,
) -> Option<SessionRoute> {
    let name = interface.name();
    let programmed = match interface.if_index() {
        Ok(if_index) => {
            let route = SessionRoute { if_index, address };
            routing::install_off_runtime(route).await.map(|()| route)
        }
        Err(e) => Err(std::io::Error::other(e.to_string())),
    };
    match programmed {
        Ok(route) => {
            info!(
                "{}: packets from {} are routed through {} (rule to table {}, default route \
                 dev {})",
                what,
                address,
                name,
                route.table(),
                name
            );
            Some(route)
        }
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
            debug!(
                "{}: no default route and source rule for {}: {}",
                what, name, e
            );
            None
        }
        Err(e) => {
            warn!(
                "{}: no default route and source rule for {} ({}): {}. Where reverse-path \
                 filtering is on (net.ipv4.conf.*.rp_filter), the kernel drops downlink packets \
                 whose source this namespace has no other route to",
                what, name, address, e
            );
            None
        }
    }
}

/// Removes what [`program_session_route`] programmed, before the interface
/// goes: the kernel drops the route with the interface, but a rule stays until
/// it is removed. A failure is logged.
pub async fn remove_session_route(route: SessionRoute, what: &str) {
    if let Err(e) = routing::remove_off_runtime(route).await {
        warn!(
            "{}: could not remove the rule from {} to table {}: {}",
            what,
            route.address,
            route.table(),
            e
        );
    }
}

/// Spawn a TUN reader task for a specific interface
///
/// This function spawns a background task that continuously reads from
/// the TUN interface and sends packets to the App task.
///
/// # Arguments
/// * `interface` - The TUN interface to read from
/// * `app_tx` - Handle to send messages to the App task
///
/// # Returns
/// A join handle for the spawned task
pub fn spawn_tun_reader(
    interface: TunInterface,
    app_tx: mpsc::Sender<TunAppMessage>,
) -> tokio::task::JoinHandle<()> {
    let psi = interface.psi();
    let name = interface.name().to_string();

    tokio::spawn(async move {
        info!("TUN reader started for interface {} (PSI {})", name, psi);

        loop {
            match interface.recv().await {
                Ok(buf) if buf.is_empty() => {
                    // EOF - interface closed
                    info!("TUN interface {} closed (EOF)", name);
                    break;
                }
                Ok(buf) => {
                    // Validate and parse the packet
                    if let Some(packet) = IpPacket::parse(&buf) {
                        trace!(
                            "Read {:?} packet ({} bytes) from TUN interface for PSI {}",
                            packet.version(),
                            buf.len(),
                            psi
                        );

                        // Send to App task for GTP encapsulation
                        let data = OctetString::from(buf);
                        if let Err(e) = app_tx.send(TunAppMessage::UplinkData { psi, data }).await {
                            error!("Failed to send TUN data to App task: {}", e);
                            break;
                        }
                    } else {
                        warn!("Invalid IP packet from TUN interface for PSI {}", psi);
                    }
                }
                Err(e) => {
                    error!("TUN read error for PSI {}: {}", psi, e);
                    let _ = app_tx
                        .send(TunAppMessage::Error {
                            message: format!("TUN read error: {e}"),
                        })
                        .await;
                    break;
                }
            }
        }

        info!("TUN reader stopped for interface {} (PSI {})", name, psi);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tun_task_config_default() {
        let config = TunTaskConfig::default();
        assert_eq!(config.name_prefix, "uesimtun");
        assert_eq!(config.mtu, 1400);
        assert!(
            config.configure_routing,
            "a session interface gets its route and rule unless the UE is told not to (#650)"
        );
    }

    /// #432: `tun_name` is a prefix, so the first interface is `<tun_name>0`.
    #[test]
    fn the_first_interface_is_the_prefix_and_zero() {
        assert_eq!(interface_name("uesimtun", 0), "uesimtun0");
        assert_eq!(interface_name("uesimtun", 3), "uesimtun3");
    }

    /// #432: every shipped UE config sets `tun_name` to a PREFIX. A full name
    /// ending in a digit (`uesimtun0`) gave `uesimtun00`, so every consumer
    /// looking for `uesimtun0` missed the interface.
    #[test]
    fn every_shipped_tun_name_is_a_prefix() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut files = vec![
            root.join("k8s/configmap.yaml"),
            root.join("docker/exit-gate/ue.yaml"),
        ];
        let mut dirs = vec![root.join("config")];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).expect("config dir") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "yaml") {
                    files.push(path);
                }
            }
        }
        let mut seen = 0;
        for file in &files {
            let text = std::fs::read_to_string(file).expect("shipped config");
            for line in text.lines() {
                let Some(value) = line.trim().strip_prefix("tun_name:") else {
                    continue;
                };
                let value = value
                    .split('#')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_matches('"');
                if value.is_empty() || value == "null" || value == "~" {
                    continue;
                }
                seen += 1;
                assert!(
                    !value.ends_with(|c: char| c.is_ascii_digit()),
                    "{}: tun_name {value:?} is a prefix (<tun_name><N>), so it must not end \
                     in a digit; the first interface would be {}",
                    file.display(),
                    interface_name(value, 0)
                );
            }
        }
        assert!(
            seen > 0,
            "no shipped config sets tun_name; the test reads the wrong files"
        );
    }

    /// #419: interface names are unique in the process, across TUN tasks:
    /// the lowest free index, and a released one is reused.
    #[test]
    fn tun_indices_are_unique_and_reused() {
        let a = allocate_tun_index();
        let b = allocate_tun_index();
        assert_ne!(a, b);
        release_tun_index(a);
        // Other tests may allocate meanwhile; a released index comes back
        // before any higher one is handed out twice
        let again: Vec<u32> = (0..64).map(|_| allocate_tun_index()).collect();
        assert!(again.contains(&a), "the released index is reused");
        assert!(!again.contains(&b), "one in use is not");
        let mut sorted = again.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), again.len(), "no index twice");
        release_tun_index(b);
        for i in again {
            release_tun_index(i);
        }
    }

    #[test]
    fn test_tun_message_variants() {
        let create = TunMessage::CreateInterface {
            psi: 1,
            address: Ipv4Addr::new(10, 45, 0, 1),
            netmask: Ipv4Addr::new(255, 255, 255, 0),
        };
        assert!(matches!(create, TunMessage::CreateInterface { psi: 1, .. }));

        let destroy = TunMessage::DestroyInterface { psi: 1 };
        assert!(matches!(destroy, TunMessage::DestroyInterface { psi: 1 }));

        let write = TunMessage::WriteData {
            psi: 1,
            data: OctetString::from(vec![0x45, 0x00]),
        };
        assert!(matches!(write, TunMessage::WriteData { psi: 1, .. }));
    }

    #[tokio::test]
    async fn test_tun_task_creation() {
        let (tx, _rx) = mpsc::channel(10);
        let config = TunTaskConfig::default();

        let task = TunTask::new(config, tx);
        assert!(task.interfaces.is_empty());
    }
}
