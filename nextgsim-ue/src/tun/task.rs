//! TUN task implementation
//!
//! Manages TUN interface lifecycle and IP packet handling for PDU sessions.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr};
use std::time::Instant;

use tokio::sync::mpsc;
use tracing::{debug, error, info, trace, warn};

use nextgsim_common::OctetString;

use super::config::TunConfig;
use super::ethernet;
use super::interface::{TunError, TunInterface, TunWriter};
use super::ipv6::{Autoconfiguration, RouterAdvertisement};
use super::packet::{is_valid_ip_packet, IpPacket};
use super::routing::{self, Ipv6Address, SessionRoute};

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
        /// IPv4 address assigned to the session, if it has one
        address: Option<Ipv4Addr>,
        /// Network mask
        netmask: Ipv4Addr,
        /// The interface identifier of the network, for a session with IPv6 (#866)
        interface_id: Option<[u8; 8]>,
    },
    /// Create the TAP interface of an Ethernet PDU session (TS 23.501 §5.6.10.2)
    CreateTap {
        /// PDU session ID
        psi: i32,
        /// The Ethernet frame payload MTU of the network, if it sent one
        payload_mtu: Option<u16>,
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
        /// IP packet, or frame of an Ethernet session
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
    /// Uplink frame from the TAP interface of an Ethernet session
    UplinkFrame {
        /// PDU session ID
        psi: i32,
        /// The frame, without preamble and frame check sequence
        data: OctetString,
    },
    /// Error occurred
    Error {
        /// Error message
        message: String,
    },
}

impl TunAppMessage {
    /// The IP packet in this message. A frame is none: read as one, its destination
    /// address would be taken for an IP version.
    #[must_use]
    pub fn ip_packet(&self) -> Option<&[u8]> {
        match self {
            Self::UplinkData { data, .. } => Some(data.data()),
            _ => None,
        }
    }
}

/// What the interface of a session carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Link {
    Ip,
    Ethernet { payload_mtu: u16 },
}

impl Link {
    fn accepts(self, data: &[u8]) -> bool {
        match self {
            Self::Ip => is_valid_ip_packet(data),
            Self::Ethernet { payload_mtu } => ethernet::is_frame(data, payload_mtu),
        }
    }

    /// The message for what was read from the interface of `psi`, if it can be sent.
    fn uplink(self, psi: i32, data: Vec<u8>) -> Option<TunAppMessage> {
        let valid = match self {
            Self::Ip => IpPacket::parse(&data).is_some(),
            Self::Ethernet { .. } => self.accepts(&data),
        };
        let data = OctetString::from(data);
        valid.then_some(match self {
            Self::Ip => TunAppMessage::UplinkData { psi, data },
            Self::Ethernet { .. } => TunAppMessage::UplinkFrame { psi, data },
        })
    }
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
    /// What each interface carries.
    links: HashMap<i32, Link>,
    /// Each interface's index in its `<prefix><N>` name (#419).
    indices: HashMap<i32, u32>,
    /// The routes and rules programmed for each interface (#650), removed with it.
    routes: HashMap<i32, Vec<SessionRoute>>,
    /// The address autoconfiguration of each session with IPv6 (#866).
    ipv6: HashMap<i32, Autoconfiguration>,
}

impl TunTask {
    /// Create a new TUN task
    pub fn new(config: TunTaskConfig, app_tx: mpsc::Sender<TunAppMessage>) -> Self {
        Self {
            config,
            app_tx,
            interfaces: HashMap::new(),
            readers: HashMap::new(),
            links: HashMap::new(),
            indices: HashMap::new(),
            routes: HashMap::new(),
            ipv6: HashMap::new(),
        }
    }

    /// Run the TUN task
    ///
    /// Processes messages and handles TUN interface I/O.
    pub async fn run(&mut self, mut rx: mpsc::Receiver<TunMessage>) {
        info!("TUN task started");

        loop {
            let due = self.ipv6.values().filter_map(Autoconfiguration::due).min();
            // Use tokio::select! to handle both messages and TUN reads
            tokio::select! {
                () = async {
                    match due {
                        Some(at) => tokio::time::sleep_until(at.into()).await,
                        None => std::future::pending().await,
                    }
                } => self.solicit_routers().await,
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
                interface_id,
            } => {
                self.create_interface(psi, address, netmask, interface_id)
                    .await;
            }
            TunMessage::CreateTap { psi, payload_mtu } => self.create_tap(psi, payload_mtu).await,
            TunMessage::DestroyInterface { psi } => {
                self.destroy_interface(psi).await;
            }
            TunMessage::WriteData { psi, data } => {
                self.write_data(psi, data.as_ref()).await;
            }
        }
    }

    /// Create a TUN interface for a PDU session
    async fn create_interface(
        &mut self,
        psi: i32,
        address: Option<Ipv4Addr>,
        netmask: Ipv4Addr,
        interface_id: Option<[u8; 8]>,
    ) {
        let config = TunConfig {
            address,
            netmask: Some(netmask),
            ipv6: interface_id.is_some(),
            mtu: self.config.mtu,
            ..TunConfig::default()
        };
        self.open(psi, config, Link::Ip, interface_id).await;
    }

    /// Create the TAP interface of an Ethernet session. The network gives it no address.
    async fn create_tap(&mut self, psi: i32, network_mtu: Option<u16>) {
        let payload_mtu = ethernet::payload_mtu(network_mtu, self.config.mtu);
        info!(
            "PSI {}: Ethernet frame payload MTU {} (from the network: {:?})",
            psi, payload_mtu, network_mtu
        );
        let config = TunConfig {
            tap: true,
            mtu: payload_mtu,
            ..TunConfig::default()
        };
        self.open(psi, config, Link::Ethernet { payload_mtu }, None)
            .await;
    }

    /// Open the interface of `psi` under the next free name, and read from it.
    async fn open(
        &mut self,
        psi: i32,
        config: TunConfig,
        link: Link,
        interface_id: Option<[u8; 8]>,
    ) {
        // Check if interface already exists
        if self.interfaces.contains_key(&psi) {
            warn!("TUN interface for PSI {} already exists", psi);
            return;
        }

        let index = allocate_tun_index();
        let config = TunConfig {
            name_prefix: self.config.name_prefix.clone(),
            name: Some(interface_name(&self.config.name_prefix, index)),
            psi: Some(psi as u8),
            ..config
        };
        let address = config.address;

        match TunInterface::create_and_configure(&config, psi).await {
            Ok(interface) => {
                let name = interface.name().to_string();
                // The allocated name, not the prefix (#432): the app logs it as
                // the interface to use.
                let created_name = name.clone();
                match address {
                    Some(address) => info!(
                        "Created TUN interface {} for PSI {} with address {}/{}",
                        name,
                        psi,
                        address,
                        config.netmask.unwrap_or(Ipv4Addr::UNSPECIFIED)
                    ),
                    None if config.tap => {
                        info!("Created TAP interface {} for PSI {}", name, psi);
                    }
                    None => info!("Created TUN interface {} for PSI {}, IPv6 only", name, psi),
                }
                if let (true, Some(address)) = (self.config.configure_routing, address) {
                    let what = format!("PSI {psi}");
                    if let Some(route) = program_session_route(&interface, &what, address).await {
                        self.routes.entry(psi).or_default().push(route);
                    }
                }

                // Split interface into reader and writer
                let (reader, writer) = interface.into_split();

                // Store the writer for downlink data
                self.interfaces.insert(psi, writer);
                self.indices.insert(psi, index);
                self.links.insert(psi, link);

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
                                trace!("Read {} bytes from {} for PSI {}", buf.len(), name, psi);
                                let Some(uplink) = link.uplink(psi, buf) else {
                                    warn!(
                                        "Not a valid {:?} PDU from {} for PSI {}",
                                        link, name, psi
                                    );
                                    continue;
                                };
                                // Send to App task for GTP encapsulation
                                if let Err(e) = app_tx.send(uplink).await {
                                    error!("Failed to send TUN data to App task: {}", e);
                                    break;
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
                if let Some(interface_id) = interface_id {
                    self.start_ipv6(psi, &created_name, interface_id).await;
                }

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

    /// Sets the link-local address of a session with IPv6. The first Router Solicitation is
    /// due at once.
    async fn start_ipv6(&mut self, psi: i32, name: &str, interface_id: [u8; 8]) {
        if self.config.mtu < 1280 {
            warn!(
                "PSI {}: an MTU of {} is below the 1280 octets that IPv6 needs",
                psi, self.config.mtu
            );
        }
        #[cfg(target_os = "linux")]
        if let Err(e) = routing::take_ipv6_from_kernel(name) {
            // The kernel may then have a link-local address of its own beside ours.
            warn!("PSI {}: IPv6 settings of {} not changed: {}", psi, name, e);
        }
        let session = Autoconfiguration::new(interface_id, Instant::now());
        let address = Ipv6Address {
            address: session.link_local(),
            prefix_len: 64,
            valid: u32::MAX,
            preferred: u32::MAX,
        };
        self.set_ipv6_address(psi, name, address).await;
        self.ipv6.insert(psi, session);
    }

    async fn set_ipv6_address(&self, psi: i32, name: &str, address: Ipv6Address) -> bool {
        let Some(writer) = self.interfaces.get(&psi) else {
            return false;
        };
        match writer.set_ipv6_address(address).await {
            Ok(()) => {
                info!("PSI {}: {} has the address {}", psi, name, address.address);
                true
            }
            Err(e) => {
                warn!(
                    "PSI {}: cannot set the address {} of {}: {}",
                    psi, address.address, name, e
                );
                false
            }
        }
    }

    /// Sends the Router Solicitations that are due, over their sessions.
    async fn solicit_routers(&mut self) {
        let now = Instant::now();
        for (psi, session) in &mut self.ipv6 {
            if let Some(packet) = session.solicitation(now) {
                if session.sent == 4 {
                    warn!(
                        "PSI {}: no Router Advertisement yet, so no global address",
                        psi
                    );
                }
                debug!("PSI {}: Router Solicitation {}", psi, session.sent);
                let data = OctetString::from(packet);
                let _ = self
                    .app_tx
                    .send(TunAppMessage::UplinkData { psi: *psi, data })
                    .await;
            }
        }
    }

    /// Uses a Router Advertisement: an address in each prefix, and the default route.
    async fn on_router_advertisement(&mut self, psi: i32, packet: &[u8]) {
        let Some(advertisement) = RouterAdvertisement::parse(packet) else {
            warn!("PSI {}: Router Advertisement discarded: not valid", psi);
            return;
        };
        let Some(session) = self.ipv6.get_mut(&psi) else {
            return;
        };
        session.on_advertisement(&advertisement);
        let addresses: Vec<Ipv6Address> = advertisement
            .prefixes
            .iter()
            .map(|prefix| Ipv6Address {
                address: session.address(prefix),
                prefix_len: 128,
                valid: prefix.valid,
                preferred: prefix.preferred,
            })
            .collect();
        let Some(name) = self.interfaces.get(&psi).map(|w| w.name().to_string()) else {
            return;
        };
        for address in addresses {
            let set = self.set_ipv6_address(psi, &name, address).await;
            if !set || !advertisement.default_router || !self.config.configure_routing {
                continue;
            }
            let ip = IpAddr::from(address.address);
            let routes = self.routes.entry(psi).or_default();
            if routes.iter().any(|route| route.address == ip) {
                continue;
            }
            let route = self.interfaces.get(&psi).map(|w| w.session_route(ip));
            if let Some(route) = program_route(route, &format!("PSI {psi}"), &name, ip).await {
                routes.push(route);
            }
        }
        if !advertisement.default_router {
            // Its lifetime is 0: no default router any more (RFC 4861 §6.3.4).
            let routes = self.routes.entry(psi).or_default();
            let (ipv6, rest) = std::mem::take(routes)
                .into_iter()
                .partition(|route| route.address.is_ipv6());
            *routes = rest;
            remove_routes(ipv6, psi).await;
        }
    }

    /// Destroy a TUN interface
    async fn destroy_interface(&mut self, psi: i32) {
        if let Some(index) = self.indices.remove(&psi) {
            release_tun_index(index);
        }
        // The rule first, while the interface still exists: the kernel drops the
        // route with the interface, but a rule stays until it is removed.
        if let Some(routes) = self.routes.remove(&psi) {
            remove_routes(routes, psi).await;
        }
        self.ipv6.remove(&psi);
        self.links.remove(&psi);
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
        // For the UE's own autoconfiguration, not for the kernel (#866)
        if self.ipv6.contains_key(&psi) && RouterAdvertisement::is_one(data) {
            self.on_router_advertisement(psi, data).await;
            return;
        }
        let writer = match self.interfaces.get(&psi) {
            Some(w) => w,
            None => {
                warn!("TUN interface for PSI {} not found, dropping packet", psi);
                return;
            }
        };

        match self.links.get(&psi) {
            Some(link) if link.accepts(data) => {}
            // The network decides how many there are, so not a warning for each.
            Some(Link::Ethernet { payload_mtu }) => {
                debug!(
                    "PSI {}: {} octets are no frame with a payload of {} at most, dropping",
                    psi,
                    data.len(),
                    payload_mtu
                );
                return;
            }
            _ => {
                warn!("Invalid IP packet for PSI {}, dropping", psi);
                return;
            }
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

async fn remove_routes(routes: Vec<SessionRoute>, psi: i32) {
    for route in routes {
        remove_session_route(route, &format!("PSI {psi}")).await;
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
    let route = interface.if_index().map(|if_index| SessionRoute {
        if_index,
        if_name: name.to_string(),
        address: address.into(),
    });
    program_route(Some(route), what, name, address.into()).await
}

/// As [`program_session_route`], for the route of a session. `None` for `route`: the
/// interface is gone.
async fn program_route(
    route: Option<Result<SessionRoute, TunError>>,
    what: &str,
    name: &str,
    address: IpAddr,
) -> Option<SessionRoute> {
    let programmed = match route? {
        Ok(route) => routing::install_off_runtime(route.clone())
            .await
            .map(|()| route),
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
        Err(e) if address.is_ipv6() => {
            warn!(
                "{}: no default route and rules for {} ({}): {}. Its IPv6 packets are not \
                 routed through the session",
                what, name, address, e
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
    if let Err(e) = routing::remove_off_runtime(route.clone()).await {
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
            address: Some(Ipv4Addr::new(10, 45, 0, 1)),
            netmask: Ipv4Addr::new(255, 255, 255, 0),
            interface_id: None,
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

    /// Destination and source address, EtherType and `payload` octets.
    fn frame(destination: u8, payload: usize) -> Vec<u8> {
        let mut frame = vec![destination; 6];
        frame.extend([2, 0, 0, 0, 0, 1, 0x08, 0x00]);
        frame.resize(14 + payload, 0);
        frame
    }

    /// A frame is sent as it is and never read as an IP packet, though its first octet can
    /// look like an IP version; an IP session takes no frame.
    #[test]
    fn a_link_takes_what_it_carries_1024() {
        let ethernet = Link::Ethernet { payload_mtu: 100 };
        // 0x46: an IPv4 packet with a header of 24 octets
        let sent = frame(0x46, 100);
        let message = ethernet.uplink(5, sent.clone()).unwrap();
        assert_eq!(message.ip_packet(), None);
        let TunAppMessage::UplinkFrame { psi: 5, data } = message else {
            panic!("{message:?}");
        };
        assert_eq!(data.data(), sent);
        assert!(ethernet.accepts(&sent));
        for wrong in [frame(2, 101), vec![2; 13], vec![]] {
            assert!(!ethernet.accepts(&wrong));
            assert!(ethernet.uplink(5, wrong).is_none());
        }

        let mut packet = vec![0u8; 20];
        (packet[0], packet[3]) = (0x45, 20);
        let message = Link::Ip.uplink(5, packet.clone()).unwrap();
        assert!(matches!(message, TunAppMessage::UplinkData { psi: 5, .. }));
        assert_eq!(message.ip_packet(), Some(&packet[..]));
        assert!(Link::Ip.uplink(5, frame(2, 100)).is_none());
    }

    /// Without the right to make a TAP interface the session has none, and the message says
    /// why. Later frames for it are dropped.
    #[tokio::test]
    async fn a_tap_that_cannot_be_made_is_reported_1024() {
        let (tx, mut rx) = mpsc::channel(10);
        let config = TunTaskConfig {
            // Too long for an interface, so that this fails with every right too
            name_prefix: "a-name-that-is-too-long".to_string(),
            ..TunTaskConfig::default()
        };
        let mut task = TunTask::new(config, tx);
        task.create_tap(1, Some(1378)).await;
        let Some(TunAppMessage::Error { message }) = rx.recv().await else {
            panic!("no error");
        };
        assert!(message.contains("TAP interface"), "{message}");
        assert!(task.links.is_empty() && task.interfaces.is_empty() && task.indices.is_empty());
        task.write_data(1, &frame(2, 100)).await;
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn test_tun_task_creation() {
        let (tx, _rx) = mpsc::channel(10);
        let config = TunTaskConfig::default();

        let task = TunTask::new(config, tx);
        assert!(task.interfaces.is_empty());
    }
}
