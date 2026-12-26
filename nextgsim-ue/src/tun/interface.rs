//! TUN interface wrapper for async operations.
//!
//! This module provides the main TUN interface implementation using the `tun-rs` crate.

use std::io;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;

use thiserror::Error;
use tracing::{debug, info};
use tun_rs::{AbstractDevice, AsyncDevice, Configuration};

use super::config::TunConfig;
use super::routing::{self, Ipv6Address, SessionRoute};

/// Maximum buffer size for reading from TUN interface.
/// This should be larger than the MTU to accommodate any overhead.
const MAX_PACKET_SIZE: usize = 65535;

/// The error of a device that was not made. That of the system does not tell what is missing.
fn create_failed(config: &TunConfig, error: &str) -> TunError {
    const DEVICE: &str = "/dev/net/tun";
    let kind = if config.tap { "a TAP" } else { "a TUN" };
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(DEVICE);
    TunError::CreateFailed(match opened {
        _ if cfg!(not(target_os = "linux")) => error.to_string(),
        Err(e) => format!("{error}: cannot open {DEVICE} for {kind} interface: {e}"),
        Ok(_) => format!("{error}: {kind} interface needs CAP_NET_ADMIN and a free name"),
    })
}

/// Errors that can occur during TUN interface operations.
#[derive(Debug, Error)]
pub enum TunError {
    /// Failed to create TUN device.
    #[error("failed to create TUN device: {0}")]
    CreateFailed(String),

    /// Failed to configure TUN device.
    #[error("failed to configure TUN device: {0}")]
    ConfigureFailed(String),

    /// I/O error during read/write operations.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    /// Interface not configured with required parameters.
    #[error("interface not configured: {0}")]
    NotConfigured(String),

    /// Invalid packet data.
    #[error("invalid packet: {0}")]
    InvalidPacket(String),

    /// TUN device error.
    #[error("TUN device error: {0}")]
    Device(String),
}

impl From<tun_rs::Error> for TunError {
    fn from(e: tun_rs::Error) -> Self {
        TunError::Device(e.to_string())
    }
}

/// TUN interface wrapper providing async read/write operations.
///
/// This struct wraps the `tun-rs` async device and provides a higher-level
/// interface for reading and writing IP packets.
pub struct TunInterface {
    /// The underlying async TUN device.
    device: AsyncDevice,
    /// The allocated interface name.
    name: String,
    /// Configuration used to create this interface.
    config: TunConfig,
    /// Whether the interface has been configured with IP address.
    configured: bool,
    /// PDU Session Identifier associated with this interface.
    psi: i32,
}

impl TunInterface {
    /// Creates a new TUN interface with the given configuration.
    ///
    /// This allocates a new TUN device with a name based on the configuration's
    /// name prefix (e.g., "uesimtun0", "uesimtun1", etc.) or uses the specific
    /// name if provided.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The TUN device cannot be created (e.g., insufficient permissions)
    /// - The requested interface name is already in use
    ///
    /// # Example
    ///
    /// ```ignore
    /// let config = TunConfig::new("uesimtun");
    /// let tun = TunInterface::create(&config, 1).await?;
    /// println!("Created interface: {}", tun.name());
    /// ```
    pub async fn create(config: &TunConfig, psi: i32) -> Result<Self, TunError> {
        if config.tap && cfg!(not(target_os = "linux")) {
            return Err(TunError::CreateFailed(
                "an Ethernet PDU session needs a TAP interface, which this UE makes on Linux only"
                    .to_string(),
            ));
        }
        let mut tun_config = Configuration::default();

        // Set interface name
        if let Some(ref name) = config.name {
            tun_config.name(name.clone());
            debug!(name = %name, "Creating TUN interface with specific name");
        } else {
            // Use name prefix - tun-rs will append a number
            tun_config.name(config.name_prefix.clone());
            debug!(prefix = %config.name_prefix, "Creating TUN interface with prefix");
        }

        // Set MTU
        tun_config.mtu(config.mtu);

        // TUN is layer 3, TAP layer 2
        // Note: layer() is only available on Linux, Windows, and FreeBSD
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "freebsd"))]
        tun_config.layer(if config.tap {
            tun_rs::Layer::L2
        } else {
            tun_rs::Layer::L3
        });

        // Bring up the interface
        tun_config.up();

        // Create the device
        let device = tun_rs::create_as_async(&tun_config)
            .map_err(|e| create_failed(config, &e.to_string()))?;

        // Get the actual allocated name
        let name = device
            .name()
            .map_err(|e| TunError::CreateFailed(format!("failed to get interface name: {e}")))?;

        info!(name = %name, mtu = config.mtu, psi = psi, "TUN interface created");

        Ok(Self {
            device,
            name,
            config: config.clone(),
            configured: false,
            psi,
        })
    }

    /// Creates and configures a TUN interface with IP address.
    ///
    /// This is a convenience method that creates the interface and configures
    /// it with the IP address and netmask from the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if creation or configuration fails.
    pub async fn create_and_configure(config: &TunConfig, psi: i32) -> Result<Self, TunError> {
        let mut tun = Self::create(config, psi).await?;
        tun.configure().await?;
        Ok(tun)
    }

    /// Configures the TUN interface with IP address and netmask.
    ///
    /// This must be called after `create()` to assign an IP address to the
    /// interface. The address and netmask are taken from the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - No address is configured
    /// - The configuration fails (e.g., invalid address)
    pub async fn configure(&mut self) -> Result<(), TunError> {
        let netmask = self
            .config
            .netmask
            .unwrap_or(Ipv4Addr::new(255, 255, 255, 0));

        // Configure IP address using the tun-rs API
        match self.config.address {
            Some(address) => self
                .device
                .set_network_address(address, netmask, None::<Ipv4Addr>)
                .map_err(|e| {
                    TunError::ConfigureFailed(format!("failed to set network address: {e}"))
                })?,
            None if self.config.ipv6 || self.config.tap => {}
            None => return Err(TunError::NotConfigured("IP address not set".to_string())),
        }

        // Enable the interface
        self.device
            .enabled(true)
            .map_err(|e| TunError::ConfigureFailed(format!("failed to enable interface: {e}")))?;

        self.configured = true;
        info!(
            name = %self.name,
            address = ?self.config.address,
            netmask = %netmask,
            "TUN interface configured"
        );

        Ok(())
    }

    /// Replaces the interface's IPv4 address, keeping the interface (its name,
    /// its routes by device, and any reader) in place: what a UE needs when a
    /// re-established PDN connection brings a new address.
    ///
    /// # Errors
    ///
    /// Returns an error if the address cannot be set.
    pub fn set_ipv4_address(&self, address: Ipv4Addr, netmask: Ipv4Addr) -> Result<(), TunError> {
        self.device
            .set_network_address(address, netmask, None::<Ipv4Addr>)
            .map_err(|e| {
                TunError::ConfigureFailed(format!("failed to set network address: {e}"))
            })?;
        info!(name = %self.name, address = %address, "TUN interface re-addressed");
        Ok(())
    }

    /// Brings the interface up or down, keeping it (#365: a detached LTE UE has
    /// no PDN connection to carry, so its TUN goes down).
    ///
    /// # Errors
    ///
    /// Returns an error if the link state cannot be changed.
    pub fn set_up(&self, up: bool) -> Result<(), TunError> {
        self.device
            .enabled(up)
            .map_err(|e| TunError::ConfigureFailed(format!("failed to set the link state: {e}")))?;
        info!(name = %self.name, up, "TUN interface link state changed");
        Ok(())
    }

    /// Returns the name of the TUN interface.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the interface's index in its network namespace.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel does not know the interface.
    pub fn if_index(&self) -> Result<u32, TunError> {
        self.device
            .if_index()
            .map_err(|e| TunError::Device(format!("no interface index for {}: {e}", self.name)))
    }

    /// Returns the configuration used to create this interface.
    #[must_use]
    pub fn config(&self) -> &TunConfig {
        &self.config
    }

    /// Returns whether the interface has been configured with an IP address.
    #[must_use]
    pub fn is_configured(&self) -> bool {
        self.configured
    }

    /// Returns the PDU Session Identifier associated with this interface.
    #[must_use]
    pub fn psi(&self) -> i32 {
        self.psi
    }

    /// Reads an IP packet from the TUN interface.
    ///
    /// This method blocks until a packet is available or an error occurs.
    ///
    /// # Returns
    ///
    /// Returns the raw IP packet data (without any TUN header).
    ///
    /// # Errors
    ///
    /// Returns an error if the read operation fails.
    pub async fn recv(&self) -> Result<Vec<u8>, TunError> {
        let mut buf = vec![0u8; MAX_PACKET_SIZE];
        let n = self.device.recv(&mut buf).await?;
        buf.truncate(n);
        Ok(buf)
    }

    /// Reads an IP packet into the provided buffer.
    ///
    /// # Returns
    ///
    /// Returns the number of bytes read.
    ///
    /// # Errors
    ///
    /// Returns an error if the read operation fails.
    pub async fn recv_buf(&self, buf: &mut [u8]) -> Result<usize, TunError> {
        let n = self.device.recv(buf).await?;
        Ok(n)
    }

    /// Writes an IP packet to the TUN interface.
    ///
    /// The packet should be a complete IP packet (IPv4 or IPv6).
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The write operation fails
    /// - The packet is invalid
    pub async fn send(&self, packet: &[u8]) -> Result<usize, TunError> {
        if packet.is_empty() {
            return Err(TunError::InvalidPacket("empty packet".to_string()));
        }

        let n = self.device.send(packet).await?;
        Ok(n)
    }

    /// Writes all bytes of an IP packet to the TUN interface.
    ///
    /// # Errors
    ///
    /// Returns an error if the write operation fails.
    pub async fn write_all(&self, packet: &[u8]) -> Result<(), TunError> {
        if packet.is_empty() {
            return Err(TunError::InvalidPacket("empty packet".to_string()));
        }

        self.device.send(packet).await?;
        Ok(())
    }

    /// Splits the TUN interface into separate read and write halves.
    ///
    /// This allows concurrent reading and writing from different tasks.
    #[must_use]
    pub fn into_split(self) -> (TunReader, TunWriter) {
        let name = self.name.clone();
        let config = self.config.clone();
        let psi = self.psi;
        let device = Arc::new(self.device);

        (
            TunReader {
                device: Arc::clone(&device),
                name: name.clone(),
            },
            TunWriter {
                device,
                name,
                config,
                psi,
            },
        )
    }
}

/// Read half of a split TUN interface.
pub struct TunReader {
    device: Arc<AsyncDevice>,
    name: String,
}

impl TunReader {
    /// Reads an IP packet from the TUN interface.
    pub async fn recv(&self) -> Result<Vec<u8>, TunError> {
        let mut buf = vec![0u8; MAX_PACKET_SIZE];
        let n = self.device.recv(&mut buf).await?;
        buf.truncate(n);
        Ok(buf)
    }

    /// Returns the interface name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Write half of a split TUN interface.
pub struct TunWriter {
    device: Arc<AsyncDevice>,
    name: String,
    #[allow(dead_code)]
    config: TunConfig,
    psi: i32,
}

impl TunWriter {
    /// Writes an IP packet to the TUN interface.
    pub async fn send(&self, packet: &[u8]) -> Result<usize, TunError> {
        if packet.is_empty() {
            return Err(TunError::InvalidPacket("empty packet".to_string()));
        }

        let n = self.device.send(packet).await?;
        Ok(n)
    }

    /// Returns the interface name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the PSI associated with this interface.
    #[must_use]
    pub fn psi(&self) -> i32 {
        self.psi
    }

    /// Sets an IPv6 address, or its new lifetimes. Where that needs rtnetlink and there is
    /// none (not Linux), the address has no lifetime.
    ///
    /// # Errors
    ///
    /// The error of the kernel.
    pub async fn set_ipv6_address(&self, address: Ipv6Address) -> Result<(), TunError> {
        let if_index = self.device.if_index()?;
        match routing::set_ipv6_address_off_runtime(if_index, address).await {
            Err(e) if e.kind() == io::ErrorKind::Unsupported => Ok(self
                .device
                .add_address_v6(address.address.into(), address.prefix_len)?),
            other => Ok(other?),
        }
    }

    /// The route and rules for `address` through this interface.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel does not know the interface.
    pub fn session_route(&self, address: IpAddr) -> Result<SessionRoute, TunError> {
        Ok(SessionRoute {
            if_index: self.device.if_index()?,
            if_name: self.name.clone(),
            address,
        })
    }
}

/// Converts a netmask to prefix length (CIDR notation).
#[allow(dead_code)]
fn netmask_to_prefix_len(netmask: Ipv4Addr) -> u8 {
    let bits = u32::from(netmask);
    bits.count_ones() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_netmask_to_prefix_len() {
        assert_eq!(netmask_to_prefix_len(Ipv4Addr::new(255, 255, 255, 255)), 32);
        assert_eq!(netmask_to_prefix_len(Ipv4Addr::new(255, 255, 255, 0)), 24);
        assert_eq!(netmask_to_prefix_len(Ipv4Addr::new(255, 255, 0, 0)), 16);
        assert_eq!(netmask_to_prefix_len(Ipv4Addr::new(255, 0, 0, 0)), 8);
        assert_eq!(netmask_to_prefix_len(Ipv4Addr::new(0, 0, 0, 0)), 0);
    }

    #[test]
    fn test_tun_error_display() {
        let err = TunError::CreateFailed("permission denied".to_string());
        assert!(err.to_string().contains("permission denied"));

        let err = TunError::NotConfigured("IP address not set".to_string());
        assert!(err.to_string().contains("IP address not set"));
    }
}
