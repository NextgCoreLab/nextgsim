//! SCTP Server for accepting connections
//!
//! This module provides SCTP server functionality using `sctp-proto`.
//! It can accept multiple client connections and manage them.
//!
//! # Usage
//!
//! This server is designed for use in the AMF (or any SCTP server) to accept
//! connections from gNBs. Both nextgsim and nextgcore can use this implementation.

use bytes::Bytes;
use sctp_proto::{
    Association, AssociationHandle, DatagramEvent, Endpoint, EndpointConfig, Event, Payload,
    PayloadProtocolIdentifier, ServerConfig, Transmit, TransportConfig,
};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    io,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use thiserror::Error;
use tokio::{net::UdpSocket, sync::mpsc, time::timeout};
use tracing::{debug, info, trace, warn};

use crate::{ReceivedMessage, NGAP_PPID};

/// Server errors
#[derive(Debug, Error)]
pub enum ServerError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Server not running")]
    NotRunning,
    #[error("Association not found: {0}")]
    AssociationNotFound(u64),
    #[error("Send error: {0}")]
    SendError(String),
}

pub type Result<T> = std::result::Result<T, ServerError>;

/// Server configuration
#[derive(Debug, Clone)]
pub struct SctpServerConfig {
    /// Maximum number of inbound streams per association
    pub max_inbound_streams: u16,
    /// Maximum number of outbound streams per association
    pub max_outbound_streams: u16,
    /// Maximum message size
    pub max_message_size: u32,
    /// Receive buffer size
    pub receive_buffer_size: u32,
}

impl Default for SctpServerConfig {
    fn default() -> Self {
        Self {
            max_inbound_streams: 2,
            max_outbound_streams: 2,
            max_message_size: 65536,
            receive_buffer_size: 262144,
        }
    }
}

/// Events from the server
#[derive(Debug, Clone)]
pub enum ServerEvent {
    /// New association established
    NewAssociation {
        /// Association ID (internal handle)
        association_id: u64,
        /// Remote address
        remote_addr: SocketAddr,
    },
    /// Association closed
    AssociationClosed { association_id: u64, reason: String },
    /// Data received from an association
    DataReceived {
        association_id: u64,
        message: ReceivedMessage,
    },
}

/// Managed association state
struct ManagedAssociation {
    #[allow(dead_code)]
    handle: AssociationHandle,
    association: Association,
    remote_addr: SocketAddr,
    /// Every stream open on this association, whichever side opened it.
    /// `accept_stream()` hands a peer-opened stream over exactly once, so the
    /// ids must be kept to read the stream's later messages.
    streams: BTreeSet<u16>,
}

/// SCTP Server using sctp-proto
///
/// This server accepts SCTP connections and manages multiple associations.
/// It uses the same `sctp-proto` library as `SctpAssociation`, ensuring
/// wire compatibility between client and server.
pub struct SctpServer {
    /// UDP socket for SCTP-over-UDP
    socket: Arc<UdpSocket>,
    /// Local bind address
    local_addr: SocketAddr,
    /// SCTP endpoint
    endpoint: Endpoint,
    /// Active associations by their handle
    associations: HashMap<AssociationHandle, ManagedAssociation>,
    /// Packets of the associations that wait to be sent. Kept here, so that the last packet
    /// of an association that has ended still goes out.
    pending_transmits: VecDeque<Transmit>,
    /// Map from remote address to handle (for lookups)
    addr_to_handle: HashMap<SocketAddr, AssociationHandle>,
    /// Next association ID (for external use)
    next_association_id: u64,
    /// Handle to external ID mapping
    handle_to_id: HashMap<AssociationHandle, u64>,
    /// ID to handle mapping
    id_to_handle: HashMap<u64, AssociationHandle>,
    /// Configuration
    config: SctpServerConfig,
    /// Event sender
    event_tx: Option<mpsc::UnboundedSender<ServerEvent>>,
    /// Running flag
    running: bool,
}

impl SctpServer {
    /// Create a new SCTP server bound to the given address
    pub async fn bind(addr: SocketAddr, config: SctpServerConfig) -> Result<Self> {
        let socket = UdpSocket::bind(addr).await?;
        let local_addr = socket.local_addr()?;

        info!(
            "SCTP server listening on {} (sctp-proto over UDP)",
            local_addr
        );

        // Create endpoint config
        let endpoint_config = EndpointConfig::new();

        // Create server config with transport settings
        let transport_config = TransportConfig::default()
            .with_max_num_inbound_streams(config.max_inbound_streams)
            .with_max_num_outbound_streams(config.max_outbound_streams)
            .with_max_message_size(config.max_message_size)
            .with_max_receive_buffer_size(config.receive_buffer_size);

        let mut server_config = ServerConfig::new();
        server_config.transport = Arc::new(transport_config);

        let endpoint = Endpoint::new(Arc::new(endpoint_config), Some(Arc::new(server_config)));

        Ok(Self {
            socket: Arc::new(socket),
            local_addr,
            endpoint,
            associations: HashMap::new(),
            pending_transmits: VecDeque::new(),
            addr_to_handle: HashMap::new(),
            next_association_id: 1,
            handle_to_id: HashMap::new(),
            id_to_handle: HashMap::new(),
            config,
            event_tx: None,
            running: true,
        })
    }

    /// Get the local address
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Get number of active associations
    pub fn num_associations(&self) -> usize {
        self.associations.len()
    }

    /// Set event sender for receiving server events
    pub fn set_event_sender(&mut self, tx: mpsc::UnboundedSender<ServerEvent>) {
        self.event_tx = Some(tx);
    }

    /// Poll for incoming data and events (non-blocking)
    pub async fn poll(&mut self) -> Result<bool> {
        if !self.running {
            return Err(ServerError::NotRunning);
        }

        // Try to receive incoming packets
        let mut buf = vec![0u8; self.config.receive_buffer_size as usize];

        match self.socket.try_recv_from(&mut buf) {
            Ok((len, from)) => {
                buf.truncate(len);
                trace!("Received {} bytes from {}", len, from);

                self.handle_datagram(from, Bytes::from(buf)).await?;
                Ok(true)
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                // No data available, process timeouts
                self.process_timeouts().await?;
                Ok(false)
            }
            Err(e) => Err(ServerError::Io(e)),
        }
    }

    /// Receive and process incoming data (blocking with timeout)
    pub async fn recv(&mut self, recv_timeout: Duration) -> Result<bool> {
        if !self.running {
            return Err(ServerError::NotRunning);
        }

        let mut buf = vec![0u8; self.config.receive_buffer_size as usize];

        match timeout(recv_timeout, self.socket.recv_from(&mut buf)).await {
            Ok(Ok((len, from))) => {
                buf.truncate(len);
                trace!("Received {} bytes from {}", len, from);

                self.handle_datagram(from, Bytes::from(buf)).await?;
                Ok(true)
            }
            Ok(Err(e)) => Err(ServerError::Io(e)),
            Err(_) => {
                // Timeout, process any pending timeouts
                self.process_timeouts().await?;
                Ok(false)
            }
        }
    }

    /// Handle an incoming datagram
    async fn handle_datagram(&mut self, from: SocketAddr, data: Bytes) -> Result<()> {
        let now = Instant::now();

        if let Some((handle, event)) = self.endpoint.handle(now, from, None, None, data) {
            match event {
                DatagramEvent::NewAssociation(association) => {
                    if let Some(old) = association.replaces() {
                        self.end_replaced(old);
                    }
                    self.handle_new_association(handle, association, from);
                    // The association starts with the peer's COOKIE ECHO, and the COOKIE ACK
                    // and any DATA of the same packet already wait in it.
                    self.service(handle, now);
                }
                DatagramEvent::AssociationEvent(assoc_event) => {
                    if let Some(managed) = self.associations.get_mut(&handle) {
                        managed.association.handle_event(assoc_event);
                        self.service(handle, now);
                    }
                }
            }
        }

        // Flush any pending transmits
        self.flush_all_transmits().await?;

        Ok(())
    }

    /// Handle a new association
    fn handle_new_association(
        &mut self,
        handle: AssociationHandle,
        association: Association,
        remote_addr: SocketAddr,
    ) {
        let association_id = self.next_association_id;
        self.next_association_id += 1;

        info!(
            "New SCTP association from {} (id: {}, handle: {:?})",
            remote_addr, association_id, handle
        );

        let managed = ManagedAssociation {
            handle,
            association,
            remote_addr,
            streams: BTreeSet::new(),
        };

        self.associations.insert(handle, managed);
        self.addr_to_handle.insert(remote_addr, handle);
        self.handle_to_id.insert(handle, association_id);
        self.id_to_handle.insert(association_id, handle);

        self.emit(ServerEvent::NewAssociation {
            association_id,
            remote_addr,
        });
    }

    /// End an association whose peer restarted at the same address (RFC 9260 §5.2.4 A) and
    /// report it closed, before the one that takes its place is reported.
    fn end_replaced(&mut self, old: AssociationHandle) {
        let Some(managed) = self.associations.get_mut(&old) else {
            return;
        };
        let _ = managed.association.close();
        if let Some(association_id) = self.release_if_ended(old) {
            let reason = "restarted by the peer".to_string();
            warn!("Association {association_id} lost: {reason}");
            self.emit(ServerEvent::AssociationClosed {
                association_id,
                reason,
            });
        }
    }

    /// Work through what waits in an association: its events, its packets to send and its
    /// received data. An association that has ended is reported closed and dropped.
    fn service(&mut self, handle: AssociationHandle, now: Instant) {
        let mut lost = None;
        loop {
            let Some(managed) = self.associations.get_mut(&handle) else {
                return;
            };
            let mut progress = false;
            let mut check_data = false;
            while let Some(event) = managed.association.poll() {
                progress = true;
                match event {
                    Event::Connected => debug!("Association {:?} connected", handle),
                    Event::AssociationLost { reason } => lost = Some(reason),
                    Event::Stream(_) | Event::DatagramReceived => check_data = true,
                }
            }
            while let Some(transmit) = managed.association.poll_transmit(now) {
                progress = true;
                self.pending_transmits.push_back(transmit);
            }
            if check_data {
                self.check_for_data(handle);
            }
            // Sending the SHUTDOWN COMPLETE ends an association, so look again.
            if !progress {
                break;
            }
        }
        if let Some(association_id) = self.release_if_ended(handle) {
            let reason = lost.map_or_else(|| "closed".to_string(), |r| r.to_string());
            warn!("Association {association_id} lost: {reason}");
            self.emit(ServerEvent::AssociationClosed {
                association_id,
                reason,
            });
        }
    }

    /// Drop an association that has ended from the endpoint and from the maps. Returns its
    /// id if it had ended.
    fn release_if_ended(&mut self, handle: AssociationHandle) -> Option<u64> {
        let managed = self.associations.get_mut(&handle)?;
        let ended = managed.association.poll_endpoint_event()?;
        let remote_addr = managed.remote_addr;
        self.endpoint.handle_event(handle, ended);
        self.associations.remove(&handle);
        // A newer association from the same address keeps its entry.
        if self.addr_to_handle.get(&remote_addr) == Some(&handle) {
            self.addr_to_handle.remove(&remote_addr);
        }
        let association_id = self.handle_to_id.remove(&handle)?;
        self.id_to_handle.remove(&association_id);
        Some(association_id)
    }

    fn emit(&self, event: ServerEvent) {
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(event);
        }
    }

    /// Check for and handle received data
    ///
    /// Reads every open stream until it is drained, not just streams that
    /// `accept_stream()` returns: SCTP streams are long-lived (RFC 9260 §1.5.2)
    /// and NGAP/S1AP reuse stream 0 for every non-UE-associated message, so a
    /// stream is accepted once and then carries many messages. Each `read()`
    /// yields one whole user message; messages on a stream come out in order
    /// (RFC 9260 §6.6).
    fn check_for_data(&mut self, handle: AssociationHandle) {
        let Some(managed) = self.associations.get_mut(&handle) else {
            return;
        };

        while let Some(stream) = managed.association.accept_stream() {
            let stream_id = stream.stream_identifier();
            debug!("Accepted stream {} on association {:?}", stream_id, handle);
            managed.streams.insert(stream_id);
        }

        let mut messages = Vec::new();
        for &stream_id in &managed.streams {
            let Ok(mut stream) = managed.association.stream(stream_id) else {
                continue;
            };
            while let Ok(Some(chunks)) = stream.read() {
                let total_len = chunks.len();
                if total_len == 0 {
                    continue;
                }
                let mut buf = vec![0u8; total_len];
                if chunks.read(&mut buf).is_err() {
                    continue;
                }
                // The PPID the peer actually sent (#220), not an NGAP default.
                messages.push(ReceivedMessage {
                    stream_id,
                    data: Bytes::from(buf),
                    ppid: u32::from(chunks.ppi),
                });
            }
        }

        let id = self.handle_to_id.get(&handle).copied();
        for message in messages {
            debug!(
                "Received {} bytes on stream {} from {:?}",
                message.data.len(),
                message.stream_id,
                handle
            );
            if let Some(association_id) = id {
                self.emit(ServerEvent::DataReceived {
                    association_id,
                    message,
                });
            }
        }
    }

    /// Process timeouts for all associations
    async fn process_timeouts(&mut self) -> Result<()> {
        let now = Instant::now();

        let handles: Vec<AssociationHandle> = self.associations.keys().copied().collect();
        for handle in handles {
            if let Some(managed) = self.associations.get_mut(&handle) {
                if managed.association.poll_timeout().is_some_and(|t| now >= t) {
                    managed.association.handle_timeout(now);
                }
            }
            self.service(handle, now);
        }

        // Flush transmits
        self.flush_all_transmits().await?;

        Ok(())
    }

    /// Flush all pending transmits
    async fn flush_all_transmits(&mut self) -> Result<()> {
        // Collect all transmits first to avoid borrow issues
        let mut all_transmits: Vec<Transmit> = Vec::new();

        // Collect endpoint transmits
        while let Some(transmit) = self.endpoint.poll_transmit() {
            all_transmits.push(transmit);
        }

        // Collect association transmits
        all_transmits.extend(self.pending_transmits.drain(..));

        // Now send all collected transmits
        for transmit in all_transmits {
            self.send_transmit(&transmit).await?;
        }

        Ok(())
    }

    /// Send a transmit
    async fn send_transmit(&self, transmit: &Transmit) -> Result<()> {
        match &transmit.payload {
            Payload::RawEncode(chunks) => {
                for chunk in chunks {
                    self.socket.send_to(chunk, transmit.remote).await?;
                    trace!("Sent {} bytes to {}", chunk.len(), transmit.remote);
                }
            }
            Payload::PartialDecode(_) => {
                // Skip - this is for incoming packets
            }
        }
        Ok(())
    }

    /// Send data to a specific association with the NGAP PPID
    pub async fn send(&mut self, association_id: u64, stream_id: u16, data: &[u8]) -> Result<()> {
        self.send_with_ppid(association_id, stream_id, data, NGAP_PPID)
            .await
    }

    /// Send data to a specific association with a caller-chosen PPID
    pub async fn send_with_ppid(
        &mut self,
        association_id: u64,
        stream_id: u16,
        data: &[u8],
        ppid: u32,
    ) -> Result<()> {
        let handle = self
            .id_to_handle
            .get(&association_id)
            .ok_or(ServerError::AssociationNotFound(association_id))?;

        if let Some(managed) = self.associations.get_mut(handle) {
            let ppi = PayloadProtocolIdentifier::from(ppid);

            // Reuse the stream if the peer (or an earlier send) already opened
            // it: open_stream refuses an existing stream id, so a reply on the
            // stream a request arrived on used to fail.
            let mut stream = match managed.association.stream(stream_id) {
                Ok(s) => s,
                Err(_) => managed
                    .association
                    .open_stream(stream_id, ppi)
                    .map_err(|e| ServerError::SendError(e.to_string()))?,
            };
            managed.streams.insert(stream_id);

            stream
                .write_with_ppi(data, ppi)
                .map_err(|e| ServerError::SendError(e.to_string()))?;

            debug!(
                "Queued {} bytes to association {} on stream {}",
                data.len(),
                association_id,
                stream_id
            );

            // Collect and flush transmits
            while let Some(transmit) = managed.association.poll_transmit(Instant::now()) {
                self.pending_transmits.push_back(transmit);
            }

            self.flush_all_transmits().await?;

            Ok(())
        } else {
            Err(ServerError::AssociationNotFound(association_id))
        }
    }

    /// Send data to an association by remote address
    pub async fn send_to_addr(
        &mut self,
        remote_addr: SocketAddr,
        stream_id: u16,
        data: &[u8],
    ) -> Result<()> {
        let handle = self
            .addr_to_handle
            .get(&remote_addr)
            .ok_or(ServerError::AssociationNotFound(0))?;

        if let Some(&id) = self.handle_to_id.get(handle) {
            self.send(id, stream_id, data).await
        } else {
            Err(ServerError::AssociationNotFound(0))
        }
    }

    /// Shuts one association down gracefully (RFC 9260 §9.2): a SHUTDOWN goes
    /// to the peer, and the peer's SHUTDOWN ACK is answered with a SHUTDOWN
    /// COMPLETE as [`recv`](Self::recv) / [`poll`](Self::poll) run on.
    pub async fn shutdown_association(&mut self, association_id: u64) -> Result<()> {
        let handle = *self
            .id_to_handle
            .get(&association_id)
            .ok_or(ServerError::AssociationNotFound(association_id))?;
        let Some(managed) = self.associations.get_mut(&handle) else {
            return Err(ServerError::AssociationNotFound(association_id));
        };
        managed
            .association
            .shutdown()
            .map_err(|e| ServerError::SendError(e.to_string()))?;
        while let Some(transmit) = managed.association.poll_transmit(Instant::now()) {
            self.pending_transmits.push_back(transmit);
        }
        self.flush_all_transmits().await
    }

    /// Close a specific association
    pub fn close_association(&mut self, association_id: u64) -> Result<()> {
        if let Some(&handle) = self.id_to_handle.get(&association_id) {
            if let Some(managed) = self.associations.get_mut(&handle) {
                let _ = managed.association.close();
            }
            if self.release_if_ended(handle).is_some() {
                info!("Closed association {}", association_id);
            }
        }
        Ok(())
    }

    /// Stop the server
    pub fn stop(&mut self) {
        info!("Stopping SCTP server on {}", self.local_addr);
        self.running = false;

        // Close all associations
        for (_, mut managed) in self.associations.drain() {
            let _ = managed.association.close();
        }

        self.addr_to_handle.clear();
        self.handle_to_id.clear();
        self.id_to_handle.clear();
    }

    /// Check if running
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Get socket for external async operations
    pub fn socket(&self) -> Arc<UdpSocket> {
        Arc::clone(&self.socket)
    }
}

impl Drop for SctpServer {
    fn drop(&mut self) {
        if self.running {
            self.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_server_config_default() {
        let config = SctpServerConfig::default();
        assert_eq!(config.max_inbound_streams, 2);
        assert_eq!(config.max_outbound_streams, 2);
        assert_eq!(config.max_message_size, 65536);
    }

    #[tokio::test]
    async fn test_server_bind() {
        let config = SctpServerConfig::default();
        let server = SctpServer::bind("127.0.0.1:0".parse().unwrap(), config).await;

        assert!(server.is_ok());
        let server = server.unwrap();
        assert!(server.is_running());
        assert_eq!(server.num_associations(), 0);
    }

    #[tokio::test]
    async fn test_server_stop() {
        let config = SctpServerConfig::default();
        let mut server = SctpServer::bind("127.0.0.1:0".parse().unwrap(), config)
            .await
            .unwrap();

        assert!(server.is_running());
        server.stop();
        assert!(!server.is_running());
    }
}
