//! SCTP association management for NGAP transport.

use bytes::Bytes;
use sctp_proto::{
    Association, AssociationHandle, ClientConfig, DatagramEvent, Endpoint, EndpointConfig, Event,
    Payload, PayloadProtocolIdentifier, Transmit, TransportConfig,
};
use std::{
    collections::VecDeque,
    io,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use thiserror::Error;
use tokio::{
    net::UdpSocket,
    sync::mpsc,
    time::{timeout, timeout_at},
};
use tracing::{debug, info, trace, warn};

// The NGAP PPID, the association defaults and the received-message shape are
// the SCTP core both repos share, so they are defined once, in nextgcore-sctp
// (#205). Only transport is shared: protocol codecs stay independent, because
// this repo is the peer that tests nextgcore.
pub use nextgcore_sctp::{
    ReceivedMessage, DEFAULT_MAX_MESSAGE_SIZE, DEFAULT_NUM_STREAMS, DEFAULT_RECEIVE_BUFFER_SIZE,
    NGAP_PPID,
};
// S1-MME's PPID and destination port (TS 36.412 §7, IANA), likewise defined once
// in nextgcore-sctp and only renamed here to this crate's spelling.
pub use nextgcore_sctp::{
    NEXTGCORE_S1AP_SCTP_PORT as S1AP_SCTP_PORT, NEXTGCORE_SCTP_S1AP_PPID as S1AP_PPID,
};

/// Association.Max.Retrans default. RFC 9260 §16 suggests 10 for the association and 5 for a
/// path; with one path the association limit should not exceed the path's (§8.2).
pub const DEFAULT_MAX_ASSOCIATION_RETRANS: u32 = 5;

/// HB.interval default. RFC 9260 §16 suggests 30 s.
pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

/// The largest UDP payload.
const MAX_DATAGRAM: usize = 65_535;

/// How many datagrams one [`SctpAssociation::service`] reads at most, so that its caller also
/// gets to send while the peer keeps sending.
const DATAGRAMS_PER_TURN: usize = 64;

/// SCTP association errors
#[derive(Debug, Error)]
pub enum SctpError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("Connection failed: {0}")]
    ConnectionFailed(String),
    #[error("Association closed")]
    AssociationClosed,
    #[error("Stream error: {0}")]
    StreamError(String),
    #[error("Timeout: {0}")]
    Timeout(String),
    #[error("Protocol error: {0}")]
    Protocol(String),
    #[error("Invalid state: {0}")]
    InvalidState(String),
    /// Nothing was sent, and the association goes on.
    #[error("a message of {octets} octets is too long, at most {limit} can be sent")]
    MessageTooLong { octets: usize, limit: usize },
}

/// Result type for SCTP operations
pub type Result<T> = std::result::Result<T, SctpError>;

/// SCTP association state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssociationState {
    Closed,
    Connecting,
    Established,
    ShuttingDown,
}

/// Selects which SCTP transport backend an association uses.
///
/// The two backends are wire-distinct:
///
/// * [`SctpBackend::Userspace`] (default) runs the `sctp-proto` state machine
///   over a UDP socket. It interoperates with the matching nextgcore
///   simulator (which also uses sctp-proto-over-UDP) but **not** with a real
///   AMF, because the bytes on the wire are UDP, not IP-proto-132 SCTP.
/// * [`SctpBackend::Kernel`] uses the host OS kernel SCTP stack (IP proto 132)
///   via lksctp/libsctp. This is what lets the gNB associate with a real /
///   Open5GS AMF. It is only available on Linux builds compiled with the
///   `kernel-sctp` cargo feature.
///
/// `Default` is [`SctpBackend::Userspace`] so existing behavior is unchanged
/// unless a deployment explicitly opts in to kernel SCTP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SctpBackend {
    /// Userspace `sctp-proto` over UDP (default; sim-to-sim only).
    #[default]
    Userspace,
    /// Kernel SCTP (IP proto 132) via lksctp/libsctp (Linux + `kernel-sctp`).
    Kernel,
}

/// Configuration for SCTP association
///
/// The userspace transport repeats DATA, and on an idle association sends a HEARTBEAT, and gives
/// the peer up when more than [`Self::max_association_retrans`] of them in a row have no answer
/// (RFC 9260 §8.1, §8.3). With the defaults, which are those of the core, a silent peer is found
/// in about 60 s when idle (at most 82 s) and in 22 s to 28 s with data outstanding. The values
/// RFC 9260 §16 suggests (30 s, RTO.Max 60 s, 10) take about 12 and 6 minutes: until then the
/// cell serves UEs without an AMF. The kernel transport uses the host's `net.sctp` settings.
#[derive(Debug, Clone)]
pub struct SctpConfig {
    pub max_outbound_streams: u16,
    pub max_inbound_streams: u16,
    pub max_message_size: u32,
    pub max_receive_buffer_size: u32,
    pub connect_timeout: Duration,
    pub rto_initial_ms: u64,
    pub rto_min_ms: u64,
    pub rto_max_ms: u64,
    /// HB.interval (RFC 9260 §8.3): the wait before a HEARTBEAT, added to the RTO.
    pub heartbeat_interval: Duration,
    /// Association.Max.Retrans (RFC 9260 §8.1): with more retransmissions and HEARTBEATs in a
    /// row without an answer, the association is lost.
    pub max_association_retrans: u32,
    /// Which transport backend to use. Defaults to
    /// [`SctpBackend::Userspace`] so all existing call sites are unchanged.
    pub backend: SctpBackend,
}

impl Default for SctpConfig {
    fn default() -> Self {
        Self {
            max_outbound_streams: DEFAULT_NUM_STREAMS,
            max_inbound_streams: DEFAULT_NUM_STREAMS,
            max_message_size: DEFAULT_MAX_MESSAGE_SIZE,
            max_receive_buffer_size: DEFAULT_RECEIVE_BUFFER_SIZE,
            connect_timeout: Duration::from_secs(30),
            rto_initial_ms: 3000,
            rto_min_ms: 1000,
            rto_max_ms: 5000,
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            max_association_retrans: DEFAULT_MAX_ASSOCIATION_RETRANS,
            backend: SctpBackend::Userspace,
        }
    }
}

/// SCTP association events
#[derive(Debug, Clone)]
pub enum SctpEvent {
    Connected,
    Disconnected,
    DataReceived(ReceivedMessage),
    StreamOpened(u16),
    StreamClosed(u16),
}

/// Whether the packet holds an ABORT or a SHUTDOWN COMPLETE chunk (RFC 9260 §3.3.7, §3.3.13).
fn may_end_association(packet: &[u8]) -> bool {
    const COMMON_HEADER: usize = 12;
    let mut rest = packet.get(COMMON_HEADER..).unwrap_or_default();
    while let [kind, _, high, low, ..] = *rest {
        if matches!(kind, 6 | 14) {
            return true;
        }
        // The length does not count the padding to four bytes (§3.2).
        let length = usize::from(u16::from_be_bytes([high, low])).max(4);
        rest = rest.get(length.next_multiple_of(4)..).unwrap_or_default();
    }
    false
}

/// SCTP association wrapper for NGAP transport
pub struct SctpAssociation {
    socket: Arc<UdpSocket>,
    remote_addr: SocketAddr,
    local_addr: SocketAddr,
    endpoint: Endpoint,
    handle: AssociationHandle,
    association: Association,
    state: AssociationState,
    pending_transmits: VecDeque<Transmit>,
    event_tx: Option<mpsc::UnboundedSender<SctpEvent>>,
    config: SctpConfig,
    /// Track streams that we've opened for sending (so we can also read responses from them)
    opened_streams: Vec<u16>,
    /// When the next SCTP timer of the association runs out.
    next_timer: Option<Instant>,
    /// Where a datagram is read into.
    recv_buf: Vec<u8>,
    /// Whether the last packet could not be handed to the socket.
    send_failing: bool,
    /// Why the association ended, if sctp-proto ended it.
    lost: Option<String>,
    /// Messages taken out of `association` before a packet that may end it: sctp-proto drops
    /// what was not read at the end.
    received: VecDeque<ReceivedMessage>,
    /// The octets in `received`.
    received_octets: usize,
}

impl SctpAssociation {
    /// Connect to a remote SCTP endpoint (AMF)
    pub async fn connect(remote_addr: SocketAddr, config: SctpConfig) -> Result<Self> {
        let local_addr: SocketAddr = if remote_addr.is_ipv6() {
            "[::]:0".parse().expect("valid ipv6 addr")
        } else {
            "0.0.0.0:0".parse().expect("valid ipv4 addr")
        };
        Self::connect_with_local(local_addr, remote_addr, config).await
    }

    /// Connect to a remote SCTP endpoint with a specific local address
    pub async fn connect_with_local(
        local_addr: SocketAddr,
        remote_addr: SocketAddr,
        config: SctpConfig,
    ) -> Result<Self> {
        info!("Connecting to SCTP endpoint at {}", remote_addr);

        // Bind UDP socket
        let socket = UdpSocket::bind(local_addr).await?;
        let actual_local = socket.local_addr()?;
        debug!("Bound to local address: {}", actual_local);

        // Create endpoint config
        let endpoint_config = EndpointConfig::new();
        let mut endpoint = Endpoint::new(Arc::new(endpoint_config), None);

        // Create transport config with builder pattern
        let transport_config = TransportConfig::default()
            .with_max_num_outbound_streams(config.max_outbound_streams)
            .with_max_num_inbound_streams(config.max_inbound_streams)
            .with_max_message_size(config.max_message_size)
            .with_max_receive_buffer_size(config.max_receive_buffer_size)
            .with_rto_initial_ms(config.rto_initial_ms)
            .with_rto_min_ms(config.rto_min_ms)
            .with_rto_max_ms(config.rto_max_ms)
            .with_heartbeat_interval_ms(Some(
                u64::try_from(config.heartbeat_interval.as_millis()).unwrap_or(u64::MAX),
            ))
            // One count for unanswered DATA and HEARTBEATs, and one `AssociationLost` (#338,
            // #914). The limit of T3-rtx itself stays off: it ends nothing.
            .with_max_association_retransmits(Some(config.max_association_retrans as usize));

        // Create client config
        let mut client_config = ClientConfig::new();
        client_config.transport = Arc::new(transport_config);

        // Initiate connection
        let (handle, association) = endpoint
            .connect(client_config, remote_addr)
            .map_err(|e| SctpError::ConnectionFailed(e.to_string()))?;

        let socket = Arc::new(socket);
        let mut assoc = Self {
            socket,
            remote_addr,
            local_addr: actual_local,
            endpoint,
            handle,
            association,
            state: AssociationState::Connecting,
            pending_transmits: VecDeque::new(),
            event_tx: None,
            config,
            opened_streams: Vec::new(),
            next_timer: None,
            recv_buf: vec![0; MAX_DATAGRAM],
            send_failing: false,
            lost: None,
            received: VecDeque::new(),
            received_octets: 0,
        };

        // Perform handshake
        assoc.perform_handshake().await?;

        Ok(assoc)
    }

    /// Perform SCTP 4-way handshake
    async fn perform_handshake(&mut self) -> Result<()> {
        let deadline = tokio::time::Instant::now() + self.config.connect_timeout;
        loop {
            self.step();
            self.flush_transmits().await?;

            // The peer refused the association, or did not answer.
            if self.state == AssociationState::Closed {
                let reason = self.lost.take().unwrap_or_default();
                return Err(SctpError::ConnectionFailed(reason));
            }
            if !self.association.is_handshaking() {
                self.state = AssociationState::Established;
                info!("SCTP association established with {}", self.remote_addr);
                if let Some(tx) = &self.event_tx {
                    let _ = tx.send(SctpEvent::Connected);
                }
                return Ok(());
            }

            timeout_at(deadline, self.ready())
                .await
                .map_err(|_| SctpError::Timeout("Connection handshake timed out".into()))?;
            self.read_socket()?;
        }
    }

    /// Wait until [`Self::service`] has something to do: a datagram, an SCTP timer that ran out,
    /// or the end of the association. Dropping the future loses nothing.
    pub async fn ready(&self) {
        if self.state == AssociationState::Closed {
            return;
        }
        let timer = async {
            match self.next_timer {
                Some(at) => tokio::time::sleep_until(at.into()).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = self.socket.readable() => {}
            () = timer => {}
        }
    }

    /// Read what has arrived, run the SCTP timers and send what follows from them, without
    /// waiting for the peer. Reads until the socket is empty, but at most 64
    /// datagrams; [`Self::ready`] then returns at once.
    pub async fn service(&mut self) -> Result<()> {
        if self.state == AssociationState::Closed {
            return Ok(());
        }
        self.read_socket()?;
        self.step();
        self.flush_transmits().await
    }

    /// Hand the datagrams that wait in the socket to the association.
    fn read_socket(&mut self) -> Result<()> {
        for _ in 0..DATAGRAMS_PER_TURN {
            let (len, from) = match self.socket.try_recv_from(&mut self.recv_buf) {
                Ok(received) => received,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                // An ICMP error for a packet sent before. Whether the peer is gone is decided
                // by the packets it does not answer.
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::ConnectionRefused | io::ErrorKind::ConnectionReset
                    ) =>
                {
                    debug!("SCTP socket: {e}");
                    continue;
                }
                Err(e) => return Err(SctpError::Io(e)),
            };
            trace!("Received {} bytes from {}", len, from);

            let data = Bytes::copy_from_slice(&self.recv_buf[..len]);
            if may_end_association(&data) {
                self.save_messages();
            }
            let received = self.endpoint.handle(Instant::now(), from, None, None, data);
            match received {
                Some((handle, DatagramEvent::AssociationEvent(event))) if handle == self.handle => {
                    self.association.handle_event(event);
                }
                Some(_) => debug!("Ignoring a packet of another association from {from}"),
                None => {}
            }
        }
        Ok(())
    }

    /// Take the messages out of the streams, up to one receive buffer. Whether the packet that
    /// asks for it is valid is not known yet, and each message taken opens the receive window:
    /// without the limit, forged packets would let the peer send without end.
    fn save_messages(&mut self) {
        while self.received_octets < self.config.max_receive_buffer_size as usize {
            let Some(message) = self.next_from_streams() else {
                break;
            };
            self.received_octets += message.data.len();
            self.received.push_back(message);
        }
    }

    /// Run the timers that are due, take up the events of the association and collect the
    /// packets it wants to send.
    fn step(&mut self) {
        let now = Instant::now();
        if self.association.poll_timeout().is_some_and(|at| at <= now) {
            self.association.handle_timeout(now);
        }
        loop {
            let mut progress = false;
            while let Some(event) = self.association.poll() {
                progress = true;
                self.on_event(event);
            }
            while let Some(transmit) = self.association.poll_transmit(now) {
                progress = true;
                self.pending_transmits.push_back(transmit);
            }
            // Sending the last packet of a shutdown ends the association, so look again.
            if !progress {
                break;
            }
        }
        while let Some(transmit) = self.endpoint.poll_transmit() {
            self.pending_transmits.push_back(transmit);
        }
        self.next_timer = self.association.poll_timeout();
    }

    fn on_event(&mut self, event: Event) {
        match event {
            Event::Connected => {
                debug!("Association connected event");
                self.state = AssociationState::Established;
            }
            Event::AssociationLost { reason } if self.state == AssociationState::ShuttingDown => {
                // `shutdown` sees the end and reports it.
                debug!("Association ended during its shutdown: {}", reason);
            }
            Event::AssociationLost { reason } => {
                warn!(
                    "SCTP association with {} lost: {}",
                    self.remote_addr, reason
                );
                self.lost = Some(reason.to_string());
                self.state = AssociationState::Closed;
                if let Some(tx) = &self.event_tx {
                    let _ = tx.send(SctpEvent::Disconnected);
                }
            }
            Event::Stream(stream_event) => {
                trace!("Stream event: {:?}", stream_event);
            }
            Event::DatagramReceived => {
                trace!("Datagram received event");
            }
        }
    }

    /// Flush pending transmits to the network.
    ///
    /// Once the association is up, a packet the socket does not take (no route for a moment, no
    /// buffer) is a lost packet: SCTP repeats it, or gives the peer up. Only a connection
    /// attempt fails at once.
    async fn flush_transmits(&mut self) -> Result<()> {
        while let Some(transmit) = self.pending_transmits.pop_front() {
            let Payload::RawEncode(packets) = &transmit.payload else {
                // PartialDecode is for incoming packets.
                continue;
            };
            for packet in packets {
                match self.socket.send_to(packet, transmit.remote).await {
                    Ok(_) => {
                        self.send_failing = false;
                        trace!("Sent {} bytes to {}", packet.len(), transmit.remote);
                    }
                    Err(e) if self.state == AssociationState::Connecting => return Err(e.into()),
                    Err(e) => {
                        if !std::mem::replace(&mut self.send_failing, true) {
                            warn!(
                                "SCTP packets to {} cannot be sent: {e}; they count as lost",
                                transmit.remote
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Send data on a specific stream with NGAP PPID
    pub async fn send(&mut self, stream_id: u16, data: &[u8]) -> Result<()> {
        self.send_with_ppid(stream_id, data, NGAP_PPID).await
    }

    /// Send data on a specific stream with custom PPID
    pub async fn send_with_ppid(&mut self, stream_id: u16, data: &[u8], ppid: u32) -> Result<()> {
        if self.state != AssociationState::Established {
            return Err(SctpError::InvalidState(
                "Cannot send: association not established".into(),
            ));
        }

        let ppi = PayloadProtocolIdentifier::from(ppid);

        // Try to get existing stream first, otherwise open a new one
        let mut stream = match self.association.stream(stream_id) {
            Ok(s) => s,
            Err(_) => {
                // Open new stream and track it
                let s = self
                    .association
                    .open_stream(stream_id, ppi)
                    .map_err(|e| SctpError::StreamError(e.to_string()))?;
                if !self.opened_streams.contains(&stream_id) {
                    self.opened_streams.push(stream_id);
                    debug!(
                        "Opened new stream {} (now tracking {} streams)",
                        stream_id,
                        self.opened_streams.len()
                    );
                }
                s
            }
        };

        stream
            .write_with_ppi(data, ppi)
            .map_err(|e| SctpError::StreamError(e.to_string()))?;

        debug!(
            "Queued {} bytes on stream {} with PPID {}",
            data.len(),
            stream_id,
            ppid
        );

        self.step();
        self.flush_transmits().await
    }

    /// Receive a message (blocking)
    pub async fn recv(&mut self) -> Result<Option<ReceivedMessage>> {
        if self.state == AssociationState::Closed {
            return Err(SctpError::AssociationClosed);
        }

        loop {
            // Check for available data first
            if let Some(msg) = self.try_recv()? {
                return Ok(Some(msg));
            }

            if self.state == AssociationState::Closed {
                return Ok(None);
            }
            self.ready().await;
            self.service().await?;
        }
    }

    /// [`Self::service`] after a wait of at most 1 ms for something to do.
    pub async fn poll(&mut self) -> Result<()> {
        let _ = timeout(Duration::from_millis(1), self.ready()).await;
        self.service().await
    }

    /// Try to receive a message (non-blocking)
    ///
    /// Returns what [`Self::service`] or [`Self::poll`] took from the socket; call it until it
    /// has no more. What arrived before the end of the association can still be read after it.
    pub fn try_recv(&mut self) -> Result<Option<ReceivedMessage>> {
        let message = match self.received.pop_front() {
            Some(message) => {
                self.received_octets -= message.data.len();
                Some(message)
            }
            None => self.next_from_streams(),
        };
        if let (Some(message), Some(tx)) = (&message, &self.event_tx) {
            let _ = tx.send(SctpEvent::DataReceived(message.clone()));
        }
        Ok(message)
    }

    /// The next complete message of the association's streams.
    fn next_from_streams(&mut self) -> Option<ReceivedMessage> {
        // Accept any incoming streams
        while let Some(stream) = self.association.accept_stream() {
            let stream_id = stream.stream_identifier();
            debug!("Accepted stream {}", stream_id);

            // Track newly accepted streams for future reads
            if !self.opened_streams.contains(&stream_id) {
                self.opened_streams.push(stream_id);
            }

            if let Some(tx) = &self.event_tx {
                let _ = tx.send(SctpEvent::StreamOpened(stream_id));
            }
        }

        // Check all tracked streams for incoming data
        for &stream_id in &self.opened_streams.clone() {
            if let Ok(mut stream) = self.association.stream(stream_id) {
                // Try to read from the stream
                if let Ok(Some(chunks)) = stream.read() {
                    // The PPID the peer actually put on the wire (#220): the
                    // vendored sctp-proto carries it verbatim, so nothing is
                    // assumed to be NGAP.
                    let ppid = u32::from(chunks.ppi);
                    // Read all data from chunks into a buffer
                    let total_len = chunks.len();
                    if total_len > 0 {
                        let mut buf = vec![0u8; total_len];
                        if chunks.read(&mut buf).is_ok() {
                            let msg = ReceivedMessage {
                                stream_id,
                                data: Bytes::from(buf),
                                ppid,
                            };
                            debug!(
                                "Received {} bytes on stream {} with PPID {}",
                                msg.data.len(),
                                stream_id,
                                msg.ppid
                            );

                            return Some(msg);
                        }
                    }
                }
            }
        }

        None
    }

    /// Initiate graceful shutdown
    pub async fn shutdown(&mut self) -> Result<()> {
        if self.state == AssociationState::Closed {
            return Ok(());
        }

        info!("Initiating SCTP shutdown");
        self.state = AssociationState::ShuttingDown;

        let _ = self.association.shutdown();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            self.step();
            self.flush_transmits().await?;
            if self.association.is_closed() || timeout_at(deadline, self.ready()).await.is_err() {
                break;
            }
            self.read_socket()?;
        }

        self.state = AssociationState::Closed;
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(SctpEvent::Disconnected);
        }

        info!("SCTP shutdown complete");
        Ok(())
    }

    /// Close the association immediately
    pub fn close(&mut self) {
        if self.state != AssociationState::Closed {
            let _ = self.association.close();
            self.state = AssociationState::Closed;
            if let Some(tx) = &self.event_tx {
                let _ = tx.send(SctpEvent::Disconnected);
            }
        }
    }

    // Accessor methods

    /// Check if the association is established
    pub fn is_established(&self) -> bool {
        self.state == AssociationState::Established
    }

    /// Check if the association is closed
    pub fn is_closed(&self) -> bool {
        self.state == AssociationState::Closed
    }

    /// Get the current state
    pub fn state(&self) -> AssociationState {
        self.state
    }

    /// Get the remote address
    pub fn remote_addr(&self) -> SocketAddr {
        self.remote_addr
    }

    /// Get the local address
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Get the current RTT estimate
    pub fn rtt(&self) -> Duration {
        self.association.rtt()
    }

    /// The number of outbound streams this endpoint may use: the configured
    /// maximum, lowered to the peer's inbound-stream count (MIS) by the INIT /
    /// INIT ACK exchange (RFC 9260 §5.1.1). A stream identifier at or above it
    /// is invalid at the peer (§6.5). nextgsim #335.
    pub fn outbound_streams(&self) -> u16 {
        self.association.max_num_outbound_streams()
    }

    /// Set the event sender for receiving association events
    pub fn set_event_sender(&mut self, tx: mpsc::UnboundedSender<SctpEvent>) {
        self.event_tx = Some(tx);
    }
}

impl Drop for SctpAssociation {
    fn drop(&mut self) {
        if self.state != AssociationState::Closed {
            self.close();
        }
    }
}

// ===========================================================================
// A5.3: Multi-SCTP Stream Management (TS 38.412)
// ===========================================================================

/// NGAP message category for stream routing (TS 38.412 Section 7)
///
/// Different NGAP procedure types are mapped to different SCTP streams
/// to prevent head-of-line blocking between critical signaling and
/// non-UE-associated procedures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NgapStreamCategory {
    /// Non-UE-associated signaling (NG Setup, Reset, Error Indication)
    /// Must always use stream 0 per TS 38.412
    NonUeAssociated,
    /// UE-associated signaling (Initial UE Message, UL/DL NAS Transport, etc.)
    /// Can use any stream > 0
    UeAssociated,
    /// High-priority UE signaling (Handover, PDU Session Resource Setup)
    UeHighPriority,
}

/// Stream allocation policy for NGAP
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamAllocationPolicy {
    /// Round-robin across available streams
    RoundRobin,
    /// Use stream 0 for non-UE, stream 1+ for UE-associated (hash-based)
    #[default]
    CategoryBased,
}

/// SCTP stream manager for NGAP multi-stream transport
///
/// Manages stream allocation and routing per 3GPP TS 38.412, which requires:
/// - Stream 0: Non-UE-associated signaling (NG Setup, Reset, etc.)
/// - Stream 1+: UE-associated signaling (distributed by UE context)
///
/// This prevents head-of-line blocking between different UE contexts
/// and between non-UE and UE-associated procedures.
#[derive(Debug)]
pub struct StreamManager {
    /// Total number of outbound streams negotiated
    num_streams: u16,
    /// Stream allocation policy
    policy: StreamAllocationPolicy,
    /// Round-robin counter for UE-associated stream allocation
    rr_counter: u16,
    /// Per-stream message count (for load monitoring)
    stream_msg_count: Vec<u64>,
}

impl StreamManager {
    /// Create a new stream manager with the given number of streams
    pub fn new(num_streams: u16) -> Self {
        let effective = num_streams.max(1);
        Self {
            num_streams: effective,
            policy: StreamAllocationPolicy::default(),
            rr_counter: 0,
            stream_msg_count: vec![0; effective as usize],
        }
    }

    /// Create a stream manager with a specific allocation policy
    pub fn with_policy(mut self, policy: StreamAllocationPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Get the number of available streams
    pub fn num_streams(&self) -> u16 {
        self.num_streams
    }

    /// Get the allocation policy
    pub fn policy(&self) -> StreamAllocationPolicy {
        self.policy
    }

    /// Select a stream for the given NGAP message category
    ///
    /// Per TS 38.412:
    /// - Non-UE-associated: always stream 0
    /// - UE-associated: hash-based or round-robin on streams 1..N
    pub fn select_stream(&mut self, category: NgapStreamCategory) -> u16 {
        match self.policy {
            StreamAllocationPolicy::CategoryBased => self.select_stream_category_based(category),
            StreamAllocationPolicy::RoundRobin => self.select_stream_round_robin(category),
        }
    }

    /// Select stream for a UE-associated message with a specific UE context ID
    ///
    /// Ensures all messages for the same UE use the same stream,
    /// preserving ordering guarantees per UE context.
    pub fn select_stream_for_ue(&mut self, ue_id: u32) -> u16 {
        if self.num_streams <= 1 {
            return 0;
        }
        // Hash UE ID to stream 1..N (stream 0 reserved for non-UE)
        let stream = 1 + (ue_id as u16 % (self.num_streams - 1));
        self.record_usage(stream);
        stream
    }

    /// Get per-stream message counts for load monitoring
    pub fn stream_msg_counts(&self) -> &[u64] {
        &self.stream_msg_count
    }

    /// Get the total number of messages sent across all streams
    pub fn total_messages(&self) -> u64 {
        self.stream_msg_count.iter().sum()
    }

    /// Get the least loaded stream (excluding stream 0)
    pub fn least_loaded_stream(&self) -> u16 {
        if self.num_streams <= 1 {
            return 0;
        }
        let mut min_stream = 1u16;
        let mut min_count = u64::MAX;
        for i in 1..self.num_streams {
            let count = self.stream_msg_count[i as usize];
            if count < min_count {
                min_count = count;
                min_stream = i;
            }
        }
        min_stream
    }

    fn select_stream_category_based(&mut self, category: NgapStreamCategory) -> u16 {
        let stream = match category {
            NgapStreamCategory::NonUeAssociated => 0,
            NgapStreamCategory::UeAssociated => {
                if self.num_streams <= 1 {
                    0
                } else {
                    self.least_loaded_stream()
                }
            }
            NgapStreamCategory::UeHighPriority => {
                if self.num_streams <= 1 {
                    0
                } else {
                    // High-priority uses stream 1 (dedicated)
                    1
                }
            }
        };
        self.record_usage(stream);
        stream
    }

    fn select_stream_round_robin(&mut self, category: NgapStreamCategory) -> u16 {
        let stream = match category {
            NgapStreamCategory::NonUeAssociated => 0,
            _ => {
                if self.num_streams <= 1 {
                    0
                } else {
                    let stream = 1 + (self.rr_counter % (self.num_streams - 1));
                    self.rr_counter = self.rr_counter.wrapping_add(1);
                    stream
                }
            }
        };
        self.record_usage(stream);
        stream
    }

    fn record_usage(&mut self, stream: u16) {
        if (stream as usize) < self.stream_msg_count.len() {
            self.stream_msg_count[stream as usize] += 1;
        }
    }
}

// ===========================================================================
// A6.2: PR-SCTP (Partial Reliability) support
// ===========================================================================

/// Partial Reliability policy for SCTP messages (RFC 3758)
///
/// PR-SCTP allows per-message reliability configuration. Some messages
/// (e.g. real-time data) may be discarded if they cannot be delivered
/// within timing or retransmission constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartialReliabilityPolicy {
    /// Fully reliable transfer (standard SCTP behavior)
    #[default]
    ReliableTransfer,
    /// Timed reliability: message may be discarded after the given duration
    /// since first transmission attempt
    TimedReliability(Duration),
    /// Limited retransmissions: message may be discarded after the given
    /// number of retransmission attempts
    LimitedRetransmissions(u32),
}

impl PartialReliabilityPolicy {
    /// Check if this policy is fully reliable
    pub fn is_reliable(&self) -> bool {
        matches!(self, Self::ReliableTransfer)
    }

    /// Check if a message should be abandoned based on this policy
    ///
    /// `first_send_time` is when the message was first transmitted,
    /// `retransmission_count` is the number of retransmissions so far.
    pub fn should_abandon(&self, first_send_time: Instant, retransmission_count: u32) -> bool {
        match self {
            Self::ReliableTransfer => false,
            Self::TimedReliability(max_duration) => {
                Instant::now().duration_since(first_send_time) > *max_duration
            }
            Self::LimitedRetransmissions(max_retx) => retransmission_count > *max_retx,
        }
    }
}

/// Forward TSN chunk information for PR-SCTP
///
/// When a sender decides to abandon a message under PR-SCTP, it sends
/// a Forward TSN chunk to inform the receiver that certain TSNs will
/// never be retransmitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardTsnChunk {
    /// New cumulative TSN: all TSNs up to and including this value
    /// are considered received (or abandoned) by the sender
    pub new_cumulative_tsn: u32,
    /// Per-stream information about skipped sequence numbers
    pub stream_info: Vec<ForwardTsnStreamInfo>,
}

/// Per-stream information in a Forward TSN chunk
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardTsnStreamInfo {
    /// Stream identifier
    pub stream_id: u16,
    /// Stream sequence number being skipped
    pub stream_sequence_number: u16,
}

impl ForwardTsnChunk {
    /// Create a new Forward TSN chunk
    pub fn new(new_cumulative_tsn: u32) -> Self {
        Self {
            new_cumulative_tsn,
            stream_info: Vec::new(),
        }
    }

    /// Add stream info for a skipped message
    pub fn with_stream_info(mut self, stream_id: u16, sequence_number: u16) -> Self {
        self.stream_info.push(ForwardTsnStreamInfo {
            stream_id,
            stream_sequence_number: sequence_number,
        });
        self
    }

    /// Encode the Forward TSN chunk to bytes
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(4 + self.stream_info.len() * 4);

        // New cumulative TSN
        buf.extend_from_slice(&self.new_cumulative_tsn.to_be_bytes());

        // Stream info entries
        for info in &self.stream_info {
            buf.extend_from_slice(&info.stream_id.to_be_bytes());
            buf.extend_from_slice(&info.stream_sequence_number.to_be_bytes());
        }

        buf
    }

    /// Decode a Forward TSN chunk from bytes
    ///
    /// # Errors
    ///
    /// Returns an error if the data is too short.
    pub fn decode(data: &[u8]) -> std::result::Result<Self, String> {
        if data.len() < 4 {
            return Err(format!(
                "Forward TSN too short: need 4 bytes, have {}",
                data.len()
            ));
        }

        let new_cumulative_tsn = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);

        let mut stream_info = Vec::new();
        let mut offset = 4;
        while offset + 4 <= data.len() {
            let stream_id = u16::from_be_bytes([data[offset], data[offset + 1]]);
            let stream_sequence_number = u16::from_be_bytes([data[offset + 2], data[offset + 3]]);
            stream_info.push(ForwardTsnStreamInfo {
                stream_id,
                stream_sequence_number,
            });
            offset += 4;
        }

        Ok(Self {
            new_cumulative_tsn,
            stream_info,
        })
    }
}

/// Tracks per-message partial reliability state
///
/// Each outbound message that uses PR-SCTP gets a `PrSctpMessage` entry
/// to track when it was first sent and how many times it has been retransmitted.
#[derive(Debug, Clone)]
pub struct PrSctpMessage {
    /// TSN assigned to this message
    pub tsn: u32,
    /// Stream identifier
    pub stream_id: u16,
    /// Stream sequence number
    pub stream_sequence_number: u16,
    /// Reliability policy for this message
    pub policy: PartialReliabilityPolicy,
    /// Timestamp of first transmission attempt
    pub first_send_time: Instant,
    /// Number of retransmission attempts
    pub retransmission_count: u32,
    /// Whether this message has been abandoned
    pub abandoned: bool,
}

impl PrSctpMessage {
    /// Create a new PR-SCTP tracked message
    pub fn new(
        tsn: u32,
        stream_id: u16,
        stream_sequence_number: u16,
        policy: PartialReliabilityPolicy,
    ) -> Self {
        Self {
            tsn,
            stream_id,
            stream_sequence_number,
            policy,
            first_send_time: Instant::now(),
            retransmission_count: 0,
            abandoned: false,
        }
    }

    /// Check if this message should be abandoned per its policy
    pub fn should_abandon(&self) -> bool {
        if self.abandoned {
            return true;
        }
        self.policy
            .should_abandon(self.first_send_time, self.retransmission_count)
    }

    /// Increment the retransmission counter
    pub fn retransmit(&mut self) {
        self.retransmission_count += 1;
    }

    /// Mark this message as abandoned
    pub fn abandon(&mut self) {
        self.abandoned = true;
    }
}

/// PR-SCTP tracker for managing partially reliable messages
///
/// Maintains a list of outbound messages with their reliability policies
/// and determines when messages should be abandoned.
#[derive(Debug, Default)]
pub struct PrSctpTracker {
    /// Outstanding messages being tracked
    messages: Vec<PrSctpMessage>,
    /// Current cumulative TSN acknowledged by peer
    cumulative_tsn_ack: u32,
}

impl PrSctpTracker {
    /// Create a new PR-SCTP tracker
    pub fn new() -> Self {
        Self::default()
    }

    /// Track a new outbound message
    pub fn track_message(&mut self, msg: PrSctpMessage) {
        self.messages.push(msg);
    }

    /// Update the cumulative TSN acknowledgment
    pub fn update_cumulative_tsn(&mut self, tsn: u32) {
        self.cumulative_tsn_ack = tsn;
        // Remove acknowledged messages
        self.messages.retain(|m| m.tsn > tsn);
    }

    /// Check for messages that should be abandoned and generate Forward TSN
    ///
    /// Returns a `ForwardTsnChunk` if any messages need to be abandoned,
    /// or `None` if all outstanding messages are still within their policy.
    pub fn check_abandonments(&mut self) -> Option<ForwardTsnChunk> {
        let mut highest_abandoned_tsn = self.cumulative_tsn_ack;
        let mut stream_info = Vec::new();
        let mut any_abandoned = false;

        for msg in &mut self.messages {
            if msg.should_abandon() && !msg.abandoned {
                msg.abandon();
                any_abandoned = true;
                if msg.tsn > highest_abandoned_tsn {
                    highest_abandoned_tsn = msg.tsn;
                    stream_info.push(ForwardTsnStreamInfo {
                        stream_id: msg.stream_id,
                        stream_sequence_number: msg.stream_sequence_number,
                    });
                }
            }
        }

        if any_abandoned {
            // Clean up abandoned messages
            self.messages.retain(|m| !m.abandoned);

            let mut fwd = ForwardTsnChunk::new(highest_abandoned_tsn);
            fwd.stream_info = stream_info;
            Some(fwd)
        } else {
            None
        }
    }

    /// Get the number of outstanding tracked messages
    pub fn outstanding_count(&self) -> usize {
        self.messages.len()
    }

    /// Check if there are any partially reliable messages being tracked
    pub fn has_pr_messages(&self) -> bool {
        self.messages.iter().any(|m| !m.policy.is_reliable())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = SctpConfig::default();
        assert_eq!(config.max_outbound_streams, DEFAULT_NUM_STREAMS);
        assert_eq!(config.max_inbound_streams, DEFAULT_NUM_STREAMS);
        assert_eq!(config.max_message_size, DEFAULT_MAX_MESSAGE_SIZE);
        assert_eq!(config.max_receive_buffer_size, DEFAULT_RECEIVE_BUFFER_SIZE);
        assert_eq!(config.connect_timeout, Duration::from_secs(30));
    }

    /// The values that decide how soon a silent AMF is noticed; the time that follows from them
    /// is in the comment of [`SctpConfig`].
    #[test]
    fn the_failure_detection_defaults() {
        let config = SctpConfig::default();
        assert_eq!(config.heartbeat_interval, Duration::from_secs(5));
        assert_eq!(
            (
                config.rto_initial_ms,
                config.rto_min_ms,
                config.rto_max_ms,
                config.max_association_retrans
            ),
            (3000, 1000, 5000, 5)
        );
    }

    async fn connected() -> (SctpAssociation, tokio::task::JoinHandle<()>) {
        let mut server =
            crate::SctpServer::bind("127.0.0.1:0".parse().unwrap(), Default::default())
                .await
                .expect("bind");
        let peer = server.local_addr();
        let task = tokio::spawn(async move {
            loop {
                let _ = server.recv(Duration::from_millis(5)).await;
            }
        });
        let assoc = SctpAssociation::connect(peer, SctpConfig::default())
            .await
            .expect("connect");
        (assoc, task)
    }

    /// One turn reads a bounded number of datagrams, the wait after it returns at once, and no
    /// datagram is left behind.
    #[tokio::test]
    async fn a_turn_reads_a_bounded_number_of_datagrams() {
        let (mut assoc, _peer) = connected().await;
        let noise = UdpSocket::bind("127.0.0.1:0").await.expect("bind");
        let to = SocketAddr::new("127.0.0.1".parse().unwrap(), assoc.local_addr().port());
        for _ in 0..DATAGRAMS_PER_TURN + 10 {
            noise.send_to(b"noise", to).await.expect("send");
        }
        let soon = Duration::from_millis(200);
        timeout(soon, assoc.ready()).await.expect("datagrams");
        assoc.service().await.expect("service");
        timeout(soon, assoc.ready()).await.expect("10 are left");
        assoc.service().await.expect("service");
        // What is left is the wait for the next HEARTBEAT.
        assert!(timeout(soon, assoc.ready()).await.is_err(), "none is left");
        assert!(assoc.is_established());
    }

    /// Packets with an ABORT under a wrong tag change nothing: the association stays, no message
    /// is lost, and no more than about one receive buffer is kept beside the receive window.
    #[tokio::test]
    async fn forged_aborts_do_not_open_the_receive_window_for_good() {
        const BUFFER: u32 = 16 * 1024;
        const SIZE: usize = 1000;
        const MESSAGES: usize = 100;
        let mut server =
            crate::SctpServer::bind("127.0.0.1:0".parse().unwrap(), Default::default())
                .await
                .expect("bind");
        let peer = server.local_addr();
        let from_peer = server.socket();
        let _peer = tokio::spawn(async move {
            while server.num_associations() == 0 {
                let _ = server.recv(Duration::from_millis(5)).await;
            }
            for n in 0..MESSAGES {
                let message = [n as u8; SIZE];
                server.send(1, 0, &message).await.expect("send");
            }
            loop {
                let _ = server.recv(Duration::from_millis(5)).await;
            }
        });
        let config = SctpConfig {
            max_receive_buffer_size: BUFFER,
            ..SctpConfig::default()
        };
        let mut assoc = SctpAssociation::connect(peer, config)
            .await
            .expect("connect");
        let to = SocketAddr::new("127.0.0.1".parse().unwrap(), assoc.local_addr().port());
        // Ports, a wrong tag, no checksum, and an ABORT chunk.
        let mut forged = [0u8; 16];
        forged[12..].copy_from_slice(&[6, 0, 0, 4]);

        let limit = BUFFER as usize + SIZE;
        let until = Instant::now() + Duration::from_secs(2);
        while Instant::now() < until {
            from_peer.send_to(&forged, to).await.expect("send");
            assoc.poll().await.expect("poll");
            assert!(assoc.received_octets <= limit, "{}", assoc.received_octets);
        }
        assert!(assoc.is_established());
        assert!(assoc.received_octets >= BUFFER as usize, "the limit is met");

        let mut read = 0;
        timeout(Duration::from_secs(30), async {
            while read < MESSAGES {
                let message = assoc.recv().await.expect("recv").expect("open");
                assert_eq!(message.data[..], [read as u8; SIZE]);
                read += 1;
            }
        })
        .await
        .expect("every message");
        assert_eq!(assoc.received_octets, 0);
    }

    /// A packet the socket does not take is a lost packet once the association is up. A
    /// connection attempt fails.
    #[tokio::test]
    async fn a_packet_that_cannot_be_sent_is_a_lost_packet() {
        let (mut assoc, _peer) = connected().await;
        // More than a UDP datagram holds.
        let remote = assoc.remote_addr();
        let unsendable = || Transmit {
            now: Instant::now(),
            remote,
            payload: Payload::RawEncode(vec![Bytes::from(vec![0; MAX_DATAGRAM + 1])]),
            ecn: None,
            local_ip: None,
        };
        assoc.pending_transmits.push_back(unsendable());
        assoc.flush_transmits().await.expect("the packet is lost");
        assert!(assoc.is_established());
        assert!(assoc.send_failing);
        assoc.send(0, b"ngap").await.expect("send");
        assert!(!assoc.send_failing);

        assoc.state = AssociationState::Connecting;
        assoc.pending_transmits.push_back(unsendable());
        assert!(assoc.flush_transmits().await.is_err());
    }

    #[test]
    fn test_sctp_backend_default_is_userspace() {
        // The default backend must remain Userspace so that selecting the
        // default config keeps the existing sctp-proto-over-UDP behavior.
        assert_eq!(SctpBackend::default(), SctpBackend::Userspace);
        let config = SctpConfig::default();
        assert_eq!(config.backend, SctpBackend::Userspace);
    }

    #[test]
    fn test_sctp_backend_selection() {
        // Userspace selection is the no-change path.
        let mut config = SctpConfig::default();
        assert_eq!(config.backend, SctpBackend::Userspace);

        // Kernel can be selected explicitly; it remains distinct from Userspace.
        config.backend = SctpBackend::Kernel;
        assert_eq!(config.backend, SctpBackend::Kernel);
        assert_ne!(SctpBackend::Userspace, SctpBackend::Kernel);
    }

    #[test]
    fn test_ngap_ppid() {
        assert_eq!(NGAP_PPID, 60);
    }

    /// `ReceivedMessage` is nextgcore's type, not a lookalike (#205). A local
    /// struct reintroduced here is a distinct type, and this stops compiling.
    #[test]
    fn received_message_is_nextgcores() {
        let ours = ReceivedMessage {
            stream_id: 1,
            data: Bytes::from_static(b"ngap"),
            ppid: NGAP_PPID,
        };
        let theirs: nextgcore_sctp::ReceivedMessage = ours;
        assert_eq!(theirs.ppid, 60);
    }

    #[test]
    fn test_association_state() {
        assert_ne!(AssociationState::Closed, AssociationState::Connecting);
        assert_ne!(AssociationState::Connecting, AssociationState::Established);
        assert_ne!(
            AssociationState::Established,
            AssociationState::ShuttingDown
        );
    }

    #[test]
    fn test_received_message() {
        let msg = ReceivedMessage {
            stream_id: 0,
            data: Bytes::from_static(b"test"),
            ppid: NGAP_PPID,
        };
        assert_eq!(msg.stream_id, 0);
        assert_eq!(msg.ppid, NGAP_PPID);
        assert_eq!(&msg.data[..], b"test");
    }

    #[test]
    fn test_sctp_event_variants() {
        let _connected = SctpEvent::Connected;
        let _disconnected = SctpEvent::Disconnected;
        let _stream_opened = SctpEvent::StreamOpened(0);
        let _stream_closed = SctpEvent::StreamClosed(0);
        let _data = SctpEvent::DataReceived(ReceivedMessage {
            stream_id: 0,
            data: Bytes::new(),
            ppid: 0,
        });
    }

    #[test]
    fn test_sctp_error_display() {
        let io_err = SctpError::Io(io::Error::other("test"));
        assert!(io_err.to_string().contains("I/O error"));

        let conn_err = SctpError::ConnectionFailed("test".into());
        assert!(conn_err.to_string().contains("Connection failed"));

        let closed_err = SctpError::AssociationClosed;
        assert!(closed_err.to_string().contains("closed"));
    }

    // =======================================================================
    // A6.2: PR-SCTP tests
    // =======================================================================

    #[test]
    fn test_partial_reliability_reliable() {
        let policy = PartialReliabilityPolicy::ReliableTransfer;
        assert!(policy.is_reliable());
        // Should never abandon
        assert!(!policy.should_abandon(Instant::now() - Duration::from_secs(3600), 1000));
    }

    #[test]
    fn test_partial_reliability_timed() {
        let policy = PartialReliabilityPolicy::TimedReliability(Duration::from_millis(100));
        assert!(!policy.is_reliable());

        // Not expired yet
        assert!(!policy.should_abandon(Instant::now(), 0));

        // Expired
        assert!(policy.should_abandon(Instant::now() - Duration::from_millis(200), 0));
    }

    #[test]
    fn test_partial_reliability_limited_retransmissions() {
        let policy = PartialReliabilityPolicy::LimitedRetransmissions(3);
        assert!(!policy.is_reliable());

        assert!(!policy.should_abandon(Instant::now(), 2));
        assert!(!policy.should_abandon(Instant::now(), 3));
        assert!(policy.should_abandon(Instant::now(), 4));
    }

    #[test]
    fn test_partial_reliability_default() {
        let policy = PartialReliabilityPolicy::default();
        assert_eq!(policy, PartialReliabilityPolicy::ReliableTransfer);
    }

    #[test]
    fn test_forward_tsn_chunk_encode_decode() {
        let chunk = ForwardTsnChunk::new(100)
            .with_stream_info(0, 5)
            .with_stream_info(1, 3);

        let encoded = chunk.encode();
        let decoded = ForwardTsnChunk::decode(&encoded).unwrap();

        assert_eq!(decoded.new_cumulative_tsn, 100);
        assert_eq!(decoded.stream_info.len(), 2);
        assert_eq!(decoded.stream_info[0].stream_id, 0);
        assert_eq!(decoded.stream_info[0].stream_sequence_number, 5);
        assert_eq!(decoded.stream_info[1].stream_id, 1);
        assert_eq!(decoded.stream_info[1].stream_sequence_number, 3);
    }

    #[test]
    fn test_forward_tsn_chunk_empty() {
        let chunk = ForwardTsnChunk::new(42);
        let encoded = chunk.encode();
        assert_eq!(encoded.len(), 4);

        let decoded = ForwardTsnChunk::decode(&encoded).unwrap();
        assert_eq!(decoded.new_cumulative_tsn, 42);
        assert!(decoded.stream_info.is_empty());
    }

    #[test]
    fn test_forward_tsn_decode_too_short() {
        let result = ForwardTsnChunk::decode(&[0x00, 0x01]);
        assert!(result.is_err());
    }

    #[test]
    fn test_pr_sctp_message() {
        let msg = PrSctpMessage::new(1, 0, 0, PartialReliabilityPolicy::LimitedRetransmissions(2));
        assert_eq!(msg.tsn, 1);
        assert!(!msg.abandoned);
        assert!(!msg.should_abandon());

        let mut msg2 = msg.clone();
        msg2.retransmit();
        msg2.retransmit();
        msg2.retransmit();
        assert!(msg2.should_abandon());
    }

    #[test]
    fn test_pr_sctp_message_abandon() {
        let mut msg = PrSctpMessage::new(1, 0, 0, PartialReliabilityPolicy::ReliableTransfer);
        assert!(!msg.should_abandon());

        msg.abandon();
        assert!(msg.should_abandon());
        assert!(msg.abandoned);
    }

    #[test]
    fn test_pr_sctp_tracker_track_and_ack() {
        let mut tracker = PrSctpTracker::new();

        tracker.track_message(PrSctpMessage::new(
            1,
            0,
            0,
            PartialReliabilityPolicy::ReliableTransfer,
        ));
        tracker.track_message(PrSctpMessage::new(
            2,
            0,
            1,
            PartialReliabilityPolicy::ReliableTransfer,
        ));

        assert_eq!(tracker.outstanding_count(), 2);

        tracker.update_cumulative_tsn(1);
        assert_eq!(tracker.outstanding_count(), 1);

        tracker.update_cumulative_tsn(2);
        assert_eq!(tracker.outstanding_count(), 0);
    }

    #[test]
    fn test_pr_sctp_tracker_check_abandonments() {
        let mut tracker = PrSctpTracker::new();

        // Add a message with very short timed reliability
        let mut msg =
            PrSctpMessage::new(1, 0, 0, PartialReliabilityPolicy::LimitedRetransmissions(0));
        // Force one retransmission to trigger abandonment
        msg.retransmit();
        tracker.track_message(msg);

        // Add a reliable message
        tracker.track_message(PrSctpMessage::new(
            2,
            0,
            1,
            PartialReliabilityPolicy::ReliableTransfer,
        ));

        assert_eq!(tracker.outstanding_count(), 2);

        let fwd = tracker.check_abandonments();
        assert!(fwd.is_some());
        let fwd = fwd.unwrap();
        assert_eq!(fwd.new_cumulative_tsn, 1);

        // Abandoned message should be removed
        assert_eq!(tracker.outstanding_count(), 1);
    }

    #[test]
    fn test_pr_sctp_tracker_has_pr_messages() {
        let mut tracker = PrSctpTracker::new();
        assert!(!tracker.has_pr_messages());

        tracker.track_message(PrSctpMessage::new(
            1,
            0,
            0,
            PartialReliabilityPolicy::ReliableTransfer,
        ));
        assert!(!tracker.has_pr_messages());

        tracker.track_message(PrSctpMessage::new(
            2,
            0,
            1,
            PartialReliabilityPolicy::TimedReliability(Duration::from_secs(1)),
        ));
        assert!(tracker.has_pr_messages());
    }

    #[test]
    fn test_pr_sctp_tracker_no_abandonments() {
        let mut tracker = PrSctpTracker::new();

        tracker.track_message(PrSctpMessage::new(
            1,
            0,
            0,
            PartialReliabilityPolicy::ReliableTransfer,
        ));

        let fwd = tracker.check_abandonments();
        assert!(fwd.is_none());
    }
}
