//! AMF Connection Management
//!
//! This module manages SCTP connections to AMF (Access and Mobility Management Function).
//! Each AMF connection is represented by an `AmfConnection` which wraps an SCTP association.

use std::net::SocketAddr;
use tracing::{debug, info, warn};

use nextgsim_common::OctetString;
use nextgsim_sctp::{
    DtlsSettings, ReceivedMessage, SctpAssociation, SctpBackend, SctpConfig, SctpError,
};

#[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
use nextgsim_sctp::{KernelDtlsAssociation, KernelSctpAssociation};

// ---------------------------------------------------------------------------
// Internal association abstraction
// ---------------------------------------------------------------------------

/// Thin enum that lets `AmfConnection` hold either a userspace SCTP association
/// or (on Linux + `kernel-sctp`) a real kernel-SCTP one. The userspace one holds its
/// protocol state itself and is many times larger, so it is boxed.
enum AssociationKind {
    Single(Box<SctpAssociation>),
    /// Real kernel SCTP (IP proto 132). Only on Linux builds with the
    /// `kernel-sctp` feature; selected when `SctpBackend::Kernel` is configured.
    #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
    Kernel(KernelSctpAssociation),
    /// The same with DTLS (#896).
    #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
    Dtls(KernelDtlsAssociation),
}

impl AssociationKind {
    async fn send(&mut self, stream_id: u16, data: &[u8]) -> Result<(), SctpError> {
        match self {
            Self::Single(a) => a.send(stream_id, data).await,
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => a.send(stream_id, data).await,
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => a.send(stream_id, data).await,
        }
    }

    async fn shutdown(&mut self) -> Result<(), SctpError> {
        match self {
            Self::Single(a) => a.shutdown().await,
            // Kernel SCTP has no async graceful-shutdown handshake to drive;
            // `close()` performs the shutdown(2) and the fd is closed on drop.
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => {
                a.close();
                Ok(())
            }
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => {
                a.close().await;
                Ok(())
            }
        }
    }

    /// The negotiated outbound stream count (RFC 9260 §5.1.1: bounded by the
    /// AMF's MIS), or `None` when the transport cannot tell (#335).
    fn outbound_streams(&self) -> Option<u16> {
        match self {
            Self::Single(a) => Some(a.outbound_streams()),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => known(a.outbound_streams()),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => known(a.outbound_streams()),
        }
    }

    /// Wait until [`Self::service`] and [`Self::try_recv`] have something to do.
    async fn ready(&self) {
        match self {
            Self::Single(a) => a.ready().await,
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => a.ready().await,
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => a.ready().await,
        }
    }

    /// Take in what has arrived and run the timers.
    async fn service(&mut self) -> Result<(), SctpError> {
        match self {
            Self::Single(a) => a.service().await,
            // The kernel does both.
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(_) | Self::Dtls(_) => Ok(()),
        }
    }

    fn try_recv(&mut self) -> Result<Option<ReceivedMessage>, SctpError> {
        match self {
            Self::Single(a) => a.try_recv(),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => a.try_recv(),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => a.try_recv(),
        }
    }

    /// Whether the association has ended: lost after Association.Max.Retrans, or shut down or
    /// ABORTed by the peer (#338). Kernel SCTP can also report it first through `try_recv`.
    fn is_closed(&self) -> bool {
        match self {
            Self::Single(a) => a.is_closed(),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => a.is_closed(),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => a.is_closed(),
        }
    }

    fn local_addr(&self) -> SocketAddr {
        match self {
            Self::Single(a) => a.local_addr(),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Kernel(a) => a.local_addr(),
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            Self::Dtls(a) => a.local_addr(),
        }
    }
}

#[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
fn known(outbound_streams: Result<u16, SctpError>) -> Option<u16> {
    outbound_streams
        .inspect_err(|e| {
            warn!("SCTP_STATUS failed ({e}): using the configured outbound stream count");
        })
        .ok()
}

// ---------------------------------------------------------------------------

/// AMF connection state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmfConnectionState {
    /// Connection is being established
    Connecting,
    /// Connection is established and ready
    Connected,
    /// Connection is being closed
    Closing,
    /// Connection is closed
    Closed,
}

/// Events from an AMF connection
#[derive(Debug)]
pub enum AmfConnectionEvent {
    /// Association has been established
    AssociationUp {
        /// Client ID
        client_id: i32,
        /// Association ID (from SCTP)
        association_id: i32,
        /// Number of inbound streams
        in_streams: u16,
        /// Number of outbound streams
        out_streams: u16,
    },
    /// Association has been closed
    AssociationDown {
        /// Client ID
        client_id: i32,
    },
    /// Received NGAP PDU from AMF
    MessageReceived {
        /// Client ID
        client_id: i32,
        /// Stream ID
        stream: u16,
        /// Message data
        data: OctetString,
    },
    /// Unhandled SCTP notification
    UnhandledNotification {
        /// Client ID
        client_id: i32,
    },
}

/// Configuration for AMF connection
#[derive(Debug, Clone)]
pub struct AmfConnectionConfig {
    /// Local address to bind
    pub local_address: SocketAddr,
    /// Remote AMF address (primary)
    pub remote_address: SocketAddr,
    /// The further addresses of an AMF that has several (SCTP multi-homing, TS 38.412 §7).
    /// Kernel transport only.
    pub secondary_addresses: Vec<SocketAddr>,
    /// SCTP configuration
    pub sctp_config: SctpConfig,
    /// DTLS over it. Kernel transport only.
    pub dtls: Option<DtlsSettings>,
}

impl Default for AmfConnectionConfig {
    fn default() -> Self {
        Self {
            local_address: "0.0.0.0:0".parse().expect("value expected"),
            remote_address: "127.0.0.1:38412".parse().expect("value expected"),
            secondary_addresses: Vec::new(),
            sctp_config: SctpConfig::default(),
            dtls: None,
        }
    }
}

/// Represents a connection to an AMF
pub struct AmfConnection {
    /// Client ID for this connection
    client_id: i32,
    /// SCTP association
    association: Option<AssociationKind>,
    /// Connection state
    state: AmfConnectionState,
    /// Remote AMF address
    remote_address: SocketAddr,
    /// Local address
    local_address: SocketAddr,
    /// Association ID (assigned after connection)
    association_id: Option<i32>,
    /// Number of inbound streams
    in_streams: u16,
    /// Number of outbound streams
    out_streams: u16,
}

impl AmfConnection {
    /// Creates a new AMF connection (not yet connected)
    pub fn new(client_id: i32, config: AmfConnectionConfig) -> Self {
        Self {
            client_id,
            association: None,
            state: AmfConnectionState::Closed,
            remote_address: config.remote_address,
            local_address: config.local_address,
            association_id: None,
            in_streams: 0,
            out_streams: 0,
        }
    }

    /// Establishes the SCTP connection to the AMF.
    pub async fn connect(
        &mut self,
        config: &AmfConnectionConfig,
    ) -> Result<AmfConnectionEvent, SctpError> {
        info!(
            "Connecting to AMF at {} (client_id: {}, further addresses: {:?})",
            self.remote_address, self.client_id, config.secondary_addresses,
        );

        self.state = AmfConnectionState::Connecting;

        let kind = if config.sctp_config.backend == SctpBackend::Kernel {
            // Real kernel SCTP (IP proto 132) — required to associate with a
            // real / Open5GS AMF.  Only available on Linux builds compiled with
            // the `kernel-sctp` feature.
            #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
            {
                let (local, remote) = (self.local_address, self.remote_address);
                let further = &config.secondary_addresses;
                let sctp = &config.sctp_config;
                let kind = if let Some(dtls) = &config.dtls {
                    let connecting =
                        KernelDtlsAssociation::connect(local, remote, further, sctp, dtls);
                    AssociationKind::Dtls(connecting.await?)
                } else {
                    // N2 carries NGAP only (TS 38.412 §7): a received message with
                    // any other PPID is warned about and counted.
                    let ppid = nextgsim_sctp::NGAP_PPID;
                    let connecting = KernelSctpAssociation::connect_multihomed(
                        local, remote, further, sctp, ppid,
                    );
                    AssociationKind::Kernel(connecting.await?)
                };
                self.local_address = kind.local_addr();
                kind
            }
            // Misconfiguration must fail loud, never silently fall back to the
            // userspace (sim-only) transport.
            #[cfg(not(all(target_os = "linux", feature = "kernel-sctp")))]
            {
                self.state = AmfConnectionState::Closed;
                return Err(SctpError::InvalidState(
                    "kernel SCTP requires a Linux build with --features kernel-sctp".to_string(),
                ));
            }
        } else if config.dtls.is_some() {
            // The configuration check refuses this too (#896).
            self.state = AmfConnectionState::Closed;
            return Err(SctpError::InvalidState(
                "the userspace SCTP transport has no SCTP-AUTH: DTLS needs the kernel transport"
                    .to_string(),
            ));
        } else if !config.secondary_addresses.is_empty() {
            // The configuration check refuses this at start-up (#895).
            self.state = AmfConnectionState::Closed;
            return Err(SctpError::InvalidState(
                "the userspace SCTP transport has one path: secondary addresses need the kernel \
                 transport"
                    .to_string(),
            ));
        } else {
            // Userspace, sctp-proto over UDP.
            let association = SctpAssociation::connect_with_local(
                self.local_address,
                self.remote_address,
                config.sctp_config.clone(),
            )
            .await?;
            self.local_address = association.local_addr();
            AssociationKind::Single(Box::new(association))
        };

        // The inbound count stays the configured one. The outbound count is the
        // negotiated one: RFC 9260 §5.1.1 bounds it by the AMF's MIS, and a
        // UE-associated NGAP stream at or above it is invalid at the AMF (§6.5,
        // #335). The configured count stands in only when the transport cannot
        // report it.
        self.in_streams = config.sctp_config.max_inbound_streams;
        self.out_streams = kind
            .outbound_streams()
            .unwrap_or(config.sctp_config.max_outbound_streams);
        self.association_id = Some(self.client_id);

        self.association = Some(kind);
        self.state = AmfConnectionState::Connected;

        info!(
            "Connected to AMF at {} (client_id: {}, in_streams: {}, out_streams: {})",
            self.remote_address, self.client_id, self.in_streams, self.out_streams
        );

        Ok(AmfConnectionEvent::AssociationUp {
            client_id: self.client_id,
            association_id: self.association_id.unwrap_or(0),
            in_streams: self.in_streams,
            out_streams: self.out_streams,
        })
    }

    /// Sends data to the AMF on the specified stream.
    pub async fn send(&mut self, stream: u16, data: &[u8]) -> Result<(), SctpError> {
        if self.state != AmfConnectionState::Connected {
            return Err(SctpError::InvalidState(
                "Cannot send: not connected".to_string(),
            ));
        }

        if let Some(ref mut kind) = self.association {
            debug!(
                "Sending {} bytes to AMF on stream {} (client_id: {})",
                data.len(),
                stream,
                self.client_id
            );
            kind.send(stream, data).await
        } else {
            Err(SctpError::AssociationClosed)
        }
    }

    /// Wait until [`Self::service`] and [`Self::next_event`] have something to do: the socket has
    /// something, an SCTP timer ran out, or the association has ended. Call `next_event` until it
    /// returns `None` before each wait, the first one after [`Self::connect`] included.
    pub async fn ready(&self) {
        match &self.association {
            Some(kind) => kind.ready().await,
            None => std::future::pending().await,
        }
    }

    /// Take in what has arrived and run the SCTP timers, without waiting for the AMF.
    pub async fn service(&mut self) -> Result<(), SctpError> {
        match &mut self.association {
            Some(kind) => kind.service().await,
            None => Ok(()),
        }
    }

    /// Whether the association has ended. [`Self::next_event`] still returns what arrived before
    /// the end.
    pub fn has_ended(&self) -> bool {
        self.association
            .as_ref()
            .is_some_and(AssociationKind::is_closed)
    }

    /// The next message from the AMF, or the end of the association (#338); `None` when there is
    /// neither. The messages that arrived before the end come before it.
    pub fn next_event(&mut self) -> Result<Option<AmfConnectionEvent>, SctpError> {
        if self.state == AmfConnectionState::Closed {
            return Ok(None);
        }
        let Some(kind) = &mut self.association else {
            return Ok(None);
        };
        match kind.try_recv() {
            Ok(Some(msg)) => {
                debug!(
                    "Received {} bytes from AMF on stream {} (client_id: {})",
                    msg.data.len(),
                    msg.stream_id,
                    self.client_id
                );
                return Ok(Some(AmfConnectionEvent::MessageReceived {
                    client_id: self.client_id,
                    stream: msg.stream_id,
                    data: OctetString::from_slice(&msg.data),
                }));
            }
            Ok(None) if !kind.is_closed() => return Ok(None),
            Ok(None) | Err(SctpError::AssociationClosed) => {}
            Err(e) => return Err(e),
        }
        warn!(
            "SCTP association to AMF {} lost (client_id: {})",
            self.remote_address, self.client_id
        );
        self.state = AmfConnectionState::Closed;
        Ok(Some(AmfConnectionEvent::AssociationDown {
            client_id: self.client_id,
        }))
    }

    /// Gracefully closes the connection.
    pub async fn close(&mut self) -> Result<(), SctpError> {
        if self.state == AmfConnectionState::Closed {
            return Ok(());
        }

        info!("Closing AMF connection (client_id: {})", self.client_id);
        self.state = AmfConnectionState::Closing;

        if let Some(ref mut kind) = self.association {
            kind.shutdown().await?;
        }

        self.association = None;
        self.state = AmfConnectionState::Closed;

        Ok(())
    }

    /// Returns the client ID
    pub fn client_id(&self) -> i32 {
        self.client_id
    }

    /// Returns the current state
    pub fn state(&self) -> AmfConnectionState {
        self.state
    }

    /// Returns true if connected
    pub fn is_connected(&self) -> bool {
        self.state == AmfConnectionState::Connected
    }

    /// Returns the remote address
    pub fn remote_address(&self) -> SocketAddr {
        self.remote_address
    }

    /// Returns the local address (reflects the OS-assigned port after connect).
    pub fn local_address(&self) -> SocketAddr {
        // If connected, read the actual local address from the association so
        // that the OS-assigned port is always returned correctly.
        if let Some(ref kind) = self.association {
            kind.local_addr()
        } else {
            self.local_address
        }
    }

    /// Returns the association ID if connected
    pub fn association_id(&self) -> Option<i32> {
        self.association_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_amf_connection_config_default() {
        let config = AmfConnectionConfig::default();
        assert_eq!(config.remote_address.port(), 38412);
    }

    #[test]
    fn test_amf_connection_new() {
        let config = AmfConnectionConfig::default();
        let conn = AmfConnection::new(1, config);
        assert_eq!(conn.client_id(), 1);
        assert_eq!(conn.state(), AmfConnectionState::Closed);
        assert!(!conn.is_connected());
    }

    /// The AMF sends a message and ends the association: the message is delivered, then the end
    /// is reported, once.
    #[tokio::test]
    async fn the_last_message_comes_before_the_end_of_the_association() {
        use std::time::Duration;
        let mut server = nextgsim_sctp::SctpServer::bind(
            "127.0.0.1:0".parse().expect("addr"),
            Default::default(),
        )
        .await
        .expect("bind AMF stand-in");
        let config = AmfConnectionConfig {
            local_address: "127.0.0.1:0".parse().expect("addr"),
            remote_address: server.local_addr(),
            ..AmfConnectionConfig::default()
        };
        tokio::spawn(async move {
            while server.num_associations() == 0 {
                let _ = server.recv(Duration::from_millis(5)).await;
            }
            server.send(1, 0, b"last").await.expect("send");
            server.shutdown_association(1).await.expect("shutdown");
            loop {
                let _ = server.recv(Duration::from_millis(5)).await;
            }
        });
        let mut conn = AmfConnection::new(1, config.clone());
        conn.connect(&config).await.expect("connect");
        let mut events = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                // The message can come with the end of the handshake, so read before the wait.
                while let Some(event) = conn.next_event().expect("event") {
                    events.push(event);
                }
                if !conn.is_connected() {
                    break;
                }
                conn.ready().await;
                conn.service().await.expect("service");
            }
        })
        .await
        .expect("the AMF ends the association");
        assert!(
            matches!(
                &events[..],
                [
                    AmfConnectionEvent::MessageReceived { data, .. },
                    AmfConnectionEvent::AssociationDown { client_id: 1 }
                ] if data.data() == b"last"
            ),
            "{events:?}"
        );
        assert!(matches!(conn.next_event(), Ok(None)));
    }

    /// #335, RFC 9260 §5.1.1: the AssociationUp the NGAP task allocates
    /// UE-associated streams from carries the negotiated outbound count -- the
    /// AMF's MIS (2) here, not the gNB's configured 8.
    #[tokio::test]
    async fn association_up_carries_the_negotiated_outbound_streams() {
        use nextgsim_sctp::{SctpServer, SctpServerConfig};
        let mut server = SctpServer::bind(
            "127.0.0.1:0".parse().expect("addr"),
            SctpServerConfig {
                max_inbound_streams: 2,
                max_outbound_streams: 16,
                ..SctpServerConfig::default()
            },
        )
        .await
        .expect("bind AMF stand-in");
        let amf = server.local_addr();
        tokio::spawn(async move {
            while server
                .recv(std::time::Duration::from_millis(10))
                .await
                .is_ok()
            {}
        });
        let config = AmfConnectionConfig {
            local_address: "127.0.0.1:0".parse().expect("addr"),
            remote_address: amf,
            sctp_config: SctpConfig {
                max_outbound_streams: 8,
                max_inbound_streams: 8,
                ..SctpConfig::default()
            },
            ..AmfConnectionConfig::default()
        };
        let mut conn = AmfConnection::new(1, config.clone());
        let event = tokio::time::timeout(std::time::Duration::from_secs(5), conn.connect(&config))
            .await
            .expect("handshake within 5 s")
            .expect("connect");
        match event {
            AmfConnectionEvent::AssociationUp {
                in_streams,
                out_streams,
                ..
            } => {
                assert_eq!(out_streams, 2, "bounded by the AMF's MIS");
                assert_eq!(in_streams, 8);
            }
            other => panic!("expected AssociationUp, got {other:?}"),
        }
    }

    /// #896: NGAP does not go over plain SCTP when DTLS was asked for.
    #[tokio::test]
    async fn the_userspace_transport_refuses_dtls_896() {
        let config = AmfConnectionConfig {
            dtls: Some(DtlsSettings {
                certificate: "/c".into(),
                private_key: "/k".into(),
                ca: "/ca".into(),
                amf_name: "amf.example".into(),
            }),
            ..AmfConnectionConfig::default()
        };
        let mut conn = AmfConnection::new(1, config.clone());
        let error = conn.connect(&config).await.expect_err("no DTLS there");
        assert!(error.to_string().contains("SCTP-AUTH"), "{error}");
        assert_eq!(conn.state(), AmfConnectionState::Closed);
    }

    #[test]
    fn test_amf_connection_state() {
        assert_ne!(
            AmfConnectionState::Connecting,
            AmfConnectionState::Connected
        );
        assert_ne!(AmfConnectionState::Connected, AmfConnectionState::Closing);
        assert_ne!(AmfConnectionState::Closing, AmfConnectionState::Closed);
    }

    /// Kernel transport: the AMF sends messages and hangs up while nobody reads. The end is seen
    /// first, and `next_event` returns every message before it. Skips, saying so, on a host
    /// without kernel SCTP.
    #[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
    #[tokio::test]
    async fn a_kernel_association_that_ended_still_has_its_messages() {
        use socket2::{Domain, Protocol, SockAddr, Socket, Type};
        const IPPROTO_SCTP: i32 = 132;
        let listener = match Socket::new(
            Domain::IPV4,
            Type::STREAM,
            Some(Protocol::from(IPPROTO_SCTP)),
        ) {
            Ok(socket) => socket,
            Err(e) => {
                eprintln!("skipping: no kernel SCTP on this host ({e})");
                return;
            }
        };
        let any: SocketAddr = "127.0.0.1:0".parse().expect("addr");
        listener.bind(&SockAddr::from(any)).expect("bind");
        listener.listen(1).expect("listen");
        let amf = listener.local_addr().expect("address").as_socket();
        let server = std::thread::spawn(move || {
            let (conn, _) = listener.accept().expect("accept");
            for n in 0..5u8 {
                conn.send(&[n; 4]).expect("send");
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        });
        let config = AmfConnectionConfig {
            local_address: any,
            remote_address: amf.expect("inet"),
            sctp_config: SctpConfig {
                backend: SctpBackend::Kernel,
                ..SctpConfig::default()
            },
            ..AmfConnectionConfig::default()
        };
        let mut conn = AmfConnection::new(1, config.clone());
        conn.connect(&config).await.expect("connect");
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !conn.has_ended() {
                conn.ready().await;
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the end is seen");
        for n in 0..5u8 {
            match conn.next_event().expect("event") {
                Some(AmfConnectionEvent::MessageReceived { data, .. }) => {
                    assert_eq!(data.data(), [n; 4]);
                }
                other => panic!("message {n}, got {other:?}"),
            }
        }
        assert!(matches!(
            conn.next_event(),
            Ok(Some(AmfConnectionEvent::AssociationDown { client_id: 1 }))
        ));
        server.join().expect("server thread");
    }
}
