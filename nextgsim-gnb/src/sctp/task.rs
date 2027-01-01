//! SCTP Task Implementation
//!
//! This module implements the SCTP task for the gNB. The SCTP task is responsible for:
//! - Managing SCTP connections to AMF(s)
//! - Handling SCTP association events (up/down)
//! - Routing received NGAP messages to the NGAP task
//! - Sending NGAP messages from the NGAP task to AMF(s)
//!
//! # Message Flow
//!
//! ```text
//! AMF <--SCTP--> SCTP Task <--Channel--> NGAP Task
//! ```
//!
//! The SCTP task receives `SctpMessage` from other tasks and routes NGAP PDUs
//! to the NGAP task via `NgapMessage`.

use nextgsim_common::outcome_guard::OutcomeGuard;
use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::net::SocketAddr;
use std::task::Poll;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::queues::Outbox;
use crate::tasks::{GnbTaskBase, NgapMessage, SctpMessage, Task, TaskMessage};
use nextgsim_common::config::SctpBackendKind;
use nextgsim_common::peer_addr::PeerAddr;
use nextgsim_common::OctetString;
use nextgsim_sctp::{SctpBackend, SctpConfig, SctpError};

use super::amf_connection::{AmfConnection, AmfConnectionConfig, AmfConnectionEvent};

/// How long the gNB waits before reconnecting to an AMF whose association
/// failed or was lost (issue #286).
pub const AMF_RECONNECT_DELAY: Duration = Duration::from_secs(2);

/// How often an AMF named by hostname is re-resolved while its association is
/// up (issue #286). A different answer means the AMF moved (a restarted pod),
/// and the association to the old address is treated as lost.
pub const AMF_RERESOLVE_INTERVAL: Duration = Duration::from_secs(5);

/// Upper bound on one connection attempt (resolve + SCTP association setup).
///
/// The attempt runs off the task loop (#311), so this does not stall other
/// associations; it only bounds how long one black-holed AMF holds its own
/// retry slot. The userspace backend's own INIT timeout is 30 s, so this is a
/// little above it rather than cutting it short.
pub const AMF_CONNECT_TIMEOUT: Duration = Duration::from_secs(35);

/// The result of one connection attempt, sent back to the task loop (#311).
struct ConnectOutcome {
    client_id: i32,
    /// Which attempt this was: an outcome whose attempt is no longer the
    /// current one (the target was closed or replaced meanwhile) is discarded.
    attempt: u64,
    result: Result<(AmfConnection, AmfConnectionEvent), String>,
}

/// The result of one round of hostname re-resolution (#311).
type ReresolveOutcome = Vec<(i32, PeerAddr, std::io::Result<Vec<SocketAddr>>)>;

/// How a target's address is resolved: DNS, or (tests) a fixed answer.
#[derive(Clone, Default)]
struct Resolver {
    #[cfg(test)]
    override_addrs: Option<std::sync::Arc<std::sync::Mutex<Vec<SocketAddr>>>>,
    /// Test seam: a hostname lookup that never answers, as against an
    /// unreachable DNS server.
    #[cfg(test)]
    hang: bool,
    /// Test seam: the next `panics` hostname lookups panic, as a connect task
    /// that dies mid-attempt (#367 review).
    #[cfg(test)]
    panics: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Resolver {
    async fn resolve(&self, remote: &PeerAddr) -> std::io::Result<Vec<SocketAddr>> {
        #[cfg(test)]
        if let PeerAddr::Host(..) = remote {
            if self.hang {
                std::future::pending::<()>().await;
            }
            use std::sync::atomic::Ordering;
            if self
                .panics
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
            {
                panic!("test seam: the resolver panics");
            }
            if let Some(over) = &self.override_addrs {
                let addrs = over.lock().unwrap().clone();
                return if addrs.is_empty() {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "override: none",
                    ))
                } else {
                    Ok(addrs)
                };
            }
        }
        remote.resolve().await
    }
}

/// What the gNB was asked to connect to, kept so it can reconnect (issue #286).
#[derive(Debug, Clone)]
struct AmfTarget {
    local_address: String,
    local_port: u16,
    remote: PeerAddr,
}

/// SCTP Task for managing AMF connections
pub struct SctpTask {
    /// Task base with handles to other tasks
    task_base: GnbTaskBase,
    /// Active AMF connections indexed by client ID
    connections: HashMap<i32, AmfConnection>,
    /// Every AMF this task was asked to connect to and not asked to close,
    /// by client ID. Survives the connection, so a lost one is reconnected.
    targets: HashMap<i32, AmfTarget>,
    /// When each disconnected target is next retried.
    reconnect_due: HashMap<i32, Instant>,
    /// When hostname targets were last re-resolved.
    last_reresolve: Instant,
    reconnect_delay: Duration,
    reresolve_interval: Duration,
    connect_timeout: Duration,
    resolver: Resolver,
    /// Targets with a connection attempt in flight, and that attempt's number.
    connecting: HashMap<i32, u64>,
    next_attempt: u64,
    connect_tx: mpsc::UnboundedSender<ConnectOutcome>,
    connect_rx: mpsc::UnboundedReceiver<ConnectOutcome>,
    /// Whether a re-resolution round is in flight; one at a time.
    reresolving: bool,
    reresolve_tx: mpsc::UnboundedSender<ReresolveOutcome>,
    reresolve_rx: mpsc::UnboundedReceiver<ReresolveOutcome>,
    /// The SCTP transport parameters of each association.
    sctp_config: SctpConfig,
    /// What the NGAP task gets, in this order. This task never waits for it, because the NGAP
    /// task may be waiting for room in the queue of this one (#902). With a full outbox the
    /// messages of the AMFs stay in the associations, and SCTP's receiver window slows the AMFs.
    to_ngap: Outbox<NgapMessage>,
    /// The connections that may hold messages which were not read yet.
    unread: BTreeSet<i32>,
}

impl SctpTask {
    /// Creates a new SCTP task
    pub fn new(task_base: GnbTaskBase) -> Self {
        // The gNB's settings on top of the transport's defaults. The backend stays userspace so
        // that all existing deployments are unchanged unless they ask for the kernel.
        let detection = task_base.config.sctp_failure_detection;
        let sctp_config = SctpConfig {
            backend: match task_base.config.sctp_backend {
                SctpBackendKind::Userspace => SctpBackend::Userspace,
                SctpBackendKind::Kernel => SctpBackend::Kernel,
            },
            heartbeat_interval: Duration::from_millis(detection.heartbeat_interval_ms),
            rto_initial_ms: detection.rto_initial_ms,
            rto_min_ms: detection.rto_min_ms,
            rto_max_ms: detection.rto_max_ms,
            max_association_retrans: detection.max_retransmissions,
            ..SctpConfig::default()
        };
        let (connect_tx, connect_rx) = mpsc::unbounded_channel();
        let (reresolve_tx, reresolve_rx) = mpsc::unbounded_channel();
        Self {
            to_ngap: Outbox::new("NGAP", &task_base.ngap_tx, &task_base.signalling_backlogs),
            task_base,
            connections: HashMap::new(),
            targets: HashMap::new(),
            reconnect_due: HashMap::new(),
            last_reresolve: Instant::now(),
            reconnect_delay: AMF_RECONNECT_DELAY,
            reresolve_interval: AMF_RERESOLVE_INTERVAL,
            connect_timeout: AMF_CONNECT_TIMEOUT,
            resolver: Resolver::default(),
            connecting: HashMap::new(),
            next_attempt: 0,
            connect_tx,
            connect_rx,
            reresolving: false,
            reresolve_tx,
            reresolve_rx,
            sctp_config,
            unread: BTreeSet::new(),
        }
    }

    /// A connection failed or was lost: tell NGAP (which releases the AMF's UE
    /// contexts and re-runs NG Setup once the association is back), drop the
    /// connection and schedule a reconnect if the target is still wanted.
    ///
    /// Before issue #286 there was no reconnect at all: a gNB whose AMF
    /// restarted stayed disconnected until it was itself restarted.
    ///
    /// NGAP gets the messages that arrived before the end first, even when its outbox is full:
    /// they are at most one receive buffer, and nothing more comes from this connection.
    fn on_link_lost(&mut self, client_id: i32) {
        self.unread.remove(&client_id);
        if let Some(mut connection) = self.connections.remove(&client_id) {
            loop {
                match connection.next_event() {
                    Ok(Some(AmfConnectionEvent::MessageReceived {
                        client_id,
                        stream,
                        data,
                    })) => self.route_ngap_pdu(client_id, stream, data),
                    Ok(Some(AmfConnectionEvent::AssociationDown { .. }) | None) | Err(_) => break,
                    Ok(Some(_)) => {}
                }
            }
        }
        self.route_association_down(client_id);
        if self.targets.contains_key(&client_id) {
            self.reconnect_due
                .insert(client_id, Instant::now() + self.reconnect_delay);
        }
    }

    /// Reconnect due targets, and re-resolve connected hostname targets to
    /// detect an AMF that moved (issue #286).
    ///
    /// Neither waits on the network here (#311): a reconnect spawns its attempt
    /// ([`Self::connect_target`]) and a re-resolution round runs as its own task,
    /// whose answer comes back through [`Self::apply_reresolution`]. This loop
    /// also carries every other association's NGAP traffic, and a DNS lookup or
    /// SCTP INIT toward a black-holed AMF used to stall it for seconds.
    async fn maintain_targets(&mut self) {
        let now = Instant::now();
        let due: Vec<i32> = self
            .reconnect_due
            .iter()
            .filter(|(_, at)| **at <= now)
            .map(|(id, _)| *id)
            .collect();
        for client_id in due {
            self.reconnect_due.remove(&client_id);
            if self.targets.contains_key(&client_id) && !self.connections.contains_key(&client_id) {
                self.connect_target(client_id).await;
            }
        }

        if self.reresolving || now.duration_since(self.last_reresolve) < self.reresolve_interval {
            return;
        }
        self.last_reresolve = now;
        let named: Vec<(i32, PeerAddr)> = self
            .targets
            .iter()
            .filter(|(id, t)| t.remote.is_hostname() && self.connections.contains_key(id))
            .map(|(id, t)| (*id, t.remote.clone()))
            .collect();
        if named.is_empty() {
            return;
        }
        self.reresolving = true;
        let resolver = self.resolver.clone();
        // An empty round if the task ends without reporting, so `reresolving`
        // is cleared whatever happens to it (#342 review).
        let report = OutcomeGuard::new(self.reresolve_tx.clone(), Vec::new());
        tokio::spawn(async move {
            let mut out = Vec::with_capacity(named.len());
            for (client_id, remote) in named {
                let result = resolver.resolve(&remote).await;
                out.push((client_id, remote, result));
            }
            report.send(out);
        });
    }

    /// When [`Self::maintain_targets`] next has something to do.
    fn next_maintenance(&self) -> Option<Instant> {
        let named = |(id, t): (&i32, &AmfTarget)| {
            t.remote.is_hostname() && self.connections.contains_key(id)
        };
        let reresolve = (!self.reresolving && self.targets.iter().any(named))
            .then(|| self.last_reresolve + self.reresolve_interval);
        self.reconnect_due.values().copied().chain(reresolve).min()
    }

    /// Act on one round of re-resolution: an association whose AMF now
    /// resolves elsewhere is treated as lost and reconnected (issue #286).
    async fn apply_reresolution(&mut self, results: ReresolveOutcome) {
        self.reresolving = false;
        for (client_id, remote, result) in results {
            // A lookup failure is not evidence the AMF moved (the record can be
            // briefly absent while a pod turns over); only a different answer is.
            let Ok(addrs) = result else {
                continue;
            };
            // The answer is for the target as it was when the round started.
            if self.targets.get(&client_id).map(|t| &t.remote) != Some(&remote) {
                continue;
            }
            let Some(current) = self
                .connections
                .get(&client_id)
                .map(AmfConnection::remote_address)
            else {
                continue;
            };
            if !addrs.contains(&current) {
                warn!(
                    "AMF {} ({}) now resolves to {:?}, not {}: the association to the old \
                     address is treated as lost and the gNB reconnects",
                    client_id, remote, addrs, current
                );
                // Dropped, not shut down: the old address no longer answers,
                // and a graceful SHUTDOWN would wait for it to time out.
                self.on_link_lost(client_id);
                // Reconnect now: the new address is already known.
                self.reconnect_due.insert(client_id, Instant::now());
            }
        }
    }

    /// Handles a connection request
    async fn handle_connection_request(
        &mut self,
        client_id: i32,
        local_address: String,
        local_port: u16,
        remote_address: String,
        remote_port: u16,
        ppid: u32,
    ) {
        info!(
            "SCTP connection request: {}:{} -> {}:{} (client_id: {}, ppid: {})",
            local_address, local_port, remote_address, remote_port, client_id, ppid
        );

        let remote = match PeerAddr::parse(&remote_address, remote_port) {
            Ok(PeerAddr::Literal(sa)) => PeerAddr::Literal(SocketAddr::new(sa.ip(), remote_port)),
            Ok(PeerAddr::Host(h, _)) => PeerAddr::Host(h, remote_port),
            Err(e) => {
                error!("Invalid remote AMF address {remote_address}: {e}");
                return;
            }
        };
        self.targets.insert(
            client_id,
            AmfTarget {
                local_address,
                local_port,
                remote,
            },
        );
        self.reconnect_due.remove(&client_id);
        // A request for a target replaces it: an attempt still in flight for the
        // previous one is now stale and its outcome is discarded.
        self.connecting.remove(&client_id);
        // So is a live association to the previous target. It was replaced by the
        // new one without a close, leaving the old association up at the AMF
        // (#342 review). Its loss is reported to NGAP, and the SHUTDOWN runs off
        // the loop.
        if let Some(mut old) = self.connections.remove(&client_id) {
            info!("AMF {client_id}: closing the association the new request replaces");
            self.route_association_down(client_id);
            tokio::spawn(async move {
                let _ = old.close().await;
            });
        }
        self.connect_target(client_id).await;
    }

    /// Start one connection attempt to a stored target, resolving its address
    /// afresh (issue #286). The attempt runs as its own task (#311) and reports
    /// back through [`Self::on_connect_outcome`]; a failure is reported to NGAP
    /// and retried after [`AMF_RECONNECT_DELAY`].
    ///
    /// At most one attempt per target is in flight.
    async fn connect_target(&mut self, client_id: i32) {
        if self.connecting.contains_key(&client_id) {
            return;
        }
        let Some(target) = self.targets.get(&client_id).cloned() else {
            return;
        };
        let local_address = target.local_address;
        let local_port = target.local_port;

        let local_addr: SocketAddr = match format!("{local_address}:{local_port}").parse() {
            Ok(addr) => addr,
            Err(e) => {
                error!(
                    "Invalid local address {}:{}: {}",
                    local_address, local_port, e
                );
                return;
            }
        };

        // The client ids of the configured AMFs are their places in `amf_configs`; an AMF the
        // NGAP task adds later has a higher one. The configuration check has refused what does
        // not parse.
        let secondary_addresses = self
            .task_base
            .config
            .amf_configs
            .get(client_id as usize)
            .map(|amf| amf.secondary_socket_addrs(local_addr.ip()))
            .transpose()
            .unwrap_or_else(|e| {
                warn!("AMF {client_id}: {e}; only its first address is used");
                None
            })
            .unwrap_or_default();

        // The start has checked it (#896). Without it nothing is sent.
        let dtls = super::n2_dtls_settings(
            &self.task_base.config,
            usize::try_from(client_id).unwrap_or(usize::MAX),
        );

        self.next_attempt += 1;
        let attempt = self.next_attempt;
        self.connecting.insert(client_id, attempt);
        let resolver = self.resolver.clone();
        // A failed attempt if the task ends without reporting, so the target
        // leaves `connecting` and is retried (#342 review).
        let report = OutcomeGuard::new(
            self.connect_tx.clone(),
            ConnectOutcome {
                client_id,
                attempt,
                result: Err("the connection attempt ended without an outcome".to_string()),
            },
        );
        let connect_timeout = self.connect_timeout;
        let sctp_config = self.sctp_config.clone();
        let remote = target.remote;
        tokio::spawn(async move {
            let work = async {
                let dtls = dtls?;
                let remote_addr = match resolver.resolve(&remote).await {
                    Ok(addrs) => addrs[0],
                    Err(e) => return Err(format!("{remote} does not resolve yet: {e}")),
                };
                if remote.is_hostname() {
                    info!("AMF {} ({}) resolved to {}", client_id, remote, remote_addr);
                }
                let conn_config = AmfConnectionConfig {
                    local_address: local_addr,
                    remote_address: remote_addr,
                    secondary_addresses,
                    sctp_config,
                    dtls,
                };
                let mut connection = AmfConnection::new(client_id, conn_config.clone());
                match connection.connect(&conn_config).await {
                    Ok(event) => Ok((connection, event)),
                    Err(e) => Err(format!("connect to {remote_addr}: {e}")),
                }
            };
            let result = match tokio::time::timeout(connect_timeout, work).await {
                Ok(r) => r,
                Err(_) => Err(format!(
                    "{remote}: no association within {connect_timeout:?}"
                )),
            };
            report.send(ConnectOutcome {
                client_id,
                attempt,
                result,
            });
        });
    }

    /// A connection attempt finished (#311).
    async fn on_connect_outcome(&mut self, outcome: ConnectOutcome) {
        let ConnectOutcome {
            client_id,
            attempt,
            result,
        } = outcome;
        let current = self.connecting.get(&client_id) == Some(&attempt)
            && self.targets.contains_key(&client_id);
        if !current {
            // The target was closed or replaced while this attempt ran.
            if let Ok((mut connection, _)) = result {
                debug!("AMF {client_id}: discarding the association of a superseded attempt");
                // Closed off the loop: the SHUTDOWN waits on the peer, and nothing
                // peer-dependent is awaited in the task loop (#311, #342 review).
                tokio::spawn(async move {
                    let _ = connection.close().await;
                });
            }
            return;
        }
        self.connecting.remove(&client_id);
        match result {
            Ok((connection, event)) => {
                self.connections.insert(client_id, connection);
                // The AMF's first message may have come with the end of the handshake.
                self.unread.insert(client_id);
                if let AmfConnectionEvent::AssociationUp {
                    client_id,
                    association_id,
                    in_streams,
                    out_streams,
                } = event
                {
                    self.route_association_up(client_id, association_id, in_streams, out_streams);
                }
            }
            Err(e) => {
                warn!(
                    "AMF {}: connection attempt failed ({}); retrying in {:?}",
                    client_id, e, self.reconnect_delay
                );
                // Notify NGAP task of connection failure, and retry.
                self.on_link_lost(client_id);
            }
        }
    }

    /// Handles a connection close request
    async fn handle_connection_close(&mut self, client_id: i32) {
        info!("SCTP connection close request (client_id: {})", client_id);
        // An attempt still in flight is now stale, and the target is not wanted any more.
        self.connecting.remove(&client_id);
        self.targets.remove(&client_id);
        self.reconnect_due.remove(&client_id);
        self.unread.remove(&client_id);

        if let Some(mut connection) = self.connections.remove(&client_id) {
            // Off the loop: the SHUTDOWN waits for the peer (#311).
            tokio::spawn(async move {
                if let Err(e) = connection.close().await {
                    warn!("Error closing connection {}: {}", client_id, e);
                }
            });
            // Notify NGAP task
            self.route_association_down(client_id);
        } else {
            warn!("Connection not found for client_id: {}", client_id);
        }
    }

    /// Handles an association setup event (internal)
    async fn handle_association_setup(
        &mut self,
        client_id: i32,
        association_id: i32,
        in_streams: u16,
        out_streams: u16,
    ) {
        debug!(
            "SCTP association setup (client_id: {}, association_id: {}, in: {}, out: {})",
            client_id, association_id, in_streams, out_streams
        );

        // Route to NGAP task
        self.route_association_up(client_id, association_id, in_streams, out_streams);
    }

    /// Handles an association shutdown event (internal)
    async fn handle_association_shutdown(&mut self, client_id: i32) {
        debug!("SCTP association shutdown (client_id: {})", client_id);

        // Remove the connection
        self.connections.remove(&client_id);

        // Route to NGAP task
        self.route_association_down(client_id);
    }

    /// Handles a received message from AMF
    async fn handle_receive_message(&mut self, client_id: i32, stream: u16, buffer: OctetString) {
        debug!(
            "SCTP received {} bytes on stream {} (client_id: {})",
            buffer.len(),
            stream,
            client_id
        );

        // Route the NGAP PDU to the NGAP task
        self.route_ngap_pdu(client_id, stream, buffer);
    }

    /// Handles a send message request
    async fn handle_send_message(&mut self, client_id: i32, stream: u16, buffer: OctetString) {
        debug!(
            "SCTP sending {} bytes on stream {} (client_id: {})",
            buffer.len(),
            stream,
            client_id
        );

        if let Some(connection) = self.connections.get_mut(&client_id) {
            let sent = connection.send(stream, buffer.data()).await;
            if let Err(e @ SctpError::MessageTooLong { .. }) = &sent {
                // The other UEs of the association are not hurt by one message.
                error!("A message to the AMF is not sent (client_id: {client_id}): {e}");
            } else if let Err(e) = sent {
                error!(
                    "Failed to send message to AMF (client_id: {}): {}",
                    client_id, e
                );
                // Connection may be broken, notify NGAP task and reconnect
                self.on_link_lost(client_id);
            }
        } else {
            warn!("Connection not found for client_id: {}", client_id);
        }
    }

    /// Handles an unhandled SCTP notification
    fn handle_unhandled_notification(&self, client_id: i32) {
        warn!("Unhandled SCTP notification (client_id: {})", client_id);
    }

    /// Routes an association up event to the NGAP task
    fn route_association_up(
        &mut self,
        client_id: i32,
        association_id: i32,
        in_streams: u16,
        out_streams: u16,
    ) {
        self.to_ngap.send(NgapMessage::SctpAssociationUp {
            client_id,
            association_id,
            in_streams,
            out_streams,
        });
    }

    /// Routes an association down event to the NGAP task
    fn route_association_down(&mut self, client_id: i32) {
        self.to_ngap
            .send(NgapMessage::SctpAssociationDown { client_id });
    }

    /// Routes a received NGAP PDU to the NGAP task
    fn route_ngap_pdu(&mut self, client_id: i32, stream: u16, pdu: OctetString) {
        self.to_ngap.send(NgapMessage::ReceiveNgapPdu {
            client_id,
            stream,
            pdu,
        });
    }

    /// Wait until one of the connections has something to do.
    async fn any_ready(connections: &HashMap<i32, AmfConnection>) {
        let mut waits: Vec<_> = connections.values().map(|c| Box::pin(c.ready())).collect();
        std::future::poll_fn(|cx| {
            if waits
                .iter_mut()
                .any(|wait| wait.as_mut().poll(cx).is_ready())
            {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
        .await;
    }

    /// Take in what has arrived on every connection and run the SCTP timers.
    async fn service_connections(&mut self) {
        let mut lost = Vec::new();
        for (client_id, connection) in &mut self.connections {
            if let Err(e) = connection.service().await {
                error!("Error polling connection {client_id}: {e}");
                lost.push(*client_id);
            } else if connection.has_ended() {
                // `ready` of an ended association returns at once. Kept until NGAP has room, it
                // would have the loop turn without a pause, and NGAP might never run.
                lost.push(*client_id);
            }
            self.unread.insert(*client_id);
        }
        for client_id in lost {
            self.on_link_lost(client_id);
        }
    }

    /// Read the messages that have arrived, one of each connection in turn, while there is room
    /// in [`Self::to_ngap`].
    fn read_messages(&mut self) {
        while !self.unread.is_empty() {
            for client_id in self.unread.clone() {
                if self.to_ngap.is_full() {
                    return;
                }
                let event = match self.connections.get_mut(&client_id) {
                    Some(connection) => connection.next_event(),
                    None => Ok(None),
                };
                match event {
                    Ok(Some(AmfConnectionEvent::MessageReceived {
                        client_id,
                        stream,
                        data,
                    })) => self.route_ngap_pdu(client_id, stream, data),
                    Ok(Some(AmfConnectionEvent::AssociationDown { client_id })) => {
                        self.on_link_lost(client_id);
                    }
                    Ok(Some(AmfConnectionEvent::UnhandledNotification { client_id })) => {
                        self.handle_unhandled_notification(client_id);
                    }
                    // Already handled during connect
                    Ok(Some(AmfConnectionEvent::AssociationUp { .. })) => {}
                    Ok(None) => {
                        self.unread.remove(&client_id);
                    }
                    Err(e) => {
                        error!("Error reading connection {}: {}", client_id, e);
                        self.on_link_lost(client_id);
                    }
                }
            }
        }
    }
}

#[async_trait::async_trait]
impl Task for SctpTask {
    type Message = SctpMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("SCTP task started");

        loop {
            self.read_messages();
            let maintenance = self.next_maintenance();
            tokio::select! {
                // Handle incoming task messages
                msg = rx.recv() => {
                    match msg {
                        Some(TaskMessage::Message(sctp_msg)) => {
                            match sctp_msg {
                                SctpMessage::ConnectionRequest {
                                    client_id,
                                    local_address,
                                    local_port,
                                    remote_address,
                                    remote_port,
                                    ppid,
                                } => {
                                    self.handle_connection_request(
                                        client_id,
                                        local_address,
                                        local_port,
                                        remote_address,
                                        remote_port,
                                        ppid,
                                    )
                                    .await;
                                }
                                SctpMessage::ConnectionClose { client_id } => {
                                    self.handle_connection_close(client_id).await;
                                }
                                SctpMessage::AssociationSetup {
                                    client_id,
                                    association_id,
                                    in_streams,
                                    out_streams,
                                } => {
                                    self.handle_association_setup(
                                        client_id,
                                        association_id,
                                        in_streams,
                                        out_streams,
                                    )
                                    .await;
                                }
                                SctpMessage::AssociationShutdown { client_id } => {
                                    self.handle_association_shutdown(client_id).await;
                                }
                                SctpMessage::ReceiveMessage {
                                    client_id,
                                    stream,
                                    buffer,
                                } => {
                                    self.handle_receive_message(client_id, stream, buffer).await;
                                }
                                SctpMessage::SendMessage {
                                    client_id,
                                    stream,
                                    buffer,
                                } => {
                                    self.handle_send_message(client_id, stream, buffer).await;
                                }
                                SctpMessage::UnhandledNotification { client_id } => {
                                    self.handle_unhandled_notification(client_id);
                                }
                            }
                        }
                        Some(TaskMessage::Shutdown) => {
                            info!("SCTP task received shutdown signal");
                            break;
                        }
                        None => {
                            info!("SCTP task channel closed");
                            break;
                        }
                    }
                }

                // A connection attempt finished (#311).
                Some(outcome) = self.connect_rx.recv() => {
                    self.on_connect_outcome(outcome).await;
                }

                // A re-resolution round finished (#311).
                Some(results) = self.reresolve_rx.recv() => {
                    self.apply_reresolution(results).await;
                }

                // A connection has something to read, or an SCTP timer ran out (#894).
                () = Self::any_ready(&self.connections) => {
                    self.service_connections().await;
                }

                // The NGAP task has room.
                () = self.to_ngap.deliver_next() => {}

                () = async {
                    match maintenance {
                        Some(at) => tokio::time::sleep_until(at.into()).await,
                        None => std::future::pending().await,
                    }
                } => {
                    self.maintain_targets().await;
                }
            }
        }

        // Cleanup: close all connections
        info!(
            "SCTP task shutting down, closing {} connections",
            self.connections.len()
        );
        // At the same time: an AMF that does not answer takes the whole time that the
        // shutdown of the gNB has.
        let mut closing = tokio::task::JoinSet::new();
        for (client_id, mut connection) in self.connections.drain() {
            closing.spawn(async move {
                if let Err(e) = connection.close().await {
                    warn!(
                        "Error closing connection {} during shutdown: {}",
                        client_id, e
                    );
                }
            });
        }
        while closing.join_next().await.is_some() {}

        info!("SCTP task stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queues::OUTBOX_LIMIT;
    use crate::tasks::{GnbTaskBase, DEFAULT_CHANNEL_CAPACITY};
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;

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
    fn test_sctp_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let task = SctpTask::new(task_base);
        assert!(task.connections.is_empty());
    }

    #[tokio::test]
    async fn test_sctp_task_routes_to_ngap() {
        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = SctpTask::new(task_base.clone());

        // Simulate routing an NGAP PDU
        let pdu = OctetString::from_slice(&[0x00, 0x15, 0x00, 0x2f]);
        task.route_ngap_pdu(1, 0, pdu.clone());

        // Verify NGAP task received the message
        match ngap_rx.recv().await {
            Some(TaskMessage::Message(NgapMessage::ReceiveNgapPdu {
                client_id,
                stream,
                pdu: received_pdu,
            })) => {
                assert_eq!(client_id, 1);
                assert_eq!(stream, 0);
                assert_eq!(received_pdu.data(), pdu.data());
            }
            _ => panic!("Expected ReceiveNgapPdu message"),
        }
    }

    #[tokio::test]
    async fn test_sctp_task_routes_association_up() {
        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = SctpTask::new(task_base.clone());

        // Simulate association up
        task.route_association_up(1, 100, 2, 2);

        // Verify NGAP task received the message
        match ngap_rx.recv().await {
            Some(TaskMessage::Message(NgapMessage::SctpAssociationUp {
                client_id,
                association_id,
                in_streams,
                out_streams,
            })) => {
                assert_eq!(client_id, 1);
                assert_eq!(association_id, 100);
                assert_eq!(in_streams, 2);
                assert_eq!(out_streams, 2);
            }
            _ => panic!("Expected SctpAssociationUp message"),
        }
    }

    /// Wait for the next association up/down event on `ngap_rx`.
    async fn next_association_event(
        ngap_rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>,
    ) -> NgapMessage {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match ngap_rx.recv().await {
                    Some(TaskMessage::Message(
                        m @ (NgapMessage::SctpAssociationUp { .. }
                        | NgapMessage::SctpAssociationDown { .. }),
                    )) => break m,
                    Some(_) => continue,
                    None => panic!("NGAP channel closed"),
                }
            }
        })
        .await
        .expect("an association event")
    }

    /// Run a userspace SCTP server (the AMF stand-in) at `addr` until dropped.
    async fn amf_stand_in(addr: SocketAddr) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let mut server = nextgsim_sctp::SctpServer::bind(addr, Default::default())
            .await
            .expect("bind AMF stand-in");
        let bound = server.local_addr();
        let handle = tokio::spawn(async move {
            loop {
                let _ = server.recv(Duration::from_millis(50)).await;
            }
        });
        (bound, handle)
    }

    /// #286: an AMF named by hostname that comes back at a NEW address (a
    /// restarted pod) is found again with no gNB restart.
    ///
    /// The gNB associates with the AMF at A. The AMF moves to B, and the name
    /// now resolves to B. The SCTP task notices on its periodic re-resolution,
    /// reports the association to A as down (NGAP releases that AMF's UEs), and
    /// reconnects to B (NGAP then re-runs NG Setup on the new association).
    /// Before #286 the address was fixed at startup and nothing reconnected.
    #[tokio::test]
    async fn an_amf_named_by_hostname_is_reconnected_at_its_new_address() {
        let (a, a_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        task.reconnect_delay = Duration::from_millis(100);
        task.reresolve_interval = Duration::from_millis(200);
        let dns = std::sync::Arc::new(std::sync::Mutex::new(vec![a]));
        task.resolver.override_addrs = Some(dns.clone());

        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move { task.run(rx).await });
        tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
            client_id: 0,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: "amf.test".into(),
            remote_port: a.port(),
            ppid: nextgsim_sctp::NGAP_PPID,
        }))
        .await
        .unwrap();
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationUp { client_id: 0, .. }
        ));

        // The AMF restarts elsewhere: B comes up, A is gone, and the name now
        // points at B. B is another port on 127.0.0.1 rather than another
        // loopback IP: re-resolution compares whole socket addresses and a
        // connection uses the resolved one as is, so a new port is a new address
        // to the code under test, and macOS has no 127.0.0.2 (#711). B binds
        // while A still holds its port, so the two cannot coincide.
        let (b, _b_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        assert_ne!(a, b, "the AMF's new address differs from its old one");
        a_task.abort();
        *dns.lock().unwrap() = vec![b];

        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationDown { client_id: 0 }
        ));
        assert!(
            matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationUp { client_id: 0, .. }
            ),
            "the gNB must reconnect to the AMF's new address"
        );
        tx.send(TaskMessage::Shutdown).await.unwrap();
        let _ = runner.await;
    }

    /// #1126: AMFs that do not answer the SHUTDOWN do not add up their waits of 5 s, so
    /// that those after them have theirs within the time that the gNB has.
    #[tokio::test]
    async fn the_associations_are_shut_down_at_the_same_time_1126() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move { task.run(rx).await });
        let mut silent = Vec::new();
        for client_id in 0..2 {
            let (amf, amf_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
            tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
                client_id,
                local_address: "127.0.0.1".into(),
                local_port: 0,
                remote_address: amf.ip().to_string(),
                remote_port: amf.port(),
                ppid: nextgsim_sctp::NGAP_PPID,
            }))
            .await
            .unwrap();
            assert!(matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationUp { .. }
            ));
            amf_task.abort();
            let _ = amf_task.await;
            // A port that nobody reads, not one that refuses the packets.
            silent.push(std::net::UdpSocket::bind(amf).expect("the AMF's port"));
        }
        tx.send(TaskMessage::Shutdown).await.unwrap();
        tokio::time::timeout(Duration::from_secs(8), runner)
            .await
            .expect("one wait, not two")
            .unwrap();
    }

    /// #338: an AMF that restarts at the SAME address silently drops the old
    /// association's packets (sctp-proto answers no out-of-the-blue packet).
    /// The gNB's unanswered DATA exhausts Association.Max.Retrans (RFC 9260
    /// §8.1), the association is reported down to NGAP, and the gNB
    /// reconnects to the restarted AMF. Before, sctp-proto retransmitted
    /// forever and the poll path swallowed any loss, so the association stayed
    /// up for good.
    #[tokio::test]
    async fn an_amf_restarted_at_the_same_address_is_detected_and_reconnected() {
        let (a, a_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        task.reconnect_delay = Duration::from_millis(100);
        task.sctp_config = SctpConfig {
            rto_initial_ms: 300,
            rto_min_ms: 300,
            rto_max_ms: 400,
            max_association_retrans: 3,
            ..SctpConfig::default()
        };
        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move { task.run(rx).await });
        tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
            client_id: 0,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: a.ip().to_string(),
            remote_port: a.port(),
            ppid: nextgsim_sctp::NGAP_PPID,
        }))
        .await
        .unwrap();
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationUp { client_id: 0, .. }
        ));

        // The AMF restarts in place: same address, a fresh endpoint that knows
        // nothing of the old association.
        a_task.abort();
        let _ = a_task.await;
        let (a2, _a2_task) = amf_stand_in(a).await;
        assert_eq!(a2, a);
        tx.send(TaskMessage::Message(SctpMessage::SendMessage {
            client_id: 0,
            stream: 0,
            buffer: OctetString::from_slice(&[0x00, 0x15]),
        }))
        .await
        .unwrap();

        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationDown { client_id: 0 }
        ));
        assert!(
            matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationUp { client_id: 0, .. }
            ),
            "the gNB must reconnect to the restarted AMF"
        );
        tx.send(TaskMessage::Shutdown).await.unwrap();
        let _ = runner.await;
    }

    /// CRC32c (Castagnoli, reflected), as RFC 9260 Appendix A computes it.
    fn crc32c(data: &[u8]) -> u32 {
        !data.iter().fold(!0u32, |crc, &b| {
            (0..8).fold(crc ^ u32::from(b), |c, _| {
                (c >> 1) ^ if c & 1 != 0 { 0x82F6_3B78 } else { 0 }
            })
        })
    }

    /// The ABORT, cause "Out of Resource", that answers `packet` of the gNB with this tag.
    fn abort_for(packet: &[u8], gnb_tag: [u8; 4]) -> Vec<u8> {
        let mut abort = [&packet[2..4], &packet[0..2], &gnb_tag[..], &[0; 4]].concat();
        abort.extend_from_slice(&[6, 0, 0, 8, 0, 4, 0, 4]);
        let crc = crc32c(&abort);
        abort[8..12].copy_from_slice(&crc.to_le_bytes());
        abort
    }

    /// Carry packets between a gNB and `amf`, and send the gNB an ABORT once it is told to and
    /// the gNB has acknowledged the first `messages` DATA chunks.
    async fn relay_that_aborts_after(
        amf: SocketAddr,
        messages: u32,
    ) -> (SocketAddr, mpsc::Sender<()>) {
        let socket = tokio::net::UdpSocket::bind("127.0.0.1:0")
            .await
            .expect("bind the relay");
        let bound = socket.local_addr().expect("address");
        let (tx, mut abort_now) = mpsc::channel(1);
        tokio::spawn(async move {
            let mut buf = vec![0u8; 65536];
            let mut gnb = None;
            let mut gnb_tag = [0u8; 4];
            let mut from_gnb = Vec::new();
            let tsn = |field: &[u8]| u32::from_be_bytes(field.try_into().expect("4 octets"));
            // The TSN of the AMF's first DATA (INIT ACK, RFC 9260 §3.3.3), and whether the gNB
            // has acknowledged all of them (SACK, §3.3.4).
            let mut first = 0;
            let mut acknowledged = false;
            let mut told = false;
            loop {
                tokio::select! {
                    received = socket.recv_from(&mut buf) => {
                        let Ok((n, from)) = received else { continue };
                        if from == amf {
                            gnb_tag.copy_from_slice(&buf[4..8]);
                            if buf[12] == 2 {
                                first = tsn(&buf[28..32]);
                            }
                            let _ = socket.send_to(&buf[..n], gnb.expect("a gNB")).await;
                        } else {
                            gnb = Some(from);
                            if buf[12] == 3 {
                                let count = tsn(&buf[16..20]).wrapping_sub(first).wrapping_add(1);
                                acknowledged = count == messages;
                            }
                            from_gnb = buf[..n].to_vec();
                            let _ = socket.send_to(&buf[..n], amf).await;
                        }
                    }
                    Some(()) = abort_now.recv() => told = true,
                }
                if told && acknowledged {
                    told = false;
                    let abort = abort_for(&from_gnb, gnb_tag);
                    let _ = socket.send_to(&abort, gnb.expect("a gNB")).await;
                }
            }
        });
        (bound, tx)
    }

    /// Carry packets between a gNB and `amf`, but answer the gNB's first DATA with an ABORT,
    /// cause "Out of Resource" (RFC 9260 §3.3.10.4), and drop that DATA.
    async fn relay_that_aborts_once(amf: SocketAddr) -> SocketAddr {
        let socket = tokio::net::UdpSocket::bind("127.0.0.1:0")
            .await
            .expect("bind the relay");
        let bound = socket.local_addr().expect("address");
        tokio::spawn(async move {
            let mut buf = vec![0u8; 65536];
            let mut gnb = None;
            let mut gnb_tag = [0u8; 4];
            let mut aborted = false;
            while let Ok((n, from)) = socket.recv_from(&mut buf).await {
                if from == amf {
                    gnb_tag.copy_from_slice(&buf[4..8]);
                    let _ = socket.send_to(&buf[..n], gnb.expect("a gNB")).await;
                    continue;
                }
                gnb = Some(from);
                if aborted || buf[12] != 0 {
                    let _ = socket.send_to(&buf[..n], amf).await;
                    continue;
                }
                aborted = true;
                let abort = abort_for(&buf, gnb_tag);
                let _ = socket.send_to(&abort, from).await;
            }
        });
        bound
    }

    /// An AMF that ends the association with an ABORT "Out of Resource" (RFC 9260 §3.3.10.4)
    /// gets a new one: the gNB connects again and sends NG Setup on it (TS 38.413 §8.7.1).
    /// The SCTP and the NGAP task run together, as in the gNB.
    #[tokio::test]
    async fn after_an_abort_out_of_resource_the_gnb_connects_again_and_sends_ng_setup() {
        let mut server =
            nextgsim_sctp::SctpServer::bind("127.0.0.1:0".parse().unwrap(), Default::default())
                .await
                .expect("bind AMF stand-in");
        let amf = server.local_addr();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        server.set_event_sender(ev_tx);
        let _amf_task = tokio::spawn(async move {
            loop {
                let _ = server.recv(Duration::from_millis(20)).await;
            }
        });
        let relay = relay_that_aborts_once(amf).await;

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut sctp = SctpTask::new(task_base.clone());
        sctp.reconnect_delay = Duration::from_millis(100);
        let mut ngap = crate::ngap::NgapTask::new(task_base.clone());
        let sctp_runner = tokio::spawn(async move { sctp.run(sctp_rx).await });
        // What the SCTP task reports passes through here on its way to the NGAP task.
        let (to_ngap, from_sctp) = mpsc::channel(16);
        let ngap_runner = tokio::spawn(async move { ngap.run(from_sctp).await });
        let (link_tx, mut link_rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Some(message) = ngap_rx.recv().await {
                match &message {
                    TaskMessage::Message(NgapMessage::SctpAssociationUp { .. }) => {
                        let _ = link_tx.send("up");
                    }
                    TaskMessage::Message(NgapMessage::SctpAssociationDown { .. }) => {
                        let _ = link_tx.send("down");
                    }
                    _ => {}
                }
                if to_ngap.send(message).await.is_err() {
                    break;
                }
            }
        });

        let request = SctpMessage::ConnectionRequest {
            client_id: 0,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: relay.ip().to_string(),
            remote_port: relay.port(),
            ppid: nextgsim_sctp::NGAP_PPID,
        };
        let to_sctp = &task_base.sctp_tx;
        to_sctp.send(request).await.unwrap();

        // The first NG Setup Request was dropped with the ABORT, so the one that arrives is
        // the one on the second association.
        let mut associations = 0;
        let (on, message) = tokio::time::timeout(Duration::from_secs(4), async {
            loop {
                match ev_rx.recv().await.expect("the AMF stand-in runs") {
                    nextgsim_sctp::ServerEvent::NewAssociation { association_id, .. } => {
                        associations = association_id;
                    }
                    nextgsim_sctp::ServerEvent::DataReceived {
                        association_id,
                        message,
                    } => break (association_id, message),
                    nextgsim_sctp::ServerEvent::AssociationClosed { .. } => {}
                }
            }
        })
        .await
        .expect("a message from the gNB within 4 s");
        assert_eq!((on, associations), (2, 2), "on a new association");
        // initiatingMessage (0x00), procedureCode 21 (NG Setup).
        assert_eq!(&message.data[..2], &[0x00, 0x15]);
        let mut link = Vec::new();
        while let Ok(state) = link_rx.try_recv() {
            link.push(state);
        }
        assert_eq!(link, ["up", "down", "up"], "the loss is reported once");

        sctp_runner.abort();
        ngap_runner.abort();
    }

    /// #342 review: a connection request for a client that is already associated
    /// replaces the association. The old one is reported down to NGAP and closed,
    /// and only then does the new one come up. It used to be overwritten in the map
    /// with no close, leaving the old association up at the AMF.
    #[tokio::test]
    async fn a_new_connection_request_closes_the_association_it_replaces() {
        // Two AMFs on 127.0.0.1, told apart by port: the second request only has
        // to name a different target, and macOS has no 127.0.0.2 (#711).
        let (a, _a_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (b, _b_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        assert_ne!(a, b);
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let task = SctpTask::new(task_base);
        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move {
            let mut task = task;
            task.run(rx).await
        });
        for amf in [a, b] {
            tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
                client_id: 0,
                local_address: "127.0.0.1".into(),
                local_port: 0,
                remote_address: amf.ip().to_string(),
                remote_port: amf.port(),
                ppid: nextgsim_sctp::NGAP_PPID,
            }))
            .await
            .unwrap();
            if amf == b {
                assert!(
                    matches!(
                        next_association_event(&mut ngap_rx).await,
                        NgapMessage::SctpAssociationDown { client_id: 0 }
                    ),
                    "the replaced association is reported down first"
                );
            }
            assert!(matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationUp { client_id: 0, .. }
            ));
        }
        tx.send(TaskMessage::Shutdown).await.unwrap();
        let _ = runner.await;
    }

    /// #367 review: the connect task's OutcomeGuard, end to end. A connect task
    /// that panics still reports a failed attempt, so the target leaves
    /// `connecting`, NGAP hears the association is down, and the target is retried
    /// and comes up. With a plain sender the panic left `connecting` set and the
    /// target was never retried.
    #[tokio::test]
    async fn a_connect_task_that_panics_is_still_retried() {
        let (amf, _amf_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        task.reconnect_delay = Duration::from_millis(100);
        task.resolver.override_addrs = Some(std::sync::Arc::new(std::sync::Mutex::new(vec![amf])));
        task.resolver
            .panics
            .store(1, std::sync::atomic::Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move { task.run(rx).await });
        tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
            client_id: 4,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: "amf.test".into(),
            remote_port: amf.port(),
            ppid: nextgsim_sctp::NGAP_PPID,
        }))
        .await
        .unwrap();
        assert!(
            matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationDown { client_id: 4 }
            ),
            "the panicked attempt is reported as a failure"
        );
        assert!(
            matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationUp { client_id: 4, .. }
            ),
            "and the target is retried"
        );
        tx.send(TaskMessage::Shutdown).await.unwrap();
        let _ = runner.await;
    }

    /// #286: a failed connect is retried, re-resolving each time, so a gNB
    /// that starts before its AMF's DNS record exists still connects.
    #[tokio::test]
    async fn a_failed_amf_connect_is_retried_and_re_resolved() {
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        task.reconnect_delay = Duration::from_millis(100);
        let dns = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        task.resolver.override_addrs = Some(dns.clone());

        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move { task.run(rx).await });
        tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
            client_id: 3,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: "amf.test".into(),
            remote_port: 38412,
            ppid: nextgsim_sctp::NGAP_PPID,
        }))
        .await
        .unwrap();
        // No DNS record yet: reported down, not fatal.
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationDown { client_id: 3 }
        ));
        // The AMF appears.
        let (amf, _amf_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        *dns.lock().unwrap() = vec![amf];
        loop {
            match next_association_event(&mut ngap_rx).await {
                NgapMessage::SctpAssociationUp { client_id: 3, .. } => break,
                NgapMessage::SctpAssociationDown { client_id: 3 } => continue,
                other => panic!("unexpected {other:?}"),
            }
        }
        tx.send(TaskMessage::Shutdown).await.unwrap();
        let _ = runner.await;
    }

    /// #311: a hostname target whose DNS lookup never answers (an unreachable
    /// resolver) does not stall the task loop: an association to another AMF
    /// still comes up, and an NGAP message on it still reaches that AMF at once.
    /// Before, resolve and connect ran inline in the loop.
    #[tokio::test]
    async fn a_hanging_resolver_does_not_delay_another_association() {
        // AMF 2: a stand-in that reports what it receives.
        let mut server =
            nextgsim_sctp::SctpServer::bind("127.0.0.1:0".parse().unwrap(), Default::default())
                .await
                .expect("bind AMF stand-in");
        let amf2 = server.local_addr();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        server.set_event_sender(ev_tx);
        let _amf2_task = tokio::spawn(async move {
            loop {
                let _ = server.recv(Duration::from_millis(20)).await;
            }
        });

        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        task.resolver.hang = true; // every hostname lookup hangs
        let (tx, rx) = mpsc::channel(16);
        let runner = tokio::spawn(async move { task.run(rx).await });

        // AMF 1 by hostname (hangs), then AMF 2 by literal address.
        for (client_id, remote) in [(1, "amf1.test".to_string()), (2, amf2.ip().to_string())] {
            tx.send(TaskMessage::Message(SctpMessage::ConnectionRequest {
                client_id,
                local_address: "127.0.0.1".into(),
                local_port: 0,
                remote_address: remote,
                remote_port: amf2.port(),
                ppid: nextgsim_sctp::NGAP_PPID,
            }))
            .await
            .unwrap();
        }
        let started = Instant::now();
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationUp { client_id: 2, .. }
        ));
        tx.send(TaskMessage::Message(SctpMessage::SendMessage {
            client_id: 2,
            stream: 0,
            buffer: OctetString::from_slice(&[0xAB, 0xCD]),
        }))
        .await
        .unwrap();
        let got = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(nextgsim_sctp::ServerEvent::DataReceived { message, .. }) =
                    ev_rx.recv().await
                {
                    break message;
                }
            }
        })
        .await
        .expect("AMF 2 receives the message while AMF 1's lookup hangs");
        assert_eq!(&got.data[..], &[0xAB, 0xCD]);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "took {:?}",
            started.elapsed()
        );
        tx.send(TaskMessage::Shutdown).await.unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(5), runner).await;
    }

    /// #311: an attempt's outcome for a target that was closed meanwhile is
    /// discarded, not installed as a live association.
    #[tokio::test]
    async fn a_superseded_connect_outcome_is_discarded() {
        let (amf, _amf_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(task_base);
        task.handle_connection_request(
            4,
            "127.0.0.1".into(),
            0,
            amf.ip().to_string(),
            amf.port(),
            nextgsim_sctp::NGAP_PPID,
        )
        .await;
        assert!(task.connecting.contains_key(&4), "the attempt is in flight");
        // Closed before the attempt reports.
        task.handle_connection_close(4).await;
        assert!(task.targets.is_empty(), "and not wanted any more");
        let outcome = tokio::time::timeout(Duration::from_secs(10), task.connect_rx.recv())
            .await
            .expect("the attempt reports")
            .expect("channel open");
        task.on_connect_outcome(outcome).await;
        assert!(
            task.connections.is_empty(),
            "no association for a closed target"
        );
        assert!(task.to_ngap.is_empty(), "nothing reported to NGAP");
        assert!(ngap_rx.try_recv().is_err());
    }

    /// An AMF stand-in that sends each payload it is given on stream 0 of its association, and
    /// counts the messages it receives. An empty payload has it shut the association down.
    async fn amf_that_sends() -> (
        SocketAddr,
        mpsc::UnboundedSender<Vec<u8>>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        let mut server =
            nextgsim_sctp::SctpServer::bind("127.0.0.1:0".parse().unwrap(), Default::default())
                .await
                .expect("bind AMF stand-in");
        let addr = server.local_addr();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        server.set_event_sender(ev_tx);
        let (tx, mut payloads) = mpsc::unbounded_channel::<Vec<u8>>();
        let received = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = received.clone();
        let task = tokio::spawn(async move {
            loop {
                let _ = server.recv(Duration::from_millis(1)).await;
                while let Ok(event) = ev_rx.try_recv() {
                    if matches!(event, nextgsim_sctp::ServerEvent::DataReceived { .. }) {
                        count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                }
                if server.num_associations() > 0 {
                    while let Ok(payload) = payloads.try_recv() {
                        if payload.is_empty() {
                            server.shutdown_association(1).await.expect("shutdown");
                            continue;
                        }
                        server.send(1, 0, &payload).await.expect("send");
                    }
                }
            }
        });
        (addr, tx, received, task)
    }

    fn connect_to(client_id: i32, amf: SocketAddr) -> SctpMessage {
        SctpMessage::ConnectionRequest {
            client_id,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: amf.ip().to_string(),
            remote_port: amf.port(),
            ppid: nextgsim_sctp::NGAP_PPID,
        }
    }

    fn uplink(client_id: i32) -> SctpMessage {
        SctpMessage::SendMessage {
            client_id,
            stream: 0,
            buffer: OctetString::from_slice(&[0x00, 0x0f]),
        }
    }

    /// The next NGAP PDU on `ngap_rx`.
    async fn next_pdu(ngap_rx: &mut mpsc::Receiver<TaskMessage<NgapMessage>>) -> Vec<u8> {
        loop {
            let message = tokio::time::timeout(Duration::from_secs(10), ngap_rx.recv())
                .await
                .expect("a message within 10 s")
                .expect("the SCTP task runs");
            match message {
                TaskMessage::Message(NgapMessage::ReceiveNgapPdu { pdu, .. }) => {
                    return pdu.data().to_vec()
                }
                other => assert!(
                    !matches!(
                        other,
                        TaskMessage::Message(NgapMessage::SctpAssociationDown { .. })
                    ),
                    "the association is lost"
                ),
            }
        }
    }

    /// #894: a message of the AMF is delivered at once while the gNB has a message to send every
    /// 2 ms. Reading waited for 10 ms without a message to send, so it never came.
    #[tokio::test]
    async fn the_amf_is_heard_while_the_gnb_keeps_sending() {
        let (amf, to_gnb, _, _amf_task) = amf_that_sends().await;
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(base.clone());
        let runner = tokio::spawn(async move { task.run(sctp_rx).await });
        base.sctp_tx.send(connect_to(0, amf)).await.unwrap();
        next_association_event(&mut ngap_rx).await;
        let to_sctp = base.sctp_tx.clone();
        let sender = tokio::spawn(async move {
            loop {
                to_sctp.send(uplink(0)).await.unwrap();
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        });

        let mut waits = Vec::new();
        for n in 0..20u8 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            let sent = Instant::now();
            to_gnb.send(vec![n]).unwrap();
            let got = tokio::time::timeout(Duration::from_secs(2), next_pdu(&mut ngap_rx))
                .await
                .expect("the AMF's message arrives while the gNB sends");
            assert_eq!(got, [n]);
            waits.push(sent.elapsed());
        }
        waits.sort();
        // Half of them, so that a busy test machine does not count.
        assert!(waits[10] < Duration::from_millis(20), "{waits:?}");
        sender.abort();
        runner.abort();
    }

    /// #894: 1000 messages of the AMF took 10 s, one for each turn of a 10 ms timer.
    #[tokio::test]
    async fn a_thousand_messages_of_the_amf_do_not_take_seconds() {
        let (amf, to_gnb, _, _amf_task) = amf_that_sends().await;
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(base.clone());
        let runner = tokio::spawn(async move { task.run(sctp_rx).await });
        base.sctp_tx.send(connect_to(0, amf)).await.unwrap();
        next_association_event(&mut ngap_rx).await;

        let started = Instant::now();
        for n in 0..1000u32 {
            to_gnb.send(n.to_be_bytes().to_vec()).unwrap();
        }
        for n in 0..1000u32 {
            let got = tokio::time::timeout(Duration::from_secs(5), next_pdu(&mut ngap_rx))
                .await
                .expect("the next message");
            assert_eq!(got, n.to_be_bytes(), "in order, none lost");
        }
        let took = started.elapsed();
        assert!(took < Duration::from_secs(3), "{took:?}");
        runner.abort();
    }

    /// #902: the NGAP task sends without reading its own queue, both queues have one place, and
    /// the AMF sends too. Neither task may wait for the other: the SCTP task used to wait for
    /// room at the NGAP task, which waited for room at the SCTP task, for good.
    #[tokio::test]
    async fn full_queues_between_ngap_and_sctp_do_not_block_each_other() {
        let (amf, to_gnb, received, _amf_task) = amf_that_sends().await;
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let mut task = SctpTask::new(base.clone());
        let runner = tokio::spawn(async move { task.run(sctp_rx).await });
        base.sctp_tx.send(connect_to(0, amf)).await.unwrap();
        next_association_event(&mut ngap_rx).await;

        // More than the queue, the messages that wait in the task and the receiver window hold.
        for n in 0..300u32 {
            to_gnb
                .send([&n.to_be_bytes()[..], &[0; 1000]].concat())
                .unwrap();
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            for _ in 0..100 {
                base.sctp_tx.send(uplink(0)).await.unwrap();
            }
            while received.load(std::sync::atomic::Ordering::SeqCst) < 100 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the AMF gets what NGAP sends while NGAP reads nothing");
        for n in 0..300u32 {
            let got = tokio::time::timeout(Duration::from_secs(10), next_pdu(&mut ngap_rx))
                .await
                .expect("the next message");
            assert_eq!(got[..4], n.to_be_bytes(), "in order, none lost");
        }
        runner.abort();
    }

    /// The turns of `run` in `time`, without the branch that hands messages to NGAP.
    async fn turns_for(task: &mut SctpTask, time: Duration) -> u32 {
        let until = tokio::time::Instant::now() + time;
        let mut turns = 0;
        loop {
            task.read_messages();
            let ready = SctpTask::any_ready(&task.connections);
            if tokio::time::timeout_at(until, ready).await.is_err()
                || tokio::time::Instant::now() >= until
            {
                return turns;
            }
            task.service_connections().await;
            turns += 1;
            tokio::task::yield_now().await;
        }
    }

    /// The same turns, until `done`, for at most 30 s.
    async fn turns_until(task: &mut SctpTask, done: impl Fn(&SctpTask) -> bool) {
        let limit = Instant::now() + Duration::from_secs(30);
        while !done(task) {
            assert!(Instant::now() < limit, "{} waiting", task.to_ngap.len());
            turns_for(task, Duration::from_millis(20)).await;
        }
    }

    /// While the NGAP task takes nothing, a bounded number of messages waits in the SCTP task,
    /// and the others are not lost.
    #[tokio::test]
    async fn a_bounded_number_of_messages_waits_for_ngap() {
        let (amf, to_gnb, _, _amf_task) = amf_that_sends().await;
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), 1);
        let mut task = SctpTask::new(base);
        task.handle_connection_request(
            0,
            "127.0.0.1".into(),
            0,
            amf.ip().to_string(),
            amf.port(),
            nextgsim_sctp::NGAP_PPID,
        )
        .await;
        let outcome = task.connect_rx.recv().await.expect("connected");
        task.on_connect_outcome(outcome).await;
        let sent = u16::try_from(OUTBOX_LIMIT).unwrap() + 10;
        for n in 0..sent {
            to_gnb.send(n.to_be_bytes().to_vec()).unwrap();
        }
        turns_until(&mut task, |task| task.to_ngap.len() >= OUTBOX_LIMIT).await;
        turns_for(&mut task, Duration::from_millis(200)).await;
        assert_eq!(task.to_ngap.len(), OUTBOX_LIMIT);

        // The report of the association has the one place in the queue.
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationUp { .. }
        ));
        for n in 0..sent {
            tokio::time::timeout(Duration::from_secs(10), task.to_ngap.deliver_next())
                .await
                .expect("the next message");
            task.read_messages();
            assert_eq!(next_pdu(&mut ngap_rx).await, n.to_be_bytes());
        }
    }

    /// The association ends, by a shutdown or an ABORT, while the NGAP task takes nothing and
    /// the outbox is full. The loop then waits instead of turning on the ended association, and
    /// NGAP gets every message that arrived, then the end.
    #[tokio::test]
    async fn an_association_that_ends_while_ngap_is_full_does_not_keep_the_task_busy() {
        for abort in [false, true] {
            let (amf, to_gnb, _, _amf_task) = amf_that_sends().await;
            let sent = u16::try_from(OUTBOX_LIMIT).unwrap() + 10;
            let (relay, abort_now) = relay_that_aborts_after(amf, u32::from(sent)).await;
            let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
                GnbTaskBase::new(test_config(), 1);
            let mut task = SctpTask::new(base);
            task.handle_connection_request(
                0,
                "127.0.0.1".into(),
                0,
                relay.ip().to_string(),
                relay.port(),
                nextgsim_sctp::NGAP_PPID,
            )
            .await;
            let outcome = task.connect_rx.recv().await.expect("connected");
            task.on_connect_outcome(outcome).await;
            for n in 0..sent {
                to_gnb.send(n.to_be_bytes().to_vec()).unwrap();
            }
            turns_until(&mut task, |task| task.to_ngap.len() >= OUTBOX_LIMIT).await;
            assert_eq!(task.to_ngap.len(), OUTBOX_LIMIT, "the outbox is full");
            assert_eq!(task.connections.len(), 1);

            if abort {
                abort_now.send(()).await.unwrap();
            } else {
                to_gnb.send(Vec::new()).unwrap();
            }
            turns_until(&mut task, |task| task.connections.is_empty()).await;
            let busy = turns_for(&mut task, Duration::from_millis(200)).await;
            assert_eq!(busy, 0, "turns with nothing to do (abort: {abort})");

            assert!(matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationUp { .. }
            ));
            for n in 0..sent {
                tokio::time::timeout(Duration::from_secs(10), task.to_ngap.deliver_next())
                    .await
                    .expect("the next message");
                assert_eq!(next_pdu(&mut ngap_rx).await, n.to_be_bytes(), "{abort}");
            }
            task.to_ngap.deliver_next().await;
            assert!(matches!(
                next_association_event(&mut ngap_rx).await,
                NgapMessage::SctpAssociationDown { client_id: 0 }
            ));
            assert!(task.to_ngap.is_empty());
        }
    }

    /// The same end with the task's own loop, on a runtime with one thread: the NGAP side gets
    /// its turn. A loop that turns without a pause never gives the thread back, so no timeout
    /// of the runtime would fire; the limit is on another thread.
    #[test]
    fn ngap_runs_after_the_association_ended_with_a_full_outbox() {
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            runtime.block_on(async {
                let (amf, to_gnb, _, _amf_task) = amf_that_sends().await;
                let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
                    GnbTaskBase::new(test_config(), 1);
                let to_sctp = base.sctp_tx.clone();
                let mut task = SctpTask::new(base);
                tokio::spawn(async move { task.run(sctp_rx).await });
                to_sctp.send(connect_to(0, amf)).await.unwrap();
                let sent = u16::try_from(OUTBOX_LIMIT).unwrap() + 10;
                for n in 0..sent {
                    to_gnb.send(n.to_be_bytes().to_vec()).unwrap();
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
                to_gnb.send(Vec::new()).unwrap();
                tokio::time::sleep(Duration::from_millis(500)).await;
                assert!(matches!(
                    next_association_event(&mut ngap_rx).await,
                    NgapMessage::SctpAssociationUp { .. }
                ));
                for n in 0..sent {
                    assert_eq!(next_pdu(&mut ngap_rx).await, n.to_be_bytes());
                }
                assert!(matches!(
                    next_association_event(&mut ngap_rx).await,
                    NgapMessage::SctpAssociationDown { client_id: 0 }
                ));
            });
            done.send(()).unwrap();
        });
        finished
            .recv_timeout(Duration::from_secs(30))
            .expect("the NGAP side ran to the end");
    }

    /// #914: an AMF that falls silent while the gNB has nothing to send is lost, after the time
    /// of `sctp_failure_detection`. No message was ever sent, so nothing was repeated, and the
    /// association stayed up for good.
    #[tokio::test]
    async fn an_idle_gnb_notices_a_silent_amf() {
        let (amf, amf_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let config = GnbConfig {
            sctp_failure_detection: nextgsim_common::config::SctpFailureDetection {
                heartbeat_interval_ms: 50,
                rto_initial_ms: 100,
                rto_min_ms: 50,
                rto_max_ms: 100,
                max_retransmissions: 2,
            },
            ..test_config()
        };
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(base.clone());
        let runner = tokio::spawn(async move { task.run(sctp_rx).await });
        base.sctp_tx.send(connect_to(0, amf)).await.unwrap();
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationUp { .. }
        ));
        // The AMF answers for ten times as long as the loss takes, and NGAP sees none of it.
        let quiet = tokio::time::timeout(Duration::from_secs(5), ngap_rx.recv()).await;
        assert!(quiet.is_err(), "{quiet:?}");

        amf_task.abort();
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(3), next_association_event(&mut ngap_rx))
                .await
                .expect("lost within 3 s"),
            NgapMessage::SctpAssociationDown { client_id: 0 }
        ));
        runner.abort();
    }

    /// #902: an association without traffic costs nothing. The task sleeps until a message, a
    /// packet or a timer of the association is due, and does not look for work in a fixed step.
    #[tokio::test]
    async fn an_idle_association_does_not_wake_the_task() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Arc;

        let (amf, _amf_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(base.clone());
        let polls = Arc::new(AtomicU32::new(0));
        let counted = polls.clone();
        let runner = tokio::spawn(async move {
            let mut run = Box::pin(task.run(sctp_rx));
            std::future::poll_fn(|cx| {
                counted.fetch_add(1, Ordering::Relaxed);
                run.as_mut().poll(cx)
            })
            .await;
        });
        base.sctp_tx.send(connect_to(0, amf)).await.unwrap();
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationUp { .. }
        ));
        // The end of the handshake is not idle time.
        tokio::time::sleep(Duration::from_millis(500)).await;

        let before = polls.load(Ordering::Relaxed);
        assert!(before > 0, "the task ran");
        tokio::time::sleep(Duration::from_secs(2)).await;
        let idle = polls.load(Ordering::Relaxed) - before;
        assert!(idle <= 10, "{idle} wake-ups in 2 s without traffic");
        runner.abort();
    }

    /// #311: closing the association with an AMF that is gone waits 5 s for its answer. That
    /// does not delay the messages of another association.
    #[tokio::test]
    async fn closing_a_silent_association_does_not_delay_another() {
        let (silent, silent_task) = amf_stand_in("127.0.0.1:0".parse().unwrap()).await;
        let (amf, _to_gnb, received, _amf_task) = amf_that_sends().await;
        let (base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = SctpTask::new(base.clone());
        let runner = tokio::spawn(async move { task.run(sctp_rx).await });
        for (client_id, addr) in [(1, silent), (2, amf)] {
            base.sctp_tx
                .send(connect_to(client_id, addr))
                .await
                .unwrap();
            next_association_event(&mut ngap_rx).await;
        }
        silent_task.abort();
        let _ = silent_task.await;

        let started = Instant::now();
        base.sctp_tx
            .send(SctpMessage::ConnectionClose { client_id: 1 })
            .await
            .unwrap();
        base.sctp_tx.send(uplink(2)).await.unwrap();
        assert!(matches!(
            next_association_event(&mut ngap_rx).await,
            NgapMessage::SctpAssociationDown { client_id: 1 }
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            while received.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the other AMF gets its message");
        assert!(started.elapsed() < Duration::from_secs(2), "at once");
        runner.abort();
    }

    #[tokio::test]
    async fn test_sctp_task_routes_association_down() {
        let config = test_config();
        let (task_base, _app_rx, mut ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = SctpTask::new(task_base.clone());

        // Simulate association down
        task.route_association_down(1);

        // Verify NGAP task received the message
        match ngap_rx.recv().await {
            Some(TaskMessage::Message(NgapMessage::SctpAssociationDown { client_id })) => {
                assert_eq!(client_id, 1);
            }
            _ => panic!("Expected SctpAssociationDown message"),
        }
    }
}
