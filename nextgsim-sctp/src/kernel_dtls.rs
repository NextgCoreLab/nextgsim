//! The association of a gNB with an AMF under DTLS (RFC 6083, #896), on the kernel's SCTP.
//!
//! The protocol is nextgcore's (`nextgcore_sctp::kernel_dtls`). Here is what the gNB's task needs
//! around it: a socket with this crate's settings, and reading without waiting.

use std::net::{IpAddr, SocketAddr};
use std::os::fd::BorrowedFd;
use std::sync::Arc;

use nextgcore_sctp::dtls::MAX_PLAINTEXT;
use nextgcore_sctp::kernel_dtls::{DtlsAssociation, Over};
use nextgcore_sctp::KernelSctpSocket;
use socket2::SockRef;
use tokio::sync::{mpsc, watch, Mutex};
use tracing::info;

use crate::association::{ReceivedMessage, Result, SctpConfig, SctpError, NGAP_PPID};
use crate::dtls::DtlsSettings;
use crate::kernel::establish;

/// How many messages are read ahead. The next ones stay in SCTP, whose receiver window slows the
/// AMF.
const READ_AHEAD: usize = 16;

/// A socket that asks its peer for SCTP-AUTH, which DTLS over SCTP needs.
pub(crate) fn auth_socket(local: IpAddr) -> Result<KernelSctpSocket> {
    let failed = |e| SctpError::ConnectionFailed(format!("SCTP-AUTH on this host: {e}"));
    let socket =
        KernelSctpSocket::new(&SocketAddr::new(local, 0), libc::SOCK_STREAM).map_err(failed)?;
    socket.enable_auth().map_err(failed)?;
    Ok(socket)
}

/// A kernel SCTP association that carries NGAP under DTLS.
pub struct KernelDtlsAssociation {
    association: Arc<DtlsAssociation>,
    received: Mutex<Received>,
    /// Closed when all that came before the end is in `received`.
    end: watch::Receiver<()>,
    reader: tokio::task::JoinHandle<()>,
    local_addr: SocketAddr,
}

struct Received {
    queue: mpsc::Receiver<ReceivedMessage>,
    /// Taken out of `queue` by [`KernelDtlsAssociation::ready`]. The inner `None` is the end.
    next: Option<Option<ReceivedMessage>>,
}

impl KernelDtlsAssociation {
    /// Connects, and does the handshake. An error means that nothing of NGAP was sent: there is
    /// no way back to an association without DTLS. For the addresses see
    /// [`crate::KernelSctpAssociation::connect_multihomed`].
    pub async fn connect(
        local: SocketAddr,
        remote: SocketAddr,
        secondary: &[SocketAddr],
        config: &SctpConfig,
        settings: &DtlsSettings,
    ) -> Result<Self> {
        let client = settings.client_config()?;
        let socket = auth_socket(remote.ip())?;
        let fd = std::os::fd::AsRawFd::as_raw_fd(&socket);
        let local_addr = {
            // SAFETY: `socket` owns the descriptor and outlives this block.
            let borrowed = unsafe { BorrowedFd::borrow_raw(fd) };
            let socket = SockRef::from(&borrowed);
            // The registration with tokio ends here. The association makes its own, and one
            // descriptor cannot have two.
            let (_, local_addr) = establish(&socket, local, remote, secondary, config).await?;
            local_addr
        };
        let association = DtlsAssociation::connect(socket, &client, NGAP_PPID)
            .await
            .map_err(|why| SctpError::ConnectionFailed(format!("DTLS with {remote}: {why}")))?;
        info!(
            "DTLS with the AMF at {remote}: its certificate names {:?}",
            association.peer_names()
        );

        let association = Arc::new(association);
        let (queue_in, queue) = mpsc::channel(READ_AHEAD);
        let (end_in, end) = watch::channel(());
        let reader = tokio::spawn({
            let association = Arc::clone(&association);
            async move {
                let why = loop {
                    match association.recv().await {
                        Ok(message) => {
                            if queue_in.send(message).await.is_err() {
                                return;
                            }
                        }
                        Err(why) => break why,
                    }
                };
                if why != Over::ClosedHere {
                    info!("The association with the AMF at {remote} ended: {why}");
                }
                drop(queue_in);
                drop(end_in);
            }
        });
        Ok(Self {
            association,
            received: Mutex::new(Received { queue, next: None }),
            end,
            reader,
            local_addr,
        })
    }

    /// Sends `data` as one message.
    pub async fn send(&self, stream_id: u16, data: &[u8]) -> Result<()> {
        if data.len() > MAX_PLAINTEXT {
            return Err(SctpError::MessageTooLong {
                octets: data.len(),
                limit: MAX_PLAINTEXT,
            });
        }
        self.association.send(stream_id, data).await?;
        Ok(())
    }

    /// Waits until [`Self::try_recv`] has something new, or the association has ended. Once
    /// [`Self::is_closed`] says so, the wait returns at once.
    pub async fn ready(&self) {
        let mut received = self.received.lock().await;
        if received.next.is_none() {
            let next = received.queue.recv().await;
            received.next = Some(next);
        } else {
            // Told already, and not read yet.
            let mut end = self.end.clone();
            while end.changed().await.is_ok() {}
        }
    }

    /// The next message, if one is here. `AssociationClosed` after the last one.
    pub fn try_recv(&mut self) -> Result<Option<ReceivedMessage>> {
        let received = self.received.get_mut();
        let next = match received.next.take() {
            Some(next) => next,
            None => match received.queue.try_recv() {
                Ok(message) => Some(message),
                Err(mpsc::error::TryRecvError::Empty) => return Ok(None),
                Err(mpsc::error::TryRecvError::Disconnected) => None,
            },
        };
        next.map(Some).ok_or(SctpError::AssociationClosed)
    }

    /// Whether the association has ended. [`Self::try_recv`] still returns what came before.
    pub fn is_closed(&self) -> bool {
        self.end.has_changed().is_err()
    }

    /// Ends the association: what was sent arrives, then close_notify and SHUTDOWN.
    pub async fn close(&self) {
        self.association.close().await;
    }

    /// The negotiated outbound stream count.
    pub fn outbound_streams(&self) -> Result<u16> {
        let streams = self.association.negotiated_streams();
        let (_, outbound) = streams.map_err(|e| SctpError::Protocol(e.to_string()))?;
        Ok(outbound)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }
}

/// Without [`KernelDtlsAssociation::close`] the socket closes at once.
impl Drop for KernelDtlsAssociation {
    fn drop(&mut self) {
        self.reader.abort();
    }
}
