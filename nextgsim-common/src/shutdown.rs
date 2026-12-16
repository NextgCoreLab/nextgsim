//! The signals that stop a simulator process (#652).
//!
//! An interactive stop sends SIGINT (Ctrl+C). `docker stop`, `docker compose
//! down` and a Kubernetes pod termination send SIGTERM. Both take a binary's
//! shutdown path, so a UE stopped in a container still de-registers and
//! releases its sessions. Before, the binaries awaited only Ctrl+C: SIGTERM
//! skipped the shutdown path and, for a process that is PID 1 in its container
//! (no default action for SIGTERM there), was ignored until the runtime killed
//! the process at the end of its grace period.
//!
//! [`ShutdownSignals::new`] installs the handlers at once, so a signal that
//! arrives before [`ShutdownSignals::recv`] is awaited is kept, not lost.
//! Once installed, the handlers stay for the life of the process (tokio does
//! not restore the default action).

use std::fmt;
use std::io;

/// Which signal asked the process to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownSignal {
    /// SIGINT: Ctrl+C at a terminal.
    Interrupt,
    /// SIGTERM: a container or pod stop, `kill <pid>`.
    Terminate,
}

impl fmt::Display for ShutdownSignal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ShutdownSignal::Interrupt => "SIGINT (Ctrl+C)",
            ShutdownSignal::Terminate => "SIGTERM",
        })
    }
}

/// SIGINT and SIGTERM handlers, installed by [`Self::new`]. Elsewhere than on
/// Unix only Ctrl+C exists, and only it is awaited.
#[derive(Debug)]
pub struct ShutdownSignals {
    #[cfg(unix)]
    interrupt: tokio::signal::unix::Signal,
    #[cfg(unix)]
    terminate: tokio::signal::unix::Signal,
}

impl ShutdownSignals {
    /// Installs the handlers. Must be called inside a tokio runtime with the
    /// signal driver enabled (`tokio::main` enables it).
    ///
    /// # Errors
    ///
    /// When a handler cannot be installed.
    pub fn new() -> io::Result<Self> {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            Ok(Self {
                interrupt: signal(SignalKind::interrupt())?,
                terminate: signal(SignalKind::terminate())?,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {})
        }
    }

    /// Waits for the next SIGINT or SIGTERM.
    pub async fn recv(&mut self) -> ShutdownSignal {
        #[cfg(unix)]
        {
            tokio::select! {
                _ = self.interrupt.recv() => ShutdownSignal::Interrupt,
                _ = self.terminate.recv() => ShutdownSignal::Terminate,
            }
        }
        #[cfg(not(unix))]
        {
            match tokio::signal::ctrl_c().await {
                Ok(()) => ShutdownSignal::Interrupt,
                // No handler: nothing will ever arrive, so this never returns
                // rather than stopping the process for no signal.
                Err(_) => std::future::pending().await,
            }
        }
    }
}

/// Installs the handlers and waits for the first SIGINT or SIGTERM.
///
/// # Errors
///
/// When a handler cannot be installed.
pub async fn shutdown_signal() -> io::Result<ShutdownSignal> {
    Ok(ShutdownSignals::new()?.recv().await)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names the binaries log ("Received SIGTERM, shutting down").
    #[test]
    fn signal_names() {
        assert_eq!(ShutdownSignal::Interrupt.to_string(), "SIGINT (Ctrl+C)");
        assert_eq!(ShutdownSignal::Terminate.to_string(), "SIGTERM");
    }
}
