//! #652: [`ShutdownSignals`] returns on SIGTERM as on SIGINT, and keeps a
//! signal that arrives before it is awaited.
//!
//! The test signals its own process. Its own test binary, so that the
//! handlers it installs (which tokio keeps for the life of the process) touch
//! no other test.
#![cfg(unix)]

use std::process::Command;
use std::time::Duration;

use nextgsim_common::{ShutdownSignal, ShutdownSignals};

fn kill_self(signal: &str) {
    let status = Command::new("kill")
        .arg(format!("-{signal}"))
        .arg(std::process::id().to_string())
        .status()
        .expect("kill");
    assert!(status.success(), "kill -{signal}");
}

/// REVERT-VERIFIED (specs/evidence-652): with only SIGINT awaited, the
/// SIGTERM case times out ("SIGTERM").
#[tokio::test]
async fn sigterm_and_sigint_each_end_the_wait_652() {
    let mut signals = ShutdownSignals::new().expect("handlers");
    for (name, want) in [
        ("TERM", ShutdownSignal::Terminate),
        ("INT", ShutdownSignal::Interrupt),
        ("TERM", ShutdownSignal::Terminate),
    ] {
        // Sent before `recv` is awaited: the installed handler keeps it.
        kill_self(name);
        let got = tokio::time::timeout(Duration::from_secs(5), signals.recv())
            .await
            .unwrap_or_else(|_| panic!("SIG{name}: no shutdown signal within 5 s"));
        assert_eq!(got, want, "SIG{name}");
    }
}
