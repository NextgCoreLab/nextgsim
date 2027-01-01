//! #652: `docker stop`, `docker compose down` and a pod termination send
//! SIGTERM. The `nr-gnb` binary takes its shutdown path on it, as on Ctrl+C,
//! and exits 0. Before, only Ctrl+C was awaited: SIGTERM killed the process
//! with no shutdown (or, as PID 1 in a container, was ignored until the
//! runtime's grace period ran out).
//!
//! #946: `nr-gnb` ends with a failure when its GTP-U or RLS socket does not bind.
//!
//! The harness is much the same in the nr-ue, nr-gnb and lte-ue crates
//! (`CARGO_BIN_EXE_*` exists only in the binary's own package).
//!
//! GTP-U and RLS have fixed ports, 2152 and 4997. The tests need them free on
//! 127.0.0.1 and run one after the other.
#![cfg(unix)]

use std::io::{BufRead, BufReader, Read};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{mpsc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// One test at a time has the fixed ports.
fn ports() -> MutexGuard<'static, ()> {
    static PORTS: Mutex<()> = Mutex::new(());
    PORTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A copy of `config/gnb.yaml` with these addresses, and the NGAP and AMF ones on
/// this host.
struct ConfigFile(PathBuf);

impl ConfigFile {
    fn new(name: &str, link_ip: &str, gtp_ip: &str) -> Self {
        let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("../config/gnb.yaml");
        let text = std::fs::read_to_string(shipped).expect("config/gnb.yaml");
        let mut out = String::new();
        let mut set = 0;
        for line in text.lines() {
            let value = match line.trim_start().split(':').next() {
                Some("link_ip") => Some(format!("link_ip: {link_ip}")),
                Some("gtp_ip") => Some(format!("gtp_ip: {gtp_ip}")),
                Some("ngap_ip") => Some("ngap_ip: 127.0.0.1".to_owned()),
                Some("- address") => Some("  - address: 127.0.0.1".to_owned()),
                _ => None,
            };
            set += usize::from(value.is_some());
            out.push_str(value.as_deref().unwrap_or(line));
            out.push('\n');
        }
        assert_eq!(set, 4, "config/gnb.yaml has the four addresses once");
        let path =
            std::env::temp_dir().join(format!("nr-gnb-test-{}-{name}.yaml", std::process::id()));
        std::fs::write(&path, out).expect("the configuration");
        Self(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().expect("UTF-8")
    }
}

impl Drop for ConfigFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Runs the binary `bin` with `args` from the workspace root, waits until each
/// text of `ready` was in a line, sends it SIGTERM, and returns its exit status and
/// everything it printed (ANSI colours removed). With no `ready` it sends nothing
/// and the binary has to end by itself.
fn run_until(bin: &str, args: &[&str], ready: &[&str]) -> (ExitStatus, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut child = Command::new(bin)
        .args(args)
        .current_dir(&root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{bin}: {e}"));
    let (tx, rx) = mpsc::channel::<String>();
    let mut readers = Vec::new();
    let streams: [Box<dyn Read + Send>; 2] = [
        Box::new(child.stdout.take().expect("stdout")),
        Box::new(child.stderr.take().expect("stderr")),
    ];
    for stream in streams {
        let tx = tx.clone();
        readers.push(std::thread::spawn(move || {
            for line in BufReader::new(stream).lines().map_while(Result::ok) {
                let _ = tx.send(strip_ansi(&line));
            }
        }));
    }
    drop(tx);

    let mut output = String::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !ready.iter().all(|text| output.contains(text)) {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(line) => {
                output.push_str(&line);
                output.push('\n');
            }
            Err(_) => {
                let _ = child.kill();
                panic!("{bin}: not all of {ready:?} within 30 s:\n{output}");
            }
        }
    }

    if !ready.is_empty() {
        let sent = Command::new("kill")
            .args(["-TERM", &child.id().to_string()])
            .status()
            .expect("kill");
        assert!(sent.success(), "kill -TERM");
    }
    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("{bin}: still running after 15 s:\n{output}");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    for r in readers {
        let _ = r.join();
    }
    output.extend(rx.try_iter().map(|l| l + "\n"));
    (status, output)
}

fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // CSI: ESC [ ... final byte in @..~
            for d in chars.by_ref() {
                if ('@'..='~').contains(&d) && d != '[' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// REVERT-VERIFIED (specs/evidence-652): with only Ctrl+C awaited, this
/// fails at "exits 0" (killed by the signal) or at the "Received SIGTERM, initiating shutdown" line.
#[test]
fn sigterm_takes_the_shutdown_path_652() {
    let _ports = ports();
    let config = ConfigFile::new("sigterm", "127.0.0.1", "127.0.0.1");
    let (status, output) = run_until(
        env!("CARGO_BIN_EXE_nr-gnb"),
        &["-c", config.path()],
        &[
            "gNB started, waiting for shutdown signal",
            "GTP-U socket bound to 127.0.0.1:2152",
            "RLS task bound to 127.0.0.1:4997",
        ],
    );
    assert!(
        status.success(),
        "exits 0 after SIGTERM: {status:?}\n{output}"
    );
    assert!(
        output.contains("Received SIGTERM, initiating shutdown"),
        "the shutdown line:\n{output}"
    );
}

/// #1126: the gNB ends its N2 association before the process ends. The AMF sees the
/// end at once, and not when its own timers run out.
#[test]
fn sigterm_ends_the_association_with_the_amf_1126() {
    let _ports = ports();
    let (port_tx, port_rx) = mpsc::channel();
    let (ended_tx, ended_rx) = mpsc::channel();
    // It ends with the test.
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Runtime::new().expect("a runtime");
        runtime.block_on(async {
            let any_port = "127.0.0.1:0".parse().expect("an address");
            let mut amf = nextgsim_sctp::SctpServer::bind(any_port, Default::default())
                .await
                .expect("the AMF's socket");
            let (events_tx, mut events) = tokio::sync::mpsc::unbounded_channel();
            amf.set_event_sender(events_tx);
            port_tx.send(amf.local_addr().port()).expect("the test");
            loop {
                let _ = amf.recv(Duration::from_millis(50)).await;
                while let Ok(event) = events.try_recv() {
                    if let nextgsim_sctp::ServerEvent::AssociationClosed { .. } = event {
                        let _ = ended_tx.send(());
                    }
                }
            }
        });
    });
    let port = port_rx.recv().expect("the AMF's port");
    let config = ConfigFile::new("association", "127.0.0.1", "127.0.0.1");
    let text = std::fs::read_to_string(&config.0).expect("the configuration");
    assert_eq!(text.matches("port: 38412").count(), 1);
    let text = text.replace("port: 38412", &format!("port: {port}"));
    std::fs::write(&config.0, text).expect("the configuration");

    let (status, output) = run_until(
        env!("CARGO_BIN_EXE_nr-gnb"),
        &["-c", config.path()],
        &[
            "gNB started, waiting for shutdown signal",
            "Connected to AMF at 127.0.0.1",
        ],
    );
    assert!(status.success(), "{status:?}\n{output}");
    assert!(
        ended_rx.recv_timeout(Duration::from_secs(1)).is_ok(),
        "the AMF sees the end of the association:\n{output}"
    );
    let at = |line: &str| {
        output
            .find(line)
            .unwrap_or_else(|| panic!("{line}:\n{output}"))
    };
    assert!(
        at("SCTP task stopped") < at("gNB exited successfully"),
        "{output}"
    );
}

/// #946: without its GTP-U or RLS socket the gNB cannot serve a UE. It ends with a
/// failure that names the address, so that a supervisor starts it again. The address
/// is not on this host (192.0.2.1, RFC 5737), or another process has the port.
#[test]
fn a_socket_that_does_not_bind_ends_the_gnb_946() {
    let _ports = ports();
    for (link_ip, gtp_ip, taken, line) in [
        (
            "127.0.0.1",
            "192.0.2.1",
            None,
            "the GTP task did not start: cannot bind the GTP-U socket to 192.0.2.1:2152",
        ),
        (
            "192.0.2.1",
            "127.0.0.1",
            None,
            "the RLS task did not start: cannot bind the RLS socket to 192.0.2.1:4997",
        ),
        (
            "127.0.0.1",
            "127.0.0.1",
            Some(2152),
            "the GTP task did not start: cannot bind the GTP-U socket to 127.0.0.1:2152",
        ),
        (
            "127.0.0.1",
            "127.0.0.1",
            Some(4997),
            "the RLS task did not start: cannot bind the RLS socket to 127.0.0.1:4997",
        ),
    ] {
        let other = taken.map(|port| UdpSocket::bind(("127.0.0.1", port)).expect("a free port"));
        let config = ConfigFile::new("bind", link_ip, gtp_ip);
        let (status, output) = run_until(env!("CARGO_BIN_EXE_nr-gnb"), &["-c", config.path()], &[]);
        drop(other);
        assert_eq!(status.code(), Some(1), "{line}:\n{output}");
        assert!(
            output.contains(&format!("gNB failed: {line}")),
            "{line}:\n{output}"
        );
    }
}
