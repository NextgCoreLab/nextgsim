//! #652: `docker stop`, `docker compose down` and a pod termination send
//! SIGTERM. The `lte-enb` binary takes its shutdown path on it, as on Ctrl+C,
//! and exits 0. Before, only Ctrl+C was awaited while the eNB connected or
//! ran S1: SIGTERM killed the process with no shutdown (or, as PID 1 in a
//! container, was ignored until the runtime's grace period ran out).
//!
//! The eNB runs only with the kernel SCTP backend on Linux (CI's "LTE eNB
//! kernel SCTP" job). Here it runs on loopback with no MME listening, so it
//! stays in its S1 connect (and retry) wait, which the signal must end.
//!
//! The harness is the same in the nr-ue, nr-gnb, lte-ue and lte-enb crates
//! (`CARGO_BIN_EXE_*` exists only in the binary's own package).
#![cfg(all(target_os = "linux", feature = "kernel-sctp"))]

use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Runs the binary `bin` with `args` and `envs` from the workspace root, waits for a
/// line containing `ready`, sends it SIGTERM, and returns its exit status and
/// everything it printed (ANSI colours removed).
fn sigterm_after(
    bin: &str,
    args: &[&str],
    envs: &[(&str, &str)],
    ready: &str,
) -> (ExitStatus, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut child = Command::new(bin)
        .args(args)
        .envs(envs.iter().copied())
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
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(line) => {
                output.push_str(&line);
                output.push('\n');
                if line.contains(ready) {
                    break;
                }
            }
            Err(_) => {
                let _ = child.kill();
                panic!("{bin}: no {ready:?} line within 30 s:\n{output}");
            }
        }
    }

    let sent = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .expect("kill");
    assert!(sent.success(), "kill -TERM");
    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            panic!("{bin}: still running 15 s after SIGTERM:\n{output}");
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
/// fails at "exits 0" (killed by the signal).
#[test]
fn sigterm_takes_the_shutdown_path_652() {
    let (status, output) = sigterm_after(
        env!("CARGO_BIN_EXE_lte-enb"),
        &["-c", "config/enb.yaml"],
        // Loopback, and an MME address where nothing listens (port 9).
        &[
            ("NEXTGSIM_ENB_IP", "127.0.0.1"),
            ("NEXTGSIM_ENB_MME_ADDR", "127.0.0.1:9"),
        ],
        // Logged as the S1 connect starts, after the handlers are installed.
        // The connect itself may hang (an INIT to a closed port is not always
        // answered), which is the wait the signal must end.
        "Connecting to kernel SCTP endpoint",
    );
    assert!(
        status.success(),
        "exits 0 after SIGTERM: {status:?}\n{output}"
    );
    assert!(
        output.contains("Received SIGTERM, stopping"),
        "the shutdown line:\n{output}"
    );
}
