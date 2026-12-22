//! The built `nr-she-eas` and SIGUSR2 (nextgsim#472 P1, demo D443B's unload).
//!
//! - With `demo.d443b-eas-lifecycle` enabled, SIGUSR2 deregisters the EAS at
//!   the EES and the sidecar exits 0; a deregistration with no answer exits 1.
//! - Without the block, with it disabled, or in a build without the feature,
//!   SIGUSR2 keeps its default action: the process ends on the signal and
//!   nothing is deregistered.
//!
//! The EES is a stub over h2c on loopback, as eesd speaks it.

#![cfg(all(unix, feature = "demo-d443a-edge-budget"))]

use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use http::{Response, StatusCode};
use tokio::net::TcpListener;

const REGISTRATIONS: &str = "/eees-easregistration/v1/registrations";

/// A stub EES: an EAS registration is created (201 and a Location), read
/// (200) and deleted (204, or a stream reset when `reset_delete`). It records
/// `"<METHOD> <path>"` for each request.
async fn stub_ees(reset_delete: bool) -> (String, Arc<Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_root = format!("http://{}", l.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = l.accept().await else {
                continue;
            };
            let log = log.clone();
            tokio::spawn(async move {
                let Ok(mut conn) = h2::server::handshake(tcp).await else {
                    return;
                };
                // Each request in its own task: reading a body needs the
                // connection driven, which only this accept loop does.
                while let Some(Ok((req, respond))) = conn.accept().await {
                    tokio::spawn(answer(req, respond, log.clone(), reset_delete));
                }
            });
        }
    });
    (api_root, seen)
}

/// The stub's answer to one request (see [`stub_ees`]).
async fn answer(
    req: http::Request<h2::RecvStream>,
    mut respond: h2::server::SendResponse<Bytes>,
    log: Arc<Mutex<Vec<String>>>,
    reset_delete: bool,
) {
    let (parts, mut body) = req.into_parts();
    while let Some(Ok(c)) = body.data().await {
        let _ = body.flow_control().release_capacity(c.len());
    }
    let method = parts.method.to_string();
    let path = parts.uri.path().to_string();
    log.lock().unwrap().push(format!("{method} {path}"));
    let reg = format!("{REGISTRATIONS}/r1");
    let (status, location, out) = match (method.as_str(), path.as_str()) {
        ("POST", p) if p == REGISTRATIONS => (
            StatusCode::CREATED,
            Some(reg.clone()),
            Some(r#"{"registrationId":"r1"}"#),
        ),
        ("GET", p) if p == reg => (StatusCode::OK, None, Some("{}")),
        ("DELETE", p) if p == reg && reset_delete => {
            respond.send_reset(h2::Reason::INTERNAL_ERROR);
            return;
        }
        ("DELETE", p) if p == reg => (StatusCode::NO_CONTENT, None, None),
        _ => (StatusCode::NOT_FOUND, None, None),
    };
    let mut b = Response::builder().status(status);
    if let Some(loc) = location {
        b = b.header(http::header::LOCATION, loc);
    }
    if out.is_some() {
        b = b.header(http::header::CONTENT_TYPE, "application/json");
    }
    let Ok(mut send) = respond.send_response(b.body(()).unwrap(), out.is_none()) else {
        return;
    };
    if let Some(out) = out {
        let _ = send.send_data(Bytes::from(out), true);
    }
}

/// A fresh directory for one run's config and log.
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("nr-she-eas-472-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The sidecar's config: D443A enabled, plus `d443b` verbatim (a block line,
/// or nothing). Ephemeral listener ports, so runs never collide.
fn config(api_root: &str, d443b: &str) -> String {
    format!(
        "eas_id: eas-local-2\naddress: 127.0.0.1\nstamp_port: 0\njob_port: 0\n\
         max_resp_time_ms: 8\navl_comp: 50\nees: {{ api_root: \"{api_root}\" }}\n\
         check_interval_s: 1\n\
         demo:\n  enabled: true\n  d443a-edge-budget: {{ enabled: true, mode: measured-budget }}\n\
         {d443b}"
    )
}

fn spawn(dir: &Path, config: &str) -> Child {
    let cfg = dir.join("eas.yaml");
    std::fs::write(&cfg, config).unwrap();
    let log = std::fs::File::create(dir.join("eas.log")).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nr-she-eas"))
        .arg("-c")
        .arg(&cfg)
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(log.try_clone().unwrap())
        .stderr(log)
        .spawn()
        .unwrap()
}

/// Wait for `what`, up to 20 s.
async fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Wait for the child to exit, up to 20 s; killed (and failed) past that.
async fn exit_of(child: &mut Child) -> ExitStatus {
    let mut status = None;
    wait_for("the sidecar to exit", || {
        status = child.try_wait().unwrap();
        status.is_some()
    })
    .await;
    status.unwrap()
}

fn signal(child: &Child, sig: &str) {
    let ok = Command::new("kill")
        .arg(format!("-{sig}"))
        .arg(child.id().to_string())
        .status()
        .unwrap()
        .success();
    assert!(ok, "kill -{sig}");
}

/// The name (without `SIG`) the shell's `kill -l` gives signal number `n`.
/// POSIX `kill -l <number>`, which dash (Debian's and Ubuntu's `sh`) and
/// bash both answer; dash refuses the other direction (`kill -l USR2`:
/// "Illegal number"), so a name is never turned into a number here.
fn signal_name(n: i32) -> String {
    let out = Command::new("sh")
        .args(["-c", &format!("kill -l {n}")])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .trim_start_matches("SIG")
        .to_string()
}

/// Start the sidecar, wait for its registration, send SIGUSR2; its exit,
/// the requests the stub saw and its log.
async fn unload_run(
    name: &str,
    d443b: &str,
    reset_delete: bool,
) -> (ExitStatus, Vec<String>, String) {
    let (api_root, seen) = stub_ees(reset_delete).await;
    let dir = scratch(name);
    let mut child = spawn(&dir, &config(&api_root, d443b));
    let post = format!("POST {REGISTRATIONS}");
    wait_for("the EAS registration", || {
        seen.lock().unwrap().contains(&post)
    })
    .await;
    signal(&child, "USR2");
    let status = exit_of(&mut child).await;
    let log = std::fs::read_to_string(dir.join("eas.log")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let seen = seen.lock().unwrap().clone();
    (status, seen, log)
}

fn deleted(seen: &[String]) -> bool {
    seen.contains(&format!("DELETE {REGISTRATIONS}/r1"))
}

/// Without the D443B block, with it disabled, or in a build without the
/// feature: SIGUSR2 ends the process by its default action, and the EAS is
/// not deregistered.
#[tokio::test(flavor = "multi_thread")]
async fn sigusr2_keeps_its_default_action_without_d443b_472() {
    let blocks = [
        "",
        "  d443b-eas-lifecycle: { enabled: false, mode: lifecycle }\n",
    ];
    // A build without the feature refuses the block's key, so only the first.
    #[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
    let blocks = &blocks[..1];
    for (i, block) in blocks.iter().enumerate() {
        let (status, seen, log) = unload_run(&format!("default-{i}"), block, false).await;
        assert_eq!(status.code(), None, "{block:?}: {status:?}\n{log}");
        assert_eq!(
            status.signal().map(signal_name).as_deref(),
            Some("USR2"),
            "{block:?}\n{log}"
        );
        assert!(!deleted(&seen), "{block:?}: {seen:?}");
        assert!(!log.contains("EAS-UNLOAD"), "{block:?}\n{log}");
    }
}

/// D443B enabled: SIGUSR2 deregisters the EAS and the sidecar exits 0.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
#[tokio::test(flavor = "multi_thread")]
async fn sigusr2_unloads_the_eas_with_d443b_472() {
    let block = "  d443b-eas-lifecycle: { enabled: true, mode: lifecycle }\n";
    let (status, seen, log) = unload_run("unload", block, false).await;
    assert_eq!(status.code(), Some(0), "{status:?}\n{log}");
    assert!(deleted(&seen), "{seen:?}");
    assert!(
        log.contains("EAS-UNLOAD eas=eas-local-2 (SIGUSR2): deregistering from the EES"),
        "{log}"
    );
    assert!(log.contains("EAS-DEREG eas=eas-local-2"), "{log}");
}

/// D443B enabled, but the deregistration gets no answer: the sidecar exits
/// 1, naming the failure, so the stop step knows the EES was not told.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
#[tokio::test(flavor = "multi_thread")]
async fn an_unload_the_ees_never_hears_exits_1_472() {
    let block = "  d443b-eas-lifecycle: { enabled: true, mode: lifecycle }\n";
    let (status, seen, log) = unload_run("unload-reset", block, true).await;
    assert_eq!(status.code(), Some(1), "{status:?}\n{log}");
    assert!(deleted(&seen), "{seen:?}");
    assert!(log.contains("unload failed, the EES was not told"), "{log}");
}
