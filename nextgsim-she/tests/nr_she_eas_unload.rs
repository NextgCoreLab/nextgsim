//! The built `nr-she-eas` under demo D443B (nextgsim#472).
//!
//! - P1, the unload: with `demo.d443b-eas-lifecycle` enabled, SIGUSR2
//!   deregisters the EAS at the EES and the sidecar exits 0; a deregistration
//!   with no answer exits 1. Without the block, with it disabled, or in a build
//!   without the feature, SIGUSR2 keeps its default action: the process ends
//!   on the signal and nothing is deregistered.
//! - P1b: `--load-in` moves the load both ways on SIGUSR1, the periodic
//!   `EAS-KPI` line follows it, and `bind_address` is bound while `address`
//!   stays the endPt; none of it without D443B.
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
/// (200), merge-patched (204) and deleted (204, or a stream reset when
/// `reset_delete`). It records `"<METHOD> <path>"` for each request, then
/// `"<METHOD> <path> <body>"` for one with a body.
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
    let mut octets = Vec::new();
    while let Some(Ok(c)) = body.data().await {
        let _ = body.flow_control().release_capacity(c.len());
        octets.extend_from_slice(&c);
    }
    let method = parts.method.to_string();
    let path = parts.uri.path().to_string();
    {
        let mut log = log.lock().unwrap();
        log.push(format!("{method} {path}"));
        if !octets.is_empty() {
            log.push(format!(
                "{method} {path} {}",
                String::from_utf8_lossy(&octets)
            ));
        }
    }
    let reg = format!("{REGISTRATIONS}/r1");
    let (status, location, out) = match (method.as_str(), path.as_str()) {
        ("POST", p) if p == REGISTRATIONS => (
            StatusCode::CREATED,
            Some(reg.clone()),
            Some(r#"{"registrationId":"r1"}"#),
        ),
        ("GET", p) if p == reg => (StatusCode::OK, None, Some("{}")),
        ("PATCH", p) if p == reg => (StatusCode::NO_CONTENT, None, None),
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
    spawn_with(dir, config, &[])
}

/// [`spawn`] with more arguments after `-c <eas.yaml>`.
fn spawn_with(dir: &Path, config: &str, args: &[&str]) -> Child {
    let cfg = dir.join("eas.yaml");
    std::fs::write(&cfg, config).unwrap();
    let log = std::fs::File::create(dir.join("eas.log")).unwrap();
    Command::new(env!("CARGO_BIN_EXE_nr-she-eas"))
        .arg("-c")
        .arg(&cfg)
        .args(args)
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

#[cfg(feature = "demo-d443b-eas-lifecycle")]
const D443B_ON: &str = "  d443b-eas-lifecycle: { enabled: true, mode: lifecycle }\n";

fn log_of(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("eas.log")).unwrap_or_default()
}

/// The `avlComp` of each periodic `EAS-KPI` line, in order.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn kpi_values(log: &str) -> Vec<u32> {
    let head = "EAS-KPI eas=eas-local-2 avlComp=";
    log.lines()
        .filter_map(|l| l.split_once(head))
        .map(|(_, rest)| {
            let (n, rate) = rest.split_once(" reqRate=").expect(rest);
            assert!(rate.contains('.'), "{rest}");
            n.parse().unwrap()
        })
        .collect()
}

/// The avlComp values the EES was merge-patched with, in order.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn patched(seen: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
    seen.lock()
        .unwrap()
        .iter()
        .filter(|r| r.starts_with("PATCH ") && r.contains('{'))
        .map(|r| {
            let at = r.find("\"avlComp\":").expect(r) + "\"avlComp\":".len();
            r[at..].chars().take_while(char::is_ascii_digit).collect()
        })
        .collect()
}

/// Write the `--load-in` file as the demo's driver does: a temporary file
/// renamed over the path.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn write_load(path: &Path, text: &str) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

/// `--load-in` under D443B: the load goes 40 -> 5 -> 5 -> 40. Each new value
/// is merge-patched at the EES and the periodic line follows it; the same
/// value again is `(unchanged)` with no PATCH; a bad file is a WARN naming
/// the reason, not the contents, and the load stays.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
#[tokio::test(flavor = "multi_thread")]
async fn load_in_moves_the_load_both_ways_and_the_kpi_line_follows_472() {
    let (api_root, seen) = stub_ees(false).await;
    let dir = scratch("load-in");
    let load = dir.join("load");
    let load_arg = load.to_string_lossy().into_owned();
    let cfg = config(&api_root, D443B_ON).replace("avl_comp: 50", "avl_comp: 40");
    let mut child = spawn_with(&dir, &cfg, &["--load-in", &load_arg, "--kpi-log-s", "1"]);
    let post = format!("POST {REGISTRATIONS}");
    wait_for("the EAS registration", || {
        seen.lock().unwrap().contains(&post)
    })
    .await;
    wait_for("the first KPI line", || kpi_values(&log_of(&dir)) == [40]).await;

    write_load(&load, "avl_comp=5\n");
    signal(&child, "USR1");
    wait_for("the PATCH to 5", || patched(&seen) == ["5"]).await;
    wait_for("the KPI line at 5", || {
        kpi_values(&log_of(&dir)).ends_with(&[5, 5])
    })
    .await;
    let log = log_of(&dir);
    assert!(
        log.contains("LOAD eas=eas-local-2 avlComp 40 -> 5"),
        "{log}"
    );
    assert!(
        log.contains("EAS-KPI-PATCH eas=eas-local-2 svcKpi.avlComp=5 (204)"),
        "{log}"
    );

    write_load(&load, "avl_comp=5\n");
    signal(&child, "USR1");
    wait_for("the unchanged line", || {
        log_of(&dir).contains("LOAD eas=eas-local-2 avlComp 5 -> 5 (unchanged)")
    })
    .await;
    let lines = kpi_values(&log_of(&dir)).len();
    wait_for("two more KPI lines", || {
        kpi_values(&log_of(&dir)).len() >= lines + 2
    })
    .await;
    assert_eq!(patched(&seen), ["5"], "the same load again is not patched");

    write_load(&load, "avl_comp=40\n");
    signal(&child, "USR1");
    wait_for("the PATCH to 40", || patched(&seen) == ["5", "40"]).await;
    wait_for("the KPI line at 40", || {
        kpi_values(&log_of(&dir)).ends_with(&[40, 40])
    })
    .await;

    write_load(&load, "token=d443b-secret-472\n");
    signal(&child, "USR1");
    wait_for("the WARN", || {
        log_of(&dir).contains("--load-in: not one line avl_comp=<n> (n > 0); load unchanged")
    })
    .await;
    let lines = kpi_values(&log_of(&dir)).len();
    wait_for("another KPI line", || {
        kpi_values(&log_of(&dir)).len() > lines
    })
    .await;
    std::fs::remove_file(&load).unwrap();
    signal(&child, "USR1");
    wait_for("the missing WARN", || {
        log_of(&dir).contains("--load-in: missing; load unchanged")
    })
    .await;

    signal(&child, "TERM");
    let status = exit_of(&mut child).await;
    let log = log_of(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status.code(), Some(0), "{status:?}\n{log}");
    assert!(!log.contains("d443b-secret-472"), "{log}");
    let mut values = kpi_values(&log);
    assert_eq!(values.last(), Some(&40), "{log}");
    values.dedup();
    assert_eq!(values, [40, 5, 40], "{log}");
    assert_eq!(patched(&seen), ["5", "40"]);
}

/// `bind_address` under D443B: the listeners bind it (the job port is taken
/// on 127.0.0.1), and the registration still advertises `address`.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
#[tokio::test(flavor = "multi_thread")]
async fn bind_address_is_bound_and_address_is_advertised_472() {
    let port = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let (api_root, seen) = stub_ees(false).await;
    let dir = scratch("bind");
    let cfg = config(&api_root, D443B_ON)
        .replace(
            "address: 127.0.0.1\n",
            "address: 10.60.0.11\nbind_address: 127.0.0.1\n",
        )
        .replace("job_port: 0", &format!("job_port: {port}"));
    let mut child = spawn(&dir, &cfg);
    let post = format!("POST {REGISTRATIONS}");
    wait_for("the EAS registration", || {
        seen.lock().unwrap().contains(&post)
    })
    .await;
    let body = seen
        .lock()
        .unwrap()
        .iter()
        .find(|r| r.starts_with(&format!("{post} ")))
        .cloned()
        .expect("the POST body");
    assert!(body.contains("10.60.0.11"), "{body}");
    assert!(!body.contains("127.0.0.1"), "{body}");
    let taken = std::net::UdpSocket::bind(("127.0.0.1", port));
    assert_eq!(
        taken.map(|_| ()).map_err(|e| e.kind()),
        Err(std::io::ErrorKind::AddrInUse)
    );
    signal(&child, "TERM");
    let status = exit_of(&mut child).await;
    let log = log_of(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status.code(), Some(0), "{status:?}\n{log}");
}

/// Without D443B (no block, or in a build without the feature): no periodic
/// line, and `--load-in`, `--kpi-log-s` and `bind_address` fail startup.
#[tokio::test(flavor = "multi_thread")]
async fn no_kpi_line_and_no_d443b_knobs_without_d443b_472() {
    let (api_root, seen) = stub_ees(false).await;
    let dir = scratch("no-d443b");
    let mut child = spawn(&dir, &config(&api_root, ""));
    let post = format!("POST {REGISTRATIONS}");
    wait_for("the EAS registration", || {
        seen.lock().unwrap().contains(&post)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    signal(&child, "TERM");
    let status = exit_of(&mut child).await;
    let log = log_of(&dir);
    assert_eq!(status.code(), Some(0), "{status:?}\n{log}");
    assert!(!log.contains("EAS-KPI eas="), "{log}");

    let load = dir.join("load").to_string_lossy().into_owned();
    let knobs: [(&str, Vec<&str>, String); 3] = [
        ("--load-in", vec!["--load-in", &load], config(&api_root, "")),
        (
            "--kpi-log-s",
            vec!["--kpi-log-s", "2"],
            config(&api_root, ""),
        ),
        (
            "bind_address",
            vec![],
            config(&api_root, "").replace(
                "address: 127.0.0.1\n",
                "address: 127.0.0.1\nbind_address: 127.0.0.1\n",
            ),
        ),
    ];
    for (knob, args, cfg) in knobs {
        let mut child = spawn_with(&dir, &cfg, &args);
        let status = exit_of(&mut child).await;
        let log = log_of(&dir);
        assert_eq!(status.code(), Some(1), "{knob}: {status:?}\n{log}");
        #[cfg(feature = "demo-d443b-eas-lifecycle")]
        let why = format!("{knob} runs only with demo d443b-eas-lifecycle enabled");
        #[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
        let why = format!("{knob} needs nr-she-eas built with feature demo-d443b-eas-lifecycle");
        assert!(log.contains(&why), "{knob}\n{log}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// D443F's export follows a `--load-in` load as it follows `--load`'s: the
/// file reads 5, then 40 again.
#[cfg(all(
    feature = "demo-d443b-eas-lifecycle",
    feature = "demo-d443f-compute-upf"
))]
#[tokio::test(flavor = "multi_thread")]
async fn the_d443f_export_follows_a_load_in_load_472() {
    let (api_root, seen) = stub_ees(false).await;
    let dir = scratch("d443f");
    let load = dir.join("load");
    let export = dir.join("export");
    let (load_arg, export_arg) = (
        load.to_string_lossy().into_owned(),
        export.to_string_lossy().into_owned(),
    );
    let cfg = config(
        &api_root,
        &format!("{D443B_ON}  d443f-compute-upf: {{ enabled: true, mode: colocated-eas }}\n"),
    )
    .replace("avl_comp: 50", "avl_comp: 40");
    let mut child = spawn_with(
        &dir,
        &cfg,
        &["--load-in", &load_arg, "--load-file", &export_arg],
    );
    let post = format!("POST {REGISTRATIONS}");
    wait_for("the EAS registration", || {
        seen.lock().unwrap().contains(&post)
    })
    .await;
    let reads = |want: &str| std::fs::read_to_string(&export).is_ok_and(|t| t.starts_with(want));
    wait_for("the export at 40", || reads("avl_comp=40 capacity=40 ")).await;
    write_load(&load, "avl_comp=5\n");
    signal(&child, "USR1");
    wait_for("the export at 5", || reads("avl_comp=5 capacity=40 ")).await;
    write_load(&load, "avl_comp=40\n");
    signal(&child, "USR1");
    wait_for("the export at 40 again", || {
        reads("avl_comp=40 capacity=40 ")
    })
    .await;
    signal(&child, "TERM");
    let status = exit_of(&mut child).await;
    let log = log_of(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(status.code(), Some(0), "{status:?}\n{log}");
    assert_eq!(patched(&seen), ["5", "40"]);
}
