//! `nr-she-eas`: an EAS sidecar of demo D443A (nextgsim#471). Non-normative.
//! See `nextgsim_she::d443a::eas` for what it does and its config.
//!
//! ```text
//! nr-she-eas -c eas.yaml                               # register, reflect STAMP, serve jobs
//! nr-she-eas -c eas.yaml --load 10                     # the load act: on SIGUSR1, avlComp -> 10
//! nr-she-eas -c eas.yaml --load 10 --load-after 30     # ... or 30 s after the first registration
//! nr-she-eas -c eas.yaml --load 10 --no-kpi-patch      # revert arm: load applied, the EES not told
//! nr-she-eas -c eas.yaml --load 5 --load-file /run/d443f/eas-load [--refresh-s 5]
//!                                                      # D443F: export the load to the co-located upfd
//! nr-she-eas -c eas.yaml --infer <sha256>              # the cascade run: also serve inference
//! kill -USR2 <pid>                                     # D443B: unload (deregister, exit 0)
//! nr-she-eas -c eas.yaml --load-in /run/d443b/load [--kpi-log-s 5]
//!                                                      # D443B: on SIGUSR1, the load in the file
//! ```
//!
//! The sidecar is demo-only: it refuses to start unless the demo is enabled,
//! and an unknown key or mode fails startup (`DemoConfigError`). It opens two
//! UDP listeners, the STAMP Session-Reflector and the job listener, both on
//! the configured `address` only (loopback by default; the `dn` address in
//! the demo), and no published port. It listens for no HTTP.
//!
//! `--infer` (the cascade run, nextgsim#474) opens a third UDP listener on the
//! same address, `infer_port`, that classifies samples with the large model
//! compiled into this binary; see `nextgsim_she::d443a::infer`. The argument is
//! the SHA-256 the weights must have. If they do not, an ERROR says so and no
//! infer listener is opened; the rest of the sidecar runs as without the flag.
//!
//! `--load-file` (demo D443F, nextgsim#476, feature `demo-d443f-compute-upf`)
//! writes the EAS's load for its co-located upfd; see `nextgsim_she::d443f`.
//! It is refused unless `demo.d443f-compute-upf` is enabled, which in turn
//! needs D443A; in mode `colocated-eas`, whose upfd reads the file, the
//! sidecar refuses to start without it.
//!
//! SIGUSR2 (demo D443B, nextgsim#472, feature `demo-d443b-eas-lifecycle`) is
//! the scale-in: with `demo.d443b-eas-lifecycle` enabled the sidecar
//! deregisters from the EES and exits 0, or 1 if the deregistration got no
//! answer; see `nextgsim_she::d443b`. Otherwise no SIGUSR2 handler is
//! installed and the signal keeps its default action.
//!
//! Also under D443B (P1b, `nextgsim_she::d443b::sidecar`): `--load-in`, read
//! on every SIGUSR1, so the load can rise and fall again; and the periodic
//! `EAS-KPI eas= avlComp= reqRate=` line, every `--kpi-log-s` (default 5 s).
//! Both are refused unless `demo.d443b-eas-lifecycle` is enabled, and in a
//! build without the feature.
//!
//! The config's `bind_address` is what the listeners bind while `address`
//! stays the advertised endPt (a relay in front). It needs only D443A, as the
//! sidecar itself does.

use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use nextgsim_demo::{demo_log, DemoRegistry, DemoRuntime, DemoSpec};
use nextgsim_she::d443a::eas::{Check, EasConfig, Registrar};
use nextgsim_she::d443a::job::JobStats;
use nextgsim_she::d443a::{ees_client, infer, job, stamp, KEY, MODES};
use tokio::net::UdpSocket;
use tokio::signal::unix::{signal, Signal, SignalKind};
use tokio::sync::Notify;

/// The demos this sidecar knows. D443A is always registered: the binary
/// exists only with its feature, and it is the sidecar's own demo. Every
/// other demo pushes its [`DemoSpec`] here **only under its own cargo
/// feature** (the toggle convention, nextgsim#458), so a block naming a demo
/// the build does not have fails startup with `DemoConfigError::UnknownKey`
/// (nextgsim#472 X6).
#[allow(clippy::vec_init_then_push)] // one push per demo feature
fn registry() -> DemoRegistry {
    let mut specs: Vec<DemoSpec> = Vec::new();
    // D443A, EES selection on a UPF-measured comm + compute budget (nextgsim#471).
    specs.push(DemoSpec {
        key: KEY,
        modes: MODES,
        requires: &[],
    });
    // D443F, compute-aware UPF selection with a co-located EAS (nextgsim#476):
    // the sidecar exports its load to its upfd.
    #[cfg(feature = "demo-d443f-compute-upf")]
    specs.push(DemoSpec {
        key: nextgsim_she::d443f::KEY,
        modes: nextgsim_she::d443f::MODES,
        requires: &[KEY],
    });
    // D443B, the EAS lifecycle (nextgsim#472): SIGUSR2 unloads the EAS.
    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    specs.push(DemoSpec {
        key: nextgsim_she::d443b::KEY,
        modes: nextgsim_she::d443b::MODES,
        requires: &[KEY],
    });
    DemoRegistry::new(&specs)
}

#[derive(Debug, PartialEq, Eq)]
struct Args {
    config: String,
    load: Option<u32>,
    load_after_s: Option<u64>,
    no_kpi_patch: bool,
    load_file: Option<String>,
    refresh_s: Option<u64>,
    load_in: Option<String>,
    kpi_log_s: Option<u64>,
    infer: Option<String>,
}

const USAGE: &str = "usage: nr-she-eas -c <eas.yaml> [--load <avlComp> [--load-after <s>] \
                     [--no-kpi-patch]] [--load-file <path> [--refresh-s <s>]] \
                     [--load-in <path>] [--kpi-log-s <s>] [--infer <sha256>]";

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        config: String::new(),
        load: None,
        load_after_s: None,
        no_kpi_patch: false,
        load_file: None,
        refresh_s: None,
        load_in: None,
        kpi_log_s: None,
        infer: None,
    };
    let mut config = None;
    let mut it = args.iter().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| USAGE.to_string());
        match arg.as_str() {
            "-c" | "--config" => config = Some(value()?),
            "--load" => {
                let v = value()?;
                a.load = Some(
                    v.parse::<u32>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("--load {v}: a positive avlComp"))?,
                );
            }
            "--load-after" => {
                let v = value()?;
                a.load_after_s = Some(
                    v.parse()
                        .map_err(|_| format!("--load-after {v}: seconds"))?,
                );
            }
            "--no-kpi-patch" => a.no_kpi_patch = true,
            "--load-file" => a.load_file = Some(value()?),
            "--refresh-s" => {
                let v = value()?;
                a.refresh_s = Some(v.parse().map_err(|_| format!("--refresh-s {v}: seconds"))?);
            }
            "--load-in" => a.load_in = Some(value()?),
            "--infer" => a.infer = Some(value()?),
            "--kpi-log-s" => {
                let v = value()?;
                a.kpi_log_s = Some(v.parse().map_err(|_| format!("--kpi-log-s {v}: seconds"))?);
            }
            _ => return Err(USAGE.to_string()),
        }
    }
    if a.load_in.is_some() && (a.load.is_some() || a.load_after_s.is_some() || a.no_kpi_patch) {
        return Err(format!(
            "--load-in replaces --load, --load-after and --no-kpi-patch; {USAGE}"
        ));
    }
    if a.load.is_none() && (a.load_after_s.is_some() || a.no_kpi_patch) {
        return Err(format!(
            "--load-after and --no-kpi-patch need --load; {USAGE}"
        ));
    }
    if a.load_file.is_none() && a.refresh_s.is_some() {
        return Err(format!("--refresh-s needs --load-file; {USAGE}"));
    }
    a.config = config.ok_or(USAGE)?;
    Ok(a)
}

/// Parse the config and check the demo gate, without installing anything.
fn prepare(text: &str) -> Result<(EasConfig, DemoRuntime, String), String> {
    let config: EasConfig = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
    config.validate()?;
    let root: serde_yaml::Value = serde_yaml::from_str(text).map_err(|e| e.to_string())?;
    let runtime = DemoRuntime::from_root(&root, registry()).map_err(|e| e.to_string())?;
    let Some(mode) = runtime.mode(KEY) else {
        return Err(format!(
            "nr-she-eas runs only with demo {KEY} enabled (demo.enabled and demo.{KEY}.enabled)"
        ));
    };
    Ok((config, runtime, mode))
}

/// D443F's load export: the file and its refresh period.
#[cfg(feature = "demo-d443f-compute-upf")]
type Export = (nextgsim_she::d443f::LoadFile, Duration);
/// No load export in a build without D443F.
#[cfg(not(feature = "demo-d443f-compute-upf"))]
type Export = std::convert::Infallible;

/// Check `--load-file` against the demo gate: it is refused unless D443F is
/// enabled, and its directory must exist. D443F in mode `colocated-eas`
/// without it is refused too; `sessions` needs no file and gets a WARN.
#[cfg(feature = "demo-d443f-compute-upf")]
fn load_export(args: &Args, runtime: &DemoRuntime) -> Result<Option<Export>, String> {
    use nextgsim_she::d443f;
    match (&args.load_file, runtime.mode(d443f::KEY)) {
        (Some(_), None) => Err(format!(
            "--load-file runs only with demo {k} enabled (demo.enabled and demo.{k}.enabled)",
            k = d443f::KEY
        )),
        (Some(path), Some(_)) => Ok(Some((
            d443f::LoadFile::new(path)?,
            d443f::refresh_period(args.refresh_s)?,
        ))),
        (None, Some(mode)) if d443f::mode_needs_load_file(&mode) => Err(format!(
            "demo {k} mode {mode} needs --load-file: without it upfd falls back to session \
             occupancy and the demo's selection is never compute-aware",
            k = d443f::KEY
        )),
        (None, Some(mode)) => {
            demo_log!(
                warn,
                d443f::KEY,
                "enabled (mode {mode}) without --load-file: this EAS exports no load, so its \
                 upfd falls back to session occupancy"
            );
            Ok(None)
        }
        (None, None) => Ok(None),
    }
}

/// `--load-file` in a build without D443F is refused, not ignored.
#[cfg(not(feature = "demo-d443f-compute-upf"))]
fn load_export(args: &Args, _runtime: &DemoRuntime) -> Result<Option<Export>, String> {
    if args.load_file.is_some() {
        return Err(
            "--load-file needs nr-she-eas built with feature demo-d443f-compute-upf".to_string(),
        );
    }
    Ok(None)
}

/// D443B's `--load-in` file (P1b).
#[cfg(feature = "demo-d443b-eas-lifecycle")]
type LoadIn = nextgsim_she::d443b::sidecar::LoadIn;
/// No `--load-in` in a build without D443B.
#[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
type LoadIn = std::convert::Infallible;

/// D443B's sidecar knobs: the `--load-in` file, if any, and the period of
/// the KPI line.
type Lifecycle = (Option<LoadIn>, Duration);

/// The first D443B knob that is set: `--load-in` or `--kpi-log-s`.
fn d443b_knob(args: &Args) -> Option<&'static str> {
    if args.load_in.is_some() {
        Some("--load-in")
    } else if args.kpi_log_s.is_some() {
        Some("--kpi-log-s")
    } else {
        None
    }
}

/// Check D443B's knobs against the demo gate: each is refused unless D443B
/// is enabled. Enabled, the KPI line runs (default period) and `--load-in`'s
/// directory must exist.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn lifecycle(args: &Args, runtime: &DemoRuntime) -> Result<Option<Lifecycle>, String> {
    use nextgsim_she::d443b::{self, sidecar};
    if runtime.mode(d443b::KEY).is_none() {
        return match d443b_knob(args) {
            Some(knob) => Err(format!(
                "{knob} runs only with demo {k} enabled (demo.enabled and demo.{k}.enabled)",
                k = d443b::KEY
            )),
            None => Ok(None),
        };
    }
    let load_in = args.load_in.as_deref().map(LoadIn::new).transpose()?;
    Ok(Some((load_in, sidecar::kpi_period(args.kpi_log_s)?)))
}

/// D443B's knobs in a build without D443B are refused, not ignored.
#[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
fn lifecycle(args: &Args, _runtime: &DemoRuntime) -> Result<Option<Lifecycle>, String> {
    match d443b_knob(args) {
        Some(knob) => Err(format!(
            "{knob} needs nr-she-eas built with feature demo-d443b-eas-lifecycle"
        )),
        None => Ok(None),
    }
}

/// Log D443B's KPI line every `period`.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn spawn_kpi_log(eas_id: &str, avl: &Arc<AtomicU32>, stats: &Arc<JobStats>, period: Duration) {
    tokio::spawn(nextgsim_she::d443b::sidecar::log_kpi(
        eas_id.to_string(),
        avl.clone(),
        stats.clone(),
        period,
    ));
}

#[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
fn spawn_kpi_log(_eas_id: &str, _avl: &Arc<AtomicU32>, _stats: &Arc<JobStats>, _period: Duration) {}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!("nr-she-eas: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().collect();
    let args = parse_args(&argv)?;
    let path = &args.config;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let (config, runtime, mode) = prepare(&text).map_err(|e| format!("{path}: {e}"))?;
    let export = load_export(&args, &runtime).map_err(|e| format!("{path}: {e}"))?;
    let lifecycle = lifecycle(&args, &runtime).map_err(|e| format!("{path}: {e}"))?;
    let runtime = nextgsim_demo::install(runtime).map_err(|e| format!("{path}: {e}"))?;

    let reflector = bind_when_available(config.stamp_addr()).await?;
    let jobs = bind_when_available(config.job_addr()).await?;
    demo_log!(
        warn,
        KEY,
        "EAS {} (mode {mode}): unauthenticated STAMP Session-Reflector on {} (TS 33.501 T.5 \
         departure) and the job listener on {}; no published port",
        config.eas_id,
        config.stamp_addr(),
        config.job_addr()
    );
    tokio::spawn(stamp::run(reflector, Arc::default()));
    let avl = Arc::new(AtomicU32::new(config.avl_comp));
    let stats = Arc::new(JobStats::default());
    tokio::spawn(job::serve(
        jobs,
        config.eas_id.clone(),
        avl.clone(),
        stats.clone(),
    ));
    if let Some(sha256) = &args.infer {
        start_inference(&config, sha256).await?;
    }
    let load_in = match lifecycle {
        Some((load_in, period)) => {
            spawn_kpi_log(&config.eas_id, &avl, &stats, period);
            load_in
        }
        None => None,
    };
    let load_changed = Arc::new(Notify::new());
    #[cfg(feature = "demo-d443f-compute-upf")]
    if let Some((file, refresh)) = export {
        use nextgsim_she::d443f;
        tokio::spawn(d443f::run(
            d443f::LoadExport::new(file, config.eas_id.clone(), config.avl_comp),
            avl.clone(),
            load_changed.clone(),
            refresh,
            d443f::unix_now,
        ));
    }
    #[cfg(not(feature = "demo-d443f-compute-upf"))]
    let _: Option<Export> = export;

    let client = ees_client(config.ees.oauth2.as_ref(), None, Duration::from_secs(3)).await?;
    let mut reg = Registrar::new(client, &config.ees.api_root, config.ad())
        .with_ees_instance(config.ees.nf_instance_id.as_deref());
    let interval = Duration::from_secs(config.check_interval_s.max(1));
    let mut usr1 = signal(SignalKind::user_defined1()).map_err(|e| format!("SIGUSR1: {e}"))?;
    let mut term = signal(SignalKind::terminate()).map_err(|e| format!("SIGTERM: {e}"))?;
    // Installed before the first registration, so an unload sent once the
    // EAS is registered is never the default action.
    let mut unload = unload_signal(runtime)?;
    let mut unloading = false;
    let mut load_at: Option<tokio::time::Instant> = None;
    let mut load_pending = args.load;
    let mut ticker = tokio::time::interval(interval);
    loop {
        let load_due = async {
            match load_at {
                Some(t) => tokio::time::sleep_until(t).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = ticker.tick() => {
                match reg.ensure().await {
                    Check::Registered(_) => {
                        if let (Some(after), None) = (args.load_after_s, load_at) {
                            if load_pending.is_some() {
                                load_at = Some(tokio::time::Instant::now() + Duration::from_secs(after));
                            }
                        }
                    }
                    Check::Alive | Check::Patched => {}
                    Check::Failed(why) => demo_log!(warn, KEY, "EAS-REG eas={}: {why}; retrying", config.eas_id),
                }
            }
            _ = usr1.recv() => {
                if let Some(l) = &load_in {
                    load_from(&mut reg, &avl, &load_changed, l).await;
                } else if let Some(l) = load_pending.take() {
                    apply_load(&mut reg, &avl, &load_changed, l, args.no_kpi_patch).await;
                } else {
                    demo_log!(info, KEY, "SIGUSR1: no --load pending");
                }
            }
            () = load_due => {
                load_at = None;
                if let Some(l) = load_pending.take() {
                    apply_load(&mut reg, &avl, &load_changed, l, args.no_kpi_patch).await;
                }
            }
            () = unload_requested(&mut unload) => {
                log_unload(&config.eas_id);
                unloading = true;
                break;
            }
            _ = term.recv() => break,
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    let dereg = reg.deregister().await;
    if unloading {
        // The scale-in's stop step must know whether the EES was told.
        return dereg.map_err(|e| {
            format!(
                "EAS-DEREG eas={}: {e}; unload failed, the EES was not told",
                config.eas_id
            )
        });
    }
    if let Err(e) = dereg {
        demo_log!(warn, KEY, "EAS-DEREG eas={}: {e}", config.eas_id);
    }
    Ok(())
}

/// `--infer`: serve inference with the large model if it has `sha256`, else
/// open no infer listener and say why. Whether it was opened.
async fn start_inference(config: &EasConfig, sha256: &str) -> Result<bool, String> {
    let model = match infer::large_model(sha256) {
        Ok(m) => m,
        Err(e) => {
            demo_log!(
                error,
                KEY,
                "cascade weights refused: id=large {e}; no infer listener"
            );
            return Ok(false);
        }
    };
    let addr = config.infer_addr();
    let socket = bind_when_available(addr).await?;
    demo_log!(
        info,
        KEY,
        "cascade weights verified id=large k={} sha256={sha256}; EAS {} serves inference on {addr}",
        model.k(),
        config.eas_id
    );
    tokio::spawn(infer::serve(
        socket,
        config.eas_id.clone(),
        model,
        Arc::default(),
    ));
    Ok(true)
}

/// SIGUSR2, D443B's unload, when that demo is enabled. Otherwise no handler
/// is installed, so SIGUSR2 keeps its default action (the process ends,
/// nothing is deregistered), as without the feature.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn unload_signal(runtime: &DemoRuntime) -> Result<Option<Signal>, String> {
    if runtime.mode(nextgsim_she::d443b::KEY).is_none() {
        return Ok(None);
    }
    signal(SignalKind::user_defined2())
        .map(Some)
        .map_err(|e| format!("SIGUSR2: {e}"))
}

/// No unload in a build without D443B: SIGUSR2 keeps its default action.
#[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
fn unload_signal(_runtime: &DemoRuntime) -> Result<Option<Signal>, String> {
    Ok(None)
}

/// Resolves when an unload is requested; never without a handler.
async fn unload_requested(unload: &mut Option<Signal>) {
    if let Some(s) = unload {
        if s.recv().await.is_some() {
            return;
        }
    }
    std::future::pending().await
}

#[cfg(feature = "demo-d443b-eas-lifecycle")]
fn log_unload(eas_id: &str) {
    use nextgsim_she::d443b;
    demo_log!(
        info,
        d443b::KEY,
        "{} eas={eas_id} (SIGUSR2): deregistering from the EES, then exiting",
        d443b::UNLOAD_LINE
    );
}

#[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
fn log_unload(_eas_id: &str) {}

/// The load act: the EAS has less compute from now on; unless
/// `no_kpi_patch`, the EES is told (merge-patch of `svcKpi.avlComp`). The
/// load export (D443F), if any, writes the change at once either way: the
/// compute is gone whether or not the EES hears of it.
async fn apply_load(
    reg: &mut Registrar,
    avl: &AtomicU32,
    load_changed: &Notify,
    load: u32,
    no_kpi_patch: bool,
) {
    let old = set_avl(avl, load_changed, load);
    if no_kpi_patch {
        demo_log!(
            warn,
            KEY,
            "LOAD eas={} avlComp {old} -> {load} locally; --no-kpi-patch: the EES is NOT told \
             (revert arm)",
            reg.ad().eas_id
        );
        return;
    }
    demo_log!(
        info,
        KEY,
        "LOAD eas={} avlComp {old} -> {load}",
        reg.ad().eas_id
    );
    // The advertisement changes now; the EES is told now if it can be, and
    // at every check until it holds it (a re-registration carries it too).
    reg.set_avl_comp(load);
    if let Check::Failed(why) = reg.ensure().await {
        demo_log!(
            warn,
            KEY,
            "EAS-KPI eas={}: {why}; retried at every check",
            reg.ad().eas_id
        );
    }
}

/// D443B's load act from `--load-in`: the file's load, applied as `--load`'s
/// is; the same load again is logged `(unchanged)` and the EES is not told;
/// a file that cannot be used is a WARN naming the reason, never its
/// contents, and the load stays.
#[cfg(feature = "demo-d443b-eas-lifecycle")]
async fn load_from(reg: &mut Registrar, avl: &AtomicU32, load_changed: &Notify, file: &LoadIn) {
    use nextgsim_she::d443b;
    match file.read() {
        Ok(load) if load == avl.load(Ordering::Relaxed) => demo_log!(
            info,
            d443b::KEY,
            "LOAD eas={} avlComp {load} -> {load} (unchanged)",
            reg.ad().eas_id
        ),
        Ok(load) => apply_load(reg, avl, load_changed, load, false).await,
        Err(why) => demo_log!(
            warn,
            d443b::KEY,
            "LOAD eas={} --load-in: {why}; load unchanged",
            reg.ad().eas_id
        ),
    }
}

#[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
async fn load_from(_reg: &mut Registrar, _avl: &AtomicU32, _changed: &Notify, file: &LoadIn) {
    match *file {}
}

/// Set the EAS's compute to `load` and wake the load export, if any, to
/// write it now; return the old value.
fn set_avl(avl: &AtomicU32, load_changed: &Notify, load: u32) -> u32 {
    let old = avl.swap(load, Ordering::Relaxed);
    load_changed.notify_one();
    old
}

/// Bind `addr`, waiting up to [`BIND_WAIT`] for it to appear (a `dn` address
/// can come up after the container starts).
async fn bind_when_available(addr: std::net::SocketAddr) -> Result<UdpSocket, String> {
    let deadline = tokio::time::Instant::now() + BIND_WAIT;
    loop {
        match UdpSocket::bind(addr).await {
            Ok(s) => return Ok(s),
            Err(e)
                if e.kind() == std::io::ErrorKind::AddrNotAvailable
                    && tokio::time::Instant::now() < deadline =>
            {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            Err(e) => return Err(format!("bind {addr}: {e}")),
        }
    }
}

const BIND_WAIT: Duration = Duration::from_secs(120);

#[cfg(test)]
mod tests {
    use super::*;

    const ON: &str = "eas_id: eas-local\nmax_resp_time_ms: 10\navl_comp: 50\n\
        ees: { api_root: \"http://172.23.0.31:7777\" }\n\
        demo:\n  enabled: true\n  d443a-edge-budget:\n    enabled: true\n    mode: measured-budget\n";

    fn argv(s: &str) -> Vec<String> {
        std::iter::once("nr-she-eas")
            .chain(s.split_whitespace())
            .map(str::to_string)
            .collect()
    }

    /// The sidecar is demo-only: no block, the kill switch off or the demo's
    /// own flag off refuse to start; `mode: bogus` fails with UnknownMode.
    #[test]
    fn the_sidecar_refuses_to_start_unless_the_demo_is_enabled_471() {
        for text in [
            ON.split("demo:").next().unwrap().to_string(),
            ON.replace("  enabled: true\n  d443a", "  enabled: false\n  d443a"),
            ON.replace("    enabled: true\n", "    enabled: false\n"),
        ] {
            let err = prepare(&text).expect_err(&text);
            assert!(
                err.contains("runs only with demo d443a-edge-budget enabled"),
                "{err}"
            );
        }
        let err = prepare(&ON.replace("measured-budget", "bogus")).expect_err("bogus");
        assert!(
            err.contains("unknown mode \"bogus\" for demo \"d443a-edge-budget\""),
            "{err}"
        );
        assert!(prepare(&format!("{ON}bogus_field: 1\n")).is_err());
        for mode in MODES {
            let (_, _, m) = prepare(&ON.replace("measured-budget", mode)).unwrap();
            assert_eq!(m, *mode);
        }
    }

    /// The registry is a list a demo feature can push to; a default build
    /// holds D443A alone, and a block for any other demo, even one another
    /// build of the sidecar knows, fails startup naming the known keys.
    #[test]
    fn a_demo_block_this_build_does_not_register_is_refused_472() {
        #[allow(unused_mut)] // a push per demo feature
        let mut known = vec![KEY];
        #[cfg(feature = "demo-d443f-compute-upf")]
        known.push("d443f-compute-upf");
        #[cfg(feature = "demo-d443b-eas-lifecycle")]
        known.push("d443b-eas-lifecycle");
        let unknown: Vec<(&str, bool)> =
            ["d443f-compute-upf", "d443b-eas-lifecycle", "no-such-demo"]
                .into_iter()
                .filter(|k| !known.contains(k))
                .flat_map(|k| [(k, true), (k, false)])
                .collect();
        assert!(unknown.contains(&("no-such-demo", false)));
        assert_eq!(registry().keys(), known);
        for (key, enabled) in unknown {
            let text = format!("{ON}  {key}:\n    enabled: {enabled}\n    mode: colocated-eas\n");
            let err = prepare(&text).expect_err(&text);
            assert_eq!(
                err,
                format!("demo config: unknown demo key \"{key}\" (this binary knows {known:?})"),
                "{text}"
            );
        }
    }

    /// D443F enabled without `--load-file`: `colocated-eas`, whose upfd reads
    /// the file, refuses to start (it would silently degrade to occupancy
    /// only); `sessions`, which reads none, starts and exports nothing.
    #[cfg(feature = "demo-d443f-compute-upf")]
    #[test]
    fn colocated_eas_needs_the_load_file_and_sessions_does_not_476() {
        let no_file = parse_args(&argv("-c e.yaml")).unwrap();
        let (_, runtime, _) = prepare(&with_d443f(true, "colocated-eas")).unwrap();
        let err = load_export(&no_file, &runtime).expect_err("colocated-eas without a file");
        assert!(
            err.contains("demo d443f-compute-upf mode colocated-eas needs --load-file"),
            "{err}"
        );
        let (_, runtime, _) = prepare(&with_d443f(true, "sessions")).unwrap();
        assert!(load_export(&no_file, &runtime).unwrap().is_none());
        assert!(nextgsim_she::d443f::mode_needs_load_file("colocated-eas"));
        assert!(!nextgsim_she::d443f::mode_needs_load_file("sessions"));
    }

    /// The load act wakes the load export, so the change is written at once
    /// rather than at the next refresh.
    #[tokio::test]
    async fn the_load_act_wakes_the_load_export_476() {
        let avl = AtomicU32::new(50);
        let changed = Notify::new();
        assert_eq!(set_avl(&avl, &changed, 5), 50);
        assert_eq!(avl.load(Ordering::Relaxed), 5);
        tokio::time::timeout(Duration::from_millis(100), changed.notified())
            .await
            .expect("the export is woken");
    }

    /// `--load-file` and `--refresh-s` parse; a refresh needs a file.
    #[test]
    fn the_load_file_knobs_parse_and_a_refresh_needs_a_file_476() {
        let a = parse_args(&argv(
            "-c e.yaml --load 5 --load-file /run/d443f/eas-load --refresh-s 3",
        ))
        .unwrap();
        assert_eq!(a.load_file.as_deref(), Some("/run/d443f/eas-load"));
        assert_eq!(a.refresh_s, Some(3));
        assert_eq!(parse_args(&argv("-c e.yaml")).unwrap().load_file, None);
        assert!(parse_args(&argv("-c e.yaml --refresh-s 3")).is_err());
        assert!(parse_args(&argv("-c e.yaml --load-file f --refresh-s x")).is_err());
        assert!(parse_args(&argv("-c e.yaml --load-file")).is_err());
    }

    /// A build without D443F refuses `--load-file` rather than ignore it.
    #[cfg(not(feature = "demo-d443f-compute-upf"))]
    #[test]
    fn the_load_file_needs_the_d443f_build_476() {
        let (_, runtime, _) = prepare(ON).unwrap();
        let args = parse_args(&argv("-c e.yaml --load-file /tmp/eas-load")).unwrap();
        let err = load_export(&args, &runtime).expect_err("no d443f");
        assert!(err.contains("feature demo-d443f-compute-upf"), "{err}");
        assert!(
            load_export(&parse_args(&argv("-c e.yaml")).unwrap(), &runtime)
                .unwrap()
                .is_none()
        );
    }

    #[cfg(feature = "demo-d443f-compute-upf")]
    fn with_d443f(enabled: bool, mode: &str) -> String {
        format!("{ON}  d443f-compute-upf:\n    enabled: {enabled}\n    mode: {mode}\n")
    }

    /// `--load-file` is refused unless D443F is enabled; D443F needs D443A and
    /// a known mode; with both enabled the file's directory must exist and the
    /// refresh is bounded.
    #[cfg(feature = "demo-d443f-compute-upf")]
    #[test]
    fn the_load_file_is_refused_unless_the_demo_is_enabled_476() {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        let file = format!("{dir}/nr-she-eas-476-load");
        let args = parse_args(&argv(&format!("-c e.yaml --load-file {file}"))).unwrap();

        for text in [ON.to_string(), with_d443f(false, "colocated-eas")] {
            let (_, runtime, _) = prepare(&text).unwrap();
            let err = load_export(&args, &runtime).expect_err(&text);
            assert!(
                err.contains("--load-file runs only with demo d443f-compute-upf enabled"),
                "{err}"
            );
        }

        let err = prepare(&with_d443f(true, "colocated-eas").replace(
            "  d443a-edge-budget:\n    enabled: true",
            "  d443a-edge-budget:\n    enabled: false",
        ))
        .expect_err("d443f without d443a");
        assert!(
            err.contains("demo \"d443f-compute-upf\" requires demo \"d443a-edge-budget\""),
            "{err}"
        );
        let err = prepare(&with_d443f(true, "bogus")).expect_err("bogus");
        assert!(
            err.contains("unknown mode \"bogus\" for demo \"d443f-compute-upf\""),
            "{err}"
        );

        for mode in nextgsim_she::d443f::MODES {
            let (_, runtime, _) = prepare(&with_d443f(true, mode)).unwrap();
            let (f, refresh) = load_export(&args, &runtime).unwrap().expect("exported");
            assert_eq!(f.path(), std::path::Path::new(&file));
            assert_eq!(refresh, Duration::from_secs(5));
        }
        let (_, runtime, _) = prepare(&with_d443f(true, "colocated-eas")).unwrap();
        let slow = parse_args(&argv(&format!(
            "-c e.yaml --load-file {file} --refresh-s 11"
        )))
        .unwrap();
        assert!(load_export(&slow, &runtime)
            .unwrap_err()
            .contains("--refresh-s 11"));
        let nodir = parse_args(&argv("-c e.yaml --load-file /nonexistent-476/eas-load")).unwrap();
        assert!(load_export(&nodir, &runtime)
            .unwrap_err()
            .contains("does not exist"));
    }

    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    fn with_d443b(enabled: bool, mode: &str) -> String {
        format!("{ON}  d443b-eas-lifecycle:\n    enabled: {enabled}\n    mode: {mode}\n")
    }

    /// D443B registers with D443A required and the plan's modes; `mode: bogus`
    /// fails startup.
    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    #[test]
    fn d443b_needs_d443a_and_a_known_mode_472() {
        use nextgsim_she::d443b;
        for mode in d443b::MODES {
            let (_, runtime, _) = prepare(&with_d443b(true, mode)).unwrap();
            assert_eq!(runtime.mode(d443b::KEY).as_deref(), Some(*mode));
        }
        let err = prepare(&with_d443b(true, "bogus")).expect_err("bogus");
        assert!(
            err.contains("unknown mode \"bogus\" for demo \"d443b-eas-lifecycle\""),
            "{err}"
        );
        let err = prepare(&with_d443b(true, "lifecycle").replace(
            "  d443a-edge-budget:\n    enabled: true",
            "  d443a-edge-budget:\n    enabled: false",
        ))
        .expect_err("d443b without d443a");
        assert!(
            err.contains("demo \"d443b-eas-lifecycle\" requires demo \"d443a-edge-budget\""),
            "{err}"
        );
    }

    /// The unload handler is installed only with D443B enabled; without the
    /// block, or with it disabled, SIGUSR2 keeps its default action. (The
    /// signal itself is exercised on the built binary, in
    /// `tests/nr_she_eas_unload.rs`.)
    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    #[tokio::test]
    async fn the_unload_handler_follows_the_d443b_block_472() {
        for mode in nextgsim_she::d443b::MODES {
            let (_, runtime, _) = prepare(&with_d443b(true, mode)).unwrap();
            assert!(unload_signal(&runtime).unwrap().is_some(), "{mode}");
        }
        for text in [ON.to_string(), with_d443b(false, "lifecycle")] {
            let (_, runtime, _) = prepare(&text).unwrap();
            assert!(unload_signal(&runtime).unwrap().is_none(), "{text}");
        }
    }

    /// A build without D443B installs no unload handler, whatever the config.
    #[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
    #[tokio::test]
    async fn no_unload_handler_without_the_d443b_build_472() {
        let (_, runtime, _) = prepare(ON).unwrap();
        assert!(unload_signal(&runtime).unwrap().is_none());
    }

    /// Without a handler, no unload is ever requested.
    #[tokio::test]
    async fn no_handler_requests_no_unload_472() {
        let waited =
            tokio::time::timeout(Duration::from_millis(50), unload_requested(&mut None)).await;
        assert!(waited.is_err());
    }

    /// Without `address:` both listeners bind loopback; a wildcard address is
    /// refused (it would also be the endPt the EES hands out).
    #[test]
    fn the_listeners_default_to_loopback_and_never_a_wildcard_471() {
        let (c, _, _) = prepare(ON).unwrap();
        assert_eq!(c.stamp_addr(), "127.0.0.1:862".parse().unwrap());
        assert_eq!(c.job_addr(), "127.0.0.1:9471".parse().unwrap());
        for wild in ["0.0.0.0", "\"::\""] {
            let err = prepare(&format!("address: {wild}\n{ON}")).expect_err(wild);
            assert!(err.contains("wildcard"), "{err}");
        }
        let (c, _, _) = prepare(&format!("address: 10.60.0.11\nstamp_port: 8620\n{ON}")).unwrap();
        assert_eq!(c.stamp_addr(), "10.60.0.11:8620".parse().unwrap());
    }

    #[test]
    fn the_load_knobs_parse_and_need_a_load_471() {
        assert_eq!(
            parse_args(&argv("-c e.yaml --load 10 --load-after 30 --no-kpi-patch")).unwrap(),
            Args {
                config: "e.yaml".into(),
                load: Some(10),
                load_after_s: Some(30),
                no_kpi_patch: true,
                load_file: None,
                refresh_s: None,
                load_in: None,
                kpi_log_s: None,
                infer: None,
            }
        );
        assert!(parse_args(&argv("-c e.yaml --no-kpi-patch")).is_err());
        assert!(parse_args(&argv("-c e.yaml --load-after 3")).is_err());
        assert!(parse_args(&argv("-c e.yaml --load 0")).is_err());
        assert!(parse_args(&argv("--load 3")).is_err());
        assert_eq!(parse_args(&argv("-c e.yaml")).unwrap().load, None);
    }

    /// `--load-in` and `--kpi-log-s` parse; `--load-in` replaces the one-shot
    /// `--load` and its knobs rather than mix with them.
    #[test]
    fn the_d443b_knobs_parse_and_load_in_replaces_load_472() {
        let a = parse_args(&argv("-c e.yaml --load-in /run/d443b/load --kpi-log-s 2")).unwrap();
        assert_eq!(a.load_in.as_deref(), Some("/run/d443b/load"));
        assert_eq!(a.kpi_log_s, Some(2));
        assert_eq!(a.load, None);
        for bad in [
            "-c e.yaml --load-in f --load 5",
            "-c e.yaml --load-in f --load 5 --load-after 3",
            "-c e.yaml --load-in f --load 5 --no-kpi-patch",
        ] {
            let err = parse_args(&argv(bad)).expect_err(bad);
            assert!(err.starts_with("--load-in replaces --load"), "{bad}: {err}");
        }
        assert!(parse_args(&argv("-c e.yaml --kpi-log-s x")).is_err());
        assert!(parse_args(&argv("-c e.yaml --load-in")).is_err());
        let a = parse_args(&argv("-c e.yaml --load-in f --load-file g")).unwrap();
        assert_eq!(
            (a.load_in.as_deref(), a.load_file.as_deref()),
            (Some("f"), Some("g"))
        );
    }

    /// `bind_address` is what the listeners bind; `address` stays the
    /// advertised endPt. A wildcard is refused for it too.
    #[test]
    fn bind_address_is_bound_and_address_stays_the_endpt_472() {
        let (c, _, _) = prepare(&format!(
            "address: 10.60.0.11\nbind_address: 127.0.0.1\nstamp_port: 8620\n{ON}"
        ))
        .unwrap();
        assert_eq!(c.stamp_addr(), "127.0.0.1:8620".parse().unwrap());
        assert_eq!(c.job_addr(), "127.0.0.1:9471".parse().unwrap());
        assert_eq!(c.ad().ip, "10.60.0.11".parse::<std::net::IpAddr>().unwrap());
        let (c, _, _) = prepare(&format!("address: 10.60.0.11\n{ON}")).unwrap();
        assert_eq!(c.job_addr(), "10.60.0.11:9471".parse().unwrap());
        for wild in ["0.0.0.0", "\"::\""] {
            let err = prepare(&format!("bind_address: {wild}\n{ON}")).expect_err(wild);
            assert!(
                err.contains("bind_address") && err.contains("wildcard"),
                "{err}"
            );
        }
    }

    /// D443A alone is enough for `bind_address` (its relay), in a build with
    /// or without D443B; without D443A the sidecar refuses it with the rest.
    #[test]
    fn bind_address_needs_only_d443a() {
        let text = format!("address: 10.60.0.11\nbind_address: 127.0.0.1\n{ON}");
        let (c, runtime, _) = prepare(&text).unwrap();
        assert_eq!(c.job_addr(), "127.0.0.1:9471".parse().unwrap());
        let none = parse_args(&argv("-c e.yaml")).unwrap();
        assert!(lifecycle(&none, &runtime).unwrap().is_none());
        let off = text.replace("    enabled: true\n", "    enabled: false\n");
        let err = prepare(&off).expect_err("D443A off");
        assert!(
            err.contains("runs only with demo d443a-edge-budget"),
            "{err}"
        );
    }

    #[test]
    fn infer_parses_and_its_port_follows_the_listen_address_474() {
        assert_eq!(parse_args(&argv("-c e.yaml")).unwrap().infer, None);
        let a = parse_args(&argv("-c e.yaml --load 5 --infer ab12")).unwrap();
        assert_eq!((a.infer.as_deref(), a.load), (Some("ab12"), Some(5)));
        assert!(parse_args(&argv("-c e.yaml --infer")).is_err());
        let (c, _, _) = prepare(&format!(
            "address: 10.60.0.11\nbind_address: 127.0.0.1\n{ON}"
        ))
        .unwrap();
        assert_eq!(c.infer_addr(), "127.0.0.1:9474".parse().unwrap());
        let (c, _, _) = prepare(&format!("infer_port: 9500\n{ON}")).unwrap();
        assert_eq!(c.infer_addr().port(), 9500);
    }

    /// Weights that do not have the given hash open no listener; the right
    /// hash does.
    #[tokio::test]
    async fn refused_weights_open_no_infer_listener_474() {
        use nextgsim_semantic::d443a_cascade::LARGE_SHA256;
        let free = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let port = free.local_addr().unwrap().port();
        drop(free);
        let (c, _, _) = prepare(&format!("infer_port: {port}\n{ON}")).unwrap();
        let wrong = LARGE_SHA256.replace('9', "8");
        for bad in ["", "ab12", wrong.as_str()] {
            assert_eq!(start_inference(&c, bad).await, Ok(false), "{bad:?}");
        }
        drop(UdpSocket::bind(c.infer_addr()).await.expect("still free"));
        assert_eq!(start_inference(&c, LARGE_SHA256).await, Ok(true));
        assert!(UdpSocket::bind(c.infer_addr()).await.is_err(), "bound");
    }

    /// The D443B knobs, one at a time, as (args, config).
    fn d443b_knobs(base: &str) -> Vec<(&'static str, Args, String)> {
        let dir = std::env::temp_dir().to_string_lossy().into_owned();
        vec![
            (
                "--load-in",
                parse_args(&argv(&format!("-c e.yaml --load-in {dir}/eas-load-472"))).unwrap(),
                base.to_string(),
            ),
            (
                "--kpi-log-s",
                parse_args(&argv("-c e.yaml --kpi-log-s 2")).unwrap(),
                base.to_string(),
            ),
        ]
    }

    /// Each D443B knob is refused unless D443B is enabled; enabled, the KPI
    /// line runs (default 5 s), `--load-in` needs its directory and
    /// `--kpi-log-s` is bounded.
    #[cfg(feature = "demo-d443b-eas-lifecycle")]
    #[test]
    fn the_d443b_knobs_are_refused_unless_the_demo_is_enabled_472() {
        for base in [ON.to_string(), with_d443b(false, "lifecycle")] {
            for (knob, args, text) in d443b_knobs(&base) {
                let (_, runtime, _) = prepare(&text).unwrap();
                let err = lifecycle(&args, &runtime).expect_err(knob);
                assert_eq!(
                    err,
                    format!(
                        "{knob} runs only with demo d443b-eas-lifecycle enabled \
                         (demo.enabled and demo.d443b-eas-lifecycle.enabled)"
                    )
                );
            }
            let (_, runtime, _) = prepare(&base).unwrap();
            let none = parse_args(&argv("-c e.yaml")).unwrap();
            assert!(lifecycle(&none, &runtime).unwrap().is_none());
        }
        for mode in nextgsim_she::d443b::MODES {
            for (knob, args, text) in d443b_knobs(&with_d443b(true, mode)) {
                let (_, runtime, _) = prepare(&text).unwrap();
                let (load_in, period) = lifecycle(&args, &runtime).unwrap().expect(knob);
                assert_eq!(load_in.is_some(), knob == "--load-in", "{knob}");
                let want = if knob == "--kpi-log-s" { 2 } else { 5 };
                assert_eq!(period, Duration::from_secs(want), "{knob}");
            }
        }
        let (_, runtime, _) = prepare(&with_d443b(true, "lifecycle")).unwrap();
        let none = parse_args(&argv("-c e.yaml")).unwrap();
        let (load_in, period) = lifecycle(&none, &runtime).unwrap().expect("on");
        assert!(load_in.is_none());
        assert_eq!(period, Duration::from_secs(5));
        let slow = parse_args(&argv("-c e.yaml --kpi-log-s 61")).unwrap();
        assert!(lifecycle(&slow, &runtime)
            .unwrap_err()
            .contains("--kpi-log-s 61"));
        let nodir = parse_args(&argv("-c e.yaml --load-in /nonexistent-472/load")).unwrap();
        assert!(lifecycle(&nodir, &runtime)
            .unwrap_err()
            .contains("does not exist"));
    }

    /// A build without D443B refuses each knob rather than ignore it.
    #[cfg(not(feature = "demo-d443b-eas-lifecycle"))]
    #[test]
    fn the_d443b_knobs_need_the_d443b_build_472() {
        for (knob, args, text) in d443b_knobs(ON) {
            let (_, runtime, _) = prepare(&text).unwrap();
            let err = lifecycle(&args, &runtime).expect_err(knob);
            assert_eq!(
                err,
                format!("{knob} needs nr-she-eas built with feature demo-d443b-eas-lifecycle")
            );
        }
        let (_, runtime, _) = prepare(ON).unwrap();
        let none = parse_args(&argv("-c e.yaml")).unwrap();
        assert!(lifecycle(&none, &runtime).unwrap().is_none());
    }
}
