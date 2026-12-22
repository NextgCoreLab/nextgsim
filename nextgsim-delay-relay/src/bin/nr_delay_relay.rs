//! `nr-delay-relay`: relay UDP/TCP routes with a fixed delay plus jitter each
//! way, in userspace (no tc/netem, no capabilities). See the crate docs.
//!
//! ```text
//! nr-delay-relay --route name=eas-local-job,proto=udp,listen=10.60.0.11:9471,target=127.0.0.1:9471,delay_ms=2 \
//!                [--route ...] [--control 127.0.0.1:9479] [--src-map off|loopback24] \
//!                [--seed N] [--stats-interval-s 30]
//! nr-delay-relay ctl --control 127.0.0.1:9479 set 'eas-local-*' delay_ms=10
//! nr-delay-relay ctl --control 127.0.0.1:9479 stats
//! ```
//!
//! Exit status: 0 on SIGTERM/SIGINT (after the final stats lines), 1 when a
//! socket cannot be bound, 2 for a bad command line; `ctl`: 0 when the answer
//! starts with `ok`, 1 otherwise.

use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use clap::Parser;
use nextgsim_delay_relay::config::{parse_control, RouteSpec, SrcMap};
use nextgsim_delay_relay::relay::{Relay, RelayConfig};
use nextgsim_delay_relay::{control, LABEL};
use tracing::{error, info};

#[derive(Parser, Debug)]
#[command(
    name = "nr-delay-relay",
    about = "Userspace UDP/TCP delay relay (no tc/netem)"
)]
struct RunArgs {
    /// One route, repeatable: `name=..,proto=udp|tcp,listen=IP:port,target=IP:port,delay_ms=F`,
    /// optionally with `jitter_ms=F`, `max_flows=N`, `queue_packets=N` and `queue_bytes=N`.
    #[arg(long = "route", required = true)]
    routes: Vec<String>,
    /// Loopback IP:port for run-time `set` and `stats` (`ctl`).
    #[arg(long)]
    control: Option<String>,
    /// `loopback24`: the target sees client a.b.c.d as 127.b.c.d (Linux only).
    #[arg(long, default_value = "off")]
    src_map: String,
    /// Jitter seed (default: from the clock; logged either way).
    #[arg(long)]
    seed: Option<u64>,
    /// Seconds between stats lines; 0 for none (they are still logged at exit).
    #[arg(long, default_value_t = 30)]
    stats_interval_s: u64,
}

#[derive(Parser, Debug)]
#[command(
    name = "nr-delay-relay ctl",
    about = "Send one command to a running nr-delay-relay"
)]
struct CtlArgs {
    #[arg(long)]
    control: String,
    /// Answer timeout in milliseconds.
    #[arg(long, default_value_t = 2000)]
    timeout_ms: u64,
    /// `set <name|prefix*|*> delay_ms=F [jitter_ms=F]` or `stats [<name>]`.
    #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
    command: Vec<String>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("ctl") {
        let rest =
            std::iter::once("nr-delay-relay ctl".to_string()).chain(args.into_iter().skip(2));
        return ctl(&CtlArgs::parse_from(rest));
    }
    run(&RunArgs::parse())
}

fn ctl(a: &CtlArgs) -> ExitCode {
    let addr = match parse_control(&a.control) {
        Ok(addr) => addr,
        Err(e) => {
            eprintln!("nr-delay-relay ctl: {e}");
            return ExitCode::from(2);
        }
    };
    match control::request(
        addr,
        &a.command.join(" "),
        Duration::from_millis(a.timeout_ms),
    ) {
        Ok(answer) => {
            println!("{answer}");
            if answer.starts_with("ok") {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            eprintln!("nr-delay-relay ctl: {e}");
            ExitCode::from(1)
        }
    }
}

fn run(a: &RunArgs) -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_ansi(std::env::var_os("NO_COLOR").is_none())
        .init();

    let cfg = match build_config(a) {
        Ok(c) => c,
        Err(e) => {
            error!("nr-delay-relay: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = cfg.src_map.check_supported() {
        error!("nr-delay-relay: {e}");
        return ExitCode::from(2);
    }

    // Block SIGTERM and SIGINT before any thread starts, so every thread
    // inherits the mask and only `sigwait` below takes them.
    let signals = block_signals();

    let relay = match Relay::start(cfg) {
        Ok(r) => r,
        Err(e) => {
            error!("nr-delay-relay: {e}");
            return ExitCode::from(1);
        }
    };
    info!("{}", relay.banner());
    for r in &relay.routes {
        info!("{}", r.route_line());
    }

    if a.stats_interval_s > 0 {
        let routes = relay.routes.clone();
        let every = Duration::from_secs(a.stats_interval_s);
        let _ = std::thread::Builder::new()
            .name("relay-stats".into())
            .spawn(move || loop {
                std::thread::sleep(every);
                for r in &routes {
                    info!("{}", r.stats_line());
                }
            });
    }

    let sig = wait_for(&signals);
    for r in &relay.routes {
        info!("{}", r.stats_line());
    }
    info!("nr-delay-relay: stopping on signal {sig} {LABEL}");
    relay.stop();
    ExitCode::SUCCESS
}

fn build_config(a: &RunArgs) -> Result<RelayConfig, String> {
    let routes = a
        .routes
        .iter()
        .map(|r| RouteSpec::parse(r))
        .collect::<Result<Vec<_>, _>>()?;
    let control = a.control.as_deref().map(parse_control).transpose()?;
    Ok(RelayConfig {
        routes,
        src_map: SrcMap::parse(&a.src_map)?,
        control,
        seed: a.seed.unwrap_or_else(clock_seed),
    })
}

fn clock_seed() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
        u64::try_from(d.as_nanos() & u128::from(u64::MAX)).unwrap_or(0)
    })
}

fn block_signals() -> libc::sigset_t {
    // SAFETY: the set is initialised by sigemptyset before use, and
    // pthread_sigmask only reads it. Called before any thread is spawned.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    }
}

fn wait_for(set: &libc::sigset_t) -> i32 {
    let mut sig: libc::c_int = 0;
    // SAFETY: `set` was built by block_signals and `sig` is a valid out pointer.
    while unsafe { libc::sigwait(set, &mut sig) } != 0 {}
    sig
}
