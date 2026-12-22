//! `nr-she-eas` under demo D443B (nextgsim#472 P1b): a load that can rise
//! and fall again, and a periodic KPI line for the demo's scaler.
//!
//! - `--load-in <path>`: on every SIGUSR1 the sidecar reads its load from
//!   `<path>`, one line `avl_comp=<n>` (the key D443F's export file uses), and
//!   applies it as `--load` does. So 40, then 5, then 40 again is three
//!   writes and three signals. The same value again logs `(unchanged)` and
//!   tells the EES nothing. A file that cannot be used logs one WARN naming
//!   the reason ([`LoadInError`]), never its contents, and the load stays.
//! - Every `--kpi-log-s` seconds (default [`DEFAULT_KPI_LOG_S`]), and first at
//!   startup, it logs [`kpi_line`]:
//!
//! ```text
//! EAS-KPI eas=<id> avlComp=<n> reqRate=<r>
//! ```
//!
//! `avlComp` is the compute the EAS advertises now. `reqRate` is the jobs its
//! listener executed in the last period, per second, to one decimal.
//!
//! # Honesty labels
//! - `reqRate` is the sidecar's own count, not a TS 23.558 KPI: TS 24.558
//!   `svcKpi` has `maxReqRate`, a capability, and no observed rate.
//! - The input file is the demo's stand-in for the ECSP management system
//!   that would change an EAS's capacity; TS 23.558 has no such interface.

use std::fs::OpenOptions;
use std::io::{self, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use nextgsim_demo::demo_log;

use super::KEY;
use crate::d443a::job::JobStats;

/// The start of the periodic line.
pub const KPI_LINE: &str = "EAS-KPI";
/// `--kpi-log-s` when not given.
pub const DEFAULT_KPI_LOG_S: u64 = 5;
/// The longest `--kpi-log-s`.
pub const MAX_KPI_LOG_S: u64 = 60;
/// The longest `--load-in` file: `avl_comp=4294967295\n` is 20 octets.
pub const MAX_LOAD_IN: usize = 64;
/// The line's key, as in D443F's export file.
const LOAD_KEY: &str = "avl_comp=";

/// Check `--kpi-log-s`: 1 to [`MAX_KPI_LOG_S`] s.
pub fn kpi_period(kpi_log_s: Option<u64>) -> Result<Duration, String> {
    let s = kpi_log_s.unwrap_or(DEFAULT_KPI_LOG_S);
    if !(1..=MAX_KPI_LOG_S).contains(&s) {
        return Err(format!("--kpi-log-s {s}: 1 to {MAX_KPI_LOG_S} s"));
    }
    Ok(Duration::from_secs(s))
}

/// Why a `--load-in` file was not used. Its `Display` is the reason only:
/// the file's contents are never logged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadInError {
    /// No file at the path.
    Missing,
    /// A symlink, a directory, a FIFO or anything else but a regular file.
    NotRegular,
    /// Longer than [`MAX_LOAD_IN`] octets.
    TooLong,
    /// Not one line `avl_comp=<n>` with `n` from 1 to `u32::MAX`.
    Parse,
    /// It could not be opened or read (permissions, I/O).
    Unreadable,
}

impl std::fmt::Display for LoadInError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Missing => "missing",
            Self::NotRegular => "not a regular file",
            Self::TooLong => "too long",
            Self::Parse => "not one line avl_comp=<n> (n > 0)",
            Self::Unreadable => "unreadable",
        })
    }
}

/// The load in a `--load-in` file's octets: exactly `avl_comp=<n>`, an
/// optional final newline, `n` decimal digits from 1 to `u32::MAX`.
pub fn parse_load(octets: &[u8]) -> Result<u32, LoadInError> {
    if octets.len() > MAX_LOAD_IN {
        return Err(LoadInError::TooLong);
    }
    let line = octets.strip_suffix(b"\n").unwrap_or(octets);
    let digits = line
        .strip_prefix(LOAD_KEY.as_bytes())
        .ok_or(LoadInError::Parse)?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return Err(LoadInError::Parse);
    }
    std::str::from_utf8(digits)
        .ok()
        .and_then(|d| d.parse::<u32>().ok())
        .filter(|n| *n > 0)
        .ok_or(LoadInError::Parse)
}

/// The `--load-in` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadIn {
    path: PathBuf,
}

impl LoadIn {
    /// The file at `path`. Its directory must exist, so a wrong path fails
    /// startup; the file itself need not exist before the first SIGUSR1.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        if path.file_name().is_none() {
            return Err(format!("--load-in {}: not a file path", path.display()));
        }
        let dir = match path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
            _ => PathBuf::from("."),
        };
        if !dir.is_dir() {
            return Err(format!(
                "--load-in {}: directory {} does not exist",
                path.display(),
                dir.display()
            ));
        }
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read the load now. The file is opened without following a symlink
    /// (`O_NOFOLLOW`) and without blocking on a FIFO (`O_NONBLOCK`), must be a
    /// regular file, and at most [`MAX_LOAD_IN`] + 1 octets are read.
    pub fn read(&self) -> Result<u32, LoadInError> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&self.path)
            .map_err(|e| open_error(&e))?;
        if !file
            .metadata()
            .map_err(|_| LoadInError::Unreadable)?
            .is_file()
        {
            return Err(LoadInError::NotRegular);
        }
        let mut octets = Vec::with_capacity(MAX_LOAD_IN + 1);
        file.take(MAX_LOAD_IN as u64 + 1)
            .read_to_end(&mut octets)
            .map_err(|_| LoadInError::Unreadable)?;
        parse_load(&octets)
    }
}

/// An open's error as a reason: a symlink under `O_NOFOLLOW` is `ELOOP`.
fn open_error(e: &io::Error) -> LoadInError {
    match (e.kind(), e.raw_os_error()) {
        (io::ErrorKind::NotFound, _) => LoadInError::Missing,
        (_, Some(libc::ELOOP)) => LoadInError::NotRegular,
        _ => LoadInError::Unreadable,
    }
}

/// `jobs` executed over `period`, per second, in tenths, rounded.
pub fn req_rate_tenths(jobs: u64, period: Duration) -> u64 {
    let ms = period.as_millis().max(1) as u64;
    jobs.saturating_mul(10_000).saturating_add(ms / 2) / ms
}

/// The periodic line (without the demo prefix): labels and numbers only.
pub fn kpi_line(eas_id: &str, avl_comp: u32, req_rate_tenths: u64) -> String {
    format!(
        "{KPI_LINE} eas={eas_id} avlComp={avl_comp} reqRate={}.{}",
        req_rate_tenths / 10,
        req_rate_tenths % 10
    )
}

/// Log [`kpi_line`] every `period`, first at once, for as long as the
/// sidecar runs.
pub async fn log_kpi(
    eas_id: String,
    avl_comp: Arc<AtomicU32>,
    stats: Arc<JobStats>,
    period: Duration,
) {
    let mut tick = tokio::time::interval(period);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut meter = RateMeter::new(stats.executed.load(Ordering::Relaxed), period);
    loop {
        tick.tick().await;
        let rate = meter.sample(stats.executed.load(Ordering::Relaxed));
        demo_log!(
            info,
            KEY,
            "{}",
            kpi_line(&eas_id, avl_comp.load(Ordering::Relaxed), rate)
        );
    }
}

/// The job count at the last line, so each line's rate is its own period's.
#[derive(Debug)]
pub struct RateMeter {
    last: u64,
    period: Duration,
}

impl RateMeter {
    pub fn new(executed: u64, period: Duration) -> Self {
        Self {
            last: executed,
            period,
        }
    }

    /// The rate since the last sample, in tenths per second
    /// ([`req_rate_tenths`]), given the executed count now.
    pub fn sample(&mut self, executed: u64) -> u64 {
        let jobs = executed.saturating_sub(self.last);
        self.last = executed;
        req_rate_tenths(jobs, self.period)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("she-472-p1b-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// One line `avl_comp=<n>`, a final newline optional, n from 1 to
    /// u32::MAX; anything else is refused, and the length first.
    #[test]
    fn the_load_line_is_avl_comp_and_nothing_else_472() {
        assert_eq!(parse_load(b"avl_comp=5"), Ok(5));
        assert_eq!(parse_load(b"avl_comp=40\n"), Ok(40));
        assert_eq!(parse_load(b"avl_comp=007\n"), Ok(7));
        assert_eq!(parse_load(b"avl_comp=4294967295\n"), Ok(u32::MAX));
        for bad in [
            &b""[..],
            b"\n",
            b"avl_comp=",
            b"avl_comp=0",
            b"avl_comp=0\n",
            b"avl_comp=-5",
            b"avl_comp=+5",
            b"avl_comp= 5",
            b"avl_comp=5 ",
            b"avl_comp=5\n\n",
            b"avl_comp=5\r\n",
            b"avl_comp=5\navl_comp=6\n",
            b"avl_comp=4294967296",
            b"avl_comp=5x",
            b"AVL_COMP=5",
            b"capacity=5",
            b"avl_comp=5 capacity=50 ts=1",
            b" avl_comp=5",
        ] {
            assert_eq!(parse_load(bad), Err(LoadInError::Parse), "{bad:?}");
        }
        let long = format!("avl_comp={}", "0".repeat(MAX_LOAD_IN - 9));
        assert_eq!(long.len(), MAX_LOAD_IN);
        assert_eq!(parse_load(long.as_bytes()), Err(LoadInError::Parse));
        let long = format!("{long}5");
        assert_eq!(parse_load(long.as_bytes()), Err(LoadInError::TooLong));
    }

    /// The reasons name no contents.
    #[test]
    fn a_reason_is_a_reason_only_472() {
        for (e, s) in [
            (LoadInError::Missing, "missing"),
            (LoadInError::NotRegular, "not a regular file"),
            (LoadInError::TooLong, "too long"),
            (LoadInError::Parse, "not one line avl_comp=<n> (n > 0)"),
            (LoadInError::Unreadable, "unreadable"),
        ] {
            assert_eq!(e.to_string(), s);
        }
    }

    /// The file is read afresh each time; a missing file, a symlink (even to
    /// a good file), a directory, a FIFO and an oversize file are refused.
    #[test]
    fn the_load_file_is_read_each_time_and_only_a_regular_file_472() {
        let d = scratch("read");
        let p = d.join("load");
        let l = LoadIn::new(&p).unwrap();
        assert_eq!(l.path(), p);
        assert_eq!(l.read(), Err(LoadInError::Missing));
        std::fs::write(&p, "avl_comp=5\n").unwrap();
        assert_eq!(l.read(), Ok(5));
        std::fs::write(&p, "avl_comp=40\n").unwrap();
        assert_eq!(l.read(), Ok(40));
        std::fs::write(&p, "secret-ish junk\n").unwrap();
        assert_eq!(l.read(), Err(LoadInError::Parse));
        std::fs::write(&p, "x".repeat(4096)).unwrap();
        assert_eq!(l.read(), Err(LoadInError::TooLong));

        let good = d.join("good");
        std::fs::write(&good, "avl_comp=9\n").unwrap();
        let link = d.join("link");
        std::os::unix::fs::symlink(&good, &link).unwrap();
        assert_eq!(
            LoadIn::new(&link).unwrap().read(),
            Err(LoadInError::NotRegular)
        );
        let sub = d.join("sub");
        std::fs::create_dir(&sub).unwrap();
        assert_eq!(
            LoadIn::new(&sub).unwrap().read(),
            Err(LoadInError::NotRegular)
        );
        let fifo = d.join("fifo");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(made.success());
        assert_eq!(
            LoadIn::new(&fifo).unwrap().read(),
            Err(LoadInError::NotRegular)
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A path whose directory does not exist fails at startup.
    #[test]
    fn the_load_file_directory_must_exist_472() {
        let err = LoadIn::new("/nonexistent-472/load").unwrap_err();
        assert!(
            err.contains("directory /nonexistent-472 does not exist"),
            "{err}"
        );
        assert!(LoadIn::new("/").unwrap_err().contains("not a file path"));
        assert!(LoadIn::new("load").is_ok());
    }

    #[test]
    fn the_kpi_period_is_1_to_60_s_default_5_472() {
        assert_eq!(kpi_period(None), Ok(Duration::from_secs(5)));
        assert_eq!(kpi_period(Some(1)), Ok(Duration::from_secs(1)));
        assert_eq!(kpi_period(Some(60)), Ok(Duration::from_secs(60)));
        assert_eq!(kpi_period(Some(0)), Err("--kpi-log-s 0: 1 to 60 s".into()));
        assert_eq!(
            kpi_period(Some(61)),
            Err("--kpi-log-s 61: 1 to 60 s".into())
        );
    }

    /// Jobs per second to one decimal, rounded half up.
    #[test]
    fn the_request_rate_is_per_second_in_tenths_472() {
        let s5 = Duration::from_secs(5);
        assert_eq!(req_rate_tenths(0, s5), 0);
        assert_eq!(req_rate_tenths(2, s5), 4);
        assert_eq!(req_rate_tenths(5, s5), 10);
        assert_eq!(req_rate_tenths(1, Duration::from_secs(3)), 3);
        assert_eq!(req_rate_tenths(1, Duration::from_secs(4)), 3);
        assert_eq!(req_rate_tenths(7, Duration::from_secs(1)), 70);
        assert_eq!(req_rate_tenths(1, Duration::ZERO), 10_000);
        assert_eq!(req_rate_tenths(u64::MAX, s5), u64::MAX / 5_000);
    }

    /// Each sample is its own period's: the count is not cumulative.
    #[test]
    fn each_kpi_line_counts_its_own_period_472() {
        let mut m = RateMeter::new(3, Duration::from_secs(5));
        assert_eq!(m.sample(3), 0);
        assert_eq!(m.sample(8), 10);
        assert_eq!(m.sample(10), 4);
        assert_eq!(m.sample(10), 0);
        assert_eq!(m.sample(4), 0);
    }

    #[test]
    fn the_kpi_line_is_labels_and_numbers_472() {
        assert_eq!(
            kpi_line("eas-local", 40, 4),
            "EAS-KPI eas=eas-local avlComp=40 reqRate=0.4"
        );
        assert_eq!(
            kpi_line("eas-2", 5, 123),
            "EAS-KPI eas=eas-2 avlComp=5 reqRate=12.3"
        );
    }
}
