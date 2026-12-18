//! Demo D443F (nextgsim#476): compute-aware UPF selection with a co-located
//! EAS. **Non-normative.** This is the nextgsim side, the EAS's load export;
//! the selection is smfd's and the Load Control Information upfd's (nextgcore).
//!
//! `nr-she-eas --load-file <path>` writes the EAS's compute load to a file
//! its co-located upfd reads (`upf.d443f.eas_load_file`), one line:
//!
//! ```text
//! avl_comp=<n> capacity=<n> ts=<unix seconds>
//! ```
//!
//! - `avl_comp` is the compute the EAS has now (`svcKpi.avlComp`), `capacity`
//!   what it started with (the config's `avl_comp`); upfd's busy share is
//!   `1 - avl_comp / capacity`.
//! - The file is written when `avl_comp` changes (the load act) and its `ts`
//!   is refreshed every `--refresh-s` seconds while the EAS is alive, so a file
//!   upfd finds older than `stale_after_s` means the EAS is gone, not idle.
//! - Every write replaces the file atomically: the line goes to a temporary
//!   file in the same directory, which is renamed over the path. upfd never
//!   reads a partial line. A symlink at either path is replaced, not followed.
//!
//! # Honesty labels
//! - Folding the co-located EAS's compute into a UPF's Load Metric is the
//!   demo's reading of TS 29.244 §6.2.3.3.2.2, which leaves the computation to
//!   implementation. TS 23.558 has no EAS-to-UPF load path; the shared file
//!   stands in for one.
//! - The file is the demo's own format, not a 3GPP information element.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nextgsim_demo::demo_log;
use tokio::sync::Notify;

/// The demo key (nextgsim#458 convention); upfd, smfd and eesd use the same.
pub const KEY: &str = "d443f-compute-upf";
/// `colocated-eas` (the demo: upfd folds the EAS load into its LCI) and
/// `sessions` (the baseline: session occupancy only), as upfd's.
pub const MODES: &[&str] = &[MODE_COLOCATED_EAS, "sessions"];
/// The mode in which upfd reads the load file.
pub const MODE_COLOCATED_EAS: &str = "colocated-eas";

/// Whether `mode` needs the EAS's load file: `colocated-eas` does, and without
/// it upfd would quietly fall back to session occupancy, so the sidecar
/// refuses to start; `sessions` (occupancy only) does not.
pub fn mode_needs_load_file(mode: &str) -> bool {
    mode == MODE_COLOCATED_EAS
}

/// `--refresh-s` when not given.
pub const DEFAULT_REFRESH_S: u64 = 5;
/// upfd's default `upf.d443f.stale_after_s`: a file older than this is stale.
pub const UPF_DEFAULT_STALE_AFTER_S: u64 = 30;
/// The longest `--refresh-s`: a third of upfd's staleness bound, so two
/// refreshes can be missed (a slow volume, a busy host) before upfd falls back.
pub const MAX_REFRESH_S: u64 = UPF_DEFAULT_STALE_AFTER_S / 3;
/// The most upfd reads of the file; a longer file is garbage to it.
pub const UPF_MAX_LEN: usize = 256;

/// The file's line for `avl_comp` of `capacity` at `ts` (unix seconds).
pub fn render(avl_comp: u32, capacity: u32, ts: u64) -> String {
    format!("avl_comp={avl_comp} capacity={capacity} ts={ts}\n")
}

/// Unix seconds now (0 before the epoch, which no demo host is).
pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Check `--refresh-s`: at least 1 s, at most [`MAX_REFRESH_S`].
pub fn refresh_period(refresh_s: Option<u64>) -> Result<Duration, String> {
    let s = refresh_s.unwrap_or(DEFAULT_REFRESH_S);
    if !(1..=MAX_REFRESH_S).contains(&s) {
        return Err(format!(
            "--refresh-s {s}: 1 to {MAX_REFRESH_S} s (a third of upfd's default \
             stale_after_s, {UPF_DEFAULT_STALE_AFTER_S} s)"
        ));
    }
    Ok(Duration::from_secs(s))
}

/// The load file at one path, replaced atomically on every write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadFile {
    path: PathBuf,
    tmp: PathBuf,
}

impl LoadFile {
    /// A load file at `path`. Its directory must exist (the volume shared with
    /// upfd), so a wrong path fails startup rather than every write.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        let name = path
            .file_name()
            .ok_or_else(|| format!("--load-file {}: not a file path", path.display()))?;
        let dir = match path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
            _ => PathBuf::from("."),
        };
        if !dir.is_dir() {
            return Err(format!(
                "--load-file {}: directory {} does not exist",
                path.display(),
                dir.display()
            ));
        }
        let mut tmp_name = std::ffi::OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(".tmp");
        Ok(Self {
            tmp: dir.join(tmp_name),
            path,
        })
    }

    /// The path upfd reads.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Replace the file with [`render`]`(avl_comp, capacity, ts)`: write a
    /// temporary file beside it (created afresh, so a symlink left there is not
    /// followed), make it world-readable (upfd runs as another uid), and rename
    /// it over the path.
    pub fn write(&self, avl_comp: u32, capacity: u32, ts: u64) -> io::Result<()> {
        match fs::remove_file(&self.tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&self.tmp)?;
        // The process umask may have narrowed the mode at create.
        f.set_permissions(fs::Permissions::from_mode(0o644))?;
        f.write_all(render(avl_comp, capacity, ts).as_bytes())?;
        drop(f);
        fs::rename(&self.tmp, &self.path)
    }
}

/// The export task's state: the file, the EAS's capacity, and what was last
/// written, so a change is logged once and a failing write warns once per
/// cause.
#[derive(Debug)]
pub struct LoadExport {
    file: LoadFile,
    capacity: u32,
    eas_id: String,
    last_avl: Option<u32>,
    failing: Option<io::ErrorKind>,
}

impl LoadExport {
    /// The export of EAS `eas_id`, whose compute is `capacity` when unloaded.
    pub fn new(file: LoadFile, eas_id: impl Into<String>, capacity: u32) -> Self {
        Self {
            file,
            capacity,
            eas_id: eas_id.into(),
            last_avl: None,
            failing: None,
        }
    }

    /// Write `avl_comp` at `ts`. A change of `avl_comp` (or the first write) is
    /// logged at INFO, a refresh at DEBUG; a failed write warns once per cause
    /// and is retried at the next refresh.
    pub fn export(&mut self, avl_comp: u32, ts: u64) {
        match self.file.write(avl_comp, self.capacity, ts) {
            Ok(()) => {
                if self.failing.take().is_some() {
                    demo_log!(
                        info,
                        KEY,
                        "LOAD-FILE eas={} {}: writing again",
                        self.eas_id,
                        self.file.path().display()
                    );
                }
                if self.last_avl.replace(avl_comp) == Some(avl_comp) {
                    tracing::debug!(
                        "[demo:{KEY}] LOAD-FILE eas={} {}: ts={ts} refreshed",
                        self.eas_id,
                        self.file.path().display()
                    );
                } else {
                    demo_log!(
                        info,
                        KEY,
                        "LOAD-FILE eas={} {}: avl_comp={avl_comp} capacity={} ts={ts}",
                        self.eas_id,
                        self.file.path().display(),
                        self.capacity
                    );
                }
            }
            Err(e) => {
                if self.failing.replace(e.kind()) != Some(e.kind()) {
                    demo_log!(
                        warn,
                        KEY,
                        "LOAD-FILE eas={} {}: {e}; retried every refresh",
                        self.eas_id,
                        self.file.path().display()
                    );
                }
                // A change not written must be logged when it is.
                self.last_avl = None;
            }
        }
    }
}

/// Keep the load file current: write it now, again whenever `changed` is
/// notified (the load act), and every `refresh` while the EAS is alive. `now`
/// gives the unix seconds stamped on each write ([`unix_now`] in the sidecar).
pub async fn run(
    mut export: LoadExport,
    avl: Arc<AtomicU32>,
    changed: Arc<Notify>,
    refresh: Duration,
    now: impl Fn() -> u64,
) {
    let mut ticker = tokio::time::interval(refresh);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = ticker.tick() => {}
            () = changed.notified() => {}
        }
        export.export(avl.load(Ordering::Relaxed), now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nextgsim-d443f-{tag}-{}-{}",
            std::process::id(),
            unix_now()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn read(p: &Path) -> String {
        fs::read_to_string(p).unwrap()
    }

    /// The line upfd parses, and it fits upfd's 256-octet read at the widest
    /// values.
    #[test]
    fn the_load_line_is_the_format_upfd_reads_476() {
        assert_eq!(
            render(5, 50, 1_700_000_000),
            "avl_comp=5 capacity=50 ts=1700000000\n"
        );
        assert!(render(u32::MAX, u32::MAX, u64::MAX).len() <= UPF_MAX_LEN);
    }

    /// `--refresh-s` defaults to 5 s and stays within a third of upfd's
    /// default staleness bound.
    #[test]
    fn the_refresh_is_bounded_by_a_third_of_the_staleness_bound_476() {
        assert_eq!(refresh_period(None), Ok(Duration::from_secs(5)));
        assert_eq!(refresh_period(Some(1)), Ok(Duration::from_secs(1)));
        assert_eq!(refresh_period(Some(10)), Ok(Duration::from_secs(10)));
        for bad in [0, 11, 30] {
            let err = refresh_period(Some(bad)).expect_err("out of range");
            assert!(err.contains("1 to 10 s"), "{err}");
        }
    }

    /// Each write is a new file renamed over the old one (a reader holding
    /// the old one sees it whole), world-readable, with no temporary file left.
    #[test]
    fn a_write_replaces_the_file_atomically_476() {
        let dir = scratch("atomic");
        let f = LoadFile::new(dir.join("eas-load")).unwrap();
        f.write(50, 50, 100).unwrap();
        let first = fs::metadata(f.path()).unwrap();
        let mut held = fs::File::open(f.path()).unwrap();

        f.write(5, 50, 105).unwrap();
        assert_eq!(read(f.path()), "avl_comp=5 capacity=50 ts=105\n");
        let second = fs::metadata(f.path()).unwrap();
        assert_ne!(
            first.ino(),
            second.ino(),
            "renamed over, not rewritten in place"
        );
        assert_eq!(second.mode() & 0o777, 0o644);
        let mut old = String::new();
        io::Read::read_to_string(&mut held, &mut old).unwrap();
        assert_eq!(
            old, "avl_comp=50 capacity=50 ts=100\n",
            "the old file stays whole"
        );
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("eas-load")]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A symlink at the path or at the temporary path is replaced, never
    /// written through.
    #[test]
    fn a_symlink_is_replaced_not_followed_476() {
        let dir = scratch("symlink");
        let victim = dir.join("victim");
        fs::write(&victim, "untouched").unwrap();
        let f = LoadFile::new(dir.join("eas-load")).unwrap();
        std::os::unix::fs::symlink(&victim, f.path()).unwrap();
        std::os::unix::fs::symlink(&victim, &f.tmp).unwrap();

        f.write(7, 50, 1).unwrap();
        assert_eq!(read(&victim), "untouched");
        assert!(fs::symlink_metadata(f.path())
            .unwrap()
            .file_type()
            .is_file());
        assert_eq!(read(f.path()), "avl_comp=7 capacity=50 ts=1\n");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A path whose directory is missing fails at startup.
    #[test]
    fn a_load_file_in_a_missing_directory_is_refused_476() {
        let err = LoadFile::new("/nonexistent-d443f/eas-load").expect_err("missing dir");
        assert!(err.contains("does not exist"), "{err}");
        assert!(LoadFile::new("/").is_err());
    }

    /// The task writes at once, rewrites `ts` every refresh with the load
    /// unchanged, and writes a load change as soon as it is notified.
    #[tokio::test(start_paused = true)]
    async fn the_refresh_keeps_ts_fresh_and_a_change_is_written_at_once_476() {
        let dir = scratch("refresh");
        let f = LoadFile::new(dir.join("eas-load")).unwrap();
        let path = f.path().to_path_buf();
        let avl = Arc::new(AtomicU32::new(50));
        let changed = Arc::new(Notify::new());
        let start = tokio::time::Instant::now();
        let task = tokio::spawn(run(
            LoadExport::new(f, "eas-a", 50),
            avl.clone(),
            changed.clone(),
            Duration::from_secs(5),
            move || 1000 + start.elapsed().as_secs(),
        ));
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(read(&path), "avl_comp=50 capacity=50 ts=1000\n");

        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(
            read(&path),
            "avl_comp=50 capacity=50 ts=1005\n",
            "refreshed, unchanged"
        );
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(read(&path), "avl_comp=50 capacity=50 ts=1010\n");

        tokio::time::sleep(Duration::from_secs(2)).await;
        avl.store(5, Ordering::Relaxed);
        changed.notify_one();
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(
            read(&path),
            "avl_comp=5 capacity=50 ts=1012\n",
            "written at once"
        );

        task.abort();
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A failed write is retried at the next refresh.
    #[test]
    fn a_failed_write_is_retried_476() {
        let dir = scratch("retry");
        let f = LoadFile::new(dir.join("eas-load")).unwrap();
        let path = f.path().to_path_buf();
        let mut e = LoadExport::new(f, "eas-a", 50);
        fs::create_dir(&path).unwrap();
        fs::write(path.join("x"), "").unwrap();
        e.export(5, 1);
        assert!(
            path.is_dir(),
            "a non-empty directory cannot be renamed over"
        );
        fs::remove_dir_all(&path).unwrap();
        e.export(5, 2);
        assert_eq!(read(&path), "avl_comp=5 capacity=50 ts=2\n");
        fs::remove_dir_all(&dir).unwrap();
    }
}
