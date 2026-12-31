//! The UE's simulated ground truth, `sim_truth_log` (nextgsim#469 S1).
//!
//! With `sim_truth_log: <path>` in the UE config, every heartbeat round, and
//! every motion update between two rounds (nextgsim#825), appends one JSON line
//! to `<path>` with the position those heartbeats carry
//! (the UE's `sim_position`, moved along `sim_route` or `sim_movement`):
//!
//! ```text
//! {"t_ms":1797600000123,"x":15,"y":0,"z":30}
//! ```
//!
//! `t_ms` is Unix-epoch milliseconds, so a harness can compare it with the
//! timestamps of `docker compose logs -t` or `kubectl logs --timestamps`. The
//! coordinates are the heartbeat's, in metres to the millimetre (`48.25`; a whole
//! metre has no decimals). A line carries no identity of
//! the UE (no SUPI, STI or address): it is the truth a sensing demo scores a
//! track against, and the sensing side must not learn who the object is.
//!
//! The file is created, or truncated, at start-up with mode 0600, and a path
//! that exists as anything but a regular file (a symbolic link, a FIFO) is
//! refused. Writing stops for good once the next line would take the file past
//! [`SIM_TRUTH_LOG_CAP_BYTES`], with one WARN; a write error also stops it with
//! one WARN. The UE itself carries on either way.
//!
//! Absent from the config (the default), nothing is opened or written.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::warn;

/// The most bytes a truth log grows to: 10 MB. At one line of about 50 bytes a
/// second, that is more than two days of a single UE.
pub const SIM_TRUTH_LOG_CAP_BYTES: u64 = 10_000_000;

/// An open truth log: where it is, what was written, and whether it stopped.
#[derive(Debug)]
pub struct SimTruthLog {
    path: PathBuf,
    /// `None` once writing has stopped (the cap, or a write error).
    file: Option<File>,
    written: u64,
    cap: u64,
    /// The last line's time.
    last_ms: Option<u64>,
}

impl SimTruthLog {
    /// Creates (or truncates) the truth log at `path`, mode 0600.
    ///
    /// # Errors
    ///
    /// The path exists and is not a regular file, or it cannot be opened for
    /// writing.
    pub fn create(path: &Path) -> io::Result<Self> {
        Self::create_with_cap(path, SIM_TRUTH_LOG_CAP_BYTES)
    }

    fn create_with_cap(path: &Path, cap: u64) -> io::Result<Self> {
        // Checked before opening, for a clear error: a symbolic link would send
        // the truth somewhere else, and opening a FIFO for writing would block.
        // The open itself refuses both too ([`open_restricted`]), so a link or
        // FIFO planted after this check gains nothing.
        match std::fs::symlink_metadata(path) {
            Ok(meta) if !meta.file_type().is_file() => {
                return Err(not_a_regular_file(path));
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let file = open_restricted(path)?;
        // `mode` applies only to a file the open creates: an existing file
        // keeps its permissions unless they are set here.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            file: Some(file),
            written: 0,
            cap,
            last_ms: None,
        })
    }

    /// Appends one line for the position `position_m` heartbeats carry at
    /// `t_ms`, to the millimetre as they carry it. Returns whether the line was
    /// written. The times of the lines rise: a heartbeat round and a motion update
    /// can fall in the same millisecond (nextgsim#825, nextgsim#1111), and only the
    /// first of them is written, wherever the UE is. After a step back of the clock
    /// nothing is written until it has passed the last line.
    pub fn record(&mut self, t_ms: u64, position_m: [f64; 3]) -> bool {
        let Some(file) = self.file.as_mut() else {
            return false;
        };
        if self.last_ms.is_some_and(|last| t_ms <= last) {
            return false;
        }
        // `+ 0.0` turns a negative zero into 0.
        let [x, y, z] = position_m.map(|v| (v * 1000.0).round() / 1000.0 + 0.0);
        let line = format!("{{\"t_ms\":{t_ms},\"x\":{x},\"y\":{y},\"z\":{z}}}\n");
        let len = line.len() as u64;
        if self.written + len > self.cap {
            warn!(
                "sim_truth_log {}: stopped at its cap of {} bytes ({} bytes written); no more \
                 truth lines this run",
                self.path.display(),
                self.cap,
                self.written
            );
            self.file = None;
            return false;
        }
        if let Err(e) = file.write_all(line.as_bytes()) {
            warn!(
                "sim_truth_log {}: write failed ({e}); no more truth lines this run",
                self.path.display()
            );
            self.file = None;
            return false;
        }
        self.written += len;
        self.last_ms = Some(t_ms);
        true
    }

    /// Bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.written
    }

    /// Whether writing has stopped (the cap, or a write error).
    pub fn is_stopped(&self) -> bool {
        self.file.is_none()
    }

    /// The log's path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn not_a_regular_file(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("{} exists and is not a regular file", path.display()),
    )
}

/// Opens `path` for writing, created or truncated, and only as a regular file.
///
/// On unix a file this creates is mode 0600 from the start, so no other user
/// can open it in the moment before [`SimTruthLog::create`] sets the mode
/// (an fd opened then would read every later line). `O_NOFOLLOW` refuses a
/// symbolic link at `path` and `O_NONBLOCK` makes a FIFO with no reader fail
/// rather than block; a FIFO that has a reader opens, and is refused by the
/// regular-file check on the opened fd.
fn open_restricted(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(not_a_regular_file(path));
    }
    Ok(file)
}

/// Milliseconds since the Unix epoch at `now` (0 before the epoch).
pub fn unix_ms(now: SystemTime) -> u64 {
    now.duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh path under the system temp directory, removed on drop.
    struct TempPath(PathBuf);

    impl TempPath {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "nextgsim-sim-truth-{name}-{}-{}",
                std::process::id(),
                rand::random::<u64>()
            ));
            Self(path)
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// nextgsim#825, nextgsim#1111: a time has one line, whatever the position, and the
    /// times rise.
    #[test]
    fn a_millisecond_has_one_line_1111() {
        let path = TempPath::new("same-ms");
        let mut log = SimTruthLog::create(&path.0).expect("create");
        assert!(log.record(5, [1.0, 2.0, 3.0]));
        assert!(!log.record(5, [1.0, 2.0, 3.0]), "the same position");
        assert!(!log.record(5, [1.003, 2.0, 3.0]), "another position");
        assert!(!log.record(4, [1.003, 2.0, 3.0]), "an earlier time");
        assert!(log.record(6, [1.005, 2.0, 3.0]));
        let text = std::fs::read_to_string(&path.0).expect("read");
        assert_eq!(
            text,
            "{\"t_ms\":5,\"x\":1,\"y\":2,\"z\":3}\n{\"t_ms\":6,\"x\":1.005,\"y\":2,\"z\":3}\n"
        );
    }

    #[test]
    fn a_line_carries_unix_ms_and_the_position() {
        let tmp = TempPath::new("line");
        let mut log = SimTruthLog::create(&tmp.0).expect("create");
        assert!(log.record(1_797_600_000_123, [15.0, -2.0, 30.0]));
        assert!(log.record(1_797_600_001_123, [16.0, -0.0, 30.250_4]));
        let text = std::fs::read_to_string(&tmp.0).expect("read");
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("each line is JSON"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            serde_json::json!({"t_ms": 1_797_600_000_123_u64, "x": 15, "y": -2, "z": 30})
        );
        assert!(
            text.ends_with("\"x\":16,\"y\":0,\"z\":30.25}\n"),
            "millimetres, and no decimals on a whole metre: {text}"
        );
        assert_eq!(log.bytes_written(), text.len() as u64);
    }

    #[cfg(unix)]
    #[test]
    fn the_file_is_mode_0600_even_when_it_existed() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempPath::new("mode");
        // Longer than the line written below, so a file opened without truncation
        // would still end in the old bytes.
        std::fs::write(&tmp.0, "an old truth line, longer than a new one\n").expect("seed");
        std::fs::set_permissions(&tmp.0, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        let mut log = SimTruthLog::create(&tmp.0).expect("create");
        let mode = std::fs::metadata(&tmp.0)
            .expect("stat")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        assert!(log.record(1, [0.0; 3]));
        assert_eq!(
            std::fs::read_to_string(&tmp.0).expect("read"),
            "{\"t_ms\":1,\"x\":0,\"y\":0,\"z\":0}\n",
            "truncated at start-up, not appended to"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_new_file_is_created_0600() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempPath::new("new");
        let _log = SimTruthLog::create(&tmp.0).expect("create");
        let mode = std::fs::metadata(&tmp.0)
            .expect("stat")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_is_refused_and_its_target_untouched() {
        let target = TempPath::new("target");
        std::fs::write(&target.0, "keep\n").expect("seed");
        let link = TempPath::new("link");
        std::os::unix::fs::symlink(&target.0, &link.0).expect("symlink");
        let err = SimTruthLog::create(&link.0).expect_err("a symlink must be refused");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read_to_string(&target.0).expect("read"), "keep\n");
    }

    /// The mode a new file has straight from the open, before `create` sets
    /// it: 0600, so it is never readable by others, even for a moment.
    #[cfg(unix)]
    #[test]
    fn a_new_file_is_0600_from_the_open_itself() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempPath::new("open-mode");
        let file = open_restricted(&tmp.0).expect("open");
        let mode = file.metadata().expect("fstat").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    /// The open refuses a symbolic link itself (`O_NOFOLLOW`), so one planted
    /// after `create`'s pre-check is not followed.
    #[cfg(unix)]
    #[test]
    fn the_open_itself_refuses_a_symlink() {
        let target = TempPath::new("nofollow-target");
        std::fs::write(&target.0, "keep\n").expect("seed");
        let link = TempPath::new("nofollow-link");
        std::os::unix::fs::symlink(&target.0, &link.0).expect("symlink");
        assert!(
            open_restricted(&link.0).is_err(),
            "the link must not be followed"
        );
        assert_eq!(std::fs::read_to_string(&target.0).expect("read"), "keep\n");
    }

    /// The open neither blocks on a FIFO without a reader (`O_NONBLOCK`) nor
    /// accepts one that has a reader (the fd's type is checked).
    #[cfg(unix)]
    #[test]
    fn the_open_itself_refuses_a_fifo_without_blocking() {
        use std::os::unix::ffi::OsStrExt;
        let fifo = TempPath::new("fifo");
        let c_path = std::ffi::CString::new(fifo.0.as_os_str().as_bytes()).expect("c path");
        // SAFETY: `c_path` is a valid NUL-terminated path for the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0, "mkfifo");

        let path = fifo.0.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(open_restricted(&path).map(|_| ()));
        });
        let no_reader = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the open must not block on a FIFO with no reader");
        assert!(no_reader.is_err(), "a FIFO with no reader is refused");

        // With a reader the open succeeds, so the type check must refuse it.
        let reader = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(&fifo.0)
                .expect("a non-blocking reader opens at once")
        };
        let err = open_restricted(&fifo.0).expect_err("a FIFO with a reader is refused too");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        drop(reader);
    }

    #[test]
    fn a_directory_is_refused() {
        let err = SimTruthLog::create(&std::env::temp_dir()).expect_err("a directory");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn a_missing_directory_fails_to_create() {
        let tmp = TempPath::new("dir");
        assert!(SimTruthLog::create(&tmp.0.join("no-such-dir").join("truth.jsonl")).is_err());
    }

    /// The cap: the line that would pass it is not written, and nothing after
    /// it either, even a line that would fit.
    #[test]
    fn writing_stops_at_the_cap() {
        let tmp = TempPath::new("cap");
        let one = "{\"t_ms\":1,\"x\":0,\"y\":0,\"z\":0}\n".len() as u64;
        let mut log = SimTruthLog::create_with_cap(&tmp.0, 2 * one + one / 2).expect("create");
        assert!(log.record(1, [0.0; 3]));
        assert!(log.record(2, [0.0; 3]));
        assert!(!log.is_stopped());
        assert!(
            !log.record(3, [0.0; 3]),
            "the third line would pass the cap"
        );
        assert!(log.is_stopped());
        assert!(!log.record(4, [0.0; 3]), "stopped for good");
        assert_eq!(std::fs::metadata(&tmp.0).expect("stat").len(), 2 * one);
        assert_eq!(log.bytes_written(), 2 * one);
    }

    /// A line exactly reaching the cap is written: the cap is a maximum size.
    #[test]
    fn a_line_reaching_the_cap_exactly_is_written() {
        let tmp = TempPath::new("exact");
        let one = "{\"t_ms\":1,\"x\":0,\"y\":0,\"z\":0}\n".len() as u64;
        let mut log = SimTruthLog::create_with_cap(&tmp.0, 2 * one).expect("create");
        assert!(log.record(1, [0.0; 3]));
        assert!(log.record(2, [0.0; 3]));
        assert!(!log.record(3, [0.0; 3]));
        assert_eq!(std::fs::metadata(&tmp.0).expect("stat").len(), 2 * one);
    }

    #[test]
    fn the_production_cap_is_10_mb() {
        assert_eq!(SIM_TRUTH_LOG_CAP_BYTES, 10_000_000);
    }

    #[test]
    fn unix_ms_counts_milliseconds_since_the_epoch() {
        let t = UNIX_EPOCH + std::time::Duration::from_millis(1_797_600_000_123);
        assert_eq!(unix_ms(t), 1_797_600_000_123);
        assert_eq!(unix_ms(UNIX_EPOCH - std::time::Duration::from_secs(1)), 0);
    }
}
