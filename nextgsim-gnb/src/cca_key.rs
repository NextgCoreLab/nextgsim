//! The check of a CCA signing key file, shared by the gNB's SBI clients.

/// A key file that already exists is used only when this process's user owns
/// it and nobody else can read or write it (mode `0600` or tighter): a file
/// another local user planted at the path would otherwise hand them the AF's
/// private key. A file that does not exist is created `0600` by
/// `CcaKey::load_or_create`.
pub fn check_existing_key_file(path: &std::path::Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = match std::fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("CCA key {}: {e}", path.display())),
        };
        if !meta.file_type().is_file() {
            return Err(format!(
                "CCA key {} is not a regular file; refusing it",
                path.display()
            ));
        }
        if meta.mode() & 0o077 != 0 {
            return Err(format!(
                "CCA key {} has mode {:o}; it must be 0600 (owner only)",
                path.display(),
                meta.mode() & 0o777
            ));
        }
        // /proc/self is owned by the process's effective uid (Linux). Elsewhere
        // the owner is not checked; the mode still is.
        if let Ok(me) = std::fs::metadata("/proc/self") {
            if meta.uid() != me.uid() {
                return Err(format!(
                    "CCA key {} is owned by uid {}, not by this process (uid {}); refusing it",
                    path.display(),
                    meta.uid(),
                    me.uid()
                ));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}
