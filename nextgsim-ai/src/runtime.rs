//! Loading the ONNX Runtime library.

use std::sync::OnceLock;

/// The library `ort` looks for when `ORT_DYLIB_PATH` is not set.
const DEFAULT_LIBRARY: &str = if cfg!(target_os = "windows") {
    "onnxruntime.dll"
} else if cfg!(target_vendor = "apple") {
    "libonnxruntime.dylib"
} else {
    "libonnxruntime.so"
};

/// Load ONNX Runtime without panicking, so that a missing or too old library is
/// an error rather than a crash. Everything in this crate that uses `ort` calls
/// it first.
///
/// `ort` is built `load-dynamic`: its first use loads `ORT_DYLIB_PATH` (or the
/// platform's default name) and **panics** if that fails. Calling this first
/// loads it through the fallible path; once it succeeds, later uses find it
/// loaded.
///
/// The first outcome is cached for the life of the process and `ort` is never
/// asked twice. That is not an optimisation: in `ort` 2.0.0-rc.11 a *failed*
/// load leaves its library slot marked initialised (its std `OnceLock` runs the
/// fallible init inside `Once::call_once_force`, which completes even on
/// `Err`), so any later `ort` call reads an uninitialised library handle. A
/// process whose runtime failed to load must therefore not touch `ort` again,
/// and every caller of this function sees the same error instead.
///
/// # Errors
/// The path that was tried and `ort`'s reason.
pub fn ensure_runtime() -> Result<(), String> {
    static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let path = std::env::var("ORT_DYLIB_PATH")
                .ok()
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| DEFAULT_LIBRARY.to_string());
            ort::init_from(&path)
                .map(|_| ())
                .map_err(|e| format!("{path}: {e}"))
        })
        .clone()
}
