//! Writes the committed data of demo D443A's cascade run (nextgsim#474), in
//! two steps so that the choice is fixed before the held-out samples exist:
//!
//! ```text
//! d443a_cascade_weights select <dir>    # validation only: weights and choice
//! d443a_cascade_weights heldout <dir>   # scores the committed choice once
//! ```
//!
//! `select` applies the rule in `nextgsim_semantic::d443a_cascade`. It fails,
//! and writes nothing, if the rule finds no escalation window.

use std::path::Path;
use std::process::ExitCode;

use nextgsim_semantic::d443a_cascade::{
    heldout_file, samples, select, sha256_hex, truth_list, Cascade, LinearModel, HELDOUT_BASE,
    HELDOUT_SAMPLES, VALIDATION_BASE, VALIDATION_SAMPLES,
};
use nextgsim_semantic::rate_adapt::DEFAULT_SEED;
use serde_json::{json, Value};

fn write(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let path = dir.join(name);
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    let path = dir.join(name);
    std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_manifest(dir: &Path, manifest: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(manifest).map_err(|e| e.to_string())?;
    write(dir, "manifest.json", format!("{text}\n").as_bytes())
}

fn run_select(dir: &Path) -> Result<(), String> {
    let chosen = select(&samples(VALIDATION_BASE, VALIDATION_SAMPLES))?;
    print!("{}", chosen.table);
    let Cascade {
        small,
        large,
        tau_percent,
    } = chosen.cascade;
    let entry = |m: &LinearModel| json!({"k": m.k(), "temperature": m.temperature(), "sha256": sha256_hex(&m.to_bytes())});
    write(dir, "small.weights", &small.to_bytes())?;
    write(dir, "large.weights", &large.to_bytes())?;
    write_manifest(
        dir,
        &json!({
            "seed": DEFAULT_SEED,
            "small": entry(&small),
            "large": entry(&large),
            "tau_percent": tau_percent,
        }),
    )
}

fn run_heldout(dir: &Path) -> Result<(), String> {
    let mut manifest: Value =
        serde_json::from_slice(&read(dir, "manifest.json")?).map_err(|e| e.to_string())?;
    let load = |name: &str| {
        let sha = manifest[name]["sha256"].as_str().unwrap_or_default();
        LinearModel::load(&read(dir, &format!("{name}.weights"))?, sha)
            .map_err(|e| format!("{name}.weights: {e}"))
    };
    let cascade = Cascade {
        small: load("small")?,
        large: load("large")?,
        tau_percent: manifest["tau_percent"]
            .as_u64()
            .and_then(|t| u32::try_from(t).ok())
            .ok_or("manifest.json: tau_percent")?,
    };
    let set = samples(HELDOUT_BASE, HELDOUT_SAMPLES as u64);
    let report = cascade.score(&set)?;
    println!("{report:?}");
    let (file, truth) = (heldout_file(&set), truth_list(&set));
    write(dir, "heldout.bin", &file)?;
    write(dir, "heldout-truth.txt", truth.as_bytes())?;
    manifest["heldout"] = json!({
        "first_seq": HELDOUT_BASE,
        "n": report.n,
        "sha256": sha256_hex(&file),
        "truth_sha256": sha256_hex(truth.as_bytes()),
        "escalated": report.escalated,
        "correct_small": report.correct_small,
        "correct_large": report.correct_large,
        "correct_cascade": report.correct_cascade,
    });
    write_manifest(dir, &manifest)?;
    report.accept().map_err(|e| format!("held-out: {e}"))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["select", dir] => run_select(Path::new(dir)),
        ["heldout", dir] => run_heldout(Path::new(dir)),
        _ => Err("usage: d443a_cascade_weights select|heldout <dir>".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("d443a_cascade_weights: {e}");
            ExitCode::FAILURE
        }
    }
}
