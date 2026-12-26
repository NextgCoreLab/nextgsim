//! The UE files of the repository pass the start-up check.

use std::path::{Path, PathBuf};

use nextgsim_ue::app::load_and_validate_ue_config;

fn ue_files(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a directory") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            ue_files(&path, found);
        } else if path.extension().is_some_and(|e| e == "yaml") {
            let yaml = std::fs::read_to_string(&path).expect("a file");
            if yaml.lines().any(|line| line.starts_with("hplmn:")) {
                found.push(path);
            }
        }
    }
}

/// #910, #911: a refused file would stop a UE that started before.
#[test]
fn every_shipped_ue_file_is_accepted_910_911() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for dir in ["config", "docker"] {
        ue_files(&root.join(dir), &mut files);
    }
    assert!(files.len() > 10, "found only {files:?}");
    let refused: Vec<String> = files
        .iter()
        .filter_map(|path| {
            let error = load_and_validate_ue_config(path).err()?;
            Some(format!("{}: {error}", path.display()))
        })
        .collect();
    assert!(refused.is_empty(), "{refused:#?}");
}
