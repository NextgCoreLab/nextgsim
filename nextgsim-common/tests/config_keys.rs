//! The keys of the gNB and UE files against the code and the shipped files.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use nextgsim_common::config::{GnbConfig, UeConfig};

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// All files with `extension` below `dir`.
fn files(dir: &Path, extension: &str, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("a directory") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            files(&path, extension, found);
        } else if path.extension().is_some_and(|e| e == extension) {
            found.push(path);
        }
    }
}

/// The program code of `source`: without comments and without `mod … {` blocks that
/// are compiled for tests only.
fn program_code(source: &str) -> String {
    let mut code = String::new();
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        let test_only = line == "#[cfg(test)]"
            && lines
                .peek()
                .is_some_and(|next| next.starts_with("mod ") && next.ends_with('{'));
        if test_only {
            lines.by_ref().find(|line| *line == "}");
        } else if !line.trim_start().starts_with("//") {
            code.push_str(line);
            code.push('\n');
        }
    }
    code
}

/// The names that follow a dot in `code`: field reads, and method calls.
fn names_after_a_dot(code: &str) -> BTreeSet<&str> {
    code.split('.')
        .skip(1)
        .filter_map(|rest| {
            rest.split(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
        })
        .collect()
}

/// #913: a setting that no code reads looks as if it worked. Connect a new field to
/// code, or leave it out. This compares names only, so a field that shares its name
/// with one of another struct can still go unnoticed.
#[test]
fn every_config_field_has_a_reader_913() {
    let root = repository();
    let mut sources = Vec::new();
    for entry in fs::read_dir(&root).expect("the repository") {
        let src = entry.expect("an entry").path().join("src");
        if src.is_dir() && !src.ends_with("tests/src") {
            files(&src, "rs", &mut sources);
        }
    }
    let code: String = sources
        .iter()
        .filter(|path| !path.to_string_lossy().ends_with("tests.rs"))
        .map(|path| program_code(&fs::read_to_string(path).expect("a source file")))
        .collect();
    let read = names_after_a_dot(&code);

    let config = fs::read_to_string(root.join("nextgsim-common/src/config.rs")).expect("there");
    let config = program_code(&config);
    let fields: BTreeSet<&str> = config
        .lines()
        .filter_map(|line| line.strip_prefix("    pub ")?.split_once(": "))
        .map(|(name, _)| name)
        .filter(|name| name.chars().all(|c| c.is_alphanumeric() || c == '_'))
        .collect();
    assert!(fields.len() > 200, "found only {} fields", fields.len());

    let unread: Vec<_> = fields
        .iter()
        .filter(|field| !read.contains(*field))
        .collect();
    assert!(unread.is_empty(), "no code reads {unread:?}");
}

/// #912: a shipped file has no key that does nothing.
#[test]
fn the_shipped_files_load_without_a_warning_912() {
    let root = repository();
    let mut shipped = Vec::new();
    files(&root.join("config"), "yaml", &mut shipped);
    files(&root.join("docker"), "yaml", &mut shipped);
    let (mut gnbs, mut ues) = (0, 0);
    for path in shipped {
        let yaml = fs::read_to_string(&path).expect("a shipped file");
        let has = |key: &str| yaml.lines().any(|line| line.starts_with(key));
        let loaded = if has("nci:") {
            gnbs += 1;
            GnbConfig::from_yaml_with_warnings(&yaml).map(|(_, warnings)| warnings)
        } else if has("hplmn:") {
            ues += 1;
            UeConfig::from_yaml_with_warnings(&yaml).map(|(_, warnings)| warnings)
        } else {
            continue; // of another program
        };
        let warnings = loaded.unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(warnings, Vec::<String>::new(), "{}", path.display());
    }
    assert!(gnbs > 10 && ues > 10, "{gnbs} gNB and {ues} UE files");
}

/// #912, #913: the examples of the issues, with the real structs.
#[test]
fn a_misspelt_or_unused_key_is_reported_912_913() {
    let root = repository();
    let gnb = fs::read_to_string(root.join("config/gnb.yaml")).expect("there");
    let ue = fs::read_to_string(root.join("config/ue.yaml")).expect("there");

    let more = "\nas_securty_enabled: true\nuav_enabled: true\n\
                snpn_config: {nid: \"00000000001\", cag_id: [1], onboarding_enabled: true}\n";
    let (_, warnings) = GnbConfig::from_yaml_with_warnings(&format!("{gnb}{more}")).expect("loads");
    assert_eq!(warnings.len(), 4, "{warnings:?}");
    for (path, why) in [
        ("`as_securty_enabled`", "unknown"),
        ("`uav_enabled`", "no effect"),
        ("`snpn_config.cag_id`", "unknown"),
        ("`snpn_config.onboarding_enabled`", "no effect"),
    ] {
        assert!(
            warnings.iter().any(|w| w.contains(path) && w.contains(why)),
            "{path}: {warnings:?}"
        );
    }

    let more = "\nxr_config: {enabled: true, traffic_type: Audio}\npin_role: PinGateway\n";
    let (_, warnings) = UeConfig::from_yaml_with_warnings(&format!("{ue}{more}")).expect("loads");
    assert_eq!(warnings.len(), 2, "{warnings:?}");
}

/// #913: keys that were required and that nothing reads may be left out, and an old
/// file that has them still loads.
#[test]
fn keys_that_nothing_reads_are_not_required_913() {
    let root = repository();
    let without = |file: &str, key: &str| {
        let yaml = fs::read_to_string(root.join(file)).expect("there");
        let kept: Vec<_> = yaml.lines().filter(|l| !l.starts_with(key)).collect();
        kept.join("\n")
    };
    let gnb = fs::read_to_string(root.join("config/gnb.yaml")).expect("there");
    let ue = without("config/ue.yaml", "amf:");
    GnbConfig::from_yaml(&gnb).expect("loads without it");
    UeConfig::from_yaml(&ue).expect("loads without it");

    let quiet = GnbConfig::from_yaml_with_warnings(&format!("{gnb}\nignore_stream_ids: false\n"));
    assert_eq!(quiet.expect("loads").1, Vec::<String>::new());
    let asked = GnbConfig::from_yaml_with_warnings(&format!("{gnb}\nignore_stream_ids: true\n"));
    assert_eq!(asked.expect("loads").1.len(), 1);
}

/// #1062: energy saving, QUIC on N2 and the post-quantum settings do nothing. A file with
/// them loads, and there is one warning for each that is on.
#[test]
fn settings_that_do_nothing_are_reported_once_1062() {
    const PQC: &str = "{enabled: true, kem_algorithm: Kyber768, sign_algorithm: Dilithium3}";
    let root = repository();
    // Without the line of its own that the file has for the first setting.
    let shipped = fs::read_to_string(root.join("config/gnb.yaml")).expect("there");
    let kept = shipped
        .lines()
        .filter(|l| !l.starts_with("energy_saving_enabled"));
    let gnb = kept.collect::<Vec<_>>().join("\n");
    let ue = fs::read_to_string(root.join("config/ue.yaml")).expect("there");
    let of_gnb = |more: &str| {
        let loaded = GnbConfig::from_yaml_with_warnings(&format!("{gnb}\n{more}\n"));
        loaded.expect("loads").1
    };
    let of_ue = |more: &str| {
        let loaded = UeConfig::from_yaml_with_warnings(&format!("{ue}\n{more}\n"));
        loaded.expect("loads").1
    };
    let no_effect = |key: &str| {
        vec![format!(
            "`{key}` has no effect: the simulator does not implement it"
        )]
    };

    for key in ["energy_saving_enabled", "quic_enabled"] {
        assert_eq!(of_gnb(&format!("{key}: true")), no_effect(key));
        assert_eq!(of_gnb(&format!("{key}: false")), Vec::<String>::new());
    }
    // The second name is the one that older versions accepted too.
    for key in ["pqc", "pqc_config"] {
        let on = format!("{key}: {PQC}");
        assert_eq!(of_gnb(&on), no_effect(key));
        assert_eq!(of_ue(&on), no_effect(key));
        let off = format!("{key}: {{enabled: false}}");
        assert_eq!(of_gnb(&off), Vec::<String>::new());
        assert_eq!(of_ue(&off), Vec::<String>::new());
    }
}
