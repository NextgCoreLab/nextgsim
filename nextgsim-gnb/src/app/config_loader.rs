//! Configuration Loading for gNB Application
//!
//! This module provides configuration loading and validation for the gNB.
//! It wraps the `GnbConfig` from `nextgsim-common` with additional validation
//! and error handling specific to the gNB application.
//!
//! # Example
//!
//! ```rust,ignore
//! use nextgsim_gnb::app::{load_gnb_config, validate_gnb_config};
//!
//! // Load and validate configuration
//! let config = load_gnb_config("config/gnb.yaml")?;
//! validate_gnb_config(&config)?;
//! ```

use std::path::Path;

use nextgsim_common::config::{GnbConfig, SctpBackendKind};
use nextgsim_common::satellite::CellSite;
use thiserror::Error;

use crate::rrc::system_info::sib19_params;

/// Errors that can occur during configuration loading.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// File I/O error
    #[error("Failed to read configuration file: {0}")]
    IoError(#[from] std::io::Error),

    /// YAML parsing error
    #[error("Failed to parse configuration: {0}")]
    ParseError(String),

    /// Configuration validation error
    #[error("Configuration validation failed: {0}")]
    ValidationError(#[from] ConfigValidationError),
}

/// Errors that can occur during configuration validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ConfigValidationError {
    /// Invalid NCI value
    #[error("Invalid NCI: {0}")]
    InvalidNci(String),

    /// Invalid gNB ID length
    #[error("Invalid gNB ID length: {0}")]
    InvalidGnbIdLength(String),

    /// Invalid TAC value
    #[error("Invalid TAC: {0}")]
    InvalidTac(String),

    /// Invalid PLMN
    #[error("Invalid PLMN: {0}")]
    InvalidPlmn(String),

    /// The NID of `snpn_config` is not one
    #[error("Invalid snpn_config.nid: {0:?} is not 11 hexadecimal digits (TS 23.003 §12.7.1)")]
    InvalidNid(String),

    /// No AMF configured
    #[error("No AMF configured: at least one AMF must be specified")]
    NoAmfConfigured,

    /// Invalid AMF configuration
    #[error("Invalid AMF configuration: {0}")]
    InvalidAmfConfig(String),

    /// DTLS on N2 that cannot be used
    #[error("Invalid n2_security: {0}")]
    InvalidN2Security(String),

    /// Invalid IP address configuration
    #[error("Invalid IP configuration: {0}")]
    InvalidIpConfig(String),

    /// Invalid D440A paging grid (nextgsim#462)
    #[error("Invalid paging_grid: {0}")]
    InvalidPagingGrid(String),
    /// A satellite or a location that cannot be (#1066)
    #[error("Invalid satellite cell: {0}")]
    InvalidSite(String),
    /// Unusable `slice_groups`
    #[error("Invalid slice_groups: {0}")]
    InvalidSliceGroups(String),
    /// Unusable `n3_dscp`
    #[error("Invalid N3 DSCP map: {0}")]
    InvalidN3Dscp(String),
    /// Unusable `emergency_area_ids`
    #[error("Invalid emergency area: {0}")]
    InvalidEmergencyArea(String),
    /// Unusable `emergency_arp_priority_level`
    #[error("Invalid emergency ARP: {0}")]
    InvalidEmergencyArp(String),
    /// Unusable `uac_barring`
    #[error("Invalid uac_barring: {0}")]
    InvalidUacBarring(String),

    /// A timer value that cannot be used
    #[error("Invalid timer: {0}")]
    InvalidTimer(String),

    /// Invalid `shadowing:` block (nextgsim#467)
    #[error("Invalid shadowing configuration: {0}")]
    InvalidShadowing(String),

    /// `federated_learning_enabled: true`: the gNB FL aggregator was removed
    /// (nextgsim#480), so the flag cannot be honoured.
    #[error(
        "federated_learning_enabled is true, but the gNB has no FL aggregator since \
         nextgsim#480: federated learning runs in the nr-fl-server AF on the N6 side. \
         Remove the flag (or set it to false)"
    )]
    FlAggregatorRemoved,
}

/// Loads a gNB configuration from a YAML file.
///
/// This function reads the configuration file, parses it, and performs
/// basic validation. For comprehensive validation, call `validate_gnb_config`
/// after loading.
///
/// # Arguments
///
/// * `path` - Path to the YAML configuration file
///
/// # Returns
///
/// * `Ok(GnbConfig)` - Successfully loaded and parsed configuration
/// * `Err(ConfigError)` - Loading or parsing failed
///
/// # Example
///
/// ```rust,ignore
/// use nextgsim_gnb::app::load_gnb_config;
///
/// let config = load_gnb_config("config/gnb.yaml")?;
/// println!("Loaded gNB with NCI: {}", config.nci);
/// ```
pub fn load_gnb_config<P: AsRef<Path>>(path: P) -> Result<GnbConfig, ConfigError> {
    let path = path.as_ref();

    // Read the file
    let contents = std::fs::read_to_string(path)?;

    load_gnb_config_from_str(&contents)
}

/// Loads a gNB configuration from a YAML string, and logs a warning for each key
/// that has no effect (#912, #913), or that needs a cargo feature this build does not
/// have (#1062).
///
/// # Arguments
///
/// * `yaml` - YAML string containing the configuration
///
/// # Returns
///
/// * `Ok(GnbConfig)` - Successfully parsed configuration
/// * `Err(ConfigError)` - Parsing failed
pub fn load_gnb_config_from_str(yaml: &str) -> Result<GnbConfig, ConfigError> {
    let (config, warnings) = GnbConfig::from_yaml_with_warnings(yaml)
        .map_err(|e| ConfigError::ParseError(e.to_string()))?;
    for warning in warnings.into_iter().chain(flags_of_other_builds(&config)) {
        tracing::warn!("gNB configuration: {warning}");
    }
    Ok(config)
}

/// The warnings for the 6G flags that are on and that this build has no task for.
fn flags_of_other_builds(config: &GnbConfig) -> Vec<String> {
    nextgsim_common::config::flags_without_feature(&[
        (
            "she_enabled",
            config.she_enabled,
            "nextgsim-she",
            cfg!(feature = "nextgsim-she"),
        ),
        (
            "nwdaf_enabled",
            config.nwdaf_enabled,
            "nextgsim-nwdaf",
            cfg!(feature = "nextgsim-nwdaf"),
        ),
        (
            "nkef_enabled",
            config.nkef_enabled,
            "nextgsim-nkef",
            cfg!(feature = "nextgsim-nkef"),
        ),
        (
            "isac_enabled",
            config.isac_enabled,
            "nextgsim-isac",
            cfg!(feature = "nextgsim-isac"),
        ),
        (
            "agent_enabled",
            config.agent_enabled,
            "nextgsim-agent",
            cfg!(feature = "nextgsim-agent"),
        ),
    ])
}

/// Each slice group has an ID of its own, and slices of the gNB, each once.
fn check_slice_groups(config: &GnbConfig) -> Result<(), String> {
    for (n, group) in config.slice_groups.iter().enumerate() {
        let id = group.id;
        if config.slice_groups[..n].iter().any(|other| other.id == id) {
            return Err(format!("{id} is there twice"));
        }
        if group.slices.is_empty() {
            return Err(format!("{id} has no slice"));
        }
        for (n, slice) in group.slices.iter().enumerate() {
            if !config.nssai.contains(slice) || group.slices[..n].contains(slice) {
                return Err(format!(
                    "{slice:?} of {id} is not in nssai, or is there twice"
                ));
            }
        }
    }
    Ok(())
}

/// Validates a gNB configuration.
///
/// This function performs comprehensive validation of the configuration,
/// checking that all values are within valid ranges and that required
/// fields are present.
///
/// # Arguments
///
/// * `config` - The configuration to validate
///
/// # Returns
///
/// * `Ok(())` - Configuration is valid
/// * `Err(ConfigValidationError)` - Validation failed
///
/// # Validation Rules
///
/// - NCI must be a valid 36-bit value (0 to 0xFFFFFFFFF)
/// - gNB ID length must be between 22 and 32 bits
/// - TAC must be a valid 24-bit value (1 to 0xFFFFFF, 0 is reserved)
/// - PLMN MCC must be 3 digits (001-999)
/// - PLMN MNC must be 2-3 digits (00-999), and above 99 only with `long_mnc`
/// - At least one AMF must be configured
/// - AMF port must be non-zero
///
/// # Example
///
/// ```rust,ignore
/// use nextgsim_gnb::app::{load_gnb_config, validate_gnb_config};
///
/// let config = load_gnb_config("config/gnb.yaml")?;
/// validate_gnb_config(&config)?;
/// ```
pub fn validate_gnb_config(config: &GnbConfig) -> Result<(), ConfigValidationError> {
    // Validate NCI (36-bit value)
    const MAX_NCI: u64 = 0xFFFFFFFFF; // 36 bits
    if config.nci > MAX_NCI {
        return Err(ConfigValidationError::InvalidNci(format!(
            "NCI {} exceeds maximum 36-bit value ({})",
            config.nci, MAX_NCI
        )));
    }

    // Validate gNB ID length (22-32 bits per 3GPP TS 38.413)
    if config.gnb_id_length < 22 || config.gnb_id_length > 32 {
        return Err(ConfigValidationError::InvalidGnbIdLength(format!(
            "gNB ID length {} must be between 22 and 32 bits",
            config.gnb_id_length
        )));
    }

    // Validate TAC (24-bit value, 0 is reserved)
    const MAX_TAC: u32 = 0xFFFFFF; // 24 bits
    if config.tac == 0 {
        return Err(ConfigValidationError::InvalidTac(
            "TAC value 0 is reserved and cannot be used".to_string(),
        ));
    }
    if config.tac > MAX_TAC {
        return Err(ConfigValidationError::InvalidTac(format!(
            "TAC {} exceeds maximum 24-bit value ({})",
            config.tac, MAX_TAC
        )));
    }

    // Validate PLMN
    config
        .plmn
        .check()
        .map_err(ConfigValidationError::InvalidPlmn)?;
    if let Some(snpn) = &config.snpn_config {
        if snpn.nid_value().is_none() {
            return Err(ConfigValidationError::InvalidNid(snpn.nid.clone()));
        }
    }

    check_slice_groups(config).map_err(ConfigValidationError::InvalidSliceGroups)?;

    // A shadowing field that cannot exist fails startup (nextgsim#467)
    config
        .shadowing
        .validate()
        .map_err(ConfigValidationError::InvalidShadowing)?;

    // nextgsim#480: a flag whose task no longer exists fails startup rather
    // than being silently ignored.
    if config.federated_learning_enabled {
        return Err(ConfigValidationError::FlAggregatorRemoved);
    }

    // Validate AMF configurations
    if config.amf_configs.is_empty() {
        return Err(ConfigValidationError::NoAmfConfigured);
    }

    for (i, amf) in config.amf_configs.iter().enumerate() {
        if amf.port == 0 {
            return Err(ConfigValidationError::InvalidAmfConfig(format!(
                "AMF {i} has invalid port 0"
            )));
        }
        // An IP or a hostname (issue #286). A hostname is NOT resolved here: the
        // AMF's DNS record may not exist yet, and the SCTP task keeps retrying.
        if let Err(e) = amf.peer() {
            return Err(ConfigValidationError::InvalidAmfConfig(format!(
                "AMF {i} address: {e}"
            )));
        }
        if let Err(e) = amf.secondary_socket_addrs(config.ngap_ip) {
            return Err(ConfigValidationError::InvalidAmfConfig(format!(
                "AMF {i}: {e}"
            )));
        }
        // #895: the setting promises that the UEs survive the loss of a path.
        if !amf.secondary_addresses.is_empty() && config.sctp_backend == SctpBackendKind::Userspace
        {
            return Err(ConfigValidationError::InvalidAmfConfig(format!(
                "AMF {i} has secondary_addresses, which need sctp_backend: kernel; the userspace \
                 transport has one path"
            )));
        }
    }
    // #896: DTLS that was asked for and cannot be used. The files are read later, at the start.
    for amf in 0..config.amf_configs.len() {
        crate::sctp::n2_dtls_settings(config, amf)
            .map_err(ConfigValidationError::InvalidN2Security)?;
    }
    config
        .sctp_failure_detection
        .validate()
        .map_err(|e| ConfigValidationError::InvalidTimer(format!("sctp_failure_detection: {e}")))?;

    // Validate IP addresses are not unspecified (0.0.0.0 or ::)
    if config.link_ip.is_unspecified() {
        return Err(ConfigValidationError::InvalidIpConfig(
            "link_ip cannot be unspecified (0.0.0.0 or ::)".to_string(),
        ));
    }
    if config.ngap_ip.is_unspecified() {
        return Err(ConfigValidationError::InvalidIpConfig(
            "ngap_ip cannot be unspecified (0.0.0.0 or ::)".to_string(),
        ));
    }
    if config.gtp_ip.is_unspecified() {
        return Err(ConfigValidationError::InvalidIpConfig(
            "gtp_ip cannot be unspecified (0.0.0.0 or ::)".to_string(),
        ));
    }
    // #834: the core sends the downlink to this address. It may be of the other
    // IP version than gtp_ip, because it can be a translator's or a relay's.
    if config
        .gtp_advertise_ip
        .is_some_and(|ip| ip.is_unspecified())
    {
        return Err(ConfigValidationError::InvalidIpConfig(
            "gtp_advertise_ip cannot be unspecified (0.0.0.0 or ::); leave it out to announce \
             gtp_ip"
                .to_string(),
        ));
    }

    // #915: every short gap in the heartbeats would release the UE.
    if config.radio_link_loss_guard_secs == 0 {
        return Err(ConfigValidationError::InvalidTimer(
            "radio_link_loss_guard_secs must be at least 1".to_string(),
        ));
    }

    // #462: checked in every build, though only a D440A build reads it, so a
    // malformed grid cannot hide behind a demo that is off.
    config
        .validate_paging_grid()
        .map_err(ConfigValidationError::InvalidPagingGrid)?;
    // #1066: also that SIB19 can carry it. A place that `nr-cli` accepts always fits.
    let site = CellSite::from_config(config).map_err(ConfigValidationError::InvalidSite)?;
    if let Some(satellite) = site.satellite() {
        sib19_params(&satellite).map_err(ConfigValidationError::InvalidSite)?;
    }
    config
        .validate_n3_dscp()
        .map_err(ConfigValidationError::InvalidN3Dscp)?;
    config
        .validate_emergency_area_ids()
        .map_err(ConfigValidationError::InvalidEmergencyArea)?;
    config
        .validate_emergency_arp()
        .map_err(ConfigValidationError::InvalidEmergencyArp)?;
    crate::rrc::system_info::check_uac_barring(config)
        .map_err(ConfigValidationError::InvalidUacBarring)?;

    Ok(())
}

/// Loads and validates a gNB configuration in one step.
///
/// This is a convenience function that combines `load_gnb_config` and
/// `validate_gnb_config`.
///
/// # Arguments
///
/// * `path` - Path to the YAML configuration file
///
/// # Returns
///
/// * `Ok(GnbConfig)` - Successfully loaded and validated configuration
/// * `Err(ConfigError)` - Loading, parsing, or validation failed
pub fn load_and_validate_gnb_config<P: AsRef<Path>>(path: P) -> Result<GnbConfig, ConfigError> {
    let config = load_gnb_config(path)?;
    validate_gnb_config(&config)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::config::AmfConfig;
    use nextgsim_common::Plmn;
    use std::net::{IpAddr, Ipv4Addr};

    /// #1062: a 6G flag that is on in a build without its feature is named, with the feature.
    #[test]
    fn a_flag_without_its_feature_is_reported_1062() {
        let config = GnbConfig {
            she_enabled: true,
            nwdaf_enabled: true,
            nkef_enabled: true,
            isac_enabled: true,
            agent_enabled: true,
            ..Default::default()
        };
        let missing: &[(&str, &str)] = &[
            #[cfg(not(feature = "nextgsim-she"))]
            ("she_enabled", "nextgsim-she"),
            #[cfg(not(feature = "nextgsim-nwdaf"))]
            ("nwdaf_enabled", "nextgsim-nwdaf"),
            #[cfg(not(feature = "nextgsim-nkef"))]
            ("nkef_enabled", "nextgsim-nkef"),
            #[cfg(not(feature = "nextgsim-isac"))]
            ("isac_enabled", "nextgsim-isac"),
            #[cfg(not(feature = "nextgsim-agent"))]
            ("agent_enabled", "nextgsim-agent"),
        ];
        let found = flags_of_other_builds(&config);
        assert_eq!(found.len(), missing.len(), "{found:?}");
        for (warning, (key, feature)) in found.iter().zip(missing) {
            assert!(warning.contains(&format!("`{key}` has no effect")));
            assert!(warning.contains(&format!("`{feature}`")), "{warning}");
        }
        assert!(flags_of_other_builds(&GnbConfig::default()).is_empty());
    }

    /// Creates a valid test configuration.
    fn valid_config() -> GnbConfig {
        GnbConfig {
            nci: 0x000000010,
            gnb_id_length: 24,
            plmn: Plmn::new(310, 410, true),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![AmfConfig::new(
                IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
                38412,
            )],
            link_ip: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            ngap_ip: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            gtp_ip: IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            gtp_advertise_ip: None,
            upf_addr: None,
            upf_port: 2152,
            ntn_config: None,
            snpn_config: None,
            ..Default::default()
        }
    }

    /// nextgcore #3716: the groups are read from the file, and have slices of the gNB.
    #[test]
    fn slice_groups_have_slices_of_the_gnb() {
        let check = |groups: &str| {
            let mut config = valid_config();
            let slice = |sst, sd| nextgsim_common::SNssai { sst, sd };
            config.nssai = vec![slice(1, None), slice(2, Some([0xAA, 0xBB, 0xCC]))];
            config.slice_groups = serde_yaml::from_str(groups).expect("groups");
            validate_gnb_config(&config).map_err(|e| e.to_string())
        };
        let good = "[{id: 0, slices: [{sst: 1}]}, {id: 255, slices: [{sst: 1}, {sst: 2, sd: [170, 187, 204]}]}]";
        assert_eq!(check(good), Ok(()));
        for (bad, why) in [
            ("[{id: 7, slices: []}]", "7 has no slice"),
            ("[{id: 7, slices: [{sst: 3}]}]", "is not in nssai"),
            ("[{id: 7, slices: [{sst: 2}]}]", "is not in nssai"),
            ("[{id: 7, slices: [{sst: 1}, {sst: 1}]}]", "is there twice"),
            (
                "[{id: 7, slices: [{sst: 1}]}, {id: 7, slices: [{sst: 1}]}]",
                "7 is there twice",
            ),
        ] {
            let error = check(bad).expect_err(bad);
            assert!(
                error.contains("slice_groups") && error.contains(why),
                "{error}"
            );
        }
        for unreadable in [
            "[{id: 256, slices: [{sst: 1}]}]",
            "[{id: 7}]",
            "[{id: 7, slice: []}]",
        ] {
            let read = serde_yaml::from_str::<Vec<nextgsim_common::config::SliceGroup>>(unreadable);
            assert!(read.is_err(), "{unreadable}");
        }
    }

    #[test]
    fn test_validate_valid_config() {
        let config = valid_config();
        assert!(validate_gnb_config(&config).is_ok());
    }

    /// #896: the gNB does not start without the DTLS that its file asks for.
    #[test]
    fn dtls_that_cannot_be_used_fails_validation_896() {
        let mut config = valid_config();
        config.n2_security = serde_yaml::from_str(
            "{mode: required, certificate: /c, private_key: /k, ca: /ca, amf_name: amf.example}",
        )
        .unwrap();
        let refused = |config: &GnbConfig| {
            matches!(
                validate_gnb_config(config),
                Err(ConfigValidationError::InvalidN2Security(_))
            )
        };
        assert!(refused(&config), "the userspace transport has no SCTP-AUTH");
        config.sctp_backend = SctpBackendKind::Kernel;
        assert!(validate_gnb_config(&config).is_ok());
        config.n2_security.ca = None;
        assert!(refused(&config));
    }

    /// nextgsim#480: the gNB FL aggregator is gone, so `federated_learning_enabled:
    /// true` fails startup instead of being silently ignored; `false` (what the
    /// shipped configs used to carry) still loads.
    #[test]
    fn a_gnb_config_that_enables_fl_fails_validation() {
        let base = "nci: 16\ngnb_id_length: 24\nplmn: {mcc: 310, mnc: 410, long_mnc: true}\n\
                    tac: 1\nnssai: []\namf_configs: [{address: 127.0.0.1, port: 38412}]\n\
                    link_ip: 127.0.0.1\nngap_ip: 127.0.0.1\ngtp_ip: 127.0.0.1\n\
                    upf_addr: null\nupf_port: 2152\n";
        for ok in [
            base.to_string(),
            format!("{base}federated_learning_enabled: false\n"),
        ] {
            assert!(validate_gnb_config(&load_gnb_config_from_str(&ok).unwrap()).is_ok());
        }
        let on =
            load_gnb_config_from_str(&format!("{base}federated_learning_enabled: true\n")).unwrap();
        assert_eq!(
            validate_gnb_config(&on),
            Err(ConfigValidationError::FlAggregatorRemoved)
        );
    }

    /// nextgsim#467: a gNB YAML `shadowing:` block loads, and a block that
    /// cannot describe a field fails validation, so it fails startup.
    /// nextgsim#609: `test_faults` is off when absent, and the committed
    /// config/gnb.yaml leaves it off; the interop-e2e job's appended
    /// `test_faults: true` turns it on.
    #[test]
    fn test_faults_is_off_unless_the_config_sets_it_609() {
        let base = "nci: 16\ngnb_id_length: 24\nplmn: {mcc: 310, mnc: 410, long_mnc: true}\n\
                    tac: 1\nnssai: []\namf_configs: [{address: 127.0.0.1, port: 38412}]\n\
                    link_ip: 127.0.0.1\nngap_ip: 127.0.0.1\ngtp_ip: 127.0.0.1\n\
                    upf_addr: null\nupf_port: 2152\n";
        assert!(!load_gnb_config_from_str(base).unwrap().test_faults);
        let shipped = include_str!("../../../config/gnb.yaml");
        assert!(!load_gnb_config_from_str(shipped).unwrap().test_faults);
        let ci = format!("{shipped}\ntest_faults: true\n");
        assert!(load_gnb_config_from_str(&ci).unwrap().test_faults);
    }

    #[test]
    fn test_shadowing_block_loads_and_an_invalid_one_fails_validation() {
        let base = "nci: 16\ngnb_id_length: 24\nplmn: {mcc: 310, mnc: 410, long_mnc: true}\n\
                    tac: 1\nnssai: []\namf_configs: [{address: 127.0.0.1, port: 38412}]\n\
                    link_ip: 127.0.0.1\nngap_ip: 127.0.0.1\ngtp_ip: 127.0.0.1\n\
                    upf_addr: null\nupf_port: 2152\n";
        let plain = load_gnb_config_from_str(base).unwrap();
        assert!(!plain.shadowing.is_enabled(), "no block is off");
        assert!(validate_gnb_config(&plain).is_ok());

        let on = load_gnb_config_from_str(&format!(
            "{base}shadowing: {{sigma_db: 6, seed: 7, decorrelation_m: 15}}\n"
        ))
        .unwrap();
        assert_eq!(
            (
                on.shadowing.sigma_db,
                on.shadowing.seed,
                on.shadowing.decorrelation_m
            ),
            (6.0, 7, 15.0)
        );
        assert!(validate_gnb_config(&on).is_ok());

        let bad =
            load_gnb_config_from_str(&format!("{base}shadowing: {{sigma_db: -2}}\n")).unwrap();
        assert!(matches!(
            validate_gnb_config(&bad),
            Err(ConfigValidationError::InvalidShadowing(_))
        ));
    }

    #[test]
    fn test_validate_invalid_nci() {
        let mut config = valid_config();
        config.nci = 0x1000000000; // 37 bits - too large
        let result = validate_gnb_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidNci(_))));
    }

    #[test]
    fn test_validate_invalid_gnb_id_length_too_small() {
        let mut config = valid_config();
        config.gnb_id_length = 21; // Too small
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidGnbIdLength(_))
        ));
    }

    #[test]
    fn test_validate_invalid_gnb_id_length_too_large() {
        let mut config = valid_config();
        config.gnb_id_length = 33; // Too large
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidGnbIdLength(_))
        ));
    }

    #[test]
    fn test_validate_invalid_tac_zero() {
        let mut config = valid_config();
        config.tac = 0; // Reserved
        let result = validate_gnb_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidTac(_))));
    }

    #[test]
    fn test_validate_invalid_tac_too_large() {
        let mut config = valid_config();
        config.tac = 0x1000000; // 25 bits - too large
        let result = validate_gnb_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidTac(_))));
    }

    #[test]
    fn test_validate_invalid_plmn_mcc_zero() {
        let mut config = valid_config();
        config.plmn = Plmn::new(0, 410, false);
        let result = validate_gnb_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidPlmn(_))));
    }

    #[test]
    fn test_validate_invalid_plmn_mcc_too_large() {
        let mut config = valid_config();
        config.plmn = Plmn::new(1000, 410, false);
        let result = validate_gnb_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidPlmn(_))));
    }

    #[test]
    fn test_validate_invalid_plmn_mnc_too_large() {
        let mut config = valid_config();
        config.plmn = Plmn::new(310, 1000, false);
        let result = validate_gnb_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidPlmn(_))));
    }

    #[test]
    fn test_validate_no_amf_configured() {
        let mut config = valid_config();
        config.amf_configs = vec![];
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::NoAmfConfigured)
        ));
    }

    #[test]
    fn test_validate_invalid_amf_port() {
        let mut config = valid_config();
        config.amf_configs = vec![AmfConfig::new(
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            0, // Invalid port
        )];
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidAmfConfig(_))
        ));
    }

    #[test]
    fn test_validate_unspecified_link_ip() {
        let mut config = valid_config();
        config.link_ip = IpAddr::V4(Ipv4Addr::UNSPECIFIED);
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidIpConfig(_))
        ));
    }

    #[test]
    fn test_validate_unspecified_ngap_ip() {
        let mut config = valid_config();
        config.ngap_ip = IpAddr::V4(Ipv4Addr::UNSPECIFIED);
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidIpConfig(_))
        ));
    }

    #[test]
    fn test_validate_unspecified_gtp_ip() {
        let mut config = valid_config();
        config.gtp_ip = IpAddr::V4(Ipv4Addr::UNSPECIFIED);
        let result = validate_gnb_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidIpConfig(_))
        ));
    }

    /// #834: an advertised N3 address the core cannot send to is refused. One of
    /// the other IP version than `gtp_ip` is not: a translator can have it.
    #[test]
    fn an_unspecified_gtp_advertise_ip_is_refused_834() {
        for ip in ["0.0.0.0", "::"] {
            let mut config = valid_config();
            config.gtp_advertise_ip = Some(ip.parse().unwrap());
            match validate_gnb_config(&config) {
                Err(ConfigValidationError::InvalidIpConfig(e)) => {
                    assert!(e.starts_with("gtp_advertise_ip "), "{e}");
                }
                other => panic!("{ip}: {other:?}"),
            }
        }
        for (gtp_ip, advertised) in [
            ("172.23.0.100", None),
            ("172.23.0.100", Some("203.0.113.7")),
            ("172.23.0.100", Some("2001:db8::7")),
            ("2001:db8::100", Some("203.0.113.7")),
        ] {
            let mut config = valid_config();
            config.gtp_ip = gtp_ip.parse().unwrap();
            config.gtp_advertise_ip = advertised.map(|ip| ip.parse().unwrap());
            let result = validate_gnb_config(&config);
            assert!(result.is_ok(), "{gtp_ip}, {advertised:?}: {result:?}");
        }
    }

    #[test]
    fn test_load_config_from_str() {
        let yaml = r#"
nci: 16
gnb_id_length: 24
plmn:
  mcc: 310
  mnc: 410
  long_mnc: true
tac: 1
nssai: []
amf_configs:
  - address: 127.0.0.1
    port: 38412
link_ip: 127.0.0.1
ngap_ip: 127.0.0.1
gtp_ip: 127.0.0.1
upf_addr: null
upf_port: 2152
"#;
        let config = load_gnb_config_from_str(yaml).unwrap();
        assert_eq!(config.nci, 16);
        assert_eq!(config.gnb_id_length, 24);
        assert_eq!(config.tac, 1);
        assert_eq!(config.amf_configs.len(), 1);
    }

    /// #286: the AMF may be named by hostname (a Kubernetes Service); it
    /// loads and validates without being resolved, and garbage is refused.
    #[test]
    fn test_amf_address_accepts_a_hostname_and_rejects_garbage() {
        let yaml = r#"
nci: 16
gnb_id_length: 24
plmn:
  mcc: 310
  mnc: 410
  long_mnc: true
tac: 1
nssai: []
amf_configs:
  - address: amf.nextg-system.svc.cluster.local
    port: 38412
link_ip: 127.0.0.1
ngap_ip: 127.0.0.1
gtp_ip: 127.0.0.1
upf_addr: null
upf_port: 2152
"#;
        let config = load_gnb_config_from_str(yaml).unwrap();
        validate_gnb_config(&config).expect("a hostname is a valid AMF address");
        assert_eq!(
            config.amf_configs[0].peer().unwrap(),
            nextgsim_common::peer_addr::PeerAddr::Host(
                "amf.nextg-system.svc.cluster.local".into(),
                38412
            )
        );

        let mut bad = valid_config();
        bad.amf_configs[0].address = "not a host".into();
        assert!(matches!(
            validate_gnb_config(&bad),
            Err(ConfigValidationError::InvalidAmfConfig(_))
        ));
    }

    #[test]
    fn test_load_config_from_str_invalid_yaml() {
        let yaml = "invalid: yaml: content: [";
        let result = load_gnb_config_from_str(yaml);
        assert!(matches!(result, Err(ConfigError::ParseError(_))));
    }

    #[test]
    fn test_load_config_file_not_found() {
        let result = load_gnb_config("/nonexistent/path/config.yaml");
        assert!(matches!(result, Err(ConfigError::IoError(_))));
    }

    /// #462: the D440A page-all configs load and validate, each naming the
    /// other gNB of the two-gNB stack in its paging grid.
    #[test]
    fn the_d440a_demo_configs_name_each_other_in_their_paging_grid() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../config/demo-ai-paging");
        let west = load_and_validate_gnb_config(format!("{dir}/gnb-west.yaml")).expect("west");
        let east = load_and_validate_gnb_config(format!("{dir}/gnb-east.yaml")).expect("east");
        assert_eq!(west.paging_grid.len(), 1);
        assert_eq!(east.paging_grid.len(), 1);
        assert_eq!(west.paging_grid[0].nci, east.nci);
        assert_eq!(east.paging_grid[0].nci, west.nci);
        assert_eq!(west.paging_grid[0].position, east.sim_position);
        assert_eq!(east.paging_grid[0].position, west.sim_position);
        // #525 review: each is its base config verbatim plus the D440A block, so
        // the two cannot drift apart silently.
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../config");
        for (demo, plain) in [
            ("gnb-west.yaml", "gnb.yaml"),
            ("gnb-east.yaml", "gnb-n2ho-target.yaml"),
        ] {
            let demo_text = std::fs::read_to_string(format!("{dir}/{demo}")).expect("demo");
            let base_text = std::fs::read_to_string(format!("{base}/{plain}")).expect("base");
            assert!(
                demo_text.contains(base_text.trim_end()),
                "config/demo-ai-paging/{demo} must embed config/{plain} unchanged"
            );
            let tail = &demo_text
                [demo_text.find(base_text.trim_end()).unwrap() + base_text.trim_end().len()..];
            assert!(
                tail.contains("d440a-ai-paging:") && tail.contains("paging_grid:"),
                "{demo}: only the D440A block is appended"
            );
        }
    }

    /// #462: a malformed paging grid fails startup in every build, and the
    /// shipped configs (no grid) still validate.
    #[test]
    fn a_malformed_paging_grid_fails_validation() {
        use nextgsim_common::config::{PagingGridEntry, SimPosition};
        let mut config = valid_config();
        assert!(validate_gnb_config(&config).is_ok());
        let neighbour = PagingGridEntry {
            nci: (config.nci & 0xF_FFFF_FFFF) + 0x100,
            gnb_id_length: None,
            position: SimPosition { x: 120, y: 0, z: 0 },
        };
        config.paging_grid = vec![neighbour];
        assert!(
            validate_gnb_config(&config).is_ok(),
            "one neighbour is fine"
        );
        config.paging_grid = vec![neighbour, neighbour];
        assert!(matches!(
            validate_gnb_config(&config),
            Err(ConfigValidationError::InvalidPagingGrid(_))
        ));
    }

    /// #915: a guard of 0 s would release a UE at the first gap in its heartbeats.
    #[test]
    fn a_radio_link_loss_guard_of_zero_fails_validation() {
        let mut config = valid_config();
        assert_eq!(config.radio_link_loss_guard_secs, 5, "the default");
        config.radio_link_loss_guard_secs = 0;
        assert!(matches!(
            validate_gnb_config(&config),
            Err(ConfigValidationError::InvalidTimer(_))
        ));
    }

    /// #895: further AMF addresses need a transport that uses them, and have to be usable.
    #[test]
    fn secondary_amf_addresses_are_checked_at_start_up() {
        let with = |backend, addresses: &[&str]| {
            let mut config = valid_config();
            config.sctp_backend = backend;
            config.amf_configs[0].secondary_addresses =
                addresses.iter().map(ToString::to_string).collect();
            validate_gnb_config(&config)
        };
        let port = valid_config().amf_configs[0].port;
        assert!(with(SctpBackendKind::Userspace, &[]).is_ok());
        assert!(with(SctpBackendKind::Kernel, &["192.0.2.7"]).is_ok());
        assert!(with(SctpBackendKind::Kernel, &[&format!("192.0.2.7:{port}")]).is_ok());
        for (backend, address) in [
            (SctpBackendKind::Userspace, "192.0.2.7"),
            (SctpBackendKind::Kernel, "amf.example"),
            (SctpBackendKind::Kernel, "192.0.2.7:9"),
            (SctpBackendKind::Kernel, "2001:db8::7"),
        ] {
            assert!(
                matches!(
                    with(backend, &[address]),
                    Err(ConfigValidationError::InvalidAmfConfig(_))
                ),
                "{backend:?} {address}"
            );
        }
    }

    /// #914: values the SCTP timers cannot work with fail at start-up.
    #[test]
    fn sctp_failure_detection_is_checked_at_start_up() {
        let with = |change: fn(&mut nextgsim_common::config::SctpFailureDetection)| {
            let mut config = valid_config();
            change(&mut config.sctp_failure_detection);
            validate_gnb_config(&config)
        };
        assert!(with(|_| {}).is_ok());
        assert!(with(|d| d.heartbeat_interval_ms = 3_600_000).is_ok());
        assert!(with(|d| (d.rto_min_ms, d.rto_initial_ms, d.rto_max_ms) = (7, 7, 7)).is_ok());
        for change in [
            (|d| d.heartbeat_interval_ms = 0)
                as fn(&mut nextgsim_common::config::SctpFailureDetection),
            |d| d.heartbeat_interval_ms = 3_600_001,
            |d| d.rto_min_ms = 0,
            |d| d.max_retransmissions = 0,
            |d| d.rto_max_ms = 999,
            |d| d.rto_initial_ms = 5_001,
            |d| d.rto_initial_ms = 999,
        ] {
            assert!(matches!(
                with(change),
                Err(ConfigValidationError::InvalidTimer(_))
            ));
        }
    }

    #[test]
    fn test_config_error_display() {
        let err = ConfigError::ParseError("test error".to_string());
        assert!(err.to_string().contains("test error"));

        let err = ConfigValidationError::InvalidNci("test".to_string());
        assert!(err.to_string().contains("Invalid NCI"));
    }

    /// #1066: a file whose satellite cannot be, or cannot be in SIB19, is refused.
    #[test]
    fn a_satellite_that_sib19_cannot_carry_is_refused_1066() {
        use nextgsim_common::config::NtnConfig;
        let with = |ntn: NtnConfig| {
            validate_gnb_config(&GnbConfig {
                satellite: Some(true),
                ntn_config: Some(ntn),
                ..valid_config()
            })
        };
        assert!(with(NtnConfig::default()).is_ok());
        for bad in [
            NtnConfig {
                satellite_type: "moon".into(),
                ..Default::default()
            },
            NtnConfig {
                ul_sync_validity_s: 7,
                ..Default::default()
            },
            NtnConfig {
                k_offset: Some(0),
                ..Default::default()
            },
            NtnConfig {
                common_ta_us: 1_000_000,
                ..Default::default()
            },
        ] {
            let refused = with(bad.clone());
            assert!(
                matches!(refused, Err(ConfigValidationError::InvalidSite(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn test_validate_boundary_values() {
        // Test valid boundary values
        let mut config = valid_config();

        // Maximum valid NCI
        config.nci = 0xFFFFFFFFF;
        assert!(validate_gnb_config(&config).is_ok());

        // Minimum valid gNB ID length
        config.gnb_id_length = 22;
        assert!(validate_gnb_config(&config).is_ok());

        // Maximum valid gNB ID length
        config.gnb_id_length = 32;
        assert!(validate_gnb_config(&config).is_ok());

        // Maximum valid TAC
        config.tac = 0xFFFFFF;
        assert!(validate_gnb_config(&config).is_ok());

        // Minimum valid TAC
        config.tac = 1;
        assert!(validate_gnb_config(&config).is_ok());
    }

    /// #1022: an ARP priority level is 1 to 15; another one is refused at start.
    #[test]
    fn a_wrong_emergency_arp_is_refused() {
        for (level, ok) in [(15, true), (16, false)] {
            let mut config = valid_config();
            config.emergency_arp_priority_level = Some(level);
            assert_eq!(validate_gnb_config(&config).is_ok(), ok, "{level}");
        }
    }

    /// #942: a NID is 11 hexadecimal digits; another one is refused at start.
    #[test]
    fn a_wrong_nid_is_refused() {
        for (nid, value) in [
            ("7AB01234567", Some(0x7AB_0123_4567)),
            ("7ab01234567", Some(0x7AB_0123_4567)),
            ("fffffffffff", Some((1 << 44) - 1)),
            ("", None),
            ("7AB0123456", None),
            ("7AB012345678", None),
            ("7AB0123456G", None),
            ("+7AB0123456", None),
        ] {
            let mut config = valid_config();
            let snpn = nextgsim_common::config::SnpnConfig {
                nid: nid.to_string(),
            };
            assert_eq!(snpn.nid_value(), value, "{nid}");
            config.snpn_config = Some(snpn);
            let expected = match value {
                Some(_) => Ok(()),
                None => Err(ConfigValidationError::InvalidNid(nid.to_string())),
            };
            assert_eq!(validate_gnb_config(&config), expected, "{nid}");
        }
    }
}
