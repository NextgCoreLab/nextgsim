//! Configuration Loading for UE Application
//!
//! This module provides configuration loading and validation for the UE.
//! It wraps the `UeConfig` from `nextgsim-common` with additional validation
//! and error handling specific to the UE application.
//!
//! # Example
//!
//! ```rust,ignore
//! use nextgsim_ue::app::{load_ue_config, validate_ue_config};
//!
//! // Load and validate configuration
//! let config = load_ue_config("config/ue.yaml")?;
//! validate_ue_config(&config)?;
//! ```

use std::path::Path;

use nextgsim_common::config::UeConfig;
use nextgsim_common::types::SupiType;
use thiserror::Error;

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
    /// Invalid HPLMN
    #[error("Invalid HPLMN: {0}")]
    InvalidHplmn(String),

    /// Invalid SUPI
    #[error("Invalid SUPI: {0}")]
    InvalidSupi(String),

    /// Invalid subscriber key
    #[error("Invalid subscriber key: {0}")]
    InvalidKey(String),

    /// No gNB configured
    #[error("No gNB configured: at least one gNB address must be specified in gnb_search_list")]
    NoGnbConfigured,

    /// Invalid gNB address
    #[error("Invalid gNB address: {0}")]
    InvalidGnbAddress(String),

    /// Invalid PLMN with a disaster condition
    #[error("Invalid mint_config.disaster_plmn: {0}")]
    InvalidDisasterPlmn(String),

    /// The simulated motion cannot be run
    #[error("Invalid simulated motion: {0}")]
    InvalidSimMotion(String),

    /// `no_default_session` with entries in `sessions` (#1088)
    #[error("no_default_session is set, but sessions has entries: remove one of them")]
    SessionsWithoutDefault,

    /// Unusable `location` (#1066)
    #[error("{0}")]
    InvalidLocation(String),

    /// What the UE cannot ask the network for
    #[error("power_saving: {0}")]
    InvalidPowerSaving(String),

    /// SMS without a service centre (nextgcore #3865)
    #[error("sms: {0}")]
    InvalidSms(String),

    /// The truth log has no path
    #[error("sim_truth_log must be a file path, not empty")]
    EmptySimTruthLog,

    /// No SUCI can be built: protection scheme, routing indicator or home network key
    #[error("Invalid SUCI configuration: {0}")]
    InvalidSuci(String),

    /// An access identity that a USIM does not configure
    #[error("Invalid access identity {0}: must be 1, 2 or 11 to 15")]
    InvalidAccessIdentity(u8),

    /// The NID of `snpn_config` is not one
    #[error("Invalid snpn_config.nid: {0:?} is not 11 hexadecimal digits (TS 23.003 §12.7.1)")]
    InvalidNid(String),
}

/// Loads a UE configuration from a YAML file.
///
/// This function reads the configuration file, parses it, and performs
/// basic validation. For comprehensive validation, call `validate_ue_config`
/// after loading.
///
/// # Arguments
///
/// * `path` - Path to the YAML configuration file
///
/// # Returns
///
/// * `Ok(UeConfig)` - Successfully loaded and parsed configuration
/// * `Err(ConfigError)` - Loading or parsing failed
///
/// # Example
///
/// ```rust,ignore
/// use nextgsim_ue::app::load_ue_config;
///
/// let config = load_ue_config("config/ue.yaml")?;
/// println!("Loaded UE with HPLMN: {}-{}", config.hplmn.mcc, config.hplmn.mnc);
/// ```
pub fn load_ue_config<P: AsRef<Path>>(path: P) -> Result<UeConfig, ConfigError> {
    let path = path.as_ref();

    // Read the file
    let contents = std::fs::read_to_string(path)?;

    load_ue_config_from_str(&contents)
}

/// Loads a UE configuration from a YAML string, and logs a warning for each key
/// that has no effect (#912, #913), or that needs a cargo feature this build does not
/// have (#1062).
///
/// # Arguments
///
/// * `yaml` - YAML string containing the configuration
///
/// # Returns
///
/// * `Ok(UeConfig)` - Successfully parsed configuration
/// * `Err(ConfigError)` - Parsing failed
pub fn load_ue_config_from_str(yaml: &str) -> Result<UeConfig, ConfigError> {
    let (config, warnings) = UeConfig::from_yaml_with_warnings(yaml)
        .map_err(|e| ConfigError::ParseError(e.to_string()))?;
    for warning in warnings.into_iter().chain(flags_of_other_builds(&config)) {
        tracing::warn!("UE configuration: {warning}");
    }
    Ok(config)
}

/// The warnings for the 6G flags that are on and that this build has no task for.
fn flags_of_other_builds(config: &UeConfig) -> Vec<String> {
    nextgsim_common::config::flags_without_feature(&[
        (
            "she_enabled",
            config.she_enabled,
            "nextgsim-she",
            cfg!(feature = "nextgsim-she"),
        ),
        (
            "ai_ml_enabled",
            config.ai_ml_enabled,
            "nextgsim-nwdaf",
            cfg!(feature = "nextgsim-nwdaf"),
        ),
        (
            "isac_enabled",
            config.isac_enabled,
            "nextgsim-isac",
            cfg!(feature = "nextgsim-isac"),
        ),
        (
            "federated_learning_enabled",
            config.federated_learning_enabled,
            "nextgsim-fl",
            cfg!(feature = "nextgsim-fl"),
        ),
        (
            "semantic_comm_enabled",
            config.semantic_comm_enabled,
            "nextgsim-semantic",
            cfg!(feature = "nextgsim-semantic"),
        ),
    ])
}

/// Validates a UE configuration.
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
/// - HPLMN MCC must be 3 digits (001-999)
/// - HPLMN MNC must be 2-3 digits (00-999), and above 99 only with `long_mnc`
/// - At least one gNB address must be specified
/// - Subscriber key K must not be all zeros
/// - The SUPI must be an IMSI that begins with the HPLMN
/// - A SUCI can be built with the protection scheme, routing indicator and home network key
/// - The simulated motion and the truth log are usable
///
/// # Example
///
/// ```rust,ignore
/// use nextgsim_ue::app::{load_ue_config, validate_ue_config};
///
/// let config = load_ue_config("config/ue.yaml")?;
/// validate_ue_config(&config)?;
/// ```
pub fn validate_ue_config(config: &UeConfig) -> Result<(), ConfigValidationError> {
    use ConfigValidationError as Refused;

    config.hplmn.check().map_err(Refused::InvalidHplmn)?;
    if let Some(plmn) = config.mint_config.as_ref().and_then(|m| m.disaster_plmn) {
        plmn.check().map_err(Refused::InvalidDisasterPlmn)?;
    }

    if let Some(snpn) = &config.snpn_config {
        if snpn.nid_value().is_none() {
            return Err(Refused::InvalidNid(snpn.nid.clone()));
        }
    }

    // An entry that the RLS task cannot use would leave the UE without a cell.
    // Hostnames are valid (issue #286) and resolved by that task.
    if config.gnb_search_list.is_empty() {
        return Err(Refused::NoGnbConfigured);
    }
    for entry in &config.gnb_search_list {
        crate::rls::task::parse_gnb_search_entry(entry).map_err(Refused::InvalidGnbAddress)?;
    }

    if config.no_default_session && !config.sessions.is_empty() {
        return Err(Refused::SessionsWithoutDefault);
    }

    // #1066: one usable place at most.
    config.place().map_err(Refused::InvalidLocation)?;

    // #462: at most one of sim_route / sim_movement, and a travellable route.
    config
        .validate_sim_motion()
        .map_err(Refused::InvalidSimMotion)?;

    config
        .power_saving
        .validate()
        .map_err(Refused::InvalidPowerSaving)?;
    config.sms.validate().map_err(Refused::InvalidSms)?;

    // nextgsim#469: a truth log needs a path.
    let truth_log = config.sim_truth_log.as_deref();
    if truth_log.is_some_and(|path| path.trim().is_empty()) {
        return Err(Refused::EmptySimTruthLog);
    }

    if config.key.iter().all(|&b| b == 0) {
        return Err(Refused::InvalidKey(
            "Subscriber key K cannot be all zeros".to_string(),
        ));
    }

    // TS 24.501 table 4.5.2.1: 3 is for disaster roaming, 4 to 10 are reserved
    if let Some(identity) = config
        .access_identities
        .iter()
        .find(|identity| !matches!(identity, 1 | 2 | 11..=15))
    {
        return Err(Refused::InvalidAccessIdentity(*identity));
    }

    // #910: the SUPI of each subscription, the secondary ones of MINT too.
    for subscription in config.subscription_configs() {
        let field = match subscription.subscription_index() {
            0 => "supi".to_string(),
            n => format!("mint_config.secondary_supis[{}]", n - 1),
        };
        check_supi(&subscription).map_err(|why| Refused::InvalidSupi(format!("{field}: {why}")))?;
    }

    // A trial build checks the scheme, the routing indicator and the home network
    // public key, so a mistake shows here and not in the NAS task.
    crate::nas::mm::build_suci(config).map_err(|e| Refused::InvalidSuci(e.to_string()))?;

    Ok(())
}

/// Whether the UE can register with its SUPI: an IMSI of at most 15 digits (TS 23.003
/// §2.2) that begins with the home PLMN. The SUCI takes the PLMN from `hplmn` and the
/// MSIN from the SUPI, so another PLMN would name another subscriber. The message does
/// not repeat the IMSI.
fn check_supi(config: &UeConfig) -> Result<(), String> {
    let Some(supi) = &config.supi else {
        return Err("missing; the UE has no identity without it".to_string());
    };
    if supi.supi_type != SupiType::Imsi {
        return Err("supi_type must be Imsi, the UE sends no other type".to_string());
    }
    let imsi = &supi.value;
    if !imsi.bytes().all(|b| b.is_ascii_digit()) {
        return Err("an IMSI has digits only, without a prefix".to_string());
    }
    let home = config.hplmn.digits();
    if imsi.len() > 15 || imsi.len() <= home.len() {
        return Err(format!(
            "an IMSI has {} to 15 digits with this hplmn, this one has {}",
            home.len() + 1,
            imsi.len()
        ));
    }
    if !imsi.starts_with(&home) {
        return Err(format!(
            "it begins with {}, but hplmn is {home}",
            &imsi[..home.len()]
        ));
    }
    Ok(())
}

/// Loads and validates a UE configuration in one step.
///
/// This is a convenience function that combines `load_ue_config` and
/// `validate_ue_config`.
///
/// # Arguments
///
/// * `path` - Path to the YAML configuration file
///
/// # Returns
///
/// * `Ok(UeConfig)` - Successfully loaded and validated configuration
/// * `Err(ConfigError)` - Loading, parsing, or validation failed
pub fn load_and_validate_ue_config<P: AsRef<Path>>(path: P) -> Result<UeConfig, ConfigError> {
    let config = load_ue_config(path)?;
    validate_ue_config(&config)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::config::{MintConfig, OpType, SupportedAlgs};
    use nextgsim_common::types::{NetworkSlice, Plmn, Supi};

    /// #1062: a 6G flag that is on in a build without its feature is named, with the feature.
    #[test]
    fn a_flag_without_its_feature_is_reported_1062() {
        let config = UeConfig {
            she_enabled: true,
            ai_ml_enabled: true,
            isac_enabled: true,
            federated_learning_enabled: true,
            semantic_comm_enabled: true,
            ..Default::default()
        };
        let missing: &[(&str, &str)] = &[
            #[cfg(not(feature = "nextgsim-she"))]
            ("she_enabled", "nextgsim-she"),
            #[cfg(not(feature = "nextgsim-nwdaf"))]
            ("ai_ml_enabled", "nextgsim-nwdaf"),
            #[cfg(not(feature = "nextgsim-isac"))]
            ("isac_enabled", "nextgsim-isac"),
            #[cfg(not(feature = "nextgsim-fl"))]
            ("federated_learning_enabled", "nextgsim-fl"),
            #[cfg(not(feature = "nextgsim-semantic"))]
            ("semantic_comm_enabled", "nextgsim-semantic"),
        ];
        let found = flags_of_other_builds(&config);
        assert_eq!(found.len(), missing.len(), "{found:?}");
        for (warning, (key, feature)) in found.iter().zip(missing) {
            assert!(warning.contains(&format!("`{key}` has no effect")));
            assert!(warning.contains(&format!("`{feature}`")), "{warning}");
        }
        assert!(flags_of_other_builds(&UeConfig::default()).is_empty());
    }

    /// Creates a valid test configuration.
    fn valid_config() -> UeConfig {
        UeConfig {
            supi: Some(Supi::imsi("310410123456789")),
            protection_scheme: 0,
            home_network_public_key_id: 0,
            home_network_public_key: Vec::new(),
            routing_indicator: None,
            hplmn: Plmn::new(310, 410, true),
            key: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            op: [0u8; 16],
            op_type: OpType::Opc,
            imei: None,
            imei_sv: None,
            supported_algs: SupportedAlgs::default(),
            gnb_search_list: vec!["127.0.0.1".to_string()],
            sessions: Vec::new(),
            configured_nssai: NetworkSlice::new(),
            tun_name: None,
            redcap: false,
            snpn_config: None,
            prose_enabled: false,
            ursp_rules: vec![],
            ..Default::default()
        }
    }

    #[test]
    fn test_validate_valid_config() {
        let config = valid_config();
        assert!(validate_ue_config(&config).is_ok());
    }

    /// #1079: without a NID the UE would take the cell of any network for its own.
    #[test]
    fn the_nid_of_the_snpn_is_checked_1079() {
        let mut config = valid_config();
        for (nid, is_valid) in [("7ab01234567", true), ("7AB0123456", false), ("", false)] {
            config.snpn_config = Some(nextgsim_common::config::SnpnConfig {
                nid: nid.to_string(),
            });
            let expected = match is_valid {
                true => Ok(()),
                false => Err(ConfigValidationError::InvalidNid(nid.to_string())),
            };
            assert_eq!(validate_ue_config(&config), expected, "{nid}");
        }
    }

    /// #936: TS 24.501 table 4.5.2.1. 0 is not configured, 3 is for disaster
    /// roaming and 4 to 10 are reserved.
    #[test]
    fn only_the_access_identities_of_a_usim_are_accepted() {
        let mut config = valid_config();
        config.access_identities = vec![1, 2, 11, 12, 13, 14, 15];
        assert!(validate_ue_config(&config).is_ok());
        for identity in [0, 3, 4, 10, 16] {
            config.access_identities = vec![1, identity];
            assert!(matches!(
                validate_ue_config(&config),
                Err(ConfigValidationError::InvalidAccessIdentity(refused)) if refused == identity
            ));
        }
    }

    #[test]
    fn sms_needs_a_service_centre_3865() {
        let mut config = valid_config();
        config.sms.enabled = true;
        for wrong in ["", "+", "+1555010x000", "123456789012345678901"] {
            config.sms.service_centre = wrong.into();
            let error = validate_ue_config(&config).expect_err("not a number");
            assert!(matches!(error, ConfigValidationError::InvalidSms(_)));
        }
        for number in ["+15550100000", "1234"] {
            config.sms.service_centre = number.into();
            assert!(validate_ue_config(&config).is_ok());
        }
        config.sms = Default::default();
        assert!(validate_ue_config(&config).is_ok(), "off");
    }

    #[test]
    fn what_the_ue_cannot_ask_for_3632() {
        let mut config = valid_config();
        config.power_saving.edrx_cycle_ms = Some(10_240);
        assert!(validate_ue_config(&config).is_ok());
        config.power_saving.edrx_cycle_ms = Some(10_000);
        let error = validate_ue_config(&config).expect_err("no such cycle");
        assert!(matches!(
            error,
            ConfigValidationError::InvalidPowerSaving(_)
        ));
    }

    #[test]
    fn test_validate_invalid_hplmn_mcc_zero() {
        let mut config = valid_config();
        config.hplmn = Plmn::new(0, 410, false);
        let result = validate_ue_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidHplmn(_))
        ));
    }

    #[test]
    fn test_validate_invalid_hplmn_mcc_too_large() {
        let mut config = valid_config();
        config.hplmn = Plmn::new(1000, 410, false);
        let result = validate_ue_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidHplmn(_))
        ));
    }

    #[test]
    fn test_validate_invalid_hplmn_mnc_too_large() {
        let mut config = valid_config();
        config.hplmn = Plmn::new(310, 1000, false);
        let result = validate_ue_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidHplmn(_))
        ));
    }

    #[test]
    fn test_validate_no_gnb_configured() {
        let mut config = valid_config();
        config.gnb_search_list = vec![];
        let result = validate_ue_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::NoGnbConfigured)
        ));
    }

    #[test]
    fn test_validate_empty_gnb_address() {
        let mut config = valid_config();
        config.gnb_search_list = vec!["".to_string()];
        let result = validate_ue_config(&config);
        assert!(matches!(
            result,
            Err(ConfigValidationError::InvalidGnbAddress(_))
        ));
    }

    #[test]
    fn test_validate_invalid_key_all_zeros() {
        let mut config = valid_config();
        config.key = [0u8; 16];
        let result = validate_ue_config(&config);
        assert!(matches!(result, Err(ConfigValidationError::InvalidKey(_))));
    }

    #[test]
    fn a_suci_that_cannot_be_built_is_refused() {
        let mut config = valid_config();
        // 3 does not exist; 1 and 2 need a key identifier and a key.
        for scheme in 1..=3 {
            config.protection_scheme = scheme;
            assert!(matches!(
                validate_ue_config(&config),
                Err(ConfigValidationError::InvalidSuci(_))
            ));
        }
        config.protection_scheme = 1;
        config.home_network_public_key_id = 1;
        config.home_network_public_key = vec![9; 32];
        assert_eq!(validate_ue_config(&config), Ok(()));
    }

    fn supi_error(config: &UeConfig) -> String {
        match validate_ue_config(config) {
            Err(ConfigValidationError::InvalidSupi(why)) => why,
            other => panic!("not refused for its SUPI: {other:?}"),
        }
    }

    /// #910: the SUCI is made of `hplmn` and the MSIN of the SUPI.
    #[test]
    fn a_supi_that_is_not_an_imsi_of_the_home_plmn_is_refused_910() {
        let mut config = valid_config();
        for (supi, why) in [
            (None, "missing"),
            (Some(Supi::nai("user@example.com")), "supi_type"),
            (Some(Supi::nai("310410123456789")), "supi_type"),
            (Some(Supi::imsi("")), "7 to 15 digits"),
            (Some(Supi::imsi("310410")), "7 to 15 digits"),
            (Some(Supi::imsi("3104101234567890")), "7 to 15 digits"),
            (Some(Supi::imsi("31041012345678x")), "digits only"),
            (Some(Supi::imsi("imsi-310410123456789")), "digits only"),
            (Some(Supi::imsi("310411123456789")), "begins with 310411"),
        ] {
            config.supi = supi;
            let error = supi_error(&config);
            assert!(
                error.starts_with("supi: ") && error.contains(why),
                "{error}, not {why}"
            );
            assert!(!error.contains("123456789"), "the MSIN is not repeated");
        }
        for supi in ["3104101", "310410123456789"] {
            config.supi = Some(Supi::imsi(supi));
            assert_eq!(validate_ue_config(&config), Ok(()), "{supi}");
        }
        // 001-01 and 001-001 are different networks.
        config.hplmn = Plmn::new(1, 1, true);
        config.supi = Some(Supi::imsi("001010000000001"));
        assert!(supi_error(&config).contains("hplmn is 001001"));
        config.hplmn.long_mnc = false;
        assert_eq!(validate_ue_config(&config), Ok(()));
    }

    #[test]
    fn a_secondary_supi_of_another_plmn_is_refused_910() {
        let mut config = valid_config();
        config.mint_config = Some(MintConfig {
            enabled: true,
            simultaneous_registration: true,
            secondary_supis: vec!["310410000000002".into(), "001010000000003".into()],
            ..Default::default()
        });
        assert!(supi_error(&config).starts_with("mint_config.secondary_supis[1]: "));
        config.mint_config.as_mut().unwrap().secondary_supis.pop();
        assert_eq!(validate_ue_config(&config), Ok(()));

        // #911: every PLMN of the file.
        config.mint_config.as_mut().unwrap().disaster_plmn = Some(Plmn::new(310, 410, false));
        assert!(matches!(
            validate_ue_config(&config),
            Err(ConfigValidationError::InvalidDisasterPlmn(_))
        ));
    }

    #[test]
    fn a_three_digit_mnc_needs_long_mnc_911() {
        let mut config = valid_config();
        config.hplmn.long_mnc = false;
        assert!(matches!(
            validate_ue_config(&config),
            Err(ConfigValidationError::InvalidHplmn(_))
        ));
    }

    #[test]
    fn test_validate_valid_gnb_addresses() {
        let mut config = valid_config();

        // Test various valid addresses
        config.gnb_search_list = vec![
            "127.0.0.1".to_string(),
            "192.168.1.1".to_string(),
            "::1".to_string(),
            "gnb.example.com".to_string(),
            "gnb-1.local".to_string(),
        ];
        assert!(validate_ue_config(&config).is_ok());
    }

    #[test]
    fn test_load_config_from_str() {
        let yaml = r#"
protection_scheme: 0
home_network_public_key_id: 0
home_network_public_key: []
hplmn:
  mcc: 310
  mnc: 410
  long_mnc: true
key: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
op: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
op_type: Opc
amf: [128, 0]
supported_algs:
  nia1: true
  nia2: true
  nia3: true
  nea1: true
  nea2: true
  nea3: true
gnb_search_list:
  - 127.0.0.1
sessions: []
configured_nssai:
  slices: []
"#;
        let config = load_ue_config_from_str(yaml).unwrap();
        assert_eq!(config.hplmn.mcc, 310);
        assert_eq!(config.hplmn.mnc, 410);
        assert_eq!(config.gnb_search_list.len(), 1);
    }

    /// #1088: the setting is for an empty list; with entries it would hide them.
    #[test]
    fn no_default_session_goes_with_an_empty_list_only_1088() {
        let mut config = valid_config();
        config.no_default_session = true;
        config.sessions = Vec::new();
        assert_eq!(validate_ue_config(&config), Ok(()));
        config.sessions = vec![nextgsim_common::config::SessionConfig::default()];
        assert_eq!(
            validate_ue_config(&config),
            Err(ConfigValidationError::SessionsWithoutDefault)
        );
        config.no_default_session = false;
        assert_eq!(validate_ue_config(&config), Ok(()));
    }

    #[test]
    fn test_load_config_from_str_invalid_yaml() {
        let yaml = "invalid: yaml: content: [";
        let result = load_ue_config_from_str(yaml);
        assert!(matches!(result, Err(ConfigError::ParseError(_))));
    }

    #[test]
    fn test_load_config_file_not_found() {
        let result = load_ue_config("/nonexistent/path/config.yaml");
        assert!(matches!(result, Err(ConfigError::IoError(_))));
    }

    #[test]
    fn test_config_error_display() {
        let err = ConfigError::ParseError("test error".to_string());
        assert!(err.to_string().contains("test error"));

        let err = ConfigValidationError::InvalidHplmn("test".to_string());
        assert!(err.to_string().contains("Invalid HPLMN"));
    }

    #[test]
    fn test_validate_boundary_values() {
        let mut config = valid_config();
        for (hplmn, supi) in [
            (Plmn::new(1, 0, false), "001001"),
            (Plmn::new(999, 0, false), "999001"),
            (Plmn::new(310, 999, true), "3109991"),
        ] {
            config.hplmn = hplmn;
            config.supi = Some(Supi::imsi(supi));
            assert_eq!(validate_ue_config(&config), Ok(()), "{supi}");
        }
    }

    /// #1066: a location that is not on the globe stops the start.
    #[test]
    fn a_location_that_is_none_is_refused_1066() {
        let at = |latitude| UeConfig {
            location: Some(nextgsim_common::geo::GeoLocation::new(latitude, 9.0, None)),
            ..valid_config()
        };
        validate_ue_config(&at(48.0)).expect("a location");
        let refused = validate_ue_config(&at(99.0));
        assert!(
            matches!(refused, Err(ConfigValidationError::InvalidLocation(_))),
            "{refused:?}"
        );
    }
}
