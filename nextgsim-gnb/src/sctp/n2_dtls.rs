//! `n2_security` of the gNB configuration: DTLS over SCTP on N2 (TS 33.501 §9.2, #896).

use nextgsim_common::config::{GnbConfig, N2SecurityMode, SctpBackendKind};
use nextgsim_sctp::DtlsSettings;

/// What DTLS with the AMF `amf_index` of `amf_configs` needs. `None` if the gNB does not use it.
pub fn n2_dtls_settings(
    config: &GnbConfig,
    amf_index: usize,
) -> Result<Option<DtlsSettings>, String> {
    let n2 = &config.n2_security;
    if n2.mode == N2SecurityMode::Off {
        return Ok(None);
    }
    if config.sctp_backend == SctpBackendKind::Userspace {
        return Err(
            "n2_security.mode: required needs sctp_backend: kernel; the userspace transport has \
             no SCTP-AUTH (RFC 4895), without which DTLS over SCTP does not protect N2"
                .to_string(),
        );
    }
    let file = |path: &Option<std::path::PathBuf>, key: &str| {
        path.clone()
            .ok_or_else(|| format!("n2_security.mode: required needs n2_security.{key}"))
    };
    let amf = config.amf_configs.get(amf_index);
    let own_name = amf.and_then(|amf| amf.certificate_name.as_ref());
    let amf_name = own_name.or(n2.amf_name.as_ref()).ok_or_else(|| {
        format!(
            "n2_security.mode: required needs the name in the certificate of AMF {amf_index}: \
             n2_security.amf_name, or certificate_name of the AMF"
        )
    })?;
    Ok(Some(DtlsSettings {
        certificate: file(&n2.certificate, "certificate")?,
        private_key: file(&n2.private_key, "private_key")?,
        ca: file(&n2.ca, "ca")?,
        amf_name: amf_name.clone(),
    }))
}

/// Whether DTLS works on this host with what the configuration names, for each AMF. The start
/// ends here if it does not.
pub fn check_n2_dtls(config: &GnbConfig) -> Result<(), String> {
    for amf in 0..config.amf_configs.len() {
        if let Some(settings) = n2_dtls_settings(config, amf)? {
            settings.check().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::config::AmfConfig;

    fn config(n2_security: &str) -> GnbConfig {
        GnbConfig {
            amf_configs: vec![
                AmfConfig::new("192.0.2.1", 38412),
                AmfConfig {
                    certificate_name: Some("amf-2.example".into()),
                    ..AmfConfig::new("192.0.2.2", 38412)
                },
            ],
            sctp_backend: SctpBackendKind::Kernel,
            n2_security: serde_yaml::from_str(n2_security).unwrap(),
            ..Default::default()
        }
    }

    const WHOLE: &str =
        "{mode: required, certificate: /c, private_key: /k, ca: /ca, amf_name: amf.example}";

    #[test]
    fn each_amf_has_its_name_896() {
        let config = config(WHOLE);
        let settings = |amf| n2_dtls_settings(&config, amf).unwrap().unwrap();
        assert_eq!(settings(0).amf_name, "amf.example");
        assert_eq!(settings(1).amf_name, "amf-2.example");
        assert_eq!(settings(0).certificate.to_str(), Some("/c"));
        assert_eq!(settings(0).private_key.to_str(), Some("/k"));
        assert_eq!(settings(0).ca.to_str(), Some("/ca"));
    }

    #[test]
    fn without_dtls_nothing_is_needed_896() {
        for off in ["{}", "{external_protection: true}", "{mode: off, ca: /ca}"] {
            assert_eq!(n2_dtls_settings(&config(off), 0), Ok(None));
            assert_eq!(check_n2_dtls(&config(off)), Ok(()));
        }
    }

    /// The gNB does not go on without what it was told to use.
    #[test]
    fn a_missing_setting_is_named_896() {
        for (key, value) in [
            ("certificate", "certificate: /c, "),
            ("private_key", "private_key: /k, "),
            ("ca", " ca: /ca,"),
            ("amf_name", ", amf_name: amf.example"),
        ] {
            let less = WHOLE.replace(value, "");
            assert_ne!(less, WHOLE);
            let error = check_n2_dtls(&config(&less)).unwrap_err();
            assert!(error.contains(&format!("n2_security.{key}")), "{error}");
        }
        let mut userspace = config(WHOLE);
        userspace.sctp_backend = SctpBackendKind::Userspace;
        let error = check_n2_dtls(&userspace).unwrap_err();
        assert!(error.contains("sctp_backend: kernel"), "{error}");
    }

    #[cfg(not(all(target_os = "linux", feature = "kernel-sctp")))]
    #[test]
    fn a_build_without_kernel_sctp_refuses_dtls_896() {
        let error = check_n2_dtls(&config(WHOLE)).unwrap_err();
        assert!(error.contains("--features kernel-sctp"), "{error}");
    }
}
