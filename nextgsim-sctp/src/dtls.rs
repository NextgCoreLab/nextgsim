//! What a gNB needs for DTLS over SCTP on N2 (RFC 6083, TS 33.501 §9.2, #896).

use std::path::PathBuf;

use crate::association::Result;

/// The files of the gNB and the name of the AMF. They are read for each association, so a
/// renewed certificate is used from the next one on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DtlsSettings {
    /// The gNB's certificate with its chain, PEM.
    pub certificate: PathBuf,
    /// Its key, PEM (PKCS#8).
    pub private_key: PathBuf,
    /// The CA certificates that the AMF's certificate may come from, PEM.
    pub ca: PathBuf,
    /// The DNS name that the AMF's certificate must have. It also goes out as SNI.
    pub amf_name: String,
}

#[cfg(not(all(target_os = "linux", feature = "kernel-sctp")))]
impl DtlsSettings {
    /// Whether DTLS works with these settings on this host.
    pub fn check(&self) -> Result<()> {
        Err(crate::association::SctpError::InvalidState(
            "DTLS needs kernel SCTP: a Linux build with --features kernel-sctp".to_string(),
        ))
    }
}

#[cfg(all(target_os = "linux", feature = "kernel-sctp"))]
impl DtlsSettings {
    /// Whether DTLS works with these settings on this host: the files fit together, the
    /// certificate is valid now, and the kernel has SCTP-AUTH.
    pub fn check(&self) -> Result<()> {
        self.client_config()?;
        crate::kernel_dtls::auth_socket(std::net::Ipv4Addr::LOCALHOST.into()).map(|_| ())
    }

    pub(crate) fn client_config(&self) -> Result<nextgcore_sctp::dtls::ClientConfig> {
        use crate::association::SctpError;
        let read = |path: &PathBuf| {
            std::fs::read(path)
                .map_err(|e| SctpError::InvalidState(format!("{}: {e}", path.display())))
        };
        let certificate = read(&self.certificate)?;
        let mut private_key = read(&self.private_key)?;
        let ca = read(&self.ca)?;
        let now = std::time::SystemTime::now();
        let config =
            nextgcore_sctp::dtls::Credentials::from_pem(&certificate, &private_key, &ca, now)
                .and_then(|credentials| credentials.client(&self.amf_name));
        zeroize::Zeroize::zeroize(&mut private_key);
        config.map_err(|e| {
            SctpError::InvalidState(format!("DTLS with {}: {e}", self.certificate.display()))
        })
    }
}
