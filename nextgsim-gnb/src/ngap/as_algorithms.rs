//! Which AS algorithms the gNB takes (TS 33.501 §5.11.2, §6.7.3), from the UE Security
//! Capabilities of the AMF (TS 38.413 §9.3.1.86).

use nextgsim_ngap::codec::generated::CauseRadioNetwork;
use nextgsim_ngap::procedures::initial_context_setup::UeSecurityCapabilitiesValue;
use nextgsim_ngap::procedures::ng_setup::RadioNetworkCause;
use nextgsim_rrc::procedures::security_mode::{CipheringAlgorithmType, IntegrityAlgorithmType};

/// "Encryption and/or integrity protection algorithms not supported" (TS 38.413 §9.3.1.2).
pub(super) const NOT_SUPPORTED: RadioNetworkCause = RadioNetworkCause::Other(
    CauseRadioNetwork::ENCRYPTION_AND_OR_INTEGRITY_PROTECTION_ALGORITHMS_NOT_SUPPORTED,
);

/// The algorithms for the AS, each with its identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct AsAlgorithms {
    pub(super) ciphering: (u8, CipheringAlgorithmType),
    pub(super) integrity: (u8, IntegrityAlgorithmType),
}

impl AsAlgorithms {
    const NULL: Self = Self {
        ciphering: (0, CipheringAlgorithmType::Nea0),
        integrity: (0, IntegrityAlgorithmType::Nia0),
    };

    /// Selects from `caps`: 2 (AES), then 1 (SNOW 3G), then 3 (ZUC).
    ///
    /// NIA0 is only for capabilities without any integrity algorithm. The AMF sends them for
    /// an emergency registration without authentication, and for no other UE (TS 33.501
    /// §6.7.3.6); NEA0 goes with it. `None` when the UE is to be rejected: `nia0_enabled` is
    /// off for such a UE, or it has only integrity algorithms that this gNB does not know.
    pub(super) fn select(caps: &UeSecurityCapabilitiesValue, nia0_enabled: bool) -> Option<Self> {
        // The first bit is 128-NEA1 or 128-NIA1.
        let best = |mask: u16| {
            [(2, 0x4000), (1, 0x8000), (3, 0x2000)]
                .into_iter()
                .find_map(|(id, bit)| (mask & bit != 0).then_some(id))
        };
        let integrity = match best(caps.nr_integrity_algorithms) {
            Some(1) => (1, IntegrityAlgorithmType::Nia1),
            Some(2) => (2, IntegrityAlgorithmType::Nia2),
            Some(_) => (3, IntegrityAlgorithmType::Nia3),
            None => {
                let only_null = caps.nr_integrity_algorithms == 0;
                return (only_null && nia0_enabled).then_some(Self::NULL);
            }
        };
        let ciphering = match best(caps.nr_encryption_algorithms) {
            Some(1) => (1, CipheringAlgorithmType::Nea1),
            Some(2) => (2, CipheringAlgorithmType::Nea2),
            Some(_) => (3, CipheringAlgorithmType::Nea3),
            None => Self::NULL.ciphering,
        };
        Some(Self {
            ciphering,
            integrity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select(nea: u16, nia: u16, nia0_enabled: bool) -> Option<(u8, u8)> {
        let caps = UeSecurityCapabilitiesValue {
            nr_encryption_algorithms: nea,
            nr_integrity_algorithms: nia,
            eutra_encryption_algorithms: None,
            eutra_integrity_algorithms: None,
        };
        AsAlgorithms::select(&caps, nia0_enabled).map(|a| (a.ciphering.0, a.integrity.0))
    }

    #[test]
    fn aes_comes_first_then_snow_3g_then_zuc() {
        for nia0_enabled in [true, false] {
            assert_eq!(select(0xE000, 0xE000, nia0_enabled), Some((2, 2)));
            assert_eq!(select(0xA000, 0xA000, nia0_enabled), Some((1, 1)));
            assert_eq!(select(0x2000, 0x2000, nia0_enabled), Some((3, 3)));
        }
    }

    /// #1080: no UE that has an integrity algorithm which the gNB has gets NIA0.
    #[test]
    fn nia0_is_never_for_a_ue_with_another_integrity_algorithm_1080() {
        for nia in (0x2000..=0xE000).step_by(0x2000) {
            for nea in (0..=0xE000).step_by(0x2000) {
                let (ciphering, integrity) = select(nea, nia, true).expect("algorithms");
                assert_ne!(integrity, 0, "NIA {nia:#x}, NEA {nea:#x}");
                assert_eq!(ciphering == 0, nea == 0, "NIA {nia:#x}, NEA {nea:#x}");
            }
        }
    }

    /// #1080, TS 33.501 §6.7.3.6: "only able of selecting" the null algorithms.
    #[test]
    fn capabilities_with_the_null_algorithms_only_give_nia0_and_nea0_1080() {
        assert_eq!(select(0, 0, true), Some((0, 0)));
        assert_eq!(select(0xE000, 0, true), Some((0, 0)));
    }

    /// #1080, TS 33.501 §6.7.3.6: "the gNB shall reject the session".
    #[test]
    fn a_gnb_without_nia0_rejects_a_ue_that_needs_it_1080() {
        assert_eq!(select(0, 0, false), None);
        assert_eq!(select(0xE000, 0, false), None);
    }

    /// #1080: such a UE is not the one of §6.7.3.6, so NIA0 is not for it.
    #[test]
    fn a_ue_with_unknown_integrity_algorithms_only_is_rejected_1080() {
        assert_eq!(select(0xE000, 0x1000, true), None);
        assert_eq!(select(0, 0x0001, true), None);
    }
}
