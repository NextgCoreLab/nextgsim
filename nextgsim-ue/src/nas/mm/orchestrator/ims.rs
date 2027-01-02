//! Voice over IMS in the 5GMM layer (nextgcore #3866): the UE says that it is capable of voice, and
//! keeps whether the network supports it.

use super::*;
use nextgsim_nas::messages::mm::USAGE_SETTING_DATA_CENTRIC;

#[derive(Debug, Default)]
pub(super) struct Ims {
    enabled: bool,
    /// "IMS voice over PS session supported over 3GPP access" in the last REGISTRATION ACCEPT
    voice: bool,
}

impl Ims {
    pub(super) fn new(config: &UeConfig) -> Self {
        Self {
            enabled: config.ims.enabled,
            voice: false,
        }
    }

    /// A UE that supports IMS voice has to send its usage setting (TS 24.501 §8.2.6.14). It is
    /// "data centric", as this UE does not leave 5GS to find voice elsewhere (§4.3.2).
    pub(super) fn ask(&self, request: &mut RegistrationRequest) {
        if self.enabled {
            request.usage_setting = Some(USAGE_SETTING_DATA_CENTRIC);
        }
    }

    /// Bit 1 of octet 3 of the 5GS network feature support (§9.11.3.5). Without the IE all bits
    /// are zero (§8.2.7.8).
    pub(super) fn take_over(&mut self, accept: &RegistrationAccept) {
        let support = accept.network_feature_support.as_deref();
        self.voice = support
            .and_then(<[u8]>::first)
            .is_some_and(|octet| octet & 0x01 != 0);
    }
}

impl MmOrchestrator {
    /// Whether the UE is registered in a network that supports voice over IMS, or `None` with IMS
    /// off in the configuration.
    pub fn ims_voice(&self) -> Option<bool> {
        let supported = self.ims.voice && self.state.is_registered();
        self.ims.enabled.then_some(supported)
    }
}

#[cfg(test)]
mod tests;
