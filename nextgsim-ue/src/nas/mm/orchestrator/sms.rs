//! SMS over NAS in the 5GMM layer (TS 24.501 §5.4.4.3, §5.4.5.2, §5.4.5.3, §5.5.1, nextgcore
//! #3865): the UE asks for it in each registration, keeps the answer until the network changes it,
//! and carries the containers.

use super::*;
use crate::nas::sms::SmsEndpoint;
use nextgsim_nas::ies::ie1::SmsAvailabilityIndication;
use nextgsim_nas::messages::mm::{SmsOverNasAllowed, UlNasTransport, UPDATE_TYPE_SMS_REQUESTED};

#[derive(Debug, Default)]
pub(super) struct Sms {
    /// `None` without SMS in the configuration
    endpoint: Option<SmsEndpoint>,
    /// The answer of the last REGISTRATION ACCEPT, unless the network took SMS away since
    allowed: bool,
}

impl Sms {
    pub(super) fn new(config: &UeConfig) -> Self {
        Self {
            endpoint: SmsEndpoint::new(&config.sms, rand::random()),
            allowed: false,
        }
    }

    /// Ask for SMS, in every registration: the AMF takes a request without the 5GS update type
    /// for one without SMS (§5.5.1.3.4). Not for emergency services only.
    pub(super) fn ask(&self, request: &mut RegistrationRequest) {
        let emergency = RegistrationType::EmergencyRegistration;
        if self.endpoint.is_some() && request.registration_type.registration_type != emergency {
            request.update_type = Some(UPDATE_TYPE_SMS_REQUESTED);
        }
    }

    pub(super) fn take_over(&mut self, accept: &RegistrationAccept) {
        self.set_allowed(accept.registration_result.sms_allowed == SmsOverNasAllowed::Allowed);
    }

    /// The SMS indication of a CONFIGURATION UPDATE COMMAND (§5.4.4.3). "Available" allows nothing
    /// yet: the UE has to ask in a registration, see [`MmOrchestrator::registers_for_sms`].
    pub(super) fn indicated(&mut self, availability: SmsAvailabilityIndication) {
        if availability == SmsAvailabilityIndication::NotAvailable {
            self.set_allowed(false);
        }
    }

    fn set_allowed(&mut self, allowed: bool) {
        self.allowed = allowed;
        if let Some(endpoint) = &mut self.endpoint {
            let not = if self.allowed { "" } else { "not " };
            info!("SMS over NAS {not}allowed");
            if !self.allowed {
                endpoint.not_allowed();
            }
        }
    }
}

impl MmOrchestrator {
    /// The short messages of this UE, or `None` without SMS in the configuration.
    pub fn sms(&self) -> Option<&SmsEndpoint> {
        self.sms.endpoint.as_ref()
    }

    pub fn sms_mut(&mut self) -> Option<&mut SmsEndpoint> {
        self.sms.endpoint.as_mut()
    }

    /// Whether the UE is registered with "SMS over NAS allowed".
    pub fn sms_allowed(&self) -> bool {
        self.sms.allowed && self.sms.endpoint.is_some() && self.state.is_registered()
    }

    /// Whether the UE asks for SMS with a registration for mobility after the CONFIGURATION UPDATE
    /// COMMAND `result`: the network has SMS again, and the UE uses it and does not have it
    /// (TS 24.501 §5.4.4.3, §5.5.1.3.2 l)).
    #[must_use]
    pub fn registers_for_sms(&self, result: &ConfigUpdateResult) -> bool {
        result.sms_availability == Some(SmsAvailabilityIndication::Available)
            && self.sms.endpoint.is_some()
            && self.state.is_registered()
            && !self.registered_for_emergency
            && !self.sms.allowed
    }

    /// An SMS container of a DL NAS TRANSPORT. With a 5GMM cause it is one of the UE that the
    /// AMF could not forward (§5.4.5.3.3). Returns what goes up.
    pub fn handle_sms_container(
        &mut self,
        container: &[u8],
        mm_cause: Option<u8>,
    ) -> Vec<MmOutput> {
        let containers = match (self.sms_mut(), mm_cause) {
            (None, _) => Vec::new(),
            (Some(sms), Some(cause)) => {
                sms.not_forwarded(container, cause);
                Vec::new()
            }
            (Some(sms), None) => sms.handle(container),
        };
        self.sms_uplink(containers)
    }

    /// The UL NAS TRANSPORTs that carry `containers`, protected.
    pub(in crate::nas) fn sms_uplink(&mut self, containers: Vec<Vec<u8>>) -> Vec<MmOutput> {
        containers
            .into_iter()
            .map(|container| {
                let mut plain = Vec::new();
                UlNasTransport::new(PayloadContainerType::Sms, container).encode(&mut plain);
                MmOutput::SendNasPdu(self.protect_if_active(plain))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
