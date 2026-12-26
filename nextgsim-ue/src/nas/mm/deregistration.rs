//! Network-initiated de-registration (TS 24.501 §5.5.2.3), receive side
//!
//! [`DeregistrationProcedure`] maps a DEREGISTRATION REQUEST (UE terminated)
//! to the DEREGISTRATION ACCEPT and the context changes its re-registration
//! indication and 5GMM cause call for. The MM orchestrator applies them, and
//! decides the collision with a de-registration of the UE's own
//! (§5.5.2.2.6 d), #621).
//!
//! The UE-initiated procedure (§5.5.2.2) is the orchestrator's alone:
//! `MmOrchestrator::start_deregistration_for`, its T3521 and the
//! DEREGISTRATION ACCEPT. The UE-initiated API this module used to carry
//! (`initiate_deregistration`, `receive_deregistration_accept`,
//! `handle_t3521_expiry`, its own T3521) had no caller and disagreed with
//! the orchestrator, ending a USIM removal in NORMAL-SERVICE: removed (#689).
//!
//! # Reference
//!
//! Based on UERANSIM's `src/ue/nas/mm/dereg.cpp` implementation.

use thiserror::Error;

use nextgsim_nas::ies::ie1::{DeRegistrationAccessType, ReRegistrationRequired};
use nextgsim_nas::messages::mm::{
    DeregistrationAcceptUeTerminated, DeregistrationRequestUeTerminated,
};
// Use the MmCause from messages::mm (re-exported at crate root)
// to match the types used in DeregistrationRequestUeTerminated
use nextgsim_nas::MmCause;

use super::state::{MmSubState, RmState, UpdateStatus};

// ============================================================================
// Deregistration Cause
// ============================================================================

/// Cause for UE-initiated deregistration.
///
/// Based on UERANSIM's `EDeregCause` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeregistrationCause {
    /// Normal de-registration (explicit user request)
    ExplicitDeregistration,
    /// UE is switching off
    SwitchOff,
    /// USIM removal
    UsimRemoval,
    /// Disable 5G
    Disable5g,
}

impl std::fmt::Display for DeregistrationCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeregistrationCause::ExplicitDeregistration => write!(f, "explicit-deregistration"),
            DeregistrationCause::SwitchOff => write!(f, "switch-off"),
            DeregistrationCause::UsimRemoval => write!(f, "usim-removal"),
            DeregistrationCause::Disable5g => write!(f, "disable-5g"),
        }
    }
}

// ============================================================================
// Deregistration Error
// ============================================================================

/// Error type for deregistration procedure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DeregistrationProcedureError {
    /// UE is not in RM-REGISTERED state
    #[error("UE is not registered (current state: {0})")]
    NotRegistered(RmState),
}

// ============================================================================
// Deregistration Procedure Handler
// ============================================================================

/// Handles a network-initiated DEREGISTRATION REQUEST for the UE.
///
/// It holds no state: the orchestrator builds one per message (#621, #689).
#[derive(Debug, Default)]
pub struct DeregistrationProcedure;

impl DeregistrationProcedure {
    /// Creates a new deregistration procedure handler.
    pub fn new() -> Self {
        Self
    }
    // ========================================================================
    // Network-Initiated Deregistration
    // ========================================================================

    /// Handles reception of Deregistration Request (UE terminated / network-initiated).
    ///
    /// The collision with a de-registration of the UE's own (TS 24.501
    /// §5.5.2.2.6 d)) is not decided here: the MM orchestrator owns it, as it
    /// knows whether its own procedure is in progress and whether that one was
    /// "switch off". It builds a procedure per message, so this one holds no
    /// request of its own to compare with (#621).
    ///
    /// # Arguments
    /// * `msg` - The received Deregistration Request message
    /// * `rm_state` - Current RM state
    ///
    /// # Returns
    /// * `Ok(result)` - The result containing response and state changes
    /// * `Err(error)` - If the message cannot be processed
    pub fn receive_deregistration_request(
        &self,
        msg: &DeregistrationRequestUeTerminated,
        rm_state: RmState,
    ) -> Result<NetworkDeregistrationResult, DeregistrationProcedureError> {
        // Check if UE is registered
        if rm_state != RmState::Registered {
            return Err(DeregistrationProcedureError::NotRegistered(rm_state));
        }

        // Check access type
        if msg.deregistration_type.access_type == DeRegistrationAccessType::NonThreeGppAccess {
            return Ok(NetworkDeregistrationResult {
                accept: None, // Don't send accept, send MM status instead
                new_sub_state: None,
                clear_guti: false,
                clear_tai_list: false,
                clear_equivalent_plmn: false,
                invalidate_usim: false,
                new_update_status: None,
                re_registration_required: false,
            });
        }

        let re_registration_required =
            msg.deregistration_type.re_registration_required == ReRegistrationRequired::Required;

        // Build the accept message
        let accept = DeregistrationAcceptUeTerminated::new();

        // Process based on cause and re-registration requirement
        let result = self.process_network_deregistration_cause(msg, re_registration_required);

        Ok(NetworkDeregistrationResult {
            accept: Some(accept),
            new_sub_state: Some(result.new_sub_state),
            clear_guti: result.clear_guti,
            clear_tai_list: result.clear_tai_list,
            clear_equivalent_plmn: result.clear_equivalent_plmn,
            invalidate_usim: result.invalidate_usim,
            new_update_status: result.new_update_status,
            re_registration_required,
        })
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================
    /// Processes the network deregistration cause and determines state changes.
    fn process_network_deregistration_cause(
        &self,
        msg: &DeregistrationRequestUeTerminated,
        re_registration_required: bool,
    ) -> CauseProcessingResult {
        // If re-registration is required, ignore the cause
        if re_registration_required {
            return CauseProcessingResult {
                new_sub_state: MmSubState::DeregisteredNormalService,
                clear_guti: false,
                clear_tai_list: false,
                clear_equivalent_plmn: false,
                invalidate_usim: false,
                new_update_status: None,
            };
        }

        // Process based on 5GMM cause if present
        if let Some(ref cause_ie) = msg.mm_cause {
            return self.process_mm_cause(cause_ie.value);
        }

        // No cause and no re-registration required - abnormal case
        // Handle as per 5.5.2.3.4 item b)
        CauseProcessingResult {
            new_sub_state: MmSubState::DeregisteredPlmnSearch,
            clear_guti: true,
            clear_tai_list: true,
            clear_equivalent_plmn: true,
            invalidate_usim: false,
            new_update_status: Some(UpdateStatus::NotUpdated),
        }
    }

    /// Processes a specific 5GMM cause value.
    fn process_mm_cause(&self, cause: MmCause) -> CauseProcessingResult {
        match cause {
            MmCause::IllegalUe | MmCause::IllegalMe | MmCause::FiveGsServicesNotAllowed => {
                CauseProcessingResult {
                    new_sub_state: MmSubState::DeregisteredNormalService,
                    clear_guti: true,
                    clear_tai_list: true,
                    clear_equivalent_plmn: true,
                    invalidate_usim: true,
                    new_update_status: Some(UpdateStatus::RoamingNotAllowed),
                }
            }
            MmCause::PlmnNotAllowed
            | MmCause::RoamingNotAllowedInTa
            | MmCause::TemporarilyNotAuthorizedForSnpn
            | MmCause::PermanentlyNotAuthorizedForSnpn => CauseProcessingResult {
                new_sub_state: MmSubState::DeregisteredPlmnSearch,
                clear_guti: true,
                clear_tai_list: true,
                clear_equivalent_plmn: true,
                invalidate_usim: false,
                new_update_status: Some(UpdateStatus::RoamingNotAllowed),
            },
            MmCause::TrackingAreaNotAllowed | MmCause::NoSuitableCellsInTa => {
                CauseProcessingResult {
                    new_sub_state: MmSubState::DeregisteredLimitedService,
                    clear_guti: true,
                    clear_tai_list: true,
                    clear_equivalent_plmn: false,
                    invalidate_usim: false,
                    new_update_status: Some(UpdateStatus::RoamingNotAllowed),
                }
            }
            MmCause::N1ModeNotAllowed => CauseProcessingResult {
                new_sub_state: MmSubState::Null,
                clear_guti: true,
                clear_tai_list: true,
                clear_equivalent_plmn: false,
                invalidate_usim: false,
                new_update_status: Some(UpdateStatus::RoamingNotAllowed),
            },
            MmCause::Congestion => CauseProcessingResult {
                new_sub_state: MmSubState::DeregisteredAttemptingRegistration,
                clear_guti: false,
                clear_tai_list: false,
                clear_equivalent_plmn: false,
                invalidate_usim: false,
                new_update_status: Some(UpdateStatus::NotUpdated),
            },
            MmCause::ImplicitlyDeregistered => CauseProcessingResult {
                new_sub_state: MmSubState::DeregisteredNormalService,
                clear_guti: false,
                clear_tai_list: false,
                clear_equivalent_plmn: false,
                invalidate_usim: false,
                new_update_status: None,
            },
            // Other causes - handle as abnormal case
            _ => CauseProcessingResult {
                new_sub_state: MmSubState::DeregisteredPlmnSearch,
                clear_guti: true,
                clear_tai_list: true,
                clear_equivalent_plmn: true,
                invalidate_usim: false,
                new_update_status: Some(UpdateStatus::NotUpdated),
            },
        }
    }
}

// ============================================================================
// Result Types
// ============================================================================

/// Result of processing a network-initiated deregistration request.
#[derive(Debug, Clone)]
pub struct NetworkDeregistrationResult {
    /// Deregistration Accept message to send (None if should send MM Status instead)
    pub accept: Option<DeregistrationAcceptUeTerminated>,
    /// New MM sub-state to transition to
    pub new_sub_state: Option<MmSubState>,
    /// Whether to clear the stored 5G-GUTI
    pub clear_guti: bool,
    /// Whether to clear the TAI list
    pub clear_tai_list: bool,
    /// Whether to clear the equivalent PLMN list
    pub clear_equivalent_plmn: bool,
    /// Whether to invalidate the USIM
    pub invalidate_usim: bool,
    /// New update status (if changed)
    pub new_update_status: Option<UpdateStatus>,
    /// Whether re-registration is required
    pub re_registration_required: bool,
}

/// Internal result of processing a 5GMM cause.
struct CauseProcessingResult {
    new_sub_state: MmSubState,
    clear_guti: bool,
    clear_tai_list: bool,
    clear_equivalent_plmn: bool,
    invalidate_usim: bool,
    new_update_status: Option<UpdateStatus>,
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_nas::ies::ie1::{IeDeRegistrationType, SwitchOff};
    use nextgsim_nas::Ie5gMmCause;

    #[test]
    fn test_deregistration_cause_display() {
        assert_eq!(
            format!("{}", DeregistrationCause::ExplicitDeregistration),
            "explicit-deregistration"
        );
        assert_eq!(format!("{}", DeregistrationCause::SwitchOff), "switch-off");
        assert_eq!(
            format!("{}", DeregistrationCause::UsimRemoval),
            "usim-removal"
        );
        assert_eq!(format!("{}", DeregistrationCause::Disable5g), "disable-5g");
    }

    #[test]
    fn test_receive_network_deregistration() {
        let proc = DeregistrationProcedure::new();

        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::NotRequired,
            SwitchOff::NormalDeRegistration,
        );
        let mut msg = DeregistrationRequestUeTerminated::new(dereg_type);
        msg.mm_cause = Some(Ie5gMmCause::new(MmCause::ImplicitlyDeregistered));

        let result = proc.receive_deregistration_request(&msg, RmState::Registered);

        assert!(result.is_ok());
        let result = result.unwrap();
        assert!(result.accept.is_some());
        assert_eq!(
            result.new_sub_state,
            Some(MmSubState::DeregisteredNormalService)
        );
        assert!(!result.re_registration_required);
    }

    #[test]
    fn test_receive_network_deregistration_re_registration_required() {
        let proc = DeregistrationProcedure::new();

        let dereg_type = IeDeRegistrationType::new(
            DeRegistrationAccessType::ThreeGppAccess,
            ReRegistrationRequired::Required,
            SwitchOff::NormalDeRegistration,
        );
        let msg = DeregistrationRequestUeTerminated::new(dereg_type);

        let result = proc.receive_deregistration_request(&msg, RmState::Registered);

        assert!(result.is_ok());
        let result = result.unwrap();
        assert!(result.accept.is_some());
        assert!(result.re_registration_required);
    }
}
