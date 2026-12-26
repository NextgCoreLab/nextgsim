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

use super::orchestrator::gprs_timer2_seconds;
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
                delete_registration: false,
                clear_equivalent_plmn: false,
                invalidate_usim: false,
                new_update_status: None,
                re_registration_required: false,
                abnormal: false,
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
            delete_registration: result.delete_registration,
            clear_equivalent_plmn: result.clear_equivalent_plmn,
            invalidate_usim: result.invalidate_usim,
            new_update_status: result.new_update_status,
            re_registration_required,
            abnormal: result.abnormal,
        })
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================
    /// The state changes that the request calls for (TS 24.501 §5.5.2.3.2, §5.5.2.3.4 b)).
    fn process_network_deregistration_cause(
        &self,
        msg: &DeregistrationRequestUeTerminated,
        re_registration_required: bool,
    ) -> CauseProcessingResult {
        // "If the De-registration type IE indicates "re-registration required", then the
        // UE shall ignore the 5GMM cause IE": the registration context stays.
        if re_registration_required {
            return CauseProcessingResult::keeping(MmSubState::DeregisteredNormalService, None);
        }
        let congestion = msg
            .t3346_value
            .is_some_and(|value| gprs_timer2_seconds(value) > 0);
        match msg.mm_cause.as_ref().map(|ie| ie.value) {
            Some(MmCause::Congestion) if !congestion => CauseProcessingResult::abnormal(),
            Some(cause) => self.process_mm_cause(cause),
            None => CauseProcessingResult::abnormal(),
        }
    }

    /// Processes a specific 5GMM cause value.
    ///
    /// #10, #72 (for 3GPP access) and #76 to #79 and #93 (for services that this UE does
    /// not have) are abnormal cases, as every cause that §5.5.2.3.2 does not name.
    fn process_mm_cause(&self, cause: MmCause) -> CauseProcessingResult {
        match cause {
            MmCause::IllegalUe | MmCause::IllegalMe => CauseProcessingResult {
                clear_equivalent_plmn: true,
                invalidate_usim: true,
                ..CauseProcessingResult::not_allowed(MmSubState::DeregisteredNoSupi)
            },
            // The list of equivalent PLMNs is not named here
            MmCause::FiveGsServicesNotAllowed => CauseProcessingResult {
                invalidate_usim: true,
                ..CauseProcessingResult::not_allowed(MmSubState::DeregisteredNoSupi)
            },
            MmCause::PlmnNotAllowed
            | MmCause::RoamingNotAllowedInTa
            | MmCause::TemporarilyNotAuthorizedForSnpn
            | MmCause::PermanentlyNotAuthorizedForSnpn => CauseProcessingResult {
                clear_equivalent_plmn: true,
                ..CauseProcessingResult::not_allowed(MmSubState::DeregisteredPlmnSearch)
            },
            MmCause::TrackingAreaNotAllowed
            | MmCause::NoSuitableCellsInTa
            | MmCause::N1ModeNotAllowed => {
                CauseProcessingResult::not_allowed(MmSubState::DeregisteredLimitedService)
            }
            MmCause::Congestion => CauseProcessingResult::keeping(
                MmSubState::DeregisteredAttemptingRegistration,
                Some(UpdateStatus::NotUpdated),
            ),
            MmCause::NoNetworkSlicesAvailable => CauseProcessingResult::keeping(
                MmSubState::DeregisteredNormalService,
                Some(UpdateStatus::NotUpdated),
            ),
            _ => CauseProcessingResult::abnormal(),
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
    /// Whether to delete the 5G-GUTI, the last visited registered TAI, the TAI list and
    /// the ngKSI with its security context. TS 24.501 names them together (§5.5.2.3.2,
    /// §5.5.2.3.4 b)).
    pub delete_registration: bool,
    /// Whether to clear the equivalent PLMN list
    pub clear_equivalent_plmn: bool,
    /// Whether to invalidate the USIM
    pub invalidate_usim: bool,
    /// New update status (if changed)
    pub new_update_status: Option<UpdateStatus>,
    /// Whether re-registration is required
    pub re_registration_required: bool,
    /// Whether it is the abnormal case of TS 24.501 §5.5.2.3.4 b), which starts T3502
    pub abnormal: bool,
}

/// Internal result of processing a 5GMM cause.
struct CauseProcessingResult {
    new_sub_state: MmSubState,
    delete_registration: bool,
    clear_equivalent_plmn: bool,
    invalidate_usim: bool,
    new_update_status: Option<UpdateStatus>,
    abnormal: bool,
}

impl CauseProcessingResult {
    /// The registration context stays.
    fn keeping(new_sub_state: MmSubState, new_update_status: Option<UpdateStatus>) -> Self {
        Self {
            new_sub_state,
            delete_registration: false,
            clear_equivalent_plmn: false,
            invalidate_usim: false,
            new_update_status,
            abnormal: false,
        }
    }

    /// 5U3 ROAMING NOT ALLOWED, and the registration context deleted.
    fn not_allowed(new_sub_state: MmSubState) -> Self {
        Self {
            delete_registration: true,
            ..Self::keeping(new_sub_state, Some(UpdateStatus::RoamingNotAllowed))
        }
    }

    /// §5.5.2.3.4 b). The UE waits for T3502 on the cell. PLMN-SEARCH is allowed too, but
    /// from there nothing registers the UE when the timer expires (§5.2.2.3.4).
    fn abnormal() -> Self {
        Self {
            delete_registration: true,
            clear_equivalent_plmn: true,
            abnormal: true,
            ..Self::keeping(
                MmSubState::DeregisteredAttemptingRegistration,
                Some(UpdateStatus::NotUpdated),
            )
        }
    }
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

    /// What the UE deletes for each cause (TS 24.501 §5.5.2.3.2, §5.5.2.3.4 b), #1036).
    #[test]
    fn the_registration_goes_only_with_the_causes_that_name_it_1036() {
        use MmSubState::{
            DeregisteredAttemptingRegistration as Attempting,
            DeregisteredLimitedService as Limited, DeregisteredNoSupi as NoSupi,
            DeregisteredNormalService as Normal, DeregisteredPlmnSearch as Search,
        };
        const T3346_60_S: Option<u8> = Some(0x21);
        // Cause, T3346 value; substate, registration deleted, equivalent PLMNs deleted, abnormal
        let cases = [
            (None, None, Attempting, true, true, true),
            (Some(MmCause::IllegalUe), None, NoSupi, true, true, false),
            (Some(MmCause::IllegalMe), None, NoSupi, true, true, false),
            (
                Some(MmCause::FiveGsServicesNotAllowed),
                None,
                NoSupi,
                true,
                false,
                false,
            ),
            (
                Some(MmCause::ImplicitlyDeregistered),
                None,
                Attempting,
                true,
                true,
                true,
            ),
            (
                Some(MmCause::PlmnNotAllowed),
                None,
                Search,
                true,
                true,
                false,
            ),
            (
                Some(MmCause::TrackingAreaNotAllowed),
                None,
                Limited,
                true,
                false,
                false,
            ),
            (
                Some(MmCause::RoamingNotAllowedInTa),
                None,
                Search,
                true,
                true,
                false,
            ),
            (
                Some(MmCause::NoSuitableCellsInTa),
                None,
                Limited,
                true,
                false,
                false,
            ),
            (
                Some(MmCause::Congestion),
                T3346_60_S,
                Attempting,
                false,
                false,
                false,
            ),
            (
                Some(MmCause::Congestion),
                None,
                Attempting,
                true,
                true,
                true,
            ),
            // Zero, and deactivated
            (
                Some(MmCause::Congestion),
                Some(0x00),
                Attempting,
                true,
                true,
                true,
            ),
            (
                Some(MmCause::Congestion),
                Some(0xE1),
                Attempting,
                true,
                true,
                true,
            ),
            (
                Some(MmCause::N1ModeNotAllowed),
                None,
                Limited,
                true,
                false,
                false,
            ),
            (
                Some(MmCause::NoNetworkSlicesAvailable),
                None,
                Normal,
                false,
                false,
                false,
            ),
            (
                Some(MmCause::Non3gppAccessTo5gcnNotAllowed),
                None,
                Attempting,
                true,
                true,
                true,
            ),
        ];
        for (cause, t3346, substate, registration, plmns, abnormal) in cases {
            for rereg in [
                ReRegistrationRequired::NotRequired,
                ReRegistrationRequired::Required,
            ] {
                let what = format!("{cause:?}, T3346 {t3346:?}, {rereg:?}");
                let mut msg = DeregistrationRequestUeTerminated::new(IeDeRegistrationType::new(
                    DeRegistrationAccessType::ThreeGppAccess,
                    rereg,
                    SwitchOff::NormalDeRegistration,
                ));
                msg.mm_cause = cause.map(Ie5gMmCause::new);
                msg.t3346_value = t3346;
                let result = DeregistrationProcedure::new()
                    .receive_deregistration_request(&msg, RmState::Registered)
                    .unwrap();
                assert!(result.accept.is_some(), "{what}");
                let got = (
                    result.new_sub_state,
                    result.delete_registration,
                    result.clear_equivalent_plmn,
                    result.abnormal,
                );
                if rereg == ReRegistrationRequired::Required {
                    assert_eq!(got, (Some(Normal), false, false, false), "{what}");
                    assert_eq!(result.new_update_status, None, "{what}");
                    assert!(!result.invalidate_usim, "{what}");
                } else {
                    assert_eq!(
                        got,
                        (Some(substate), registration, plmns, abnormal),
                        "{what}"
                    );
                    assert_eq!(result.invalidate_usim, substate == NoSupi, "{what}");
                }
            }
        }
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
