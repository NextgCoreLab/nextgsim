//! RRC Resume Procedure (UE Side)
//!
//! This module implements the UE-side RRC Resume procedure as defined in
//! 3GPP TS 38.331 Section 5.3.13.
//!
//! # Overview
//!
//! The RRC Resume procedure allows a UE in `RRC_INACTIVE` state to quickly
//! resume its RRC connection without full re-establishment. The UE maintains
//! its AS (Access Stratum) context while in INACTIVE state.
//!
//! # Trigger Conditions
//!
//! The UE initiates RRC Resume when:
//! 1. MO (mobile-originated) data or signalling needs to be sent
//! 2. A paging message is received targeting the UE
//! 3. The UE needs to perform an RNA (RAN Notification Area) update
//!
//! # Procedure Flow
//!
//! ```text
//! UE (RRC_INACTIVE)                         gNB
//!  |-- RRCResumeRequest ------------------->|
//!  |<-- RRCResume (or RRCSetup fallback) ---|
//!  |-- RRCResumeComplete ------------------>|
//! ```
//!
//! # Timer T319
//!
//! - Started when `RRCResumeRequest` is sent
//! - Stopped when `RRCResume` or `RRCSetup` is received
//! - On expiry: UE goes back to RRC_IDLE (no fallback — full re-establishment needed)
//!
//! # Reference
//!
//! - 3GPP TS 38.331 Section 5.3.13
//! - UERANSIM `src/ue/rrc/` inactive state handling

use std::time::{Duration, Instant};

use super::security::{compute_resume_mac_i, AsSecurityContext, ShortMacError};
use super::state::{RrcState, RrcStateMachine, RrcStateTransition};

// ============================================================================
// Constants
// ============================================================================

/// T319: RRC Resume supervision timer (ms), the PRE-SIB1 default.
///
/// The serving cell decides the operative value and broadcasts it in
/// `ue-TimersAndConstants` (TS 38.331 §7.1.1); see
/// [`ResumeProcedure::apply_broadcast_t319`]. This constant is what the procedure guards
/// with until a SIB1 for the serving cell has been read.
pub const T319_DEFAULT_MS: u64 = 1000;

// ============================================================================
// Resume Cause
// ============================================================================

/// Reason for initiating the RRC Resume procedure.
///
/// Maps directly to the `ResumeCause` IE in the `RRCResumeRequest` message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeCause {
    /// Emergency call or service
    Emergency,
    /// High-priority access
    HighPriorityAccess,
    /// Mobile-terminated access (paging response)
    MtAccess,
    /// Mobile-originated signalling
    MoSignalling,
    /// Mobile-originated data
    MoData,
    /// Mobile-originated voice call
    MoVoiceCall,
    /// Mobile-originated video call
    MoVideoCall,
    /// Mobile-originated SMS
    MoSms,
    /// RAN Notification Area (RNA) update
    RnaUpdate,
    /// MPS (Mission-Critical Push-to-talk Service) priority access
    MpsPriorityAccess,
    /// MCS (Mission-Critical Services) priority access
    McsPriorityAccess,
}

impl ResumeCause {
    /// Whether the upper layers triggered a resume with this cause, rather than
    /// the AS (TS 38.331 §5.3.13.2): RAN paging (mt-Access) and an RNA update are
    /// the AS's own triggers. Only a resume the upper layers asked for is
    /// reported to them when it fails (§5.3.15.2), and only that one is subject
    /// to T302 (nextgsim#738).
    pub fn is_triggered_by_upper_layers(self) -> bool {
        !matches!(self, Self::MtAccess | Self::RnaUpdate)
    }
}

impl std::fmt::Display for ResumeCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Emergency => write!(f, "emergency"),
            Self::HighPriorityAccess => write!(f, "high-priority-access"),
            Self::MtAccess => write!(f, "mt-access"),
            Self::MoSignalling => write!(f, "mo-signalling"),
            Self::MoData => write!(f, "mo-data"),
            Self::MoVoiceCall => write!(f, "mo-voice-call"),
            Self::MoVideoCall => write!(f, "mo-video-call"),
            Self::MoSms => write!(f, "mo-sms"),
            Self::RnaUpdate => write!(f, "rna-update"),
            Self::MpsPriorityAccess => write!(f, "mps-priority-access"),
            Self::McsPriorityAccess => write!(f, "mcs-priority-access"),
        }
    }
}

// ============================================================================
// Resume Procedure State
// ============================================================================

/// State of the RRC Resume procedure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResumeProcedureState {
    /// No resume in progress
    #[default]
    Idle,
    /// Request sent, waiting for network response (T319 running)
    WaitingForResponse,
    /// Resume accepted — sending RRCResumeComplete
    Completing,
    /// Resume complete — in RRC_CONNECTED
    Complete,
    /// Resume failed (T319 expired or network rejected)
    Failed,
}

// ============================================================================
// Error Type
// ============================================================================

/// Errors for the RRC Resume procedure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResumeError {
    /// UE is not in RRC_INACTIVE state
    #[error("Cannot resume: UE is in state {0:?}, expected RRC_INACTIVE")]
    NotInactive(RrcState),
    /// Resume already in progress
    #[error("RRC Resume already in progress")]
    AlreadyInProgress,
    /// Procedure not in the expected state
    #[error("Procedure in unexpected state: {0:?}")]
    InvalidProcedureState(ResumeProcedureState),
    /// No resume identity available (short I-RNTI)
    #[error("No resume identity (I-RNTI) available")]
    NoResumeIdentity,
    /// resumeMAC-I derivation from the AS security context failed
    #[error("resumeMAC-I derivation failed: {0}")]
    MacComputation(String),
}

impl From<ShortMacError> for ResumeError {
    fn from(e: ShortMacError) -> Self {
        ResumeError::MacComputation(e.to_string())
    }
}

// ============================================================================
// Parameter Structs
// ============================================================================

/// Resume identity assigned by the network in the suspend configuration
/// (TS 38.331 §6.3.2 SuspendConfig: fullI-RNTI and shortI-RNTI).
///
/// `RRCResumeRequest` (UL-CCCH) carries the 24-bit short form;
/// `RRCResumeRequest1` (UL-CCCH1) carries the full 40-bit I-RNTI and is used
/// when SIB1 signals `useFullResumeID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeIdentity {
    /// Short I-RNTI (24 bits)
    Short(u32),
    /// Full I-RNTI (40 bits)
    Full(u64),
}

impl ResumeIdentity {
    /// Returns true when the identity fits its declared bit width
    pub fn is_valid(&self) -> bool {
        match self {
            ResumeIdentity::Short(v) => *v <= 0x00FF_FFFF,
            ResumeIdentity::Full(v) => *v <= 0xFF_FFFF_FFFF,
        }
    }
}

/// Parameters for building an `RRCResumeRequest` / `RRCResumeRequest1`.
#[derive(Debug, Clone)]
pub struct ResumeRequestParams {
    /// I-RNTI identifying the UE in INACTIVE (short 24-bit or full 40-bit)
    pub resume_identity: ResumeIdentity,
    /// resumeMAC-I (16 bits), derived from the AS security context by
    /// [`ResumeProcedure::initiate`] (TS 38.331 §5.3.13.3)
    pub resume_mac_i: u16,
    /// Cause for resuming
    pub cause: ResumeCause,
}

/// Parameters for building an `RRCResumeComplete`.
#[derive(Debug, Clone)]
pub struct ResumeCompleteParams {
    /// RRC Transaction Identifier from the received `RRCResume`
    pub rrc_transaction_id: u8,
    /// Optional dedicated NAS message to include (piggyback)
    pub dedicated_nas_message: Option<Vec<u8>>,
    /// Optional selected PLMN identity
    pub selected_plmn_identity: Option<u8>,
}

// ============================================================================
// Resume Procedure Manager
// ============================================================================

/// UE-side RRC Resume Procedure Manager.
///
/// Manages the full resume flow from INACTIVE → CONNECTED:
/// 1. Building and sending `RRCResumeRequest`
/// 2. Waiting for network response (T319)
/// 3. Processing `RRCResume` or `RRCSetup` fallback
/// 4. Sending `RRCResumeComplete`
#[derive(Debug)]
pub struct ResumeProcedure {
    /// Current state of the procedure
    state: ResumeProcedureState,
    /// Stored resume request params (for reference)
    last_request: Option<ResumeRequestParams>,
    /// T319 deadline
    t319_deadline: Option<Instant>,
    /// T319 duration in force (ms): the serving cell's broadcast value once one has been
    /// read, [`T319_DEFAULT_MS`] before that.
    t319_duration_ms: u64,
}

impl Default for ResumeProcedure {
    fn default() -> Self {
        Self::new()
    }
}

impl ResumeProcedure {
    /// Creates a new Resume procedure manager.
    pub fn new() -> Self {
        Self {
            state: ResumeProcedureState::Idle,
            last_request: None,
            t319_deadline: None,
            t319_duration_ms: T319_DEFAULT_MS,
        }
    }

    /// Applies the T319 value the serving cell broadcast in `ue-TimersAndConstants`
    /// (TS 38.331 §7.1.1).
    ///
    /// The cell decides it and SIB1 has always carried it; before #176 the UE read its
    /// own [`T319_DEFAULT_MS`] instead, and the two agreed only because both sides
    /// happened to pick 1000 ms.
    ///
    /// Deliberately NOT reset by [`Self::reset`]: this describes the CELL, not the
    /// procedure.
    pub fn apply_broadcast_t319(&mut self, t319_ms: u64) {
        self.t319_duration_ms = t319_ms;
    }

    /// The T319 duration currently in force, in milliseconds.
    ///
    /// Exists so a test can assert the BROADCAST value reached the timer; waiting the
    /// timer out would pass identically for the hardcoded default and say nothing about
    /// where the value came from. Not a product knob -- nothing in production reads it.
    pub fn t319_duration_ms(&self) -> u64 {
        self.t319_duration_ms
    }

    /// Time left on the armed T319, or `None` when it is not running.
    ///
    /// [`Self::t319_duration_ms`] alone cannot tell whether [`Self::initiate`] reads the
    /// field or still reads [`T319_DEFAULT_MS`]: a stored value nobody arms from is
    /// exactly the defect #176 exists to fix. This observes the DEADLINE.
    #[cfg(test)]
    pub(crate) fn t319_remaining(&self) -> Option<Duration> {
        self.t319_deadline
            .map(|d| d.saturating_duration_since(Instant::now()))
    }

    /// Returns the current procedure state.
    pub fn state(&self) -> ResumeProcedureState {
        self.state
    }

    /// Returns true if a resume is in progress.
    pub fn is_in_progress(&self) -> bool {
        !matches!(
            self.state,
            ResumeProcedureState::Idle
                | ResumeProcedureState::Complete
                | ResumeProcedureState::Failed
        )
    }

    // ========================================================================
    // Step 1: Initiate (UE transitions from INACTIVE, sends RRCResumeRequest)
    // ========================================================================

    /// Initiates the RRC Resume procedure.
    ///
    /// Per 3GPP TS 38.331 Section 5.3.13.2 / 5.3.13.3:
    /// - UE must be in `RRC_INACTIVE` state
    /// - UE includes its I-RNTI and a resumeMAC-I it derives itself from the
    ///   stored AS security context (the resumeMAC-I is *not* supplied by the
    ///   caller; it is the 16 LSBs of the MAC-I computed over the
    ///   `VarResumeMAC-Input` with KRRCint and COUNT/BEARER/DIRECTION set to
    ///   binary ones).
    ///
    /// # Arguments
    /// * `cause` - Reason for resuming the connection
    /// * `resume_identity` - I-RNTI (short 24-bit or full 40-bit form)
    /// * `sec_ctx` - AS security context of the source PCell (KRRCint, NIA,
    ///   source C-RNTI) used to derive the resumeMAC-I
    /// * `source_pci` - Physical cell identity of the source PCell (0..1007)
    /// * `target_cell_identity` - 36-bit NR Cell Identity of the cell the UE is
    ///   resuming on
    /// * `rrc_sm` - UE RRC state machine (validated, not yet transitioned)
    ///
    /// # Returns
    /// * `Ok(ResumeRequestParams)` - Parameters for building the resume request,
    ///   carrying the derived resumeMAC-I
    /// * `Err(error)` - If cannot initiate or the MAC derivation fails
    pub fn initiate(
        &mut self,
        cause: ResumeCause,
        resume_identity: ResumeIdentity,
        sec_ctx: &AsSecurityContext,
        source_pci: u16,
        target_cell_identity: u64,
        rrc_sm: &RrcStateMachine,
    ) -> Result<ResumeRequestParams, ResumeError> {
        // Must be in INACTIVE
        if !rrc_sm.state().is_inactive() {
            return Err(ResumeError::NotInactive(rrc_sm.state()));
        }

        if self.is_in_progress() {
            return Err(ResumeError::AlreadyInProgress);
        }

        if !resume_identity.is_valid() {
            return Err(ResumeError::NoResumeIdentity);
        }

        // Derive the resumeMAC-I from the AS security context (TS 38.331
        // §5.3.13.3); never trust a caller-supplied value.
        let resume_mac_i = compute_resume_mac_i(sec_ctx, source_pci, target_cell_identity)?;

        tracing::info!(
            "RRC Resume initiated: cause={}, resumeMAC-I={:#06x}",
            cause,
            resume_mac_i
        );

        let params = ResumeRequestParams {
            resume_identity,
            resume_mac_i,
            cause,
        };

        self.last_request = Some(params.clone());
        self.state = ResumeProcedureState::WaitingForResponse;
        self.t319_deadline = Some(Instant::now() + Duration::from_millis(self.t319_duration_ms));

        Ok(params)
    }

    // ========================================================================
    // Step 2a: Receive RRCResume (happy path)
    // ========================================================================

    /// Processes an `RRCResume` message from the network.
    ///
    /// Per 3GPP TS 38.331 Section 5.3.13.3:
    /// - Stop T319
    /// - Apply any new radio bearer / security configuration
    /// - Transition to `RRC_CONNECTED`
    /// - Send `RRCResumeComplete`
    ///
    /// # Arguments
    /// * `rrc_transaction_id` - From the received `RRCResume`
    /// * `dedicated_nas_message` - Optional NAS message to piggyback on Complete
    /// * `rrc_sm` - UE RRC state machine (will transition to CONNECTED)
    ///
    /// # Returns
    /// * `Ok(ResumeCompleteParams)` - Parameters for building `RRCResumeComplete`
    pub fn on_resume_received(
        &mut self,
        rrc_transaction_id: u8,
        dedicated_nas_message: Option<Vec<u8>>,
        rrc_sm: &mut RrcStateMachine,
    ) -> Result<ResumeCompleteParams, ResumeError> {
        if self.state != ResumeProcedureState::WaitingForResponse {
            return Err(ResumeError::InvalidProcedureState(self.state));
        }

        // Stop T319
        self.t319_deadline = None;

        // Transition RRC state to CONNECTED
        let _ = rrc_sm.transition(RrcStateTransition::Resume);

        self.state = ResumeProcedureState::Complete;

        tracing::info!("RRC Resume accepted — transitioning to RRC_CONNECTED");

        Ok(ResumeCompleteParams {
            rrc_transaction_id,
            dedicated_nas_message,
            selected_plmn_identity: None,
        })
    }

    // ========================================================================
    // Step 2b: Receive RRCRelease (network rejects resume — go to IDLE)
    // ========================================================================

    /// Handles an `RRCRelease` received in response to `RRCResumeRequest`.
    ///
    /// The network is releasing the connection entirely; UE goes to IDLE.
    /// Stops T319 and marks procedure as failed.
    pub fn on_release_received(&mut self, rrc_sm: &mut RrcStateMachine) {
        tracing::info!("RRC Release received during resume — moving to RRC_IDLE");
        self.t319_deadline = None;
        self.state = ResumeProcedureState::Failed;
        let _ = rrc_sm.on_rrc_release();
    }

    /// Handles an `RRCReject` received in response to `RRCResumeRequest1`
    /// (TS 38.331 §5.3.15.2): T319 stops and the attempt fails, but unlike a
    /// release or a T319 expiry the UE stays in RRC_INACTIVE, keeping its UE
    /// Inactive AS context for a later resume. Returns the cause the resume was
    /// initiated with, so the caller knows whether to inform the upper layers
    /// (nextgsim#738).
    pub fn on_reject_received(&mut self) -> Option<ResumeCause> {
        tracing::info!("RRCReject received during resume: staying in RRC_INACTIVE");
        self.t319_deadline = None;
        self.state = ResumeProcedureState::Failed;
        self.last_request.take().map(|request| request.cause)
    }

    // ========================================================================
    // Step 2c: Receive RRCSetup (network falls back to fresh connection)
    // ========================================================================

    /// Handles an `RRCSetup` received instead of `RRCResume`.
    ///
    /// The network does not have the UE context and starts fresh.
    /// The AS context is lost; the UE should follow the `RRCSetup` procedure.
    pub fn on_setup_fallback(&mut self) {
        tracing::info!(
            "RRCSetup received during resume — falling back to fresh RRC connection (AS context lost)"
        );
        self.t319_deadline = None;
        self.state = ResumeProcedureState::Failed;
        // Caller handles RRCSetup normally
    }

    // ========================================================================
    // Timer handling
    // ========================================================================

    /// Checks whether T319 has expired.
    pub fn t319_expired(&self) -> bool {
        self.t319_deadline.is_some_and(|d| Instant::now() >= d)
    }

    /// Called when T319 expires.
    ///
    /// Per 3GPP TS 38.331 Section 5.3.13.4: UE moves to RRC_IDLE.
    pub fn on_t319_expired(&mut self, rrc_sm: &mut RrcStateMachine) {
        tracing::warn!("T319 expired — moving to RRC_IDLE");
        self.t319_deadline = None;
        self.state = ResumeProcedureState::Failed;
        // INACTIVE → IDLE via release
        let _ = rrc_sm.transition(RrcStateTransition::ReleaseFromInactive);
    }

    // ========================================================================
    // Reset
    // ========================================================================

    /// Back-dates the armed T319 so a test reaches the expiry without waiting the guard
    /// out.
    ///
    /// The deadline is a `std::time::Instant`, so `tokio::time::advance` cannot move
    /// it -- and a test that slept for real would be slow AND unable to say which
    /// timer fired. Test-only, so production cannot shorten a guard.
    ///
    /// The backdate comes from the duration IN FORCE, not from [`T319_DEFAULT_MS`]: a
    /// cell broadcasting T319 = 2000 ms leaves a deadline 2 s out, and subtracting
    /// 2 x 1000 ms lands exactly ON the arming instant, which is a race rather than an
    /// expiry.
    #[cfg(test)]
    pub(crate) fn expire_t319_for_test(&mut self) {
        if let Some(deadline) = self.t319_deadline {
            self.t319_deadline = Some(deadline - Duration::from_millis(self.t319_duration_ms * 2));
        }
    }

    /// Resets the procedure to idle state.
    ///
    /// The T319 DURATION survives: it is the serving cell's configuration
    /// (TS 38.331 §7.1.1), not state belonging to one resume attempt.
    pub fn reset(&mut self) {
        self.state = ResumeProcedureState::Idle;
        self.last_request = None;
        self.t319_deadline = None;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::security::IntegrityAlgorithm;

    fn setup_inactive_sm() -> RrcStateMachine {
        let mut sm = RrcStateMachine::new();
        sm.transition(RrcStateTransition::SetupComplete).unwrap();
        sm.transition(RrcStateTransition::Suspend).unwrap();
        sm
    }

    /// Source-PCell AS security context used to derive the resumeMAC-I.
    fn test_sec_ctx() -> AsSecurityContext {
        AsSecurityContext {
            // A KgNB distinct from the keys derived from it, so a test cannot pass by
            // chaining a handover from the wrong field.
            kgnb: [0x5A; 32],
            k_rrc_int: [
                0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
                0x0E, 0x0F,
            ],
            k_rrc_enc: [
                0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD,
                0xFE, 0xFF,
            ],
            // Distinct from the RRC pair, as `derive_from_kgnb` produces them:
            // a test that reused the RRC keys here would not notice a UP path keyed
            // with the wrong one.
            k_up_int: [
                0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D,
                0x1E, 0x1F,
            ],
            k_up_enc: [
                0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED,
                0xEE, 0xEF,
            ],
            integrity_algorithm: IntegrityAlgorithm::Nia2,
            ciphering_algorithm: super::super::security::CipheringAlgorithm::Nea2,
            c_rnti: 0x1234,
        }
    }

    // Fixed source PCI / target cell identity for the deterministic tests.
    const SRC_PCI: u16 = 100;
    const TGT_CELL: u64 = 0x10;

    #[test]
    fn test_initiate_from_inactive() {
        let sm = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();

        let ctx = test_sec_ctx();
        let result = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x123456),
            &ctx,
            SRC_PCI,
            TGT_CELL,
            &sm,
        );

        assert!(result.is_ok());
        assert_eq!(proc.state(), ResumeProcedureState::WaitingForResponse);
        assert!(proc.is_in_progress());

        let params = result.unwrap();
        assert_eq!(params.resume_identity, ResumeIdentity::Short(0x123456));
        // The resumeMAC-I is derived (not passed in) and matches the direct
        // computation over VarResumeMAC-Input.
        let expected = compute_resume_mac_i(&ctx, SRC_PCI, TGT_CELL).unwrap();
        assert_eq!(params.resume_mac_i, expected);
        assert!(matches!(params.cause, ResumeCause::MoData));
    }

    #[test]
    fn test_initiate_derives_mac_not_supplied() {
        // The caller no longer supplies a resumeMAC-I; it is derived from the
        // AS security context (TS 38.331 §5.3.13.3) and is deterministic for a
        // given context + cell pair.
        let sm = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let ctx = test_sec_ctx();

        let params = proc
            .initiate(
                ResumeCause::MoSignalling,
                ResumeIdentity::Short(0x010203),
                &ctx,
                SRC_PCI,
                TGT_CELL,
                &sm,
            )
            .unwrap();

        // Known-vector round-trip: same key/algorithm/PCI/cell yields the same
        // 16-bit MAC; different inputs change it.
        assert_eq!(
            params.resume_mac_i,
            compute_resume_mac_i(&ctx, SRC_PCI, TGT_CELL).unwrap()
        );
        assert_ne!(
            params.resume_mac_i,
            compute_resume_mac_i(&ctx, SRC_PCI + 1, TGT_CELL).unwrap()
        );
    }

    #[test]
    fn test_initiate_from_connected_fails() {
        let mut sm = RrcStateMachine::new();
        sm.transition(RrcStateTransition::SetupComplete).unwrap(); // CONNECTED
        let mut proc = ResumeProcedure::new();

        let result = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x000001),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm,
        );

        assert!(matches!(result, Err(ResumeError::NotInactive(_))));
    }

    #[test]
    fn test_initiate_from_idle_fails() {
        let sm = RrcStateMachine::new(); // IDLE
        let mut proc = ResumeProcedure::new();

        let result = proc.initiate(
            ResumeCause::MoSignalling,
            ResumeIdentity::Short(0x000002),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm,
        );

        assert!(matches!(result, Err(ResumeError::NotInactive(_))));
    }

    #[test]
    fn test_initiate_already_in_progress() {
        let sm = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();

        let _ = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x111111),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm,
        );

        let sm2 = setup_inactive_sm();
        let result = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x222222),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm2,
        );

        assert!(matches!(result, Err(ResumeError::AlreadyInProgress)));
    }

    #[test]
    fn test_on_resume_received_happy_path() {
        let sm_ref = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let _ = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x123456),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm_ref,
        );

        let mut sm = setup_inactive_sm();
        let result = proc.on_resume_received(1, None, &mut sm);

        assert!(result.is_ok());
        let complete = result.unwrap();
        assert_eq!(complete.rrc_transaction_id, 1);
        assert!(complete.dedicated_nas_message.is_none());
        assert_eq!(proc.state(), ResumeProcedureState::Complete);
        assert_eq!(sm.state(), RrcState::Connected);
    }

    #[test]
    fn test_on_resume_received_with_nas_message() {
        let sm_ref = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let _ = proc.initiate(
            ResumeCause::MoSignalling,
            ResumeIdentity::Short(0x000001),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm_ref,
        );

        let mut sm = setup_inactive_sm();
        let nas_msg = vec![0x7E, 0x00, 0x46]; // dummy NAS service request
        let result = proc.on_resume_received(0, Some(nas_msg.clone()), &mut sm);

        assert!(result.is_ok());
        let complete = result.unwrap();
        assert_eq!(complete.dedicated_nas_message, Some(nas_msg));
    }

    #[test]
    fn test_on_resume_received_wrong_state() {
        let mut proc = ResumeProcedure::new();
        let mut sm = setup_inactive_sm();

        let result = proc.on_resume_received(0, None, &mut sm);
        assert!(matches!(result, Err(ResumeError::InvalidProcedureState(_))));
    }

    #[test]
    fn test_on_release_received_moves_to_idle() {
        let sm_ref = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let _ = proc.initiate(
            ResumeCause::MtAccess,
            ResumeIdentity::Short(0x000001),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm_ref,
        );

        let mut sm = setup_inactive_sm();
        proc.on_release_received(&mut sm);

        assert_eq!(proc.state(), ResumeProcedureState::Failed);
        assert_eq!(sm.state(), RrcState::Idle);
    }

    #[test]
    fn test_on_setup_fallback() {
        let sm_ref = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let _ = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x000001),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm_ref,
        );

        proc.on_setup_fallback();
        assert_eq!(proc.state(), ResumeProcedureState::Failed);
    }

    #[test]
    fn test_on_t319_expired() {
        let sm_ref = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let _ = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x000001),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm_ref,
        );

        let mut sm = setup_inactive_sm();
        proc.on_t319_expired(&mut sm);

        assert_eq!(proc.state(), ResumeProcedureState::Failed);
        assert_eq!(sm.state(), RrcState::Idle);
    }

    #[test]
    fn test_reset_clears_state() {
        let sm_ref = setup_inactive_sm();
        let mut proc = ResumeProcedure::new();
        let _ = proc.initiate(
            ResumeCause::MoData,
            ResumeIdentity::Short(0x123456),
            &test_sec_ctx(),
            SRC_PCI,
            TGT_CELL,
            &sm_ref,
        );

        proc.reset();

        assert_eq!(proc.state(), ResumeProcedureState::Idle);
        assert!(!proc.is_in_progress());
    }

    #[test]
    fn test_resume_cause_display() {
        assert_eq!(format!("{}", ResumeCause::MoData), "mo-data");
        assert_eq!(format!("{}", ResumeCause::Emergency), "emergency");
        assert_eq!(format!("{}", ResumeCause::RnaUpdate), "rna-update");
        assert_eq!(
            format!("{}", ResumeCause::MpsPriorityAccess),
            "mps-priority-access"
        );
    }

    #[test]
    fn test_all_resume_causes_display() {
        let causes = [
            ResumeCause::Emergency,
            ResumeCause::HighPriorityAccess,
            ResumeCause::MtAccess,
            ResumeCause::MoSignalling,
            ResumeCause::MoData,
            ResumeCause::MoVoiceCall,
            ResumeCause::MoVideoCall,
            ResumeCause::MoSms,
            ResumeCause::RnaUpdate,
            ResumeCause::MpsPriorityAccess,
            ResumeCause::McsPriorityAccess,
        ];
        for cause in causes {
            // Just ensure display doesn't panic
            let _ = format!("{cause}");
        }
    }
}
