//! Access to the SNPN of the configuration after its rejects: the lists of forbidden SNPNs
//! (TS 23.122 §4.9.3.0) and the SNPN-specific attempt counter (TS 24.501 §5.3.20.3).
//!
//! The UE has one SNPN, one entry of the "list of subscriber data" and 3GPP access only, so
//! each list is a flag and each counter a number. It supports neither localized services nor
//! onboarding in an SNPN, and has no lists for them.

use std::time::{Duration, Instant};

use super::{info, is_globally_unique, warn, MmCause, MmOrchestrator, MmOutput, MmSubState};

/// The UE implementation-specific maximum of the attempt counter, at most 10. From then on
/// a reject without integrity protection has the effect of a protected one.
pub(super) const SNPN_ATTEMPTS_MAX: u8 = 5;
/// How long an SNPN stays temporarily forbidden, "not shorter than 60 minutes"
const TEMPORARILY_FORBIDDEN: Duration = Duration::from_secs(60 * 60);

/// What the rejects of the SNPN left.
#[derive(Default)]
pub(super) struct SnpnAccess {
    /// In the list of "temporarily forbidden SNPNs"
    pub(super) temporarily_forbidden: bool,
    /// In the list of "permanently forbidden SNPNs"
    pub(super) permanently_forbidden: bool,
    /// The SNPN-specific attempt counter for 3GPP access
    pub(super) attempts: u8,
    /// When the SNPN is no longer temporarily forbidden, if T3247 does not end that
    pub(super) forbidden_until: Option<Instant>,
}

impl SnpnAccess {
    /// Whether the UE may not register in the SNPN, emergency services excepted.
    pub(super) fn forbidden(&self) -> bool {
        self.temporarily_forbidden || self.permanently_forbidden
    }

    /// Whether the expiry of T3247 ends what the rejects of the SNPN did.
    pub(super) fn ends_with_t3247(&self) -> bool {
        self.attempts < SNPN_ATTEMPTS_MAX
    }
}

impl MmOrchestrator {
    /// Whether a reject with `cause` is for the kind of network that the UE is in (TS 24.501
    /// §5.5.1.2.5, §5.5.1.3.5, §5.5.2.3.2, §5.6.1.5): #11 and #73 are not for an SNPN, #74 is
    /// for an SNPN only, and #75 for one with a globally unique identity. A cause that does
    /// not fit is an abnormal case. The one table for the REGISTRATION REJECT, the SERVICE
    /// REJECT and the DEREGISTRATION REQUEST.
    pub(super) fn cause_fits_network(&self, cause: MmCause) -> bool {
        let nid = self.identity.snpn_nid.as_deref();
        match cause {
            MmCause::PlmnNotAllowed | MmCause::ServingNetworkNotAuthorized => nid.is_none(),
            MmCause::TemporarilyNotAuthorizedForSnpn => nid.is_some(),
            MmCause::PermanentlyNotAuthorizedForSnpn => nid.is_some_and(is_globally_unique),
            _ => true,
        }
    }

    /// §5.3.20.3 c), d): a reject without integrity protection that counts against the SNPN.
    pub(super) fn count_unprotected_snpn_reject(&mut self) {
        self.snpn.attempts = (self.snpn.attempts + 1).min(SNPN_ATTEMPTS_MAX);
    }

    /// #27, #74 or #75 in an SNPN: integrity `protected`, it sets the attempt counter to its
    /// maximum. To call once the registration is deleted, as the state file keeps the counter.
    pub(super) fn end_snpn_reject(&mut self, protected: bool) {
        if self.identity.snpn_nid.is_none() {
            return;
        }
        if protected {
            self.snpn.attempts = SNPN_ATTEMPTS_MAX;
        }
        self.persist_state();
    }

    /// #74, or #75 (`permanently`): the SNPN goes on the list of forbidden ones.
    pub(super) fn forbid_snpn(&mut self, permanently: bool, protected: bool) {
        self.end_snpn_reject(protected);
        if permanently {
            self.snpn.permanently_forbidden = true;
        } else {
            self.snpn.temporarily_forbidden = true;
            if !self.snpn.ends_with_t3247() {
                self.snpn.forbidden_until = Some(Instant::now() + TEMPORARILY_FORBIDDEN);
            }
        }
        warn!(
            "SNPN {} forbidden",
            if permanently {
                "permanently"
            } else {
                "temporarily"
            }
        );
    }

    /// T3247 expired: the SNPN is allowed again if only rejects without integrity protection
    /// forbade it, and not too many. The outputs start the SNPN selection.
    pub(super) fn end_snpn_forbidden_by_t3247(&mut self) -> Vec<MmOutput> {
        if !self.snpn.forbidden() || !self.snpn.ends_with_t3247() {
            return Vec::new();
        }
        self.snpn.temporarily_forbidden = false;
        self.snpn.permanently_forbidden = false;
        self.snpn_allowed_again()
    }

    /// The time of a temporarily forbidden SNPN is over (TS 23.122 §4.9.3.0 b)).
    pub(super) fn end_snpn_temporarily_forbidden(&mut self, now: Instant) -> Vec<MmOutput> {
        if self.snpn.forbidden_until.is_none_or(|until| now < until) {
            return Vec::new();
        }
        self.snpn.forbidden_until = None;
        self.snpn.temporarily_forbidden = false;
        self.snpn_allowed_again()
    }

    fn snpn_allowed_again(&self) -> Vec<MmOutput> {
        if self.snpn.forbidden() || self.state.mm_substate() != MmSubState::DeregisteredPlmnSearch {
            return Vec::new();
        }
        info!("the SNPN is no longer forbidden: SNPN selection");
        vec![MmOutput::PlmnSearchNeeded]
    }
}

#[cfg(test)]
mod tests;
