//! MICO mode and extended DRX (TS 24.501 §5.3.6, §5.3.16, nextgcore #3632): what the UE asks
//! for in each registration, and when it listens for a page.
//!
//! In MICO mode the UE leaves its AS layer on and stays in the state that it is in: it only
//! stops listening for pages. The UE "may" do more, and an AMF sees no difference.

use super::MmOrchestrator;
use crate::nas::mm::state::MmSubState;
use crate::tasks::PagingMonitoring;
use crate::timer::{GprsTimer3, GprsTimer3Unit, TIMER_T3324};
use nextgsim_common::config::PowerSavingConfig;
use nextgsim_nas::ies::ie1::IeMicoIndication;
use nextgsim_nas::ies::RegistrationType;
use nextgsim_nas::messages::mm::{RegistrationAccept, RegistrationRequest};
use nextgsim_rrc::procedures::extended_drx::ExtendedDrx;
use tracing::info;

#[derive(Debug, Default)]
pub(super) struct PowerSaving {
    /// `UeConfig::power_saving`.
    pub(super) asks: PowerSavingConfig,
    /// MICO mode of the last registration, with its active time.
    mico: Option<Option<GprsTimer3>>,
    /// Extended DRX of the last registration.
    extended_drx: Option<ExtendedDrx>,
    /// T3324 expired in this stay in 5GMM-IDLE mode.
    active_time_is_over: bool,
    has_emergency_session: bool,
    signalled: PagingMonitoring,
}

impl PowerSaving {
    pub(super) fn ask(&self, request: &mut RegistrationRequest) {
        if request.registration_type.registration_type == RegistrationType::EmergencyRegistration {
            return;
        }
        request.requested_extended_drx = self.asks.edrx_cycle_ms.and_then(ExtendedDrx::to_ask_for);
        if !self.asks.mico || self.has_emergency_session {
            return;
        }
        request.mico_indication = Some(IeMicoIndication {
            strictly_periodic: self.asks.strictly_periodic,
            ..Default::default()
        });
        let timer = |secs: Option<u32>| Some(GprsTimer3::at_least(secs?).to_byte());
        request.t3324_value = timer(self.asks.active_time_secs);
        request.requested_t3512 = timer(self.asks.periodic_timer_secs);
    }

    /// Both hold until the next registration.
    pub(super) fn take_over(&mut self, accept: &RegistrationAccept) {
        let active_time = accept.t3324_value.map(GprsTimer3::from_byte);
        self.mico = accept.mico_indication.map(|_| active_time);
        let drx = accept.negotiated_extended_drx.as_deref();
        self.extended_drx = drx.and_then(ExtendedDrx::from_nas);
        if let Some(active_time) = self.mico {
            match active_time {
                Some(timer) => info!("MICO mode with an active time of {}s", timer.to_seconds()),
                None => info!("MICO mode without an active time"),
            }
        }
        if let Some(drx) = self.extended_drx {
            info!("Extended DRX: {drx}");
        }
    }
}

impl MmOrchestrator {
    /// T3324 on a change of the 5GMM mode, or after a registration. A deactivated timer never
    /// expires, so that the UE goes on listening.
    pub(super) fn apply_t3324(&mut self) {
        self.power_saving.active_time_is_over = false;
        self.timers.stop(TIMER_T3324, true);
        if !self.state.is_idle() || !self.has_registration() {
            return;
        }
        if let Some(Some(timer)) = self.power_saving.mico {
            if timer.unit != GprsTimer3Unit::Deactivated {
                self.timers.start_with_timer3(TIMER_T3324, timer, true);
            }
        }
    }

    pub(super) fn on_t3324_expiry(&mut self) {
        info!("T3324 (active time) expired");
        self.power_saving.active_time_is_over = true;
    }

    /// Whether an emergency PDU session is there. It ends MICO mode until the next registration
    /// (TS 24.501 §5.3.6), and there is no extended DRX as long as it lasts (§5.3.16).
    pub fn set_has_emergency_session(&mut self, has: bool) {
        let is_new = has && !self.power_saving.has_emergency_session;
        self.power_saving.has_emergency_session = has;
        if is_new && self.power_saving.mico.take().is_some() {
            info!("Emergency PDU session: MICO mode is off until the next registration");
            self.apply_t3324();
        }
    }

    /// When the AS layer listens for a page.
    pub fn paging_monitoring(&self) -> PagingMonitoring {
        let saving = &self.power_saving;
        if !self.state.is_registered() {
            return PagingMonitoring::Normal;
        }
        let may_sleep = self.state.is_idle()
            && matches!(
                self.state.mm_substate(),
                MmSubState::RegisteredNormalService | MmSubState::RegisteredNonAllowedService
            );
        match saving.mico {
            Some(None) if may_sleep => PagingMonitoring::Off,
            Some(Some(_)) if may_sleep && saving.active_time_is_over => PagingMonitoring::Off,
            _ => match saving.extended_drx {
                Some(drx) if !saving.has_emergency_session => PagingMonitoring::Extended(drx),
                _ => PagingMonitoring::Normal,
            },
        }
    }

    /// [`Self::paging_monitoring`] when it has changed since the last call.
    pub fn take_paging_monitoring_update(&mut self) -> Option<PagingMonitoring> {
        let current = self.paging_monitoring();
        let last = std::mem::replace(&mut self.power_saving.signalled, current);
        (last != current).then_some(current)
    }
}

#[cfg(test)]
mod tests;
