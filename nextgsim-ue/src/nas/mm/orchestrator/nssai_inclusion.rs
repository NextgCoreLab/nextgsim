//! The NSSAI that the NAS gives the lower layers with an initial NAS message, by the NSSAI
//! inclusion mode (TS 24.501 §4.6.2.3, #1103). RRC puts it into the `s-NSSAI-List` of the
//! RRCSetupComplete (TS 38.331 §5.3.3.4).
//!
//! Over 3GPP access a UE without a mode for its network provides none, as in mode D. So an
//! initial registration with an unknown network names no slice.
//!
//! The updates for a change of a capability (§5.5.1.3.2 g) and n)), for which the modes A and B
//! have the allowed NSSAI, are not told from the others: this UE starts none. In mode B a
//! SERVICE REQUEST names the slices of its PDU sessions only, not the one of a session that the
//! UE is about to establish.

use nextgsim_common::SNssai;

use super::*;
use crate::nas::mm::persistence::StoredInclusionMode;

/// S-NSSAIs in an `s-NSSAI-List` at most (TS 38.331, `maxNrofS-NSSAI`).
const MAX_LOWER_LAYER_S_NSSAIS: usize = 8;

/// The modes that the UE holds, and what goes with them.
#[derive(Debug, Default)]
pub(super) struct InclusionModes {
    /// `UeConfig::default_nssai_inclusion_mode_c`
    pub(super) home_default_is_c: bool,
    /// One of a network, the newest last. They stay when the registration goes.
    pub(super) stored: Vec<StoredInclusionMode>,
    /// The PLMN of the last REGISTRATION ACCEPT. Its mode is for its equivalent PLMNs too.
    registered: Option<[u8; 3]>,
    /// The S-NSSAI of each PDU session, by its identity.
    session_slices: [Option<SNssai>; 16],
}

fn s_nssais(value: &[u8]) -> Vec<SNssai> {
    parse_nssai_entries(value)
        .iter()
        .map(|entry| SNssai {
            sst: entry.sst,
            sd: entry.sd,
        })
        .take(MAX_LOWER_LAYER_S_NSSAIS)
        .collect()
}

impl MmOrchestrator {
    /// Store the mode of a REGISTRATION ACCEPT, after its TAI list and its equivalent PLMNs.
    /// Without one the mode that the UE has for the network stays (§5.5.1.2.4).
    pub(super) fn store_inclusion_mode(&mut self, received: Option<NssaiInclusionMode>) {
        let plmn = self.selected_plmn_bcd();
        let nid = self.identity.snpn_nid.clone();
        self.inclusion.registered = Some(plmn);
        let stored = &mut self.inclusion.stored;
        let place = stored
            .iter()
            .position(|mode| mode.plmn == plmn && mode.nid == nid);
        let is_home = nid.is_none() && plmn == self.identity.plmn_bcd;
        let mode = match (received, place) {
            (Some(mode), _) => mode,
            (None, None) if is_home && self.inclusion.home_default_is_c => NssaiInclusionMode::C,
            (None, _) => return,
        };
        if let Some(place) = place {
            stored.remove(place);
        } else if stored.len() >= MAX_CONFIGURED_NSSAI_NETWORKS {
            stored.remove(0);
        }
        info!("NSSAI inclusion mode of this network: {mode:?}");
        stored.push(StoredInclusionMode {
            plmn,
            nid,
            mode: mode.into(),
        });
    }

    /// The mode for the selected PLMN or SNPN.
    fn inclusion_mode(&self) -> NssaiInclusionMode {
        let selected = self.selected_plmn_bcd();
        let nid = &self.identity.snpn_nid;
        let is_equivalent_here = nid.is_none()
            && self.equivalent_plmns.contains(&selected)
            && self
                .tai_list
                .as_deref()
                .is_some_and(|list| tai_list_entries(list).iter().any(|t| t[..3] == selected));
        let plmn = match self.inclusion.registered {
            Some(registered) if is_equivalent_here => registered,
            _ => selected,
        };
        self.inclusion
            .stored
            .iter()
            .find(|stored| stored.plmn == plmn && stored.nid == *nid)
            .map_or(NssaiInclusionMode::D, |stored| stored.mode.into())
    }

    /// PDU session `psi` is active for `s_nssai`, the value of an S-NSSAI IE.
    pub fn on_session_slice(&mut self, psi: u8, s_nssai: Option<&[u8]>) {
        let slice = s_nssai.and_then(|value| {
            let length = u8::try_from(value.len()).ok()?;
            s_nssais(&[&[length], value].concat()).pop()
        });
        if let Some(place) = self.inclusion.session_slices.get_mut(usize::from(psi)) {
            *place = slice;
        }
    }

    /// The NSSAI for the lower layers with the initial NAS message that the UE sends now.
    /// Empty for none (table 4.6.2.3.1), and for a message that makes no access attempt.
    pub fn nssai_for_lower_layers(&self) -> Vec<SNssai> {
        use NssaiInclusionMode::{A, B, C, D};
        if self.access_category().is_none() {
            return Vec::new();
        }
        let mode = self.inclusion_mode();
        let allowed = || s_nssais(self.allowed_nssai().unwrap_or_default());
        match self.state.mm_substate() {
            MmSubState::RegisteredInitiated => match (self.pending_reg_type, mode) {
                (_, D)
                | (
                    // NOTE 2
                    RegistrationType::EmergencyRegistration
                    | RegistrationType::SnpnOnboardingRegistration,
                    _,
                )
                | (RegistrationType::PeriodicRegistrationUpdating, C) => Vec::new(),
                (RegistrationType::PeriodicRegistrationUpdating, A | B) => allowed(),
                (_, A | B | C) => {
                    s_nssais(&self.requested_nssai_for_registration().unwrap_or_default())
                }
            },
            MmSubState::ServiceRequestInitiated => match (self.pending_service_type, mode) {
                // NOTE 2
                (
                    Some(ServiceType::EmergencyServices | ServiceType::EmergencyServicesFallback),
                    _,
                )
                | (_, C | D) => Vec::new(),
                (_, A) => allowed(),
                (_, B) => self.slices_with_requested_user_plane(),
            },
            _ => Vec::new(),
        }
    }

    /// NOTE 1: the slices of the PDU sessions in the Uplink data status of the SERVICE REQUEST.
    fn slices_with_requested_user_plane(&self) -> Vec<SNssai> {
        let requested = self.sr_uplink_data_status.unwrap_or(0);
        let mut slices = Vec::new();
        for (psi, slice) in (0u8..).zip(&self.inclusion.session_slices) {
            if let Some(slice) = slice.filter(|_| requested & uplink_data_status_bit(psi) != 0) {
                if !slices.contains(&slice) {
                    slices.push(slice);
                }
            }
        }
        slices.truncate(MAX_LOWER_LAYER_S_NSSAIS);
        slices
    }
}

#[cfg(test)]
mod tests;
