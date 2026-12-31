//! The Network slicing indication "Network slicing subscription changed" of a REGISTRATION
//! ACCEPT and of a CONFIGURATION UPDATE COMMAND (TS 24.501 §4.6.2.2 e), §5.4.4.3, §5.5.1.2.4,
//! §5.5.1.3.4).

use super::*;
use nextgsim_nas::ies::ie1::{DefaultConfiguredNssaiIndication, IeNetworkSlicingIndication};

/// The tracking areas that are forbidden for roaming because every S-NSSAI of the UE was
/// rejected, one of them for the registration area (#62).
#[derive(Debug, Default)]
pub(super) struct AreasWithoutSlice {
    tais: Vec<[u8; 6]>,
    /// RRC does not know yet that some are allowed again.
    owed: bool,
}

impl AreasWithoutSlice {
    /// `tai` is forbidden for another reason too.
    pub(super) fn keep_forbidden(&mut self, tai: [u8; 6]) {
        self.tais.retain(|t| *t != tai);
    }
}

impl MmOrchestrator {
    /// Forbid `tai` for roaming as no slice is left there. True if the list changed.
    pub(super) fn forbid_tai_without_slice(&mut self, tai: [u8; 6]) -> bool {
        let added = Self::add_forbidden_tai(&mut self.forbidden_tais_roaming, tai);
        if added {
            self.areas_without_slice.tais.push(tai);
        }
        // The full list drops its oldest one. So this one does not grow without an end.
        let forbidden = &self.forbidden_tais_roaming;
        let areas = &mut self.areas_without_slice.tais;
        areas.retain(|t| forbidden.contains(t));
        added
    }

    /// The subscribed slices changed: what was rejected can be requested again, and what the
    /// UE has from other networks is out of date. Called before the slices of the same message
    /// are stored. The default configured NSSAI stays, the NSSAI inclusion modes of other networks
    /// do not.
    pub(super) fn slicing_subscription_changed(&mut self) {
        info!("The subscribed slices changed: the rejected NSSAI is deleted");
        self.rejected_nssai.clear();
        let plmn = self.selected_plmn_bcd();
        let nid = &self.identity.snpn_nid;
        self.configured_nssai
            .retain(|stored| stored.plmn == plmn && stored.nid == *nid);
        self.inclusion
            .stored
            .retain(|stored| stored.plmn == plmn && stored.nid == *nid);
        let areas = std::mem::take(&mut self.areas_without_slice.tais);
        if !areas.is_empty() {
            self.forbidden_tais_roaming.retain(|t| !areas.contains(t));
            self.areas_without_slice.owed = true;
        }
    }

    /// The Network slicing indication of a REGISTRATION REQUEST with the NSSAI `requested`
    /// (§8.2.6.19): without a configured NSSAI of the current network it is made from the
    /// default configured one.
    pub(super) fn slicing_indication(
        &self,
        requested: Option<&[u8]>,
    ) -> Option<IeNetworkSlicingIndication> {
        let is_from_default = requested.is_some() && self.configured_nssai_of_network().is_none();
        is_from_default.then(|| IeNetworkSlicingIndication {
            dcni: DefaultConfiguredNssaiIndication::CreatedFromDefault,
            ..Default::default()
        })
    }

    /// The lists of forbidden tracking areas for RRC, when a change of the subscribed slices
    /// took some from them.
    pub fn take_forbidden_tais_update(&mut self) -> Option<MmOutput> {
        std::mem::take(&mut self.areas_without_slice.owed).then(|| self.forbidden_tais_output())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{accept_with, connected_with_accept, protect_downlink};
    use super::*;
    use crate::nas::mm::{ConfigUpdateProcedure, ConfigurationUpdateCommand};
    use nextgsim_nas::messages::mm::Ie5gMmCause;

    const HERE: [u8; 6] = [0x99, 0xF9, 0x07, 0, 0, 1];
    const THERE: [u8; 6] = [0x99, 0xF9, 0x07, 0, 0, 2];
    const BARRED: [u8; 6] = [0x99, 0xF9, 0x07, 0, 0, 3];

    /// A registered UE. Its own network configured SST 1 and 3, another one SST 7. SST 3 is
    /// rejected for the PLMN and SST 1 for the area, [`HERE`] and [`THERE`] are forbidden as no
    /// slice was left, and [`BARRED`] and later [`THERE`] by a reject with another cause.
    fn ue() -> MmOrchestrator {
        let mut orch = connected_with_accept(|_| {});
        let home = orch.serving_tai;
        orch.serving_tai = Some([0x99, 0xF9, 0x08, 0, 0, 1]);
        assert!(orch.store_configured_nssai(&[1, 7]));
        orch.serving_tai = home;
        assert!(orch.store_configured_nssai(&[1, 1, 1, 3]));
        orch.store_rejected_nssai(&[0x10, 3, 0x11, 1]);
        assert!(orch.forbid_tai_without_slice(HERE));
        assert!(orch.forbid_tai_without_slice(THERE));
        assert!(orch.forbid_tai(false, BARRED, false));
        assert!(!orch.forbid_tai(false, THERE, false), "already there");
        orch
    }

    /// The slices that are rejected, the number of networks with a configured NSSAI, and the
    /// forbidden tracking areas.
    fn state(orch: &MmOrchestrator) -> (Vec<u8>, usize, Vec<[u8; 6]>) {
        let rejected = orch.rejected_nssai().iter().map(|r| r.sst).collect();
        let networks = orch.configured_nssai.len();
        (rejected, networks, orch.forbidden_tais_roaming().to_vec())
    }

    /// The command as it is on the air, without its header.
    fn command(orch: &mut MmOrchestrator, ies: &[u8]) {
        let command = ConfigurationUpdateCommand::decode(&mut &ies[..]).expect("decodes");
        orch.apply_config_update(&ConfigUpdateProcedure::process_command(&command));
    }

    /// With "changed" the rejected NSSAI, the slices of the other network and the tracking
    /// areas without a slice go. What the same command rejects is stored, wherever the
    /// indication is in it. With "not changed", or without the indication, nothing goes.
    #[test]
    fn a_command_with_the_indication_deletes_the_rejected_nssai_1078() {
        let untouched = (vec![3, 1], 2, vec![HERE, THERE, BARRED]);
        let left = vec![THERE, BARRED];
        for (ies, wanted) in [
            (&[0xD1][..], untouched.clone()),
            (&[0xD1, 0x90], untouched.clone()),
            // The default configured NSSAI indication (bit 2) alone.
            (&[0xD1, 0x92], untouched),
            (&[0xD1, 0x91], (vec![], 1, left.clone())),
            (&[0xD1, 0x93], (vec![], 1, left.clone())),
            (&[0xD1, 0x91, 0x11, 2, 0x10, 9], (vec![9], 1, left.clone())),
            (&[0xD1, 0x11, 2, 0x10, 9, 0x91], (vec![9], 1, left.clone())),
            // Allowed, Configured and Rejected NSSAI.
            (
                &[0xD1, 0x15, 2, 1, 1, 0x91, 0x31, 2, 1, 1, 0x11, 2, 0x10, 3],
                (vec![3], 1, left),
            ),
        ] {
            let mut orch = ue();
            let changes = wanted.1 == 1;
            command(&mut orch, ies);
            assert_eq!(state(&orch), wanted, "{ies:02x?}");
            let told = orch.take_forbidden_tais_update();
            let lists = orch.forbidden_tais_output();
            assert_eq!(told, changes.then_some(lists), "{ies:02x?}");
            assert_eq!(orch.take_forbidden_tais_update(), None, "once");
        }
    }

    /// A REGISTRATION ACCEPT with the indication does the same, and RRC gets the lists.
    #[test]
    fn an_accept_with_the_indication_deletes_the_rejected_nssai_1078() {
        for (changed, rejected, networks) in [
            (None, vec![3, 9], 2),
            (Some(false), vec![3, 9], 2),
            (Some(true), vec![9], 1),
        ] {
            let mut orch = ue();
            let accept = accept_with(|accept| {
                accept.network_slicing_subscription_change = changed;
                accept.rejected_nssai = Some(vec![0x10, 9]);
            });
            let outs = orch.handle_downlink(&protect_downlink(&orch, &accept, 2));
            let is_changed = changed == Some(true);
            // The Allowed NSSAI of the accept has SST 1.
            let state = state(&orch);
            assert_eq!((state.0, state.1), (rejected, networks), "{changed:?}");
            assert_eq!(state.2.contains(&HERE), !is_changed, "{changed:?}");
            let lists = orch.forbidden_tais_output();
            assert_eq!(outs.contains(&lists), is_changed, "{changed:?}");
        }
    }

    /// A REGISTRATION REJECT with #62 that leaves no slice forbids the tracking area, and the
    /// change of the slices allows it again. The one that #13 forbids stays.
    #[test]
    fn the_area_of_a_reject_is_allowed_again_1078() {
        use RegistrationType::{InitialRegistration, MobilityRegistrationUpdating};
        for kind in [InitialRegistration, MobilityRegistrationUpdating] {
            for (cause, stays) in [
                (MmCause::NoNetworkSlicesAvailable, false),
                (MmCause::RoamingNotAllowedInTa, true),
            ] {
                let mut orch = connected_with_accept(|_| {});
                orch.set_serving_tai(HERE);
                orch.start_registration(kind);
                let mut reject = RegistrationReject::new(Ie5gMmCause::new(cause));
                reject.rejected_nssai = Some(vec![0x11, 1]);
                let mut plain = Vec::new();
                reject.encode(&mut plain);
                orch.handle_downlink(&protect_downlink(&orch, &plain, 2));
                assert_eq!(orch.forbidden_tais_roaming(), [HERE], "{kind:?} {cause:?}");
                orch.slicing_subscription_changed();
                let forbidden = orch.forbidden_tais_roaming().contains(&HERE);
                assert_eq!(forbidden, stays, "{kind:?} {cause:?}");
            }
        }
    }

    /// The full list drops its oldest tracking area. If that one is forbidden again for another
    /// reason, it stays when the slices change.
    #[test]
    fn a_dropped_area_is_not_taken_from_the_list_1078() {
        let mut orch = connected_with_accept(|_| {});
        assert!(orch.forbid_tai_without_slice(HERE));
        for n in 0..FORBIDDEN_TAIS_MAX as u8 {
            orch.forbid_tai(false, [0x99, 0xF9, 0x07, 0, 1, n], false);
        }
        assert!(!orch.forbidden_tais_roaming().contains(&HERE));
        assert!(orch.forbid_tai(false, HERE, true), "until T3247 expires");
        assert!(orch.forbid_tai_without_slice(THERE));
        orch.slicing_subscription_changed();
        assert!(orch.forbidden_tais_roaming().contains(&HERE));
        assert!(!orch.forbidden_tais_roaming().contains(&THERE));

        for n in 0..2 * FORBIDDEN_TAIS_MAX as u8 {
            orch.forbid_tai_without_slice([0x99, 0xF9, 0x07, 0, 2, n]);
        }
        let areas = &orch.areas_without_slice.tais;
        assert_eq!(areas, orch.forbidden_tais_roaming());
    }
}
