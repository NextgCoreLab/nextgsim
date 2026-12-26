//! Which PDU session each DRB serves, and the user-plane indications RRC owes
//! the NAS when a reconfiguration changes that (nextgsim #605).
//!
//! TS 24.501 §5.6.1.1 NOTE 1: "The lower layer indicates when the user-plane
//! resources for PDU sessions are successfully established or released." In RRC
//! that is TS 38.331 §5.3.5.6:
//! - §5.3.5.6.5: a DRB whose `sdap-Config` names a `pdu-Session` that had no SDAP
//!   entity before the reconfiguration indicates "the establishment of the user
//!   plane resources for the pdu-Session to upper layers";
//! - §5.3.5.6.1: after the releases (§5.3.5.6.4) and additions, an SDAP entity
//!   left with no DRB is released, with "the release of the user plane resources"
//!   indicated for its PDU session;
//! - §5.3.5.6.4 NOTE 1: a `drb-ToReleaseList` entry the UE does not have is not an
//!   error.
//!
//! So a session's user plane is up while at least one DRB serves it. A release
//! of the whole connection (RRC release, radio link failure) is reported to the
//! NAS as such, and the map is cleared without per-session indications.

use std::collections::BTreeMap;

use nextgsim_rrc::codec::generated::DRB_ToAddModCnAssociation;
use nextgsim_rrc::codec::RadioBearerConfig;

/// A change of one PDU session's user-plane resources, for the NAS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserPlaneChange {
    /// PDU session ID
    pub psi: u8,
    /// Established (`true`) or released (`false`)
    pub established: bool,
}

/// The DRBs that a reconfiguration ends and starts (nextgsim #988).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DrbChanges {
    /// The DRBs released
    pub released: Vec<i32>,
    /// The DRBs established, each with its PDU session. One can be in both lists.
    pub established: Vec<(i32, i32)>,
}

/// The DRBs of the current RRC connection, each with the PDU session its
/// `sdap-Config` named when it was added.
#[derive(Debug, Default, Clone)]
pub struct DrbSessions {
    /// DRB identity -> PDU session ID.
    drbs: BTreeMap<u8, u8>,
}

impl DrbSessions {
    /// The connection is gone, or a new one starts: no DRB is left. The NAS
    /// learns that from the release itself, so nothing is indicated.
    pub fn clear(&mut self) {
        self.drbs.clear();
    }

    /// Whether the UE has no DRB.
    pub fn is_empty(&self) -> bool {
        self.drbs.is_empty()
    }

    /// The PDU sessions with at least one DRB, as a bitmap (bit n = PSI n).
    pub fn sessions(&self) -> u16 {
        self.drbs
            .values()
            .filter(|&&psi| (1..16).contains(&psi))
            .fold(0, |bits, &psi| bits | (1 << psi))
    }

    /// The identities of the DRBs, in order.
    pub fn drb_ids(&self) -> Vec<u8> {
        self.drbs.keys().copied().collect()
    }

    /// What [`Self::apply`] will change: the DRBs of the current configuration that are
    /// released (§5.3.5.6.4), and those of the `drb-ToAddModList` that are "not part of
    /// the current UE configuration" (§5.3.5.6.5).
    pub fn changes(&self, rbc: &RadioBearerConfig, full_config: bool) -> DrbChanges {
        let listed = |id: &u8| {
            rbc.drb_to_release_list
                .iter()
                .flat_map(|list| &list.0)
                .any(|released| released.0 == *id)
        };
        let released: Vec<u8> = self
            .drbs
            .keys()
            .copied()
            .filter(|id| full_config || listed(id))
            .collect();
        let established = rbc
            .drb_to_add_mod_list
            .iter()
            .flat_map(|list| &list.0)
            .filter_map(|drb| {
                let id = drb.drb_identity.0;
                let Some(DRB_ToAddModCnAssociation::Sdap_Config(sdap)) = &drb.cn_association else {
                    return None;
                };
                (!self.drbs.contains_key(&id) || released.contains(&id))
                    .then_some((i32::from(id), i32::from(sdap.pdu_session.0)))
            })
            .collect();
        DrbChanges {
            released: released.into_iter().map(i32::from).collect(),
            established,
        }
    }

    /// Apply one reconfiguration's `RadioBearerConfig`: `fullConfig` (§5.3.5.11)
    /// first releases every DRB, then the `drb-ToReleaseList` (§5.3.5.6.4), then
    /// the `drb-ToAddModList` (§5.3.5.6.5). Returns the sessions whose user plane
    /// that established or released, in PSI order.
    ///
    /// A DRB-ToAddMod without a `cnAssociation` modifies a DRB the UE has
    /// (TS 38.331 §6.3.2, `cnAssociation` is mandatory only at setup), so it keeps
    /// its session. One associated with an EPS bearer serves no PDU session.
    pub fn apply(&mut self, rbc: &RadioBearerConfig, full_config: bool) -> Vec<UserPlaneChange> {
        let before = self.sessions();
        if full_config {
            self.drbs.clear();
        }
        if let Some(released) = rbc.drb_to_release_list.as_ref() {
            for id in &released.0 {
                self.drbs.remove(&id.0);
            }
        }
        if let Some(added) = rbc.drb_to_add_mod_list.as_ref() {
            for drb in &added.0 {
                let id = drb.drb_identity.0;
                match drb.cn_association.as_ref() {
                    Some(DRB_ToAddModCnAssociation::Sdap_Config(sdap)) => {
                        self.drbs.insert(id, sdap.pdu_session.0);
                    }
                    Some(_) => {
                        self.drbs.remove(&id);
                    }
                    None => {}
                }
            }
        }
        let after = self.sessions();
        (1..16u8)
            .filter_map(|psi| {
                let bit = 1u16 << psi;
                match (before & bit != 0, after & bit != 0) {
                    (false, true) => Some(UserPlaneChange {
                        psi,
                        established: true,
                    }),
                    (true, false) => Some(UserPlaneChange {
                        psi,
                        established: false,
                    }),
                    _ => None,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_rrc::codec::generated::{DRB_Identity, DRB_ToReleaseList};
    use nextgsim_rrc::procedures::rrc_reconfiguration::{
        build_drb_radio_bearer_config, build_multi_drb_radio_bearer_config, DrbIntegrityProtection,
        DrbSpec,
    };

    fn add(psi: u8, drb_id: u8) -> RadioBearerConfig {
        build_drb_radio_bearer_config(psi, drb_id, &[1], true, DrbIntegrityProtection::Disabled)
            .expect("a signallable DRB")
    }

    fn release(drb_ids: &[u8]) -> RadioBearerConfig {
        let mut rbc = add(1, 1);
        rbc.drb_to_add_mod_list = None;
        rbc.drb_to_release_list = Some(DRB_ToReleaseList(
            drb_ids.iter().map(|&id| DRB_Identity(id)).collect(),
        ));
        rbc
    }

    fn up(psi: u8) -> UserPlaneChange {
        UserPlaneChange {
            psi,
            established: true,
        }
    }

    fn down(psi: u8) -> UserPlaneChange {
        UserPlaneChange {
            psi,
            established: false,
        }
    }

    /// #605, TS 38.331 §5.3.5.6.5 and §5.3.5.6.1: a session's first DRB
    /// establishes its user plane and its last DRB's release releases it; a
    /// reconfiguration that leaves a session with a DRB says nothing about it.
    #[test]
    fn a_sessions_first_drb_establishes_its_user_plane_and_its_last_releases_it_605() {
        let mut drbs = DrbSessions::default();
        assert_eq!(drbs.apply(&add(1, 1), false), vec![up(1)]);
        assert_eq!(drbs.apply(&add(2, 2), false), vec![up(2)]);
        assert_eq!(drbs.apply(&add(1, 1), false), vec![], "a DRB it has");
        assert_eq!(drbs.sessions(), (1 << 1) | (1 << 2));

        assert_eq!(drbs.apply(&release(&[2]), false), vec![down(2)]);
        assert_eq!(drbs.sessions(), 1 << 1, "PSI 1 is kept");
        assert_eq!(
            drbs.apply(&release(&[2, 9]), false),
            vec![],
            "§5.3.5.6.4 NOTE 1: DRBs the UE does not have"
        );
        assert_eq!(drbs.apply(&release(&[1]), false), vec![down(1)]);
        assert_eq!(drbs.sessions(), 0);
    }

    /// #605: with two DRBs (a GBR flow's, `sdap-dataplane`), a session's user
    /// plane is up once and released only with the second DRB.
    #[test]
    fn a_session_with_two_drbs_is_released_with_its_last_605() {
        let specs = [
            DrbSpec {
                drb_id: 1,
                lcid: 4,
                qfis: vec![1],
                default_drb: true,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Disabled,
            },
            DrbSpec {
                drb_id: 17,
                lcid: 20,
                qfis: vec![2],
                default_drb: false,
                sdap_header: true,
                integrity_protection: DrbIntegrityProtection::Disabled,
            },
        ];
        let rbc = build_multi_drb_radio_bearer_config(1, &specs).expect("two DRBs");
        let mut drbs = DrbSessions::default();
        assert_eq!(drbs.apply(&rbc, false), vec![up(1)], "one indication");
        assert_eq!(drbs.apply(&release(&[17]), false), vec![], "DRB 1 is left");
        assert_eq!(drbs.apply(&release(&[1]), false), vec![down(1)]);
    }

    /// #605, §5.3.5.6.1: a release and an addition for the same session in one
    /// reconfiguration (the DRB re-setup of §5.3.5.6.4 NOTE 3) indicates
    /// nothing, and a DRB modified without a `cnAssociation` keeps its session.
    #[test]
    fn a_drb_re_setup_or_modification_indicates_nothing_605() {
        let mut drbs = DrbSessions::default();
        drbs.apply(&add(1, 1), false);
        let mut both = add(1, 3);
        both.drb_to_release_list = Some(DRB_ToReleaseList(vec![DRB_Identity(1)]));
        assert_eq!(drbs.apply(&both, false), vec![]);
        assert_eq!(drbs.sessions(), 1 << 1);

        let mut modify = add(1, 3);
        modify
            .drb_to_add_mod_list
            .as_mut()
            .expect("a DRB")
            .0
            .iter_mut()
            .for_each(|d| d.cn_association = None);
        assert_eq!(drbs.apply(&modify, false), vec![]);
        assert_eq!(drbs.sessions(), 1 << 1, "DRB 3 still serves PSI 1");
    }

    /// #605, §5.3.5.11: `fullConfig` releases every DRB first, so a session the
    /// new configuration does not add is released.
    #[test]
    fn a_full_configuration_releases_the_sessions_it_does_not_add_605() {
        let mut drbs = DrbSessions::default();
        drbs.apply(&add(1, 1), false);
        drbs.apply(&add(2, 2), false);
        assert_eq!(drbs.apply(&add(2, 2), true), vec![down(1)]);
        assert_eq!(drbs.sessions(), 1 << 2);
    }

    /// #605: a new connection or a release clears the map without indications,
    /// and the next connection's first DRB of a session establishes it again.
    #[test]
    fn a_cleared_map_establishes_a_session_again_605() {
        let mut drbs = DrbSessions::default();
        drbs.apply(&add(1, 1), false);
        drbs.clear();
        assert_eq!(drbs.sessions(), 0);
        assert_eq!(drbs.apply(&add(1, 1), false), vec![up(1)]);
    }

    /// #988: a DRB that the UE has is not new when it is named again, but is after a
    /// release or a full configuration, in the same message too.
    #[test]
    fn the_drbs_that_end_and_start_988() {
        let mut drbs = DrbSessions::default();
        let changes = |released: &[i32], established: &[(i32, i32)]| DrbChanges {
            released: released.to_vec(),
            established: established.to_vec(),
        };
        assert_eq!(drbs.changes(&add(1, 1), false), changes(&[], &[(1, 1)]));
        drbs.apply(&add(1, 1), false);
        drbs.apply(&add(2, 2), false);
        assert_eq!(drbs.drb_ids(), [1, 2]);
        assert_eq!(drbs.changes(&add(1, 1), false), DrbChanges::default());
        assert_eq!(drbs.changes(&release(&[1, 9]), false), changes(&[1], &[]));
        assert_eq!(
            drbs.changes(&add(1, 1), true),
            changes(&[1, 2], &[(1, 1)]),
            "fullConfig"
        );
        let mut both = add(3, 1);
        both.drb_to_release_list = release(&[1]).drb_to_release_list;
        assert_eq!(drbs.changes(&both, false), changes(&[1], &[(1, 3)]));
    }
}
