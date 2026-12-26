//! What this gNB has told a UE about its DRBs (nextgsim #671).
//!
//! An `RRCResume` carries `fullConfig` (`fresh_rrc_resume_params`), and with it
//! the UE releases every DRB and sets up the ones the message names (TS 38.331
//! §5.3.5.11, §5.3.13.4). The NGAP task builds the DRB configuration, but the
//! RRC task sends it, so the RRC task keeps this mirror of what it sent: each
//! DRB with its PDU session, `DrbSpec` (LCID included) and RLC mode. A resume
//! restates them, so the sessions the UE had keep their user plane.
//!
//! It is built from the `RRCReconfiguration`s the RRC task sends, in the order
//! TS 38.331 §5.3.5.6 has the UE apply them: `fullConfig` (§5.3.5.11), then the
//! DRB release (§5.3.5.6.4), then the DRB addition or modification
//! (§5.3.5.6.5). A `DRB-ToAddMod` with a `pdcp-Config` sets up the DRB. One
//! without, naming a DRB already set up, changes its QoS flow mapping only
//! (#701): the PDCP and RLC configuration are Need M, so they are kept.

use std::collections::{BTreeMap, BTreeSet};

use nextgsim_rrc::codec::decode_rrc;
use nextgsim_rrc::codec::generated::{
    CellGroupConfig, DRB_ToAddModCnAssociation, RadioBearerConfig,
};
use nextgsim_rrc::procedures::drb_l2_config::DrbRlcMode;
use nextgsim_rrc::procedures::rrc_reconfiguration::{
    decode_rrc_reconfiguration, lcid_for_drb, read_drb_released_qfis, read_drb_specs, DrbSpec,
    HandoverBearerSession,
};
use tracing::warn;

/// One DRB as the UE was told it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MirroredDrb {
    psi: u8,
    spec: DrbSpec,
    rlc_mode: DrbRlcMode,
}

/// The DRBs a UE was told it has, by DRB identity.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrbMirror {
    drbs: BTreeMap<u8, MirroredDrb>,
}

impl DrbMirror {
    /// The DRBs a handover command stated (#626), which a handover-in UE has
    /// when it arrives.
    pub fn from_sessions(sessions: &[HandoverBearerSession]) -> Self {
        let drbs = sessions
            .iter()
            .flat_map(|session| {
                session.specs.iter().map(|spec| {
                    (
                        spec.drb_id,
                        MirroredDrb {
                            psi: session.pdu_session_id,
                            spec: spec.clone(),
                            rlc_mode: session.rlc_mode,
                        },
                    )
                })
            })
            .collect();
        Self { drbs }
    }

    /// Whether the UE was told of no DRB.
    pub fn is_empty(&self) -> bool {
        self.drbs.is_empty()
    }

    /// The identities of the UE's DRBs.
    pub fn drb_ids(&self) -> Vec<u8> {
        self.drbs.keys().copied().collect()
    }

    /// Record an `RRCReconfiguration` this gNB sends the UE. `rlc_mode_of`
    /// gives a PDU session's RLC mode, the gNB's configuration (#616), for a
    /// DRB set up here. A PDU that does not decode changes nothing.
    pub fn apply_reconfiguration(&mut self, pdu: &[u8], rlc_mode_of: impl Fn(u8) -> DrbRlcMode) {
        let Ok(data) = decode_rrc_reconfiguration(pdu) else {
            return;
        };
        if data.full_config {
            self.drbs.clear();
        }
        let Some(rbc) = data
            .radio_bearer_config
            .as_ref()
            .and_then(|bytes| decode_rrc::<RadioBearerConfig>(bytes).ok())
        else {
            return;
        };
        let cgc = data
            .master_cell_group
            .as_ref()
            .and_then(|bytes| decode_rrc::<CellGroupConfig>(bytes).ok());
        self.apply(&rbc, cgc.as_ref(), rlc_mode_of);
    }

    fn apply(
        &mut self,
        rbc: &RadioBearerConfig,
        cgc: Option<&CellGroupConfig>,
        rlc_mode_of: impl Fn(u8) -> DrbRlcMode,
    ) {
        if let Some(released) = rbc.drb_to_release_list.as_ref() {
            for id in &released.0 {
                self.drbs.remove(&id.0);
            }
        }
        let Some(list) = rbc.drb_to_add_mod_list.as_ref() else {
            return;
        };
        let sessions: BTreeSet<u8> = list
            .0
            .iter()
            .filter_map(|drb| match drb.cn_association.as_ref() {
                Some(DRB_ToAddModCnAssociation::Sdap_Config(sdap)) => Some(sdap.pdu_session.0),
                _ => None,
            })
            .collect();
        for psi in sessions {
            let released = read_drb_released_qfis(rbc, psi);
            for mut spec in read_drb_specs(rbc, psi) {
                let released_here: Vec<u8> = released
                    .iter()
                    .find(|(drb_id, _)| *drb_id == spec.drb_id)
                    .map(|(_, qfis)| qfis.clone())
                    .unwrap_or_default();
                // TS 37.324 §5.3.1: a QFI mapped here leaves the session's other
                // DRBs (a remap).
                for (drb_id, other) in self.drbs.iter_mut() {
                    if *drb_id != spec.drb_id && other.psi == psi {
                        other.spec.qfis.retain(|q| !spec.qfis.contains(q));
                    }
                }
                let sets_up = list
                    .0
                    .iter()
                    .any(|drb| drb.drb_identity.0 == spec.drb_id && drb.pdcp_config.is_some());
                match self.drbs.get_mut(&spec.drb_id) {
                    Some(existing) if !sets_up => {
                        // A QoS flow mapping update (#701): only the SDAP-Config.
                        for qfi in &spec.qfis {
                            if !existing.spec.qfis.contains(qfi) {
                                existing.spec.qfis.push(*qfi);
                            }
                        }
                        existing.spec.qfis.retain(|q| !released_here.contains(q));
                        existing.spec.default_drb = spec.default_drb;
                        existing.spec.sdap_header = spec.sdap_header;
                    }
                    _ => {
                        let Some(lcid) = cgc.and_then(|c| lcid_for_drb(c, spec.drb_id)) else {
                            warn!(
                                "DRB {} of PDU session {psi} is set up with no RLC bearer; \
                                 not restated on a resume",
                                spec.drb_id
                            );
                            continue;
                        };
                        spec.lcid = lcid;
                        spec.qfis.retain(|q| !released_here.contains(q));
                        self.drbs.insert(
                            spec.drb_id,
                            MirroredDrb {
                                psi,
                                spec,
                                rlc_mode: rlc_mode_of(psi),
                            },
                        );
                    }
                }
            }
        }
    }

    /// The DRBs by PDU session, in PSI and then DRB identity order, as a
    /// resume restates them.
    pub fn sessions(&self) -> Vec<HandoverBearerSession> {
        let mut by_psi: BTreeMap<u8, HandoverBearerSession> = BTreeMap::new();
        for drb in self.drbs.values() {
            by_psi
                .entry(drb.psi)
                .or_insert_with(|| HandoverBearerSession {
                    pdu_session_id: drb.psi,
                    specs: Vec::new(),
                    rlc_mode: drb.rlc_mode,
                })
                .specs
                .push(drb.spec.clone());
        }
        by_psi.into_values().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_rrc::procedures::rrc_reconfiguration::{
        build_drb_mapping_update_params, build_drb_release_reconfiguration_params,
        build_multi_drb_reconfiguration_params, encode_rrc_reconfiguration, DrbIntegrityProtection,
        DrbMappingUpdate,
    };

    fn spec(drb_id: u8, lcid: u8, qfis: &[u8], default_drb: bool) -> DrbSpec {
        DrbSpec {
            drb_id,
            lcid,
            qfis: qfis.to_vec(),
            default_drb,
            sdap_header: true,
            integrity_protection: DrbIntegrityProtection::Enabled,
        }
    }

    fn setup(psi: u8, specs: &[DrbSpec]) -> Vec<u8> {
        encode_rrc_reconfiguration(
            &build_multi_drb_reconfiguration_params(
                0,
                psi,
                specs,
                DrbRlcMode::Unacknowledged,
                None,
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn layout(mirror: &DrbMirror) -> Vec<(u8, u8, u8, Vec<u8>, bool)> {
        mirror
            .sessions()
            .into_iter()
            .flat_map(|s| {
                s.specs
                    .into_iter()
                    .map(move |d| (s.pdu_session_id, d.drb_id, d.lcid, d.qfis, d.default_drb))
            })
            .collect()
    }

    const UM: fn(u8) -> DrbRlcMode = |_| DrbRlcMode::Unacknowledged;

    /// #671: the mirror follows what the UE is told. A setup adds the DRBs with
    /// their LCIDs, a mapping update adds, remaps and releases QFIs without
    /// touching the rest, a DRB release removes the DRB, and another session's
    /// DRBs are untouched throughout.
    #[test]
    fn the_mirror_follows_the_reconfigurations_sent_671() {
        let mut mirror = DrbMirror::default();
        mirror.apply_reconfiguration(
            &setup(5, &[spec(5, 8, &[1], true), (spec(20, 23, &[2], false))]),
            UM,
        );
        mirror.apply_reconfiguration(&setup(6, &[spec(6, 9, &[1], true)]), UM);
        assert_eq!(
            layout(&mirror),
            vec![
                (5, 5, 8, vec![1], true),
                (5, 20, 23, vec![2], false),
                (6, 6, 9, vec![1], true)
            ]
        );

        // QFI 3 added to DRB 5, QFI 2 remapped from DRB 20 to DRB 5, QFI 1
        // released from DRB 5.
        let update = build_drb_mapping_update_params(
            1,
            5,
            &[DrbMappingUpdate {
                spec: spec(5, 8, &[2, 3], true),
                released_qfis: vec![1],
            }],
        )
        .unwrap();
        mirror.apply_reconfiguration(&encode_rrc_reconfiguration(&update).unwrap(), UM);
        assert_eq!(
            layout(&mirror),
            vec![
                (5, 5, 8, vec![2, 3], true),
                (5, 20, 23, vec![], false),
                (6, 6, 9, vec![1], true)
            ]
        );

        let release = encode_rrc_reconfiguration(
            &build_drb_release_reconfiguration_params(2, &[(20, 23)]).unwrap(),
        )
        .unwrap();
        mirror.apply_reconfiguration(&release, UM);
        assert_eq!(
            layout(&mirror),
            vec![(5, 5, 8, vec![2, 3], true), (6, 6, 9, vec![1], true)]
        );
    }

    /// #671: a `fullConfig` reconfiguration starts the mirror again, an
    /// undecodable PDU changes nothing, and the RLC mode is the session's.
    #[test]
    fn a_full_configuration_starts_the_mirror_again_671() {
        let mut mirror = DrbMirror::default();
        mirror.apply_reconfiguration(&setup(5, &[spec(5, 8, &[1], true)]), |_| {
            DrbRlcMode::Acknowledged
        });
        assert_eq!(mirror.sessions()[0].rlc_mode, DrbRlcMode::Acknowledged);
        mirror.apply_reconfiguration(&[0xFF, 0x00, 0x13], UM);
        assert_eq!(layout(&mirror), vec![(5, 5, 8, vec![1], true)]);

        let mut params = build_multi_drb_reconfiguration_params(
            0,
            6,
            &[spec(6, 9, &[4], true)],
            DrbRlcMode::Unacknowledged,
            None,
        )
        .unwrap();
        params.full_config = true;
        mirror.apply_reconfiguration(&encode_rrc_reconfiguration(&params).unwrap(), UM);
        assert_eq!(layout(&mirror), vec![(6, 6, 9, vec![4], true)]);
    }

    /// #671 / #626: a handover-in UE's mirror is the command's layout.
    #[test]
    fn the_mirror_of_a_handover_in_is_the_commands_layout_671() {
        let sessions = vec![HandoverBearerSession {
            pdu_session_id: 5,
            specs: vec![spec(5, 8, &[1], true)],
            rlc_mode: DrbRlcMode::Acknowledged,
        }];
        let mirror = DrbMirror::from_sessions(&sessions);
        assert_eq!(mirror.sessions(), sessions);
        assert!(!mirror.is_empty());
        assert!(DrbMirror::default().is_empty());
    }
}
