//! The Mobility Restriction List IE (TS 38.413 §9.3.1.85, #1022): the roaming and access
//! restrictions that an NG-RAN node applies when it chooses a target for a UE in
//! CM-CONNECTED (TS 23.501 §5.3.4.1).
//!
//! The Service Area Information is not kept: following the Service Area restrictions is
//! the UE's in RRC_INACTIVE and does not keep it from a cell in RRC_CONNECTED. Neither are
//! the parts about E-UTRAN and the EPC, which this node hands no UE over to.

use super::initial_ue_message::parse_nid;
use crate::codec::generated::*;

/// Position of NR in the RAT Restriction Information and in the Primary RAT Restriction.
const NR_BIT: usize = 1;

/// The tracking areas of one PLMN that are forbidden for a UE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForbiddenArea {
    /// PLMN Identity
    pub plmn_identity: [u8; 3],
    /// Tracking Area Codes
    pub tacs: Vec<[u8; 3]>,
}

/// What a Mobility Restriction List states about NR targets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MobilityRestrictions {
    /// The PLMN that serves the UE
    pub serving_plmn: [u8; 3],
    /// The NID of the serving SNPN, if it is one
    pub serving_nid: Option<u64>,
    /// The PLMNs allowed in addition to the serving one
    pub equivalent_plmns: Vec<[u8; 3]>,
    /// The PLMNs in which the UE may not use NR
    pub nr_restricted_plmns: Vec<[u8; 3]>,
    /// The forbidden tracking areas
    pub forbidden_areas: Vec<ForbiddenArea>,
}

impl MobilityRestrictions {
    /// Why a UE may not go to an NR cell of `plmn` in the tracking area `tac`. `None` when
    /// it may.
    pub fn refusal(&self, plmn: [u8; 3], tac: [u8; 3]) -> Option<&'static str> {
        if plmn != self.serving_plmn && !self.equivalent_plmns.contains(&plmn) {
            return Some("its PLMN is neither the serving nor an equivalent one");
        }
        if self.nr_restricted_plmns.contains(&plmn) {
            return Some("NR is restricted in its PLMN");
        }
        self.forbidden_areas
            .iter()
            .any(|area| area.plmn_identity == plmn && area.tacs.contains(&tac))
            .then_some("its tracking area is forbidden")
    }
}

fn octets<const N: usize>(value: &[u8]) -> [u8; N] {
    // Both sizes used here are fixed in the ASN.1, so the decoder has checked them.
    value.try_into().unwrap_or([0; N])
}

/// Whether NR is restricted. The Extended RAT Restriction Information replaces the RAT
/// Restriction Information when it is there.
fn restricts_nr(item: &RATRestrictions_Item) -> bool {
    use RATRestrictions_ItemIE_Extensions_EntryExtensionValue::Id_ExtendedRATRestrictionInformation;
    let extended = item.ie_extensions.iter().flat_map(|ext| &ext.0).next();
    let bits = match extended.map(|entry| &entry.extension_value) {
        Some(Id_ExtendedRATRestrictionInformation(info)) => &info.primary_rat_restriction.0,
        None => &item.rat_restriction_information.0,
    };
    bits.get(NR_BIT).is_some_and(|bit| *bit)
}

/// Reads a Mobility Restriction List IE.
pub fn parse_mobility_restriction_list(list: &MobilityRestrictionList) -> MobilityRestrictions {
    use MobilityRestrictionListIE_Extensions_EntryExtensionValue::Id_NPN_MobilityInformation;
    MobilityRestrictions {
        serving_plmn: octets(&list.serving_plmn.0),
        serving_nid: list.ie_extensions.iter().flat_map(|ext| &ext.0).find_map(
            |entry| match &entry.extension_value {
                Id_NPN_MobilityInformation(NPN_MobilityInformation::SNPN_MobilityInformation(
                    snpn,
                )) => Some(parse_nid(&snpn.serving_nid)),
                _ => None,
            },
        ),
        equivalent_plmns: list
            .equivalent_plm_ns
            .iter()
            .flat_map(|plmns| &plmns.0)
            .map(|plmn| octets(&plmn.0))
            .collect(),
        nr_restricted_plmns: list
            .rat_restrictions
            .iter()
            .flat_map(|items| &items.0)
            .filter(|item| restricts_nr(item))
            .map(|item| octets(&item.plmn_identity.0))
            .collect(),
        forbidden_areas: list
            .forbidden_area_information
            .iter()
            .flat_map(|items| &items.0)
            .map(|item| ForbiddenArea {
                plmn_identity: octets(&item.plmn_identity.0),
                tacs: item
                    .forbidden_ta_cs
                    .0
                    .iter()
                    .map(|t| octets(&t.0))
                    .collect(),
            })
            .collect(),
    }
}

/// Builds the IE as an AMF does. This repository has no AMF: for the tests of the gNB,
/// like [`super::handover::build_handover_request`].
pub fn build_mobility_restriction_list(value: &MobilityRestrictions) -> MobilityRestrictionList {
    let plmn = |octets: &[u8; 3]| PLMNIdentity(octets.to_vec());
    let list = |empty: bool| (!empty).then_some(());
    MobilityRestrictionList {
        serving_plmn: plmn(&value.serving_plmn),
        equivalent_plm_ns: list(value.equivalent_plmns.is_empty())
            .map(|()| EquivalentPLMNs(value.equivalent_plmns.iter().map(plmn).collect())),
        rat_restrictions: list(value.nr_restricted_plmns.is_empty()).map(|()| {
            RATRestrictions(
                value
                    .nr_restricted_plmns
                    .iter()
                    .map(|restricted| RATRestrictions_Item {
                        plmn_identity: plmn(restricted),
                        rat_restriction_information: RATRestrictionInformation(
                            (0..8).map(|bit| bit == NR_BIT).collect(),
                        ),
                        ie_extensions: None,
                    })
                    .collect(),
            )
        }),
        forbidden_area_information: list(value.forbidden_areas.is_empty()).map(|()| {
            ForbiddenAreaInformation(
                value
                    .forbidden_areas
                    .iter()
                    .map(|area| ForbiddenAreaInformation_Item {
                        plmn_identity: plmn(&area.plmn_identity),
                        forbidden_ta_cs: ForbiddenTACs(
                            area.tacs.iter().map(|tac| TAC(tac.to_vec())).collect(),
                        ),
                        ie_extensions: None,
                    })
                    .collect(),
            )
        }),
        service_area_information: None,
        ie_extensions: value.serving_nid.map(|nid| {
            MobilityRestrictionListIE_Extensions(vec![MobilityRestrictionListIE_Extensions_Entry {
                id: ProtocolExtensionID(ID_NPN_MOBILITY_INFORMATION),
                criticality: Criticality(Criticality::REJECT),
                extension_value:
                    MobilityRestrictionListIE_Extensions_EntryExtensionValue::Id_NPN_MobilityInformation(
                        NPN_MobilityInformation::SNPN_MobilityInformation(
                            SNPN_MobilityInformation {
                                serving_nid: super::initial_ue_message::build_nid(nid),
                                ie_extensions: None,
                            },
                        ),
                    ),
            }])
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_aper, encode_aper};

    const HOME: [u8; 3] = [0x99, 0xF9, 0x07];
    const EQUIVALENT: [u8; 3] = [0x00, 0xF1, 0x10];
    const OTHER: [u8; 3] = [0x62, 0xF2, 0x10];

    fn restrictions() -> MobilityRestrictions {
        MobilityRestrictions {
            serving_plmn: HOME,
            serving_nid: Some(0x7AB_0123_4567),
            equivalent_plmns: vec![EQUIVALENT],
            nr_restricted_plmns: vec![EQUIVALENT],
            forbidden_areas: vec![ForbiddenArea {
                plmn_identity: HOME,
                tacs: vec![[0, 0, 7], [0, 1, 0]],
            }],
        }
    }

    #[test]
    fn the_list_is_read_as_it_was_built() {
        for value in [
            restrictions(),
            MobilityRestrictions {
                serving_plmn: HOME,
                serving_nid: None,
                equivalent_plmns: Vec::new(),
                nr_restricted_plmns: Vec::new(),
                forbidden_areas: Vec::new(),
            },
        ] {
            let bytes = encode_aper(&build_mobility_restriction_list(&value)).expect("encode");
            let list: MobilityRestrictionList = decode_aper(&bytes).expect("decode");
            assert_eq!(parse_mobility_restriction_list(&list), value);
        }
    }

    #[test]
    fn a_target_needs_an_allowed_plmn_rat_and_tracking_area() {
        let mut list = restrictions();
        assert_eq!(list.refusal(HOME, [0, 0, 1]), None);
        for tac in [[0, 0, 7], [0, 1, 0]] {
            assert!(list.refusal(HOME, tac).unwrap().contains("tracking area"));
        }
        assert!(list.refusal(OTHER, [0, 0, 1]).unwrap().contains("PLMN"));
        assert!(list.refusal(EQUIVALENT, [0, 0, 1]).unwrap().contains("NR"));
        // The TAC is forbidden in the other PLMN only
        list.nr_restricted_plmns.clear();
        assert_eq!(list.refusal(EQUIVALENT, [0, 0, 7]), None);
    }

    /// Bit 1 is NR, and the extended information is used in place of the other.
    #[test]
    fn the_rat_restriction_is_that_of_nr() {
        let info = |bits: u8| {
            RATRestrictionInformation((0..8).map(|i| bits >> (7 - i) & 1 == 1).collect())
        };
        let mut item = RATRestrictions_Item {
            plmn_identity: PLMNIdentity(HOME.to_vec()),
            rat_restriction_information: info(0b0100_0000),
            ie_extensions: None,
        };
        assert!(restricts_nr(&item));
        item.rat_restriction_information = info(0b1011_1110);
        assert!(!restricts_nr(&item));
        for (primary, restricted) in [(0b0100_0000u8, true), (0b1011_1111, false)] {
            // The opposite of what the extended information states
            item.rat_restriction_information = info(!primary);
            item.ie_extensions = Some(RATRestrictions_ItemIE_Extensions(vec![
                RATRestrictions_ItemIE_Extensions_Entry {
                    id: ProtocolExtensionID(ID_EXTENDED_RAT_RESTRICTION_INFORMATION),
                    criticality: Criticality(Criticality::IGNORE),
                    extension_value: RATRestrictions_ItemIE_Extensions_EntryExtensionValue::Id_ExtendedRATRestrictionInformation(
                        ExtendedRATRestrictionInformation {
                            primary_rat_restriction: ExtendedRATRestrictionInformationPrimaryRATRestriction(info(primary).0),
                            secondary_rat_restriction: ExtendedRATRestrictionInformationSecondaryRATRestriction(info(0).0),
                            ie_extensions: None,
                        },
                    ),
                },
            ]));
            assert_eq!(restricts_nr(&item), restricted);
        }
    }
}
