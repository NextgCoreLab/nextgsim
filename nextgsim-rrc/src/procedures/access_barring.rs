//! The access barring information of SIB1 (`uac-BarringInfo`, TS 38.331 §6.2.2, §6.3.2),
//! which the unified access control of the UE reads (§5.3.14).
//!
//! Not modelled: `uac-AccessCategory1-SelectionAssistanceInfo` (the UE has no access attempts
//! of access category 1) and the factor for access identity 3 of `uac-BarringInfo-v1700` (the
//! UE does not use disaster roaming with it). They are not sent, and are ignored when received.

use super::system_information::SystemInformationError;
use crate::codec::generated::*;
use bitvec::prelude::*;

/// The values of `uac-BarringFactor`, in percent, in the order of the enumeration.
pub const UAC_BARRING_FACTORS_PERCENT: [u8; 16] =
    [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95];

/// The values of `uac-BarringTime`, in seconds, in the order of the enumeration.
pub const UAC_BARRING_TIMES_S: [u16; 8] = [4, 8, 16, 32, 64, 128, 256, 512];

/// The access identities of `uac-BarringForAccessIdentity`, from its leftmost bit.
pub const UAC_ACCESS_IDENTITIES: [u8; 7] = [1, 2, 11, 12, 13, 14, 15];

/// `maxBarringInfoSet`: the most entries of `uac-BarringInfoSetList`.
pub const MAX_UAC_BARRING_INFO_SETS: usize = 8;

/// The highest access category that SIB1 can bar (`maxAccessCat-1`); category 0 has no entry.
pub const MAX_UAC_ACCESS_CATEGORY: u8 = 63;

/// `uac-BarringInfo` of SIB1.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UacBarringInfo {
    /// `uac-BarringInfoSetList`, which the indices of the entries refer to, from 1
    pub info_sets: Vec<UacBarringInfoSet>,
    /// `uac-BarringForCommon`: the entries for each PLMN without one of its own; empty when absent
    pub common: Vec<UacCategoryBarring>,
    /// `uac-BarringPerPLMN-List`
    pub per_plmn: Vec<UacPlmnBarring>,
}

/// `UAC-BarringInfoSet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UacBarringInfoSet {
    /// `uac-BarringFactor`: the probability that an access attempt is allowed, in percent
    pub factor_percent: u8,
    /// `uac-BarringTime` in seconds
    pub time_s: u16,
    /// The access identities whose bit in `uac-BarringForAccessIdentity` is one: they take the
    /// check like access identity 0. Those not listed are always allowed.
    pub checked_identities: Vec<u8>,
}

/// `UAC-BarringPerCat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UacCategoryBarring {
    /// Access category (1 to 63)
    pub access_category: u8,
    /// Index into [`UacBarringInfo::info_sets`], from 1. An index without an entry bars nothing.
    pub info_set_index: u8,
}

/// `UAC-BarringPerPLMN`: replaces [`UacBarringInfo::common`] for one PLMN.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UacPlmnBarring {
    /// `plmn-IdentityIndex`: the place of the PLMN in SIB1, from 1 across all its entries
    pub plmn_identity_index: u8,
    /// The barred access categories; empty when `uac-ACBarringListType` is absent. The implicit
    /// list, which has an index for each category, is read into the same form.
    pub categories: Vec<UacCategoryBarring>,
}

impl UacBarringInfo {
    /// The barring that applies to an access category in the PLMN at `plmn_identity_index` of
    /// SIB1 (TS 38.331 §5.3.14.2): an entry for the PLMN replaces the common ones, also when it
    /// says nothing about the category. `None` means that the access is allowed.
    pub fn barring_for(
        &self,
        plmn_identity_index: Option<u8>,
        access_category: u8,
    ) -> Option<&UacBarringInfoSet> {
        let categories = self
            .per_plmn
            .iter()
            .find(|entry| Some(entry.plmn_identity_index) == plmn_identity_index)
            .map_or(&self.common, |entry| &entry.categories);
        let index = categories
            .iter()
            .find(|entry| entry.access_category == access_category)?
            .info_set_index;
        self.info_sets.get(usize::from(index).checked_sub(1)?)
    }
}

fn invalid(what: String) -> SystemInformationError {
    SystemInformationError::InvalidFieldValue(what)
}

fn build_categories(
    categories: &[UacCategoryBarring],
) -> Result<Option<UAC_BarringPerCatList>, SystemInformationError> {
    if categories.is_empty() {
        return Ok(None);
    }
    if categories.len() > usize::from(MAX_UAC_ACCESS_CATEGORY) {
        return Err(invalid(format!(
            "{} entries of uac-BarringPerCatList; at most {MAX_UAC_ACCESS_CATEGORY}",
            categories.len()
        )));
    }
    categories
        .iter()
        .map(|entry| {
            if !(1..=MAX_UAC_ACCESS_CATEGORY).contains(&entry.access_category) {
                return Err(invalid(format!(
                    "access category {} is not between 1 and {MAX_UAC_ACCESS_CATEGORY}",
                    entry.access_category
                )));
            }
            if !(1..=MAX_UAC_BARRING_INFO_SETS).contains(&usize::from(entry.info_set_index)) {
                return Err(invalid(format!(
                    "uac-barringInfoSetIndex {} is not between 1 and {MAX_UAC_BARRING_INFO_SETS}",
                    entry.info_set_index
                )));
            }
            Ok(UAC_BarringPerCat {
                access_category: UAC_BarringPerCatAccessCategory(entry.access_category),
                uac_barring_info_set_index: UAC_BarringInfoSetIndex(entry.info_set_index),
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(|list| Some(UAC_BarringPerCatList(list)))
}

fn build_info_set(set: &UacBarringInfoSet) -> Result<UAC_BarringInfoSet, SystemInformationError> {
    let factor = UAC_BARRING_FACTORS_PERCENT
        .iter()
        .position(|value| *value == set.factor_percent)
        .ok_or_else(|| {
            invalid(format!(
                "uac-BarringFactor {} % is not one of {UAC_BARRING_FACTORS_PERCENT:?}",
                set.factor_percent
            ))
        })?;
    let time = UAC_BARRING_TIMES_S
        .iter()
        .position(|value| *value == set.time_s)
        .ok_or_else(|| {
            invalid(format!(
                "uac-BarringTime {} s is not one of {UAC_BARRING_TIMES_S:?}",
                set.time_s
            ))
        })?;
    if let Some(identity) = set
        .checked_identities
        .iter()
        .find(|identity| !UAC_ACCESS_IDENTITIES.contains(identity))
    {
        return Err(invalid(format!(
            "access identity {identity} is not one of {UAC_ACCESS_IDENTITIES:?}"
        )));
    }
    let identities: BitVec<u8, Msb0> = UAC_ACCESS_IDENTITIES
        .iter()
        .map(|identity| set.checked_identities.contains(identity))
        .collect();
    Ok(UAC_BarringInfoSet {
        // Both positions are below 16.
        uac_barring_factor: UAC_BarringInfoSetUac_BarringFactor(factor as u8),
        uac_barring_time: UAC_BarringInfoSetUac_BarringTime(time as u8),
        uac_barring_for_access_identity: UAC_BarringInfoSetUac_BarringForAccessIdentity(identities),
    })
}

/// The `uac-BarringInfo` of SIB1 for `info`, or why it cannot be encoded.
pub(super) fn build_uac_barring_info(
    info: &UacBarringInfo,
) -> Result<SIB1Uac_BarringInfo, SystemInformationError> {
    if !(1..=MAX_UAC_BARRING_INFO_SETS).contains(&info.info_sets.len()) {
        return Err(invalid(format!(
            "{} entries of uac-BarringInfoSetList, not 1 to {MAX_UAC_BARRING_INFO_SETS}",
            info.info_sets.len()
        )));
    }
    if info.per_plmn.len() > 12 {
        return Err(invalid(format!(
            "{} entries of uac-BarringPerPLMN-List; at most 12",
            info.per_plmn.len()
        )));
    }
    let per_plmn = info
        .per_plmn
        .iter()
        .map(|entry| {
            if !(1..=12).contains(&entry.plmn_identity_index) {
                return Err(invalid(format!(
                    "plmn-IdentityIndex {} is not between 1 and 12",
                    entry.plmn_identity_index
                )));
            }
            Ok(UAC_BarringPerPLMN {
                plmn_identity_index: UAC_BarringPerPLMNPlmn_IdentityIndex(
                    entry.plmn_identity_index,
                ),
                uac_ac_barring_list_type: build_categories(&entry.categories)?
                    .map(UAC_BarringPerPLMNUac_ACBarringListType::Uac_ExplicitACBarringList),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(SIB1Uac_BarringInfo {
        uac_barring_for_common: build_categories(&info.common)?,
        uac_barring_per_plmn_list: (!per_plmn.is_empty())
            .then_some(UAC_BarringPerPLMN_List(per_plmn)),
        uac_barring_info_set_list: UAC_BarringInfoSetList(
            info.info_sets
                .iter()
                .map(build_info_set)
                .collect::<Result<_, _>>()?,
        ),
        uac_access_category1_selection_assistance_info: None,
    })
}

fn parse_categories(list: &UAC_BarringPerCatList) -> Vec<UacCategoryBarring> {
    list.0
        .iter()
        .map(|entry| UacCategoryBarring {
            access_category: entry.access_category.0,
            info_set_index: entry.uac_barring_info_set_index.0,
        })
        .collect()
}

fn parse_info_set(set: &UAC_BarringInfoSet) -> Result<UacBarringInfoSet, SystemInformationError> {
    let factor = set.uac_barring_factor.0;
    let time = set.uac_barring_time.0;
    Ok(UacBarringInfoSet {
        factor_percent: *UAC_BARRING_FACTORS_PERCENT
            .get(usize::from(factor))
            .ok_or_else(|| invalid(format!("uac-BarringFactor {factor}")))?,
        time_s: *UAC_BARRING_TIMES_S
            .get(usize::from(time))
            .ok_or_else(|| invalid(format!("uac-BarringTime {time}")))?,
        checked_identities: UAC_ACCESS_IDENTITIES
            .iter()
            .zip(set.uac_barring_for_access_identity.0.iter())
            .filter_map(|(identity, bit)| bit.then_some(*identity))
            .collect(),
    })
}

/// Reads the `uac-BarringInfo` of a received SIB1.
pub(super) fn parse_uac_barring_info(
    info: &SIB1Uac_BarringInfo,
) -> Result<UacBarringInfo, SystemInformationError> {
    use UAC_BarringPerPLMNUac_ACBarringListType as ListType;
    Ok(UacBarringInfo {
        info_sets: info
            .uac_barring_info_set_list
            .0
            .iter()
            .map(parse_info_set)
            .collect::<Result<_, _>>()?,
        common: info
            .uac_barring_for_common
            .as_ref()
            .map(parse_categories)
            .unwrap_or_default(),
        per_plmn: info
            .uac_barring_per_plmn_list
            .iter()
            .flat_map(|list| &list.0)
            .map(|entry| UacPlmnBarring {
                plmn_identity_index: entry.plmn_identity_index.0,
                categories: match &entry.uac_ac_barring_list_type {
                    None => Vec::new(),
                    Some(ListType::Uac_ExplicitACBarringList(list)) => parse_categories(list),
                    Some(ListType::Uac_ImplicitACBarringList(list)) => (1u8..)
                        .zip(&list.0)
                        .map(|(access_category, index)| UacCategoryBarring {
                            access_category,
                            info_set_index: index.0,
                        })
                        .collect(),
                },
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_rrc, encode_rrc};

    fn entry(access_category: u8, info_set_index: u8) -> UacCategoryBarring {
        UacCategoryBarring {
            access_category,
            info_set_index,
        }
    }

    fn set(factor_percent: u8, time_s: u16, checked_identities: &[u8]) -> UacBarringInfoSet {
        UacBarringInfoSet {
            factor_percent,
            time_s,
            checked_identities: checked_identities.to_vec(),
        }
    }

    fn over_the_wire(info: &UacBarringInfo) -> UacBarringInfo {
        let bytes = encode_rrc(&build_uac_barring_info(info).expect("valid")).expect("encodes");
        let decoded: SIB1Uac_BarringInfo = decode_rrc(&bytes).expect("decodes");
        parse_uac_barring_info(&decoded).expect("readable")
    }

    #[test]
    fn every_value_of_the_barring_information_comes_back_from_the_wire() {
        for factor in UAC_BARRING_FACTORS_PERCENT {
            for time in UAC_BARRING_TIMES_S {
                let info = UacBarringInfo {
                    info_sets: vec![set(factor, time, &[1, 12, 15]), set(95, 4, &[])],
                    common: vec![entry(1, 1), entry(63, 8)],
                    per_plmn: vec![
                        UacPlmnBarring {
                            plmn_identity_index: 1,
                            categories: vec![entry(7, 2)],
                        },
                        UacPlmnBarring {
                            plmn_identity_index: 12,
                            categories: vec![],
                        },
                    ],
                };
                assert_eq!(over_the_wire(&info), info);
            }
        }
    }

    /// The enumerations and the bit order, against the generated names and the field
    /// description: the leftmost bit is access identity 1, the last one 15.
    #[test]
    fn the_barring_parameters_have_the_specified_code_points() {
        let built = build_info_set(&set(50, 512, &[1, 11])).expect("valid");
        assert_eq!(
            built.uac_barring_factor.0,
            UAC_BarringInfoSetUac_BarringFactor::P50
        );
        assert_eq!(
            built.uac_barring_time.0,
            UAC_BarringInfoSetUac_BarringTime::S512
        );
        assert_eq!(
            built.uac_barring_for_access_identity.0,
            bitvec![u8, Msb0; 1, 0, 1, 0, 0, 0, 0]
        );
    }

    #[test]
    fn an_implicit_list_has_an_index_for_each_category() {
        let implicit = (1..=63).map(|category| UAC_BarringInfoSetIndex(1 + category % 8));
        let mut built = build_uac_barring_info(&UacBarringInfo {
            info_sets: vec![set(0, 4, &[])],
            ..UacBarringInfo::default()
        })
        .expect("valid");
        built.uac_barring_per_plmn_list = Some(UAC_BarringPerPLMN_List(vec![UAC_BarringPerPLMN {
            plmn_identity_index: UAC_BarringPerPLMNPlmn_IdentityIndex(1),
            uac_ac_barring_list_type: Some(
                UAC_BarringPerPLMNUac_ACBarringListType::Uac_ImplicitACBarringList(
                    UAC_BarringPerPLMNUac_ACBarringListType_uac_ImplicitACBarringList(
                        implicit.collect(),
                    ),
                ),
            ),
        }]));
        let bytes = encode_rrc(&built).expect("encodes");
        let info = parse_uac_barring_info(&decode_rrc(&bytes).expect("decodes")).expect("readable");
        assert_eq!(info.per_plmn[0].categories.len(), 63);
        assert_eq!(info.per_plmn[0].categories[0], entry(1, 2));
        assert_eq!(info.per_plmn[0].categories[62], entry(63, 8));
        assert!(info.barring_for(Some(1), 8).is_some(), "index 1");
        assert!(info.barring_for(Some(1), 1).is_none(), "index 2: no entry");
    }

    /// TS 38.331 §5.3.14.2: the entry of the PLMN counts, also when it is silent, else the
    /// common one; without an entry or a set the access is allowed.
    #[test]
    fn the_entry_of_the_plmn_replaces_the_common_one() {
        let info = UacBarringInfo {
            info_sets: vec![set(0, 4, &[]), set(50, 8, &[])],
            common: vec![entry(3, 1), entry(7, 3)],
            per_plmn: vec![
                UacPlmnBarring {
                    plmn_identity_index: 1,
                    categories: vec![entry(3, 2)],
                },
                UacPlmnBarring {
                    plmn_identity_index: 2,
                    categories: vec![],
                },
            ],
        };
        let factor = |plmn, category| {
            info.barring_for(plmn, category)
                .map(|set| set.factor_percent)
        };
        assert_eq!(factor(Some(1), 3), Some(50));
        assert_eq!(factor(Some(2), 3), None, "an entry without a list");
        assert_eq!(factor(Some(3), 3), Some(0), "no entry: the common one");
        assert_eq!(factor(None, 3), Some(0));
        assert_eq!(factor(None, 7), None, "an index without a set");
        assert_eq!(factor(None, 8), None, "no entry for the category");
    }

    #[test]
    fn values_outside_the_schema_are_refused() {
        let good = UacBarringInfo {
            info_sets: vec![set(50, 8, &[1])],
            common: vec![entry(3, 1)],
            per_plmn: vec![],
        };
        assert!(build_uac_barring_info(&good).is_ok());
        let bad = [
            ("factor", {
                let mut i = good.clone();
                i.info_sets[0].factor_percent = 35;
                i
            }),
            ("time", {
                let mut i = good.clone();
                i.info_sets[0].time_s = 5;
                i
            }),
            ("identity", {
                let mut i = good.clone();
                i.info_sets[0].checked_identities = vec![3];
                i
            }),
            ("no set", {
                let mut i = good.clone();
                i.info_sets.clear();
                i
            }),
            ("nine sets", {
                let mut i = good.clone();
                i.info_sets = vec![set(50, 8, &[]); 9];
                i
            }),
            ("category 0", {
                let mut i = good.clone();
                i.common[0].access_category = 0;
                i
            }),
            ("category 64", {
                let mut i = good.clone();
                i.common[0].access_category = 64;
                i
            }),
            ("index 9", {
                let mut i = good.clone();
                i.common[0].info_set_index = 9;
                i
            }),
            ("index 0", {
                let mut i = good.clone();
                i.common[0].info_set_index = 0;
                i
            }),
            ("PLMN 13", {
                let mut i = good.clone();
                i.per_plmn = vec![UacPlmnBarring {
                    plmn_identity_index: 13,
                    categories: vec![],
                }];
                i
            }),
        ];
        for (what, info) in bad {
            assert!(build_uac_barring_info(&info).is_err(), "{what}");
        }
    }
}
