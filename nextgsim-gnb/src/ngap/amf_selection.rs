//! Choice of the AMF for a new NGAP UE association (TS 23.501 §6.3.5, §5.19.3).

use std::collections::HashMap;

use nextgsim_ngap::procedures::{RrcEstablishmentCauseValue, SNssai};
use tracing::warn;

use super::amf_context::{AmfIdentity, NgapAmfContext};
use crate::tasks::RegisteredAmf;

/// What the choice depends on.
#[derive(Debug, Clone, Copy)]
pub struct NewUe<'a> {
    /// PLMN of the cell
    pub plmn: [u8; 3],
    /// Slices requested in RRC
    pub requested: &'a [SNssai],
    /// The AMF that the UE is registered with, if it named one in RRC
    pub registered: Option<&'a RegisteredAmf>,
    /// RRC establishment cause
    pub cause: RrcEstablishmentCauseValue,
}

/// Result of [`AmfSelector::select`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmfChoice {
    /// The UE goes to this association.
    Selected(i32),
    /// Every AMF that could take the UE is overloaded and refuses it now.
    Overloaded,
    /// No AMF can take the UE.
    NoAmf,
}

/// An AMF, which may have more than one association (TS 38.412 §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum AmfKey {
    Guami(AmfIdentity),
    /// An association that has not named a GUAMI
    Association(i32),
}

/// One AMF and its associations, lowest first.
struct Candidate {
    key: AmfKey,
    associations: Vec<i32>,
    weight: i64,
}

/// Selects AMFs and remembers how the load is spread.
#[derive(Debug, Default)]
pub struct AmfSelector {
    /// Smooth weighted round-robin: how far each AMF is behind its share
    behind: HashMap<AmfKey, i64>,
}

impl AmfSelector {
    /// Selects the AMF for `ue`; `load` gives the number of UEs on an association.
    ///
    /// 1. The AMF that the UE is registered with, whatever its capacity. When it
    ///    is overloaded and refuses the UE, no other AMF is asked: none has the
    ///    context of the UE.
    /// 2. Another AMF of that AMF Set.
    /// 3. As for a UE that is not registered: the AMFs that support all requested
    ///    slices or, when there is none, all AMFs, so that the UE can still attach
    ///    and the AMF decides on the slices.
    ///
    /// In 2 and 3 each AMF gets UEs in proportion to its Relative AMF Capacity,
    /// and an AMF that refuses the UE because of overload is passed over.
    pub fn select(
        &mut self,
        contexts: &mut HashMap<i32, NgapAmfContext>,
        load: impl Fn(i32) -> usize,
        ue: &NewUe<'_>,
    ) -> AmfChoice {
        let mut refused = Vec::new();
        if let Some(registered) = ue.registered {
            let own = candidates(contexts, |ctx| ctx.serves(registered));
            if !own.is_empty() {
                return self
                    .pick(own, contexts, &load, ue, &mut refused)
                    .map_or(AmfChoice::Overloaded, AmfChoice::Selected);
            }
            let same_set = candidates(contexts, |ctx| ctx.serves_set_of(registered));
            if let Some(id) = self.pick(same_set, contexts, &load, ue, &mut refused) {
                return AmfChoice::Selected(id);
            }
        }

        let supports = |ctx: &NgapAmfContext| {
            ue.requested
                .iter()
                .all(|slice| ctx.supports_snssai(&ue.plmn, slice))
        };
        let mut usable = candidates(contexts, |ctx| ctx.takes_new_ues() && supports(ctx));
        if usable.is_empty() && !ue.requested.is_empty() {
            warn!(
                "No AMF supports the requested S-NSSAIs {:?} in PLMN {:02x?}: selecting among all",
                ue.requested, ue.plmn
            );
            usable = candidates(contexts, NgapAmfContext::takes_new_ues);
        }
        match self.pick(usable, contexts, &load, ue, &mut refused) {
            Some(id) => AmfChoice::Selected(id),
            None if refused.is_empty() => AmfChoice::NoAmf,
            None => AmfChoice::Overloaded,
        }
    }

    /// The least loaded association of the AMF whose turn it is and that admits
    /// the UE. AMFs that do not are added to `refused`, and are not asked twice.
    fn pick(
        &mut self,
        mut candidates: Vec<Candidate>,
        contexts: &mut HashMap<i32, NgapAmfContext>,
        load: &impl Fn(i32) -> usize,
        ue: &NewUe<'_>,
        refused: &mut Vec<AmfKey>,
    ) -> Option<i32> {
        candidates.retain(|c| !refused.contains(&c.key));
        while !candidates.is_empty() {
            let candidate = candidates.remove(self.next(&candidates));
            let association = candidate
                .associations
                .iter()
                .copied()
                .min_by_key(|id| (load(*id), *id))?;
            let admitted = contexts
                .get_mut(&association)
                .is_some_and(|ctx| ctx.admit_initial_ue_message(ue.cause, ue.requested));
            if admitted {
                return Some(association);
            }
            refused.push(candidate.key);
        }
        None
    }

    /// Whose turn it is. Over many calls each candidate gets its weight's share. A
    /// candidate of capacity 0 gets none while another one has more (TS 23.501
    /// §5.19.3).
    fn next(&mut self, candidates: &[Candidate]) -> usize {
        let idle = candidates.iter().all(|c| c.weight == 0);
        let weight = |c: &Candidate| if idle { 1 } else { c.weight };
        let total: i64 = candidates.iter().map(weight).sum();
        let mut best: Option<(i64, usize)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if weight(candidate) == 0 {
                continue;
            }
            let behind = self.behind.entry(candidate.key).or_insert(0);
            *behind += weight(candidate);
            if best.is_none_or(|(most, _)| *behind > most) {
                best = Some((*behind, index));
            }
        }
        let index = best.map_or(0, |(_, index)| index);
        if let Some(behind) = self.behind.get_mut(&candidates[index].key) {
            *behind -= total;
        }
        index
    }
}

/// The AMFs with an association that serves the cell and passes `usable`, in the
/// order of their lowest association.
fn candidates(
    contexts: &HashMap<i32, NgapAmfContext>,
    usable: impl Fn(&NgapAmfContext) -> bool,
) -> Vec<Candidate> {
    let mut associations: Vec<&NgapAmfContext> = contexts
        .values()
        .filter(|ctx| ctx.is_selectable() && usable(ctx))
        .collect();
    associations.sort_by_key(|ctx| ctx.ctx_id);
    let mut amfs: Vec<Candidate> = Vec::new();
    for ctx in associations {
        let key = ctx
            .amf_identity()
            .map_or(AmfKey::Association(ctx.ctx_id), AmfKey::Guami);
        let weight = i64::from(ctx.relative_capacity);
        match amfs.iter_mut().find(|amf| amf.key == key) {
            Some(amf) => {
                amf.associations.push(ctx.ctx_id);
                amf.weight = amf.weight.max(weight);
            }
            None => amfs.push(Candidate {
                key,
                associations: vec![ctx.ctx_id],
                weight,
            }),
        }
    }
    amfs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ngap::amf_context::AmfState;
    use nextgsim_ngap::procedures::{Guami, OverloadData, PlmnSupportItem, ServedGuamiItem};

    const PLMN: [u8; 3] = [0x00, 0xf1, 0x10];

    /// Associations with these set, pointer and capacity, numbered from 1.
    fn amfs(list: &[(u16, u8, u8)]) -> HashMap<i32, NgapAmfContext> {
        (1..)
            .zip(list)
            .map(|(id, &(amf_set_id, amf_pointer, capacity))| {
                let mut ctx = NgapAmfContext::new(id);
                ctx.state = AmfState::Ready;
                ctx.relative_capacity = capacity;
                ctx.set_served_guamis(vec![ServedGuamiItem {
                    guami: Guami {
                        plmn_identity: PLMN,
                        amf_region_id: 1,
                        amf_set_id,
                        amf_pointer,
                    },
                    backup_amf_name: None,
                }]);
                (id, ctx)
            })
            .collect()
    }

    fn new_ue(registered: Option<&RegisteredAmf>) -> NewUe<'_> {
        NewUe {
            plmn: PLMN,
            requested: &[],
            registered,
            cause: RrcEstablishmentCauseValue::MoSignalling,
        }
    }

    fn registered(amf_set_id: u16, amf_pointer: u8) -> RegisteredAmf {
        RegisteredAmf {
            plmn: None,
            amf_region_id: None,
            amf_set_id,
            amf_pointer,
            tmsi: None,
        }
    }

    /// How many of `count` UEs each association gets.
    fn spread(
        contexts: &mut HashMap<i32, NgapAmfContext>,
        ue: &NewUe<'_>,
        count: usize,
    ) -> HashMap<i32, usize> {
        let mut selector = AmfSelector::default();
        let mut got = HashMap::new();
        for _ in 0..count {
            if let AmfChoice::Selected(id) = selector.select(contexts, |_| 0, ue) {
                *got.entry(id).or_insert(0) += 1;
            }
        }
        got
    }

    /// #872: UEs are shared out in proportion to the capacity.
    #[test]
    fn new_ues_are_shared_out_by_capacity_872() {
        for (capacities, expected) in [
            ([200, 100], vec![(1, 20), (2, 10)]),
            ([100, 100], vec![(1, 15), (2, 15)]),
            ([255, 0], vec![(1, 30)]),
            ([0, 0], vec![(1, 15), (2, 15)]),
        ] {
            let mut contexts = amfs(&[(1, 1, capacities[0]), (1, 2, capacities[1])]);
            let got = spread(&mut contexts, &new_ue(None), 30);
            assert_eq!(got, expected.into_iter().collect(), "{capacities:?}");
        }
    }

    /// #872: two associations of one AMF do not double its share.
    #[test]
    fn a_second_association_does_not_add_to_the_share_872() {
        let mut contexts = amfs(&[(1, 1, 100), (1, 1, 100), (1, 2, 100)]);
        let got = spread(&mut contexts, &new_ue(None), 30);
        assert_eq!(got.get(&3), Some(&15));
    }

    /// #871: the AMF of a registered UE, then one of its set, then any.
    #[test]
    fn a_registered_ue_keeps_its_amf_or_its_set_871() {
        let list = [(1, 1, 255), (2, 1, 1), (2, 2, 1)];
        let own = registered(2, 1);
        let ue = new_ue(Some(&own));
        let all = |id| HashMap::from([(id, 10)]);

        let mut contexts = amfs(&list);
        assert_eq!(spread(&mut contexts, &ue, 10), all(2));
        contexts.get_mut(&2).unwrap().on_association_down();
        assert_eq!(spread(&mut contexts, &ue, 10), all(3));
        contexts.get_mut(&3).unwrap().on_association_down();
        assert_eq!(spread(&mut contexts, &ue, 10), all(1));

        // The same when the GUAMI is reported as unavailable
        let mut contexts = amfs(&list);
        let ctx = contexts.get_mut(&2).unwrap();
        let guami = ctx.amf_identity().unwrap();
        assert!(ctx.mark_guami_unavailable(guami));
        assert_eq!(spread(&mut contexts, &ue, 10), all(3));
    }

    /// A GUAMI of another region or PLMN is another AMF.
    #[test]
    fn a_registered_guami_is_compared_whole_871() {
        let mut contexts = amfs(&[(1, 1, 255), (2, 1, 1)]);
        for (region, plmn, expected) in [(1, PLMN, 2), (9, PLMN, 1), (1, [0x99, 0xf9, 0x07], 1)] {
            let own = RegisteredAmf {
                plmn: Some(plmn),
                amf_region_id: Some(region),
                ..registered(2, 1)
            };
            let got = AmfSelector::default().select(&mut contexts, |_| 0, &new_ue(Some(&own)));
            assert_eq!(got, AmfChoice::Selected(expected));
        }
    }

    /// #874: a new UE that one AMF refuses goes to the other one. A registered UE
    /// does not, and it is refused.
    #[test]
    fn an_overloaded_amf_is_passed_over_for_new_ues_only_874() {
        let mut contexts = amfs(&[(1, 1, 100), (1, 2, 100)]);
        let start = OverloadData {
            traffic_load_reduction: Some(99),
            ..Default::default()
        };
        contexts
            .get_mut(&1)
            .unwrap()
            .on_overload_start(start.clone());
        let got = spread(&mut contexts, &new_ue(None), 200);
        assert_eq!(got, HashMap::from([(1, 1), (2, 199)]));

        let own = registered(1, 1);
        contexts
            .get_mut(&1)
            .unwrap()
            .on_overload_start(start.clone());
        let got = spread(&mut contexts, &new_ue(Some(&own)), 100);
        assert_eq!(got, HashMap::from([(1, 1)]));

        // Both refuse: overload, which is not the same as no AMF
        let all = OverloadData {
            traffic_load_reduction: Some(100),
            ..Default::default()
        };
        for ctx in contexts.values_mut() {
            ctx.on_overload_start(all.clone());
        }
        let mut selector = AmfSelector::default();
        let choice = selector.select(&mut contexts, |_| 0, &new_ue(None));
        assert_eq!(choice, AmfChoice::Overloaded);
        contexts.clear();
        let choice = selector.select(&mut contexts, |_| 0, &new_ue(None));
        assert_eq!(choice, AmfChoice::NoAmf);
    }

    /// An AMF that supports the slices but refuses the UE is not replaced by one
    /// that does not support them.
    #[test]
    fn overload_does_not_lead_to_an_amf_without_the_slice_874() {
        let mut contexts = amfs(&[(1, 1, 100), (1, 2, 100)]);
        for (id, sst) in [(1, 1), (2, 2)] {
            contexts.get_mut(&id).unwrap().plmn_support_list = vec![PlmnSupportItem {
                plmn_identity: PLMN,
                slice_support_list: vec![SNssai { sst, sd: None }],
            }];
        }
        contexts
            .get_mut(&1)
            .unwrap()
            .on_overload_start(OverloadData {
                traffic_load_reduction: Some(100),
                ..Default::default()
            });
        let ue = NewUe {
            requested: &[SNssai { sst: 1, sd: None }],
            ..new_ue(None)
        };
        let choice = AmfSelector::default().select(&mut contexts, |_| 0, &ue);
        assert_eq!(choice, AmfChoice::Overloaded);
    }
}
