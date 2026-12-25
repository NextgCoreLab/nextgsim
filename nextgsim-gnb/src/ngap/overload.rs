//! What an overloaded AMF still gets (TS 38.413 §8.7.7.2, TS 23.501 §5.19.5.2).
//!
//! An OVERLOAD START has two independent parts: an action and a percentage for all
//! traffic to the AMF, and a list of slices, each item with its own action and
//! percentage. An action names the RRC establishment causes that are to be
//! reduced. A percentage says by how much; without one they are all refused.

use nextgsim_ngap::procedures::{
    OverloadActionValue, OverloadData, RrcEstablishmentCauseValue as Cause, SNssai,
};

/// Refusals that are owed at most, in percent of one message: ten messages.
const MAX_DEBT: u32 = 1000;

/// The OVERLOAD START in force at one AMF.
#[derive(Debug, Clone)]
pub struct OverloadControl {
    data: OverloadData,
    /// Refusals owed by the AMF-wide part, in percent of one message
    debt: u32,
    /// The same for each item of the slice list
    slice_debts: Vec<u32>,
}

impl OverloadControl {
    /// Starts to apply `data`.
    pub fn new(data: OverloadData) -> Self {
        Self {
            slice_debts: vec![0; data.slices.len()],
            debt: 0,
            data,
        }
    }

    /// The OVERLOAD START.
    pub fn data(&self) -> &OverloadData {
        &self.data
    }

    /// Whether a new UE is let through to the AMF.
    pub fn admit(&mut self, cause: Cause, requested: &[SNssai]) -> bool {
        // Without an action and a percentage nothing is asked for here
        let asks = self.data.action.is_some() || self.data.traffic_load_reduction.is_some();
        let mut admitted = !asks
            || admit_by(
                self.data.action,
                self.data.traffic_load_reduction,
                &mut self.debt,
                cause,
            );
        // The slice list is about UEs that request listed slices only
        let listed = |slice: &SNssai| self.data.slices.iter().any(|i| i.slices.contains(slice));
        if !requested.is_empty() && requested.iter().all(listed) {
            for (item, debt) in self.data.slices.iter().zip(&mut self.slice_debts) {
                if requested.iter().any(|slice| item.slices.contains(slice)) {
                    admitted &= admit_by(item.action, item.traffic_load_reduction, debt, cause);
                }
            }
        }
        admitted
    }
}

/// Whether one action and percentage let a UE through.
///
/// The percentage is applied by counting, not by chance: each message that is
/// concerned adds it to `debt`, and at 100 one message is refused. So of 100
/// messages exactly that many are refused, spread evenly.
///
/// The specification leaves open which messages to refuse when there is a
/// percentage and no action. Emergency and high priority access are let through
/// then, and their share is refused among the other messages.
fn admit_by(
    action: Option<OverloadActionValue>,
    reduction: Option<u8>,
    debt: &mut u32,
    cause: Cause,
) -> bool {
    if action.is_some_and(|action| !is_reduced(action, cause)) {
        return true;
    }
    let Some(reduction) = reduction else {
        return false;
    };
    *debt = (*debt + u32::from(reduction.min(100))).min(MAX_DEBT);
    if *debt < 100 || (action.is_none() && has_priority(cause)) {
        return true;
    }
    *debt -= 100;
    false
}

/// Whether `action` concerns connections with `cause` (TS 38.413 §8.7.7.2).
fn is_reduced(action: OverloadActionValue, cause: Cause) -> bool {
    let mo_data = matches!(
        cause,
        Cause::MoData | Cause::MoSms | Cause::MoVideoCall | Cause::MoVoiceCall
    );
    match action {
        OverloadActionValue::RejectNonEmergencyMoData => mo_data,
        OverloadActionValue::RejectSignalling => mo_data || cause == Cause::MoSignalling,
        OverloadActionValue::PermitEmergencyAndMobileTerminated => {
            !matches!(cause, Cause::Emergency | Cause::MtAccess)
        }
        OverloadActionValue::PermitHighPriorityAndMobileTerminated => !matches!(
            cause,
            Cause::HighPriorityAccess
                | Cause::MpsHighPriorityAccess
                | Cause::McsHighPriorityAccess
                | Cause::MtAccess
        ),
    }
}

fn has_priority(cause: Cause) -> bool {
    matches!(
        cause,
        Cause::Emergency
            | Cause::HighPriorityAccess
            | Cause::MpsHighPriorityAccess
            | Cause::McsHighPriorityAccess
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_ngap::procedures::SliceOverload;

    const CAUSES: [Cause; 10] = [
        Cause::Emergency,
        Cause::HighPriorityAccess,
        Cause::MtAccess,
        Cause::MoSignalling,
        Cause::MoData,
        Cause::MoVoiceCall,
        Cause::MoVideoCall,
        Cause::MoSms,
        Cause::MpsHighPriorityAccess,
        Cause::McsHighPriorityAccess,
    ];

    fn admitted_of_100(control: &mut OverloadControl, cause: Cause, requested: &[SNssai]) -> usize {
        (0..100).filter(|_| control.admit(cause, requested)).count()
    }

    fn slice(sst: u8) -> SNssai {
        SNssai { sst, sd: None }
    }

    /// Each action against each cause (TS 38.413 §8.7.7.2), without and with a
    /// percentage.
    #[test]
    fn an_action_reduces_the_causes_it_names_875() {
        use OverloadActionValue as Action;
        // In the order of `CAUSES`; x: reduced
        for (action, reduced) in [
            (Action::RejectNonEmergencyMoData, "....xxxx.."),
            (Action::RejectSignalling, "...xxxxx.."),
            (Action::PermitEmergencyAndMobileTerminated, ".x.xxxxxxx"),
            (Action::PermitHighPriorityAndMobileTerminated, "x..xxxxx.."),
        ] {
            for (percentage, passes) in [(None, 0), (Some(1), 99), (Some(75), 25), (Some(99), 1)] {
                for (cause, reduced) in CAUSES.into_iter().zip(reduced.chars()) {
                    let mut control = OverloadControl::new(OverloadData {
                        action: Some(action),
                        traffic_load_reduction: percentage,
                        slices: Vec::new(),
                    });
                    let expected = if reduced == 'x' { passes } else { 100 };
                    assert_eq!(
                        admitted_of_100(&mut control, cause, &[]),
                        expected,
                        "{action:?} {percentage:?} {cause:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_percentage_alone_takes_from_ordinary_traffic_first_875() {
        let mut control = OverloadControl::new(OverloadData {
            traffic_load_reduction: Some(50),
            ..Default::default()
        });
        assert_eq!(admitted_of_100(&mut control, Cause::MoData, &[]), 50);
        // One emergency call for each other message: the calls all get through,
        // and the other messages carry the whole reduction.
        let mut others = 0;
        for _ in 0..100 {
            assert!(control.admit(Cause::Emergency, &[]));
            others += usize::from(control.admit(Cause::MoSignalling, &[]));
        }
        assert_eq!(others, 0);
        // Emergency calls alone do not shut the others out for long
        for _ in 0..1000 {
            assert!(control.admit(Cause::Emergency, &[]));
        }
        assert!(admitted_of_100(&mut control, Cause::MoData, &[]) >= 40);
    }

    #[test]
    fn an_overload_start_without_content_asks_for_nothing_875() {
        let mut control = OverloadControl::new(OverloadData::default());
        for cause in CAUSES {
            assert_eq!(admitted_of_100(&mut control, cause, &[slice(1)]), 100);
        }
    }

    /// A UE is concerned when all the slices it requests are listed.
    #[test]
    fn the_slice_list_reduces_ues_of_these_slices_only_875() {
        let start = |action, traffic_load_reduction| {
            OverloadControl::new(OverloadData {
                slices: vec![SliceOverload {
                    slices: vec![slice(1), slice(2)],
                    action,
                    traffic_load_reduction,
                }],
                ..Default::default()
            })
        };
        let (listed, both) = ([slice(1)], [slice(2), slice(1)]);
        let (partly, other) = ([slice(1), slice(3)], [slice(3)]);

        let mut all = start(None, None);
        let mut some = start(None, Some(20));
        let mut data = start(Some(OverloadActionValue::RejectNonEmergencyMoData), None);
        for requested in [&listed[..], &both[..]] {
            assert_eq!(admitted_of_100(&mut all, Cause::MoData, requested), 0);
            assert_eq!(admitted_of_100(&mut some, Cause::MoData, requested), 80);
            assert_eq!(admitted_of_100(&mut data, Cause::MoData, requested), 0);
            let passes = admitted_of_100(&mut data, Cause::MoSignalling, requested);
            assert_eq!(passes, 100);
        }
        for requested in [&partly[..], &other[..], &[]] {
            assert_eq!(admitted_of_100(&mut all, Cause::MoData, requested), 100);
            assert_eq!(admitted_of_100(&mut some, Cause::MoData, requested), 100);
        }
        // Another SD is another slice
        let with_sd = [SNssai {
            sst: 1,
            sd: Some([0, 0, 1]),
        }];
        assert_eq!(admitted_of_100(&mut all, Cause::MoData, &with_sd), 100);
    }
}
