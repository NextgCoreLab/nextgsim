//! The gNB side of the counter check (TS 38.331 §5.3.6, TS 33.501 §6.13, #938).
//!
//! The PDCP entities are in the RLS task, so RRC asks it for the COUNTs twice: before
//! the CounterCheck, and when the UE has answered with a difference. User data goes on
//! meanwhile. A receiver can therefore be behind its sender, but never ahead of it.

use std::collections::BTreeMap;
use std::fmt;

use nextgsim_rrc::procedures::counter_check::CountInfo;

/// How far the counter check of a UE is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CounterCheckState {
    /// RLS is asked for the COUNTs to send.
    Reading,
    /// The CounterCheck with these COUNTs went out.
    Sent(Vec<CountInfo>),
    /// The UE's COUNTs differ, and RLS is asked for the COUNTs of now.
    Comparing {
        /// The COUNTs in the CounterCheck
        sent: Vec<CountInfo>,
        /// The answer of the UE
        ue: Vec<CountInfo>,
    },
}

/// What an entry in the answer of a UE means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Difference {
    /// The UE does not have the DRB.
    NotAtUe,
    /// The UE has a DRB that this gNB does not have.
    NotAtGnb,
    /// More was received than sent.
    Inserted,
    /// The receiver is behind the sender.
    Behind,
}

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotAtUe => "the UE does not have this DRB",
            Self::NotAtGnb => "this gNB does not have this DRB",
            Self::Inserted => "more was received than sent: possible packet insertion",
            Self::Behind => "the receiver is behind: packets are lost or on their way",
        })
    }
}

/// The COUNTs to check: those RLS has, and 0 for the other DRBs of the UE.
pub(crate) fn counts_to_check(
    told: impl Iterator<Item = u8>,
    known: &[CountInfo],
) -> Vec<CountInfo> {
    let mut drbs: BTreeMap<u8, CountInfo> = told
        .map(|drb_id| {
            let none = CountInfo {
                drb_id,
                uplink: 0,
                downlink: 0,
            };
            (drb_id, none)
        })
        .collect();
    drbs.extend(known.iter().map(|count| (count.drb_id, *count)));
    drbs.into_values().collect()
}

/// Judges the entry `ue` of an answer to a CounterCheck with the COUNTs `sent`. `now`
/// are the COUNTs after the answer.
pub(crate) fn judge(sent: &[CountInfo], now: &[CountInfo], ue: &CountInfo) -> Difference {
    let find = |counts: &[CountInfo]| counts.iter().copied().find(|c| c.drb_id == ue.drb_id);
    let Some(sent) = find(sent) else {
        return Difference::NotAtGnb;
    };
    // A UE that has the DRB does not list it when these bits agree.
    if *ue == sent.msb().with_zero_lsb() {
        return Difference::NotAtUe;
    }
    let sent_until_now = find(now).unwrap_or(sent).downlink;
    if sent.uplink > ue.uplink || ue.downlink > sent_until_now {
        Difference::Inserted
    } else {
        Difference::Behind
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(drb_id: u8, uplink: u32, downlink: u32) -> CountInfo {
        CountInfo {
            drb_id,
            uplink,
            downlink,
        }
    }

    #[test]
    fn a_drb_without_a_count_is_checked_at_0_938() {
        let known = [count(5, 9, 9), count(2, 7, 8)];
        assert_eq!(
            counts_to_check([1, 2].into_iter(), &known),
            [count(1, 0, 0), count(2, 7, 8), count(5, 9, 9)]
        );
        assert!(counts_to_check(std::iter::empty(), &[]).is_empty());
    }

    /// Only a receiver that is ahead of its sender is a sign of inserted packets. What
    /// moved while the check ran is not.
    #[test]
    fn a_receiver_ahead_of_its_sender_is_reported_as_insertion_938() {
        let sent = [count(1, 1000, 1000)];
        let now = [count(1, 1500, 1500)];
        for (ue, expected) in [
            (count(1, 999, 1000), Difference::Inserted),
            (count(1, 1000, 1501), Difference::Inserted),
            (count(1, 1000, 1500), Difference::Behind),
            (count(1, 1400, 1300), Difference::Behind),
            (count(1, 5000, 10), Difference::Behind),
            (count(1, 896, 896), Difference::NotAtUe),
            (count(2, 0, 0), Difference::NotAtGnb),
        ] {
            assert_eq!(judge(&sent, &now, &ue), expected, "{ue:?}");
        }
        // Released meanwhile: compared with what was sent
        let ue = count(1, 1000, 1001);
        assert_eq!(judge(&sent, &[], &ue), Difference::Inserted);
    }
}
