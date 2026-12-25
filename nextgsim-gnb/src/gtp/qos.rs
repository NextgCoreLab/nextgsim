//! What the GTP task knows of the QoS of its PDU sessions: their QoS flows, the
//! UE-AMBR of each UE, and the DSCP that an uplink packet gets on N3.
//!
//! Kept in every build, unlike the SDAP entity of the `sdap-dataplane` feature,
//! because none of it depends on how the flows are mapped to DRBs.

use std::collections::{BTreeMap, HashMap};

use nextgsim_gtp::qos::{default_qfi_to_dscp, Dscp, TokenBucket};
use tracing::{debug, info, warn};

use crate::tasks::{BitRates, QosFlow};

/// The least burst that a UE-AMBR lets through, in octets: the largest IP packet,
/// which a bucket smaller than it would never pass.
const MIN_BURST_OCTETS: u64 = 65_535;

/// After the first, a packet over the UE-AMBR is logged once per this many.
const OVER_AMBR_LOG_EVERY: u64 = 1000;

/// The direction of a user plane packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Direction {
    /// From the UE
    Uplink,
    /// To the UE
    Downlink,
}

/// The QoS flows and the Session-AMBR of one PDU session.
#[derive(Debug, Default)]
struct SessionQos {
    /// The admitted flows. Empty when nothing told this gNB the flow set.
    flows: Vec<QosFlow>,
    /// The Session-AMBR, if the SMF stated one.
    ambr: Option<BitRates>,
}

/// The UE-AMBR of one UE (TS 23.501 §5.7.2.6).
#[derive(Debug, Default)]
struct UeAmbr {
    /// The value from the AMF.
    received: Option<BitRates>,
    uplink: Option<TokenBucket>,
    downlink: Option<TokenBucket>,
}

/// The QoS state of the GTP task.
#[derive(Debug, Default)]
pub(super) struct QosState {
    sessions: HashMap<(i32, u8), SessionQos>,
    ues: HashMap<i32, UeAmbr>,
    /// The configured DSCP of a 5QI; the others have the default one.
    dscp: BTreeMap<u16, Dscp>,
    over_ambr: u64,
}

impl QosState {
    pub(super) fn new(dscp: BTreeMap<u16, Dscp>) -> Self {
        Self {
            dscp,
            ..Self::default()
        }
    }

    /// The AMF gave the UE-AMBR of `ue_id`.
    pub(super) fn set_ue_ambr(&mut self, ue_id: i32, ambr: BitRates) {
        if ambr.dl == 0 || ambr.ul == 0 {
            // What an AMF sends that has no subscribed UE-AMBR for the UE. Taken
            // literally it would stop all of the UE's non-GBR traffic.
            warn!(
                "UE[{ue_id}]: UE-AMBR DL {} / UL {} bit/s; a direction with 0 is not limited",
                ambr.dl, ambr.ul
            );
        }
        self.ues.entry(ue_id).or_default().received = Some(ambr);
        self.refresh(ue_id);
    }

    /// A PDU session was set up: `flows` is its whole flow set.
    pub(super) fn install_session(
        &mut self,
        ue_id: i32,
        psi: u8,
        flows: &[QosFlow],
        ambr: Option<BitRates>,
    ) {
        self.sessions.remove(&(ue_id, psi));
        self.amend_session(ue_id, psi, flows, &[], ambr);
    }

    /// A PDU session was modified: `flows` are added or changed and `released`
    /// released, the other flows stay; no `ambr` leaves the Session-AMBR.
    pub(super) fn amend_session(
        &mut self,
        ue_id: i32,
        psi: u8,
        flows: &[QosFlow],
        released: &[u8],
        ambr: Option<BitRates>,
    ) {
        let session = self.sessions.entry((ue_id, psi)).or_default();
        crate::tasks::amend_qos_flows(&mut session.flows, flows, released);
        session.ambr = ambr.or(session.ambr);
        self.refresh(ue_id);
    }

    /// A PDU session is gone.
    pub(super) fn remove_session(&mut self, ue_id: i32, psi: u8) {
        self.sessions.remove(&(ue_id, psi));
        self.refresh(ue_id);
    }

    /// A UE is gone. Its id may be given to another UE.
    pub(super) fn remove_ue(&mut self, ue_id: i32) {
        self.sessions.retain(|(id, _), _| *id != ue_id);
        self.ues.remove(&ue_id);
    }

    /// How many entries this holds for sessions and UEs (#915).
    #[cfg(test)]
    pub(super) fn entries(&self) -> usize {
        self.sessions.len() + self.ues.len()
    }

    fn flow(&self, ue_id: i32, psi: u8, qfi: u8) -> Option<&QosFlow> {
        self.sessions
            .get(&(ue_id, psi))?
            .flows
            .iter()
            .find(|f| f.qfi == qfi)
    }

    /// Whether `qfi` can be a flow of the session: it is one of its flows, or
    /// nothing told this gNB which flows the session has.
    pub(super) fn may_be_flow(&self, ue_id: i32, psi: u8, qfi: u8) -> bool {
        self.sessions
            .get(&(ue_id, psi))
            .is_none_or(|s| s.flows.is_empty())
            || self.flow(ue_id, psi, qfi).is_some()
    }

    /// The DSCP of an uplink packet of the flow (TS 38.414 §5.4: "based on the
    /// 5QI"). A flow without a 5QI is best effort.
    pub(super) fn dscp(&self, ue_id: i32, psi: u8, qfi: u8) -> Dscp {
        let Some(five_qi) = self.flow(ue_id, psi, qfi).and_then(|f| f.five_qi) else {
            return 0;
        };
        self.dscp
            .get(&five_qi)
            .copied()
            .unwrap_or_else(|| default_qfi_to_dscp(qfi, five_qi))
    }

    /// Whether a packet of `octets` goes on, or is over the UE-AMBR. The UE-AMBR
    /// limits the non-GBR flows only (TS 23.501 §5.7.2.6).
    pub(super) fn admit(
        &mut self,
        ue_id: i32,
        psi: u8,
        qfi: u8,
        direction: Direction,
        octets: usize,
    ) -> bool {
        if self.flow(ue_id, psi, qfi).is_some_and(QosFlow::is_gbr) {
            return true;
        }
        let bucket = self.ues.get_mut(&ue_id).and_then(|u| match direction {
            Direction::Uplink => u.uplink.as_mut(),
            Direction::Downlink => u.downlink.as_mut(),
        });
        if bucket.is_none_or(|b| b.allow(octets)) {
            return true;
        }
        self.over_ambr = self.over_ambr.saturating_add(1);
        let n = self.over_ambr;
        if n == 1 || n.is_multiple_of(OVER_AMBR_LOG_EVERY) {
            warn!(
                "{direction:?} packet dropped: UE[{ue_id}] PSI {psi} QFI {qfi} is over the \
                 UE-AMBR; {n} such packet(s) dropped so far"
            );
        } else {
            debug!("{direction:?} packet dropped: UE[{ue_id}] PSI {psi} is over the UE-AMBR");
        }
        false
    }

    /// Set the UE's limits anew after its UE-AMBR or one of its sessions changed.
    fn refresh(&mut self, ue_id: i32) {
        let Some(ue) = self.ues.get_mut(&ue_id) else {
            return;
        };
        let Some(received) = ue.received else {
            return;
        };
        let ambrs: Vec<Option<BitRates>> = self
            .sessions
            .iter()
            .filter(|((id, _), _)| *id == ue_id)
            .map(|(_, s)| s.ambr)
            .collect();
        let limit = |of: fn(&BitRates) -> u64| {
            ue_ambr_limit(of(&received), ambrs.iter().map(|a| a.as_ref().map(of)))
        };
        let (uplink, downlink) = (limit(|r| r.ul), limit(|r| r.dl));
        let changed = set_limit(&mut ue.uplink, uplink) | set_limit(&mut ue.downlink, downlink);
        if changed {
            info!("UE[{ue_id}]: UE-AMBR in use, bit/s: DL {downlink:?}, UL {uplink:?}");
        }
    }
}

/// The UE-AMBR that the gNB uses in one direction (TS 23.501 §5.7.2.6): the sum of
/// the Session-AMBRs of the sessions with an active user plane, up to the value
/// from the AMF. Without a limit when the AMF gave none; the value from the AMF
/// alone when a session has no Session-AMBR, for there is no sum then.
fn ue_ambr_limit(received: u64, sessions: impl Iterator<Item = Option<u64>>) -> Option<u64> {
    if received == 0 {
        return None;
    }
    let sum = sessions
        .map(|ambr| ambr.filter(|a| *a > 0))
        .try_fold(0u64, |sum, ambr| Some(sum.saturating_add(ambr?)));
    Some(match sum {
        Some(sum) if sum > 0 => received.min(sum),
        _ => received,
    })
}

/// Give `bucket` the limit of `bits` per second; whether that changed anything. A
/// burst is what the limit allows in 100 ms.
fn set_limit(bucket: &mut Option<TokenBucket>, bits: Option<u64>) -> bool {
    let Some(rate) = bits.map(|b| (b / 8).max(1)) else {
        return bucket.take().is_some();
    };
    let burst = (rate / 10).max(MIN_BURST_OCTETS);
    match bucket {
        Some(b) if b.rate_bps == rate => return false,
        Some(b) => b.set_rate(rate, burst),
        None => *bucket = Some(TokenBucket::new(rate, burst)),
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOW: BitRates = BitRates { dl: 8, ul: 8 };

    /// Octets that go through at once, in packets of 1000.
    fn passed(q: &mut QosState, psi: u8, qfi: u8, direction: Direction) -> u64 {
        (0..200)
            .filter(|_| q.admit(1, psi, qfi, direction, 1000))
            .count() as u64
            * 1000
    }

    /// TS 23.501 §5.7.2.6: the sum of the Session-AMBRs up to the UE-AMBR.
    #[test]
    fn the_limit_is_the_session_ambr_sum_up_to_the_ue_ambr_891() {
        let limit = |received, s: &[Option<u64>]| ue_ambr_limit(received, s.iter().copied());
        assert_eq!(limit(100, &[Some(30), Some(40)]), Some(70));
        assert_eq!(limit(100, &[Some(60), Some(70)]), Some(100));
        assert_eq!(limit(100, &[]), Some(100), "no session yet");
        assert_eq!(limit(100, &[Some(30), None]), Some(100), "no sum");
        assert_eq!(limit(100, &[Some(30), Some(0)]), Some(100), "no sum");
        assert_eq!(limit(0, &[Some(30)]), None, "the AMF gave no value");
        assert_eq!(limit(u64::MAX, &[Some(u64::MAX), Some(1)]), Some(u64::MAX));
    }

    /// #891: the non-GBR flows of all the UE's sessions share the UE-AMBR, each
    /// direction has its own, and a GBR flow and another UE are not limited.
    #[test]
    fn the_ue_ambr_limits_the_non_gbr_flows_of_a_ue_together_891() {
        let mut q = QosState::default();
        let dynamic_gbr = QosFlow {
            gbr: true,
            ..QosFlow::new(3, None)
        };
        q.install_session(1, 5, &[QosFlow::new(1, Some(9)), dynamic_gbr], None);
        q.install_session(
            1,
            6,
            &[QosFlow::new(2, Some(1)), QosFlow::new(4, None)],
            None,
        );
        assert_eq!(
            passed(&mut q, 5, 1, Direction::Uplink),
            200_000,
            "no UE-AMBR"
        );

        q.set_ue_ambr(1, LOW);
        assert_eq!(passed(&mut q, 5, 1, Direction::Uplink), 65_000, "the burst");
        assert_eq!(passed(&mut q, 6, 4, Direction::Uplink), 0, "shared");
        assert_eq!(passed(&mut q, 5, 1, Direction::Downlink), 65_000, "its own");
        assert_eq!(passed(&mut q, 6, 2, Direction::Uplink), 200_000, "5QI 1");
        assert_eq!(
            passed(&mut q, 5, 3, Direction::Uplink),
            200_000,
            "dynamic GBR"
        );
        assert!(q.admit(2, 5, 1, Direction::Uplink, 1000), "another UE");

        q.remove_ue(1);
        assert_eq!(
            passed(&mut q, 5, 1, Direction::Uplink),
            200_000,
            "forgotten"
        );
    }

    /// #891: a UE-AMBR of 0, which nextgcore sends without a subscribed one, does
    /// not stop the UE, and a later value applies.
    #[test]
    fn a_ue_ambr_of_zero_is_no_limit_891() {
        let mut q = QosState::default();
        q.set_ue_ambr(1, BitRates { dl: 0, ul: 8 });
        assert_eq!(passed(&mut q, 5, 1, Direction::Downlink), 200_000);
        assert_eq!(passed(&mut q, 5, 1, Direction::Uplink), 65_000);
        q.set_ue_ambr(1, LOW);
        assert_eq!(passed(&mut q, 5, 1, Direction::Downlink), 65_000);
    }

    /// #891: the Session-AMBRs count while their sessions exist, and a modify
    /// without one keeps it.
    #[test]
    fn a_session_that_comes_or_goes_changes_the_limit_891() {
        let rate = |q: &QosState| q.ues[&1].uplink.as_ref().map(|b| b.rate_bps);
        let ambr = |ul| Some(BitRates { dl: 800, ul });
        let mut q = QosState::default();
        q.set_ue_ambr(1, BitRates { dl: 8000, ul: 8000 });
        q.install_session(1, 5, &[], ambr(1600));
        assert_eq!(rate(&q), Some(200));
        q.install_session(1, 6, &[], ambr(2400));
        assert_eq!(rate(&q), Some(500));
        q.amend_session(1, 6, &[], &[], None);
        assert_eq!(rate(&q), Some(500));
        q.amend_session(1, 6, &[], &[], ambr(80_000));
        assert_eq!(rate(&q), Some(1000), "up to the UE-AMBR");
        q.remove_session(1, 6);
        assert_eq!(rate(&q), Some(200));
    }

    /// #890: the DSCP follows the flow's 5QI, by the configuration or else the
    /// default table; a flow without a 5QI, or not known, is best effort.
    #[test]
    fn the_dscp_follows_the_5qi_890() {
        let mut q = QosState::new(BTreeMap::from([(9, 8), (5, 0)]));
        let flows = [(1, Some(1)), (2, Some(9)), (3, None), (4, Some(5))];
        q.install_session(1, 5, &flows.map(|(q, f)| QosFlow::new(q, f)), None);
        assert_eq!(q.dscp(1, 5, 1), 46, "the default for 5QI 1");
        assert_eq!(q.dscp(1, 5, 2), 8, "configured");
        assert_eq!(q.dscp(1, 5, 4), 0, "configured to best effort");
        assert_eq!(q.dscp(1, 5, 3), 0);
        assert_eq!(q.dscp(1, 5, 9), 0);
        assert_eq!(q.dscp(1, 6, 1), 0);
    }

    /// #870: only an admitted flow is a flow of the session, once the flow set is
    /// known, and a modify changes the set.
    #[test]
    fn a_flow_set_that_is_known_decides_which_qfi_is_a_flow_870() {
        let mut q = QosState::default();
        assert!(q.may_be_flow(1, 5, 7), "no session known");
        q.install_session(1, 5, &[], None);
        assert!(q.may_be_flow(1, 5, 7), "no flow set known");
        q.amend_session(1, 5, &[QosFlow::new(1, Some(9))], &[], None);
        assert!(q.may_be_flow(1, 5, 1) && !q.may_be_flow(1, 5, 7));
        q.amend_session(1, 5, &[QosFlow::new(7, Some(1))], &[1], None);
        assert!(!q.may_be_flow(1, 5, 1) && q.may_be_flow(1, 5, 7));
    }
}
