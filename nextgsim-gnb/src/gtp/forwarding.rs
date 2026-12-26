//! Downlink data forwarding in an N2 handover (TS 38.300 §9.2.3.2.3, #901)
//!
//! The source gNB sends the downlink packets of a UE that has gone to the target into a
//! forwarding tunnel, and after the last one the UPF's End Marker. The target gives the UE
//! the forwarded packets first. Packets that come from the UPF on the new path wait until
//! the End Marker has come, or for [`END_MARKER_WAIT`] if it does not come.

use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use nextgsim_gtp::tunnel::GtpTunnel;
use tokio::time::Instant;

use crate::tasks::RlsMessage;

/// How long packets of the new path wait for the End Marker. The SMF of nextgcore keeps
/// the forwarding tunnel for 3 s.
pub(super) const END_MARKER_WAIT: Duration = Duration::from_millis(500);

/// How many packets of one PDU session are held at most. More are dropped.
pub(super) const HELD_PACKETS: usize = 1024;

/// UE ID and PDU session ID
type Session = (i32, u8);

/// The source side of one PDU session.
struct Outbound {
    tunnel: GtpTunnel,
    qfis: Vec<u8>,
}

/// The target side of one PDU session.
struct Inbound {
    teid: u32,
    /// Whether the UE is in this cell. Before that, nothing can be sent to it.
    arrived: bool,
    /// Whether the packets of the new path may go to the UE.
    ended: bool,
    /// When the wait for the End Marker is over. Set by the first packet that waits.
    deadline: Option<Instant>,
    forwarded: VecDeque<RlsMessage>,
    fresh: VecDeque<RlsMessage>,
}

impl Inbound {
    fn ready(&self) -> bool {
        self.arrived && (!self.forwarded.is_empty() || (self.ended && !self.fresh.is_empty()))
    }

    fn wait_for_end_marker(&mut self, now: Instant) {
        if self.arrived && !self.ended && !self.fresh.is_empty() {
            self.deadline.get_or_insert(now + END_MARKER_WAIT);
        }
    }

    fn end(&mut self) {
        self.ended = true;
        self.deadline = None;
    }
}

/// What to do with a downlink packet.
#[derive(Debug)]
pub(super) enum Downlink {
    /// Give it to the RLS task now.
    Deliver(RlsMessage),
    /// It waits here.
    Held,
    /// Too many wait.
    Dropped,
}

/// The data forwarding of all PDU sessions.
#[derive(Default)]
pub(super) struct Forwarding {
    outbound: HashMap<Session, Outbound>,
    inbound: HashMap<Session, Inbound>,
    /// The sessions of the forwarding tunnels to this gNB, by TEID.
    teids: HashMap<u32, Session>,
}

impl Forwarding {
    /// This gNB is the source: the packets of `qfis` go into `tunnel` from now on.
    pub(super) fn start(&mut self, ue_id: i32, psi: u8, tunnel: GtpTunnel, qfis: Vec<u8>) {
        self.outbound
            .insert((ue_id, psi), Outbound { tunnel, qfis });
    }

    /// The UE is served here after all.
    pub(super) fn stop(&mut self, ue_id: i32) {
        self.outbound.retain(|(ue, _), _| *ue != ue_id);
    }

    /// The tunnel for a packet of the flow `qfi`.
    pub(super) fn tunnel_for(&self, ue_id: i32, psi: u8, qfi: u8) -> Option<&GtpTunnel> {
        self.outbound
            .get(&(ue_id, psi))
            .filter(|out| out.qfis.contains(&qfi))
            .map(|out| &out.tunnel)
    }

    /// The tunnel for an End Marker, and a QoS flow that uses it.
    pub(super) fn tunnel_of_session(&self, ue_id: i32, psi: u8) -> Option<(&GtpTunnel, u8)> {
        let out = self.outbound.get(&(ue_id, psi))?;
        Some((&out.tunnel, *out.qfis.first()?))
    }

    /// The receiver of the forwarding tunnel `teid` at `peer` does not know it (any more).
    /// Whether this gNB used it.
    pub(super) fn tunnel_lost(&mut self, teid: u32, peer: std::net::IpAddr) -> bool {
        let before = self.outbound.len();
        self.outbound
            .retain(|_, out| out.tunnel.teid != teid || out.tunnel.address.ip() != peer);
        self.outbound.len() < before
    }

    /// This gNB is the target, and offers the forwarding tunnel `teid`.
    pub(super) fn accept(&mut self, ue_id: i32, psi: u8, teid: u32) {
        self.forget_inbound((ue_id, psi));
        self.teids.insert(teid, (ue_id, psi));
        self.inbound.insert(
            (ue_id, psi),
            Inbound {
                teid,
                arrived: false,
                ended: false,
                deadline: None,
                forwarded: VecDeque::new(),
                fresh: VecDeque::new(),
            },
        );
    }

    /// The PDU session of the forwarding tunnel `teid`.
    pub(super) fn session_of(&self, teid: u32) -> Option<Session> {
        self.teids.get(&teid).copied()
    }

    /// The UE is in this cell.
    pub(super) fn ue_arrived(&mut self, ue_id: i32, now: Instant) {
        for ((ue, _), inbound) in &mut self.inbound {
            if *ue == ue_id {
                inbound.arrived = true;
                inbound.wait_for_end_marker(now);
            }
        }
    }

    /// An End Marker came on the forwarding tunnel of the session.
    pub(super) fn end_marker(&mut self, ue_id: i32, psi: u8) {
        if let Some(inbound) = self.inbound.get_mut(&(ue_id, psi)) {
            inbound.end();
        }
    }

    /// Puts a downlink packet, `forwarded` by the source or from the UPF, in its place.
    pub(super) fn sort(
        &mut self,
        ue_id: i32,
        psi: u8,
        forwarded: bool,
        packet: RlsMessage,
        now: Instant,
    ) -> Downlink {
        let Some(inbound) = self.inbound.get_mut(&(ue_id, psi)) else {
            return Downlink::Deliver(packet);
        };
        let may_go = inbound.arrived
            && inbound.forwarded.is_empty()
            && (forwarded || (inbound.ended && inbound.fresh.is_empty()));
        if may_go {
            return Downlink::Deliver(packet);
        }
        if inbound.forwarded.len() + inbound.fresh.len() >= HELD_PACKETS {
            return Downlink::Dropped;
        }
        if forwarded {
            inbound.forwarded.push_back(packet);
        } else {
            inbound.fresh.push_back(packet);
            inbound.wait_for_end_marker(now);
        }
        Downlink::Held
    }

    /// Whether a held packet can go to the UE.
    pub(super) fn has_ready(&self) -> bool {
        self.inbound.values().any(Inbound::ready)
    }

    /// The next held packet that can go to the UE.
    pub(super) fn next_ready(&mut self) -> Option<RlsMessage> {
        let inbound = self.inbound.values_mut().find(|i| i.ready())?;
        inbound
            .forwarded
            .pop_front()
            .or_else(|| inbound.fresh.pop_front())
    }

    /// When the first wait for an End Marker is over.
    pub(super) fn next_deadline(&self) -> Option<Instant> {
        self.inbound.values().filter_map(|i| i.deadline).min()
    }

    /// Ends the waits that are over at `now`, and gives their sessions.
    pub(super) fn expire(&mut self, now: Instant) -> Vec<Session> {
        let mut expired = Vec::new();
        for (session, inbound) in &mut self.inbound {
            if inbound.deadline.is_some_and(|at| at <= now) {
                inbound.end();
                expired.push(*session);
            }
        }
        expired
    }

    /// A PDU session has gone.
    pub(super) fn forget_session(&mut self, ue_id: i32, psi: u8) {
        self.outbound.remove(&(ue_id, psi));
        self.forget_inbound((ue_id, psi));
    }

    /// A UE has gone.
    pub(super) fn forget_ue(&mut self, ue_id: i32) {
        self.stop(ue_id);
        self.inbound.retain(|(ue, _), _| *ue != ue_id);
        self.teids.retain(|_, (ue, _)| *ue != ue_id);
    }

    fn forget_inbound(&mut self, session: Session) {
        if let Some(inbound) = self.inbound.remove(&session) {
            self.teids.remove(&inbound.teid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(n: u8) -> RlsMessage {
        RlsMessage::DownlinkData {
            ue_id: 1,
            psi: 5,
            drb_id: 5,
            pdu: vec![n].into(),
        }
    }

    fn number(message: &RlsMessage) -> u8 {
        match message {
            RlsMessage::DownlinkData { pdu, .. } => pdu.data()[0],
            other => panic!("unexpected {other:?}"),
        }
    }

    fn drain(forwarding: &mut Forwarding) -> Vec<u8> {
        std::iter::from_fn(|| forwarding.next_ready())
            .map(|m| number(&m))
            .collect()
    }

    fn target() -> Forwarding {
        let mut forwarding = Forwarding::default();
        forwarding.accept(1, 5, 0xF0);
        forwarding
    }

    #[test]
    fn forwarded_packets_go_first_901() {
        let mut target = target();
        let now = Instant::now();
        assert_eq!(target.session_of(0xF0), Some((1, 5)));
        // The UE is not here yet, and a packet of the new path is early.
        for (forwarded, n) in [(true, 1), (false, 4), (true, 2)] {
            assert!(matches!(
                target.sort(1, 5, forwarded, packet(n), now),
                Downlink::Held
            ));
        }
        assert!(!target.has_ready());
        assert_eq!(target.next_deadline(), None);
        target.ue_arrived(2, now);
        assert!(!target.has_ready(), "another UE");
        target.ue_arrived(1, now);
        assert_eq!(target.next_deadline(), Some(now + END_MARKER_WAIT));
        // Not before the two that still wait.
        assert!(matches!(
            target.sort(1, 5, true, packet(3), now),
            Downlink::Held
        ));
        assert_eq!(drain(&mut target), [1, 2, 3]);
        target.end_marker(1, 5);
        assert_eq!(target.next_deadline(), None);
        assert!(matches!(
            target.sort(1, 5, false, packet(5), now),
            Downlink::Held
        ));
        assert_eq!(drain(&mut target), [4, 5]);
        for forwarded in [false, true] {
            assert!(matches!(
                target.sort(1, 5, forwarded, packet(6), now),
                Downlink::Deliver(_)
            ));
        }
    }

    #[test]
    fn without_an_end_marker_the_wait_ends_901() {
        let mut target = target();
        let now = Instant::now();
        target.ue_arrived(1, now);
        target.sort(1, 5, false, packet(1), now);
        // A later packet does not make it longer.
        target.sort(1, 5, false, packet(2), now + END_MARKER_WAIT / 2);
        let end = now + END_MARKER_WAIT;
        assert_eq!(target.next_deadline(), Some(end));
        assert!(target.expire(end - Duration::from_millis(1)).is_empty());
        assert!(!target.has_ready());
        assert_eq!(target.expire(end), [(1, 5)]);
        assert_eq!(drain(&mut target), [1, 2]);
        assert!(target.expire(end).is_empty());
    }

    #[test]
    fn the_number_of_held_packets_is_limited_901() {
        let mut target = target();
        let now = Instant::now();
        for n in 0..HELD_PACKETS {
            let held = target.sort(1, 5, n % 2 == 0, packet(0), now);
            assert!(matches!(held, Downlink::Held));
        }
        for forwarded in [false, true] {
            assert!(matches!(
                target.sort(1, 5, forwarded, packet(0), now),
                Downlink::Dropped
            ));
        }
    }

    #[test]
    fn nothing_stays_of_a_session_that_has_gone_901() {
        let tunnel = GtpTunnel::new(0xAB, "192.0.2.1:2152".parse().unwrap());
        for whole_ue in [false, true] {
            let mut both = target();
            both.start(1, 5, tunnel.clone(), vec![9]);
            assert!(both.tunnel_for(1, 5, 9).is_some());
            assert!(both.tunnel_for(1, 5, 1).is_none(), "not a forwarded flow");
            assert!(both.tunnel_for(1, 6, 9).is_none(), "another session");
            if whole_ue {
                both.forget_ue(1);
            } else {
                both.forget_session(1, 5);
            }
            assert!(both.outbound.is_empty() && both.inbound.is_empty() && both.teids.is_empty());
        }
    }

    #[test]
    fn a_tunnel_is_lost_with_its_teid_and_peer_901() {
        let tunnel = GtpTunnel::new(0xAB, "192.0.2.1:2152".parse().unwrap());
        let mut source = Forwarding::default();
        source.start(1, 5, tunnel, vec![9]);
        assert!(!source.tunnel_lost(0xAC, "192.0.2.1".parse().unwrap()));
        assert!(!source.tunnel_lost(0xAB, "192.0.2.2".parse().unwrap()));
        assert!(source.tunnel_lost(0xAB, "192.0.2.1".parse().unwrap()));
        assert!(source.tunnel_for(1, 5, 9).is_none());
    }
}
