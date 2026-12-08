//! Uplink data held while a PDU session's user plane is down (issues #267,
//! #601).
//!
//! From CM-IDLE, uplink data is what triggers the SERVICE REQUEST
//! (TS 24.501 §5.6.1.2), and that same data cannot be carried until the
//! procedure completes and the N3 tunnel is back (TS 23.502 §4.2.3.2). It used
//! to be handed to the radio straight away, where the gNB, which had no context
//! for the UE, dropped it. So the packet that triggered every UE-initiated
//! service request was lost. This buffer holds that packet, and whatever
//! follows it, until the NAS task reports the user plane ready.
//!
//! The user plane is per PDU session (TS 24.501 §5.6.1.1, §5.6.1.4.1): the
//! network can re-establish one session's and not another's. So the buffer
//! holds and releases each PSI on its own (#601). A session whose user plane
//! is up keeps sending while another one's is held, and a released session's
//! held uplink is discarded instead of waiting for a user plane that will
//! never come.

use std::collections::{BTreeMap, VecDeque};

use nextgsim_common::OctetString;

/// The default number of packets held per PDU session. Bounded so a UE whose
/// service request never completes cannot grow without limit. The oldest
/// packet is dropped first, because the newest is the one most worth
/// delivering late.
pub const DEFAULT_UPLINK_BUFFER_PACKETS: usize = 64;

/// The bit for `psi` in a PSI bitmap (bit n = PSI n, as the PDU session status
/// IE, TS 24.501 §9.11.3.44). PSI 0 and PSIs above 15 have no bit.
pub fn psi_bit(psi: i32) -> u16 {
    if (1..=15).contains(&psi) {
        1 << psi
    } else {
        0
    }
}

/// Uplink packets waiting for their PDU session's user plane, in arrival order
/// per PSI.
#[derive(Debug)]
pub struct UplinkBuffer {
    pending: BTreeMap<i32, VecDeque<OctetString>>,
    capacity: usize,
    dropped: u64,
}

impl Default for UplinkBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_UPLINK_BUFFER_PACKETS)
    }
}

impl UplinkBuffer {
    /// Creates a buffer holding at most `capacity` packets (at least one) per
    /// PDU session.
    pub fn new(capacity: usize) -> Self {
        Self {
            pending: BTreeMap::new(),
            capacity: capacity.max(1),
            dropped: 0,
        }
    }

    /// Offers one packet for `psi`. `ready` is the bitmap of PSIs whose user
    /// plane is up (bit n = PSI n). When `psi`'s is, it returns what should be
    /// sent now, in order: anything still held for `psi`, then this packet.
    /// Otherwise it holds the packet and returns nothing.
    pub fn offer(&mut self, ready: u16, psi: i32, data: OctetString) -> Vec<(i32, OctetString)> {
        self.hold(psi, data);
        if ready & psi_bit(psi) != 0 {
            self.take(psi)
        } else {
            Vec::new()
        }
    }

    /// Takes the held packets of every PSI in `ready`, each session's oldest
    /// first, once their user plane is up. The other sessions' stay held.
    pub fn drain_ready(&mut self, ready: u16) -> Vec<(i32, OctetString)> {
        let psis: Vec<i32> = self
            .pending
            .keys()
            .copied()
            .filter(|&psi| ready & psi_bit(psi) != 0)
            .collect();
        psis.into_iter().flat_map(|psi| self.take(psi)).collect()
    }

    /// Discards what is held for `psi`, whose PDU session was released: no user
    /// plane will come back for it. Returns how many packets went.
    pub fn discard(&mut self, psi: i32) -> usize {
        self.pending.remove(&psi).map_or(0, |held| held.len())
    }

    /// The PSIs with held packets, as a bitmap (bit n = PSI n).
    pub fn held_psis(&self) -> u16 {
        self.pending
            .keys()
            .fold(0, |mask, &psi| mask | psi_bit(psi))
    }

    /// Number of packets held, over every session.
    pub fn len(&self) -> usize {
        self.pending.values().map(VecDeque::len).sum()
    }

    /// True when nothing is held.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Packets dropped because a session's share of the buffer was full.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    fn take(&mut self, psi: i32) -> Vec<(i32, OctetString)> {
        self.pending
            .remove(&psi)
            .map(|held| held.into_iter().map(|pdu| (psi, pdu)).collect())
            .unwrap_or_default()
    }

    fn hold(&mut self, psi: i32, data: OctetString) {
        let held = self.pending.entry(psi).or_default();
        if held.len() == self.capacity {
            held.pop_front();
            self.dropped += 1;
        }
        held.push_back(data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(b: u8) -> OctetString {
        OctetString::from(vec![b])
    }

    const PSI1: u16 = 1 << 1;
    const PSI2: u16 = 1 << 2;

    #[test]
    fn a_packet_offered_while_the_user_plane_is_down_is_held_then_released_first() {
        let mut buf = UplinkBuffer::default();
        assert!(buf.offer(0, 1, pkt(1)).is_empty(), "held, not sent");
        assert!(buf.offer(0, 1, pkt(2)).is_empty());
        assert_eq!(buf.len(), 2);

        let out = buf.drain_ready(PSI1);
        assert_eq!(out, vec![(1, pkt(1)), (1, pkt(2))]);
        assert!(buf.is_empty());
    }

    #[test]
    fn a_ready_offer_sends_what_is_held_before_the_new_packet() {
        let mut buf = UplinkBuffer::default();
        buf.offer(0, 1, pkt(1));
        assert_eq!(buf.offer(PSI1, 1, pkt(2)), vec![(1, pkt(1)), (1, pkt(2))]);
        assert_eq!(buf.offer(PSI1, 1, pkt(3)), vec![(1, pkt(3))]);
    }

    #[test]
    fn a_full_buffer_drops_the_oldest() {
        let mut buf = UplinkBuffer::new(2);
        buf.offer(0, 1, pkt(1));
        buf.offer(0, 1, pkt(2));
        buf.offer(0, 1, pkt(3));
        assert_eq!(buf.dropped(), 1);
        assert_eq!(buf.drain_ready(PSI1), vec![(1, pkt(2)), (1, pkt(3))]);
    }

    /// #601: the user plane is per session. A session whose user plane is up
    /// sends at once while another one's stays held, and draining releases
    /// only the sessions that are ready.
    #[test]
    fn each_session_is_held_and_released_on_its_own_601() {
        let mut buf = UplinkBuffer::default();
        assert!(buf.offer(PSI1, 2, pkt(1)).is_empty(), "PSI 2 is down");
        assert_eq!(
            buf.offer(PSI1, 1, pkt(2)),
            vec![(1, pkt(2))],
            "PSI 1 is up: it flows past the held PSI 2"
        );
        assert_eq!(buf.held_psis(), PSI2);
        assert!(buf.drain_ready(PSI1).is_empty(), "nothing of PSI 1 held");
        assert_eq!(buf.len(), 1, "PSI 2 still held");
        assert_eq!(buf.drain_ready(PSI1 | PSI2), vec![(2, pkt(1))]);
        assert!(buf.is_empty());
    }

    /// #601: one session filling its share does not push out another's.
    #[test]
    fn the_bound_is_per_session_601() {
        let mut buf = UplinkBuffer::new(1);
        buf.offer(0, 1, pkt(1));
        buf.offer(0, 2, pkt(2));
        buf.offer(0, 2, pkt(3));
        assert_eq!(buf.dropped(), 1);
        assert_eq!(buf.drain_ready(PSI1 | PSI2), vec![(1, pkt(1)), (2, pkt(3))]);
    }

    /// #601: a released session's held uplink is discarded, the others' kept.
    #[test]
    fn a_released_session_s_held_uplink_is_discarded_601() {
        let mut buf = UplinkBuffer::default();
        buf.offer(0, 1, pkt(1));
        buf.offer(0, 1, pkt(2));
        buf.offer(0, 2, pkt(3));
        assert_eq!(buf.discard(1), 2);
        assert_eq!(buf.discard(1), 0, "nothing left for PSI 1");
        assert_eq!(buf.held_psis(), PSI2);
        assert_eq!(buf.drain_ready(u16::MAX), vec![(2, pkt(3))]);
    }

    #[test]
    fn psi_bits_follow_the_pdu_session_status_layout() {
        assert_eq!(psi_bit(1), 0x0002);
        assert_eq!(psi_bit(15), 0x8000);
        assert_eq!(psi_bit(0), 0);
        assert_eq!(psi_bit(16), 0);
        assert_eq!(psi_bit(-1), 0);
    }
}
