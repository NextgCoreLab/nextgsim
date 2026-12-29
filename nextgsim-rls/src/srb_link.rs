//! Lossless, in-sequence delivery of the DCCH messages between two RLS peers.
//!
//! RRC expects "integrity protection, ciphering and loss-less in-sequence
//! delivery of information without duplication" from the layers below it
//! (TS 38.331 §4.3.2). On a real radio SRB1 has that from an RLC AM entity. Here
//! each RRC message is one datagram, and the network between the two processes
//! can lose, repeat and reorder datagrams. [`SrbSender`] keeps every DCCH message
//! until the peer acknowledges it and repeats it when the acknowledgement does
//! not come. [`SrbReceiver`] hands the messages up once each, in the order in
//! which they were sent.
//!
//! The two ends need no signalling to start or to reset. Each message says which
//! sender state it belongs to (`epoch`), its number (`sn`), and the oldest
//! message the sender still keeps (`base`). A receiver that has no state, or
//! another epoch, begins at `base`.

use std::collections::{BTreeMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::time::{Duration, Instant};

use crate::protocol::RlsPduTransmission;

/// Wait before the first repetition of a message; doubled for each next one.
pub const INITIAL_RETRANSMIT: Duration = Duration::from_millis(200);

/// Longest wait between two repetitions.
pub const MAX_RETRANSMIT: Duration = Duration::from_millis(1600);

/// Repetitions after which the link has failed (`maxRetxThreshold` of an RLC AM
/// entity, TS 38.322 §5.3.2). With the waits above that is after about 9 s.
pub const MAX_RETRANSMISSIONS: u32 = 8;

/// Messages a receiver keeps while an earlier one is missing.
pub const MAX_HELD: usize = 128;

/// The place of a DCCH message in the sequence of its sender.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SrbSequence {
    /// The sender state the numbers belong to.
    pub epoch: u32,
    /// Number of this message.
    pub sn: u32,
    /// The oldest message the sender still keeps. The receiver waits for nothing
    /// before it.
    pub base: u32,
}

#[derive(Debug)]
struct Unacknowledged {
    message: RlsPduTransmission,
    sn: u32,
    sent: Instant,
    repetitions: u32,
}

impl Unacknowledged {
    fn wait(&self) -> Duration {
        INITIAL_RETRANSMIT
            .saturating_mul(1 << self.repetitions.min(8))
            .min(MAX_RETRANSMIT)
    }
}

/// What [`SrbSender::poll`] found.
#[derive(Debug, PartialEq)]
pub enum SrbPoll {
    /// Messages to send again, oldest first. Often none.
    Repeat(Vec<RlsPduTransmission>),
    /// A message was not acknowledged after [`MAX_RETRANSMISSIONS`]. The sender
    /// has dropped this many messages.
    Failed(usize),
}

/// The sending side of one link.
#[derive(Debug)]
pub struct SrbSender {
    epoch: u32,
    next_sn: u32,
    kept: VecDeque<Unacknowledged>,
}

impl Default for SrbSender {
    /// A sender with an epoch that no earlier one had, as far as chance allows.
    fn default() -> Self {
        // The standard library seeds each `RandomState` differently
        Self::new(RandomState::new().hash_one(std::process::id()) as u32)
    }
}

impl SrbSender {
    /// A sender with nothing sent. `epoch` must differ from that of the sender
    /// this one replaces, so use a random number.
    pub fn new(epoch: u32) -> Self {
        Self {
            epoch,
            next_sn: 0,
            kept: VecDeque::new(),
        }
    }

    /// Numbers `message` and keeps a copy until [`Self::acknowledge`]. The
    /// message must have a PDU identifier: the acknowledgement names it.
    pub fn send(&mut self, message: &mut RlsPduTransmission, now: Instant) {
        let sn = self.next_sn;
        self.next_sn = self.next_sn.wrapping_add(1);
        message.srb = Some(SrbSequence {
            epoch: self.epoch,
            sn,
            base: self.kept.front().map_or(sn, |oldest| oldest.sn),
        });
        self.kept.push_back(Unacknowledged {
            message: message.clone(),
            sn,
            sent: now,
            repetitions: 0,
        });
    }

    /// The peer has the messages with these PDU identifiers.
    pub fn acknowledge(&mut self, pdu_ids: &[u32]) {
        self.kept.retain(|m| !pdu_ids.contains(&m.message.pdu_id));
    }

    /// Drops what is not acknowledged: the RRC connection it belongs to is over.
    pub fn discard(&mut self) {
        self.kept.clear();
    }

    /// Whether a message waits for its acknowledgement.
    pub fn is_waiting(&self) -> bool {
        !self.kept.is_empty()
    }

    /// The messages whose acknowledgement is overdue at `now`, on a link where a
    /// message and its acknowledgement are on the way for `round_trip`. It is zero on
    /// the ground, and longer than [`INITIAL_RETRANSMIT`] over a GEO satellite.
    pub fn poll(&mut self, now: Instant, round_trip: Duration) -> SrbPoll {
        let overdue =
            |m: &Unacknowledged| now.saturating_duration_since(m.sent) >= m.wait() + round_trip;
        if self
            .kept
            .iter()
            .any(|m| overdue(m) && m.repetitions >= MAX_RETRANSMISSIONS)
        {
            let lost = self.kept.len();
            self.kept.clear();
            return SrbPoll::Failed(lost);
        }
        let base = self.kept.front().map_or(self.next_sn, |oldest| oldest.sn);
        let mut repeat = Vec::new();
        for m in self.kept.iter_mut().filter(|m| overdue(m)) {
            m.repetitions += 1;
            m.sent = now;
            if let Some(srb) = m.message.srb.as_mut() {
                srb.base = base;
            }
            repeat.push(m.message.clone());
        }
        SrbPoll::Repeat(repeat)
    }
}

/// What a receiver did with a message.
#[derive(Debug, PartialEq, Eq)]
pub enum SrbReceived<T> {
    /// To be acknowledged. Holds the messages that are now in sequence: none for
    /// a repetition, or while an earlier message is missing.
    Accepted(Vec<T>),
    /// Not kept and not to be acknowledged, so that the peer sends it again.
    Refused,
}

/// The receiving side of one link.
#[derive(Debug)]
pub struct SrbReceiver<T> {
    epoch: Option<u32>,
    previous_epoch: Option<u32>,
    next_sn: u32,
    held: BTreeMap<u32, T>,
}

impl<T> Default for SrbReceiver<T> {
    fn default() -> Self {
        Self {
            epoch: None,
            previous_epoch: None,
            next_sn: 0,
            held: BTreeMap::new(),
        }
    }
}

impl<T> SrbReceiver<T> {
    /// Takes the message numbered `at`.
    pub fn receive(&mut self, at: SrbSequence, message: T) -> SrbReceived<T> {
        if self.epoch != Some(at.epoch) {
            if self.previous_epoch == Some(at.epoch) {
                // A late datagram of the sender state that was replaced
                return SrbReceived::Accepted(Vec::new());
            }
            self.previous_epoch = self.epoch;
            self.epoch = Some(at.epoch);
            self.next_sn = at.base;
            self.held.clear();
        }
        if at.base > self.next_sn {
            // The sender gave up what is before `base`
            self.next_sn = at.base;
            self.held = self.held.split_off(&at.base);
        }
        if at.sn < self.next_sn {
            return SrbReceived::Accepted(Vec::new());
        }
        if at.sn != self.next_sn && self.held.len() >= MAX_HELD {
            return SrbReceived::Refused;
        }
        self.held.entry(at.sn).or_insert(message);
        let mut in_sequence = Vec::new();
        while let Some(message) = self.held.remove(&self.next_sn) {
            in_sequence.push(message);
            self.next_sn = self.next_sn.wrapping_add(1);
        }
        SrbReceived::Accepted(in_sequence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    fn message(id: u32) -> RlsPduTransmission {
        RlsPduTransmission::rrc(1, id, 7, Bytes::from(vec![id as u8]))
    }

    /// Sends messages with the PDU identifiers `ids`; returns them numbered.
    fn send(tx: &mut SrbSender, ids: &[u32], now: Instant) -> Vec<RlsPduTransmission> {
        ids.iter()
            .map(|id| {
                let mut m = message(*id);
                tx.send(&mut m, now);
                m
            })
            .collect()
    }

    fn take(rx: &mut SrbReceiver<u32>, m: &RlsPduTransmission) -> Vec<u32> {
        match rx.receive(m.srb.expect("numbered"), m.pdu_id) {
            SrbReceived::Accepted(ids) => ids,
            SrbReceived::Refused => panic!("refused"),
        }
    }

    fn repeats(tx: &mut SrbSender, now: Instant) -> Vec<RlsPduTransmission> {
        match tx.poll(now, Duration::ZERO) {
            SrbPoll::Repeat(messages) => messages,
            SrbPoll::Failed(n) => panic!("failed with {n}"),
        }
    }

    /// Over a satellite the acknowledgement comes a round trip later.
    #[test]
    fn a_message_is_not_repeated_before_the_round_trip_is_over_1066() {
        let (t0, round_trip) = (Instant::now(), Duration::from_millis(540));
        let mut tx = SrbSender::new(9);
        send(&mut tx, &[11], t0);
        let early = t0 + INITIAL_RETRANSMIT + round_trip / 2;
        assert_eq!(tx.poll(early, round_trip), SrbPoll::Repeat(vec![]));
        let due = t0 + INITIAL_RETRANSMIT + round_trip;
        assert!(matches!(tx.poll(due, round_trip), SrbPoll::Repeat(m) if m.len() == 1));
    }

    #[test]
    fn a_lost_message_is_repeated_and_the_order_stays_925() {
        let t0 = Instant::now();
        let (mut tx, mut rx) = (SrbSender::new(9), SrbReceiver::default());
        let sent = send(&mut tx, &[11, 12, 13], t0);
        assert_eq!(take(&mut rx, &sent[0]), [11]);
        // 12 is lost
        assert!(take(&mut rx, &sent[2]).is_empty(), "13 waits for 12");
        tx.acknowledge(&[11, 13]);

        assert!(repeats(&mut tx, t0 + INITIAL_RETRANSMIT / 2).is_empty());
        let again = repeats(&mut tx, t0 + INITIAL_RETRANSMIT);
        assert_eq!(again.iter().map(|m| m.pdu_id).collect::<Vec<_>>(), [12]);
        assert_eq!(take(&mut rx, &again[0]), [12, 13]);
        tx.acknowledge(&[12]);
        assert!(!tx.is_waiting());
    }

    #[test]
    fn a_repeated_and_a_swapped_message_arrive_once_and_in_order_925() {
        let t0 = Instant::now();
        let (mut tx, mut rx) = (SrbSender::new(9), SrbReceiver::default());
        let sent = send(&mut tx, &[1, 2], t0);
        assert_eq!(take(&mut rx, &sent[0]), [1]);
        assert!(take(&mut rx, &sent[0]).is_empty(), "a repetition");
        assert_eq!(take(&mut rx, &sent[1]), [2]);
        let more = send(&mut tx, &[3, 4], t0);
        assert!(take(&mut rx, &more[1]).is_empty());
        assert_eq!(take(&mut rx, &more[0]), [3, 4]);
        assert!(take(&mut rx, &more[1]).is_empty());
    }

    #[test]
    fn the_wait_doubles_up_to_its_limit_and_then_the_link_fails_925() {
        let mut now = Instant::now();
        let mut tx = SrbSender::new(9);
        send(&mut tx, &[1, 2], now);
        for wait in [200, 400, 800, 1600, 1600, 1600, 1600, 1600] {
            now += Duration::from_millis(wait - 1);
            assert!(repeats(&mut tx, now).is_empty(), "before {wait} ms");
            now += Duration::from_millis(1);
            assert_eq!(repeats(&mut tx, now).len(), 2, "after {wait} ms");
        }
        now += MAX_RETRANSMIT;
        assert_eq!(tx.poll(now, Duration::ZERO), SrbPoll::Failed(2));
        assert!(!tx.is_waiting());
    }

    /// What a connection that is over had not delivered is not awaited.
    #[test]
    fn a_discarded_message_does_not_block_the_next_one_925() {
        let t0 = Instant::now();
        let (mut tx, mut rx) = (SrbSender::new(9), SrbReceiver::default());
        let old = send(&mut tx, &[1, 2, 3], t0);
        assert_eq!(take(&mut rx, &old[0]), [1]);
        assert!(take(&mut rx, &old[2]).is_empty(), "3 is held");
        tx.discard();
        let new = send(&mut tx, &[4], t0);
        assert_eq!(take(&mut rx, &new[0]), [4], "3 went with its connection");
        assert!(take(&mut rx, &old[1]).is_empty(), "2 comes too late");
    }

    /// A receiver that lost its state goes on with what the sender has now, and a
    /// new sender is recognised; a late message of the old one changes nothing.
    #[test]
    fn a_new_receiver_and_a_new_sender_need_no_signalling_925() {
        let t0 = Instant::now();
        let (mut tx, mut rx) = (SrbSender::new(9), SrbReceiver::default());
        let first = send(&mut tx, &[1, 2, 3], t0);
        for m in &first {
            take(&mut rx, m);
        }
        tx.acknowledge(&[1, 2, 3]);
        let next = send(&mut tx, &[4], t0);
        assert_eq!(take(&mut SrbReceiver::default(), &next[0]), [4]);

        let mut restarted = SrbSender::new(10);
        let fresh = send(&mut restarted, &[1, 2], t0);
        assert_eq!(take(&mut rx, &fresh[0]), [1]);
        assert!(take(&mut rx, &next[0]).is_empty(), "the old sender's");
        assert_eq!(take(&mut rx, &fresh[1]), [2]);
    }

    #[test]
    fn a_receiver_keeps_a_limited_number_and_refuses_the_rest_925() {
        let mut rx = SrbReceiver::default();
        let at = |sn| SrbSequence {
            epoch: 1,
            sn,
            base: 0,
        };
        for sn in 1..=MAX_HELD as u32 {
            assert_eq!(rx.receive(at(sn), sn), SrbReceived::Accepted(vec![]));
        }
        let over = MAX_HELD as u32 + 1;
        assert_eq!(rx.receive(at(over), over), SrbReceived::Refused);
        assert_eq!(
            rx.receive(at(0), 0),
            SrbReceived::Accepted((0..over).collect())
        );
        assert_eq!(
            rx.receive(at(over), over),
            SrbReceived::Accepted(vec![over])
        );
    }
}
