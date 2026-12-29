//! The delay line: when each queued packet is due, and which is due next.
//!
//! Pure scheduling, with `now` passed in, so the rules are tested without a
//! clock. `nr-delay-relay` wraps it in a thread that sleeps to the next due
//! time, and the gNB's radio link to a satellite in its task (#1066).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::Hash;
use std::time::{Duration, Instant};

/// A flow (UDP client, or one direction of a TCP connection) within a line.
pub type FlowId = u64;

/// When a packet that arrived at `arrival` is due.
///
/// `arrival + delay + offset` (`offset` is the jitter sample in µs, within
/// `[-jitter, +jitter]`), never before `arrival`, and never before
/// `prev_due`, the due time of the flow's previous packet: a flow is never
/// reordered, whatever the jitter. (The same rule netem applies when it keeps
/// order; it biases the delay of a busy flow upward by part of the jitter.)
pub fn due_time(
    arrival: Instant,
    delay: Duration,
    offset_us: i64,
    prev_due: Option<Instant>,
) -> Instant {
    let base = arrival + delay;
    let jittered = if offset_us >= 0 {
        base + Duration::from_micros(offset_us.unsigned_abs())
    } else {
        base.checked_sub(Duration::from_micros(offset_us.unsigned_abs()))
            .map_or(arrival, |t| t.max(arrival))
    };
    match prev_due {
        Some(prev) if prev > jittered => prev,
        _ => jittered,
    }
}

/// The queue would exceed its packet or byte bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Full;

struct Entry<P, F> {
    due: Instant,
    seq: u64,
    flow: F,
    len: usize,
    payload: P,
}

// A min-heap on (due, seq): BinaryHeap is a max-heap, so the order is reversed.
// `seq` breaks ties in arrival order, so equal due times keep their order.
impl<P, F> Ord for Entry<P, F> {
    fn cmp(&self, other: &Self) -> Ordering {
        (other.due, other.seq).cmp(&(self.due, self.seq))
    }
}
impl<P, F> PartialOrd for Entry<P, F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<P, F> PartialEq for Entry<P, F> {
    fn eq(&self, other: &Self) -> bool {
        (self.due, self.seq) == (other.due, other.seq)
    }
}
impl<P, F> Eq for Entry<P, F> {}

/// One direction of one route (UDP) or of one TCP connection, or of a radio link.
/// `F` names a flow.
pub struct DelayLine<P, F = FlowId> {
    heap: BinaryHeap<Entry<P, F>>,
    /// The due time of each flow's latest queued packet: the ordering clamp.
    /// An entry goes when that packet is sent, so this holds only flows with
    /// something queued.
    last_due: HashMap<F, Instant>,
    seq: u64,
    bytes: usize,
    max_packets: usize,
    max_bytes: usize,
    high_water: usize,
}

impl<P, F: Copy + Eq + Hash> DelayLine<P, F> {
    pub fn new(max_packets: usize, max_bytes: usize) -> Self {
        Self {
            heap: BinaryHeap::new(),
            last_due: HashMap::new(),
            seq: 0,
            bytes: 0,
            max_packets,
            max_bytes,
            high_water: 0,
        }
    }

    /// Whether `len` more bytes fit.
    pub fn has_room(&self, len: usize) -> bool {
        self.heap.len() < self.max_packets && self.bytes.saturating_add(len) <= self.max_bytes
    }

    /// Queue `payload` (`len` bytes) of `flow`, which arrived at `arrival`.
    /// Returns its due time, or [`Full`] (nothing queued).
    pub fn push(
        &mut self,
        arrival: Instant,
        delay: Duration,
        offset_us: i64,
        flow: F,
        len: usize,
        payload: P,
    ) -> Result<Instant, Full> {
        if !self.has_room(len) {
            return Err(Full);
        }
        let due = due_time(arrival, delay, offset_us, self.last_due.get(&flow).copied());
        self.last_due.insert(flow, due);
        self.seq += 1;
        self.heap.push(Entry {
            due,
            seq: self.seq,
            flow,
            len,
            payload,
        });
        self.bytes += len;
        self.high_water = self.high_water.max(self.heap.len());
        Ok(due)
    }

    /// The earliest due time queued.
    pub fn next_due(&self) -> Option<Instant> {
        self.heap.peek().map(|e| e.due)
    }

    /// The next packet due at or before `now`.
    pub fn pop_due(&mut self, now: Instant) -> Option<(F, P)> {
        if self.heap.peek()?.due > now {
            return None;
        }
        let e = self.heap.pop()?;
        self.bytes -= e.len;
        // The flow's last queued packet has gone: drop its clamp. (A packet of
        // the same flow with the same due time may remain; a new one is due no
        // earlier than `now` >= that time, and sorts after it by `seq`.)
        if self.last_due.get(&e.flow) == Some(&e.due) {
            self.last_due.remove(&e.flow);
        }
        Some((e.flow, e.payload))
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The most packets ever queued at once.
    pub fn high_water(&self) -> usize {
        self.high_water
    }

    /// Whether something of `flow` is queued, which a new packet must not overtake.
    pub fn holds(&self, flow: &F) -> bool {
        self.last_due.contains_key(flow)
    }

    /// Flows with an ordering clamp (something queued).
    pub fn clamped_flows(&self) -> usize {
        self.last_due.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn a_packet_is_due_delay_after_it_arrived() {
        let t0 = Instant::now();
        assert_eq!(due_time(t0, ms(5), 0, None), t0 + ms(5));
        assert_eq!(
            due_time(t0, ms(5), 1500, None),
            t0 + Duration::from_micros(6500)
        );
        assert_eq!(due_time(t0, ms(5), -2000, None), t0 + ms(3));
    }

    #[test]
    fn jitter_never_makes_a_packet_due_before_it_arrived() {
        let t0 = Instant::now();
        assert_eq!(due_time(t0, ms(1), -5000, None), t0);
        assert_eq!(due_time(t0, Duration::ZERO, -1, None), t0);
    }

    #[test]
    fn a_packet_is_never_due_before_its_flows_previous_one() {
        let t0 = Instant::now();
        // The previous packet drew +3 ms; this one, 1 ms later, draws -2 ms.
        let prev = due_time(t0, ms(5), 3000, None);
        assert_eq!(prev, t0 + ms(8));
        let this = due_time(t0 + ms(1), ms(5), -2000, Some(prev));
        assert_eq!(this, prev, "clamped to the previous due time");
        // Without the clamp it would have been due at t0 + 4 ms.
        assert_eq!(due_time(t0 + ms(1), ms(5), -2000, None), t0 + ms(4));
    }

    #[test]
    fn a_flow_keeps_its_order_under_jitter() {
        let t0 = Instant::now();
        let mut line = DelayLine::new(1000, 1 << 20);
        // Offsets that would reorder a flow 1 ms apart without the clamp.
        let offsets = [2000, -2000, 1500, -1900, 0, 1999, -2000, -1000];
        for (i, off) in offsets.iter().enumerate() {
            let at = t0 + ms(i as u64);
            line.push(at, ms(5), *off, 7, 1, i).unwrap();
        }
        let mut got = Vec::new();
        let mut now = t0;
        while !line.is_empty() {
            now += Duration::from_micros(100);
            while let Some((flow, i)) = line.pop_due(now) {
                assert_eq!(flow, 7);
                got.push(i);
            }
        }
        assert_eq!(got, (0..offsets.len()).collect::<Vec<_>>());
        assert_eq!(line.clamped_flows(), 0, "no clamp outlives the queue");
    }

    #[test]
    fn flows_do_not_wait_for_each_other() {
        let t0 = Instant::now();
        let mut line = DelayLine::new(10, 1000);
        line.push(t0, ms(5), 4000, 1, 1, "flow 1, late").unwrap(); // due 9 ms
        line.push(t0, ms(5), -4000, 2, 1, "flow 2, early").unwrap(); // due 1 ms
        assert_eq!(line.next_due(), Some(t0 + ms(1)));
        assert_eq!(line.pop_due(t0 + ms(1)), Some((2, "flow 2, early")));
        assert_eq!(line.pop_due(t0 + ms(8)), None);
        assert_eq!(line.pop_due(t0 + ms(9)), Some((1, "flow 1, late")));
    }

    #[test]
    fn nothing_is_released_before_it_is_due() {
        let t0 = Instant::now();
        let mut line = DelayLine::new(10, 1000);
        line.push(t0, ms(5), 0, 1, 1, ()).unwrap();
        assert_eq!(line.pop_due(t0 + Duration::from_micros(4999)), None);
        assert_eq!(line.pop_due(t0 + ms(5)), Some((1, ())));
    }

    #[test]
    fn equal_due_times_keep_arrival_order() {
        let t0 = Instant::now();
        let mut line = DelayLine::new(10, 1000);
        for i in 0..5 {
            line.push(t0, ms(5), 0, i, 1, i).unwrap();
        }
        let got: Vec<_> = std::iter::from_fn(|| line.pop_due(t0 + ms(5)).map(|(_, p)| p)).collect();
        assert_eq!(got, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn the_queue_is_bounded_in_packets_and_bytes() {
        let t0 = Instant::now();
        let mut line = DelayLine::new(2, 100);
        line.push(t0, ms(1), 0, 1, 40, ()).unwrap();
        line.push(t0, ms(1), 0, 1, 40, ()).unwrap();
        assert_eq!(line.push(t0, ms(1), 0, 1, 1, ()), Err(Full), "packet bound");
        assert_eq!(line.len(), 2);
        assert_eq!(line.bytes(), 80);
        line.pop_due(t0 + ms(1)).unwrap();
        assert_eq!(line.push(t0, ms(1), 0, 1, 61, ()), Err(Full), "byte bound");
        line.push(t0, ms(1), 0, 1, 60, ()).unwrap();
        assert_eq!(line.bytes(), 100);
        assert_eq!(line.high_water(), 2);
    }

    #[test]
    fn a_shorter_delay_drains_in_order() {
        // A run-time decrease (20 -> 2 ms): the new packets of a flow wait
        // behind its older ones instead of overtaking them.
        let t0 = Instant::now();
        let mut line = DelayLine::new(100, 1 << 20);
        line.push(t0, ms(20), 0, 1, 1, "old").unwrap();
        let due = line.push(t0 + ms(1), ms(2), 0, 1, 1, "new").unwrap();
        assert_eq!(due, t0 + ms(20), "held behind the older packet");
        assert!(line.holds(&1) && !line.holds(&2));
        assert_eq!(line.pop_due(t0 + ms(20)), Some((1, "old")));
        assert_eq!(line.pop_due(t0 + ms(20)), Some((1, "new")));
        assert!(!line.holds(&1));
        // Another flow is not held back by the first.
        line.push(t0 + ms(21), ms(20), 0, 1, 1, "old").unwrap();
        let other = line.push(t0 + ms(22), ms(2), 0, 2, 1, "other").unwrap();
        assert_eq!(other, t0 + ms(24));
    }
}
