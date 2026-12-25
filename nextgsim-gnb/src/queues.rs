//! How the gNB's tasks hand messages on without waiting for the receiver.
//!
//! The gNB's tasks talk over bounded queues, and a task that waits in
//! [`TaskHandle::send`] does not read its own queue. Two tasks that wait for each
//! other this way never go on (nextgsim#868). The GTP and RLS tasks carry the user
//! plane, so neither of them ever waits in a send:
//!
//! - user data is offered with `UserDataSender::offer`: a full queue drops and
//!   counts it, as a full buffer does;
//! - signalling goes through an `Outbox`: what the receiver has no room for is
//!   kept, in order, and delivered from the task's own `select!` loop.
//!
//! Between the control tasks a send may wait, but only in one direction of each pair
//! (nextgsim#902). The order is App, Agent, RRC, NGAP, then GTP, RLS and SCTP, and last
//! the other 6G tasks: a task waits only for tasks behind it. Towards a task before it, it
//! uses an `Outbox`: SCTP and GTP to NGAP, RLS to RRC, NGAP to RRC and App. (NGAP's two
//! questions to the Agent and NWDAF tasks have a time limit that covers the send.) So the
//! waiting sends form no cycle, and a new waiting send against this order would make one
//! possible.
//!
//! RRC waits for NGAP and not the other way round, so that uplink signalling that NGAP
//! cannot keep up with waits in the RLS task's UDP socket and not in the gNB's memory.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::time::Instant;
use tracing::{error, warn};

use crate::tasks::{TaskHandle, TaskMessage};

/// A drop this long after the one before it starts a new burst, and a new log line.
const DROP_BURST_GAP: Duration = Duration::from_secs(10);

/// Signalling messages an [`Outbox`] holds before [`Outbox::is_full`] says so.
pub(crate) const OUTBOX_LIMIT: usize = crate::tasks::DEFAULT_CHANNEL_CAPACITY;

/// User data packets dropped between the GTP and RLS tasks, or while they waited for a UE in
/// RRC_INACTIVE, since the gNB started.
///
/// Written by those two tasks and read by the CLI's `status`. Shared rather than
/// messaged: a task that is overloaded has no message to spare for saying so.
#[derive(Debug, Clone, Default)]
pub struct UserPlaneDrops {
    uplink: Arc<AtomicU64>,
    downlink: Arc<AtomicU64>,
}

impl UserPlaneDrops {
    /// Uplink packets the RLS task could not hand to the GTP task.
    #[must_use]
    pub fn uplink(&self) -> u64 {
        self.uplink.load(Ordering::Relaxed)
    }

    /// Downlink packets the GTP task could not hand to the RLS task, or the RLS task to a
    /// UE in RRC_INACTIVE.
    #[must_use]
    pub fn downlink(&self) -> u64 {
        self.downlink.load(Ordering::Relaxed)
    }

    /// Counts `packets` downlink packets as dropped.
    pub(crate) fn add_downlink(&self, packets: usize) {
        self.downlink.fetch_add(packets as u64, Ordering::Relaxed);
    }

    /// The RLS task's sender of uplink user data.
    pub(crate) fn uplink_sender<T>(&self, to: &TaskHandle<T>) -> UserDataSender<T> {
        UserDataSender::new("uplink", "GTP", to.clone(), self.uplink.clone())
    }

    /// The GTP task's sender of downlink user data.
    pub(crate) fn downlink_sender<T>(&self, to: &TaskHandle<T>) -> UserDataSender<T> {
        UserDataSender::new("downlink", "RLS", to.clone(), self.downlink.clone())
    }
}

/// How often since the gNB started an `Outbox` got full: signalling waited for a task
/// whose queue stayed full. Read by the CLI's `status`.
#[derive(Debug, Clone, Default)]
pub struct SignallingBacklogs(Arc<AtomicU64>);

impl SignallingBacklogs {
    /// The number of backlogs.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// Hands user data to another task, or drops it when that task's queue is full.
pub(crate) struct UserDataSender<T> {
    direction: &'static str,
    receiver: &'static str,
    to: TaskHandle<T>,
    dropped: Arc<AtomicU64>,
    last_drop: Option<Instant>,
}

impl<T> UserDataSender<T> {
    fn new(
        direction: &'static str,
        receiver: &'static str,
        to: TaskHandle<T>,
        dropped: Arc<AtomicU64>,
    ) -> Self {
        Self {
            direction,
            receiver,
            to,
            dropped,
            last_drop: None,
        }
    }

    /// Hands `msg` over without waiting; `false` if it was dropped. Packets that
    /// are not dropped keep their order. Only the first drop of a burst is logged.
    pub(crate) fn offer(&mut self, msg: T) -> bool {
        let reason = match self.to.try_send(msg) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Full(_)) => "queue is full",
            Err(mpsc::error::TrySendError::Closed(_)) => "task has ended",
        };
        let total = self.dropped.fetch_add(1, Ordering::Relaxed) + 1;
        if self.starts_burst(Instant::now()) {
            warn!(
                "Dropping {} user data: the {} {reason} ({total} packet(s) dropped so far; \
                 `status` shows the count)",
                self.direction, self.receiver
            );
        }
        false
    }

    /// Records a drop at `now`; `true` if it is the first of a burst.
    fn starts_burst(&mut self, now: Instant) -> bool {
        let previous = self.last_drop.replace(now);
        previous.is_none_or(|at| now.saturating_duration_since(at) >= DROP_BURST_GAP)
    }
}

/// The wait for room in the receiver's queue.
type Slot<T> = Pin<
    Box<
        dyn Future<Output = Result<mpsc::OwnedPermit<TaskMessage<T>>, mpsc::error::SendError<()>>>
            + Send
            + Sync,
    >,
>;

/// Signalling on its way to another task: never dropped while that task runs, never
/// reordered, and never waited for by the sender.
///
/// The owner calls [`Outbox::send`] anywhere and has [`Outbox::deliver_next`] as a
/// branch of its `select!` loop.
pub(crate) struct Outbox<T> {
    receiver: &'static str,
    to: TaskHandle<T>,
    waiting: VecDeque<T>,
    /// Kept between calls of `deliver_next`: a new wait would start at the end of
    /// the line for the receiver's queue each time.
    slot: Option<Slot<T>>,
    full_logged: bool,
    backlogs: SignallingBacklogs,
}

impl<T: Send + 'static> Outbox<T> {
    pub(crate) fn new(
        receiver: &'static str,
        to: &TaskHandle<T>,
        backlogs: &SignallingBacklogs,
    ) -> Self {
        Self {
            receiver,
            to: to.clone(),
            waiting: VecDeque::new(),
            slot: None,
            full_logged: false,
            backlogs: backlogs.clone(),
        }
    }

    /// Hands `msg` over now if the receiver has room and nothing waits before it;
    /// otherwise keeps it for [`Outbox::deliver_next`]. `false` if the receiver has
    /// ended, which is logged here.
    pub(crate) fn send(&mut self, msg: T) -> bool {
        let msg = if self.waiting.is_empty() {
            match self.to.try_send(msg) {
                Ok(()) => return true,
                Err(mpsc::error::TrySendError::Full(TaskMessage::Message(msg))) => msg,
                Err(_) => {
                    error!(
                        "Signalling to the {} task lost: the task has ended",
                        self.receiver
                    );
                    return false;
                }
            }
        } else {
            msg
        };
        self.waiting.push_back(msg);
        if self.is_full() && !self.full_logged {
            self.full_logged = true;
            self.backlogs.0.fetch_add(1, Ordering::Relaxed);
            warn!(
                "{} signalling messages wait for the {} task, whose queue stays full",
                self.waiting.len(),
                self.receiver
            );
        }
        true
    }

    /// Nothing waits.
    pub(crate) fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    /// How many messages wait.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.waiting.len()
    }

    /// So much waits that the owner should take in no more work that adds to it.
    pub(crate) fn is_full(&self) -> bool {
        self.waiting.len() >= OUTBOX_LIMIT
    }

    /// Hands over the message that has waited longest, once there is room for it.
    /// Pending for as long as nothing waits. Cancel safe.
    pub(crate) async fn deliver_next(&mut self) {
        if self.waiting.is_empty() {
            return std::future::pending().await;
        }
        let to = &self.to;
        let slot = self
            .slot
            .get_or_insert_with(|| Box::pin(to.clone().reserve_owned()));
        let permit = slot.as_mut().await;
        self.slot = None;
        match permit {
            Ok(permit) => {
                if let Some(msg) = self.waiting.pop_front() {
                    permit.send(TaskMessage::Message(msg));
                }
            }
            Err(_) => {
                error!(
                    "{} signalling message(s) to the {} task lost: the task has ended",
                    self.waiting.len(),
                    self.receiver
                );
                self.waiting.clear();
            }
        }
        if self.waiting.is_empty() {
            self.full_logged = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue(capacity: usize) -> (TaskHandle<u32>, mpsc::Receiver<TaskMessage<u32>>) {
        let (tx, rx) = mpsc::channel(capacity);
        (TaskHandle::new(tx), rx)
    }

    /// Fails a test that waits for good, instead of letting it hang.
    async fn limited<F: Future>(test: F) -> F::Output {
        tokio::time::timeout(Duration::from_secs(10), test)
            .await
            .expect("no step waits for good")
    }

    fn message(received: Option<TaskMessage<u32>>) -> u32 {
        match received {
            Some(TaskMessage::Message(m)) => m,
            other => panic!("expected a message, got {other:?}"),
        }
    }

    #[test]
    fn user_data_is_dropped_and_counted_when_the_queue_is_full() {
        let drops = UserPlaneDrops::default();
        let (to, mut rx) = queue(2);
        let mut uplink = drops.uplink_sender(&to);
        assert_eq!(
            (1..=4).map(|p| uplink.offer(p)).collect::<Vec<_>>(),
            [true, true, false, false]
        );
        assert_eq!((drops.uplink(), drops.downlink()), (2, 0));
        assert_eq!(message(rx.try_recv().ok()), 1);
        assert!(uplink.offer(5), "room again");
        assert_eq!(message(rx.try_recv().ok()), 2);
        assert_eq!(message(rx.try_recv().ok()), 5, "in order, after the gap");

        drop(rx);
        assert!(!drops.downlink_sender(&to).offer(6));
        assert_eq!((drops.uplink(), drops.downlink()), (2, 1));
    }

    #[test]
    fn a_burst_of_drops_is_logged_once() {
        let (to, _rx) = queue(1);
        let mut sender = UserPlaneDrops::default().uplink_sender(&to);
        let start = Instant::now();
        assert!(sender.starts_burst(start));
        // An overload that goes on is one burst, however long it lasts.
        for s in 1..=60 {
            assert!(!sender.starts_burst(start + Duration::from_secs(s)));
        }
        assert!(sender.starts_burst(start + Duration::from_secs(60) + DROP_BURST_GAP));
    }

    #[tokio::test]
    async fn signalling_waits_in_order_and_none_is_lost() {
        let (to, mut rx) = queue(1);
        let mut outbox = Outbox::new("test", &to, &SignallingBacklogs::default());
        for m in 0..5 {
            outbox.send(m);
        }
        let mut received = vec![message(limited(rx.recv()).await)];
        // The room is free now, but 1 to 4 go first.
        outbox.send(5);
        while !outbox.is_empty() {
            limited(outbox.deliver_next()).await;
            received.push(message(limited(rx.recv()).await));
        }
        assert_eq!(received, [0, 1, 2, 3, 4, 5]);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), outbox.deliver_next())
                .await
                .is_err(),
            "nothing to deliver: pending"
        );
    }

    /// A `select!` loop drops the `deliver_next` future on every other event. The
    /// message keeps its place in front of a sender that came later.
    #[tokio::test]
    async fn an_interrupted_delivery_keeps_its_place() {
        let (to, mut rx) = queue(1);
        let mut outbox = Outbox::new("test", &to, &SignallingBacklogs::default());
        outbox.send(0);
        outbox.send(1);
        let interrupted = tokio::time::timeout(Duration::from_millis(5), outbox.deliver_next());
        assert!(interrupted.await.is_err(), "the queue is full");
        let later = {
            let to = to.clone();
            tokio::spawn(async move { to.send(2).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;

        assert_eq!(message(limited(rx.recv()).await), 0);
        limited(outbox.deliver_next()).await;
        assert_eq!(message(limited(rx.recv()).await), 1);
        assert_eq!(message(limited(rx.recv()).await), 2);
        limited(later).await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn an_ended_receiver_ends_the_wait() {
        let (to, rx) = queue(1);
        let mut outbox = Outbox::new("test", &to, &SignallingBacklogs::default());
        for m in 0..=OUTBOX_LIMIT as u32 {
            assert!(outbox.send(m));
        }
        assert!(outbox.is_full());
        drop(rx);
        limited(outbox.deliver_next()).await;
        assert!(outbox.is_empty());
        assert!(!outbox.send(0), "the sender learns it");
    }

    /// A backlog counts once, however much it grows, and again after it has ended.
    #[tokio::test]
    async fn a_backlog_is_counted_once() {
        let (to, mut rx) = queue(1);
        let backlogs = SignallingBacklogs::default();
        let mut outbox = Outbox::new("test", &to, &backlogs);
        for round in 1..=2 {
            // One message is in the queue itself.
            for m in 0..OUTBOX_LIMIT as u32 {
                outbox.send(m);
            }
            assert_eq!(backlogs.count(), round - 1);
            for m in 0..10 {
                outbox.send(m);
            }
            assert_eq!(backlogs.count(), round);
            while !outbox.is_empty() {
                limited(rx.recv()).await;
                limited(outbox.deliver_next()).await;
            }
            limited(rx.recv()).await;
        }
    }
}
