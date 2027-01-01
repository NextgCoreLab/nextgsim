//! One CP-DATA of the UE on its way to the SMSF: TC1* and the repetitions (TS 24.011 §5.3.2.2).

use std::fmt;
use std::time::Duration;

use nextgsim_nas::sms::{CpBody, CpCause, CpMessage, TransactionId};

/// TC1*, the wait for the CP-ACK. The specification gives no value; all repetitions have to fit
/// into TR1M.
const TC1: Duration = Duration::from_secs(10);

/// How often a CP-DATA goes in all: the first time and 2 repetitions, of the 1 to 3 allowed.
const MAX_SENDS: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// It waits for a connection.
    Due,
    /// It went out at this time: TC1* runs.
    Sent(Duration),
    Acknowledged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tick {
    GoesOn,
    /// No CP-ACK after the last repetition
    GaveUp,
}

pub(super) struct Link {
    transaction: TransactionId,
    container: Vec<u8>,
    sends: u8,
    phase: Phase,
}

/// Without the octets, which hold the text and a number.
impl fmt::Debug for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Link")
            .field("transaction", &self.transaction)
            .field("octets", &self.container.len())
            .field("sends", &self.sends)
            .field("phase", &self.phase)
            .finish()
    }
}

impl Link {
    pub(super) fn new(transaction: TransactionId, container: Vec<u8>) -> Self {
        Self {
            transaction,
            container,
            sends: 0,
            phase: Phase::Due,
        }
    }

    pub(super) fn transaction(&self) -> TransactionId {
        self.transaction
    }

    pub(super) fn is(&self, container: &[u8]) -> bool {
        self.container == container
    }

    pub(super) fn is_due(&self) -> bool {
        self.phase == Phase::Due
    }

    pub(super) fn was_sent(&self) -> bool {
        self.sends > 0
    }

    pub(super) fn acknowledged(&mut self) {
        self.phase = Phase::Acknowledged;
    }

    /// The lower layers did not send it after all.
    pub(super) fn not_sent(&mut self) {
        if matches!(self.phase, Phase::Sent(_)) {
            self.sends = self.sends.saturating_sub(1);
            self.phase = Phase::Due;
        }
    }

    /// The expiry of TC1*.
    pub(super) fn tick(&mut self, now: Duration) -> Tick {
        match self.phase {
            Phase::Sent(at) if now >= at + TC1 => {
                if self.sends >= MAX_SENDS {
                    return Tick::GaveUp;
                }
                self.phase = Phase::Due;
            }
            _ => {}
        }
        Tick::GoesOn
    }

    /// The container, if it is to go now.
    pub(super) fn take(&mut self, now: Duration) -> Option<Vec<u8>> {
        if !self.is_due() {
            return None;
        }
        self.sends += 1;
        self.phase = Phase::Sent(now);
        Some(self.container.clone())
    }

    /// A CP-ERROR for this transaction.
    pub(super) fn error(&self, cause: CpCause) -> Option<Vec<u8>> {
        let error = CpMessage {
            transaction: self.transaction,
            body: CpBody::Error(cause),
        };
        error.encode().ok()
    }
}
