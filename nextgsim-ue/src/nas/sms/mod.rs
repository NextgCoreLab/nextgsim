//! The short message service over NAS at the UE (nextgcore #3865): the control protocol and the
//! relay protocol of TS 24.011, and what the UE has sent and received (TS 23.040).
//!
//! The endpoint has no clock, no radio and no connection of its own. The NAS task calls
//! [`SmsEndpoint::poll`] every second and gives it the payload containers that arrive; each
//! container that it returns goes in an UL NAS TRANSPORT ([`crate::nas::drive_sms`]).
//!
//! One message of the UE is on its way at a time, and one to the UE beside it. The UE answers an
//! RP-DATA at once, so that TR2M, which limits the time to that answer, never runs.
//!
//! When the signalling connection ends during a transfer, the UE does not give up: it asks for a
//! new one when it has something to send, and TR1M ends the wait.
//!
//! A message without an answer is not sent again with TP-RD, which TS 23.040 §9.2.3.6 leaves open.
//!
//! The text of a message and the numbers are personal data: no log line here has them.

pub mod command;
mod link;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::fmt;
use std::time::Duration;

use nextgsim_common::config::SmsConfig;
use nextgsim_nas::sms::{
    Address, CpBody, CpCause, CpMessage, DeliverReport, Direction, RpBody, RpCause, RpMessage,
    SmsDeliver, SmsError, SmsSubmit, StatusReport, TpduToUe, TransactionId, UserData,
};
use thiserror::Error;
use tracing::{debug, info, warn};

use link::{Link, Tick};

/// TR1M, the wait for the RP-ACK: more than 35 s and less than 45 s (TS 24.011 §10.1).
const TR1M: Duration = Duration::from_secs(40);

/// TRAM, the wait before RP-SMMA goes a second time: more than 25 s and less than 35 s (§10.1).
const TRAM: Duration = Duration::from_secs(30);

/// How many sent messages the UE remembers. The oldest one that is finished goes first.
const MAX_SENT: usize = 1000;

/// TP-FCS "Memory capacity exceeded" and "Unspecified error cause" (TS 23.040 §9.2.3.22).
const FCS_MEMORY_CAPACITY_EXCEEDED: u8 = 0xD3;
const FCS_UNSPECIFIED: u8 = 0xFF;

/// Why a message was not accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// RP-ERROR, with its cause
    Rp(u8),
    /// CP-ERROR, from either side
    Cp(u8),
    /// The AMF sent the message back (TS 24.501 §5.4.5.2.6)
    Mm(u8),
    /// The message went out, and no answer came
    Timeout,
    /// The message could not go out
    NoConnection,
    /// The network took SMS away before the message went out (TS 24.501 §5.5.1.3.4)
    NotAllowed,
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rp(cause) => write!(f, "rp-cause {cause}"),
            Self::Cp(cause) => write!(f, "cp-cause {cause}"),
            Self::Mm(cause) => write!(f, "5gmm-cause {cause}"),
            Self::Timeout => f.write_str("timeout"),
            Self::NoConnection => f.write_str("no connection"),
            Self::NotAllowed => f.write_str("not allowed"),
        }
    }
}

/// What became of a message, or of a part of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Sending,
    /// The service centre has it
    Accepted,
    Failed(Reason),
}

/// One SMS-SUBMIT: a whole message, or a part of a long one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SentPart {
    user_data: UserData,
    /// TP-MR, once it went out
    reference: Option<u8>,
    state: State,
    status: Option<u8>,
}

impl SentPart {
    #[must_use]
    pub fn user_data(&self) -> &UserData {
        &self.user_data
    }

    #[must_use]
    pub fn state(&self) -> State {
        self.state
    }

    /// The TP-Status of the last status report.
    #[must_use]
    pub fn status(&self) -> Option<u8> {
        self.status
    }
}

/// A message that the user sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sent {
    id: u32,
    to: Address,
    wants_report: bool,
    /// The user sends it whatever the network allows
    forced: bool,
    parts: Vec<SentPart>,
}

impl Sent {
    #[must_use]
    pub fn id(&self) -> u32 {
        self.id
    }

    #[must_use]
    pub fn to(&self) -> &Address {
        &self.to
    }

    /// Whether the user asked for a status report.
    #[must_use]
    pub fn wants_report(&self) -> bool {
        self.wants_report
    }

    #[must_use]
    pub fn parts(&self) -> &[SentPart] {
        &self.parts
    }

    /// It is accepted when each part is, and failed with the first part that failed.
    #[must_use]
    pub fn state(&self) -> State {
        let states = || self.parts.iter().map(SentPart::state);
        states()
            .find(|state| matches!(state, State::Failed(_)))
            .or_else(|| states().find(|state| *state == State::Sending))
            .unwrap_or(State::Accepted)
    }
}

/// A message that the UE got.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Received {
    id: u32,
    message: SmsDeliver,
    times: u32,
}

impl Received {
    /// Its number, from 1 on. Deleted messages keep theirs.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.id
    }

    #[must_use]
    pub fn message(&self) -> &SmsDeliver {
        &self.message
    }

    /// How often it came: the same sender, time stamp and contents.
    #[must_use]
    pub fn times(&self) -> u32 {
        self.times
    }

    fn is(&self, message: &SmsDeliver) -> bool {
        self.message.originator == message.originator
            && self.message.service_centre_time == message.service_centre_time
            && self.message.user_data == message.user_data
    }
}

/// Why a message is not taken to be sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SendError {
    #[error("the message has no part")]
    Empty,
    #[error("too many messages wait to be sent")]
    TooMany,
    #[error("{0}")]
    Message(#[from] SmsError),
}

/// What a transaction that the UE began is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Errand {
    /// The part `part` of the message `id`
    Message { id: u32, part: usize },
    /// RP-SMMA. `again`: the RETRANS flag of TS 24.011 §6.3.3.1
    MemoryAvailable { again: bool },
}

/// A transaction that the UE began.
#[derive(Debug)]
struct Outgoing {
    errand: Errand,
    /// RP-Message Reference
    reference: u8,
    /// When TR1M expires
    until: Duration,
    link: Link,
}

/// The answer of the UE in a transaction that the network began.
#[derive(Debug)]
struct Answer {
    /// What it answers. `Debug` of a [`CpBody`] does not show the octets.
    to: CpBody,
    /// When the network waits for it no longer, by its own TR1N
    until: Duration,
    link: Link,
}

/// RP-SMMA that waits to go.
#[derive(Debug, Clone, Copy)]
struct Notification {
    from: Duration,
    again: bool,
}

/// SMS over NAS of one UE.
#[derive(Debug)]
pub struct SmsEndpoint {
    service_centre: Address,
    storage: usize,
    now: Duration,
    next_id: u32,
    next_received_id: u32,
    next_tp_reference: u8,
    next_rp_reference: u8,
    next_transaction: u8,
    /// The reference of the next message in parts
    next_part_reference: u8,
    sent: VecDeque<Sent>,
    /// How many messages went out of `sent`
    forgotten: u32,
    /// The parts that wait for their turn
    queue: VecDeque<(u32, usize)>,
    received: Vec<Received>,
    /// A message was refused because the storage was full
    refused_for_memory: bool,
    notification: Option<Notification>,
    outgoing: Option<Outgoing>,
    answer: Option<Answer>,
}

impl SmsEndpoint {
    /// The endpoint of a UE with SMS, or `None` if `config` has it off.
    ///
    /// `first_reference` is the first TP-MR. The service centre takes a message with the TP-MR,
    /// receiver and text of an earlier one for the same message, so it should not be the same
    /// after each start.
    pub fn new(config: &SmsConfig, first_reference: u8) -> Option<Self> {
        if !config.enabled {
            return None;
        }
        // The start-up check has refused a wrong one.
        let Ok(service_centre) = config.service_centre.parse() else {
            warn!("SMS is off: the number of the service centre is not valid");
            return None;
        };
        Some(Self {
            service_centre,
            storage: config.storage,
            now: Duration::ZERO,
            next_id: 1,
            next_received_id: 1,
            next_tp_reference: first_reference,
            next_rp_reference: 0,
            next_transaction: 0,
            next_part_reference: first_reference,
            sent: VecDeque::new(),
            forgotten: 0,
            queue: VecDeque::new(),
            received: Vec::new(),
            refused_for_memory: false,
            notification: None,
            outgoing: None,
            answer: None,
        })
    }

    /// Take a text to be sent, in parts if it is long. Returns its number and how many parts it
    /// has. If `forced`, it goes also when the network does not allow SMS.
    pub fn send_text(
        &mut self,
        to: Address,
        text: &str,
        wants_report: bool,
        forced: bool,
    ) -> Result<(u32, usize), SendError> {
        let parts = UserData::from_text(text, self.next_part_reference)?;
        let count = parts.len();
        let id = self.send(to, parts, wants_report)?;
        if let Some(message) = self.sent.back_mut() {
            message.forced = forced;
        }
        if count > 1 {
            self.next_part_reference = self.next_part_reference.wrapping_add(1);
        }
        Ok((id, count))
    }

    /// Take a message to be sent, in one or more parts. Returns its number.
    pub fn send(
        &mut self,
        to: Address,
        parts: Vec<UserData>,
        wants_report: bool,
    ) -> Result<u32, SendError> {
        if parts.is_empty() {
            return Err(SendError::Empty);
        }
        for part in &parts {
            self.submit(&to, part, wants_report, 0).encode()?;
        }
        if self.sent.len() >= MAX_SENT {
            let finished = self.sent.iter().position(|m| m.state() != State::Sending);
            self.sent
                .remove(finished.ok_or(SendError::TooMany)?)
                .ok_or(SendError::TooMany)?;
            self.forgotten += 1;
        }
        let id = self.next_id;
        self.next_id += 1;
        info!("SMS {id}: to be sent in {} part(s)", parts.len());
        self.queue.extend((0..parts.len()).map(|part| (id, part)));
        let parts = parts.into_iter().map(|user_data| SentPart {
            user_data,
            reference: None,
            state: State::Sending,
            status: None,
        });
        self.sent.push_back(Sent {
            id,
            to,
            wants_report,
            forced: false,
            parts: parts.collect(),
        });
        Ok(id)
    }

    /// The network does not allow SMS any more: what has not gone out fails, but for what the user
    /// forces. A message that is on its way ends as usual.
    pub fn not_allowed(&mut self) {
        let forced: Vec<u32> = self
            .sent
            .iter()
            .filter(|m| m.forced)
            .map(|m| m.id)
            .collect();
        let fails = |id: &u32| !forced.contains(id);
        let waits = self.outgoing.as_ref().filter(|o| !o.link.was_sent());
        match waits.map(|o| o.errand) {
            Some(Errand::Message { id, .. }) if fails(&id) => {
                self.finish(Err(Reason::NotAllowed), false);
            }
            Some(Errand::MemoryAvailable { .. }) => self.outgoing = None,
            _ => {}
        }
        let (lost, rest) = self.queue.drain(..).partition(|(id, _)| fails(id));
        self.queue = rest;
        let lost: VecDeque<(u32, usize)> = lost;
        for (id, part) in lost {
            info!("SMS {id}: part {} failed: {}", part + 1, Reason::NotAllowed);
            let message = self.sent.iter_mut().find(|m| m.id == id);
            if let Some(part) = message.and_then(|m| m.parts.get_mut(part)) {
                part.state = State::Failed(Reason::NotAllowed);
            }
        }
        self.notification = None;
        self.refused_for_memory = false;
    }

    pub fn sent(&self) -> impl Iterator<Item = &Sent> {
        self.sent.iter()
    }

    /// How many sent messages the UE does not remember any more.
    #[must_use]
    pub fn forgotten(&self) -> u32 {
        self.forgotten
    }

    #[must_use]
    pub fn received(&self) -> &[Received] {
        &self.received
    }

    /// Delete the received messages. If one was refused meanwhile for want of memory, the network
    /// is told that there is some again (TS 23.040 §3.2.8).
    pub fn clear_received(&mut self) {
        self.received.clear();
        if self.storage > 0 && std::mem::take(&mut self.refused_for_memory) {
            self.notification = Some(Notification {
                from: self.now,
                again: false,
            });
        }
    }

    /// Whether something waits for a signalling connection.
    #[must_use]
    pub fn needs_connection(&self) -> bool {
        self.outgoing.as_ref().is_some_and(|o| o.link.is_due())
            || self.answer.as_ref().is_some_and(|a| a.link.is_due())
    }

    /// What happens by time; call once a second. `now` is the time since any fixed moment.
    /// Returns the containers that go now, none unless the UE is `ready` to send.
    pub fn poll(&mut self, now: Duration, ready: bool) -> Vec<Vec<u8>> {
        self.now = now;
        let mut out = Vec::new();

        if let Some(outgoing) = &mut self.outgoing {
            let gave_up = outgoing.link.tick(now) == Tick::GaveUp;
            if gave_up || now >= outgoing.until {
                let reason = if outgoing.link.was_sent() {
                    Reason::Timeout
                } else {
                    Reason::NoConnection
                };
                // TS 24.011 §5.3.4: the other side is told, if that is possible.
                if outgoing.link.was_sent() {
                    out.extend(outgoing.link.error(CpCause::PROTOCOL_ERROR));
                }
                // The CP layer failed, or TR1M expired (§6.3.3.1.2).
                self.finish(Err(reason), !gave_up);
            }
        }
        if let Some(answer) = &mut self.answer {
            if answer.link.tick(now) == Tick::GaveUp || now >= answer.until {
                warn!("SMS: no CP-ACK to the answer of the UE");
                out.extend(answer.link.error(CpCause::PROTOCOL_ERROR));
                self.answer = None;
            }
        }

        self.start_next();
        if !ready {
            return Vec::new();
        }
        out.extend(self.take_due());
        out
    }

    /// The container of a DL NAS TRANSPORT. Returns the containers that answer it.
    pub fn handle(&mut self, container: &[u8]) -> Vec<Vec<u8>> {
        let message = match CpMessage::decode(container) {
            Ok(message) => message,
            Err(error) => {
                warn!("SMS: {error}");
                let Some(answer) = error.answer() else {
                    return Vec::new();
                };
                // §9.2: after a CP-ERROR the UE is idle again.
                if let CpBody::Error(cause) = &answer.body {
                    self.end(answer.transaction, Reason::Cp(cause.number()));
                }
                return encoded(&answer).into_iter().collect();
            }
        };
        debug!("SMS: received {message:?}");
        // How the UE names this transaction
        let ours = message.transaction.of_the_other_side();
        if ours.value == TransactionId::RESERVED {
            return Vec::new();
        }
        match message.body {
            CpBody::Ack if self.acknowledge(ours) => Vec::new(),
            CpBody::Ack => cp_error(ours, CpCause::INVALID_TRANSACTION_IDENTIFIER),
            CpBody::Error(cause) => {
                self.end(ours, Reason::Cp(cause.number()));
                Vec::new()
            }
            CpBody::Data(rpdu) if ours.to_originator => self.take_request(ours, &rpdu),
            CpBody::Data(rpdu) if self.is_outgoing(ours) => self.take_answer(ours, &rpdu),
            // §9.2.2: of no transaction of the UE
            CpBody::Data(_) => Vec::new(),
        }
    }

    /// The AMF sent back `container`, which it could not forward, with the 5GMM cause `cause`
    /// (TS 24.501 §5.4.5.3.3).
    pub fn not_forwarded(&mut self, container: &[u8], cause: u8) {
        if let Some(outgoing) = &self.outgoing {
            if outgoing.link.is(container) {
                self.finish(Err(Reason::Mm(cause)), false);
                return;
            }
        }
        if self.answer.as_ref().is_some_and(|a| a.link.is(container)) {
            self.answer = None;
        }
        info!("SMS: the AMF did not forward an answer (5GMM cause #{cause})");
    }

    /// RRC could not send `container`. It goes again with the next connection.
    pub fn not_sent(&mut self, container: &[u8]) {
        let links = [
            self.outgoing.as_mut().map(|o| &mut o.link),
            self.answer.as_mut().map(|a| &mut a.link),
        ];
        for link in links.into_iter().flatten() {
            if link.is(container) {
                link.not_sent();
            }
        }
    }

    fn is_outgoing(&self, transaction: TransactionId) -> bool {
        self.outgoing
            .as_ref()
            .is_some_and(|o| o.link.transaction() == transaction && o.link.was_sent())
    }

    fn is_answered(&self, transaction: TransactionId) -> bool {
        self.answer
            .as_ref()
            .is_some_and(|a| a.link.transaction() == transaction)
    }

    /// A CP-ACK. False if it belongs to nothing.
    fn acknowledge(&mut self, transaction: TransactionId) -> bool {
        if self.is_answered(transaction) {
            self.answer = None;
            true
        } else if self.is_outgoing(transaction) {
            // A second one answers a repetition that crossed the first one.
            if let Some(outgoing) = &mut self.outgoing {
                outgoing.link.acknowledged();
            }
            true
        } else {
            false
        }
    }

    /// A CP-ERROR ends the transaction.
    fn end(&mut self, transaction: TransactionId, reason: Reason) {
        if self.is_answered(transaction) {
            info!("SMS: the answer of the UE failed: {reason}");
            self.answer = None;
        } else if self.is_outgoing(transaction) {
            self.finish(Err(reason), false);
        }
    }

    /// A CP-DATA in the transaction of the UE: the answer of the service centre.
    fn take_answer(&mut self, ours: TransactionId, rpdu: &[u8]) -> Vec<Vec<u8>> {
        // It counts as the CP-ACK too, should that be lost (§5.3.4).
        self.acknowledge(ours);
        let reference = self.outgoing.as_ref().map(|o| o.reference);
        let refused = |reference, cause| {
            let error = RpMessage {
                reference,
                body: RpBody::Error { cause, tpdu: None },
            };
            [cp_ack(ours), cp_data(ours, &error)].concat()
        };
        let message = match RpMessage::decode(rpdu, Direction::ToUe) {
            Ok(message) => message,
            Err(error) => {
                warn!("SMS: {error}");
                let answer = error.answer().map(|answer| cp_data(ours, &answer));
                return [cp_ack(ours), answer.unwrap_or_default()].concat();
            }
        };
        debug!("SMS: received {message:?}");
        let (result, is_temporary) = match message.body {
            RpBody::Ack { .. } if Some(message.reference) == reference => (Ok(()), false),
            RpBody::Ack { .. } => return refused(message.reference, RpCause::INVALID_REFERENCE),
            RpBody::Error { cause, .. } if Some(message.reference) == reference => {
                (Err(Reason::Rp(cause.0)), !cause.is_permanent())
            }
            RpBody::Error { .. } => return cp_ack(ours),
            RpBody::Data { .. } | RpBody::MemoryAvailable => {
                return refused(message.reference, RpCause::NOT_COMPATIBLE_WITH_STATE)
            }
        };
        self.finish(result, is_temporary);
        // §5.4: the CP-DATA of the next message takes the place of the last CP-ACK.
        self.start_next();
        let next = self.take_due();
        if next.is_empty() {
            cp_ack(ours)
        } else {
            next
        }
    }

    /// A CP-DATA that begins a transaction of the network.
    fn take_request(&mut self, ours: TransactionId, rpdu: &[u8]) -> Vec<Vec<u8>> {
        let request = CpBody::Data(rpdu.to_vec());
        if self.is_answered(ours) && self.answer.as_ref().is_some_and(|a| a.to == request) {
            // The CP-ACK was lost. The answer has its own repetition.
            return cp_ack(ours);
        }
        // §5.4: a new one is the CP-ACK to the last answer, should that be lost.
        self.answer = None;
        let answer = match RpMessage::decode(rpdu, Direction::ToUe) {
            Ok(message) => {
                debug!("SMS: received {message:?}");
                let body = match message.body {
                    RpBody::Data { tpdu, .. } => self.take_tpdu(&tpdu),
                    // §9.3.2: of no message of the UE
                    RpBody::Error { .. } => return cp_error(ours, CpCause::PROTOCOL_ERROR),
                    RpBody::Ack { .. } | RpBody::MemoryAvailable => RpBody::Error {
                        cause: RpCause::INVALID_REFERENCE,
                        tpdu: None,
                    },
                };
                Some(RpMessage {
                    reference: message.reference,
                    body,
                })
            }
            Err(error) => {
                warn!("SMS: {error}");
                error.answer()
            }
        };
        let mut out = cp_ack(ours);
        if let Some(container) = answer.and_then(|answer| cp_data(ours, &answer).pop()) {
            let mut link = Link::new(ours, container);
            out.extend(link.take(self.now));
            self.answer = Some(Answer {
                to: request,
                until: self.now + TR1M,
                link,
            });
        }
        out
    }

    /// Keep the message or the status report in `tpdu`. Returns the answer.
    fn take_tpdu(&mut self, tpdu: &[u8]) -> RpBody {
        let refuse = |cause, failure| {
            let report = DeliverReport {
                failure_cause: Some(failure),
                ..DeliverReport::default()
            };
            RpBody::Error {
                cause,
                tpdu: Some(report.encode()),
            }
        };
        match TpduToUe::decode(tpdu) {
            Ok(TpduToUe::Deliver(message)) => {
                if let Some(known) = self.received.iter_mut().find(|r| r.is(&message)) {
                    known.times = known.times.saturating_add(1);
                    info!("SMS: a received message came again");
                } else if self.received.len() >= self.storage {
                    self.refused_for_memory = true;
                    info!("SMS: message refused, the storage is full");
                    return refuse(
                        RpCause::MEMORY_CAPACITY_EXCEEDED,
                        FCS_MEMORY_CAPACITY_EXCEEDED,
                    );
                } else {
                    let id = self.next_received_id;
                    self.next_received_id += 1;
                    self.received.push(Received {
                        id,
                        message,
                        times: 1,
                    });
                    info!("SMS: message received, {} stored", self.received.len());
                }
            }
            Ok(TpduToUe::StatusReport(report)) => self.take_status(&report),
            Err(error) => {
                warn!("SMS: {error}");
                return refuse(RpCause::PROTOCOL_ERROR, FCS_UNSPECIFIED);
            }
        }
        RpBody::Ack { tpdu: None }
    }

    fn take_status(&mut self, report: &StatusReport) {
        // The type of number may be another one than the user wrote.
        let digits = |address: &Address| address.to_string().trim_start_matches('+').to_string();
        let recipient = digits(&report.recipient);
        // TP-MR comes round again after 256 messages: the last one counts.
        let message = self
            .sent
            .iter_mut()
            .rev()
            .filter(|m| m.wants_report && digits(&m.to) == recipient)
            .find_map(|m| {
                let id = m.id;
                let mut parts = m.parts.iter_mut();
                let part = parts.find(|p| p.reference == Some(report.reference))?;
                Some((id, part))
            });
        match message {
            Some((id, part)) if !report.of_command => {
                part.status = Some(report.status);
                info!("SMS {id}: status report {:#04x}", report.status);
            }
            _ => info!("SMS: a status report of no message that the UE knows"),
        }
    }

    /// The transaction of the UE is over. `is_temporary` is the kind of error after which
    /// RP-SMMA goes once more (§6.3.3.1.2).
    fn finish(&mut self, result: Result<(), Reason>, is_temporary: bool) {
        let Some(outgoing) = self.outgoing.take() else {
            return;
        };
        match (outgoing.errand, result) {
            (Errand::Message { id, part }, _) => {
                let state = result.map_or_else(State::Failed, |()| State::Accepted);
                match result {
                    Ok(()) => info!("SMS {id}: part {} accepted", part + 1),
                    Err(reason) => {
                        warn!("SMS {id}: part {} failed: {reason}", part + 1);
                        // The rest alone is of no use to the recipient.
                        self.queue.retain(|(waits, _)| *waits != id);
                    }
                }
                let message = self.sent.iter_mut().find(|m| m.id == id);
                if let Some(part) = message.and_then(|m| m.parts.get_mut(part)) {
                    part.state = state;
                }
            }
            (Errand::MemoryAvailable { again: false }, Err(_)) if is_temporary => {
                self.notification = Some(Notification {
                    from: self.now + TRAM,
                    again: true,
                });
            }
            (Errand::MemoryAvailable { .. }, Ok(())) => {
                info!("SMS: the network knows of the memory")
            }
            (Errand::MemoryAvailable { .. }, Err(reason)) => {
                warn!("SMS: memory available notification failed: {reason}");
            }
        }
    }

    /// Begin the next transaction of the UE, if none is open.
    fn start_next(&mut self) {
        while self.outgoing.is_none() {
            let due = self.notification.filter(|n| self.now >= n.from);
            let (errand, body) = if let Some(Notification { again, .. }) = due {
                self.notification = None;
                let errand = Errand::MemoryAvailable { again };
                (errand, RpBody::MemoryAvailable)
            } else if let Some((id, part)) = self.queue.pop_front() {
                let Some(tpdu) = self.next_submit(id, part) else {
                    continue;
                };
                let body = RpBody::Data {
                    service_centre: self.service_centre.clone(),
                    tpdu,
                };
                (Errand::Message { id, part }, body)
            } else {
                return;
            };
            let reference = self.next_rp_reference;
            self.next_rp_reference = reference.wrapping_add(1);
            let transaction = TransactionId {
                value: self.next_transaction,
                to_originator: false,
            };
            self.next_transaction = (self.next_transaction + 1) % TransactionId::RESERVED;
            let message = RpMessage { reference, body };
            let Some(container) = cp_data(transaction, &message).pop() else {
                continue;
            };
            self.outgoing = Some(Outgoing {
                errand,
                reference,
                until: self.now + TR1M,
                link: Link::new(transaction, container),
            });
        }
    }

    /// The SMS-SUBMIT of a part, with a TP-MR of its own.
    fn next_submit(&mut self, id: u32, part: usize) -> Option<Vec<u8>> {
        let reference = self.next_tp_reference;
        let at = self.sent.iter().position(|m| m.id == id)?;
        let message = &self.sent[at];
        let user_data = &message.parts.get(part)?.user_data;
        let submit = self.submit(&message.to, user_data, message.wants_report, reference);
        let tpdu = submit.encode().ok()?;
        self.next_tp_reference = reference.wrapping_add(1);
        self.sent[at].parts[part].reference = Some(reference);
        Some(tpdu)
    }

    fn submit(
        &self,
        to: &Address,
        user_data: &UserData,
        wants_report: bool,
        reference: u8,
    ) -> SmsSubmit {
        SmsSubmit {
            reject_duplicates: false,
            reply_path: false,
            status_report_request: wants_report,
            reference,
            destination: to.clone(),
            protocol_id: 0,
            validity: None,
            user_data: user_data.clone(),
        }
    }

    fn take_due(&mut self) -> Vec<Vec<u8>> {
        let now = self.now;
        let answer = self.answer.as_mut().and_then(|a| a.link.take(now));
        let outgoing = self.outgoing.as_mut().and_then(|o| o.link.take(now));
        answer.into_iter().chain(outgoing).collect()
    }
}

fn encoded(message: &CpMessage) -> Option<Vec<u8>> {
    message
        .encode()
        .inspect_err(|error| warn!("SMS: {error}"))
        .ok()
}

fn cp_ack(transaction: TransactionId) -> Vec<Vec<u8>> {
    let body = CpBody::Ack;
    encoded(&CpMessage { transaction, body })
        .into_iter()
        .collect()
}

fn cp_error(transaction: TransactionId, cause: CpCause) -> Vec<Vec<u8>> {
    let body = CpBody::Error(cause);
    encoded(&CpMessage { transaction, body })
        .into_iter()
        .collect()
}

fn cp_data(transaction: TransactionId, message: &RpMessage) -> Vec<Vec<u8>> {
    let rpdu = message
        .encode(Direction::ToNetwork)
        .inspect_err(|error| warn!("SMS: {error}"));
    let body = rpdu.ok().map(CpBody::Data);
    body.and_then(|body| encoded(&CpMessage { transaction, body }))
        .into_iter()
        .collect()
}
