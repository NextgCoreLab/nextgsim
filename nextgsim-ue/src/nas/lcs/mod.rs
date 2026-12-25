//! Periodic and triggered location events at the UE (nextgsim#974, TS 23.273 §6.3.1,
//! TS 24.571 §5.2.1.3, §5.2.1.4 and §5.2.2.4).
//!
//! The LMF asks with an LCS Periodic-Triggered Invoke, in a DL NAS TRANSPORT with the
//! payload container type "Location services message container". The UE answers whether
//! it supports the event and then watches for it: an area event over the tracking area
//! and cell it is camped on, a motion event over its simulated position, a periodic
//! event over the time. It sends an event report for each, with the deferred routing
//! identifier of the request in the Additional information, so that the AMF finds the
//! LMF. The AMF ends the reporting with an LCS Cancel Deferred Location.
//!
//! The endpoint has no clock, no radio and no connection of its own. The NAS task calls
//! [`LcsEndpoint::observe`] every second with what the UE knows, and sends what
//! [`LcsEndpoint::take_reports`] gives once there is a signalling connection
//! ([`crate::nas::drive_location_events`]).
//!
//! Not supported, and refused with "facility not supported": reports over a user plane
//! connection, a scheduled location time, a request that does not allow NR, and areas
//! of EPS only. LPP messages embedded in the invoke are not answered: the LMF positions
//! the UE after the report.

mod ss;

use std::time::Duration;

use nextgsim_nas::ies::ie1::PayloadContainerType;
use nextgsim_nas::messages::mm::UlNasTransport;
use tracing::{debug, info, warn};

use ss::{
    error_code, operation, Area, Component, EventType, Message, MessageType, Problem, Transaction,
    Trigger, TriggeredInvoke,
};

/// How many requests the UE keeps. One more is refused with "resource limitation".
const MAX_REQUESTS: usize = 16;

/// How long the UE waits for the answer to a report: the shortest T(LCSL) of TS 24.080
/// §4.5 (10 s to 300 s).
const ANSWER_WAIT: Duration = Duration::from_secs(10);

/// How often a report without an answer is sent in all (TS 23.273 §6.3.1 step 26, "a
/// predefined maximum").
const MAX_SENDS: u8 = 3;

/// The cell that the UE is camped on or connected to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServingCell {
    /// The TAI as it is coded in NAS: PLMN and TAC.
    pub tai: [u8; 6],
    /// The NR cell identity, 36 bits.
    pub nci: u64,
}

impl ServingCell {
    fn plmn(&self) -> [u8; 3] {
        [self.tai[0], self.tai[1], self.tai[2]]
    }

    fn is_in(&self, areas: &[Area]) -> bool {
        areas.iter().any(|area| match area {
            Area::TrackingArea(tai) => *tai == self.tai,
            Area::Cell { plmn, nci } => *plmn == self.plmn() && *nci == self.nci,
        })
    }
}

/// What the UE knows at one moment.
#[derive(Debug, Clone, Copy)]
pub struct Situation {
    /// Since any fixed moment, the same in every call.
    pub now: Duration,
    /// The simulated position in metres.
    pub position: [f64; 3],
    pub cell: ServingCell,
}

/// A report that waits for the connection or for its answer.
#[derive(Debug, Clone, Copy)]
struct Report {
    event: EventType,
    /// The reporting ends with it.
    last: bool,
    /// When the event happened.
    due: Duration,
    sends: u8,
    /// The transaction it was sent in, and when.
    sent: Option<(u8, Duration)>,
}

/// A request that the UE accepted.
#[derive(Debug)]
struct Request {
    invoke: TriggeredInvoke,
    accepted: Duration,
    /// When the periodic timer or the maximum reporting time began.
    timer_from: Duration,
    /// When the last report was sent the first time.
    last_report: Option<Duration>,
    /// The position that motion is measured from; `None` before the first look.
    origin: Option<[f64; 3]>,
    /// Whether the UE was in the area at the last look.
    inside: Option<bool>,
    /// An area or motion event that is not reported yet. TS 23.273 §4.1a.5.1: it is
    /// reported "later when possible irrespective of whether the area event still
    /// applies".
    detected: Option<EventType>,
    /// The periodic events so far.
    events: u32,
    /// The last event has happened: nothing more to watch for.
    finished: bool,
    report: Option<Report>,
    /// A report that was never answered, and the PLMN it was sent in: it is sent again
    /// in another PLMN (TS 23.273 §6.3.1 step 26).
    unanswered: Option<(Report, [u8; 3])>,
}

fn seconds(n: u32) -> Duration {
    Duration::from_secs(u64::from(n))
}

impl Request {
    fn new(invoke: TriggeredInvoke, now: Duration) -> Self {
        Self {
            invoke,
            accepted: now,
            timer_from: now,
            last_report: None,
            origin: None,
            inside: None,
            detected: None,
            events: 0,
            finished: false,
            report: None,
            unanswered: None,
        }
    }

    fn is_named(&self, reference: &[u8], hgmlc_uri: &[u8]) -> bool {
        self.invoke.reference == reference && self.invoke.hgmlc_uri == hgmlc_uri
    }

    /// Whether the duration of the reporting is over.
    fn is_over(&self, now: Duration) -> bool {
        self.invoke
            .duration
            .is_some_and(|d| now >= self.accepted + seconds(d))
    }

    /// Note an area or motion event that has happened since the last look.
    fn detect(&mut self, s: &Situation) {
        let origin = *self.origin.get_or_insert(s.position);
        let found = match &self.invoke.trigger {
            Trigger::Periodic { .. } => None,
            Trigger::Area { events, areas } => {
                let inside = s.cell.is_in(areas);
                // A UE that is in the area when it is asked has not entered it.
                match (self.inside.replace(inside), inside) {
                    (Some(false), true) if events.entering => Some(EventType::EnteringArea),
                    (Some(true), false) if events.leaving => Some(EventType::LeavingArea),
                    (_, true) if events.inside => Some(EventType::InsideArea),
                    _ => None,
                }
            }
            Trigger::Motion { distance } => {
                let square: f64 = origin
                    .iter()
                    .zip(&s.position)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum();
                (square.sqrt() >= f64::from(*distance)).then_some(EventType::Motion)
            }
        };
        // An entering or leaving is not replaced by "inside", which comes every second.
        match (self.detected, found) {
            (Some(_), Some(EventType::InsideArea)) | (_, None) => {}
            (_, found) => self.detected = found,
        }
    }

    /// The event to report now, and when it was due (TS 23.273 §6.3.1 step 22).
    fn trigger(&self, now: Duration) -> Option<(EventType, Duration)> {
        if let Trigger::Periodic { interval, .. } = self.invoke.trigger {
            let due = self.timer_from + seconds(interval);
            return (now >= due).then_some((EventType::Periodic, due));
        }
        let minimum = seconds(self.invoke.minimum_interval.unwrap_or(0));
        let may_report = self.last_report.is_none_or(|last| now >= last + minimum);
        if let Some(event) = self.detected.filter(|_| may_report) {
            return Some((event, now));
        }
        let maximum = seconds(self.invoke.maximum_interval?);
        (now >= self.timer_from + maximum).then_some((EventType::MaximumIntervalExpiration, now))
    }

    fn observe(&mut self, s: &Situation) {
        if let Some(report) = self.report {
            if let Some((_, at)) = report.sent.filter(|(_, at)| s.now >= *at + ANSWER_WAIT) {
                debug!("LCS event report sent at {at:?} was not answered");
                if report.sends < MAX_SENDS {
                    self.report = Some(Report {
                        sent: None,
                        ..report
                    });
                } else {
                    warn!(
                        "LCS: no answer to the event report ({:?}) after {MAX_SENDS} times; it \
                         is kept for another PLMN",
                        report.event
                    );
                    self.report = None;
                    self.unanswered = Some((report, s.cell.plmn()));
                }
            }
        }
        if let (None, Some((report, plmn))) = (self.report, self.unanswered) {
            if plmn != s.cell.plmn() {
                self.unanswered = None;
                self.report = Some(Report {
                    sends: 0,
                    sent: None,
                    ..report
                });
            }
        }
        if self.finished {
            return;
        }
        self.detect(s);
        if self.report.is_some() {
            return;
        }
        let Some((event, due)) = self.trigger(s.now) else {
            return;
        };

        self.detected = None;
        self.events += 1;
        let last = match self.invoke.trigger {
            Trigger::Periodic { amount, .. } => self.events >= amount,
            _ => self.invoke.one_time,
        };
        if let Some(allowed) = &self.invoke.allowed_area {
            if s.cell.is_in(allowed) == self.invoke.report_outside {
                debug!("LCS: {event:?} not reported here (event report allowed area)");
                if matches!(
                    event,
                    EventType::Periodic | EventType::MaximumIntervalExpiration
                ) {
                    self.timer_from = due;
                }
                // A one-time event is still to come; the periods are counted.
                self.finished = last && event == EventType::Periodic;
                return;
            }
        }
        info!("LCS: event {event:?} to report");
        self.finished = last;
        self.origin = Some(s.position);
        self.report = Some(Report {
            event,
            last,
            due,
            sends: 0,
            sent: None,
        });
    }

    /// Whether nothing can come from this request any more.
    fn is_done(&self, now: Duration) -> bool {
        self.is_over(now) || (self.finished && self.report.is_none() && self.unanswered.is_none())
    }

    fn transaction(&self) -> Option<u8> {
        self.report?.sent.map(|(transaction, _)| transaction)
    }
}

/// The UE's side of the location services messages.
#[derive(Debug, Default)]
pub struct LcsEndpoint {
    requests: Vec<Request>,
    next_transaction: u8,
    reports_sent: u32,
}

impl LcsEndpoint {
    /// How many requests the UE watches for.
    pub fn active_requests(&self) -> usize {
        self.requests.len()
    }

    /// How many event reports were sent, repeated ones included.
    pub fn reports_sent(&self) -> u32 {
        self.reports_sent
    }

    /// Handle the payload container of a DL NAS TRANSPORT. The answer, if any, is a
    /// plain UL NAS TRANSPORT with the `additional_info` of the message, the immediate
    /// routing identifier (TS 23.273 §6.3.1 step 17).
    pub fn handle_nas_container(
        &mut self,
        container: &[u8],
        additional_info: Option<&[u8]>,
        now: Duration,
    ) -> Option<Vec<u8>> {
        let (transaction, answer) = match Message::decode(container) {
            Ok(message) => (message.transaction, self.handle(message, now)?),
            Err(why) => {
                warn!("LCS message of the network discarded: {why}");
                // One that waits for an answer gets it: "Badly Structured Component".
                let reject = Component::Reject {
                    id: None,
                    problem: Problem::General(2),
                };
                (Message::register_transaction(container)?, reject)
            }
        };
        let answer = Message {
            kind: MessageType::ReleaseComplete,
            transaction: transaction.answer(),
            component: Some(answer),
        };
        uplink(&answer, additional_info)
    }

    /// Act on a message; the component of the RELEASE COMPLETE that answers it.
    fn handle(&mut self, message: Message, now: Duration) -> Option<Component> {
        let originator = message.transaction.to_originator;
        match (message.kind, message.component) {
            (MessageType::ReleaseComplete, component) if originator => {
                self.report_answered(message.transaction.value, component);
                None
            }
            (
                MessageType::Register,
                Some(Component::Invoke {
                    id,
                    operation,
                    parameter,
                }),
            ) if !originator => {
                let done = match operation {
                    operation::PERIODIC_TRIGGERED_INVOKE => self
                        .accept(&parameter, now)
                        .map(|()| Some((operation, ss::triggered_invoke_result()))),
                    operation::CANCEL_DEFERRED_LOCATION => self.cancel(&parameter).map(|()| None),
                    other => {
                        info!("LCS operation {other} is not supported: rejected");
                        return Some(Component::Reject {
                            id: Some(id),
                            problem: ss::UNRECOGNIZED_OPERATION,
                        });
                    }
                };
                Some(match done {
                    Ok(result) => Component::ReturnResult { id, result },
                    Err(Some(error)) => {
                        info!("LCS operation {operation} refused with error {error}");
                        Component::ReturnError { id, error }
                    }
                    Err(None) => {
                        info!("LCS operation {operation} rejected: its argument is mistyped");
                        Component::Reject {
                            id: Some(id),
                            problem: ss::MISTYPED_PARAMETER,
                        }
                    }
                })
            }
            (kind, _) => {
                debug!("LCS {kind:?} without a dialogue: ignored");
                None
            }
        }
    }

    fn accept(&mut self, parameter: &[u8], now: Duration) -> Result<(), ss::ArgumentError> {
        let invoke = ss::decode_triggered_invoke(parameter)?;
        self.requests.retain(|r| !r.is_done(now));
        // The same request again replaces the one before.
        let before = self.requests.len();
        self.requests
            .retain(|r| !r.is_named(&invoke.reference, &invoke.hgmlc_uri));
        if before == self.requests.len() && before >= MAX_REQUESTS {
            return Err(Some(error_code::RESOURCE_LIMITATION));
        }
        info!(
            "LCS: watching for {} (one time: {}, for {:?} s)",
            match &invoke.trigger {
                Trigger::Periodic { amount, interval } =>
                    format!("{amount} periodic events, every {interval} s"),
                Trigger::Area { events, areas } => format!("{events:?} of {} areas", areas.len()),
                Trigger::Motion { distance } => format!("a motion of {distance} m"),
            },
            invoke.one_time,
            invoke.duration,
        );
        self.requests.push(Request::new(invoke, now));
        Ok(())
    }

    fn cancel(&mut self, parameter: &[u8]) -> Result<(), ss::ArgumentError> {
        let (reference, hgmlc_uri) = ss::decode_cancel(parameter)?;
        let before = self.requests.len();
        self.requests
            .retain(|r| !r.is_named(&reference, &hgmlc_uri));
        if self.requests.len() == before {
            // "cannot identify the ongoing periodic or triggered location"
            return Err(Some(error_code::UNEXPECTED_DATA_VALUE));
        }
        info!("LCS: the network cancelled a location request");
        Ok(())
    }

    /// The network answered the report of `transaction`.
    fn report_answered(&mut self, transaction: u8, component: Option<Component>) {
        let Some(at) = self
            .requests
            .iter()
            .position(|r| r.transaction() == Some(transaction))
        else {
            debug!("LCS answer to no report that waits for one: ignored");
            return;
        };
        let request = &mut self.requests[at];
        request.report = None;
        let ends = match component {
            Some(Component::ReturnResult { result, .. }) => {
                let (routing, ends) = result
                    .and_then(|(_, result)| ss::decode_event_report_result(&result))
                    .unwrap_or_default();
                if routing.is_some() {
                    request.invoke.routing_identifier = routing;
                }
                ends
            }
            // The network has no such request (any more), or cannot read the reports.
            Some(
                Component::Reject { .. }
                | Component::ReturnError {
                    error: error_code::UNEXPECTED_DATA_VALUE | error_code::FACILITY_NOT_SUPPORTED,
                    ..
                },
            ) => {
                info!("LCS: the network refused the event report; no more are sent");
                true
            }
            other => {
                info!("LCS: event report not taken by the network: {other:?}");
                false
            }
        };
        if ends || request.finished {
            info!("LCS: the reporting of location events ended");
            self.requests.remove(at);
        }
    }

    /// Look for events (TS 23.273 §6.3.1 step 22). Called once a second, which is within
    /// every maximum event sampling interval.
    pub fn observe(&mut self, situation: &Situation) {
        for request in &mut self.requests {
            request.observe(situation);
        }
        self.requests.retain(|r| {
            let done = r.is_done(situation.now);
            if done {
                info!("LCS: the reporting of location events is over");
            }
            !done
        });
    }

    /// Whether a report waits for a signalling connection.
    pub fn has_report(&self) -> bool {
        self.requests
            .iter()
            .any(|r| r.report.is_some_and(|r| r.sent.is_none()))
    }

    /// The reports that wait, each as a plain UL NAS TRANSPORT, now that they can be
    /// sent. With all transactions in use, the others wait for the next call.
    pub fn take_reports(&mut self, now: Duration) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        for at in 0..self.requests.len() {
            let Some(report) = self.requests[at].report.filter(|r| r.sent.is_none()) else {
                continue;
            };
            // TI values 0 to 6 (TS 24.007 §11.2.3.1.3).
            let Some(transaction) = (0..7)
                .map(|n| (self.next_transaction + n) % 7)
                .find(|t| self.requests.iter().all(|r| r.transaction() != Some(*t)))
            else {
                break;
            };
            self.next_transaction = (transaction + 1) % 7;
            let request = &mut self.requests[at];
            let message = Message {
                kind: MessageType::Register,
                transaction: Transaction {
                    value: transaction,
                    to_originator: false,
                },
                component: Some(Component::Invoke {
                    id: 1,
                    operation: operation::EVENT_REPORT,
                    parameter: ss::event_report(&request.invoke, report.event, report.last),
                }),
            };
            let Some(pdu) = uplink(&message, request.invoke.routing_identifier.as_deref()) else {
                request.report = None;
                continue;
            };
            if report.sends == 0 {
                request.last_report = Some(now);
                // The next period begins with the report when that was delayed, and
                // otherwise with the event, so that the periods do not drift: the UE looks
                // once a second, so up to a second is not a delay.
                let delayed = now >= report.due + Duration::from_secs(2);
                request.timer_from = if delayed { now } else { report.due };
            }
            request.report = Some(Report {
                sends: report.sends + 1,
                sent: Some((transaction, now)),
                ..report
            });
            self.reports_sent += 1;
            info!(
                "LCS: sending event report {:?} (time {} of at most {MAX_SENDS})",
                report.event,
                report.sends + 1
            );
            out.push(pdu);
        }
        out
    }
}

/// The plain UL NAS TRANSPORT with `message`.
fn uplink(message: &Message, additional_info: Option<&[u8]>) -> Option<Vec<u8>> {
    let Some(octets) = message.encode(true) else {
        warn!("LCS message too long to send");
        return None;
    };
    let mut ul = UlNasTransport::new(PayloadContainerType::LocationServices, octets);
    ul.additional_info = additional_info.map(<[u8]>::to_vec);
    let mut pdu = Vec::new();
    ul.encode(&mut pdu);
    Some(pdu)
}

#[cfg(test)]
mod tests;
