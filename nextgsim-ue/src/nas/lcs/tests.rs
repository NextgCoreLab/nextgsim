use super::ss::tests::unhex;
use super::*;

const TA1: [u8; 6] = [0x00, 0xf1, 0x10, 0, 0, 1];
const TA2: [u8; 6] = [0x00, 0xf1, 0x10, 0, 0, 2];
const OTHER_PLMN: [u8; 6] = [0x00, 0xf1, 0x20, 0, 0, 2];
/// "entering" the tracking area TA1; what follows is the occurrence and the intervals.
const ENTER_TA1: &str = "8002 0640 a10d 300b 800102 8106 00f110000001";
const LEAVE_TA1: &str = "8002 0520 a10d 300b 800102 8106 00f110000001";
const INSIDE_TA1: &str = "8002 0410 a10d 300b 800102 8106 00f110000001";
const NAMES: &str = "8702 0a1b 8803 757269 8a02 7231";

fn s(n: u64) -> Duration {
    Duration::from_secs(n)
}

fn tlv(tag: u8, value: &[u8]) -> Vec<u8> {
    assert!(value.len() < 128);
    [&[tag, value.len() as u8], value].concat()
}

/// A REGISTER in transaction 2 that invokes `operation`.
fn register(operation: u8, argument: &[u8]) -> Vec<u8> {
    let invoke = [
        &unhex("020101 0201")[..],
        &[operation],
        &tlv(0x30, argument),
    ]
    .concat();
    [unhex("2b 3b"), tlv(0x1c, &tlv(0xa1, &invoke))].concat()
}

fn invoke(event_tag: u8, event: &str, rest: &str) -> Vec<u8> {
    let argument = [
        unhex("8001 00 8105 040a000007"),
        tlv(event_tag, &unhex(event)),
        unhex(rest),
    ]
    .concat();
    register(108, &argument)
}

/// The container and the Additional information of a plain UL NAS TRANSPORT.
fn container(pdu: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    let ul = UlNasTransport::decode(&mut &pdu[3..]).expect("a UL NAS TRANSPORT");
    assert_eq!(
        ul.payload_container_type,
        PayloadContainerType::LocationServices
    );
    (ul.payload_container, ul.additional_info)
}

/// A UE that has accepted a request at 0 s.
struct Ue {
    lcs: LcsEndpoint,
    cell: ServingCell,
    position: [f64; 3],
}

impl Ue {
    fn asked(event_tag: u8, event: &str) -> Self {
        Self::asked_with(event_tag, event, NAMES)
    }

    fn asked_with(event_tag: u8, event: &str, rest: &str) -> Self {
        let mut ue = Self {
            lcs: LcsEndpoint::default(),
            cell: ServingCell {
                tai: TA2,
                nci: 0x1_2345_6789,
            },
            position: [0.0; 3],
        };
        let answer = ue
            .send(&invoke(event_tag, event, rest), 0)
            .expect("an answer");
        assert_eq!(answer, unhex("ab 2a 1c 0c a20a 020101 3005 02016c 3000"));
        ue
    }

    /// A message of the network at `at`; the container of the answer.
    fn send(&mut self, message: &[u8], at: u64) -> Option<Vec<u8>> {
        let answer = self
            .lcs
            .handle_nas_container(message, Some(b"corr"), s(at))?;
        let (octets, info) = container(&answer);
        assert_eq!(info.as_deref(), Some(&b"corr"[..]), "the same routing");
        Some(octets)
    }

    /// Look at `at` without a connection.
    fn look(&mut self, at: u64) {
        self.lcs.observe(&Situation {
            now: s(at),
            position: self.position,
            cell: self.cell,
        });
    }

    /// Look at `at` and send the reports: the transaction and the argument of each.
    fn reports(&mut self, at: u64) -> Vec<(u8, Vec<u8>)> {
        self.look(at);
        let sent = self.lcs.take_reports(s(at));
        assert!(!self.lcs.has_report());
        sent.iter()
            .map(|pdu| {
                let (octets, info) = container(pdu);
                assert_eq!(info.as_deref(), Some(&b"r1"[..]), "deferred routing");
                let message = Message::decode(&octets).unwrap();
                assert_eq!(message.kind, MessageType::Register);
                assert!(!message.transaction.to_originator);
                let Some(Component::Invoke {
                    id: 1,
                    operation: 107,
                    parameter,
                }) = message.component
                else {
                    panic!("{message:?}");
                };
                (message.transaction.value, parameter)
            })
            .collect()
    }

    /// Like [`Self::reports`], for at most one report, which the network accepts. The
    /// event type and whether it is the last.
    fn report(&mut self, at: u64) -> Option<(u8, bool)> {
        let sent = self.reports(at);
        assert!(sent.len() <= 1, "{sent:?}");
        let (transaction, argument) = sent.first()?;
        self.answer(*transaction, "a20a 020101 3005 02016b 3000", at);
        assert_eq!(argument[2..4], [0x80, 1], "the event type comes first");
        Some((argument[4], argument.ends_with(&[0x87, 1, 2])))
    }

    fn answer(&mut self, transaction: u8, component: &str, at: u64) {
        let message = [
            vec![0x8b | transaction << 4, 0x2a],
            tlv(0x1c, &unhex(component)),
        ]
        .concat();
        assert_eq!(self.send(&message, at), None, "an answer is not answered");
    }
}

#[test]
fn entering_an_area_is_reported_each_time() {
    let mut ue = Ue::asked(0xa5, &format!("{ENTER_TA1} 8201 01"));
    assert_eq!(ue.report(1), None);
    ue.cell.tai = TA1;
    assert_eq!(ue.report(2), Some((1, false)));
    assert_eq!(ue.report(3), None, "still inside");
    ue.cell.tai = TA2;
    assert_eq!(ue.report(4), None, "leaving was not asked for");
    ue.cell.tai = TA1;
    assert_eq!(ue.report(5), Some((1, false)));
    assert_eq!(ue.lcs.active_requests(), 1);
}

/// A UE that is in the area when it is asked has not entered it.
#[test]
fn a_ue_that_begins_inside_has_not_entered() {
    let mut ue = Ue::asked(0xa5, &format!("{ENTER_TA1} 8201 01"));
    ue.cell.tai = TA1;
    assert_eq!(ue.report(1), None);
}

#[test]
fn a_one_time_event_ends_the_reporting() {
    let mut ue = Ue::asked(0xa5, &format!("{LEAVE_TA1} 8201 00"));
    ue.cell.tai = TA1;
    assert_eq!(ue.report(1), None);
    ue.cell.tai = TA2;
    assert_eq!(ue.report(2), Some((2, true)));
    assert_eq!(ue.lcs.active_requests(), 0);
}

/// An area can be one NR cell.
#[test]
fn a_cell_is_an_area() {
    let cell = "8002 0640 a111 300f 800103 8107 00f11012345678 8201 90 8201 00";
    let mut ue = Ue::asked(0xa5, cell);
    ue.cell.nci = 0x1_2345_6788;
    assert_eq!(ue.report(1), None);
    ue.cell.nci = 0x1_2345_6789;
    assert_eq!(ue.report(2), Some((1, true)));
}

/// Being inside is reported again after the minimum interval, no sooner.
#[test]
fn the_minimum_interval_is_kept() {
    let mut ue = Ue::asked(0xa5, &format!("{INSIDE_TA1} 8201 01 8301 0a"));
    ue.cell.tai = TA1;
    assert_eq!(
        ue.report(1),
        Some((3, false)),
        "the first needs no interval"
    );
    for at in 2..11 {
        assert_eq!(ue.report(at), None, "at {at} s");
    }
    assert_eq!(ue.report(11), Some((3, false)));
}

/// TS 23.273 §4.1a.5.1: an event during the minimum interval is reported later, "irrespective
/// of whether the area event still applies".
#[test]
fn an_event_within_the_minimum_interval_is_reported_later() {
    let mut ue = Ue::asked(0xa5, &format!("{ENTER_TA1} 8201 01 8301 0a"));
    ue.look(0);
    ue.cell.tai = TA1;
    assert_eq!(ue.report(1), Some((1, false)));
    ue.cell.tai = TA2;
    assert_eq!(ue.report(2), None);
    ue.cell.tai = TA1;
    assert_eq!(ue.report(3), None);
    ue.cell.tai = TA2;
    assert_eq!(ue.report(10), None);
    assert_eq!(ue.report(11), Some((1, false)));
}

/// The maximum interval counts from the last report of any kind.
#[test]
fn the_maximum_interval_is_reported() {
    let mut ue = Ue::asked(0xa5, &format!("{ENTER_TA1} 8201 01 8401 14"));
    assert_eq!(ue.report(19), None);
    assert_eq!(ue.report(20), Some((5, false)));
    ue.cell.tai = TA1;
    assert_eq!(ue.report(30), Some((1, false)));
    assert_eq!(ue.report(49), None);
    assert_eq!(ue.report(50), Some((5, false)));
}

/// Motion is the straight line from where the last report was made, in all three
/// dimensions.
#[test]
fn motion_counts_from_the_last_report() {
    let mut ue = Ue::asked(0xa6, "8001 32 8101 01");
    ue.position = [100.0, 0.0, 0.0];
    assert_eq!(ue.report(1), None, "the first look is where it begins");
    ue.position = [130.0, 39.0, 0.0];
    assert_eq!(ue.report(2), None, "49.2 m");
    ue.position = [130.0, 0.0, 40.0];
    assert_eq!(ue.report(3), Some((4, false)), "50 m");
    ue.position = [100.0, 0.0, 0.0];
    assert_eq!(ue.report(4), Some((4, false)), "50 m back");
    ue.position = [149.0, 0.0, 0.0];
    assert_eq!(ue.report(5), None);
}

/// The periods follow each other without a drift, and the last report says so.
#[test]
fn a_periodic_event_is_reported_as_often_as_asked() {
    let mut ue = Ue::asked(0xa4, "a006 0201 03 0201 05");
    let mut at = Vec::new();
    for now in 1..40 {
        if let Some((event, last)) = ue.report(now) {
            at.push((now, event, last));
        }
    }
    assert_eq!(at, [(5, 0, false), (10, 0, false), (15, 0, true)]);
    assert_eq!(ue.lcs.active_requests(), 0);
}

/// A delayed periodic report starts the next period (TS 23.273 §4.1a.5.1 c).
#[test]
fn a_delayed_periodic_report_moves_the_next() {
    let mut ue = Ue::asked(0xa4, "a006 0201 03 0201 05");
    ue.look(5);
    assert!(ue.lcs.has_report(), "waits for the connection");
    assert_eq!(ue.report(8), Some((0, false)));
    assert_eq!(ue.report(12), None);
    assert_eq!(ue.report(13), Some((0, false)));
}

#[test]
fn the_reporting_ends_with_its_duration() {
    let mut ue = Ue::asked(0xa5, &format!("{ENTER_TA1} 8201 01 8601 1e"));
    ue.look(29);
    assert_eq!(ue.lcs.active_requests(), 1);
    ue.cell.tai = TA1;
    assert_eq!(ue.report(30), None);
    assert_eq!(ue.lcs.active_requests(), 0);
}

/// The event report allowed area: only inside it, or only outside of it.
#[test]
fn the_allowed_area_decides_whether_to_report() {
    let area = "af0d 300b 800102 8106 00f110000001";
    for (indication, tai_that_reports, tai_that_does_not) in
        [("", TA1, TA2), ("9001 00", TA1, TA2), ("9001 01", TA2, TA1)]
    {
        let rest = format!("{NAMES} {area} {indication}");
        let mut ue = Ue::asked_with(0xa6, "8001 0a 8101 00", &rest);
        ue.look(0);
        ue.position = [10.0, 0.0, 0.0];
        ue.cell.tai = tai_that_does_not;
        assert_eq!(ue.report(1), None, "{indication}");
        ue.cell.tai = tai_that_reports;
        assert_eq!(ue.report(2), Some((4, true)), "{indication}");
    }
}

/// A report without an answer is sent three times, then kept until the PLMN changes
/// (TS 23.273 §6.3.1 step 26).
#[test]
fn a_report_without_an_answer_is_sent_again() {
    let mut ue = Ue::asked(0xa6, "8001 0a 8101 00");
    ue.look(0);
    ue.position = [10.0, 0.0, 0.0];
    let first = ue.reports(1);
    assert_eq!(first.len(), 1);
    assert!(ue.reports(10).is_empty());
    let second = ue.reports(11);
    assert_eq!(second[0].1, first[0].1, "the same report");
    assert_ne!(second[0].0, first[0].0, "in a new transaction");
    // An answer to the first comes too late.
    ue.answer(first[0].0, "a203 020101", 12);
    assert_eq!(ue.reports(21).len(), 1);
    assert!(ue.reports(31).is_empty(), "three times are enough");
    assert!(ue.reports(60).is_empty());
    assert_eq!(ue.lcs.reports_sent(), 3);
    ue.cell.tai = OTHER_PLMN;
    assert_eq!(ue.report(61), Some((4, true)));
    assert_eq!(ue.lcs.active_requests(), 0);
}

/// The network can end the reporting with its answer, or by not knowing the request.
#[test]
fn an_answer_can_end_the_reporting() {
    for (component, ends) in [
        ("a203 020101", false),
        ("a20d 020101 3008 02016b 3003 810102", true),
        ("a306 020101 020124", true),
        ("a406 020101 810101", true),
        ("a306 020101 020122", false),
    ] {
        let mut ue = Ue::asked(0xa6, "8001 0a 8101 01");
        ue.look(0);
        ue.position = [10.0, 0.0, 0.0];
        let (transaction, _) = ue.reports(1)[0];
        ue.answer(transaction, component, 1);
        assert_eq!(ue.lcs.active_requests() == 0, ends, "{component}");
    }
}

/// The LMF can name another LMF for the next reports.
#[test]
fn an_answer_can_change_the_routing() {
    let mut ue = Ue::asked(0xa6, "8001 0a 8101 01");
    ue.look(0);
    ue.position = [10.0, 0.0, 0.0];
    let (transaction, _) = ue.reports(1)[0];
    ue.answer(transaction, "a20e 020101 3009 02016b 3004 80027232", 1);
    ue.position = [20.0, 0.0, 0.0];
    ue.look(2);
    let sent = ue.lcs.take_reports(s(2));
    assert_eq!(container(&sent[0]).1.as_deref(), Some(&b"r2"[..]));
}

/// The octets of the cancellation are those of nextgcore's AMF.
#[test]
fn the_network_cancels_a_request() {
    let mut ue = Ue::asked(0xa6, "8001 0a 8101 01");
    let cancel = register(106, &unhex("8002 0a1b 8203 757269"));
    let other = register(106, &unhex("8002 0a1c 8203 757269"));
    assert_eq!(
        ue.send(&other, 1),
        Some(unhex("ab 2a 1c 08 a306 020101 020124"))
    );
    assert_eq!(ue.lcs.active_requests(), 1);
    assert_eq!(ue.send(&cancel, 1), Some(unhex("ab 2a 1c 05 a203 020101")));
    assert_eq!(ue.lcs.active_requests(), 0);
    ue.look(1);
    ue.position = [10.0, 0.0, 0.0];
    assert_eq!(ue.report(2), None);
}

/// What the UE does not support is refused, so that the LMF need not wait.
#[test]
fn what_is_not_supported_is_refused() {
    let mut lcs = LcsEndpoint::default();
    let mut send = |message: &[u8]| {
        let answer = lcs.handle_nas_container(message, None, s(0))?;
        let (octets, info) = container(&answer);
        assert_eq!(info, None);
        Some(octets)
    };
    let only_e_utra = invoke(0xa6, "8001 0a", &format!("{NAMES} 8b02 0640"));
    assert_eq!(
        send(&only_e_utra),
        Some(unhex("ab 2a 1c 08 a306 020101 020115"))
    );
    assert_eq!(
        send(&register(114, &[])),
        Some(unhex("ab 2a 1c 08 a406 020101 810101")),
        "an unknown operation"
    );
    assert_eq!(
        send(&unhex("2b 3b 1c 02 a1 09")),
        Some(unhex("ab 2a 1c 07 a405 0500 800102")),
        "badly structured"
    );
    assert_eq!(send(&unhex("2b 2a")), None, "the network ends its dialogue");
    assert_eq!(send(&unhex("ab 2a")), None, "an answer to nothing");
    assert_eq!(send(&[]), None);
    assert_eq!(lcs.active_requests(), 0);
}

/// 16 requests, and no more. The same request again takes the place of the old one.
#[test]
fn the_number_of_requests_has_a_limit() {
    let mut lcs = LcsEndpoint::default();
    let mut ask = |reference: u8| {
        let names = format!("8701 {reference:02x} 8803 757269 8a02 7231");
        let message = invoke(0xa6, "8001 0a 8101 01", &names);
        let answer = lcs.handle_nas_container(&message, None, s(0)).unwrap();
        container(&answer).0
    };
    for reference in 0..16 {
        assert_eq!(ask(reference)[4], 0xa2, "{reference}");
    }
    assert_eq!(ask(16), unhex("ab 2a 1c 08 a306 020101 020133"));
    assert_eq!(ask(3)[4], 0xa2);
    assert_eq!(lcs.active_requests(), 16);

    // Seven transactions at a time; the others wait.
    let mut situation = Situation {
        now: s(1),
        position: [0.0; 3],
        cell: ServingCell { tai: TA1, nci: 1 },
    };
    lcs.observe(&situation);
    situation.position[0] = 10.0;
    lcs.observe(&situation);
    assert_eq!(lcs.take_reports(s(1)).len(), 7);
    assert!(lcs.has_report());
    assert!(lcs.take_reports(s(1)).is_empty());
}
