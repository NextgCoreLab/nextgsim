//! The endpoint against a service centre that the tests play message by message.

use super::*;
use nextgsim_nas::sms::{Timestamp, TpduFromUe};

const PEER: &str = "+15550100002";
/// "Hello", packed in 7 bits, and a word in UCS2 ("Привет")
const HELLO: [u8; 5] = [0xc8, 0x32, 0x9b, 0xfd, 0x06];
const PRIVET: [u8; 12] = [4, 0x1f, 4, 0x40, 4, 0x38, 4, 0x32, 4, 0x35, 4, 0x42];

fn at(seconds: u64) -> Duration {
    Duration::from_secs(seconds)
}

fn hello() -> UserData {
    UserData::new(0, false, 5, HELLO.to_vec()).expect("user data")
}

fn privet() -> UserData {
    UserData::new(8, false, 12, PRIVET.to_vec()).expect("user data")
}

fn endpoint_with(storage: usize) -> SmsEndpoint {
    let config = SmsConfig {
        enabled: true,
        service_centre: "+15550100000".into(),
        storage,
    };
    SmsEndpoint::new(&config, 1).expect("SMS is on")
}

fn send(sms: &mut SmsEndpoint, parts: Vec<UserData>, wants_report: bool) -> u32 {
    let to = PEER.parse().expect("a number");
    sms.send(to, parts, wants_report).expect("taken")
}

fn state(sms: &SmsEndpoint, id: u32) -> State {
    let message = sms.sent().find(|m| m.id() == id);
    message.expect("the message").state()
}

fn from_network(transaction: TransactionId, body: CpBody) -> Vec<u8> {
    let message = CpMessage { transaction, body };
    message.encode().expect("encodes")
}

/// A transaction of the UE, as the network names it.
pub(super) fn mo(value: u8) -> TransactionId {
    TransactionId {
        value,
        to_originator: true,
    }
}

/// A transaction of the network, as the network names it.
pub(super) fn mt(value: u8) -> TransactionId {
    TransactionId {
        value,
        to_originator: false,
    }
}

fn rp(transaction: TransactionId, reference: u8, body: RpBody) -> Vec<u8> {
    let rpdu = RpMessage { reference, body }.encode(Direction::ToUe);
    from_network(transaction, CpBody::Data(rpdu.expect("encodes")))
}

pub(super) fn rp_ack(transaction: TransactionId, reference: u8) -> Vec<u8> {
    rp(transaction, reference, RpBody::Ack { tpdu: None })
}

pub(super) fn rp_error(transaction: TransactionId, reference: u8, cause: u8) -> Vec<u8> {
    let cause = RpCause(cause);
    rp(transaction, reference, RpBody::Error { cause, tpdu: None })
}

pub(super) fn rp_data(transaction: TransactionId, reference: u8, tpdu: Vec<u8>) -> Vec<u8> {
    let service_centre = "+15550100000".parse().expect("a number");
    let body = RpBody::Data {
        service_centre,
        tpdu,
    };
    rp(transaction, reference, body)
}

fn deliver(user_data: UserData, second: u8) -> Vec<u8> {
    deliver_from(PEER, user_data, second)
}

pub(super) fn deliver_from(from: &str, user_data: UserData, second: u8) -> Vec<u8> {
    let message = SmsDeliver {
        more_messages: false,
        loop_prevention: false,
        reply_path: false,
        status_report_indication: false,
        originator: from.parse().expect("a number"),
        protocol_id: 0,
        service_centre_time: Timestamp::new([27, 1, 15, 10, 30, second], 4),
        user_data,
    };
    message.encode().expect("encodes")
}

pub(super) fn status_report(reference: u8, recipient: &str, status: u8) -> Vec<u8> {
    let time = Timestamp::new([27, 1, 15, 10, 30, 45], 4);
    let report = StatusReport {
        more_messages: false,
        loop_prevention: false,
        of_command: false,
        reference,
        recipient: recipient.parse().expect("a number"),
        service_centre_time: time,
        discharge_time: time,
        status,
        parameters: None,
    };
    report.encode().expect("encodes")
}

/// The one container of `out`, read.
fn only(out: &[Vec<u8>]) -> CpMessage {
    let [container] = out else {
        panic!("{} containers", out.len());
    };
    CpMessage::decode(container).expect("a CP message")
}

fn rpdu(message: &CpMessage) -> RpMessage {
    let CpBody::Data(rpdu) = &message.body else {
        panic!("{message:?}");
    };
    RpMessage::decode(rpdu, Direction::ToNetwork).expect("an RP message")
}

fn submit(message: &CpMessage) -> SmsSubmit {
    let RpBody::Data { tpdu, .. } = rpdu(message).body else {
        panic!("{message:?}");
    };
    let TpduFromUe::Submit(submit) = TpduFromUe::decode(&tpdu).expect("a TPDU");
    submit
}

/// The CP-ACK and the answer of the UE to an RP-DATA.
fn acknowledged_and(out: &[Vec<u8>]) -> RpMessage {
    let [ack, answer] = out else {
        panic!("{} containers", out.len());
    };
    let ack = CpMessage::decode(ack).expect("a CP message");
    assert_eq!(ack.body, CpBody::Ack);
    let answer = CpMessage::decode(answer).expect("a CP message");
    assert_eq!(answer.transaction, ack.transaction);
    rpdu(&answer)
}

#[test]
fn off_by_default() {
    assert!(SmsEndpoint::new(&SmsConfig::default(), 0).is_none());
}

/// The whole way of one message, octet by octet: `mo-data`, `mo-cp-ack`, `mo-ack` and
/// `ue-cp-ack` of the vectors that the core is tested with too.
#[test]
fn a_message_is_sent_and_accepted() {
    let vectors = include_str!("../../../../nextgsim-nas/tests/data/sms-vectors.txt");
    let vector = |name: &str| -> Vec<u8> {
        let mut lines = vectors.lines().map(|line| line.split(" | "));
        let hex = lines.find_map(|mut f| (f.next() == Some(name)).then(|| f.nth(2)));
        let hex = hex.flatten().expect(name);
        let pairs = (0..hex.len()).step_by(2).map(|i| &hex[i..i + 2]);
        let octets = pairs.map(|pair| u8::from_str_radix(pair, 16));
        octets.collect::<Result<_, _>>().expect("hex")
    };
    let mut sms = endpoint_with(10);
    sms.next_rp_reference = 1;
    let id = send(&mut sms, vec![hello()], false);
    assert_eq!(sms.poll(at(1), true), [vector("mo-data")]);
    assert_eq!(state(&sms, id), State::Sending);
    assert!(sms.handle(&vector("mo-cp-ack")).is_empty());
    assert_eq!(sms.handle(&vector("mo-ack")), [vector("ue-cp-ack")]);
    assert_eq!(state(&sms, id), State::Accepted);
    for second in 2..100 {
        assert!(sms.poll(at(second), true).is_empty(), "nothing more");
    }
}

/// TC1*: three times in all, and then the message failed. The network gets a CP-ERROR.
#[test]
fn a_message_without_a_cp_ack_is_repeated_and_given_up() {
    let mut sms = endpoint_with(10);
    let id = send(&mut sms, vec![hello()], false);
    let mut sent = Vec::new();
    for second in 0..60 {
        let out = sms.poll(at(second), true);
        sent.extend(out.into_iter().map(|container| (second, container)));
    }
    let [first, second, third, error] = &sent[..] else {
        panic!("{} containers", sent.len());
    };
    assert_eq!((first.0, second.0, third.0, error.0), (0, 10, 20, 30));
    assert!(first.1 == second.1 && second.1 == third.1, "the same");
    let error = CpMessage::decode(&error.1).expect("a CP message");
    assert_eq!(error.body, CpBody::Error(CpCause::PROTOCOL_ERROR));
    assert_eq!(state(&sms, id), State::Failed(Reason::Timeout));
}

/// TR1M: a CP-ACK ends the repetition, but without an RP-ACK the message failed too.
#[test]
fn a_message_without_an_rp_ack_is_given_up() {
    let mut sms = endpoint_with(10);
    let id = send(&mut sms, vec![hello()], false);
    assert_eq!(sms.poll(at(0), true).len(), 1);
    assert!(sms.handle(&from_network(mo(0), CpBody::Ack)).is_empty());
    for second in 1..40 {
        assert!(sms.poll(at(second), true).is_empty(), "{second}");
    }
    assert_eq!(state(&sms, id), State::Sending);
    let error = only(&sms.poll(at(40), true));
    assert_eq!(error.body, CpBody::Error(CpCause::PROTOCOL_ERROR));
    assert_eq!(state(&sms, id), State::Failed(Reason::Timeout));
    // The answer comes too late: §9.2.2
    assert!(sms.handle(&rp_ack(mo(0), 0)).is_empty());
    assert_eq!(state(&sms, id), State::Failed(Reason::Timeout));
}

/// §5.3.4: the RP-ACK counts as the CP-ACK that was lost.
#[test]
fn an_answer_counts_as_the_cp_ack() {
    let mut sms = endpoint_with(10);
    let id = send(&mut sms, vec![hello()], false);
    sms.poll(at(0), true);
    assert_eq!(only(&sms.handle(&rp_ack(mo(0), 0))).body, CpBody::Ack);
    assert_eq!(state(&sms, id), State::Accepted);
    assert!(sms.poll(at(11), true).is_empty(), "no repetition");
}

#[test]
fn what_a_message_fails_with() {
    type Answer = fn(&mut SmsEndpoint, &[u8]);
    let cases: [(Answer, Reason, &str); 4] = [
        (
            |sms, _| assert_eq!(only(&sms.handle(&rp_error(mo(0), 0, 21))).body, CpBody::Ack),
            Reason::Rp(21),
            "rp-cause 21",
        ),
        (
            |sms, _| {
                let error = CpBody::Error(CpCause::NETWORK_FAILURE);
                assert!(sms.handle(&from_network(mo(0), error)).is_empty());
            },
            Reason::Cp(17),
            "cp-cause 17",
        ),
        (
            |sms, container| sms.not_forwarded(container, 90),
            Reason::Mm(90),
            "5gmm-cause 90",
        ),
        (
            // A CP-DATA of the network that cannot be read
            |sms, _| {
                let error = only(&sms.handle(&[0x89, 0x01, 0x05, 0x03]));
                let cause = CpCause::INVALID_MANDATORY_INFORMATION;
                assert_eq!(error.body, CpBody::Error(cause));
            },
            Reason::Cp(96),
            "cp-cause 96",
        ),
    ];
    for (answer, reason, text) in cases {
        let mut sms = endpoint_with(10);
        let id = send(&mut sms, vec![hello()], false);
        let out = sms.poll(at(0), true);
        answer(&mut sms, &out[0]);
        assert_eq!(state(&sms, id), State::Failed(reason));
        assert_eq!(reason.to_string(), text);
        // The next message is not held up.
        let next = send(&mut sms, vec![hello()], false);
        assert_eq!(submit(&only(&sms.poll(at(1), true))).reference, 2);
        assert_eq!(state(&sms, next), State::Sending);
    }
}

/// Answers that do not belong to the message change nothing (§9.2.2, §9.3.2).
#[test]
fn answers_of_other_messages() {
    let mut sms = endpoint_with(10);
    let id = send(&mut sms, vec![hello()], false);
    assert!(sms.handle(&rp_ack(mo(0), 0)).is_empty(), "nothing went out");
    let sent = sms.poll(at(0), true);

    assert!(sms.handle(&rp_ack(mo(3), 0)).is_empty(), "no transaction");
    let error = only(&sms.handle(&from_network(mo(3), CpBody::Ack)));
    assert_eq!(error.transaction, mt(3));
    let cause = CpCause::INVALID_TRANSACTION_IDENTIFIER;
    assert_eq!(error.body, CpBody::Error(cause));
    let error = CpBody::Error(CpCause::NETWORK_FAILURE);
    assert!(sms.handle(&from_network(mo(3), error)).is_empty());
    assert!(sms.handle(&from_network(mo(7), CpBody::Ack)).is_empty());

    let answer = acknowledged_and(&sms.handle(&rp_ack(mo(0), 9)));
    let invalid = |cause| RpBody::Error { cause, tpdu: None };
    assert_eq!(answer.body, invalid(RpCause::INVALID_REFERENCE));
    assert_eq!(answer.reference, 9);
    let out = sms.handle(&rp_error(mo(0), 9, 21));
    assert_eq!(only(&out).body, CpBody::Ack);
    let out = sms.handle(&rp_data(mo(0), 9, deliver(hello(), 1)));
    let cause = RpCause::NOT_COMPATIBLE_WITH_STATE;
    assert_eq!(acknowledged_and(&out).body, invalid(cause));
    assert!(sms.received().is_empty());
    // They show that the CP-DATA has arrived (§5.3.4), so it is not repeated.
    assert!(sms.poll(at(10), true).is_empty());

    sms.not_forwarded(&[0x09, 0x04], 90);
    assert_eq!(state(&sms, id), State::Sending);
    sms.not_forwarded(&sent[0], 90);
    assert_eq!(state(&sms, id), State::Failed(Reason::Mm(90)));
}

/// §5.4: the CP-DATA of the next message goes in place of the last CP-ACK, in another
/// transaction, and not before the first message is answered.
#[test]
fn one_message_after_the_other() {
    let mut sms = endpoint_with(10);
    for _ in 0..8 {
        send(&mut sms, vec![hello()], false);
    }
    let mut out = sms.poll(at(0), true);
    for n in 0..8 {
        let message = only(&out);
        assert_eq!(message.transaction, mt(n % 7), "7 is reserved");
        assert_eq!(rpdu(&message).reference, n);
        assert_eq!(submit(&message).reference, n + 1);
        assert!(sms.poll(at(1), true).is_empty());
        out = sms.handle(&rp_ack(mo(n % 7), n));
    }
    assert_eq!(only(&out).body, CpBody::Ack);
    assert!(sms.sent().all(|m| m.state() == State::Accepted));
}

/// A long message goes part by part. When one fails, the rest stays here.
#[test]
fn the_parts_of_a_message() {
    let mut sms = endpoint_with(10);
    let whole = send(&mut sms, vec![hello(), privet()], true);
    let broken = send(&mut sms, vec![hello(), privet(), hello()], false);
    let first = submit(&only(&sms.poll(at(0), true)));
    assert_eq!((first.user_data, first.reference), (hello(), 1));
    assert!(first.status_report_request);
    let second = submit(&only(&sms.handle(&rp_ack(mo(0), 0))));
    assert_eq!((second.user_data, second.reference), (privet(), 2));
    assert_eq!(state(&sms, whole), State::Sending);
    let third = submit(&only(&sms.handle(&rp_ack(mo(1), 1))));
    assert!(!third.status_report_request);
    assert_eq!(state(&sms, whole), State::Accepted);

    sms.handle(&rp_ack(mo(2), 2));
    assert_eq!(only(&sms.handle(&rp_error(mo(3), 3, 42))).body, CpBody::Ack);
    assert_eq!(state(&sms, broken), State::Failed(Reason::Rp(42)));
    assert!(sms.poll(at(1), true).is_empty(), "the third part stays");
}

/// §5.3.2.2: without a connection nothing goes and TC1* does not run, but TR1M does.
#[test]
fn a_message_waits_for_the_connection() {
    let mut sms = endpoint_with(10);
    assert!(!sms.needs_connection());
    send(&mut sms, vec![hello()], false);
    for second in 0..39 {
        assert!(sms.poll(at(second), false).is_empty());
        assert!(sms.needs_connection());
    }
    assert_eq!(sms.poll(at(39), true).len(), 1);
    assert!(!sms.needs_connection());

    let mut sms = endpoint_with(10);
    let id = send(&mut sms, vec![hello()], false);
    for second in 0..=40 {
        assert!(sms.poll(at(second), false).is_empty());
    }
    assert_eq!(state(&sms, id), State::Failed(Reason::NoConnection));
    assert!(!sms.needs_connection());
}

/// What RRC could not send goes again, and does not count as a repetition.
#[test]
fn a_message_that_rrc_did_not_send() {
    let mut sms = endpoint_with(10);
    send(&mut sms, vec![hello()], false);
    let out = sms.poll(at(0), true);
    sms.not_sent(&[1, 2, 3]);
    assert!(!sms.needs_connection());
    for _ in 0..5 {
        sms.not_sent(&out[0]);
        assert!(sms.needs_connection());
        assert_eq!(sms.poll(at(1), true), out);
    }

    let mut sms = endpoint_with(10);
    let out = sms.handle(&rp_data(mt(0), 7, deliver(hello(), 1)));
    sms.not_sent(&out[1]);
    assert_eq!(sms.poll(at(1), true), out[1..], "the RP-ACK");
}

#[test]
fn a_message_is_received() {
    let mut sms = endpoint_with(10);
    let data = rp_data(mt(2), 17, deliver(privet(), 1));
    let out = sms.handle(&data);
    let answer = acknowledged_and(&out);
    assert_eq!(answer.reference, 17);
    assert_eq!(answer.body, RpBody::Ack { tpdu: None });
    assert_eq!(only(&out[..1]).transaction, mo(2));
    let [received] = sms.received() else {
        panic!("{} messages", sms.received().len());
    };
    assert_eq!(received.message().originator.to_string(), PEER);
    assert_eq!(received.message().user_data, privet());
    assert_eq!(received.times(), 1);

    // The CP-ACK was lost: the same CP-DATA again is not a second message.
    assert_eq!(only(&sms.handle(&data)).body, CpBody::Ack);
    assert_eq!(sms.received()[0].times(), 1);
    // The answer of the UE is repeated until it is acknowledged.
    assert_eq!(sms.poll(at(10), true), out[1..]);
    assert!(sms.handle(&from_network(mt(2), CpBody::Ack)).is_empty());
    assert!(sms.poll(at(30), true).is_empty());

    // The service centre did not get the RP-ACK and delivers the message anew.
    let out = sms.handle(&rp_data(mt(3), 18, deliver(privet(), 1)));
    assert_eq!(acknowledged_and(&out).body, RpBody::Ack { tpdu: None });
    assert_eq!(sms.received().len(), 1);
    assert_eq!(sms.received()[0].times(), 2);
    // §5.4: another transaction stands for the CP-ACK. Another second is another message.
    let out = sms.handle(&rp_data(mt(4), 19, deliver(privet(), 2)));
    assert_eq!(acknowledged_and(&out).reference, 19);
    assert_eq!(sms.received().len(), 2);
    let repeated = sms.poll(at(40), true);
    assert_eq!(repeated, out[1..], "the last answer only");
}

/// The answer of the UE is given up in the end, with a connection or without.
#[test]
fn an_answer_is_given_up() {
    for ready in [true, false] {
        let mut sms = endpoint_with(10);
        sms.handle(&rp_data(mt(0), 1, deliver(hello(), 1)));
        let out: Vec<_> = (1..60).flat_map(|s| sms.poll(at(s), ready)).collect();
        assert_eq!(out.len(), if ready { 3 } else { 0 }, "2 and a CP-ERROR");
        assert!(!sms.needs_connection() && sms.answer.is_none());
    }
}

/// An RP-DATA that cannot be read is refused and not kept.
#[test]
fn a_message_that_cannot_be_read() {
    let mut sms = endpoint_with(10);
    let mut short = deliver(hello(), 1);
    short.truncate(12);
    let RpBody::Error { cause, tpdu } =
        acknowledged_and(&sms.handle(&rp_data(mt(0), 1, short))).body
    else {
        panic!("not refused");
    };
    assert_eq!(cause, RpCause::PROTOCOL_ERROR);
    let report = DeliverReport::decode(&tpdu.expect("a report"), true);
    assert_eq!(report.expect("decodes").failure_cause, Some(0xFF));

    // The reserved RP message type 7
    let data = CpBody::Data(vec![7, 33]);
    let answer = acknowledged_and(&sms.handle(&from_network(mt(1), data)));
    assert_eq!(answer.reference, 33);
    let cause = RpCause::UNKNOWN_MESSAGE_TYPE;
    assert_eq!(answer.body, RpBody::Error { cause, tpdu: None });
    // Neither an RP-ACK nor an RP-ERROR begins a transaction.
    let answer = acknowledged_and(&sms.handle(&rp_ack(mt(2), 5)));
    let cause = RpCause::INVALID_REFERENCE;
    assert_eq!(answer.body, RpBody::Error { cause, tpdu: None });
    let error = only(&sms.handle(&rp_error(mt(3), 5, 41)));
    assert_eq!(error.body, CpBody::Error(CpCause::PROTOCOL_ERROR));
    assert!(sms.handle(&[0x09]).is_empty() && sms.handle(&[0x7e, 0, 1]).is_empty());
    assert!(sms.received().is_empty());
}

#[test]
fn a_status_report_finds_its_message() {
    let mut sms = endpoint_with(10);
    let without = send(&mut sms, vec![hello()], false);
    let with = send(&mut sms, vec![hello()], true);
    sms.poll(at(0), true);
    sms.handle(&rp_ack(mo(0), 0));
    sms.handle(&rp_ack(mo(1), 1));
    let status = |sms: &SmsEndpoint, id| {
        let message = sms.sent().find(|m| m.id() == id);
        message.expect("the message").parts()[0].status()
    };
    // Every report is acknowledged, also one that fits no message.
    let reports = [
        (1, PEER, 0x00, None),
        (9, PEER, 0x00, None),
        (2, "+15550100009", 0x00, None),
        (2, PEER, 0x30, Some(0x30)),
        (2, "15550100002", 0x00, Some(0x00)),
    ];
    for (n, (reference, recipient, tp_status, expected)) in (0..).zip(reports) {
        let report = status_report(reference, recipient, tp_status);
        let out = sms.handle(&rp_data(mt(n), n, report));
        assert_eq!(acknowledged_and(&out).body, RpBody::Ack { tpdu: None });
        assert_eq!(
            (status(&sms, without), status(&sms, with)),
            (None, expected)
        );
    }
    assert!(sms.received().is_empty(), "a report is not a message");
}

/// A full storage refuses with cause 22. The user makes room, and RP-SMMA tells the network.
#[test]
fn memory_is_full_and_available_again() {
    let mut sms = endpoint_with(1);
    sms.clear_received();
    assert!(sms.poll(at(0), true).is_empty(), "nothing was refused");
    sms.handle(&rp_data(mt(0), 1, deliver(hello(), 1)));
    let out = sms.handle(&rp_data(mt(1), 2, deliver(hello(), 2)));
    let RpBody::Error { cause, tpdu } = acknowledged_and(&out).body else {
        panic!("not refused");
    };
    assert_eq!(cause, RpCause::MEMORY_CAPACITY_EXCEEDED);
    let report = DeliverReport::decode(&tpdu.expect("a report"), true);
    assert_eq!(report.expect("decodes").failure_cause, Some(0xD3));
    // One that is there already needs no room.
    let out = sms.handle(&rp_data(mt(2), 3, deliver(hello(), 1)));
    assert_eq!(acknowledged_and(&out).body, RpBody::Ack { tpdu: None });
    sms.handle(&from_network(mt(2), CpBody::Ack));

    sms.clear_received();
    assert!(sms.received().is_empty());
    let message = only(&sms.poll(at(1), true));
    assert_eq!(rpdu(&message).body, RpBody::MemoryAvailable);
    assert_eq!(only(&sms.handle(&rp_ack(mo(0), 0))).body, CpBody::Ack);
    sms.clear_received();
    assert!(sms.poll(at(100), true).is_empty(), "once");
}

/// TRAM and the RETRANS flag (§6.3.3.1): once more after a temporary failure, with another
/// reference, and not after a permanent one.
#[test]
fn rp_smma_goes_a_second_time() {
    let notifying = || {
        let mut sms = endpoint_with(1);
        for second in 1..=2 {
            sms.handle(&rp_data(mt(second), second, deliver(hello(), second)));
        }
        sms.handle(&from_network(mt(2), CpBody::Ack));
        sms.clear_received();
        assert_eq!(sms.poll(at(0), true).len(), 1);
        sms
    };
    let mut sms = notifying();
    sms.handle(&rp_error(mo(0), 0, 41));
    for second in 1..30 {
        assert!(sms.poll(at(second), true).is_empty(), "TRAM runs");
    }
    let again = only(&sms.poll(at(30), true));
    assert_eq!(rpdu(&again).body, RpBody::MemoryAvailable);
    assert_eq!(rpdu(&again).reference, 1);
    sms.handle(&rp_error(mo(1), 1, 41));
    assert!((31..120).all(|s| sms.poll(at(s), true).is_empty()), "twice");

    // TR1M is a temporary failure as well.
    let mut sms = notifying();
    sms.handle(&from_network(mo(0), CpBody::Ack));
    assert_eq!(sms.poll(at(40), true).len(), 1, "the CP-ERROR");
    assert!(sms.poll(at(69), true).is_empty());
    assert_eq!(rpdu(&only(&sms.poll(at(70), true))).reference, 1);

    let mut sms = notifying();
    sms.handle(&rp_error(mo(0), 0, 69));
    assert!((1..120).all(|s| sms.poll(at(s), true).is_empty()));
}

#[test]
fn what_cannot_be_sent() {
    let mut sms = endpoint_with(10);
    let to = || PEER.parse().expect("a number");
    assert_eq!(sms.send(to(), Vec::new(), false), Err(SendError::Empty));
    for n in 0..MAX_SENT {
        send(&mut sms, vec![hello()], false);
        assert_eq!(sms.sent.len(), n + 1);
    }
    let full = sms.send(to(), vec![hello()], false);
    assert_eq!(full, Err(SendError::TooMany));
    // One that is finished makes room.
    sms.poll(at(0), true);
    sms.handle(&rp_ack(mo(0), 0));
    let id = send(&mut sms, vec![hello()], false);
    assert_eq!(sms.sent.len(), MAX_SENT);
    assert!(sms.sent().all(|m| m.id() != 1) && state(&sms, id) == State::Sending);
}
