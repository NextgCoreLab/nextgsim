//! The octets are written by hand from TS 24.080 §3 and §4.4.2, and are those that the
//! LMF of nextgcore sends and expects.
use super::*;

pub(in crate::nas::lcs) fn unhex(text: &str) -> Vec<u8> {
    let digits: String = text.split_whitespace().collect();
    (0..digits.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&digits[i..i + 2], 16).unwrap())
        .collect()
}

/// An invoke for entering a tracking area, more than once.
const AREA_INVOKE: &str = "2b 3b 1c 5e a1 5c 020101 02016c 30 54 8001 00 8105 040a000007
    a5 28 8002 0640 a10d 300b 800102 8106 00f110000001 8201 01 8301 0a 8402 012c 8501 05
          8602 0e10 8702 0780
    8702 0a1b 8812 687474703a2f2f31302e302e302e372f6362 8a02 7231 8b02 0780";

/// The members that every argument has: the mandatory ones, and those that name the
/// request.
fn argument(event: &str) -> Vec<u8> {
    argument_with(event, "8702 0a1b 8803 757269")
}

fn argument_with(event: &str, rest: &str) -> Vec<u8> {
    let content = unhex(&format!("8001 00 8105 040a000007 {event} {rest}"));
    let mut out = Vec::new();
    put(&mut out, SEQUENCE, &content);
    out
}

#[test]
fn an_area_event_invoke_is_read() {
    let message = Message::decode(&unhex(AREA_INVOKE)).unwrap();
    assert_eq!(message.kind, MessageType::Register);
    assert_eq!(message.transaction.value, 2);
    assert!(!message.transaction.to_originator);
    let Some(Component::Invoke {
        id: 1,
        operation: operation::PERIODIC_TRIGGERED_INVOKE,
        parameter,
    }) = message.component
    else {
        panic!("{message:?}");
    };
    assert_eq!(
        decode_triggered_invoke(&parameter).unwrap(),
        TriggeredInvoke {
            trigger: Trigger::Area {
                events: AreaEvents {
                    entering: true,
                    ..AreaEvents::default()
                },
                areas: vec![Area::TrackingArea([0x00, 0xf1, 0x10, 0, 0, 1])],
            },
            one_time: false,
            minimum_interval: Some(10),
            maximum_interval: Some(300),
            duration: Some(3600),
            location_info: Some(vec![0x07, 0x80]),
            qos: None,
            reference: vec![0x0a, 0x1b],
            hgmlc_uri: b"http://10.0.0.7/cb".to_vec(),
            routing_identifier: Some(b"r1".to_vec()),
            allowed_area: None,
            report_outside: false,
        }
    );
}

/// A motion event, once, with a cell as the event report allowed area, to be reported
/// outside of it.
#[test]
fn a_motion_event_invoke_is_read() {
    let parameter = argument_with(
        "a6 0a 8002 01f4 8101 00 8401 05",
        "8702 0a1b 8803 757269 8a02 7231
         af11 300f 800103 8107 00f11012345678 8201 90 9001 01",
    );
    let invoke = decode_triggered_invoke(&parameter).unwrap();
    assert_eq!(invoke.trigger, Trigger::Motion { distance: 500 });
    assert!(invoke.one_time);
    assert!(invoke.report_outside);
    assert_eq!(
        invoke.allowed_area,
        Some(vec![Area::Cell {
            plmn: [0x00, 0xf1, 0x10],
            nci: 0x1_2345_6789,
        }])
    );
}

#[test]
fn a_periodic_invoke_is_read() {
    let parameter = argument("a4 08 a006 0201 03 0201 0a");
    let invoke = decode_triggered_invoke(&parameter).unwrap();
    assert_eq!(
        invoke.trigger,
        Trigger::Periodic {
            amount: 3,
            interval: 10
        }
    );
    assert!(!invoke.one_time);
}

/// The errors of TS 24.080 §4.3.2 for what cannot be done or read.
#[test]
fn an_argument_that_cannot_be_used_names_its_error() {
    let motion = "a6 03 8001 0a";
    let missing = Err(Some(error_code::DATA_MISSING));
    let unexpected = Err(Some(error_code::UNEXPECTED_DATA_VALUE));
    let not_supported = Err(Some(error_code::FACILITY_NOT_SUPPORTED));
    let ids = "8702 0a1b 8803 757269";
    let read =
        |event: &str, rest: &str| decode_triggered_invoke(&argument_with(event, rest)).map(|_| ());
    assert_eq!(read(motion, ids), Ok(()));
    for (what, event, rest, expected) in [
        ("no event", "", ids.to_string(), missing),
        ("no reference", motion, "8803 757269".into(), missing),
        ("no URI", motion, "8702 0a1b".into(), missing),
        (
            "two events",
            "a408 a006 020103 02010a a603 80010a",
            ids.into(),
            unexpected,
        ),
        ("distance 0", "a6 03 8001 00", ids.into(), unexpected),
        ("distance 10001", "a6 04 8002 2711", ids.into(), unexpected),
        (
            "an unknown occurrence",
            "a6 06 8001 0a 8101 02",
            ids.into(),
            unexpected,
        ),
        (
            "no area event",
            "a5 13 8002 0780 a10d 300b 800102 8106 00f110000001",
            ids.into(),
            unexpected,
        ),
        (
            "only a tracking area of EPS",
            "a5 12 8002 0640 a10c 300a 800100 8105 00f1100001",
            ids.into(),
            not_supported,
        ),
        (
            "a TAI of 5 octets",
            "a5 12 8002 0640 a10c 300a 800102 8105 00f1100001",
            ids.into(),
            unexpected,
        ),
        (
            "no periods",
            "a408 a006 020100 02010a",
            ids.into(),
            unexpected,
        ),
        (
            "a scheduled time",
            "a408 a006 020103 02010a",
            format!("{ids} 8e01 30"),
            not_supported,
        ),
        (
            "only E-UTRA",
            motion,
            format!("{ids} 8b02 0640"),
            not_supported,
        ),
        (
            "a user plane connection",
            motion,
            format!("{ids} b200"),
            not_supported,
        ),
        (
            "an integer without octets",
            "a6 02 8000",
            ids.into(),
            Err(None),
        ),
    ] {
        assert_eq!(read(event, &rest), expected, "{what}");
    }
    assert_eq!(
        decode_triggered_invoke(&unhex("0201 01")).map(|_| ()),
        Err(None),
        "not a sequence"
    );
}

/// The octets that nextgcore's LMF takes as an accepted, a refused and an unknown one.
#[test]
fn the_answers_have_the_octets_of_the_specification() {
    let release = |component| {
        Message {
            kind: MessageType::ReleaseComplete,
            transaction: Transaction {
                value: 2,
                to_originator: true,
            },
            component: Some(component),
        }
        .encode(true)
        .unwrap()
    };
    let error = Component::ReturnError {
        id: 1,
        error: error_code::FACILITY_NOT_SUPPORTED,
    };
    assert_eq!(release(error), unhex("ab 2a 1c 08 a306 020101 020115"));
    let reject = Component::Reject {
        id: Some(1),
        problem: UNRECOGNIZED_OPERATION,
    };
    assert_eq!(release(reject), unhex("ab 2a 1c 08 a406 020101 810101"));
    let result = Component::ReturnResult {
        id: 1,
        result: Some((
            operation::PERIODIC_TRIGGERED_INVOKE,
            triggered_invoke_result(),
        )),
    };
    assert_eq!(
        release(result),
        unhex("ab 2a 1c 0c a20a 020101 3005 02016c 3000")
    );
}

#[test]
fn an_event_report_has_the_octets_of_the_specification() {
    let mut invoke =
        decode_triggered_invoke(&argument("a6 06 8001 0a 8101 00")).expect("an invoke");
    assert_eq!(
        event_report(&invoke, EventType::Motion, true),
        unhex("30 0f 8001 04 8102 0a1b 8203 757269 8701 02")
    );
    invoke.location_info = Some(vec![0x07, 0x80]);
    invoke.qos = Some(unhex("8001 7f"));
    assert_eq!(
        event_report(&invoke, EventType::MaximumIntervalExpiration, false),
        unhex("30 15 8001 05 8102 0a1b 8203 757269 8302 0780 a503 80017f")
    );
}

#[test]
fn the_result_of_an_event_report_is_read() {
    let read = |hex: &str| decode_event_report_result(&unhex(hex));
    assert_eq!(read("3000"), Some((None, false)));
    assert_eq!(read("3003 810102"), Some((None, true)));
    assert_eq!(read("3004 80027232"), Some((Some(b"r2".to_vec()), false)));
    assert_eq!(read("0500"), None);
}

/// A component of more than 255 octets goes in the ExtendedFacility IE (TS 24.571
/// §5.3.1).
#[test]
fn a_long_component_uses_the_extended_facility() {
    let message = Message {
        kind: MessageType::Register,
        transaction: Transaction {
            value: 0,
            to_originator: false,
        },
        component: Some(Component::Invoke {
            id: 1,
            operation: operation::EVENT_REPORT,
            parameter: [vec![SEQUENCE, 0x82, 1, 44], vec![0; 300]].concat(),
        }),
    };
    assert_eq!(message.encode(false), None);
    let octets = message.encode(true).unwrap();
    assert_eq!(octets[..5], [0x0b, 0x3b, 0x1c, 0x00, 0xf1]);
    assert_eq!(Message::decode(&octets), Ok(message));
}

/// Any cut of a message is an error or a shorter message, never a panic.
#[test]
fn cut_messages_are_survived() {
    let whole = unhex(AREA_INVOKE);
    for len in 0..whole.len() {
        let _ = Message::decode(&whole[..len]);
        if len > 6 {
            let _ = decode_triggered_invoke(&whole[12..12 + len.min(whole.len() - 12)]);
            let _ = decode_cancel(&whole[whole.len() - len..]);
        }
    }
}
