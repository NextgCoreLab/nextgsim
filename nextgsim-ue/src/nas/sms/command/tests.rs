use std::time::Duration;

use super::super::tests::{deliver_from, mo, mt, rp_ack, rp_data, rp_error, status_report};
use super::*;
use crate::nas::mm::MmUeIdentity;
use nextgsim_common::config::{SmsConfig, UeConfig};
use nextgsim_nas::sms::UserData;
use serde_json::{json, Value};

const PEER: &str = "+15550100002";

fn parsed(input: &str) -> Result<Command, String> {
    Command::parse(input).expect("a command for short messages")
}

fn ue(enabled: bool) -> MmOrchestrator {
    let config = UeConfig {
        sms: SmsConfig {
            enabled,
            service_centre: "+15550100000".into(),
            ..SmsConfig::default()
        },
        ..UeConfig::default()
    };
    MmOrchestrator::from_config(MmUeIdentity::from_config(&config), &config)
}

fn run(mm: &mut MmOrchestrator, input: &str) -> Result<Value, String> {
    let answer = parsed(input)?.run(mm)?;
    assert!(!answer.contains('\n'), "{answer}");
    Ok(serde_json::from_str(&answer).expect("JSON"))
}

fn list_of(mm: &mut MmOrchestrator) -> Value {
    run(mm, "sms-list").expect("a list")
}

#[test]
fn a_command_as_the_user_writes_it() {
    let send = |text: &str, wants_report, force| {
        Ok(Command::Send {
            to: PEER.parse().expect("a number"),
            text: text.into(),
            wants_report,
            force,
        })
    };
    for (input, expected) in [
        (
            "sms-send --to +15550100002 --text Hello",
            send("Hello", false, false),
        ),
        (
            " SMS-send  --report --to  +15550100002 --force --text  a  --to b\n\tc ",
            send(" a  --to b\n\tc ", true, true),
        ),
        ("sms-list", Ok(Command::List)),
        ("sms-clear ", Ok(Command::Clear)),
    ] {
        assert_eq!(parsed(input), expected, "{input}");
    }
    for (wrong, error) in [
        ("sms-send", "usage"),
        ("sms-send --to +15550100002", "usage"),
        ("sms-send --text Hello", "usage"),
        ("sms-send --to +15550100002 Hello", "usage"),
        ("sms-send --to +15550100002 --text", "the text is empty"),
        ("sms-send --to +15550100002 --text ", "the text is empty"),
        (
            "sms-send --to Peer --text Hello",
            "--to: the number is not valid",
        ),
        ("sms-list all", "takes no argument"),
        ("sms-clear 1", "takes no argument"),
    ] {
        let found = parsed(wrong).expect_err(wrong);
        assert!(found.contains(error), "{wrong}: {found}");
    }
    for other in ["status", "", "sms", "sms-sends --to 1"] {
        assert_eq!(Command::parse(other), None, "{other}");
    }
}

/// Without SMS, and without the permission of the network, nothing is sent.
#[test]
fn a_message_is_sent_only_if_it_can_be() {
    let hello = "sms-send --to +15550100002 --text Hello";
    for input in [hello, "sms-list", "sms-clear"] {
        let error = run(&mut ue(false), input).expect_err(input);
        assert!(error.contains("SMS is off"), "{error}");
    }

    let mut mm = ue(true);
    let error = run(&mut mm, hello).expect_err("not allowed");
    assert!(error.contains("--force"), "{error}");
    let empty = json!({
        "allowed": false, "sent": [], "received": [], "incomplete": [], "omitted": 0
    });
    assert_eq!(list_of(&mut mm), empty);

    let forced = "sms-send --to +15550100002 --force --text Hello";
    assert_eq!(run(&mut mm, forced), Ok(json!({"id": 1, "parts": 1})));
    let long = format!("{forced}{}", "a".repeat(255 * 153));
    assert_eq!(run(&mut mm, &long), Err("the text is too long".into()));
    let long = format!("{forced}{}", "a".repeat(200));
    assert_eq!(run(&mut mm, &long), Ok(json!({"id": 2, "parts": 2})));
}

/// Each state, reason and report that the list can show.
#[test]
fn the_list_of_sent_messages() {
    let mut mm = ue(true);
    for (n, text) in ["Hello", "Привет", "no", "a{b}€\n\"c\""].iter().enumerate() {
        let report = if n == 2 { "" } else { "--report " };
        let input = format!("sms-send --to +15550100002 --force {report}--text {text}");
        run(&mut mm, &input).expect("taken");
    }
    let sms = mm.sms_mut().expect("SMS is on");
    sms.poll(Duration::ZERO, true);
    sms.handle(&rp_ack(mo(0), 0));
    sms.handle(&rp_ack(mo(1), 1));
    sms.handle(&rp_error(mo(2), 2, 28));
    let first = sms.sent[0].parts[0].reference.expect("it went out");
    sms.handle(&rp_data(mt(0), 9, status_report(first, PEER, 0x00)));
    let line = |id, text, state, reason: Option<&str>, report: Option<&str>| {
        json!({
            "id": id, "to": PEER, "text": text, "parts": 1, "state": state, "reason": reason,
            "report": report
        })
    };
    let waits = line(4, "a{b}€\n\"c\"", "sending", None, Some("waiting"));
    let sent = json!([
        line(1, "Hello", "accepted", None, Some("delivered")),
        line(2, "Привет", "accepted", None, Some("waiting")),
        line(3, "no", "failed", Some("rp-cause 28"), None),
        waits,
    ]);
    assert_eq!(list_of(&mut mm)["sent"], sent);

    let sms = mm.sms_mut().expect("SMS is on");
    let second = first.wrapping_add(1);
    for (n, status, shown) in [(1, 0x30, "trying"), (2, 0x46, "failed 46")] {
        sms.handle(&rp_data(mt(n), n, status_report(second, PEER, status)));
        assert_eq!(report(sms.sent[1].parts()), shown);
    }
}

/// One report of a part in parts does not stand for the whole message.
#[test]
fn the_report_of_a_long_message() {
    let part = |status| SentPart {
        user_data: UserData::from_text("a", 0).expect("a text").remove(0),
        reference: None,
        state: State::Accepted,
        status,
    };
    for (statuses, shown) in [
        ([Some(0), None], "waiting"),
        ([Some(0), Some(1)], "delivered"),
        ([Some(0x20), None], "trying"),
        ([Some(0x20), Some(0x61)], "failed 61"),
        ([Some(0), Some(0x02)], "failed 02"),
    ] {
        assert_eq!(report(&statuses.map(part)), shown, "{statuses:?}");
    }
}

/// A part of a long message from `from`, at the second `second`
fn give(sms: &mut SmsEndpoint, n: u8, from: &str, second: u8, data: &UserData) {
    let tpdu = deliver_from(from, data.clone(), second);
    sms.handle(&rp_data(mt(n % 7), n, tpdu));
}

/// The parts of a long message come in any order, with others between them, twice, or not at all.
#[test]
fn the_list_of_received_messages() {
    let mut mm = ue(true);
    let long = "Привет ".repeat(25);
    let parts = UserData::from_text(&long, 42).expect("a text");
    let other = UserData::from_text(&"b".repeat(200), 42).expect("a text");
    let [one, two, three] = &parts[..] else {
        panic!("{} parts", parts.len());
    };
    let octets = UserData::new(4, false, 2, vec![1, 2]).expect("user data");
    let sms = mm.sms_mut().expect("SMS is on");
    give(sms, 0, PEER, 10, three);
    give(sms, 1, "4711", 11, &other[1]);
    give(sms, 2, PEER, 12, one);
    give(sms, 3, PEER, 12, one);
    give(sms, 4, PEER, 13, &octets);
    let list = list_of(&mut mm);
    let line = |id, from, text: Option<&str>, second, parts, times| {
        json!({
            "id": id, "from": from, "text": text,
            "time": format!("2027-01-15T10:30:{second}+01:00"), "parts": parts, "times": times
        })
    };
    let data = line(4, PEER, None, 13, 1, 1);
    assert_eq!(list["received"], json!([data]));
    let incomplete = json!([
        {"from": PEER, "parts": 3, "missing": [2]},
        {"from": "4711", "parts": 2, "missing": [1]},
    ]);
    assert_eq!(list["incomplete"], incomplete);

    // The last part, and the whole text once more with the same reference
    let sms = mm.sms_mut().expect("SMS is on");
    give(sms, 5, PEER, 14, two);
    for (n, part) in (6..).zip([one, two, three]) {
        give(sms, n, PEER, 20 + n, part);
    }
    let list = list_of(&mut mm);
    let received = json!([
        line(1, PEER, Some(&long), 12, 3, 2),
        data,
        line(6, PEER, Some(&long), 26, 3, 1),
    ]);
    assert_eq!(list["received"], received);
    assert_eq!(list["incomplete"].as_array().map(Vec::len), Some(1));

    assert_eq!(run(&mut mm, "sms-clear"), Ok(json!({"cleared": 8})));
    assert_eq!(list_of(&mut mm)["received"], json!([]));
    let sms = mm.sms_mut().expect("SMS is on");
    give(sms, 9, PEER, 30, &octets);
    assert_eq!(list_of(&mut mm)["received"][0]["id"], 9);
}

/// A message cannot forge a line of the list nor send codes to the terminal, and the list still
/// has its text.
#[test]
fn a_received_text_stays_in_its_line() {
    let mut mm = ue(true);
    let hostile =
        "a\r\n{\"id\":9}\u{1b}[2J\u{7}\u{7f}\u{9b}31m\u{85}\u{2028}\u{202e}b\u{200f}\u{feff}д";
    let data = UserData::from_text(hostile, 0).expect("a text").remove(0);
    let seven_bit = UserData::from_text("x\n\r\x0c\\", 0)
        .expect("a text")
        .remove(0);
    let sms = mm.sms_mut().expect("SMS is on");
    give(sms, 0, PEER, 1, &data);
    give(sms, 1, PEER, 2, &seven_bit);
    // A name in place of a number: "a", line feed, "b", "c", in 7 semi-octets
    let name = [0x07, 0xd0, 0x61, 0x85, 0x78, 0x0c];
    let mut tpdu = deliver_from(PEER, seven_bit.clone(), 3);
    tpdu.splice(1..9, name);
    sms.handle(&rp_data(mt(2), 2, tpdu));

    let answer = Command::List.run(&mut mm).expect("a list");
    let is_plain = |c: char| (' '..='~').contains(&c) || c == 'д';
    assert!(answer.chars().all(is_plain), "{answer:?}");
    let list: Value = serde_json::from_str(&answer).expect("JSON");
    assert_eq!(list["received"][0]["text"], hostile);
    assert_eq!(list["received"][1]["text"], "x\n\r\x0c\\");
    assert_eq!(list["received"][2]["from"], "a\nbc");
}

/// The parts of two long messages have different references.
#[test]
fn each_long_message_has_its_reference() {
    let mut mm = ue(true);
    let text = "a".repeat(200);
    let sms = mm.sms_mut().expect("SMS is on");
    for text in [&text[..], "short", &text] {
        let to = PEER.parse().expect("a number");
        sms.send_text(to, text, false, false).expect("taken");
    }
    let parts = sms.sent().map(|sent| sent.parts()[0].user_data().part());
    let references: Vec<_> = parts.map(|part| part.map(|part| part.reference)).collect();
    assert!(references[0].is_some() && references[1].is_none());
    assert_ne!(references[0], references[2]);
}

#[test]
fn messages_that_are_forgotten_are_counted() {
    let mut mm = ue(true);
    let sms = mm.sms_mut().expect("SMS is on");
    for n in 0..super::super::MAX_SENT {
        sms.send_text(PEER.parse().expect("a number"), "a", false, false)
            .expect("taken");
        sms.sent[n].parts[0].state = State::Accepted;
    }
    assert_eq!(list_of(&mut mm)["omitted"], 0);
    run(&mut mm, "sms-send --force --to 1 --text b").expect("taken");
    let list = list_of(&mut mm);
    assert_eq!(
        (&list["omitted"], &list["sent"][0]["id"]),
        (&json!(1), &json!(2))
    );
}

#[test]
fn debug_shows_no_text_and_no_number() {
    let command = parsed("sms-send --to +15550100002 --text Hello");
    assert_eq!(format!("{command:?}"), "Ok(sms-send)");
    for result in [Ok("Hello".to_string()), Err("Hello".to_string())] {
        let client_addr = ([127, 0, 0, 1], 9).into();
        let answer = crate::tasks::CliAnswer {
            client_addr,
            result,
        };
        let shown = format!("{answer:?}");
        assert!(
            shown.contains("5 octets") && !shown.contains("Hello"),
            "{shown}"
        );
    }
}
