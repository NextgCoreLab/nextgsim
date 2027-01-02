//! The commands for short messages in a running `nr-ue` (nextgcore #3865): from the socket of
//! nr-cli to the NAS task and back. There is no gNB, so nothing leaves the UE.
#![cfg(unix)]

mod nr_ue;

use nr_ue::{ask, start};

#[test]
fn the_commands_for_short_messages() {
    let supi = "999700000038651";
    let sms = "\nsms: {enabled: true, service_centre: \"+15550100000\"}\n";
    let (ue, port, log) = start(supi, sms);
    let ask = |command: &str| ask(port, command);
    let send = "sms-send --to +15550100002 --report --text Hello,  \"you\"";
    let error = ask(send).expect_err("not registered");
    assert!(error.contains("does not allow SMS"), "{error}");
    let error = ask("sms-send --to +15550100002").expect_err("no text");
    assert!(error.contains("usage"), "{error}");

    let forced = send.replace("--report", "--report --force");
    assert_eq!(ask(&forced).as_deref(), Ok(r#"{"id":1,"parts":1}"#));
    let list = ask("sms-list").expect("a list");
    let sent = r#""sent":[{"id":1,"to":"+15550100002","text":"Hello,  \"you\"","parts":1,"#;
    let sent = format!(
        "{sent}{}",
        r#""state":"sending","reason":null,"report":"waiting"}]"#
    );
    assert!(list.contains(&sent), "{list}");
    assert_eq!(ask("sms-clear").as_deref(), Ok(r#"{"cleared":0}"#));
    let status = ask("status").expect("the status");
    assert!(status.contains("\nsms: not allowed\n"), "{status}");

    // The commands and their answers went through both tasks, with the log at trace.
    drop(ue);
    let log = std::fs::read(log).expect("the log");
    let log = String::from_utf8_lossy(&log);
    assert!(log.contains("SMS 1: to be sent in 1 part(s)"), "{log}");
    assert!(log.contains("TRACE") || log.contains("DEBUG"), "{log}");
    for secret in ["Hello", "5550100002"] {
        assert!(!log.contains(secret), "{secret}: {log}");
    }
}

#[test]
fn without_the_setting_there_are_no_short_messages() {
    let supi = "999700000038652";
    let (_ue, port, _log) = start(supi, "");
    let error = ask(port, "sms-list").expect_err("SMS is off");
    assert!(error.contains("SMS is off"), "{error}");
    let status = ask(port, "status").expect("the status");
    assert!(!status.contains("sms"), "{status}");
}
