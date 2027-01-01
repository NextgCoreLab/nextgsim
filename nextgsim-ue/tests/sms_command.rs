//! The commands for short messages in a running `nr-ue` (nextgcore #3865): from the socket of
//! nr-cli to the NAS task and back. There is no gNB, so nothing leaves the UE.
#![cfg(unix)]

use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use nextgsim_common::cli_server::{CliMessage, CliMessageType, ProcTableEntry, PROC_TABLE_DIR};

/// Stops the process also when the test fails.
struct Ue(Child);

impl Drop for Ue {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Runs `nr-ue` with the sample configuration for the subscriber `supi`, and with `more` in it.
fn start(supi: &str, more: &str) -> (Ue, u16, PathBuf) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let sample = std::fs::read_to_string(root.join("config/ue.yaml")).expect("the sample");
    let own = "value: \"999700000000001\"";
    assert!(sample.contains(own));
    let config = sample.replace(own, &format!("value: \"{supi}\"")) + more;
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{supi}.yaml"));
    std::fs::write(&file, config).expect("the configuration");
    let log = file.with_extension("log");
    let output = std::fs::File::create(&log).expect("the log");
    let errors = output.try_clone().expect("the log");
    let child = Command::new(env!("CARGO_BIN_EXE_nr-ue"))
        .arg("-c")
        .arg(&file)
        .current_dir(&root)
        .env("RUST_LOG", "trace")
        .stdin(Stdio::null())
        .stdout(output)
        .stderr(errors)
        .spawn();
    let ue = Ue(child.expect("nr-ue"));
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(port) = port_of(ue.0.id()) {
            return (ue, port, log);
        }
        assert!(Instant::now() < deadline, "no UE after 30 s");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The port of the process `pid`. Its node name `ue0` is not enough: another UE may run as well.
fn port_of(pid: u32) -> Option<u16> {
    let files = std::fs::read_dir(PROC_TABLE_DIR).ok()?.flatten();
    let entries = files.filter_map(|file| std::fs::read_to_string(file.path()).ok());
    let mut entries = entries.filter_map(|entry| ProcTableEntry::decode(&entry));
    entries
        .find(|entry| entry.pid == pid)
        .map(|entry| entry.port)
}

/// The answer to `command`, or the error.
fn ask(port: u16, command: &str) -> Result<String, String> {
    let socket = UdpSocket::bind("127.0.0.1:0").expect("a socket");
    let timeout = Some(Duration::from_secs(10));
    socket.set_read_timeout(timeout).expect("a time limit");
    let message = CliMessage {
        msg_type: CliMessageType::Command,
        node_name: "ue0".into(),
        value: command.into(),
        client_addr: socket.local_addr().expect("an address"),
    };
    let ue = ("127.0.0.1", port);
    socket.send_to(&message.encode(), ue).expect("sent");
    let mut buffer = [0; 8192];
    let (length, from) = socket.recv_from(&mut buffer).expect("an answer");
    let answer = CliMessage::decode(&buffer[..length], from).expect("a message");
    match answer.msg_type {
        CliMessageType::Result => Ok(answer.value),
        _ => Err(answer.value),
    }
}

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
