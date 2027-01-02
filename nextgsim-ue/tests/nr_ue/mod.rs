//! Runs `nr-ue` and asks it with the messages of nr-cli.

use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use nextgsim_common::cli_server::{CliMessage, CliMessageType, ProcTableEntry, PROC_TABLE_DIR};

/// Stops the process also when the test fails.
pub struct Ue(Child);

impl Drop for Ue {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Runs `nr-ue` with the sample configuration for the subscriber `supi`, and with `more` in it.
pub fn start(supi: &str, more: &str) -> (Ue, u16, PathBuf) {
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
pub fn ask(port: u16, command: &str) -> Result<String, String> {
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
