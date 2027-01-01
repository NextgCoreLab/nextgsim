//! No log line has the text of a short message or a number (nextgcore #3865). The test has a
//! program of its own, as it takes the log of the whole process.

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nextgsim_common::config::{SmsConfig, UeConfig};
use nextgsim_nas::sms::{SmsDeliver, Timestamp, UserData};
use nextgsim_ue::nas::mm::{MmOrchestrator, MmUeIdentity};
use nextgsim_ue::nas::sms::command::Command;
use nextgsim_ue::tasks::CliAnswer;

const UE: &str = "+15550100001";
const PEER: &str = "+15550100002";
const CENTRE: &str = "+15550100000";
const TEXT: &str = "Secret7";

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, octets: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("the log").extend_from_slice(octets);
        Ok(octets.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The number as it is in a message: the digits of each octet are swapped.
fn semi_octets(number: &str) -> String {
    let digits = format!("{}f", number.trim_start_matches('+'));
    let pairs = digits.as_bytes().chunks(2);
    pairs
        .flat_map(|pair| pair.iter().rev().map(|d| char::from(*d)))
        .collect()
}

#[test]
fn neither_text_nor_numbers_are_logged() {
    let log = Log::default();
    let writer = log.clone();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();

    let config = UeConfig {
        sms: SmsConfig {
            enabled: true,
            service_centre: CENTRE.into(),
            storage: 1,
        },
        ..UeConfig::default()
    };
    let mut orch = MmOrchestrator::from_config(MmUeIdentity::from_config(&config), &config);
    // 8 bit data, so that the text would show as it is.
    let text = || {
        let octets = TEXT.as_bytes().to_vec();
        UserData::new(4, false, 7, octets).expect("user data")
    };
    let sms = orch.sms_mut().expect("SMS is on");
    let peer = || PEER.parse().expect("a number");
    for _ in 0..3 {
        sms.send(peer(), vec![text()], true).expect("taken");
    }
    let sent = sms.poll(Duration::ZERO, true);
    sms.not_sent(&sent[0]);
    sms.poll(Duration::from_secs(1), true);
    tracing::info!("{sms:?}");

    // RP-ACK to the first, RP-ERROR to the second, the third comes back. Then messages to the
    // UE: one, the same again, one too many, and one that ends too early.
    orch.handle_sms_container(&[0x89, 1, 2, 3, 0], None);
    orch.handle_sms_container(&[0x99, 1, 4, 5, 1, 1, 21], None);
    let deliver = |second| {
        let message = SmsDeliver {
            more_messages: false,
            loop_prevention: false,
            reply_path: false,
            status_report_indication: false,
            originator: UE.parse().expect("a number"),
            protocol_id: 0,
            service_centre_time: Timestamp::new([27, 1, 15, 10, 30, second], 4),
            user_data: text(),
        };
        message.encode().expect("encodes")
    };
    for (n, tpdu) in (0u8..).zip([
        deliver(1),
        deliver(1),
        deliver(2),
        deliver(3)[..20].to_vec(),
    ]) {
        let length = u8::try_from(tpdu.len()).expect("short");
        let rpdu = [&[1, n, 2, 0x91, 0x51, 0, length][..], &tpdu].concat();
        let length = u8::try_from(rpdu.len()).expect("short");
        orch.handle_sms_container(&[&[n << 4 | 9, 1, length][..], &rpdu].concat(), None);
    }
    let sms = orch.sms_mut().expect("SMS is on");
    tracing::info!("{sms:?} {:?}", sms.received());
    for second in 2..60 {
        sms.poll(Duration::from_secs(second), true);
    }

    for input in [
        format!("sms-send --to {PEER} --text {TEXT}"),
        format!("sms-send --to {PEER} --force --text {TEXT}"),
        format!("sms-send --to {TEXT} --text {PEER}"),
        "sms-list".into(),
        "sms-clear".into(),
    ] {
        let command = Command::parse(&input).expect("a command for short messages");
        tracing::info!("{command:?}");
        if let Ok(command) = command {
            let client_addr = ([127, 0, 0, 1], 9).into();
            let result = command.run(&mut orch);
            assert_eq!(
                result.as_ref().is_ok_and(|list| list.contains(PEER)),
                input == "sms-list"
            );
            let answer = CliAnswer {
                client_addr,
                result,
            };
            tracing::info!("{answer:?}");
        }
    }

    let log = log.0.lock().expect("the log").clone();
    let log = String::from_utf8(log).expect("text");
    for line in [
        "SMS 1: part 1 accepted",
        "SMS 2: part 1 failed: rp-cause 21",
        "SMS 3: part 1 failed: timeout",
        "SMS: a received message came again",
        "SMS: message refused, the storage is full",
        "SMS: message received, 1 stored",
        "SmsEndpoint {",
        "ends inside",
    ] {
        assert!(log.contains(line), "{line}: {log}");
    }
    let hex: String = TEXT.bytes().map(|octet| format!("{octet:02x}")).collect();
    let listed = |octets: &[u8]| {
        let (decimal, hex) = (format!("{octets:?}"), format!("{octets:02x?}"));
        [decimal, hex].map(|list| list.trim_matches(['[', ']']).to_string())
    };
    let mut secrets = vec![TEXT.to_string(), hex];
    secrets.extend(listed(&TEXT.as_bytes()[..3]));
    for number in [UE, PEER] {
        let swapped = semi_octets(number);
        let octets = (2..8)
            .step_by(2)
            .map(|i| u8::from_str_radix(&swapped[i..i + 2], 16));
        let octets: Result<Vec<_>, _> = octets.collect();
        secrets.extend(listed(&octets.expect("digits")));
        secrets.push(number.trim_start_matches('+').to_string());
        secrets.push(swapped);
    }
    let lower = log.to_lowercase();
    for secret in secrets {
        assert!(!lower.contains(&secret.to_lowercase()), "{secret}: {log}");
    }
}
