//! The codec against the vectors that nextgcore has as well, and against what may not pass.

use super::*;
use std::collections::HashMap;

/// NAME | SOURCE | DIRECTION | HEX | KEY=VALUE; KEY=VALUE ...
const VECTORS: &str = include_str!("../../tests/data/sms-vectors.txt");

struct Vector {
    name: &'static str,
    direction: Direction,
    /// The whole CP message
    octets: Vec<u8>,
    /// What the message holds. Each value that a test has looked at is taken out.
    values: HashMap<&'static str, &'static str>,
}

fn vectors() -> Vec<Vector> {
    let lines = VECTORS.lines().filter(|line| !line.starts_with('#'));
    lines
        .map(|line| {
            let columns: Vec<_> = line.split(" | ").collect();
            let [name, _source, direction, hex, values] = columns[..] else {
                panic!("five columns: {line}");
            };
            let octet = |n| u8::from_str_radix(&hex[n..n + 2], 16).unwrap();
            Vector {
                name,
                direction: match direction {
                    "ms-n" => Direction::ToNetwork,
                    "n-ms" => Direction::ToUe,
                    other => panic!("{name}: direction {other}"),
                },
                octets: (0..hex.len()).step_by(2).map(octet).collect(),
                values: values
                    .split("; ")
                    .filter_map(|v| v.split_once('='))
                    .collect(),
            }
        })
        .collect()
}

fn vector(name: &str) -> Vector {
    let found = vectors().into_iter().find(|vector| vector.name == name);
    found.unwrap_or_else(|| panic!("no vector {name}"))
}

impl Vector {
    fn is_bad(&self) -> bool {
        self.name.starts_with("bad-")
    }

    fn text(&mut self, key: &str) -> &'static str {
        let value = self.values.remove(key);
        value.unwrap_or_else(|| panic!("{}: no {key}", self.name))
    }

    fn number(&mut self, key: &str) -> u8 {
        self.text(key).parse().unwrap()
    }

    fn hex(&mut self, key: &str) -> u8 {
        u8::from_str_radix(self.text(key), 16).unwrap()
    }

    fn flag(&mut self, key: &str) -> bool {
        self.number(key) == 1
    }

    fn time(&mut self, key: &str) -> Timestamp {
        time(self.text(key))
    }

    fn address(&mut self, key: &str) -> Address {
        match self.text(key) {
            // The UE reads names and does not write them.
            "Info" => {
                let octets = [0x07, 0xd0, 0x49, 0xb7, 0xf9, 0x0d];
                let name = Address::from_tp(&mut Reader::new(&octets), key_name(key)).unwrap();
                assert_eq!(name.to_string(), "Info");
                name
            }
            number => number.parse().unwrap(),
        }
    }

    /// The user data is the end of the message.
    fn user_data(&mut self) -> UserData {
        let (coding, length) = (self.hex("tp_dcs"), self.number("tp_udl"));
        let count = match coding {
            0x00 => (usize::from(length) * 7).div_ceil(8),
            _ => usize::from(length),
        };
        let octets = self.octets[self.octets.len() - count..].to_vec();
        let text = self.text("text");
        let header = self.values.remove("tp_udhi") == Some("1");
        if header {
            let (head, rest) = octets.split_at(6);
            let hex: String = head.iter().map(|octet| format!("{octet:02x}")).collect();
            assert_eq!((hex.as_str(), rest.len()), (self.text("udh"), count - 6));
        }
        let data = UserData::new(coding, header, length, octets).unwrap();
        assert_eq!(data.text().as_deref(), Some(text), "{}", self.name);
        if !header {
            assert_eq!(UserData::from_text(text, 0), Ok(vec![data.clone()]));
        }
        data
    }

    fn submit(&mut self) -> SmsSubmit {
        let validity = self.values.remove("tp_vp_relative");
        SmsSubmit {
            reject_duplicates: self.flag("tp_rd"),
            reply_path: false,
            status_report_request: self.flag("tp_srr"),
            reference: self.number("tp_mr"),
            destination: self.address("tp_da"),
            protocol_id: self.hex("tp_pid"),
            validity: validity.map(|value| ValidityPeriod::Relative(value.parse().unwrap())),
            user_data: self.user_data(),
        }
    }

    fn deliver(&mut self) -> SmsDeliver {
        SmsDeliver {
            more_messages: !self.flag("tp_mms"),
            loop_prevention: false,
            reply_path: false,
            status_report_indication: false,
            originator: self.address("tp_oa"),
            protocol_id: self.hex("tp_pid"),
            service_centre_time: self.time("tp_scts"),
            user_data: self.user_data(),
        }
    }

    fn status_report(&mut self) -> StatusReport {
        StatusReport {
            more_messages: !self.flag("tp_mms"),
            loop_prevention: false,
            of_command: false,
            reference: self.number("tp_mr"),
            recipient: self.address("tp_ra"),
            service_centre_time: self.time("tp_scts"),
            discharge_time: self.time("tp_dt"),
            status: self.hex("tp_st"),
            parameters: None,
        }
    }

    /// The TPDU with the values of this vector. Reading its octets gives the same.
    fn tpdu(&mut self, in_error: bool) -> Option<Vec<u8>> {
        let failure_cause = in_error && self.values.contains_key("tp_fcs");
        let octets = match self.values.remove("tp")? {
            "submit" => {
                let submit = self.submit();
                let octets = submit.encode().unwrap();
                assert_eq!(TpduFromUe::decode(&octets), Ok(TpduFromUe::Submit(submit)));
                octets
            }
            "deliver" => {
                let deliver = self.deliver();
                let octets = deliver.encode().unwrap();
                assert_eq!(TpduToUe::decode(&octets), Ok(TpduToUe::Deliver(deliver)));
                octets
            }
            "status-report" => {
                let report = self.status_report();
                let octets = report.encode().unwrap();
                let read = TpduToUe::decode(&octets);
                assert_eq!(read, Ok(TpduToUe::StatusReport(report)));
                octets
            }
            "submit-report" => {
                assert_eq!(self.text("tp_pi"), "00");
                let report = SubmitReport {
                    failure_cause: failure_cause.then(|| self.hex("tp_fcs")),
                    service_centre_time: Some(self.time("tp_scts")),
                    parameters: Parameters::default(),
                };
                let octets = report.encode().unwrap();
                assert_eq!(SubmitReport::decode(&octets, in_error), Ok(report));
                octets
            }
            "deliver-report" => {
                assert_eq!(self.text("tp_pi"), "00");
                let report = DeliverReport {
                    failure_cause: failure_cause.then(|| self.hex("tp_fcs")),
                    parameters: Parameters::default(),
                };
                let octets = report.encode();
                assert_eq!(DeliverReport::decode(&octets, in_error), Ok(report));
                octets
            }
            other => panic!("{}: TPDU {other}", self.name),
        };
        Some(octets)
    }

    /// The RP message with the values of this vector.
    fn rpdu(&mut self) -> Vec<u8> {
        let kind = self.text("rp");
        let reference = self.number("rp_mr");
        let body = match kind {
            "data" => RpBody::Data {
                service_centre: self.address("sc"),
                tpdu: self.tpdu(false).unwrap(),
            },
            "ack" => RpBody::Ack {
                tpdu: self.tpdu(false),
            },
            "error" => RpBody::Error {
                cause: RpCause(self.number("rp_cause")),
                tpdu: self.tpdu(true),
            },
            "smma" => RpBody::MemoryAvailable,
            other => panic!("{}: RP message {other}", self.name),
        };
        let message = RpMessage { reference, body };
        let octets = message.encode(self.direction).unwrap();
        assert_eq!(RpMessage::decode(&octets, self.direction), Ok(message));
        octets
    }
}

fn key_name(key: &str) -> &'static str {
    match key {
        "tp_oa" => "TP-Originating-Address",
        _ => panic!("a name as {key}"),
    }
}

/// A time as `Display` writes it.
fn time(text: &str) -> Timestamp {
    let number = |at: usize| text[at..at + 2].parse::<u8>().unwrap();
    let quarters = i8::try_from(number(20) * 4 + number(23) / 15).unwrap();
    let east = &text[19..20] == "+";
    let time = [2, 5, 8, 11, 14, 17].map(number);
    let time = Timestamp::new(time, if east { quarters } else { -quarters });
    assert_eq!(time.to_string(), text);
    time
}

fn number(number: &str) -> Address {
    number.parse().unwrap()
}

fn at(value: u8, to_originator: bool) -> TransactionId {
    TransactionId {
        value,
        to_originator,
    }
}

/// Writing the values of a vector gives its octets, and reading the octets gives the values.
#[test]
fn each_vector_holds_its_values() {
    for mut vector in vectors() {
        if vector.is_bad() {
            continue;
        }
        let transaction = at(vector.number("ti"), vector.flag("ti_flag"));
        let body = match vector.text("cp") {
            "data" => CpBody::Data(vector.rpdu()),
            "ack" => CpBody::Ack,
            "error" => CpBody::Error(CpCause::from_number(vector.number("cp_cause"))),
            other => panic!("{}: CP message {other}", vector.name),
        };
        let message = CpMessage { transaction, body };
        assert_eq!(message.encode().unwrap(), vector.octets, "{}", vector.name);
        assert_eq!(CpMessage::decode(&vector.octets), Ok(message));
        assert!(
            vector.values.is_empty(),
            "{}: {:?}",
            vector.name,
            vector.values
        );
    }
}

/// Reads every layer of a CP message.
fn read(octets: &[u8], direction: Direction) -> Result<(), String> {
    let text = |error: &dyn std::error::Error| error.to_string();
    let CpBody::Data(rpdu) = CpMessage::decode(octets).map_err(|e| text(&e))?.body else {
        return Ok(());
    };
    let message = RpMessage::decode(&rpdu, direction).map_err(|e| text(&e))?;
    let in_error = matches!(message.body, RpBody::Error { .. });
    let result = match (message.body, direction) {
        (RpBody::Data { tpdu, .. }, Direction::ToNetwork) => {
            TpduFromUe::decode(&tpdu).map(|tpdu| {
                let TpduFromUe::Submit(submit) = tpdu;
                submit.encode().unwrap();
            })
        }
        (RpBody::Data { tpdu, .. }, Direction::ToUe) => TpduToUe::decode(&tpdu).map(|tpdu| {
            match tpdu {
                TpduToUe::Deliver(deliver) => deliver.encode(),
                TpduToUe::StatusReport(report) => report.encode(),
            }
            .unwrap();
        }),
        (
            RpBody::Ack { tpdu: Some(tpdu) }
            | RpBody::Error {
                tpdu: Some(tpdu), ..
            },
            direction,
        ) => match direction {
            Direction::ToNetwork => DeliverReport::decode(&tpdu, in_error).map(drop),
            Direction::ToUe => SubmitReport::decode(&tpdu, in_error).map(drop),
        },
        _ => Ok(()),
    };
    result.map_err(|e| text(&e))
}

#[test]
fn a_bad_vector_is_refused() {
    let (mut good, mut bad) = (0, 0);
    for vector in vectors() {
        let result = read(&vector.octets, vector.direction);
        assert_eq!(
            result.is_err(),
            vector.is_bad(),
            "{}: {result:?}",
            vector.name
        );
        *(if vector.is_bad() { &mut bad } else { &mut good }) += 1;
    }
    assert!(good >= 25 && bad >= 4, "{good} good and {bad} bad ones");
}

/// No message that is cut short or changed in one octet makes a reader panic, and what it takes
/// can be written again.
#[test]
fn a_message_that_is_cut_short_or_changed_does_no_harm() {
    for vector in vectors() {
        for end in 0..vector.octets.len() {
            let _ = read(&vector.octets[..end], vector.direction);
        }
        for at in 0..vector.octets.len() {
            for value in 0..=u8::MAX {
                let mut changed = vector.octets.clone();
                changed[at] = value;
                let _ = read(&changed, vector.direction);
            }
        }
    }
}

#[test]
fn what_became_of_a_message() {
    let mut delivered = vector("status-delivered").status_report();
    for (status, is_delivered, is_pending) in [
        (0x00, true, false),
        (0x01, true, false),
        (0x02, false, false),
        (0x20, false, true),
        (0x46, false, false),
        (0x63, false, false),
    ] {
        delivered.status = status;
        let report = &delivered;
        assert_eq!(
            (report.is_delivered(), report.is_pending()),
            (is_delivered, is_pending),
            "{status:#04x}"
        );
    }
}

#[test]
fn a_cp_message_that_cannot_be_read_has_the_answer_of_24_011() {
    let answer = |octets: &[u8]| CpMessage::decode(octets).unwrap_err().answer();
    let error = |ti, flag, cause| {
        Some(CpMessage {
            transaction: at(ti, flag),
            body: CpBody::Error(cause),
        })
    };
    // Too short, or of another protocol: ignored
    assert_eq!(answer(&[]), None);
    assert_eq!(answer(&[0x09]), None);
    assert_eq!(answer(&[0x08, 0x01, 0x01, 0x00]), None);
    // An unknown type: 97, to the other side of the transaction
    assert_eq!(
        answer(&[0x29, 0x55]),
        error(2, true, CpCause::UNKNOWN_MESSAGE_TYPE)
    );
    // CP-DATA without its RPDU: 96
    let invalid = CpCause::INVALID_MANDATORY_INFORMATION;
    assert_eq!(answer(&[0xa9, 0x01]), error(2, false, invalid));
    assert_eq!(answer(&[0xa9, 0x01, 0x00]), error(2, false, invalid));
    // A CP-ERROR without its cause, and the reserved identifier: ignored
    assert_eq!(answer(&[0x29, 0x10]), None);
    assert_eq!(answer(&[0x79, 0x55]), None);
}

#[test]
fn an_rp_message_that_cannot_be_read_has_the_answer_of_24_011() {
    let to_ue = |octets: &[u8]| RpMessage::decode(octets, Direction::ToUe);
    let cause = |octets: &[u8]| {
        to_ue(octets)
            .unwrap_err()
            .answer()
            .map(|answer| match answer.body {
                RpBody::Error { cause, tpdu: None } => (answer.reference, cause),
                _ => panic!("no RP-ERROR"),
            })
    };
    assert_eq!(cause(&[1]), None);
    // Types of the other direction, and the reserved one
    for first in [0, 2, 4, 6, 7] {
        let unknown = (9, RpCause::UNKNOWN_MESSAGE_TYPE);
        assert_eq!(cause(&[first, 9]), Some(unknown), "{first}");
    }
    let invalid = (9, RpCause::INVALID_MANDATORY_INFORMATION);
    assert_eq!(cause(&[1, 9, 7, 0x91]), Some(invalid));
    assert_eq!(cause(&[3, 9, 0x41, 5, 0]), Some(invalid));
    // An RP-ERROR that cannot be read is one with cause 111.
    assert_eq!(
        to_ue(&[5, 9]).unwrap().body,
        RpBody::Error {
            cause: RpCause::PROTOCOL_ERROR,
            tpdu: None
        }
    );
    // A diagnostic behind the cause is allowed.
    assert_eq!(
        to_ue(&[5, 9, 2, 41, 1]).unwrap().body,
        RpBody::Error {
            cause: RpCause::TEMPORARY_FAILURE,
            tpdu: None
        }
    );
}

/// An RP-DATA is not refused because both addresses have contents (TS 24.011 §7.3.1).
#[test]
fn an_rp_data_with_both_addresses_is_read() {
    let sc = [0x07, 0x91, 0x51, 0x55, 0x10, 0x00, 0x00, 0xf0];
    let octets = [&[1, 9][..], &sc, &[0x02, 0x91, 0x21], &[1, 0]].concat();
    let message = RpMessage::decode(&octets, Direction::ToUe).unwrap();
    assert_eq!(
        message.body,
        RpBody::Data {
            service_centre: number("+15550100000"),
            tpdu: vec![0]
        }
    );
}

/// The report of an RP-ERROR with unused bits counts as an unspecified failure, and is not read
/// further; that of an RP-ACK is read all the same (TS 23.040 §9.2.2.2a).
#[test]
fn unused_bits_of_a_report() {
    let error = SubmitReport::decode(&[0x05], true).unwrap();
    assert_eq!(error.failure_cause, Some(0xff));
    assert_eq!(error.service_centre_time, None);
    let octets = [0x05, 0x00, 0x72, 0x10, 0x51, 0x01, 0x03, 0x54, 0x40];
    let ack = SubmitReport::decode(&octets, false).unwrap();
    assert_eq!(ack.failure_cause, None);
    assert!(ack.service_centre_time.is_some());
    let error = DeliverReport::decode(&[0x80], true).unwrap();
    assert_eq!(error.failure_cause, Some(0xff));
}

/// TS 23.040 §9.2.3.27: user data without a coding has coding 0, and more octets of the
/// indicator are passed over.
#[test]
fn the_parameters_of_a_report() {
    let hello = [0xc8, 0x32, 0x9b, 0xfd, 0x06];
    let data = UserData::new(0, false, 5, hello.to_vec()).unwrap();
    for start in [&[0, 0x04, 5][..], &[0, 0x84, 0x00, 5], &[0, 0x06, 0, 5]] {
        let report = DeliverReport::decode(&[start, &hello].concat(), false).unwrap();
        assert_eq!(
            report.parameters.user_data.as_ref(),
            Some(&data),
            "{start:?}"
        );
        assert_eq!(report.parameters.protocol_id, None);
    }
    let report = DeliverReport {
        failure_cause: Some(0xd3),
        parameters: Parameters {
            protocol_id: Some(0),
            user_data: Some(data),
        },
    };
    assert_eq!(DeliverReport::decode(&report.encode(), true), Ok(report));
}

#[test]
fn the_reserved_type_counts_as_a_message() {
    let deliver = vector("mt-data").deliver();
    let mut octets = deliver.encode().unwrap();
    octets[0] |= 0b11;
    assert_eq!(TpduToUe::decode(&octets), Ok(TpduToUe::Deliver(deliver)));
}

#[test]
fn a_validity_period_in_each_form() {
    let time = time("2027-01-15T10:30:45+01:00");
    for validity in [
        None,
        Some(ValidityPeriod::Relative(0)),
        Some(ValidityPeriod::Enhanced([0x43, 1, 2, 3, 0, 0, 0])),
        Some(ValidityPeriod::Absolute(time)),
    ] {
        let submit = SmsSubmit {
            validity,
            ..vector("mo-data").submit()
        };
        let octets = submit.encode().unwrap();
        assert_eq!(TpduFromUe::decode(&octets), Ok(TpduFromUe::Submit(submit)));
    }
}

#[test]
fn a_number_as_the_user_writes_it() {
    for written in ["+15550100001", "1234", "*100#", "12345678901234567890"] {
        assert_eq!(number(written).to_string(), written);
    }
    for wrong in ["", "+", "12 34", "+1-555", "12a", "abc", "++1", "１"] {
        let invalid = Err(SmsError::Invalid("the number"));
        assert_eq!(wrong.parse::<Address>(), invalid, "{wrong}");
    }
    let too_long = Err(SmsError::TooLong("the number"));
    assert_eq!("123456789012345678901".parse::<Address>(), too_long);
}

/// TS 23.040 §9.1.2.5: an emergency number has a second type octet.
#[test]
fn an_emergency_number_as_an_address() {
    let octets = [
        0x01, 0x05, 0x05, 0xf1, 0x90, 0x19, 0xa1, 0xf1, 0x00, 0x00, 0x01, 0x41,
    ];
    let TpduFromUe::Submit(submit) = TpduFromUe::decode(&octets).unwrap();
    assert_eq!(submit.destination.to_string(), "911*1");
    assert_eq!(submit.user_data.text().as_deref(), Some("A"));
    assert_eq!(submit.encode().unwrap(), octets);
}

#[test]
fn user_data_has_the_length_that_it_says() {
    let fits = |length, octets| UserData::new(0, false, length, vec![0; octets]).is_ok();
    assert!(fits(160, 140) && fits(0, 0) && fits(5, 5) && fits(8, 7));
    assert!(!fits(161, 141) && !fits(140, 140) && !fits(160, 139) && !fits(8, 8));
    let fits = |length, octets| UserData::new(8, false, length, vec![0; octets]).is_ok();
    assert!(fits(140, 140) && !fits(160, 140) && !fits(141, 141) && !fits(8, 7));
}

/// Neither the text nor a number is in what a log line could take from a message.
#[test]
fn debug_shows_no_text_and_no_number() {
    let deliver = vector("mt-data").deliver();
    let body = RpBody::Data {
        service_centre: number("+15550100000"),
        tpdu: deliver.encode().unwrap(),
    };
    let all = format!(
        "{deliver:?} {:?} {body:?} {:?} {:?}",
        vector("mo-data").submit(),
        vector("status-delivered").status_report(),
        CpMessage::decode(&vector("mt-data").octets).unwrap(),
    );
    for hidden in ["Hello", "5550100", "200, 50, 155", "81, 85"] {
        assert!(!all.contains(hidden), "{hidden} in {all}");
    }
}

/// NAME | TP-DCS | TP-UDHI | TP-UDL | TP-UD | PART | TEXT, and how they were made is in the file.
const TEXTS: &str = include_str!("../../tests/data/sms-text-vectors.txt");

struct TextVector {
    name: &'static str,
    data: UserData,
    part: Option<Part>,
    text: String,
}

fn texts() -> Vec<TextVector> {
    let lines = TEXTS.lines().filter(|line| !line.starts_with('#'));
    lines
        .map(|line| {
            let columns: Vec<_> = line.split(" | ").collect();
            let [name, coding, header, length, hex, part, text] = columns[..] else {
                panic!("seven columns: {line}");
            };
            let octet = |hex| u8::from_str_radix(hex, 16).unwrap();
            let octets = (0..hex.len()).step_by(2).map(|n| octet(&hex[n..n + 2]));
            let data = UserData::new(
                octet(coding),
                header == "1",
                length.parse().unwrap(),
                octets.collect(),
            );
            let numbers: Vec<u16> = part.split(':').filter_map(|n| n.parse().ok()).collect();
            let small = |n| u8::try_from(n).unwrap();
            let mut characters = text.chars();
            TextVector {
                name,
                data: data.unwrap_or_else(|error| panic!("{name}: {error}")),
                part: match numbers[..] {
                    [] => None,
                    [bits, reference, count, number] => Some(Part {
                        reference: match bits {
                            8 => PartReference::Short(small(reference)),
                            _ => PartReference::Long(reference),
                        },
                        count: small(count),
                        number: small(number),
                    }),
                    _ => panic!("{name}: part {part}"),
                },
                text: std::iter::from_fn(|| match characters.next()? {
                    '\\' => match characters.next()? {
                        'n' => Some('\n'),
                        'r' => Some('\r'),
                        'f' => Some('\x0c'),
                        other => Some(other),
                    },
                    character => Some(character),
                })
                .collect(),
            }
        })
        .collect()
}

#[test]
fn each_text_is_read() {
    let texts = texts();
    assert!(texts.len() >= 30, "{}", texts.len());
    for TextVector {
        name,
        data,
        part,
        text,
    } in texts
    {
        assert_eq!(data.text(), Some(text), "{name}");
        assert_eq!(data.part(), part, "{name}");
    }
}

/// A text goes into one message if it fits, and into parts with a header if not. No character is
/// split.
#[test]
fn each_text_is_written() {
    let of = |names: &str| -> Vec<TextVector> {
        let number = |rest: &str| rest.parse::<u8>().is_ok();
        let named = |name: &str| {
            name.strip_prefix(names)
                .is_some_and(|n| n.is_empty() || number(n))
        };
        let found: Vec<_> = texts().into_iter().filter(|t| named(t.name)).collect();
        assert!(!found.is_empty(), "{names}");
        found
    };
    for names in [
        "alphabet",
        "extension",
        "ucs2",
        "ucs2-two-units",
        "long-",
        "long-ucs2-",
        "most-in-one",
        "most-in-one-ucs2",
    ] {
        let expected = of(names);
        let text: String = expected.iter().map(|vector| vector.text.as_str()).collect();
        let data: Vec<_> = expected.into_iter().map(|vector| vector.data).collect();
        assert_eq!(UserData::from_text(&text, 42), Ok(data), "{names}");
    }
}

#[test]
fn a_text_has_255_parts_at_most() {
    for (character, in_part) in [('a', 153), ('д', 67)] {
        let parts = |count: usize| {
            let text: String = std::iter::repeat_n(character, count).collect();
            UserData::from_text(&text, 1).map(|parts| parts.len())
        };
        assert_eq!(parts(255 * in_part), Ok(255));
        assert_eq!(parts(255 * in_part + 1), Err(SmsError::TooLong("the text")));
    }
}

/// TS 23.038 §4, for every value of the TP-DCS
#[test]
fn the_coding_of_each_data_coding_scheme() {
    for dcs in 0..=u8::MAX {
        let expected = match dcs {
            // Compressed
            0x20..=0x3f | 0x60..=0x7f => Coding::Octets,
            0x00..=0x1f | 0x40..=0x5f => match dcs & 0x0c {
                0x04 => Coding::Octets,
                0x08 => Coding::Ucs2,
                _ => Coding::SevenBit,
            },
            0xe0..=0xef => Coding::Ucs2,
            0xf4..=0xf7 | 0xfc..=0xff => Coding::Octets,
            0x80..=0xdf | 0xf0..=0xf3 | 0xf8..=0xfb => Coding::SevenBit,
        };
        assert_eq!(Coding::of(dcs), expected, "{dcs:#04x}");
    }
}

/// Octets, compressed text and a header that is longer than the data are no text.
#[test]
fn what_is_not_text_is_not_shown_as_text() {
    for (dcs, header, length, octets) in [
        (0x04, false, 5, &b"Hello"[..]),
        (0x24, false, 5, b"Hello"),
        (0x00, true, 5, &[0xc8, 0x32, 0x9b, 0xfd, 0x06]),
        (0x08, true, 2, &[0x02, 0x00]),
        // The header ends inside the last character that the length counts.
        (0x00, true, 2, &[0x01, 0x00]),
        (0x08, true, 0, &[]),
    ] {
        let data = UserData::new(dcs, header, length, octets.to_vec()).unwrap();
        assert_eq!((data.text(), data.part()), (None, None), "{octets:?}");
    }
}
