//! The commands of nr-cli for short messages: `sms-send`, `sms-list` and `sms-clear`.

use std::fmt;

use nextgsim_nas::sms::{Address, Part};
use serde::Serialize;

use super::{Reason, Received, Sent, SentPart, SmsEndpoint, State};
use crate::nas::mm::MmOrchestrator;

const USAGE: &str = "usage: sms-send --to <number> [--report] [--force] --text <text>";

/// A command for short messages. `Debug` shows no text and no number.
#[derive(Clone, PartialEq, Eq)]
pub enum Command {
    Send {
        to: Address,
        text: String,
        wants_report: bool,
        /// Send also when the network did not allow SMS
        force: bool,
    },
    List,
    Clear,
}

impl fmt::Debug for Command {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Send { .. } => "sms-send",
            Self::List => "sms-list",
            Self::Clear => "sms-clear",
        })
    }
}

impl Command {
    /// The command in `input`, or `None` if it is none for short messages.
    #[must_use]
    pub fn parse(input: &str) -> Option<Result<Self, String>> {
        let (name, rest) = word(input);
        let alone = |command| match rest.trim() {
            "" => Ok(command),
            _ => Err(format!("{name} takes no argument")),
        };
        match name.to_lowercase().as_str() {
            "sms-send" => Some(Self::parse_send(rest)),
            "sms-list" => Some(alone(Self::List)),
            "sms-clear" => Some(alone(Self::Clear)),
            _ => None,
        }
    }

    fn parse_send(mut rest: &str) -> Result<Self, String> {
        let (mut to, mut wants_report, mut force) = (None, false, false);
        loop {
            let option;
            (option, rest) = word(rest);
            match option {
                "--to" => {
                    let number;
                    (number, rest) = word(rest);
                    let number = number.parse::<Address>();
                    to = Some(number.map_err(|error| format!("--to: {error}"))?);
                }
                "--report" => wants_report = true,
                "--force" => force = true,
                "--text" if rest.is_empty() => return Err("--text: the text is empty".into()),
                "--text" => break,
                _ => return Err(USAGE.into()),
            }
        }
        Ok(Self::Send {
            to: to.ok_or(USAGE)?,
            text: rest.into(),
            wants_report,
            force,
        })
    }

    /// Do it. Returns the answer, one line of JSON. What is to be sent goes with the next
    /// [`crate::nas::drive_sms`].
    pub fn run(self, mm: &mut MmOrchestrator) -> Result<String, String> {
        let allowed = mm.sms_allowed();
        let sms = mm
            .sms_mut()
            .ok_or("SMS is off in the configuration of the UE")?;
        match self {
            Self::Send {
                to,
                text,
                wants_report,
                force,
            } => {
                if !allowed && !force {
                    return Err(
                        "the network does not allow SMS now (--force sends it all the same)".into(),
                    );
                }
                let sent = sms.send_text(to, &text, wants_report, force);
                let (id, parts) = sent.map_err(|error| error.to_string())?;
                json(&TakenLine { id, parts })
            }
            Self::List => json(&list(sms, allowed)),
            Self::Clear => {
                let cleared = sms.received().len();
                sms.clear_received();
                json(&ClearedLine { cleared })
            }
        }
    }
}

/// The first word of `input`, and what follows after one white space.
fn word(input: &str) -> (&str, &str) {
    let input = input.trim_start();
    input.split_once(char::is_whitespace).unwrap_or((input, ""))
}

/// One line of JSON. Text and names come from the other side: besides what JSON escapes anyway, no
/// control character and none that changes the direction or is not seen is left as it is, so that
/// a message can neither forge a line nor send codes to the terminal.
fn json(line: &impl Serialize) -> Result<String, String> {
    let line = serde_json::to_string(line).map_err(|error| error.to_string())?;
    let mut out = String::with_capacity(line.len());
    for character in line.chars() {
        match character {
            // Each of them has one UTF-16 unit, as \u needs it.
            '\u{ad}'
            | '\u{61c}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}' => out.push_str(&escape(character)),
            character if character.is_control() => out.push_str(&escape(character)),
            character => out.push(character),
        }
    }
    Ok(out)
}

fn escape(character: char) -> String {
    format!("\\u{:04x}", u32::from(character))
}

#[derive(Serialize)]
struct TakenLine {
    id: u32,
    parts: usize,
}

#[derive(Serialize)]
struct ClearedLine {
    cleared: usize,
}

/// The answer to `sms-list`.
#[derive(Serialize)]
struct ListLine {
    allowed: bool,
    sent: Vec<SentLine>,
    received: Vec<ReceivedLine>,
    /// Long messages of which a part has not come
    incomplete: Vec<IncompleteLine>,
    /// Sent messages that the UE does not remember any more
    omitted: u32,
}

#[derive(Serialize)]
struct SentLine {
    id: u32,
    to: String,
    text: Option<String>,
    parts: usize,
    state: &'static str,
    reason: Option<String>,
    report: Option<String>,
}

#[derive(Serialize)]
struct ReceivedLine {
    id: u32,
    from: String,
    /// `null` for what is no text
    text: Option<String>,
    /// When the service centre got it
    time: String,
    parts: usize,
    /// How often the same message came; of a long one, the part that came most often
    times: u32,
}

#[derive(Serialize)]
struct IncompleteLine {
    from: String,
    parts: u8,
    missing: Vec<u8>,
}

fn list(sms: &SmsEndpoint, allowed: bool) -> ListLine {
    let (mut received, mut incomplete) = (Vec::new(), Vec::new());
    for message in assemble(sms.received()) {
        match message.missing() {
            missing if missing.is_empty() => received.extend(message.line()),
            missing => incomplete.push(IncompleteLine {
                from: message.from().to_string(),
                parts: message.part.map_or(1, |part| part.count),
                missing,
            }),
        }
    }
    ListLine {
        allowed,
        sent: sms.sent().map(sent_line).collect(),
        received,
        incomplete,
        omitted: sms.forgotten(),
    }
}

fn sent_line(message: &Sent) -> SentLine {
    let parts = message.parts();
    let (state, reason) = match message.state() {
        State::Sending => ("sending", None),
        State::Accepted => ("accepted", None),
        State::Failed(reason) => ("failed", Some(Reason::to_string(&reason))),
    };
    SentLine {
        id: message.id(),
        to: message.to().to_string(),
        text: parts.iter().map(|part| part.user_data().text()).collect(),
        parts: parts.len(),
        state,
        reason,
        report: message.wants_report().then(|| report(parts)),
    }
}

/// What the status reports of all parts say together (TS 23.040 §9.2.3.15).
fn report(parts: &[SentPart]) -> String {
    let is_delivered = |status| matches!(status, 0x00 | 0x01);
    let is_pending = |status| matches!(status, 0x20..=0x3f);
    let statuses = || parts.iter().filter_map(SentPart::status);
    if let Some(status) = statuses().find(|s| !is_delivered(*s) && !is_pending(*s)) {
        format!("failed {status:02x}")
    } else if statuses().any(is_pending) {
        "trying".into()
    } else if statuses().count() < parts.len() {
        "waiting".into()
    } else {
        "delivered".into()
    }
}

/// A received message: one, or the parts of a long one that have come.
struct Message<'a> {
    /// The first part that came
    part: Option<Part>,
    pieces: Vec<(u8, &'a Received)>,
}

/// Put the parts of long messages together, whatever their order (TS 23.040 §9.2.3.24.1). A part
/// belongs to the first message of the same sender with its reference that does not have it yet.
fn assemble(received: &[Received]) -> Vec<Message<'_>> {
    let mut messages: Vec<Message<'_>> = Vec::new();
    for piece in received {
        let part = piece.message().user_data.part();
        let number = part.map_or(1, |part| part.number);
        let found = part.and_then(|part| {
            messages.iter_mut().find(|message| {
                message.part.is_some_and(|other| {
                    (other.reference, other.count) == (part.reference, part.count)
                }) && *message.from() == piece.message().originator
                    && message.pieces.iter().all(|(has, _)| *has != number)
            })
        });
        match found {
            Some(message) => message.pieces.push((number, piece)),
            None => messages.push(Message {
                part,
                pieces: vec![(number, piece)],
            }),
        }
    }
    for message in &mut messages {
        message.pieces.sort_by_key(|(number, _)| *number);
    }
    messages
}

impl Message<'_> {
    fn from(&self) -> &Address {
        &self.pieces[0].1.message().originator
    }

    /// The numbers of the parts that have not come
    fn missing(&self) -> Vec<u8> {
        let has = |number: &u8| self.pieces.iter().any(|(has, _)| has == number);
        let count = self.part.map_or(1, |part| part.count);
        (1..=count).filter(|number| !has(number)).collect()
    }

    fn line(&self) -> Option<ReceivedLine> {
        let pieces = || self.pieces.iter().map(|(_, piece)| *piece);
        let first = pieces().next()?.message();
        Some(ReceivedLine {
            id: pieces().map(Received::id).min()?,
            from: first.originator.to_string(),
            text: pieces()
                .map(|piece| piece.message().user_data.text())
                .collect(),
            time: first.service_centre_time.to_string(),
            parts: self.pieces.len(),
            times: pieces().map(Received::times).max()?,
        })
    }
}

#[cfg(test)]
mod tests;
