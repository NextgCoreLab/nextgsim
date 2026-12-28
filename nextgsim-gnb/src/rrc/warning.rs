//! Public warning broadcasts of this gNB's cell (TS 38.413 §8.9).
//!
//! The NGAP task hands over the AMF's requests; the RRC task keeps the
//! messages here, sends them in SIB6, SIB7 and SIB8 as their repetition is due,
//! and tells NGAP what the response to the AMF reports.
//!
//! Choices the specifications leave open:
//! - an ETWS primary notification (SIB6) is sent every second, its broadcast
//!   being "irrespective of" the requested repetition. It ends with a cancel, a
//!   replacement, or the last broadcast of the same message's secondary part;
//! - a due message goes out at once with all its segments, and does not wait
//!   for a system information period;
//! - the number of broadcasts reported to the AMF counts the secondary part,
//!   or the primary notification of a message that has no other part.

use std::time::Duration;

use nextgsim_common::config::GnbConfig;
use nextgsim_ngap::procedures::initial_ue_message::{NrCgi, Tai};
use nextgsim_ngap::procedures::warning::{
    BroadcastArea, EmergencyAreaIdValue, PwsCancelRequestData, WarningArea, WarningMessageId,
    WriteReplaceWarningRequestData,
};
use nextgsim_rrc::procedures::system_information::{
    encode_system_information, SystemInformationParams,
};
use nextgsim_rrc::procedures::warning::{segment_warning, EtwsPrimaryNotification, WarningSegment};
use tokio::time::Instant;
use tracing::{error, warn};

/// Time between two broadcasts of an ETWS primary notification.
const PRIMARY_PERIOD: Duration = Duration::from_secs(1);

/// Message identifiers of ETWS (TS 23.041 §9.4.1.2.2); the secondary
/// notification of these goes in SIB7, any other warning message in SIB8.
const ETWS_MESSAGE_IDENTIFIERS: std::ops::RangeInclusive<u16> = 0x1100..=0x1107;

/// Where this cell is, in the three terms a Warning Area List can use.
#[derive(Debug, Clone)]
pub struct WarningCell {
    /// This cell's NR CGI
    pub cell: NrCgi,
    /// This cell's TAI
    pub tai: Tai,
    /// The emergency areas this cell is in
    pub emergency_areas: Vec<EmergencyAreaIdValue>,
}

impl WarningCell {
    /// The cell `config` describes.
    pub fn from_config(config: &GnbConfig) -> Self {
        let plmn_identity = config.plmn.to_ran_octets();
        let octets = |value: u32| {
            let [_, a, b, c] = value.to_be_bytes();
            [a, b, c]
        };
        Self {
            cell: NrCgi {
                plmn_identity,
                nr_cell_identity: config.nci,
            },
            tai: Tai {
                plmn_identity,
                tac: octets(config.tac),
            },
            emergency_areas: config
                .emergency_area_ids
                .iter()
                .map(|id| octets(*id))
                .collect(),
        }
    }

    /// The part of `area` this cell serves, in the terms of the request, with
    /// `cell` told of the cell. `None` when the cell is not in the area.
    pub fn served<C: Clone>(
        &self,
        area: Option<&WarningArea>,
        cell: C,
    ) -> Option<BroadcastArea<C>> {
        match area {
            // Without a list the request is for all cells of the node.
            None => Some(BroadcastArea::Cells(vec![cell])),
            Some(WarningArea::Cells(cells)) => cells
                .contains(&self.cell)
                .then(|| BroadcastArea::Cells(vec![cell])),
            Some(WarningArea::TrackingAreas(tais)) => tais
                .contains(&self.tai)
                .then(|| BroadcastArea::TrackingAreas(vec![(self.tai.clone(), vec![cell])])),
            Some(WarningArea::EmergencyAreas(ids)) => {
                let served: Vec<_> = self
                    .emergency_areas
                    .iter()
                    .filter(|id| ids.contains(id))
                    .map(|id| (*id, vec![cell.clone()]))
                    .collect();
                (!served.is_empty()).then_some(BroadcastArea::EmergencyAreas(served))
            }
            Some(WarningArea::NotNr) => None,
        }
    }
}

/// `SystemInformation` PDUs that are sent together, again and again.
#[derive(Debug)]
struct Repetition {
    pdus: Vec<Vec<u8>>,
    period: Duration,
    /// Broadcasts still to come; `None` until requested to stop
    left: Option<u16>,
    next: Instant,
}

impl Repetition {
    /// The PDUs, when a broadcast is due at `now`; the next one is then planned.
    fn take_due(&mut self, now: Instant) -> Option<&[Vec<u8>]> {
        if self.next > now || self.left == Some(0) {
            return None;
        }
        self.left = self.left.map(|left| left - 1);
        self.next += self.period;
        // Broadcasts missed while the cell was off the air are not made up for.
        if self.next <= now {
            self.next = now + self.period;
        }
        Some(&self.pdus)
    }
}

/// A warning message this cell broadcasts.
#[derive(Debug)]
struct OngoingWarning {
    id: WarningMessageId,
    primary: Option<Repetition>,
    secondary: Option<Repetition>,
    broadcasts: u16,
}

impl OngoingWarning {
    /// The broadcast `request` asks for, `None` when it asks for none.
    fn new(request: &WriteReplaceWarningRequestData, now: Instant) -> Option<Self> {
        let primary = request.warning_type.and_then(|warning_type| {
            Some(Repetition {
                pdus: vec![encode_primary(request, warning_type)?],
                period: PRIMARY_PERIOD,
                left: None,
                next: now,
            })
        });
        let secondary = secondary_broadcasts(request).and_then(|left| {
            Some(Repetition {
                pdus: encode_secondary(request)?,
                period: Duration::from_secs(u64::from(request.repetition_period_s)),
                left,
                next: now,
            })
        });
        if primary.is_none() && secondary.is_none() {
            return None;
        }
        Some(Self {
            id: request.id,
            primary,
            secondary,
            broadcasts: 0,
        })
    }

    fn is_over(&self) -> bool {
        self.secondary.as_ref().is_some_and(|s| s.left == Some(0))
    }
}

/// How often the warning message contents are to be broadcast: `Some(None)`
/// until requested to stop, `None` not at all (TS 38.413 §8.9.1.2, §8.9.1.4).
fn secondary_broadcasts(request: &WriteReplaceWarningRequestData) -> Option<Option<u16>> {
    match (request.repetition_period_s, request.broadcasts_requested) {
        (0, 1) => Some(Some(1)),
        (0, _) => None,
        (_, 0) => request.concurrent.then_some(None),
        (_, n) => Some(Some(n)),
    }
}

fn encode_primary(
    request: &WriteReplaceWarningRequestData,
    warning_type: [u8; 2],
) -> Option<Vec<u8>> {
    encode(&SystemInformationParams {
        sib6: Some(EtwsPrimaryNotification {
            message_identifier: request.id.message_identifier,
            serial_number: request.id.serial_number,
            warning_type,
            // The coordinates go with the message contents when it has some:
            // up to 1024 octets do not fit one SIB6.
            area_coordinates: request
                .area_coordinates
                .clone()
                .filter(|c| request.contents.is_none() && c.len() <= MAX_PRIMARY_COORDINATES),
        }),
        ..Default::default()
    })
}

/// Warning area coordinates that fit a SIB6 (`SystemInformation` is limited to
/// 372 octets, TS 38.331 §5.2.1).
const MAX_PRIMARY_COORDINATES: usize = 350;

/// Every segment of the message contents, `None` when the request has no
/// contents or no data coding scheme, or they cannot be sent.
fn encode_secondary(request: &WriteReplaceWarningRequestData) -> Option<Vec<Vec<u8>>> {
    let id = request.id;
    let segments = segment_warning(
        id.message_identifier,
        id.serial_number,
        request.contents.as_deref()?,
        request.data_coding_scheme?,
        request.area_coordinates.as_deref(),
    );
    let Some(segments) = segments else {
        warn!("The contents of warning message {id:?} do not fit 64 segments; not broadcast");
        return None;
    };
    let params = |segment: WarningSegment| {
        if ETWS_MESSAGE_IDENTIFIERS.contains(&id.message_identifier) {
            SystemInformationParams {
                sib7: Some(segment),
                ..Default::default()
            }
        } else {
            SystemInformationParams {
                sib8: Some(segment),
                ..Default::default()
            }
        }
    };
    segments
        .into_iter()
        .map(|segment| encode(&params(segment)))
        .collect()
}

fn encode(params: &SystemInformationParams) -> Option<Vec<u8>> {
    encode_system_information(params)
        .inspect_err(|e| error!("Failed to encode a warning SystemInformation: {e}"))
        .ok()
}

/// The warning messages this cell broadcasts.
#[derive(Debug, Default)]
pub struct WarningBroadcasts {
    ongoing: Vec<OngoingWarning>,
}

impl WarningBroadcasts {
    /// Starts the broadcast `request` asks for, in place of the ongoing ones
    /// unless it is concurrent. A message already being broadcast goes on as it
    /// is. Returns whether the message is being broadcast now.
    ///
    /// A request that leads to no broadcast leaves the ongoing ones alone.
    pub fn start(&mut self, request: &WriteReplaceWarningRequestData, now: Instant) -> bool {
        if self.ongoing.iter().any(|w| w.id == request.id) {
            return true;
        }
        let Some(warning) = OngoingWarning::new(request, now) else {
            return false;
        };
        if !request.concurrent {
            self.ongoing.clear();
        }
        self.ongoing.push(warning);
        true
    }

    /// Stops the broadcast of the message `request` names, or of all messages.
    /// Returns the Number of Broadcasts for the response (0 for all messages),
    /// `None` when there was nothing to stop.
    pub fn cancel(&mut self, request: &PwsCancelRequestData) -> Option<u16> {
        if request.cancel_all {
            let stopped = !self.ongoing.is_empty();
            self.ongoing.clear();
            return stopped.then_some(0);
        }
        let at = self.ongoing.iter().position(|w| w.id == request.id)?;
        Some(self.ongoing.remove(at).broadcasts)
    }

    /// When the next broadcast is due, `None` without an ongoing message.
    pub fn next_due(&self) -> Option<Instant> {
        self.ongoing
            .iter()
            .flat_map(|w| [&w.primary, &w.secondary])
            .flatten()
            .map(|r| r.next)
            .min()
    }

    /// The `SystemInformation` PDUs to send at `now`. A message whose last
    /// broadcast is among them is no longer ongoing.
    pub fn take_due(&mut self, now: Instant) -> Vec<Vec<u8>> {
        let mut pdus = Vec::new();
        for warning in &mut self.ongoing {
            let primary = warning.primary.as_mut().and_then(|r| r.take_due(now));
            let primary_sent = primary.is_some();
            pdus.extend(primary.unwrap_or_default().iter().cloned());
            let secondary = warning.secondary.as_mut().and_then(|r| r.take_due(now));
            let counted = match secondary {
                Some(segments) => {
                    pdus.extend(segments.iter().cloned());
                    true
                }
                None => warning.secondary.is_none() && primary_sent,
            };
            warning.broadcasts = warning.broadcasts.saturating_add(u16::from(counted));
        }
        self.ongoing.retain(|w| !w.is_over());
        pdus
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_rrc::procedures::system_information::decode_system_information;

    fn id(message_identifier: u16, serial_number: u16) -> WarningMessageId {
        WarningMessageId {
            message_identifier,
            serial_number,
        }
    }

    /// A CMAS message of 10 octets, three times every five seconds.
    fn request(serial_number: u16) -> WriteReplaceWarningRequestData {
        WriteReplaceWarningRequestData {
            id: id(0x1112, serial_number),
            area: None,
            repetition_period_s: 5,
            broadcasts_requested: 3,
            warning_type: None,
            data_coding_scheme: Some(0x0F),
            contents: Some(vec![7; 10]),
            concurrent: false,
            area_coordinates: None,
        }
    }

    fn cancel(id: WarningMessageId, cancel_all: bool) -> PwsCancelRequestData {
        PwsCancelRequestData {
            id,
            area: None,
            cancel_all,
        }
    }

    /// The seconds within `seconds` at which something is sent, and what:
    /// (second, SIB number, serial number).
    fn sent(
        warnings: &mut WarningBroadcasts,
        start: Instant,
        seconds: std::ops::Range<u64>,
    ) -> Vec<(u64, u8, u16)> {
        let mut log = Vec::new();
        for second in seconds {
            for pdu in warnings.take_due(start + Duration::from_secs(second)) {
                let si = decode_system_information(&pdu).expect("a SystemInformation");
                if let Some(sib6) = si.sib6 {
                    log.push((second, 6, sib6.serial_number));
                }
                if let Some(sib7) = si.sib7 {
                    log.push((second, 7, sib7.serial_number));
                }
                if let Some(sib8) = si.sib8 {
                    log.push((second, 8, sib8.serial_number));
                }
            }
        }
        log
    }

    #[test]
    fn a_message_goes_out_as_often_as_requested_900() {
        let now = Instant::now();
        let mut warnings = WarningBroadcasts::default();
        assert_eq!(warnings.next_due(), None);
        assert!(warnings.start(&request(1), now));
        assert_eq!(warnings.next_due(), Some(now));
        assert_eq!(
            sent(&mut warnings, now, 0..60),
            [(0, 8, 1), (5, 8, 1), (10, 8, 1)]
        );
        // Over: nothing is due, and there is nothing to cancel.
        assert_eq!(warnings.next_due(), None);
        assert_eq!(warnings.cancel(&cancel(id(0x1112, 1), false)), None);
        assert_eq!(warnings.cancel(&cancel(id(0x1112, 1), true)), None);
    }

    /// §8.9.1.2, §8.9.1.4: when a repetition period or number of 0 means one
    /// broadcast, endless broadcast, or none.
    #[test]
    fn a_period_or_number_of_zero_follows_the_indicator_900() {
        for (period, number, concurrent, expected) in [
            (0, 1, false, 1),
            (0, 1, true, 1),
            (0, 0, false, 0),
            (0, 0, true, 0),
            (0, 2, false, 0),
            (0, 2, true, 0),
            (1, 0, false, 0),
            (1, 0, true, 100),
            (1, 2, false, 2),
        ] {
            let now = Instant::now();
            let mut warnings = WarningBroadcasts::default();
            let started = warnings.start(
                &WriteReplaceWarningRequestData {
                    repetition_period_s: period,
                    broadcasts_requested: number,
                    concurrent,
                    ..request(1)
                },
                now,
            );
            let count = sent(&mut warnings, now, 0..100).len();
            assert_eq!(
                (started, count),
                (expected > 0, expected),
                "{period} {number} {concurrent}"
            );
        }
    }

    #[test]
    fn a_new_message_replaces_and_a_concurrent_one_is_added_900() {
        let now = Instant::now();
        let mut warnings = WarningBroadcasts::default();
        let concurrent = |serial_number| WriteReplaceWarningRequestData {
            concurrent: true,
            ..request(serial_number)
        };
        assert!(warnings.start(&request(1), now));
        assert!(warnings.start(&concurrent(2), now));
        assert_eq!(sent(&mut warnings, now, 0..1), [(0, 8, 1), (0, 8, 2)]);
        // The same message again starts nothing new and stops nothing.
        assert!(warnings.start(&request(1), now));
        assert_eq!(sent(&mut warnings, now, 0..6), [(5, 8, 1), (5, 8, 2)]);
        // One that cannot be broadcast replaces nothing.
        for useless in [
            WriteReplaceWarningRequestData {
                broadcasts_requested: 0,
                ..request(3)
            },
            WriteReplaceWarningRequestData {
                contents: None,
                ..request(3)
            },
            WriteReplaceWarningRequestData {
                data_coding_scheme: None,
                ..request(3)
            },
        ] {
            assert!(!warnings.start(&useless, now));
        }
        assert!(warnings.start(&request(4), now + Duration::from_secs(6)));
        assert_eq!(
            sent(&mut warnings, now, 6..30),
            [(6, 8, 4), (11, 8, 4), (16, 8, 4)]
        );
    }

    #[test]
    fn a_cancel_stops_the_named_message_or_all_900() {
        let now = Instant::now();
        let mut warnings = WarningBroadcasts::default();
        let endless = |serial_number| WriteReplaceWarningRequestData {
            concurrent: true,
            broadcasts_requested: 0,
            repetition_period_s: 1,
            ..request(serial_number)
        };
        for serial_number in 1..=3 {
            assert!(warnings.start(&endless(serial_number), now));
        }
        assert_eq!(sent(&mut warnings, now, 0..4).len(), 12);
        assert_eq!(warnings.cancel(&cancel(id(0x1112, 9), false)), None);
        assert_eq!(warnings.cancel(&cancel(id(0x1113, 2), false)), None);
        assert_eq!(warnings.cancel(&cancel(id(0x1112, 2), false)), Some(4));
        assert_eq!(sent(&mut warnings, now, 4..5), [(4, 8, 1), (4, 8, 3)]);
        assert_eq!(warnings.cancel(&cancel(id(0x1112, 9), true)), Some(0));
        assert_eq!(sent(&mut warnings, now, 5..20), []);
        assert_eq!(warnings.next_due(), None);
    }

    /// A Warning Type is broadcast in SIB6 whatever the period and number, and
    /// the contents of an ETWS message in SIB7.
    #[test]
    fn an_etws_message_uses_sib6_and_sib7_900() {
        let now = Instant::now();
        let mut warnings = WarningBroadcasts::default();
        let etws = WriteReplaceWarningRequestData {
            id: id(0x1101, 1),
            warning_type: Some([0x03, 0x80]),
            repetition_period_s: 2,
            broadcasts_requested: 2,
            ..request(1)
        };
        assert!(warnings.start(&etws, now));
        // SIB6 every second, until the last SIB7.
        assert_eq!(
            sent(&mut warnings, now, 0..10),
            [(0, 6, 1), (0, 7, 1), (1, 6, 1), (2, 6, 1), (2, 7, 1)]
        );
        let primary_only = WriteReplaceWarningRequestData {
            contents: None,
            data_coding_scheme: None,
            repetition_period_s: 0,
            broadcasts_requested: 0,
            ..etws
        };
        assert!(warnings.start(&primary_only, now));
        assert_eq!(sent(&mut warnings, now, 0..30).len(), 30);
        assert_eq!(warnings.cancel(&cancel(id(0x1101, 1), false)), Some(30));
    }

    /// The largest message the AMF can send goes out whole, and a broadcast
    /// that came too late is sent once, not once per missed period.
    #[test]
    fn a_long_message_is_sent_in_segments_and_a_late_one_once_900() {
        let now = Instant::now();
        let mut warnings = WarningBroadcasts::default();
        let long = WriteReplaceWarningRequestData {
            contents: Some(vec![0x5A; 9600]),
            area_coordinates: Some(vec![1; 1024]),
            ..request(1)
        };
        assert!(warnings.start(&long, now));
        let pdus = warnings.take_due(now);
        let text: usize = pdus
            .iter()
            .map(|pdu| {
                decode_system_information(pdu)
                    .expect("SI")
                    .sib8
                    .expect("SIB8")
            })
            .map(|segment| segment.text.len())
            .sum();
        assert_eq!((pdus.len(), text), (40, 9600));
        let late = now + Duration::from_secs(60);
        assert_eq!(warnings.take_due(late).len(), 40);
        assert_eq!(warnings.take_due(late).len(), 0);
        assert_eq!(warnings.next_due(), Some(late + Duration::from_secs(5)));
    }

    #[test]
    fn a_cell_reports_only_its_own_areas_900() {
        let plmn = [0x00, 0xF1, 0x10];
        let cell = |nr_cell_identity| NrCgi {
            plmn_identity: plmn,
            nr_cell_identity,
        };
        let tai = |tac| Tai {
            plmn_identity: plmn,
            tac: [0, 0, tac],
        };
        let this = WarningCell {
            cell: cell(1),
            tai: tai(1),
            emergency_areas: vec![[0, 0, 1], [0, 0, 2], [0, 0, 3]],
        };
        let cells = || Some(BroadcastArea::Cells(vec!['c']));
        let one_tai = || Some(BroadcastArea::TrackingAreas(vec![(tai(1), vec!['c'])]));
        let foreign = |mut cell: NrCgi| {
            cell.plmn_identity = [0x99, 0xF9, 0x07];
            cell
        };
        for (area, expected) in [
            (None, cells()),
            (Some(WarningArea::Cells(vec![cell(2), cell(1)])), cells()),
            (Some(WarningArea::Cells(vec![cell(2)])), None),
            (Some(WarningArea::Cells(vec![foreign(cell(1))])), None),
            (
                Some(WarningArea::TrackingAreas(vec![tai(3), tai(1)])),
                one_tai(),
            ),
            (Some(WarningArea::TrackingAreas(vec![tai(3)])), None),
            (
                Some(WarningArea::EmergencyAreas(vec![
                    [0, 0, 3],
                    [0, 0, 9],
                    [0, 0, 1],
                ])),
                Some(BroadcastArea::EmergencyAreas(vec![
                    ([0, 0, 1], vec!['c']),
                    ([0, 0, 3], vec!['c']),
                ])),
            ),
            (Some(WarningArea::EmergencyAreas(vec![[0, 0, 9]])), None),
            (Some(WarningArea::NotNr), None),
        ] {
            assert_eq!(this.served(area.as_ref(), 'c'), expected, "{area:?}");
        }
    }
}
