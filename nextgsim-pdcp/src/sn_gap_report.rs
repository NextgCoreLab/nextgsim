//! The PDCP SN gap report (TS 38.323 §5.16, §6.2.3.5; Rel-18, nextgsim #614).
//!
//! A transmitting PDCP entity that discards SDUs leaves gaps in the COUNTs it
//! sends, and the receiving entity waits for them until `t-Reordering` expires
//! (§5.2.2.2). Configured with `sn-GapReport` (TS 38.331 `PDCP-Config`), the
//! transmitter tells the receiver which COUNTs were discarded, so the receiver
//! delivers past them at once (§5.16.2).
//!
//! This module owns the control PDU: compiling it from the discarded COUNTs
//! (§5.16.1), its byte layout (§6.2.3.5), and reading the COUNTs back out of it.
//! *When* a report is triggered, and what the receiver does with one, is
//! [`crate::Pdcp`]'s.
//!
//! ## Layout (Figure 6.2.3.5-1)
//!
//! ```text
//! octet 1      D/C (0) | PDU Type (3 bits, 100) | R R R R
//! octets 2-5   FDC, the first discarded COUNT (§6.3.15), big-endian
//! octets 6-    Discard Bitmap (§6.3.16), possibly empty
//! ```
//!
//! Bit `N` of the Discard Bitmap, counted from 1 at the most significant bit
//! of its first octet, stands for `COUNT = (FDC + N) mod 2^32`: `1` discarded,
//! `0` not (Table 6.3.16-1). The FDC itself is discarded by definition.

use std::fmt;

/// PDU Type `100`, PDCP SN gap report (TS 38.323 Table 6.3.8-1).
pub const PDU_TYPE_SN_GAP_REPORT: u8 = 0b100;

/// The octets before the Discard Bitmap: the D/C, PDU Type and R bits, then FDC.
pub const SN_GAP_REPORT_HEADER_LEN: usize = 5;

/// The largest SN gap report: the Discard Bitmap stops at the SDU "for which
/// the resulting PDCP Control PDU size is equal to 9000 bytes" (§5.16.1).
pub const SN_GAP_REPORT_MAX_LEN: usize = 9000;

/// The most COUNTs a Discard Bitmap can follow the FDC with.
pub const SN_GAP_REPORT_MAX_BITMAP_BITS: u32 =
    ((SN_GAP_REPORT_MAX_LEN - SN_GAP_REPORT_HEADER_LEN) * 8) as u32;

/// Why a control PDU is not a readable SN gap report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnGapReportError {
    /// Shorter than the D/C, PDU Type and FDC fields.
    Truncated,
    /// The D/C bit says data PDU.
    DataPdu,
    /// Another control PDU type (Table 6.3.8-1): a status report, ROHC, EHC or
    /// UDC feedback, or a reserved value.
    OtherPduType(u8),
}

impl fmt::Display for SnGapReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(
                f,
                "shorter than the {SN_GAP_REPORT_HEADER_LEN} octets before the Discard Bitmap"
            ),
            Self::DataPdu => write!(f, "a data PDU, not a control PDU"),
            Self::OtherPduType(t) => write!(f, "PDU Type {t:03b}, not an SN gap report"),
        }
    }
}

impl std::error::Error for SnGapReportError {}

/// The PDU Type of a control PDU (D/C = 0), or `None` for a data PDU or an
/// empty one.
pub fn control_pdu_type(pdu: &[u8]) -> Option<u8> {
    let first = *pdu.first()?;
    (first & 0x80 == 0).then_some((first >> 4) & 0x07)
}

/// One PDCP SN gap report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnGapReport {
    /// FDC: the smallest discarded COUNT (§6.3.15).
    pub fdc: u32,
    /// The Discard Bitmap (§6.3.16), a whole number of octets.
    pub bitmap: Vec<u8>,
}

impl SnGapReport {
    /// Compile a report for `discarded` (§5.16.1), or `None` when it is empty.
    ///
    /// The FDC is the smallest COUNT. With more than one COUNT, the bitmap
    /// covers "the number of COUNT values from and not including the first of
    /// these discarded PDCP SDU(s) up to and including the last", rounded up to
    /// a multiple of 8, and no further than a 9000-byte PDU: a discarded COUNT
    /// past that is not in the report.
    ///
    /// COUNTs are compared as plain integers. This entity never wraps the
    /// 32-bit COUNT (TS 33.501 requires new keys before it would).
    pub fn compile(discarded: &[u32]) -> Option<Self> {
        let fdc = *discarded.iter().min()?;
        let last = *discarded.iter().max()?;
        let span = (last - fdc).min(SN_GAP_REPORT_MAX_BITMAP_BITS);
        let mut bitmap = vec![0u8; span.div_ceil(8) as usize];
        for &count in discarded {
            let position = count - fdc;
            if position == 0 || position > span {
                continue;
            }
            let bit = position - 1;
            bitmap[(bit / 8) as usize] |= 0x80 >> (bit % 8);
        }
        Some(Self { fdc, bitmap })
    }

    /// The control PDU (§6.2.3.5): D/C 0, PDU Type 100, R bits 0.
    pub fn encode(&self) -> Vec<u8> {
        let mut pdu = Vec::with_capacity(SN_GAP_REPORT_HEADER_LEN + self.bitmap.len());
        pdu.push(PDU_TYPE_SN_GAP_REPORT << 4);
        pdu.extend_from_slice(&self.fdc.to_be_bytes());
        pdu.extend_from_slice(&self.bitmap);
        pdu
    }

    /// Read a control PDU as an SN gap report. The R bits are ignored, as a
    /// receiver ignores reserved bits (§6.3.6).
    ///
    /// # Errors
    /// [`SnGapReportError`] when `pdu` is a data PDU, another control PDU type,
    /// or too short to carry an FDC.
    pub fn decode(pdu: &[u8]) -> Result<Self, SnGapReportError> {
        let pdu_type = control_pdu_type(pdu).ok_or(if pdu.is_empty() {
            SnGapReportError::Truncated
        } else {
            SnGapReportError::DataPdu
        })?;
        if pdu_type != PDU_TYPE_SN_GAP_REPORT {
            return Err(SnGapReportError::OtherPduType(pdu_type));
        }
        if pdu.len() < SN_GAP_REPORT_HEADER_LEN {
            return Err(SnGapReportError::Truncated);
        }
        let fdc = u32::from_be_bytes([pdu[1], pdu[2], pdu[3], pdu[4]]);
        Ok(Self {
            fdc,
            bitmap: pdu[SN_GAP_REPORT_HEADER_LEN..].to_vec(),
        })
    }

    /// Every COUNT the report says was discarded, ascending: the FDC, then each
    /// `(FDC + N) mod 2^32` whose bitmap bit `N` is 1 (Table 6.3.16-1).
    pub fn discarded_counts(&self) -> Vec<u32> {
        let mut counts = vec![self.fdc];
        for (index, octet) in self.bitmap.iter().enumerate() {
            for bit in 0..8u32 {
                if octet & (0x80 >> bit) != 0 {
                    let position = index as u32 * 8 + bit + 1;
                    counts.push(self.fdc.wrapping_add(position));
                }
            }
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_discarded_sdu_is_an_fdc_with_an_empty_bitmap() {
        let report = SnGapReport::compile(&[7]).expect("one COUNT");
        assert_eq!(report.bitmap, Vec::<u8>::new());
        assert_eq!(report.encode(), vec![0x40, 0, 0, 0, 7]);
        assert_eq!(report.discarded_counts(), vec![7]);
    }

    #[test]
    fn nothing_discarded_compiles_no_report() {
        assert_eq!(SnGapReport::compile(&[]), None);
    }

    /// FDC 5 with 6 and 9 discarded and 7, 8 not: bitmap positions 1 and 4,
    /// so `1001` then four zero bits to the octet (§5.16.1 "rounded up to the
    /// next multiple of 8"; Table 6.3.16-1).
    #[test]
    fn the_bitmap_marks_discarded_counts_from_position_one_after_the_fdc() {
        let report = SnGapReport::compile(&[9, 5, 6]).expect("three COUNTs");
        assert_eq!(report.fdc, 5);
        assert_eq!(report.bitmap, vec![0b1001_0000]);
        assert_eq!(
            report.encode(),
            vec![0b0100_0000, 0, 0, 0, 5, 0b1001_0000],
            "D/C 0, PDU Type 100, R 0000, FDC big-endian, then the bitmap"
        );
        assert_eq!(report.discarded_counts(), vec![5, 6, 9]);
    }

    #[test]
    fn a_span_of_exactly_eight_fills_one_octet_and_nine_needs_two() {
        let eight = SnGapReport::compile(&[100, 108]).expect("two");
        assert_eq!(eight.bitmap, vec![0b0000_0001]);
        let nine = SnGapReport::compile(&[100, 109]).expect("two");
        assert_eq!(nine.bitmap, vec![0, 0b1000_0000]);
    }

    #[test]
    fn the_fdc_is_big_endian_across_four_octets() {
        let report = SnGapReport::compile(&[0x0102_0304]).expect("one");
        assert_eq!(report.encode(), vec![0x40, 0x01, 0x02, 0x03, 0x04]);
    }

    /// The bitmap stops where the PDU would pass 9000 bytes (§5.16.1); a
    /// discarded COUNT beyond that is left out rather than overflowing it.
    #[test]
    fn the_report_is_capped_at_nine_thousand_bytes() {
        let at_cap = SN_GAP_REPORT_MAX_BITMAP_BITS;
        let report = SnGapReport::compile(&[0, at_cap, at_cap + 1]).expect("three");
        assert_eq!(report.encode().len(), SN_GAP_REPORT_MAX_LEN);
        assert_eq!(
            report.discarded_counts(),
            vec![0, at_cap],
            "the COUNT at the last bit is in, the one past it is not"
        );
    }

    #[test]
    fn a_report_round_trips_through_its_bytes() {
        let report = SnGapReport::compile(&[40, 41, 42, 50, 63]).expect("five");
        let decoded = SnGapReport::decode(&report.encode()).expect("decodes");
        assert_eq!(decoded, report);
        assert_eq!(decoded.discarded_counts(), vec![40, 41, 42, 50, 63]);
    }

    #[test]
    fn reserved_bits_are_ignored_on_receive() {
        let report = SnGapReport::decode(&[0b0100_1111, 0, 0, 0, 3]).expect("decodes");
        assert_eq!(report.fdc, 3);
    }

    #[test]
    fn other_pdus_are_not_read_as_a_gap_report() {
        // A status report (000), ROHC feedback (001), a reserved type (101).
        for (first, pdu_type) in [(0x00, 0b000), (0x10, 0b001), (0x50, 0b101)] {
            assert_eq!(
                SnGapReport::decode(&[first, 0, 0, 0, 0]),
                Err(SnGapReportError::OtherPduType(pdu_type))
            );
        }
        assert_eq!(
            SnGapReport::decode(&[0x80, 0, 0, 0, 0]),
            Err(SnGapReportError::DataPdu)
        );
        assert_eq!(
            SnGapReport::decode(&[0x40, 0, 0, 0]),
            Err(SnGapReportError::Truncated)
        );
        assert_eq!(SnGapReport::decode(&[]), Err(SnGapReportError::Truncated));
    }
}

/// The entity's side of §5.16: when a report is triggered and sent, and what
/// the receiver does with one.
#[cfg(test)]
mod entity_tests {
    use super::*;
    use crate::{Pdcp, PdcpConfig, PdcpReceiveError, PdcpSnSize};

    /// `discardTimer` 10 ms and the default `t-Reordering` (1000 ms).
    fn config(sn_gap_report: bool) -> PdcpConfig {
        PdcpConfig {
            discard_timer_ms: Some(10),
            sn_gap_report,
            ..PdcpConfig::default()
        }
    }

    /// A 12-bit data PDU at `count` with no security.
    fn data_pdu(count: u32, payload: &[u8]) -> Vec<u8> {
        let mut pdu = Pdcp::encode_header(PdcpSnSize::Sn12, count);
        pdu.extend_from_slice(payload);
        pdu
    }

    fn receive_all(rx: &mut Pdcp, pdus: &[Vec<u8>], now_ms: u64) -> Vec<Vec<u8>> {
        let mut delivered = Vec::new();
        for pdu in pdus {
            delivered.extend(rx.receive_pdu(pdu, now_ms).expect("deliverable"));
        }
        delivered
    }

    /// The case #614 is about. A at COUNT 0 goes through; B (COUNT 1) is
    /// discarded at 11 ms while C (COUNT 2, submitted at 5 ms) is still held;
    /// C goes out at 12 ms. Returns when the receiver delivered C, polling
    /// `t-Reordering` every millisecond, and what the transmitter sent at 12 ms.
    fn c_delivered_at(sn_gap_report: bool) -> (u64, Vec<Vec<u8>>) {
        let mut tx = Pdcp::new(config(sn_gap_report));
        let mut rx = Pdcp::new(config(sn_gap_report));
        tx.submit_sdu(b"A", 0);
        assert_eq!(
            receive_all(&mut rx, &tx.take_transmittable(0), 0),
            vec![b"A".to_vec()]
        );
        tx.submit_sdu(b"B", 1);
        tx.submit_sdu(b"C", 5);
        let sent = tx.take_transmittable(12);
        if !receive_all(&mut rx, &sent, 12).is_empty() {
            return (12, sent);
        }
        for now_ms in 13..=3_000 {
            if rx.poll_t_reordering(now_ms) == vec![b"C".to_vec()] {
                return (now_ms, sent);
            }
        }
        panic!("C was never delivered");
    }

    #[test]
    fn a_gap_report_delivers_the_next_sdu_on_arrival_instead_of_after_t_reordering_614() {
        let (with_report, sent) = c_delivered_at(true);
        assert_eq!(
            sent,
            vec![vec![0x40, 0, 0, 0, 1], data_pdu(2, b"C"),],
            "an SN gap report for COUNT 1 goes out ahead of C"
        );
        assert_eq!(with_report, 12, "C is delivered the moment it arrives");

        let (without, sent) = c_delivered_at(false);
        assert_eq!(
            sent,
            vec![data_pdu(2, b"C")],
            "unconfigured, only data is sent"
        );
        assert_eq!(
            without,
            12 + 1_000,
            "unconfigured, C waits the whole t-Reordering for COUNT 1, as before"
        );
    }

    #[test]
    fn unconfigured_the_entity_sends_no_report_and_counts_none_614() {
        let mut tx = Pdcp::new(config(false));
        tx.submit_sdu(b"B", 0);
        tx.submit_sdu(b"C", 5);
        assert_eq!(tx.take_transmittable(12), vec![data_pdu(1, b"C")]);
        assert_eq!(tx.sn_gap_reports_sent(), 0);
        assert_eq!(
            tx.discarded_on_expiry(),
            1,
            "the discard itself still happens"
        );
    }

    /// §5.16.1's second condition: no stored SDU with a larger COUNT, no report.
    #[test]
    fn a_discard_with_no_later_sdu_held_sends_no_report_614() {
        let mut tx = Pdcp::new(config(true));
        tx.submit_sdu(b"B", 0);
        assert_eq!(tx.take_transmittable(10), Vec::<Vec<u8>>::new());
        // C arrives after B's discard: it was not held when B went.
        tx.submit_sdu(b"C", 20);
        assert_eq!(tx.take_transmittable(20), vec![data_pdu(1, b"C")]);
        assert_eq!(tx.sn_gap_reports_sent(), 0);
    }

    /// Several discards in one go: FDC and bitmap. COUNTs 0, 1 and 3 expire
    /// at 10 ms; 2 and 4 were submitted later and are still held.
    #[test]
    fn one_report_covers_every_sdu_discarded_together_614() {
        let mut tx = Pdcp::new(config(true));
        for (payload, at) in [(b"0", 0), (b"1", 0), (b"2", 5), (b"3", 0), (b"4", 5)] {
            tx.submit_sdu(payload, at);
        }
        // Arming times need not rise with COUNT: 3 is armed at 0 ms, after 2 at 5 ms.
        let sent = tx.take_transmittable(10);
        assert_eq!(sent[0], vec![0x40, 0, 0, 0, 0, 0b1010_0000]);
        assert_eq!(sent[1..], [data_pdu(2, b"2"), data_pdu(4, b"4")]);
        assert_eq!(tx.sn_gap_reports_sent(), 1);
    }

    #[test]
    fn a_report_arriving_after_the_later_pdu_releases_it_and_stops_t_reordering_614() {
        let mut rx = Pdcp::new(config(false));
        assert_eq!(receive_all(&mut rx, &[data_pdu(0, b"A")], 0).len(), 1);
        assert!(receive_all(&mut rx, &[data_pdu(2, b"C")], 12).is_empty());
        assert!(rx.t_reordering_running());

        let released = rx
            .receive_pdu(&[0x40, 0, 0, 0, 1], 13)
            .expect("a gap report");
        assert_eq!(released, vec![b"C".to_vec()]);
        assert_eq!(rx.rx_deliv(), 3);
        assert!(
            !rx.t_reordering_running(),
            "the gap it was started for is gone"
        );
        assert_eq!(rx.sn_gap_reports_received(), 1);
    }

    /// The receiver acts on a report whatever its own `sn_gap_report` says:
    /// §5.16.2 has no condition, and `sn-GapReport` configures the sender.
    #[test]
    fn a_receiver_not_configured_to_send_reports_still_acts_on_one_614() {
        let mut rx = Pdcp::new(config(false));
        assert!(rx
            .receive_pdu(&[0x40, 0, 0, 0, 0], 0)
            .expect("ok")
            .is_empty());
        assert_eq!(rx.rx_deliv(), 1);
        assert_eq!(rx.rx_next(), 1);
        assert_eq!(
            receive_all(&mut rx, &[data_pdu(1, b"B")], 1),
            vec![b"B".to_vec()]
        );
    }

    /// COUNT 2 is not in the report (bit 0), so the receiver still waits for
    /// it; 3 is, so once 2 arrives the run continues to 4 over it.
    #[test]
    fn the_receiver_waits_only_for_counts_the_report_does_not_name_614() {
        let mut rx = Pdcp::new(config(false));
        receive_all(&mut rx, &[data_pdu(0, b"0")], 0);
        // FDC 1, bitmap position 2 (COUNT 3) discarded, position 1 (COUNT 2) not.
        assert!(rx
            .receive_pdu(&[0x40, 0, 0, 0, 1, 0b0100_0000], 1)
            .expect("ok")
            .is_empty());
        assert_eq!(rx.rx_deliv(), 2, "COUNT 1 is passed, COUNT 2 is waited for");
        assert_eq!(
            rx.rx_next(),
            4,
            "RX_NEXT moves past the last discarded COUNT"
        );
        assert!(receive_all(&mut rx, &[data_pdu(4, b"4")], 2).is_empty());
        assert_eq!(
            receive_all(&mut rx, &[data_pdu(2, b"2")], 3),
            vec![b"2".to_vec(), b"4".to_vec()],
            "2 then 4, over the discarded 3"
        );
        assert_eq!(rx.rx_deliv(), 5);
        assert!(!rx.t_reordering_running());
    }

    /// §5.2.2.2: the run after `RX_REORD` on expiry includes discarded COUNTs.
    #[test]
    fn a_t_reordering_expiry_runs_on_through_reported_discards_614() {
        let mut rx = Pdcp::new(config(false));
        receive_all(&mut rx, &[data_pdu(0, b"0"), data_pdu(2, b"2")], 0);
        assert_eq!(rx.rx_reord(), 3);
        // COUNT 3 discarded; COUNT 1 is still missing, so nothing is released.
        assert!(rx
            .receive_pdu(&[0x40, 0, 0, 0, 3], 1)
            .expect("ok")
            .is_empty());
        assert!(receive_all(&mut rx, &[data_pdu(4, b"4")], 2).is_empty());
        assert_eq!(
            rx.poll_t_reordering(1_000),
            vec![b"2".to_vec(), b"4".to_vec()],
            "below RX_REORD, then 3 discarded and 4 stored"
        );
        assert_eq!(rx.rx_deliv(), 5);
        assert!(!rx.t_reordering_running());
    }

    /// A discarded COUNT below `RX_REORD` is given up on with the gap it sits
    /// in when `t-Reordering` expires, so the set does not keep stale entries.
    #[test]
    fn a_reported_count_behind_an_expired_gap_is_forgotten_614() {
        let mut rx = Pdcp::new(config(false));
        receive_all(&mut rx, &[data_pdu(0, b"0"), data_pdu(3, b"3")], 0);
        assert_eq!(rx.rx_reord(), 4);
        // COUNT 2 discarded; COUNT 1 is missing, so 2 is not reached yet.
        rx.receive_pdu(&[0x40, 0, 0, 0, 2], 1).expect("ok");
        assert_eq!(rx.rx_discarded.len(), 1);
        assert_eq!(rx.poll_t_reordering(1_000), vec![b"3".to_vec()]);
        assert_eq!(rx.rx_deliv(), 4);
        assert!(rx.rx_discarded.is_empty(), "COUNT 2 went with the gap");
    }

    /// COUNTs behind `RX_DELIV` or past the reordering window are not kept,
    /// and a report naming only such COUNTs changes nothing.
    #[test]
    fn counts_behind_delivery_or_past_the_window_are_ignored_614() {
        let mut rx = Pdcp::new(config(false));
        receive_all(&mut rx, &[data_pdu(0, b"0"), data_pdu(1, b"1")], 0);
        let window = PdcpSnSize::Sn12.window_size();
        let far = SnGapReport::compile(&[1, 2 + window])
            .expect("two")
            .encode();
        assert!(rx.receive_pdu(&far, 1).expect("ok").is_empty());
        assert_eq!((rx.rx_deliv(), rx.rx_next()), (2, 2), "nothing changed");
        assert!(!rx.t_reordering_running());
        assert!(rx.rx_discarded.is_empty());

        let edge = SnGapReport::compile(&[1 + window]).expect("one").encode();
        rx.receive_pdu(&edge, 2).expect("ok");
        assert_eq!(
            rx.rx_next(),
            2 + window,
            "the last COUNT in the window is kept"
        );
    }

    #[test]
    fn a_truncated_report_and_other_control_pdus_are_still_refused_614() {
        let mut rx = Pdcp::new(config(true));
        assert_eq!(
            rx.receive_pdu(&[0x40, 0, 0, 0], 0),
            Err(PdcpReceiveError::Truncated)
        );
        assert_eq!(
            rx.receive_pdu(&[0x00, 0, 0, 0, 0], 0),
            Err(PdcpReceiveError::ControlPdu),
            "a status report is not handled"
        );
        assert_eq!(rx.sn_gap_reports_received(), 0);
    }

    /// A grant-limited drain sends the report first, and a data PDU never
    /// overtakes a report that did not fit.
    #[test]
    fn a_grant_limited_drain_sends_the_report_before_any_data_614() {
        let setup = || {
            let mut tx = Pdcp::new(config(true));
            tx.submit_sdu(b"B", 0);
            tx.submit_sdu(b"C", 5);
            tx.discard_expired(10);
            tx
        };
        // B was COUNT 0.
        let report = vec![0x40, 0, 0, 0, 0];
        assert!(setup().take_transmittable_within(10, 4).is_empty());
        assert_eq!(
            setup().take_transmittable_within(10, 5),
            vec![report.clone()]
        );
        assert_eq!(
            setup().take_transmittable_within(10, 8),
            vec![report, data_pdu(1, b"C")]
        );
    }

    #[test]
    fn a_re_establishment_drops_an_unsent_report_614() {
        let mut tx = Pdcp::new(config(true));
        tx.submit_sdu(b"B", 0);
        tx.submit_sdu(b"C", 5);
        tx.discard_expired(10);
        tx.reestablish();
        assert_eq!(
            tx.take_transmittable(10),
            vec![data_pdu(0, b"C")],
            "C again at COUNT 0, and no report naming the old COUNT 0"
        );
    }
}
