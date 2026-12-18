//! The layer-2 configuration a DRB-setup `RRCReconfiguration` states for the new
//! bearer (TS 38.331 §5.3.5.6.5, §5.3.5.5.4, §6.3.2): its `PDCP-Config` (issue
//! #615), and the `rlc-Config` and `mac-LogicalChannelConfig` of its logical
//! channel (issue #616).
//!
//! # Why the fields are sent
//!
//! TS 38.331 makes these fields mandatory when a DRB is set up, so a UE built to
//! the specification establishes its entities from them. Leaving them out is not
//! "use your defaults": the behaviour of a UE that receives a DCCH message without
//! a mandatory field "is unspecified" (§10.4 NOTE 3). Inside this simulator nothing
//! showed it, because the gNB and the UE both create their entities from the same
//! compiled-in defaults and the UE does not read these fields (issues #615, #616).
//!
//! The values are therefore **not chosen here**. They are read from the
//! configuration the simulator's entities are created with and mapped onto the
//! enumerations TS 38.331 offers. A value an enumeration cannot carry fails the
//! build of the message rather than being rounded to a neighbour, because a
//! rounded value is a configuration the two ends would disagree about.
//!
//! For `PDCP-Config`, those entities only exist when built with the `drb-pdcp`
//! Cargo feature. Without `drb-pdcp` (the default build and the release image),
//! neither end runs PDCP and RLC carries IP packets directly; every NR DRB has
//! PDCP so no `PDCP-Config` can state "none", and only a `drb-pdcp` build
//! matches what `PDCP-Config` states on the wire.

use std::time::Duration;

use nextgsim_pdcp::{PdcpConfig, PdcpSnSize};
use nextgsim_rlc::{
    RlcAmConfig, RlcMode, SnSize, DEFAULT_T_POLL_RETRANSMIT, DEFAULT_T_REASSEMBLY,
    DEFAULT_T_STATUS_PROHIBIT,
};

use crate::codec::generated::{
    LogicalChannelConfig, LogicalChannelConfigUl_SpecificParameters,
    LogicalChannelConfigUl_SpecificParametersBucketSizeDuration,
    LogicalChannelConfigUl_SpecificParametersLogicalChannelGroup,
    LogicalChannelConfigUl_SpecificParametersLogicalChannelSR_DelayTimerApplied,
    LogicalChannelConfigUl_SpecificParametersLogicalChannelSR_Mask,
    LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate,
    LogicalChannelConfigUl_SpecificParametersPriority, PDCP_Config, PDCP_ConfigDrb,
    PDCP_ConfigDrbDiscardTimer, PDCP_ConfigDrbHeaderCompression,
    PDCP_ConfigDrbHeaderCompression_notUsed, PDCP_ConfigDrbIntegrityProtection,
    PDCP_ConfigDrbPdcp_SN_SizeDL, PDCP_ConfigDrbPdcp_SN_SizeUL, PDCP_ConfigSn_GapReport_r18,
    PDCP_ConfigT_Reordering, PDCP_Config_ExtAdditions, PollByte, PollPDU, RLC_Config,
    RLC_Config_am, RLC_Config_um_Bi_Directional, SN_FieldLengthAM, SN_FieldLengthUM,
    T_PollRetransmit, T_Reassembly, T_StatusProhibit, UL_AM_RLCMaxRetxThreshold, DL_AM_RLC,
    DL_UM_RLC, UL_AM_RLC, UL_UM_RLC,
};
use crate::procedures::rrc_reconfiguration::{DrbIntegrityProtection, RrcReconfigurationError};

/// `discardTimer` in milliseconds, in the order of the TS 38.331 enumeration
/// `ENUMERATED {ms10, ms20, ms30, ms40, ms50, ms60, ms75, ms100, ms150, ms200,
/// ms250, ms300, ms500, ms750, ms1500, infinity}`: the position is the enumerated
/// value. The sixteenth, `infinity`, is not a duration, and is what
/// `PdcpConfig::discard_timer_ms == None` means ("an SDU is never discarded for
/// age", TS 38.323 §5.2.1).
const DISCARD_TIMER_MS: [u64; 15] = [
    10, 20, 30, 40, 50, 60, 75, 100, 150, 200, 250, 300, 500, 750, 1500,
];

/// `t-Reordering` in milliseconds, in the order of the TS 38.331 enumeration
/// `ENUMERATED {ms0, ms1, ms2, ms4, ms5, ms8, ms10, ms15, ms20, ms30, ms40, ms50,
/// ms60, ms80, ms100, ms120, ms140, ms160, ms180, ms200, ms220, ms240, ms260,
/// ms280, ms300, ms500, ms750, ms1000, ms1250, ms1500, ms1750, ms2000, ms2250,
/// ms2500, ms2750, ms3000, spare28, ..., spare01}`. The 28 spares are not values.
const T_REORDERING_MS: [u64; 36] = [
    0, 1, 2, 4, 5, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260,
    280, 300, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000,
];

/// `t-Reassembly` in milliseconds, in the order of `T-Reassembly ::= ENUMERATED
/// {ms0, ms5, ..., ms100, ms110, ..., ms200, spare1}` (TS 38.331 §6.3.2
/// RLC-Config): steps of 5 ms to 100, then of 10 ms to 200.
fn t_reassembly_ms() -> impl Iterator<Item = u64> {
    (0..=100).step_by(5).chain((110..=200).step_by(10))
}

/// `t-PollRetransmit` in milliseconds, in the order of `T-PollRetransmit ::=
/// ENUMERATED {ms5, ms10, ..., ms250, ms300, ms350, ms400, ms450, ms500, ms800,
/// ms1000, ms2000, ms4000, ms1-v1610, ms2-v1610, ms3-v1610, ms4-v1610, spare1}`.
/// The four Rel-16 values were appended, so the list is not monotonic.
fn t_poll_retransmit_ms() -> impl Iterator<Item = u64> {
    (5..=250)
        .step_by(5)
        .chain([300, 350, 400, 450, 500, 800, 1000, 2000, 4000, 1, 2, 3, 4])
}

/// `t-StatusProhibit` in milliseconds, in the order of `T-StatusProhibit ::=
/// ENUMERATED {ms0, ms5, ..., ms250, ms300, ms350, ms400, ms450, ms500, ms800,
/// ms1000, ms1200, ms1600, ms2000, ms2400, spare2, spare1}`.
fn t_status_prohibit_ms() -> impl Iterator<Item = u64> {
    (0..=250)
        .step_by(5)
        .chain([300, 350, 400, 450, 500, 800, 1000, 1200, 1600, 2000, 2400])
}

/// The enumerated value of `ms` among `values`, or an error naming the field.
fn enumerated(
    values: impl IntoIterator<Item = u64>,
    ms: u64,
    field: &str,
) -> Result<u8, RrcReconfigurationError> {
    let values: Vec<u64> = values.into_iter().collect();
    values
        .iter()
        .position(|&v| v == ms)
        .and_then(|index| u8::try_from(index).ok())
        .ok_or_else(|| {
            RrcReconfigurationError::InvalidFieldValue(format!(
                "{field} {ms} ms is not a value TS 38.331 can signal (one of {values:?} ms)"
            ))
        })
}

/// An RLC timer's duration in whole milliseconds, the unit of every RLC timer
/// enumeration; a fraction of a millisecond has no code point.
fn whole_ms(duration: Duration, field: &str) -> Result<u64, RrcReconfigurationError> {
    u64::try_from(duration.as_millis())
        .ok()
        .filter(|_| duration.subsec_nanos().is_multiple_of(1_000_000))
        .ok_or_else(|| {
            RrcReconfigurationError::InvalidFieldValue(format!(
                "{field} {duration:?} is not a whole number of milliseconds"
            ))
        })
}

/// The `PDCP-Config` of a DRB being set up, stating the PDCP entity `entity`
/// configures (TS 38.331 §6.3.2, issue #615).
///
/// Every field TS 38.331 makes mandatory at DRB setup is present:
///
/// * `drb` — `Cond DRB`: "mandatory present when the corresponding DRB ... is being
///   set up". It used to be sent only when `integrityProtection` was on.
/// * `drb.discardTimer` — `Cond Setup`: "mandatory present in case of DRB setup".
///   From `entity.discard_timer_ms`; `None` is `infinity`.
/// * `drb.pdcp-SN-SizeUL` / `pdcp-SN-SizeDL` — `Cond Setup1` / `Cond Setup2`:
///   mandatory "in case of DRB setup for RLC-AM and RLC-UM", which is every DRB this
///   simulator sets up. From `entity.sn_size`; one entity serves both directions.
/// * `drb.headerCompression` — mandatory in the SEQUENCE, and `notUsed` is the
///   truth: this crate's UE capabilities advertise every ROHC profile unsupported.
///
/// And two that are not mandatory, stated because their absence would mean
/// something other than what the entity does:
///
/// * `t-Reordering` — `Need S`, and "when the field is absent the UE applies the
///   value infinity". The entity runs `entity.t_reordering_ms`, so it is sent; a
///   `None` there *is* infinity and is sent as absence.
/// * `drb.integrityProtection` — `Cond ConnectedTo5GC1`, present only when the
///   DRB is protected (issue #32).
/// * `sn-GapReport-r18` — `Need R`, present when `entity.sn_gap_report` is set:
///   the UE then sends a PDCP SN gap report in the uplink when it discards SDUs
///   (TS 38.323 §5.16, nextgsim #614). Absent otherwise, so a default entity
///   encodes exactly as before.
///
/// `statusReportRequired` (`Need R`) and `outOfOrderDelivery` (`Need R`) are left
/// absent, which is what the entity does: it sends no PDCP status report and
/// delivers in order. `moreThanOneRLC` is absent because every DRB here has one
/// RLC entity.
pub fn drb_pdcp_config(
    entity: &PdcpConfig,
    integrity_protection: DrbIntegrityProtection,
) -> Result<PDCP_Config, RrcReconfigurationError> {
    let discard_timer = match entity.discard_timer_ms {
        None => PDCP_ConfigDrbDiscardTimer::INFINITY,
        Some(ms) => enumerated(DISCARD_TIMER_MS, ms, "discardTimer")?,
    };
    // The UL and DL enumerations are separate ASN.1 types with the same values.
    let (sn_ul, sn_dl) = match entity.sn_size {
        PdcpSnSize::Sn12 => (
            PDCP_ConfigDrbPdcp_SN_SizeUL::LEN12BITS,
            PDCP_ConfigDrbPdcp_SN_SizeDL::LEN12BITS,
        ),
        PdcpSnSize::Sn18 => (
            PDCP_ConfigDrbPdcp_SN_SizeUL::LEN18BITS,
            PDCP_ConfigDrbPdcp_SN_SizeDL::LEN18BITS,
        ),
    };
    let t_reordering = entity
        .t_reordering_ms
        .map(|ms| enumerated(T_REORDERING_MS, ms, "t-Reordering"))
        .transpose()?
        .map(PDCP_ConfigT_Reordering);

    Ok(PDCP_Config {
        extensions: PDCP_Config_ExtAdditions {
            sn_gap_report_r18: entity.sn_gap_report.then_some(PDCP_ConfigSn_GapReport_r18(
                PDCP_ConfigSn_GapReport_r18::TRUE,
            )),
            ..Default::default()
        },
        drb: Some(PDCP_ConfigDrb {
            discard_timer: Some(PDCP_ConfigDrbDiscardTimer(discard_timer)),
            pdcp_sn_size_ul: Some(PDCP_ConfigDrbPdcp_SN_SizeUL(sn_ul)),
            pdcp_sn_size_dl: Some(PDCP_ConfigDrbPdcp_SN_SizeDL(sn_dl)),
            header_compression: PDCP_ConfigDrbHeaderCompression::NotUsed(
                PDCP_ConfigDrbHeaderCompression_notUsed,
            ),
            integrity_protection: match integrity_protection {
                DrbIntegrityProtection::Enabled => Some(PDCP_ConfigDrbIntegrityProtection(
                    PDCP_ConfigDrbIntegrityProtection::ENABLED,
                )),
                DrbIntegrityProtection::Disabled => None,
            },
            status_report_required: None,
            out_of_order_delivery: None,
        }),
        more_than_one_rlc: None,
        t_reordering,
    })
}

/// The RLC mode of a DRB's RLC entity (TS 38.322 §4.2.1), and the `RLC-Config`
/// alternative that states it.
///
/// Its own type rather than [`RlcMode`], which also has transparent mode: TM
/// serves only SRB0, BCCH and PCCH, and `RLC-Config` has no alternative for it. A
/// DRB built with one could only be refused at run time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DrbRlcMode {
    /// RLC UM in both directions (`um-Bi-Directional`): this simulator's default.
    #[default]
    Unacknowledged,
    /// RLC AM (`am`): a PDU session listed in the `rlc_am_psis` configuration.
    Acknowledged,
}

impl From<DrbRlcMode> for RlcMode {
    fn from(mode: DrbRlcMode) -> Self {
        match mode {
            DrbRlcMode::Unacknowledged => RlcMode::UnacknowledgedMode,
            DrbRlcMode::Acknowledged => RlcMode::AcknowledgedMode,
        }
    }
}

/// The SN length of every DRB's RLC entity, UM or AM. 12 bits is legal in both
/// modes (TS 38.322 §6.2.3.3).
///
/// One constant for the gNB's entity and for the `sn-FieldLength` its
/// `RLC-Config` states, so the two cannot drift apart.
pub const DRB_RLC_SN_SIZE: SnSize = SnSize::Sn12;

/// `pollPDU` of an AM DRB: `p4`, the smallest, so a poll goes out at least
/// every four new AMD PDUs (TS 38.322 §5.3.3.2).
///
/// The AM entity's default (`nextgsim_rlc::DEFAULT_POLL_PDU`), so the entity
/// the gNB builds without a configuration is the one this states. A UE builds
/// its entity from what is stated (#681).
const DRB_POLL_PDU: u8 = PollPDU::P4;

/// `pollByte` of an AM DRB: `kB1`, the smallest, a poll at least every 1000 new
/// data bytes. The AM entity's default (`nextgsim_rlc::DEFAULT_POLL_BYTE`); see
/// [`DRB_POLL_PDU`].
const DRB_POLL_BYTE: u8 = PollByte::K_B1;

/// `maxRetxThreshold` of an AM DRB: `t32`, the largest.
///
/// The AM entity's default (`nextgsim_rlc::DEFAULT_MAX_RETX_THRESHOLD`). When an
/// SDU's `RETX_COUNT` reaches it the entity indicates "that max retransmission
/// has been reached" (TS 38.322 §5.3.2, `RlcEntity::take_max_retx_reached`),
/// which a UE's RRC treats as a radio link failure (TS 38.331 §5.3.10.3). The
/// largest threshold leaves ARQ the most room before that. This UE's RRC does
/// not act on the indication yet.
const DRB_MAX_RETX_THRESHOLD: u8 = UL_AM_RLCMaxRetxThreshold::T32;

/// The `rlc-Config` of a new DRB logical channel, stating the RLC entity the gNB
/// creates for it (TS 38.331 §6.3.2, issue #616).
///
/// `rlc-Config` is `Cond LCH-Setup`: "mandatory present upon creation of a new
/// logical channel for a DRB". In it, every `sn-FieldLength` is `Cond Reestab`,
/// "mandatory present at RLC bearer setup", so all are sent. The values are the
/// entity's: [`DRB_RLC_SN_SIZE`], and the timer defaults of `nextgsim_rlc`
/// (`t-Reassembly` 50 ms, `t-PollRetransmit` 45 ms, `t-StatusProhibit` 10 ms).
/// `pollPDU`, `pollByte` and `maxRetxThreshold` are the entity's defaults too;
/// see `DRB_POLL_PDU` and `DRB_MAX_RETX_THRESHOLD`.
pub fn drb_rlc_config(mode: DrbRlcMode) -> Result<RLC_Config, RrcReconfigurationError> {
    rlc_config(
        mode,
        DRB_RLC_SN_SIZE,
        DEFAULT_T_REASSEMBLY,
        DEFAULT_T_POLL_RETRANSMIT,
        DEFAULT_T_STATUS_PROHIBIT,
    )
}

/// [`drb_rlc_config`] for any entity parameters, so the refusals are testable.
fn rlc_config(
    mode: DrbRlcMode,
    sn_size: SnSize,
    t_reassembly: Duration,
    t_poll_retransmit: Duration,
    t_status_prohibit: Duration,
) -> Result<RLC_Config, RrcReconfigurationError> {
    let t_reassembly = T_Reassembly(enumerated(
        t_reassembly_ms(),
        whole_ms(t_reassembly, "t-Reassembly")?,
        "t-Reassembly",
    )?);
    Ok(match mode {
        DrbRlcMode::Unacknowledged => {
            let sn = SN_FieldLengthUM(match sn_size {
                SnSize::Sn6 => SN_FieldLengthUM::SIZE6,
                SnSize::Sn12 => SN_FieldLengthUM::SIZE12,
                SnSize::Sn18 => {
                    return Err(RrcReconfigurationError::InvalidFieldValue(
                        "an 18-bit SN is not valid for RLC UM (TS 38.322 §6.2.3.3)".to_string(),
                    ))
                }
            });
            RLC_Config::Um_Bi_Directional(RLC_Config_um_Bi_Directional {
                ul_um_rlc: UL_UM_RLC {
                    sn_field_length: Some(sn.clone()),
                },
                dl_um_rlc: DL_UM_RLC {
                    sn_field_length: Some(sn),
                    t_reassembly,
                },
            })
        }
        DrbRlcMode::Acknowledged => {
            let sn = SN_FieldLengthAM(match sn_size {
                SnSize::Sn12 => SN_FieldLengthAM::SIZE12,
                SnSize::Sn18 => SN_FieldLengthAM::SIZE18,
                SnSize::Sn6 => {
                    return Err(RrcReconfigurationError::InvalidFieldValue(
                        "a 6-bit SN is not valid for RLC AM (TS 38.322 §6.2.3.3)".to_string(),
                    ))
                }
            });
            RLC_Config::Am(RLC_Config_am {
                ul_am_rlc: UL_AM_RLC {
                    sn_field_length: Some(sn.clone()),
                    t_poll_retransmit: T_PollRetransmit(enumerated(
                        t_poll_retransmit_ms(),
                        whole_ms(t_poll_retransmit, "t-PollRetransmit")?,
                        "t-PollRetransmit",
                    )?),
                    poll_pdu: PollPDU(DRB_POLL_PDU),
                    poll_byte: PollByte(DRB_POLL_BYTE),
                    max_retx_threshold: UL_AM_RLCMaxRetxThreshold(DRB_MAX_RETX_THRESHOLD),
                },
                dl_am_rlc: DL_AM_RLC {
                    sn_field_length: Some(sn),
                    t_reassembly,
                    t_status_prohibit: T_StatusProhibit(enumerated(
                        t_status_prohibit_ms(),
                        whole_ms(t_status_prohibit, "t-StatusProhibit")?,
                        "t-StatusProhibit",
                    )?),
                },
            })
        }
    })
}

/// The `mac-LogicalChannelConfig` of a new DRB logical channel (TS 38.331
/// §6.3.2, issue #616).
///
/// `mac-LogicalChannelConfig` is `Cond LCH-Setup`, and in it
/// `ul-SpecificParameters` is `Cond UL`: "mandatory present for a logical channel
/// with uplink if it serves DRB". Its mandatory fields are `priority`,
/// `prioritisedBitRate`, `bucketSizeDuration` and the two SR booleans.
///
/// Unlike the PDCP and RLC values, nothing in this simulator runs these: RLS
/// replaces the physical layer and the MAC, so there is no logical channel
/// prioritisation, buffer status report or scheduling request. They are this
/// gNB's choices, and the same ones this tree's eNB makes for its DRB
/// (`nextgsim_lte_rrc`, `drb_to_add_mod`):
///
/// * `priority` 13, below SRB1 (1) and SRB2 (3) in the default SRB configuration
///   (§9.2.1), so signalling is served first.
/// * `prioritisedBitRate` kBps8 with a `bucketSizeDuration` of 100 ms.
/// * `logicalChannelGroup` 3, not the SRBs' group 0 (§9.2.1), so a buffer status
///   report keeps data apart from signalling.
/// * `logicalChannelSR-Mask` and `logicalChannelSR-DelayTimerApplied` false.
///
/// `schedulingRequestID` is left out (`Need R`): it names an SR configuration of
/// the `MAC-CellGroupConfig`, and this gNB sends none. The other optional fields
/// restrict which grants the channel may use and are left out so that none is
/// restricted.
pub fn drb_logical_channel_config() -> LogicalChannelConfig {
    LogicalChannelConfig {
        ul_specific_parameters: Some(LogicalChannelConfigUl_SpecificParameters {
            priority: LogicalChannelConfigUl_SpecificParametersPriority(13),
            prioritised_bit_rate: LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate(
                LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate::K_BPS8,
            ),
            bucket_size_duration: LogicalChannelConfigUl_SpecificParametersBucketSizeDuration(
                LogicalChannelConfigUl_SpecificParametersBucketSizeDuration::MS100,
            ),
            allowed_serving_cells: None,
            allowed_scs_list: None,
            max_pusch_duration: None,
            configured_grant_type1_allowed: None,
            logical_channel_group: Some(
                LogicalChannelConfigUl_SpecificParametersLogicalChannelGroup(3),
            ),
            scheduling_request_id: None,
            logical_channel_sr_mask: LogicalChannelConfigUl_SpecificParametersLogicalChannelSR_Mask(
                false,
            ),
            logical_channel_sr_delay_timer_applied:
                LogicalChannelConfigUl_SpecificParametersLogicalChannelSR_DelayTimerApplied(false),
            extensions: Default::default(),
        }),
        extensions: Default::default(),
    }
}

// ── What a UE receives (issue #681) ─────────────────────────────────────────
//
// The inverse of the builders above: the configuration a received `PDCP-Config`,
// `rlc-Config` and `mac-LogicalChannelConfig` give the UE's entities. TS 38.331
// §5.3.5.6.5 has the UE "establish a PDCP entity and configure it in accordance
// with the received pdcp-Config", and §5.3.5.5.4 "establish an RLC entity or
// entities in accordance with the received rlc-Config" and "configure this MAC
// entity with a logical channel in accordance with the received
// mac-LogicalChannelConfig". A code point that is a spare, or a configuration
// this simulator's entities cannot run, is refused with an error naming it,
// never rounded.

/// `pollPDU` in PDUs, in the order of `PollPDU ::= ENUMERATED {p4, ..., p65536,
/// infinity, spare8, ..., spare1}`. The 24th, `infinity`, is not a count.
const POLL_PDU: [u32; 23] = [
    4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 20480, 24576,
    28672, 32768, 40960, 49152, 57344, 65536,
];

/// `pollByte` in kBytes, in the order of `PollByte ::= ENUMERATED {kB1, ...,
/// kB7500, mB8, ..., mB40, infinity, spare20, ..., spare1}`. A kByte is 1000
/// bytes, the unit `RlcAmConfig::poll_byte` uses (TS 38.331: "Value kB25
/// corresponds to 25 kBytes"); mB8 is 8000 kBytes.
const POLL_BYTE_KB: [u64; 43] = [
    1, 2, 5, 8, 10, 15, 25, 50, 75, 100, 125, 250, 375, 500, 750, 1000, 1250, 1500, 2000, 3000,
    4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 9000, 10000, 11000, 12000, 13000, 14000,
    15000, 16000, 17000, 18000, 20000, 25000, 30000, 40000,
];

/// `maxRetxThreshold`, in the order of `ENUMERATED {t1, t2, t3, t4, t6, t8, t16,
/// t32}` ("Value t1 corresponds to 1 retransmission").
const MAX_RETX_THRESHOLD: [u8; 8] = [1, 2, 3, 4, 6, 8, 16, 32];

/// `prioritisedBitRate` in kBps, in the order of `ENUMERATED {kBps0, kBps8, ...,
/// kBps65536, infinity}`. The 16th, `infinity`, is not a rate.
const PRIORITISED_BIT_RATE_KBPS: [u32; 15] = [
    0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];

/// `bucketSizeDuration` in milliseconds, in the order of `ENUMERATED {ms5, ms10,
/// ms20, ms50, ms100, ms150, ms300, ms500, ms1000, spare7, ..., spare1}`.
const BUCKET_SIZE_DURATION_MS: [u16; 9] = [5, 10, 20, 50, 100, 150, 300, 500, 1000];

/// The value at a received code point, or an error naming the field when the
/// code point is not one of `values` (a spare, or past the end).
fn code_point<T: Copy>(
    values: impl IntoIterator<Item = T>,
    index: u8,
    field: &str,
) -> Result<T, RrcReconfigurationError> {
    values.into_iter().nth(usize::from(index)).ok_or_else(|| {
        RrcReconfigurationError::InvalidFieldValue(format!(
            "{field} code point {index} is a spare or out of range"
        ))
    })
}

/// A timer received in milliseconds, as the entities hold it.
fn received_ms(
    values: impl IntoIterator<Item = u64>,
    index: u8,
    field: &str,
) -> Result<Duration, RrcReconfigurationError> {
    code_point(values, index, field).map(Duration::from_millis)
}

/// What a received `PDCP-Config` changes in a DRB's PDCP entity (issue #681).
///
/// Applied to the entity's current configuration with [`Self::apply_to`], the
/// default one at DRB setup. A `Cond Setup` field that is absent (a
/// modification) leaves its value as it is; `t-Reordering` is `Need S`, and
/// "when the field is absent the UE applies the value infinity".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceivedPdcpConfig {
    /// `discardTimer`: `Some(None)` is `infinity`, `None` absent.
    pub discard_timer_ms: Option<Option<u64>>,
    /// `pdcp-SN-SizeUL` / `pdcp-SN-SizeDL`, which must agree; `None` absent.
    pub sn_size: Option<PdcpSnSize>,
    /// `t-Reordering`: `None` when absent, which is `infinity`.
    pub t_reordering_ms: Option<u64>,
    /// `sn-GapReport-r18` (nextgsim #614): `Need R`, so absent is "not
    /// configured", in a modification as at setup.
    pub sn_gap_report: bool,
}

impl ReceivedPdcpConfig {
    /// `base` with the received fields applied.
    pub fn apply_to(&self, base: PdcpConfig) -> PdcpConfig {
        PdcpConfig {
            sn_size: self.sn_size.unwrap_or(base.sn_size),
            discard_timer_ms: self.discard_timer_ms.unwrap_or(base.discard_timer_ms),
            t_reordering_ms: self.t_reordering_ms,
            sn_gap_report: self.sn_gap_report,
        }
    }
}

/// The DRB part of a received `PDCP-Config` (TS 38.331 §5.3.5.6.5, issue #681).
///
/// `Ok(None)` without the `drb` part, which a DRB's `pdcp-Config` has at setup
/// (`Cond DRB`). Refused: a spare `t-Reordering`, and UL and DL SN lengths that
/// differ, which this simulator's PDCP entity (one `sn_size`) cannot run.
pub fn received_pdcp_config(
    config: &PDCP_Config,
) -> Result<Option<ReceivedPdcpConfig>, RrcReconfigurationError> {
    let Some(drb) = config.drb.as_ref() else {
        return Ok(None);
    };
    let discard_timer_ms = drb
        .discard_timer
        .as_ref()
        .map(|t| {
            if t.0 == PDCP_ConfigDrbDiscardTimer::INFINITY {
                Ok(None)
            } else {
                code_point(DISCARD_TIMER_MS, t.0, "discardTimer").map(Some)
            }
        })
        .transpose()?;
    let sn = |len12: bool| {
        if len12 {
            PdcpSnSize::Sn12
        } else {
            PdcpSnSize::Sn18
        }
    };
    let ul = drb
        .pdcp_sn_size_ul
        .as_ref()
        .map(|s| sn(s.0 == PDCP_ConfigDrbPdcp_SN_SizeUL::LEN12BITS));
    let dl = drb
        .pdcp_sn_size_dl
        .as_ref()
        .map(|s| sn(s.0 == PDCP_ConfigDrbPdcp_SN_SizeDL::LEN12BITS));
    let sn_size = match (ul, dl) {
        (Some(ul), Some(dl)) if ul != dl => {
            return Err(RrcReconfigurationError::InvalidFieldValue(format!(
                "pdcp-SN-SizeUL {ul:?} and pdcp-SN-SizeDL {dl:?} differ; this PDCP entity has \
                 one SN length"
            )))
        }
        (ul, dl) => ul.or(dl),
    };
    let t_reordering_ms = config
        .t_reordering
        .as_ref()
        .map(|t| code_point(T_REORDERING_MS, t.0, "t-Reordering"))
        .transpose()?;
    Ok(Some(ReceivedPdcpConfig {
        discard_timer_ms,
        sn_size,
        t_reordering_ms,
        sn_gap_report: config.extensions.sn_gap_report_r18.is_some(),
    }))
}

/// The RLC entity a received `rlc-Config` configures, from the UE's side
/// (TS 38.331 §5.3.5.5.4, issue #681): the UE transmits with `ul-AM-RLC`'s
/// parameters and receives with `dl-AM-RLC`'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceivedRlcConfig {
    /// The mode: `am` or `um-Bi-Directional`.
    pub mode: DrbRlcMode,
    /// `sn-FieldLength`, the same in both directions; `None` when absent
    /// (`Cond Reestab`: mandatory at RLC bearer setup).
    pub sn_size: Option<SnSize>,
    /// The timers and AM parameters. For UM only `t_reassembly` is received; the
    /// other fields are the entity's defaults, which a UM entity does not use.
    pub parameters: RlcAmConfig,
}

/// A received `rlc-Config` (TS 38.331 §6.3.2, issue #681).
///
/// Refused: the unidirectional UM alternatives (a DRB here is bi-directional),
/// SN lengths that differ between the directions (one entity, one SN space) or
/// are not valid for the mode, and spare code points.
pub fn received_rlc_config(
    config: &RLC_Config,
) -> Result<ReceivedRlcConfig, RrcReconfigurationError> {
    let am_sn = |sn: &SN_FieldLengthAM| match sn.0 {
        SN_FieldLengthAM::SIZE12 => Ok(SnSize::Sn12),
        SN_FieldLengthAM::SIZE18 => Ok(SnSize::Sn18),
        other => Err(RrcReconfigurationError::InvalidFieldValue(format!(
            "SN-FieldLengthAM code point {other}"
        ))),
    };
    let um_sn = |sn: &SN_FieldLengthUM| match sn.0 {
        SN_FieldLengthUM::SIZE6 => Ok(SnSize::Sn6),
        SN_FieldLengthUM::SIZE12 => Ok(SnSize::Sn12),
        other => Err(RrcReconfigurationError::InvalidFieldValue(format!(
            "SN-FieldLengthUM code point {other}"
        ))),
    };
    let one_sn = |ul: Option<SnSize>, dl: Option<SnSize>| match (ul, dl) {
        (Some(ul), Some(dl)) if ul != dl => {
            Err(RrcReconfigurationError::InvalidFieldValue(format!(
                "UL sn-FieldLength {ul:?} and DL {dl:?} differ; one RLC entity has one SN length"
            )))
        }
        (ul, dl) => Ok(ul.or(dl)),
    };
    let t_reassembly =
        |t: &T_Reassembly| received_ms(t_reassembly_ms(), t.0, "t-Reassembly").map(Some);
    match config {
        RLC_Config::Am(am) => {
            let ul = &am.ul_am_rlc;
            let dl = &am.dl_am_rlc;
            let sn_size = one_sn(
                ul.sn_field_length.as_ref().map(am_sn).transpose()?,
                dl.sn_field_length.as_ref().map(am_sn).transpose()?,
            )?;
            let poll_pdu = if ul.poll_pdu.0 == PollPDU::INFINITY {
                None
            } else {
                std::num::NonZeroU32::new(code_point(POLL_PDU, ul.poll_pdu.0, "pollPDU")?)
            };
            let poll_byte = if ul.poll_byte.0 == PollByte::INFINITY {
                None
            } else {
                std::num::NonZeroU64::new(
                    code_point(POLL_BYTE_KB, ul.poll_byte.0, "pollByte")? * 1000,
                )
            };
            let max_retx_threshold = std::num::NonZeroU8::new(code_point(
                MAX_RETX_THRESHOLD,
                ul.max_retx_threshold.0,
                "maxRetxThreshold",
            )?)
            .unwrap_or(nextgsim_rlc::DEFAULT_MAX_RETX_THRESHOLD);
            Ok(ReceivedRlcConfig {
                mode: DrbRlcMode::Acknowledged,
                sn_size,
                parameters: RlcAmConfig {
                    t_poll_retransmit: Some(received_ms(
                        t_poll_retransmit_ms(),
                        ul.t_poll_retransmit.0,
                        "t-PollRetransmit",
                    )?),
                    poll_pdu,
                    poll_byte,
                    max_retx_threshold,
                    t_reassembly: t_reassembly(&dl.t_reassembly)?,
                    t_status_prohibit: Some(received_ms(
                        t_status_prohibit_ms(),
                        dl.t_status_prohibit.0,
                        "t-StatusProhibit",
                    )?),
                },
            })
        }
        RLC_Config::Um_Bi_Directional(um) => Ok(ReceivedRlcConfig {
            mode: DrbRlcMode::Unacknowledged,
            sn_size: one_sn(
                um.ul_um_rlc
                    .sn_field_length
                    .as_ref()
                    .map(um_sn)
                    .transpose()?,
                um.dl_um_rlc
                    .sn_field_length
                    .as_ref()
                    .map(um_sn)
                    .transpose()?,
            )?,
            parameters: RlcAmConfig {
                t_reassembly: t_reassembly(&um.dl_um_rlc.t_reassembly)?,
                ..RlcAmConfig::default()
            },
        }),
        RLC_Config::Um_Uni_Directional_UL(_) | RLC_Config::Um_Uni_Directional_DL(_) => {
            Err(RrcReconfigurationError::InvalidFieldValue(
                "a unidirectional RLC UM configuration for a DRB; this UE's DRBs are \
                 bi-directional"
                    .to_string(),
            ))
        }
    }
}

/// The uplink parameters of a received `mac-LogicalChannelConfig` (TS 38.321
/// §5.4.3.1, TS 38.331 §6.3.2, issue #681).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceivedLogicalChannelConfig {
    /// `priority`, 1 (highest) to 16.
    pub priority: u8,
    /// `prioritisedBitRate` in kBps; `None` is `infinity`.
    pub prioritised_bit_rate_kbps: Option<u32>,
    /// `bucketSizeDuration` in milliseconds.
    pub bucket_size_duration_ms: u16,
    /// `logicalChannelGroup`, when configured.
    pub logical_channel_group: Option<u8>,
}

/// A received `mac-LogicalChannelConfig` (issue #681). `Ok(None)` without
/// `ul-SpecificParameters`, which a DRB's logical channel with uplink has
/// (`Cond UL`). Refused: a spare `bucketSizeDuration`.
pub fn received_logical_channel_config(
    config: &LogicalChannelConfig,
) -> Result<Option<ReceivedLogicalChannelConfig>, RrcReconfigurationError> {
    let Some(ul) = config.ul_specific_parameters.as_ref() else {
        return Ok(None);
    };
    let prioritised_bit_rate_kbps = if ul.prioritised_bit_rate.0
        == LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate::INFINITY
    {
        None
    } else {
        Some(code_point(
            PRIORITISED_BIT_RATE_KBPS,
            ul.prioritised_bit_rate.0,
            "prioritisedBitRate",
        )?)
    };
    Ok(Some(ReceivedLogicalChannelConfig {
        priority: ul.priority.0,
        prioritised_bit_rate_kbps,
        bucket_size_duration_ms: code_point(
            BUCKET_SIZE_DURATION_MS,
            ul.bucket_size_duration.0,
            "bucketSizeDuration",
        )?,
        logical_channel_group: ul.logical_channel_group.as_ref().map(|g| g.0),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tables are positional, so a dropped or transposed entry shifts every
    /// later value onto its neighbour's code point. Checked against the constants
    /// the ASN.1 compiler generated from the enumeration's own identifiers, which
    /// is a derivation independent of the tables: the first, the last, and the one
    /// the default uses.
    #[test]
    fn the_enumeration_tables_agree_with_the_generated_identifiers() {
        let discard = |ms| enumerated(DISCARD_TIMER_MS, ms, "discardTimer").expect("a value");
        assert_eq!(discard(10), PDCP_ConfigDrbDiscardTimer::MS10);
        assert_eq!(discard(500), PDCP_ConfigDrbDiscardTimer::MS500);
        assert_eq!(discard(1500), PDCP_ConfigDrbDiscardTimer::MS1500);
        assert_eq!(
            DISCARD_TIMER_MS.len(),
            usize::from(PDCP_ConfigDrbDiscardTimer::INFINITY),
            "infinity is the value after the last duration"
        );

        let reordering = |ms| enumerated(T_REORDERING_MS, ms, "t-Reordering").expect("a value");
        assert_eq!(reordering(0), PDCP_ConfigT_Reordering::MS0);
        assert_eq!(reordering(1000), PDCP_ConfigT_Reordering::MS1000);
        assert_eq!(reordering(3000), PDCP_ConfigT_Reordering::MS3000);
        assert_eq!(
            T_REORDERING_MS.len(),
            usize::from(PDCP_ConfigT_Reordering::SPARE28),
            "the spares start after ms3000"
        );
    }

    /// The default entity, on the wire: the configuration a `drb-pdcp` build
    /// creates both ends' PDCP entities with (`PdcpConfig::default()`, in the
    /// gNB's and the UE's RLS tasks) is what the message states, field by field.
    /// Without `drb-pdcp` (the default build), neither end runs PDCP.
    #[test]
    fn the_default_pdcp_entity_is_stated_field_by_field_615() {
        let entity = PdcpConfig::default();
        // The defaults this test was written against. If they move, the wire values
        // below must move with them -- which `drb_pdcp_config` does by itself; this
        // pins that the test still says what it means.
        assert_eq!(entity.sn_size, PdcpSnSize::Sn12);
        assert_eq!(entity.discard_timer_ms, Some(500));
        assert_eq!(entity.t_reordering_ms, Some(1000));

        let config =
            drb_pdcp_config(&entity, DrbIntegrityProtection::Disabled).expect("signallable");
        let drb = config.drb.as_ref().expect("Cond DRB: present at DRB setup");
        assert_eq!(
            drb.discard_timer,
            Some(PDCP_ConfigDrbDiscardTimer(
                PDCP_ConfigDrbDiscardTimer::MS500
            ))
        );
        assert_eq!(
            drb.pdcp_sn_size_ul,
            Some(PDCP_ConfigDrbPdcp_SN_SizeUL(
                PDCP_ConfigDrbPdcp_SN_SizeUL::LEN12BITS
            ))
        );
        assert_eq!(
            drb.pdcp_sn_size_dl,
            Some(PDCP_ConfigDrbPdcp_SN_SizeDL(
                PDCP_ConfigDrbPdcp_SN_SizeDL::LEN12BITS
            ))
        );
        assert!(matches!(
            drb.header_compression,
            PDCP_ConfigDrbHeaderCompression::NotUsed(_)
        ));
        assert_eq!(drb.integrity_protection, None);
        assert_eq!(drb.status_report_required, None);
        assert_eq!(drb.out_of_order_delivery, None);
        assert_eq!(
            config.t_reordering,
            Some(PDCP_ConfigT_Reordering(PDCP_ConfigT_Reordering::MS1000)),
            "absent would tell the UE infinity, which is not what the entity runs"
        );
        assert!(config.more_than_one_rlc.is_none());

        let protected =
            drb_pdcp_config(&entity, DrbIntegrityProtection::Enabled).expect("signallable");
        let protected_drb = protected.drb.expect("present");
        assert_eq!(
            protected_drb.integrity_protection,
            Some(PDCP_ConfigDrbIntegrityProtection(
                PDCP_ConfigDrbIntegrityProtection::ENABLED
            ))
        );
        assert_eq!(
            PDCP_ConfigDrb {
                integrity_protection: None,
                ..protected_drb
            },
            *drb,
            "integrity protection changes that IE and nothing else"
        );
    }

    /// The other values the entity can take reach the wire too, and the ones
    /// TS 38.331 has no code point for are refused rather than rounded.
    #[test]
    fn every_entity_value_is_signalled_or_refused_615() {
        let with = |sn_size, discard_timer_ms, t_reordering_ms| PdcpConfig {
            sn_size,
            discard_timer_ms,
            t_reordering_ms,
            sn_gap_report: false,
        };

        let long = drb_pdcp_config(
            &with(PdcpSnSize::Sn18, None, None),
            DrbIntegrityProtection::Disabled,
        )
        .expect("signallable");
        let drb = long.drb.expect("present");
        assert_eq!(
            drb.discard_timer,
            Some(PDCP_ConfigDrbDiscardTimer(
                PDCP_ConfigDrbDiscardTimer::INFINITY
            )),
            "no discard timer is `infinity`, not an absent field"
        );
        assert_eq!(
            drb.pdcp_sn_size_ul,
            Some(PDCP_ConfigDrbPdcp_SN_SizeUL(
                PDCP_ConfigDrbPdcp_SN_SizeUL::LEN18BITS
            ))
        );
        assert_eq!(
            drb.pdcp_sn_size_dl,
            Some(PDCP_ConfigDrbPdcp_SN_SizeDL(
                PDCP_ConfigDrbPdcp_SN_SizeDL::LEN18BITS
            ))
        );
        assert_eq!(
            long.t_reordering, None,
            "no reordering timer is what an absent t-Reordering means (Need S)"
        );

        for (entity, field) in [
            (
                with(PdcpSnSize::Sn12, Some(499), Some(1000)),
                "discardTimer",
            ),
            (with(PdcpSnSize::Sn12, Some(500), Some(3)), "t-Reordering"),
            (
                with(PdcpSnSize::Sn12, Some(5000), Some(1000)),
                "discardTimer",
            ),
        ] {
            match drb_pdcp_config(&entity, DrbIntegrityProtection::Disabled) {
                Err(RrcReconfigurationError::InvalidFieldValue(reason)) => assert!(
                    reason.starts_with(field),
                    "{entity:?}: the error must name {field}, not {reason:?}"
                ),
                other => panic!("{entity:?}: must be refused, got {other:?}"),
            }
        }
    }

    /// The RLC timer enumerations, like the PDCP tables above, checked against the
    /// generated identifiers: first, last, and the values the entity uses.
    #[test]
    fn the_rlc_timer_enumerations_agree_with_the_generated_identifiers() {
        let at = |values: Vec<u64>, ms| enumerated(values, ms, "timer").expect("a value");
        let reassembly: Vec<u64> = t_reassembly_ms().collect();
        assert_eq!(at(reassembly.clone(), 0), T_Reassembly::MS0);
        assert_eq!(at(reassembly.clone(), 50), T_Reassembly::MS50);
        assert_eq!(at(reassembly.clone(), 100), T_Reassembly::MS100);
        assert_eq!(at(reassembly.clone(), 110), T_Reassembly::MS110);
        assert_eq!(at(reassembly.clone(), 200), T_Reassembly::MS200);
        assert_eq!(reassembly.len(), usize::from(T_Reassembly::SPARE1));

        let poll: Vec<u64> = t_poll_retransmit_ms().collect();
        assert_eq!(at(poll.clone(), 5), T_PollRetransmit::MS5);
        assert_eq!(at(poll.clone(), 45), T_PollRetransmit::MS45);
        assert_eq!(at(poll.clone(), 250), T_PollRetransmit::MS250);
        assert_eq!(at(poll.clone(), 4000), T_PollRetransmit::MS4000);
        assert_eq!(at(poll.clone(), 1), T_PollRetransmit::MS1_V1610);
        assert_eq!(at(poll.clone(), 4), T_PollRetransmit::MS4_V1610);
        assert_eq!(poll.len(), usize::from(T_PollRetransmit::SPARE1));

        let prohibit: Vec<u64> = t_status_prohibit_ms().collect();
        assert_eq!(at(prohibit.clone(), 0), T_StatusProhibit::MS0);
        assert_eq!(at(prohibit.clone(), 10), T_StatusProhibit::MS10);
        assert_eq!(at(prohibit.clone(), 250), T_StatusProhibit::MS250);
        assert_eq!(at(prohibit.clone(), 2400), T_StatusProhibit::MS2400);
        assert_eq!(prohibit.len(), usize::from(T_StatusProhibit::SPARE2));
    }

    /// The gNB's RLC entity, on the wire, in each mode (issue #616): the SN length
    /// it is created with and the `nextgsim_rlc` timer defaults.
    #[test]
    fn the_rlc_entity_is_stated_field_by_field_616() {
        // The entity this test was written against.
        assert_eq!(DRB_RLC_SN_SIZE, SnSize::Sn12);
        assert_eq!(DEFAULT_T_REASSEMBLY, Duration::from_millis(50));
        assert_eq!(DEFAULT_T_POLL_RETRANSMIT, Duration::from_millis(45));
        assert_eq!(DEFAULT_T_STATUS_PROHIBIT, Duration::from_millis(10));

        match drb_rlc_config(DrbRlcMode::Unacknowledged).expect("signallable") {
            RLC_Config::Um_Bi_Directional(um) => {
                assert_eq!(
                    um.ul_um_rlc.sn_field_length,
                    Some(SN_FieldLengthUM(SN_FieldLengthUM::SIZE12))
                );
                assert_eq!(
                    um.dl_um_rlc.sn_field_length,
                    Some(SN_FieldLengthUM(SN_FieldLengthUM::SIZE12))
                );
                assert_eq!(um.dl_um_rlc.t_reassembly, T_Reassembly(T_Reassembly::MS50));
            }
            other => panic!("a UM DRB must be um-Bi-Directional, not {other:?}"),
        }

        match drb_rlc_config(DrbRlcMode::Acknowledged).expect("signallable") {
            RLC_Config::Am(am) => {
                assert_eq!(
                    am.ul_am_rlc.sn_field_length,
                    Some(SN_FieldLengthAM(SN_FieldLengthAM::SIZE12))
                );
                assert_eq!(
                    am.ul_am_rlc.t_poll_retransmit,
                    T_PollRetransmit(T_PollRetransmit::MS45)
                );
                assert_eq!(am.ul_am_rlc.poll_pdu, PollPDU(PollPDU::P4));
                assert_eq!(am.ul_am_rlc.poll_byte, PollByte(PollByte::K_B1));
                assert_eq!(
                    am.ul_am_rlc.max_retx_threshold,
                    UL_AM_RLCMaxRetxThreshold(UL_AM_RLCMaxRetxThreshold::T32)
                );
                assert_eq!(
                    am.dl_am_rlc.sn_field_length,
                    Some(SN_FieldLengthAM(SN_FieldLengthAM::SIZE12))
                );
                assert_eq!(am.dl_am_rlc.t_reassembly, T_Reassembly(T_Reassembly::MS50));
                assert_eq!(
                    am.dl_am_rlc.t_status_prohibit,
                    T_StatusProhibit(T_StatusProhibit::MS10)
                );
            }
            other => panic!("an AM DRB must be am, not {other:?}"),
        }

        assert_eq!(
            RlcMode::from(DrbRlcMode::default()),
            RlcMode::UnacknowledgedMode,
            "UM is the default, as for an unlisted PDU session"
        );
        assert_eq!(
            RlcMode::from(DrbRlcMode::Acknowledged),
            RlcMode::AcknowledgedMode
        );
    }

    /// Other entity parameters reach the wire, and the ones TS 38.331 or
    /// TS 38.322 cannot carry are refused rather than rounded.
    #[test]
    fn every_rlc_entity_value_is_signalled_or_refused_616() {
        let ms = Duration::from_millis;
        match rlc_config(
            DrbRlcMode::Acknowledged,
            SnSize::Sn18,
            ms(200),
            ms(4000),
            ms(2400),
        )
        .expect("signallable")
        {
            RLC_Config::Am(am) => {
                assert_eq!(
                    am.ul_am_rlc.sn_field_length,
                    Some(SN_FieldLengthAM(SN_FieldLengthAM::SIZE18))
                );
                assert_eq!(am.dl_am_rlc.t_reassembly, T_Reassembly(T_Reassembly::MS200));
                assert_eq!(
                    am.ul_am_rlc.t_poll_retransmit,
                    T_PollRetransmit(T_PollRetransmit::MS4000)
                );
                assert_eq!(
                    am.dl_am_rlc.t_status_prohibit,
                    T_StatusProhibit(T_StatusProhibit::MS2400)
                );
            }
            other => panic!("expected am, got {other:?}"),
        }
        match rlc_config(DrbRlcMode::Unacknowledged, SnSize::Sn6, ms(0), ms(1), ms(1))
            .expect("signallable: UM states neither AM timer")
        {
            RLC_Config::Um_Bi_Directional(um) => assert_eq!(
                um.ul_um_rlc.sn_field_length,
                Some(SN_FieldLengthUM(SN_FieldLengthUM::SIZE6))
            ),
            other => panic!("expected um-Bi-Directional, got {other:?}"),
        }

        let refused = [
            (
                rlc_config(
                    DrbRlcMode::Unacknowledged,
                    SnSize::Sn18,
                    ms(50),
                    ms(45),
                    ms(10),
                ),
                "an 18-bit SN",
            ),
            (
                rlc_config(
                    DrbRlcMode::Acknowledged,
                    SnSize::Sn6,
                    ms(50),
                    ms(45),
                    ms(10),
                ),
                "a 6-bit SN",
            ),
            (
                rlc_config(
                    DrbRlcMode::Unacknowledged,
                    SnSize::Sn12,
                    ms(51),
                    ms(45),
                    ms(10),
                ),
                "t-Reassembly",
            ),
            (
                rlc_config(
                    DrbRlcMode::Acknowledged,
                    SnSize::Sn12,
                    ms(50),
                    ms(47),
                    ms(10),
                ),
                "t-PollRetransmit",
            ),
            (
                rlc_config(
                    DrbRlcMode::Acknowledged,
                    SnSize::Sn12,
                    ms(50),
                    ms(45),
                    ms(3),
                ),
                "t-StatusProhibit",
            ),
            (
                rlc_config(
                    DrbRlcMode::Unacknowledged,
                    SnSize::Sn12,
                    Duration::from_micros(50_500),
                    ms(45),
                    ms(10),
                ),
                "t-Reassembly",
            ),
        ];
        for (result, field) in refused {
            match result {
                Err(RrcReconfigurationError::InvalidFieldValue(reason)) => assert!(
                    reason.starts_with(field),
                    "the error must name {field}, not {reason:?}"
                ),
                other => panic!("{field}: must be refused, got {other:?}"),
            }
        }
    }

    /// The logical channel configuration, field by field: every field the `UL`
    /// condition makes mandatory, and nothing that would restrict which grants the
    /// channel may use.
    #[test]
    fn the_logical_channel_config_carries_its_mandatory_fields_616() {
        let config = drb_logical_channel_config();
        let ul = config
            .ul_specific_parameters
            .expect("Cond UL: mandatory for a DRB logical channel with uplink");
        assert_eq!(ul.priority.0, 13);
        assert_eq!(
            ul.prioritised_bit_rate.0,
            LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate::K_BPS8
        );
        assert_eq!(
            ul.bucket_size_duration.0,
            LogicalChannelConfigUl_SpecificParametersBucketSizeDuration::MS100
        );
        assert_eq!(ul.logical_channel_group.map(|g| g.0), Some(3));
        assert!(!ul.logical_channel_sr_mask.0);
        assert!(!ul.logical_channel_sr_delay_timer_applied.0);
        assert!(ul.scheduling_request_id.is_none());
        assert!(ul.allowed_serving_cells.is_none());
        assert!(ul.allowed_scs_list.is_none());
        assert!(ul.max_pusch_duration.is_none());
        assert!(ul.configured_grant_type1_allowed.is_none());
    }

    // ── Received configuration (issue #681) ───────────────────────────────

    /// What the gNB states, the UE reads back as the same entity: the RLC
    /// configuration for both modes (`RlcAmConfig::default()` is the entity
    /// defaults the builder states), and the PDCP configuration for the default
    /// entity and for one with every field changed.
    #[test]
    fn a_received_configuration_is_the_one_the_gnb_stated_681() {
        for (mode, expected) in [
            (DrbRlcMode::Acknowledged, DrbRlcMode::Acknowledged),
            (DrbRlcMode::Unacknowledged, DrbRlcMode::Unacknowledged),
        ] {
            let received =
                received_rlc_config(&drb_rlc_config(mode).expect("stated")).expect("received");
            assert_eq!(
                received,
                ReceivedRlcConfig {
                    mode: expected,
                    sn_size: Some(DRB_RLC_SN_SIZE),
                    parameters: RlcAmConfig::default(),
                },
                "{mode:?}"
            );
        }

        // No t-Reordering: the field is left out, which the UE reads as infinity.
        // sn-GapReport on (#614): the default entity's absent field, applied to
        // this base, turns it off again (Need R).
        let other = PdcpConfig {
            sn_size: PdcpSnSize::Sn18,
            discard_timer_ms: None,
            t_reordering_ms: None,
            sn_gap_report: true,
        };
        for entity in [PdcpConfig::default(), other] {
            let stated = drb_pdcp_config(&entity, DrbIntegrityProtection::Enabled).expect("stated");
            let received = received_pdcp_config(&stated)
                .expect("received")
                .expect("a DRB part");
            // Applied to a base that differs in every field, so each one is read.
            let base = if entity == other {
                PdcpConfig::default()
            } else {
                other
            };
            assert_eq!(received.apply_to(base), entity);
        }

        assert_eq!(
            received_logical_channel_config(&drb_logical_channel_config()).expect("received"),
            Some(ReceivedLogicalChannelConfig {
                priority: 13,
                prioritised_bit_rate_kbps: Some(8),
                bucket_size_duration_ms: 100,
                logical_channel_group: Some(3),
            })
        );
    }

    /// `sn-GapReport-r18` sits in an extension addition group of `PDCP-Config`
    /// (nextgsim #614): it survives UPER encoding both ways, and a default
    /// entity's `PDCP-Config` has no extension additions at all, so it encodes
    /// as it did before the field existed.
    #[test]
    fn sn_gap_report_survives_the_wire_and_is_absent_by_default_614() {
        use asn1_codecs::uper::UperCodec;
        use asn1_codecs::PerCodecData;

        let with = PdcpConfig {
            sn_gap_report: true,
            ..PdcpConfig::default()
        };
        let mut first_octets = Vec::new();
        for entity in [PdcpConfig::default(), with] {
            let stated =
                drb_pdcp_config(&entity, DrbIntegrityProtection::Disabled).expect("stated");
            assert_eq!(
                stated.extensions.sn_gap_report_r18.is_some(),
                entity.sn_gap_report
            );
            let mut data = PerCodecData::new_uper();
            stated.uper_encode(&mut data).expect("encodes");
            let bytes = data.into_bytes();
            first_octets.push(bytes[0]);
            let decoded = PDCP_Config::uper_decode(&mut PerCodecData::from_slice_uper(&bytes))
                .expect("decodes");
            assert_eq!(decoded, stated);
            let received = received_pdcp_config(&decoded)
                .expect("received")
                .expect("a DRB part");
            assert_eq!(received.sn_gap_report, entity.sn_gap_report);
            assert_eq!(received.apply_to(PdcpConfig::default()), entity);
        }
        // X.691 §19.1: the extension bit leads an extensible SEQUENCE.
        assert_eq!(first_octets[0] & 0x80, 0, "default: no extension additions");
        assert_eq!(
            first_octets[1] & 0x80,
            0x80,
            "sn-GapReport: additions present"
        );
    }

    /// The receive tables are positional too: checked against the generated
    /// identifiers at their first, last and named entries.
    #[test]
    fn the_receive_tables_agree_with_the_generated_identifiers_681() {
        let pdu = |i| code_point(POLL_PDU, i, "pollPDU").expect("a value");
        assert_eq!(pdu(PollPDU::P4), 4);
        assert_eq!(pdu(PollPDU::P6144), 6144);
        assert_eq!(pdu(PollPDU::P65536), 65536);
        assert_eq!(POLL_PDU.len(), usize::from(PollPDU::INFINITY));

        let byte = |i| code_point(POLL_BYTE_KB, i, "pollByte").expect("a value");
        assert_eq!(byte(PollByte::K_B1), 1);
        assert_eq!(byte(PollByte::K_B25), 25);
        assert_eq!(byte(PollByte::K_B7500), 7500);
        assert_eq!(byte(PollByte::M_B8), 8000);
        assert_eq!(byte(PollByte::M_B40), 40000);
        assert_eq!(POLL_BYTE_KB.len(), usize::from(PollByte::INFINITY));

        let retx = |i| code_point(MAX_RETX_THRESHOLD, i, "maxRetxThreshold").expect("a value");
        assert_eq!(retx(UL_AM_RLCMaxRetxThreshold::T1), 1);
        assert_eq!(retx(UL_AM_RLCMaxRetxThreshold::T6), 6);
        assert_eq!(retx(UL_AM_RLCMaxRetxThreshold::T32), 32);

        type Pbr = LogicalChannelConfigUl_SpecificParametersPrioritisedBitRate;
        let pbr = |i| code_point(PRIORITISED_BIT_RATE_KBPS, i, "pbr").expect("a value");
        assert_eq!(pbr(Pbr::K_BPS0), 0);
        assert_eq!(pbr(Pbr::K_BPS65536), 65536);
        assert_eq!(PRIORITISED_BIT_RATE_KBPS.len(), usize::from(Pbr::INFINITY));

        type Bsd = LogicalChannelConfigUl_SpecificParametersBucketSizeDuration;
        let bsd = |i| code_point(BUCKET_SIZE_DURATION_MS, i, "bsd").expect("a value");
        assert_eq!(bsd(Bsd::MS5), 5);
        assert_eq!(bsd(Bsd::MS1000), 1000);
        assert_eq!(BUCKET_SIZE_DURATION_MS.len(), usize::from(Bsd::SPARE7));

        let reassembly = |i| received_ms(t_reassembly_ms(), i, "t").expect("a value");
        assert_eq!(reassembly(T_Reassembly::MS0), Duration::ZERO);
        assert_eq!(reassembly(T_Reassembly::MS200), Duration::from_millis(200));
        let poll = |i| received_ms(t_poll_retransmit_ms(), i, "t").expect("a value");
        assert_eq!(poll(T_PollRetransmit::MS5), Duration::from_millis(5));
        assert_eq!(poll(T_PollRetransmit::MS4000), Duration::from_millis(4000));
        let prohibit = |i| received_ms(t_status_prohibit_ms(), i, "t").expect("a value");
        assert_eq!(
            prohibit(T_StatusProhibit::MS2400),
            Duration::from_millis(2400)
        );
    }

    /// A received configuration this UE cannot run, or a spare code point, is
    /// refused with the field named, and never rounded to a neighbour.
    #[test]
    fn a_received_configuration_it_cannot_run_is_refused_681() {
        let refused = |r: Result<ReceivedRlcConfig, RrcReconfigurationError>, what: &str| {
            assert!(
                matches!(r, Err(RrcReconfigurationError::InvalidFieldValue(_))),
                "{what}: {r:?}"
            );
        };
        let am = || match drb_rlc_config(DrbRlcMode::Acknowledged).expect("stated") {
            RLC_Config::Am(am) => am,
            other => panic!("{other:?}"),
        };
        let mut c = am();
        c.ul_am_rlc.sn_field_length = Some(SN_FieldLengthAM(SN_FieldLengthAM::SIZE18));
        refused(
            received_rlc_config(&RLC_Config::Am(c)),
            "UL and DL SN differ",
        );
        let mut c = am();
        c.dl_am_rlc.t_reassembly = T_Reassembly(T_Reassembly::SPARE1);
        refused(
            received_rlc_config(&RLC_Config::Am(c)),
            "spare t-Reassembly",
        );
        let mut c = am();
        c.ul_am_rlc.poll_pdu = PollPDU(PollPDU::SPARE1);
        refused(received_rlc_config(&RLC_Config::Am(c)), "spare pollPDU");
        let mut c = am();
        c.ul_am_rlc.poll_byte = PollByte(PollByte::SPARE1);
        refused(received_rlc_config(&RLC_Config::Am(c)), "spare pollByte");
        let mut c = am();
        c.ul_am_rlc.poll_pdu = PollPDU(PollPDU::INFINITY);
        c.ul_am_rlc.poll_byte = PollByte(PollByte::INFINITY);
        let received = received_rlc_config(&RLC_Config::Am(c)).expect("infinity is a value");
        assert_eq!(
            (received.parameters.poll_pdu, received.parameters.poll_byte),
            (None, None),
            "infinity is no counter"
        );
        refused(
            received_rlc_config(&RLC_Config::Um_Uni_Directional_UL(
                crate::codec::generated::RLC_Config_um_Uni_Directional_UL {
                    ul_um_rlc: UL_UM_RLC {
                        sn_field_length: Some(SN_FieldLengthUM(SN_FieldLengthUM::SIZE12)),
                    },
                },
            )),
            "unidirectional UM",
        );

        let mut pdcp = drb_pdcp_config(&PdcpConfig::default(), DrbIntegrityProtection::Disabled)
            .expect("stated");
        let drb = pdcp.drb.as_mut().expect("a DRB part");
        drb.pdcp_sn_size_dl = Some(PDCP_ConfigDrbPdcp_SN_SizeDL(
            PDCP_ConfigDrbPdcp_SN_SizeDL::LEN18BITS,
        ));
        assert!(matches!(
            received_pdcp_config(&pdcp),
            Err(RrcReconfigurationError::InvalidFieldValue(_))
        ));
        pdcp.drb = None;
        assert_eq!(received_pdcp_config(&pdcp).expect("no DRB part"), None);
    }
}
