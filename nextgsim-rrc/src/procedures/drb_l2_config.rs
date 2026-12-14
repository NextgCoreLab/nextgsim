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
    RlcMode, SnSize, DEFAULT_T_POLL_RETRANSMIT, DEFAULT_T_REASSEMBLY, DEFAULT_T_STATUS_PROHIBIT,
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
    PDCP_ConfigDrbPdcp_SN_SizeDL, PDCP_ConfigDrbPdcp_SN_SizeUL, PDCP_ConfigT_Reordering, PollByte,
    PollPDU, RLC_Config, RLC_Config_am, RLC_Config_um_Bi_Directional, SN_FieldLengthAM,
    SN_FieldLengthUM, T_PollRetransmit, T_Reassembly, T_StatusProhibit, UL_AM_RLCMaxRetxThreshold,
    DL_AM_RLC, DL_UM_RLC, UL_AM_RLC, UL_UM_RLC,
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
        extensions: Default::default(),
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

/// `pollPDU` of an AM DRB: `p4`, the smallest.
///
/// The AM entity (`nextgsim_rlc::RlcEntity`) has no PDU or byte counter: it sets
/// the poll bit on the last PDU of every SDU. TS 38.322 §5.3.3.2 has no setting
/// for that, so the closest is the smallest `pollPDU` and `pollByte`. A 3GPP
/// transmitter configured with them polls after at most four PDUs or 1 kB,
/// and whenever its buffers empty, which for IP packets is about once per SDU.
const DRB_POLL_PDU: u8 = PollPDU::P4;

/// `pollByte` of an AM DRB: `kB1`, the smallest. See [`DRB_POLL_PDU`].
const DRB_POLL_BYTE: u8 = PollByte::K_B1;

/// `maxRetxThreshold` of an AM DRB: `t32`, the largest.
///
/// The AM entity retransmits a NACKed PDU without limit. It never indicates to
/// upper layers "that max retransmission has been reached" (TS 38.322 §5.3.2),
/// which a UE's RRC treats as a radio link failure (TS 38.331 §5.3.10.3), so the
/// closest a threshold can state is the largest one.
const DRB_MAX_RETX_THRESHOLD: u8 = UL_AM_RLCMaxRetxThreshold::T32;

/// The `rlc-Config` of a new DRB logical channel, stating the RLC entity the gNB
/// creates for it (TS 38.331 §6.3.2, issue #616).
///
/// `rlc-Config` is `Cond LCH-Setup`: "mandatory present upon creation of a new
/// logical channel for a DRB". In it, every `sn-FieldLength` is `Cond Reestab`,
/// "mandatory present at RLC bearer setup", so all are sent. The values are the
/// entity's: [`DRB_RLC_SN_SIZE`], and the timer defaults of `nextgsim_rlc`
/// (`t-Reassembly` 50 ms, `t-PollRetransmit` 45 ms, `t-StatusProhibit` 10 ms).
/// `pollPDU`, `pollByte` and `maxRetxThreshold` are what the entity's behaviour
/// comes closest to; see [`DRB_POLL_PDU`] and [`DRB_MAX_RETX_THRESHOLD`].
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
}
