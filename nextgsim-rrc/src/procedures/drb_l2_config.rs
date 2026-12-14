//! The layer-2 configuration a DRB-setup `RRCReconfiguration` states for the new
//! bearer (TS 38.331 §5.3.5.6.5, §6.3.2).
//!
//! # Why the fields are sent
//!
//! TS 38.331 makes these fields mandatory when a DRB is set up, so a UE built to
//! the specification establishes its entities from them. Leaving them out is not
//! "use your defaults": the behaviour of a UE that receives a DCCH message without
//! a mandatory field "is unspecified" (§10.4 NOTE 3). Inside this simulator nothing
//! showed it, because the gNB and the UE both create their entities from the same
//! compiled-in defaults and the UE does not read these fields (issue #615).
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

use nextgsim_pdcp::{PdcpConfig, PdcpSnSize};

use crate::codec::generated::{
    PDCP_Config, PDCP_ConfigDrb, PDCP_ConfigDrbDiscardTimer, PDCP_ConfigDrbHeaderCompression,
    PDCP_ConfigDrbHeaderCompression_notUsed, PDCP_ConfigDrbIntegrityProtection,
    PDCP_ConfigDrbPdcp_SN_SizeDL, PDCP_ConfigDrbPdcp_SN_SizeUL, PDCP_ConfigT_Reordering,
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

/// The enumerated value of `ms` in `table`, or an error naming the field.
fn enumerated(table: &[u64], ms: u64, field: &str) -> Result<u8, RrcReconfigurationError> {
    table
        .iter()
        .position(|&v| v == ms)
        .and_then(|index| u8::try_from(index).ok())
        .ok_or_else(|| {
            RrcReconfigurationError::InvalidFieldValue(format!(
                "{field} {ms} ms is not a value TS 38.331 can signal (one of {table:?} ms)"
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
        Some(ms) => enumerated(&DISCARD_TIMER_MS, ms, "discardTimer")?,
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
        .map(|ms| enumerated(&T_REORDERING_MS, ms, "t-Reordering"))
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
        let discard = |ms| enumerated(&DISCARD_TIMER_MS, ms, "discardTimer").expect("a value");
        assert_eq!(discard(10), PDCP_ConfigDrbDiscardTimer::MS10);
        assert_eq!(discard(500), PDCP_ConfigDrbDiscardTimer::MS500);
        assert_eq!(discard(1500), PDCP_ConfigDrbDiscardTimer::MS1500);
        assert_eq!(
            DISCARD_TIMER_MS.len(),
            usize::from(PDCP_ConfigDrbDiscardTimer::INFINITY),
            "infinity is the value after the last duration"
        );

        let reordering = |ms| enumerated(&T_REORDERING_MS, ms, "t-Reordering").expect("a value");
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
}
