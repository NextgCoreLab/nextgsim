//! SRB2 in the messages that set up or restate radio bearers (nextgsim #937).
//!
//! TS 38.331 §5.3.1.1: SRB2 and the first DRB are set up in the same
//! RRCReconfiguration, once AS security is active. §4.2.2: SRB2 is for the RRC
//! messages that carry NAS messages, and has a lower priority than SRB1.

use crate::codec::generated::*;
use crate::codec::{decode_rrc, encode_rrc};
use crate::procedures::rrc_reconfiguration::{
    encode_rrc_reconfiguration, RrcReconfigurationError, RrcReconfigurationParams,
};

/// `srb-Identity` of SRB2
pub const SRB2_IDENTITY: u8 = 2;

/// Logical channel of SRB2 (TS 38.331 §9.2.1)
pub const SRB2_LCID: u8 = 2;

/// SRB2 for an `srb-ToAddModList`, with the default PDCP configuration.
/// `reestablish_pdcp` belongs in every message that comes with a new key: "Network
/// sets this to true whenever the security key used for this radio bearer changes".
pub fn srb2_to_add_mod(reestablish_pdcp: bool) -> SRB_ToAddMod {
    SRB_ToAddMod {
        extensions: Default::default(),
        srb_identity: SRB_Identity(SRB2_IDENTITY),
        reestablish_pdcp: reestablish_pdcp.then_some(SRB_ToAddModReestablishPDCP(
            SRB_ToAddModReestablishPDCP::TRUE,
        )),
        discard_on_pdcp: None,
        pdcp_config: None,
    }
}

/// The RLC bearer of SRB2, with the default RLC and logical channel configuration.
pub fn srb2_rlc_bearer() -> RLC_BearerConfig {
    RLC_BearerConfig {
        extensions: Default::default(),
        logical_channel_identity: LogicalChannelIdentity(SRB2_LCID),
        served_radio_bearer: Some(RLC_BearerConfigServedRadioBearer::Srb_Identity(
            SRB_Identity(SRB2_IDENTITY),
        )),
        reestablish_rlc: None,
        rlc_config: None,
        mac_logical_channel_config: None,
    }
}

/// What `rbc` says of SRB2: `None` when it does not name it, else whether its PDCP
/// entity is re-established.
pub fn read_srb2(rbc: &RadioBearerConfig) -> Option<bool> {
    rbc.srb_to_add_mod_list
        .iter()
        .flat_map(|list| &list.0)
        .find(|srb| srb.srb_identity.0 == SRB2_IDENTITY)
        .map(|srb| srb.reestablish_pdcp.is_some())
}

/// The RRCReconfiguration `pdu` with SRB2 added to it, for a UE that has no SRB2 yet.
/// `None` when it needs no SRB2: it sets up no DRB with an RLC bearer, or it names SRB2
/// already.
pub fn add_srb2(pdu: &[u8]) -> Result<Option<Vec<u8>>, RrcReconfigurationError> {
    let mut msg: DL_DCCH_Message = decode_rrc(pdu)?;
    let DL_DCCH_MessageType::C1(DL_DCCH_MessageType_c1::RrcReconfiguration(reconfiguration)) =
        &mut msg.message
    else {
        return Ok(None);
    };
    let RRCReconfigurationCriticalExtensions::RrcReconfiguration(ies) =
        &mut reconfiguration.critical_extensions
    else {
        return Ok(None);
    };
    let (Some(rbc), Some(cell_group)) = (
        ies.radio_bearer_config.as_mut(),
        ies.non_critical_extension
            .as_mut()
            .and_then(|ext| ext.master_cell_group.as_mut()),
    ) else {
        return Ok(None);
    };
    let sets_up_a_drb = rbc
        .drb_to_add_mod_list
        .iter()
        .flat_map(|list| &list.0)
        .any(|drb| drb.pdcp_config.is_some());
    if !sets_up_a_drb || read_srb2(rbc).is_some() {
        return Ok(None);
    }
    let mut cgc: CellGroupConfig = decode_rrc(&cell_group.0)?;
    let Some(bearers) = cgc.rlc_bearer_to_add_mod_list.as_mut() else {
        return Ok(None);
    };
    bearers.0.insert(0, srb2_rlc_bearer());
    rbc.srb_to_add_mod_list
        .get_or_insert_with(|| SRB_ToAddModList(Vec::new()))
        .0
        .push(srb2_to_add_mod(false));
    cell_group.0 = encode_rrc(&cgc)?;
    Ok(Some(encode_rrc(&msg)?))
}

/// The first RRCReconfiguration after a re-establishment: it resumes SRB2 and the DRBs
/// `drb_ids` on the new key (TS 38.331 §5.3.7.1, §5.3.5.6.3, §5.3.5.6.5). What the UE
/// has of them otherwise stays.
pub fn encode_bearers_after_reestablishment(
    rrc_transaction_id: u8,
    drb_ids: &[u8],
) -> Result<Vec<u8>, RrcReconfigurationError> {
    let drbs: Vec<DRB_ToAddMod> = drb_ids
        .iter()
        .map(|id| DRB_ToAddMod {
            extensions: Default::default(),
            cn_association: None,
            drb_identity: DRB_Identity(*id),
            reestablish_pdcp: Some(DRB_ToAddModReestablishPDCP(
                DRB_ToAddModReestablishPDCP::TRUE,
            )),
            recover_pdcp: None,
            pdcp_config: None,
        })
        .collect();
    let rbc = RadioBearerConfig {
        extensions: Default::default(),
        srb_to_add_mod_list: Some(SRB_ToAddModList(vec![srb2_to_add_mod(true)])),
        srb3_to_release: None,
        drb_to_add_mod_list: (!drbs.is_empty()).then_some(DRB_ToAddModList(drbs)),
        drb_to_release_list: None,
        security_config: None,
    };
    encode_rrc_reconfiguration(&RrcReconfigurationParams {
        rrc_transaction_id,
        radio_bearer_config: Some(encode_rrc(&rbc)?),
        secondary_cell_group: None,
        master_cell_group: None,
        full_config: false,
        master_key_update: None,
        meas_config: None,
        ntn_config: None,
        sl_config: None,
        sl_l2_relay_ue_config: None,
        sl_l2_remote_ue_config: None,
        dedicated_nas_message_list: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedures::rrc_reconfiguration::{
        build_drb_reconfiguration_params, build_drb_release_reconfiguration_params,
        decode_rrc_reconfiguration, lcid_for_drb, read_drb_specs, DrbIntegrityProtection,
        DrbRlcMode, RrcReconfigurationData,
    };

    fn drb_setup() -> Vec<u8> {
        let mut params = build_drb_reconfiguration_params(
            2,
            5,
            1,
            4,
            &[9],
            true,
            DrbIntegrityProtection::Disabled,
            DrbRlcMode::Unacknowledged,
            None,
        )
        .expect("build");
        params.dedicated_nas_message_list = vec![vec![0x2e, 5, 1, 0xc2]];
        encode_rrc_reconfiguration(&params).expect("encode")
    }

    fn bearers(data: &RrcReconfigurationData) -> RadioBearerConfig {
        decode_rrc(data.radio_bearer_config.as_ref().expect("bearers")).expect("decode")
    }

    /// #937: SRB2 and its logical channel join the DRB, and nothing else changes.
    #[test]
    fn the_first_drb_brings_srb2_937() {
        let plain = drb_setup();
        assert_eq!(
            read_srb2(&bearers(&decode_rrc_reconfiguration(&plain).unwrap())),
            None
        );
        let pdu = add_srb2(&plain).expect("decodes").expect("has a new DRB");
        let data = decode_rrc_reconfiguration(&pdu).expect("decode");
        assert_eq!(data.rrc_transaction_id, 2);
        assert_eq!(
            data.dedicated_nas_message_list,
            vec![vec![0x2e, 5, 1, 0xc2]]
        );
        let rbc = bearers(&data);
        assert_eq!(read_srb2(&rbc), Some(false), "the key is not a new one");
        assert_eq!(read_drb_specs(&rbc, 5).len(), 1);
        let cgc: CellGroupConfig =
            decode_rrc(&data.master_cell_group.expect("a cell group")).expect("decode");
        assert_eq!(lcid_for_drb(&cgc, 1), Some(4));
        let list = cgc.rlc_bearer_to_add_mod_list.expect("RLC bearers").0;
        assert_eq!(list.len(), 2);
        assert_eq!(list[0], srb2_rlc_bearer());
        assert_eq!(list[0].logical_channel_identity.0, 2);
    }

    #[test]
    fn a_message_that_needs_no_srb2_stays_as_it_is_937() {
        let with = add_srb2(&drb_setup()).unwrap().unwrap();
        assert_eq!(add_srb2(&with).unwrap(), None, "it has SRB2 already");
        let release = build_drb_release_reconfiguration_params(0, &[(1, 4)]).unwrap();
        let release = encode_rrc_reconfiguration(&release).unwrap();
        assert_eq!(add_srb2(&release).unwrap(), None, "no DRB is set up");
        assert!(add_srb2(&[]).is_err());
    }

    /// TS 38.331 §5.3.7.1: SRB2 and the DRBs come back with new PDCP entities.
    #[test]
    fn the_message_after_a_reestablishment_resumes_srb2_and_the_drbs_937() {
        let pdu = encode_bearers_after_reestablishment(3, &[1, 6]).expect("encode");
        let data = decode_rrc_reconfiguration(&pdu).expect("decode");
        assert_eq!(data.rrc_transaction_id, 3);
        assert!(!data.full_config);
        let rbc = bearers(&data);
        assert_eq!(read_srb2(&rbc), Some(true));
        let drbs = rbc.drb_to_add_mod_list.expect("DRBs").0;
        let ids: Vec<u8> = drbs.iter().map(|d| d.drb_identity.0).collect();
        assert_eq!(ids, [1, 6]);
        assert!(drbs
            .iter()
            .all(|d| d.reestablish_pdcp.is_some() && d.pdcp_config.is_none()));

        let none = encode_bearers_after_reestablishment(0, &[]).expect("encode");
        let rbc = bearers(&decode_rrc_reconfiguration(&none).unwrap());
        assert!(rbc.drb_to_add_mod_list.is_none());
    }
}
