//! Counter check (TS 38.331 §5.3.6, TS 33.501 §6.13, #938).
//!
//! The gNB sends the 25 most significant bits of the COUNTs of each DRB. The UE answers
//! with the full COUNTs of each DRB for which they differ from its own. A difference
//! that packet loss does not explain is a sign of packets an attacker put in.

use crate::codec::generated::*;
use crate::codec::{decode_rrc, encode_rrc, RrcCodecError};

/// The bits of a COUNT that a CounterCheck leaves out.
const COUNT_LSB_BITS: u32 = 7;

/// The COUNTs of the last packet sent and received on one DRB; 0 for a direction that
/// has carried none (TS 38.331 §5.3.6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CountInfo {
    /// `drb-Identity`
    pub drb_id: u8,
    /// COUNT of the uplink
    pub uplink: u32,
    /// COUNT of the downlink
    pub downlink: u32,
}

/// One entry of a CounterCheck: the 25 most significant bits of the COUNTs of a DRB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CountMsb {
    /// `drb-Identity`
    pub drb_id: u8,
    /// `countMSB-Uplink`
    pub uplink: u32,
    /// `countMSB-Downlink`
    pub downlink: u32,
}

impl CountInfo {
    /// The part that a CounterCheck carries.
    pub fn msb(&self) -> CountMsb {
        CountMsb {
            drb_id: self.drb_id,
            uplink: self.uplink >> COUNT_LSB_BITS,
            downlink: self.downlink >> COUNT_LSB_BITS,
        }
    }
}

impl CountMsb {
    /// What a UE answers for a DRB it does not have: these bits, and zeros after them.
    pub fn with_zero_lsb(&self) -> CountInfo {
        CountInfo {
            drb_id: self.drb_id,
            uplink: self.uplink << COUNT_LSB_BITS,
            downlink: self.downlink << COUNT_LSB_BITS,
        }
    }
}

/// A CounterCheck.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterCheckData {
    /// `rrc-TransactionIdentifier`
    pub rrc_transaction_id: u8,
    /// `drb-CountMSB-InfoList`
    pub drbs: Vec<CountMsb>,
}

/// A CounterCheckResponse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterCheckResponseData {
    /// `rrc-TransactionIdentifier` of the CounterCheck
    pub rrc_transaction_id: u8,
    /// `drb-CountInfoList`; empty when all COUNTs agree
    pub drbs: Vec<CountInfo>,
}

impl CounterCheckData {
    /// The answer of a UE that has the DRBs `established` (TS 38.331 §5.3.6.3). `counts`
    /// holds the COUNTs it knows; a DRB without any has COUNT 0.
    pub fn answer(&self, established: &[u8], counts: &[CountInfo]) -> CounterCheckResponseData {
        let mut drbs = Vec::new();
        for &drb_id in established {
            let own = counts
                .iter()
                .copied()
                .find(|c| c.drb_id == drb_id)
                .unwrap_or(CountInfo {
                    drb_id,
                    uplink: 0,
                    downlink: 0,
                });
            let asked = self.drbs.iter().find(|asked| asked.drb_id == drb_id);
            if asked != Some(&own.msb()) {
                drbs.push(own);
            }
        }
        let not_here = |asked: &&CountMsb| !established.contains(&asked.drb_id);
        drbs.extend(
            self.drbs
                .iter()
                .filter(not_here)
                .map(CountMsb::with_zero_lsb),
        );
        CounterCheckResponseData {
            rrc_transaction_id: self.rrc_transaction_id,
            drbs,
        }
    }
}

/// Encodes a CounterCheck, which names at least one DRB, as a DL-DCCH-Message.
pub fn encode_counter_check(data: &CounterCheckData) -> Result<Vec<u8>, RrcCodecError> {
    if data.drbs.is_empty() {
        let error = "a CounterCheck names at least one DRB";
        return Err(RrcCodecError::EncodeError(error.to_string()));
    }
    let list = data
        .drbs
        .iter()
        .map(|drb| DRB_CountMSB_Info {
            drb_identity: DRB_Identity(drb.drb_id),
            count_msb_uplink: DRB_CountMSB_InfoCountMSB_Uplink(drb.uplink),
            count_msb_downlink: DRB_CountMSB_InfoCountMSB_Downlink(drb.downlink),
        })
        .collect();
    encode_rrc(&DL_DCCH_Message {
        message: DL_DCCH_MessageType::C1(DL_DCCH_MessageType_c1::CounterCheck(CounterCheck {
            rrc_transaction_identifier: RRC_TransactionIdentifier(data.rrc_transaction_id),
            critical_extensions: CounterCheckCriticalExtensions::CounterCheck(CounterCheck_IEs {
                drb_count_msb_info_list: DRB_CountMSB_InfoList(list),
                late_non_critical_extension: None,
                non_critical_extension: None,
            }),
        })),
    })
}

/// Encodes a CounterCheckResponse as a UL-DCCH-Message.
pub fn encode_counter_check_response(
    data: &CounterCheckResponseData,
) -> Result<Vec<u8>, RrcCodecError> {
    let list = data
        .drbs
        .iter()
        .map(|drb| DRB_CountInfo {
            drb_identity: DRB_Identity(drb.drb_id),
            count_uplink: DRB_CountInfoCount_Uplink(drb.uplink),
            count_downlink: DRB_CountInfoCount_Downlink(drb.downlink),
        })
        .collect();
    let ies = CounterCheckResponse_IEs {
        drb_count_info_list: DRB_CountInfoList(list),
        late_non_critical_extension: None,
        non_critical_extension: None,
    };
    encode_rrc(&UL_DCCH_Message {
        message: UL_DCCH_MessageType::C1(UL_DCCH_MessageType_c1::CounterCheckResponse(
            CounterCheckResponse {
                rrc_transaction_identifier: RRC_TransactionIdentifier(data.rrc_transaction_id),
                critical_extensions: CounterCheckResponseCriticalExtensions::CounterCheckResponse(
                    ies,
                ),
            },
        )),
    })
}

/// Reads a CounterCheck; `None` for `criticalExtensionsFuture`.
pub(crate) fn read_counter_check(msg: &CounterCheck) -> Option<CounterCheckData> {
    let CounterCheckCriticalExtensions::CounterCheck(ies) = &msg.critical_extensions else {
        return None;
    };
    let drbs = &ies.drb_count_msb_info_list.0;
    Some(CounterCheckData {
        rrc_transaction_id: msg.rrc_transaction_identifier.0,
        drbs: drbs
            .iter()
            .map(|drb| CountMsb {
                drb_id: drb.drb_identity.0,
                uplink: drb.count_msb_uplink.0,
                downlink: drb.count_msb_downlink.0,
            })
            .collect(),
    })
}

/// Reads a CounterCheckResponse; `None` for `criticalExtensionsFuture`.
pub(crate) fn read_counter_check_response(
    msg: &CounterCheckResponse,
) -> Option<CounterCheckResponseData> {
    let CounterCheckResponseCriticalExtensions::CounterCheckResponse(ies) =
        &msg.critical_extensions
    else {
        return None;
    };
    let drbs = &ies.drb_count_info_list.0;
    Some(CounterCheckResponseData {
        rrc_transaction_id: msg.rrc_transaction_identifier.0,
        drbs: drbs
            .iter()
            .map(|drb| CountInfo {
                drb_id: drb.drb_identity.0,
                uplink: drb.count_uplink.0,
                downlink: drb.count_downlink.0,
            })
            .collect(),
    })
}

/// Decodes a CounterCheckResponse that must be one.
pub fn decode_counter_check_response(
    bytes: &[u8],
) -> Result<CounterCheckResponseData, RrcCodecError> {
    let msg: UL_DCCH_Message = decode_rrc(bytes)?;
    let response = match &msg.message {
        UL_DCCH_MessageType::C1(UL_DCCH_MessageType_c1::CounterCheckResponse(response)) => {
            read_counter_check_response(response)
        }
        _ => None,
    };
    response.ok_or_else(|| RrcCodecError::DecodeError("not a CounterCheckResponse".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procedures::dcch_dispatch::{
        dispatch_dl_dcch, dispatch_ul_dcch, DlDcchMessage, UlDcchMessage,
    };

    fn count(drb_id: u8, uplink: u32, downlink: u32) -> CountInfo {
        CountInfo {
            drb_id,
            uplink,
            downlink,
        }
    }

    fn check(counts: &[CountInfo]) -> CounterCheckData {
        CounterCheckData {
            rrc_transaction_id: 2,
            drbs: counts.iter().map(CountInfo::msb).collect(),
        }
    }

    /// Both messages come through the dispatchers with the limits of each field.
    #[test]
    fn both_messages_come_through_the_dispatchers_938() {
        let sent = check(&[count(1, 0, u32::MAX), count(32, 128, 127)]);
        assert_eq!(sent.drbs[0].downlink, 33_554_431);
        assert_eq!((sent.drbs[1].uplink, sent.drbs[1].downlink), (1, 0));
        let bytes = encode_counter_check(&sent).expect("encodes");
        assert_eq!(bytes[0] >> 3, 7, "c1 index 7");
        match dispatch_dl_dcch(&bytes).expect("decodes") {
            DlDcchMessage::CounterCheck(got) => assert_eq!(got, sent),
            other => panic!("{other:?}"),
        }
        for drbs in [vec![], vec![count(1, 0, u32::MAX), count(32, 7, 0)]] {
            let sent = CounterCheckResponseData {
                rrc_transaction_id: 3,
                drbs,
            };
            let bytes = encode_counter_check_response(&sent).expect("encodes");
            match dispatch_ul_dcch(&bytes).expect("decodes") {
                UlDcchMessage::CounterCheckResponse(got) => assert_eq!(got, sent),
                other => panic!("{other:?}"),
            }
            assert_eq!(decode_counter_check_response(&bytes).expect("one"), sent);
        }
    }

    /// `drb-CountMSB-InfoList` has 1 to maxDRB entries.
    #[test]
    fn a_counter_check_without_a_drb_is_not_encoded_938() {
        assert!(encode_counter_check(&check(&[])).is_err());
    }

    /// TS 38.331 §5.3.6.3: the UE lists only what differs in the 25 bits.
    #[test]
    fn the_ue_answers_with_the_drbs_that_differ_938() {
        let gnb = check(&[count(1, 1000, 2000), count(2, 300, 300)]);
        // 7 bits of difference are not seen: 1000 and 1023, 2000 and 1920
        let same = [count(1, 1023, 1920), count(2, 300, 300)];
        let answer = gnb.answer(&[1, 2], &same);
        assert_eq!((answer.rrc_transaction_id, answer.drbs), (2, vec![]));

        for other in [count(2, 299 + 128, 300), count(2, 300, 0)] {
            let answer = gnb.answer(&[1, 2], &[same[0], other]);
            assert_eq!(answer.drbs, [other], "one direction is enough");
        }
    }

    /// A DRB that only one side has, and a DRB that has carried nothing.
    #[test]
    fn a_drb_unknown_on_one_side_is_in_the_answer_938() {
        let gnb = check(&[count(1, 0, 0), count(4, 1000, 300)]);
        let answer = gnb.answer(&[1, 2, 3], &[count(3, 5, 6)]);
        assert_eq!(
            answer.drbs,
            [count(2, 0, 0), count(3, 5, 6), count(4, 896, 256)],
            "DRB 1 agrees at 0; 2 and 3 were not asked for; the UE does not have 4"
        );
    }
}
