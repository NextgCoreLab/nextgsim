//! PDU session authentication messages (3GPP TS 24.501 §8.3.4 to §8.3.6): they carry the EAP
//! messages between the UE and a DN-AAA server.
//!
//! The PTI of all three is "No procedure transaction identity assigned" (§6.3.1.2.1).

use bytes::BufMut;

use crate::enums::SmMessageType;
use crate::header::PlainSmHeader;

/// The IEI of the EAP message in the RESULT (table 8.3.6.1.1).
const EAP_MESSAGE: u8 = 0x78;

/// The octets that an EAP message IE can hold (TS 24.501 §9.11.2.2: 7 to 1503 with its IEI
/// and length).
const EAP_LENGTH: std::ops::RangeInclusive<usize> = 4..=1500;

/// Takes a value with a length of two octets from the front of `octets`.
fn take_long<'a>(octets: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (length, rest) = octets.split_first_chunk::<2>()?;
    let (value, rest) = rest.split_at_checked(usize::from(u16::from_be_bytes(*length)))?;
    *octets = rest;
    Some(value)
}

/// The EAP message of a PDU SESSION AUTHENTICATION COMMAND, whose octets after the header are
/// `body`. `None` if this mandatory IE is missing or has a wrong length.
pub fn eap_of_authentication_command(mut body: &[u8]) -> Option<&[u8]> {
    take_long(&mut body).filter(|eap| EAP_LENGTH.contains(&eap.len()))
}

/// The EAP message of a PDU SESSION AUTHENTICATION RESULT, if it has a usable one.
pub fn eap_of_authentication_result(mut body: &[u8]) -> Option<&[u8]> {
    while let Some((iei, rest)) = body.split_first() {
        body = rest;
        match iei {
            // TV of one octet (TS 24.007 §11.2.4)
            0x80.. => {}
            0x70..=0x7F => {
                let value = take_long(&mut body)?;
                if *iei == EAP_MESSAGE {
                    return Some(value).filter(|eap| EAP_LENGTH.contains(&eap.len()));
                }
            }
            _ => {
                let (length, rest) = body.split_first()?;
                body = rest.get(usize::from(*length)..)?;
            }
        }
    }
    None
}

/// A PDU SESSION AUTHENTICATION COMPLETE with `eap`. `None` if the IE cannot hold it.
pub fn authentication_complete(pdu_session_id: u8, eap: &[u8]) -> Option<Vec<u8>> {
    let length = u16::try_from(eap.len())
        .ok()
        .filter(|_| EAP_LENGTH.contains(&eap.len()))?;
    let mut pdu = Vec::with_capacity(6 + eap.len());
    PlainSmHeader::new(
        pdu_session_id,
        0,
        SmMessageType::PduSessionAuthenticationComplete,
    )
    .encode(&mut pdu);
    pdu.put_u16(length);
    pdu.put_slice(eap);
    Some(pdu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_has_one_eap_message_2670() {
        let eap = [1, 7, 0, 5, 1];
        let command = [&[0, 5][..], &eap].concat();
        assert_eq!(eap_of_authentication_command(&command), Some(&eap[..]));
        // Options after it do not matter
        let with_options = [&command[..], &[0x7B, 0, 1, 0x80]].concat();
        assert_eq!(eap_of_authentication_command(&with_options), Some(&eap[..]));
        for wrong in [
            &[][..],
            &[0],
            &[0, 0],
            &[0, 3, 1, 7, 0],
            &[0, 6, 1, 7, 0, 5, 1],
        ] {
            assert_eq!(eap_of_authentication_command(wrong), None, "{wrong:?}");
        }
        let long = |length: usize| {
            let octets = u16::try_from(length).unwrap().to_be_bytes();
            [&octets[..], &vec![1; length]].concat()
        };
        assert!(eap_of_authentication_command(&long(1500)).is_some());
        assert!(eap_of_authentication_command(&long(1501)).is_none());
    }

    #[test]
    fn a_result_can_have_an_eap_message_2670() {
        let success = [3, 7, 0, 4];
        let ie = [0x78, 0, 4, 3, 7, 0, 4];
        assert_eq!(eap_of_authentication_result(&ie), Some(&success[..]));
        let last = [&[0x7B, 0, 1, 0x80, 0x90, 0x25, 1, 0][..], &ie].concat();
        assert_eq!(eap_of_authentication_result(&last), Some(&success[..]));
        for none in [
            &[][..],
            &[0x78],
            &[0x78, 0, 4, 3, 7, 0],
            &[0x78, 0, 3, 3, 7, 0],
            &[0x25, 9, 0],
        ] {
            assert_eq!(eap_of_authentication_result(none), None, "{none:?}");
        }
    }

    #[test]
    fn a_complete_carries_the_answer_2670() {
        let eap = [2, 7, 0, 6, 1, b'a'];
        assert_eq!(
            authentication_complete(5, &eap).unwrap(),
            [0x2E, 5, 0, 0xC6, 0, 6, 2, 7, 0, 6, 1, b'a']
        );
        assert!(authentication_complete(5, &[2; 1500]).is_some());
        assert!(authentication_complete(5, &[2; 1501]).is_none());
        assert!(authentication_complete(5, &[2; 3]).is_none());
    }
}
