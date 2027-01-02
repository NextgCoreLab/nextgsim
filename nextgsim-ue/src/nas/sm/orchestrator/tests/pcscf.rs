//! The addresses of the P-CSCF (nextgcore#3866): a UE with IMS asks for them with each IP session,
//! and gives on what the network sends.

use super::*;

/// What a session did: the octets of the request, the outputs of the accept but the QoS rules,
/// and whether the session is active.
fn established(
    ims: bool,
    session_type: PduSessionTypeValue,
    options: Option<Vec<u8>>,
) -> (Vec<u8>, Vec<SmOutput>, bool) {
    let mut orch = new_orch();
    orch.set_ims(ims);
    let request = orch.start_establishment(SmSessionParams {
        session_type,
        ..test_params()
    });
    let (psi, pti) = one_request(&request);
    let request = first_sent_pdu(&request).to_vec();
    let mut accept = PduSessionEstablishmentAccept::new(
        psi,
        pti,
        IeSelectedPduSessionType::new(session_type),
        IeSelectedSscMode::new(SscModeValue::SscMode1),
        IeQosRules::new(vec![1, 0, 6, 0x31, 0x31, 1, 1, 255, 9]),
        IeSessionAmbr::new(6, 200, 6, 50),
    );
    accept.extended_protocol_config_options = options;
    let mut pdu = Vec::new();
    accept.encode(&mut pdu);
    let mut outs = deliver(&mut orch, pdu, psi);
    outs.retain(|out| !matches!(out, SmOutput::SessionQosChanged { .. }));
    let active = orch
        .session(psi)
        .is_some_and(|s| s.state == PsState::Active);
    (request, outs, active)
}

/// With IMS the message has the options at its end and is the same otherwise.
#[test]
fn only_a_ue_with_ims_asks_for_the_pcscf() {
    use PduSessionTypeValue::{Ethernet, Ipv4, Ipv4v6, Ipv6, Unstructured};
    for (session_type, options) in [
        (Ipv4, &[0x7B, 0, 4, 0x80, 0x00, 0x0C, 0][..]),
        (Ipv6, &[0x7B, 0, 4, 0x80, 0x00, 0x01, 0]),
        (Ipv4v6, &[0x7B, 0, 7, 0x80, 0x00, 0x01, 0, 0x00, 0x0C, 0]),
        (Ethernet, &[]),
        (Unstructured, &[]),
    ] {
        let [without, with] = [false, true].map(|ims| {
            let (request, ..) = established(ims, session_type, None);
            unwrap_ul(&request).1
        });
        assert_eq!(with, [&without, options].concat(), "{session_type:?}");
        let asks = without.windows(3).any(|w| w == [0x7B, 0, 4]);
        assert_eq!(asks, session_type == Ethernet, "{session_type:?}");
    }
}

/// The session is established whatever the options are.
#[test]
fn the_addresses_come_with_the_accept() {
    use PduSessionTypeValue::{Ethernet, Ipv4v6};
    let given = vec![0x80, 0, 0x0C, 4, 10, 45, 0, 1, 0, 0x0C, 4, 10, 45, 0, 2];
    for (ims, session_type, options, expected) in [
        (
            true,
            Ipv4v6,
            Some(given.clone()),
            Some(&["10.45.0.1", "10.45.0.2"][..]),
        ),
        (true, Ipv4v6, None, Some(&[])),
        (true, Ipv4v6, Some(vec![]), Some(&[])),
        (true, Ipv4v6, Some(vec![0x80, 0, 0x0C, 200, 10]), Some(&[])),
        (
            true,
            Ipv4v6,
            Some(given[..14].to_vec()),
            Some(&["10.45.0.1"]),
        ),
        (true, Ethernet, Some(given.clone()), None),
        (false, Ipv4v6, Some(given.clone()), None),
    ] {
        let (_, outs, active) = established(ims, session_type, options.clone());
        assert!(active, "{options:?}");
        assert!(matches!(outs[0], SmOutput::SessionEstablished { .. }));
        let found = outs.iter().find_map(|out| match out {
            SmOutput::PcscfAddresses { addresses, .. } => Some(addresses.clone()),
            _ => None,
        });
        let expected = expected.map(|list| {
            let parsed = list.iter().map(|a| a.parse().expect("an address"));
            parsed.collect::<Vec<std::net::IpAddr>>()
        });
        assert_eq!(found, expected, "{ims} {session_type:?} {options:?}");
    }
}

/// TS 24.229 §U.2.2.1: the session for the SIP signalling has the flag, and so has
/// an emergency session (§U.2.2.6).
#[test]
fn the_session_for_the_signalling_has_the_flag() {
    let plain = [0x7B, 0, 4, 0x80, 0x00, 0x0C, 0];
    let flagged = [0x7B, 0, 7, 0x80, 0x00, 0x02, 0, 0x00, 0x0C, 0];
    for (ims, dnn, emergency, options) in [
        (true, Some("ims"), false, &flagged[..]),
        (true, Some("IMS"), false, &flagged),
        (true, Some("internet"), false, &plain),
        (true, Some("ims2"), false, &plain),
        (true, None, false, &plain),
        (true, None, true, &flagged),
        (false, Some("ims"), false, &[]),
        (false, None, true, &[]),
    ] {
        let request = |ims| {
            let mut orch = new_orch();
            orch.set_ims(ims);
            let outs = orch.start_establishment(SmSessionParams {
                dnn: dnn.map(String::from),
                emergency,
                ..test_params()
            });
            unwrap_ul(first_sent_pdu(&outs)).1
        };
        let expected = [&request(false), options].concat();
        assert_eq!(request(ims), expected, "{ims} {dnn:?} {emergency}");
    }
}
