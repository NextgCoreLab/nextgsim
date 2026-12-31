//! A PDU session of type Ethernet (#1024): the MTU is asked for, and the session gets an
//! interface for frames instead of one with an address.

use super::*;

/// Establishes a session of `asked` that the network makes one of `selected`, with `options`:
/// the options of the request, and the outputs of the accept but the QoS rules.
fn established(
    asked: PduSessionTypeValue,
    selected: PduSessionTypeValue,
    options: Option<Vec<u8>>,
) -> (Option<Vec<u8>>, u8, Vec<SmOutput>) {
    let mut orch = new_orch();
    let request = orch.start_establishment(SmSessionParams {
        session_type: asked,
        ..test_params()
    });
    let (psi, pti) = one_request(&request);
    let (_, inner) = unwrap_ul(first_sent_pdu(&request));
    let request = PduSessionEstablishmentRequest::decode(&mut &inner[4..], psi, pti).unwrap();
    let mut accept = PduSessionEstablishmentAccept::new(
        psi,
        pti,
        IeSelectedPduSessionType::new(selected),
        IeSelectedSscMode::new(SscModeValue::SscMode1),
        IeQosRules::new(vec![1, 0, 6, 0x31, 0x31, 1, 1, 255, 9]),
        IeSessionAmbr::new(6, 200, 6, 50),
    );
    accept.extended_protocol_config_options = options;
    let mut pdu = Vec::new();
    accept.encode(&mut pdu);
    let mut outs = deliver(&mut orch, pdu, psi);
    outs.retain(|out| !matches!(out, SmOutput::SessionQosChanged { .. }));
    (request.extended_protocol_config_options, psi, outs)
}

#[test]
fn an_ethernet_session_gets_an_interface_for_frames_1024() {
    use PduSessionTypeValue::{Ethernet, Ipv4};
    let from_network = Some(vec![0x80, 0x00, 0x20, 2, 0x05, 0x62]);
    let request = Some(vec![0x80, 0x00, 0x20, 0]);
    for (asked, selected, options, wanted_request, mtu) in [
        (
            Ethernet,
            Ethernet,
            &from_network,
            &request,
            Some(Some(1378)),
        ),
        (Ethernet, Ethernet, &None, &request, Some(None)),
        (Ipv4, Ipv4, &from_network, &None, None),
        (Ipv4, Ethernet, &None, &None, Some(None)),
    ] {
        let (request, psi, outs) = established(asked, selected, options.clone());
        assert_eq!(&request, wanted_request, "{asked:?}");
        let mut wanted = vec![SmOutput::SessionEstablished {
            psi,
            ipv4: None,
            interface_id: None,
            s_nssai: Some(vec![0x01]),
        }];
        wanted.extend(mtu.map(|payload_mtu| SmOutput::EthernetSession { psi, payload_mtu }));
        assert_eq!(outs, wanted, "{asked:?} {options:?}");
    }
}
