use super::*;
use PacketFilterComponent as C;

fn rule(id: u8, precedence: u8, qfi: u8, components: &[C]) -> AuthorizedQosRule {
    AuthorizedQosRule {
        id,
        is_default: false,
        filters: vec![PacketFilter {
            id: 1,
            direction: PacketFilterDirection::Bidirectional,
            components: components.to_vec(),
        }],
        precedence,
        qfi,
    }
}

fn default_rule(qfi: u8) -> AuthorizedQosRule {
    AuthorizedQosRule {
        is_default: true,
        ..rule(1, 255, qfi, &[C::MatchAll])
    }
}

/// Whether one filter with `component` takes `packet`.
fn takes(session_type: PduSessionTypeValue, component: C, packet: &[u8]) -> bool {
    let rules = vec![rule(2, 10, 5, &[component])];
    UplinkClassifier::new(session_type, rules).qfi_of(packet) == Some(5)
}

/// UDP from 10.45.0.2:4000 to 192.0.2.9:5060, DSCP EF
fn ipv4_udp() -> Vec<u8> {
    let mut packet = vec![0x45, 0xb8, 0, 28, 0, 0, 0, 0, 64, 17, 0, 0];
    packet.extend([10, 45, 0, 2, 192, 0, 2, 9]);
    packet.extend(4000u16.to_be_bytes());
    packet.extend(5060u16.to_be_bytes());
    packet.extend([0, 8, 0, 0]);
    packet
}

const UE_V6: [u8; 16] = [0x20, 1, 0xd, 0xb8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2];
const FAR_V6: [u8; 16] = [0x20, 1, 0xd, 0xb8, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 9];

/// IPv6 from the UE to the far end, traffic class 0x2e, flow label 0x12345
fn ipv6(next_header: u8, payload: &[u8]) -> Vec<u8> {
    let mut packet = 0x62e1_2345u32.to_be_bytes().to_vec();
    packet.extend((payload.len() as u16).to_be_bytes());
    packet.extend([next_header, 64]);
    packet.extend(UE_V6);
    packet.extend(FAR_V6);
    packet.extend_from_slice(payload);
    packet
}

const PORTS: [u8; 8] = [0x0f, 0xa0, 0x13, 0xc4, 0, 8, 0, 0];

#[test]
fn the_rule_with_the_lowest_precedence_value_wins() {
    let sip = C::RemotePorts {
        low: 5060,
        high: 5061,
    };
    let rules = vec![
        default_rule(9),
        rule(3, 20, 7, &[C::Protocol(17)]),
        rule(2, 10, 5, &[C::Protocol(17), sip]),
    ];
    let classifier = UplinkClassifier::new(PduSessionTypeValue::Ipv4, rules);
    let mut packet = ipv4_udp();
    assert_eq!(classifier.qfi_of(&packet), Some(5));
    packet[23] = 0xc6; // port 5062
    assert_eq!(classifier.qfi_of(&packet), Some(7));
    packet[9] = 6;
    assert_eq!(classifier.qfi_of(&packet), Some(9), "TCP: the default rule");
}

#[test]
fn a_packet_that_no_rule_matches_has_no_flow() {
    let rules = vec![rule(2, 10, 5, &[C::Protocol(6)])];
    let classifier = UplinkClassifier::new(PduSessionTypeValue::Ipv4, rules);
    assert_eq!(classifier.qfi_of(&ipv4_udp()), None);
    assert_eq!(classifier.qfi_of(&[]), None);
    let none = UplinkClassifier::new(PduSessionTypeValue::Ipv4, Vec::new());
    assert_eq!(none.qfi_of(&ipv4_udp()), None);
}

#[test]
fn a_downlink_filter_does_not_take_an_uplink_packet() {
    let mut downlink = rule(2, 10, 5, &[C::Protocol(17)]);
    downlink.filters[0].direction = PacketFilterDirection::Downlink;
    let mut uplink = rule(3, 20, 7, &[C::Protocol(17)]);
    uplink.filters[0].direction = PacketFilterDirection::Uplink;
    let classifier = UplinkClassifier::new(PduSessionTypeValue::Ipv4, vec![downlink, uplink]);
    assert_eq!(classifier.qfi_of(&ipv4_udp()), Some(7));
}

#[test]
fn local_is_the_ue_and_remote_the_far_end() {
    let v4 = PduSessionTypeValue::Ipv4;
    let mask = [255, 255, 255, 0];
    let (ue, far) = ([10, 45, 0, 77], [192, 0, 2, 77]);
    let packet = ipv4_udp();
    assert!(takes(v4, C::Ipv4Local { address: ue, mask }, &packet));
    assert!(!takes(v4, C::Ipv4Local { address: far, mask }, &packet));
    assert!(takes(v4, C::Ipv4Remote { address: far, mask }, &packet));
    let mask = [255; 4];
    assert!(!takes(v4, C::Ipv4Remote { address: far, mask }, &packet));
    assert!(takes(
        v4,
        C::LocalPorts {
            low: 4000,
            high: 4000
        },
        &packet
    ));
    assert!(!takes(
        v4,
        C::RemotePorts {
            low: 4000,
            high: 4000
        },
        &packet
    ));
    assert!(takes(
        v4,
        C::RemotePorts {
            low: 5000,
            high: 5060
        },
        &packet
    ));
    assert!(!takes(
        v4,
        C::RemotePorts {
            low: 5061,
            high: 6000
        },
        &packet
    ));
    assert!(takes(
        v4,
        C::TrafficClass {
            value: 0xb8,
            mask: 0xfc
        },
        &packet
    ));
    assert!(!takes(
        v4,
        C::TrafficClass {
            value: 0x00,
            mask: 0xfc
        },
        &packet
    ));
}

#[test]
fn a_later_fragment_has_no_ports() {
    let v4 = PduSessionTypeValue::Ipv4;
    let ports = C::RemotePorts {
        low: 5060,
        high: 5060,
    };
    let mut packet = ipv4_udp();
    packet[6] = 0x20; // the first fragment, more to come
    assert!(takes(v4, ports, &packet));
    packet[7] = 1;
    assert!(!takes(v4, ports, &packet));
    assert!(takes(v4, C::Protocol(17), &packet));
}

#[test]
fn ipv6_fields_are_found_behind_extension_headers() {
    let v6 = PduSessionTypeValue::Ipv6;
    let ports = C::RemotePorts {
        low: 5060,
        high: 5060,
    };
    let plain = ipv6(17, &PORTS);
    assert!(takes(v6, ports, &plain));
    assert!(takes(v6, C::FlowLabel(0x12345), &plain));
    assert!(takes(
        v6,
        C::TrafficClass {
            value: 0x2e,
            mask: 0xff
        },
        &plain
    ));
    assert!(takes(
        v6,
        C::Ipv6Local {
            address: UE_V6,
            prefix: 128
        },
        &plain
    ));
    assert!(takes(
        v6,
        C::Ipv6Remote {
            address: UE_V6,
            prefix: 48
        },
        &plain
    ));
    assert!(!takes(
        v6,
        C::Ipv6Remote {
            address: UE_V6,
            prefix: 64
        },
        &plain
    ));

    // Hop-by-hop options, then a fragment header, then UDP
    let hop = [44, 0, 0, 0, 0, 0, 0, 0];
    let first = [17, 0, 0, 1, 0, 0, 0, 1];
    let later = [17, 0, 0, 8, 0, 0, 0, 1];
    let packet = ipv6(0, &[&hop[..], &first, &PORTS].concat());
    assert!(takes(v6, ports, &packet));
    let packet = ipv6(0, &[&hop[..], &later, &PORTS].concat());
    assert!(!takes(v6, ports, &packet));
    assert!(takes(v6, C::Protocol(17), &packet));

    let spi = C::SecurityParameterIndex(0x0fa0_13c4);
    assert!(takes(v6, spi, &ipv6(50, &PORTS)), "ESP");
    assert!(!takes(v6, spi, &ipv6(51, &PORTS)), "AH has it at octet 4");
}

#[test]
fn an_ethernet_frame_is_matched_by_its_header_and_the_packet_in_it() {
    let eth = PduSessionTypeValue::Ethernet;
    let (far, ue) = ([2, 0, 0, 0, 0, 9], [2, 0, 0, 0, 0, 2]);
    let mut frame = [far, ue].concat();
    frame.extend([0x88, 0xa8, 0x70, 0x0a]); // S-TAG: PCP 3, DEI 1, VID 10
    frame.extend([0x81, 0x00, 0xa0, 0x14]); // C-TAG: PCP 5, DEI 0, VID 20
    frame.extend([0x08, 0x00]);
    frame.extend(ipv4_udp());
    let yes = [
        C::DestinationMacs {
            low: far,
            high: far,
        },
        C::SourceMacs {
            low: [2, 0, 0, 0, 0, 0],
            high: [2, 0, 0, 0, 0, 3],
        },
        C::STagVid(10),
        C::CTagVid(20),
        C::STagPriority {
            pcp: Some(3),
            dei: Some(true),
        },
        C::CTagPriority {
            pcp: Some(5),
            dei: Some(false),
        },
        C::CTagPriority {
            pcp: Some(5),
            dei: None,
        },
        C::EtherType(0x0800),
        C::RemotePorts {
            low: 5060,
            high: 5060,
        },
        C::MatchAll,
    ];
    let no = [
        C::DestinationMacs { low: ue, high: ue },
        C::STagVid(20),
        C::CTagVid(10),
        C::STagPriority {
            pcp: Some(3),
            dei: Some(false),
        },
        C::CTagPriority {
            pcp: Some(4),
            dei: None,
        },
        C::EtherType(0x86dd),
    ];
    for component in yes {
        assert!(takes(eth, component, &frame), "{component:?}");
    }
    for component in no {
        assert!(!takes(eth, component, &frame), "{component:?}");
    }
    // An IP session has no Ethernet header
    assert!(!takes(
        PduSessionTypeValue::Ipv4,
        C::EtherType(0x0800),
        &ipv4_udp()
    ));
}

#[test]
fn an_unstructured_session_uses_its_default_rule() {
    let mut rule = default_rule(9);
    rule.filters.clear();
    let classifier = UplinkClassifier::new(PduSessionTypeValue::Unstructured, vec![rule]);
    assert_eq!(classifier.qfi_of(&[1, 2, 3]), Some(9));
}

#[test]
fn a_packet_cut_anywhere_is_read_without_a_panic() {
    let hop = [44, 0, 0, 0, 0, 0, 0, 0];
    let fragment = [17, 0, 0, 1, 0, 0, 0, 1];
    let v6 = ipv6(0, &[&hop[..], &fragment, &PORTS].concat());
    let frame = [&[0u8; 12][..], &[0x81, 0, 0, 1, 0x86, 0xdd], &v6].concat();
    let rules = vec![rule(
        2,
        10,
        5,
        &[C::LocalPorts {
            low: 0,
            high: 65535,
        }],
    )];
    for (session_type, packet) in [
        (PduSessionTypeValue::Ipv4, ipv4_udp()),
        (PduSessionTypeValue::Ipv6, v6),
        (PduSessionTypeValue::Ethernet, frame),
    ] {
        let classifier = UplinkClassifier::new(session_type, rules.clone());
        assert_eq!(classifier.qfi_of(&packet), Some(5));
        for end in 0..packet.len() {
            let _ = classifier.qfi_of(&packet[..end]);
        }
    }
}
