use super::PacketFilterComponent as C;
use super::*;

/// A rule with its length in front of `body`.
fn rule(id: u8, body: &[u8]) -> Vec<u8> {
    let mut ie = vec![id, 0, body.len() as u8];
    ie.extend_from_slice(body);
    ie
}

/// The packet filter `components`, in a new rule for uplink and downlink.
fn filter(components: &[u8]) -> Result<PacketFilter, QosCodingError> {
    let mut body = vec![0x21, 0x31, components.len() as u8];
    body.extend_from_slice(components);
    body.extend_from_slice(&[10, 9]);
    let rules = decode_qos_rules(&rule(2, &body));
    assert_eq!(rules.len(), 1);
    rules[0].rule.clone().map(|r| r.filters[0].clone())
}

#[test]
fn a_new_default_rule_is_read() {
    // The rule that nextgcore's SMF sends
    let ie = [0x09, 0x00, 0x06, 0x31, 0x31, 0x01, 0x01, 0xff, 0x09];
    let rules = decode_qos_rules(&ie);
    assert_eq!(rules.len(), 1);
    assert!(rules[0].is_default);
    let rule = rules[0].rule.clone().unwrap();
    assert_eq!((rule.id, rule.operation), (9, QosRuleOperation::Create));
    assert_eq!((rule.precedence, rule.qfi), (Some(255), Some(9)));
    assert_eq!(rule.filters.len(), 1);
    assert_eq!(
        rule.filters[0].direction,
        PacketFilterDirection::Bidirectional
    );
    assert!(rule.filters[0].is_match_all());
}

#[test]
fn each_rule_operation_is_read() {
    let mut ie = rule(1, &[0x40]);
    ie.extend(rule(2, &[0x61, 0x23, 2, 0x30, 17]));
    ie.extend(rule(3, &[0x81, 0x14, 2, 0x30, 6, 30]));
    ie.extend(rule(4, &[0xa2, 5, 6, 40, 7]));
    ie.extend(rule(5, &[0xd0, 50, 8]));
    let rules: Vec<QosRule> = decode_qos_rules(&ie)
        .into_iter()
        .map(|r| r.rule.unwrap())
        .collect();
    let seen: Vec<_> = rules
        .iter()
        .map(|r| (r.id, r.operation, r.precedence, r.qfi))
        .collect();
    assert_eq!(
        seen,
        [
            (1, QosRuleOperation::Delete, None, None),
            (2, QosRuleOperation::AddFilters, None, None),
            (3, QosRuleOperation::ReplaceFilters, Some(30), None),
            (4, QosRuleOperation::DeleteFilters, Some(40), Some(7)),
            (5, QosRuleOperation::KeepFilters, Some(50), Some(8)),
        ]
    );
    assert_eq!(rules[1].filters[0].id, 3);
    assert_eq!(rules[1].filters[0].direction, PacketFilterDirection::Uplink);
    assert_eq!(
        rules[2].filters[0].direction,
        PacketFilterDirection::Downlink
    );
    assert_eq!(rules[3].deleted_filters, [5, 6]);
    assert!(rules[4].is_default);
}

#[test]
fn a_wrong_rule_is_an_error_and_the_next_one_is_still_read() {
    let wrong: &[&[u8]] = &[
        &[],                        // nothing
        &[0x01],                    // reserved operation 0
        &[0xe0],                    // reserved operation 7
        &[0x41],                    // a deletion with packet filters
        &[0x40, 1],                 // a deletion with more octets
        &[0xc1, 0x31, 1, 1],        // "without modifying packet filters" with one
        &[0x21, 0x31, 1, 1],        // a new rule without precedence and QFI
        &[0x21, 0x31, 1, 1, 10],    // ... without QFI
        &[0x21, 0x31, 1, 1, 10, 0], // QFI 0
        &[0x22, 0x31, 1, 1, 10, 9], // a packet filter too few
        &[0x21, 0x31, 9, 1, 10, 9], // a packet filter longer than the rule
        &[0xa3, 1, 2],              // identifiers that are not there
        &[0xc0, 10, 9, 1],          // octets at the end
    ];
    for body in wrong {
        let mut ie = rule(2, body);
        ie.extend(rule(3, &[0x40]));
        let rules = decode_qos_rules(&ie);
        assert_eq!(rules.len(), 2, "{body:02x?}");
        assert_eq!(rules[0].id, 2);
        assert!(
            matches!(rules[0].rule, Err(QosCodingError::Operation(_))),
            "{body:02x?}: {:?}",
            rules[0].rule
        );
        assert_eq!(rules[1].rule, Ok(QosRule::delete(3)));
    }
    // Identifier 0 is "no QoS rule identifier assigned"
    let rules = decode_qos_rules(&rule(0, &[0x21, 0x31, 1, 1, 10, 9]));
    assert!(rules[0].rule.is_err());
}

#[test]
fn a_rule_longer_than_the_ie_is_the_last_one() {
    for ie in [&[1u8][..], &[1, 0], &[1, 0, 6], &[1, 0, 6, 0x31, 0x31, 1]] {
        let rules = decode_qos_rules(ie);
        assert_eq!(rules.len(), 1);
        assert!(rules[0].rule.is_err());
        assert_eq!(rules[0].is_default, ie.len() > 3, "{ie:02x?}");
    }
    assert!(decode_qos_rules(&[]).is_empty());
}

#[test]
fn each_component_is_read() {
    let v6 = [0x20, 1, 0xd, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    let mac = [2, 0, 0, 0, 0, 1];
    let mac_high = [2, 0, 0, 0, 0, 9];
    let with = |kind: u8, parts: &[&[u8]]| {
        let mut octets = vec![kind];
        parts.iter().for_each(|p| octets.extend_from_slice(p));
        octets
    };
    let (address, mask) = ([10, 0, 0, 1], [255, 255, 0, 0]);
    let cases = [
        (with(0x01, &[]), C::MatchAll),
        (
            with(0x10, &[&address, &mask]),
            C::Ipv4Remote { address, mask },
        ),
        (
            with(0x11, &[&address, &mask]),
            C::Ipv4Local { address, mask },
        ),
        (
            with(0x21, &[&v6, &[64]]),
            C::Ipv6Remote {
                address: v6,
                prefix: 64,
            },
        ),
        (
            with(0x23, &[&v6, &[128]]),
            C::Ipv6Local {
                address: v6,
                prefix: 128,
            },
        ),
        (with(0x30, &[&[17]]), C::Protocol(17)),
        (with(0x40, &[&[0, 80]]), C::LocalPorts { low: 80, high: 80 }),
        (
            with(0x41, &[&[0, 80, 1, 0]]),
            C::LocalPorts { low: 80, high: 256 },
        ),
        (
            with(0x50, &[&[0, 80]]),
            C::RemotePorts { low: 80, high: 80 },
        ),
        (
            with(0x51, &[&[0, 80, 1, 0]]),
            C::RemotePorts { low: 80, high: 256 },
        ),
        (with(0x60, &[&[0, 0, 1, 2]]), C::SecurityParameterIndex(258)),
        (
            with(0x70, &[&[0xb8, 0xfc]]),
            C::TrafficClass {
                value: 0xb8,
                mask: 0xfc,
            },
        ),
        (with(0x80, &[&[0xf1, 2, 3]]), C::FlowLabel(0x1_0203)),
        (
            with(0x81, &[&mac]),
            C::DestinationMacs {
                low: mac,
                high: mac,
            },
        ),
        (
            with(0x82, &[&mac]),
            C::SourceMacs {
                low: mac,
                high: mac,
            },
        ),
        (with(0x83, &[&[0xf0, 5]]), C::CTagVid(5)),
        (with(0x84, &[&[0x0f, 0xff]]), C::STagVid(4095)),
        (
            with(0x85, &[&[0x0b]]),
            C::CTagPriority {
                pcp: Some(5),
                dei: Some(true),
            },
        ),
        (
            with(0x86, &[&[0x0a]]),
            C::STagPriority {
                pcp: Some(5),
                dei: Some(false),
            },
        ),
        (with(0x87, &[&[8, 0]]), C::EtherType(0x0800)),
        (
            with(0x88, &[&mac, &mac_high]),
            C::DestinationMacs {
                low: mac,
                high: mac_high,
            },
        ),
        (
            with(0x89, &[&mac, &mac_high]),
            C::SourceMacs {
                low: mac,
                high: mac_high,
            },
        ),
        (
            with(0x8a, &[&[0x2a]]),
            C::CTagPriority {
                pcp: Some(5),
                dei: None,
            },
        ),
        (
            with(0x8b, &[&[0x11]]),
            C::STagPriority {
                pcp: None,
                dei: Some(true),
            },
        ),
    ];
    for (octets, component) in cases {
        assert_eq!(
            filter(&octets).unwrap().components,
            [component],
            "{octets:02x?}"
        );
        if octets.len() > 1 {
            let short = filter(&octets[..octets.len() - 1]);
            assert!(
                matches!(short, Err(QosCodingError::PacketFilter(_))),
                "{octets:02x?}"
            );
        }
    }
}

#[test]
fn a_wrong_packet_filter_is_an_error_of_the_filter() {
    let cases: &[&[u8]] = &[
        &[],                                // no component
        &[0x02],                            // reserved type
        &[0x91, 1, 0],                      // (S)RTP: the UE does not support it
        &[0x30, 6, 0x30, 17],               // the same type twice
        &[0x40, 0, 80, 0x41, 0, 80, 0, 90], // a port and a range
        &[0x01, 0x30, 6],                   // match-all and another one
        &[0x87, 0x08, 0x06, 0x30, 6],       // ARP and an IP protocol
    ];
    for components in cases {
        assert!(
            matches!(filter(components), Err(QosCodingError::PacketFilter(_))),
            "{components:02x?}"
        );
    }
    // A reserved direction, and match-all for the downlink only
    for header in [0x01, 0x11] {
        let rules = decode_qos_rules(&rule(2, &[0x21, header, 1, 1, 10, 9]));
        assert!(matches!(
            rules[0].rule,
            Err(QosCodingError::PacketFilter(_))
        ));
    }
    assert!(
        filter(&[0x87, 0x08, 0x00, 0x30, 6]).is_ok(),
        "IPv4 in Ethernet"
    );
}

#[test]
fn a_filter_that_no_packet_can_match_is_ineffective() {
    let v4 = [0x10, 10, 0, 0, 1, 255, 255, 255, 255];
    let v6 = {
        let mut local = vec![0x23];
        local.extend([0u8; 16]);
        local.push(64);
        local
    };
    let both = [&v4[..], &v6[..]].concat();
    let ineffective: &[&[u8]] = &[
        &both,
        &[0x41, 0, 90, 0, 80],            // a range that ends before it starts
        &[0x30, 1, 0x50, 0, 80],          // ICMP and a port
        &[0x30, 17, 0x60, 0, 0, 0, 1],    // UDP and an SPI
        &[0x50, 0, 80, 0x60, 0, 0, 0, 1], // a port and an SPI
        &[0x87, 0x86, 0xdd, 0x10, 1, 1, 1, 1, 255, 255, 255, 255], // IPv6 type, IPv4 address
    ];
    for components in ineffective {
        assert!(
            filter(components).unwrap().is_ineffective(),
            "{components:02x?}"
        );
    }
    let effective: &[&[u8]] = &[
        &v4,
        &v6,
        &[0x01],
        &[0x30, 17, 0x50, 0, 80],
        &[0x30, 50, 0x60, 0, 0, 0, 1],
        &[0x41, 0, 80, 0, 80],
    ];
    for components in effective {
        assert!(
            !filter(components).unwrap().is_ineffective(),
            "{components:02x?}"
        );
    }
}

#[test]
fn a_gbr_flow_description_is_read() {
    let ie = [
        3, 0x20, 0x47, // create QFI 3, E, 7 parameters
        1, 1, 1, // 5QI 1
        2, 3, 1, 0, 128, // GFBR UL 128 kbit/s
        3, 3, 6, 0, 2, // GFBR DL 2 Mbit/s
        4, 3, 3, 0, 10, // MFBR UL 10 x 16 kbit/s
        5, 3, 0, 0, 5, // MFBR DL, unit 0: 5 kbit/s
        6, 2, 7, 0xd0, // 2000 ms
        7, 1, 0x60, // EBI 6
    ];
    let flows = decode_qos_flow_descriptions(&ie);
    assert_eq!(flows.len(), 1);
    let flow = flows[0].description.unwrap();
    assert_eq!((flow.qfi, flow.operation), (3, QosFlowOperation::Create));
    let expected = QosFlowParameters {
        five_qi: Some(1),
        gfbr_uplink: Some(128_000),
        gfbr_downlink: Some(2_000_000),
        mfbr_uplink: Some(160_000),
        mfbr_downlink: Some(5_000),
        averaging_window_ms: Some(2000),
        eps_bearer_id: Some(6),
    };
    assert_eq!(flow.parameters, expected);
    assert!(expected.has_gbr_rates());
}

#[test]
fn each_flow_operation_is_read_and_an_unknown_parameter_is_left_out() {
    let ie = [
        1, 0x40, 0x00, // delete
        2, 0x60, 0x01, 1, 1, 7, // extend
        3, 0x60, 0x42, 1, 1, 8, 0x20, 2, 9, 9, // replace, with parameter 20
    ];
    let seen: Vec<_> = decode_qos_flow_descriptions(&ie)
        .into_iter()
        .map(|f| f.description.unwrap())
        .map(|f| (f.qfi, f.operation, f.parameters.five_qi))
        .collect();
    assert_eq!(
        seen,
        [
            (1, QosFlowOperation::Delete, None),
            (2, QosFlowOperation::Extend, Some(7)),
            (3, QosFlowOperation::Replace, Some(8)),
        ]
    );
}

#[test]
fn a_wrong_flow_description_is_an_error_and_the_next_one_is_still_read() {
    let wrong: &[&[u8]] = &[
        &[2, 0x00, 0x00],             // reserved operation
        &[2, 0x20, 0x40],             // new, without parameters
        &[2, 0x20, 0x01, 1, 1, 9],    // new, E bit 0
        &[2, 0x40, 0x40],             // deleted, E bit 1
        &[2, 0x60, 0x00],             // modified, without parameters
        &[0, 0x20, 0x41, 1, 1, 9],    // QFI 0
        &[2, 0x20, 0x41, 1, 2, 9, 9], // a 5QI of two octets
        &[2, 0x20, 0x41, 2, 2, 1, 9], // a rate of two octets
    ];
    for description in wrong {
        let ie = [description, &[5, 0x40, 0x00][..]].concat();
        let flows = decode_qos_flow_descriptions(&ie);
        assert_eq!(flows.len(), 2, "{description:02x?}");
        assert!(flows[0].description.is_err(), "{description:02x?}");
        assert!(flows[1].description.is_ok(), "{description:02x?}");
    }
    for cut in [
        &[2u8][..],
        &[2, 0x20],
        &[2, 0x20, 0x41],
        &[2, 0x20, 0x41, 1, 1],
    ] {
        let flows = decode_qos_flow_descriptions(cut);
        assert_eq!(flows.len(), 1);
        assert!(flows[0].description.is_err(), "{cut:02x?}");
    }
}

#[test]
fn the_highest_bit_rate_does_not_overflow() {
    assert_eq!(bit_rate(&[25, 0, 1]), Ok(256_000_000_000_000_000));
    assert_eq!(bit_rate(&[255, 0, 1]), bit_rate(&[25, 0, 1]));
    assert_eq!(bit_rate(&[25, 0xff, 0xff]), Ok(u64::MAX));
}

#[test]
fn the_deletions_that_the_ue_asks_for_read_back() {
    let rules = decode_qos_rules(&encode_qos_rule_deletions(&[2, 7]));
    let rules: Vec<_> = rules.into_iter().map(|r| r.rule.unwrap()).collect();
    assert_eq!(rules, [QosRule::delete(2), QosRule::delete(7)]);

    let flows = decode_qos_flow_descriptions(&encode_qos_flow_deletions(&[3]));
    let flow = flows[0].description.unwrap();
    assert_eq!((flow.qfi, flow.operation), (3, QosFlowOperation::Delete));

    let rules = decode_qos_rules(&encode_default_rule_filter_deletion(1, &[4, 5]));
    let rule = rules[0].rule.clone().unwrap();
    assert_eq!((rule.id, rule.is_default), (1, true));
    assert_eq!(rule.operation, QosRuleOperation::DeleteFilters);
    assert_eq!(rule.deleted_filters, [4, 5]);
}

#[test]
fn random_octets_are_read_without_a_panic() {
    // xorshift, so that a failure repeats
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..50_000 {
        let length = (next() % 48) as usize;
        // Small values often, for lengths that fit
        let ie: Vec<u8> = (0..length)
            .map(|_| {
                let value = next();
                (if value & 0x100 == 0 {
                    value
                } else {
                    value & 0x0f
                }) as u8
            })
            .collect();
        assert!(decode_qos_rules(&ie).len() <= length);
        assert!(decode_qos_flow_descriptions(&ie).len() <= length);
    }
}
