//! What the TAP interface of an Ethernet PDU session carries (TS 23.501 §5.6.10.2): frames
//! without preamble and frame check sequence, with their VLAN tags as they are. The UE
//! learns no MAC addresses: every frame goes to the network, and the bridge or host behind
//! the interface decides about the frames that come from there.

/// Destination, source and EtherType.
const HEADER: usize = 14;

/// An S-TAG and a C-TAG.
const TAGS: usize = 8;

/// The smallest IPv4 MTU (RFC 791), which is also the smallest MTU of a Linux TAP interface.
const MIN_PAYLOAD_MTU: u16 = 68;

/// The largest payload, whatever the network allows: that of a jumbo frame. RLS carries it.
const MAX_PAYLOAD_MTU: u16 = 9000;

/// The MTU of the interface: the Ethernet Frame Payload MTU of the network. Without one, or
/// with one too small for an interface, a frame gets the room of an IP packet of `ip_mtu`.
#[must_use]
pub fn payload_mtu(network: Option<u16>, ip_mtu: u16) -> u16 {
    network
        .filter(|mtu| *mtu >= MIN_PAYLOAD_MTU)
        .unwrap_or_else(|| ip_mtu.saturating_sub((HEADER + TAGS) as u16))
        .clamp(MIN_PAYLOAD_MTU, MAX_PAYLOAD_MTU)
}

/// Whether `frame` has a header, and no more payload than `payload_mtu`.
#[must_use]
pub fn is_frame(frame: &[u8], payload_mtu: u16) -> bool {
    let tag = |at: usize| matches!(frame.get(at..at + 2), Some([0x81, 0x00] | [0x88, 0xA8]));
    let tags = [tag(12), tag(12) && tag(16)].into_iter().filter(|t| *t);
    let header = HEADER + 4 * tags.count();
    (header..=header + usize::from(payload_mtu)).contains(&frame.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mtu_is_that_of_the_network_within_limits() {
        assert_eq!(payload_mtu(Some(1378), 1400), 1378);
        assert_eq!(payload_mtu(Some(1500), 1400), 1500);
        assert_eq!(payload_mtu(None, 1400), 1378);
        for (network, mtu) in [(0, 1378), (67, 1378), (68, 68), (9001, 9000), (65535, 9000)] {
            assert_eq!(payload_mtu(Some(network), 1400), mtu, "{network}");
        }
        assert_eq!(payload_mtu(None, 10), 68);
    }

    /// The limit is on the payload, so a tag does not count.
    #[test]
    fn a_frame_has_a_header_and_a_limited_payload() {
        let ip = [0x08, 0x00];
        let (c_tag, s_tag) = ([0x81, 0x00, 0x20, 0x07], [0x88, 0xA8, 0x00, 0x09]);
        for tags in [vec![], c_tag.to_vec(), [s_tag, c_tag].concat()] {
            let header = [&[2; 12][..], &tags, &ip].concat();
            for (payload, valid) in [(0, true), (100, true), (101, false)] {
                let frame = [&header[..], &vec![0; payload]].concat();
                assert_eq!(is_frame(&frame, 100), valid, "{tags:?} {payload}");
            }
            assert!(!is_frame(&header[..header.len() - 1], 100), "{tags:?}");
        }
        assert!(!is_frame(&[], 100));
    }
}
