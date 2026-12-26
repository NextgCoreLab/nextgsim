//! The MTU of an Ethernet PDU session in the Extended protocol configuration options
//! (TS 24.501 §9.11.4.6, coded as in TS 24.008 §10.5.6.3).

/// PPP for use with IP PDP type, and the extension bit.
const CONFIGURATION_PROTOCOL: u8 = 0x80;

/// Ethernet Frame Payload MTU Request from the UE, Ethernet Frame Payload MTU from the network.
const ETHERNET_FRAME_PAYLOAD_MTU: u16 = 0x0020;

/// The options that ask for the Ethernet frame payload MTU.
pub(super) fn ethernet_mtu_request() -> Vec<u8> {
    let [high, low] = ETHERNET_FRAME_PAYLOAD_MTU.to_be_bytes();
    vec![CONFIGURATION_PROTOCOL, high, low, 0]
}

/// Whether the network sends this container with a length of two octets.
fn has_long_length(id: u16) -> bool {
    matches!(
        id,
        0x0023 | 0x0024 | 0x0030 | 0x0031 | 0x0032 | 0x0041 | 0x0051 | 0x0056 | 0x0061
    )
}

/// The Ethernet frame payload MTU that the network sent in `options`. One whose length is not
/// two octets is ignored, as is what follows a container that is cut short.
pub(super) fn ethernet_payload_mtu(options: &[u8]) -> Option<u16> {
    let mut rest = options.get(1..)?;
    loop {
        let (id, after) = rest.split_first_chunk::<2>()?;
        let id = u16::from_be_bytes(*id);
        let (length, after) = if has_long_length(id) {
            let (length, after) = after.split_first_chunk::<2>()?;
            (u16::from_be_bytes(*length), after)
        } else {
            let (length, after) = after.split_first()?;
            (u16::from(*length), after)
        };
        let (contents, after) = after.split_at_checked(usize::from(length))?;
        if let (ETHERNET_FRAME_PAYLOAD_MTU, Ok(mtu)) = (id, contents.try_into()) {
            return Some(u16::from_be_bytes(mtu));
        }
        rest = after;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MTU: [u8; 5] = [0x00, 0x20, 2, 0x05, 0x62];

    fn mtu(containers: &[&[u8]]) -> Option<u16> {
        ethernet_payload_mtu(&[&[0x80], &containers.concat()[..]].concat())
    }

    #[test]
    fn the_mtu_is_found_among_other_containers() {
        assert_eq!(mtu(&[&MTU]), Some(1378));
        let dns = [0x00, 0x0D, 4, 8, 8, 8, 8];
        let ipv4_link_mtu = [0x00, 0x10, 2, 0x05, 0xDC];
        // Its length has two octets: with one, the MTU would be read from inside.
        let rules = [0x00, 0x23, 0, 5, 0x00, 0x20, 2, 0xFF, 0xFF];
        assert_eq!(mtu(&[&dns, &ipv4_link_mtu, &rules, &MTU, &dns]), Some(1378));
    }

    #[test]
    fn what_is_wrong_is_ignored() {
        assert_eq!(ethernet_payload_mtu(&[]), None);
        assert_eq!(mtu(&[]), None);
        for wrong in [
            &[0x00, 0x20, 0][..],
            &[0x00, 0x20, 1, 5],
            &[0x00, 0x20, 3, 5, 5, 5],
        ] {
            assert_eq!(mtu(&[wrong]), None, "{wrong:?}");
            assert_eq!(mtu(&[wrong, &MTU]), Some(1378), "{wrong:?}");
        }
        for cut in 0..MTU.len() {
            assert_eq!(mtu(&[&MTU[..cut]]), None, "{cut}");
        }
        assert_eq!(mtu(&[&[0x00, 0x0D, 200, 1], &MTU]), None);
        assert_eq!(mtu(&[&[0x00, 0x23, 0]]), None);
    }
}
