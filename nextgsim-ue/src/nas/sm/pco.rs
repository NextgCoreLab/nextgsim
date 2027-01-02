//! The Extended protocol configuration options (TS 24.501 §9.11.4.6, coded as in TS 24.008
//! §10.5.6.3): the MTU of an Ethernet PDU session, and the addresses of the P-CSCF.

use std::net::IpAddr;

use nextgsim_nas::messages::sm::PduSessionTypeValue;

/// PPP for use with IP PDP type, and the extension bit.
const CONFIGURATION_PROTOCOL: u8 = 0x80;

/// Ethernet Frame Payload MTU Request from the UE, Ethernet Frame Payload MTU from the network.
const ETHERNET_FRAME_PAYLOAD_MTU: u16 = 0x0020;

/// P-CSCF IPv6 Address Request from the UE, P-CSCF IPv6 Address from the network.
const PCSCF_IPV6_ADDRESS: u16 = 0x0001;

/// P-CSCF IPv4 Address Request from the UE, P-CSCF IPv4 Address from the network.
const PCSCF_IPV4_ADDRESS: u16 = 0x000C;

/// IM CN Subsystem Signaling Flag: the session is for SIP signalling (TS 24.229 §U.2.2.1).
const IM_CN_SIGNALLING_FLAG: u16 = 0x0002;

/// What an IP session has to do with the IMS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ims {
    /// The UE has IMS off.
    Off,
    /// The UE has IMS on. The session asks for the P-CSCF.
    On,
    /// The session is also the one for the SIP signalling.
    Signalling,
}

/// How many addresses of each IP version the UE keeps: it may ignore all but the first three.
const MAX_PCSCF_ADDRESSES: usize = 3;

/// The options of a request for a session of `session_type`, if it has any: the Ethernet frame
/// payload MTU, or with IMS on the P-CSCF addresses of the IP versions of the session.
pub(super) fn request(session_type: PduSessionTypeValue, ims: Ims) -> Option<Vec<u8>> {
    let containers: &[u16] = match session_type {
        PduSessionTypeValue::Ethernet => &[ETHERNET_FRAME_PAYLOAD_MTU],
        _ if ims == Ims::Off => return None,
        PduSessionTypeValue::Ipv4 => &[PCSCF_IPV4_ADDRESS],
        PduSessionTypeValue::Ipv6 => &[PCSCF_IPV6_ADDRESS],
        PduSessionTypeValue::Ipv4v6 => &[PCSCF_IPV6_ADDRESS, PCSCF_IPV4_ADDRESS],
        PduSessionTypeValue::Unstructured => return None,
    };
    let is_ip = session_type != PduSessionTypeValue::Ethernet;
    let flag = (is_ip && ims == Ims::Signalling).then_some(&IM_CN_SIGNALLING_FLAG);
    let mut options = vec![CONFIGURATION_PROTOCOL];
    for id in flag.into_iter().chain(containers) {
        options.extend(id.to_be_bytes());
        options.push(0);
    }
    Some(options)
}

/// Whether the network sends this container with a length of two octets.
fn has_long_length(id: u16) -> bool {
    matches!(
        id,
        0x0023 | 0x0024 | 0x0030 | 0x0031 | 0x0032 | 0x0041 | 0x0051 | 0x0056 | 0x0061
    )
}

/// The containers in `options` with their contents, up to one that is cut short.
fn containers(options: &[u8]) -> impl Iterator<Item = (u16, &[u8])> {
    let mut rest = options.get(1..).unwrap_or_default();
    std::iter::from_fn(move || {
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
        rest = after;
        Some((id, contents))
    })
}

/// The Ethernet frame payload MTU that the network sent in `options`. One whose length is not
/// two octets is ignored.
pub(super) fn ethernet_payload_mtu(options: &[u8]) -> Option<u16> {
    containers(options)
        .filter(|(id, _)| *id == ETHERNET_FRAME_PAYLOAD_MTU)
        .find_map(|(_, contents)| contents.try_into().ok())
        .map(u16::from_be_bytes)
}

/// The P-CSCF addresses that the network sent in `options`, in its order. One whose length is not
/// that of an address is ignored.
pub(super) fn pcscf_addresses(options: &[u8]) -> Vec<IpAddr> {
    let (mut ipv4, mut ipv6) = (0, 0);
    let mut addresses = Vec::new();
    for (id, contents) in containers(options) {
        let (address, count) = match id {
            PCSCF_IPV4_ADDRESS => {
                let address = <[u8; 4]>::try_from(contents);
                (address.map(IpAddr::from), &mut ipv4)
            }
            PCSCF_IPV6_ADDRESS => {
                let address = <[u8; 16]>::try_from(contents);
                (address.map(IpAddr::from), &mut ipv6)
            }
            _ => continue,
        };
        if let Ok(address) = address {
            if *count < MAX_PCSCF_ADDRESSES {
                *count += 1;
                addresses.push(address);
            }
        }
    }
    addresses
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

    const IPV4: [u8; 7] = [0x00, 0x0C, 4, 10, 45, 0, 1];
    const IPV6: [u8; 19] = [
        0x00, 0x01, 16, 0x20, 0x01, 0x0D, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5,
    ];

    fn pcscf(containers: &[&[u8]]) -> Vec<String> {
        let addresses = pcscf_addresses(&[&[0x80], &containers.concat()[..]].concat());
        addresses.iter().map(IpAddr::to_string).collect()
    }

    #[test]
    fn the_request_for_each_session_type() {
        use PduSessionTypeValue::{Ethernet, Ipv4, Ipv4v6, Ipv6, Unstructured};
        for (session_type, without, with) in [
            (Ipv4, None, Some(&[0x80, 0x00, 0x0C, 0][..])),
            (Ipv6, None, Some(&[0x80, 0x00, 0x01, 0])),
            (Ipv4v6, None, Some(&[0x80, 0x00, 0x01, 0, 0x00, 0x0C, 0])),
            (Unstructured, None, None),
            (
                Ethernet,
                Some(&[0x80, 0x00, 0x20, 0][..]),
                Some(&[0x80, 0x00, 0x20, 0]),
            ),
        ] {
            let options = [Ims::Off, Ims::On].map(|ims| request(session_type, ims));
            let options = options.each_ref().map(Option::as_deref);
            assert_eq!(options, [without, with], "{session_type:?}");

            let signalling = request(session_type, Ims::Signalling);
            let expected = match session_type {
                Ethernet | Unstructured => with.map(<[u8]>::to_vec),
                _ => with.map(|with| [&[0x80, 0x00, 0x02, 0], &with[1..]].concat()),
            };
            assert_eq!(signalling, expected, "{session_type:?}");
        }
    }

    #[test]
    fn the_pcscf_addresses_of_the_network() {
        assert_eq!(pcscf(&[&IPV4]), ["10.45.0.1"]);
        assert_eq!(pcscf(&[&IPV6]), ["2001:db8::5"]);
        let dns = [0x00, 0x0D, 4, 8, 8, 8, 8];
        // Its length has two octets: with one, an address would be read from inside.
        let rules = [0x00, 0x23, 0, 7, 0x00, 0x0C, 4, 9, 9, 9, 9];
        let all: [&[u8]; 5] = [&dns, &IPV4, &rules, &IPV6, &IPV4];
        assert_eq!(pcscf(&all), ["10.45.0.1", "2001:db8::5", "10.45.0.1"]);
        assert!(pcscf(&[&dns, &rules]).is_empty());
        assert!(pcscf_addresses(&[]).is_empty());
    }

    /// §10.5.6.3: "the MS may ignore all but the first 3 instances" of each.
    #[test]
    fn three_pcscf_addresses_of_each_version_are_kept() {
        let ipv4 = |last| [0x00, 0x0C, 4, 10, 45, 0, last];
        let list = [ipv4(1), ipv4(2), ipv4(3), ipv4(4)].concat();
        let found = pcscf(&[&list, &IPV6, &IPV6, &IPV6, &IPV6]);
        assert_eq!(found[..3], ["10.45.0.1", "10.45.0.2", "10.45.0.3"]);
        assert_eq!(found[3..], ["2001:db8::5"; 3]);
    }

    #[test]
    fn what_is_wrong_is_no_pcscf_address() {
        for wrong in [
            &[0x00, 0x0C, 0][..],
            &[0x00, 0x0C, 3, 10, 45, 0],
            &[0x00, 0x0C, 5, 10, 45, 0, 1, 1],
            &[0x00, 0x01, 4, 10, 45, 0, 1],
            &[0x00, 0x01, 0],
        ] {
            assert!(pcscf(&[wrong]).is_empty(), "{wrong:?}");
            assert_eq!(pcscf(&[wrong, &IPV4]), ["10.45.0.1"], "{wrong:?}");
        }
        // The length goes beyond the end, where four octets are left.
        assert!(pcscf(&[&[0x00, 0x0C, 5, 10, 45, 0, 1]]).is_empty());
        for container in [&IPV4[..], &IPV6] {
            for cut in 0..container.len() {
                let found = pcscf(&[&IPV4, &container[..cut]]);
                assert_eq!(found, ["10.45.0.1"], "{cut}");
            }
        }
    }
}
