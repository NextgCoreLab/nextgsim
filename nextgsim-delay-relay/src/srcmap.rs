//! `--src-map loopback24`: the source address an upstream socket binds.
//!
//! A relay that terminates the client's socket hides the client's address
//! from the target, which then sees the relay's. D443's analysis checks the
//! EAS's `EAS-EXEC src=` against the UE's address, so the relay can bind each
//! flow's upstream socket to `127.<b2>.<b3>.<b4>` of the client's IPv4
//! address instead: UE `10.45.0.2` reaches the EAS from `127.45.0.2`. On Linux
//! every 127/8 address is local on `lo`, so binding one needs no privilege.
//! The mapping is opt-in and Linux-only (refused elsewhere), and the analysis
//! maps an address back only when the relay's route line says
//! `src_map=loopback24`, so an unmapped run is never misread.
//!
//! Two clients that differ only in their first octet would share a mapped
//! address; the relay refuses the second while the first is active.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr};

/// The loopback address a client is mapped to, if it has an IPv4 address
/// (an IPv4-mapped IPv6 address counts).
pub fn loopback24(client: IpAddr) -> Option<Ipv4Addr> {
    let v4 = match client {
        IpAddr::V4(a) => a,
        IpAddr::V6(a) => a.to_ipv4_mapped()?,
    };
    let [_, b, c, d] = v4.octets();
    Some(Ipv4Addr::new(127, b, c, d))
}

/// Why a client cannot be mapped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MapError {
    /// Not an IPv4 client.
    NotIpv4(IpAddr),
    /// Another active client already has this mapped address.
    Conflict {
        client: IpAddr,
        mapped: Ipv4Addr,
        holder: IpAddr,
    },
}

/// The mapped addresses in use, with the client holding each and how many of
/// its flows do.
#[derive(Debug, Default)]
pub struct MapTable {
    in_use: HashMap<Ipv4Addr, (IpAddr, usize)>,
}

impl MapTable {
    /// Map `client` for one more flow.
    pub fn acquire(&mut self, client: IpAddr) -> Result<Ipv4Addr, MapError> {
        let mapped = loopback24(client).ok_or(MapError::NotIpv4(client))?;
        let canonical = canonical(client);
        match self.in_use.get_mut(&mapped) {
            Some((holder, n)) if *holder == canonical => {
                *n += 1;
                Ok(mapped)
            }
            Some((holder, _)) => Err(MapError::Conflict {
                client: canonical,
                mapped,
                holder: *holder,
            }),
            None => {
                self.in_use.insert(mapped, (canonical, 1));
                Ok(mapped)
            }
        }
    }

    /// One of `client`'s flows has ended.
    pub fn release(&mut self, client: IpAddr) {
        let Some(mapped) = loopback24(client) else {
            return;
        };
        if let Some((holder, n)) = self.in_use.get_mut(&mapped) {
            if *holder == canonical(client) {
                *n -= 1;
                if *n == 0 {
                    self.in_use.remove(&mapped);
                }
            }
        }
    }

    pub fn len(&self) -> usize {
        self.in_use.len()
    }

    pub fn is_empty(&self) -> bool {
        self.in_use.is_empty()
    }
}

fn canonical(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(a) => a.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        v4 @ IpAddr::V4(_) => v4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn a_client_maps_to_127_and_its_low_three_octets() {
        assert_eq!(
            loopback24(ip("10.45.0.2")),
            Some(Ipv4Addr::new(127, 45, 0, 2))
        );
        assert_eq!(
            loopback24(ip("172.17.3.9")),
            Some(Ipv4Addr::new(127, 17, 3, 9))
        );
        assert_eq!(
            loopback24(ip("::ffff:10.45.0.2")),
            Some(Ipv4Addr::new(127, 45, 0, 2))
        );
        assert_eq!(loopback24(ip("2001:db8::1")), None);
    }

    #[test]
    fn a_client_holds_its_address_until_its_last_flow_ends() {
        let mut t = MapTable::default();
        let a = ip("10.45.0.2");
        assert_eq!(t.acquire(a), Ok(Ipv4Addr::new(127, 45, 0, 2)));
        assert_eq!(
            t.acquire(a),
            Ok(Ipv4Addr::new(127, 45, 0, 2)),
            "a second flow"
        );
        t.release(a);
        assert_eq!(t.len(), 1);
        t.release(a);
        assert!(t.is_empty());
    }

    #[test]
    fn two_clients_that_share_a_mapped_address_are_refused() {
        let mut t = MapTable::default();
        t.acquire(ip("10.45.0.2")).unwrap();
        assert_eq!(
            t.acquire(ip("11.45.0.2")),
            Err(MapError::Conflict {
                client: ip("11.45.0.2"),
                mapped: Ipv4Addr::new(127, 45, 0, 2),
                holder: ip("10.45.0.2"),
            })
        );
        // A release by the refused client changes nothing.
        t.release(ip("11.45.0.2"));
        assert_eq!(t.len(), 1);
        t.release(ip("10.45.0.2"));
        t.acquire(ip("11.45.0.2")).unwrap();
    }

    #[test]
    fn an_ipv6_client_is_not_mapped() {
        let mut t = MapTable::default();
        assert_eq!(
            t.acquire(ip("2001:db8::1")),
            Err(MapError::NotIpv4(ip("2001:db8::1")))
        );
        // The v4-mapped form is the same client as its v4 address.
        t.acquire(ip("::ffff:10.45.0.2")).unwrap();
        t.acquire(ip("10.45.0.2")).unwrap();
        t.release(ip("10.45.0.2"));
        t.release(ip("::ffff:10.45.0.2"));
        assert!(t.is_empty());
    }
}
