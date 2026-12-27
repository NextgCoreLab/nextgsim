use super::super::tests::{
    build_registration_accept_pdu, establish_security_context, protect_downlink,
};
use super::super::{derive_kgnb, MmOutput, RrcConnectionEvent, ACCESS_TYPE_3GPP};
use super::*;
use nextgsim_crypto::kdf::KAMF_PRIME_DIRECTION_HANDOVER;
use nextgsim_nas::security::{compute_container_mac, CipheringAlgorithm};

fn registered() -> MmOrchestrator {
    let mut orch = establish_security_context();
    let accept = protect_downlink(&orch, &build_registration_accept_pdu(true), 1);
    orch.handle_downlink(&accept);
    assert!(orch.state().is_registered());
    orch
}

/// The security context of the target AMF, and its NAS container, from the context `source` of
/// the UE. It uses the downlink COUNT after the last one.
fn target(
    source: &NasSecurityContext,
    (enc, int): (u8, u8),
    has_new_kamf: bool,
) -> (NasSecurityContext, Vec<u8>) {
    let mut sec = source.clone();
    let count = source.downlink_count().to_u32() + 1;
    if has_new_kamf {
        let kamf = derive_kamf_prime(
            source.keys().kamf().unwrap(),
            KAMF_PRIME_DIRECTION_HANDOVER,
            count,
        );
        sec.keys_mut().set_kamf(&kamf);
        sec.reset_counts();
    } else {
        sec.set_downlink_count(NasCount::from_u32(count));
    }
    let ciphering = CipheringAlgorithm::try_from(enc).unwrap();
    let integrity = IntegrityAlgorithm::try_from(int).unwrap();
    sec.derive_nas_keys(ciphering, integrity).unwrap();
    let flags = sec.nas_ksi().encode() | if has_new_kamf { KACF } else { 0 };
    let value = container(&sec, &[enc << 4 | int, flags, count as u8]);
    (sec, value)
}

fn container(sec: &NasSecurityContext, contents: &[u8]) -> Vec<u8> {
    let key = sec.keys().knas_int().unwrap();
    let mac = compute_container_mac(sec.integrity_algorithm(), key, contents);
    [&mac[..], contents].concat()
}

fn same(a: &NasSecurityContext, b: &NasSecurityContext) -> bool {
    let of = |s: &NasSecurityContext| {
        (
            s.keys().kamf().copied(),
            s.keys().knas_int().copied(),
            s.keys().knas_enc().copied(),
            s.algorithms(),
            s.nas_ksi(),
            s.uplink_count().to_u32(),
            s.downlink_count().to_u32(),
        )
    };
    of(a) == of(b)
}

/// The UE takes the context that the target AMF made, for each combination, and both
/// understand the next message of the other.
#[test]
fn a_container_gives_the_context_of_the_target_1041() {
    for (algorithms, has_new_kamf) in [
        ((2, 2), true),
        ((1, 1), true),
        ((1, 1), false),
        ((2, 2), false),
    ] {
        let what = format!("{algorithms:?} {has_new_kamf}");
        let mut orch = registered();
        let source = orch.security_context().clone();
        let of_smc = orch.security_mode_kgnb();
        let (amf, value) = target(&source, algorithms, has_new_kamf);

        let keys = orch.take_handover_container(&value).expect(&what);
        assert!(same(orch.security_context(), &amf), "{what}");
        assert_eq!(&keys.kamf, amf.keys().kamf().unwrap(), "{what}");
        let expected = match has_new_kamf {
            true => Some(derive_kgnb(&keys.kamf, u32::MAX, ACCESS_TYPE_3GPP)),
            false => of_smc,
        };
        assert_eq!(keys.security_mode_kgnb, expected, "{what}");
        orch.handover_ended(true);
        assert_eq!(orch.security_mode_kgnb(), expected, "{what}");
        // Not back any more
        orch.on_rrc_connection_event(RrcConnectionEvent::RadioLinkFailure);
        assert_eq!(orch.security_context().keys().kamf(), Some(&keys.kamf));

        let mut orch = registered();
        let (amf, value) = target(orch.security_context(), algorithms, has_new_kamf);
        orch.take_handover_container(&value).expect(&what);
        let sqn = amf.downlink_count().sqn + 1;
        let accept = protect_downlink(&orch, &build_registration_accept_pdu(true), sqn);
        let outs = orch.handle_downlink(&accept);
        assert_eq!(orch.security_context().downlink_count().sqn, sqn, "{what}");
        let sent = outs.iter().find_map(|out| match out {
            MmOutput::SendNasPdu(pdu) => Some(pdu.clone()),
            _ => None,
        });
        let sent = sent.expect("a REGISTRATION COMPLETE");
        assert_eq!(sent[6], amf.uplink_count().sqn, "{what}");
    }
}

/// What is not from the target AMF, or not for this UE, changes nothing.
#[test]
fn an_invalid_container_leaves_the_context_1041() {
    let mut orch = registered();
    let source = orch.security_context().clone();
    let (_, good) = target(&source, (2, 2), true);
    let mut cases = vec![("nothing", vec![]), ("short", good[..6].to_vec())];
    for (what, at, bits) in [
        ("MAC", 0, 1),
        ("algorithms", 4, 0x33),
        ("KACF", 5, KACF),
        ("sequence number", 6, 4),
    ] {
        let mut bad = good.clone();
        bad[at] ^= bits;
        cases.push((what, bad));
    }
    // With a MAC that is right.
    let (sec, _) = target(&source, (2, 2), false);
    let ksi = source.nas_ksi().encode();
    let next = good[6];
    cases.push(("used COUNT", container(&sec, &[0x22, ksi, next - 1])));
    cases.push(("other ngKSI", container(&sec, &[0x22, ksi ^ 1, next])));
    cases.push(("mapped", container(&sec, &[0x22, ksi ^ 8, next])));
    let mut null = sec.clone();
    null.derive_nas_keys(CipheringAlgorithm::Nea0, IntegrityAlgorithm::Nia0)
        .unwrap();
    cases.push(("NIA0", container(&null, &[0x00, ksi, next])));
    for (what, value) in cases {
        assert!(orch.take_handover_container(&value).is_err(), "{what}");
        assert!(same(orch.security_context(), &source), "{what}");
    }
    let (ea, ia) = (orch.identity.ea_cap, orch.identity.ia_cap);
    for (ea, ia) in [(ea & !0x20, ia), (ea, ia & !0x20)] {
        (orch.identity.ea_cap, orch.identity.ia_cap) = (ea, ia);
        assert!(orch.take_handover_container(&good).is_err());
    }
    assert!(same(orch.security_context(), &source));

    (orch.identity.ea_cap, orch.identity.ia_cap) = (ea, ia);
    assert!(orch.take_handover_container(&good).is_ok());
}

/// The MAC is over all octets, also those of a later release.
#[test]
fn a_longer_container_is_read_1041() {
    let mut orch = registered();
    let (sec, value) = target(orch.security_context(), (2, 2), true);
    let value = container(&sec, &[&value[4..], &[0xAB, 0xCD]].concat());
    assert!(orch.take_handover_container(&value).is_ok());
}

/// After a failed handover the context of the source is in use, and neither the downlink COUNT
/// of the container nor an uplink COUNT under the same K_AMF is used twice.
#[test]
fn a_failed_handover_brings_the_context_back_1041() {
    for has_new_kamf in [true, false] {
        for by_event in [true, false] {
            let mut orch = registered();
            let source = orch.security_context().clone();
            let of_smc = orch.security_mode_kgnb();
            let (_, value) = target(&source, (1, 1), has_new_kamf);
            orch.take_handover_container(&value).unwrap();
            orch.sec.increment_uplink_count().unwrap();
            if by_event {
                orch.on_rrc_connection_event(RrcConnectionEvent::RadioLinkFailure);
            } else {
                orch.handover_ended(false);
            }
            let now = orch.security_context();
            assert_eq!(now.keys().kamf(), source.keys().kamf());
            assert_eq!(now.keys().knas_int(), source.keys().knas_int());
            assert_eq!(now.algorithms(), source.algorithms());
            let used = u32::from(!has_new_kamf);
            let uplink = source.uplink_count().to_u32() + used;
            assert_eq!(now.uplink_count().to_u32(), uplink);
            assert_eq!(orch.security_mode_kgnb(), of_smc);
            assert!(orch.take_handover_container(&value).is_err(), "again");
        }
    }
}

/// A context that is gone does not come back with the end of the handover.
#[test]
fn a_deleted_context_stays_deleted_1041() {
    let mut orch = registered();
    let (_, value) = target(orch.security_context(), (2, 2), true);
    orch.take_handover_container(&value).unwrap();
    orch.sec.reset();
    orch.handover_ended(false);
    assert!(!orch.security_context().is_active());
}

#[test]
fn the_keys_are_not_printed_1041() {
    let keys = HandoverKeys {
        kamf: [0xA5; 32],
        security_mode_kgnb: Some([0xB6; 32]),
    };
    assert_eq!(format!("{keys:?}"), "HandoverKeys { .. }");
}

/// Values from HMAC-SHA-256 and AES-CMAC of other software, for TS 33.501 A.13 (DIRECTION 1),
/// A.8, A.9 and §6.9.2.3.3.
#[test]
fn a_container_made_elsewhere_is_taken_1041() {
    let hex = |s: &str| -> [u8; 32] {
        std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
    };
    let mut orch = registered();
    let sec = &mut orch.sec;
    sec.keys_mut()
        .set_kamf(&std::array::from_fn(|octet| octet as u8));
    sec.set_nas_ksi(NasKeySetIdentifier::decode(1).unwrap());
    sec.set_downlink_count(NasCount::from_u32(0x0104));
    let value = [0xE8, 0x25, 0x27, 0xB9, 0x22, 0x11, 0x05];
    let keys = orch.take_handover_container(&value).expect("valid");
    let kamf = "e5861a3699c19423d4a200d5b0898d99250cf01225ac515d1fb5dc8d69aa7731";
    let kgnb = "56a9ecc6c4f52c8e1b2dbf81a7c729d0a22d52638ade0d469e292fcfaeac581d";
    assert_eq!(keys.kamf, hex(kamf));
    assert_eq!(keys.security_mode_kgnb, Some(hex(kgnb)));
}
