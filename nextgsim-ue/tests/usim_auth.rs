//! `usim-auth` in a running `nr-ue` (nextgcore #3866): from the socket of nr-cli to the NAS task and
//! back, and nothing of the answer in the log.
#![cfg(unix)]

mod nr_ue;

use nextgsim_crypto::milenage::Milenage;
use nr_ue::{ask, start};

/// K and OPc of `config/ue.yaml`
const K: u128 = 0x465B_5CE8_B199_B49F_AA5F_0A2E_E238_A6BC;
const OPC: u128 = 0xE8ED_289D_EBA9_52E4_283B_54E8_8E6D_834D;
const RAND: u128 = 0x0123_4567_89AB_CDEF_0011_2233_4455_6677;

fn hex(octets: &[u8]) -> String {
    octets.iter().map(|octet| format!("{octet:02x}")).collect()
}

#[test]
fn the_answers_are_right_and_not_in_the_log() {
    let (ue, port, log) = start("999700000038664", "\nims: {enabled: true}\n");
    let m = Milenage::new(&K.to_be_bytes(), &OPC.to_be_bytes());
    let rand = RAND.to_be_bytes();
    let (sqn, amf) = ([0, 0, 0, 0, 1, 0], [0, 0]);
    let conceal = |ak: [u8; 6]| -> [u8; 6] { std::array::from_fn(|i| sqn[i] ^ ak[i]) };
    let mut autn = [&conceal(m.f5(&rand))[..], &amf, &m.f1(&rand, &sqn, &amf)].concat();
    let command = |autn: &[u8]| format!("usim-auth {} {}", hex(&rand), hex(autn));

    let keys = [&m.f2(&rand)[..], &m.f3(&rand), &m.f4(&rand)].map(hex);
    let auts = [
        &conceal(m.f5_star(&rand))[..],
        &m.f1_star(&rand, &sqn, &[0, 0]),
    ]
    .concat();
    let [res, ck, ik] = &keys;
    let success = format!(r#"{{"result":"success","res":"{res}","ck":"{ck}","ik":"{ik}"}}"#);
    assert_eq!(ask(port, &command(&autn)), Ok(success));
    let auts = hex(&auts);
    let failure = format!(r#"{{"result":"synchronisation-failure","auts":"{auts}"}}"#);
    assert_eq!(ask(port, &command(&autn)), Ok(failure));
    autn[15] ^= 1;
    let mac_failure = r#"{"result":"mac-failure"}"#.to_string();
    assert_eq!(ask(port, &command(&autn)), Ok(mac_failure));
    let error = ask(port, "usim-auth 00").expect_err("too short");
    assert!(error.contains("usage"), "{error}");

    drop(ue);
    let log = std::fs::read(log).expect("the log");
    let log = String::from_utf8_lossy(&log).to_lowercase();
    assert!(log.contains("challenge for the ims: success"), "{log}");
    assert!(log.contains("trace") || log.contains("debug"), "{log}");
    for secret in keys.iter().chain([&auts]) {
        let first: Vec<u8> = (0..4)
            .map(|i| u8::from_str_radix(&secret[2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        let lists = [format!("{first:?}"), format!("{first:02x?}")];
        let lists = lists.map(|list| list.trim_matches(['[', ']']).to_string());
        for form in [secret[..8].to_string(), lists[0].clone(), lists[1].clone()] {
            assert!(!log.contains(&form), "in the log: {form}");
        }
    }
}

#[test]
fn without_ims_the_usim_does_not_answer() {
    let (_ue, port, _log) = start("999700000038665", "");
    let zeros = "0".repeat(32);
    let error = ask(port, &format!("usim-auth {zeros} {zeros}")).expect_err("IMS is off");
    assert!(error.contains("IMS is off"), "{error}");
}
