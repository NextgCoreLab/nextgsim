use super::super::tests::{
    build_auth_request_pdu, build_autn, first_sent_pdu, state_file_config, test_identity,
};
use super::*;
use nextgsim_common::config::ImsConfig;

// TS 35.207, test set 1
const RAND: &str = "23553cbe9637a89d218ae64dae47bf35";
const SUCCESS: &str = concat!(
    r#"{"result":"success","res":"a54211d5e3ba50bf","ck":"b40ba9a3c58b2a05bbf0d987b21bf8cb","#,
    r#""ik":"f769bcd751044604127672711c6d3441"}"#
);

fn ue(ims: bool) -> MmOrchestrator {
    let config = UeConfig {
        ims: ImsConfig { enabled: ims },
        ..UeConfig::default()
    };
    MmOrchestrator::from_config(test_identity(), &config)
}

fn challenge(sqn: [u8; 6], amf: [u8; 2]) -> UsimChallenge {
    let input = format!("usim-auth {RAND} {}", hex(&build_autn(sqn, amf)));
    UsimChallenge::parse(&input)
        .expect("the command")
        .expect("a challenge")
}

fn ask(orch: &mut MmOrchestrator, challenge: &UsimChallenge) -> String {
    let answer = orch.usim_authenticate(challenge);
    answer.expect("an answer").to_json()
}

/// The SQN_MS that the home network finds in `answer` (TS 33.102 §6.3.5), after a check of MAC-S.
fn sqn_ms(answer: &str) -> [u8; 6] {
    let start = r#"{"result":"synchronisation-failure","auts":""#;
    let auts = answer.strip_prefix(start).expect("a failure");
    let auts = auts.strip_suffix("\"}").expect("the end");
    assert_eq!(auts.len(), 28);
    let auts: Vec<u8> = (0..14)
        .map(|i| u8::from_str_radix(&auts[2 * i..2 * i + 2], 16).expect("hex"))
        .collect();
    let identity = test_identity();
    let m = Milenage::new(&identity.k, &identity.opc);
    let rand = octets(RAND).expect("RAND");
    // AK* of TS 35.207, test set 1
    let ak_star = [0x45, 0x1e, 0x8b, 0xec, 0xa4, 0x3b];
    let sqn = std::array::from_fn(|i| auts[i] ^ ak_star[i]);
    assert_eq!(auts[6..], m.f1_star(&rand, &sqn, &[0, 0]), "MAC-S");
    sqn
}

#[test]
fn a_challenge_is_good_once() {
    let mut orch = ue(true);
    // The separation bit of the AMF field is for the 5G authentication alone.
    for (last, amf) in [(1, [0, 0]), (2, [0x80, 0]), (9, [0xb9, 0xb9])] {
        let sqn = [0, 0, 0, 0, 0, last];
        let challenge = challenge(sqn, amf);
        assert_eq!(ask(&mut orch, &challenge), SUCCESS);
        assert_eq!(sqn_ms(&ask(&mut orch, &challenge)), sqn, "the same again");
    }
    let old = challenge([0, 0, 0, 0, 0, 8], [0, 0]);
    assert_eq!(sqn_ms(&ask(&mut orch, &old)), [0, 0, 0, 0, 0, 9]);
    let far = challenge([0x10, 0, 0, 0, 0, 0], [0, 0]);
    assert_eq!(sqn_ms(&ask(&mut orch, &far)), [0, 0, 0, 0, 0, 9]);
    let next = challenge([0, 0, 0, 0, 0, 10], [0, 0]);
    assert_eq!(ask(&mut orch, &next), SUCCESS, "after the failures");
}

/// A wrong bit anywhere in the AUTN or the RAND, also with an old SQN: no AUTS and no key.
#[test]
fn a_wrong_mac_changes_nothing() {
    let mut orch = ue(true);
    let good = challenge([0, 0, 0, 0, 0, 1], [0, 0]);
    for i in 0..16 {
        let (mut autn, mut rand) = (good.clone(), good.clone());
        autn.autn[i] ^= 1;
        rand.rand[i] ^= 1;
        for wrong in [autn, rand] {
            assert_eq!(ask(&mut orch, &wrong), r#"{"result":"mac-failure"}"#, "{i}");
        }
    }
    assert_eq!(ask(&mut orch, &good), SUCCESS);
    let mut old = good;
    old.autn[15] ^= 1;
    assert_eq!(ask(&mut orch, &old), r#"{"result":"mac-failure"}"#);
}

/// One SQN for both networks: what the one has used is old for the other.
#[test]
fn the_registration_and_the_ims_share_the_sqn() {
    let sqn = |last| [0, 0, 0, 0, 0, last];
    let message_type = |orch: &mut MmOrchestrator, last| {
        orch.forget_res_star();
        let outs = orch.handle_downlink(&build_auth_request_pdu(sqn(last), [0x80, 0]));
        first_sent_pdu(&outs)[2]
    };
    let mut orch = ue(true);
    let response = u8::from(MmMessageType::AuthenticationResponse);
    let failure = u8::from(MmMessageType::AuthenticationFailure);
    assert_eq!(message_type(&mut orch, 5), response);
    let answer = ask(&mut orch, &challenge(sqn(5), [0, 0]));
    assert_eq!(sqn_ms(&answer), sqn(5));
    assert_eq!(ask(&mut orch, &challenge(sqn(6), [0, 0])), SUCCESS);
    assert_eq!(message_type(&mut orch, 6), failure);
    assert_eq!(message_type(&mut orch, 7), response);
}

/// The keys, the state and the next message of the registration stay as they are.
#[test]
fn a_challenge_for_the_ims_leaves_the_registration_alone() {
    let mut orch = super::super::tests::establish_security_context_with(ue(true));
    let view = |orch: &MmOrchestrator| {
        let keys = orch.security_context().keys();
        let secrets = (keys.kausf().copied(), keys.kamf().copied());
        let counts = orch.security_context().uplink_count().to_u32();
        (secrets, counts, orch.res_star, orch.auth_failure_count)
    };
    let (before, state) = (view(&orch), orch.state().mm_substate());
    let current = sqn_to_u64(&orch.sqn_ms);
    let next = (current + 1).to_be_bytes();
    let next = std::array::from_fn(|i| next[i + 2]);
    assert_eq!(ask(&mut orch, &challenge(next, [0, 0])), SUCCESS);
    sqn_ms(&ask(&mut orch, &challenge(next, [0, 0])));
    assert!(view(&orch) == before);
    assert_eq!(orch.state().mm_substate(), state);
}

/// A restarted UE does not take the challenge again (#861).
#[test]
fn the_sqn_is_in_the_state_file() {
    let (mut config, path) = state_file_config("usim-auth-3866");
    config.ims.enabled = true;
    let mut orch = MmOrchestrator::from_config(test_identity(), &config);
    let sqn = [0, 0, 0, 0, 0, 3];
    assert_eq!(ask(&mut orch, &challenge(sqn, [0, 0])), SUCCESS);
    let stored = UeStateSnapshot::load(&path)
        .expect("loads")
        .expect("a file");
    assert_eq!(stored.sqn_ms, sqn);
    let mut restarted = MmOrchestrator::from_config(test_identity(), &config);
    assert_eq!(sqn_ms(&ask(&mut restarted, &challenge(sqn, [0, 0]))), sqn);
    UeStateSnapshot::remove(&path).expect("removed");
}

#[test]
fn without_ims_or_a_usim_there_is_no_answer() {
    let challenge = challenge([0, 0, 0, 0, 0, 1], [0, 0]);
    let error = ue(false).usim_authenticate(&challenge).expect_err("off");
    assert!(error.contains("IMS is off"), "{error}");
    let mut orch = ue(true);
    orch.usim_invalid = true;
    let error = orch.usim_authenticate(&challenge).expect_err("no USIM");
    assert!(error.contains("no valid USIM"), "{error}");
    assert_eq!(orch.sqn_ms, [0; 6]);
}

#[test]
fn the_command() {
    assert_eq!(UsimChallenge::parse("status"), None);
    assert_eq!(UsimChallenge::parse(""), None);
    let autn = "000102030405060708090A0B0C0D0E0F";
    let good = UsimChallenge::parse(&format!("USIM-auth  {RAND}\t{autn}\n"));
    let good = good.expect("the command").expect("a challenge");
    assert_eq!(good.rand[..2], [0x23, 0x55]);
    assert_eq!(good.autn, std::array::from_fn(|i| i as u8));
    for wrong in [
        "usim-auth".to_string(),
        format!("usim-auth {RAND}"),
        format!("usim-auth {RAND} {autn} 00"),
        format!("usim-auth {RAND} {}", &autn[1..]),
        format!("usim-auth {RAND} {autn}0"),
        format!("usim-auth {RAND} +{}", &autn[1..]),
        format!("usim-auth {RAND} g{}", &autn[1..]),
        format!("usim-auth {RAND} \u{e9}{}", &autn[2..]),
    ] {
        let error = UsimChallenge::parse(&wrong).expect("the command");
        let error = error.expect_err(&wrong);
        assert!(error.starts_with("usage: usim-auth"), "{error}");
        assert!(!error.contains(&RAND[..8]), "{error}");
    }
}
