use super::*;
use nextgsim_nas::messages::sm::qos::PacketFilterComponent;

const IPV4: PduSessionTypeValue = PduSessionTypeValue::Ipv4;
const UNSTRUCTURED: PduSessionTypeValue = PduSessionTypeValue::Unstructured;
const NO_FLOWS: &[u8] = &[];

const CREATE: u8 = 0x20;
const DELETE: u8 = 0x40;
const ADD: u8 = 0x60;
const REPLACE: u8 = 0x80;
const REMOVE: u8 = 0xa0;
const KEEP: u8 = 0xc0;
const DEFAULT: u8 = 0x10;

/// A rule with one filter for each protocol number, filter identifiers from 1.
fn rule(id: u8, code: u8, protocols: &[u8], precedence: u8, qfi: u8) -> Vec<u8> {
    let mut body = vec![code | protocols.len() as u8];
    for (i, protocol) in protocols.iter().enumerate() {
        body.extend([0x31 + i as u8, 2, 0x30, *protocol]);
    }
    body.extend([precedence, qfi]);
    raw(id, &body)
}

fn raw(id: u8, body: &[u8]) -> Vec<u8> {
    let mut ie = vec![id, 0, body.len() as u8];
    ie.extend_from_slice(body);
    ie
}

/// The default rule 1: match-all, precedence 255, QFI 9
fn default_rule() -> Vec<u8> {
    raw(1, &[CREATE | DEFAULT | 1, 0x31, 1, 1, 255, 9])
}

/// Deletes filters
fn remove(id: u8, dqr: u8, filters: &[u8]) -> Vec<u8> {
    let mut body = vec![REMOVE | dqr | filters.len() as u8];
    body.extend_from_slice(filters);
    raw(id, &body)
}

/// A new description of flow `qfi` with this 5QI and, for a GBR flow, 1 Mbit/s for all
fn flow(qfi: u8, five_qi: u8, rates: bool) -> Vec<u8> {
    let mut ie = vec![qfi, 0x20, 0x40 | if rates { 5 } else { 1 }, 1, 1, five_qi];
    if rates {
        (2..=5).for_each(|id| ie.extend([id, 3, 6, 0, 1]));
    }
    ie
}

type Applied = Result<(SessionQos, Option<QosDeletions>), QosRefusal>;

fn accept(
    rules: &[Vec<u8>],
    flows: &[Vec<u8>],
) -> Result<(SessionQos, Option<QosDeletions>), SmCause> {
    SessionQos::from_accept(IPV4, &rules.concat(), Some(&flows.concat()))
}

/// The default rule, and rule 2 for UDP to flow 5, precedence 10
fn session() -> SessionQos {
    let rules = [default_rule(), rule(2, CREATE, &[17], 10, 5)];
    let (qos, deletions) = accept(&rules, &[flow(9, 9, false), flow(5, 7, false)]).unwrap();
    assert_eq!(deletions, None);
    qos
}

fn command(rules: &[Vec<u8>], flows: &[Vec<u8>]) -> Applied {
    let rules = (!rules.is_empty()).then(|| rules.concat());
    let flows = (!flows.is_empty()).then(|| flows.concat());
    session().after_command(IPV4, rules.as_deref(), flows.as_deref())
}

fn ids(qos: &SessionQos) -> Vec<u8> {
    qos.rules().iter().map(|r| r.id).collect()
}

fn protocols(rule: &AuthorizedQosRule) -> Vec<u8> {
    let of = |f: &PacketFilter| match f.components[..] {
        [PacketFilterComponent::Protocol(p)] => p,
        _ => panic!("{f:?}"),
    };
    rule.filters.iter().map(of).collect()
}

fn asks(rules: &[u8], flows: &[u8], cause: SmCause) -> Option<QosDeletions> {
    Some(QosDeletions {
        cause,
        rules: rules.to_vec(),
        flows: flows.to_vec(),
        default_rule_filters: None,
    })
}

#[test]
fn an_accept_gives_the_rules_in_order_of_precedence() {
    let qos = session();
    assert_eq!(ids(&qos), [2, 1]);
    let five_qis: Vec<_> = qos.flows().iter().map(|(q, p)| (*q, p.five_qi)).collect();
    assert_eq!(five_qis, [(5, Some(7)), (9, Some(9))]);
}

#[test]
fn an_accept_with_a_wrong_default_rule_ends_the_session() {
    let second_default = rule(2, CREATE | DEFAULT, &[17], 10, 5);
    let match_all = raw(2, &[CREATE | 1, 0x31, 1, 1, 10, 5]);
    let two_ids = raw(
        1,
        &[
            CREATE | DEFAULT | 2,
            0x31,
            2,
            0x30,
            6,
            0x31,
            2,
            0x30,
            17,
            255,
            9,
        ],
    );
    let reversed_ports = raw(
        1,
        &[CREATE | DEFAULT | 1, 0x31, 5, 0x51, 0, 9, 0, 8, 255, 9],
    );
    let gbr_default = raw(1, &[CREATE | DEFAULT | 1, 0x31, 1, 1, 255, 1]);
    let cases = [
        (vec![default_rule(), second_default], SEMANTIC),
        (vec![rule(2, CREATE, &[17], 10, 5)], SEMANTIC),
        (
            vec![default_rule(), rule(2, CREATE, &[17], 255, 5)],
            SEMANTIC,
        ),
        (vec![default_rule(), match_all], SEMANTIC),
        (
            vec![default_rule(), rule(1, CREATE, &[17], 10, 5)],
            SEMANTIC,
        ),
        (vec![rule(1, ADD | DEFAULT, &[17], 10, 5)], SEMANTIC),
        (vec![rule(1, CREATE | DEFAULT, &[], 255, 9)], SYNTACTICAL),
        (vec![two_ids], SmCause::SyntacticalErrorsInPacketFilters),
        (vec![reversed_ports], SmCause::SemanticErrorsInPacketFilters),
        (vec![gbr_default], SYNTACTICAL),
        (vec![], SEMANTIC),
    ];
    for (rules, cause) in cases {
        assert_eq!(accept(&rules, &[]), Err(cause), "{rules:02x?}");
    }
    let no_rates = accept(&[default_rule()], &[flow(9, 1, false)]);
    assert_eq!(no_rates, Err(SYNTACTICAL), "a GBR flow without rates");
}

#[test]
fn an_accept_with_another_wrong_rule_keeps_the_session_and_asks_to_delete_it() {
    let reserved = raw(2, &[CREATE | 1, 0x31, 1, 0x02, 10, 5]);
    let cases = [
        (rule(2, REPLACE, &[17], 10, 5), SEMANTIC),
        (rule(2, CREATE, &[], 10, 5), SYNTACTICAL),
        (reserved, SmCause::SyntacticalErrorsInPacketFilters),
        (rule(2, CREATE, &[17], 10, 1), SYNTACTICAL), // GBR, no description
    ];
    for (wrong, cause) in cases {
        let (qos, deletions) = accept(&[default_rule(), wrong], &[]).unwrap();
        assert_eq!(ids(&qos), [1]);
        assert_eq!(deletions, asks(&[2], &[], cause));
    }
    // A GBR flow without rates goes with its rule
    let rules = [default_rule(), rule(2, CREATE, &[17], 10, 5)];
    let (qos, deletions) = accept(&rules, &[flow(5, 1, false)]).unwrap();
    assert_eq!(ids(&qos), [1]);
    assert_eq!(deletions, asks(&[2], &[5], SYNTACTICAL));
    // A description that is not a new one
    let (_, deletions) = accept(&[default_rule()], &[vec![5, 0x60, 1, 1, 1, 7]]).unwrap();
    assert_eq!(deletions, asks(&[], &[5], SEMANTIC));
}

#[test]
fn a_command_adds_changes_and_deletes_rules() {
    let (qos, none) = command(&[rule(3, CREATE, &[6], 20, 9)], &[]).unwrap();
    assert_eq!((ids(&qos), none), (vec![2, 3, 1], None));

    let (qos, _) = command(&[rule(2, KEEP, &[], 30, 9)], &[]).unwrap();
    assert_eq!((qos.rules()[0].precedence, qos.rules()[0].qfi), (30, 9));
    assert_eq!(protocols(&qos.rules()[0]), [17]);

    let add = raw(2, &[ADD | 1, 0x32, 2, 0x30, 6]);
    let (qos, _) = command(&[add], &[]).unwrap();
    assert_eq!(protocols(&qos.rules()[0]), [17, 6]);
    assert_eq!(qos.rules()[0].precedence, 10, "not in the command");

    let same_id = raw(2, &[ADD | 1, 0x31, 2, 0x30, 6]);
    let (qos, _) = command(&[same_id], &[]).unwrap();
    assert_eq!(
        protocols(&qos.rules()[0]),
        [6],
        "it replaces the old filter 1"
    );

    let (qos, _) = command(&[rule(2, REPLACE, &[6, 33], 10, 5)], &[]).unwrap();
    assert_eq!(protocols(&qos.rules()[0]), [6, 33]);

    let two = [rule(2, REPLACE, &[6, 33], 10, 5), remove(2, 0, &[1, 9])];
    let (qos, none) = command(&two, &[]).unwrap();
    assert_eq!((protocols(&qos.rules()[0]), none), (vec![33], None));

    let (qos, none) = command(&[raw(2, &[DELETE]), raw(7, &[DELETE])], &[]).unwrap();
    assert_eq!((ids(&qos), none), (vec![1], None), "rule 7 was not there");

    let (qos, none) = command(&[rule(2, CREATE, &[6], 40, 9)], &[]).unwrap();
    assert_eq!((qos.rules()[0].precedence, none), (40, None), "replaced");
}

#[test]
fn a_command_changes_flow_descriptions() {
    let rate_only = vec![5, 0x60, 1, 4, 3, 6, 0, 2];
    let (qos, _) = command(&[], &[rate_only]).unwrap();
    let extended = qos.flow(5).unwrap();
    assert_eq!(
        (extended.five_qi, extended.mfbr_uplink),
        (Some(7), Some(2_000_000))
    );

    let (qos, _) = command(&[], &[vec![5, 0x60, 0x41, 4, 3, 6, 0, 2]]).unwrap();
    assert_eq!(qos.flow(5).unwrap().five_qi, None, "all were replaced");

    let (qos, none) = command(&[], &[vec![5, 0x40, 0], vec![44, 0x40, 0]]).unwrap();
    assert_eq!((qos.flow(5), none), (None, None));

    let gone = command(&[], &[vec![44, 0x60, 1, 1, 1, 7]]);
    assert_eq!(gone, Err(QosRefusal::Reject(SEMANTIC)));
}

#[test]
fn a_wrong_command_is_rejected() {
    let match_all_on = |code: u8, dqr: u8, id: u8| raw(id, &[code | dqr | 1, 0x32, 1, 1]);
    let cases = [
        (rule(2, KEEP | DEFAULT, &[], 10, 5), SEMANTIC),
        (rule(1, KEEP, &[], 255, 9), SEMANTIC),
        (rule(3, CREATE | DEFAULT, &[6], 20, 9), SEMANTIC),
        (rule(1, CREATE, &[6], 20, 9), SEMANTIC),
        (rule(7, KEEP, &[], 20, 9), SEMANTIC),
        (match_all_on(ADD, DEFAULT, 1), SEMANTIC),
        (match_all_on(ADD, 0, 2), SEMANTIC),
        (match_all_on(REPLACE, 0, 2), SEMANTIC),
        (rule(3, CREATE, &[], 20, 9), SYNTACTICAL),
        (raw(2, &[ADD]), SYNTACTICAL),
        (raw(2, &[REPLACE]), SYNTACTICAL),
        (raw(2, &[REMOVE]), SYNTACTICAL),
        (raw(2, &[DELETE | 1]), SYNTACTICAL),
        (rule(3, CREATE, &[6], 20, 1), SYNTACTICAL),
        (
            raw(2, &[ADD | 1, 0x32, 1, 0x02]),
            SmCause::SyntacticalErrorsInPacketFilters,
        ),
        (
            raw(2, &[ADD | 1, 0x32, 5, 0x51, 0, 9, 0, 8]),
            SmCause::SemanticErrorsInPacketFilters,
        ),
    ];
    for (rule, cause) in cases {
        assert_eq!(
            command(std::slice::from_ref(&rule), &[]),
            Err(QosRefusal::Reject(cause)),
            "{rule:02x?}"
        );
    }
    // The good rule in front of it is not used either
    let good_and_wrong = [rule(3, CREATE, &[6], 20, 9), rule(7, KEEP, &[], 20, 9)];
    assert_eq!(
        command(&good_and_wrong, &[]),
        Err(QosRefusal::Reject(SEMANTIC))
    );
    let two_new = [rule(3, CREATE, &[6], 20, 9), rule(4, CREATE, &[33], 20, 9)];
    assert_eq!(command(&two_new, &[]), Err(QosRefusal::Reject(SEMANTIC)));
    let lacks_rates = command(&[], &[flow(6, 1, false)]);
    assert_eq!(lacks_rates, Err(QosRefusal::Reject(SYNTACTICAL)));
}

#[test]
fn a_command_that_breaks_the_default_rule_ends_the_session() {
    let semantic = Err(QosRefusal::Release(SEMANTIC));
    assert_eq!(command(&[raw(1, &[DELETE])], &[]), semantic);
    assert_eq!(command(&[remove(1, DEFAULT, &[1])], &[]), semantic);
    assert_eq!(command(&[rule(3, CREATE, &[6], 255, 9)], &[]), semantic);
    let no_rates = command(&[], &[flow(9, 1, false)]);
    assert_eq!(no_rates, Err(QosRefusal::Release(SYNTACTICAL)));

    // The default rule moves to a GBR flow that has no description
    let moved = rule(1, KEEP | DEFAULT, &[], 255, 1);
    let alone = command(std::slice::from_ref(&moved), &[]);
    assert_eq!(alone, Err(QosRefusal::Reject(SYNTACTICAL)));
    let with_another = command(&[moved, rule(3, CREATE, &[6], 20, 9)], &[]);
    assert_eq!(
        with_another,
        Err(QosRefusal::CompleteThenRelease(SYNTACTICAL))
    );
}

#[test]
fn a_command_with_a_part_to_delete_is_used_without_it() {
    // The new rule has the precedence of the old rule 2
    let (qos, deletions) = command(&[rule(3, CREATE, &[6], 10, 9)], &[]).unwrap();
    assert_eq!(
        (ids(&qos), deletions),
        (vec![3, 1], asks(&[2], &[], SEMANTIC))
    );

    let (qos, deletions) = command(&[remove(2, 0, &[1])], &[]).unwrap();
    assert_eq!((ids(&qos), deletions), (vec![1], asks(&[2], &[], SEMANTIC)));

    let rules = [rule(3, CREATE, &[6], 20, 9), rule(4, CREATE, &[33], 30, 1)];
    let (qos, deletions) = command(&rules, &[]).unwrap();
    assert_eq!(ids(&qos), [2, 3, 1]);
    assert_eq!(
        deletions,
        asks(&[4], &[], SYNTACTICAL),
        "GBR, no description"
    );

    let rules = [rule(3, CREATE, &[6], 20, 6)];
    let flows = [flow(6, 1, false), flow(10, 8, false)];
    let (qos, deletions) = command(&rules, &flows).unwrap();
    assert_eq!((ids(&qos), qos.flow(6)), (vec![2, 1], None));
    assert_eq!(deletions, asks(&[3], &[6], SYNTACTICAL), "GBR, no rates");

    let (qos, none) = command(&rules, &[flow(6, 1, true)]).unwrap();
    assert_eq!(
        (ids(&qos), none),
        (vec![2, 3, 1], None),
        "GBR with its rates"
    );
}

#[test]
fn an_unstructured_session_has_only_a_default_rule_without_filters() {
    let bare = rule(1, CREATE | DEFAULT, &[], 255, 9);
    let (qos, none) = SessionQos::from_accept(UNSTRUCTURED, &bare, Some(NO_FLOWS)).unwrap();
    assert_eq!((ids(&qos), none), (vec![1], None));

    let (with_filter, deletions) =
        SessionQos::from_accept(UNSTRUCTURED, &default_rule(), None).unwrap();
    assert!(with_filter.rules()[0].filters.is_empty());
    let deletions = deletions.unwrap();
    assert_eq!(deletions.cause, SYNTACTICAL);
    let expected = vec![1, 0, 2, REMOVE | DEFAULT | 1, 1];
    assert_eq!(deletions.encode_rules(), Some(expected));
    assert_eq!(deletions.encode_flows(), None);

    let more = rule(2, CREATE, &[17], 10, 9);
    let (after, deletions) = qos
        .after_command(UNSTRUCTURED, Some(&more), Some(&flow(5, 7, false)))
        .unwrap();
    assert_eq!(after, qos);
    assert_eq!(deletions, asks(&[2], &[5], SEMANTIC));
}

#[test]
fn a_command_without_qos_changes_nothing() {
    assert_eq!(command(&[], &[]), Ok((session(), None)));
}
