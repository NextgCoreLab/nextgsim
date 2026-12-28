//! The digit order of a PLMN in NGAP (TS 38.413 §9.3.3.5), nextgcore #3738. The octets are
//! written by hand: 310/410 is `13 40 01` here, and `13 00 14` in NAS and in a TMGI.

use super::*;

const NGAP: [u8; 3] = [0x13, 0x40, 0x01];
const NAS: [u8; 3] = [0x13, 0x00, 0x14];
const AMF: i32 = 0;

/// An NG SETUP RESPONSE of nextgcore's AMF, with `plmn` in the GUAMI and the PLMN support.
fn ng_setup_response(plmn: [u8; 3]) -> Vec<u8> {
    let mut pdu = vec![
        0x20, 0x15, 0x00, 0x33, 0x00, 0x00, 0x04, 0x00, 0x01, 0x00, 0x0f, 0x06, 0x00, 0x6e, 0x65,
        0x78, 0x74, 0x67, 0x63, 0x6f, 0x72, 0x65, 0x2d, 0x61, 0x6d, 0x66, 0x00, 0x60, 0x00, 0x08,
        0x00, 0x00, 0x00, 0xf1, 0x10, 0x02, 0x00, 0x41, 0x00, 0x56, 0x40, 0x01, 0xff, 0x00, 0x50,
        0x00, 0x08, 0x00, 0x00, 0xf1, 0x10, 0x00, 0x00, 0x00, 0x08,
    ];
    pdu[32..35].copy_from_slice(&plmn);
    pdu[48..51].copy_from_slice(&plmn);
    pdu
}

/// How often the message has the PLMN in each order.
fn plmns(message: &[u8]) -> (usize, usize) {
    let count = |plmn| message.windows(3).filter(|octets| *octets == plmn).count();
    (count(NGAP), count(NAS))
}

/// NG Setup in both directions, the PWS restart and the location of a UE.
#[tokio::test]
async fn a_gnb_of_a_3_digit_mnc_has_the_order_of_ngap_3738() {
    let config = GnbConfig {
        plmn: Plmn::new(310, 410, true),
        ..test_config()
    };
    let (task_base, _app, _ngap, _rrc, _gtp, _rls, mut sctp) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let mut task = NgapTask::new(task_base);
    task.handle_association_up(AMF, 1, 8, 8).await;
    let sent = drain_sctp(&mut sctp);
    // The Global RAN Node ID and the Broadcast PLMN List.
    assert_eq!((sent.len(), plmns(&sent[0])), (1, (2, 0)));

    let response = OctetString::from_slice(&ng_setup_response(NGAP));
    task.handle_ngap_pdu(AMF, 0, response).await;
    let guami = &task.amf_contexts[&AMF].served_guami_list[0];
    assert_eq!(guami.guami.plmn_identity, NGAP);
    #[cfg(feature = "nextgsim-nkef")]
    assert!(crate::nkef::live::ngap_guami_key(NGAP, 2, 1, 0).starts_with("310-410-"));

    let nas = OctetString::from_slice(&[0x7e, 0x00, 0x41]);
    task.handle_initial_nas_delivery(61, nas, false, 3, None, Vec::new())
        .await;
    let sent = drain_sctp(&mut sctp);
    // PWS RESTART INDICATION: the cell, the gNB and the TAI. INITIAL UE MESSAGE: the NR CGI and
    // the TAI.
    let found: Vec<_> = sent.iter().map(|bytes| (bytes[1], plmns(bytes))).collect();
    assert_eq!(found, [(34, (3, 0)), (15, (2, 0))]);
}

/// Every PLMN that the gNB itself writes or reads is one of NGAP: only the UE and the AMF have
/// the order of NAS.
#[test]
fn the_gnb_uses_the_order_of_nas_nowhere_3738() {
    fn files(dir: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("the sources") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                files(&path, found);
            } else {
                found.push(path);
            }
        }
    }
    let mut found = Vec::new();
    let sources = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    files(std::path::Path::new(sources), &mut found);
    assert!(found.len() > 50);
    let order = ["nas", "octets"].join("_");
    for path in found {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(!text.contains(&order), "{}", path.display());
    }
}
