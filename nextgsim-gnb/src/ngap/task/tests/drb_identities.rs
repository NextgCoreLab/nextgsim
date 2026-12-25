//! The DRB identities of a UE's sessions (#988)

use super::qos_flows::{messages, reconfigurations, setup, Queue, UE};
use super::*;
use crate::tasks::RlsMessage;
use nextgsim_ngap::procedures::pdu_session_resource_notify::NotifyCause;
use nextgsim_rrc::codec::{decode_rrc, RadioBearerConfig};
use nextgsim_rrc::procedures::rrc_reconfiguration::decode_rrc_reconfiguration;

async fn set_up(task: &mut NgapTask) -> bool {
    let gnb_ip = "10.0.0.1".parse().expect("address");
    task.setup_one_pdu_session(UE, &setup(3, &[(1, 9)]), gnb_ip)
        .await
        .is_ok()
}

async fn release(task: &mut NgapTask) {
    let cause = NotifyCause::RadioResourcesNotAvailable;
    task.release_lost_sessions(UE, &[(3, cause)]).await;
}

/// The DRBs that the reconfigurations release and set up
fn signalled(rrc: &mut Queue<RrcMessage>) -> Vec<(Vec<u8>, Vec<u8>)> {
    reconfigurations(rrc)
        .iter()
        .map(|pdu| {
            let data = decode_rrc_reconfiguration(pdu).expect("decode");
            let rbc: RadioBearerConfig =
                decode_rrc(&data.radio_bearer_config.expect("DRBs")).expect("decode");
            let released = rbc.drb_to_release_list.map_or(Vec::new(), |l| l.0);
            let added = rbc.drb_to_add_mod_list.map_or(Vec::new(), |l| l.0);
            (
                released.iter().map(|id| id.0).collect(),
                added.iter().map(|drb| drb.drb_identity.0).collect(),
            )
        })
        .collect()
}

/// A session that is released and set up again on the same connection: RLS drops the
/// entities of its DRB, and a DRB with keys gets an identity that was not used with
/// them, which all tasks and the UE are told.
#[tokio::test]
async fn a_new_drb_has_an_identity_unused_with_the_key_988() {
    let (mut task, mut rrc, mut gtp, mut rls) = task_with_live_receivers(UE).await;
    key_ue(&mut task, UE, 2, 2);
    assert!(set_up(&mut task).await);
    messages(&mut rls);
    messages(&mut gtp);

    release(&mut task).await;
    let sent = messages(&mut rls);
    assert!(
        matches!(&sent[..], [RlsMessage::ReleaseSessionDrbs { ue_id: UE, drb_ids }]
            if *drb_ids == vec![3]),
        "{sent:?}"
    );
    messages(&mut gtp);

    assert!(set_up(&mut task).await);
    let again = if cfg!(feature = "up-security") { 29 } else { 3 };
    assert_eq!(
        signalled(&mut rrc),
        vec![(vec![], vec![3]), (vec![3], vec![]), (vec![], vec![again])]
    );
    let told = messages(&mut gtp);
    assert!(
        matches!(&told[..], [
            GtpMessage::SessionDrbs { ue_id: UE, psi: 3, drbs },
            GtpMessage::SessionCreate { .. },
        ] if drbs.default_drb == again && drbs.gbr_drb.is_none()),
        "{told:?}"
    );
    let mut told = messages(&mut rls).into_iter();
    assert!(
        matches!(told.next(), Some(RlsMessage::RegisterSessionDrbs { psi: 3, drb_ids, .. })
            if drb_ids == vec![i32::from(again)]),
        "set up before it gets its keys"
    );
    #[cfg(feature = "up-security")]
    match told.next() {
        Some(RlsMessage::InstallDrbSecurity {
            drb_id: 29,
            security: Some(security),
            ..
        }) => assert_eq!(security.bearer, 28),
        other => panic!("{other:?}"),
    }
}

/// With every identity used under one key, a session is refused and leaves nothing
/// behind. A new key gives identities again.
#[cfg(feature = "up-security")]
#[tokio::test]
async fn a_session_without_an_unused_identity_is_refused_988() {
    let (mut task, mut rrc, mut gtp, mut rls) = task_with_live_receivers(UE).await;
    key_ue(&mut task, UE, 2, 2);
    for round in 0..29 {
        assert!(set_up(&mut task).await, "round {round}");
        release(&mut task).await;
        messages(&mut gtp);
        messages(&mut rls);
        messages(&mut rrc);
    }
    let gnb_ip = "10.0.0.1".parse().expect("address");
    let refused = task
        .setup_one_pdu_session(UE, &setup(3, &[(1, 9)]), gnb_ip)
        .await
        .expect_err("no identity left");
    assert_eq!(
        refused.transfer,
        encode_setup_unsuccessful_transfer(&NgSetupFailureCause::RadioNetwork(
            RadioNetworkCause::RadioResourcesNotAvailable
        ))
        .expect("transfer")
    );
    assert!(messages(&mut gtp).is_empty() && messages(&mut rls).is_empty());
    assert!(messages(&mut rrc).is_empty());
    let ctx = task.ue_contexts.get_mut(&UE).expect("UE");
    assert!(ctx.pdu_sessions.is_empty());

    let later = std::time::Instant::now() + std::time::Duration::from_secs(3600);
    ctx.drb_identities.key_changed(later);
    assert!(set_up(&mut task).await);
}
