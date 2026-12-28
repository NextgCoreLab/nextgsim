//! The slice groups (NSAG) of the tracking area in what the gNB sends to the AMF (TS 38.413
//! §9.3.1.238, nextgcore #3716).

use super::*;
use nextgsim_common::config::SliceGroup;
use nextgsim_ngap::procedures::ran_configuration_update::decode_ran_configuration_update;

const AMF: i32 = 0;

/// The TAI NSAG Support List: ID 353, criticality ignore.
const LIST: [u8; 3] = [0x01, 0x61, 0x40];

#[tokio::test]
async fn the_amf_hears_of_the_slice_groups() {
    let own = |sst, sd| nextgsim_common::SNssai { sst, sd };
    let (first, second) = (own(1, None), own(2, Some([0xAA, 0xBB, 0xCC])));
    for has_groups in [true, false] {
        let mut config = GnbConfig {
            nssai: vec![first, second],
            ..test_config()
        };
        if has_groups {
            let group = |id, slices| SliceGroup { id, slices };
            config.slice_groups = vec![group(7, vec![first]), group(255, vec![first, second])];
        }
        let (task_base, _app, _ngap, _rrc, _gtp, _rls, mut sctp) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(task_base);
        task.handle_association_up(AMF, 1, 8, 8).await;
        task.send_ran_configuration_update(AMF, false).await;
        let sent = drain_sctp(&mut sctp);
        assert_eq!(sent.iter().map(|m| m[1]).collect::<Vec<_>>(), [21, 35]);
        for message in &sent {
            let there = message.windows(3).any(|w| w == LIST);
            assert_eq!(there, has_groups, "{message:02x?}");
        }
        let update = decode_ran_configuration_update(&sent[1]).expect("decodes");
        let areas = update.supported_ta_list.expect("the areas");
        let slices = |list: &[nextgsim_common::SNssai]| -> Vec<(u8, Option<[u8; 3]>)> {
            list.iter().map(|s| (s.sst, s.sd)).collect()
        };
        let sent: Vec<_> = areas[0].broadcast_plmn_list[0]
            .slice_groups
            .iter()
            .map(|(id, list)| (*id, list.iter().map(|s| (s.sst, s.sd)).collect::<Vec<_>>()))
            .collect();
        let expected = [(7, slices(&[first])), (255, slices(&[first, second]))];
        assert_eq!(sent, if has_groups { &expected[..] } else { &[] });
    }
}
