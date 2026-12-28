//! More than one association to an AMF (TS 38.412 §7), #885: the test plays the AMF
//! and the SCTP task. Also the end of the NG interface with NG Removal, #1042.

use super::*;
use nextgsim_ngap::codec::generated::{ID_NG_SETUP, ID_RAN_CONFIGURATION_UPDATE};
use nextgsim_ngap::procedures::ng_removal::{
    decode_ng_removal_request, encode_ng_removal_failure, encode_ng_removal_response,
};
use nextgsim_ngap::procedures::ng_reset::{
    AmfConfigurationUpdateData, AmfTnlAssociationAddress, AmfTnlAssociationToAdd,
};
use nextgsim_ngap::procedures::ran_configuration_update::decode_ran_configuration_update;
use tokio::sync::mpsc::Receiver;

const FIRST: i32 = 0;
const SECOND: i32 = DYNAMIC_TNLA_CLIENT_ID_BASE;
const UE: i32 = 61;

/// The NG SETUP RESPONSE of nextgcore's AMF, as in the NGAP capture tests.
const NG_SETUP_RESPONSE: [u8; 55] = [
    0x20, 0x15, 0x00, 0x33, 0x00, 0x00, 0x04, 0x00, 0x01, 0x00, 0x0f, 0x06, 0x00, 0x6e, 0x65, 0x78,
    0x74, 0x67, 0x63, 0x6f, 0x72, 0x65, 0x2d, 0x61, 0x6d, 0x66, 0x00, 0x60, 0x00, 0x08, 0x00, 0x00,
    0x00, 0xf1, 0x10, 0x02, 0x00, 0x41, 0x00, 0x56, 0x40, 0x01, 0xff, 0x00, 0x50, 0x00, 0x08, 0x00,
    0x00, 0xf1, 0x10, 0x00, 0x00, 0x00, 0x08,
];
/// RAN CONFIGURATION UPDATE ACKNOWLEDGE without IEs
const ACKNOWLEDGE: [u8; 7] = [0x20, 0x23, 0x00, 0x03, 0x00, 0x00, 0x00];
/// RAN CONFIGURATION UPDATE FAILURE of nextgcore's AMF for an additional association:
/// cause "message not compatible with receiver state"
const FAILURE: [u8; 12] = [
    0x40, 0x23, 0x00, 0x08, 0x00, 0x00, 0x01, 0x00, 0x0f, 0x40, 0x01, 0x66,
];

/// What the gNB asked of SCTP.
#[derive(Debug, PartialEq)]
enum Asked {
    Connect(i32),
    Close(i32),
    /// A message: association and procedure code
    Sent(i32, u8),
}

struct Gnb {
    task: NgapTask,
    sctp: Receiver<TaskMessage<SctpMessage>>,
    app: Receiver<TaskMessage<AppMessage>>,
    /// The last message
    last: Vec<u8>,
    _others: Box<dyn std::any::Any>,
}

impl Gnb {
    /// The configured association is set up and serves [`UE`].
    async fn with_a_ue() -> Self {
        let (task_base, app, ngap, rrc, gtp, rls, sctp) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut gnb = Self {
            task: NgapTask::new(task_base),
            sctp,
            last: Vec::new(),
            app,
            _others: Box::new((ngap, rrc, gtp, rls)),
        };
        gnb.up(FIRST).await;
        assert_eq!(gnb.asked(), [Asked::Sent(FIRST, ID_NG_SETUP)]);
        gnb.receive(FIRST, &NG_SETUP_RESPONSE).await;
        assert_eq!(gnb.state(FIRST), Some(AmfState::Ready));
        gnb.task.create_ue_context(UE, FIRST).await.expect("a UE");
        gnb.asked();
        gnb
    }

    /// [`Self::with_a_ue`], and the AMF asked for a second association.
    async fn with_a_second_association() -> Self {
        let mut gnb = Self::with_a_ue().await;
        gnb.ask_for_association().await;
        assert_eq!(gnb.asked()[0], Asked::Connect(SECOND));
        gnb
    }

    async fn ask_for_association(&mut self) {
        let update = AmfConfigurationUpdateData {
            amf_name: None,
            served_guami_list: Vec::new(),
            relative_amf_capacity: None,
            plmn_support_list: Vec::new(),
            tnla_to_add: vec![AmfTnlAssociationToAdd {
                address: AmfTnlAssociationAddress {
                    endpoint: "10.20.30.40".parse().unwrap(),
                },
                usage: None,
                weight_factor: 50,
            }],
            tnla_to_remove: Vec::new(),
            tnla_to_update: Vec::new(),
        };
        self.task
            .handle_amf_configuration_update(FIRST, 0, update)
            .await;
    }

    async fn up(&mut self, association: i32) {
        self.task.handle_association_up(association, 1, 8, 8).await;
    }

    async fn receive(&mut self, association: i32, pdu: &[u8]) {
        self.task
            .handle_ngap_pdu(association, 0, OctetString::from_slice(pdu))
            .await;
    }

    async fn later(&mut self, seconds: u64) {
        self.task
            .process_expired_guard_timers(Instant::now() + Duration::from_secs(seconds))
            .await;
    }

    /// The last list of AMFs for the CLI since the call before.
    fn listed(&mut self) -> Option<Vec<(i32, Option<String>)>> {
        let mut listed = None;
        while let Ok(TaskMessage::Message(msg)) = self.app.try_recv() {
            if let AppMessage::AmfList(amfs) = msg {
                let amfs = amfs.into_iter().map(|amf| (amf.amf_id, amf.amf_name));
                listed = Some(amfs.collect());
            }
        }
        listed
    }

    fn asked(&mut self) -> Vec<Asked> {
        let mut asked = Vec::new();
        while let Ok(TaskMessage::Message(msg)) = self.sctp.try_recv() {
            match msg {
                SctpMessage::ConnectionRequest { client_id, .. } => {
                    asked.push(Asked::Connect(client_id));
                }
                SctpMessage::ConnectionClose { client_id } => asked.push(Asked::Close(client_id)),
                SctpMessage::SendMessage {
                    client_id, buffer, ..
                } => {
                    self.last = buffer.data().to_vec();
                    asked.push(Asked::Sent(client_id, self.last[1]));
                }
                _ => {}
            }
        }
        asked
    }

    fn state(&self, association: i32) -> Option<AmfState> {
        self.task
            .amf_contexts
            .get(&association)
            .map(|ctx| ctx.state)
    }

    /// The associations that the next two new UEs get.
    fn choices(&mut self) -> [AmfChoice; 2] {
        let mut choose = |ue_id| {
            let choice = self.task.choose_amf(&NewUe {
                plmn: test_config().plmn.to_ran_octets(),
                requested: &[],
                registered: None,
                cause: RrcEstablishmentCauseValue::MoSignalling,
            });
            if let AmfChoice::Selected(association) = choice {
                self.task.ue_contexts.insert(
                    ue_id,
                    NgapUeContext::new(ue_id, ue_id.into(), association, 1),
                );
            }
            choice
        };
        let choices = [choose(71), choose(72)];
        self.task.ue_contexts.retain(|id, _| *id < 70);
        choices
    }
}

/// The case of the issue: RAN CONFIGURATION UPDATE with the Global RAN Node ID is the
/// first and only message, UEs use the association after the acknowledge, and the UE
/// on the first one stays.
#[tokio::test]
async fn an_additional_association_starts_with_a_ran_configuration_update() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    assert_eq!(
        gnb.asked(),
        [Asked::Sent(SECOND, ID_RAN_CONFIGURATION_UPDATE)]
    );
    let update = decode_ran_configuration_update(&gnb.last).expect("the update");
    assert_eq!(
        update.global_ran_node_id,
        Some(GnbId {
            plmn_identity: test_config().plmn.to_ran_octets(),
            gnb_id_value: 1,
            gnb_id_length: 32,
        })
    );
    assert_eq!(gnb.choices(), [AmfChoice::Selected(FIRST); 2]);

    gnb.receive(SECOND, &ACKNOWLEDGE).await;
    assert_eq!(gnb.state(SECOND), Some(AmfState::Ready));
    assert_eq!(gnb.task.amf_instances().len(), 1, "one AMF");
    assert_eq!(
        gnb.choices(),
        [AmfChoice::Selected(SECOND), AmfChoice::Selected(FIRST)]
    );
    gnb.later(3600).await;
    assert_eq!(gnb.asked(), [], "and nothing more");
    assert_eq!(gnb.task.ue_contexts[&UE].amf_ctx_id, FIRST);
}

/// The answer of nextgcore, which keeps one association for each gNB. The address can
/// be added again later.
#[tokio::test]
async fn a_refused_association_is_closed_and_the_first_one_goes_on() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    gnb.asked();
    gnb.receive(SECOND, &FAILURE).await;
    assert_eq!(gnb.asked(), [Asked::Close(SECOND)]);
    assert_eq!(gnb.state(SECOND), None);
    // The SCTP task reports the end
    gnb.task.handle_association_down(SECOND).await;
    gnb.later(3600).await;
    assert_eq!(gnb.asked(), []);
    assert_eq!(gnb.state(FIRST), Some(AmfState::Ready));
    assert!(gnb.task.ue_contexts.contains_key(&UE));

    gnb.ask_for_association().await;
    assert_eq!(gnb.asked()[0], Asked::Connect(SECOND + 1));
}

/// §8.7.2.4: "identical to the content of the previously unacknowledged" message.
#[tokio::test]
async fn an_unanswered_update_is_sent_again() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    gnb.asked();
    let first = gnb.last.clone();
    gnb.later(NG_SETUP_RESPONSE_TIMEOUT.as_secs()).await;
    assert_eq!(gnb.asked(), []);
    gnb.later(3600).await;
    assert_eq!(
        gnb.asked(),
        [Asked::Sent(SECOND, ID_RAN_CONFIGURATION_UPDATE)]
    );
    assert_eq!(gnb.last, first);
    gnb.receive(SECOND, &ACKNOWLEDGE).await;
    assert_eq!(gnb.state(SECOND), Some(AmfState::Ready));
}

/// NG SETUP is for the first association that comes up, whichever it is; the other one
/// waits for the result.
#[tokio::test]
async fn after_the_loss_of_all_associations_one_has_the_ng_setup() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    gnb.receive(SECOND, &ACKNOWLEDGE).await;
    for association in [FIRST, SECOND] {
        gnb.task.handle_association_down(association).await;
    }
    gnb.asked();

    gnb.up(SECOND).await;
    gnb.up(FIRST).await;
    assert_eq!(gnb.asked(), [Asked::Sent(SECOND, ID_NG_SETUP)]);
    gnb.receive(SECOND, &NG_SETUP_RESPONSE).await;
    assert_eq!(gnb.state(SECOND), Some(AmfState::Ready));
    gnb.asked();
    gnb.later(NG_SETUP_BACKOFF_BASE.as_secs()).await;
    assert_eq!(
        gnb.asked(),
        [Asked::Sent(FIRST, ID_RAN_CONFIGURATION_UPDATE)]
    );
}

/// The configured association comes back while the other one is up: no NG SETUP. When
/// it is refused it stays, and gets its NG SETUP once the other one has gone.
#[tokio::test]
async fn the_configured_association_comes_back_without_an_ng_setup() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    gnb.receive(SECOND, &ACKNOWLEDGE).await;
    gnb.task.handle_association_down(FIRST).await;
    gnb.asked();
    let update = [Asked::Sent(FIRST, ID_RAN_CONFIGURATION_UPDATE)];
    gnb.up(FIRST).await;
    assert_eq!(gnb.asked(), update);
    // With Time to Wait (IE 107, ignore): 10 s
    let wait = [
        0x40, 0x23, 0x00, 0x0D, 0x00, 0x00, 0x02, 0x00, 0x0F, 0x40, 0x01, 0x66, 0x00, 0x6B, 0x40,
        0x01, 0x30,
    ];
    gnb.receive(FIRST, &wait).await;
    assert_eq!(gnb.state(FIRST), Some(AmfState::Connected));
    gnb.later(9).await;
    assert_eq!(gnb.asked(), []);
    gnb.later(10).await;
    assert_eq!(gnb.asked(), update);
    gnb.receive(FIRST, &FAILURE).await;
    gnb.task.handle_association_down(SECOND).await;
    gnb.later(60).await;
    assert_eq!(gnb.asked(), [Asked::Sent(FIRST, ID_NG_SETUP)]);
}

/// The first association ends before the acknowledge: there is no NG interface left to
/// belong to.
#[tokio::test]
async fn an_acknowledge_without_an_ng_interface_leads_to_an_ng_setup() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    gnb.task.handle_association_down(FIRST).await;
    gnb.asked();
    gnb.receive(SECOND, &ACKNOWLEDGE).await;
    assert_eq!(gnb.asked(), [Asked::Sent(SECOND, ID_NG_SETUP)]);
}

/// An overload of the AMF holds on the new association, and so does its end.
#[tokio::test]
async fn an_additional_association_takes_over_the_overload() {
    let mut gnb = Gnb::with_a_second_association().await;
    gnb.up(SECOND).await;
    // OVERLOAD START without IEs
    gnb.receive(FIRST, &[0x00, 0x16, 0x40, 0x03, 0x00, 0x00, 0x00])
        .await;
    assert_eq!(gnb.state(FIRST), Some(AmfState::Overloaded));
    gnb.receive(SECOND, &ACKNOWLEDGE).await;
    assert_eq!(gnb.state(SECOND), Some(AmfState::Overloaded));
    gnb.receive(FIRST, &[0x00, 0x17, 0x00, 0x03, 0x00, 0x00, 0x00])
        .await;
    assert_eq!(gnb.state(SECOND), Some(AmfState::Ready));
}

const NG_REMOVAL: u8 = 81;

impl Gnb {
    /// A second association that works, and an NG REMOVAL REQUEST on the first one.
    async fn asking_for_removal() -> Self {
        let mut gnb = Self::with_a_second_association().await;
        gnb.up(SECOND).await;
        gnb.receive(SECOND, &ACKNOWLEDGE).await;
        assert_eq!(gnb.state(SECOND), Some(AmfState::Ready));
        gnb.asked();
        gnb.task.send_ng_removal_request(FIRST).await;
        assert_eq!(gnb.asked(), [Asked::Sent(FIRST, NG_REMOVAL)]);
        gnb
    }
}

/// #1042, TS 38.413 §8.7.9.2: after the RESPONSE the gNB closes each association to this AMF,
/// releases its UEs, and bars its cell without another AMF. A late RESPONSE counts too.
#[tokio::test]
async fn ng_removal_ends_the_interface_1042() {
    for late in [false, true] {
        let mut gnb = Gnb::asking_for_removal().await;
        let config = &gnb.task.task_base.config;
        let node = decode_ng_removal_request(&gnb.last).expect("a request");
        assert_eq!(node.plmn_identity, config.plmn.to_ran_octets());
        assert_eq!(node.gnb_id_value, config.gnb_id());
        assert_eq!(node.gnb_id_length, config.gnb_id_length);
        assert!(gnb.task.ue_contexts.contains_key(&UE), "before the answer");
        let name = Some("nextgcore-amf".to_string());
        assert_eq!(
            gnb.listed(),
            Some(vec![(FIRST, name.clone()), (SECOND, name)])
        );
        if late {
            gnb.later(5).await;
            assert_eq!(gnb.asked(), []);
            assert_eq!(gnb.state(FIRST), Some(AmfState::Ready));
        }

        let response = encode_ng_removal_response("amf").unwrap();
        gnb.receive(FIRST, &response).await;
        assert_eq!(gnb.asked(), [Asked::Close(SECOND), Asked::Close(FIRST)]);
        assert!(gnb.task.ue_contexts.is_empty());
        assert!(gnb.task.amf_contexts.is_empty());
        assert!(gnb.task.tnla_client_ids.is_empty());
        assert!(!gnb.task.is_initialized, "the cell is barred");
        assert_eq!(gnb.listed(), Some(vec![]));
        // The SCTP task tells that they are closed
        gnb.task.handle_association_down(SECOND).await;
        gnb.task.handle_association_down(FIRST).await;
        gnb.later(3600).await;
        assert_eq!(gnb.asked(), []);
        assert!(gnb.task.amf_contexts.is_empty());
    }
}

/// #1042: the other AMFs, their UEs and the cell go on.
#[tokio::test]
async fn ng_removal_leaves_the_other_amfs_1042() {
    const OTHER: i32 = 1;
    let mut gnb = Gnb::asking_for_removal().await;
    gnb.up(OTHER).await;
    gnb.receive(OTHER, &NG_SETUP_RESPONSE).await;
    gnb.task.create_ue_context(UE + 1, OTHER).await.expect("UE");
    gnb.asked();
    let response = encode_ng_removal_response("amf").unwrap();
    gnb.receive(FIRST, &response).await;
    assert_eq!(gnb.asked(), [Asked::Close(SECOND), Asked::Close(FIRST)]);
    assert_eq!(gnb.state(OTHER), Some(AmfState::Ready));
    let ues: Vec<_> = gnb.task.ue_contexts.keys().copied().collect();
    assert_eq!(ues, [UE + 1]);
    assert!(gnb.task.is_initialized);
}

/// #1042: a FAILURE, no answer, and an answer without a request leave the interface.
#[tokio::test]
async fn without_the_consent_of_the_amf_the_interface_stays_1042() {
    let response = encode_ng_removal_response("amf").unwrap();
    let cause = NgSetupFailureCause::Misc(nextgsim_ngap::procedures::MiscCause::OmIntervention);
    let failure = encode_ng_removal_failure(&cause).unwrap();
    let mut gnb = Gnb::asking_for_removal().await;
    let is_there = |gnb: &mut Gnb| {
        assert_eq!(gnb.asked(), []);
        assert_eq!(gnb.state(FIRST), Some(AmfState::Ready));
        assert_eq!(gnb.state(SECOND), Some(AmfState::Ready));
        assert!(gnb.task.ue_contexts.contains_key(&UE));
    };
    gnb.later(60).await;
    is_there(&mut gnb);
    gnb.receive(FIRST, &failure).await;
    is_there(&mut gnb);
    // The request is answered: this belongs to none.
    gnb.receive(FIRST, &response).await;
    is_there(&mut gnb);
    let timer = GuardTimer::NgRemovalResponse { amf_id: FIRST };
    gnb.task.send_ng_removal_request(FIRST).await;
    assert!(gnb.task.guard_timers.is_pending(timer));
    gnb.receive(FIRST, &failure).await;
    assert!(!gnb.task.guard_timers.is_pending(timer));

    // Nor does a request from before the association was lost count on a new one.
    gnb.task.send_ng_removal_request(FIRST).await;
    gnb.task.handle_association_down(FIRST).await;
    gnb.up(FIRST).await;
    gnb.receive(FIRST, &ACKNOWLEDGE).await;
    assert_eq!(gnb.state(FIRST), Some(AmfState::Ready));
    gnb.asked();
    gnb.receive(FIRST, &response).await;
    assert_eq!(gnb.state(FIRST), Some(AmfState::Ready));

    // Without an NG interface there is nothing to remove.
    gnb.task.handle_association_down(FIRST).await;
    gnb.asked();
    gnb.task.send_ng_removal_request(FIRST).await;
    gnb.task.send_ng_removal_request(77).await;
    assert_eq!(gnb.asked(), []);
}
