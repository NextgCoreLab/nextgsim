//! Tests of the UE NGAP IDs in received messages (TS 38.413 §10.6), and of the
//! messages that arrive around a handover preparation (§8.4.1, §8.4.5). They give the
//! task PDUs as the SCTP task does.

use super::*;
use crate::ngap::up_security::DrbSecurityDecision;
use crate::tasks::{HandoverTrigger, DEFAULT_CHANNEL_CAPACITY};
use nextgsim_common::config::GnbConfig;
use nextgsim_ngap::procedures::error_indication::CriticalityValue;
use nextgsim_ngap::procedures::handover::{
    decode_handover_cancel, decode_handover_notify, decode_handover_required,
};
use nextgsim_ngap::procedures::handover_preparation_failure::{
    encode_handover_preparation_failure_msg, HandoverPreparationFailureParams,
};
use nextgsim_ngap::procedures::transfer::{
    encode_setup_request_transfer, QosFlowSetupInfo, SetupRequestTransferData, UpSecurityPolicy,
};
use tokio::sync::mpsc::Receiver;

#[path = "mobility_restriction_tests.rs"]
mod mobility_restriction_tests;

const INITIATING: u8 = 0x00;
const SUCCESSFUL: u8 = 0x20;

/// An NGAP PDU for `amf_id` and `ran_id`, with `ies` (ID, criticality, value) after
/// them. All lengths are below 128.
fn pdu(choice: u8, procedure: u8, amf_id: u8, ran_id: u8, ies: &[(u8, u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = vec![0, 0, 2 + ies.len() as u8];
    body.extend([0, 0x0a, 0, 2, 0, amf_id, 0, 0x55, 0, 2, 0, ran_id]);
    for (id, criticality, value) in ies {
        assert!(value.len() < 128);
        body.extend([0, *id, *criticality, value.len() as u8]);
        body.extend(value);
    }
    assert!(body.len() < 128);
    let mut out = vec![choice, procedure, 0, body.len() as u8];
    out.extend(body);
    out
}

fn downlink_nas(amf_id: u8, ran_id: u8) -> Vec<u8> {
    pdu(
        INITIATING,
        4,
        amf_id,
        ran_id,
        &[(0x26, 0, vec![2, 0x7e, 0])],
    )
}

/// A positioning information request inside DOWNLINK UE ASSOCIATED NRPPA TRANSPORT.
fn downlink_nrppa(amf_id: u8, ran_id: u8) -> Vec<u8> {
    let nrppa = [0, 9, 0, 0, 1, 9, 0, 0, 1, 0, 0x0c, 0x40, 2, 1, 8];
    let mut value = vec![nrppa.len() as u8];
    value.extend(nrppa);
    pdu(
        INITIATING,
        8,
        amf_id,
        ran_id,
        &[(0x59, 0, vec![1, 0]), (0x2e, 0, value)],
    )
}

fn initial_context_setup(amf_id: u8, ran_id: u8) -> Vec<u8> {
    pdu(
        INITIATING,
        14,
        amf_id,
        ran_id,
        &[
            (0x1c, 0, vec![0, 0x99, 0xf9, 0x07, 0x02, 0x00, 0x41]),
            (0x00, 0, vec![0, 1]),
            (0x77, 0, vec![0x18, 0, 0x0c, 0, 0, 0, 0, 0, 0]),
            (0x5e, 0, vec![0x5a; 32]),
        ],
    )
}

/// PDU SESSION RESOURCE SETUP REQUEST for the sessions `psis`.
fn session_setup(amf_id: u8, ran_id: u8, psis: &[u8]) -> Vec<u8> {
    let transfer = encode_setup_request_transfer(&SetupRequestTransferData {
        ambr_dl: None,
        ambr_ul: None,
        ul_tunnel: GtpTunnelInfo {
            address: "10.45.0.1".parse().unwrap(),
            teid: 0x1234,
        },
        pdu_session_type: 0,
        qos_flows: vec![QosFlowSetupInfo {
            qfi: 1,
            five_qi: Some(9),
            gbr: false,
            arp_priority_level: 8,
            qos_monitoring_request: None,
        }],
        security_indication: None,
        mbs_sessions_to_join: Vec::new(),
        data_forwarding_not_possible: false,
    })
    .expect("transfer");
    let mut list = vec![psis.len() as u8 - 1];
    for psi in psis {
        list.extend([0, *psi, 0, 0x20, transfer.len() as u8]);
        list.extend(&transfer);
    }
    pdu(INITIATING, 29, amf_id, ran_id, &[(0x4a, 0, list)])
}

/// PDU SESSION RESOURCE MODIFY REQUEST for one session, with an empty transfer.
fn session_modify(amf_id: u8, ran_id: u8, psi: u8) -> Vec<u8> {
    let list = vec![0, 0, psi, 3, 0, 0, 0];
    pdu(INITIATING, 26, amf_id, ran_id, &[(0x40, 0, list)])
}

/// PDU SESSION RESOURCE RELEASE COMMAND for one session, cause normal release.
fn session_release(amf_id: u8, ran_id: u8, psi: u8) -> Vec<u8> {
    let list = vec![0, 0, psi, 2, 0x10, 0];
    pdu(INITIATING, 28, amf_id, ran_id, &[(0x4f, 0, list)])
}

fn context_release(amf_id: u8, ran_id: u8) -> Vec<u8> {
    use nextgsim_ngap::procedures::ue_context_release::{
        encode_ue_context_release_command, UeContextReleaseCommandParams, UeNgapIds,
    };
    encode_ue_context_release_command(&UeContextReleaseCommandParams {
        ue_ngap_ids: UeNgapIds::Pair {
            amf_ue_ngap_id: amf_id.into(),
            ran_ue_ngap_id: ran_id.into(),
        },
        cause: NgSetupFailureCause::Nas(NasCause::NormalRelease),
    })
    .expect("command")
}

/// HANDOVER COMMAND with a reconfiguration for the UE.
fn handover_command(amf_id: u8, ran_id: u8) -> Vec<u8> {
    let rrc = nextgsim_rrc::procedures::handover_preparation::encode_rrc_handover_command(&[
        0x08, 0x10, 0x20, 0x30,
    ])
    .expect("command");
    let container = nextgsim_ngap::procedures::handover::encode_target_to_source_container(&rrc)
        .expect("container");
    let mut value = vec![container.len() as u8];
    value.extend(container);
    pdu(
        SUCCESSFUL,
        12,
        amf_id,
        ran_id,
        &[(0x1d, 0, vec![0]), (0x6a, 0, value)],
    )
}

fn preparation_failure(amf_id: u8, ran_id: u8) -> Vec<u8> {
    encode_handover_preparation_failure_msg(&HandoverPreparationFailureParams {
        amf_ue_ngap_id: amf_id.into(),
        ran_ue_ngap_id: ran_id.into(),
        cause: NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UnknownTargetId),
        criticality_diagnostics: None,
    })
    .expect("failure")
}

fn cancel_acknowledge(amf_id: u8, ran_id: u8) -> Vec<u8> {
    pdu(SUCCESSFUL, 10, amf_id, ran_id, &[])
}

fn error_indication(
    amf_id: Option<u8>,
    ran_id: Option<u8>,
    cause: NgSetupFailureCause,
    procedure_code: Option<u8>,
) -> Vec<u8> {
    encode_error_indication(&ErrorIndicationParams {
        amf_ue_ngap_id: amf_id.map(u64::from),
        ran_ue_ngap_id: ran_id.map(u32::from),
        cause: Some(cause),
        criticality_diagnostics: procedure_code.map(|code| CriticalityDiagnosticsInfo {
            procedure_code: Some(code),
            triggering_message: Some(TriggeringMessageValue::InitiatingMessage),
            procedure_criticality: Some(CriticalityValue::Reject),
            ies_criticality_diagnostics: Vec::new(),
        }),
    })
    .expect("error indication")
}

const UNKNOWN: NgSetupFailureCause =
    NgSetupFailureCause::RadioNetwork(RadioNetworkCause::UnknownLocalUeNgapId);
const INCONSISTENT: NgSetupFailureCause =
    NgSetupFailureCause::RadioNetwork(RadioNetworkCause::InconsistentRemoteUeNgapId);

/// The NGAP task with the queues of the other tasks.
struct Gnb {
    task: NgapTask,
    rrc: Receiver<TaskMessage<RrcMessage>>,
    gtp: Receiver<TaskMessage<GtpMessage>>,
    sctp: Receiver<TaskMessage<SctpMessage>>,
    _open: Vec<Box<dyn std::any::Any + Send>>,
}

impl Gnb {
    /// With one AMF per entry of `amfs`: its association and its AMF pointer. The same
    /// pointer is the same AMF.
    fn new(amfs: &[(i32, u8)]) -> Self {
        let (base, app, ngap, rrc, gtp, rls, sctp) =
            GnbTaskBase::new(GnbConfig::default(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NgapTask::new(base);
        for &(id, pointer) in amfs {
            task.create_amf_context(id);
            let ctx = task.find_amf_context_mut(id).expect("context");
            ctx.on_association_up(100 + id, 8, 8);
            ctx.state = AmfState::Ready;
            ctx.set_served_guamis(vec![nextgsim_ngap::procedures::ServedGuamiItem {
                guami: nextgsim_ngap::procedures::Guami {
                    plmn_identity: [0x99, 0xf9, 0x07],
                    amf_region_id: 2,
                    amf_set_id: 1,
                    amf_pointer: pointer,
                },
                backup_amf_name: None,
            }]);
        }
        Self {
            task,
            rrc,
            gtp,
            sctp,
            _open: vec![Box::new(app), Box::new(ngap), Box::new(rls)],
        }
    }

    /// Adds a UE. Its RAN UE NGAP ID is returned.
    async fn ue(&mut self, ue_id: i32, association: i32, amf_id: Option<i64>) -> u8 {
        let ran = self.task.create_ue_context(ue_id, association).await;
        let ctx = self.task.find_ue_context_mut(ue_id).expect("UE");
        ctx.amf_ue_ngap_id = amf_id;
        u8::try_from(ran.expect("RAN ID")).expect("small")
    }

    fn add_session(&mut self, ue_id: i32, psi: u8) {
        let ctx = self.task.find_ue_context_mut(ue_id).expect("UE");
        ctx.add_pdu_session(NgapPduSession {
            qos_flows: Vec::new(),
            psi,
            qfi: Some(1),
            uplink_teid: 0x77,
            downlink_teid: 0x1234,
            upf_address: "10.45.0.1".parse().unwrap(),
            up_security_policy: UpSecurityPolicy::locally_configured_default(),
            up_security: DrbSecurityDecision::default(),
            drbs: Vec::new(),
            drb_specs: Vec::new(),
        });
    }

    async fn receive(&mut self, association: i32, stream: u16, pdu: &[u8]) {
        self.task
            .handle_ngap_pdu(association, stream, OctetString::from_slice(pdu))
            .await;
    }

    /// What went to the AMFs since the last call: association, stream, PDU.
    fn sent(&mut self) -> Vec<(i32, u16, Vec<u8>)> {
        let mut out = Vec::new();
        while let Ok(msg) = self.sctp.try_recv() {
            if let TaskMessage::Message(SctpMessage::SendMessage {
                client_id,
                stream,
                buffer,
            }) = msg
            {
                out.push((client_id, stream, buffer.data().to_vec()));
            }
        }
        out
    }

    /// The message type and the procedure code of each PDU of [`Self::sent`].
    fn sent_procedures(&mut self) -> Vec<(u8, u8)> {
        self.sent().iter().map(|(_, _, p)| (p[0], p[1])).collect()
    }

    /// How many messages went to the RRC and the GTP task since the last call.
    fn told(&mut self) -> usize {
        let mut count = 0;
        while self.rrc.try_recv().is_ok() {
            count += 1;
        }
        while self.gtp.try_recv().is_ok() {
            count += 1;
        }
        count
    }

    fn has_ue(&self, ue_id: i32) -> bool {
        self.task.find_ue_context(ue_id).is_some()
    }

    fn pending(&self, timer: GuardTimer) -> bool {
        self.task.guard_timers.is_pending(timer)
    }

    /// Lets `timer` run out.
    async fn expire(&mut self, timer: GuardTimer) {
        let at = self.task.guard_timers.deadline(timer).expect("runs");
        self.task.process_expired_guard_timers(at).await;
    }

    async fn start_handover(&mut self, ue_id: i32) {
        self.task
            .handle_initiate_handover(HandoverInitiation {
                ue_id,
                target_gnb_id: 2,
                target_cell_identity: 0x20,
                target_tac: 1,
                target_plmn: None,
                time_in_source_cell_s: 10,
                ue_nr_capability: None,
                trigger: HandoverTrigger::default(),
            })
            .await;
    }
}

const PREPARATION: GuardTimer = GuardTimer::HandoverPreparation { ue_id: 1 };
const CANCEL: GuardTimer = GuardTimer::HandoverCancelAck { ue_id: 1 };
const OVERALL: GuardTimer = GuardTimer::HandoverOverall { ue_id: 1 };

/// A UE with the IDs 7 and `ran`, the PDU session 5, and a running preparation.
async fn during_a_preparation() -> (Gnb, u8) {
    let mut gnb = Gnb::new(&[(1, 0)]);
    let ran = gnb.ue(1, 1, Some(7)).await;
    gnb.add_session(1, 5);
    gnb.start_handover(1).await;
    assert_eq!(gnb.sent_procedures(), [(INITIATING, 12)]);
    assert!(gnb.pending(PREPARATION));
    gnb.told();
    (gnb, ran)
}

type Message = fn(u8, u8) -> Vec<u8>;

/// #878: each UE-associated message with an unknown RAN UE NGAP ID, or with a known
/// one and another AMF UE NGAP ID, is answered with ERROR INDICATION and not carried
/// out. With the right IDs there is none.
#[tokio::test]
async fn a_message_with_wrong_ids_gets_an_error_indication() {
    let messages: [(&str, Message); 12] = [
        ("DOWNLINK NAS TRANSPORT", downlink_nas),
        ("INITIAL CONTEXT SETUP", initial_context_setup),
        ("SESSION SETUP", |a, r| session_setup(a, r, &[6])),
        ("SESSION MODIFY", |a, r| session_modify(a, r, 5)),
        ("SESSION RELEASE", |a, r| session_release(a, r, 5)),
        ("UE CONTEXT RELEASE", context_release),
        ("UE CONTEXT MODIFICATION", |a, r| {
            super::super::unknown_ies::tests::ucm_request(a.into(), r.into())
        }),
        ("HANDOVER COMMAND", handover_command),
        ("HANDOVER PREPARATION FAILURE", preparation_failure),
        ("HANDOVER CANCEL ACKNOWLEDGE", cancel_acknowledge),
        ("CAPABILITY CHECK", |a, r| pdu(INITIATING, 43, a, r, &[])),
        ("DOWNLINK UE ASSOCIATED NRPPA", downlink_nrppa),
    ];
    for (name, message) in messages {
        for (amf_id, known_ran, cause) in [(7, false, UNKNOWN), (9, true, INCONSISTENT)] {
            let mut gnb = Gnb::new(&[(1, 0)]);
            let ran = gnb.ue(1, 1, Some(7)).await;
            gnb.add_session(1, 5);
            let ran = if known_ran { ran } else { 99 };
            gnb.receive(1, 3, &message(amf_id, ran)).await;
            let sent = gnb.sent();
            assert_eq!(sent.len(), 1, "{name} {cause:?}");
            assert_eq!((sent[0].0, sent[0].1), (1, 3), "{name}: its own stream");
            let report = decode_error_indication(&sent[0].2).expect(name);
            assert_eq!(report.amf_ue_ngap_id, Some(amf_id.into()), "{name}");
            assert_eq!(report.ran_ue_ngap_id, Some(ran.into()), "{name}");
            assert_eq!(report.cause, Some(cause), "{name}");
            assert_eq!(gnb.told(), 0, "{name}: nothing is done");
            assert!(gnb.has_ue(1), "{name}: no connection has the wrong ID");
        }

        let mut gnb = Gnb::new(&[(1, 0)]);
        let ran = gnb.ue(1, 1, Some(7)).await;
        gnb.add_session(1, 5);
        gnb.receive(1, 3, &message(7, ran)).await;
        assert!(
            gnb.sent_procedures().iter().all(|p| *p != (INITIATING, 9)),
            "{name}: accepted"
        );
    }
}

/// #878: the first answer of the AMF brings its ID.
#[tokio::test]
async fn the_first_amf_ue_ngap_id_is_taken() {
    let mut gnb = Gnb::new(&[(1, 0)]);
    let ran = gnb.ue(1, 1, None).await;
    gnb.receive(1, 1, &downlink_nas(7, ran)).await;
    assert!(gnb.sent().is_empty());
    let ctx = gnb.task.find_ue_context(1).expect("UE");
    assert_eq!(ctx.amf_ue_ngap_id, Some(7));
}

/// §10.6: the connections of this AMF that have the inconsistent ID are released.
/// The UE that the message was for, and the UE of another AMF with the same number,
/// stay.
#[tokio::test]
async fn an_inconsistent_id_releases_the_connection_that_has_it() {
    let mut gnb = Gnb::new(&[(1, 0), (2, 1)]);
    let ran = gnb.ue(1, 1, Some(7)).await;
    gnb.ue(2, 1, Some(9)).await;
    gnb.ue(3, 2, Some(9)).await;
    gnb.receive(1, 3, &downlink_nas(9, ran)).await;
    assert_eq!(gnb.sent_procedures(), [(INITIATING, 9)]);
    assert!(gnb.has_ue(1) && !gnb.has_ue(2) && gnb.has_ue(3));
}

/// #879: two AMFs with the same AMF UE NGAP ID. The release and the ERROR INDICATION
/// of each AMF take only its own UE, and the IDs of the other AMF's UE are unknown.
#[tokio::test]
async fn each_amf_reaches_only_its_own_ues() {
    // Many times, because the UEs are in a hash map
    for _ in 0..20 {
        let mut gnb = Gnb::new(&[(1, 0), (2, 1)]);
        let ran_1 = gnb.ue(1, 1, Some(7)).await;
        let ran_2 = gnb.ue(2, 2, Some(7)).await;

        gnb.receive(2, 1, &context_release(7, ran_1)).await;
        assert_eq!(gnb.sent_procedures(), [(INITIATING, 9)]);
        assert!(gnb.has_ue(1) && gnb.has_ue(2));

        gnb.receive(2, 1, &context_release(7, ran_2)).await;
        assert_eq!(gnb.sent_procedures(), [(SUCCESSFUL, 41)]);
        assert!(gnb.has_ue(1) && !gnb.has_ue(2));

        let ran_3 = gnb.ue(3, 2, Some(7)).await;
        let report = error_indication(Some(7), Some(ran_3), UNKNOWN, None);
        gnb.receive(1, 1, &report).await;
        assert!(!gnb.has_ue(1) && gnb.has_ue(3));
        gnb.receive(2, 1, &report).await;
        assert!(!gnb.has_ue(3));
        assert!(gnb.sent().is_empty(), "never answered");
    }
}

/// An AMF can use any of its associations for a UE; an NG RESET is for all of them.
#[tokio::test]
async fn all_associations_of_an_amf_count_as_one() {
    let mut gnb = Gnb::new(&[(1, 0), (2, 0), (3, 1)]);
    let ran = gnb.ue(1, 1, Some(7)).await;
    gnb.receive(2, 1, &context_release(7, ran)).await;
    let sent = gnb.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!((sent[0].0, sent[0].2[0], sent[0].2[1]), (2, SUCCESSFUL, 41));
    assert!(!gnb.has_ue(1));

    gnb.ue(1, 1, Some(7)).await;
    gnb.ue(2, 3, Some(7)).await;
    let reset = nextgsim_ngap::procedures::ng_reset::NgResetData {
        cause: Some(NgSetupFailureCause::Protocol(ProtocolCause::Unspecified)),
        scope: NgResetScope::All,
    };
    gnb.task.handle_ng_reset(2, 0, reset).await;
    assert!(!gnb.has_ue(1) && gnb.has_ue(2));
}

/// A connection that another AMF takes over (Old AMF IE, §8.6.2.2) is known by its RAN
/// UE NGAP ID and belongs to the new AMF.
#[tokio::test]
async fn a_redirected_ue_belongs_to_the_new_amf() {
    let mut gnb = Gnb::new(&[(1, 0), (2, 1)]);
    let ran = gnb.ue(1, 1, Some(7)).await;
    let redirected = pdu(
        INITIATING,
        4,
        8,
        ran,
        &[
            (0x30, 0, vec![0, 0, b'a']), // AMFName "a"
            (0x26, 0, vec![2, 0x7e, 0]),
        ],
    );
    assert_eq!(
        decode_downlink_nas_transport(&redirected)
            .expect("valid")
            .old_amf
            .as_deref(),
        Some("a")
    );
    gnb.receive(2, 1, &redirected).await;
    assert!(gnb.sent().is_empty());
    assert_eq!(gnb.told(), 1, "the NAS message goes to the UE");
    let ctx = gnb.task.find_ue_context(1).expect("UE");
    assert_eq!((ctx.amf_ctx_id, ctx.amf_ue_ngap_id), (2, Some(8)));

    // The old AMF does not have it any more.
    gnb.receive(1, 1, &downlink_nas(7, ran)).await;
    assert_eq!(gnb.sent_procedures(), [(INITIATING, 9)]);
    assert!(gnb.has_ue(1));
}

/// #880: only a cause about the UE NGAP IDs releases the UE.
#[tokio::test]
async fn an_error_indication_releases_the_ue_only_for_its_ids() {
    let syntax = NgSetupFailureCause::Protocol(ProtocolCause::AbstractSyntaxErrorIgnoreAndNotify);
    let unspecified = NgSetupFailureCause::RadioNetwork(RadioNetworkCause::Unspecified);
    // (AMF ID, whether with the RAN ID, cause, whether the UE stays)
    for (amf_id, with_ran, cause, stays) in [
        (Some(7), true, UNKNOWN, false),
        (Some(7), true, INCONSISTENT, false),
        (None, true, UNKNOWN, false),
        (Some(7), false, INCONSISTENT, false),
        // The AMF names its ID, and no UE has it
        (Some(9), true, UNKNOWN, true),
        (Some(7), true, syntax, true),
        (Some(7), true, unspecified, true),
    ] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        let ran = gnb.ue(1, 1, Some(7)).await;
        let report = error_indication(amf_id, with_ran.then_some(ran), cause.clone(), None);
        gnb.receive(1, 1, &report).await;
        assert_eq!(gnb.has_ue(1), stays, "{amf_id:?} {with_ran} {cause:?}");
        assert!(gnb.sent().is_empty(), "never answered");
        assert_eq!(gnb.told() == 0, stays);
    }
}

/// #880: an ERROR INDICATION for the HANDOVER REQUIRED ends the preparation; one for
/// another procedure does not.
#[tokio::test]
async fn an_error_indication_ends_the_procedure_it_names() {
    let cause = NgSetupFailureCause::Protocol(ProtocolCause::SemanticError);
    for (procedure, runs) in [(12, false), (46, true)] {
        let (mut gnb, ran) = during_a_preparation().await;
        let report = error_indication(Some(7), Some(ran), cause.clone(), Some(procedure));
        gnb.receive(1, 1, &report).await;
        assert_eq!(gnb.pending(PREPARATION), runs, "{procedure}");
        assert!(gnb.has_ue(1) && gnb.sent().is_empty());
    }
}

/// #882: after the HANDOVER CANCEL the answers to the HANDOVER REQUIRED are ignored.
/// #881: its acknowledge is not answered, and the UE stays.
#[tokio::test]
async fn a_handover_command_after_the_cancel_is_ignored() {
    let (mut gnb, ran) = during_a_preparation().await;
    gnb.expire(PREPARATION).await;
    let sent = gnb.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        decode_handover_cancel(&sent[0].2).expect("cancel").cause,
        HandoverCause::RadioNetwork(RadioNetworkCause::TngrelocPrepExpiry)
    );
    for late in [handover_command(7, ran), preparation_failure(7, ran)] {
        gnb.receive(1, 1, &late).await;
        assert_eq!(gnb.told(), 0);
        assert!(gnb.sent().is_empty() && !gnb.pending(OVERALL));
    }

    // A new one waits for the end of the cancel.
    gnb.start_handover(1).await;
    assert!(gnb.sent().is_empty() && !gnb.pending(PREPARATION));
    gnb.receive(1, 1, &cancel_acknowledge(7, ran)).await;
    assert!(gnb.sent().is_empty() && gnb.has_ue(1));
    gnb.start_handover(1).await;
    assert_eq!(gnb.sent_procedures(), [(INITIATING, 12)]);
    gnb.receive(1, 1, &handover_command(7, ran)).await;
    assert_eq!(gnb.told(), 1, "the command goes to the RRC task");
    assert!(gnb.pending(OVERALL));
}

/// #883: a PDU session procedure during the preparation cancels it, and is carried out
/// after the acknowledge, or when that does not come.
#[tokio::test]
async fn a_session_procedure_cancels_the_preparation_and_goes_on() {
    for acknowledged in [true, false] {
        for procedure in [29, 26, 28] {
            let (mut gnb, ran) = during_a_preparation().await;
            let request = match procedure {
                29 => session_setup(7, ran, &[6]),
                26 => session_modify(7, ran, 5),
                _ => session_release(7, ran, 5),
            };
            gnb.receive(1, 1, &request).await;
            let sent = gnb.sent();
            assert_eq!(sent.len(), 1, "{procedure}: only the cancel");
            assert_eq!(
                decode_handover_cancel(&sent[0].2).expect("cancel").cause,
                HandoverCause::RadioNetwork(RadioNetworkCause::InteractionWithOtherProcedure)
            );
            assert!(!gnb.pending(PREPARATION));
            assert_eq!(gnb.told(), 0, "{procedure}: waits");

            // The next one waits behind it.
            gnb.receive(1, 1, &session_release(7, ran, 5)).await;
            assert!(gnb.sent().is_empty());
            if acknowledged {
                gnb.receive(1, 1, &cancel_acknowledge(7, ran)).await;
            } else {
                gnb.expire(CANCEL).await;
            }
            assert_eq!(
                gnb.sent_procedures(),
                [(SUCCESSFUL, procedure), (SUCCESSFUL, 28)]
            );
            assert!(gnb.told() > 0);
            let ctx = gnb.task.find_ue_context(1).expect("UE");
            assert_eq!(ctx.get_pdu_session(6).is_some(), procedure == 29);
            assert!(ctx.get_pdu_session(5).is_none());
        }
    }
}

/// A release while a session request waits drops the request: IDs are used again.
#[tokio::test]
async fn a_release_drops_the_waiting_session_requests() {
    let (mut gnb, ran) = during_a_preparation().await;
    gnb.receive(1, 1, &session_setup(7, ran, &[6])).await;
    gnb.receive(1, 1, &context_release(7, ran)).await;
    assert!(!gnb.has_ue(1) && !gnb.pending(CANCEL));
    assert!(gnb.task.held_session_requests.is_empty());

    let (mut gnb, ran) = during_a_preparation().await;
    gnb.receive(1, 1, &context_release(7, ran)).await;
    assert!(!gnb.pending(PREPARATION));
}

/// #884: HANDOVER REQUIRED and HANDOVER NOTIFY go on the stream of the UE, which is 0
/// when the AMF allows one stream only.
#[tokio::test]
async fn the_handover_messages_use_the_stream_of_the_ue() {
    for (streams, expected) in [(8, 3), (1, 0)] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        let ctx = gnb.task.find_amf_context_mut(1).expect("AMF");
        ctx.on_association_up(101, streams, streams);
        ctx.state = AmfState::Ready;
        gnb.ue(11, 1, None).await;
        gnb.ue(12, 1, None).await;
        gnb.ue(1, 1, Some(7)).await;
        gnb.add_session(1, 5);
        gnb.start_handover(1).await;
        gnb.task.handle_handover_access_completed(1).await;
        let sent = gnb.sent();
        assert_eq!(sent.len(), 2);
        assert!(decode_handover_required(&sent[0].2).is_ok());
        assert!(decode_handover_notify(&sent[1].2).is_ok());
        assert_eq!((sent[0].1, sent[1].1), (expected, expected));
    }
}

/// #887: the setup of an active session fails and leaves it as it is, and so does an ID
/// that is in the list twice, which is reported once.
#[tokio::test]
async fn a_repeated_session_setup_fails() {
    use nextgsim_ngap::procedures::pdu_session_resource::decode_pdu_session_resource_setup_response;
    use nextgsim_ngap::procedures::transfer::decode_setup_unsuccessful_transfer;

    for (list, set_up) in [(vec![5, 6], vec![6]), (vec![6, 6], vec![])] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        let ran = gnb.ue(1, 1, Some(7)).await;
        gnb.add_session(1, 5);
        gnb.receive(1, 1, &session_setup(7, ran, &list)).await;
        let sent = gnb.sent();
        assert_eq!(sent.len(), 1);
        let answer = decode_pdu_session_resource_setup_response(&sent[0].2).expect("response");
        let done: Vec<u8> = answer
            .setup_list
            .unwrap_or_default()
            .iter()
            .map(|item| item.pdu_session_id)
            .collect();
        assert_eq!(done, set_up);
        let failed = answer.failed_list.expect("one failed");
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].pdu_session_id, list[0]);
        assert_eq!(
            decode_setup_unsuccessful_transfer(&failed[0].transfer).expect("cause"),
            NgSetupFailureCause::RadioNetwork(RadioNetworkCause::Other(28))
        );
        let ctx = gnb.task.find_ue_context(1).expect("UE");
        assert_eq!(ctx.get_pdu_session(5).expect("active").uplink_teid, 0x77);
        assert_eq!(ctx.get_pdu_session(6).is_some(), !set_up.is_empty());
    }
}

/// #942: every message with a location, and the two with the supported TAs, name the SNPN
/// of the cell. Without `snpn_config` none does.
#[tokio::test]
async fn an_snpn_cell_gives_the_amf_its_nid() {
    let nid = [0x7A, 0xB0, 0x12, 0x34, 0x56, 0x70];
    let location = [&[0x01, 0x07, 0x00, 6][..], &nid].concat();
    let npn_support = [&[0x01, 0x02, 0x00, 7, 0][..], &nid].concat();
    for snpn in [false, true] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        gnb.ue(1, 1, Some(7)).await;
        gnb.add_session(1, 5);
        let ctx = gnb.task.find_ue_context_mut(1).expect("UE");
        ctx.ue_security_capabilities = Some(
            nextgsim_ngap::procedures::initial_context_setup::UeSecurityCapabilitiesValue {
                nr_encryption_algorithms: 0xC000,
                nr_integrity_algorithms: 0xC000,
                eutra_encryption_algorithms: None,
                eutra_integrity_algorithms: None,
            },
        );
        let nas = || OctetString::from_slice(&[0x7e, 0, 0x41]);
        let task = &mut gnb.task;
        std::sync::Arc::make_mut(&mut task.task_base.config).snpn_config =
            snpn.then(|| nextgsim_common::config::SnpnConfig {
                nid: "7ab01234567".to_string(),
            });
        task.handle_initial_nas_delivery(2, nas(), false, 3, None, Vec::new())
            .await;
        task.handle_uplink_nas_delivery(1, nas()).await;
        task.send_handover_notify(1, 1, 7, 1).await;
        task.send_path_switch_request(1, 7).await;
        let report = LocationReportDue {
            event: nextgsim_ngap::procedures::location_reporting::LocationEvent::Direct,
            areas: Vec::new(),
        };
        task.send_location_report(1, report).await;
        task.send_ran_configuration_update(1, false).await;
        task.send_ng_setup_request(1).await;
        let sent = gnb.sent();
        let procedures: Vec<u8> = sent.iter().map(|(_, _, pdu)| pdu[1]).collect();
        assert_eq!(procedures, [15, 46, 11, 25, 18, 35, 21]);
        for (_, _, pdu) in sent {
            let ie = if matches!(pdu[1], 35 | 21) {
                &npn_support
            } else {
                &location
            };
            let found = pdu.windows(ie.len()).any(|w| w == ie);
            assert_eq!(found, snpn, "procedure {}", pdu[1]);
        }
    }
}

/// #943: the AMF gets the RedCap Indication for a UE that set up as one.
#[tokio::test]
async fn the_amf_gets_the_redcap_indication() {
    use nextgsim_ngap::procedures::initial_ue_message::decode_initial_ue_message;
    for redcap in [false, true] {
        let mut gnb = Gnb::new(&[(1, 0)]);
        let nas = OctetString::from_slice(&[0x7e, 0, 0x41]);
        gnb.task
            .handle_initial_nas_delivery(1, nas, redcap, 3, None, Vec::new())
            .await;
        let message = decode_initial_ue_message(&gnb.sent()[0].2).expect("INITIAL UE MESSAGE");
        assert_eq!(message.redcap, redcap);
    }
}
