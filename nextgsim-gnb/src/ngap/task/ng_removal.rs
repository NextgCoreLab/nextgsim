//! NG Removal (TS 38.413 §8.7.9, #1042), by the command `ng-removal`.

use nextgsim_ngap::procedures::ng_removal::{encode_ng_removal_request, NgRemovalAnswer};

use super::*;

/// How long the gNB waits before it logs that no answer came. TS 38.413 has no timer for it.
pub(super) const NG_REMOVAL_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);

impl NgapTask {
    /// Asks the AMF of the association `amf_id` to remove the NG interface. Nothing changes
    /// before its answer.
    pub(super) async fn send_ng_removal_request(&mut self, amf_id: i32) {
        let Some(ctx) = self.amf_contexts.get_mut(&amf_id) else {
            warn!("No NG Removal: there is no AMF[{amf_id}]");
            return;
        };
        if !ctx.is_selectable() {
            warn!(
                "No NG Removal: AMF[{amf_id}] has no NG interface ({})",
                ctx.state
            );
            return;
        }
        let config = &self.task_base.config;
        let gnb_id = GnbId {
            plmn_identity: config.plmn.to_ran_octets(),
            gnb_id_value: config.gnb_id(),
            gnb_id_length: config.gnb_id_length,
        };
        match encode_ng_removal_request(&gnb_id) {
            Ok(request) => {
                ctx.removal_requested = true;
                self.guard_timers.start(
                    Instant::now(),
                    NG_REMOVAL_RESPONSE_TIMEOUT,
                    GuardTimer::NgRemovalResponse { amf_id },
                );
                self.send_ngap_non_ue(amf_id, 0, request).await;
                info!("Sent NG Removal Request to AMF[{amf_id}]");
            }
            Err(e) => error!("Failed to encode the NG Removal Request: {e}"),
        }
    }

    /// The answer of the AMF, also a late one.
    pub(super) async fn handle_ng_removal_answer(&mut self, amf_id: i32, answer: NgRemovalAnswer) {
        let ctx = self.amf_contexts.get_mut(&amf_id);
        if !ctx.is_some_and(|ctx| std::mem::take(&mut ctx.removal_requested)) {
            warn!("AMF[{amf_id}] answers an NG Removal Request that was not sent: {answer:?}");
            return;
        }
        self.guard_timers
            .cancel(GuardTimer::NgRemovalResponse { amf_id });
        match answer {
            NgRemovalAnswer::Removed => self.remove_ng_interface(amf_id).await,
            NgRemovalAnswer::Refused(cause) => {
                warn!("AMF[{amf_id}] refuses to remove the NG interface: cause={cause:?}");
            }
        }
    }

    /// "The NG-RAN node shall initiate removal of the TNL association towards the AMF and may
    /// remove all resources associated with that interface": all its associations and UEs. The
    /// SCTP task does not connect again after a `ConnectionClose`.
    async fn remove_ng_interface(&mut self, amf_id: i32) {
        let mut associations: Vec<i32> = self
            .sibling_associations(amf_id)
            .map(|ctx| ctx.ctx_id)
            .collect();
        associations.push(amf_id);
        for id in associations {
            self.release_ues_of_association(id).await;
            self.amf_contexts.remove(&id);
            self.stop_setup_timers(id);
            self.tnla_client_ids.retain(|_, client_id| *client_id != id);
            let msg = SctpMessage::ConnectionClose { client_id: id };
            if let Err(e) = self.task_base.sctp_tx.send(msg).await {
                error!("Failed to close the association AMF[{id}]: {e}");
            }
        }
        info!("The NG interface to AMF[{amf_id}] is removed");
        self.update_initialization_status().await;
    }
}
