//! SHE Client Task for UE - Edge inference and workload offloading

use crate::tasks::{SheClientMessage, Task, TaskMessage, UeTaskBase};
use tokio::sync::mpsc;
use tracing::{debug, info};

pub struct SheClientTask {
    _task_base: UeTaskBase,
    pending_requests: u64,
}

impl SheClientTask {
    pub fn new(task_base: UeTaskBase) -> Self {
        Self {
            _task_base: task_base,
            pending_requests: 0,
        }
    }
}

#[async_trait::async_trait]
impl Task for SheClientTask {
    type Message = SheClientMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!("SHE Client task started");
        // Demo D443A (#471): the EEC client, when the demo is active and the
        // config has an `eec:` block; a UE without the demo is unchanged.
        #[cfg(feature = "demo-d443a-edge-budget")]
        super::d443a::start(self._task_base.config.eec.as_ref());
        // Demo D443B (#472): the EEC's Act 2 session, when that demo is
        // active too and the `eec:` block has a `notify:` block.
        #[cfg(feature = "demo-d443b-eas-lifecycle")]
        super::d443b::start(self._task_base.config.eec.as_ref());
        loop {
            match rx.recv().await {
                Some(TaskMessage::Message(msg)) => match msg {
                    SheClientMessage::InferenceRequest {
                        model_id,
                        input: _,
                        input_shape: _,
                        deadline_ms: _,
                        response_tx: _,
                    } => {
                        debug!("SHE Client: Inference request for model '{}'", model_id);
                        self.pending_requests += 1;
                    }
                    SheClientMessage::CancelInference { request_id } => {
                        debug!("SHE Client: Cancel request {}", request_id);
                    }
                    SheClientMessage::EdgeNodeUpdate { nodes } => {
                        debug!("SHE Client: Edge node update ({} nodes)", nodes.len());
                    }
                    SheClientMessage::OffloadComputation {
                        computation_type,
                        data: _,
                        response_tx: _,
                    } => {
                        debug!("SHE Client: Offload computation '{}'", computation_type);
                    }
                },
                Some(TaskMessage::Shutdown) => break,
                None => break,
            }
        }
        info!(
            "SHE Client task stopped, {} pending requests",
            self.pending_requests
        );
    }
}
