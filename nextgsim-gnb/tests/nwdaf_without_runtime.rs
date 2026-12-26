//! The NWDAF task with a model file but without ONNX Runtime (#906). A test
//! program of its own: the outcome of loading the library is kept for the whole
//! process.
#![cfg(feature = "nextgsim-nwdaf")]

use std::path::Path;

use nextgsim_common::config::GnbConfig;
use nextgsim_gnb::nwdaf::NwdafTask;
use nextgsim_gnb::tasks::{GnbTaskBase, NwdafMessage, Task, TaskMessage, DEFAULT_CHANNEL_CAPACITY};
use tokio::sync::mpsc;

#[tokio::test]
async fn the_task_starts_and_runs_without_a_runtime_library_906() {
    std::env::set_var("ORT_DYLIB_PATH", "/nonexistent/libonnxruntime.so");
    let model =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tools/d440b-model/nwdaf-trajectory-cv.onnx");
    assert!(model.exists(), "the reference model is in the repository");
    let config = GnbConfig {
        nwdaf_model_path: Some(model),
        ..Default::default()
    };
    let (base, _app, _ngap, _rrc, _gtp, _rls, _sctp) =
        GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
    let mut task = NwdafTask::new(base);

    let (tx, rx) = mpsc::channel(16);
    for x in 0..5 {
        let report = NwdafMessage::UeMeasurement {
            ue_id: 1,
            rsrp: Some(-80.0),
            rsrq: None,
            position: (x as f32, 0.0, 0.0),
        };
        tx.send(TaskMessage::Message(report)).await.unwrap();
    }
    let ask = NwdafMessage::PredictTrajectory {
        ue_id: 1,
        horizon_ms: 1000,
    };
    tx.send(TaskMessage::Message(ask)).await.unwrap();
    tx.send(TaskMessage::Shutdown).await.unwrap();
    // A use of the missing library would panic here.
    task.run(rx).await;
}
