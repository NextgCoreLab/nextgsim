//! `OnnxEngine` on a host without ONNX Runtime (#906). A test program of its own:
//! the outcome of loading the library is kept for the whole process.

use std::path::Path;

use nextgsim_ai::config::ExecutionProvider;
use nextgsim_ai::{InferenceEngine, OnnxEngine};

#[test]
fn a_model_without_a_runtime_library_is_an_error_each_time_906() {
    std::env::set_var("ORT_DYLIB_PATH", "/nonexistent/libonnxruntime.so");
    let model =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tools/d440b-model/nwdaf-trajectory-cv.onnx");
    assert!(model.exists(), "the reference model is in the repository");

    let mut errors = Vec::new();
    for _ in 0..2 {
        let mut engine = OnnxEngine::new(ExecutionProvider::Cpu).expect("no runtime needed yet");
        let error = engine.load_model(&model).expect_err("there is no runtime");
        assert!(!engine.is_ready());
        errors.push(error.to_string());
    }
    assert!(
        errors[0].contains("/nonexistent/libonnxruntime.so"),
        "{errors:?}"
    );
    assert_eq!(errors[0], errors[1]);
}
