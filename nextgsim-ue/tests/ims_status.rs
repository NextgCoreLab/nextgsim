//! Voice over IMS in the `status` of a running `nr-ue` (nextgcore #3866). There is no gNB, so the
//! UE does not register.
#![cfg(unix)]

mod nr_ue;

use nr_ue::{ask, start};

#[test]
fn status_shows_voice_only_with_ims_on() {
    for (supi, more, shown) in [
        ("999700000038661", "\nims: {enabled: true}\n", true),
        ("999700000038662", "\nims: {enabled: false}\n", false),
        ("999700000038663", "", false),
    ] {
        let (_ue, port, _log) = start(supi, more);
        let status = ask(port, "status").expect("the status");
        let has_line = status.contains("\nims-voice: not supported\n");
        assert_eq!(has_line, shown, "{more}: {status}");
        assert_eq!(status.contains("ims"), shown, "{more}: {status}");
    }
}
