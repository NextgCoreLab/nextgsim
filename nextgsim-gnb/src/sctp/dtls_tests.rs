//! DTLS on N2 against nextgcore's server (#896), over the kernel's SCTP on the loopback. Each
//! test ends early, saying so, on a host without it.

use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use nextgcore_sctp::dtls::{Credentials, HandshakeLimit, MAX_PLAINTEXT};
use nextgcore_sctp::{KernelSctpServer, SctpServerConfig, ServerDtls, ServerEvent};
use nextgsim_common::config::{AmfConfig, GnbConfig, N2SecurityConfig, N2SecurityMode};
use nextgsim_common::config::{SctpBackendKind, SctpFailureDetection};
use nextgsim_sbi_client::test_support::{Issued, TestPki};
use nextgsim_sctp::{DtlsSettings, SctpBackend, SctpConfig, SctpError};
use tokio::sync::mpsc;
use tokio::time::timeout;

use super::{check_n2_dtls, AmfConnection, AmfConnectionConfig, AmfConnectionEvent, SctpTask};
use crate::tasks::{
    GnbTaskBase, NgapMessage, SctpMessage, Task, TaskMessage, DEFAULT_CHANNEL_CAPACITY,
};

const AMF: &str = "amf.example";
const SOON: Duration = Duration::from_secs(6);

/// The files of one test: a CA with an AMF and a gNB.
struct Files {
    pki: TestPki,
    amf: Issued,
    gnb: Issued,
    dir: tempfile::TempDir,
}

impl Files {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let pki = TestPki::new(dir.path());
        Self {
            amf: pki.issue("amf", &[AMF], &[], None),
            gnb: pki.issue("gnb", &["gnb-1.example"], &[], None),
            pki,
            dir,
        }
    }

    fn gnb(&self, amf_name: &str) -> DtlsSettings {
        DtlsSettings {
            certificate: self.gnb.cert.clone(),
            private_key: self.gnb.key.clone(),
            ca: self.pki.ca_cert.clone(),
            amf_name: amf_name.to_owned(),
        }
    }

    /// An AMF that has `certificate` and serves only gNBs with DTLS.
    fn server_dtls(&self, certificate: &Issued) -> ServerDtls {
        let read = |path: &Path| std::fs::read(path).unwrap();
        let (chain, key) = (read(&certificate.cert), read(&certificate.key));
        let ca = read(&self.pki.ca_cert);
        let amf = Credentials::from_pem(&chain, &key, &ca, SystemTime::now()).unwrap();
        ServerDtls {
            config: amf.server().unwrap(),
            limit: HandshakeLimit::new(8, 8),
            required: true,
        }
    }
}

struct Amf {
    server: KernelSctpServer,
    events: mpsc::UnboundedReceiver<ServerEvent>,
}

impl Amf {
    /// `None` on a host without kernel SCTP.
    async fn start(dtls: Option<ServerDtls>) -> Option<Self> {
        Self::at("127.0.0.1:0".parse().unwrap(), dtls).await
    }

    async fn at(address: SocketAddr, dtls: Option<ServerDtls>) -> Option<Self> {
        let config = SctpServerConfig::default();
        let mut server = match KernelSctpServer::bind_with_dtls(address, config, dtls).await {
            Ok(server) => server,
            Err(e) => {
                eprintln!("skipping: no kernel SCTP with SCTP-AUTH on this host ({e})");
                return None;
            }
        };
        let (tx, events) = mpsc::unbounded_channel();
        server.set_event_sender(tx);
        Some(Self { server, events })
    }

    async fn event(&mut self) -> ServerEvent {
        let event = timeout(SOON, self.events.recv()).await;
        event.expect("in time").expect("the server runs")
    }

    async fn new_association(&mut self) -> u64 {
        match self.event().await {
            ServerEvent::NewAssociation { association_id, .. } => association_id,
            other => panic!("expected NewAssociation, got {other:?}"),
        }
    }

    async fn data(&mut self) -> (u16, Vec<u8>) {
        match self.event().await {
            ServerEvent::DataReceived { message, .. } => (message.stream_id, message.data.to_vec()),
            other => panic!("expected DataReceived, got {other:?}"),
        }
    }
}

async fn connect(
    amf: &Amf,
    dtls: DtlsSettings,
) -> Result<(AmfConnection, AmfConnectionEvent), SctpError> {
    let config = AmfConnectionConfig {
        local_address: "127.0.0.1:0".parse().unwrap(),
        remote_address: amf.server.local_addr(),
        sctp_config: SctpConfig {
            backend: SctpBackend::Kernel,
            max_outbound_streams: 20,
            ..SctpConfig::default()
        },
        dtls: Some(dtls),
        ..AmfConnectionConfig::default()
    };
    let mut connection = AmfConnection::new(1, config.clone());
    let event = timeout(SOON, connection.connect(&config))
        .await
        .expect("an answer in time")?;
    Ok((connection, event))
}

/// The next event of a connection, waited for as the task does it.
async fn next(connection: &mut AmfConnection) -> AmfConnectionEvent {
    timeout(SOON, async {
        loop {
            if let Some(event) = connection.next_event().unwrap() {
                return event;
            }
            connection.ready().await;
            connection.service().await.unwrap();
        }
    })
    .await
    .expect("an event in time")
}

async fn next_message(connection: &mut AmfConnection) -> (u16, Vec<u8>) {
    match next(connection).await {
        AmfConnectionEvent::MessageReceived { stream, data, .. } => (stream, data.data().to_vec()),
        other => panic!("expected a message, got {other:?}"),
    }
}

#[tokio::test]
async fn ngap_goes_both_ways_under_dtls_896() {
    let files = Files::new();
    let Some(mut amf) = Amf::start(Some(files.server_dtls(&files.amf))).await else {
        return;
    };
    let (mut gnb, up) = connect(&amf, files.gnb(AMF)).await.unwrap();
    assert!(
        matches!(
            up,
            AmfConnectionEvent::AssociationUp {
                out_streams: 10,
                ..
            }
        ),
        "nextgcore takes 10 streams: {up:?}"
    );
    assert_ne!(gnb.local_address().port(), 0);
    let id = amf.new_association().await;
    let names = amf.server.peer_names(id);
    assert_eq!(names, Some(vec!["gnb-1.example".to_owned()]), "under DTLS");

    gnb.send(0, b"NG SETUP REQUEST").await.unwrap();
    assert_eq!(amf.data().await, (0, b"NG SETUP REQUEST".to_vec()));
    amf.server.send(id, 0, b"NG SETUP RESPONSE").await.unwrap();
    assert_eq!(
        next_message(&mut gnb).await,
        (0, b"NG SETUP RESPONSE".to_vec())
    );
    // More than is read ahead, in order.
    for n in 0..40u8 {
        amf.server.send(id, 1, &[n; 9]).await.unwrap();
    }
    for n in 0..40u8 {
        assert_eq!(next_message(&mut gnb).await, (1, vec![n; 9]));
    }

    // What was sent before the end arrives.
    gnb.send(2, b"last").await.unwrap();
    gnb.close().await.unwrap();
    assert_eq!(amf.data().await, (2, b"last".to_vec()));
    let end = amf.event().await;
    assert!(
        matches!(end, ServerEvent::AssociationClosed { .. }),
        "{end:?}"
    );
}

/// While NGAP has no room, the task waits with a message unread. It must not turn without a
/// pause then, and it has to see the end.
#[tokio::test]
async fn an_unread_message_is_told_once_and_survives_the_end_896() {
    let files = Files::new();
    let Some(mut amf) = Amf::start(Some(files.server_dtls(&files.amf))).await else {
        return;
    };
    let (mut gnb, _) = connect(&amf, files.gnb(AMF)).await.unwrap();
    let id = amf.new_association().await;
    amf.server.send(id, 0, b"one").await.unwrap();
    amf.server.send(id, 0, b"two").await.unwrap();
    timeout(SOON, gnb.ready()).await.expect("a message is here");
    let again = timeout(Duration::from_millis(200), gnb.ready()).await;
    assert!(again.is_err(), "nothing new");
    assert!(!gnb.has_ended());

    amf.server.close_association(id).unwrap();
    timeout(SOON, gnb.ready()).await.expect("the end is here");
    assert!(gnb.has_ended());
    assert_eq!(next_message(&mut gnb).await, (0, b"one".to_vec()));
    assert_eq!(next_message(&mut gnb).await, (0, b"two".to_vec()));
    let end = next(&mut gnb).await;
    assert!(
        matches!(end, AmfConnectionEvent::AssociationDown { .. }),
        "{end:?}"
    );
}

/// The task drops the connection to an AMF that has moved.
#[tokio::test]
async fn a_dropped_connection_ends_the_association_896() {
    let files = Files::new();
    let Some(mut amf) = Amf::start(Some(files.server_dtls(&files.amf))).await else {
        return;
    };
    let (gnb, _) = connect(&amf, files.gnb(AMF)).await.unwrap();
    amf.new_association().await;
    drop(gnb);
    let end = amf.event().await;
    assert!(
        matches!(end, ServerEvent::AssociationClosed { .. }),
        "{end:?}"
    );
}

/// One message that DTLS cannot carry does not end the association, which has all UEs.
#[tokio::test]
async fn a_message_too_long_for_dtls_is_an_error_of_its_own_896() {
    let files = Files::new();
    let Some(mut amf) = Amf::start(Some(files.server_dtls(&files.amf))).await else {
        return;
    };
    let (mut gnb, _) = connect(&amf, files.gnb(AMF)).await.unwrap();
    amf.new_association().await;
    let error = gnb.send(1, &vec![7; MAX_PLAINTEXT + 1]).await.unwrap_err();
    assert!(
        matches!(
            error,
            SctpError::MessageTooLong {
                octets: 16385,
                limit: 16384
            }
        ),
        "{error}"
    );
    gnb.send(1, &vec![8; MAX_PLAINTEXT]).await.unwrap();
    assert_eq!(amf.data().await, (1, vec![8; MAX_PLAINTEXT]));
}

/// Nothing of NGAP reaches an AMF that is not the one meant.
#[tokio::test]
async fn another_amf_is_refused_before_ng_setup_896() {
    let files = Files::new();
    let other_dir = tempfile::tempdir().unwrap();
    let other_ca = TestPki::new(other_dir.path()).issue("amf", &[AMF], &[], None);
    let another_gnb = files.pki.issue("gnb-2", &["gnb-2.example"], &[], None);
    for (what, certificate) in [("CA", &other_ca), ("name", &another_gnb)] {
        let Some(mut amf) = Amf::start(Some(files.server_dtls(certificate))).await else {
            return;
        };
        let Err(error) = connect(&amf, files.gnb(AMF)).await else {
            panic!("an AMF with another {what} is accepted");
        };
        assert!(error.to_string().contains("DTLS with 127.0.0.1"), "{error}");
        let quiet = timeout(Duration::from_millis(300), amf.events.recv()).await;
        assert!(
            quiet.is_err(),
            "{what}: the AMF has no association: {quiet:?}"
        );
    }
}

/// The AMF refuses the gNB: the gNB learns it from the alert and is not connected.
#[tokio::test]
async fn a_gnb_of_another_ca_is_refused_896() {
    let files = Files::new();
    let Some(amf) = Amf::start(Some(files.server_dtls(&files.amf))).await else {
        return;
    };
    let other_dir = tempfile::tempdir().unwrap();
    let stranger = TestPki::new(other_dir.path()).issue("gnb", &["gnb-1.example"], &[], None);
    let settings = DtlsSettings {
        certificate: stranger.cert,
        private_key: stranger.key,
        ..files.gnb(AMF)
    };
    let error = connect(&amf, settings).await.map(|_| ()).unwrap_err();
    assert!(error.to_string().contains("alert"), "{error}");
}

fn n2(settings: DtlsSettings) -> N2SecurityConfig {
    N2SecurityConfig {
        mode: N2SecurityMode::Required,
        certificate: Some(settings.certificate),
        private_key: Some(settings.private_key),
        ca: Some(settings.ca),
        amf_name: Some(settings.amf_name),
        external_protection: false,
    }
}

fn gnb_config(amf: SocketAddr, settings: DtlsSettings) -> GnbConfig {
    GnbConfig {
        amf_configs: vec![AmfConfig::new(amf.ip(), amf.port())],
        sctp_backend: SctpBackendKind::Kernel,
        sctp_failure_detection: SctpFailureDetection::default(),
        n2_security: n2(settings),
        ..Default::default()
    }
}

/// The whole task: what the gNB asks for in its file is what goes over N2.
struct Gnb {
    sctp: mpsc::Sender<TaskMessage<SctpMessage>>,
    ngap: mpsc::Receiver<TaskMessage<NgapMessage>>,
}

impl Gnb {
    async fn start(config: GnbConfig) -> Self {
        let request = SctpMessage::ConnectionRequest {
            client_id: 0,
            local_address: "127.0.0.1".into(),
            local_port: 0,
            remote_address: config.amf_configs[0].address.clone(),
            remote_port: config.amf_configs[0].port,
            ppid: nextgsim_sctp::NGAP_PPID,
        };
        let (base, _app, ngap, _rrc, _gtp, _rls, _sctp) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);
        let (sctp, rx) = mpsc::channel(16);
        tokio::spawn(async move { SctpTask::new(base).run(rx).await });
        sctp.send(TaskMessage::Message(request)).await.unwrap();
        Self { sctp, ngap }
    }

    async fn next(&mut self) -> NgapMessage {
        match timeout(SOON, self.ngap.recv()).await {
            Ok(Some(TaskMessage::Message(message))) => message,
            other => panic!("expected a message to NGAP, got {other:?}"),
        }
    }

    async fn send(&self, data: &[u8]) {
        let message = SctpMessage::SendMessage {
            client_id: 0,
            stream: 0,
            buffer: nextgsim_common::OctetString::from_slice(data),
        };
        self.sctp.send(TaskMessage::Message(message)).await.unwrap();
    }
}

#[tokio::test]
async fn the_task_connects_with_dtls_and_again_after_a_restart_896() {
    let files = Files::new();
    let Some(mut amf) = Amf::start(Some(files.server_dtls(&files.amf))).await else {
        return;
    };
    let address = amf.server.local_addr();
    let mut gnb = Gnb::start(gnb_config(address, files.gnb(AMF))).await;
    let up = gnb.next().await;
    assert!(
        matches!(up, NgapMessage::SctpAssociationUp { .. }),
        "{up:?}"
    );
    let id = amf.new_association().await;

    // The one that is too long is left out, and the association stays.
    gnb.send(&vec![1; MAX_PLAINTEXT + 1]).await;
    gnb.send(b"after").await;
    assert_eq!(amf.data().await, (0, b"after".to_vec()));
    amf.server.send(id, 0, b"answer").await.unwrap();
    let answer = gnb.next().await;
    assert!(
        matches!(&answer, NgapMessage::ReceiveNgapPdu { pdu, .. } if pdu.data() == b"answer"),
        "{answer:?}"
    );

    amf.server.close_association(id).unwrap();
    let down = gnb.next().await;
    assert!(
        matches!(down, NgapMessage::SctpAssociationDown { .. }),
        "{down:?}"
    );
    drop(amf);
    // A renewed certificate is used without a start of the gNB.
    files.pki.issue("gnb", &["gnb-9.example"], &[], None);
    let begin = Instant::now();
    let mut amf = loop {
        // The port can still belong to the end of the old association.
        match Amf::at(address, Some(files.server_dtls(&files.amf))).await {
            Some(amf) => break amf,
            None => assert!(begin.elapsed() < SOON, "the AMF does not start again"),
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    while !matches!(gnb.next().await, NgapMessage::SctpAssociationUp { .. }) {}
    let id = amf.new_association().await;
    let names = amf.server.peer_names(id);
    assert_eq!(names, Some(vec!["gnb-9.example".to_owned()]));
}

/// An AMF without DTLS is not used, also after several attempts.
#[tokio::test]
async fn an_amf_without_dtls_gets_nothing_896() {
    let files = Files::new();
    let Some(mut amf) = Amf::start(None).await else {
        return;
    };
    let mut gnb = Gnb::start(gnb_config(amf.server.local_addr(), files.gnb(AMF))).await;
    for _ in 0..2 {
        let down = gnb.next().await;
        assert!(
            matches!(down, NgapMessage::SctpAssociationDown { .. }),
            "{down:?}"
        );
    }
    while let Ok(event) = amf.events.try_recv() {
        assert!(
            !matches!(event, ServerEvent::DataReceived { .. }),
            "{event:?}"
        );
    }
}

#[test]
fn the_start_checks_the_files_896() {
    let files = Files::new();
    let check = |settings: DtlsSettings| {
        check_n2_dtls(&gnb_config("127.0.0.1:1".parse().unwrap(), settings))
    };
    if let Err(e) = check(files.gnb(AMF)) {
        assert!(e.contains("SCTP-AUTH on this host"), "{e}");
        eprintln!("skipping: {e}");
        return;
    }
    let broken = files.dir.path().join("broken.pem");
    std::fs::write(&broken, "no PEM").unwrap();
    let missing = files.dir.path().join("missing.pem");
    for (settings, expected) in [
        (
            DtlsSettings {
                ca: missing,
                ..files.gnb(AMF)
            },
            "missing.pem",
        ),
        (
            DtlsSettings {
                certificate: broken,
                ..files.gnb(AMF)
            },
            "nothing usable",
        ),
        (
            DtlsSettings {
                private_key: files.amf.key.clone(),
                ..files.gnb(AMF)
            },
            "does not belong to the certificate",
        ),
        (files.gnb("not a name"), "is no DNS name"),
    ] {
        let error = check(settings).unwrap_err();
        assert!(error.contains(expected), "{expected}: {error}");
        assert!(!error.contains("BEGIN"), "{error}");
    }
}
