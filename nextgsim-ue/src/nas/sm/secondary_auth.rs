//! The secondary authentication of the UE by a DN-AAA server (TS 33.501 §11.1.2): the
//! credentials per DNN and the EAP peer (RFC 3748), with EAP-MD5 only. It is for tests of the
//! network: EAP-MD5 gives no keys and does not authenticate the server.
//!
//! The 5GSM layer passes EAP messages on (TS 24.501 §6.3.1.1) and does not look at them. An
//! identity, a password and an EAP message are never logged.

use std::fmt;

use md5::{Digest, Md5};
use nextgsim_common::config::UeConfig;
use tracing::{info, warn};

/// RFC 3748 §4
const REQUEST: u8 = 1;
const RESPONSE: u8 = 2;
const SUCCESS: u8 = 3;
const FAILURE: u8 = 4;

/// RFC 3748 §5
const IDENTITY: u8 = 1;
const NOTIFICATION: u8 = 2;
const NAK: u8 = 3;
const MD5_CHALLENGE: u8 = 4;

/// The most octets that the SM PDU DN request container holds (TS 24.501 §9.11.4.15)
const MOST_IDENTITY_OCTETS: usize = 253;

/// The credentials of the UE for one DNN.
#[derive(Clone)]
pub struct DnCredentials {
    dnn: String,
    identity: String,
    password: Vec<u8>,
    identity_in_request: bool,
}

impl fmt::Debug for DnCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DnCredentials")
            .field("dnn", &self.dnn)
            .finish_non_exhaustive()
    }
}

impl DnCredentials {
    /// Those of `sessions[].secondary_auth`. An error names the DNN and the setting, not what
    /// is in the file.
    pub fn from_config(config: &UeConfig) -> Result<Vec<Self>, String> {
        let mut all: Vec<Self> = Vec::new();
        for session in &config.sessions {
            let Some(auth) = &session.secondary_auth else {
                continue;
            };
            let Some(dnn) = session.apn.clone() else {
                return Err("sessions[].secondary_auth needs the apn of the session".into());
            };
            let wrong = |what: &str| Err(format!("secondary_auth of the DNN {dnn}: {what}"));
            if session.is_emergency {
                // TS 24.501 §6.3.1.1
                return wrong("an emergency session is never authenticated by the DN");
            }
            let identity = auth.identity.as_str();
            if identity.is_empty()
                || identity.len() > MOST_IDENTITY_OCTETS
                || identity.contains(|c: char| c.is_control() || c.is_whitespace())
            {
                return wrong("the identity must be a network access identifier (RFC 7542)");
            }
            let mut password = match std::fs::read(&auth.password_file) {
                Ok(password) => password,
                Err(e) => return wrong(&format!("cannot read password_file: {e}")),
            };
            for end in [b'\n', b'\r'] {
                password.pop_if(|last| *last == end);
            }
            if password.is_empty() {
                return wrong("password_file is empty");
            }
            let new = Self {
                identity: identity.to_owned(),
                password,
                identity_in_request: auth.identity_in_request,
                dnn: dnn.clone(),
            };
            match Self::of(&all, Some(&dnn)) {
                None => all.push(new),
                Some(old) if old.same_as(&new) => {}
                Some(_) => return wrong("another session has other credentials for this DNN"),
            }
        }
        Ok(all)
    }

    fn same_as(&self, other: &Self) -> bool {
        self.identity == other.identity
            && self.password == other.password
            && self.identity_in_request == other.identity_in_request
    }

    /// The credentials for `dnn`.
    pub(super) fn of<'a>(all: &'a [Self], dnn: Option<&str>) -> Option<&'a Self> {
        let dnn = dnn?;
        all.iter().find(|c| c.dnn.eq_ignore_ascii_case(dnn))
    }

    /// The DN-specific identity for a PDU SESSION ESTABLISHMENT REQUEST.
    pub(super) fn identity_for_request(&self) -> Option<Vec<u8>> {
        self.identity_in_request
            .then(|| self.identity.clone().into_bytes())
    }
}

/// The answer of the EAP peer to `packet`; `None` if it is silently discarded (RFC 3748 §4).
///
/// A UE without credentials answers too, so that the network need not wait for its timer: with
/// an empty identity (§5.1), and with a Nak that names no other method (§5.3.1).
pub(super) fn answer(credentials: Option<&DnCredentials>, packet: &[u8]) -> Option<Vec<u8>> {
    let (&[code, identifier, high, low], _) = packet.split_first_chunk::<4>()?;
    let packet = packet.get(4..usize::from(u16::from_be_bytes([high, low])))?;
    let (&kind, data) = packet.split_first()?;
    if code != REQUEST {
        return None;
    }
    let respond = |kind: u8, data: &[u8]| {
        let length = u16::try_from(5 + data.len()).ok()?.to_be_bytes();
        let head = [RESPONSE, identifier, length[0], length[1], kind];
        Some([&head, data].concat())
    };
    match (kind, credentials) {
        (IDENTITY, _) => respond(
            IDENTITY,
            credentials.map_or(&[], |own| own.identity.as_bytes()),
        ),
        (NOTIFICATION, _) => respond(NOTIFICATION, &[]),
        (NAK, _) => None,
        (MD5_CHALLENGE, Some(own)) => {
            // RFC 3748 §5.4, RFC 1994 §4.1
            let (&size, rest) = data.split_first()?;
            let challenge = rest.get(..usize::from(size)).filter(|c| !c.is_empty())?;
            let value = Md5::new()
                .chain_update([identifier])
                .chain_update(&own.password)
                .chain_update(challenge)
                .finalize();
            respond(MD5_CHALLENGE, &[&[16], value.as_slice()].concat())
        }
        (_, Some(_)) => respond(NAK, &[MD5_CHALLENGE]),
        (_, None) => respond(NAK, &[0]),
    }
}

/// What the EAP message at the end of an authentication says; `None` for any other message.
fn accepted(packet: &[u8]) -> Option<bool> {
    match packet {
        [SUCCESS, _, 0, 4, ..] => Some(true),
        [FAILURE, _, 0, 4, ..] => Some(false),
        _ => None,
    }
}

/// Logs the end of the authentication of the PDU session `psi`.
pub(super) fn log_end(psi: u8, eap: Option<&[u8]>) {
    match eap.map(accepted) {
        None => {}
        Some(Some(true)) => info!("Secondary authentication of PDU session {psi}: EAP-Success"),
        Some(Some(false)) => warn!("Secondary authentication of PDU session {psi}: EAP-Failure"),
        Some(None) => warn!("Secondary authentication of PDU session {psi}: an unusable result"),
    }
}

#[cfg(test)]
pub(super) fn credentials_for_test(dnn: &str, identity_in_request: bool) -> DnCredentials {
    DnCredentials {
        dnn: dnn.into(),
        identity: "ue1@dn.example".into(),
        password: b"MD5password".to_vec(),
        identity_in_request,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextgsim_common::config::{SecondaryAuthConfig, SessionConfig};

    fn own() -> DnCredentials {
        credentials_for_test("enterprise", true)
    }

    fn request(kind: u8, data: &[u8]) -> Vec<u8> {
        let length = u8::try_from(5 + data.len()).unwrap();
        [&[1, 7, 0, length, kind], data].concat()
    }

    #[test]
    fn the_peer_answers_identity_and_md5_2670() {
        let own = own();
        let answer = |packet: &[u8]| super::answer(Some(&own), packet);
        assert_eq!(
            answer(&request(1, b"who?")).unwrap(),
            [&[2, 7, 0, 19, 1], &b"ue1@dn.example"[..]].concat()
        );
        assert_eq!(answer(&request(2, b"text")).unwrap(), [2, 7, 0, 5, 2]);

        let challenge = [&[16], &[0x5A; 16][..], b"server"].concat();
        let got = answer(&request(4, &challenge)).unwrap();
        // MD5 of 07, the password and the challenge, from another implementation
        let value = [
            0xE1, 0xA3, 0xF0, 0x2A, 0x9F, 0x5D, 0x79, 0xA1, 0xB4, 0x11, 0x2E, 0xC1, 0xD6, 0x3D,
            0xDE, 0x82,
        ];
        assert_eq!(got, [&[2, 7, 0, 22, 4, 16], &value[..]].concat());
        // A repeated request gets the same answer
        assert_eq!(answer(&request(4, &challenge)).unwrap(), got);

        // EAP-TLS and an expanded type: only EAP-MD5 is there
        for kind in [13, 254] {
            assert_eq!(answer(&request(kind, &[0])).unwrap(), [2, 7, 0, 6, 3, 4]);
        }
    }

    #[test]
    fn a_ue_without_credentials_answers_too_2670() {
        let answer = |packet: &[u8]| super::answer(None, packet);
        assert_eq!(answer(&request(1, &[])).unwrap(), [2, 7, 0, 5, 1]);
        let challenge = [&[16], &[0x5A; 16][..]].concat();
        assert_eq!(answer(&request(4, &challenge)).unwrap(), [2, 7, 0, 6, 3, 0]);
    }

    #[test]
    fn a_wrong_eap_packet_is_discarded_2670() {
        let own = own();
        for wrong in [
            &[][..],
            &[1, 7, 0],
            &[1, 7, 0, 4],
            &[1, 7, 0, 3, 1],
            &[1, 7, 0, 9, 1],
            &[2, 7, 0, 5, 1],
            &[3, 7, 0, 4],
            &[1, 7, 0, 5, 3],
            &[1, 7, 0, 5, 4],
            &[1, 7, 0, 6, 4, 0],
            &[1, 7, 0, 8, 4, 16, 1, 2],
        ] {
            assert_eq!(answer(Some(&own), wrong), None, "{wrong:?}");
        }
        // Octets after the length are padding
        assert_eq!(
            answer(Some(&own), &[1, 7, 0, 5, 2, 9, 9]).unwrap(),
            [2, 7, 0, 5, 2]
        );
    }

    #[test]
    fn the_end_is_success_or_failure_2670() {
        assert_eq!(accepted(&[3, 7, 0, 4]), Some(true));
        assert_eq!(accepted(&[4, 7, 0, 4]), Some(false));
        for other in [&[][..], &[3, 7, 0], &[1, 7, 0, 5, 1]] {
            assert_eq!(accepted(other), None);
        }
    }

    #[test]
    fn the_credentials_come_from_the_config_2670() {
        let file = |name: &str, content: &[u8]| {
            let path =
                std::env::temp_dir().join(format!("nextgsim-2670-{}-{name}", std::process::id()));
            std::fs::write(&path, content).unwrap();
            path
        };
        let session =
            |apn: Option<&str>, identity: &str, password_file: &std::path::Path| SessionConfig {
                apn: apn.map(Into::into),
                secondary_auth: Some(SecondaryAuthConfig {
                    identity: identity.into(),
                    password_file: password_file.into(),
                    identity_in_request: true,
                }),
                ..SessionConfig::default()
            };
        let read = |sessions: Vec<SessionConfig>| {
            DnCredentials::from_config(&UeConfig {
                sessions,
                ..UeConfig::default()
            })
        };
        let good = file("good", b"pass word\r\n");
        let other = file("other", b"secret-2670");
        let empty = file("empty", b"\n");

        assert!(read(vec![SessionConfig::default()]).unwrap().is_empty());
        let one = session(Some("enterprise"), "ue1@dn", &good);
        let all = read(vec![one.clone(), one.clone()]).unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].password, b"pass word");
        assert!(DnCredentials::of(&all, Some("Enterprise")).is_some());
        assert!(DnCredentials::of(&all, Some("internet")).is_none());
        assert!(DnCredentials::of(&all, None).is_none());
        let shown = format!("{all:?}");
        assert!(!shown.contains("ue1") && !shown.contains("pass"), "{shown}");

        let emergency = SessionConfig {
            is_emergency: true,
            ..one.clone()
        };
        let long = "a".repeat(254);
        for (what, sessions) in [
            ("no DNN", vec![session(None, "ue1", &good)]),
            ("emergency", vec![emergency]),
            ("no identity", vec![session(Some("a"), "", &good)]),
            ("a space", vec![session(Some("a"), "ue 1", &good)]),
            ("too long", vec![session(Some("a"), &long, &good)]),
            ("empty file", vec![session(Some("a"), "ue1", &empty)]),
            (
                "no file",
                vec![session(Some("a"), "ue1", "/nonexistent/2670".as_ref())],
            ),
            (
                "two passwords",
                vec![one, session(Some("ENTERPRISE"), "ue1@dn", &other)],
            ),
        ] {
            let error = read(sessions).expect_err(what);
            assert!(!error.contains("secret-2670"), "{error}");
        }
        for path in [good, other, empty] {
            std::fs::remove_file(path).unwrap();
        }
    }
}
