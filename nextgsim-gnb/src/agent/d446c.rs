//! Demo D446C (nextgsim#485): the core decides which third-party agent may read
//! network analytics. Three agents run in the gNB process as stand-ins for
//! agents outside the network, each with an identity of its own:
//!
//! - a **client-credentials** agent registers at the NRF as an AF with its own
//!   certificate and CCA key (TS 33.501 §13.4.1.1), asks for an access token for
//!   `nnwdaf-analyticsinfo`, and with it asks the NWDAF for NF load analytics
//!   (Nnwdaf_AnalyticsInfo_Request, TS 29.520 §4.3.2.2). The demo runs two: the
//!   NWDAF grants one of them at the NRF and not the other. Neither is told
//!   which it is, and nothing here decides it.
//! - a **forged-bearer** agent never asks the NRF. It calls the NWDAF with a
//!   token it signed itself, which the NWDAF must refuse.
//!
//! **What is retried.** Discovery, until an NWDAF is registered; a registration
//! the NRF did not take; and a token refused `invalid_client`, which is what the
//! NRF answers until the agent's public key is in its trusted-keys directory.
//! Each has a deadline from the config, and only its first failure and its outcome
//! are recorded. Any other refusal is the NRF's decision and is final. Without a
//! token nothing is sent to the NWDAF.
//!
//! **Stated limits.**
//! - The agents make one request each. Their profiles are kept registered while
//!   the gNB runs and are not removed when it stops: the NRF drops them when
//!   their heart-beats stop.
//! - A token is a bearer token: who holds it can use it until it expires.
//! - The NWDAF is called over the scheme its profile at the NRF names. Where that is
//!   `http`, as in a core with cleartext SBI, the token travels in cleartext between
//!   the gNB's pod and the NWDAF's.
//!
//! Every step is in the agent demos' audit ([`super::audit`]). No part of a token
//! or key is logged.

use std::time::Duration;

use nextgsim_common::config::{AgentOauthConfig, GnbConfig, OauthAgentBehaviour, OauthAgentConfig};
use nextgsim_sbi_client::nrf::{beat_every, keep_registered, producer_in, try_register_af};
use nextgsim_sbi_client::{
    CcaKey, Method, NrfTls, OAuth2Config, SbiClient, SbiClientConfig, SbiError, Scope,
};
use serde_json::Value;
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::audit::{record, Audit};
use crate::demo::D446C_KEY;

/// The NF type the agents register as.
const NF_TYPE: &str = "AF";
/// The producer's NF type.
const TARGET_NF_TYPE: &str = "NWDAF";
/// The service the agents ask for, and the scope of the token for it.
const SERVICE: &str = "nnwdaf-analyticsinfo";
/// The analytics they ask for.
const EVENT: &str = "NF_LOAD";
/// The time one request may take.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Runs `config`'s agents while the demo is active in this process. The agents
/// end when the returned set is dropped.
pub fn spawn_if_active(config: &GnbConfig, audit: &Audit) -> JoinSet<()> {
    let mut tasks = JoinSet::new();
    if nextgsim_demo::active_mode(D446C_KEY).is_none() {
        return tasks;
    }
    // Startup built the same agents, so neither arm below is expected.
    match config.agent_oauth.as_ref().map(Agents::from_config) {
        Some(Ok(agents)) => {
            tasks.spawn(agents.run(audit.clone()));
        }
        Some(Err(e)) => record(audit, D446C_KEY, "Failed", "-", e),
        None => record(
            audit,
            D446C_KEY,
            "Failed",
            "-",
            "no agent_oauth block".into(),
        ),
    }
    tasks
}

/// The agents, their keys loaded.
pub struct Agents {
    config: AgentOauthConfig,
    agents: Vec<Agent>,
}

struct Agent {
    id: String,
    nf_instance_id: String,
    as_who: As,
}

enum As {
    /// The client that gets it tokens and presents its certificate.
    Client(SbiClient),
    /// Its key, which exists only in this process and which nobody trusts.
    Forger { key: CcaKey, client: SbiClient },
}

impl Agents {
    /// The agents of `config`. Loads or creates each client-credentials agent's
    /// CCA key, publishes the public half and checks the certificate files.
    pub fn from_config(config: &AgentOauthConfig) -> Result<Self, String> {
        config.validate().map_err(|e| format!("agent_oauth.{e}"))?;
        let agents = config
            .agents
            .iter()
            .map(|a| {
                Agent::new(config, a).map_err(|e| format!("agent_oauth.agents[{}]: {e}", a.id))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            config: config.clone(),
            agents,
        })
    }

    /// Finds the NWDAF, then lets every agent ask it, all at once.
    pub async fn run(self, audit: Audit) {
        let Some(nwdaf) = self.discover(&audit).await else {
            return;
        };
        let trust = Duration::from_secs(self.config.trust_timeout_s);
        let every = Duration::from_secs(self.config.retry_interval_s);
        let mut tasks = JoinSet::new();
        for agent in self.agents {
            let run = Run {
                nrf: nrf_root(&self.config).to_string(),
                nwdaf: nwdaf.clone(),
                trust,
                every,
                audit: audit.clone(),
            };
            tasks.spawn(async move { agent.ask(&run).await });
        }
        while tasks.join_next().await.is_some() {}
    }

    /// The apiRoot of an NWDAF offering [`SERVICE`], waiting for one to register.
    /// A token request made before that would be refused for the wrong reason.
    async fn discover(&self, audit: &Audit) -> Option<String> {
        let plain = self.agents.iter().find_map(|a| match &a.as_who {
            As::Client(client) => Some(SbiClient::new(tokenless(client))),
            As::Forger { .. } => None,
        })?;
        let uri = format!(
            "{}/nnrf-disc/v1/nf-instances?target-nf-type={TARGET_NF_TYPE}\
             &requester-nf-type={NF_TYPE}&service-names={SERVICE}",
            nrf_root(&self.config)
        );
        let wait = Duration::from_secs(self.config.discovery_timeout_s);
        let every = Duration::from_secs(self.config.retry_interval_s);
        let note = |event: &str, detail: String| record(audit, D446C_KEY, event, "-", detail);
        let found = until(
            wait,
            every,
            |first: &String| {
                note(
                    "DiscoveryWait",
                    format!("{first}; asking again for up to {wait:?}"),
                );
            },
            || async {
                let answer: Value = plain
                    .get_json(&uri, None)
                    .await
                    .map_err(|e| Retry::Again(format!("NWDAF discovery: {}", why(&e))))?;
                nwdaf_in(&answer).map_err(Retry::Again)
            },
        )
        .await;
        match found {
            Ok(nwdaf) => {
                note("NwdafDiscovered", format!("{SERVICE} at {nwdaf}"));
                Some(nwdaf)
            }
            Err(e) => {
                note("DiscoveryFailed", format!("{e}; no agent asks for a token"));
                None
            }
        }
    }
}

/// `client`'s settings for the NRF's own services, which take no token: the
/// certificate alone says who asks.
fn tokenless(client: &SbiClient) -> SbiClientConfig {
    SbiClientConfig {
        oauth2: None,
        ..client.config().clone()
    }
}

fn nrf_root(config: &AgentOauthConfig) -> &str {
    config.nrf_uri.trim_end_matches('/')
}

/// A failed attempt.
enum Retry<E> {
    /// It may succeed later.
    Again(E),
    /// It will not.
    Final(E),
}

/// Repeats `attempt` every `every` until it succeeds, fails for good, or the next
/// one would start after `limit`. `first` is told the first failure that is
/// retried, and no other.
async fn until<T, E, F>(
    limit: Duration,
    every: Duration,
    first: impl Fn(&E),
    mut attempt: impl FnMut() -> F,
) -> Result<T, E>
where
    F: std::future::Future<Output = Result<T, Retry<E>>>,
{
    let start = Instant::now();
    let mut told = false;
    loop {
        let e = match attempt().await {
            Ok(v) => return Ok(v),
            Err(Retry::Final(e)) => return Err(e),
            Err(Retry::Again(e)) => e,
        };
        if start.elapsed() + every > limit {
            return Err(e);
        }
        if !told {
            first(&e);
            told = true;
        }
        tokio::time::sleep(every).await;
    }
}

/// What the agents of one run share.
struct Run {
    nrf: String,
    nwdaf: String,
    trust: Duration,
    every: Duration,
    audit: Audit,
}

impl Run {
    fn analytics_uri(&self) -> String {
        format!("{}/{SERVICE}/v1/analytics?event-id={EVENT}", self.nwdaf)
    }
}

impl Agent {
    fn new(config: &AgentOauthConfig, a: &OauthAgentConfig) -> Result<Self, String> {
        let plain = SbiClientConfig {
            timeout: REQUEST_TIMEOUT,
            retries: 0,
            ..SbiClientConfig::default()
        };
        let as_who = match a.behaviour {
            OauthAgentBehaviour::ForgedBearer => As::Forger {
                key: CcaKey::generate(),
                client: SbiClient::new(plain),
            },
            OauthAgentBehaviour::ClientCredentials => {
                let (Some(key_file), Some(cert), Some(cert_key)) =
                    (&a.cca_key_file, &a.client_cert, &a.client_key)
                else {
                    return Err("cca_key_file, client_cert and client_key are required".into());
                };
                for file in [&config.nrf_ca_cert, cert, cert_key] {
                    std::fs::File::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
                }
                crate::cca_key::check_existing_key_file(key_file)?;
                let key = CcaKey::load_or_create(key_file).map_err(|e| e.to_string())?;
                if let Some(dir) = &config.cca_public_jwk_dir {
                    key.publish_jwk(dir, &a.nf_instance_id)
                        .map_err(|e| e.to_string())?;
                }
                let mut tls = NrfTls::with_ca(&config.nrf_ca_cert).client_pair(cert, cert_key);
                if let Some(name) = &config.nrf_server_name {
                    tls = tls.nrf_server_name(&config.nrf_uri, name);
                }
                let oauth2 = OAuth2Config::new(nrf_root(config), &a.nf_instance_id, NF_TYPE, key);
                As::Client(SbiClient::new(SbiClientConfig {
                    tls: Some(tls),
                    oauth2: Some(oauth2),
                    ..plain
                }))
            }
        };
        Ok(Self {
            id: a.id.clone(),
            nf_instance_id: a.nf_instance_id.clone(),
            as_who,
        })
    }

    fn note(&self, run: &Run, event: &str, detail: String) {
        record(&run.audit, D446C_KEY, event, &self.id, detail);
    }

    async fn ask(&self, run: &Run) {
        match &self.as_who {
            As::Client(client) => self.ask_with_token(run, client).await,
            As::Forger { key, client } => self.ask_with_forgery(run, key, client).await,
        }
    }

    /// Registers, asks for a token and, with one, for the analytics; then stays
    /// registered.
    async fn ask_with_token(&self, run: &Run, client: &SbiClient) {
        let id = &self.nf_instance_id;
        let plain = tokenless(client);
        let registered = until(
            run.trust,
            run.every,
            |e| {
                let limit = run.trust;
                self.note(
                    run,
                    "RegistrationWait",
                    format!("{e}; asking again for up to {limit:?}"),
                );
            },
            || async {
                try_register_af(&run.nrf, id, None, plain.clone())
                    .await
                    .map_err(|e| Retry::Again(format!("NRF register: {}", why(&e))))
            },
        )
        .await;
        let heartbeat_s = match registered {
            Ok(s) => s,
            Err(e) => return self.note(run, "RegistrationFailed", e),
        };
        self.note(
            run,
            "Registered",
            format!("nfType {NF_TYPE}, nfInstanceId {id}"),
        );
        // From here on: the token request may be retried for longer than the
        // profile lives without a heart-beat.
        let mut beats = JoinSet::new();
        beats.spawn(keep_registered(
            run.nrf.clone(),
            id.clone(),
            None,
            plain.clone(),
            beat_every(heartbeat_s),
        ));

        let uri = run.analytics_uri();
        let scope = Scope::new(TARGET_NF_TYPE, SERVICE);
        let answer = until(
            run.trust,
            run.every,
            |e| {
                let limit = run.trust;
                self.note(
                    run,
                    "TokenWait",
                    format!("{}; asking again for up to {limit:?}", why(e)),
                );
            },
            || async {
                let answer = client.request(Method::GET, &uri, None, Some(&scope)).await;
                answer.map_err(|e| match &e {
                    SbiError::TokenRefused {
                        error: Some(code), ..
                    } if code == "invalid_client" => Retry::Again(e),
                    _ => Retry::Final(e),
                })
            },
        )
        .await;
        let granted = || self.note(run, "TokenGranted", format!("scope={SERVICE}"));
        match answer {
            Ok(resp) => {
                granted();
                let status = resp.status.as_u16();
                let no_data = if status == 204 { " (no data)" } else { "" };
                self.note(
                    run,
                    "AnalyticsAnswered",
                    format!("{EVENT} {status}{no_data}"),
                );
            }
            Err(SbiError::TokenRefused { status, error }) => {
                let error = error.as_deref().unwrap_or(NO_CODE);
                self.note(
                    run,
                    "TokenRefused",
                    format!("{error} ({status}); {SERVICE} not called"),
                );
            }
            // The NWDAF's own answers, so there was a token.
            Err(e @ (SbiError::Unauthorized { .. } | SbiError::Forbidden)) => {
                granted();
                self.note(run, "AnalyticsRefused", format!("{EVENT}: {}", why(&e)));
            }
            Err(e) => self.note(run, "Failed", why(&e)),
        }
        while beats.join_next().await.is_some() {}
    }

    /// Calls the NWDAF with a token of its own making.
    async fn ask_with_forgery(&self, run: &Run, key: &CcaKey, client: &SbiClient) {
        let token = key.forge_access_token(&self.nf_instance_id, TARGET_NF_TYPE, SERVICE);
        let answer = client
            .request_with_raw_bearer(Method::GET, &run.analytics_uri(), None, &token)
            .await;
        match answer {
            Err(e @ (SbiError::Unauthorized { .. } | SbiError::Forbidden)) => {
                self.note(run, "ForgedBearerRefused", why(&e));
            }
            Ok(resp) => {
                let status = resp.status.as_u16();
                self.note(run, "ForgedBearerNotRefused", format!("{EVENT} {status}"));
            }
            Err(e) => self.note(run, "Failed", why(&e)),
        }
    }
}

const NO_CODE: &str = "(no error code)";

/// Why a call failed, for the log, in this gNB's own words: a peer's text could hold
/// a token it was sent. Every variant is named, so a new one is decided on here.
fn why(e: &SbiError) -> String {
    match e {
        SbiError::Unauthorized { www_authenticate } => {
            format!("401 {}", challenge_code(www_authenticate.as_deref()))
        }
        SbiError::Forbidden => "403".into(),
        SbiError::Http2(e) => match e.reason() {
            Some(reason) => format!("HTTP/2 error {}", u32::from(reason)),
            None => "the HTTP/2 connection failed".into(),
        },
        // Its text can name what the peer's certificate says.
        SbiError::Tls(_) => "the TLS settings or handshake failed".into(),
        SbiError::Json(_) => "the answer is not the JSON expected".into(),
        SbiError::TokenInvalid(_) => "the NRF's token response is unusable".into(),
        // Their text is this client's: the status, the code if it is a known one, an
        // address this gNB checked, a limit or a file of its own configuration.
        SbiError::TokenRefused { .. }
        | SbiError::Status { .. }
        | SbiError::Connect { .. }
        | SbiError::Timeout(_)
        | SbiError::BodyTooLarge(_)
        | SbiError::InvalidUri(_)
        | SbiError::UnsupportedScheme(_)
        | SbiError::TlsNotConfigured(_)
        | SbiError::Http(_)
        | SbiError::ScopeRequired
        | SbiError::Key(_) => e.to_string(),
    }
}

/// The `error` of a 401's challenge if it is a code of RFC 6750 §3.1.
fn challenge_code(challenge: Option<&str>) -> &'static str {
    let code = challenge
        .and_then(|c| c.split_once("error=\""))
        .and_then(|(_, rest)| rest.split_once('"'))
        .map(|(code, _)| code);
    let Some(code) = code else { return NO_CODE };
    ["invalid_request", "invalid_token", "insufficient_scope"]
        .into_iter()
        .find(|known| *known == code)
        .unwrap_or("(unknown code)")
}

/// The root of the first NWDAF in the NRF's `answer` that offers [`SERVICE`] at an
/// IPv4 address, or why there is none to use. The agents call no other address: an
/// NWDAF that registered only an fqdn or an IPv6 address is named as that, not as
/// missing.
fn nwdaf_in(answer: &Value) -> Result<String, String> {
    if let Some(root) = producer_in(answer, SERVICE).filter(|root| is_ipv4_root(root)) {
        return Ok(root);
    }
    let offered = answer["nfInstances"].as_array().is_some_and(|instances| {
        let services = instances.iter().filter_map(|i| i["nfServices"].as_array());
        services
            .flatten()
            .any(|s| s["serviceName"].as_str() == Some(SERVICE))
    });
    Err(if offered {
        format!(
            "the NWDAF that offers {SERVICE} has no IPv4 address at the NRF \
             (an fqdn or IPv6 address is not used)"
        )
    } else {
        format!("no NWDAF offers {SERVICE} at the NRF")
    })
}

/// `root` is a scheme, an IPv4 address and a port.
fn is_ipv4_root(root: &str) -> bool {
    root.split_once("://")
        .is_some_and(|(_, at)| at.parse::<std::net::SocketAddrV4>().is_ok())
}

#[cfg(test)]
mod tests;
