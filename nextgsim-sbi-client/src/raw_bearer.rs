//! Sending a bearer token the NRF did not issue, for negative tests only (cargo
//! feature `raw-bearer`, nextgsim#485).
//!
//! The rest of this client never does this: with OAuth2 configured a call carries a
//! token from the NRF or is not sent. A demo that shows a producer refusing a forged
//! token needs a call that carries one. The feature is off by default, no release
//! build may enable it, and only the demo that needs it does:
//! `scripts/check_raw_bearer.sh` checks all three in CI.

use super::*;

impl SbiClient {
    /// Send one request with `Authorization: Bearer <bearer>`, exactly once.
    ///
    /// `bearer` is sent as given. It must be an RFC 6750 §2.1 `b64token`, so it
    /// cannot add a header or an empty credential. Neither the client's OAuth2
    /// settings nor its cached tokens are read or changed. The answer is mapped as
    /// [`SbiClient::request`] does: 401 is [`SbiError::Unauthorized`]. A WARN names
    /// the producer, never the token.
    #[inline(never)]
    pub async fn request_with_raw_bearer(
        &self,
        method: Method,
        uri: &str,
        body: Option<Bytes>,
        bearer: &str,
    ) -> SbiResult<SbiResponse> {
        if !is_b64token(bearer) {
            return Err(SbiError::TokenInvalid(
                "a raw bearer must be an RFC 6750 b64token".into(),
            ));
        }
        let target = parse_target(uri)?;
        let token = AccessToken(bearer.to_string());
        tracing::warn!("raw bearer sent to {} (negative test)", target.authority);
        let content_type = body
            .as_ref()
            .map(|_| HeaderValue::from_static("application/json"));
        let sent = self.send_once(&method, &target, body, content_type, Some(&token));
        let response = tokio::time::timeout(self.config.timeout, sent)
            .await
            .map_err(|_| SbiError::Timeout(self.config.timeout))??;
        authorized(response)
    }
}

impl CcaKey {
    /// An access token signed with this key, which is not the NRF's: the form and
    /// claims of TS 29.510 §6.3.5.2.4 (`iss`, `sub`, `aud`, `scope`, `exp`), so
    /// that a producer refuses it for its signature and not for its shape.
    pub fn forge_access_token(
        &self,
        nf_instance_id: &str,
        target_nf_type: &str,
        scope: &str,
    ) -> String {
        let now = oauth::now_secs();
        self.sign_jwt(&serde_json::json!({
            "iss": nf_instance_id,
            "sub": nf_instance_id,
            "aud": target_nf_type,
            "scope": scope,
            "iat": now,
            "exp": now + 3600,
        }))
    }
}

/// RFC 6750 §2.1: `b64token = 1*( ALPHA / DIGIT / "-" / "." / "_" / "~" / "+" / "/" ) *"="`.
fn is_b64token(s: &str) -> bool {
    let body = s.trim_end_matches('=');
    !body.is_empty()
        && body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._~+/".contains(&b))
}
