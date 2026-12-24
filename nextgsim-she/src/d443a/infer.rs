//! The cascade run's inference exchange between the UE and an EAS
//! (nextgsim#474): one UDP frame each way. **Non-normative.**
//!
//! The EAS classifies the sample in the request with the large model of
//! [`d443a_cascade`](nextgsim_semantic::d443a_cascade). This is a real
//! computation, unlike the job listener's sleep, and it has its own port; the
//! job listener is unchanged. eesd's compute term stays the stand-in it was:
//! it does not predict this inference.
//!
//! The answer is shorter than the request, so the listener cannot amplify.
//! Anything but a well-formed request is dropped. Requests are computed one at
//! a time, and each source address gets [`RATE`] a second with a burst of
//! [`BURST`]; the rest are dropped and counted. Behind an `nr-delay-relay`
//! with `--src-map loopback24` a source is still one per client.
//!
//! ```text
//! request (288):  0..4 magic "D44I"  4 version 1  5 kind 1   8..12 batch  12..16 n
//!                16..276 the sample: f32 scale, 128 x i16    276..288 zero
//! answer (64):    0..16 as the request, with kind 2          16 label
//!                20..24 confidence (f32)                     24..64 easId, zero-padded
//! ```

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nextgsim_demo::demo_log;
use nextgsim_semantic::d443a_cascade::{LinearModel, WireSample, LARGE_WEIGHTS, SAMPLE_LEN};
use nextgsim_semantic::rate_adapt::CLASSES;
use tokio::net::UdpSocket;

use super::job::{canonical, client_socket, MAX_EAS_ID};
use super::KEY;

/// The port when none is configured.
pub const DEFAULT_PORT: u16 = 9474;
/// The length of a request.
pub const REQUEST_LEN: usize = 288;
/// The length of an answer.
pub const ANSWER_LEN: usize = 64;
/// Requests a second served to one source address.
pub const RATE: f64 = 50.0;
/// Requests one source address may send at once.
pub const BURST: f64 = 10.0;
/// Source addresses tracked at once.
pub const MAX_SOURCES: usize = 256;

const MAGIC: &[u8; 4] = b"D44I";
const VERSION: u8 = 1;
const KIND_REQUEST: u8 = 1;
const KIND_ANSWER: u8 = 2;
const SAMPLE_AT: usize = 16;
const EAS_ID_AT: usize = 24;

/// A request: sample `n` of batch `batch`.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub batch: u32,
    pub n: u32,
    pub sample: WireSample,
}

/// An EAS's answer, as read from the wire: not yet checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub batch: u32,
    pub n: u32,
    pub label: u8,
    pub confidence: f32,
    pub eas_id: String,
}

fn header(kind: u8, batch: u32, n: u32) -> [u8; SAMPLE_AT] {
    let mut h = [0u8; SAMPLE_AT];
    h[..4].copy_from_slice(MAGIC);
    h[4] = VERSION;
    h[5] = kind;
    h[8..12].copy_from_slice(&batch.to_be_bytes());
    h[12..16].copy_from_slice(&n.to_be_bytes());
    h
}

/// The `batch` and `n` of a frame of `len` octets and kind `kind`.
fn read_header(f: &[u8], len: usize, kind: u8) -> Option<(u32, u32)> {
    let ok = f.len() == len && &f[..4] == MAGIC && f[4] == VERSION && f[5] == kind;
    ok.then(|| {
        (
            u32::from_be_bytes([f[8], f[9], f[10], f[11]]),
            u32::from_be_bytes([f[12], f[13], f[14], f[15]]),
        )
    })
}

/// A request frame.
pub fn request_frame(r: &Request) -> [u8; REQUEST_LEN] {
    let mut f = [0u8; REQUEST_LEN];
    f[..SAMPLE_AT].copy_from_slice(&header(KIND_REQUEST, r.batch, r.n));
    f[SAMPLE_AT..SAMPLE_AT + SAMPLE_LEN].copy_from_slice(&r.sample.to_bytes());
    f
}

/// Parse a request frame.
pub fn parse_request(f: &[u8]) -> Option<Request> {
    let (batch, n) = read_header(f, REQUEST_LEN, KIND_REQUEST)?;
    let sample = WireSample::from_bytes(&f[SAMPLE_AT..SAMPLE_AT + SAMPLE_LEN])?;
    Some(Request { batch, n, sample })
}

/// An answer frame. An `eas_id` longer than [`MAX_EAS_ID`] is cut.
pub fn answer_frame(r: &Reply) -> [u8; ANSWER_LEN] {
    let mut f = [0u8; ANSWER_LEN];
    f[..SAMPLE_AT].copy_from_slice(&header(KIND_ANSWER, r.batch, r.n));
    f[16] = r.label;
    f[20..24].copy_from_slice(&r.confidence.to_be_bytes());
    let id = r.eas_id.as_bytes();
    let len = id.len().min(MAX_EAS_ID);
    f[EAS_ID_AT..EAS_ID_AT + len].copy_from_slice(&id[..len]);
    f
}

/// Parse an answer frame. The label and the confidence are whatever the frame
/// holds; [`Reply::check`] judges them.
pub fn parse_answer(f: &[u8]) -> Option<Reply> {
    let (batch, n) = read_header(f, ANSWER_LEN, KIND_ANSWER)?;
    let id = &f[EAS_ID_AT..EAS_ID_AT + MAX_EAS_ID];
    let end = id.iter().position(|b| *b == 0).unwrap_or(MAX_EAS_ID);
    Some(Reply {
        batch,
        n,
        label: f[16],
        confidence: f32::from_be_bytes([f[20], f[21], f[22], f[23]]),
        eas_id: String::from_utf8_lossy(&id[..end]).into_owned(),
    })
}

impl Reply {
    /// Refuse an answer from another EAS than `eas_id`, a class that does not
    /// exist, or a confidence that is no probability (a NaN included).
    pub fn check(&self, eas_id: &str) -> Result<(), String> {
        if self.eas_id != eas_id {
            return Err(format!("from {:?}", self.eas_id));
        }
        if usize::from(self.label) >= CLASSES {
            return Err(format!("label {}", self.label));
        }
        if !(0.0..=1.0).contains(&self.confidence) {
            return Err(format!("confidence {}", self.confidence));
        }
        Ok(())
    }
}

/// A token bucket per source address, for at most [`MAX_SOURCES`] of them.
#[derive(Debug, Default)]
pub struct RateLimit {
    buckets: HashMap<IpAddr, (f64, Instant)>,
}

impl RateLimit {
    /// Whether `source` may be served at `now`.
    pub fn allow(&mut self, source: IpAddr, now: Instant) -> bool {
        let refilled = |tokens: f64, since: Instant| {
            (tokens + now.saturating_duration_since(since).as_secs_f64() * RATE).min(BURST)
        };
        if !self.buckets.contains_key(&source) && self.buckets.len() >= MAX_SOURCES {
            // A full bucket is as good as none. Forged sources that keep all
            // of them busy shut new sources out, never the tracked ones.
            self.buckets
                .retain(|_, (tokens, since)| refilled(*tokens, *since) < BURST);
            if self.buckets.len() >= MAX_SOURCES {
                return false;
            }
        }
        let bucket = self.buckets.entry(source).or_insert((BURST, now));
        let tokens = refilled(bucket.0, bucket.1);
        let allowed = tokens >= 1.0;
        *bucket = (if allowed { tokens - 1.0 } else { tokens }, now);
        allowed
    }
}

/// What the infer listener has done.
#[derive(Debug, Default)]
pub struct InferStats {
    pub answered: AtomicU64,
    /// Not a request, or a sample whose result is not finite.
    pub malformed: AtomicU64,
    /// Over a source's rate.
    pub limited: AtomicU64,
}

/// Count a drop. Logged at 1, 2, 4, 8, ...: a flood must not flood the log.
fn drop_one(counter: &AtomicU64, eas_id: &str, why: &str) {
    let total = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_power_of_two() {
        demo_log!(
            warn,
            KEY,
            "EAS-INFER-DROP eas={eas_id} reason={why} total={total}"
        );
    }
}

/// The large model compiled into this build, if its SHA-256 is `sha256`.
///
/// # Errors
/// It is not. The caller then serves no inference: there is no fallback.
pub fn large_model(sha256: &str) -> Result<LinearModel, String> {
    LinearModel::load(LARGE_WEIGHTS, sha256)
}

/// Serve inference with `model` on `socket` as EAS `eas_id`, until the socket
/// fails.
pub async fn serve(socket: UdpSocket, eas_id: String, model: LinearModel, stats: Arc<InferStats>) {
    let mut limit = RateLimit::default();
    let mut buf = [0u8; 2048];
    loop {
        let Ok((len, from)) = socket.recv_from(&mut buf).await else {
            return;
        };
        let source = canonical(from.ip());
        // Before parsing, so malformed frames spend a source's rate as well.
        if !limit.allow(source, Instant::now()) {
            drop_one(&stats.limited, &eas_id, "rate");
            continue;
        }
        let Some(request) = parse_request(&buf[..len]) else {
            drop_one(&stats.malformed, &eas_id, "malformed");
            continue;
        };
        let started = Instant::now();
        let Some(d) = model.infer(&request.sample.features()) else {
            drop_one(&stats.malformed, &eas_id, "not-finite");
            continue;
        };
        let took = started.elapsed();
        demo_log!(
            info,
            KEY,
            "EAS-INFER batch={} n={} src={source} eas={eas_id} label={} conf={:.6} infer_us={}",
            request.batch,
            request.n,
            d.label,
            d.confidence,
            took.as_micros()
        );
        stats.answered.fetch_add(1, Ordering::Relaxed);
        let answer = answer_frame(&Reply {
            batch: request.batch,
            n: request.n,
            label: d.label,
            confidence: d.confidence as f32,
            eas_id: eas_id.clone(),
        });
        let _ = socket.send_to(&answer, from).await;
    }
}

/// Why an escalated sample has no usable answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AskError {
    /// None came in time, or the request could not be sent.
    NoAnswer(String),
    /// One came for this sample and was refused ([`Reply::check`]).
    BadAnswer(String),
}

/// Ask EAS `eas_id` at `dst` about one sample and wait up to `timeout`.
/// Returns the answer and the round trip in ms (rounded up).
///
/// The socket is this request's own, so an answer that comes after the timeout
/// never reaches a later request. An answer for another batch or sample is
/// ignored all the same, and the wait goes on.
pub async fn ask(
    dst: SocketAddr,
    device: Option<&str>,
    eas_id: &str,
    request: &Request,
    timeout: Duration,
) -> Result<(Reply, u32), AskError> {
    let failed = |what: &str, e: std::io::Error| AskError::NoAnswer(format!("{what} {dst}: {e}"));
    let socket = client_socket(dst, device)
        .await
        .map_err(|e| failed("socket to", e))?;
    let sent = tokio::time::Instant::now();
    socket
        .send(&request_frame(request))
        .await
        .map_err(|e| failed("send to", e))?;
    let mut buf = [0u8; 2048];
    loop {
        let len = match tokio::time::timeout_at(sent + timeout, socket.recv(&mut buf)).await {
            Err(_) => {
                return Err(AskError::NoAnswer(format!(
                    "none from {dst} in {timeout:?}"
                )))
            }
            Ok(r) => r.map_err(|e| failed("receive from", e))?,
        };
        let Some(reply) =
            parse_answer(&buf[..len]).filter(|r| (r.batch, r.n) == (request.batch, request.n))
        else {
            continue;
        };
        reply.check(eas_id).map_err(AskError::BadAnswer)?;
        let rtt = sent.elapsed().as_micros().div_ceil(1000);
        return Ok((reply, u32::try_from(rtt).unwrap_or(u32::MAX)));
    }
}
