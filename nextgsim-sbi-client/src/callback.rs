//! An h2c callback listener for notifications a core NF pushes to a UE- or
//! gNB-side consumer: eesd's EAS discovery notifications to the UE's EEC
//! (nextgsim#472), and any later subscriber that hands an NF a
//! `notificationDestination`.
//!
//! nextgcore's notification clients speak HTTP/2 with prior knowledge
//! (nextgcore-sbi `SbiClient`), so this listener is h2c only.
//!
//! # What it accepts
//!
//! Only `POST {prefix}{token}` for a token in [`Tokens`]: 128 OS-random bits,
//! minted per subscription and handed only to the NF. In order:
//!
//! - a source outside the [`SourceAllowList`] is answered 403, before its
//!   path is looked at, so an unlisted host cannot probe for tokens;
//! - an unknown path or token is 404, another method 405;
//! - a body over [`ListenerConfig::max_body`] is 413, an unreadable one 400;
//! - the caller's `accept` closure sees the [`Callback`] (token, label, peer,
//!   headers, body) and either returns a value, which goes to the caller's
//!   channel and is answered 204, or refuses it with a reason (400, logged).
//!
//! It never answers with a redirect, so a notifier that follows 307/308
//! (nextgcore's does) is never sent elsewhere.
//!
//! # Caps
//!
//! The connection caps are D445A's T8 listener's (`nextgsim-fl`
//! `d445a/nef.rs`, nextgsim#480), as configuration:
//! [`ListenerConfig::max_connections`] in all,
//! [`ListenerConfig::max_connections_per_source`] per source (past that a
//! source evicts only its own idle-longest connection), eviction at the total
//! cap only from a source holding at least two more than the newcomer's, an
//! [`ListenerConfig::open_grace`] during which a new connection cannot be
//! evicted by its own source, an idle close, and a bounded drain. One
//! flooding or churning host therefore cannot evict the NF's connection.
//! D445A keeps its own copy; moving it onto this module is a separate change.
//!
//! # Logs
//!
//! Every line starts with [`ListenerConfig::log_label`]. No part of a token
//! is ever logged: a token is a capability, and a notification is named by
//! the label its token was registered with. [`Tokens`] and [`Callback`]
//! print no token in their `Debug` either. An accepted notification is
//! logged at INFO with `seq=<k>` from the [`NOTIFY_SEQ_HEADER`] header, or
//! `seq=-` without it: the value links a delivery to the sender's own log
//! line (with its `subId`) and is never used for ordering.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::{HeaderMap, Method, Response, StatusCode};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Notify};

/// The request header carrying the sender's notification sequence number
/// (nextgcore eesd, `x-nextg-notify-seq: <k>`, decimal u64). Non-3GPP and for
/// log linking only: it is the sender's enqueue order, not delivery order.
pub const NOTIFY_SEQ_HEADER: &str = "x-nextg-notify-seq";

/// The default body cap: D445A's.
pub const DEFAULT_MAX_BODY: usize = 64 * 1024;

/// How the listener is shaped: its path, its log label and its caps.
#[derive(Debug, Clone)]
pub struct ListenerConfig {
    /// The callback path prefix; the token follows it (e.g.
    /// `/d443b/notify/`).
    pub prefix: String,
    /// Starts every log line, e.g. `[demo:d443b-eas-lifecycle] EES notify`.
    pub log_label: String,
    /// The largest body accepted; a larger one is answered 413.
    pub max_body: usize,
    /// Concurrent connections held in all.
    pub max_connections: usize,
    /// Concurrent connections held per source address.
    pub max_connections_per_source: usize,
    /// Concurrent streams per connection, advertised in SETTINGS.
    pub max_streams_per_connection: u32,
    /// The largest header list accepted (SETTINGS_MAX_HEADER_LIST_SIZE).
    pub max_header_list: u32,
    /// A new connection cannot be evicted by its own source for this long
    /// after accept, unless it has made its first request.
    pub open_grace: Duration,
    /// A connection with no request in flight for this long is closed.
    pub idle: Duration,
    /// A draining connection accepts (and answers) new streams for this long.
    pub evict_drain: Duration,
    /// A draining connection is closed this long after its drain started.
    pub drain_busy: Duration,
    /// Draining connections held at once; past this the oldest is closed.
    pub max_draining: usize,
    /// At most one warn summary of refused connections per this long.
    pub refusal_summary: Duration,
    /// Time allowed to read one body.
    pub body_timeout: Duration,
}

impl ListenerConfig {
    /// D445A's caps under `prefix` and `log_label`.
    pub fn new(prefix: impl Into<String>, log_label: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            log_label: log_label.into(),
            max_body: DEFAULT_MAX_BODY,
            max_connections: 64,
            max_connections_per_source: 8,
            max_streams_per_connection: 16,
            max_header_list: 16 * 1024,
            open_grace: Duration::from_secs(2),
            idle: Duration::from_secs(30),
            evict_drain: Duration::from_millis(250),
            drain_busy: Duration::from_secs(2),
            max_draining: 64,
            refusal_summary: Duration::from_secs(10),
            body_timeout: Duration::from_secs(10),
        }
    }

    /// The same with a body cap of `max_body` bytes.
    #[must_use]
    pub fn with_max_body(mut self, max_body: usize) -> Self {
        self.max_body = max_body;
        self
    }
}

/// The tokens this consumer minted, each with a label for its logs (e.g. the
/// subscription it belongs to). Shared with the listener, so an unknown token
/// is answered 404 without reaching the consumer's state. Its `Debug` shows
/// only how many tokens it holds.
#[derive(Clone, Default)]
pub struct Tokens(Arc<Mutex<HashMap<String, String>>>);

impl std::fmt::Debug for Tokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokens")
            .field("count", &lock(&self.0).len())
            .finish()
    }
}

impl Tokens {
    /// A fresh token for `label`, registered: 128 OS-random bits, hex.
    pub fn mint(&self, label: &str) -> String {
        use rand::RngCore;
        let mut b = [0u8; 16];
        rand::rngs::OsRng.fill_bytes(&mut b);
        let token = hex::encode(b);
        self.insert(&token, label);
        token
    }
    /// Register `token` for `label`.
    pub fn insert(&self, token: &str, label: &str) {
        lock(&self.0).insert(token.to_string(), label.to_string());
    }
    /// Forget `token`: its callbacks are 404 from now on.
    pub fn remove(&self, token: &str) {
        lock(&self.0).remove(token);
    }
    /// Whether `token` is registered.
    pub fn contains(&self, token: &str) -> bool {
        lock(&self.0).contains_key(token)
    }
    /// The label `token` was registered with.
    pub fn label(&self, token: &str) -> Option<String> {
        lock(&self.0).get(token).cloned()
    }
}

/// Which sources may deliver. Open (any source) by default.
///
/// A closed list holds fixed addresses and, optionally, host names (a k8s
/// headless Service, a compose service) resolved when the list is first
/// consulted and again, at most once per `every`, when an unlisted source
/// shows up: a restarted sender may come back on a new address.
#[derive(Debug, Clone, Default)]
pub struct SourceAllowList(Option<Arc<Allow>>);

#[derive(Debug)]
struct Allow {
    fixed: Vec<IpAddr>,
    names: Vec<String>,
    every: Duration,
    resolved: Mutex<Vec<IpAddr>>,
    last: Mutex<Option<Instant>>,
    resolutions: AtomicUsize,
}

impl SourceAllowList {
    /// Any source may deliver.
    pub fn any() -> Self {
        Self(None)
    }

    /// Only `addrs` (and the `names` added with [`Self::with_names`]).
    pub fn only(addrs: impl IntoIterator<Item = IpAddr>) -> Self {
        Self(Some(Arc::new(Allow {
            fixed: addrs.into_iter().map(canonical).collect(),
            names: Vec::new(),
            every: Duration::from_secs(5),
            resolved: Mutex::new(Vec::new()),
            last: Mutex::new(None),
            resolutions: AtomicUsize::new(0),
        })))
    }

    /// The same list with `names` resolved to addresses, re-resolved at most
    /// once per `every`. On an open list this closes it to just `names`.
    #[must_use]
    pub fn with_names(self, names: impl IntoIterator<Item = String>, every: Duration) -> Self {
        let fixed = self.0.as_ref().map(|a| a.fixed.clone()).unwrap_or_default();
        Self(Some(Arc::new(Allow {
            fixed,
            names: names.into_iter().collect(),
            every,
            resolved: Mutex::new(Vec::new()),
            last: Mutex::new(None),
            resolutions: AtomicUsize::new(0),
        })))
    }

    /// Whether any source may deliver.
    pub fn is_open(&self) -> bool {
        self.0.is_none()
    }

    /// Whether `ip` may deliver. An unlisted `ip` re-resolves the names
    /// first, unless they were resolved less than `every` ago.
    pub async fn permits(&self, ip: IpAddr) -> bool {
        let Some(a) = &self.0 else { return true };
        let ip = canonical(ip);
        if a.fixed.contains(&ip) || lock(&a.resolved).contains(&ip) {
            return true;
        }
        if a.names.is_empty() {
            return false;
        }
        {
            let mut last = lock(&a.last);
            if last.is_some_and(|t| t.elapsed() < a.every) {
                return false;
            }
            *last = Some(Instant::now());
        }
        a.resolutions.fetch_add(1, Ordering::SeqCst);
        let mut found = Vec::new();
        for name in &a.names {
            match tokio::net::lookup_host((name.as_str(), 0u16)).await {
                Ok(addrs) => found.extend(addrs.map(|s| canonical(s.ip()))),
                Err(e) => tracing::debug!("callback allow-list: resolving {name}: {e}"),
            }
        }
        let ok = found.contains(&ip);
        *lock(&a.resolved) = found;
        ok
    }

    /// How many times the names were resolved (for tests and metrics).
    pub fn resolutions(&self) -> usize {
        self.0
            .as_ref()
            .map_or(0, |a| a.resolutions.load(Ordering::SeqCst))
    }
}

/// An IPv4-mapped IPv6 address as its IPv4 address (a dual-stack listener
/// sees IPv4 peers that way).
fn canonical(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        IpAddr::V4(_) => ip,
    }
}

/// One notification that passed the source, path, method and size checks,
/// as the caller's `accept` closure sees it. Its `Debug` leaves the token
/// out; an `accept` refusal reason must not quote it either, since the
/// listener logs that reason.
#[derive(Clone)]
pub struct Callback {
    /// The token from the path.
    pub token: String,
    /// The label the token was registered with.
    pub label: String,
    /// The sender.
    pub peer: SocketAddr,
    /// The request headers.
    pub headers: HeaderMap,
    /// The body.
    pub body: Bytes,
}

impl std::fmt::Debug for Callback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Callback")
            .field("label", &self.label)
            .field("peer", &self.peer)
            .field("headers", &self.headers)
            .field("body_len", &self.body.len())
            .finish_non_exhaustive()
    }
}

impl Callback {
    /// The sender's [`NOTIFY_SEQ_HEADER`], if present and a decimal u64.
    pub fn seq(&self) -> Option<u64> {
        seq_of(&self.headers)
    }

    /// `seq=<k>`, or `seq=-` without a usable header.
    pub fn seq_field(&self) -> String {
        seq_field(&self.headers)
    }
}

fn seq_of(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(NOTIFY_SEQ_HEADER)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn seq_field(headers: &HeaderMap) -> String {
    seq_of(headers).map_or_else(|| "seq=-".to_string(), |k| format!("seq={k}"))
}

/// What every connection task shares.
struct Shared<T, F> {
    cfg: ListenerConfig,
    tokens: Tokens,
    allow: SourceAllowList,
    accept: F,
    tx: mpsc::Sender<T>,
}

/// Serve the listener on `listener` until the task is dropped. Each
/// notification `accept` turns into a value is sent to `tx` and answered 204;
/// if `tx`'s receiver is gone it is answered 503.
pub async fn serve<T, F>(
    listener: TcpListener,
    cfg: ListenerConfig,
    tokens: Tokens,
    allow: SourceAllowList,
    accept: F,
    tx: mpsc::Sender<T>,
) where
    T: Send + 'static,
    F: Fn(&Callback) -> Result<T, String> + Send + Sync + 'static,
{
    let shared = Arc::new(Shared {
        cfg,
        tokens,
        allow,
        accept,
        tx,
    });
    let registry = Arc::new(Mutex::new(Registry::new(&shared.cfg)));
    // Refusals are wire-driven: each is logged at debug, and a warn summary
    // goes out at most once per `refusal_summary`, flushed on a timer so the
    // last window of a burst is reported too.
    let mut refusals = Refusals::new(shared.cfg.refusal_summary, shared.cfg.log_label.clone());
    loop {
        let accepted = tokio::select! {
            a = listener.accept() => a,
            () = tokio::time::sleep_until(refusals.due), if refusals.count > 0 => {
                refusals.flush();
                continue;
            }
        };
        let (tcp, peer) = match accepted {
            Ok(a) => a,
            Err(e) => {
                // EMFILE and friends: back off rather than spin.
                tracing::warn!("{} listener: accept: {e}", shared.cfg.log_label);
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            }
        };
        let (id, conn) = {
            let mut r = lock(&registry);
            if !r.make_room(peer.ip()) {
                drop(r);
                refusals.refused(peer);
                continue;
            }
            r.admit(peer.ip())
        };
        let (shared, registry) = (shared.clone(), registry.clone());
        tokio::spawn(async move {
            if let Err(e) = serve_connection(tcp, peer, &shared, &conn).await {
                tracing::debug!("{} listener: {peer}: {e}", shared.cfg.log_label);
            }
            lock(&registry).held.retain(|h| h.id != id);
        });
    }
}

/// One held connection, as the registry sees it.
struct Held {
    id: u64,
    /// The peer's address: eviction stays within a source.
    source: IpAddr,
    conn: ConnState,
    /// Told to close at once because the draining cap was reached.
    killed: bool,
}

/// A held connection's state, shared between the registry and its task.
#[derive(Clone)]
struct ConnState {
    /// Requests in flight on it.
    busy: Arc<AtomicUsize>,
    /// Still opening: from accept through the handshake to its first request,
    /// or `open_grace`. Its own source cannot evict it then.
    opening: Arc<AtomicBool>,
    /// When it last had a request in flight (or was accepted).
    last_active: Arc<Mutex<Instant>>,
    /// Told to close (evicted).
    evict: Arc<Notify>,
    /// When it started draining (evicted, or closing when idle). A draining
    /// connection is out of the admission counts and is never a victim.
    draining: Arc<Mutex<Option<Instant>>>,
}

impl ConnState {
    fn new() -> Self {
        Self {
            busy: Arc::new(AtomicUsize::new(0)),
            opening: Arc::new(AtomicBool::new(true)),
            last_active: Arc::new(Mutex::new(Instant::now())),
            evict: Arc::new(Notify::new()),
            draining: Arc::new(Mutex::new(None)),
        }
    }
}

impl Held {
    fn is_draining(&self) -> bool {
        lock(&self.conn.draining).is_some()
    }
    fn idle(&self) -> bool {
        self.conn.busy.load(Ordering::SeqCst) == 0
    }
    fn opening(&self) -> bool {
        self.conn.opening.load(Ordering::SeqCst)
    }
}

/// The listener's held connections and its caps.
struct Registry {
    next: u64,
    held: Vec<Held>,
    max_total: usize,
    per_source: usize,
    max_draining: usize,
}

impl Registry {
    fn new(cfg: &ListenerConfig) -> Self {
        Self {
            next: 0,
            held: Vec::new(),
            max_total: cfg.max_connections,
            per_source: cfg.max_connections_per_source,
            max_draining: cfg.max_draining,
        }
    }

    /// Hold a new connection from `source`: its id and shared state.
    fn admit(&mut self, source: IpAddr) -> (u64, ConnState) {
        self.next += 1;
        let conn = ConnState::new();
        self.held.push(Held {
            id: self.next,
            source,
            conn: conn.clone(),
            killed: false,
        });
        (self.next, conn)
    }

    /// Connections not draining: the ones admission counts.
    fn live(&self) -> impl Iterator<Item = &Held> {
        self.held.iter().filter(|h| !h.is_draining())
    }

    fn count(&self, source: IpAddr) -> usize {
        self.live().filter(|h| h.source == source).count()
    }

    /// Draining connections not yet told to close at once.
    fn draining(&self) -> usize {
        self.held
            .iter()
            .filter(|h| !h.killed && h.is_draining())
            .count()
    }

    /// Past `max_draining`, close the connection draining longest at once.
    fn cap_draining(&mut self) {
        while self.draining() > self.max_draining {
            let oldest = self
                .held
                .iter()
                .enumerate()
                .filter(|(_, h)| !h.killed)
                .filter_map(|(i, h)| lock(&h.conn.draining).map(|t| (i, t)))
                .min_by_key(|(_, t)| *t)
                .map(|(i, _)| i);
            let Some(i) = oldest else { return };
            self.held[i].killed = true;
            self.held[i].conn.evict.notify_one();
        }
    }

    /// Evict `source`'s connection idle longest, skipping one still opening
    /// unless `even_opening`; `false` if there is none to evict.
    fn evict_oldest_idle_of(&mut self, source: IpAddr, even_opening: bool) -> bool {
        let oldest = self
            .held
            .iter()
            .enumerate()
            .filter(|(_, h)| {
                h.source == source && !h.is_draining() && h.idle() && (even_opening || !h.opening())
            })
            .min_by_key(|(_, h)| *lock(&h.conn.last_active))
            .map(|(i, _)| i);
        match oldest {
            Some(i) => {
                *lock(&self.held[i].conn.draining) = Some(Instant::now());
                self.held[i].conn.evict.notify_one();
                self.cap_draining();
                true
            }
            None => false,
        }
    }

    /// Make room for one more connection from `source`. `false`: refuse it.
    ///
    /// - A connection with a request in flight is never evicted.
    /// - A source holds at most `per_source`; past that its own idle-longest
    ///   connection that has finished opening is evicted, never another
    ///   source's (and the new one is refused if there is none).
    /// - At `max_total` in all, the evicted connection comes from the source
    ///   holding the most, opening or not, and only if that source holds at
    ///   least two more than `source` does: a peer with one connection is
    ///   never evicted by a newcomer.
    fn make_room(&mut self, source: IpAddr) -> bool {
        let mine = self.count(source);
        if mine >= self.per_source {
            return self.evict_oldest_idle_of(source, false);
        }
        if self.live().count() < self.max_total {
            return true;
        }
        let mut by_source: Vec<(IpAddr, usize)> = Vec::new();
        for h in self.live() {
            match by_source.iter_mut().find(|(s, _)| *s == h.source) {
                Some((_, n)) => *n += 1,
                None => by_source.push((h.source, 1)),
            }
        }
        by_source.sort_by_key(|s| std::cmp::Reverse(s.1));
        by_source
            .into_iter()
            .take_while(|(_, n)| *n > mine + 1)
            .any(|(s, _)| self.evict_oldest_idle_of(s, true))
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Refused connections, summarised at most once per `every`.
struct Refusals {
    every: Duration,
    label: String,
    count: u64,
    latest: Option<SocketAddr>,
    due: tokio::time::Instant,
}

impl Refusals {
    fn new(every: Duration, label: String) -> Self {
        Self {
            every,
            label,
            count: 0,
            latest: None,
            due: tokio::time::Instant::now(),
        }
    }

    fn refused(&mut self, peer: SocketAddr) {
        self.count += 1;
        self.latest = Some(peer);
        tracing::debug!(
            "{} listener: connection from {peer} refused (no idle connection to evict for it)",
            self.label
        );
        if tokio::time::Instant::now() >= self.due {
            self.flush();
        }
    }

    /// Warn with the window's count, if any, and start the next window.
    fn flush(&mut self) {
        if self.count > 0 {
            tracing::warn!(
                "{} listener: {} connection(s) refused since the last summary (latest from {}): \
                 every slot its source may take is busy or opening",
                self.label,
                self.count,
                self.latest
                    .map_or_else(|| "?".to_string(), |p| p.to_string())
            );
        }
        self.count = 0;
        self.due = tokio::time::Instant::now() + self.every;
    }
}

/// Decrements a connection's in-flight count when a request is answered.
struct InFlight(Arc<AtomicUsize>, Arc<Mutex<Instant>>);

impl Drop for InFlight {
    fn drop(&mut self) {
        *lock(&self.1) = Instant::now();
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn serve_connection<T, F>(
    tcp: tokio::net::TcpStream,
    peer: SocketAddr,
    shared: &Arc<Shared<T, F>>,
    st: &ConnState,
) -> Result<(), h2::Error>
where
    T: Send + 'static,
    F: Fn(&Callback) -> Result<T, String> + Send + Sync + 'static,
{
    let cfg = &shared.cfg;
    let ConnState {
        busy,
        last_active,
        evict,
        ..
    } = st;
    // "Opening" until the first request or `open_grace` after accept.
    let open_until = tokio::time::Instant::now() + cfg.open_grace;
    let mut opening = true;
    let end_opening = |opening: &mut bool| {
        if std::mem::take(opening) {
            *lock(last_active) = Instant::now();
            st.opening.store(false, Ordering::SeqCst);
        }
    };
    let handshake = h2::server::Builder::new()
        .max_concurrent_streams(cfg.max_streams_per_connection)
        .max_header_list_size(cfg.max_header_list)
        .handshake(tcp);
    let handshake = tokio::time::timeout(Duration::from_secs(10), handshake);
    tokio::pin!(handshake);
    let mut conn = loop {
        tokio::select! {
            c = &mut handshake => match c {
                Ok(c) => break c?,
                Err(_) => return Ok(()),
            },
            () = tokio::time::sleep_until(open_until), if opening => end_opening(&mut opening),
            () = evict.notified() => return Ok(()),
        }
    };
    // Each stream is answered in its own task: reading a body needs the
    // connection driven, which only this accept loop does.
    loop {
        let idle_left = if busy.load(Ordering::SeqCst) == 0 {
            cfg.idle.saturating_sub(lock(last_active).elapsed())
        } else {
            cfg.idle
        };
        let stream = tokio::select! {
            s = conn.accept() => s,
            () = tokio::time::sleep_until(open_until), if opening => {
                end_opening(&mut opening);
                continue;
            }
            () = tokio::time::sleep(idle_left) => {
                if busy.load(Ordering::SeqCst) == 0 && lock(last_active).elapsed() >= cfg.idle {
                    tracing::debug!("{} listener: idle connection closed", cfg.log_label);
                    lock(&st.draining).get_or_insert_with(Instant::now);
                    break;
                }
                continue;
            }
            () = evict.notified() => {
                tracing::debug!("{} listener: idle connection evicted", cfg.log_label);
                break;
            }
        };
        let Some(stream) = stream else {
            return Ok(());
        };
        let (req, respond) = stream?;
        busy.fetch_add(1, Ordering::SeqCst);
        *lock(last_active) = Instant::now();
        end_opening(&mut opening);
        let guard = InFlight(busy.clone(), last_active.clone());
        let shared = shared.clone();
        tokio::spawn(async move {
            let _guard = guard;
            answer(req, respond, peer, &shared).await;
        });
    }
    // GOAWAY, then answer the streams the peer opened before it, within
    // absolute deadlines from the start of the drain, never extended.
    conn.graceful_shutdown();
    let now = tokio::time::Instant::now;
    let start = now();
    let accept_until = start + cfg.evict_drain;
    let hard = start + cfg.drain_busy;
    loop {
        let accepting = now() < accept_until;
        if !accepting && busy.load(Ordering::SeqCst) == 0 {
            break;
        }
        let stream = tokio::select! {
            s = conn.accept() => s,
            () = tokio::time::sleep_until(accept_until), if accepting => continue,
            () = tokio::time::sleep(Duration::from_millis(20)), if !accepting => continue,
            () = tokio::time::sleep_until(hard) => break,
            () = evict.notified() => break,
        };
        let Some(Ok((req, mut respond))) = stream else {
            break;
        };
        if now() >= accept_until {
            respond.send_reset(h2::Reason::REFUSED_STREAM);
            continue;
        }
        busy.fetch_add(1, Ordering::SeqCst);
        *lock(last_active) = Instant::now();
        let guard = InFlight(busy.clone(), last_active.clone());
        let shared = shared.clone();
        tokio::spawn(async move {
            let _guard = guard;
            answer(req, respond, peer, &shared).await;
        });
    }
    Ok(())
}

async fn answer<T, F>(
    req: http::Request<h2::RecvStream>,
    mut respond: h2::server::SendResponse<Bytes>,
    peer: SocketAddr,
    shared: &Shared<T, F>,
) where
    F: Fn(&Callback) -> Result<T, String>,
{
    let status = decide(req, peer, shared).await;
    let resp = Response::builder()
        .status(status)
        .body(())
        .expect("static response");
    let _ = respond.send_response(resp, true);
}

async fn decide<T, F>(
    req: http::Request<h2::RecvStream>,
    peer: SocketAddr,
    shared: &Shared<T, F>,
) -> StatusCode
where
    F: Fn(&Callback) -> Result<T, String>,
{
    let cfg = &shared.cfg;
    let (parts, mut body) = req.into_parts();
    if !shared.allow.permits(peer.ip()).await {
        tracing::debug!(
            "{} listener: {peer} is not an allowed source: 403",
            cfg.log_label
        );
        return StatusCode::FORBIDDEN;
    }
    let token = match route(&parts.method, parts.uri.path(), &cfg.prefix, &shared.tokens) {
        Ok(t) => t,
        Err(s) => return s,
    };
    let mut cb = Callback {
        label: shared.tokens.label(&token).unwrap_or_default(),
        token,
        peer,
        headers: parts.headers,
        body: Bytes::new(),
    };
    cb.body = match read_body(&mut body, cfg.max_body, cfg.body_timeout).await {
        Ok(b) => b,
        Err(s) => {
            let outcome = format!("answered {}", s.as_u16());
            tracing::warn!("{}", notification_line(&cfg.log_label, &cb, &outcome));
            return s;
        }
    };
    match (shared.accept)(&cb) {
        Err(why) => {
            let outcome = format!("refused: {why}");
            tracing::warn!("{}", notification_line(&cfg.log_label, &cb, &outcome));
            StatusCode::BAD_REQUEST
        }
        Ok(v) => {
            if shared.tx.send(v).await.is_err() {
                return StatusCode::SERVICE_UNAVAILABLE;
            }
            tracing::info!("{}", notification_line(&cfg.log_label, &cb, "accepted"));
            StatusCode::NO_CONTENT
        }
    }
}

/// The line logged about a notification on a known token: the token's
/// label, the sender, `seq` and `outcome`. Never any part of the token.
fn notification_line(log_label: &str, cb: &Callback, outcome: &str) -> String {
    format!(
        "{log_label} notification for {} from {} {} {outcome}",
        cb.label,
        cb.peer,
        cb.seq_field()
    )
}

/// The token of an acceptable request, or the status refusing it.
fn route(method: &Method, path: &str, prefix: &str, tokens: &Tokens) -> Result<String, StatusCode> {
    let Some(token) = path.strip_prefix(prefix) else {
        return Err(StatusCode::NOT_FOUND);
    };
    if !tokens.contains(token) {
        return Err(StatusCode::NOT_FOUND);
    }
    if method != Method::POST {
        return Err(StatusCode::METHOD_NOT_ALLOWED);
    }
    Ok(token.to_string())
}

async fn read_body(
    body: &mut h2::RecvStream,
    max: usize,
    timeout: Duration,
) -> Result<Bytes, StatusCode> {
    let mut out = bytes::BytesMut::new();
    let read = async {
        while let Some(chunk) = body.data().await {
            let chunk = chunk.map_err(|_| StatusCode::BAD_REQUEST)?;
            let _ = body.flow_control().release_capacity(chunk.len());
            if out.len() + chunk.len() > max {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            out.extend_from_slice(&chunk);
        }
        Ok(())
    };
    tokio::time::timeout(timeout, read)
        .await
        .map_err(|_| StatusCode::BAD_REQUEST)??;
    Ok(out.freeze())
}

#[cfg(test)]
mod tests;
