//! The running relay: per route a listener, delay lines on their own threads,
//! and the counters.
//!
//! Threads, per UDP route: the listener (client -> line), one reader per flow
//! (target -> line), and one sender per direction. Per TCP connection: a
//! reader and a sender per direction. A sender sleeps on a condition variable
//! until the earliest due time, so its wake-up is as precise as the OS's timed
//! wait (tens of µs on Linux), not a 1 ms timer tick.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket,
};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use nextgsim_common::delay_line::{DelayLine, FlowId, Full};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tracing::{debug, info, warn};

use crate::config::{check_routes, fmt_ms, Proto, RouteSpec, SrcMap};
use crate::srcmap::{MapError, MapTable};
use crate::{BANNER, LABEL};

/// How often a blocked thread looks at the shutdown flag.
const POLL: Duration = Duration::from_millis(200);
/// The longest single timed wait of a sender with something queued.
const SLICE: Duration = Duration::from_millis(1);
/// A sender yield-spins this last stretch to a due time instead of sleeping.
const SPIN: Duration = Duration::from_micros(150);
/// A UDP flow with no packet either way for this long is closed.
pub const UDP_IDLE: Duration = Duration::from_secs(60);
/// The largest TCP chunk read at once.
const TCP_CHUNK: usize = 64 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// A route's delay and jitter, changeable at run time (`set`).
pub struct Params {
    delay_us: AtomicU64,
    jitter_us: AtomicU64,
}

impl Params {
    fn new(delay: Duration, jitter: Duration) -> Self {
        Self {
            delay_us: AtomicU64::new(as_us(delay)),
            jitter_us: AtomicU64::new(as_us(jitter)),
        }
    }

    pub fn delay(&self) -> Duration {
        Duration::from_micros(self.delay_us.load(Ordering::Relaxed))
    }

    pub fn jitter(&self) -> Duration {
        Duration::from_micros(self.jitter_us.load(Ordering::Relaxed))
    }

    fn set(&self, delay: Duration, jitter: Duration) {
        self.delay_us.store(as_us(delay), Ordering::Relaxed);
        self.jitter_us.store(as_us(jitter), Ordering::Relaxed);
    }

    /// A jitter sample in µs, uniform in `[-jitter, +jitter]`.
    fn offset_us(&self, rng: &mut StdRng) -> i64 {
        let j = i64::try_from(self.jitter_us.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
        if j == 0 {
            0
        } else {
            rng.gen_range(-j..=j)
        }
    }
}

fn as_us(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

/// A route's counters. UDP counts datagrams; TCP counts chunks (one read).
#[derive(Debug, Default)]
pub struct Stats {
    pub to_target: AtomicU64,
    pub to_client: AtomicU64,
    /// UDP only: a full queue (TCP waits instead).
    pub dropped_queue: AtomicU64,
    /// A new flow or connection over `max_flows`, or one that could not be
    /// opened toward the target.
    pub dropped_flows: AtomicU64,
    /// `--src-map loopback24` could not map the client (see [`crate::srcmap`]).
    pub dropped_src_conflict: AtomicU64,
    /// Flows or connections open now.
    pub flows: AtomicUsize,
    queued: AtomicUsize,
    queue_max: AtomicUsize,
}

impl Stats {
    fn queued_inc(&self) {
        let n = self.queued.fetch_add(1, Ordering::Relaxed) + 1;
        self.queue_max.fetch_max(n, Ordering::Relaxed);
    }

    fn queued_dec(&self) {
        self.queued.fetch_sub(1, Ordering::Relaxed);
    }

    /// Packets or chunks queued now, both directions.
    pub fn queue_depth(&self) -> usize {
        self.queued.load(Ordering::Relaxed)
    }

    /// The most ever queued at once, both directions.
    pub fn queue_max(&self) -> usize {
        self.queue_max.load(Ordering::Relaxed)
    }
}

/// One running route.
pub struct Route {
    pub spec: RouteSpec,
    /// The address actually bound (the spec's, with an ephemeral port filled in).
    pub local: SocketAddr,
    pub params: Params,
    pub stats: Stats,
    src_map: SrcMap,
    shutdown: Arc<AtomicBool>,
    epoch: Instant,
}

impl Route {
    /// The start line: what this route does.
    pub fn route_line(&self) -> String {
        format!(
            "relay route name={} proto={} listen={} target={} delay_ms={} jitter_ms={} src_map={} {LABEL}",
            self.spec.name,
            self.spec.proto,
            self.local,
            self.spec.target,
            fmt_ms(self.params.delay()),
            fmt_ms(self.params.jitter()),
            self.src_map,
        )
    }

    /// The counters, as one line.
    pub fn stats_line(&self) -> String {
        let s = &self.stats;
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "relay stats name={} to_target={} to_client={} dropped_queue={} dropped_flows={} \
             dropped_src_conflict={} queue_depth={} queue_max={} flows={} {LABEL}",
            self.spec.name,
            n(&s.to_target),
            n(&s.to_client),
            n(&s.dropped_queue),
            n(&s.dropped_flows),
            n(&s.dropped_src_conflict),
            s.queue_depth(),
            s.queue_max(),
            s.flows.load(Ordering::Relaxed),
        )
    }

    /// Change the delay (and the jitter, if given) for packets that arrive
    /// from now on; logs and returns the update line.
    pub fn set(&self, delay: Duration, jitter: Option<Duration>) -> String {
        let (was_delay, was_jitter) = (self.params.delay(), self.params.jitter());
        let jitter = jitter.unwrap_or(was_jitter);
        self.params.set(delay, jitter);
        let line = format!(
            "relay route update name={} delay_ms={} jitter_ms={} was_delay_ms={} was_jitter_ms={} {LABEL}",
            self.spec.name,
            fmt_ms(delay),
            fmt_ms(jitter),
            fmt_ms(was_delay),
            fmt_ms(was_jitter),
        );
        info!("{line}");
        line
    }

    fn stopping(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// What the relay is to do.
#[derive(Debug, Clone)]
pub struct RelayConfig {
    pub routes: Vec<RouteSpec>,
    pub src_map: SrcMap,
    pub control: Option<SocketAddr>,
    /// Seeds the jitter of every route (each route and direction draws from
    /// its own stream derived from it).
    pub seed: u64,
}

/// A started relay.
pub struct Relay {
    pub routes: Vec<Arc<Route>>,
    /// The control socket's address, if any.
    pub control: Option<SocketAddr>,
    pub src_map: SrcMap,
    pub seed: u64,
    shutdown: Arc<AtomicBool>,
}

enum Bound {
    Udp(UdpSocket),
    Tcp(TcpListener),
}

impl Relay {
    /// Check the configuration, bind every listener (and the control socket),
    /// then start forwarding. A bind failure stops it before anything runs.
    pub fn start(cfg: RelayConfig) -> Result<Self, String> {
        check_routes(&cfg.routes, cfg.src_map)?;
        cfg.src_map.check_supported()?;
        let mut bound = Vec::with_capacity(cfg.routes.len());
        for spec in &cfg.routes {
            let b = match spec.proto {
                Proto::Udp => UdpSocket::bind(spec.listen).map(Bound::Udp),
                Proto::Tcp => TcpListener::bind(spec.listen).map(Bound::Tcp),
            }
            .map_err(|e| {
                format!(
                    "route {}: bind {} {}: {e}",
                    spec.name, spec.proto, spec.listen
                )
            })?;
            bound.push(b);
        }
        let control = match cfg.control {
            Some(addr) => {
                Some(UdpSocket::bind(addr).map_err(|e| format!("bind --control {addr}: {e}"))?)
            }
            None => None,
        };
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut routes = Vec::with_capacity(bound.len());
        for (i, (spec, b)) in cfg.routes.into_iter().zip(bound).enumerate() {
            let local = match &b {
                Bound::Udp(s) => s.local_addr(),
                Bound::Tcp(l) => l.local_addr(),
            }
            .map_err(|e| format!("route {}: {e}", spec.name))?;
            let route = Arc::new(Route {
                params: Params::new(spec.delay, spec.jitter),
                spec,
                local,
                stats: Stats::default(),
                src_map: cfg.src_map,
                shutdown: shutdown.clone(),
                epoch: Instant::now(),
            });
            let seed = mix(cfg.seed, i as u64);
            match b {
                Bound::Udp(sock) => start_udp(route.clone(), sock, seed),
                Bound::Tcp(listener) => start_tcp(route.clone(), listener, seed),
            }
            .map_err(|e| format!("route {}: {e}", route.spec.name))?;
            routes.push(route);
        }
        let control_addr = match control {
            Some(sock) => {
                let addr = sock.local_addr().map_err(|e| e.to_string())?;
                let rs = routes.clone();
                let stop = shutdown.clone();
                spawn("relay-control", move || {
                    crate::control::serve(&rs, &sock, &stop)
                })
                .map_err(|e| format!("control thread: {e}"))?;
                Some(addr)
            }
            None => None,
        };
        Ok(Self {
            routes,
            control: control_addr,
            src_map: cfg.src_map,
            seed: cfg.seed,
            shutdown,
        })
    }

    /// The banner: [`BANNER`] (quoted verbatim by the D443 verdict, so kept
    /// stable), how many routes, the seed, the control address and, with
    /// `loopback24`, the mapping rule the analysis inverts.
    pub fn banner(&self) -> String {
        let rule = match self.src_map {
            SrcMap::Loopback24 => " src_map_rule=a.b.c.d->127.b.c.d",
            SrcMap::Off => "",
        };
        format!(
            "nr-delay-relay: {BANNER}, routes={} seed={} control={} src_map={}{rule}",
            self.routes.len(),
            self.seed,
            self.control
                .map_or_else(|| "off".to_string(), |a| a.to_string()),
            self.src_map,
        )
    }

    pub fn route(&self, name: &str) -> Option<&Arc<Route>> {
        self.routes.iter().find(|r| r.spec.name == name)
    }

    /// Stop accepting and forwarding: threads notice within 200 ms. (A
    /// blocked TCP `accept` notices at its next connection.)
    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.stop();
    }
}

fn mix(seed: u64, i: u64) -> u64 {
    seed ^ i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn spawn<F: FnOnce() + Send + 'static>(name: &str, f: F) -> io::Result<()> {
    thread::Builder::new()
        .name(name.to_string())
        .spawn(f)
        .map(drop)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// When a packet arrived, and the delay and jitter sample it gets.
#[derive(Clone, Copy)]
struct Timing {
    arrival: Instant,
    delay: Duration,
    offset_us: i64,
}

impl Timing {
    fn now(route: &Route, rng: &mut StdRng) -> Self {
        Self {
            arrival: Instant::now(),
            delay: route.params.delay(),
            offset_us: route.params.offset_us(rng),
        }
    }
}

/// A delay line shared between the threads that fill it and its sender.
struct Line<P> {
    q: Mutex<DelayLine<P>>,
    /// Something new is due earlier than what the sender waits for.
    ready: Condvar,
    /// Something was sent, so there may be room (TCP readers wait on it).
    room: Condvar,
    closed: AtomicBool,
}

impl<P> Line<P> {
    fn new(max_packets: usize, max_bytes: usize) -> Self {
        Self {
            q: Mutex::new(DelayLine::new(max_packets, max_bytes)),
            ready: Condvar::new(),
            room: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    /// Queue now, or [`Full`] (UDP). Counted in `stats` while the lock is
    /// held, so the sender cannot send (and uncount) it first.
    fn push(
        &self,
        stats: &Stats,
        t: Timing,
        flow: FlowId,
        len: usize,
        payload: P,
    ) -> Result<(), Full> {
        let mut q = lock(&self.q);
        let before = q.next_due();
        let due = q.push(t.arrival, t.delay, t.offset_us, flow, len, payload)?;
        stats.queued_inc();
        if !matches!(before, Some(b) if b <= due) {
            self.ready.notify_one();
        }
        Ok(())
    }

    /// Queue, waiting for room (TCP). False if the line closed meanwhile.
    fn push_wait(&self, stats: &Stats, t: Timing, len: usize, payload: P) -> bool {
        let mut q = lock(&self.q);
        while !q.has_room(len) {
            if self.closed.load(Ordering::Relaxed) {
                return false;
            }
            q = self
                .room
                .wait_timeout(q, POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        let before = q.next_due();
        let Ok(due) = q.push(t.arrival, t.delay, t.offset_us, 0, len, payload) else {
            return false;
        };
        stats.queued_inc();
        if !matches!(before, Some(b) if b <= due) {
            self.ready.notify_one();
        }
        true
    }

    /// No more input: the sender drains what is queued, then returns.
    fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.ready.notify_all();
        self.room.notify_all();
    }

    /// Send each packet as it falls due, until closed and empty. `send` runs
    /// without the lock held.
    fn run(&self, mut send: impl FnMut(FlowId, P)) {
        let mut q = lock(&self.q);
        loop {
            let now = Instant::now();
            let mut batch = Vec::new();
            while let Some(item) = q.pop_due(now) {
                batch.push(item);
            }
            if !batch.is_empty() {
                self.room.notify_all();
                drop(q);
                for (flow, p) in batch {
                    send(flow, p);
                }
                q = lock(&self.q);
                continue;
            }
            if q.is_empty() && self.closed.load(Ordering::Relaxed) {
                return;
            }
            let Some(due) = q.next_due() else {
                q = self
                    .ready
                    .wait_timeout(q, POLL)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
                continue;
            };
            let left = due.saturating_duration_since(now);
            if left <= SPIN {
                // The last stretch: yield-spin to the due time, without the lock.
                drop(q);
                while Instant::now() < due {
                    thread::yield_now();
                }
                q = lock(&self.q);
                continue;
            }
            // Sleep in slices of at most SLICE, waking SPIN early: a timed
            // wait's lateness grows with its length on some OSes (macOS timer
            // coalescing put a 5 ms wait ~1.3 ms late), so short waits keep it
            // small. A new earlier packet wakes the wait at once (`ready`).
            q = self
                .ready
                .wait_timeout(q, (left - SPIN).min(SLICE))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

// ---------------------------------------------------------------- UDP

struct UdpFlow {
    id: FlowId,
    client: SocketAddr,
    upstream: UdpSocket,
    /// [`Route::now_ms`] of the last packet either way.
    last_seen: AtomicU64,
    closed: AtomicBool,
}

type UdpLine = Line<(Arc<UdpFlow>, Vec<u8>)>;

fn start_udp(route: Arc<Route>, sock: UdpSocket, seed: u64) -> io::Result<()> {
    sock.set_read_timeout(Some(POLL))?;
    let spec = &route.spec;
    let to_target: Arc<UdpLine> = Arc::new(Line::new(spec.queue_packets, spec.queue_bytes));
    let to_client: Arc<UdpLine> = Arc::new(Line::new(spec.queue_packets, spec.queue_bytes));
    {
        let (r, line) = (route.clone(), to_target.clone());
        spawn(&format!("relay-{}-to-target", spec.name), move || {
            line.run(|_, (flow, buf)| {
                if flow.upstream.send(&buf).is_ok() {
                    r.stats.to_target.fetch_add(1, Ordering::Relaxed);
                }
                r.stats.queued_dec();
            });
        })?;
    }
    {
        let (r, line, out) = (route.clone(), to_client.clone(), sock.try_clone()?);
        spawn(&format!("relay-{}-to-client", spec.name), move || {
            line.run(|_, (flow, buf)| {
                if out.send_to(&buf, flow.client).is_ok() {
                    r.stats.to_client.fetch_add(1, Ordering::Relaxed);
                }
                r.stats.queued_dec();
            });
        })?;
    }
    let name = format!("relay-{}-listen", spec.name);
    spawn(&name, move || {
        udp_listen(&route, &sock, &to_target, &to_client, seed)
    })
}

fn udp_listen(
    route: &Arc<Route>,
    sock: &UdpSocket,
    to_target: &Arc<UdpLine>,
    to_client: &Arc<UdpLine>,
    seed: u64,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut flows: HashMap<SocketAddr, Arc<UdpFlow>> = HashMap::new();
    let mut map = MapTable::default();
    let mut next_id: FlowId = 0;
    let mut buf = vec![0u8; 65_536];
    let mut last_sweep = Instant::now();
    loop {
        if route.stopping() {
            for f in flows.values() {
                f.closed.store(true, Ordering::Relaxed);
            }
            to_target.close();
            to_client.close();
            return;
        }
        match sock.recv_from(&mut buf) {
            Ok((n, from)) => {
                let arrival = Instant::now();
                let flow = if let Some(f) = flows.get(&from) {
                    f.clone()
                } else {
                    if flows.len() >= route.spec.max_flows {
                        route.stats.dropped_flows.fetch_add(1, Ordering::Relaxed);
                        debug!(
                            "relay flow refused name={} client={from}: max_flows reached",
                            route.spec.name
                        );
                        continue;
                    }
                    next_id += 1;
                    match open_udp_flow(route, from, &mut map, next_id) {
                        Ok(f) => {
                            let (r, line, fl) = (route.clone(), to_client.clone(), f.clone());
                            let s = mix(seed, next_id);
                            if let Err(e) =
                                spawn(&format!("relay-{}-flow", route.spec.name), move || {
                                    udp_upstream(&r, &fl, &line, s);
                                })
                            {
                                warn!(
                                    "relay flow name={} client={from}: no reader thread: {e}",
                                    route.spec.name
                                );
                                release_map(route, &mut map, from.ip());
                                route.stats.dropped_flows.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                            debug!(
                                "relay flow open name={} client={from} upstream={}",
                                route.spec.name,
                                f.upstream
                                    .local_addr()
                                    .map_or_else(|e| e.to_string(), |a| a.to_string())
                            );
                            route.stats.flows.fetch_add(1, Ordering::Relaxed);
                            flows.insert(from, f.clone());
                            f
                        }
                        Err(why) => {
                            debug!(
                                "relay flow refused name={} client={from}: {why}",
                                route.spec.name
                            );
                            continue;
                        }
                    }
                };
                flow.last_seen.store(route.now_ms(), Ordering::Relaxed);
                let t = Timing {
                    arrival,
                    ..Timing::now(route, &mut rng)
                };
                let item = (flow.clone(), buf[..n].to_vec());
                if to_target.push(&route.stats, t, flow.id, n, item).is_err() {
                    route.stats.dropped_queue.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(e) if is_timeout(&e) => {}
            Err(e) => debug!("relay listen name={}: {e}", route.spec.name),
        }
        if last_sweep.elapsed() >= Duration::from_secs(1) {
            last_sweep = Instant::now();
            let now = route.now_ms();
            let idle = u64::try_from(UDP_IDLE.as_millis()).unwrap_or(u64::MAX);
            flows.retain(|client, f| {
                let keep = now.saturating_sub(f.last_seen.load(Ordering::Relaxed)) < idle;
                if !keep {
                    f.closed.store(true, Ordering::Relaxed);
                    release_map(route, &mut map, client.ip());
                    route.stats.flows.fetch_sub(1, Ordering::Relaxed);
                    debug!(
                        "relay flow closed name={} client={client}: idle",
                        route.spec.name
                    );
                }
                keep
            });
        }
    }
}

fn release_map(route: &Route, map: &mut MapTable, client: IpAddr) {
    if route.src_map == SrcMap::Loopback24 {
        map.release(client);
    }
}

fn open_udp_flow(
    route: &Route,
    client: SocketAddr,
    map: &mut MapTable,
    id: FlowId,
) -> Result<Arc<UdpFlow>, String> {
    let bind_ip = source_ip(route, client.ip(), map)?;
    let opened = UdpSocket::bind(SocketAddr::new(bind_ip, 0)).and_then(|up| {
        up.connect(route.spec.target)?;
        up.set_read_timeout(Some(POLL))?;
        Ok(up)
    });
    match opened {
        Ok(upstream) => Ok(Arc::new(UdpFlow {
            id,
            client,
            upstream,
            last_seen: AtomicU64::new(route.now_ms()),
            closed: AtomicBool::new(false),
        })),
        Err(e) => {
            release_map(route, map, client.ip());
            route.stats.dropped_flows.fetch_add(1, Ordering::Relaxed);
            Err(format!("upstream socket from {bind_ip}: {e}"))
        }
    }
}

/// The address an upstream socket binds for `client`: the mapped one with
/// `loopback24`, else the unspecified address of the target's family.
fn source_ip(route: &Route, client: IpAddr, map: &mut MapTable) -> Result<IpAddr, String> {
    match route.src_map {
        SrcMap::Loopback24 => map.acquire(client).map(IpAddr::V4).map_err(|e| {
            route
                .stats
                .dropped_src_conflict
                .fetch_add(1, Ordering::Relaxed);
            match e {
                MapError::NotIpv4(ip) => {
                    format!("{ip} is not IPv4, so src_map=loopback24 cannot map it")
                }
                MapError::Conflict {
                    client,
                    mapped,
                    holder,
                } => {
                    format!("{client} maps to {mapped}, which {holder} holds")
                }
            }
        }),
        SrcMap::Off => Ok(if route.spec.target.is_ipv4() {
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        } else {
            IpAddr::V6(Ipv6Addr::UNSPECIFIED)
        }),
    }
}

/// Target -> client for one flow, until the flow closes.
fn udp_upstream(route: &Route, flow: &Arc<UdpFlow>, to_client: &UdpLine, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut buf = vec![0u8; 65_536];
    while !flow.closed.load(Ordering::Relaxed) && !route.stopping() {
        // An error is a read timeout, or the ICMP of a target not (yet)
        // listening: the flow stays either way.
        if let Ok(n) = flow.upstream.recv(&mut buf) {
            let t = Timing::now(route, &mut rng);
            flow.last_seen.store(route.now_ms(), Ordering::Relaxed);
            let item = (flow.clone(), buf[..n].to_vec());
            if to_client.push(&route.stats, t, flow.id, n, item).is_err() {
                route.stats.dropped_queue.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn is_timeout(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

// ---------------------------------------------------------------- TCP

fn start_tcp(route: Arc<Route>, listener: TcpListener, seed: u64) -> io::Result<()> {
    let name = format!("relay-{}-accept", route.spec.name);
    spawn(&name, move || {
        let map = Arc::new(Mutex::new(MapTable::default()));
        let mut next: u64 = 0;
        for conn in listener.incoming() {
            if route.stopping() {
                return;
            }
            let Ok(client) = conn else { continue };
            let peer = client
                .peer_addr()
                .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 0)));
            if route.stats.flows.load(Ordering::Relaxed) >= route.spec.max_flows {
                route.stats.dropped_flows.fetch_add(1, Ordering::Relaxed);
                debug!(
                    "relay conn refused name={} client={peer}: max_flows reached",
                    route.spec.name
                );
                continue;
            }
            next += 1;
            route.stats.flows.fetch_add(1, Ordering::Relaxed);
            let (r, m, s) = (route.clone(), map.clone(), mix(seed, next));
            if spawn(&format!("relay-{}-conn", route.spec.name), move || {
                tcp_conn(&r, client, peer, &m, s)
            })
            .is_err()
            {
                route.stats.flows.fetch_sub(1, Ordering::Relaxed);
                route.stats.dropped_flows.fetch_add(1, Ordering::Relaxed);
            }
        }
    })
}

fn tcp_conn(
    route: &Arc<Route>,
    client: TcpStream,
    peer: SocketAddr,
    map: &Mutex<MapTable>,
    seed: u64,
) {
    let done = |route: &Route| {
        route.stats.flows.fetch_sub(1, Ordering::Relaxed);
    };
    let upstream = match connect_tcp(route, peer.ip(), map) {
        Ok(u) => u,
        Err(why) => {
            route.stats.dropped_flows.fetch_add(1, Ordering::Relaxed);
            debug!(
                "relay conn refused name={} client={peer}: {why}",
                route.spec.name
            );
            done(route);
            return;
        }
    };
    debug!("relay conn open name={} client={peer}", route.spec.name);
    let _ = client.set_nodelay(true);
    let _ = upstream.set_nodelay(true);
    if let Ok((c_read, u_write, c_write, u_read)) = four_handles(&client, &upstream) {
        let up = pump(route, c_read, u_write, true, mix(seed, 1));
        let down = pump(route, u_read, c_write, false, mix(seed, 2));
        for h in [up, down].into_iter().flatten() {
            let _ = h.join();
        }
    }
    let _ = client.shutdown(Shutdown::Both);
    let _ = upstream.shutdown(Shutdown::Both);
    if route.src_map == SrcMap::Loopback24 {
        lock(map).release(peer.ip());
    }
    debug!("relay conn closed name={} client={peer}", route.spec.name);
    done(route);
}

fn four_handles(
    client: &TcpStream,
    upstream: &TcpStream,
) -> io::Result<(TcpStream, TcpStream, TcpStream, TcpStream)> {
    Ok((
        client.try_clone()?,
        upstream.try_clone()?,
        client.try_clone()?,
        upstream.try_clone()?,
    ))
}

fn connect_tcp(route: &Route, client: IpAddr, map: &Mutex<MapTable>) -> Result<TcpStream, String> {
    use socket2::{Domain, Protocol, SockAddr, Socket, Type};
    let target = route.spec.target;
    let bind = match route.src_map {
        SrcMap::Loopback24 => Some(source_ip(route, client, &mut lock(map))?),
        SrcMap::Off => None,
    };
    fn attempt(target: SocketAddr, bind: Option<IpAddr>) -> io::Result<TcpStream> {
        let s = Socket::new(
            Domain::for_address(target),
            Type::STREAM,
            Some(Protocol::TCP),
        )?;
        if let Some(ip) = bind {
            s.bind(&SockAddr::from(SocketAddr::new(ip, 0)))?;
        }
        s.connect_timeout(&SockAddr::from(target), CONNECT_TIMEOUT)?;
        Ok(s.into())
    }
    attempt(target, bind).map_err(|e| {
        if bind.is_some() {
            lock(map).release(client);
        }
        format!("connect {target}: {e}")
    })
}

/// One direction of a TCP connection: a reader thread fills a line, and the
/// returned thread sends it on as it falls due. `to_target` picks the counter.
fn pump(
    route: &Arc<Route>,
    mut src: TcpStream,
    mut dst: TcpStream,
    to_target: bool,
    seed: u64,
) -> Option<thread::JoinHandle<()>> {
    let spec = &route.spec;
    let line: Arc<Line<Option<Vec<u8>>>> =
        Arc::new(Line::new(spec.queue_packets, spec.queue_bytes));
    // The writer stops this direction's reader when the far side is gone.
    let reader_stop = src.try_clone().ok();
    let reader = {
        let (r, l) = (route.clone(), line.clone());
        move || {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut buf = vec![0u8; TCP_CHUNK];
            loop {
                let n = src.read(&mut buf).unwrap_or(0);
                let t = Timing::now(&r, &mut rng);
                if n == 0 {
                    // End of stream (or an error): delivered after the data.
                    l.push_wait(&r.stats, t, 0, None);
                    l.close();
                    return;
                }
                if !l.push_wait(&r.stats, t, n, Some(buf[..n].to_vec())) {
                    return;
                }
            }
        }
    };
    let writer = {
        let (r, l) = (route.clone(), line.clone());
        move || {
            let mut broken = false;
            let l2 = l.clone();
            l.run(|_, chunk| {
                match chunk {
                    Some(bytes) if !broken => {
                        if dst.write_all(&bytes).is_ok() {
                            let c = if to_target {
                                &r.stats.to_target
                            } else {
                                &r.stats.to_client
                            };
                            c.fetch_add(1, Ordering::Relaxed);
                        } else {
                            // The far side is gone: stop reading this direction.
                            broken = true;
                            l2.close();
                            if let Some(s) = &reader_stop {
                                let _ = s.shutdown(Shutdown::Both);
                            }
                        }
                    }
                    Some(_) => {}
                    None => {
                        let _ = dst.shutdown(Shutdown::Write);
                    }
                }
                r.stats.queued_dec();
            });
        }
    };
    let name = &spec.name;
    let dir = if to_target { "to-target" } else { "to-client" };
    spawn(&format!("relay-{name}-{dir}-read"), reader).ok()?;
    thread::Builder::new()
        .name(format!("relay-{name}-{dir}-send"))
        .spawn(writer)
        .ok()
}
