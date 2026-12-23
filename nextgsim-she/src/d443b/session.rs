//! The UE's Act 2 session: the cached selection, the availability
//! subscription with its liveness, and the X2 receiver.
//!
//! One session per process (the UE glue holds it). In `lifecycle` and
//! `lifecycle-sub` a job:
//! 1. opens the receiver and POSTs the subscription, unless it exists. If
//!    that fails, the job takes D443A's path ([`eec::offload`]), with one
//!    WARN per distinct reason; the next job tries again;
//! 2. POSTs the EEC registration once and **keeps** it (D443A deletes it);
//! 3. runs on the current EAS, without asking the EES.
//!
//! In `control` (or with the demo off) a job is D443A's, and the session is
//! closed: subscription and registration deleted, token forgotten, receiver
//! closed. [`Session::watch`] does the same within a tick of a runtime
//! switch to `control`, and refreshes the subscription by PUT every
//! `liveness_s` (a 404 re-POSTs it).
//!
//! A notification is logged by the receiver before its 204 (one line per
//! entry), then applied by a handler task: an ENABLED EAS that beats the
//! current one is switched to; a DISABLED current EAS is re-selected by PUT
//! on the kept registration (re-POST when eesd lost it).
//!
//! Act 1 ([`Session::discover`], [`super::act1`]) runs beside it: by request,
//! or in `lifecycle-sub` by a second subscription on the same receiver with
//! its own token, labelled [`act1::ACT1_LABEL`]. The receiver dispatches by
//! that label, so an Act 1 notification never reaches Act 2's re-rank and a
//! subId of one subscription is refused on the other's token. The token file
//! lists every live token, one per line; a deleted subscription's token
//! leaves the file and the live set.

use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use nextgsim_common::config::{EecAct1Config, EecClientConfig, EecNotifyConfig};
use nextgsim_demo::demo_log;
use nextgsim_sbi_client::callback::{self, Callback, ListenerConfig, SourceAllowList, Tokens};
use nextgsim_sbi_client::{SbiClient, SbiError, SbiResponse, Scope};
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::act1::{self, Answer, Ask, Reason, Via};
use super::notify::{self, field, Notification, Status, EASDISC_SUBS_PATH, NOTIFY_PREFIX};
use super::state::{Action, Current, Lifecycle};
use super::KEY;
use crate::d443a::{eec, eel, ees_scope, job, resolve_location, EECREG_PATH};

/// The mode the session runs in, read at each job and each watch tick
/// (`None`: the demo is off).
pub type ModeFn = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// The mode with no subscription and no receiver.
pub const CONTROL: &str = "control";
/// The mode whose Act 1 is a subscription.
pub const LIFECYCLE_SUB: &str = "lifecycle-sub";
/// How often [`Session::watch`] looks at the mode.
pub const WATCH_TICK: Duration = Duration::from_secs(1);
/// How often an unlisted source may re-resolve the EES's names.
pub const RERESOLVE_EVERY: Duration = Duration::from_secs(5);
/// Consecutive unanswered jobs on the current EAS before it is re-selected.
pub const MISSES_BEFORE_RESELECT: u32 = 2;

/// Refuse an `eec.notify` block the receiver cannot run.
pub fn validate(n: &EecNotifyConfig) -> Result<(), String> {
    if n.ees_sources.is_empty() || n.ees_sources.iter().any(|s| s.trim().is_empty()) {
        return Err("eec.notify.ees_sources must name at least one EES address or name".into());
    }
    if let Some(a) = &n.advertise {
        if a.trim().is_empty() || a.contains(['/', '?', '#', '@', ' ']) {
            return Err(format!("eec.notify.advertise {a:?} must be host:port"));
        }
    }
    if n.liveness_s == 0 {
        return Err("eec.notify.liveness_s must be positive".into());
    }
    Ok(())
}

/// The subscription eesd holds for this UE.
#[derive(Debug, Clone)]
struct Sub {
    id: String,
    url: String,
}

/// A live Act 1 subscription (`lifecycle-sub`).
struct Act1Sub {
    /// The run's `req=`.
    req: u32,
    /// Its own callback token, labelled [`act1::ACT1_LABEL`].
    token: String,
    /// Known once the 201 is in.
    sub: Option<Sub>,
    /// Where the receiver hands its notifications (and raw bodies).
    tx: mpsc::Sender<(Notification, Vec<u8>)>,
}

#[derive(Default)]
struct Inner {
    sub: Option<Sub>,
    /// The receiver's callback URI (`notificationDestination`).
    dest: Option<String>,
    /// The receiver's advertised `host:port`, while open.
    authority: Option<String>,
    /// The Act 1 subscription, while it lives.
    act1: Option<Act1Sub>,
    /// The Act 1 run in progress (its `req=`).
    act1_running: Option<u32>,
    /// The last Act 1 result's label.
    act1_last: Option<&'static str>,
    token: Option<String>,
    bound: Option<SocketAddr>,
    listener: Option<JoinHandle<()>>,
    handler: Option<JoinHandle<()>>,
    /// The kept EEC registration.
    reg_url: Option<String>,
    life: Lifecycle,
    /// `Some(reason)` while liveness PUTs fail.
    down: Option<String>,
    /// The reason of the last fallback WARN.
    fallback: Option<String>,
    /// The subId whose `statusVal`-absent interpretation was logged.
    absent_logged: Option<String>,
    misses: u32,
}

#[derive(Debug, Default)]
struct Stats {
    enabled: AtomicU64,
    disabled: AtomicU64,
    other: AtomicU64,
    switches: AtomicU64,
    resubscribes: AtomicU64,
    reselects: AtomicU64,
    fallbacks: AtomicU64,
    /// Act 1 results, by [`act1::LABELS`] index.
    act1: [AtomicU64; 6],
}

/// The session. Build with [`Session::new`], share as `Arc`.
pub struct Session {
    cfg: EecClientConfig,
    notify: EecNotifyConfig,
    mode: ModeFn,
    tokens: Tokens,
    inner: Mutex<Inner>,
    /// Serialises the calls that change eesd's state (subscribe, refresh,
    /// re-select, close). Never taken while `inner` is held.
    ops: tokio::sync::Mutex<()>,
    stats: Stats,
    watching: AtomicBool,
    tick: Duration,
    liveness: Duration,
    /// The last Act 1 `req=` given.
    next_req: AtomicU32,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("eec_id", &self.cfg.eec_id)
            .field("listen", &self.notify.listen)
            .finish_non_exhaustive()
    }
}

impl Session {
    /// A session for `cfg` with the receiver `notify`, in the mode `mode`
    /// returns.
    pub fn new(cfg: EecClientConfig, notify: EecNotifyConfig, mode: ModeFn) -> Self {
        let liveness = Duration::from_secs(notify.liveness_s.max(1));
        Self {
            cfg,
            notify,
            mode,
            tokens: Tokens::default(),
            inner: Mutex::new(Inner::default()),
            ops: tokio::sync::Mutex::const_new(()),
            stats: Stats::default(),
            watching: AtomicBool::new(false),
            tick: WATCH_TICK,
            liveness,
            next_req: AtomicU32::new(0),
        }
    }

    /// The same session with other watch periods (tests).
    #[must_use]
    pub fn with_periods(mut self, tick: Duration, liveness: Duration) -> Self {
        self.tick = tick;
        self.liveness = liveness;
        self
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn scope(&self, service: &str) -> Scope {
        ees_scope(service, self.cfg.ees_nf_instance_id.as_deref())
    }

    fn api_root(&self) -> &str {
        self.cfg.ees.trim_end_matches('/')
    }

    /// Whether the receiver is open.
    pub fn is_open(&self) -> bool {
        self.inner().listener.is_some()
    }

    /// The receiver's bound address, while open.
    pub fn bound(&self) -> Option<SocketAddr> {
        self.inner().bound
    }

    /// The subscription's id, if eesd holds one.
    pub fn sub_id(&self) -> Option<String> {
        self.inner().sub.as_ref().map(|s| s.id.clone())
    }

    /// The EAS jobs go to.
    pub fn current(&self) -> Option<Current> {
        self.inner().life.current().cloned()
    }

    /// The receiver's callback URI, while open. It holds the token: for
    /// tests, never logged.
    pub fn destination(&self) -> Option<String> {
        self.inner().dest.clone()
    }

    /// Run job `job` in the current mode.
    pub async fn job(self: &Arc<Self>, client: &Arc<SbiClient>, job: u32) -> eec::Outcome {
        let mode = (self.mode)();
        if mode.as_deref().is_none_or(|m| m == CONTROL) {
            self.close(client, close_reason(mode.as_deref())).await;
            return eec::offload(client, &self.cfg, job).await;
        }
        if let Err(why) = self.ensure_subscribed(client).await {
            self.stats.fallbacks.fetch_add(1, Ordering::Relaxed);
            {
                let mut i = self.inner();
                if i.fallback.as_deref() != Some(why.as_str()) {
                    demo_log!(
                        warn,
                        KEY,
                        "SHE: no subscription ({why}): jobs take the D443A path until one is made"
                    );
                    i.fallback = Some(why);
                }
            }
            return eec::offload(client, &self.cfg, job).await;
        }
        self.inner().fallback = None;
        if !self.watching.swap(true, Ordering::SeqCst) {
            tokio::spawn(Self::watch(Arc::downgrade(self), client.clone()));
        }
        let cur = match self.current() {
            Some(c) => c,
            None => match self.select(client, true).await {
                Ok(c) => c,
                Err(reason) => return eec::Outcome::OnDevice { reason },
            },
        };
        let out = run_on(&self.cfg, &cur, job).await;
        let missed_twice = {
            let mut i = self.inner();
            if matches!(out, eec::Outcome::NoAnswer { .. }) {
                i.misses += 1;
            } else {
                i.misses = 0;
            }
            i.misses >= MISSES_BEFORE_RESELECT
        };
        if missed_twice {
            {
                let mut i = self.inner();
                i.misses = 0;
                i.life.on_unanswered(&cur.eas_id);
            }
            self.reselect(client, &cur.eas_id, "no-answer").await;
        }
        out
    }

    /// Open the receiver and POST the subscription, unless it exists.
    async fn ensure_subscribed(self: &Arc<Self>, client: &Arc<SbiClient>) -> Result<(), String> {
        let _ops = self.ops.lock().await;
        if self.inner().sub.is_some() {
            return Ok(());
        }
        if !self.is_open() {
            self.open_receiver(client).await?;
        }
        let Some(dest) = self.destination() else {
            return Err("receiver not open".into());
        };
        match self.post_subscription(client, &dest).await {
            Ok(sub) => {
                demo_log!(
                    info,
                    KEY,
                    "SHE: subscribed subId={} ac={} event={} dest=<redacted>",
                    field(&sub.id),
                    self.cfg.ac_id,
                    notify::EAS_AVAILABILITY_CHANGE
                );
                let mut i = self.inner();
                i.sub = Some(sub);
                i.down = None;
                Ok(())
            }
            Err(why) => {
                // An Act 1 subscription may be using the receiver.
                if self.inner().act1.is_none() {
                    self.close_receiver();
                }
                Err(why)
            }
        }
    }

    async fn post_subscription(&self, client: &SbiClient, dest: &str) -> Result<Sub, String> {
        let root = self.api_root();
        let body = notify::subscription_body(&self.cfg, dest);
        let r = client
            .post_json(
                &format!("{root}{EASDISC_SUBS_PATH}"),
                &body,
                Some(&self.scope(notify::SCOPE_EASDISCOVERY)),
            )
            .await
            .map_err(|e| format!("subscribe: {}", sbi_reason(&e)))?;
        if r.status.as_u16() != 201 {
            return Err(format!("subscribe: ees-{}", r.status.as_u16()));
        }
        sub_of(root, &r).ok_or_else(|| "subscribe: 201 without a subscription id".into())
    }

    /// Bind the receiver, mint its token (written to the token file) and
    /// start the listener and the handler.
    async fn open_receiver(self: &Arc<Self>, client: &Arc<SbiClient>) -> Result<(), String> {
        let l = TcpListener::bind(self.notify.listen)
            .await
            .map_err(|e| format!("receiver bind {}: {e}", self.notify.listen))?;
        let bound = l.local_addr().map_err(|e| format!("receiver: {e}"))?;
        let token = self.tokens.mint("d443b-subscription");
        if let Err(e) = self.sync_token_file(Some(&token)) {
            self.tokens.remove(&token);
            let path = self.notify.token_file.as_deref().unwrap_or(Path::new("-"));
            return Err(format!("token file {}: {e}", path.display()));
        }
        let authority = self
            .notify
            .advertise
            .clone()
            .unwrap_or_else(|| bound.to_string());
        let dest = format!("http://{authority}{NOTIFY_PREFIX}{token}");
        // `None`: an Act 1 notification, handed over by `admit_act1`.
        let (tx, rx) = mpsc::channel::<Option<Notification>>(64);
        let lcfg = ListenerConfig::new(NOTIFY_PREFIX, format!("[demo:{KEY}] SHE receiver"))
            .with_max_body(notify::MAX_NOTIFY_BODY);
        let weak = Arc::downgrade(self);
        let req_comp = self.cfg.req_comp;
        let accept = move |cb: &Callback| -> Result<Option<Notification>, String> {
            let n = notify::parse_notification(&cb.body, req_comp)?;
            let s = weak.upgrade().ok_or("receiver closing")?;
            if cb.label == act1::ACT1_LABEL {
                s.admit_act1(&n, &cb.token, &cb.seq_field(), &cb.body)?;
                return Ok(None);
            }
            s.admit(&n, &cb.seq_field())?;
            Ok(Some(n))
        };
        let listener = tokio::spawn(callback::serve(
            l,
            lcfg,
            self.tokens.clone(),
            allow_list(&self.notify.ees_sources),
            accept,
            tx,
        ));
        let handler = tokio::spawn(Self::handle(Arc::downgrade(self), client.clone(), rx));
        demo_log!(
            info,
            KEY,
            "SHE: receiver open on {bound} (sources {:?}, body cap {} B)",
            self.notify.ees_sources,
            notify::MAX_NOTIFY_BODY
        );
        let mut i = self.inner();
        i.token = Some(token);
        i.dest = Some(dest);
        i.authority = Some(authority);
        i.bound = Some(bound);
        i.listener = Some(listener);
        i.handler = Some(handler);
        Ok(())
    }

    /// The receiver's check and log of a notification, before its 204.
    fn admit(&self, n: &Notification, seq_field: &str) -> Result<(), String> {
        let mut i = self.inner();
        if i.act1
            .as_ref()
            .and_then(|a| a.sub.as_ref())
            .is_some_and(|s| s.id == n.sub_id)
        {
            return Err(format!("subId {} is Act 1's", field(&n.sub_id)));
        }
        if let Some(sub) = &i.sub {
            if sub.id != n.sub_id {
                return Err(format!(
                    "subId {} is not this subscription's",
                    field(&n.sub_id)
                ));
            }
        }
        for ev in &n.events {
            match ev.status {
                Status::Enabled => &self.stats.enabled,
                Status::Disabled => &self.stats.disabled,
                Status::Other(_) => &self.stats.other,
            }
            .fetch_add(1, Ordering::Relaxed);
            demo_log!(
                info,
                KEY,
                "{}",
                notify::notify_line(&n.sub_id, seq_field, ev)
            );
            if ev.status_absent && i.absent_logged.as_deref() != Some(n.sub_id.as_str()) {
                demo_log!(
                    info,
                    KEY,
                    "SHE: statusVal absent, taken as ENABLED (interpretation) subId={}",
                    field(&n.sub_id)
                );
                i.absent_logged = Some(n.sub_id.clone());
            }
        }
        Ok(())
    }

    /// Apply the notifications the receiver admitted.
    async fn handle(
        weak: Weak<Self>,
        client: Arc<SbiClient>,
        mut rx: mpsc::Receiver<Option<Notification>>,
    ) {
        while let Some(n) = rx.recv().await {
            let Some(n) = n else { continue };
            let Some(s) = weak.upgrade() else { return };
            for ev in &n.events {
                let action = s.inner().life.on_event(ev);
                match action {
                    Action::None => {}
                    Action::Switch { from, to } => {
                        s.stats.switches.fetch_add(1, Ordering::Relaxed);
                        demo_log!(
                            info,
                            KEY,
                            "SHE: switch {} -> {} reason=notify",
                            field(&from),
                            field(&to)
                        );
                    }
                    Action::Reselect { from } => s.reselect(&client, &from, "disabled").await,
                }
            }
        }
    }

    /// Select at the EES on the kept registration (POST it the first time,
    /// PUT it after, re-POST when eesd lost it), re-rank against the
    /// notified EASes, and log the switch from `from` as `reason`.
    async fn reselect(&self, client: &SbiClient, from: &str, reason: &str) {
        self.stats.reselects.fetch_add(1, Ordering::Relaxed);
        let to = match self.select(client, false).await {
            Ok(c) => c.eas_id,
            Err(why) => {
                demo_log!(info, KEY, "SHE: re-selection found no EAS ({why})");
                "none".to_string()
            }
        };
        if to != from {
            self.stats.switches.fetch_add(1, Ordering::Relaxed);
        }
        demo_log!(
            info,
            KEY,
            "SHE: switch {} -> {} reason={reason}",
            field(from),
            field(&to)
        );
    }

    /// One selection on the kept registration, re-ranked against the
    /// notified EASes: the EAS jobs go to after it, or the on-device reason.
    /// `first` logs the selection (the session's first, or after a reset).
    async fn select(&self, client: &SbiClient, first: bool) -> Result<Current, String> {
        let _ops = self.ops.lock().await;
        if first {
            // A re-selection (the handler's) may have run while this waited.
            if let Some(c) = self.current() {
                return Ok(c);
            }
        }
        let reg = self.inner().reg_url.clone();
        let result = self.register_kept(client, reg).await;
        let mut i = self.inner();
        let sel = match result {
            Ok(sel) => sel,
            Err(reason) => {
                i.life.clear();
                return Err(reason);
            }
        };
        let better = i.life.on_selected(&sel[0]);
        let Some(cur) = i.life.current().cloned() else {
            return Err("eas-without-address".into());
        };
        if first {
            demo_log!(
                info,
                KEY,
                "SHE: selected eas={} predicted={} src={} reg=kept",
                field(&sel[0].eas_id),
                sel[0]
                    .achievable_latency_ms
                    .map_or_else(|| "?".to_string(), |p| p.to_string()),
                sel[0]
                    .budget_src
                    .as_deref()
                    .map_or_else(|| "?".into(), field)
            );
            if let Some((a, b)) = &better {
                self.stats.switches.fetch_add(1, Ordering::Relaxed);
                demo_log!(
                    info,
                    KEY,
                    "SHE: switch {} -> {} reason=notify",
                    field(a),
                    field(b)
                );
            }
        }
        Ok(cur)
    }

    /// PUT the kept registration (or POST one) with `easSelReqInd`; the
    /// selection in order. Keeps the registration's URL.
    async fn register_kept(
        &self,
        client: &SbiClient,
        reg: Option<String>,
    ) -> Result<Vec<eel::Selected>, String> {
        let body = eel::eec_registration(&self.cfg);
        let scope = eec::scope(&self.cfg);
        let root = self.api_root();
        if let Some(url) = reg {
            let r = client
                .put_json(&url, &body, Some(&scope))
                .await
                .map_err(|e| sbi_reason(&e))?;
            match r.status.as_u16() {
                200 | 201 => return selection_of(&r),
                404 if gone(&r) => {
                    demo_log!(
                        info,
                        KEY,
                        "SHE: EEC registration lost at the EES: registering again"
                    );
                    self.inner().reg_url = None;
                }
                s => return Err(format!("ees-{s}")),
            }
        }
        let r = client
            .post_json(&format!("{root}{EECREG_PATH}"), &body, Some(&scope))
            .await
            .map_err(|e| sbi_reason(&e))?;
        if r.status.as_u16() != 201 {
            return Err(format!("ees-{}", r.status.as_u16()));
        }
        let url = r
            .headers
            .get("location")
            .and_then(|v| v.to_str().ok())
            .and_then(|l| resolve_location(root, l));
        self.inner().reg_url = url;
        selection_of(&r)
    }

    /// Refresh the subscription by PUT (TS 24.558 `UpdateEASDiscSub`, which
    /// also renews its `expTime`); a 404 re-POSTs it. A change between up
    /// and down is logged once.
    pub async fn refresh(&self, client: &SbiClient) {
        let _ops = self.ops.lock().await;
        let (sub, dest) = {
            let i = self.inner();
            (i.sub.clone(), i.dest.clone())
        };
        let (Some(sub), Some(dest)) = (sub, dest) else {
            return;
        };
        let body = notify::subscription_body(&self.cfg, &dest);
        let scope = self.scope(notify::SCOPE_EASDISCOVERY);
        let outcome = match client.put_json(&sub.url, &body, Some(&scope)).await {
            Ok(r) if r.status.is_success() => Ok(()),
            Ok(r) if r.status.as_u16() == 404 => {
                match self.post_subscription(client, &dest).await {
                    Ok(new) => {
                        self.stats.resubscribes.fetch_add(1, Ordering::Relaxed);
                        demo_log!(
                            info,
                            KEY,
                            "SHE: resubscribed subId={} old={} after 404",
                            field(&new.id),
                            field(&sub.id)
                        );
                        self.inner().sub = Some(new);
                        Ok(())
                    }
                    Err(why) => Err(format!("404, then {why}")),
                }
            }
            Ok(r) => Err(format!("ees-{}", r.status.as_u16())),
            Err(e) => Err(sbi_reason(&e)),
        };
        let mut i = self.inner();
        let id = i.sub.as_ref().map_or_else(String::new, |s| field(&s.id));
        match outcome {
            Ok(()) => {
                if let Some(was) = i.down.take() {
                    demo_log!(
                        info,
                        KEY,
                        "SHE: subscription subId={id} up again (was: {was})"
                    );
                }
            }
            Err(why) => {
                if i.down.as_deref() != Some(why.as_str()) {
                    demo_log!(
                        warn,
                        KEY,
                        "SHE: subscription subId={id} refresh failed: {why}"
                    );
                    i.down = Some(why);
                }
            }
        }
    }

    /// Close the session: DELETE the subscription and the kept
    /// registration, forget the token (and its file), close the receiver.
    pub async fn close(&self, client: &SbiClient, reason: &str) {
        let _ops = self.ops.lock().await;
        let act1 = self.inner().act1.take();
        if let Some(a) = act1 {
            self.end_act1_sub(client, a).await;
        }
        let (sub, reg, was_open) = {
            let mut i = self.inner();
            i.life.clear();
            i.fallback = None;
            i.down = None;
            (i.sub.take(), i.reg_url.take(), i.listener.is_some())
        };
        if let Some(sub) = &sub {
            let scope = self.scope(notify::SCOPE_EASDISCOVERY);
            if let Err(e) = client.delete(&sub.url, Some(&scope)).await {
                demo_log!(debug, KEY, "SHE: subscription delete: {}", sbi_reason(&e));
            }
        }
        if let Some(url) = &reg {
            if let Err(e) = client.delete(url, Some(&eec::scope(&self.cfg))).await {
                demo_log!(debug, KEY, "SHE: EEC deregistration: {}", sbi_reason(&e));
            }
        }
        self.close_receiver();
        if was_open || sub.is_some() {
            demo_log!(
                info,
                KEY,
                "SHE: receiver closed reason={reason} subId={}",
                sub.as_ref()
                    .map_or_else(|| "-".to_string(), |s| field(&s.id))
            );
        }
    }

    fn close_receiver(&self) {
        let mut i = self.inner();
        if let Some(t) = i.token.take() {
            self.tokens.remove(&t);
        }
        if let Some(a) = i.act1.take() {
            self.tokens.remove(&a.token);
        }
        if let Some(path) = &self.notify.token_file {
            let _ = std::fs::remove_file(path);
        }
        if let Some(h) = i.listener.take() {
            h.abort();
        }
        if let Some(h) = i.handler.take() {
            h.abort();
        }
        i.dest = None;
        i.authority = None;
        i.bound = None;
        i.absent_logged = None;
    }

    /// Every tick: close the session when the mode left Act 2; refresh the
    /// subscription every `liveness`. Ends with the session.
    pub async fn watch(weak: Weak<Self>, client: Arc<SbiClient>) {
        let (tick, liveness) = match weak.upgrade() {
            Some(s) => (s.tick, s.liveness),
            None => return,
        };
        let mut last = tokio::time::Instant::now();
        loop {
            tokio::time::sleep(tick).await;
            let Some(s) = weak.upgrade() else { return };
            let mode = (s.mode)();
            if mode.as_deref().is_none_or(|m| m == CONTROL) {
                if s.is_open() || s.sub_id().is_some() {
                    s.close(&client, close_reason(mode.as_deref())).await;
                }
                continue;
            }
            if last.elapsed() >= liveness {
                last = tokio::time::Instant::now();
                s.refresh(&client).await;
            }
        }
    }

    /// Rewrite the token file with every live receiver token (`extra`
    /// first: one not stored yet), one per line, 0600; remove it when none
    /// is live. No token is ever logged.
    fn sync_token_file(&self, extra: Option<&str>) -> std::io::Result<()> {
        let Some(path) = &self.notify.token_file else {
            return Ok(());
        };
        let live: Vec<String> = {
            let i = self.inner();
            extra
                .map(str::to_string)
                .into_iter()
                .chain(i.token.clone())
                .chain(i.act1.as_ref().map(|a| a.token.clone()))
                .collect()
        };
        if live.is_empty() {
            return match std::fs::remove_file(path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            };
        }
        write_token(path, &live.join("\n"))
    }

    /// The receiver's check and log of an Act 1 notification, before its
    /// 204: it must come on the live Act 1 subscription's token, for that
    /// subscription (before its 201 is in: for any but Act 2's).
    fn admit_act1(
        &self,
        n: &Notification,
        token: &str,
        seq_field: &str,
        body: &[u8],
    ) -> Result<(), String> {
        let mut i = self.inner();
        let act2 = i.sub.as_ref().map(|s| s.id.clone());
        let Some(a) = &i.act1 else {
            return Err("no Act 1 subscription".into());
        };
        if a.token != token {
            return Err("not the Act 1 subscription's token".into());
        }
        let ours = match &a.sub {
            Some(s) => s.id == n.sub_id,
            None => act2.as_deref() != Some(n.sub_id.as_str()),
        };
        if !ours {
            return Err(format!("subId {} is not Act 1's", field(&n.sub_id)));
        }
        for ev in &n.events {
            demo_log!(
                info,
                KEY,
                "{}",
                notify::notify_line(&n.sub_id, seq_field, ev)
            );
        }
        // A full queue is a duplicate of an answer already queued.
        let _ = a.tx.try_send((n.clone(), body.to_vec()));
        if n.events.iter().any(|e| e.status_absent)
            && i.absent_logged.as_deref() != Some(n.sub_id.as_str())
        {
            demo_log!(
                info,
                KEY,
                "SHE: statusVal absent, taken as ENABLED (interpretation) subId={}",
                field(&n.sub_id)
            );
            i.absent_logged = Some(n.sub_id.clone());
        }
        Ok(())
    }

    /// Take the Act 1 slot: `Ok(r)`, the new run's `req=`, or `Err(r)` of
    /// the run in progress.
    pub fn begin_act1(&self) -> Result<u32, u32> {
        let mut i = self.inner();
        if let Some(r) = i.act1_running {
            return Err(r);
        }
        let r = self
            .next_req
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        i.act1_running = Some(r);
        Ok(r)
    }

    /// The `eec.act1` block, if the session has one.
    pub fn act1_config(&self) -> Option<&EecAct1Config> {
        self.cfg.act1.as_ref()
    }

    /// The live Act 1 subscription's id.
    pub fn act1_sub_id(&self) -> Option<String> {
        self.inner()
            .act1
            .as_ref()
            .and_then(|a| a.sub.as_ref())
            .map(|s| s.id.clone())
    }

    /// The live Act 1 subscription's callback URI. It holds the token: for
    /// tests, never logged.
    pub fn act1_destination(&self) -> Option<String> {
        let i = self.inner();
        let a = i.act1.as_ref()?;
        Some(format!(
            "http://{}{NOTIFY_PREFIX}{}",
            i.authority.as_deref()?,
            a.token
        ))
    }

    /// End run `r` without asking eesd (the UE had no SBI client): both
    /// lines, `result=<why>`, counted.
    pub fn act1_failed(&self, a: &EecAct1Config, ask: &Ask, r: u32, why: Reason) -> Answer {
        demo_log!(info, KEY, "{}", act1::request_line(r, a, ask));
        let answer = Answer::Failed(why);
        demo_log!(info, KEY, "{}", act1::result_line(r, &answer));
        self.finish_act1(&answer);
        answer
    }

    /// Run Act 1 `r` (from [`Self::begin_act1`]) as `ask` says: the request
    /// line, the request or subscription, the result line, the answer's body
    /// file, the subscription's DELETE; counted, and the run ended.
    pub async fn discover(
        self: &Arc<Self>,
        client: &Arc<SbiClient>,
        a: &EecAct1Config,
        ask: &Ask,
        r: u32,
    ) -> Answer {
        demo_log!(info, KEY, "{}", act1::request_line(r, a, ask));
        let (answer, body) = match ask.via {
            Via::Request => self.discover_by_request(client, a, ask).await,
            Via::Subscription => self.discover_by_subscription(client, a, ask, r).await,
        };
        demo_log!(info, KEY, "{}", act1::result_line(r, &answer));
        if let (Some(dir), Some(body)) = (&a.bodies_dir, &body) {
            if let Err(e) = act1::write_body(dir, r, body) {
                demo_log!(
                    warn,
                    KEY,
                    "SHE: discovery req={r} body file not written: {e}"
                );
            }
        }
        if ask.via == Via::Subscription {
            self.end_act1(client).await;
        }
        self.finish_act1(&answer);
        answer
    }

    fn finish_act1(&self, answer: &Answer) {
        if let Some(k) = act1::LABELS.iter().position(|l| *l == answer.label()) {
            self.stats.act1[k].fetch_add(1, Ordering::Relaxed);
        }
        let mut i = self.inner();
        i.act1_running = None;
        i.act1_last = Some(answer.label());
    }

    /// `request-discovery`, waiting `wait_ms` + 5 s; the body is kept for a
    /// 200 that says something.
    async fn discover_by_request(
        &self,
        client: &SbiClient,
        a: &EecAct1Config,
        ask: &Ask,
    ) -> (Answer, Option<Vec<u8>>) {
        let body = act1::request_body(&self.cfg, a, ask);
        let url = format!("{}{}", self.api_root(), act1::DISCOVERY_PATH);
        let scope = self.scope(notify::SCOPE_EASDISCOVERY);
        let started = tokio::time::Instant::now();
        match client
            .post_json_within(&url, &body, Some(&scope), act1::request_timeout(a))
            .await
        {
            Ok(r) => {
                let answer = Answer::of_response(r.status.as_u16(), &r.body);
                let keep = matches!(answer, Answer::Found { .. } | Answer::Instantiable { .. });
                (answer, keep.then(|| r.body.to_vec()))
            }
            Err(SbiError::Timeout(_)) => (
                Answer::Timeout {
                    waited_ms: started.elapsed().as_millis(),
                },
                None,
            ),
            Err(e) => (Answer::Failed(Reason::of(&e)), None),
        }
    }

    /// The Act 1 subscription, then its notification within `wait_ms` +
    /// 1 s; cancelled when the mode leaves `lifecycle-sub` or the session
    /// closes. The body kept is the notification's (the 201 echoes the
    /// destination, token included, and is never kept).
    async fn discover_by_subscription(
        self: &Arc<Self>,
        client: &Arc<SbiClient>,
        a: &EecAct1Config,
        ask: &Ask,
        r: u32,
    ) -> (Answer, Option<Vec<u8>>) {
        let (tx, mut rx) = mpsc::channel(4);
        if let Err(why) = self.act1_subscribe(client, a, ask, r, tx).await {
            return (Answer::Failed(why), None);
        }
        let started = tokio::time::Instant::now();
        let deadline = started + act1::notify_wait(a);
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return (
                    Answer::Timeout {
                        waited_ms: started.elapsed().as_millis(),
                    },
                    None,
                );
            }
            if (self.mode)().as_deref() != Some(LIFECYCLE_SUB) {
                return (Answer::Cancelled, None);
            }
            tokio::select! {
                got = rx.recv() => match got {
                    Some((n, body)) => {
                        let ours = self.act1_sub_id().as_deref() == Some(n.sub_id.as_str());
                        if let Some(answer) = Answer::of_notification(&n).filter(|_| ours) {
                            return (answer, Some(body));
                        }
                    }
                    None => return (Answer::Cancelled, None),
                },
                () = tokio::time::sleep_until(deadline.min(now + self.tick)) => {}
            }
        }
    }

    /// Open the receiver if needed, mint the Act 1 token and POST the
    /// subscription.
    async fn act1_subscribe(
        self: &Arc<Self>,
        client: &Arc<SbiClient>,
        a: &EecAct1Config,
        ask: &Ask,
        r: u32,
        tx: mpsc::Sender<(Notification, Vec<u8>)>,
    ) -> Result<(), Reason> {
        let _ops = self.ops.lock().await;
        if !self.is_open() {
            if let Err(why) = self.open_receiver(client).await {
                demo_log!(warn, KEY, "SHE: discovery req={r}: {why}");
                return Err(Reason::NoReceiver);
            }
        }
        let Some(authority) = self.inner().authority.clone() else {
            return Err(Reason::NoReceiver);
        };
        let token = self.tokens.mint(act1::ACT1_LABEL);
        let dest = format!("http://{authority}{NOTIFY_PREFIX}{token}");
        self.inner().act1 = Some(Act1Sub {
            req: r,
            token,
            sub: None,
            tx,
        });
        if self.sync_token_file(None).is_err() {
            self.drop_act1();
            return Err(Reason::TokenFile);
        }
        let body = act1::subscription_body(&self.cfg, a, ask, &dest);
        let root = self.api_root();
        let scope = self.scope(notify::SCOPE_EASDISCOVERY);
        let made = match client
            .post_json(&format!("{root}{EASDISC_SUBS_PATH}"), &body, Some(&scope))
            .await
        {
            Ok(resp) if resp.status.as_u16() == 201 => sub_of(root, &resp).ok_or(Reason::BadBody),
            Ok(resp) => Err(Reason::Status(resp.status.as_u16())),
            Err(e) => Err(Reason::of(&e)),
        };
        match made {
            Ok(sub) => {
                demo_log!(info, KEY, "{}", act1::subscribed_line(r, &sub.id));
                if let Some(x) = self.inner().act1.as_mut() {
                    x.sub = Some(sub);
                }
                Ok(())
            }
            Err(why) => {
                self.drop_act1();
                Err(why)
            }
        }
    }

    /// Forget an Act 1 subscription eesd does not hold: its token out of
    /// the live set and the file; the receiver closed if Act 2 has none.
    fn drop_act1(&self) {
        let a = self.inner().act1.take();
        if let Some(a) = a {
            self.tokens.remove(&a.token);
        }
        if let Err(e) = self.sync_token_file(None) {
            demo_log!(warn, KEY, "SHE: token file not rewritten: {}", e.kind());
        }
        if self.inner().sub.is_none() {
            self.close_receiver();
        }
    }

    /// After the result: DELETE the Act 1 subscription (unless `close`
    /// did), and close the receiver if Act 2 has no subscription.
    async fn end_act1(&self, client: &SbiClient) {
        let _ops = self.ops.lock().await;
        let a = self.inner().act1.take();
        if let Some(a) = a {
            self.end_act1_sub(client, a).await;
        }
        let idle = {
            let i = self.inner();
            i.sub.is_none() && i.act1.is_none() && i.listener.is_some()
        };
        if idle {
            self.close_receiver();
            demo_log!(info, KEY, "SHE: receiver closed reason=act1-done subId=-");
        }
    }

    /// Revoke an Act 1 subscription's token (out of the live set and the
    /// file) and DELETE it at eesd. A failed DELETE is one WARN naming the
    /// reason only.
    async fn end_act1_sub(&self, client: &SbiClient, a: Act1Sub) {
        self.tokens.remove(&a.token);
        let Act1Sub { req, sub, .. } = a;
        if let Err(e) = self.sync_token_file(None) {
            demo_log!(warn, KEY, "SHE: token file not rewritten: {}", e.kind());
        }
        let Some(sub) = sub else { return };
        let scope = self.scope(notify::SCOPE_EASDISCOVERY);
        let failed = match client.delete(&sub.url, Some(&scope)).await {
            // 404: eesd no longer holds it (a restart); nothing to delete.
            Ok(r) if r.status.is_success() || r.status.as_u16() == 404 => None,
            Ok(r) => Some(Reason::Status(r.status.as_u16())),
            Err(e) => Some(Reason::of(&e)),
        };
        let line = act1::unsubscribed_line(req, &sub.id, failed);
        match failed {
            None => demo_log!(info, KEY, "{line}"),
            Some(_) => demo_log!(warn, KEY, "{line}"),
        }
    }

    /// `she-lifecycle status`.
    pub fn status(&self) -> String {
        let i = self.inner();
        let st = &self.stats;
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        format!(
            "subscription={} state={} receiver={} current={} predicted={} src={} notifications={} \
             enabled={} disabled={} switches={} reselects={} resubscribes={} fallbacks={} act1={} \
             last_act1={}",
            i.sub
                .as_ref()
                .map_or_else(|| "-".to_string(), |s| field(&s.id)),
            match (&i.sub, &i.down) {
                (None, _) => "none".to_string(),
                (Some(_), None) => "up".to_string(),
                (Some(_), Some(why)) => format!("down ({why})"),
            },
            i.bound
                .map_or_else(|| "closed".to_string(), |a| format!("open:{a}")),
            i.life
                .current()
                .map_or_else(|| "-".to_string(), |c| field(&c.eas_id)),
            i.life
                .current()
                .and_then(|c| c.latency_ms)
                .map_or_else(|| "?".to_string(), |p| p.to_string()),
            i.life
                .current()
                .and_then(|c| c.src.as_deref())
                .map_or_else(|| "-".to_string(), field),
            n(&st.enabled) + n(&st.disabled) + n(&st.other),
            n(&st.enabled),
            n(&st.disabled),
            n(&st.switches),
            n(&st.reselects),
            n(&st.resubscribes),
            n(&st.fallbacks),
            i.act1_running
                .map_or_else(|| "idle".to_string(), |r| format!("running:{r}")),
            i.act1_last.unwrap_or("-"),
        )
    }

    /// `she-lifecycle metrics`, Prometheus text.
    pub fn metrics(&self) -> String {
        let i = self.inner();
        let st = &self.stats;
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mut out = String::new();
        out.push_str("# TYPE nextgsim_d443b_notifications_total counter\n");
        for (status, v) in [
            ("ENABLED", n(&st.enabled)),
            ("DISABLED", n(&st.disabled)),
            ("other", n(&st.other)),
        ] {
            out.push_str(&format!(
                "nextgsim_d443b_notifications_total{{status=\"{status}\"}} {v}\n"
            ));
        }
        for (name, v) in [
            ("switches", n(&st.switches)),
            ("reselects", n(&st.reselects)),
            ("resubscribes", n(&st.resubscribes)),
            ("fallbacks", n(&st.fallbacks)),
        ] {
            out.push_str(&format!(
                "# TYPE nextgsim_d443b_{name}_total counter\nnextgsim_d443b_{name}_total {v}\n"
            ));
        }
        let up = u8::from(i.sub.is_some() && i.down.is_none());
        let open = u8::from(i.listener.is_some());
        out.push_str(&format!(
            "# TYPE nextgsim_d443b_subscription_up gauge\nnextgsim_d443b_subscription_up {up}\n\
             # TYPE nextgsim_d443b_receiver_open gauge\nnextgsim_d443b_receiver_open {open}\n"
        ));
        out.push_str("# TYPE nextgsim_d443b_act1_total counter\n");
        for (label, v) in act1::LABELS.iter().zip(&st.act1) {
            out.push_str(&format!(
                "nextgsim_d443b_act1_total{{result=\"{label}\"}} {}\n",
                n(v)
            ));
        }
        out
    }
}

fn close_reason(mode: Option<&str>) -> &'static str {
    match mode {
        None => "demo-off",
        Some(_) => "mode-control",
    }
}

/// The allow-list of `sources`: IP literals fixed, names re-resolved.
fn allow_list(sources: &[String]) -> SourceAllowList {
    let (ips, names): (Vec<&String>, Vec<&String>) =
        sources.iter().partition(|s| s.parse::<IpAddr>().is_ok());
    let allow = SourceAllowList::only(ips.iter().filter_map(|s| s.parse::<IpAddr>().ok()));
    if names.is_empty() {
        allow
    } else {
        allow.with_names(names.into_iter().cloned(), RERESOLVE_EVERY)
    }
}

/// The subscription a 201 created: its `subscriptionId` (else the
/// `Location`'s last segment) and its URL.
fn sub_of(root: &str, r: &SbiResponse) -> Option<Sub> {
    let loc = r.headers.get("location").and_then(|v| v.to_str().ok());
    let url = loc.and_then(|l| resolve_location(root, l));
    let body: Value = serde_json::from_slice(&r.body).unwrap_or(Value::Null);
    let id = body
        .get("subscriptionId")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            url.as_deref()
                .and_then(|u| u.rsplit('/').next())
                .map(str::to_string)
        })
        .filter(|s| !s.is_empty())?;
    Some(match url {
        Some(url) => Sub { id, url },
        None => Sub {
            url: format!("{root}{EASDISC_SUBS_PATH}/{id}"),
            id,
        },
    })
}

/// A 404 that says the resource is gone (eesd's `SUBSCRIPTION_NOT_FOUND`
/// cause), not "no matching EAS" (`RESOURCE_NOT_FOUND`).
fn gone(r: &SbiResponse) -> bool {
    serde_json::from_slice::<Value>(&r.body)
        .ok()
        .and_then(|v| v.get("cause").and_then(Value::as_str).map(str::to_string))
        .as_deref()
        == Some("SUBSCRIPTION_NOT_FOUND")
}

fn selection_of(r: &SbiResponse) -> Result<Vec<eel::Selected>, String> {
    let v: Value = serde_json::from_slice(&r.body).map_err(|_| "ees-bad-body".to_string())?;
    let sel = eel::selection(&v);
    if sel.is_empty() {
        return Err("no-discovered-eas".into());
    }
    Ok(sel)
}

/// The reason D443A's EEC gives for an SBI error.
fn sbi_reason(e: &SbiError) -> String {
    match e {
        SbiError::Unauthorized { .. } => "ees-401".to_string(),
        SbiError::Forbidden => "ees-403".to_string(),
        SbiError::Connect { .. } | SbiError::Timeout(_) => "ees-unreachable".to_string(),
        other => format!("ees-error ({other})"),
    }
}

/// Run job `job` on `cur`, as D443A runs it on the first selected EAS.
async fn run_on(cfg: &EecClientConfig, cur: &Current, n: u32) -> eec::Outcome {
    let dst = SocketAddr::new(cur.ip, cfg.job_port);
    let timeout = Duration::from_millis(u64::from(cfg.job_timeout_ms.max(1)));
    match job::run(dst, cfg.device.as_deref(), n, cfg.req_comp, timeout).await {
        Ok(a) => eec::Outcome::Offloaded {
            eas_id: cur.eas_id.clone(),
            rtt_ms: a.rtt_ms,
            predicted_ms: cur.latency_ms,
            budget_src: cur.src.clone(),
            in_time: a.rtt_ms <= cfg.deadline_ms,
        },
        Err(why) => eec::Outcome::NoAnswer {
            eas_id: cur.eas_id.clone(),
            why,
        },
    }
}

/// Write the token to `path`, mode 0600, through a new file renamed into
/// place (a symlink at `path` is replaced, not followed).
fn write_token(path: &Path, token: &str) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(&tmp)?;
    f.write_all(token.as_bytes())?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)
}
