//! Network Knowledge Exposure Function (NKEF) Task for gNB

use std::collections::HashMap;
use tokio::sync::mpsc;
use tracing::{debug, info};

use nextgsim_nkef::live::catalogue::{Catalogue, Knowledge};
use nextgsim_nkef::live::history::{Change, History, Limits, StateAt};
use nextgsim_nkef::live::route::{At, NotDerived, RouteStore};
use nextgsim_nkef::live::{rfc3339_millis, rfc3339_ms, Consumer, FactKind, LiveStore};
use nextgsim_nkef::{Entity, EntityType, KnowledgeGraph};

use super::cli::{reply, Ask};
use super::live::{
    boundary_off, catalogue, knowledge_mode, mode, now_ms, tees_dropped, tees_on, Event, Seen,
};
use crate::demo::{D447A_KEY, D447F_KEY};
use crate::tasks::{GnbTaskBase, NkefMessage, Task, TaskMessage};

/// How long after a HANDOVER COMMAND the source may still release the UE. The
/// AMF holds that release back by 2 s, and the UE needs a moment to arrive.
const BOUNDARY_RELEASE_TIMEOUT_MS: u64 = 10_000;

/// NKEF Task for gNB
pub struct NkefTask {
    task_base: GnbTaskBase,
    knowledge_graph: KnowledgeGraph,
    entity_count: HashMap<String, usize>,
    /// The live facts of this run (nextgsim#488), fed only while demo
    /// d447a-nkef-live is on.
    live: LiveStore,
    /// What changed (nextgsim#491), recorded only while demo
    /// d447f-nkef-knowledge is in mode `on`.
    history: History,
    /// The route bins and handover boundaries (nextgsim#491).
    route: RouteStore,
    /// Why no boundaries are derived here, if they are not.
    boundary_off: Option<String>,
    /// The cell each UE was last asked to be handed over to.
    targets: HashMap<i32, u64>,
    /// Handovers that gave no boundary, and why the last one did not.
    not_derived: (u64, Option<NotDerived>),
    /// The knowledge sources, who may read them, and what that cost.
    catalogue: Catalogue,
    /// The zero of the monotonic clock the history uses.
    started: std::time::Instant,
    #[cfg(feature = "nkef-sba")]
    sba: Option<super::sba::Sba>,
}

impl NkefTask {
    pub fn new(task_base: GnbTaskBase) -> Self {
        let mut live = LiveStore::new(now_ms());
        live.set_serving_nci(task_base.config.nci);
        let config = &task_base.config.nkef_live;
        let route = RouteStore::new(task_base.config.nci, BOUNDARY_RELEASE_TIMEOUT_MS);
        let history = History::new(
            format!("cell-{}", task_base.config.nci),
            Limits {
                per_subject: config.history_max,
                subjects: config.history_subjects_max,
                debounce: config.congestion_debounce_windows,
            },
        );
        // Startup refuses a bad one while the demo is active; otherwise nobody asks.
        let catalogue = catalogue(config).unwrap_or_default();
        #[cfg(feature = "nkef-sba")]
        let sba = super::sba::Sba::new(&task_base.config.nkef_live);
        Self {
            task_base,
            knowledge_graph: KnowledgeGraph::new(),
            entity_count: HashMap::new(),
            live,
            history,
            route,
            boundary_off: boundary_off(),
            targets: HashMap::new(),
            not_derived: (0, None),
            catalogue,
            started: std::time::Instant::now(),
            #[cfg(feature = "nkef-sba")]
            sba,
        }
    }

    /// A live fact from a tee or the SBA client. Ignored unless the tees are on,
    /// so a runtime switch to `baseline` stops the store from growing.
    fn handle_live_fact(&mut self, fact: nextgsim_nkef::live::Fact) {
        if tees_on() {
            if fact.kind == FactKind::CellLoad {
                let mbps = fact.attr("throughput_mbps").and_then(|t| t.parse().ok());
                let change = mbps.and_then(|mbps| self.history.cell_load(mbps, self.now()));
                log_changes(change);
            }
            self.live.upsert(fact);
        }
    }

    /// Now, on both clocks.
    fn now(&self) -> At {
        At {
            wall_ms: now_ms(),
            mono_ms: self.started.elapsed().as_millis() as u64,
        }
    }

    /// Record from here on, or no longer, as the knowledge demo's mode says. It
    /// is read at every message, so a switch counts from the next one on.
    fn follow_mode(&mut self) {
        let on = knowledge_mode().as_deref() == Some("on");
        let now = self.now();
        log_changes(self.history.set_recording(on, now));
        for ue_id in self.route.expire(now) {
            self.log_not_derived(ue_id, NotDerived::NoRelease);
        }
    }

    /// A tee of the knowledge demo saw something. The route and the handovers go
    /// by when it was seen: this message may have waited.
    fn handle_saw(&mut self, ue_id: i32, event: Event, seen: Seen) {
        let at = At {
            wall_ms: seen.wall_ms,
            mono_ms: seen
                .instant
                .saturating_duration_since(self.started)
                .as_millis() as u64,
        };
        if self.boundary_off.is_some() && event.is_of_a_route() {
            return;
        }
        match event {
            Event::UeCame => log_changes(self.history.ue(ue_id, true, self.now())),
            Event::UeLeft {
                successful_handover,
            } => {
                log_changes(self.history.ue(ue_id, false, self.now()));
                self.targets.remove(&ue_id);
                let rule_on = self.history.is_recording();
                match self.route.released(ue_id, successful_handover, rule_on, at) {
                    Some(Ok(boundary)) => {
                        nextgsim_demo::demo_log!(info, D447F_KEY, "NKEF {boundary}");
                    }
                    Some(Err(why)) => self.log_not_derived(ue_id, why),
                    None => {}
                }
                #[cfg(feature = "nkef-sba")]
                if successful_handover {
                    self.read_amf_location("post-ho", None);
                }
            }
            Event::Heartbeat { sti, x_m, rsrp_dbm } => {
                self.route.heartbeat(sti, ue_id, x_m, rsrp_dbm, at);
            }
            Event::A3Report {
                serving_dbm,
                neighbours,
            } => {
                if let Some(kept) = self.route.a3_report(ue_id, serving_dbm, &neighbours, at) {
                    let x = kept
                        .x_m
                        .map_or_else(|| "unknown".to_string(), |x| format!("{x:.3}"));
                    let neighbours: Vec<String> = neighbours
                        .iter()
                        .map(|(pci, dbm)| format!("{pci}:{dbm}"))
                        .collect();
                    nextgsim_demo::demo_log!(
                        info,
                        D447F_KEY,
                        "NKEF a3-report ue={ue_id} seq={} x={x} serving_rsrp={serving_dbm} \
                         neighbours={}",
                        kept.seq,
                        neighbours.join(",")
                    );
                }
            }
            Event::HandoverRequired { target_nci } => {
                self.targets.insert(ue_id, target_nci);
            }
            Event::HandoverCommand => {
                let Some(&target_nci) = self.targets.get(&ue_id) else {
                    // Its HANDOVER REQUIRED was dropped, which `tees_dropped` tells.
                    return;
                };
                let pci = (target_nci % 1008) as u16;
                if let Some(why) = self.route.handover_command(ue_id, target_nci, pci, at) {
                    self.log_not_derived(ue_id, why);
                }
            }
            Event::HandoverCancelled => {
                if let Some(why) = self.route.handover_cancelled(ue_id) {
                    self.log_not_derived(ue_id, why);
                }
            }
            Event::Arrived => {
                #[cfg(feature = "nkef-sba")]
                self.read_amf_location("arrival", Some(self.task_base.config.nci));
            }
        }
    }

    fn log_not_derived(&mut self, ue_id: i32, why: NotDerived) {
        let (count, last) = &mut self.not_derived;
        *count += 1;
        *last = Some(why);
        let reason = why.as_str();
        nextgsim_demo::demo_log!(
            info,
            D447F_KEY,
            "NKEF boundary not derived ue={ue_id} reason={reason}"
        );
    }

    /// Ask the AMF where it holds the UE, beside this task's inbox, and log it.
    /// With `until`, ask again shortly while it holds another cell.
    #[cfg(feature = "nkef-sba")]
    fn read_amf_location(&self, trigger: &'static str, until: Option<u64>) {
        if let Some(sba) = self.sba.clone() {
            tokio::spawn(async move { sba.log_location(trigger, until).await });
        }
    }

    /// What the knowledge sources read from.
    fn knowledge(&self) -> Knowledge<'_> {
        Knowledge {
            live: &self.live,
            history: &self.history,
            route: &self.route,
            boundary_off: self.boundary_off.as_deref(),
            tees_dropped: tees_dropped(&self.task_base),
        }
    }

    /// `nkef-boundary`: where UEs were handed over.
    fn boundaries(&self) -> String {
        let rows: Vec<String> = self.route.boundaries().map(ToString::to_string).collect();
        let (not_derived, last) = self.not_derived;
        let state = match &self.boundary_off {
            Some(why) => format!("off={why:?}"),
            None => format!(
                "rule={}",
                if self.history.is_recording() {
                    "on"
                } else {
                    "off"
                }
            ),
        };
        reply(&rows, usize::MAX, |shown| {
            format!(
                "NKEF boundary count={shown} pending={} not_derived={not_derived} last_reason={} \
                 tees_dropped={} truncated={} {state}",
                self.route.pending(),
                last.map_or("none", NotDerived::as_str),
                tees_dropped(&self.task_base),
                shown < rows.len()
            )
        })
    }

    /// `nkef-bins`: this cell's level along each UE's route.
    fn bins(&self, only: Option<i32>) -> String {
        let rows: Vec<String> = self
            .route
            .routes()
            .filter(|(_, ue_id)| only.is_none_or(|ue| ue == *ue_id))
            .flat_map(|(sti, ue_id)| {
                self.route.bins(sti).into_iter().map(move |b| {
                    format!(
                        "bin sti={sti:016x} ue={ue_id} x={:.1} mean_dbm={:.3} min_dbm={} \
                         max_dbm={} n={}",
                        b.x_m, b.mean_dbm, b.min_dbm, b.max_dbm, b.n
                    )
                })
            })
            .collect();
        let nci = self.task_base.config.nci;
        reply(&rows, usize::MAX, |shown| {
            format!(
                "NKEF bins count={shown} nci={nci:#05x} rejected={} tees_dropped={} truncated={}",
                self.route.rejected(),
                tees_dropped(&self.task_base),
                shown < rows.len()
            )
        })
    }

    /// One NRF poll: record what it returned, expire what it no longer does.
    fn handle_nrf_poll(&mut self, facts: Vec<nextgsim_nkef::live::Fact>, at_ms: u64) {
        if !tees_on() {
            return;
        }
        let present: std::collections::BTreeSet<String> =
            facts.iter().map(|f| f.subject.clone()).collect();
        let now = self.now();
        for f in facts {
            log_changes(self.history.nf(&f.subject, true, now));
            self.live.upsert(f);
        }
        for subject in self
            .live
            .expire_missing(FactKind::NfInstance, "nrf", &present, at_ms)
        {
            nextgsim_demo::demo_log!(
                warn,
                D447A_KEY,
                "NKEF fact expired subject={subject} producer=nrf expired_at={}",
                rfc3339_ms(at_ms)
            );
            log_changes(self.history.nf(&subject, false, now));
        }
    }

    /// A command of the knowledge demo.
    fn handle_knowledge(&mut self, ask: &Ask) -> Result<String, String> {
        if knowledge_mode().is_none() {
            return Err(format!("demo {D447F_KEY} is not active"));
        }
        let now = self.now();
        match ask {
            Ask::Changes {
                since_ms,
                entity,
                kind,
                consumer,
                limit,
            } => {
                let wanted = |name: &str, c: &Change| {
                    since_ms.is_none_or(|ms| now.mono_ms.saturating_sub(c.at.mono_ms) <= ms)
                        && entity.as_ref().is_none_or(|e| e == name)
                        && kind.is_none_or(|k| k == c.kind)
                };
                let recording = self.history.is_recording();
                let lines: Vec<String> = if recording {
                    self.history
                        .lines(*consumer, &self.live, wanted)
                        .into_iter()
                        .map(|(_, line)| line)
                        .collect()
                } else {
                    Vec::new()
                };
                let header = |shown: usize| {
                    format!(
                        "NKEF changes count={shown} history={} history_since={} \
                         tees_dropped={} truncated={}",
                        if recording { "on" } else { "off" },
                        self.history_since(),
                        tees_dropped(&self.task_base),
                        shown < lines.len()
                    )
                };
                Ok(reply(&lines, *limit, header))
            }
            Ask::StateAt { entity, then } => self.state_at(entity, then.at(now)),
            Ask::Boundary => Ok(self.boundaries()),
            Ask::Bins { ue } => Ok(self.bins(*ue)),
            Ask::Sources { .. } | Ask::Retrieve { .. } | Ask::Usage
                if !self.history.is_recording() =>
            {
                Err("there are no knowledge sources in this mode".to_string())
            }
            Ask::Sources { consumer } => self.sources(consumer.as_deref(), now),
            Ask::Retrieve {
                consumer,
                source,
                budget,
            } => self.retrieve(consumer, source, *budget, now),
            Ask::Usage => Ok(self.usage()),
        }
    }

    fn sources(&self, consumer: Option<&str>, now: At) -> Result<String, String> {
        let sources = self
            .catalogue
            .sources(consumer, self.knowledge(), now.wall_ms)
            .map_err(|denied| format!("denied: {}", denied.as_str()))?;
        let mut reply = format!(
            "NKEF sources count={} consumer={} tees_dropped={}",
            sources.len(),
            consumer.unwrap_or("any"),
            tees_dropped(&self.task_base),
        );
        for s in sources {
            reply.push_str(&format!(
                "\nsource={} nature={} owner={} entries={} max_entry_tokens={} last_refresh={}",
                s.source.as_str(),
                s.nature,
                s.owner,
                s.entries,
                s.max_entry_tokens,
                s.last_refresh_ms
                    .map_or_else(|| "never".to_string(), rfc3339_millis),
            ));
            if let Some(consumers) = s.consumers {
                reply.push_str(&format!(" consumers={}", consumers.join(",")));
            }
            if let Some(off) = s.off {
                reply.push_str(&format!(" off={off:?}"));
            }
            reply.push_str(&format!(" description={:?}", s.description));
        }
        Ok(reply)
    }

    fn retrieve(
        &mut self,
        consumer: &str,
        source: &str,
        budget: usize,
        now: At,
    ) -> Result<String, String> {
        let max = self.task_base.config.nkef_live.max_budget_tokens;
        if budget > max {
            return Err(format!("the budget may be at most {max} tokens"));
        }
        let from = Knowledge {
            live: &self.live,
            history: &self.history,
            route: &self.route,
            boundary_off: self.boundary_off.as_deref(),
            tees_dropped: tees_dropped(&self.task_base),
        };
        match self
            .catalogue
            .retrieve(consumer, source, budget, from, now.wall_ms)
        {
            Ok(answer) => {
                nextgsim_demo::demo_log!(info, D447F_KEY, "NKEF {answer}");
                if answer.text.is_empty() {
                    return Err(format!(
                        "an answer costs at least {} tokens, more than the budget of {budget}",
                        answer.header_tokens
                    ));
                }
                Ok(answer.text)
            }
            Err(denied) => {
                let reason = denied.as_str();
                nextgsim_demo::demo_log!(
                    warn,
                    D447F_KEY,
                    "NKEF denied consumer={consumer} source={source} reason={reason}"
                );
                Err(format!("denied: {reason}"))
            }
        }
    }

    fn usage(&self) -> String {
        let rows: Vec<String> = self
            .catalogue
            .usage()
            .map(|(consumer, source, u)| {
                format!(
                    "usage consumer={consumer} source={} retrievals={} denials={} tokens={}",
                    source.as_str(),
                    u.retrievals,
                    u.denials,
                    u.tokens
                )
            })
            .collect();
        let mut reply = format!(
            "NKEF usage count={} unknown_denials={}",
            rows.len(),
            self.catalogue.unknown_denials()
        );
        for row in rows {
            reply.push('\n');
            reply.push_str(&row);
        }
        reply
    }

    fn state_at(
        &self,
        entity: &str,
        (then, wall_ms): (nextgsim_nkef::live::history::Instant, u64),
    ) -> Result<String, String> {
        let no_such = || format!("no entity {entity:?}");
        // What a dropped message said is never made up for: a UE missed once is
        // miscounted from then on, in a later recording too. So the mark stays.
        let dropped = tees_dropped(&self.task_base);
        let answer = |source: &str, complete: bool, rest: String| {
            format!(
                "NKEF state subject={entity} at={} source={source} complete={} \
                 tees_dropped={dropped} {rest}",
                rfc3339_millis(wall_ms),
                complete && dropped == 0,
            )
        };
        if !self.history.is_recording() {
            // Without a history only the present can be told, whatever was asked.
            let state = self
                .history
                .state_now(&self.live, entity)
                .ok_or_else(no_such)?;
            let values: Vec<String> = state.iter().map(|(k, v)| format!("{k}={v}")).collect();
            return Ok(answer("current", false, values.join(" ")));
        }
        match self.history.state_at(entity, then) {
            StateAt::NoSuchSubject => Err(no_such()),
            StateAt::NotRecorded => Ok(answer(
                "history",
                false,
                format!("state=unknown history_since={}", self.history_since()),
            )),
            StateAt::Values(state) => {
                let values: Vec<String> = state
                    .iter()
                    .map(|(k, v)| format!("{k}={}", v.as_deref().unwrap_or("unknown")))
                    .collect();
                Ok(answer(
                    "history",
                    state.values().all(Option::is_some),
                    values.join(" "),
                ))
            }
        }
    }

    fn history_since(&self) -> String {
        self.history
            .recording_since()
            .map_or_else(|| "none".to_string(), |at| rfc3339_millis(at.wall_ms))
    }

    /// What `nkef-status` adds while the knowledge demo is in `knowledge_mode`.
    fn knowledge_status(&self, knowledge_mode: Option<&str>) -> String {
        let Some(mode) = knowledge_mode else {
            return String::new();
        };
        format!(
            " knowledge={mode} boundary={} bins_rejected={} history_since={} last_seq={} history_dropped={} \
             level_changes={} tees_dropped={}",
            if self.boundary_off.is_some() {
                "off"
            } else {
                "on"
            },
            self.route.rejected(),
            self.history_since(),
            self.history.last_seq(),
            self.history.dropped(),
            self.history.level_changes(),
            tees_dropped(&self.task_base),
        )
    }

    /// `nkef-query`: one question, one bundle.
    ///
    /// With the demo on, the AMF's reports are refreshed first (subscribe with
    /// immediateFlag, read, unsubscribe) and the bundle answers from the live
    /// store. In `baseline`, or with the demo off, it answers from an empty
    /// store: today's NKEF returns nothing live.
    async fn handle_query(&mut self, question: &str, consumer: Consumer) -> Result<String, String> {
        let budget = self.task_base.config.nkef_live.budget_tokens;
        let bundle = if tees_on() {
            #[cfg(feature = "nkef-sba")]
            if let Some(sba) = &self.sba {
                let facts = sba.amf_reports().await;
                if knowledge_mode().is_some() {
                    super::sba::log_location("query", &facts);
                }
                for f in facts {
                    self.live.upsert(f);
                }
            }
            self.live.bundle(question, consumer, budget, now_ms())
        } else {
            LiveStore::new(self.live.started_at_ms()).bundle(question, consumer, budget, now_ms())
        };
        if bundle.text.is_empty() {
            return Err(format!(
                "budget_tokens={budget} cannot hold a bundle header"
            ));
        }
        if mode().is_some() {
            for line in bundle.text.lines() {
                nextgsim_demo::demo_log!(info, D447A_KEY, "{line}");
            }
        } else {
            debug!("NKEF: {}", bundle.text.lines().next().unwrap_or_default());
        }
        Ok(bundle.text)
    }

    /// `nkef-status`.
    fn status_line(&self) -> String {
        let domains: Vec<&str> = self
            .live
            .live_domains()
            .iter()
            .map(|d| d.as_str())
            .collect();
        #[cfg(feature = "nkef-sba")]
        let sba = if self.sba.is_some() { "on" } else { "off" };
        #[cfg(not(feature = "nkef-sba"))]
        let sba = "off";
        format!(
            "NKEF status mode={} started_at={} facts={} live_domains={} sba={sba}{}",
            mode().unwrap_or_else(|| "off".to_string()),
            rfc3339_ms(self.live.started_at_ms()),
            self.live.facts().count(),
            if domains.is_empty() {
                "none".to_string()
            } else {
                domains.join(",")
            },
            self.knowledge_status(knowledge_mode().as_deref()),
        )
    }

    fn handle_update_knowledge(
        &mut self,
        entity_type: String,
        entity_id: String,
        properties: Vec<(String, String)>,
    ) {
        debug!(
            "NKEF: Updating knowledge for {} '{}' with {} properties",
            entity_type,
            entity_id,
            properties.len()
        );

        let etype = match entity_type.as_str() {
            "cell" => EntityType::Cell,
            "ue" => EntityType::Ue,
            "gnb" => EntityType::Gnb,
            "slice" => EntityType::Slice,
            "amf" => EntityType::Amf,
            _ => EntityType::Service,
        };

        let mut entity = Entity::new(entity_id.clone(), etype);
        for (k, v) in &properties {
            entity = entity.with_property(k, v);
        }
        self.knowledge_graph.add_entity(entity);

        *self.entity_count.entry(entity_type.clone()).or_insert(0) += 1;

        info!(
            "NKEF: Updated {} '{}' (total {} entities of this type)",
            entity_type,
            entity_id,
            self.entity_count.get(&entity_type).unwrap_or(&0)
        );
    }

    fn handle_semantic_query(&mut self, query: String, max_results: u32) {
        debug!(
            "NKEF: Semantic query '{}' (max_results={})",
            query, max_results
        );

        let results = self.knowledge_graph.search(&query, max_results as usize);

        info!("NKEF: Query '{}' returned {} results", query, results.len());
    }

    fn handle_retrieve_context(&mut self, prompt: String, max_tokens: u32) {
        debug!(
            "NKEF: RAG context retrieval for prompt '{}' (max_tokens={})",
            prompt, max_tokens
        );

        let context = self.knowledge_graph.generate_context(&prompt, max_tokens);

        info!(
            "NKEF: Retrieved context with {} sources for prompt",
            context.sources.len()
        );
    }
}

fn log_changes(changes: impl IntoIterator<Item = Change>) {
    for change in changes {
        nextgsim_demo::demo_log!(info, D447F_KEY, "NKEF {change}");
    }
}

#[async_trait::async_trait]
impl Task for NkefTask {
    type Message = NkefMessage;

    async fn run(&mut self, mut rx: mpsc::Receiver<TaskMessage<Self::Message>>) {
        info!(
            "NKEF task started at={}",
            rfc3339_ms(self.live.started_at_ms())
        );
        #[cfg(feature = "nkef-sba")]
        if let (Some(sba), Some(sixg)) = (&self.sba, &self.task_base.sixg) {
            sba.spawn_nrf_poller(sixg.nkef_tx.clone());
        }

        self.follow_mode();
        if let Some(why) = knowledge_mode().and(self.boundary_off.as_ref()) {
            nextgsim_demo::demo_log!(warn, D447F_KEY, "NKEF handover boundaries are off: {why}");
        }
        loop {
            let received = rx.recv().await;
            self.follow_mode();
            match received {
                Some(TaskMessage::Message(msg)) => match msg {
                    NkefMessage::UpdateKnowledge {
                        entity_type,
                        entity_id,
                        properties,
                    } => {
                        self.handle_update_knowledge(entity_type, entity_id, properties);
                    }
                    NkefMessage::SemanticQuery { query, max_results } => {
                        self.handle_semantic_query(query, max_results);
                    }
                    NkefMessage::RetrieveContext { prompt, max_tokens } => {
                        self.handle_retrieve_context(prompt, max_tokens);
                    }
                    NkefMessage::LiveFact(fact) => self.handle_live_fact(fact),
                    NkefMessage::NrfPoll { facts, at_ms } => self.handle_nrf_poll(facts, at_ms),
                    NkefMessage::Query {
                        question,
                        consumer,
                        reply,
                    } => {
                        let answer = self.handle_query(&question, consumer).await;
                        let _ = reply.send(answer);
                    }
                    NkefMessage::Saw { ue_id, event, seen } => {
                        self.handle_saw(ue_id, event, seen);
                    }
                    NkefMessage::Knowledge { ask, reply } => {
                        let _ = reply.send(self.handle_knowledge(&ask));
                    }
                    NkefMessage::Status { reply } => {
                        let _ = reply.send(self.status_line());
                    }
                },
                Some(TaskMessage::Shutdown) => {
                    info!("NKEF task received shutdown signal");
                    break;
                }
                None => {
                    info!("NKEF task channel closed");
                    break;
                }
            }
        }

        let total_entities: usize = self.entity_count.values().sum();
        info!(
            "NKEF task stopped, {} total entities in knowledge graph",
            total_entities
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nkef::live::KnowledgeModeInTest;
    use crate::tasks::{GnbTaskBase, DEFAULT_CHANNEL_CAPACITY};
    use nextgsim_common::config::GnbConfig;
    use nextgsim_common::Plmn;

    fn test_config() -> GnbConfig {
        GnbConfig {
            nci: 0x000000010,
            gnb_id_length: 32,
            plmn: Plmn::new(1, 1, false),
            tac: 1,
            nssai: vec![],
            amf_configs: vec![],
            link_ip: "127.0.0.1".parse().unwrap(),
            ngap_ip: "127.0.0.1".parse().unwrap(),
            gtp_ip: "127.0.0.1".parse().unwrap(),
            gtp_advertise_ip: None,
            ignore_stream_ids: false,
            upf_addr: None,
            upf_port: 2152,
            pqc_config: nextgsim_common::config::PqcConfig::default(),
            ntn_config: None,
            mbs_enabled: false,
            prose_enabled: false,
            lcs_enabled: false,
            snpn_config: None,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_nkef_task_creation() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let task = NkefTask::new(task_base);
        assert_eq!(task.entity_count.len(), 0);
    }

    #[tokio::test]
    async fn test_nkef_task_update_knowledge() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NkefTask::new(task_base);
        let properties = vec![
            ("name".to_string(), "cell-1".to_string()),
            ("load".to_string(), "0.5".to_string()),
        ];
        task.handle_update_knowledge("cell".to_string(), "1".to_string(), properties);
        assert_eq!(*task.entity_count.get("cell").unwrap(), 1);
    }

    #[tokio::test]
    async fn test_nkef_task_semantic_query() {
        let config = test_config();
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY);

        let mut task = NkefTask::new(task_base);
        task.handle_semantic_query("high load cells".to_string(), 10);
    }

    /// nextgsim#491: without the knowledge demo its commands are refused, its
    /// tee sends nothing, and `nkef-status` is what it was.
    #[tokio::test]
    async fn without_the_knowledge_demo_nothing_of_it_shows() {
        let config = GnbConfig {
            nkef_enabled: true,
            ..test_config()
        };
        let mut wiring = crate::wiring::GnbWiring::new(config, DEFAULT_CHANNEL_CAPACITY);
        let mut sixg = wiring.sixg.take().expect("6G receivers");
        let base = wiring.task_base();
        crate::nkef::live::offer_event(&base, 1, Event::UeCame);
        assert!(sixg.nkef_rx.try_recv().is_err());

        let mut task = NkefTask::new(base);
        for command in [
            "nkef-changes",
            "nkef-at cell-16 --t -1s",
            "nkef-sources",
            "nkef-usage",
            "nkef-boundary",
            "nkef-bins",
            "nkef-retrieve --consumer a --source ran-load --budget 60",
        ] {
            let (word, rest) = command.split_once(' ').unwrap_or((command, ""));
            let ask = crate::nkef::cli::parse(word, rest).unwrap().unwrap();
            assert_eq!(
                task.handle_knowledge(&ask),
                Err("demo d447f-nkef-knowledge is not active".to_string())
            );
        }
        assert_eq!(task.knowledge_status(None), "");
        let status = task.status_line();
        assert_eq!(
            status.split_once(" facts=").map(|(_, rest)| rest),
            Some("0 live_domains=none sba=off"),
            "{status}"
        );
    }

    /// A task in mode `on`, 20 s after its start, a moment so many seconds ago,
    /// and the mode.
    fn task_running_for_20_s() -> (NkefTask, impl Fn(u64) -> Seen, KnowledgeModeInTest) {
        let mode = KnowledgeModeInTest::new("on");
        let (task_base, _app_rx, _ngap_rx, _rrc_rx, _gtp_rx, _rls_rx, _sctp_rx) =
            GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY);
        let mut task = NkefTask::new(task_base);
        let now = std::time::Instant::now();
        let ago = move |s| Seen {
            wall_ms: 1_800_000_000_000 - s * 1_000,
            instant: now - std::time::Duration::from_secs(s),
        };
        task.started = ago(20).instant;
        task.follow_mode();
        (task, ago, mode)
    }

    fn heartbeat(x_m: f64) -> Event {
        Event::Heartbeat {
            sti: 0xAB,
            x_m,
            rsrp_dbm: -70,
        }
    }

    fn a3() -> Event {
        Event::A3Report {
            serving_dbm: -70,
            neighbours: vec![(32, -50)],
        }
    }

    const TO_EAST: Event = Event::HandoverRequired { target_nci: 0x20 };
    const RELEASED: Event = Event::UeLeft {
        successful_handover: true,
    };

    /// The messages may all wait in the inbox: what counts is when the tees saw
    /// what they tell, not when NKEF reads it.
    #[tokio::test]
    async fn the_route_goes_by_when_things_were_seen() {
        let (mut task, ago, _mode) = task_running_for_20_s();
        for (event, s) in [
            (heartbeat(70.0), 6),
            (a3(), 6),
            (TO_EAST, 6),
            (Event::HandoverCommand, 5),
            (RELEASED, 3),
        ] {
            task.handle_saw(1, event, ago(s));
        }
        let told = task.boundaries();
        assert!(
            told.starts_with("NKEF boundary count=1 pending=0 not_derived=0 last_reason=none ")
                && told.contains(" x=70.000 source_nci=0x010 target_nci=0x020 ")
                && told.ends_with(" observed_at=2027-01-15T07:59:57.000Z"),
            "{told}"
        );
        let bins = task.bins(None);
        assert!(
            bins.starts_with("NKEF bins count=1 nci=0x010 rejected=0 tees_dropped=0 ")
                && bins.ends_with(
                    "\nbin sti=00000000000000ab ue=1 x=70.0 mean_dbm=-70.000 min_dbm=-70 \
                     max_dbm=-70 n=1"
                ),
            "{bins}"
        );
        assert_eq!(task.bins(Some(1)), bins);
        assert!(task.bins(Some(2)).starts_with("NKEF bins count=0 "));

        // A position 3 s old at the report is not where the UE reported from.
        let (mut task, ago, _mode) = task_running_for_20_s();
        for (event, s) in [
            (heartbeat(70.0), 9),
            (a3(), 6),
            (TO_EAST, 6),
            (Event::HandoverCommand, 5),
            (RELEASED, 3),
        ] {
            task.handle_saw(1, event, ago(s));
        }
        let told = task.boundaries();
        assert!(
            told.contains(" count=0 pending=0 not_derived=1 last_reason=stale-position "),
            "{told}"
        );
    }

    #[tokio::test]
    async fn a_command_without_a_release_is_given_up() {
        let (mut task, ago, _mode) = task_running_for_20_s();
        task.handle_saw(1, TO_EAST, ago(12));
        task.handle_saw(1, Event::HandoverCommand, ago(9));
        task.follow_mode();
        assert!(task.boundaries().contains(" pending=1 not_derived=0 "));
        task.handle_saw(1, Event::HandoverCommand, ago(11));
        assert!(task.boundaries().contains(" last_reason=replaced "));
        task.follow_mode();
        assert!(task
            .boundaries()
            .contains(" pending=0 not_derived=2 last_reason=no-release "));
    }

    #[tokio::test]
    async fn no_boundary_in_legacy_or_beside_another_handover_demo() {
        let all = || {
            [
                heartbeat(70.0),
                a3(),
                TO_EAST,
                Event::HandoverCommand,
                RELEASED,
            ]
        };
        let (mut task, ago, mode) = task_running_for_20_s();
        mode.switch("legacy");
        task.follow_mode();
        for event in all() {
            task.handle_saw(1, event, ago(3));
        }
        let told = task.boundaries();
        assert!(
            told.contains(" count=0 ")
                && told.contains(" last_reason=rule-off ")
                && told.ends_with(" rule=off"),
            "{told}"
        );
        // The bins are a measurement, not the rule.
        assert!(task.bins(None).contains(" count=1 "));

        let (mut task, ago, _mode) = task_running_for_20_s();
        task.boundary_off = Some("d442s triggers handovers".to_string());
        for event in all() {
            task.handle_saw(1, event, ago(3));
        }
        let told = task.boundaries();
        assert!(
            told.contains(" count=0 pending=0 not_derived=0 ")
                && told.ends_with(" off=\"d442s triggers handovers\""),
            "{told}"
        );
        assert!(task.bins(None).contains(" count=0 "));
        assert!(task.status_line().contains(" boundary=off "));
        let sources = task.sources(None, task.now()).unwrap();
        assert!(sources.contains(" off=\"d442s triggers handovers\" "));
        // Who is there is still known.
        task.handle_saw(4, Event::UeCame, ago(2));
        assert!(task.history.state_now(&task.live, "ue-4").is_some());
    }

    /// nextgsim#488, end to end inside the gNB: the real tee functions feed the
    /// running NKEF task over its channel, `nkef-query` routed through the App
    /// task's `route_nkef_cli` gets one bundle back on a oneshot (an App task
    /// whose base lacks the 6G handles answers "NKEF task not running"), the
    /// external consumer gets congestion only, and a runtime switch to `baseline` answers with nothing live (a bogus mode is refused
    /// and leaves `on` in place).
    ///
    /// REVERT-VERIFIED: with `offer_cell_load` / `offer_ng_setup` returning
    /// early the header loses `ran` / `n2`; with the external projection
    /// replaced by the internal bundle the leak assertions fail; with
    /// `route_nkef_cli` seeing no 6G handles (the `sixg: None` the
    /// 447-spawn-order arm gives the App task), the first ask fails. That arm
    /// itself is in `GnbWiring::spawn`, which this test does not run: it stays a
    /// live-run arm, and the `sixg: None` answer here is what that arm produces.
    #[cfg(feature = "nkef-sba")]
    #[tokio::test]
    async fn the_tees_feed_one_bundle_per_question() {
        use crate::demo::D447A_KEY;
        use crate::nkef::live;
        use nextgsim_ngap::procedures::{Guami, NgSetupResponseData, ServedGuamiItem};
        use nextgsim_nkef::live::Consumer;

        let _lock = crate::demo::D447A_TEST_LOCK.lock().await;
        let rt = demo_on();

        let config = GnbConfig {
            nkef_enabled: true,
            ..test_config()
        };
        let mut wiring = crate::wiring::GnbWiring::new(config, DEFAULT_CHANNEL_CAPACITY);
        let sixg = wiring.sixg.take().expect("6G receivers");
        let base = wiring.task_base();
        let mut task = NkefTask::new(base.clone());
        let handle = tokio::spawn(async move { task.run(sixg.nkef_rx).await });

        live::offer_cell_load(&base, 1, Some(0.001));
        live::offer_ue_radio(&base, 1, -80);
        live::offer_ng_setup(
            &base,
            0,
            &NgSetupResponseData {
                amf_name: "nextgcore-amf".to_string(),
                served_guami_list: vec![ServedGuamiItem {
                    guami: Guami {
                        plmn_identity: Plmn::new(1, 1, false).encode(),
                        amf_region_id: 2,
                        amf_set_id: 0x155,
                        amf_pointer: 0x2a,
                    },
                    backup_amf_name: None,
                }],
                relative_amf_capacity: 255,
                plmn_support_list: vec![],
            },
        );
        live::offer_ue_n2(&base, 1, 0, 7);

        let nkef = base.sixg.as_ref().expect("handles").nkef_tx.clone();
        // Every question goes the way `nr-cli` sends it: through the App task's
        // own `route_nkef_cli`, on the App task's clone of the base (review m5).
        let app = crate::app::AppTask::new_without_cli(base.clone());
        let ask = |consumer| {
            let command = match consumer {
                Consumer::Internal => {
                    "nkef-query is my route congested and which core functions serve me?"
                }
                Consumer::External => {
                    "nkef-query --as external is my route congested and which core functions serve me?"
                }
            };
            let app = &app;
            async move {
                app.route_nkef_cli(command)
                    .await
                    .expect("an nkef command")
                    .expect("a bundle")
            }
        };
        // An App task whose base holds no 6G handles (the 447-spawn-order arm)
        // gets no bundle at all.
        let mut bare = base.clone();
        bare.sixg = None;
        let refused = crate::app::AppTask::new_without_cli(bare)
            .route_nkef_cli("nkef-query is my route congested?")
            .await;
        assert!(
            matches!(&refused, Some(Err(e)) if e.starts_with("NKEF task not running")),
            "{refused:?}"
        );
        let internal = ask(Consumer::Internal).await;
        let header = internal.lines().next().unwrap();
        assert!(
            header.starts_with("NKEF bundle consumer=internal domains=ran,n2 ")
                && header.contains(" path=ue>cell>gnb>amf "),
            "{internal}"
        );
        assert!(internal.contains("guami=001-01-02556a"), "{internal}");
        let external = ask(Consumer::External).await;
        assert!(
            external.starts_with("NKEF bundle consumer=external areas=1")
                && external.contains("area-1 congestion=Low"),
            "{external}"
        );
        for leak in [
            "imsi-", "ncgi", "nrCellId", "tac", "nci", "ngap_id", "172.23.", "guami",
        ] {
            assert!(!external.contains(leak), "{leak} leaked: {external}");
        }

        assert!(rt.set_mode(D447A_KEY, "bogus", "test").is_err());
        assert_eq!(rt.mode(D447A_KEY).as_deref(), Some("on"));
        rt.set_mode(D447A_KEY, "baseline", "test")
            .expect("baseline");
        let baseline = ask(Consumer::Internal).await;
        rt.set_mode(D447A_KEY, "on", "test").expect("back on");
        assert!(
            baseline.starts_with("NKEF bundle consumer=internal domains=none "),
            "{baseline}"
        );

        nkef.shutdown().await.ok();
        handle.await.unwrap();
    }

    /// Install d447a-nkef-live in mode `on` (once per process) and return it.
    #[cfg(feature = "nkef-sba")]
    fn demo_on() -> &'static nextgsim_demo::DemoRuntime {
        let _ = crate::demo::init(
            "demo:\n  enabled: true\n  d447a-nkef-live:\n    enabled: true\n    mode: \"on\"\n",
            &nextgsim_common::config::GnbConfig::default(),
        );
        let rt = nextgsim_demo::installed().expect("installed");
        assert_eq!(rt.mode(crate::demo::D447A_KEY).as_deref(), Some("on"));
        rt
    }

    #[cfg(feature = "nkef-sba")]
    fn nf(id: &str, ty: &str) -> nextgsim_nkef::live::Fact {
        use nextgsim_nkef::live::{Domain, Fact, FactKind};
        Fact::new(
            Domain::Sba,
            FactKind::NfInstance,
            "nrf",
            format!("nf-{id}"),
            now_ms(),
        )
        .with("nfInstanceId", id)
        .with("nfType", ty)
        .with("nfStatus", "REGISTERED")
    }

    /// nextgsim#488 review M1: the running task expires an NF the NRF poll no
    /// longer returns (with an RFC 3339 `expired_at`), keeps it, and makes it live
    /// again when a later poll returns it.
    ///
    /// REVERT-VERIFIED: emptying the `expire_missing` loop in `handle_nrf_poll`
    /// fails the second assertion.
    #[cfg(feature = "nkef-sba")]
    #[tokio::test]
    async fn an_nrf_poll_that_drops_an_nf_expires_its_fact() {
        use nextgsim_nkef::live::Consumer;
        let _lock = crate::demo::D447A_TEST_LOCK.lock().await;
        demo_on();
        let mut task = NkefTask::new(GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY).0);
        let bsf_line = |text: &str| {
            text.lines()
                .find(|l| l.contains("nfType=BSF"))
                .unwrap_or_else(|| panic!("no BSF fact: {text}"))
                .to_string()
        };
        task.handle_nrf_poll(vec![nf("amf-1", "AMF"), nf("bsf-1", "BSF")], now_ms());
        let before = task.handle_query("bsf", Consumer::Internal).await.unwrap();
        assert!(!bsf_line(&before).contains("expired_at"), "{before}");
        task.handle_nrf_poll(vec![nf("amf-1", "AMF")], now_ms());
        let after = task.handle_query("bsf", Consumer::Internal).await.unwrap();
        let line = bsf_line(&after);
        assert!(
            line.contains("expired_at=20") && line.ends_with('Z'),
            "the dropped BSF expires: {after}"
        );
        assert!(!after
            .lines()
            .find(|l| l.contains("nfType=AMF"))
            .unwrap()
            .contains("expired_at"));
        task.handle_nrf_poll(vec![nf("amf-1", "AMF"), nf("bsf-1", "BSF")], now_ms());
        let back = task.handle_query("bsf", Consumer::Internal).await.unwrap();
        assert!(
            !bsf_line(&back).contains("expired_at"),
            "back is live again: {back}"
        );
    }

    /// A fake h2c amfd: answers a subscribe with 201, a Location and `answer`, a
    /// DELETE with 204, and records (method, path, body) of every request.
    #[cfg(feature = "nkef-sba")]
    async fn fake_amfd(
        answer: serde_json::Value,
    ) -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<(String, String, String)>>>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let seen = seen2.clone();
                let answer = answer.clone();
                tokio::spawn(async move {
                    let Ok(mut conn) = h2::server::handshake(sock).await else {
                        return;
                    };
                    while let Some(Ok((req, mut respond))) = conn.accept().await {
                        // Each request on its own task: the connection is only
                        // driven while `accept` is polled.
                        let seen = seen.clone();
                        let answer = answer.clone();
                        tokio::spawn(async move {
                            let (parts, mut body) = req.into_parts();
                            let mut buf = Vec::new();
                            while let Some(Ok(chunk)) = body.data().await {
                                let _ = body.flow_control().release_capacity(chunk.len());
                                buf.extend_from_slice(&chunk);
                            }
                            let method = parts.method.to_string();
                            seen.lock().unwrap().push((
                                method.clone(),
                                parts.uri.path().to_string(),
                                String::from_utf8_lossy(&buf).into_owned(),
                            ));
                            let (status, out) = if method == "POST" {
                                (201, serde_json::to_vec(&answer).unwrap())
                            } else {
                                (204, Vec::new())
                            };
                            let resp = http::Response::builder()
                                .status(status)
                                .header("content-type", "application/json")
                                .header("location", "/namf-evts/v1/subscriptions/488")
                                .body(())
                                .unwrap();
                            let empty = out.is_empty();
                            let Ok(mut stream) = respond.send_response(resp, empty) else {
                                return;
                            };
                            if !empty {
                                let _ = stream.send_data(bytes::Bytes::from(out), true);
                            }
                        });
                    }
                });
            }
        });
        (format!("http://{addr}"), seen)
    }

    #[cfg(feature = "nkef-sba")]
    fn report_list(with_timestamp: bool) -> serde_json::Value {
        let mut nr = serde_json::json!({
            "tai": { "plmnId": { "mcc": "999", "mnc": "70" }, "tac": "000001" },
            "ncgi": { "plmnId": { "mcc": "999", "mnc": "70" }, "nrCellId": "000000010" }
        });
        if with_timestamp {
            nr["ueLocationTimestamp"] =
                serde_json::json!(nextgsim_nkef::live::rfc3339_ms(now_ms() + 1_000));
        }
        serde_json::json!({ "subscriptionId": "488", "reportList": [
            { "type": "LOCATION_REPORT", "location": { "nrLocation": nr } },
            { "type": "CONNECTIVITY_STATE_REPORT",
              "cmInfoList": [{ "cmState": "CONNECTED", "accessType": "3GPP_ACCESS" }] }
        ]})
    }

    /// nextgsim#488 review M2: a query refreshes the AMF's reports through the
    /// real SBA client against an h2c amfd: one POST asking immediate reports
    /// for both events at the closed notify URI, then a DELETE of the Location,
    /// and the bundle reads them (`sba`, `consistent=true`, `cm=CONNECTED`,
    /// `stale=false`). Without a `ueLocationTimestamp` consistency is
    /// `unknown`; without an `amf_sbi_uri` there is no `sba` at all.
    ///
    /// REVERT-VERIFIED: replacing `sba.amf_reports()` in `handle_query` with an
    /// empty list fails the header assertion.
    #[cfg(feature = "nkef-sba")]
    #[tokio::test]
    async fn a_query_reads_the_amfs_immediate_reports_and_unsubscribes() {
        use nextgsim_nkef::live::Consumer;
        let _lock = crate::demo::D447A_TEST_LOCK.lock().await;
        demo_on();
        for with_ts in [true, false] {
            let (uri, seen) = fake_amfd(report_list(with_ts)).await;
            let mut config = test_config();
            config.nkef_live.amf_sbi_uri = Some(uri);
            config.nkef_live.supi = Some("imsi-999700000000001".into());
            let mut task = NkefTask::new(GnbTaskBase::new(config, DEFAULT_CHANNEL_CAPACITY).0);
            let text = task
                .handle_query("route", Consumer::Internal)
                .await
                .unwrap();
            let header = text.lines().next().unwrap();
            if with_ts {
                assert!(
                    header
                        .starts_with("NKEF bundle consumer=internal domains=sba consistent=true ")
                        && header.contains(" cm=CONNECTED stale=false "),
                    "{text}"
                );
            } else {
                assert!(header.contains(" consistent=unknown "), "{text}");
            }
            let seen = seen.lock().unwrap().clone();
            assert_eq!(seen.len(), 2, "{seen:?}");
            assert_eq!(
                (seen[0].0.as_str(), seen[0].1.as_str()),
                ("POST", "/namf-evts/v1/subscriptions")
            );
            let body: serde_json::Value = serde_json::from_str(&seen[0].2).unwrap();
            let sub = &body["subscription"];
            assert_eq!(sub["eventNotifyUri"], crate::nkef::sba::CLOSED_NOTIFY_URI);
            let events = sub["eventList"].as_array().unwrap();
            assert_eq!(events.len(), 2);
            assert!(events.iter().all(|e| e["immediateFlag"] == true), "{body}");
            assert_eq!(
                (seen[1].0.as_str(), seen[1].1.as_str()),
                ("DELETE", "/namf-evts/v1/subscriptions/488")
            );
        }
        // No AMF URI: no SBA client, no sba domain.
        let mut task = NkefTask::new(GnbTaskBase::new(test_config(), DEFAULT_CHANNEL_CAPACITY).0);
        let text = task
            .handle_query("route", Consumer::Internal)
            .await
            .unwrap();
        assert!(
            text.starts_with("NKEF bundle consumer=internal domains=none "),
            "{text}"
        );
    }
}
