# The AI and 6G Simulation Stack

nextgsim ships eight "AI-native 6G" crates — `nextgsim-ai`, `nextgsim-fl`,
`nextgsim-isac`, `nextgsim-semantic`, `nextgsim-she`, `nextgsim-nwdaf`,
`nextgsim-nkef`, `nextgsim-agent` — plus a set of UE- and gNB-side Rel-17/18
prototype modules (ambient IoT, ProSe/sidelink, UAV, ranging, MINT, energy
saving, MBS, NTN). This chapter is a deep dive into what those crates and modules
*actually do when the code runs*, as opposed to what the acronyms suggest. It is
the honesty-critical chapter of this book: the landing page and feature matrix
already carry per-row honesty badges, and everything here is at least as blunt.

The short version, which the rest of the chapter substantiates against source:
**"AI-native 6G" in nextgsim means a set of research-prototype network functions
that are compiled into the binaries but are switched OFF by default and are not
exercised by the validated end-to-end (E2E) path.** The one genuinely
operational piece of ML infrastructure is an ONNX Runtime inference wrapper
(`nextgsim-ai`), and **no trained `.onnx` model ships with the repository**: the
one `.onnx` file in the tree is the D440B reference graph, a fixed
constant-velocity step that a script writes and no training produced (see
[Models used by the demos](#models-used-by-the-demos)). So even when a 6G task
is enabled it typically runs a non-neural fallback (mean-pooling, linear
extrapolation, TF-IDF, a kNN surrogate).

> **Honesty note:** These AI/6G modules are validated by **per-crate unit
> tests**, **channel- and wiring-level integration tests**
> (`tests/src/sixg_task_integration.rs`, `tests/src/sixg_live_wiring.rs`) and,
> for the opt-in demos only, docker check scripts against NextGCore
> (`scripts/demo/*-check.sh`); they are **not** third-party certified
> and **not** conformance-tested. The project's headline validation — the matched
> simulator driving its own gNB/UE against the NextGCore 5G core over N2
> (NGAP/SCTP) and N3 (GTP-U), with the **UE→UPF GTP-U data plane verified**
> (84/84 docker E2E green as of 2026-07-02) — runs with **every 6G/AI feature
> flag off** (see `config/gnb.yaml`, `config/ue.yaml`,
> `docker/exit-gate/gnb.yaml`), so none of the crates below participate in that
> result. All 6G features are **non-normative research prototypes**: there is no
> frozen 3GPP Rel-20 / 6G Stage-3 wire specification to conform to. 3GPP TS/TR
> numbers appear below only where they are cited in this repo's own source
> comments, phrased "per code comments".

## How these crates are wired into the binaries

Understanding the honesty story requires understanding three independent gates,
all of which default to "off":

1. **Compile gate.** In `nextgsim-ue/Cargo.toml` (lines 129-135) **seven**
   client crates (`nextgsim-she`, `-nwdaf`, `-nkef`, `-isac`, `-agent`, `-fl`,
   `-semantic`) are declared `optional = true`, and `default = []` enables none of
   them. The `6g` feature enables five at once (`-she`, `-nwdaf`, `-isac`, `-fl`,
   `-semantic`), and some demo features enable one each (`demo-d444a-ambr-adapt`,
   `demo-d445a-fl-t8`, `demo-d443a-edge-budget`). So a normal `cargo build`/`nr-ue`
   binary does not contain them at all — every UE-side 6G task type is behind
   `#[cfg(feature = "nextgsim-…")]` in `nextgsim-ue/src/tasks.rs`. Only **five** of
   the seven (`-she`, `-nwdaf`, `-isac`, `-fl`, `-semantic`) actually gate UE task
   types (`tasks.rs` lines 96-139 etc.); `-nkef` and `-agent` are declared
   optional but are not consumed by any UE task type. On the gNB
   side (`nextgsim-gnb/Cargo.toml`, lines 143-147) five crates (`-she`, `-nwdaf`,
   `-nkef`, `-isac`, `-agent`) are optional too: the gNB's `6g` feature enables all
   five, and demo features enable all or some of them (for example
   `demo-d446a-agent-conflict`, `model-registry`, `nkef-sba`). A default gNB
   build contains none of them.

2. **Spawn gate (config flag).** Even when compiled, a 6G task loop is only
   `tokio::spawn`-ed if its config flag is set. On the gNB,
   `nextgsim-gnb/src/wiring.rs` (`any_6g_enabled`) checks `she_enabled`,
   `nwdaf_enabled`, `nkef_enabled`, `isac_enabled`, `agent_enabled`, each with
   `cfg!(feature = …)` for its crate, and only then calls `init_6g_tasks`; each task is
   further guarded by its own flag. On the UE, `nextgsim-ue/src/wiring.rs`
   (`any_6g_enabled`) does the same with `cfg!(feature = …) && *_enabled`. Every one
   of these flags defaults to `false` in `nextgsim-common/src/config.rs`
   (gNB: lines ~589-650; UE `UeConfig`: lines ~2849-2861) and is written `false`
   in the default YAML (`config/gnb.yaml`, `config/ue.yaml`,
   `docker/exit-gate/gnb.yaml`); only the opt-in demo configs under
   `config/demo-*/` set some of them `true`.

3. **Drive gate (a message actually arrives).** A spawned task is an idle
   actor until something sends it a message. The gNB's send-sites into these
   tasks (verified by grep) are: the RRC task routes UE-originated 6G RRC
   messages to SHE/ISAC/NKEF (`nextgsim-gnb/src/rrc/task.rs`, `route_6g_ai_ml` /
   `route_6g_isac` / `route_6g_semantic`); the ISAC task forwards a fused
   position to NWDAF (`nextgsim-gnb/src/isac/task.rs`); the RLS task, with no UE
   6G feature needed, gives NWDAF each UE's heartbeat measurement and the cell
   load, and gives the Agent a cell observation on the same tick, whenever the
   6G tasks exist (`nextgsim-gnb/src/rls/task.rs`, `forward_measurement_to_nwdaf`,
   `report_cell_load_to_nwdaf`); the App task relays `nr-cli` NKEF and NWDAF
   commands; and each demo adds its own while it is active (D440A's NGAP
   recommendation request, D441D's served-UE report, D446A's agent reports,
   D447A's NKEF live facts). The 6G RRC messages only exist if a UE with the
   (off-by-default) 6G features emits them, and a default build compiles none
   of these tasks.

```
              compile gate            spawn gate              drive gate
 6G crate     cargo feature   →   config *_enabled   →   a message arrives
 (optional,       OFF             (false in YAML)          (none on E2E path)
  no default)                                                     │
                                                                  ▼
                                                        task actor does work
```

Net effect: the AI/6G stack is **opt-in plumbing**. It is well-structured,
unit-tested Rust, but on the standard registration + PDU-session + GTP-U ping
path it is dormant.

## What is real vs prototype

Depth is graded **full** (operational, does real work), **partial** (real
structure with a documented simplification on the operational path), or
**illustrative stub** (exists to demonstrate a shape/flow; the "smart" part is a
placeholder). "Drives a live path?" is answered for a *default* build/run.

| Component | Crate / module | Depth | Drives a live path? | Validation |
|---|---|---|---|---|
| ONNX inference engine | `nextgsim-ai` (`inference.rs` `OnnxEngine`) | full (as a wrapper) | Only if a task is enabled *and* a model is loaded; **no trained model ships** (the D440B reference graph is the only `.onnx`) | unit tests |
| AI/ML NR air-interface models | `nextgsim-ai/src/nr_models.rs` | illustrative stub (lifecycle mgmt only) | No — library types, not wired to PHY | unit tests |
| Federated learning | `nextgsim-fl` (library + the `nr-fl-server` AF), UE `fl_participant/`; no gNB task since nextgsim#480 | partial (FedAvg/FedProx/Byzantine/DP real) | No — off by default | unit tests + integration test |
| — "SecAgg" secure aggregation | `nextgsim-fl` `AggregationAlgorithm::MaskedSumDemo` | **illustrative stub** (masking demo, NOT Bonawitz) | No | unit tests |
| Semantic codec | `nextgsim-semantic` + UE `semantic_codec/` | illustrative stub (mean-pool / nearest-neighbour) | No — UE crate optional+off | unit tests (incl. honesty guard) |
| ISAC (sensing) | `nextgsim-isac` + gNB `isac/task.rs`, UE `isac_sensor/` | partial (fusion core) / stub (ML, SaaS) | No — off by default | unit tests + integration test |
| NWDAF analytics | `nextgsim-nwdaf` + gNB `nwdaf/task.rs`, UE `nwdaf_reporter/` | partial (least-squares extrapolation; opt-in demos add a constant-turn Kalman baseline and the untrained ONNX constant-velocity graph) | No — off by default | unit tests + integration test |
| NKEF knowledge exposure | `nextgsim-nkef` + gNB `nkef/task.rs` | partial (TF-IDF) / stub (neural embed, LLM) | No — off by default | unit tests |
| AI agent framework | `nextgsim-agent` + gNB `agent/task.rs` | partial (real intent executors; no LLM; RL library unwired) | No — off by default | unit tests + integration test |
| Service Hosting Env (SHE) | `nextgsim-she` + gNB `she/task.rs`, UE `she_client/` | partial (placement scheduler, no orchestration) | No — off by default | unit tests |
| UE ambient IoT | `nextgsim-ue/src/ambient_iot/` | illustrative stub (fleet + energy model) | No — sim-internal | unit tests |
| UE ProSe / sidelink | `nextgsim-ue/src/sidelink/` | partial (real PC5-S messages and SRAP over an in-process medium; no PC5 radio) | No — `sidelink` feature and `prose_enabled` | unit tests + `sidelink_pc5_e2e` |
| UE ranging | `nextgsim-ue/src/ranging/` | partial (range from configured geometry, reported to the LMF as SL-RTT over SLPP, TS 38.355) | No — `sidelink` feature and `ranging_config.enabled` | unit tests + `ranging_report_e2e` |
| UE MINT / UAV | `nextgsim-ue/src/mint/`, `src/uav.rs` | integrated with NextGCore (see note below) | Task spawned but idle by default | unit tests + nextgcore feature E2E |
| gNB energy saving | `nextgsim-gnb/src/energy/` | prototype (cell sleep model) | No — `energy_saving_enabled=false` | unit tests |
| gNB MBS (NGAP) | `nextgsim-gnb/src/mbs_ngap.rs` | partial (Rel-17 MBS session procedures decoded and answered) | Yes — when the AMF sends MBS procedures | unit tests |
| NTN serving cell (gNB/RRC) | `nextgsim-gnb/src/rrc/system_info.rs` (SIB19), UE timing advance | partial (real SIB19 UPER; one serving cell) | No — only with `ntn_config` | unit tests + `ntn_sib19_timing_e2e` |
| NTN helpers (gNB) | `nextgsim-gnb/src/rrc/ntn_gnb.rs` | prototype (simplified beam/distance maths) | No | unit tests |

A note on scope: several Rel-17/18 features that *look* adjacent — **RedCap,
SNPN, MINT, UAV, XR** — are a **different maturity tier**. Those carry real NAS
IEs and are integrated end-to-end with NextGCore (documented in
[Configuration](../configuration.md#rel-1718-feature-configuration-ue)); they are
not part of the "AI-native 6G" research stack this chapter covers. The `mint`,
`uav`, and `sidelink` *UE modules* below are the sim-internal driver/context code
behind some of those features.

## Component deep-dives

### nextgsim-ai — the only operational ML backend

`nextgsim-ai` is the shared inference substrate. Its crate doc
(`nextgsim-ai/src/lib.rs`) states plainly that **`OnnxEngine` (ONNX Runtime) is
the "only operational inference backend"**. `inference.rs` binds the real `ort`
crate (`ort::session::Session`, `session.run(ort::inputs![…])`) with selectable
execution providers (CPU/CUDA/CoreML/DirectML/TensorRT) via `config.rs`
`ExecutionProvider`. `tensor.rs` (`TensorData`) and `metrics.rs` round it out.

The load-bearing caveat: **no trained model ships with the repository**. The
one committed `.onnx`, the D440B reference graph (`tools/d440b-model/`), is
written by a script and is a fixed constant-velocity step, not a trained model.
(The crate doc still says no `.onnx` ships at all; that comment is out of date,
NextgCoreLab/nextgsim#617.) So the engine works, but every downstream crate
that "would use a model in production" falls back to a non-neural path when
none is loaded. `nr_models.rs` (cited "per code comments" to TR 38.843 AI/ML for the NR
air interface — CSI prediction, beam management, ML positioning) is a
model-lifecycle bookkeeping module (`NrModelDomain`), not something wired to a
physical layer; nextgsim has no PHY, so these are types without a live consumer.

Depth: **full** as an inference wrapper; the surrounding "AI air interface" is
lifecycle scaffolding.

### nextgsim-fl — federated learning, and the "SecAgg" that isn't

This is the most built-out AI crate (`nextgsim-fl/src/lib.rs` is ~3.8k lines).
The genuinely real parts:

- **FedAvg** (`FederatedAggregator::fedavg_aggregate`) — sample-weighted average.
- **FedProx** (`fedprox_aggregate`) — FedAvg plus a proximal correction toward
  the global model.
- **Byzantine-robust rules** — `krum_aggregate`, `multi_krum_aggregate`,
  `trimmed_mean_aggregate`, `median_aggregate`.
- **Differential privacy** — real Gaussian mechanism via Box-Muller
  (`sample_gaussian`), L2 clip-then-noise (`apply_dp_with_rng`), a
  basic-composition budget tracker (`PrivacyBudgetTracker`) that actually
  **enforces** the ε budget (`start_round` refuses to run once
  `would_exceed_after_next_round`), and a **Rényi-DP moments accountant**
  (`privacy_tracker_renyi`) that records the tighter ε but is not consulted by
  `start_round`.
- **Async FL** with staleness weighting (`AsyncFederatedAggregator`), gradient
  compression (`topk_compress`), and hierarchical tiers (`FLTier`).

The honesty flashpoint is **secure aggregation**. The enum variant is named
`AggregationAlgorithm::MaskedSumDemo`, and both its doc comment and a dedicated
module banner spell out that it is **NOT the Bonawitz et al. 2017 protocol and
provides zero privacy against the aggregator**. Why: `register_participant` mints
each participant's x25519 keypair *on the server*, and `secagg_aggregate_internal`
applies the pairwise masks server-side over plaintext gradients the server
already received. The masks themselves are derived by `demo_mask_from_secret`
using **`splitmix64`, a non-cryptographic PRG** — the comment says so — so even
the mask has no cryptographic strength. It exists only to demonstrate that
antisymmetric pairwise masks cancel in the sum. In other words, an earlier audit's
"SecAgg falls through to FedAvg" is now stale: there *is* real pairwise-masking
code, but it is deliberately labelled a demo, not secure aggregation.

Standards positioning is in the crate doc: aligned "per code comments" with the
FL concepts of TR 23.700-80 and the AI/ML training-management model of TS 28.105
§6.2b.2.15, whose NOTE 2 places FL algorithms / DP / secure-aggregation *outside*
the scope of standardization. The `mns_adapter` module is explicitly "**conceptual
alignment only.** These are plain serde structs, NOT a conformant YANG/JSON MnS
schema".

The gNB has no FL task: its `FlAggregatorTask` (a hard-coded `FedAvg, 2` with
`loss: 0.0` and no producer) was removed in nextgsim#480. Federated learning is an
application-layer AF on the N6 side (TS 23.501 §5.46: AI/ML logic "is out of
scope of 3GPP"), not a RAN function. The UE `FlParticipantTask` is **off by
default**.

Depth: **partial-to-full** research engine; the "SecAgg" is an **illustrative
stub** by design.

### nextgsim-semantic — mean-pooling wearing a neural-codec label

The operational path is stated in the first line of
`nextgsim-semantic/src/codec.rs`: "operational path is mean-pooling encoder +
nearest-neighbor decoder." `NeuralEncoder::encode` calls the ONNX model *only* if
`load_model` was called; otherwise it runs `encode_fallback` (stride-based
**mean-pooling** with variance-derived importance weights) and emits a one-time
`warn!` via `warn_fallback_once` ("semantic codec output is degraded (not
neural)"). `NeuralDecoder::decode_fallback` is **nearest-neighbour upsampling**
(repeat each value `stride` times). Because no model ships, this is always the
path. There is even a self-guarding unit test
(`honesty_mean_pooling_fallback_label_present`) that fails if the "mean-pooling
fallback" label is ever removed from the source.

The crate doc (`nextgsim-semantic/src/lib.rs`) is careful about provenance:
"per code comments", TR 22.870 §9.13 names semantic communication only inside a
use-case description, which the D444A `rate_adapt` module uses as framing only
(§9.13 is downlink, the demo is uplink); the crate also prototypes at concept
level the AI-service use cases of TR 22.870 §6.24 (distributed AI computing) and
§6.25 (AI/ML training/inference), and TR 22.870 is a Stage-1 study with no
Stage-3 wire spec.
Modules like `jscc.rs`, `rate_distortion.rs`, `knowledge.rs`, and `goal.rs` are
concept prototypes in the same spirit.

The UE `SemanticCodecTask` (`nextgsim-ue/src/semantic_codec/`) is behind the
optional `nextgsim-semantic` feature *and* `semantic_comm_enabled`, both off.
Note a routing subtlety: when a UE does emit a "semantic" RRC message, the gNB has
no semantic crate; `route_6g_semantic` records **metadata only** (source and
`data_len`) into NKEF's knowledge graph — it does not decode a payload.

Depth: **illustrative stub**.

### nextgsim-isac — a research fusion core with stubbed ML

`nextgsim-isac/src/lib.rs` opens with an unusually candid scope note: it models
ISAC concepts from TR 22.837, "a Stage-1 feasibility study — no normative
procedures/encodings exist; the TR foreword states it 'shall not be
implemented'", and is therefore "a research prototype, NOT a conformance
implementation." It then separates real from stub:

- **Research-faithful:** the fusion/positioning/tracking core — trilateration,
  an EKF, Bayesian fusion (`lib.rs`: `trilaterate`, `ExtendedKalmanFilter`, the
  multi-sensor fusion section), and an OFDM-radar signal model (`waveform.rs`).
- **Illustrative stubs:** the Sensing-as-a-Service exposure API (`saas.rs`), the SHE workload
  integration, and — importantly — the **ML positioning**. In
  `ml_sensing.rs`, the `MlModelType` neural variants (`DeepPositioning`,
  `TrajectoryLstm`, `TransformerTracking`, `FingerprintCnn`) are labelled
  placeholders: "Inference today is always a **kNN surrogate** over the training
  cache regardless of the selected variant", and `MlPositioningResult::actual_algorithm`
  reports what really ran.
- **Out of scope:** authorization/consent is a default-allow research stub
  (`saas::SensingPolicy`); charging and on-the-wire sensing security are not
  modelled.

Live wiring exists but is dormant by default: the gNB `IsacTask`
(`nextgsim-gnb/src/isac/task.rs`) receives `SensingData`, and on producing a fused
position forwards it to NWDAF as `NwdafMessage::UeMeasurement` — this is the
one AI→AI cross-task edge in the codebase. The UE `IsacSensorTask` feeds it, both
gated off. Exercised by `test_isac_task_sensing_data_recorded_via_channel`.

Depth: **partial** (fusion) / **illustrative stub** (ML, SaaS).

### nextgsim-nwdaf — analytics with linear extrapolation, not ML

`nextgsim-nwdaf` presents a four-layer analytics structure per TS 23.288 "per
code comments" (data collection → real-time z-score anomaly → predictive →
prescriptive → closed-loop), with MTLF/AnLF split (`mtlf.rs`, `anlf.rs`),
analytics IDs (`analytics_id.rs`), event exposure, DCCF, and federation modules.
That is a lot more surface than the acronym-existence level.

The operational reality is in `predictor.rs`: with no model loaded,
`OnnxPredictor` runs least-squares linear extrapolation
(`least_squares_trajectory`) — "it fits a line through the recent position/time
samples, projects forward, and reports the fit's R² as its confidence" — and
reports `PredictionMethod::LinearExtrapolation`. It wraps the `nextgsim-ai`
engine and runs a model only when `nwdaf_model_path` is set, reporting
`PredictionMethod::OnnxModel`. No trained model ships: the one the opt-in D440B
demo points it at is the committed constant-velocity graph. So
**constant-velocity linear extrapolation is what executes** either way. (The
header's "the simulator ships no ONNX model" is out of date,
NextgCoreLab/nextgsim#617.)

The gNB `NwdafTask` (`nextgsim-gnb/src/nwdaf/task.rs`) can emit a handover
recommendation back to RRC (`NwdafHandoverRecommendation`); the UE
`NwdafReporterTask` reports measurements. Both off by default; exercised by
`test_nwdaf_to_rrc_handover_recommendation_arrives` and
`test_nwdaf_task_predict_trajectory_via_channel`.

Depth: **partial** — real service structure, non-ML predictor.

### nextgsim-nkef — TF-IDF and a hash-mock, not an LLM

`nextgsim-nkef` is the "network knowledge exposure" prototype: a knowledge graph
(`storage.rs`, `ontology.rs`), keyword/vector query (`query.rs`, `vector.rs`),
RAG context assembly (`rag.rs`), and access control (`access.rs`). Its embeddings
are honest about themselves in `embedder.rs`: the **operational** embedder is
`TextEmbedder`, computing **TF-IDF** vectors (no external model). The
`OnnxEmbedder`, with no model loaded (the default), falls back to that TF-IDF
embedder. Its `load_model` ignores the path and loads nothing, and an embedder
marked loaded runs `mock_neural_embedding`, a deterministic hash-based mock, not
a neural network. There is no neural embedding path (some comments in
`embedder.rs` say otherwise: NextgCoreLab/nextgsim#617). There is **no LLM
connection** anywhere.

The gNB `NkefTask` (`nextgsim-gnb/src/nkef/task.rs`) is off by default and is the
sink for the gNB's "semantic" RRC routing (metadata only, as noted above). It
also answers `nr-cli nkef-query` and `nkef-status`, and under the opt-in D447A
demo (`nkef-sba`) it takes live RLS and N2 facts and polls the NRF and amfd
over SBA.

Depth: **partial** (TF-IDF) / **illustrative stub** (neural embedding, LLM/RAG).

### nextgsim-agent — real intent executors, no LLM/RL

Here an earlier audit finding is genuinely out of date. The gap analysis said
"all intents return success without actual execution (placeholder)". The current
`nextgsim-agent/src/execution.rs` header states it "perform[s] **real computation
for each intent type instead of returning placeholder successes**", via an
`IntentExecutor` trait returning a rich `IntentExecutionResult`
(`IntentStatus::{Success, PartialSuccess, Failed, Blocked}`, `affected_resources`,
timing). The crate also has `conflict.rs` (multi-agent conflict resolution),
`safety.rs` (guardrails), `audit.rs` (audit trail), `learning.rs`,
`coordination.rs`, and `nwdaf_bridge.rs` / `nkef_bridge.rs`. Authentication is
OAuth 2.0-style tokens (`lib.rs`). What is still **not** there: any LLM-based
intent understanding or an A2A/MCP protocol. `learning.rs` has a tabular
Q-learning/SARSA `RLAgent` (its DQN variant is a placeholder) that nothing
outside the crate uses.

The gNB `AgentTask` (`nextgsim-gnb/src/agent/task.rs`) is off by default;
exercised by `test_agent_register_then_submit_intent`.

Depth: **partial** — real deterministic executors; no LLM layer, and the RL
code is not wired in.

### nextgsim-she — a placement scheduler, not an orchestrator

`nextgsim-she/src/lib.rs` calls itself "a **research model** for distributed
AI/ML compute placement, inspired by the tiered-edge concepts of TS 23.558
(EDGEAPP); it does **not** implement TS 23.558." It provides a three-tier
(LocalEdge <10 ms / RegionalEdge <20 ms / CoreCloud) placement `scheduler.rs`
with policies (ClosestToEdge / MostAvailable / LowestUtilization / PreferredFirst /
EnergyAware), resource capacity
tracking (`resource.rs`), workload lifecycle (`workload.rs`), plus `autoscale.rs`,
`sla.rs`, and `security.rs`. Tier latencies are configured constants, not
measured; there is no real container/VM orchestration. The crate's own
`nextgsim_she::SheTask` can load ONNX models per tier through `nextgsim-ai`, but
no binary spawns it: the gNB runs its own `SheTask`
(`nextgsim-gnb/src/she/task.rs`), which only places workloads and logs inference
requests.

Depth: **partial** — real scheduling logic, simulated infrastructure.

### UE- and gNB-side prototype modules

These live in the binaries rather than the AI crates, and are sim-internal Rust
logic with **bespoke encodings that are not wire-conformant** (consistent with
[gap-protocols](../gaps/gap-protocols.md) and
[6g-gap-analysis](../gaps/6g-gap-analysis.md)):

- **UE ambient IoT** (`nextgsim-ue/src/ambient_iot/fleet.rs`, "Rel-18, TS 22.369"
  per code comments): energy-harvesting device model + `FleetManager`. No air
  interface; sim-internal.
- **UE ProSe / sidelink** (`sidelink/`, behind the `sidelink` feature; "TS
  23.303/23.304/23.586" per code comments): PC5-S unicast link set-up, Model A/B
  direct discovery, UE-to-UE relay, the L2 UE-to-Network relay over SRAP, and
  SL-PRS/RTT/AoA positioning. The PC5-S messages are real; the medium between
  UEs is an in-process channel. (`prose.rs` was removed in #141.)
- **UE ranging** (`ranging/task.rs`, "TS 23.586"): RTT + multi-frequency carrier
  phase with ambiguity resolution.
- **UE MINT** (`mint/task.rs`, "TS 23.761"): multi-IMSI/USIM context management.
- **UE UAV** (`uav.rs`, wrapping `rrc/uav.rs`, "TS 23.256"): UAV authorization,
  C2 link quality thresholds, geofence, Remote-ID.
- **gNB energy saving** (`energy/task.rs`, Rel-18): cell sleep/dormant modes and
  efficiency metrics — spawned only if `energy_saving_enabled`.
- **gNB MBS** (`mbs_ngap.rs`, "Rel-17, TS 38.413 §8.21"): MBS session
  NGAP signalling, routed live from the NGAP task (#187, #188).
- **NTN** (`rrc/ntn_gnb.rs`): satellite timing-advance / HARQ / beam models with
  simplified maths. The `ntn_config` block is no longer inert:
  `rrc/system_info.rs` (`sib19_params`) turns it into a real SIB19 for one
  serving cell (see the NTN rows above and in
  [Configuration](../configuration.md#rel-1718-switches)). The `ntn_gnb.rs`
  helpers themselves have no live consumer.

The Rel-18 UE tasks Ranging and MINT are unusual: they are **always
compiled and always spawned** (`nextgsim-ue/src/wiring.rs`), unlike
the feature-gated AI tasks; Sidelink is spawned the same way, in a build with
the `sidelink` feature. But an always-spawned actor is still just an idle
message loop until a CLI command or config drives it, so on the standard E2E run
they sit waiting.

## Models used by the demos

Every model the [demos](../demos/index.md) run is listed here, in nextgsim and in
NextGCore. No trained model ships. The one neural network, D445A's 261-parameter
MLP, is trained during the run on synthetic data and is not stored. Where a demo
says "model", it means one of these.

| Model | Kind | Artefact | Verification | Loaded by | Used in |
|---|---|---|---|---|---|
| `nwdaf-trajectory-cv` 1.0.0 | Fixed ONNX graph (opset 13), a constant-velocity step `next = 2 * last - prev`. Not trained. | nextgsim `tools/d440b-model/nwdaf-trajectory-cv.onnx` and `.manifest.json`, written by `make_reference_model.py` (standard library only) and committed. NextGCore's D440B and D441D overlays carry byte-identical copies (`deploy/eks/overlays/demo-d440b-model-verify/model/`, `demo-d441d-predictive-ho/model/`). | sha256 `90a74d28c8e919ad8fdaa0f487976c8a4e803af3e318c5a30e02afcc3ec1f826` in the manifest (and pinned in the D440B overlay's `scenario.sh`); opset, input and output shapes, and 3 golden vectors at tolerance 1e-05, run on ONNX Runtime 1.23.2 (CI job `model-verify`). `make_reference_model.py --check` fails if the committed bytes differ from what it writes. No signature. | nextgsim `nextgsim-ai` (`SharedModelRegistry::register_verified`) and `nextgsim-nwdaf` (`serving`), in the gNB's NWDAF task: feature `model-registry`, `nwdaf_enabled: true`, `nwdaf_model_path` (verified at start-up; the D440B demo in mode `fallback` defers it; a gNB built without `model-registry` loads the file without the manifest checks). D440A's and D441D's `onnx` modes also require D440B in mode `verify`. | D440B; D440A `onnx` (replay table) and D441D `onnx`, both only with d440b in `verify` |
| Least-squares trajectory | Code: a least-squares constant-velocity line through the recent position samples, projected ahead, with R² as its confidence | none (code: nextgsim `nextgsim-nwdaf/src/predictor.rs`, `least_squares_trajectory`) | unit tests; D441D's seeded scorer (CI job `demo-d441d`) | nextgsim gNB NWDAF task (`nwdaf/d440a.rs`, `nwdaf/d441d.rs`): `nwdaf_enabled: true`; also what `OnnxPredictor` runs when no model is loaded | D440A `lsq`; D441D `lsq` |
| Constant turn | Code: a per-axis constant-velocity Kalman filter, a least-squares turn-rate fit, and an arc extrapolation | none (code: nextgsim `nextgsim-nwdaf/src/constant_turn.rs`) | unit tests | nextgsim gNB NWDAF task (`nwdaf/d440a.rs`): `demo.d440a-ai-paging.mode: ct` | D440A `ct` |
| Occupancy line | Code: an ordinary least-squares line through the last 8 occupancy samples, with R² (percent) as its confidence. "Not a learned model." | none (code: nextgsim `nextgsim-gnb/src/congestion/predictor.rs`) | unit tests | nextgsim gNB congestion exporter: feature `demo-d441a-congestion-loop`, `demo.d441a-congestion-loop.mode: prediction`. NextGCore nwdafd passes the gNB's prediction through (`ran_congestion.rs`); it trains nothing. | D441A `prediction` |
| `D444aModel`: PCA encoder and nearest-centroid classifier | A linear PCA and a per-class mean classifier, fitted on 2048 samples of a pinned synthetic generator | none: fitted at start from the seed (default 444) by `nextgsim-semantic` `rate_adapt::D444aModel::new`; the UE and the sink each rebuild the same model | determinism from one seed; D444C's golden table `nextgsim-semantic/src/task_vs_raw/golden_seed444.txt`, checked by unit tests | nextgsim UE `semantic_codec/d444a.rs` (feature `demo-d444a-ambr-adapt`, `semantic_stream.seed`) and `semantic-sink` (`seed`); the `task_vs_raw` example (feature `demo-d444c-task-vs-raw`) | D444A; D444C |
| D445A MLP | A 16→4→32→1 multilayer perceptron (261 parameters, tanh, MSE), trained by federated rounds (FedAvg; median, trimmed mean and Krum in the robust arms) on a pinned synthetic non-IID task | none: initialised and trained in the run from the seed (480); nothing is stored | each scorecard's `oracle_bit_identical`: the network run's model equals the in-process run of the same seed, bit for bit on the same platform image | nextgsim `nextgsim-fl` (`mlp`, `d445a::server` in `nr-fl-server`, `d445a::client` in `nr-ue`): feature `demo-d445a-fl-t8`, `demo.d445a-fl-t8`, `federated_learning_enabled`, `fl:` block | D445A |
| UE mobility transitions | Code: first-order cell-transition counts; the next cell is the most frequent successor of the current one, with its share as the probability. A tie goes to the tied cell the UE moved to most recently from the current one, so the same reports give the same answer on every run (nextgcore#2328 → nextgcore#2333). | none (code: NextGCore `nextgcore-nwdafd/src/analytics.rs`, `predict_mobility`) | unit tests | NextGCore nwdafd: feature `amf-mobility`; `demo.d441c-amf-mobility.mode: on` or `nwdaf.amf_mobility.enabled: true` | D441C (statistics and prediction); D440C (the prediction amfd pages with) |
| `nwdafd-load-predictor` v1 (NF_LOAD) | The fixed ordinary-least-squares extrapolation weights for a 5-sample window (`[-0.4, -0.1, 0.2, 0.5, 0.8]`, intercept 0), exported as one `ai.onnx.ml` LinearRegressor. Not fitted to data. | not committed: built at run time by the MTLF and served from memory, content-addressed at `.../models/NF_LOAD/{sha256}` with a `<url>.manifest.json` (NextGCore `nwdafd` `model_store.rs`, `onnx_export.rs`) | the AnLF checks the sha256, opset, inputs and outputs, and every golden vector computed as the unclamped float32 LinearRegressor output, with nwdafd's own reader (`onnx_model.rs`), no ONNX Runtime. No signature: TS 33.501 Annex X.10 is not implemented. | NextGCore nwdafd AnLF (`model_retrain.rs`): feature `demo-d441e-model-retrain`, `nwdaf.role: anlf`, `demo.d441e-model-retrain` | D441E |
| `nwdafd-load-predictor` v2 (NF_LOAD refit) | An AR(5) least-squares refit on the newest 48 points (3/4 train, 1/4 held out), in the same LinearRegressor form | as v1: published by the MTLF as a new version when accuracy falls below the threshold (`model_refit.rs`) | as v1 | as v1, from an MTLF with `nwdaf.role: mtlf` in mode `retrain` | D441E `retrain` |

The other demos run no model:

- **D443A**'s eesd ranks edge servers by a budget computed from the measured
  delays plus a compute stand-in; it "proves the loop, not the estimation".
- **D446A** has two agents act on thresholds and has a conflict detector
  arbitrate between them.
- **D447A** ranks live facts by word overlap with the question, then by
  freshness (`nextgsim-nkef/src/live.rs`); the TF-IDF embedder is not on its
  path.
- **D444A**'s keep count follows the Session-AMBR by arithmetic
  (`rate_adapt::keep_for_link_budget`); only the codec in the table above is
  fitted.
- **pcfd's D441A loop** throttles and restores on thresholds and guardrails.
- **The baseline arms are rules:** D440A `page-all` and `last-served`, D440C
  `registration-area`, and D441D `a3`.

## How to read the AI-native claims

When you see "AI-native 6G" in nextgsim's docs, banners, or crate names, translate
it as follows, all verifiable against the files above:

- **"Supported" means "a crate/task exists and compiles"**, not "runs on the
  default path." Every AI/6G flag is `false` in the default YAML (only the
  opt-in `config/demo-*/` files enable some), and the UE and gNB 6G crates are
  absent from a default build entirely.
- **"AI/ML" usually means a non-neural fallback.** No trained `.onnx` model
  ships (the D440B reference graph is a fixed extrapolation), so
  semantic → mean-pooling, NWDAF → linear extrapolation, NKEF → TF-IDF/hash-mock,
  ISAC ML → kNN surrogate. The ONNX engine is real; trained models are BYO.
- **"Secure aggregation" is a mask-cancellation demo**, explicitly not the
  Bonawitz protocol and with zero privacy against the aggregator.
- **The crates are self-honest.** Read the crate-root and struct doc comments
  first — they carry the caveats (and one, semantic's codec, has a unit test that
  fails if the caveat label is deleted). A few have gone stale in the other
  direction, still saying no `.onnx` ships (NextgCoreLab/nextgsim#617). The 3GPP
  TS/TR citations in this chapter are quoted from those comments and are
  frequently qualified in-source (e.g. TR 22.837 "shall not be implemented";
  TR 22.870 §9.13 used "as framing only").
- **Validation is unit-level, not conformance-level.** The channel-level
  `sixg_task_integration.rs` and the wiring-level `sixg_live_wiring.rs` prove the
  tasks spawn, exchange messages, and change state; they do not prove any 3GPP
  behaviour, and they are not part of the UE→UPF GTP-U docker E2E. The demos'
  docker checks exercise their own scenarios only.

To actually *run* any of this, build the gNB with its `6g` feature (or a demo
feature that implies it) *and* set the corresponding `*_enabled` flag in the gNB
YAML (`config/gnb.yaml`), and — for the UE — build with the matching cargo
feature *and* set the UE flag. See [Configuration](../configuration.md) for the flag list.

## Where to look next

- [6G Gap Analysis](../gaps/6g-gap-analysis.md) — the missing-component register
  (task IDs, status, and tracking issues) that this chapter is consistent with.
- [Protocol Crates 6G Gap Analysis](../gaps/gap-protocols.md) — the NAS/NGAP/RRC
  side, including where NTN/sidelink encodings are bespoke and unwired.
- [Configuration](../configuration.md) — every `*_enabled` flag, the NTN
  `ntn_config` switches, and the Rel-17/18 UE features (RedCap/SNPN/MINT/UAV)
  that *are* integrated E2E and are a separate tier from this stack.
- [gNB Architecture](../architecture/gnb.md) and [UE Architecture](../architecture/ue.md)
  — the actor/task model these 6G tasks plug into, and how spawning is gated.
- [Registration Call Flow](registration-flow.md) and
  [PDU Session & User Plane](pdu-session-userplane.md) — the validated live paths,
  which run with the AI/6G stack switched off.
- [Features & APIs](../reference.md) — the honesty-badged feature matrix that
  summarises implemented / partial / prototype status per row.
