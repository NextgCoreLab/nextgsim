# D446A: load-balancing vs energy-saving agents over a booster cell

Demo key `d446a-agent-conflict` (nextgsim#483, program #458). Modes:
`load-balancing` (the main arm) and `energy-saving` (the swap arm), plus a
runtime-switch arm that changes between them through `nr-cli`.

## Purpose

Two agents have genuinely opposing intents on one booster cell. This demo shows
the booster arbitrating them into **exactly one** standard N2 handover, which
nextgcore's AMF logs and relays.

- **Success signal:** amfd logs `HandoverRequired … source_gnb_id=2
  cause=RadioNetwork(ReduceLoadInServingCell)`, then `UE 1 relocated to target
  gNB`. The booster's audit shows `Resolved (winner lb-1)` → `Deferred (energy-1)`.
- **Not the point:** the agents are not "intelligent" (both are rule-based), and
  this is not an Xn or cell-activation demo.

## How it works

```mermaid
sequenceDiagram
  participant UE
  participant A as gNB-A (coverage, lb-1)
  participant AMF as amfd
  participant B as gNB-B (booster, energy-1)
  Note over B: energy-1 switch-off Pending (grace)
  A->>AMF: HANDOVER REQUIRED (ReduceLoadInServingCell)
  AMF->>B: HANDOVER REQUEST (cause relayed)
  B->>B: inbound intent vs energy-1 on Cell:16
  alt load-balancing (main arm)
    B->>AMF: HANDOVER REQUEST ACKNOWLEDGE
    AMF->>A: HANDOVER COMMAND
    UE->>B: RRCReconfigurationComplete
    B->>AMF: HANDOVER NOTIFY
    AMF->>A: UE CONTEXT RELEASE COMMAND
  else energy-saving (swap arm)
    B->>AMF: HANDOVER FAILURE (CellNotAvailable)
    AMF->>A: HANDOVER PREPARATION FAILURE
  end
```

| component | what it does |
|---|---|
| gNB-A `lb-1` (`config/demo-agent-energy/gnb-a.yaml`) | When the cell serves `load_threshold_ues` UEs, submits `TriggerHandover target_cell=16`. A served UE is one whose bearer has carried user-plane data, which creates its RLC entity on gNB-A (`rls/task.rs`). A UE that is registered and has a PDU session, but has sent nothing, does not count. The arms therefore send an uplink burst right after the PDU session: 5 pings with a 446-byte payload, logged by the gNB as `len=475`. They assert that the burst comes before lb-1's `IntentSubmitted`, so the contest never waits on incidental traffic (#568). The coordinator executes it from its conflict-checked queue only (a superseded intent never runs). RRC/NGAP send HANDOVER REQUIRED with cause "Reduce load in serving cell" (TS 38.413 §9.3.1.2). The outcome is audited as `ActuationSucceeded` or `ActuationFailed`. |
| gNB-B `energy-1` (`gnb-b.yaml`) | Has no connected UE, so it queues `OptimizeResources target=16 status=inactive`, Pending for `grace_s`. The `SwitchOffWithConnectedUes` guardrail holds it while a UE is connected: any UE with an RRC context on the cell, as the RRC task reports it, including a UE that sends nothing on its bearer. The guardrail also holds an energy-saving win while a UE admitted earlier is still connected. A switch-off bars RRC and stops answering RLS heartbeats. |
| gNB-B admission control | TS 38.300 §15.5.1.3: the target performs admission control for load-balancing handovers. The HANDOVER REQUEST becomes an inbound intent on `Cell:16`, contesting energy-1's (`ConflictDetector`). The **mode** picks the winner. An admitted UE is held against an A3 handback to its source PCI 32, read from the UE History Information. |
| amfd (nextgcore#1418) | Logs `source_gnb_id=` and `cause=` on HandoverRequired, and `gnb_id=` on HandoverFailure. Log-only. |

**Toggles.** Two gates, both needed:
- the cargo feature `demo-d446a-agent-conflict` on `nextgsim-gnb`;
- `demo: {enabled: true, d446a-agent-conflict: {enabled: true, mode: …}}`.

An unknown mode fails startup with `DemoConfigError::UnknownMode`. Enabling it
alongside another handover-triggering demo fails with `HandoverDemoConflict`.
At runtime, `nr-cli <gnb-b> demo d446a-agent-conflict set mode=<mode>` applies
to the next contest and is audited as `PolicyChanged`. Read the audit with
`nr-cli <gnb-b> agent-audit --json`.

## Components

| Component | Repo / crate | Role in this demo | Gate (feature / config) |
|---|---|---|---|
| gNB-A (coverage) | nextgsim `nextgsim-gnb` (`agent/d446a.rs`) | Runs `lb-1`: at `load_threshold_ues` served UEs it submits `TriggerHandover target_cell=16`, and RRC/NGAP send HANDOVER REQUIRED with cause "Reduce load in serving cell" | feature `demo-d446a-agent-conflict`; `demo.d446a-agent-conflict.enabled`; `agent_enabled`; an `agents:` block |
| gNB-B (booster) | nextgsim `nextgsim-gnb` (`agent/d446a.rs`) | Runs `energy-1` (switch-off Pending for `grace_s`, the `SwitchOffWithConnectedUes` guardrail), turns the inbound HANDOVER REQUEST into an intent on `Cell:16`, and lets the mode pick the winner; names the remote agent from `peers:` | as gNB-A; `demo.d446a-agent-conflict.mode` decides the contest |
| Agent framework | nextgsim `nextgsim-agent` (`Intent`, `ConflictDetector`, `audit`) | The intents, the conflict check on `Cell:16` and the audit events that `nr-cli <gnb-b> agent-audit --json` reads | feature `demo-d446a-agent-conflict` (pulls it in) |
| amfd | nextgcore `nextgcore-amfd` | Relays the N2 handover (HANDOVER REQUEST, COMMAND or PREPARATION FAILURE, UE CONTEXT RELEASE), and logs `source_gnb_id=` and `cause=` on HandoverRequired and `gnb_id=` on HandoverFailure (nextgcore#1418, log-only) | base |
| UEs | nextgsim `nextgsim-ue` | UE 1 camps on gNB-A and sends the uplink burst that lb-1 counts (#568); in load-balancing it is handed over to gNB-B. UE 2 (runtime-switch only) makes the second contest | base |
| Compose check | nextgsim `scripts/demo/d446a-check.sh`, `config/demo-agent-energy/` | The compose arms on nextgcore's `docker-compose.demo-n2ho.yml` | demo harness |
| Kubernetes overlay (`deploy/eks/overlays/demo-d446a-agent-conflict`; used for the historical devtest1 runs) | nextgcore | The overlay with a second gNB | demo harness |

### Interfaces and procedures

| Interface | Procedure or service operation | 3GPP reference |
|---|---|---|
| N2 (gNB-A ↔ amfd) | Handover Preparation: HANDOVER REQUIRED, then HANDOVER COMMAND or HANDOVER PREPARATION FAILURE | TS 38.413 §8.4.1 |
| N2 (amfd ↔ gNB-B) | Handover Resource Allocation: HANDOVER REQUEST, then HANDOVER REQUEST ACKNOWLEDGE or HANDOVER FAILURE | TS 38.413 §8.4.2 |
| N2 (gNB-B → amfd) | Handover Notification: HANDOVER NOTIFY | TS 38.413 §8.4.3 |
| N2 (amfd → gNB-A) | UE Context Release (AMF initiated) | TS 38.413 §8.3.3 |
| N2 (gNB-A ↔ amfd ↔ gNB-B) | Causes "Reduce load in serving cell" and "Cell not available"; the UE History Information read by the booster | TS 38.413 §9.3.1.2, §9.3.1.95 |
| Uu (UE ↔ gNB; RRC over RLS, simulated) | RRC reconfiguration: the handover command to the UE, and its RRCReconfigurationComplete at gNB-B | TS 38.331 §5.3.5 |
| End to end (gNB-A → amfd → gNB-B) | Inter NG-RAN node N2 based handover | TS 23.502 §4.9.1.3 |

## How to run it

- Compose: `NEXTGCORE_DIR=../nextgcore scripts/demo/d446a-check.sh
  load-balancing|energy-saving|off|runtime-switch`. The stack is nextgcore's
  `docker-compose.demo-n2ho.yml` with no published port, and the gNB image is
  built with the feature.
- `runtime-switch` starts in load-balancing. After the first contest it runs
  `nr-cli <gnb-b> demo d446a-agent-conflict set mode=energy-saving`. A second UE
  (IMSI 999700000000002) then starts on gNB-A and makes the second contest. The
  audit shows `Resolved (winner lb-1)`, `PolicyChanged`, `Resolved (winner
  energy-1): refused`, then `GuardrailHold` (the first UE is still connected),
  and the AMF shows one relocation followed by one HandoverFailure.
- Revert arms: `scripts/demo/d446a-reverts.sh`.
- Nightly: the `demo-d446a` job (scheduled and dispatch).
- EKS (nextgcore `deploy/eks/overlays/demo-d446a-agent-conflict/`, ClusterIP
  only), with nextgcore and nextgsim checked out side by side:

  > **Historical.** These runs used the devtest1 EKS cluster, which was retired on 2026-12-06. The supported Kubernetes path is now a local kind cluster (nextgcore `k8s/`; nextgcore#1346, nextgcore#2325).

  - Images. Build the ten NFs with the demo profile's 6G features, and the gNB with
    `--features 6g,demo-d446a-agent-conflict` plus a layer holding `nr-cli`, in
    `rust:1.95.0-bookworm` (its glibc matches the runtime image). Push them under new
    `demo-d446a-<sha>` tags; never overwrite an existing tag.
  - Run, one arm at a time:
    `YES=true KUBE_CONTEXT=devtest1 CORE_IMAGE_TAG=demo-d446a-<core sha>
    SIM_IMAGE_TAG=demo-d446a-<sim sha> SIM_SHA=<sim sha> NR_CLI=<nr-cli> k8s/demo-check.sh
    d446a-agent-conflict load-balancing|energy-saving`, then `k8s/demo-check.sh off off`.

## Results

> **Historical.** These runs used the devtest1 EKS cluster, which was retired on 2026-12-06. The supported Kubernetes path is now a local kind cluster (nextgcore `k8s/`; nextgcore#1346, nextgcore#2325).

Captured on devtest1 EKS (historical) with `k8s/demo-check.sh`, one arm at a time, each in its
own temporary `nextg-demo` namespace that the run deleted afterwards. Everything below
is copied from the run artefacts under `/tmp/eks-val/demos/` on the operator host.
Nothing is reconstructed. The code blocks are selected lines. The gNB lines have their
timestamp and module path trimmed.

**What ran.**

| arm | artefacts | harness (nextgcore) | VERDICT |
|---|---|---|---|
| `d446a-agent-conflict load-balancing` | `d446a-agent-conflict/load-balancing/20261111T231846Z` | `111febc` (nextgcore#1423 merge) | PASS |
| `d446a-agent-conflict energy-saving` | `d446a-agent-conflict/energy-saving/20261112T001829Z` | `216c1a3` (nextgcore#1437 merge) | PASS |
| `off off` (demo-off control) | `off/off/20261111T233311Z` | `111febc` | PASS |

- **Images, the same for all three arms** (devtest1 ECR, new tags only):
  - `nextg/{nrf,amf,smf,upf,ausf,udm,udr,pcf,nssf,bsf}:demo-d446a-111febc`: nextgcore at nextgcore#1423's merge, built with the demo profile's 6G features;
  - `nextg/gnb:demo-d446a-65496cc`: nextgsim at #507's merge, built with `--features 6g,demo-d446a-agent-conflict`, plus an `nr-cli` layer;
  - `nextg/ue:demo-d446a-65496cc`.
- **energy-saving harness.** The energy-saving arm ran with nextgcore `216c1a3`, the nextgcore#1437 merge. Two harness changes since `111febc` matter here:
  - nextgcore#1437 makes the scenario read gNB-A's container `gnb`, not `gnb-a`, and makes an empty capture a failure in its own right.
  - nextgcore#1434 makes `demo-check.sh` record the deployed images (`core_image=`, `sim_image=`) and take `sim=` only from `SIM_SHA`. This run's verdict says `sim=unrecorded`. Its nextgsim provenance is `sim_image=…/nextg/gnb:demo-d446a-65496cc` and `images.txt`.

  The first energy-saving run (`d446a-agent-conflict/energy-saving/20261111T232759Z`, harness `111febc`) read an empty gNB-A log and failed: `scenario_rc=1`, `[gnb-a] step 1/3 missing: Sent Handover Required`. That run is not counted. The pod images were the same in both runs.
- **#513 is not in these images.** nextgsim#513 (lb-1 retries a UE whose handover never left the gNB, at most 3 times; a startup race) merged after these runs. In both demo arms, lb-1's first attempt sent a HANDOVER REQUIRED (gNB-A audit #1, then #2 `ActuationSucceeded` or `ActuationFailed … HANDOVER PREPARATION FAILURE`). The race did not occur in these runs.
- **e2e.** Every arm's base e2e (`e2e-internet.sh`, PROFILE=demo) passed.
- **The demo-off control** ran the same demo-built gNB image without any `demo:` block. Its summary: `demo_banner_lines=0 demo_prefix_lines=0 nextg_demo_enabled_series=0`. The gNB-side evidence is the banner and prefix counts: the gNB pod log (`logs/gnb-d4c4bcd94-qk984_gnb.log`) has no `DEMO MODE ACTIVE` and no `[demo:` line. `nextg_demo_enabled_series=0` covers only the 10 NF scrapes. The gNB has no `/metrics` listener, and the scenario that reads `nr-cli demo metrics` does not run in off mode, so the gNB was not scraped.

### Baseline vs mode

| | load-balancing (main arm) | energy-saving (swap arm) | demo off |
|---|---|---|---|
| amfd `HandoverRequired … cause=RadioNetwork(ReduceLoadInServingCell)` | 1 | 1 | none |
| UE relocated to gNB-B | yes (`UE 1 relocated to target gNB`) | no: `HandoverFailure … CellNotAvailable` | n/a (one gNB, no handover) |
| gNB-B audit winner | `lb-1@gnb-2 (policy load-balancing)` | `energy-1 (policy energy-saving): refused, CellNotAvailable` | no audit |
| gNB-B cell | stays on: `GuardrailHold … ues=1` | off the air: RRC barred, heartbeats dropped | on |
| `nextg_demo_enabled` | `{demo="d446a-agent-conflict",mode="load-balancing"} 1` | `{…,mode="energy-saving"} 1` | gNB not scraped (no `/metrics`); no series in the 10 NF scrapes |

### load-balancing: amfd (`d446a/amf.log`)

```
[2026-11-11T23:22:46.856Z INFO  nextgcore_amfd::ngap_path] HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs) source_gnb_id=2 cause=RadioNetwork(ReduceLoadInServingCell)
[2026-11-11T23:22:46.881Z INFO  nextgcore_amfd::ngap_path] UE 1 relocated to target gNB (association 2)
[2026-11-11T23:22:48.911Z INFO  nextgcore_amfd::ngap_path] UE Context Release Command sent to SOURCE association 1 for UE 1 (source ran_ue_ngap_id=1, successful-handover) after the step 6a timer
```

### load-balancing: the booster's audit (`d446a/agent-audit.json`, `nr-cli <gnb-b> agent-audit --json`)

| seq | event | agent | detail |
|---|---|---|---|
| 1 | IntentSubmitted | energy-1 | OptimizeResources target=16 status=inactive: switch-off Pending (grace 90 s) |
| 2 | InboundIntent | lb-1@gnb-2 | TriggerHandover target_cell=16 cause=RadioNetwork(ReduceLoadInServingCell) |
| 3 | ConflictDetected | lb-1@gnb-2 | lb-1@gnb-2 vs energy-1 on Cell:16 |
| 4 | Resolved | lb-1@gnb-2 | winner lb-1@gnb-2 (policy load-balancing) |
| 5 | Deferred | energy-1 | switch-off of cell 16 deferred 90 s |
| 6 | Executed | lb-1@gnb-2 | admitted on cell 16 |
| 7 | GuardrailHold | energy-1 | SwitchOffWithConnectedUes: ues=1, cell 16 stays on |

The gNB-B log has the same chain. The admission happens at 23:22:46.866, followed by
`handback hold: UE[16777216] is not handed back to its source cell PCI 32 for 600 s`.
From then on, all eight A3 reports for PCI 32 (the last at 23:23:07.226) are logged as
`not acted on`. The guardrail
holds at 23:24:16.871, 90 s after the deferral.

gNB-A's lines come from the pod log that `demo-check.sh` collects
(`logs/gnb-a-79f8479f6b-vp5ld_gnb.log`). The scenario's own `d446a/gnb-a.log` is
empty in this run: harness `111febc` read the wrong container, which is the bug nextgcore#1437
fixed. Load-balancing mode makes no gNB-A assertion, so the PASS does not depend on
that file:

```
audit #1: IntentSubmitted (lb-1) TriggerHandover ue=0 target_cell=16 cause=reduce-load-in-serving-cell (served UEs 1 >= 1)
Sent Handover Required: amf_ue_ngap_id=1, ran_ue_ngap_id=1
audit #2: ActuationSucceeded (lb-1) intent intent-1794439366-855847459-0 ue=0: HANDOVER COMMAND received
```

### energy-saving: gNB-B (`d446a/gnb-b.log`)

```
audit #1: IntentSubmitted (energy-1) OptimizeResources target=16 status=inactive: switch-off Pending (grace 90 s)
audit #2: InboundIntent (lb-1@gnb-2) TriggerHandover target_cell=16 cause=RadioNetwork(ReduceLoadInServingCell)
audit #3: ConflictDetected (lb-1@gnb-2) lb-1@gnb-2 vs energy-1 on Cell:16
audit #4: Resolved (lb-1@gnb-2) winner energy-1 (policy energy-saving): refused, CellNotAvailable
audit #5: Executed (energy-1) switch-off of cell 16 (won the contest)
Agent switch-off: cell 16 off the air
off the air: 1 heartbeat(s) dropped
off the air: 20 heartbeat(s) dropped
```

### energy-saving: amfd and gNB-A

```
[2026-11-12T00:20:09.291Z INFO  nextgcore_amfd::ngap_path] HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs) source_gnb_id=2 cause=RadioNetwork(ReduceLoadInServingCell)
[2026-11-12T00:20:09.300Z WARN  nextgcore_amfd::ngap_path] HandoverFailure from association 1 (amf_ue_ngap_id=1, cause=RadioNetwork(CellNotAvailable)) gnb_id=1
```
```
audit #1: IntentSubmitted (lb-1) TriggerHandover ue=0 target_cell=16 cause=reduce-load-in-serving-cell (served UEs 1 >= 1)
Sent Handover Required: amf_ue_ngap_id=1, ran_ue_ngap_id=1
Handover Preparation Failure: amf_ue_ngap_id=1, ran_ue_ngap_id=1, cause=RadioNetwork(CellNotAvailable)
audit #2: ActuationFailed (lb-1) intent intent-1794442809-289890600-0 ue=0: HANDOVER PREPARATION FAILURE RadioNetwork(CellNotAvailable)
```

### Metrics (`metrics/gnb-b.prom`, `nr-cli <gnb-b> demo metrics`)

```
nextg_demo_enabled{demo="d446a-agent-conflict",mode="load-balancing"} 1   # load-balancing arm
nextg_demo_enabled{demo="d446a-agent-conflict",mode="energy-saving"} 1    # energy-saving arm
```

### Runtime switch

In the devtest1 runs (historical), the EKS scenario ran one mode per arm. The runtime `nr-cli … set` between two
contests is covered by the compose `runtime-switch` arm (the `demo-d446a` job). Its
dispatch history is mixed:

- Run 43066719429, on `8283e31`, passed. That commit is a #507 branch head from before
  the squash merge, not the `65496cc` the images were built from. Its log has
  `Resolved (winner lb-1)`, the `set` audit, `PolicyChanged
  from=load-balancing to=energy-saving by=cli`, `Resolved (winner energy-1): refused`,
  and `GuardrailHold ues=1`.
- Run 43111285607, on #507's final head `7666889`, failed in the `demo-d446a` job.
  Its log shows only `[amf] step 1/3 missing: HandoverRequired`. Per #513's
  diagnosis, that is the lb-1 startup race #513 fixes.
- Run 43122816181, on #513's head `4dfe875`, passed all four arms of the `demo-d446a`
  job, including `D446A runtime-switch: every assertion holds`. The run as a whole
  failed, on its `6G live E2E` job.

## Honesty labels and limitations

- **Non-normative policy.** Refusing an inbound handover while a switch-off is
  only Pending is this demo's choice. TS 38.300 §15.4.2.1 allows a booster to
  prevent incoming handovers only during the switch-off time period.
- **Xn stand-in.** No Xn is modelled. The NGAP cause carries lb-1's intent, and
  the booster names the remote agent from the source gNB ID through its
  `peers:` list.
- **Simple inputs.** The agents are rule-based. lb-1's load is a count of
  served UEs, meaning UEs whose bearer has carried user-plane data on the cell.
  energy-1 counts connected UEs (RRC contexts). RSRP comes from the simulator's
  distance model.
- **Baseline.** The A3 handover still carries "Handover desirable for radio
  reasons".
- **Runtime switch.** The `runtime-switch` arm drives it end to end through
  `nr-cli`. The second contest has to arrive while the first contest's deferred
  switch-off is still Pending (within `grace_s`, 90 s). After a `GuardrailHold`
  nothing is Pending, so a later request is admitted without a contest.
  `PolicyChanged` is recorded at the first contest after the `set`. The `set`
  itself is audited at once by nextgsim-demo.

## References

### 3GPP specifications
- TS 38.300 §15.5.1.3, *Load balancing action based on handovers*: the target performs admission control for a load-balancing handover, which is where the booster arbitrates.
- TS 38.300 §15.4.2.1, *Intra-system energy saving*: a booster may prevent incoming handovers only during the switch-off time period; refusing while the switch-off is only Pending is this demo's non-normative policy.
- TS 38.413 §8.4.1, *Handover Preparation*, §8.4.2, *Handover Resource Allocation*, and §8.4.3, *Handover Notification*: the N2 handover in both arms.
- TS 38.413 §8.3.3, *UE Context Release (AMF initiated)*: the release at gNB-A after the relocation.
- TS 38.413 §9.3.1.2, *Cause*: "Reduce load in serving cell" (lb-1's intent) and "Cell not available" (the swap arm's refusal).
- TS 38.413 §9.3.1.95, *UE History Information*: the booster reads the source cell from it to hold an admitted UE against an A3 handback.
- TS 38.331 §5.3.5, *RRC reconfiguration*: the handover command and its completion at gNB-B.
- TS 23.502 §4.9.1.3, *Inter NG-RAN node N2 based handover*: the end-to-end procedure that amfd relays.

### Tickets and pull requests
- Demo ticket: NextgCoreLab/nextgsim#483; follow-ups NextgCoreLab/nextgsim#568 (the deterministic uplink burst) and NextgCoreLab/nextgcore#1630 (the same for the EKS arm); program anchor NextgCoreLab/nextgsim#458
- Enablers: none beyond the base N2 handover in amfd and nextgsim-gnb, on nextgcore's `docker-compose.demo-n2ho.yml`
- Built by: NextgCoreLab/nextgsim#507, NextgCoreLab/nextgsim#513, NextgCoreLab/nextgsim#517, NextgCoreLab/nextgsim#574, NextgCoreLab/nextgsim#581, NextgCoreLab/nextgcore#1418, NextgCoreLab/nextgcore#1423, NextgCoreLab/nextgcore#1437, NextgCoreLab/nextgcore#1632, NextgCoreLab/nextgcore#1649
