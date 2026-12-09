# D441D: predictive N2 handover vs A3

Demo key `d441d-predictive-ho` (nextgsim#467, program #458). Modes: `a3` (the
baseline), `lsq` (the least-squares predictor) and `onnx` (a d440b-verified
model), all on the same route and the same shadowing seeds.

## Purpose

An in-gNB mobility predictor triggers a real N2 handover through amfd earlier
than A3 would. It is measured as a seeded A/B against A3 on the same route and
the same shadowing seeds.

- **Success signal:** per seed, the lead time at the source gNB (the
  `predictive trigger` against the shadow `A3 would trigger`), each followed by
  amfd `HANDOVER NOTIFY` for the UE from the target gNB. A committed table
  reports lead time, ping-pongs and failures per arm.
- **Not the point:** this is not a claim that the predictor is accurate in
  general, and not a RIC or xApp demo. The core sees the same NGAP cause
  (`HandoverDesirableForRadioReason`) in both arms, so handover timing is the
  only evidence at the core.

## How it works

```mermaid
sequenceDiagram
  participant UE
  participant gA as gNB-A (source)
  participant AMF as amfd
  participant gB as gNB-B (target)
  UE->>gA: RLS heartbeat (sim_pos), ack carries dbm
  UE->>gA: MeasurementReport (A3)
  gA->>gA: NWDAF tick: predict (lsq | onnx), shadow A3
  gA->>gA: RRC execute_handover (lsq, onnx) or on the A3 report (a3)
  gA->>AMF: HANDOVER REQUIRED
  AMF->>gB: HANDOVER REQUEST
  gB-->>AMF: HANDOVER REQUEST ACKNOWLEDGE
  AMF->>gA: HANDOVER COMMAND
  gA->>UE: RRCReconfiguration (reconfigurationWithSync)
  UE->>gB: RRCReconfigurationComplete
  gB->>AMF: HANDOVER NOTIFY
  UE->>gA: RLS heartbeats go on: gA's shadow A3 still runs
```

The UE follows a curved `sim_route` (#462) from gnb-west toward gnb-east. Each
gNB adds seeded log-normal shadowing (#467 PR 1) to the level in its heartbeat
ack. Both the UE's A3 evaluation and the gNB's NWDAF feed read that one value.

Every heartbeat reaches the source gNB's NWDAF task. It carries the UE's
position and this cell's level at the UE. Two evaluators run on it:

- **The predictor** runs in modes `lsq` and `onnx`, once a second, for each UE
  this gNB's RRC holds. It fires when all of these hold:
  - the trajectory prediction 2 s ahead is mobility: confidence above 0.7, and
    moving. This is the least-squares fit of #467 PR 2, or the verified model;
  - the measured serving level is falling;
  - at the predicted position, a positioned neighbour beats this cell by the
    same A3 margin the UE is configured with (`a3-Offset` plus hysteresis,
    TS 38.331 §5.5.4.4), under the distance model.

  The predictor knows the neighbour positions and the distance model. It does
  not know the shadowing field. Its recommendation goes to RRC on the existing
  NWDAF path (`handle_nwdaf_handover` → `execute_handover`), and from there as
  HANDOVER REQUIRED.
- **The shadow A3 replica** runs in every mode. The UE evaluates its A3 event
  only once per RRC cycle, every 2.5 s (`RRC_CYCLE_INTERVAL_MS`), on the level
  of the latest heartbeat ack. It reports at the next evaluation that still
  holds `timeToTrigger` (640 ms). The replica evaluates inequality A3-1 the same
  way, on that grid.

  The gNB cannot know the UE's cycle phase. So it runs the grid at 25 phases
  100 ms apart and reports A3 as a range: `[earliest - 100 ms, latest + 100 ms)`,
  2.6 s wide. The UE's own first report falls inside it at any phase. The
  integration test `d441d_replica_brackets_the_ue_a3` checks this against the
  UE's real `MeasurementManager`, at off-grid phases, on 24 seeds.

  The neighbour's level is the one the UE measures: the same shadowed distance
  model, keyed by the neighbour's NCI, with the same `shadowing` block. Every
  gNB of a run must carry the same block. Each gNB logs it at startup, and a run
  checks that the lines agree. The replica keeps running after a predictive
  handover, because the UE still heartbeats this cell. That is how the A3 time
  is known even when the prediction came first.

The guards:

- **Who is predicted:** RRC reports the UEs it has connected and is not
  already handing over. A context in setup, or a handover-in that has not
  arrived, is not included. A UE whose HANDOVER COMMAND has gone out is not
  recommended again. If that handover fails at the target (T304) and the UE
  re-establishes here on the same context, it is served here again, and any
  A3 report held from before is dropped.
- **Ping-pong:** a UE served for less than 5 s is not predicted away.
- **Retries:** a UE still served 3 s after an attempt is tried again, at most
  3 times. Then one `exhausted` line is logged, and nothing more until the UE
  is served again.
- **A3 fallback:** in `lsq` and `onnx`, the UE's real A3 MeasurementReport is
  logged and held. If no predictive handover has started within 1 s of the
  first report, RRC acts on A3 after all. It logs
  `[demo:d441d-predictive-ho] A3 fallback=a3 n=<count> UE[<id>] PCI <pci>: ...`
  and counts it in the scorecard. This is a predictive-arm failure: A3 moved
  the UE, not the predictor. After a fallback the predictor sends and scores
  nothing more for that UE in the episode.
- **Stranded:** a served UE whose replica A3 completed 3.5 s ago, with neither
  a predictive handover nor an A3 fallback, is logged as
  `stranded ue=.. target=..` and counted.

In modes `lsq` and `onnx`, A3 is in shadow, apart from the fallback above. In
mode `a3`, and with the demo off, the #162 A3 path is unchanged.

### Components and toggles

| What | Where |
|---|---|
| decision core (predictor, shadow A3, guards) | `nextgsim-gnb/src/nwdaf/d441d.rs` |
| tick, measurement feed, `nwdaf-status` section | `nextgsim-gnb/src/nwdaf/task.rs` |
| A3 in shadow, served-UE report | `nextgsim-gnb/src/rrc/task.rs` |
| registration, startup checks | `nextgsim-gnb/src/demo.rs` |
| configs | `config/demo-predictive-ho/{gnb-west,gnb-east,ue}.yaml` |

The demo follows the #458 toggle convention:

- **Gates.** The cargo feature `demo-d441d-predictive-ho` (which implies `6g`
  and `model-registry`) and the config block are both off by default:

  ```yaml
  demo:
    enabled: true
    d441d-predictive-ho:
      enabled: true
      mode: lsq        # a3 | lsq | onnx
  ```

- **Startup.** The demo logs `WARN DEMO MODE ACTIVE: d441d-predictive-ho=<mode>`
  and `[demo:d441d-predictive-ho] predictive handover mode=...` with its
  parameters.
- **Refusals.** Each of these fails startup:
  - an unknown mode (`DemoConfigError::UnknownMode`);
  - a block in a build without the feature (`UnknownKey`);
  - `onnx` without `d440b-model-verify` in mode `verify` (`MissingDependency`);
  - `nwdaf_enabled: false`;
  - no `handover_neighbours` entry with a `position`;
  - another handover-triggering demo on the same gNB (`HandoverDemoConflict`,
    for example with D446A).
- **Runtime.** `nr-cli <gnb> demo d441d-predictive-ho set mode=<mode>` /
  `show` / `demo metrics` (`nextg_demo_enabled`). A switch applies from the next
  tick and is audited. A switch startup would refuse is refused and changes
  nothing: `set mode=onnx` without d440b in `verify`, or d440b switched away
  from `verify` under `onnx` (nextgsim#537).
- **Status.** `nr-cli <gnb> nwdaf-status` gains a `handover` section: mode,
  served UEs, predictions, exhausted, A3 triggers, A3 fallbacks, stranded, and
  the last lead times as `[min, max]` ranges. These counts are the predictive
  arm's scorecard at this gNB.
- **Shadowing** is a separate base block, identical in every mode.

### The log chain (strings the code emits)

Predictive arm, at the source gNB, then amfd (the amfd string is the one
`scripts/demo/n2ho-check.sh` asserts):

```text
[demo:d441d-predictive-ho] NWDAF: handover prediction ue=<id> predictor=lsq target=32 conf=0.98 attempt=1/3
RRC: NWDAF-recommended handover for UE <id> to cell 32 (confidence 0.98)
Sent Handover Required: amf_ue_ngap_id=..., ran_ue_ngap_id=...
(amfd) HandoverNotify from association <target> (amf_ue_ngap_id=..., ran_ue_ngap_id=...)
[demo:d441d-predictive-ho] A3 would trigger t=<lo>..<hi> ue=<id> target=32 serving=<dBm> dBm neighbour=<dBm> dBm (the UE's A3 on its 2.5 s cycle, at an unknown phase)
[demo:d441d-predictive-ho] lead time ue=<id> target=32 predictive_t=<ms> a3_t=<lo>..<hi> lead_ms=<min>..<max>
```

In the A3 arm, the handover follows the UE's A3 MeasurementReport
(`measurement-triggered N2 handover to PCI 32`). There is no `NWDAF-recommended`
line. The real report's time falls inside the replica's `A3 would trigger`
range, which is what the arm checks the replica against.

## Components

| Component | Repo / crate | Role in this demo | Gate (feature / config) |
|---|---|---|---|
| gNB, source (`gnb-west`) and target (`gnb-east`) | nextgsim `nextgsim-gnb` (`nwdaf/d441d.rs`, `nwdaf/task.rs`, `rrc/task.rs`) | The decision core (the predictor, the shadow A3 replica and the guards), the NWDAF tick, A3 held in shadow and the NWDAF-recommended handover in RRC, and HANDOVER REQUIRED with the radio cause in NGAP. gnb-east is the base target | feature `demo-d441d-predictive-ho` (pulls in `6g` and `model-registry`); `demo.d441d-predictive-ho.enabled`; `demo.d441d-predictive-ho.mode` (`a3`, `lsq` or `onnx`) |
| Least-squares predictor | nextgsim `nextgsim-nwdaf` (`predictor.rs`) | Mode `lsq`: the constant-velocity least-squares fit over the recent positions, with its R² as the confidence | feature `demo-d441d-predictive-ho` (pulls it in) |
| Verified ONNX model | nextgsim `nextgsim-ai`, `nextgsim-nwdaf`; the D440B reference model nwdaf-trajectory-cv 1.0.0 | Mode `onnx`: the model verified by hash and served through ONNX Runtime 1.23.2 (`ORT_DYLIB_PATH`; pinned in `scripts/ort-pins.env`, fetched by `scripts/fetch-onnxruntime.sh`) | `mode: onnx` needs `demo.d440b-model-verify` active in mode `verify` |
| Seeded shadowing | nextgsim `nextgsim-rls` (`channel.rs`), the gNB RLS task | Seeded, spatially consistent log-normal shadowing, identical on both gNBs | the base `shadowing` block (off by default) |
| UE | nextgsim `nextgsim-ue` | Registers, opens its `internet` PDU session, drives the committed route from gnb-west toward gnb-east and sends its A3 MeasurementReport | base |
| amfd | nextgcore `nextgcore-amfd` | The N2 handover: HANDOVER REQUIRED in, the SMF at PREPARING, HANDOVER REQUEST to gnb-east, HANDOVER COMMAND to gnb-west, HANDOVER NOTIFY | base |
| smfd, upfd | nextgcore `nextgcore-smfd`, `nextgcore-upfd` | The PDU session follows the handover: hoState PREPARING, PREPARED, then COMPLETED, and the downlink N3 tunnel moved to gnb-east by an N4 session modification | base |
| nr-cli | nextgsim `nextgsim-cli` | `demo d441d-predictive-ho show` and `set mode=`, `demo metrics` and `nwdaf-status`, which the harness reads on gnb-west | base |
| Compose check | nextgsim `scripts/demo/d441d-check.sh`, `d441d_score.py`, `config/demo-predictive-ho/` | Seeded episodes on nextgcore's `docker-compose.demo-n2ho.yml`, and the episode scorer with its lead gate, which the overlay's scenario also uses | demo harness |
| Kubernetes overlay (`deploy/eks/overlays/demo-d441d-predictive-ho`; local kind, and the historical devtest1 runs) | nextgcore | The overlay and its `scenario.sh`: the same arms on 3 seeds, scored by nextgsim's `d441d_score.py` checked out beside it | demo harness |

### Interfaces and procedures

| Interface | Procedure or service operation | 3GPP reference |
|---|---|---|
| Uu (UE → gNB; RRC over RLS, simulated) | MeasurementReport on event A3: the `a3` arm's trigger, and the condition the shadow replica models | TS 38.331 §5.5.4.4 |
| N2 (gnb-west ↔ amfd) | Handover Preparation: HANDOVER REQUIRED, then HANDOVER COMMAND; one preparation per UE at a time | TS 38.413 §8.4.1 |
| N2 (gnb-west → amfd) | Cause "Handover desirable for radio reasons" on HANDOVER REQUIRED, in every arm | TS 38.413 §9.3.1.2 |
| N2 (amfd ↔ gnb-east) | Handover Resource Allocation: HANDOVER REQUEST, then HANDOVER REQUEST ACKNOWLEDGE | TS 38.413 §8.4.2 |
| N2 (gnb-east → amfd) | Handover Notification: HANDOVER NOTIFY | TS 38.413 §8.4.3 |
| N11 (amfd → smfd), N4 (smfd → upfd) | Nsmf_PDUSession_UpdateSMContext at each hoState; the N4 Session Modification that moves the downlink tunnel | TS 23.502 §4.9.1.3.2, §4.9.1.3.3 |
| End to end (gnb-west → amfd → gnb-east) | Inter NG-RAN node N2 based handover | TS 23.502 §4.9.1.3 |

## How to run it

Build the gNB with `--features demo-d441d-predictive-ho` and run nextgcore's
two-gNB stack (`docker/rust/docker-compose.demo-n2ho.yml`, #456). Use:

- gnb-west on `config/demo-predictive-ho/gnb-west.yaml`;
- gnb-east on `config/demo-predictive-ho/gnb-east.yaml`;
- the UE on `config/demo-predictive-ho/ue.yaml`.

For each seed, set `shadowing.seed` to the same value in both gNB configs. For
each arm, change only `mode`. Both stacks publish no port.

### The seeded harness

`scripts/demo/d441d-check.sh <arm>` does this for you, one fresh stack per
seed:

```bash
NEXTGCORE_DIR=../nextgcore scripts/demo/d441d-check.sh lsq      # seeds 1-24
NEXTGCORE_DIR=../nextgcore scripts/demo/d441d-check.sh a3       # the baseline, same seeds
NEXTGCORE_DIR=../nextgcore D441D_ORT_LIB=/path/libonnxruntime.so.1.23.2 \
  scripts/demo/d441d-check.sh onnx
NEXTGCORE_DIR=../nextgcore scripts/demo/d441d-check.sh off      # also invalid, conflict, runtime-switch
D441D_DRY_RUN=1 scripts/demo/d441d-check.sh lsq                 # stage and check the configs only
```

`D441D_ORT_LIB` is the pinned ONNX Runtime from
`scripts/fetch-onnxruntime.sh`: x86_64 by default, or `ORT_PLATFORM=aarch64`
on an arm64 Docker host, such as Docker Desktop on Apple silicon. Both pins
live in `scripts/ort-pins.env` (nextgsim#635).

The gNB image must be built with
`--features demo-d441d-predictive-ho,demo-d446a-agent-conflict`. That is one
image for every arm, and the D446A key is set only in `conflict`.

Per seed, the harness rewrites `shadowing.seed` to the same value in both gNB
configs. It checks that both gNBs logged the same `RLS: seeded log-normal
shadowing on:` line, and that `gnb-west` logged the banner. It waits for
amfd's HandoverNotify, for at most 120 s after the UE's route starts. A
`HandoverNotify ... rejected` line does not end that wait. It then waits
15 s more and scores the episode with `scripts/demo/d441d_score.py`, which
reads the timestamped logs of gnb-west, gnb-east, amfd and the UE:

| Outcome | Meaning |
|---|---|
| `predictive` | `lsq` and `onnx`: the chain held, with `predictor=<arm>` (prediction → NWDAF-recommended → Sent Handover Required → amfd HandoverNotify and gnb-east Sent Handover Notify → `A3 would trigger` → `lead time`) |
| `a3` | `a3`: the UE's A3 report triggered the handover, no predictor line was logged, and the report's time is inside the replica's range. `off`: the base A3 handover, with no demo line on either gNB |
| `a3-outside`, `predicted` | `a3`: the report fell outside the replica's range by more than `D441D_A3_SLACK_MS` (250 ms), or a predictor line was logged |
| `fallback`, `stranded` | predictive-arm failures: A3 moved the UE after the grace, or nothing moved it |
| `predictor-mislabelled` | `onnx` served by the least-squares fallback |
| `failed` | no HandoverNotify within 120 s of the route start, or a Preparation Failure, Handover Cancel, TNGRELOC expiry, re-establishment, amfd HandoverFailure or rejected HandoverNotify. A seed whose attempts ran out (`exhausted`, its own column) ends here too |
| `broken` | the UE was handed over, but another link is missing. The `chain` column names it |

A **ping-pong** is the UE handed back to gnb-west within 5 s of the first
HandoverNotify. Every later hand-back is counted under `returns`.

**Pass rule.** The operator decided it on 2026-11-18, and the coordinator ruled
on K under that delegation. `lsq` and `onnx` need the chain on at least K−2 of
K seeds when K ≥ 10, which covers the 24-seed table, and on all K below that,
which covers the 3-seed Kubernetes validation. `a3` needs it on all K, with the UE's
report inside the replica's range. Every planned seed must have exactly one row.
A missing, duplicated or unplanned seed fails the table, and so does
`D441D_MIN_CHAINS` outside 1..K. In `lsq` and `onnx` a chained seed counts
only when it leads A3: the lead's lower bound must be above
`D441D_A3_SLACK_MS` (250 ms by default), the slack the `a3` arm allows the UE's
report around the replica. A chain that fired after A3 is still scored and
shown, but it does not count toward the pass.

The harness writes the rows to `rows.tsv` and the per-arm table to `table.md`,
both under `$DEMO_ARTEFACTS/d441d/<arm>/`. Under GitHub Actions the table also
goes to the job summary.

The other arms:

- `invalid` (`mode: bogus`) must refuse startup with
  `unknown mode "bogus" for demo "d441d-predictive-ho"`.
- `conflict` (D446A on the same gNB) must refuse startup with
  `HandoverDemoConflict`.
- `off` must log no demo line, and `demo show` must report `active=false`.
- `runtime-switch` starts in `a3`. `set mode=bogus` is rejected and audited,
  and the mode stays. `set mode=lsq` is audited, and the episode must then
  score as `lsq`.

`scripts/demo/d441d-reverts.sh` and the live revert arm patch the NWDAF tick
out (`reverts/d441d-tick-off.patch`). The named unit test must then fail, and
`d441d-check.sh lsq` must fail at `chain=prediction`.

In CI, the `demo-d441d` job (schedule and dispatch, with the input
`d441d_seeds`) runs one leg per arm (`a3`, `lsq`, `onnx`) and an `arms` leg for
the rest. The Kubernetes overlay is nextgcore's
`deploy/eks/overlays/demo-d441d-predictive-ho/`. It checks the overlay on 3
seeds per arm, on a local kind cluster. nextgsim must be checked out beside
nextgcore, because the scenario scores with nextgsim's `d441d_score.py`:

```bash
KUBE_CONTEXT=kind-<cluster> REGISTRY=localhost:5002 KIND_SKIP_INTERNET_TCP=true \
  CORE_IMAGE_TAG=<tag> SIM_IMAGE_TAG=<tag> SIM_SHA=<nextgsim sha> \
  k8s/demo-check.sh d441d-predictive-ho <mode>   # DEMO_VARIANT=invalid|conflict (lsq), runtime-switch (a3)
```

`REGISTRY` is the kind cluster's local registry, which stands in for ECR.
On nextgcore main, `deploy-eks.sh` still needs an `aws` on `PATH` that
answers `sts get-caller-identity`, even on kind; the kind runs below used a
stub that answers it (nextgcore#2343).

On Docker Desktop, `KIND_SKIP_INTERNET_TCP=true` reports the base e2e's
internet-TCP check as SKIPPED (environment), not counted in the verdict
(nextgcore#2339, for nextgcore#2325). The overlay's `build-images.sh` builds
the images for the Docker server's architecture, so aarch64 on Apple silicon,
with ONNX Runtime from nextgsim's `scripts/ort-pins.env`, and refuses any
binary that is not an ELF for it (nextgcore#2341). devtest1 EKS was retired
on 2026-12-06.

## Results

Pass bars (DECISIONS 2026-11-18-100000):
- At K = 24 (compose), `lsq` and `onnx` must hold the chain on at least K−2 seeds, and `a3` on all K.
- At K = 3 (Kubernetes: local kind, and devtest1 EKS historically), every arm needs 3/3.
- On both stacks, an `lsq` or `onnx` seed counts only when its lead lower bound
  is above 250 ms (`D441D_A3_SLACK_MS`; nextgsim#638, and nextgcore#2341 in the
  Kubernetes overlay). On compose, `onnx` passes with at least 22 of 24 seeds
  chained with a lead lower bound above 250 ms.
- The scorer fails a missing or duplicated seed.

**Every arm passes on compose and on local kind, `onnx` included.** On compose
at 24 seeds per arm, `onnx` and `lsq` chained on all 24 seeds with a lead lower
bound above 250 ms, and `a3` chained on all 24. `off`, `invalid`, `conflict`
and `runtime-switch` passed, and the live tick-off revert failed the check as
it must. On local kind at 3 seeds per arm, every arm passed. The `onnx` defect
of 2026-11-18 (nextgsim#587) was fixed by nextgsim#591; its record is under
History below.

### Compose, 24 seeds per arm, 2026-12-08 to 2026-12-09 (after nextgsim#591)
Images from nextgcore a6c16ceb (main at nextgcore#2311) and nextgsim 095b0b2
(main at nextgsim#612), built locally for arm64 (Docker Desktop on Apple
silicon) with the `demo-d441d` CI job's recipe, and scored with the lead gate
of nextgsim#638. Seeds 1..=24 at σ 4 dB. `onnx` used the pinned aarch64 ONNX
Runtime 1.23.2 (`scripts/ort-pins.env`, nextgsim#635).

| arm | seeds | chain held | bar | lead lower bound: median / p10 | lead lower bound > 250 ms | lead upper bound: median | ping-pongs | returns | failures | A3 fallbacks | stranded | exhausted | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| onnx | 24 | 24 | 22 | 3007 / 2010 ms | 24/24 | 5607 ms | 0 | 0 | 0 | 0 | 0 | 0 | PASS |
| lsq | 24 | 24 | 22 | 4018 / 3024 ms | 24/24 | 6618 ms | 0 | 0 | 0 | 0 | 0 | 0 | PASS |
| a3 | 24 | 24 | 24 | — | — | — | 0 | 0 | 0 | 0 | 0 | 0 | PASS |

`onnx` ran from 23:51 UTC on 2026-12-08 to 00:48 UTC on 2026-12-09. `lsq` ran
on 2026-12-09 from 16:13 to 17:09 UTC, and `a3` from 17:17 to 18:14 UTC.

The arms, on the same images, 2026-12-09:

| arm | result | verdict |
|---|---|---|
| off | 1/1 chained as base A3 (`active=false`) | PASS |
| lsq + invalid | gnb-west refused `mode: bogus` (unknown mode) at startup, through 3 restarts | PASS |
| lsq + conflict | gnb-west refused with HandoverDemoConflict at startup, through 3 restarts | PASS |
| a3 + runtime-switch | `set mode=bogus` rejected and audited, `set mode=lsq` audited, seed scored as lsq: 1/1, lead lower bound 3061 ms | PASS |
| lsq + live tick-off revert | nr-gnb rebuilt with `d441d-tick-off.patch`, one seed: `outcome=fallback chain=prediction`, so the check failed as the revert arm expects (`revert-run.sh`, tree restored) | PASS |

Every arm was screened against the host's power log (`pmset -g log`). An arm
during which macOS logged a Sleep is void and is run again, because a sleeping
host freezes the Docker VM mid-seed (nextgcore#2336). Two `lsq` attempts on
2026-12-09 (00:48 and 01:31 UTC) were void for this reason. The `lsq` row above
is the re-run, with no Sleep in its window.

During `onnx` seeds 10 to 15, from 00:14:38 to 00:25:06 UTC, a second compose
stack ran on the same Docker VM, on another subnet. Those seeds' lead lower
bounds were 3965, 3182, 3007, 2065, 3117 and 1013 ms, all above the gate. The
other 18 seeds ranged from 1995 to 4036 ms. Seed 15 has the lowest lead in
every run, compose and CI alike, so its 1013 ms is the seed, not the load.

### Local kind (nextg-demo-kind, Docker Desktop), 3 seeds per arm, 2026-12-09
nextgcore 3da81d4a (a6c16ceb plus the `KIND_SKIP_INTERNET_TCP` flag of
nextgcore#2339) ran `k8s/demo-check.sh` against the cluster `nextg-demo-kind`
(kindest/node v1.34.0, Docker Desktop on arm64), with nextgsim's scorer and its
lead gate from nextgsim#638. The core images come from a6c16ceb's 6g profile,
which is the demo profile here. The gNB and UE images are the compose images
above, with the layer that the overlay's `build-images.sh` adds to the gNB
(nextgcore#2341): nr-cli, and the aarch64 ONNX Runtime 1.23.2. One arm per
run, in sequence.

| arm | run | chain held | lead lower bound: median / p10 | lead lower bound > 250 ms | lead upper bound: median | ping-pongs / failures / fallbacks / stranded | verdict |
|---|---|---|---|---|---|---|---|
| onnx | 20261209T183434Z | 3/3 | 1535 / 1517 ms | 3/3 | 4135 ms | 0 / 0 / 0 / 0 | PASS |
| lsq | 20261209T184600Z | 3/3 | 2598 / 2500 ms | 3/3 | 5198 ms | 0 / 0 / 0 / 0 | PASS |
| a3 | 20261209T185724Z | 3/3 | — | — | — | 0 / 0 / 0 / 0 | PASS |
| off | 20261209T190854Z | 1/1 (A3, `active=false`) | — | — | — | 0 / 0 / 0 / 0 | PASS |
| lsq + invalid | 20261209T191510Z | gnb-west refused `mode: bogus` (unknown mode), never Ready, restored | — | — | — | — | PASS |
| lsq + conflict | 20261209T191955Z | gnb-west refused with HandoverDemoConflict, never Ready, restored | — | — | — | — | PASS |
| a3 + runtime-switch | 20261209T192436Z | `set mode=bogus` rejected and audited, `set mode=lsq` audited, seed scored as lsq: 1/1 | 2544 ms | 1/1 | 5144 ms | 0 / 0 / 0 / 0 | PASS |

Every arm ended with demo-check's `VERDICT: PASS`, `deploy=true`,
`scenario_rc=0` and `teardown=ok`. Each `onnx` seed's gNB loaded ONNX Runtime
1.23.2, verified the model (`nwdaf-trajectory-cv` 1.0.0, sha256 90a74d28...)
and predicted with `predictor=onnx`.

The base e2e's internet-TCP check cannot pass from a pod on Docker Desktop.
`KIND_SKIP_INTERNET_TCP=true` reports it as `SKIPPED (environment)`, and it is
not counted in the verdict. On every arm it was the only e2e failure
(`e2e_internet_tcp_only=yes`).

The harness did not include nextgcore#2326 (the teardown verdict when the API
is unreachable) or nextgcore#2327 (the macOS scrub fixes). So after each arm
the namespace was checked by hand: `kubectl get namespace nextg-demo` found it
gone every time. Every arm was screened against the host's power log, as on
compose, and none was void.

### Compose nightly, 2026-12-07 (the old CI pin)
Scheduled run [47869574891](https://github.com/NextgCoreLab/nextgsim/actions/runs/47869574891),
nextgsim 945143a5 with nextgcore pinned at a7917ba3, on the old CI pin. It is
a record beside the compose result above, not a replacement for it. It was not
the first nightly to pass after nextgsim#591. Between #591's merge on
2026-11-18 and this run, 17 scheduled nightlies ran the four D441D legs, and
all four passed in 7 of them. Each leg that failed in those nightlies either
failed in the step that builds the 5GC and the gNB, or lost its hosted runner.
No arm step failed. From its `demo-d441d-*` artefacts (`table.md` per arm):

| arm | seeds | chain held | bar | lead lower bound: median / p10 | lead lower bound > 250 ms | lead upper bound: median | ping-pongs | returns | failures | A3 fallbacks | stranded | exhausted | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| onnx | 24 | 24 | 22 | 3060 / 2030 ms | 24/24 | 5660 ms | 0 | 0 | 0 | 0 | 0 | 0 | PASS |
| lsq | 24 | 24 | 22 | 4047 / 3032 ms | 24/24 | 6647 ms | 0 | 0 | 0 | 0 | 0 | 0 | PASS |
| a3 | 24 | 24 | 24 | — | — | — | 0 | 0 | 0 | 0 | 0 | 0 | PASS |

This run predates the lead gate, so its `table.md` has no gate column. The
"> 250 ms" column above comes from its per-seed rows, which clear the gate too:
the lowest lower bound was 1017 ms (onnx) and 2064 ms (lsq), both on seed 15.

The `arms` leg passed `off` (1/1, base A3), `invalid`, `conflict` and
`runtime-switch` (1/1 as lsq). Its live tick-off revert scored `fallback` with
`chain=prediction`, as the revert arm expects.

### History: 2026-11-18, before nextgsim#591
On 2026-11-18, `onnx` failed on both stacks. It fell back to A3 on every seed,
because a one-waypoint model prediction scored a speed of 0, so
`is_predicted_mobility` never passed (nextgsim#587). That was a product
defect, not a harness one, and nextgsim#591 fixed it. The two tables below
are that day's record.

#### Compose, 24 seeds per arm
Dispatch [44331944869](https://github.com/NextgCoreLab/nextgsim/actions/runs/44331944869)
on main 6ff00e4, with nextgcore pinned at a7917ba3, 2026-11-18. Seeds 1..=24 at σ 4 dB.

| arm | seeds | chain held | bar | lead lower bound: median / p10 | lead lower bound > 250 ms | lead upper bound: median | ping-pongs | returns | failures | A3 fallbacks | stranded | exhausted | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lsq | 24 | 24 | 22 | 4070 / 3081 ms | 24/24 | 6670 ms | 0 | 0 | 0 | 0 | 0 | 0 | PASS |
| a3 | 24 | 24 | 24 | — | — | — | 0 | 0 | 0 | 0 | 0 | 0 | PASS |
| onnx | 24 | 0 | 22 | — | 0/24 | — | 0 | 0 | 0 | 24 | 0 | 0 | FAIL (#587, fixed by #591) |

The lead's lower bound was positive on 24/24 lsq seeds. This run predates the
lead gate. Its per-seed rows (in the job log) clear the gate too: the lowest
lower bound was 2071 ms, on seed 15. The same dispatch's
`arms` job (off, invalid, conflict, runtime-switch) passed `off` and then
stopped on a harness defect in the `invalid` arm: `compose up` fails when
gnb-west refuses its config. The fix is nextgsim#586.

#### devtest1 EKS (historical), 3 seeds per arm
> **Historical.** These runs used the devtest1 EKS cluster, which was retired on 2026-12-06. The supported Kubernetes path is now a local kind cluster (nextgcore `k8s/`; nextgcore#1346, nextgcore#2325).

nextgcore 36f2b6b0 (the D441D overlay), plus the harness fixes of
nextgcore#1806 cherry-picked. Images
`demo-d441d-predictive-ho-36f2b6b0-20c21bf2`: core from 36f2b6b0, gnb and ue
from nextgsim 20c21bf. Run under `flock /tmp/eks-nextg-demo.lock`, one arm per
hold. Teardown was ok on every arm.

| arm | run | chain held | lead lower bound: median / p10 | lead upper bound: median | ping-pongs / failures / fallbacks / stranded | verdict |
|---|---|---|---|---|---|---|
| lsq | 20261118T161612Z | 3/3 | 2649 / 2588 ms | 5249 ms | 0 / 0 / 0 / 0 | PASS |
| a3 | 20261118T181602Z | 3/3 | — | — | 0 / 0 / 0 / 0 | PASS |
| onnx | 20261118T164725Z | 0/3 | — | — | 0 / 0 / 3 / 0 | FAIL (#587, fixed by #591) |
| off | 20261118T170330Z | 1/1 (A3, `active=false`) | — | — | 0 / 0 / 0 / 0 | PASS |
| lsq + invalid | 20261118T183340Z | gnb-west refused `mode: bogus` (UnknownMode), never Ready, restored | — | — | — | PASS |
| lsq + conflict | 20261118T184152Z | gnb-west refused with HandoverDemoConflict, never Ready, restored | — | — | — | PASS |
| a3 + runtime-switch | 20261118T174659Z | `set mode=bogus` rejected and audited, `set mode=lsq` audited, seed scored as lsq: 1/1 | 2789 ms | 5389 ms | 0 / 0 / 0 / 0 | PASS |

The per-seed restart re-registered the same SUPI against the running core.
This was the open risk of the EKS harness, and it held on every seed. Each lsq
seed's handover had a new `amf_ue_ngap_id` and a HandoverNotify.

Captured chain, lsq seed 1 on devtest1 (kubelet timestamps, abridged):

```text
16:20:23.610 gnb-west RLS: seeded log-normal shadowing on: sigma=4 dB seed=1 decorrelation=20 m
16:22:06.612 gnb-west [demo:d441d-predictive-ho] NWDAF: handover prediction ue=1 predictor=lsq target=32 conf=0.98 attempt=1/3
16:22:06.612 gnb-west Sent Handover Required: amf_ue_ngap_id=3, ran_ue_ngap_id=2
16:22:06.612 amf      HandoverRequired (amf_ue_ngap_id=3, ran_ue_ngap_id=2, type=Intra5gs) source_gnb_id=1 cause=RadioNetwork(HandoverDesirableForRadioReason)
16:22:06.625 gnb-west Handover Command received: amf_ue_ngap_id=3, ran_ue_ngap_id=2, type=Intra5gs
16:22:06.625 amf      HandoverNotify from association 3 (amf_ue_ngap_id=3, ran_ue_ngap_id=1)
16:22:08.659 gnb-west UE Context Release Command: ... cause=RadioNetwork(SuccessfulHandover)
16:22:11.702 gnb-west [demo:d441d-predictive-ho] A3 would trigger t=1795018929200..1795018931800 ue=1 target=32 serving=-78 dBm neighbour=-52 dBm
```

The shadow A3 would have triggered 2.6 to 5.2 s after the predictive handover.
That range is this seed's lead.

### Offline replay (positive control)
Also on record: an offline replay of the decision core:
`nwdaf::d441d::tests::the_seeded_replay_leads_a3_on_most_seeds`. It replays
the committed route at heartbeat cadence through gnb-west's engine, with the
UE handed away at the prediction, on seeds 1..=24 at σ 4 dB. It is a positive
control for the logic, not a result of the demo:

- the predictor triggers once on every seed;
- the lead's lower bound is positive on every seed: 2.4 to 5.4 s, median 4.4 s.
  The upper bound is 2.6 s more;
- the A3 time moves with the seed.

On 100 further seeds (25..=124), the lower bound was positive on all 100:

| σ | lower bound: median | lower bound: range | upper bound: median |
|---|---|---|---|
| 4 dB | 3.4 s | 2.4..5.4 s | 6.0 s |
| 8 dB | 3.4 s | 1.4..7.4 s | 6.0 s |

The replay does not model amfd, the NGAP round trip, the A3 fallback, or a
ping-pong at the target.

## Honesty labels and limitations

- Positions are RLS `sim_pos`: simulator ground truth, not UE-reported.
- Levels are the distance model (−1 dBm per metre) plus seeded log-normal
  shadowing. Shadowing is a non-normative simulator model, and seeds are
  committed before a run.
- The baseline is the gNB's existing A3, with the offset and hysteresis from
  config.
- The predictor is a least-squares fit or a #463-verified model, labelled as
  such: `predictor=fallback` when no verified model served the prediction.
- The prediction-to-handover trigger is gNB implementation. AI/ML models are
  outside 3GPP scope (TS 38.300 §16.20).
- The shadow A3 is a gNB-side replica of the UE's condition on the UE's 2.5 s
  evaluation cycle, at an unknown phase. Its time, and so the lead, is a 2.6 s
  range that contains the UE's report. It is not a single value.
- The replica assumes every gNB of a run uses the same `shadowing` block. If
  the seeds differ, the neighbour's level is wrong with no other sign. Compare
  the gNBs' startup lines.
- Lead time is measured at the source gNB, because the core cannot tell the
  arms apart. A seed counts toward an `lsq` or `onnx` pass only when the lead's
  lower bound is above the replica's slack (`D441D_A3_SLACK_MS`, 250 ms). A
  seed that falls short is still shown in the table.
- A lead is not free. A UE handed over before A3 lands where the source is
  still the stronger cell. The ping-pong and failure columns are where that
  shows.
- `fallback=a3` and `stranded` are failures of the predictive arm, counted as
  such. A fallback handover is still a real N2 handover, but A3 triggered it.

## References

### 3GPP specifications
- TS 38.413 §8.4.1, *Handover Preparation*: HANDOVER REQUIRED from gnb-west. §8.4.1.1 allows only one Handover Preparation procedure per UE at a time, which is why a second trigger during a preparation is absorbed.
- TS 38.413 §8.4.2, *Handover Resource Allocation*, and §8.4.3, *Handover Notification*: the target side of the chain, ending in amfd's HandoverNotify.
- TS 38.413 §9.3.1.2, *Cause*: "Handover desirable for radio reasons", the same in the predictive and A3 arms.
- TS 38.331 §5.5.4.4, *Event A3 (Neighbour becomes offset better than SpCell)*: the baseline trigger and the shadow replica's condition.
- TS 23.502 §4.9.1.3, *Inter NG-RAN node N2 based handover*: the core procedure both arms drive, including the SMF and UPF steps of its preparation (§4.9.1.3.2) and execution (§4.9.1.3.3) phases.
- TS 38.300 §16.20, *Support of AI/ML for NG-RAN*: AI/ML algorithms and models are out of 3GPP scope (§16.20.2), so the prediction-to-handover trigger is gNB implementation.

### Tickets and pull requests
- Demo ticket: NextgCoreLab/nextgsim#467; follow-ups NextgCoreLab/nextgsim#587 (the `onnx` arm never predicted; fixed by NextgCoreLab/nextgsim#591); program anchor NextgCoreLab/nextgsim#458
- Enablers: NextgCoreLab/nextgsim#456 (the two-gNB N2 handover compose stack and the revert-arm harness), NextgCoreLab/nextgsim#463 (D440B verified model loading), NextgCoreLab/nextgsim#525 (`sim_route`, from D440A), NextgCoreLab/nextgsim#560 (the source starts TNGRELOCoverall on HANDOVER COMMAND), NextgCoreLab/nextgcore#2325 and NextgCoreLab/nextgcore#2339 (the kind-only internet-TCP SKIPPED flag)
- Built by: NextgCoreLab/nextgsim#524, NextgCoreLab/nextgsim#527, NextgCoreLab/nextgsim#534, NextgCoreLab/nextgsim#565, NextgCoreLab/nextgsim#583, NextgCoreLab/nextgsim#586, NextgCoreLab/nextgsim#588 (the 2026-11-18 page), NextgCoreLab/nextgsim#590, NextgCoreLab/nextgsim#591, NextgCoreLab/nextgcore#1782, NextgCoreLab/nextgcore#1806, NextgCoreLab/nextgsim#635, NextgCoreLab/nextgsim#638, NextgCoreLab/nextgcore#2341
