# D443F: compute-aware UPF selection with a co-located edge server

> Non-normative demo. It **proves the loop, not the load model**: the EAS's load is a number it is told (`--load`), its compute is a sleep, and how the UPF folds that load into its Load Metric is this demo's choice.

## Purpose

Show core developers that smfd's UPF choice can follow the load of the edge server behind each UPF, and that the UE's edge jobs then land on the edge server of the UPF it was given.

**Success signal:** eas-a (the edge server behind upf-a) is told it is 90 % busy. upfd-a reports Load Metric 90 on its heartbeat, smfd sends the demo UE to upf-b although upf-a carries no session, eesd keeps only eas-b for a request that arrives through upf-b, and at least 8 of the UE's 10 jobs finish in time on eas-b. In the `sessions` baseline (the UPFs report session occupancy only), the same UE goes to the idle-looking upf-a and misses the deadline on the busy eas-a.

**Not the point:** load estimation, or how an operator would measure an EAS's load.

Anchor: nextgsim#476. Program: nextgsim#458.

## How it works

```mermaid
sequenceDiagram
  participant EA as eas-a (dn-a)
  participant UA as upfd-a
  participant UB as upfd-b
  participant M as smfd
  participant T as tenant UE
  participant UE as demo UE (EEC)
  participant E as eesd
  participant EB as eas-b (dn-b)
  EA->>EA: SIGUSR1: avlComp 50 -> 5, load file avl_comp=5 capacity=50 ts=...
  UA->>UA: refresher reads the file every 2 s (O_NOFOLLOW, fstat, at most 256 bytes)
  UA->>M: Heartbeat with LCI metric=90 (eas busy 90%), lci_seq=s
  T->>M: PDU session: select_upf, upf-b (0) over upf-a (90)
  UB->>M: Heartbeat with LCI metric=10 (one session of 10)
  UE->>M: PDU session: select_upf, upf-b (10) over upf-a (90)
  UE->>E: EEC registration through upf-b (masqueraded to 172.23.0.8)
  E->>E: EES-EDN src=172.23.0.8 edn=dn-b kept=[eas-b] dropped=[eas-a]
  E->>UE: 201 discoveredEas [eas-b]
  UE->>EB: 10 jobs over uesimtun0, through upf-b
```

1. **The load act.** eas-a gets SIGUSR1 and drops its available compute from 50 to 5 (`--load 5`). nr-she-eas writes its load file `/run/d443f/eas-load` (`avl_comp=5 capacity=50 ts=<unix>`) atomically on every change, and rewrites it every `--refresh-s` (5 s) so that `ts` stays fresh while the EAS is alive.
2. **upfd.** Each UPF reads its own EAS's load file (a volume the EAS writes and the UPF mounts read-only) off the heartbeat path. In `colocated-eas` its Load Metric is max(session occupancy of `--max-sessions 10`, EAS busy %), where busy = 100 − 100·avl/capacity. It carries the metric in the Load Control Information of its heartbeat, with an LCI sequence number of its own that changes only with the metric, and logs each change:
   `[demo:d443f-compute-upf] LCI metric=90 lci_seq=1797594931 (eas busy 90%, occupancy 0% of 10)`.
   If the file is unusable (missing, a symlink, not a regular file, too large, empty, malformed, negative, zero capacity, avl above capacity, a `ts` stale by more than 30 s or in the future), the metric falls back to occupancy, with a WARN once per cause and `upf_d443f_lci_fallback_total{why}`.
3. **smfd.** It stores each UPF's load from the heartbeat and logs each change, with the seq it received:
   `[demo:d443f-compute-upf] LCI peer=upf-a metric=90 seq=1797594931`.
   The selection is unchanged code (`select_least_loaded`, the `compute-aware-upf` feature). The demo logs it:
   `[demo:d443f-compute-upf] select_upf pool=2 candidates=[upf-b load=10 assoc=true, upf-a load=90 assoc=true] chosen=upf-b mode=colocated-eas reason=least-loaded`.
   `reason` is `least-loaded`, `tie-break` (equal loads: the pool order decides), `only-associated`, or `none-associated (no associated UPF: default peer)`. A pool of one ends `(single UPF: default peer)`.
4. **eesd.** The EEC's calls cross the UPF of its PDU session and are masqueraded to that UPF's core address, so the request's peer address names the UPF. eesd's `ees.edn_policy` maps that source to a data network and the EASes on it, and drops the others before D443A's ranking:
   `[demo:d443f-compute-upf] EES-EDN src=172.23.0.8 edn=dn-b kept=[eas-b] dropped=[eas-a]`.
5. **The jobs.** The UE's EEC sends 10 jobs to the EAS eesd returned. Each needs 100 units of compute: 2 ms on an idle EAS (`ceil(100/50)`), 20 ms on eas-a after the load act (`ceil(100/5)`), against a 15 ms deadline.

In `sessions` mode upfd reports occupancy only, so upf-a, with no session, looks idle: the demo UE goes there, eesd keeps eas-a, and every job is answered late.

**Components:**
- **nextgcore**
  - upfd: the `demo-d443f-compute-upf` feature (the load file reader, the LCI source switch and seq, the metrics).
  - smfd: the `demo-d443f-compute-upf` feature (the `LCI peer=` and `select_upf` lines, `smf_d443f_upf_load{peer}`, `smf_d443f_select_total{chosen}`); the selection is the `compute-aware-upf` feature.
  - eesd: the `demo-d443f-compute-upf` feature (`ees.edn_policy`, `EES-EDN`, `eees_d443f_edn_total{edn}`), on top of D443A's `static` mode.
  - The compose stack `docker/rust/docker-compose.demo-d443f.yml` and `configs/demo-d443f/`.
- **nextgsim**
  - `nr-she-eas` with `demo-d443f-compute-upf`: `--load-file`, `--refresh-s`.
  - The UE's D443A EEC client (`demo-d443a-edge-budget`).
  - `scripts/demo/d443f-check.sh`, `d443f-verdict.sh`, `d443f-selftest.sh`, `d443f-reverts.sh`.

**Topology (compose):**

| Network | Members |
|---|---|
| core 172.23.0.0/24 | smfd .4, upf-a .7, upf-b .8, NRF .10, eesd .31, gNB .100, demo UE .101, tenant UE .103 |
| dn-a 10.61.0.0/24 | upf-a .2, eas-a .11 (uid 65531) |
| dn-b 10.62.0.0/24 | upf-b .2, eas-b .11 (uid 65532) |

smfd's pool is `UPF_PFCP_ADDR=upf-b,upf-a`. Each UPF runs `--max-sessions 10` (one session is 10 % of its metric) and does not masquerade toward its own dn, so each EAS sees the UE's own address. dn-a is reachable only through upf-a, dn-b only through upf-b.

## How to run it

```bash
NEXTGCORE_DIR=<nextgcore checkout> NEXTGSIM_DIR=<nextgsim checkout> \
NEXTGCORE_TAG=<core tag> NEXTGSIM_TAG=<sim tag> \
  scripts/demo/d443f-check.sh colocated-eas        # or sessions, order-flip, switch,
                                                   # upf-b-down, off, gates, caps
NEXTGCORE_DIR=... NEXTGCORE_TAG=... NEXTGSIM_TAG=... \
D443F_REVERT_SMF_IMAGE=nextgcore-rust/smf:<tag of an smfd built without features> \
  scripts/demo/d443f-reverts.sh                    # the four revert arms
scripts/demo/d443f-selftest.sh                     # the verdict on canned timelines, no docker
```

- **Images:**
  - `nextgcore-rust/<nf>:$NEXTGCORE_TAG` for the 11 NFs, with the 6G profile's features, plus `demo-d443f-compute-upf` on smfd and upfd, and `demo-d443a-edge-budget,demo-d443f-compute-upf` on eesd;
  - `nextgsim-gnb:$NEXTGSIM_TAG`;
  - `nextgsim-ue:$NEXTGSIM_TAG` from nextgcore's `deploy/eks/overlays/demo-d443a-edge-budget/Dockerfile.ue-d443a`, with nr-ue (`demo-d443a-edge-budget`), nr-cli and nr-she-eas (`demo-d443f-compute-upf`).
- **What an arm does, in order:**
  1. It brings up every service but the two UEs (they are in the compose profile `ues`; the check sets `COMPOSE_PROFILES=ues` so that the model holds them, and starts the rest by name).
  2. It waits until smfd is associated with every UPF of its pool, both EASes are registered, every d443f NF logs `DEMO MODE ACTIVE: ...d443f-compute-upf=<mode>`, and smfd has each UPF's first LCI.
  3. The load act, then its gate: upfd-a's and smfd's `LCI ... metric=90` (`colocated-eas`), or a 12 s wait (`sessions`: there is no change to wait for).
  4. The tenant UE, gated on its PDU session and on smfd's `LCI peer=upf-b metric=10`; then the demo UE, gated on its PDU session and its EEC; then 10 jobs, gated on the UE's `JOB job=10`.
  5. The verdict (below), on the logs from the start of the phase and the `/metrics` scrapes.
  6. On any exit, every service's log goes to `logs/`, and the stack is torn down (`D443F_KEEP=1` leaves it up).
  A gate that times out is a failure, but the run goes on, so the verdict still says what happened.
- **Timeouts:** the stack 180 s, an LCI gate 30 s, an attach 60 s, a job batch 60 s.
- **Evidence:** `$DEMO_ARTEFACTS/<arm>[+<revert>]/` (default `/tmp/demo-artefacts`): `logs/`, the phase's logs, `metrics/` (smf, upf-a, upf-b and ees before the load act, after it and at the end), `load-<act>.txt` (eas-a's load file as the EAS and as upf-a read it), `ps-list-<phase>.txt`, `rtt.csv`, `behaviour.txt`, `chain.txt`, `verdict.txt`, `meta.txt` (commits, image ids).
- **On kind:** nextgcore's `k8s/demo-check.sh` deploys the `demo-d443f-compute-upf` overlay, runs the base e2e, then the overlay's `scenario.sh`, which drives the same acts as the compose check. `deploy/eks/overlays/demo-d443f-compute-upf/verdict.sh` judges each phase with the B1-B4 and C1-C7 messages below (NextgCoreLab/nextgcore#2470):

  ```bash
  k8s/demo-check.sh d443f-compute-upf colocated-eas      # or sessions, off
  DEMO_VARIANT=upf-pod-restart \
    k8s/demo-check.sh d443f-compute-upf colocated-eas    # phase 1, delete upf-b's pod, phase 2
  ```

  Under Docker Desktop add `KIND_SKIP_INTERNET_TCP=true` (see the kind notes in Results). The artefacts go to `$OUT_ROOT/d443f-compute-upf/<mode>[+<variant>]/<UTC>/` (default `/tmp/eks-val/demos`): `verdict.txt`, `run.log`, `scenario.log`, `logs/`, and per phase `scenario/phase<n>/` with `behaviour.txt`, `chain.txt`, `verdict.txt`, `upf-map.txt`, the `/metrics` scrapes and, after the restart, `restart.txt`.
- **CI:** there is no demo job (operator decision, 2026-12-08). `d443f-selftest.sh` and the refusals of `d443f-check.sh` run in `test-harness.sh` on every PR.

### The verdict

`d443f-verdict.sh` judges one phase from its logs alone. The behaviour and the evidence chain are both always evaluated; neither hides the other.

**Behaviour (B1-B4)**, independent of the demo's own log lines:

| | What must hold (`colocated-eas`) |
|---|---|
| B1 | smfd's `PFCP Session Establishment: UPF=<addr>, UE IP=<demo ip>` names upf-b, and the `select_upf` before it was a real choice: not a pool of one, not a tie-break |
| B2 | upfd-b logged `Session established: ... UE_IP=Some(<demo ip>)`, upfd-a did not |
| B3 | eesd selected eas-b for the demo UE's jobs (the `eas=` of its `JOB` lines), and only eas-b logged `EAS-EXEC ... src=<demo ip>`. A failure gives both EASes' `EAS-EXEC` counts, and says `no job reached an EAS` when both are 0 |
| B4 | at least 8 of the 10 jobs `result=ok` on eas-b (8/10 tolerates jitter outliers) |

In `sessions` the expected side is upf-a and eas-a, and B4 needs at least 8 jobs answered late (a numeric `rtt`, not a lost packet) and at least 8 `EAS-EXEC ... compute=20ms` on eas-a. The demo UE's address comes from its log (`PDU Session 1 established with IP`), and the check confirms it on the UE's `uesimtun0` (`ps-list-<phase>.txt`).

**Evidence chain (C1-C7)**, matched by ids, not by cross-process order:

| | What must hold (`colocated-eas`) |
|---|---|
| C1 | eas-a: `LOAD eas=eas-a avlComp 50 -> 5` |
| C2 | upfd-a's `LCI metric=90 lci_seq=<s> (eas busy 90%, occupancy 0% of 10)` and smfd's `LCI peer=upf-a metric=90 seq=<s>`, paired by **equal seq**. In `sessions`: no non-zero load for upf-a in either log, and `smf_d443f_upf_load{peer="upf-a"} 0` |
| C3 | the tenant's `PFCP Session Establishment` on upf-b, then smfd's `LCI peer=upf-b metric=10` |
| C4 | `select_upf pool=2 candidates=[upf-b load=10 assoc=true, upf-a load=90 assoc=true] chosen=upf-b mode=colocated-eas reason=least-loaded`, then the demo UE's B1 line |
| C5 | `EES-EDN src=172.23.0.8 edn=dn-b kept=[eas-b] dropped=[eas-a]`, then `EES-SEL ac=ac-d443f src=static selected=[eas-b]` |
| C6 | upf-a's `upf_d443f_lci_fallback_total` did not grow from the load act on |
| C7 | smfd and both upfds run `d443f-compute-upf=<mode>`; eesd runs either mode (it behaves the same in both) |

`d443f-selftest.sh` makes 33 checks of the verdict on canned timelines built from the lines above: the seq pairing (a mismatched seq, two 90s from upfd-a with smfd's line first in its file, a 90 for another reason), every B outcome, an address that is a prefix of the demo UE's, both pool orders, C6 and C7. Each of 11 mutations of the verdict (pairing on any seq, no select-line reset, no address boundary, a 7/10 threshold, and others) fails it.

## Results

One local compose run per arm on 2026-12-18, on an Apple-silicon Mac (Docker Desktop, linux/arm64 images). nextgcore at `fccc010e`, the head of nextgcore#2458 (the compose stack); it differs from main `929a6439`, where it merged, only in upfd's test code, so the images were not rebuilt. nextgsim was at `11fc1272` plus this page's scripts. The lines quoted below are from those runs' `verdict.txt`, `chain.txt` and logs, with the timestamps cut.

| Arm | Demo UE on | Jobs on | Jobs | Verdict |
|---|---|---|---|---|
| `colocated-eas` | upf-b, `least-loaded` over upf-a load=90 | eas-b, compute 2 ms | 10/10 ok, rtt 4-7 ms | PASS |
| `sessions` | upf-a, `least-loaded` (0 against upf-b's 10) | eas-a, compute 20 ms | 10/10 late, rtt 23-26 ms | PASS |
| `order-flip` (pool upf-a,upf-b) | upf-b | eas-b | 10/10 ok, rtt 4-5 ms | PASS |
| `switch` phase 1 (`colocated-eas`) | upf-b | eas-b | 10/10 ok | PASS |
| `switch` phase 2 (`sessions`, same load) | upf-a | eas-a | 10/10 late | PASS |
| `upf-b-down` | upf-a, `only-associated` | eas-a | 10/10 late, rtt 22-25 ms | PASS |
| `off` | upf-a (no d443f anywhere) | eas-a | 10 ended | PASS |
| `gates` | smfd, upfd, eesd and nr-she-eas refuse `mode: bogus` | | | PASS |
| `caps` | no new listener, load file read-only in upfd, own uid and volume per EAS; both EASes register again after the recreate (a later run, with the `--no-deps` recreate) | | | PASS |

### On kind

One run per arm, plus a repeat of `off`, `colocated-eas` and `upf-pod-restart`, on 2026-12-18 by NextgCoreLab/nextgcore#2466, on its PR head `fd6c28f6` (NextgCoreLab/nextgcore#2470).

- **Cluster:** kind `kind-nextg-demo`, kindest/node v1.34.0, one node, under Docker Desktop on a Mac (8 CPU, 16 GB).
- **Images:** the core images were built at nextgcore `9e139f69`, main with NextgCoreLab/nextgcore#2464; the sim images were built at nextgsim `99a60949`.

| Run | What the phase shows | Verdict |
|---|---|---|
| base 6G, 5G, EPC profiles | the base e2e of each profile | PASS, PASS, PASS |
| `sessions` | B1-B4 and C1-C7: the demo UE on upf-a; 10/10 jobs answered late by eas-a, each `compute=20ms` | PASS |
| `colocated-eas`, run 1 | B1-B4 and C1-C7 passed: the demo UE on upf-b; 10/10 jobs `result=ok` on eas-b. The base e2e before the scenario lost 1 of 10 pings | FAIL (base e2e, NextgCoreLab/nextgcore#2477) |
| `colocated-eas`, run 2 | the same | PASS |
| `off`, run 1 | the 15 off checks passed; the base e2e lost 1 of 10 pings | FAIL (base e2e, NextgCoreLab/nextgcore#2477) |
| `off`, run 2 | the 15 off checks | PASS |
| `colocated-eas` + `upf-pod-restart`, twice | phase 1, then upf-b's pod is deleted, then phase 2 on the new pod, both with B1-B4 and C1-C7 | PASS, PASS |

**upf-pod-restart.** In both runs the new upf-b pod came up at a new address (10.244.0.118 to 10.244.0.122, then 10.244.0.189 to 10.244.0.193).
- eesd re-resolved it 2.3 s and 1.6 s after the pod was Ready, for example `edn_policy source upf-b-pods.nextg-demo.svc.cluster.local -> {10.244.0.122}`.
- smfd re-resolved the UPF hostname and associated with the new pod.
- The new eas-b's key was accepted, and it registered.
- Nothing fell back. eesd's `eees_d443f_edn_total{edn="unmapped"}` stayed 0 and upf-a's `upf_d443f_lci_fallback_total` stayed 15; the new upf-b's was 0.

**Kind notes:**
- **Kind's `off` is not compose's `off`.** The overlay adds D443A's block only when the mode is not `off`, so on kind `off` means no demo anywhere: nr-she-eas refuses to run without the demo, no NF logs a d443f line or serves a d443f series, the UE runs no EEC, and eesd serves no `/metrics` at all. Compose's `off` keeps D443A on.
- **The UPFs are pods.** smfd names them `upf-a-pods` and `upf-b-pods.nextg-demo.svc.cluster.local`. The verdict reads their pod addresses and those names from each phase's `upf-map.txt`, and a map that does not name both UPFs fails the verdict.
- **The deploy-time UE is released first.** The base UE attaches at deploy, before any load act, and smfd places it on upf-b (a tie-break at load 0). The scenario deregisters it, waits for upf-b's LCI to fall to 0, and scales it to 0 before anything else.
- **Phase 2 of `upf-pod-restart` does no load act.** eas-a's load lives in another pod and outlasts upf-b's restart. Phase 2 checks that the load still reads `avl_comp=5` and that smfd's gauge for upf-a is still 90; C4 shows `upf-a load=90` at the demo UE's selection.
- **Environment, outside every verdict:** under Docker Desktop the base e2e's `curl https` over the UE's interface fails, because inbound internet TCP arrives with bad checksums (NextgCoreLab/nextgcore#2325). With `KIND_SKIP_INTERNET_TCP=true`, `demo-check.sh` records it as SKIPPED (environment) and leaves it out of the verdict. It skips only when the curl is the e2e's only failure, so the two runs that also lost a ping still failed.
- **Fixed since: the ping loss.** In 3 of 20 runs the base e2e's `ping -I uesimtun0` to 8.8.8.8 lost 1 of 10 echoes, so the two runs above failed, and both arms passed on their repeat. These runs predate NextgCoreLab/nextgcore#2479, which closed NextgCoreLab/nextgcore#2477. The cause on this Mac was the host's Wi-Fi path: the echoes were lost beyond the cluster, and the Mac itself lost echoes to the internet and to its own LAN gateway. NextgCoreLab/nextgcore#2479 adds no loss tolerance. The base e2e now first pings the UPF pods' host IPs over the UE's interface at 0 % loss, which crosses the UE, the gNB, N3, the UPF and N6 with nothing outside the cluster, and fails loudly otherwise. Only after that passes does it retry a lossy internet burst, at most once, and it tags both bursts' loss with NextgCoreLab/nextgcore#2477.

### colocated-eas: the success signal

smfd, in order (timestamps cut):

```text
LCI peer=upf-b metric=0 seq=1797594921
LCI peer=upf-a metric=0 seq=1797594921
LCI peer=upf-a metric=90 seq=1797594931
select_upf pool=2 candidates=[upf-b load=0 assoc=true, upf-a load=90 assoc=true] chosen=upf-b mode=colocated-eas reason=least-loaded
PFCP Session Establishment: UPF=172.23.0.8:8805, UE IP=10.45.0.2
LCI peer=upf-b metric=10 seq=1797594941
select_upf pool=2 candidates=[upf-b load=10 assoc=true, upf-a load=90 assoc=true] chosen=upf-b mode=colocated-eas reason=least-loaded
PFCP Session Establishment: UPF=172.23.0.8:8805, UE IP=10.45.0.3
LCI peer=upf-b metric=20 seq=1797594951
```

upfd-a: `LCI metric=90 lci_seq=1797594931 (eas busy 90%, occupancy 0% of 10)`, the pair of smfd's third line by seq. eesd: `EES-EDN src=172.23.0.8 edn=dn-b kept=[eas-b] dropped=[eas-a]`, then `EES-SEL ac=ac-d443f src=static selected=[eas-b] budget=[eas-b=10] deadline=15 result=201` for each of the 10 jobs. eas-b: `EAS-EXEC job=1 src=10.45.0.3 eas=eas-b reqComp=100 avlComp=50 compute=2ms`, and nine more.

### sessions: the baseline

smfd: `select_upf pool=2 candidates=[upf-b load=10 assoc=true, upf-a load=0 assoc=true] chosen=upf-a mode=sessions reason=least-loaded`. The tenant before it was a tie-break (both at 0, the pool order chose upf-b), which the verdict does not count as the demo UE's choice. upfd-a logged only `LCI metric=0 lci_seq=1797595044 (occupancy 0% of 10)`; smfd's gauge stayed `smf_d443f_upf_load{peer="upf-a"} 0`. eesd kept eas-a (`EES-EDN src=172.23.0.7 edn=dn-a kept=[eas-a] dropped=[eas-b]`); eas-a ran every job with `compute=20ms`; the UE logged 10 `result=deadline-miss` at 23-26 ms.

### switch, upf-b-down, order-flip

- **switch:** after phase 1, the UEs are removed, both UPFs and smfd are restarted in `sessions`, eas-a keeps its load (`avl_comp=5` in `load-switch.txt`), and the UEs start again. Phase 2's demo UE went to upf-a and eas-a. eesd and the EASes are not restarted: eesd behaves the same in both modes, and eas-a's load must stand into phase 2.
- **upf-b-down:** smfd logged `Marking PFCP association with 172.23.0.8:8805 as DOWN` within the 60 s gate, then `select_upf pool=2 candidates=[upf-b load=0 assoc=false, upf-a load=90 assoc=true] chosen=upf-a mode=colocated-eas reason=only-associated`. upf-b's stored load stays at its last value while it is down; the selection skips it on `assoc=false`.
- **order-flip:** `candidates=[upf-a load=90 assoc=true, upf-b load=10 assoc=true] chosen=upf-b`: the pool order does not decide.

### The revert arms

Each changes the stack only, and the check is the arm's own; each must fail on its behaviour. All four did (`d443f-reverts.sh`):

| Revert | Under | What changes | The check failed with |
|---|---|---|---|
| `no-edn-map` | `colocated-eas` | eesd without `ees.edn_policy` (it logs `edn filter: on, but no ees.edn_policy: every selection is unfiltered`) | `B3: eesd selected eas-a for the demo UE's jobs, expected eas-b (EAS-EXEC from 10.45.0.3: eas-a 0, eas-b 0; no job reached an EAS)`: unfiltered, the AC profile's order picks eas-a |
| `single-upf` | `colocated-eas` | the pool is upf-b alone | `B1: single UPF: the demo UE's select_upf had a pool of one, so no load decided it` |
| `garbage-load` | `colocated-eas` | after the LCI gate, eas-a SIGSTOPped and its load file replaced by `avl_comp=five ...` | `B1: demo UE on upf-a (172.23.0.7), expected upf-b (172.23.0.8)`: upfd-a fell back to occupancy (`eas load unusable: malformed`); B3 follows with `eesd selected eas-a ... eas-a 0, eas-b 0; no job reached an EAS` |
| `no-compute-feature` | `order-flip` | smfd built without `compute-aware-upf`, no d443f block | `B1: demo UE on upf-a (172.23.0.7), expected upf-b (172.23.0.8)`: the first associated UPF of the pool |

In `no-edn-map` and `garbage-load` no job executes on either EAS, by construction, not by a fault of the check:
- **no-edn-map:** the demo UE is on upf-b, and dn-a is reachable only through upf-a, so its jobs to eas-a get no answer (`result=deadline-miss (no answer from 10.61.0.11:9471 in 1s)`).
- **garbage-load:** eas-a is SIGSTOPped so that it cannot rewrite its load file, so it answers nothing.

In `no-compute-feature` eas-a is reachable and running, so B3 reports `eas-a 10, eas-b 0`.

### off, gates, caps

- **off** (`D443F_MODE=off`: no d443f block anywhere, no load file): no `d443f-compute-upf` line in any NF's log, no d443f series in any `/metrics`, eesd's banner `d443a-edge-budget=static` alone, eas-a writes no load file; both UEs got sessions and the 10 jobs ended. The demo UE went to upf-a: the 6G build still selects on the occupancy LCI.
- **gates:** each of smfd, upfd, eesd and nr-she-eas, run alone with `mode: bogus`, exits with `demo config: unknown mode "bogus" for demo "d443f-compute-upf" (known modes ["colocated-eas", "sessions"])`.
- **caps:** `touch` in upf-a's and upf-b's `/run/d443f` fails (read-only file system); eas-a runs as uid 65531 and eas-b as 65532, each owning its 0644 load file; each EAS and each UPF mounts only its own load volume. Recreated with no d443f block (`--no-deps`), both EASes register with the NRF again. Every NF's `ss -ltnu` is the same with d443f on and off, for example upfd `127.0.0.1:9090`, `:2152`, `:8805`; eesd `:7777`, `:9090`.

## Honesty labels and limitations

- **Non-normative.** Four choices here are the demo's, not 3GPP's:
  - **Compute in the LCI.** TS 29.244 §6.2.3.3.2.2 leaves the Load Metric's computation to the implementation ("used capacity ... memory/CPU usage"); folding a co-located EAS's busy % into it is this demo's choice.
  - **LCI on the heartbeat.** TS 29.244 piggybacks Load Control Information on PFCP request and response messages (§6.2.3.2), and its Heartbeat Request IE table has none. nextgcore's `compute-aware-upf` carries it on the heartbeat.
  - **EDN by peer address.** eesd maps the request's source (the UPF that masqueraded it) to a data network. It stands in for UE location through core capabilities, N6 tunnel information via the NEF, or DNAIs. It is used for policy only, never for authorisation.
  - **Distinct EASIDs.** eas-a and eas-b have different EASIDs, so that the AC profile can name both; per TS 23.558 §7.2.4 all instances of one application share an EASID.
- **Dropped:** per-UPF pools. One pool of two UPFs, in a fixed order, is the whole selection.
- **The load is told, not measured.** `--load 5` and SIGUSR1 set eas-a's available compute; the job's compute is a sleep of `ceil(reqComp/avlComp)` ms.
- **Herding.** Every session that starts within one heartbeat period (10 s) sees the same loads.
- **Start-up fallback.** Each EAS starts after its UPF (compose `depends_on`: it reaches the NRF and eesd through its UPF), so upfd's first heartbeat can find no load file yet: in every run `upf_d443f_lci_fallback_total{why="missing"}` was 1 before the load act. The plan's acceptance asked for 0 at the end of `colocated-eas`; the check asserts instead that it does not grow from the load act on (C6).
- **RTT.** On this Mac the jobs' RTT was 4-7 ms on an idle eas-b, against D443A's 8-11 ms on devtest1 EKS (historical).
- **A recreated EAS was refused a token by the NRF before NextgCoreLab/nextgcore#2463 closed.** The three causes were:
  1. Recreating a service without `--no-deps` re-ran the `configs` one-shot, which detached the NRF's nested mounts (`invalid_client`).
  2. The NRF did not re-read a key that was already published when it started (`invalid_client`).
  3. The detached certificate mount stopped eesd's stand-in registration loop (`invalid_scope` after the next NRF restart).

  NextgCoreLab/nextgcore#2465 fixes causes 1 and 3, and NextgCoreLab/nextgcore#2464 fixes cause 2; kind's `upf-pod-restart` relies on NextgCoreLab/nextgcore#2464 for the new eas-b's key. The compose results above predate both fixes, and the check still recreates services only with `--no-deps` and never restarts the NRF.
- **Not run:** the compose arms have not run on Linux. On kind, `switch`, `upf-b-down`, `order-flip`, `gates`, `caps` and the revert arms have no counterpart; they run on compose only.

## References

### 3GPP specifications
- TS 23.501 §6.3.3.3, *Selection of an UPF for a particular PDU Session*: the SMF may consider the UPF's dynamic load, among other things.
- TS 29.244 §6.2.3, *Load Control Procedure*: §6.2.3.2, *Principles* (Load Control Information piggybacked on PFCP messages, to augment UP function selection); §6.2.3.3.2.1, *Load Control Sequence Number*; §6.2.3.3.2.2, *Load Metric* (its computation left to implementation).
- TS 24.558 §5.2.2.2, *Eees_EECRegistration_Request*: with the EAS selection request indication, the EES selects from the matching EASs "based on EES local policies", where the EDN filter sits.
- TS 23.558 §7.2.4, *Edge Application Server ID (EASID)*.

### Tickets and pull requests
- Demo ticket: NextgCoreLab/nextgsim#476; program anchor NextgCoreLab/nextgsim#458.
- Built by: NextgCoreLab/nextgcore#2444 (the request's peer address, nextgcore#2321), NextgCoreLab/nextgcore#2451 (upfd), NextgCoreLab/nextgcore#2452 (smfd), NextgCoreLab/nextgcore#2450 and NextgCoreLab/nextgcore#2454 (eesd), NextgCoreLab/nextgcore#2456 and NextgCoreLab/nextgcore#2457 (upfd's session ceiling), NextgCoreLab/nextgcore#2458 (the compose stack and kind overlay), NextgCoreLab/nextgcore#2470 (the kind scenario and verdict, NextgCoreLab/nextgcore#2466), NextgCoreLab/nextgsim#749, NextgCoreLab/nextgsim#750 and NextgCoreLab/nextgsim#751 (nr-she-eas's load file).
- Fixed for this demo: NextgCoreLab/nextgcore#2463, by NextgCoreLab/nextgcore#2464 (nrfd re-reads a rotated key) and NextgCoreLab/nextgcore#2465 (the compose configs re-run and the EES stand-in loop); NextgCoreLab/nextgcore#2477 (the base e2e's ping loss on kind), by NextgCoreLab/nextgcore#2479 (the in-cluster ping at 0 % loss first, then at most one internet retry; no tolerance added). Environment: NextgCoreLab/nextgcore#2325 (kind's internet TCP under Docker Desktop).
- Builds on D443A: [D443A](d443a-edge-budget.md), NextgCoreLab/nextgsim#471.
