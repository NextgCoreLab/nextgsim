# D443A: the EES picks the edge server on a UPF-measured comm + compute budget

> Non-normative demo. It **proves the loop, not the estimation**: the delays are injected (netem), the compute is a sleep stand-in.

## Purpose

Show core developers that eesd's EAS choice follows the delay the UPF measured plus the EAS's compute, even when no EAS changes its advertisement.

**Success signal:** after netem is added on eas-local's path, eesd logs `EES-SEL ... src=upf-n3+upf-n6 selected=[eas-regional]`, and eas-local's registration stays byte-identical. The same act with exposure off (`src=static`) keeps eas-local, and the UE logs `deadline-miss`.

**Not the point:** delay estimation or ML.

Anchor: nextgsim#471. Program: nextgsim#458.

## How it works

```mermaid
sequenceDiagram
  participant UE as UE (EEC)
  participant G as gNB
  participant U as upfd
  participant M as smfd
  participant E as eesd
  participant X as EAS sidecars (dn)
  X->>E: Eees_EASRegistration (endPt, svcKpi maxRespTime, avlComp)
  E->>M: Nsmf_EventExposure_Subscribe QOS_MON (anyUeInd, PERIODIC, QoSMonitoring)
  M->>U: PFCP Association Update (N6 Delay Measurement Control, 3 endpoints, STAMP :8620)
  M->>U: PFCP Session Modification (QoS Monitoring per QoS flow)
  U->>G: QMP (GTP-U) and the gNB's answer
  U->>X: STAMP test packets (RFC 8762)
  U->>M: Session Report (QoS Monitoring Report), Node Report (N6DR)
  M->>E: Nsmf_EventExposure_Notify QOS_MON (rtDelays + vendorSpecific-032473.n6Delays)
  UE->>E: Eees_EECRegistration (easSelReqInd, AC profile, reqComp)
  E->>UE: 201 discoveredEas ranked on rt + 2·N6 + ceil(reqComp/avlComp), or 404
  UE->>X: the job, over uesimtun0
```

**Components:**
- **nextgcore**
  - upfd: UN6DM (STAMP Session-Sender) and QFQM (QMP).
  - smfd:
    - N6 delay measurement by configuration (nextgcore#1502);
    - QOS_MON exposure (nextgcore#1390);
    - with the demo on, the labelled `n6Delays` member in QOS_MON.
  - eesd:
    - the QOS_MON consumer;
    - `measured-budget` ranking with a deadline of 15 ms (EES local policy);
    - the labelled `achievableLatency`;
    - a 404 when no EAS fits;
    - the token-less notify is admitted on its path token (nextgcore#1525).
- **nextgsim**
  - `nr-she-eas`, three EAS sidecars: EDGE-3 registration, the STAMP reflector and the job listener.
  - The UE's EEC client: EDGE-1 registration with `easSelReqInd`, then the job on the first `discoveredEas`, or on-device on a 404.
  - `nr-cli <ue> she-offload job|status`.
  - Their `eees-*` tokens name the EES instance (#596): `ees.nf_instance_id` on each EAS, `eec.ees_nf_instance_id` on the UE, sent as `targetNfInstanceId`. The EES is not a TS 29.510 NF type, and since nextgcore#1753 the NRF mints no token for the type "EES". Without the setting, every EAS registration loops on `invalid_request`.

**Toggles (nextgsim#458):**
- Cargo features `demo-d443a-edge-budget` on eesd, smfd, nextgsim-she and nextgsim-ue, plus the `demo:` block with key `d443a-edge-budget`.
- Modes `measured-budget | static`. An unknown mode fails startup.
- In the devtest1 EKS runs (historical), eesd and smfd switched by config plus restart. The UE switches at runtime with `nr-cli <ue> demo d443a-edge-budget set mode=...` (audited). The UE's mode changes only the `mode=` it logs and reports in its JOB lines: the ranking is eesd's.

## Components

| Component | Repo / crate | Role in this demo | Gate (feature / config) |
|---|---|---|---|
| eesd | nextgcore `nextgcore-eesd` | The EES: subscribes to QOS_MON at smfd, ranks the matching EASes on `rtDelays[0] + 2·N6 + ceil(reqComp/avlComp)` (`measured-budget`) or on `maxRespTime` (`static`), filters on the 15 ms local-policy deadline, answers 404 when no EAS fits, and serves `/metrics` | feature `demo-d443a-edge-budget`; `demo.d443a-edge-budget.enabled`; `ees.edge_budget` (`smf_uri`, `deadline_ms`) |
| smfd | nextgcore `nextgcore-smfd` | Provisions N6 delay measurement over the N4 association (nextgcore#1502), provisions per-QoS-flow QoS monitoring for a QOS_MON subscription (nextgcore#1390), and, with the demo on, adds `vendorSpecific-032473.n6Delays` to each QOS_MON notification | base; `smf.n6_delay_measurement`; feature `demo-d443a-edge-budget` and `demo.d443a-edge-budget.enabled` for `n6Delays` |
| upfd | nextgcore `nextgcore-upfd` | UN6DM: STAMP Session-Sender toward the three EAS endpoints, N6DR Node Reports. QFQM: QMP on the monitored flow, Session Reports. `--nat-exclude` keeps the UE's own address toward dn | base; `--n6-delay-measurement`, `--qos-flow-monitoring`, `--nat-exclude` (or `UPF_N6_DELAY_MEASUREMENT`, `UPF_QOS_FLOW_MONITORING`, `UPF_NAT_EXCLUDE`); all off by default |
| amfd | nextgcore `nextgcore-amfd` | Relays smfd's N1N2MessageTransfer, which carries the N2 QoS Monitoring Request, to the gNB | base |
| nrfd | nextgcore `nextgcore-nrfd` | Issues the EASes' and the EEC's `eees-*` tokens against the labelled stand-in EES profile, and eesd's 5GC token as an AF (oauth2 arm) | base |
| gNB | nextgsim `nextgsim-gnb` | Answers the UPF's QMP on N3 for the flow the SMF asked it to monitor, and states its RAN delay | base; `qos_monitoring.enabled`, `qos_monitoring.ran_dl_delay_ms` / `ran_ul_delay_ms` (off by default) |
| EAS sidecar | nextgsim `nextgsim-she` (`nr-she-eas`) | Three EASes: EDGE-3 registration, the KPI merge-patch on SIGUSR1, the RFC 8762 STAMP reflector and the job listener | feature `demo-d443a-edge-budget`; refuses to start unless `demo.d443a-edge-budget.enabled`; `ees.nf_instance_id` |
| UE EEC client | nextgsim `nextgsim-ue` (with `nextgsim-she`) | EDGE-1 registration with `easSelReqInd` over the PDU session, then the job on the first `discoveredEas`, or on the device on a 404; `nr-cli <ue> she-offload` | feature `demo-d443a-edge-budget`; `demo.d443a-edge-budget.enabled`, `she_enabled`, an `eec:` block (`eec.ees_nf_instance_id`) |
| Kubernetes overlay (`deploy/eks/overlays/demo-d443a-edge-budget`; used for the historical devtest1 runs) | nextgcore | The EKS arms (`run-arms.sh`, `scenario.sh`, `analyze.py`) | demo harness |
| Compose stack and check | nextgcore `docker/rust/docker-compose.demo-d443a.yml`; nextgsim `scripts/demo/d443a-check.sh` | The compose stack and its check | demo harness |

### Interfaces and procedures

| Interface | Procedure or service operation | 3GPP reference |
|---|---|---|
| EDGE-3 (EAS → eesd) | Eees_EASRegistration_Request; Eees_EASRegistration_Update (merge-patch of `svcKpi.avlComp`) | TS 29.558 §5.2.2.2, §5.2.2.3 |
| EDGE-1 (UE EEC → eesd) | Eees_EECRegistration_Request with `easSelReqInd`; the EES selects from the matching EASes by local policy | TS 24.558 §5.2.2.2 |
| Nsmf (eesd → smfd) | Nsmf_EventExposure_Subscribe, event QOS_MON, `anyUeInd`, PERIODIC | TS 29.508 §4.2.3.2 |
| Nsmf (smfd → eesd) | Nsmf_EventExposure_Notify QOS_MON (`rtDelays`), plus the vendor-specific `n6Delays` member | TS 29.508 §4.2.2.2; TS 29.500 §6.6.3 |
| N4 (smfd ↔ upfd) | Association Update with N6 Delay Measurement Control Information; Node Report (N6DR) | TS 29.244 §5.33.8.2, §5.33.8.3 |
| N4 (smfd ↔ upfd) | Session Modification with QoS Monitoring per QoS flow Control Information; Session Report (QoS Monitoring Report) | TS 29.244 §5.24.4.1, §5.24.4.3 |
| N11 (smfd → amfd) | Namf_Communication_N1N2MessageTransfer (N2 PDU Session Resource Modify Request Transfer) | TS 29.518 §5.2.2.3.1 |
| N2 (amfd → gNB) | PDU Session Resource Modify, with the QoS Monitoring Request in the QoS Flow Level QoS Parameters | TS 38.413 §8.2.3, §9.3.1.12 |
| N3 (upfd ↔ gNB) | QoS Monitoring Packet (QMP) in the PDU Session Container, and the gNB's answer | TS 38.415 §5.5.3.8 |
| N6 (upfd → EAS) | STAMP test packets and their reflection | none (RFC 8762) |

## How to run it

**EKS (devtest1, namespace nextg-demo):**

> **Historical.** These runs used the devtest1 EKS cluster, which was retired on 2026-12-06. The supported Kubernetes path is now a local kind cluster (nextgcore `k8s/`; nextgcore#1346, nextgcore#2325).

```bash
CORE_SRC=<clean nextgcore> SIM_SRC=<clean nextgsim> \
  deploy/eks/overlays/demo-d443a-edge-budget/run-arms.sh            # every arm
flock /tmp/eks-nextg-demo.lock k8s/demo-check.sh d443a-edge-budget measured-budget
```

**Compose** (nextgcore's `docker/rust/docker-compose.demo-d443a.yml`, the same topology; a nextgcore with NextgCoreLab/nextgcore#2571):

```bash
NEXTGCORE_DIR=<nextgcore checkout> NEXTGSIM_DIR=<nextgsim checkout> \
NEXTGCORE_TAG=<core tag> NEXTGSIM_TAG=<sim tag> \
  scripts/demo/d443a-check.sh main         # preflight, the stack, every act
NEXTGCORE_DIR=<nextgcore checkout> NEXTGSIM_TAG=<sim tag> \
  scripts/demo/d443a-check.sh preflight    # the delay preflight only (in the nextgsim-ue image)
```

- **Images:** `nextgcore-rust/<nf>:$NEXTGCORE_TAG` for the 11 NFs (the 6G profile's features, eesd and smfd with `demo-d443a-edge-budget`), `nextgsim-gnb:$NEXTGSIM_TAG` (nr-gnb with `demo-d443a-edge-budget`), and `nextgsim-ue:$NEXTGSIM_TAG` from nextgcore's `deploy/eks/overlays/demo-d443a-edge-budget/Dockerfile.ue-d443a` (nr-ue and nr-she-eas with `demo-d443a-edge-budget`, nr-cli, nr-delay-relay). The tags default to `latest`.
- **Delays:** `nr-delay-relay`, in userspace, adds half of each delay in each direction, so the round trips are those netem gave, and the host needs no `sch_netem`. Each EAS container runs one for its distance, and `n3-relay` runs one in front of the gNB's N3 for Act 3. An EAS then logs a UE a.b.c.d as 127.b.c.d. `D443_NETEM=required` uses tc netem instead, on a host that has it. The check's last line says which: `delay=relay` or `delay=netem`.
- **What `main` does, in order:**
  1. It asserts that the stack publishes no port and uses no host networking (`docker compose config`).
  2. It checks, in an eas-local container (`compose run --no-deps`, before the stack is up), that `nr-delay-relay` runs. With `D443_NETEM=required` it runs nextgcore's `docker/rust/configs/demo-d443a/netem-preflight.sh` there, which fails by name: "NET_ADMIN missing" or "sch_netem missing".
  3. It brings the stack up with eas-local on `--load 5`, and waits for the three EAS-REG lines, eesd's first QOS_MON and the EEC.
  4. It runs Acts 1 to 3 and the load act. Each act is asserted only on lines logged after the act began. Act 2 waits for a QOS_MON that carries the new delay before it sends jobs. At the end no EAS's relay may have exited, and N3 must have gone through its relay both ways.
  5. On any exit, it captures every service's log into `$DEMO_ARTEFACTS` (default `/tmp/demo-artefacts`) and tears the stack down (`D443A_KEEP=1` leaves it running). `preflight` tears down what `compose run` created, pass or fail.
- **Mode:** the check asserts the measured-budget arm only. The compose file also takes `D443A_MODE=static`, but `d443a-check.sh main` then fails at Act 1 (`src=static`): that is its revert check. The check starts eas-local with `EAS_LOCAL_ARGS="--load 5"`, whatever the environment says.
- **CI:** the `demo-d443a` job (schedule, or dispatch with `only_job=demo-d443a`) builds the images from a pinned nextgcore and this repository's HEAD, and runs `d443a-check.sh main`. It has not run yet.

## Results

Two sources:
- **Compose**, the main arm on the merged mains (2026-12-07): one run in full, and the budgets of two more. It is the last subsection, [Compose: main on the merged mains](#compose-main-on-the-merged-mains).
- **devtest1 EKS (historical)**, every arm. Everything else in this section comes from it.

> **Historical.** These runs used the devtest1 EKS cluster, which was retired on 2026-12-06. The supported Kubernetes path is now a local kind cluster (nextgcore `k8s/`; nextgcore#1346, nextgcore#2325).

Every EKS number and excerpt comes from **run 8** on devtest1 (namespace nextg-demo, one arm per hold of the EKS lock, torn down after each). The two exceptions are the oauth2 and no-upf-qos arms, which come from **run 10** (below). Run 8 is the first run with:
- the revert arms;
- the restart flip and the oauth2 arm;
- a uid of its own for each EAS;
- a netem-only Act 3;
- the module record on both nodes.

The analyzer is nextgcore#1555's `analyze.py`.

**Images** (new tags):
- core NFs: `nextg/*:demo-d443a-edge-budget-f468351a73b3`. This is nextgcore#1555's branch with nextgcore main (`d1028994`, nextgcore#1581 included) merged in; the branch's own Rust change is doc comments in `edge_budget.rs`.
- gnb, ue and nr-she-eas: `nextg/{gnb,ue}:demo-d443a-edge-budget-8eb6e19f5d37`, from nextgsim main `8eb6e19`. This page is docs only.

**Run 10** reruns the two arms that power-cycle the UE, oauth2 and no-upf-qos. It used new images:
- core: `nextg/*:demo-d443a-edge-budget-620372cc40ba`. This is nextgcore#1555's branch with nextgcore main merged in, including nextgcore#1669, the fix for nextgcore#1648: smfd's Namf requests now carry the NRF token.
- sim: `nextg/{gnb,ue}:demo-d443a-edge-budget-00394912afb8`, from nextgsim main `0039491`.

Its harness, at `c8824872`, waits for the old UE pod to be gone before it captures anything, and records the UE pod at every snapshot. Without that, run 9's oauth2 arm (20261117T074344Z) read a terminating pod's log at the warm snapshot. Run 9 is superseded.

**Artefacts:** `/tmp/eks-val/demos/d443a-<arm>/d443a-edge-budget/<mode>[+<arm>]/<run>/` on the validation host. Each run has its `verdict.txt` (demo-check), `scenario/analyze.txt`, `scenario/meta.txt` and the per-act captures.

| Arm | Run | demo-check | analyze.py | Modules before the first tc: upf node / gnb node |
|---|---|---|---|---|
| main | 20261117T004851Z | PASS | HOLDS (15 checks; accuracy advisory 10/10) | 0-234: sch_netem / 13-23: sch_netem, sch_prio, cls_u32 |
| static | 20261117T024119Z | PASS | HOLDS (13) | 0-234: sch_netem / 22-121: all three |
| restart-flip | 20261117T014602Z | PASS | HOLDS (13) | 0-234: sch_netem / 29-194: all three |
| gates | 20261117T025006Z | PASS | HOLDS (5) | 0-234: sch_netem / 22-121: all three |
| off | 20261117T025723Z | PASS (0 banner lines, 0 `[demo:` lines, 0 `nextg_demo_enabled` series) | HOLDS (3) | 0-234: sch_netem / 23-254: none |
| no-kpi-patch (revert) | 20261117T030329Z | PASS | HOLDS: `load` FAILs, as required | 0-234: sch_netem / 13-23: all three |
| no-qos-mon (revert) | 20261117T005832Z | PASS | HOLDS: `act2` and `act3` FAIL, as required | 0-234: sch_netem / 13-23: all three |
| wrong-callback-token (revert) | 20261117T011327Z | PASS | HOLDS: `act2` and `act3` FAIL, as required | 0-234: sch_netem / 29-194: all three |
| no-upf-qos (revert) | 20261117T080720Z (run 10) | PASS | HOLDS: `act2` and `act3` FAIL, as required | 0-234: sch_netem / 22-121: all three |
| bind-eth0 (revert) | 20261117T013807Z | PASS | HOLDS: `act1` FAILs, as required | 0-234: sch_netem / 22-121: all three |
| oauth2 | 20261117T075659Z (run 10) | PASS | HOLDS (16 checks; accuracy advisory 10/10) | 0-234: sch_netem / 29-194: all three |

The nodes are `ip-10-10-<x>-<y>`. "sch_netem" means that sch_netem was loaded and sch_prio and cls_u32 were absent.

Two checks pass in every arm but off: `caps` and `eas_isolation`.
- `caps` reads the deployed pod specs. It finds exactly NET_ADMIN, SYS_ADMIN, SETUID and SETGID on she-eas, and NET_ADMIN only on the gNB's netem sidecar. Both have `drop: [ALL]`, and neither is privileged or allows privilege escalation.
- `eas_isolation` reads `scenario/eas-keys.txt`, here from main:
  ```
  eas-local uid=65531 keydir=700:65531 jwk=644:65531 cross_uid=65532 cross=denied
  eas-regional uid=65532 keydir=700:65532 jwk=644:65532 cross_uid=65533 cross=denied
  eas-cloud uid=65533 keydir=700:65533 jwk=644:65533 cross_uid=65531 cross=denied
  ```
  `caps` also passes in the off arm.

### main (measured-budget): the success signal

**Start-up.** Each EAS makes its own CCA key, and the scenario puts the public JWKs into the NRF's trust ConfigMap. Until the NRF pod sees the updated ConfigMap, the NRF refuses the EASes' tokens (`status 400, error Some("invalid_client"); retrying`), and they retry until it trusts them.

**Measurements in place before Act 1:**
- smfd's `smf_n6_delay_ms{endpoint,stat="avg"}`: eas-local 3, eas-regional 4, eas-cloud 21 ms (the emulated distances are 4, 6 and 40 ms one way, on each EAS's egress only).
- The association order (`assoc_order`): smfd's log has the Association Update at line 33 and the QoS monitoring Session Modification at line 61:
  ```
  UPF 10.10.10.74:8805 accepted N6 Delay Measurement Control Information x1 (Association Update, TS 29.244 §5.33.8.2)
  ref=1: QoS monitoring of QFI 9 requested from the UPF: SRR 1, Periodic every 2 s (QOS_MON subscription 6c5f1773-dc68-401f-a6de-02a122b74582)
  ```
- QOS_MON from smfd, admitted token-less on its path token:
  ```
  [demo:d443a-edge-budget] QOS_MON rt=3 ms n6=[10.60.0.11=3ms,10.60.0.12=4ms,10.60.0.13=21ms]
  ```

**Act 1.** 10 jobs, all on eas-local and all within the deadline. EAS-EXEC shows the UE's own address (`src=10.45.0.2`, kept by `UPF_NAT_EXCLUDE`).
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-local,eas-regional] budget=[eas-local=11,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
JOB job=1 eas=eas-local rtt=9 predicted=11 src=upf-n3+upf-n6 deadline=15 mode=measured-budget result=ok
```
Prediction: all 10 jobs are within max(3 ms, 25 %) of the measured rtt (predicted 11, measured 9; advisory). The prediction is at or above the measurement because `rtDelays` includes the gNB's stated 1 + 1 ms RAN delay, which the simulated radio never incurs.

**Act 2.** netem on eas-local's path goes from 4 to 20 ms one way, and smfd then reports `smf_n6_delay_ms{endpoint="10.60.0.11",stat="avg"} 11`. During the act, eas-local logged no EAS-REG and no KPI-PATCH, and eesd merge-patched nothing, so eas-local's registration stayed byte-identical.
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-regional] budget=[eas-local=27,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
JOB job=11 eas=eas-regional rtt=11 predicted=13 src=upf-n3+upf-n6 deadline=15 mode=measured-budget result=ok
```
All three Act 2 jobs (11-13) ran on eas-regional at rtt 11.

**Act 3.** A root netem of 20 ms on the gNB's eth0 raises the per-flow delay from 3 to 23 ms. No EAS fits the deadline, so eesd answers 404 and the UE runs the job on the device:
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[] budget=[eas-local=31,eas-regional=33,eas-cloud=66] deadline=15 n3_rt=23 result=404
JOB job=14 on-device fallback reason=ees-404 mode=measured-budget
```

**Load act.** SIGUSR1, sent as eas-local's own uid, lowers its avlComp from 50 to 5, and eas-local merge-patches its KPI:
```
[demo:d443a-edge-budget] EAS-KPI-PATCH eas=eas-local svcKpi.avlComp=5 (200)
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-regional] budget=[eas-local=29,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
JOB job=16 eas=eas-regional rtt=11 predicted=13 src=upf-n3+upf-n6 deadline=15 mode=measured-budget result=ok
```

eesd `/metrics` at the end of the run:
```
nextg_demo_enabled{demo="d443a-edge-budget",mode="measured-budget"} 1
eees_selection_total{src="upf-n3+upf-n6",result="201"} 16
eees_selection_total{src="upf-n3+upf-n6",result="404"} 2
eees_d443a_qos_mon_notifications_total{outcome="accepted"} 111
eees_d443a_qos_mon_subscribed 1
```

### restart-flip: eesd restarted from measured-budget to static under Act 2's netem

Acts 1 and 2 are as in main: Act 2 selects eas-regional, with N6 local at 11 ms. Then, with the netem still on, eesd's config is switched to `mode: static` and eesd is restarted:
```
[demo:d443a-edge-budget] edge-budget: on (mode=static, deadline=15 ms local policy, ...)
EAS-REG eas=eas-local registration http://ees.nextg-demo.svc.cluster.local:7777/eees-easregistration/v1/registrations/... is gone at the EES (restarted?): registering
EES-SEL ac=ac-d443a src=static selected=[eas-local,eas-regional] budget=[eas-local=10,eas-regional=14,eas-cloud=40] deadline=15 result=201
JOB job=14 eas=eas-local rtt=25 predicted=10 src=static deadline=15 mode=measured-budget result=deadline-miss
```
The selection flips back to eas-local. All three EASes re-register, and jobs 14-16 run on eas-local at rtt 25, 26 and 25, missing the deadline.

### static: the baseline arm

The EES ranks on the advertised `maxRespTime` (local 10, regional 14, cloud 40), whatever is measured. All 18 selections in the run are the same line:
```
EES-SEL ac=ac-d443a src=static selected=[eas-local,eas-regional] budget=[eas-local=10,eas-regional=14,eas-cloud=40] deadline=15 result=201
```
- **Act 1:** jobs 1-10 run on eas-local, on time (rtt 9-10).
- **Act 2:** jobs 11-13 run on eas-local at rtt 25, `deadline-miss`.
- **Act 3:** jobs 14-15 run on eas-local at rtt 49, `deadline-miss`. The gNB's root netem delays the job both ways: on the radio link to the UE and on N3.
- **Load act:** jobs 16-18 run on eas-local at rtt 27, `deadline-miss`.

### The revert arms

Each revert arm holds only when the acts it names FAIL **and** its cause is shown (its `*_pre` check).

**no-kpi-patch** (the load act fails). eas-local applies the load locally and does not tell the EES:
```
LOAD eas=eas-local avlComp 50 -> 5 locally; --no-kpi-patch: the EES is NOT told (revert arm)
JOB job=11 eas=eas-local rtt=27 predicted=11 src=upf-n3+upf-n6 deadline=15 mode=measured-budget result=deadline-miss
```

**no-qos-mon** (Acts 2 and 3 fail). eesd has no `smf_uri`, so it holds no subscription and gets no report:
```
[demo:d443a-edge-budget] no ees.edge_budget.smf_uri: no QOS_MON subscription, so measured-budget ranks on the advertisement (src=static-fallback)
EES-SEL ac=ac-d443a src=static-fallback selected=[eas-local,eas-regional] budget=[eas-local=10,eas-regional=14,eas-cloud=40] deadline=15 result=201
JOB job=11 eas=eas-local rtt=25 predicted=10 src=static-fallback deadline=15 mode=measured-budget result=deadline-miss
```

**wrong-callback-token** (Acts 2 and 3 fail).
- smfd accepts a QOS_MON subscription that the scenario itself posts (`HTTP/2 201`). Its notifUri carries a random path token that eesd never minted.
- eesd refuses every one of the 64 notifies on that token:
  ```
  Nsmf_EventExposure_Notify QOS_MON (SUPI imsi-999700000000001, PSI 1) → subscription 40f99e49-88b7-4336-a87a-5e973549c5bc: status=401
  ```
- So eesd ranks `static-fallback`, as in no-qos-mon.

**no-upf-qos** (Acts 2 and 3 fail; run 10). upfd is restarted without `UPF_N6_DELAY_MEASUREMENT` and `UPF_QOS_FLOW_MONITORING`.
- smfd provisions neither:
  ```
  UPF 10.10.0.228:8805 does not advertise UN6DM: N6 delay measurement not requested
  ref=2: QOS_MON subscription 5298a7f1-9c05-490d-94c8-dab0038bf565 but 10.10.0.228:8805 did not advertise QFQM (TS 29.244 §5.24.4.1): no QoS monitoring requested
  ```
- eesd's subscription stands, but no report comes, so it ranks `static-fallback`. Job 11 runs at rtt 25 and job 14 at rtt 50, both `deadline-miss`.
- One UE pod is captured throughout, `ue-9d6598d84-dm2kb`, which replaced `ue-9d6598d84-prbj7`.

**bind-eth0** (Act 1 fails). The UE's EEC is bound to `device: eth0`, off the PDU session.
- eesd still selects eas-local on the measured budget, for all 10 jobs.
- No job reaches dn, and there is no EAS-EXEC:
  ```
  JOB job=1 eas=eas-local rtt=? deadline=15 mode=measured-budget result=deadline-miss (no answer from 10.60.0.11:9471 in 1s)
  ```

### oauth2: the same acts with SBI OAuth2 required (run 10)

amfd and smfd run with `NEXTGCORE_SBI_OAUTH2_REQUIRE=1` and CCA keys that the NRF trusts. eesd runs with `--nrf-uri` (nextgcore#1581).

**Enforcement.** A bare Subscribe at smfd is refused, and both NFs log that enforcement is on:
```
amf: ... INFO  nextgcore_amfd] OAuth2 enforcement enabled (JWKS: http://nrf.nextg-demo.svc.cluster.local:7777/nnrf-oauth2/v1/jwks)
smf: ... INFO  nextgcore_smfd] OAuth2 enforcement enabled (JWKS: http://nrf.nextg-demo.svc.cluster.local:7777/nnrf-oauth2/v1/jwks)
bare-subscribe: 401
```

**eesd's token.** eesd registers at the NRF as an AF and subscribes with an NRF token:
```
EES registered at the NRF as AF nfInstanceId 42255cd9-9d60-4e4d-ace4-2ad9db03abb0 (TS 23.558 §6.2), for 5GC access tokens
[demo:d443a-edge-budget] Nsmf_EventExposure_Subscribe QOS_MON (anyUeInd, PERIODIC 2 s, QoSMonitoring) at http://smf.nextg-demo.svc.cluster.local:7777: 201 /nsmf-event-exposure/v1/subscriptions/a4a559fe-4fbf-408b-8020-be8efc29aabf
```

**N1N2.** smfd's N1N2MessageTransfer carries its token since nextgcore#1669, so it is accepted (`N1N2MessageTransfer (policy modification, ...) → 10.10.22.199:7777: status=200`). The NG-RAN then gets the QoS Monitoring Request, and 18 QOS_MON reports with n6Delays reach eesd before Act 1.

**The acts** match main's:
- N6 is local 3, regional 4, cloud 21 ms.
- Act 1: 10 jobs on eas-local, at rtt 9-10 against a predicted 11:
  ```
  EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-local,eas-regional] budget=[eas-local=11,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
  ```
- Act 2: N6 local rises to 11 ms, and the selection moves to `selected=[eas-regional]` with budgets 27/13/46.
- Act 3: rt rises to 23 ms, and eesd answers `result=404`.
- Load act: eas-local's PATCH moves the selection to eas-regional, with budgets 29/13/46.

eesd's `/metrics` at the end: `eees_selection_total{src="upf-n3+upf-n6",result="201"} 16`, `...result="404"} 2` and `eees_d443a_qos_mon_subscribed 1`.

**Earlier oauth2 runs.**
- Run 8 (20261117T021959Z) failed on nextgcore#1648: smfd's bare N1N2MessageTransfer got 401 at amfd, so no QoS Monitoring Request reached the NG-RAN.
- Run 9 (20261117T074344Z) failed on the UE pod capture race described above.

Both are superseded.

### off: the demo-off arm

The overlay's topology is deployed with no `demo:` block anywhere:
- smfd still provisions N6 delay measurement, because nextgcore#1502 is config only: `UPF 10.10.1.217:8805 accepted N6 Delay Measurement Control Information x1 (Association Update, TS 29.244 §5.33.8.2)`;
- no process logs a demo line, and smfd adds no `n6Delays`;
- the UE answers `ERROR: Unknown command: she-offload`;
- nr-she-eas refuses to start (rc=1): `nr-she-eas: /tmp/d443a/off.yaml: nr-she-eas runs only with demo d443a-edge-budget enabled (demo.enabled and demo.d443a-edge-budget.enabled)`.

### gates

`mode: bogus` fails nr-she-eas, eesd, smfd and nr-ue at startup. Each exits with rc=1 and the same named error. For example, eesd:
```
Error: demo config: unknown mode "bogus" for demo "d443a-edge-budget" (known modes ["measured-budget", "static"]) (UnknownMode { demo: "d443a-edge-budget", mode: "bogus", known: ["measured-budget", "static"] })
```

At runtime, `nr-cli <ue> -e "demo d443a-edge-budget set mode=bogus"` is refused:
- the reply is `ERROR: demo config: unknown mode "bogus" ...` (rc=1);
- the UE logs `audit: rejected set mode="bogus" from nr-cli: ...; mode unchanged (measured-budget)`;
- `show` still says `mode=measured-budget`.

`set mode=static` is accepted: `mode=static (was measured-budget; applies to the next decision)`, and the UE audits `mode measured-budget -> static from nr-cli`.

### Superseded runs

Runs 1-7 (20261116T000159Z to 20261116T143326Z) are superseded, and nothing on this page comes from them:
- They ran with the earlier harness: one uid for all EASes, a prio and u32 Act 3, and a sch_netem record on the upf node only.
- They had no revert arms but no-kpi-patch, no restart flip and no oauth2 arm.
- Their images were core `-2d9973eb6f1d`, `-883f9a27635c` and `-d6c10bb0c346`, and sim `-aa24f4916fe0`, `-e1ed2103e839` and `-47096d7e9f75`.

### Compose: main on the merged mains

One run of `scripts/demo/d443a-check.sh main` on 2026-12-07, main arm only. **Result: PASS** (exit 0, `D443A compose: every act passed`), in 105 s wall clock, teardown included. Teardown left no container, volume or network of the project behind.

**Source and images:**
- nextgcore main `532b6a37` (nextgcore#2307's merge) and nextgsim main `945143a` (#597's merge), with the check script of nextgsim#580.
- The binaries were built with Rust 1.95.0 on build-images.sh's features: the 6G profile's, plus `demo-d443a-edge-budget` on eesd and smfd. nr-ue and nr-she-eas were built with `demo-d443a-edge-budget`, and nr-gnb and nr-cli with the defaults. Release profile, with LTO off and 16 codegen units for build time.
- The images are local and not published: `nextgcore-rust/<nf>:d443a-main`, `nextgsim-gnb:d443a-main` and `nextgsim-ue:d443a-main`. Each binary in them has the same sha256 as the build from those two commits.

**Host:** Docker Desktop 29.7.2 (arm64, linuxkit kernel 7.0.12, 8 CPUs, 15.8 GiB) and Docker Compose v5.5.1.

**Command:**
```bash
NEXTGCORE_DIR=<nextgcore at 532b6a37> NEXTGSIM_DIR=<nextgsim checkout> \
NEXTGCORE_TAG=d443a-main NEXTGSIM_TAG=d443a-main \
  scripts/demo/d443a-check.sh main
```

**Before the acts:**
- `no published port, no host networking (19 services)`.
- The netem preflight in the eas-local `compose run`: `D443A netem preflight: ok (ci-preflight: NET_ADMIN and sch_netem, on a throwaway veth)`. eas-local, eas-regional, eas-cloud and gnb-netem each logged the same ok at start.
- upfd and each EAS logged `dn-isolate <name>: no default route, 10.60.0.1 prohibited, no IPv4 or IPv6 route off the host` before starting their process.
- smfd: `UPF 172.23.0.7:8805 accepted N6 Delay Measurement Control Information x1 (Association Update, TS 29.244 §5.33.8.2)`.
- All three EASes logged EAS-REG. The first QOS_MON at eesd:
  ```
  [demo:d443a-edge-budget] QOS_MON rt=3 ms n6=[10.60.0.11=3ms,10.60.0.12=4ms,10.60.0.13=21ms]
  ```

**Act 1.** 10 jobs, all ok on eas-local at rtt 9-10 against a predicted 11. eas-local logged 10 EAS-EXEC lines, each with `src=10.45.0.2`. All 10 selections are this line:
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-local,eas-regional] budget=[eas-local=11,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
```

**Act 2.** netem on eas-local goes from 4 to 20 ms. The next QOS_MON carries `10.60.0.11=11ms`. Jobs 11-13 then run on eas-regional at rtt 11, 12 and 13 against a predicted 13, all ok. All three selections are this line:
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-regional] budget=[eas-local=27,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
```
From the act's start to its capture, eas-local logged no line at all, so no EAS-REG and no EAS-KPI-PATCH, and eesd logged no patch. The netem then goes back to 4 ms, and the QOS_MON returns to `10.60.0.11=3ms` before Act 3.

**Act 3.** 20 ms of netem on the gNB's egress. QOS_MON goes to `rt=24 ms`, then `rt=23 ms`. Both selections are the first line below, and both jobs run on the device:
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[] budget=[eas-local=32,eas-regional=34,eas-cloud=67] deadline=15 n3_rt=24 result=404
JOB job=14 on-device fallback reason=ees-404 mode=measured-budget
JOB job=15 on-device fallback reason=ees-404 mode=measured-budget
```

**Load act.** After SIGUSR1, eas-local logs:
```
[demo:d443a-edge-budget] LOAD eas=eas-local avlComp 50 -> 5
[demo:d443a-edge-budget] EAS-KPI-PATCH eas=eas-local svcKpi.avlComp=5 (200)
```
Jobs 16 and 17 run on eas-regional at rtt 11 against a predicted 13, both ok. Both selections are this line:
```
EES-SEL ac=ac-d443a src=upf-n3+upf-n6 selected=[eas-regional] budget=[eas-local=29,eas-regional=13,eas-cloud=46] deadline=15 n3_rt=3 result=201
```

**Totals.** eesd logged 17 EES-SEL lines: 15 with result=201 and 2 with result=404. This run did not scrape eesd's `/metrics`.

**Against EKS run 8, and run to run.** The start-up N6 delays (3, 4 and 21 ms) and the Act 1, Act 2 and load-act budgets are the same as on EKS. Act 3's are 32/34/67 at `n3_rt=24`, against EKS's 31/33/66 at `n3_rt=23`. The budgets are not fixed from run to run, so that difference is not a property of compose. The check sends Act 2's jobs on the first QOS_MON that shows eas-local's N6 delay at 9 ms or more, and Act 3's on the first with rt at 15 ms or more, so a batch can land on a reading taken while the netem was still taking effect. A second run the same day, with the check as revised in review (every service's log captured, a relative `NEXTGSIM_DIR`, the load act's jobs asserted), also passed, in 110 s:
- Act 1 and Act 2 had the first run's budgets (11/13/46 and 27/13/46). Act 1's jobs ran at rtt 8-11 against a predicted 11.
- Act 3 had 31/33/68 at `n3_rt=23`, and the load act 29/13/48.
- The tallies were the same: 17 EES-SEL lines, 15 with result=201 and 2 with result=404, with jobs 14-15 on the device.

In a third run, Act 2 ran at 29/13/46 (eas-local's N6 at 12 ms), and Act 3 at 23/25/58 with `n3_rt=15`, the first QOS_MON after the gNB netem, before 26 and 24. Both acts still gave their signal.

**Earlier compose runs.** Runs on the unmerged branches needed nextgcore#2307 (a routable dn with no route off the host, the EAS healthcheck, the named netem preflight, the EES instance id) and nextgsim#597 (#596: the EES token target and the EEC's https NRF literal). No number on this page comes from them.

## The cascade run (nextgsim#474)

**Non-normative.** An extra run of D443A, off unless it is asked for. A small classifier on the UE keeps the samples it is sure about. For the others the UE asks eesd for a selection, as for a job, and sends the sample to the selected EAS, where a larger model answers. If eesd's `achievableLatency` is above the UE's own deadline, the UE keeps its own answer. So when the measured network delay rises, the UE stops offloading.

**No live run yet.** The numbers below come from the unit tests and the offline table. The live arms are on nextgcore's Kubernetes overlay. There is no compose stack for this run: `d443a-check.sh` does not have it.

**What decides, per sample:**
1. The UE runs the small model (nearest centroid on 3 of 64 features) and gets a label and a confidence.
2. Policy `cascade`: a confidence of at least τ = 0.88 keeps the label (`reason=confident`). The baselines are `ue-only` (keep all) and `always-offload` (send all).
3. Otherwise the UE sends an Eees_EECRegistration with `easSelReqInd`, and takes the first `discoveredEas`. Nothing selected: `reason=ees-404`.
4. `achievableLatency` above `eec.cascade.deadline_ms` (25): `reason=deadline`.
5. Otherwise the sample goes to the EAS's infer port (UDP 9474) over the PDU session. An answer counts if it carries this batch, this sample's number and the selected EAS's id. With no such answer within `answer_timeout_ms` (1000), the local label stays.

**The models** are linear, in pure Rust, and committed with their weights (`nextgsim-semantic/data/d443a-cascade`). There is no ONNX. The rule that picks the small model and τ was committed first and used validation samples only. The held-out samples were scored once, after that:

| 200 held-out samples | correct |
|---|---|
| small model alone (`ue-only`) | 172 |
| large model alone (`always-offload`) | 197 |
| cascade, 77 samples escalated | 193 |

Both ends check their weights by SHA-256 at start. If the UE's differ from `eec.cascade.small_sha256`, no batch runs. If the EAS's differ from its `--infer` hash, it opens no infer port and goes on as an EAS.

**Settings, all absent by default:**

```yaml
eec:
  cascade:
    small_sha256: f891bbbe25b4a76a9db0309df5aa4bcbfd6175cbb2a30ce7d55c3e6e04848eb1
    tau_percent: 88
```

- EAS: `nr-she-eas --infer 91c720c5d5d1bc958db8863e8e50a496dc699eaf14f21772a9d32fe8638dd5d3`, and `infer_port` in its config (default 9474).
- eesd: `deadline_ms: 60` for this run only. With D443A's 15, eesd answers 404 in Act B, and the decline is eesd's, not the UE's.
- Commands: `nr-cli <ue> she-offload cascade batch=<id> [count=<n>] [policy=<p>]`, `she-offload policy <p>` (from the next sample of the running batch), `she-offload status`.

**Acts and what each must show:**

| Act | Network | eesd selects, budget | The 77 unsure samples |
|---|---|---|---|
| A | D443A's base distances | eas-local, about 12 ms | escalated to eas-local; 193 correct |
| A2 | eas-local's N6 delay raised (Act 2) | eas-regional, about 14 ms | escalated to eas-regional; 193 correct |
| B | N3 delay raised (Act 3) | eas-local, above 25 ms | the same 77 declined, `reason=deadline`; 172 correct |

**Revert arms:**

| Arm | What it changes | What must fail |
|---|---|---|
| `cascade-tau0` | `tau_percent: 0` | Act A: nothing is escalated |
| `cascade-small-sha` | another hash on the UE | every batch is refused |
| `cascade-large-sha` | another hash on the EASes | no infer port, no answer |
| `cascade-static-eas` | code: `reverts/d443a-cascade-static-eas.patch` | Act A2: the samples go to eas-local |
| `cascade-no-deadline-gate` | code: `reverts/d443a-cascade-no-deadline-gate.patch` | Act B: nothing is declined |

The two code reverts also run offline, against the gate's unit test: `scripts/demo/d443a-cascade-reverts.sh`.

**Limits:**
- The samples are synthetic (D444A's task), and the models are small enough that the EAS's compute time is well under a millisecond. The run shows where a sample goes and why. It makes no claim about inference latency.
- eesd's budget includes the compute term of D443A's jobs (`reqComp`), which the infer port does not use.
- The infer exchange is a demo wire format with no authentication. It is bound to dn, its answer is shorter than its request, and each source address gets 50 requests a second.
- The UE starts escalations at least 40 ms apart, to stay below that rate.
- The infer exchange has no retry. Act A wants all 77 answers and `always-offload` all 200, so one lost datagram fails the arm. It then shows as `no_answer` in the batch's summary.
- No eesd budget was recorded on OpenShift before the 25 ms deadline was fixed; the budgets above come from other clusters. The scorer prints each batch's budgets and their distance from 25 ms, and its check `margins` fails when none is left. The deadline is not changed after a result.

## Honesty labels and limitations

- **Non-normative.** TS 29.508 has no N6 member, so the N6 delay reaches the EES in a TS 29.500 §6.6.3 vendor-specific member, `vendorSpecific-032473` (PEN 32473 is the RFC 5612 documentation PEN). Per spec, the SMF uses N6 delay for PSA reselection or EAS rediscovery (TS 23.501 §5.8.2.23).
- **Emulated distance.** On compose the delays are userspace relays by default (see Compose above). The runs on this page used netem only (no prio qdisc, no u32 classifier): on each EAS's veth toward the UPF, and as a root qdisc on the gNB's eth0.
  - Base distances: local 4, regional 6, cloud 40 ms one way.
  - Act 2 sets eas-local's to 20 ms.
  - Act 3 adds 20 ms on all of the gNB's egress: N3 (GTP-U, so the QMP answers) and with it N2 and the radio link to the UE, which Act 3 does not depend on.
  - In the Kubernetes overlay the three EASes share the upf pod; without netem, every N6 delay on devtest1 was about 1 ms.
  - **In the Kubernetes overlay, netem runs in the temporary nextg-demo pods only.** The anchor had said "netem is compose-only (needs NET_ADMIN)". What changed:
    - the gNB's netem sidecar has NET_ADMIN only;
    - the EAS sidecar (`she-eas`, in the upf pod) runs as root, not privileged, with exactly NET_ADMIN (bridge, veths, tc), SYS_ADMIN (`ip netns` for the per-EAS namespaces), SETUID and SETGID (the drop to each EAS's uid): the set the operator approved on 2026-11-16, and analyze.py asserts it from the deployed pod spec in every arm;
    - each nr-she-eas runs as a uid of its own (eas-local 65531, eas-regional 65532, eas-cloud 65533) with no capabilities. In the Kubernetes overlay, each EAS makes its own 0700 key directory and its own JWK directory, and creates its CCA key there; the private key never leaves the pod, and no other EAS can read it (`eas_isolation`, from `scenario/eas-keys.txt`). Only the public JWKs go to the NRF. Compose differs: its EASes share one JWK directory (Compose JWK directory, below).
  - **Kernel modules on the nodes.** A NET_ADMIN tc in a pod can make its node's kernel autoload a qdisc or classifier module, which outlives the namespace. The operator accepted that for sch_netem on devtest1. Both sidecars log, at start and before any tc, which of sch_netem, sch_prio and cls_u32 their node had loaded, and the node's name. Every arm records both (`modules_upf`, `modules_gnb` in meta.txt), and the Results table gives them. Limits of that record:
    - The demo uses netem only, so it cannot load sch_prio or cls_u32. Where the table shows them `loaded`, they were loaded before the run. Runs 1-7 used a prio qdisc and a u32 classifier for Act 3 on the gnb nodes ip-10-10-22-121 and ip-10-10-29-194, so those runs may have loaded them there. ip-10-10-13-23 had them too. The one fresh gnb node in run 8, ip-10-10-23-254, had none of the three. The operator's acceptance names sch_netem only.
    - The runs share nodes, one after another. A `loaded` sch_netem in a later arm can be an earlier arm's autoload. The first record of a node in these runs is the one that says whether the module was there before this demo touched it.
- **Revert-arm faults are applied to the deployed overlay.** The demo-check deploys one overlay, so each revert arm's fault is set by `scenario.sh` before the act that needs it: an edited `ees-config` (no `smf_uri`), a QOS_MON subscription the scenario itself posts at smfd (wrong path token), `kubectl set env` on upfd (plus an upf and smf restart) or on the UE's EEC config init container. The oauth2 arm also restarts amfd, smfd and the gNB this way.
- **Compute.** The compute term is a sleep of `ceil(reqComp/avlComp)` ms. `reqComp` is a string in TS 24.558 and an integer here.
- **RAN delay.** The RAN part of `rtDelays` is the gNB's stated `ran_{dl,ul}_delay_ms`, not a measurement. The N3 part is unsynced (T2−T1+T4−T3)/2.
- **Single UE.** The N3 term is the median of the last three QOS_MON reports of the UE that reported last.
- **Deadline.** The 15 ms deadline is EES local policy: `respTime` is a DurationSec and cannot carry 15 ms.
- **STAMP security.** STAMP is unauthenticated, a TS 33.501 T.5 departure. The reflectors live on dn only, on port 8620 (on compose, dn has no route off the host: see Compose isolation below). The reflector refuses nonzero MBZ octets 24..44 and reflector ports, so that two reflectors cannot loop; refusing nonzero MBZ octets is itself a departure from RFC 8762's "ignored on receipt".
- **Tokens.** The EASes and the EEC get NRF client-credential tokens, standing in for TS 33.558 / CAPIF. The EES is not an NRF NF type (TS 29.510; TS 23.558 §6.2), so a **labelled stand-in** EES profile (custom nfType `EES`) is registered at the NRF so that it issues `eees-*` tokens.
- **Name resolution in the Kubernetes overlay.** The UE's EEC is bound to its TUN and takes IP literals, so the ees and nrf ClusterIPs are resolved once at pod start, on the pod network.
- **Compose isolation.** The compose file publishes no port, and its core network is `internal`. Its dn network cannot be: Docker's internal bridge drops every packet whose source or destination is outside the bridge's subnet, so the EASes' replies to the UEs (10.45.0.0/16) and their calls to core through the UPF never arrived (nextgcore#2307). dn is therefore a plain bridge with IP masquerade off and no IPv6. Its isolation is enforced by the containers, not by Docker: upfd and each EAS run `configs/demo-d443a/dn-isolate.sh` first, which deletes the IPv4 and IPv6 default routes, prohibits the bridge gateway 10.60.0.1, and exits if a route off the host or to the gateway remains. A root process with NET_ADMIN in those containers could add a route back. The EAS containers have `cap_drop: ALL` plus NET_ADMIN, SETUID and SETGID; their entrypoint uses them, then runs nr-she-eas as the EAS's own uid with no capabilities. upfd is privileged in any case.
- **Compose JWK directory.** On compose the three EASes publish their public JWKs into one shared directory, the d443a_cca volume (sticky, mode 1777, set by `eas-entry.sh`), each as its own uid, and the NRF mounts the volume read-only as its trusted-key directory. In the second compose run, the directory was mode 1777 owned by root, and held one `<nfInstanceId>.jwk` per EAS, each owned by that EAS's uid (65531-65533). In the third run it also held the EEC's JWK (`6b1d7e3c-0000-4000-8000-0000000471ec.jwk`), owned by root: nr-ue runs as root in the ue container, and root there could replace any EAS's JWK, sticky bit or not (the EEC writes its JWK when its first job batch starts, so it is not there before Act 1). One EAS cannot replace another's JWK, but an EAS that starts first could take another's file name. Each EAS's private CCA key stays in its own container's `/tmp`, mode 0600, as its uid. In the Kubernetes overlay each EAS publishes into a directory of its own.
- **Known gaps.**
  - Outside the oauth2 arm, amfd and smfd run the dev SBI profile (no OAuth2 required), and eesd's Subscribe carries no token. The oauth2 arm (nextgcore#1581, with nextgcore#1648 fixed by nextgcore#1669) runs the same acts with OAuth2 required, and holds.
  - Compose has run only locally, and only the main arm (the check's static-mode revert run aside, which fails at Act 1 by design). The static, restart-flip, gates, off, oauth2 and revert arms have run on devtest1 EKS (historical) only. The CI job `demo-d443a` has not run yet.
  - A SIGKILL'd eesd can orphan one QOS_MON subscription at smfd.

## References

### 3GPP specifications
- TS 29.558 §5.2.2.2, *Eees_EASRegistration_Request*, and §5.2.2.3, *Eees_EASRegistration_Update*: each EAS's EDGE-3 registration, and eas-local's merge-patch of `svcKpi.avlComp` in the load act.
- TS 24.558 §5.2.2.2, *Eees_EECRegistration_Request*: the UE's EEC registration with `easSelReqInd`. With the indication, the EES selects from the matching EASes "based on EES local policies", which is where the budget ranking and the deadline sit.
- TS 29.508 §4.2.3.2, *Creating a new subscription*, and §4.2.2.2, *Notification about subscribed events*: eesd's QOS_MON subscription at smfd, and smfd's QOS_MON notifications with `rtDelays`.
- TS 29.500 §6.6.3, *Vendor-specific extensions*: the `vendorSpecific-032473` member that carries `n6Delays` (smfd) and `achievableLatency` (eesd).
- TS 23.501 §5.33.3.2, *Per QoS Flow per UE QoS Measurement*: the UE–PSA packet delay behind `rtDelays`.
- TS 23.501 §5.8.2.23, *N6 Delay Measurement and Reporting*: the SMF triggers the N6 delay measurement from local configuration.
- TS 29.244 §5.33.8.2, *Instructing the UPF to perform N6 delay measurements*, and §5.33.8.3, *N6 delay measurement information reporting*: smfd's Association Update and upfd's N6DR Node Reports.
- TS 29.244 §5.24.4.1, *General*, and §5.24.4.3, *QoS Monitoring Reporting*, in §5.24.4, *Per QoS Flow Per UE QoS Monitoring*: the SRR that smfd installs for a QOS_MON subscription, and upfd's Session Reports.
- TS 29.518 §5.2.2.3.1, *N1N2MessageTransfer*: smfd's request that carries the N2 QoS Monitoring Request to amfd.
- TS 38.413 §8.2.3, *PDU Session Resource Modify*, and §9.3.1.12, *QoS Flow Level QoS Parameters*: the N2 leg whose QoS Monitoring Request asks the gNB to monitor the flow.
- TS 38.415 §5.5.3.8, *QoS Monitoring Packet (QMP)*: the N3 probe that the gNB answers.

### Tickets and pull requests
- Demo ticket: NextgCoreLab/nextgsim#471; the cascade run NextgCoreLab/nextgsim#474; follow-ups NextgCoreLab/nextgsim#596 (the EES token target and the EEC's https NRF) and NextgCoreLab/nextgsim#580 (the compose run and the CI preflight); program anchor NextgCoreLab/nextgsim#458
- Enablers: NextgCoreLab/nextgcore#1389 (upfd GTP-U path, N6 delay and per-QoS-flow monitoring; built by NextgCoreLab/nextgcore#1417, NextgCoreLab/nextgcore#1429, NextgCoreLab/nextgcore#1451), NextgCoreLab/nextgcore#1390 (smfd QOS_MON exposure; built by NextgCoreLab/nextgcore#1468), NextgCoreLab/nextgcore#1502 (smfd N6 delay provisioning; built by NextgCoreLab/nextgcore#1503), NextgCoreLab/nextgcore#1455 (upfd `--nat-exclude`; built by NextgCoreLab/nextgcore#1463), NextgCoreLab/nextgsim#509 (the gNB's QMP; built by NextgCoreLab/nextgsim#519), NextgCoreLab/nextgcore#1540 (EndPoint has no port; fixed by NextgCoreLab/nextgcore#1578), NextgCoreLab/nextgcore#1648 (smfd's Namf requests carry the NRF token; fixed by NextgCoreLab/nextgcore#1669)
- Built by: NextgCoreLab/nextgsim#555, NextgCoreLab/nextgsim#562, NextgCoreLab/nextgsim#578, NextgCoreLab/nextgsim#597, NextgCoreLab/nextgsim#598, NextgCoreLab/nextgcore#1523, NextgCoreLab/nextgcore#1552, NextgCoreLab/nextgcore#1555, NextgCoreLab/nextgcore#1581, NextgCoreLab/nextgcore#2307; later changes to its code: NextgCoreLab/nextgsim#582 (https toward the NRF for every NRF consumer, nextgcore#1617)
