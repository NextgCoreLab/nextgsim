# D442S: a sensing result hands the drone's UE over before its A3

> Non-normative demo. SEN2 (`/sen2/v0`), its `HINT` command and the `Nsenf_*` bodies are this project's placeholders. No 3GPP release defines a sensing-triggered handover. The detections are synthetic; this is not a radar or PHY demo.

## Purpose

Show a core sensing result driving a RAN handover. nextgcore's Sensing Function (`senfd`) predicts when a tracked drone gets nearer to the next gNB, tells the serving gNB in a SEN2 `HINT`, and that gNB hands the drone's UE over before the UE's own A3 event would.

**Success signal:** senfd logs `SENF mobility-hint ... validation=PASS`; gnb-west logs `RRC: sensing-hinted handover`; amfd logs exactly one `HandoverRequired`, between 1.3 s before and 0.45 s after the drone passes the point equidistant from both gNBs (t_c), and before any `MEAS: A3 entering pci=32` on the UE. Then 20 of 20 pings pass through gnb-east.

**Not the point:** the sensing physics, or a claim that sensing beats A3 in a real network.

Anchor: nextgsim#451. Program: nextgsim#458. It builds on [D442A](d442a-senf-tracking.md), which has the tracker, the Sensing Entities and the validation against ground truth.

## How it works

```mermaid
sequenceDiagram
  participant UE as UE (drone, sim_route)
  participant W as gnb-west (serving)
  participant E as gnb-east (target)
  participant S as senfd
  participant A as amfd
  participant AF as AF (ground truth)
  UE->>W: RLS heartbeats with sim_pos
  W->>S: SEN2 reports (detections, no UE identity)
  E->>S: SEN2 reports
  AF->>S: assistance: the UE's ground truth
  S->>S: rolling validation verdict per object
  S->>W: HINT (own report's detections, next NCI, crossingInMs, verdict)
  W->>W: detections -> UE (consent), verdict PASS, crossing within 1 s
  W->>A: HandoverRequired
  A->>E: N2 handover
  A->>W: HandoverCommand
  W->>UE: RRCReconfiguration (target pci 32)
```

1. **The flight.** The drone hovers at (30, -32, 40) for 30 s, then flies to (85, 0, 40), from gnb-west (0, 22, 10) towards gnb-east (120, -22, 10). Path `p1` flies at 2.5 m/s, `p2` at 1.5 m/s.
2. **The verdict.** Over each object's last 30 matched epochs, none older than 30 s, senfd counts the accuracy and cov95 hits against the AF's truth. Below 20 epochs the verdict is UNKNOWN, never PASS.
3. **The HINT.** When an object's predicted path changes its nearest Sensing Entity within 3 s, senfd puts a HINT into the answer to the reporting gNB's next report, at most one per object per second. It names that gNB's own detections, the next cell's NCI, the time to the crossing and the verdict. It names no UE.
4. **The gNB decides.** It links the detections to a UE inside the gNB, and refuses or waits on the first check that fails: the link and the UE's consent, the verdict, the target among its `handover_neighbours`, a 5 s hold-off, and the lead (the crossing at most 1 s ahead and at most 300 ms past). Then it starts the ordinary N2 handover.

**Components:**
- **nextgcore:** senfd with `demo-d442s-sense-to-connect` (modes `hints` and `no-hints`), the AF (`nsenf_af_probe`, with a truth offset for the control arm), and the Kubernetes overlay `deploy/eks/overlays/demo-d442s-sense-to-connect/`. amfd is unchanged.
- **nextgsim:** nr-gnb with `demo-d442s-sense-to-connect` (modes `act` and `observe`), `nr-cli <gnb> isac-consent <ue> on|off` and `isac-hints`, `config/demo-d442s/`, `scripts/demo/d442s-check.sh` (compose) and `scripts/demo/d442s_score.py`, the scorer both stacks use.

## How to run it

**Compose** (on demand, no CI job). Build the images as `scripts/demo/d442s-check.sh`'s header says, then:

```sh
scripts/demo/d442s-check.sh main p1        # or p2, or any arm below
```

**Kubernetes** (nextgcore), on the demo images:

```sh
k8s/demo-check.sh d442s-sense-to-connect hints                                # main
DEMO_PATH=p2 k8s/demo-check.sh d442s-sense-to-connect hints
DEMO_VARIANT=truth-offset k8s/demo-check.sh d442s-sense-to-connect hints
k8s/demo-check.sh d442s-sense-to-connect no-hints
k8s/demo-check.sh d442s-sense-to-connect off
```

**What to look for**, in this order:
- senfd: `SENF mobility-hint obj=<id> senE=west to=east nci=000000020 in_ms=<n> validation=PASS n=<n>`
- gnb-west: `ISAC: SEN2 hint obj=<id> waiting (in_ms=<n>)`, `RRC: sensing-hinted handover for UE <u> to cell 32`, `ISAC: SEN2 hint obj=<id> acted (UE <u>)`
- amfd: `HandoverRequired`, then `UE <n> relocated to target gNB`
- `nr-cli <gnb-west> isac-hints`: the object's latest HINT and the counters

### The arms

| Arm (scorer) | Kubernetes | What it does | Its signature |
|---|---|---|---|
| main | `hints` | the story | the success signal above |
| no-hints | `no-hints` | senfd makes the HINT but does not send it | `not sent (no-hints)`; the handover comes from A3 |
| runtime-switch | `hints`, `observe` | gnb-west switched to `observe` | `observe`, no hinted handover, then A3 |
| truth-offset | `hints`, `truth-offset` | the AF's truth moved 15 m | `refused validation=FAIL`, then A3 |
| consent-off | `hints`, `consent-off` | the UE's consent revoked with nr-cli | `unlinked`, then A3 |
| senf-restart | `hints`, `senf-restart` | senfd restarted in the (longer) hover | the second life validates on its own epochs only, then its HINT is acted on |
| off-all | `off` | no demo block anywhere | no D442S line, HINT or metric; A3 |
| off-senf, off-gnb, off-both, mixed | compose only | the demo off on one side, or missing from the gNB build | no hinted handover; A3 |

**Revert arms.** Each takes one rule out of the code. The run passes only if the scorer then fails on that rule's check. On Kubernetes each needs an image built with its patch, whose tag names the patch; `scenario.sh` refuses any other image.

| Kubernetes variant | Patch | Image | Base arm | The check that must fail, and why |
|---|---|---|---|---|
| `revert-hint-arm` | `451-hint-arm` | gnb | main | `0 sensing-hinted handover(s), 0 acted`: the HINT never reaches RRC |
| `revert-lead` | `451-lead` | gnb | main | `HandoverRequired at t_c-<n> ms, outside [-1300, +450] ms`: the first PASS HINT is acted on, seconds early |
| `revert-validation-gate` | `451-validation-gate` | gnb | truth-offset | `expected refused validation=FAIL`: the gNB acts on a FAIL HINT |
| `revert-consent` | `451-consent` | gnb | consent-off | `expected unlinked`: the revoked UE is still linked |
| `revert-verdict` | `451-verdict-always-pass` (nextgcore) | senf | truth-offset | `HINT validation=PASS, expected FAIL`: senfd vouches for a track the truth contradicts |

## Results

OpenShift, 2026-12-23. Images from nextgcore main `12ba1fa4` and nextgsim main `d0ac5995` plus the then open PRs nextgcore #2592, #2593, #2594 and nextgsim #817, #818, #819.

| Arm | Path | Result |
|---|---|---|
| main | p1 | Passed. One hinted handover, `HandoverRequired` 493 ms before t_c, 20 of 20 pings |
| main | p2 | Passed. One hinted handover, `HandoverRequired` 85 ms after t_c, 20 of 20 pings |
| senf-restart | p1 | Passed. The second senfd life's HINT had `n=30`; 20 of 20 pings |
| senf-restart | p2 | Passed. The second senfd life's HINT had `n=28`; 20 of 20 pings |
| no-hints | p1 | Passed. No HINT on the wire; A3 handed the UE over |
| runtime switch (`observe`) | p1 | Passed |
| truth-offset | p1 | Passed. The HINT said `validation=FAIL` and gnb-west refused it |
| consent-off | p1 | **Failed**: the drone got two objectIds. The gNB's detections lagged the take-off by up to a second and then jumped, and the tracker started a new track. The consent checks themselves passed. Every arm has the jump, so any of them can fail this way. nextgsim#825 removes the jump; these runs were made before it |

Each arm ran once. An earlier senf-restart run on p1 failed, because positions were rounded to a metre before the validation (nextgcore#2582); the run above is with the fix.

**Not claimed:** off and the revert arms have no recorded run with these images. The revert patches build, and the scorer's tests show each expected failure on synthetic runs.

## Honesty labels and limitations

- **Non-normative.** The use case is TR 22.870 §7.20, a 6G study. The TR's example is beam management: the network delivers sensing results to the serving base station "to optimise the beam management procedure and other procedures". Triggering a handover is this project's application of "other procedures". TS 23.137 V20.0.0 exposes sensing results to AFs only; it has no hint to a gNB, and it leaves SEN2 undefined.
- **The detection-to-UE link is exact by construction.** The simulator makes each detection from a UE's own heartbeat position, so the gNB knows which UE caused it. A real gNB would have to associate a radar detection with a UE, and could get it wrong.
- **The motion between heartbeats is the UE's own.** This is a property of the simulator, not of radar. The gNB moves the drone on from its last heartbeat at the velocity the UE states, and the reported Doppler comes from that velocity too; the UE sends an extra heartbeat when its velocity changes (nextgsim#825). The gNB does not estimate the motion, so a take-off or a turn reaches senfd without the lag a real sensing gNB would have. [D442A](d442a-senf-tracking.md#honesty-labels-and-limitations) has the details.
- **Consent is a local stand-in.** TR 22.870 §7.20.5 quotes TS 22.137: linking a sensing result to a subscriber identity needs user consent. Here that is a gNB setting (`sen2.link_consent.default`, off unless set; the demo's configs set it on) and `isac-consent`. TS 33.501 Annex V's consent, kept with the subscription in the core, is not used.
- **Truth is simulator ground truth.** The verdict needs an AF that knows where the drone is. Without it the verdict stays UNKNOWN and the gNB never acts.
- **One clock.** The window compares amfd's log time with the UE's truth, so all pods of the run sit on one node.
- **The A3 comparison is this simulator's.** Path loss, the 2.5 s measurement cycle and the A3 settings decide how late A3 is.

## References

### 3GPP specifications
- TR 22.870 V20.0.0 §7.20, sensing-assisted communication (6G study).
- TS 23.137 V20.0.0, *Integrated Sensing and Communication*, Stage 2.
- TS 22.137, the consent requirement quoted in TR 22.870 §7.20.5.
- TS 33.501 Annex V, user consent.
- TS 38.413 §8.4.1, Handover Preparation; TS 38.331 §5.5.4.4, Event A3.

### Tickets
- Demo ticket: NextgCoreLab/nextgsim#451; program anchor NextgCoreLab/nextgsim#458.
- D442A: NextgCoreLab/nextgsim#469. Position rounding: NextgCoreLab/nextgcore#2582.
- The SEN2 `HINT`: nextgcore `docs/sen2-v0.md` §5.4.
