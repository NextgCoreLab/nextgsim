# D442A: a core SenF tracks a drone across two gNB Sensing Entities

> Non-normative demo. SEN2 (`/sen2/v0`), the `Nsenf_*` service names and their JSON bodies are this project's placeholders: TS 23.137 leaves SEN2 undefined, and the bodies only borrow 3GPP data types. The detections are synthetic; this is not a radar or PHY demo.

## Purpose

Show that a core Sensing Function (nextgcore `senfd`) keeps one track of a drone while the gNBs that sense it change, and that it scores that track against held-back ground truth.

**Success signal:** one truth-associated objectId for the drone across the flight; the selection chain `SENF selection active={west}->{west,east}->{east}` once each; `SENF validation` PASS per phase, and a prediction PASS with none FAIL. The control arms (a biased or overconfident gNB, senfd's demo modes) fail where their signature says.

**Not the point:** the sensing physics. Each gNB's detections are generated from the UE's simulated position with a seeded noise model.

Anchor: nextgsim#469. Program: nextgsim#458. Act 2, sense-to-connect, is [nextgsim#451](https://github.com/NextgCoreLab/nextgsim/issues/451) and builds on this demo.

## How it works

```mermaid
sequenceDiagram
  participant UE as UE (drone, sim_route)
  participant W as gnb-west (SenE west)
  participant E as gnb-east (SenE east)
  participant S as senfd (SenF)
  participant AF as AF (nsenf_af_probe)
  W->>S: SEN2 setup sene=west (NRF token as AF)
  E->>S: SEN2 setup sene=east
  AF->>S: Nsenf subscribe: periodic (S-P) and event (S-E)
  UE->>W: RLS heartbeats with sim_pos
  W->>W: RLS offers the Echo to the ISAC task
  W->>S: SEN2 reports (range, azimuth, elevation, Doppler, sigma)
  S->>S: track obj=7 confirmed; selection searching->{west}
  S->>E: SEN2 ACTIVATE (predicted entry)
  E->>S: SEN2 reports
  S->>AF: S-P notifies (location, velocity, +5 s prediction), S-E ENTERING / LEAVING
  AF->>S: assistance: the UE's ground truth (never fed to the tracker)
  S->>S: SENF validation per phase: PASS / FAIL / UNKNOWN
```

1. **The flight.** The UE hovers at (15, 0, 30) for 20 s, then flies east at 1 m/s to (105, 0, 30). Its `sim_truth_log` writes the ground truth (metres to the millimetre, Unix-epoch ms) that the AF reads.
2. **The Sensing Entities.** Each gNB is a SenE at a fixed ENU position (west (0, 22, 10), east (120, -22, 10)) with a 90 m sensing range. The RLS hands each acknowledged heartbeat's position and the UE's stated velocity to the ISAC task as an Echo, and so does the extra heartbeat the UE sends when its velocity changes (a take-off, a turn, a stop); the ISAC task turns it into a detection (seeded noise, ghosts and missed detections per the `sen2.model` block) and reports it over SEN2.
3. **senfd.** It fuses the reports into tracks, selects which SenEs are active (`{west}`, `{west,east}`, `{east}`), activates a SenE ahead of the drone's predicted entry, and notifies the AF. Each object carries its location, velocity and a +5 s predicted location.
4. **The verdict.** The AF posts the UE's ground truth back as assistance. A truth firewall keeps it out of the tracker: senfd only scores against it. Per selection phase, with n matched epochs (n < 30 gives UNKNOWN, never PASS), two counts must reach the binomial floor k(n) for a 95 % rate at α = 1.67·10⁻⁴:
   - accuracy: horizontal and vertical error both within 1 m;
   - cov95: the truth inside the reported 95 % region.

   The prediction check counts the +5 s predictions within 3 m of the truth at t + 5 s, on the straight leg.

**Components:**
- **nextgcore**
  - senfd with the `demo-d442a-senf-tracking` feature (the demo's modes, its SEN2 capture and the assistance route). SEN2, Nsenf and the NRF registration are base behaviour, not demo-gated.
  - The AF: nextgcore-sbi's `nsenf_af_probe` example.
  - Compose: `docker-compose.demo-d442a.yml` on the n2ho stack. Kubernetes: the overlay `deploy/eks/overlays/demo-d442a-senf-tracking/`, run through `k8s/demo-check.sh`.
- **nextgsim**
  - nr-gnb with `demo-d442a-senf-tracking`: the RLS Echo offer, the SEN2 client (`nextgsim-gnb/src/sene/`), the modes `honest`, `biased` and `overconfident`.
  - The UE's `sim_route` and `sim_truth_log`.
  - `config/demo-d442a/`, `scripts/demo/d442a-check.sh` (compose) and `scripts/demo/d442a_score.py`, the one scorer both the compose check and the Kubernetes scenario use.

**The log chain (strings the code emits):**
- gNB: `SEN2 setup sene=<id> state=<state>`, `SEN2 ACTIVATE received sene=<id>`, `SEN2 report sent (first) sene=<id>`, `SEN2 withdrawn sene=<id> (isac-config disable)`.
- senfd: `SENF started with no track state mode=<mode> origin=<set|none>` (at every start), `track obj=<id> confirmed`, `SENF selection active=<from>-><to> obj=<id> reason=<reason>`, `SENF validation-epoch ...`, `SENF validation ...`, `SENF validation-prediction ...`.
- AF: `AF: SUBSCRIBED sub=<id> mode=<periodic|event>`, `AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND ...`.

## How to run it

**Compose** (nextgsim; on demand, no CI job). Build the images as `scripts/demo/d442a-check.sh`'s header says, then:

```sh
export NEXTGCORE_DIR=$PWD/nextgcore DEMO_ARTEFACTS=/tmp/demo-artefacts DEMO_SEED=1
scripts/demo/d442a-check.sh story
scripts/demo/d442a-check.sh biased        # or any arm below
```

**Kubernetes** (nextgcore). The base e2e runs first, then:

```sh
k8s/demo-check.sh d442a-senf-tracking honest                              # the story
DEMO_VARIANT=biased k8s/demo-check.sh d442a-senf-tracking honest
DEMO_VARIANT=overconfident k8s/demo-check.sh d442a-senf-tracking honest
DEMO_VARIANT=senf-restart k8s/demo-check.sh d442a-senf-tracking honest
k8s/demo-check.sh d442a-senf-tracking off
```

### The arms

The scorer, `d442a_score.py --arm ARM --dir DIR`, names every failed check.

| Arm | What it does | Its signature |
|---|---|---|
| story | honest | one truth-associated objectId; the selection chain once each; validation PASS with n ≥ 30 per phase; prediction PASS; east's ACTIVATE before its first report; no UE identity in senfd's log, the SEN2 capture or the Nsenf bodies |
| biased | gnb-east set to `biased` at run time | {east} FAILs on accuracy, {west,east} on cov95, still one objectId |
| overconfident | gnb-east set to `overconfident` at run time | {east} FAILs on cov95, and the {east} ellipse is at most 0.8 of {west}'s (median semi-major). A track split is recorded, not asserted |
| runtime-switch | gnb-east biased 60 s into the flight (compose) | east's range error is about 0 before and about +2 m after |
| per-sene | senfd's demo mode `per-sene` (one track per SenE) | two truth-associated objectIds |
| static-selection | senfd's demo mode `static-selection` (every SenE stays active) | its start-up line, and no predicted-entry or exit transition |
| hold | senfd's demo mode `hold` | prediction FAIL |
| one-of-one | senfd's demo mode `one-of-one` | a ghost confirmed; the drone still tracked |
| no-assistance | the AF without truth | no assistance and no validation PASS; tracking unchanged |
| senf-restart | senfd restarted mid-flight | a second start line; the drone truth-associated and confirmed in each senfd life; S-P notifies again after the AF subscribes again |
| mode-switch | senfd's config set to `per-sene` and its pod replaced (subPath config) mid-flight | life 1 starts Honest with one objectId; life 2 starts PerSene, logs its Tracking WARN once, and tracks the drone under two objectIds |
| east-restart | gnb-east restarted inside {west,east} (compose) | a second east setup there; still one objectId |
| unlisted | gnb-east as SenE `east-unlisted` (compose) | 403 SENE_NOT_ALLOWED; west still tracks |
| off | the demo blocks out (gNB side, senfd side or both) | gNB off: no report senses the drone (the Echo is the demo). senfd off: SEN2, Nsenf and the NRF registration still run, every assistance POST meets 404 and nothing is captured |
| switch, invalid | compose | a run-time change is lost on restart; a gNB configured with mode `bogus` refuses to start (`UnknownMode`) |

The `mode-switch` arm says "pod replaced", not "restarted": senfd's config is a subPath mount, so a restarted container would read the old file. Its Kubernetes variant comes with the nextgcore scenario change of nextgsim#469's closing work.

**Revert arms** (`scripts/demo/revert-run.sh`):
- `reverts/442a-echo.patch` removes the demo's Echo offer: no report senses the drone (`first echo from RLS` missing).
- `reverts/442a-rls-handles.patch` brings back the #452 defect for the RLS: its task base has no 6G handles, so the Echo offer returns early, with the same signature.
- `reverts/442a-frame.patch` breaks the ENU frame: `validation {east}` fails.

## Results

No live result is recorded on this page yet. The OpenShift runs of every Kubernetes arm (nextgsim#469's closing work) will be added here with their evidence.

## Honesty labels and limitations

- **Non-normative interfaces.** SEN2 (`/sen2/v0`) is undefined in TS 23.137 and is this project's placeholder; so are the `Nsenf_*` names and bodies, the `+5 s` predicted location, the assistance route and the SenE and AF source allow-lists. The gNB fetches its NRF token as an AF.
- **The KPI is informative.** The 1 m accuracy is TR 22.837 Table 7.2-1's category 3. The verdict is a binomial floor on a 95 % rate per phase, which replaces "p95 ≤ 1 m". Epochs are autocorrelated, so the bound is optimistic. The +5 s / 3 m prediction bound is this project's choice.
- **Truth is simulator ground truth.** The UE's simulated position, not a measured one; the detections are generated from the same position with seeded noise.
- **The motion between heartbeats is the UE's own.** This is a property of the simulator, not of radar. The UE states its simulated velocity in its RLS heartbeats, and once more when it changes (at most ten times a second). The gNB moves the target on from the last heartbeat at that velocity, and the reported Doppler is that velocity's radial part plus the seeded noise. The gNB does not estimate either from the positions it hears, so a take-off or a turn reaches senfd without the lag a real sensing gNB would have. Only when a heartbeat states no velocity (an older UE), or one above 50 m/s, does the gNB estimate it from positions at least 0.5 s apart. senfd is not told: it sees only the reports. [D442S](d442s-sense-to-connect.md) flies on the same scene, so this holds there too.
- **What cov95 checks.** Each reported position is compared with the truth at the report's own time, interpolated between the UE's samples (one a second and one at each change of velocity, at most 1.2 s apart). It counts when the truth is inside the reported 95 % ellipsoid, `(x/a)² + (y/b)² + (dz/h)² ≤ 1`. The wire does not carry the correlation between the horizontal and vertical errors, so the rate of an honest tracker is near 95 %, not exactly 95 %.
- **Cut:** the AGV arm (operator decision, 2026-12-22).

## References

### 3GPP specifications
- TS 23.137, *Integrated Sensing and Communication*: the SenF, the Sensing Entities, sensing service exposure to an AF.
- TS 29.572: the GAD shapes and velocity types the notify bodies borrow.
- TR 22.837 Table 7.2-1, *KPIs for sensing*: category 3 (informative).

### Tickets and pull requests
- Demo ticket: NextgCoreLab/nextgsim#469; program anchor NextgCoreLab/nextgsim#458.
- The gNB's 6G task handles: NextgCoreLab/nextgsim#452, the fix that gave every task its 6G handles; `442a-rls-handles.patch` reverts it for the RLS.
- Act 2: NextgCoreLab/nextgsim#451. The geofence policy on the same flight: [D442F](d442f-geofence-policy.md), NextgCoreLab/nextgsim#798.
