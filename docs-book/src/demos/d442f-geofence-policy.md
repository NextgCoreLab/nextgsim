# D442F: a sensed geofence breach lowers the drone's session rate

> Non-normative demo. The `Nsenf_*` bodies and SEN2 are this project's placeholders. No 3GPP text ties a Session-AMBR to an area. The detections are synthetic; this is not a radar or PHY demo.

## Purpose

Show a core sensing event driving a real 5GC policy change. nextgcore's Sensing Function (`senfd`) reports that a tracked object entered a no-fly area. An AF asks the PCF for a policy on the drone's PDU session, and the session's rate drops, in the core, at the UPF and in the UE. When the drone leaves, the rate comes back.

**Success signal:** the AF logs `GEOFENCE restrict` and creates one app session; pcfd caps the Session-AMBR for it; smfd logs one PDU Session Modification from the subscribed rate to the cap, with the 5QI unchanged; the UE logs `network set Session-AMBR`; the uplink falls to the cap, and the gNB logs that packets are over the UE-AMBR or upfd counts `qer_gate` drops (both police this rate, and the gNB's bucket is empty first). After LEAVING the same chain restores the subscribed rate.

**Not the point:** the sensing physics, or how a real network would recognise a drone.

Anchor: nextgsim#798. Program: nextgsim#458. It builds on [D442A](d442a-senf-tracking.md), which has the tracker, the two sensing gNBs and the flight.

## How it works

```mermaid
sequenceDiagram
  participant S as senfd
  participant AF as AF
  participant P as pcfd
  participant M as smfd
  participant U as upfd
  participant UE as UE (drone)
  S->>AF: Nsenf event OBJECT_ENTERING_AREA (object id)
  AF->>AF: is it the drone? (ground truth, a demo aid)
  AF->>P: Npcf_PolicyAuthorization Create (afAppId, UE IPv4)
  P->>M: Npcf_SMPolicyControl UpdateNotify (Session-AMBR = cap)
  M->>U: PFCP: session QER rate
  M->>UE: PDU SESSION MODIFICATION COMMAND (Session-AMBR)
  Note over S,UE: the drone leaves
  S->>AF: OBJECT_LEAVING_AREA
  AF->>P: Npcf_PolicyAuthorization Delete
  P->>M: UpdateNotify (subscribed Session-AMBR)
```

1. **The flight** is D442A's: the drone hovers at (15, 0, 30), then flies east at 1 m/s. The no-fly area lies between 25 m and 45 m east, so the drone is inside for about 20 s.
2. **The traffic.** The drone's UE sends 4 Mbps of UDP uplink during the whole flight. The cap is 1 Mbps, the subscribed Session-AMBR is far above both.
3. **The policy** is PCF local policy, behind the cargo feature `demo-d442f-geofence-policy` and the demo block. While an app session with the configured `afAppId` exists, pcfd caps that PDU session. It clears its record of the cap only when the SMF has confirmed the restore.
4. **When the AF lifts the restriction.** It always logs the reason:

| Reason | When |
|---|---|
| `leaving` | senfd reports LEAVING for the drone's object |
| `left-unseen` | senfd lists the drone outside the area, under a new object id, or for 3 s without a LEAVING |
| `track-lost` | no report has listed the drone for the hold time |
| `terminated` | the PCF ended the app session (TS 29.514 §4.2.5.3) |
| `window-ended`, `no-termination`, `stopping` | the AF's run ends |

senfd gives no LEAVING for a track it loses inside the area, which is why the AF also watches the periodic reports. If senfd tracks the drone again inside the area within the hold time, the AF keeps the same app session under the new object id.

**The hold time** is the AF's `--geofence-hold-s`, 10 s by default and between 3 s and 60 s.

**Components:**
- **nextgcore:** pcfd with `demo-d442f-geofence-policy` (modes `restrict` and `observe`), the AF (`nsenf_af_probe` with its `--geofence-*` flags), senfd as in D442A. smfd and upfd are unchanged.
- **nextgsim:** the scorer `scripts/demo/d442f_score.py`. The gNBs and the UE are D442A's.

## How to run it

**There is no compose stack for this demo.** It runs on Kubernetes only, from nextgcore's overlay `deploy/eks/overlays/demo-d442f-geofence-policy/`. Its `build-images.sh` builds and pushes the images and prints their tags; the UE image has iperf3. Deploy with the tags in the environment, then, in nextgcore:

```sh
k8s/demo-check.sh d442f-geofence-policy restrict                              # the story
k8s/demo-check.sh d442f-geofence-policy observe
DEMO_VARIANT=track-lost k8s/demo-check.sh d442f-geofence-policy restrict
DEMO_VARIANT=pcf-restart k8s/demo-check.sh d442f-geofence-policy restrict
DEMO_VARIANT=policy-off k8s/demo-check.sh d442f-geofence-policy restrict
DEMO_VARIANT=invalid k8s/demo-check.sh d442f-geofence-policy restrict
k8s/demo-check.sh d442f-geofence-policy off
```

**The scorer** reads a captured run directory. Its header has the layout:

```sh
python3 -I scripts/demo/d442f_score.py --arm restrict --dir <run directory>
```

### The arms

| Arm | What it does | Its signature |
|---|---|---|
| restrict | the story | the success signal above, in order, each step once |
| observe | pcfd logs the app session and caps nothing | no Session-AMBR change, no drop, full rate; scored as the story, it must fail the `cap` check |
| track-lost | both gNBs stop sensing while the drone is inside | no LEAVING; the AF lifts with `reason=track-lost`, about the hold time after the last report that listed the drone |
| pcf-restart | pcfd restarts under the cap | the cap is reinstated for the same app session, the uplink stays capped, LEAVING restores it |
| off (`DEMO_VARIANT=policy-off`) | D442A runs, pcfd has no demo block, the AF no geofence flags | the area events come; no app session, cap, drop or rate change |
| off-all (mode `off`) | the unchanged default: no demo block in any NF | the gNBs sense no drone; no app session, cap, drop or rate change |
| invalid | an unknown mode | pcfd names it and does not start |

**Revert arms.** Each takes one rule out of pcfd, and the run passes only if the named check then fails (`--expect-fail`) and the checks before it still pass. They need a pcf image built with the overlay's patch, tagged `<...>-revert-<patch>`:

| `DEMO_VARIANT` | Patch | What it removes | The check that must fail |
|---|---|---|---|
| `revert-cap` | `798-no-cap-on-create` | the cap when the app session is created | `cap` |
| `revert-restore` | `798-no-restore-on-delete` | the restore when it is deleted | `restore` |

## Results

No live run yet. The scorer is tested on synthetic runs: each arm's healthy run, and planted failures. The AF's rules were also replayed by hand over three recorded D442A runs on OpenShift: it restricted at ENTERING in each, and lifted with `leaving` in one and `track-lost` in the two where LEAVING never came.

## Honesty labels and limitations

- **A lost track fails open.** When senfd has not listed the drone for the hold time, the AF lifts the restriction, even if the drone is still inside. The AF cannot tell such a drone from one that left unseen, and holding for ever would leave that one restricted until its PDU session ends. A deployment that enforces a no-fly area for safety would need the opposite choice and another way out.
- **A killed AF leaves the cap.** Nobody then deletes the app session, so the drone stays capped until its PDU session is released. The same holds when the PCF's answer to the create is lost. An AF that is stopped normally deletes the app session first.
- **Knowing which object is the drone is a demo aid, non-normative.** senfd's events name an object, not a UE. The AF takes the object nearest to the simulator's ground truth, within 10 m. A real AF has no ground truth, and would need the identity from elsewhere. The scorer prints how often the AF rejected an object.
- **The Session-AMBR as the lever is this project's choice.** TS 29.514 lets an AF ask for a policy by `afAppId`; what the PCF does with it is local policy.
- **It does not run together with D441A**, which also sets the Session-AMBR. pcfd refuses to start with both.
- **One clock.** The scorer compares the logs of several pods, so all pods of a run sit on one node.
- **Truth and motion** have D442A's [limitations](d442a-senf-tracking.md#honesty-labels-and-limitations).

## References

### 3GPP specifications
- TS 23.137 V20.0.0, *Integrated Sensing and Communication*, Stage 2.
- TS 29.514 §4.2.2.2, §4.2.4.2, §4.2.5.3, `Npcf_PolicyAuthorization` create, delete and termination.
- TS 29.512 §4.2.3.2, `Npcf_SMPolicyControl_UpdateNotify`.
- TS 23.502 §4.3.3.2, PDU session modification; TS 24.501 §9.11.4.14, Session-AMBR.

### Tickets
- Demo ticket: NextgCoreLab/nextgsim#798; program anchor NextgCoreLab/nextgsim#458.
- D442A: NextgCoreLab/nextgsim#469.
