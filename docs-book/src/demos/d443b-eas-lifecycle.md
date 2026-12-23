# D443B: the edge server that starts when it is asked for, and leaves

> Non-normative demo. The EES procedures are 3GPP's; what starts and stops the edge servers is a pair of shell scripts, **stand-ins for the ECSP management system** (TS 28.538), which this demo does not implement.

## Purpose

Show core developers two things about the life of an Edge Application Server (EAS):

- **Act 1, dynamic instantiation (TS 23.558 §8.12).** The UE asks eesd for an EAS that is not running. eesd triggers its instantiation, holds the answer, and answers with the EAS once it has registered.
- **Act 2, scale-out and scale-in.** Under load a replica of an EAS starts. eesd notifies the UE, whose next job goes to the replica with no further request to eesd. When the replica stops, eesd notifies again and the UE selects again.

**Success signal:** the UE logs `SHE: discovery req=1 result=200 discoveredEas=[eas-ar] easInstInfos={eas-ar:INSTANTIATED}`, then `SHE: switch eas-regional -> eas-local-2 reason=notify`, then `SHE: switch eas-local-2 -> eas-local reason=disabled`, with a job run on each EAS after its line. In mode `control` the same stimulus gives a plain miss (204) and no switch.

**Not the point:** a management system, an autoscaler, or a good placement rule.

Anchor: nextgsim#472. Program: nextgsim#458. It is built on [D443A](d443a-edge-budget.md) and needs it active: its three EASes, its measured budget and its EEC client.

## How it works

```mermaid
sequenceDiagram
  participant UE as UE (EEC)
  participant E as eesd
  participant S as stand-ins (ECSP, scaler)
  participant X as EAS sidecars
  Note over UE,X: Act 1
  UE->>E: Eees_EASDiscovery (AC ac-ar, easIntTrigSup, EdgeApp_2)
  E->>S: trigger file in the spool (seq, easId, reqComp)
  S->>X: start eas-ar
  X->>E: Eees_EASRegistration (eas-ar)
  E->>UE: 200 discoveredEas=[eas-ar], easInstInfos INSTANTIATED
  UE->>X: one job on eas-ar
  Note over UE,X: Act 2
  UE->>E: Eees_EASDiscovery_Subscribe (EAS_AVAILABILITY_CHANGE), one EEC registration, kept
  S->>X: eas-local is out of compute: start eas-local-2
  X->>E: Eees_EASRegistration (eas-local-2)
  E->>UE: Eees_EASDiscovery_Notify
  UE->>X: jobs on eas-local-2
  S->>X: eas-local has compute again: stop eas-local-2
  X->>E: Eees_EASRegistration deregister
  E->>UE: Eees_EASDiscovery_Notify (DISABLED)
  UE->>E: selection on the kept registration
  UE->>X: jobs on eas-local
```

**Modes** (key `d443b-eas-lifecycle`, on eesd, the UE and the EAS sidecar; an unknown mode ends start-up):

| Mode | Act 1 | Act 2 |
|---|---|---|
| `lifecycle` (default) | by discovery request | subscribed |
| `lifecycle-sub` | by a discovery subscription: the answer is its notification | subscribed |
| `control` | the UE does not offer the trigger | not subscribed; each job asks eesd, as in D443A |

`nr-cli <ue> demo d443b-eas-lifecycle set mode=control` switches the UE at run time (audited): it deletes its subscription and closes its receiver.

**The re-rank rule is the demo's.** TS 23.558 §8.5.2.3.3 leaves the choice among discovered EASes to the EEC. Here a notified EAS takes the next job when its advertised `maxRespTime + ceil(reqComp / avlComp)` is strictly below the current EAS's latency. An EAS that leaves two jobs in a row unanswered is dropped and the UE selects again at eesd, so a lost notification costs two jobs and not the service.

## Components

| Component | Repo / crate | Role in this demo | Gate |
|---|---|---|---|
| eesd | nextgcore `nextgcore-eesd` | Triggers the instantiation, holds the discovery answer for at most `wait_ms`, and notifies discovery subscribers when an EAS registers or leaves | feature `demo-d443b-eas-lifecycle`, the `demo:` block and `ees.eas_instantiation` for Act 1; the notifications are base code (nextgcore#2317) |
| UE EEC client | nextgsim `nextgsim-ue`, `nextgsim-she` (`d443b`) | Act 1's discovery, the subscription, the notification receiver, the re-rank; `nr-cli <ue> she-lifecycle act1\|status\|metrics` | feature `demo-d443b-eas-lifecycle`, the `demo:` block, `eec.notify` and `eec.act1` |
| EAS sidecar | nextgsim `nr-she-eas` | D443A's EASes, plus eas-ar and eas-local-2; deregisters on scale-in | the same feature and block |
| `ecsp-standin.sh` | nextgcore overlay | **Stand-in** for the ECSP management system: reads eesd's trigger files and starts eas-ar | demo harness |
| `scaler.sh` | nextgcore overlay | **Stand-in** for the scaling of TS 28.538: a threshold on eas-local's advertised compute (out at 5 or less, in at 40 or more, twice in a row) | demo harness |
| `nr-delay-relay` | nextgsim `nextgsim-delay-relay` | The EASes' distances, as a userspace delay; no `tc`, no kernel module, no change to a node | demo harness |

### The notification receiver

- It listens on the UE pod's own address, port 9472, on the **core-side pod network**. The notifications do not cross the PDU session. That the UE may listen there was approved for this demo (decision of 2026-11-17); the ticket's first text, which kept the receiver off `eth0`, is superseded.
- It is open only while the UE holds a subscription. Only eesd's pod addresses may deliver.
- Each subscription has its own callback URI, ending in a token of 128 random bits. No part of a token is logged; eesd's and the UE's lines carry `subId` and `seq` instead.
- Its answers:

| Notification | Answer |
|---|---|
| from any other source, whatever its path | 403, before the path is looked at |
| from eesd, with an unknown token | 404 |
| from eesd, body not a notification | 400 |
| from eesd, body over 1 MiB | 413 |

The ticket asked for 403 on a wrong token too. 404 is the specified answer: the token is part of the callback URI's path, which names an HTTP resource on the consumer (TS 29.501 §4.4.3), and a request for a resource that does not exist is answered 404 (TS 29.500 §5.2.7.2). It also has the right effect on the notifier, which should stop sending to a URI that answers 404 (TS 29.500 §6.2.3). An unlisted sender learns nothing from it: it gets 403 either way.

## How to run it

The overlay is nextgcore's `deploy/eks/overlays/demo-d443b-eas-lifecycle`, for EKS, kind and OpenShift. There is no compose version. With a cluster and the demo images:

```bash
# in nextgcore; PLATFORM is eks, kind or openshift (with OPENSHIFT_PROJECT)
k8s/demo-check.sh d443b-eas-lifecycle lifecycle
DEMO_VARIANT=no-scaler k8s/demo-check.sh d443b-eas-lifecycle lifecycle
deploy/eks/overlays/demo-d443b-eas-lifecycle/test-scenario.sh   # the harness's self-test, no cluster
```

`scenario.sh`'s header describes every arm, and `analyze.py` holds the checks. Events of different pods are tied by id (`req=`, `seq=`, `subId=`, `job=`), never by comparing clocks.

## Results

**OpenShift, 2026-12-23**, images from nextgcore `7b309ac8` and nextgsim `360ca36e`. In these runs each step of Act 2 had **three** jobs.

| Arm | Result | What it showed |
|---|---|---|
| `lifecycle` | holds | eas-ar ready 2568 ms after the trigger, one job on it. Then three jobs each on eas-regional, on eas-local-2 (after one notification, with no request to eesd) and on eas-local |
| `lifecycle-sub` | holds | the same, Act 1 answered by the notification after 2341 ms, and that subscription deleted |
| `control` | holds | 204 and no trigger, with the stand-in watching; the replica starts and the jobs stay on eas-regional |
| `lifecycle`, `no-standin` | holds | nobody starts eas-ar: eesd answers `INSTANTIABLE` after 15000 ms, and no job runs |
| `lifecycle`, `no-scaler` | holds | no replica, no switch, the jobs stay on eas-regional |
| `off` | holds | no demo line in eesd, smfd, the UE or the sidecar, and no `she-lifecycle` command |

`lifecycle` completed five runs that day and held in three:
- one failed on a fault of the check, since corrected: the notification was sent and followed, but the check looked for another text of eesd's log line;
- one failed in step `load`: the measured delay on the shared node put eas-regional's budget at 17 ms, over the 15 ms deadline, so eesd selected no EAS for the first two jobs and they ran on the device (nextgcore#2589).

One job of a run that held (18 ms) and one of `control` (17 ms) missed the 15 ms deadline. The harness has since moved to ten jobs per step, with at least 95 % of an arm's jobs on time. **No run has used that rule yet.**

**Not run yet on a cluster.** These arms exist, with their checks tested against made-up captures only:

| Arm (`lifecycle` with) | What must happen |
|---|---|
| `patch-out-notify` | eesd built without the notifications: step `out` fails for want of one, and the jobs stay on eas-regional |
| `no-removal-notify` | eesd built without nextgcore#2317's removal notice: step `in` fails for want of one, two jobs go unanswered, then the UE selects again |
| `bind-loopback` | the receiver on 127.0.0.1: eesd cannot deliver, and step `out` fails on that |
| `forged-notify` | the four answers in the table above, from the smf and ees pods; the UE takes none, and the rest is `lifecycle`'s |
| `switch-control` | `set mode=bogus` is refused; `set mode=control` ends the subscription, and the scale-out is not notified |

**Unit tests** cover the receiver's four answers, the run-time switch, the fall-back after two unanswered jobs, a token in no log, and a start-up refused for an unknown mode.

## Honesty labels and limitations

- **The ECSP and the scaler are stand-ins.** TS 23.558 §8.12 leaves instantiation to the ECSP management system (TS 28.538). Here a script reads a trigger file, and another watches one number.
- **The EASes are prepared beforehand.** eas-ar and eas-local-2 get their key and their place in the NRF's trust before Act 1; each is started once for that and stopped. Act 1 measures a process start and a registration, not the pull of an image or the creation of a pod.
- **Distinct EASIDs.** eas-local-2 is a replica of eas-local with an EASID of its own, contrary to TS 23.558 §7.2.4, where all instances of an application share one. It is inherited from D443A.
- **Interpretations.**
  - An `INSTANTIABLE` answer is a 200 with an empty `discoveredEas`, although TS 24.558 §5.3.2.2.2 gives 204 for no match: the same clause has `easInstInfos` sent without an EAS profile.
  - eesd reports an EAS that left with `statusVal` `DISABLED`, and one that registered without `statusVal`; the UE takes the latter as enabled.
- **Security.** EDGE-1 security is TS 33.558's, which this repository's specification set does not hold. The callback token and the source list are the demo's own, and the notification path is plain HTTP/2 on the pod network.
- **One UE, and delays that are emulated** in userspace (`nr-delay-relay`); compute is a sleep, as in D443A.

## References

### 3GPP specifications
- TS 23.558 §8.12, *Dynamic EAS instantiation triggering*: Act 1.
- TS 23.558 §8.5.2.3, *Subscribe-notify model*: Act 2, and Act 1 in `lifecycle-sub`.
- TS 24.558 §5.3.2.2.2 and §5.3.2.3.2: the discovery request and subscription, with `easIntTrigSup` and `easInstInfos`.
- TS 29.558 §5.2.2: the EASes' registration and deregistration.
- TS 28.538: edge computing management, stood in for.
- TS 29.501 §4.4.3, TS 29.500 §5.2.7.2 and §6.2.3: the callback URI, and 404.

### Tickets
- NextgCoreLab/nextgsim#472 (this demo), NextgCoreLab/nextgsim#471 (D443A), NextgCoreLab/nextgsim#458 (program)
- NextgCoreLab/nextgcore#2317 (discovery notifications), NextgCoreLab/nextgcore#2589 (the deadline on a shared node)
