# D447F: what changed, what was, and where a UE is handed over (nkef-knowledge)

Demo key `d447f-nkef-knowledge`, ticket [nextgsim#491](https://github.com/NextgCoreLab/nextgsim/issues/491),
program anchor [#458](https://github.com/NextgCoreLab/nextgsim/issues/458). It builds on
[D447A](d447a-nkef-live.md), whose live facts it remembers and offers to others.

**No cluster run has been made yet.** What is written here is held by unit and integration tests
and by the scorer's self-test only.

## Purpose

D447A answers what the network is like now. This demo answers three more questions:

1. **What changed, and what was?** NKEF keeps a bounded history of the cell's congestion level, the
   UEs it holds and the NF instances the NRF lists, and tells the state at a time in the past.
2. **What may I read, and what does it cost?** A consumer sees the sources it was granted, picks one,
   and names the most tokens it wants. No answer costs more, and every token is counted.
3. **Where on its route is a UE handed over?** After a handover has succeeded, NKEF derives where
   the UE was when it reported the better cell, and keeps both cells' levels along the route.

**Not the point:** this looks back, it does not explain causes. It is not MDT and not a coverage map
of an area: it is one line walked by one UE. Counting tokens is metering, not charging.

## How it works

```mermaid
sequenceDiagram
  participant UE
  participant W as gnb-west + NKEF
  participant AMF as amfd
  participant E as gnb-east + NKEF
  participant C as consumer (nr-cli)
  UE->>W: heartbeat (position), answered with the level
  UE->>E: heartbeat (position), answered with the level
  UE->>W: A3 measurement report
  Note over W: kept with the position it was made at
  W->>AMF: Handover Required
  AMF->>W: Handover Command
  Note over W: the boundary waits
  UE->>E: arrives
  E->>AMF: Handover Notify
  AMF->>W: UE Context Release Command, "Successful handover"
  Note over W: the boundary is derived
  C->>W: nkef-sources, nkef-retrieve, nkef-changes, nkef-at
```

### The history

- Three kinds of change: `level` (Low, Medium or High, D447A's project-defined levels),
  `membership` (a UE came or left, and how many the cell holds) and `status` (`live` or `expired`).
- A level counts once it was seen in two load windows in a row, so that one window does not flap it.
- Each change has a number and a time. Order goes by the number, spans of time by a clock that is
  never set, and only `--t <RFC 3339>` by the wall clock.
- It is bounded: 64 changes per cell, UE or NF instance, by default. What was dropped is told as
  unknown, never guessed.
- NKEF is told of things without waiting. If its inbox is full, the message is lost and counted
  (`tees_dropped`), and from then on no answer about the past claims to be complete.
- The history starts with the mode `on` and is lost when the gNB restarts.

### The sources

| source | holds | an external consumer may have it |
|---|---|---|
| `nrf-profiles` | NF instances the NRF lists, and those it stopped listing | no |
| `ran-load` | the cell's load | yes, as `area-<n>` with a level only |
| `network-changes` | the history | yes, the areas' levels only |
| `handover-boundary` | the boundaries | no |

`nkef_live.consumers` in the gNB's config grants them. Everything else is denied and counted.
An answer starts with a header that ends in `tokens=<cost>/<budget>`. The cost is the number of
words in the whole answer, header included. Entries are left out from the first that does not fit.
A budget that does not even hold the header gives an error that names the smallest one that does.
Once a message to NKEF was lost, the header has `tees_dropped=<n>` too, for every source but
`nrf-profiles`: NKEF waits for the NRF's answers, so none of them is lost.

**A consumer's name is its own claim.** Nothing authenticates it: the commands are `nr-cli`'s, on
the gNB's loopback address.

### The rule for a boundary

A boundary is derived when all of these hold:

1. The UE's **A3 report** named the target cell.
2. The report is **at most 5 s old at the Handover Command**: two of the UE's RRC cycles. An older
   one belongs to another occasion.
3. The UE's position was **at most 2 s old** at the report.
4. The AMF **releases the UE at the source with the cause "Successful handover"**
   (TS 38.413 §8.4.1, §9.3.1.2), within 10 s of the Handover Command. The Handover Command alone
   proves nothing: the UE may never arrive.

It carries the UE's x, both cells, both levels as the UE reported them and the report's number.
Every handover that ends in another way gives a reason instead:

| reason | what happened |
|---|---|
| `other-cause` | the UE was released for another reason, by an NG Reset, or with the AMF's association |
| `cancelled` | the source sent Handover Cancel, or the UE came back to it |
| `replaced` | another Handover Command for the UE came first; that one waits now |
| `no-release` | no release came within 10 s |
| `no-a3-report` | no report of the target cell was recent enough |
| `stale-position` | the UE's position was unknown or too old |
| `rule-off` | the mode is `legacy` |

The boundaries are off for the whole run beside a demo that hands UEs over by itself (D441D, D446A,
D442S and others), because the reported A3 is not what moves the UE there. The gNB says so at
startup and in `nkef-status`. The history and the other sources go on.

### Toggles

| gate | value |
|---|---|
| cargo feature (nextgsim-gnb) | `nkef-sba` (with `6g`, or at least `nextgsim-nkef`) |
| config | D447A's, and `demo.d447f-nkef-knowledge: { enabled: true, mode: "on" }`; `nkef_live.consumers`, `max_budget_tokens`, `history_max`, `history_subjects_max`, `congestion_debounce_windows` |
| needs | `d447a-nkef-live` in mode `on`, at startup and at every switch |
| modes | `on`. `legacy`: D447A as it was, with no history, no sources and no boundary; only the levels along the route are kept |
| switching | `nr-cli <gnb> -e "demo d447f-nkef-knowledge set mode=legacy"`, audited |

Without the demo the gNB does and logs nothing of this.

### Commands

| command | answer |
|---|---|
| `nkef-changes [--since <n>s] [--entity <name>] [--kind level\|membership\|status] [--as external] [--limit <n>]` | the changes, oldest first |
| `nkef-at <entity> --t -<n>s` or `--t <RFC 3339>` | the state then |
| `nkef-sources [--consumer <name>]` | the sources, with their size and age |
| `nkef-retrieve --consumer <name> --source <source> --budget <tokens>` | one source, within the budget |
| `nkef-usage` | retrievals, denials and tokens, by consumer and source |
| `nkef-boundary`, `nkef-bins [--ue <id>]` | for whoever runs the gNB: the boundaries, and this cell's level per 2.5 m of the route |

All are answered from what NKEF holds: none sends a request to an NF.

## Components

| Component | Repo / crate | Role in this demo | Gate |
|---|---|---|---|
| History, sources, route | nextgsim `nextgsim-nkef` (`live/history.rs`, `live/catalogue.rs`, `live/route.rs`) | What is kept and told, without I/O | feature `nkef-sba` pulls it in |
| gNB NKEF task and tees | nextgsim `nextgsim-gnb` (`nkef/`; the RLS, RRC and NGAP tasks) | Heartbeats, measurement reports and the steps of the N2 handover go to NKEF with the time they were seen at; the commands | feature `nkef-sba`; the demo key |
| UE | nextgsim `nextgsim-ue` | Walks, evaluates A3 and reports it | base |
| amfd | nextgcore | Runs the handover; tells where it holds the UE | base |
| nrfd, bsfd | nextgcore | The BSF goes silent and the NRF suspends it | base |
| Scorer | nextgsim `scripts/demo/d447f_score.py` | Judges a run | demo harness |
| Overlay | nextgcore `deploy/eks/overlays/demo-d447f-nkef-knowledge` | The run | demo harness |

### Interfaces and procedures

| Interface | Procedure | 3GPP reference |
|---|---|---|
| Uu | Event A3, entering condition A3-1 | TS 38.331 §5.5.4.4 |
| N2 | Handover Preparation, Handover Notification, UE Context Release | TS 38.413 §8.4.1, §8.4.3, §8.3.3 |
| Namf (gNB NKEF → amfd) | Event Exposure, as in D447A; non-normative, a RAN node is not among its consumers | TS 29.518 §5.3.1.1 |
| Northbound | Sources of different types with their restrictions and cost, picked by a consumer with a maximum amount of data | TR 22.870 §6.13 (a 6G study) |

## How to run it

On Kubernetes only, from nextgcore, with nextgsim checked out beside it. The gNB image is built with
`--features 6g,nkef-sba` and carries `nr-cli`; the UE image needs `ping` and `iproute2`:

```bash
SIM_IMAGE_TAG=<tag> SIM_SHA=<nextgsim sha> k8s/demo-check.sh d447f-nkef-knowledge on
SIM_IMAGE_TAG=<tag> SIM_SHA=<nextgsim sha> k8s/demo-check.sh d447f-nkef-knowledge legacy
SIM_IMAGE_TAG=<tag> SIM_SHA=<nextgsim sha> k8s/demo-check.sh d447f-nkef-knowledge off
```

The overlay renders for OpenShift, kind and EKS (`PLATFORM`). Only OpenShift is meant to be run.
**There is no compose stack, no nightly job and no kind run of this demo.**

### What a run shows

The UE walks from x 35 to x 85 between gnb-west (x 0) and gnb-east (x 120). Before the walk the cell
is loaded twice with pings. After it, the BSF is cut off by a NetworkPolicy, and two consumers read
the sources. The scorer's checks, each with a planted fault in `test_d447f_score.py` that it alone,
or it first of all, must notice:

| check | holds when |
|---|---|
| `one-boundary`, `after-release`, `from-the-report` | one handover gives one boundary, after the release, from the last report before the Handover Command |
| `bins-cross` | by both cells' own levels, A3 starts to hold once along the route, with at least 3 bins on each side |
| `boundary-place` | the boundary lies 2.5 to 15 m past that crossing |
| `amf-moved` | the AMF held the UE at gnb-west, then at gnb-east |
| `level-history` | each burst gives exactly two changes of level |
| `state-at` | the state in the first burst, before the UE left and after it |
| `nf-expired` | the NRF suspended the BSF, which did not deregister, and the history tells |
| `outside` | the external consumer learns the levels and nothing else |
| `budget`, `metered`, `denials`, `catalogue` | the words counted again from each answer are what it says, within its budget, and what the usage adds up to; denials are answered, counted and logged |
| `from-the-store` | reading the sources gave the AMF no subscription |
| `nothing-dropped` | no message to NKEF was lost |
| `demo-on`, `handover`, `session`, `no-identity` | the frame: the demo is on, the handover ran, the pings came back after it, no IMSI in a log line or an answer of the demo |

**Why 2.5 to 15 m.** The UE checks A3 only on its RRC cycle, every 2.5 s, and reports at the second
check that holds. It walks 2.5 m/s, and the position kept with its report is up to 1 s old. The
bound leaves room on both sides of that, and was fixed before any run. A boundary outside it is a
finding to explain, not a reason to move the bound. The cycle is a property of this simulator:
TS 38.331 §5.5.4.1 has the condition hold during the whole time-to-trigger.

**A stalled burst.** If the pings of a burst paused for more than 0.5 s and the count of changes is
off, `level-history` is inconclusive (exit 4), not failed: the load was not steady. The first burst
gets no such allowance.

**The NetworkPolicy.** Some network plugins accept a NetworkPolicy and do not enforce it. So the
scenario asks from the BSF's pod whether the NRF still answers. If the NRF never suspends the BSF,
`nf-expired` fails, names the policy `bsf-no-egress`, and says whether the plugin enforced it.

### Revert arms

Each takes one part of the demo away (`scripts/demo/reverts/<arm>.patch`), and something must notice.
All eight are held by a named unit test (`scripts/demo/d447f-reverts.sh`, in CI). Three are for the
cluster as well: a gNB image with the patch must fail the named check.

| arm | taken away | unit test | on the cluster |
|---|---|---|---|
| `447f-release-gate` | the wait for the release | `a_handover_that_ends_another_way_leaves_nothing_waiting` | `DEMO_VARIANT=revert-release-gate`: `after-release` |
| `447f-history` | the changes | `a_run_lists_what_changed_in_order` | `DEMO_VARIANT=revert-history`: `level-history` |
| `447f-budget` | the budget | `no_answer_costs_more_than_its_budget` | `DEMO_VARIANT=revert-budget`: `budget` |
| `447f-meter` | the count of tokens | `what_was_not_granted_is_denied_and_counted` | no; a scorer control |
| `447f-derived` | the level, for the raw throughput | `a_level_counts_once_seen_in_two_windows_in_a_row` | no; a scorer control |
| `447f-evict` | the bound of the history | `a_dropped_change_makes_the_time_before_it_unknown_and_nothing_else` | no, and no scorer control: a run never reaches 64 changes |
| `447f-release-tee` | the news of a release | `a_successful_handover_gives_its_boundary` | no; a scorer control |
| `447f-n2-tee` | the news of a Handover Command | `a_successful_handover_gives_its_boundary` | no; a scorer control |

## Limits

- The levels follow a model in which each metre costs 1 dB, and the position is the simulator's own.
- The AMF's location is read for one configured subscriber.
- NWDAF analytics as a source, and exposure through the NEF and CAPIF, are future work.

## Results

None yet: the demo has not run on a cluster.
