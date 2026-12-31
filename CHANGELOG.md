# Changelog

All notable changes to **nextgsim** are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Scope of validation.** nextgsim is a research/interop 5G UE + gNB simulator validated
> against our own `nextgcore` (matched-sim), **not** against a real gNB/UE/core or a
> conformance suite. The 6G research crates (ISAC / FL / SHE / NKEF / agent) are prototypes,
> disabled by default; there is no frozen 3GPP Rel-20 stage-3 spec.

## [Unreleased]

### Upgrade notes
- Update the gNB and the UE simulator together. SRB2 uses two new channel values on the simulated
  radio link (11 and 12), which an older gNB or UE does not know, so NAS messages are lost after the
  first PDU session (#937).
- The gNB and the UE have to be of the same release: the SFN follows the GPS time now, and the UE
  misses pages otherwise (NextgCoreLab/nextgcore#3632).
- gNB: `ntn_config.propagation_delay_us` has no effect any more; the delay is that of the distance
  (#1066).
- gNB and UE: a cell with `snpn_config` is for SNPN UEs only. Give a UE that is to use it a
  `snpn_config` too (#1079).
- UE: without an NSSAI inclusion mode from the AMF the UE names no slice to the gNB, which then
  chooses the AMF without it. The AMF of nextgcore sends none. With `default_nssai_inclusion_mode_c:
  true` in the UE configuration the UE names its requested slices in its home PLMN after the first
  registration there. The log line is now `Signalling {} S-NSSAI(s) in RRCSetupComplete`, without
  the word "configured" (#1103).
- With NIA3 the gNB and the UE have to be of the same release (#1096).
- UE: `nr-cli <ue> ps-establish` refuses an unknown type or option, a missing value and an S-NSSAI
  out of range, where it set up another session before. Check scripts that use it (#1099).

### Added
- Demo D446C on the gNB (#485, feature `demo-d446c-agent-oauth`, key `d446c-agent-oauth`, modes
  `granted` and `deny-default`, held by nwdafd): the agents of the new `agent_oauth` block ask for
  the NWDAF's NF load analytics. A `client-credentials` agent registers at the NRF as an AF with its
  own certificate and key and calls the NWDAF only with a token the NRF issued; a `forged-bearer`
  agent calls it with one it signed itself. What the NRF and the NWDAF answered is in `nr-cli <gnb>
  agent-audit`. Without the feature or the demo, the block is ignored.
- `raw-bearer` feature of `nextgsim-sbi-client` (#485, off by default):
  `SbiClient::request_with_raw_bearer` sends a request with a caller-supplied bearer token, for a
  demo's negative arm that shows a NF refusing a token the NRF did not issue. Each use is one WARN
  line without the token. `scripts/check_raw_bearer.sh` fails CI when a release build, the default
  build or any crate feature outside its list enables it.
- Demo D445D in the UE's FL client (#481, feature `demo-d445d-fl-handover`, modes `handover`,
  `no-handover` and `rolling`; it needs D445A in `t8-exclusion`). `fl.hold_submit_round` holds the
  update of one round until `nr-cli <ue> fl-release <round>`, at most `fl.hold_timeout_s` (75 s), so
  that an N2 handover falls inside the round. Without the demo a hold is refused and the client is
  unchanged. The overlay follows in nextgcore. Part of #481
- Demo D447F on the gNB (#491, feature `nkef-sba`, key `d447f-nkef-knowledge`, modes `on` and
  `legacy`; it needs D447A in mode `on`, at startup and at every switch). In `on` the NKEF task
  records what changed: the congestion level of the cell, the NF instances the NRF lists, and the
  UEs with a context on this gNB. `nr-cli <gnb> nkef-changes` lists the changes and `nkef-at
  <entity> --t <time>` tells the state at a past instant, or that it is not known. In `legacy`
  nothing is recorded. The same demo describes four knowledge sources (`nkef-sources`) and answers a
  configured consumer from one of them within a token budget (`nkef-retrieve --consumer <name>
  --source <source> --budget <tokens>`); each retrieval is counted (`nkef-usage`), and what was not
  granted under `nkef_live.consumers` is denied. An answer's first line has `tees_dropped=<n>` once
  a message to NKEF was lost, for the sources the gNB feeds. The demo also derives where on its
  route a UE was handed over (`nkef-boundary`), from the A3 report that led to an N2 handover which
  ended with the release cause "Successful handover", and keeps this cell's level along the route
  (`nkef-bins`). `nkef_live` takes `history_max`, `history_subjects_max`,
  `congestion_debounce_windows`, `consumers` and `max_budget_tokens`. Without the demo, D447A's answers do not change. Part of #491
- Demo D443A on the gNB (#795, feature `demo-d443a-edge-budget`): with the demo enabled, the new
  `n3_relay` block puts N3 behind an `nr-delay-relay` in the gNB's network namespace, so Act 3's N3
  delay needs no `tc netem`. The gNB binds a loopback address and sends its uplink to the relay; the
  addresses and TEIDs it announces over NGAP do not change, and the QoS monitoring round trip shows
  the delay of both directions. Without the feature or the demo, the block is ignored.
- `nr-delay-relay` (new crate `nextgsim-delay-relay`, #472 P4): a userspace UDP/TCP relay that adds
  a fixed delay plus uniform jitter to each direction of a route, for the edge demos where `tc
  netem` is not available (`D443_NETEM=relay`; no capabilities, no node changes). It keeps every
  flow in order, bounds its queues (UDP drops are counted; TCP pushes back), changes a delay at run
  time over a loopback control socket (`nr-delay-relay ctl ... set <route> delay_ms=F`), and with
  `--src-map loopback24` (Linux) shows a client a.b.c.d to the target as 127.b.c.d. Its banner
  starts with "delay emulated in userspace relay (no tc/netem)" and every other INFO line ends
  with "(delay emulated in userspace relay)". Demo tooling, never published.
- The models of demo D443A's cascade run (#474, feature `demo-d443a-edge-budget` of
  `nextgsim-semantic`): a small linear classifier for the UE and a larger one for the EAS over
  D444A's synthetic task, their committed weights (checked by SHA-256), 200 frozen held-out samples
  and the generator of all three. On the held-out samples the small model alone answers 172
  correctly and the cascade 193, escalating 77. Nothing uses them yet. Part of #474
- The cascade run's exchange and gate (#474 PR 2, feature `demo-d443a-edge-budget`):
  `nr-she-eas --infer <sha256>` opens a third UDP listener (`infer_port`, default 9474) that
  classifies samples with the large model, if the compiled-in weights have that hash; if not, it logs
  an ERROR and opens none. Requests are fixed at 288 octets, answers at 64, and each source address
  gets 50 a second. `nextgsim_she::d443a::cascade` is the UE's gate: it keeps a sample or sends it to
  the first `discoveredEas`, and names the reason. No UE command uses it yet. Part of #474
- `nr-cli <ue> she-offload cascade batch=<id> [count=<n>] [policy=<p>]` (#474 PR 3, feature
  `demo-d443a-edge-budget`, new config block `eec.cascade`): the UE classifies the held-out samples
  and sends the unsure ones to the EAS the EES selected, if eesd's `achievableLatency` is within the
  UE's deadline. One `CASCADE` line per sample and a `CASCADE-SUMMARY` line per batch.
  `she-offload policy <p>` changes the running batch's policy. If the small model's weights do not
  have the configured hash, no batch runs. Without the block nothing changes. Part of #474
- The cascade run's two code reverts (#474): `reverts/d443a-cascade-static-eas.patch` and
  `reverts/d443a-cascade-no-deadline-gate.patch`, with `scripts/demo/d443a-cascade-reverts.sh`, which
  runs each against the gate's unit test. The D443A page has a section on the run. Part of #474
- Demo D443B on the EAS sidecar (#472, feature `demo-d443b-eas-lifecycle`, key `d443b-eas-lifecycle`,
  modes `lifecycle`, `lifecycle-sub` and `control`; it needs D443A). With the demo enabled,
  `nr-she-eas` takes SIGUSR2 as the scale-in: it logs `EAS-UNLOAD`, deletes its EAS registration at
  the EES and exits 0, or 1 if the deregistration got no answer. Without the block, or in a build
  without the feature, no handler is installed and SIGUSR2 keeps its default action. Part of #472
- D443B's sidecar knobs (#472 P1b, same feature, each refused unless the demo is enabled and in a
  build without the feature). `nr-she-eas --load-in <path>` reads one line `avl_comp=<n>` from a
  regular file (no symlink, at most 64 octets) on every SIGUSR1 and applies it as `--load` does, so
  the load can rise and fall again; the same value again logs `(unchanged)` and sends no PATCH, and
  a file that cannot be used is one WARN naming the reason, never the contents. Every
  `--kpi-log-s` seconds (default 5) the sidecar logs `EAS-KPI eas=<id> avlComp=<n> reqRate=<r>`,
  `reqRate` being the jobs it executed per second over the period (its own count, not a TS 23.558
  KPI). Part of #472
- `nr-she-eas`'s config takes `bind_address`: what the listeners bind (a relay in front) while
  `address` stays the advertised endPt. Like the sidecar itself, it needs only D443A enabled (#811)
- `nr-cli <gnb> sen2-status` carries `last_error_ms` (#773): the Unix ms at which `last_error`
  was set, `null` until the first failure. Recovery leaves both as they were, so a setup failure
  the client has recovered from is the one older than `last_setup_ms`. Every other key is
  unchanged.
- Demo D446B's check (#484): `scripts/demo/d446b-check.sh` runs the demo on nextgcore's two-gNB
  compose stack with `scripts/demo/d446b.compose.yml` (the UE on the `nextgsim-ue-iperf` image, an
  iperf3 server in the UPF's network namespace on 10.45.0.1:5201, smfd with
  `smf.policy.pcc_sdf_enforcement` on) and the configs in `config/demo-agent-mbr/`. Arms
  `arbitrated`, `no-agents`, `off`, `runtime-switch` and `invalid` collect all their evidence and
  then `scripts/demo/d446b-verdict.sh` judges every item: the gNB audit chain, one PCF create, the
  smfd-upfd-smfd chain on one UPF SEID by timestamp, the iperf3 downlink capped at the MBR (or not),
  and upfd's `qer_gate` drops against iperf3's losses. `scripts/demo/d446b-selftest.sh` checks the
  verdict on canned evidence on every PR, built by `scripts/demo/d446b-fixtures.sh`. The verdict also
  reads `kubectl logs` (with or without `--timestamps`) and a demo gNB named by `D446B_DEMO_GNB`, for
  the k8s scenario. `scripts/demo/d446b-reverts.sh` holds three revert
  arms (smfd's knob off, the supersede patch, no POST: `reverts/446b-post.patch`). Live runs wait
  for the operator's clusters.
- Demo D446B's UE image, `nextgsim-ue-iperf` (#484): the stock UE image plus iperf3 at a pinned
  bookworm version (`docker/demo/Dockerfile.ue-iperf`), for the demo's UE and its downlink sender
  in the UPF's network namespace. `docker/demo/build-ue-iperf.sh <base> <tag>` builds it from a UE
  image that is already local (it never pulls one), then proves the base's layers were reused,
  iperf3 is at the pinned version, and the entrypoint and user are the UE image's. Demo-only: it is
  under `excluded` in `docker/release-images.json` and nothing publishes it. The nightly
  `docker-build` job builds it, and the demo-harness shellcheck now covers `docker/demo/*.sh`.
- Demo D446B on the gNB (#484, feature `demo-d446b-agent-mbr`, key `d446b-agent-mbr`, modes
  `arbitrated` and `no-agents`). In `arbitrated`, at the first tick that finds the cell serving a
  UE, a `premium-qos` and a `fair-share` agent each submit `AdjustQos` on the configured UE's
  downlink flow. The agent coordinator keeps the higher priority (fair-share, 8 against 5:
  configured policy) and executes it once. Its `mar_bw_dl` becomes one Npcf_PolicyAuthorization
  Create to the configured PCF, as a trusted AF with the UE address from config. The POST is
  retried, three attempts in all and at least 2 s apart, only when nothing can have taken effect
  (no connection, or 500 `PDU_SESSION_NOT_AVAILABLE`); a timeout or another 5xx is final and
  audited `ActuationUnknown`. Leaving `arbitrated` cancels a pending retry (`Cancelled`), and a
  POST already out when it does is audited `ActuationLate`. Stated limits: the UE is matched by
  "the cell serves a UE", not by its address, and nothing deletes the app session afterwards.
  Every step goes to the shared `agent-audit`, and an `ActuationResult` now goes to the demo that
  owns the intent, so D446A and D446B can run on one gNB. Startup fails, naming the field, when the
  demo is active without `agent_enabled`, both agents with an MBR above zero, or a usable
  `policy_authorization:` block. Off by default; nothing changes without the feature and the
  `demo:` block.
- The gNB can act as a TS 23.137 Sensing Entity: with a `sen2` block (off by default; `6g` and
  `sbi-client` builds, `isac_enabled`), it registers at the NRF as an AF, sets up at a SenF over
  nextgcore's non-normative `/sen2/v0`, and posts one report of polar detections per period with an
  NRF token for SENF/`sen2`. The SenF's answers set the state (ACTIVE, or IDLE where the gNB only
  polls) and the period, and carry ACTIVATE, DEACTIVATE and PARAMS. Reports
  carry no UE identity. `nr-cli` gains `sen2-status`, and `isac-config enable|disable` now resumes
  or withdraws the reports; the unused `isac-sense` help line is gone. The ISAC engine gains the
  seeded detection stage behind it (`nextgsim_isac::detection`: range, angle and Doppler noise,
  Pd, Poisson false alarms over the coverage volume, multipath ghosts, a value-stable ChaCha8
  stream). Part of #713
- Demo D442A `d442a-senf-tracking` on the gNB (`--features demo-d442a-senf-tracking`, off by
  default; needs `isac_enabled` and a `sen2` block whose `position_enu_m` is the gNB's
  `sim_position`, or startup is refused): each acknowledged UE heartbeat sends the ISAC
  task an identity-free Echo of the UE's simulated position, and the Echoes make the scene the SEN2
  client senses (one source per target by nearest-neighbour association, a velocity over the last
  five Echoes, moved on to each report's time, dropped after 3 s unheard). Modes `honest`, `biased`
  (+2 m on every reported range) and `overconfident` (every reported sigma halved) change only
  what is encoded. The demo's runs set `sen2.model.ghost_rate: 0.05` and
  `ghost_extra_range_m: 4.0`. Part of #469
- gNB config for demo D446B (#484): the agent kinds `fair-share` and `premium-qos`, with the
  downlink bit rate each asks for (`mar_bw_dl`, a TS 29.571 BitRate such as `"1 Mbps"`), and a
  `policy_authorization:` block (`pcf_uri`, `ue_ipv4`, `flow_description`, `notif_uri`) naming the
  PCF the decision goes to. Both are optional and are not written when absent, so an existing
  config reads and writes as before; nothing acts on them yet. `bit_rate_bps` in
  `nextgsim_common::config` reads a BitRate and refuses zero.
- Demo D442A's Act 1 run (nextgsim#469 S3, on demand, no CI job): `config/demo-d442a/` (gnb-west
  at (0, 22, 10) and gnb-east at (120, -22, 10) as SenEs with a 90 m range; the drone UE hovering
  at (15, 0, 30), then flying to (105, 0, 30) at 1 m/s with its truth log on), the gNB entrypoint
  `config/demo-d442a/gnb-start.sh` that writes nextgcore's per-gNB AF instance id into
  `sen2.nf_instance_id`, and `scripts/demo/d442a-check.sh <arm>` on nextgcore's n2ho stack with its
  `docker-compose.demo-d442a.yml` and `scripts/demo/d442a.compose.yml`. `scripts/demo/d442a_score.py`
  scores a captured run: one objectId associated with truth (M = 10, C4a2's; truth matched as senfd
  matches it, the nearest sample within 600 ms), the selection chain, per-phase validation,
  senfd's per-epoch acc_h/acc_v/cov95 verdicts reproduced from the S-P objects as sent (moved along
  their velocity to the truth's time) and summed into each phase line, the per-phase prediction
  verdicts, the vacuous-pass, frame and identity checks, and each arm's
  signature (controls, off shapes, restarts, runtime switch, unlisted SenE, senfd's tracking modes).
  Two revert arms, `442a-echo` and `442a-frame`. Part of #469
- Demo D442F's scorer (nextgsim#798): `scripts/demo/d442f_score.py` judges a run in which the drone
  entering a no-fly area lowers its Session-AMBR, from the AF, pcfd, smfd, UE and upfd evidence, for
  the arms `restrict`, `observe`, `track-lost`, `pcf-restart`, `off`, `off-all` and `invalid`, and for the two
  revert arms with `--expect-fail`. The demo page says what is non-normative. Nothing in the gNB or
  the UE changes. It runs on nextgcore's Kubernetes overlay; there is no compose stack
- Demo D442S `d442s-sense-to-connect` on the gNB (`--features demo-d442s-sense-to-connect`, off
  by default; needs D442A on the same gNB and a `handover_neighbours` entry, and is one of the
  handover demos, at most one per gNB). senfd's SEN2 `HINT` (nextgcore sen2/v0 §5.4) names a
  tracked object's detections in one of this gNB's reports and the next SenE's NCI. The gNB links
  those detections to the UE whose heartbeat Echoes made them, only for a UE that consents
  (`sen2.link_consent.default`, off unless set, or `nr-cli <gnb> isac-consent <ue> on|off`), and
  hands it over to that neighbour with the radio cause when the verdict is PASS, the crossing is
  within 1 s (and not more than 300 ms past), and the UE is not in its 5 s hold-off. Mode
  `observe` decides and logs without acting. Each HINT is logged with its outcome (`acted`,
  `failed (<cause>)` with the NGAP cause's ASN.1 name, such as `unknown-targetID`, `superseded`,
  or the refusal reason), and `nr-cli <gnb> isac-hints` shows
  the counters and each object's latest HINT. The UE's id stays in the gNB: no SEN2 message
  carries it. With D442S off, `link_consent` is ignored with a WARN and both commands are refused.
  Part of #451
- The UE logs two more things at INFO, as base for #451 (sense-to-connect).
  - `MEAS: A3 entering pci=<pci> serving=<dBm> neighbour=<dBm>` when an NR neighbour's A3 entering
    condition starts to hold. The line is logged once per run: not again while timeToTrigger runs,
    and not while the neighbour stays triggered. That means at most one line per neighbour per
    2.5 s RRC cycle. `pci` is the cell's SIB1 PCI once known.
  - `Received handover command: target_pci=<pci> (local cell resolved later)` now ends with
    ` serving=<dBm> target=<dBm>`, the levels last measured (`none` if never measured). The old
    text is a prefix of the new line, so existing greps still match. Part of #451
- The UE's `sim_truth_log: <path>` (off by default) writes its simulated ground truth for the
  sensing story: one JSON line per heartbeat round, `{"t_ms":<Unix-epoch ms>,"x":..,"y":..,"z":..}`,
  with the position that round's heartbeats carry and no UE identity. The file is mode 0600 and
  writing stops at 10 MB. The UE refuses it for a run of more than one UE instance. Part of #469
- nextgsim-pdcp implements the Rel-18 PDCP SN gap report (TS 38.323 §5.16, §6.2.3.5). A PDCP
  entity configured with `sn-GapReport` reports SDUs it discards (§5.3) while a later SDU is still
  held. The report goes out ahead of that later SDU. A receiving entity acts on any SN gap report it
  gets: it treats the reported COUNTs as discarded and delivers past them, where it used to hold the
  later SDUs until `t-Reordering` expired (up to about 1.5 s here). The gNB states `sn-GapReport-r18`
  in a DRB's `PDCP-Config` when its entity has it, and the UE builds its entity from the received
  field. Off by default, and nothing in the gNB turns it on yet, so existing bearers behave as
  before. (#614)
- nextgsim-pdcp implements Rel-18 PSI-based SDU discard and PDU Set based discard on the transmit
  side (TS 38.323 §5.2.1, §5.3). `discardTimerForLowImportance` (one of the 16 TS 38.331 values,
  shorter than `discardTimer`) runs for SDUs of a low-importance PDU Set while PSI-based discard is
  activated. Under `pdu-SetDiscard` an expiry discards the SDU's whole PDU Set, and later SDUs of
  that set are discarded at reception, before they take a COUNT (§5.3 NOTE 1). Also new:
  per-importance counters, a grant-limited drain (`take_transmittable_within`) and an optional
  pending cap of at most Window_Size − 1. All of it is off until configured, so existing bearers
  behave as before. Nothing in the UE or gNB configures it yet. Part of #478
- Demo D443F (`demo-d443f-compute-upf`, off by default): `nr-she-eas --load-file <path>` writes the
  EAS's compute load for its co-located upfd as `avl_comp=<n> capacity=<n> ts=<unix>`. The file is
  replaced atomically whenever `avlComp` changes, and its `ts` is refreshed every `--refresh-s`
  seconds (default 5, at most 10) while the EAS is alive, so upfd can tell a stale file from an idle
  EAS. `--load-file` is refused unless `demo.d443f-compute-upf` is enabled, and that demo needs
  D443A. In mode `colocated-eas` the sidecar also refuses to start without `--load-file`, rather
  than leave its upfd on session occupancy. Part of #476
- Demo D443F's check, `scripts/demo/d443f-check.sh <arm>`, on nextgcore's
  `docker-compose.demo-d443f.yml`: the arms `colocated-eas`, `sessions`, `order-flip`, `switch`,
  `upf-b-down`, `off`, `gates` and `caps`, and four revert arms (`d443f-reverts.sh`). Each phase is
  judged by `d443f-verdict.sh` on its behaviour (which UPF and EAS the demo UE got, and its jobs'
  results) and on the evidence chain, with upfd's and smfd's LCI lines paired by equal sequence
  number. `d443f-selftest.sh` runs that verdict on canned timelines in `test-harness.sh`. The docs
  page `demos/d443f-compute-upf.md` reports one local compose run per arm. No CI job. Part of #476
- `nextgsim-sbi-client::callback` (#472 X2): an h2c listener for notifications a core NF pushes
  back. Per-subscription 128-bit tokens (`Tokens`), an optional source allow-list with a
  rate-limited re-resolve of host names (`SourceAllowList`), D445A's connection caps as
  `ListenerConfig`, and an `accept` closure whose values go to the caller's channel. An unlisted
  source is 403 before the path is read, an unknown token 404, another method 405, an oversize body
  413, a refused one 400, never a redirect. An accepted notification is logged with `seq=<k>` from
  eesd's `x-nextg-notify-seq` header, or `seq=-`, and named by its token's label: no part of a
  token is ever logged. D445A keeps its own listener. Part of #472
- Demo D443B's Act 2 in the UE (#472 P3a, feature `demo-d443b-eas-lifecycle` on nextgsim-ue; it
  needs D443A active, and an `eec.notify` block for the receiver). In modes `lifecycle` and
  `lifecycle-sub` the first `she-offload` job opens the receiver, subscribes to
  `EAS_AVAILABILITY_CHANGE` for the AC, then registers once and keeps the registration; jobs then
  run on the cached EAS. The receiver logs `SHE: discovery notify subId= seq= eas= status=` before
  its 204. An ENABLED EAS whose `maxRespTime + ceil(reqComp / avlComp)` is strictly below the
  current EAS's latency takes the next job (`SHE: switch <a> -> <b> reason=notify`); a DISABLED
  current EAS is re-selected by PUT on the kept registration, re-POSTed if eesd lost it. The
  subscription is refreshed by PUT every `liveness_s` (10 s), re-POSTed on 404. A subscription
  that cannot be made sends the job down D443A's path with one WARN. The callback token goes to a
  0600 `token_file`, never to a log. `control`, or the demo off, is D443A's per-job path byte for
  byte, and a runtime switch to `control` deletes the subscription and closes the receiver.
  `nr-cli <ue> she-lifecycle status|metrics`. Part of #472
- Demo D443B's Act 1 in the UE (#472 P3b, same feature, with an `eec.act1` block: `ac_id`,
  `eas_id`, `req_comp`, `wait_ms`, `bodies_dir`). `nr-cli <ue> she-lifecycle act1 [trig=on|off]
  [supp-feat=<hex>]` asks the EES for the EAS by `request-discovery` with `easIntTrigSup: true` and
  `suppFeat` `8` (EdgeApp_2), waiting `wait_ms` + 5 s; in `lifecycle-sub` by a second discovery
  subscription with its own callback token on the Act 2 receiver, waiting `wait_ms` + 1 s for its
  notification, then deleting it; in `control` without `easIntTrigSup`. Both lines carry `req=<r>`
  (`SHE: discovery req=<r> ac=..`, `SHE: discovery req=<r> result=..`), the answer's body is kept
  verbatim as `<bodies_dir>/req-<r>.json`, and one D443A job runs on the EAS discovered, none when
  nothing was. The receiver dispatches by the token's label, so neither subscription's
  notifications reach the other, and the token file lists every live token. Act 1 holds D443A's
  jobs flag while it runs. Part of #472
- `SbiClient::post_json_within` (#472 P3b): a POST with its own attempt timeout, still sent once.
- gNB: RAN paging. Downlink NAS, signalling and user data for a UE in RRC_INACTIVE wait while the
  gNB pages the UE, and reach it after its resume. If the UE does not answer, the AMF gets a NAS NON
  DELIVERY INDICATION and a UE CONTEXT RELEASE REQUEST (#929).
- gNB: a cell with `snpn_config` gives the AMF its NID in NG SETUP REQUEST, RAN CONFIGURATION UPDATE
  and every user location. A NID that is not 11 hexadecimal digits is refused at start (#942).
- gNB and UE: a UE with `redcap: true` sets up its connection as a RedCap UE, and the gNB sends the
  RedCap Indication in INITIAL UE MESSAGE. Such a UE needs a gNB of this version (#943).
- gNB: `slice_groups` names the slice groups (NSAG) of the tracking area to the AMF. UE:
  `slice_groups: true` reports the NSAG capability, and the UE stores the groups that the network
  gives it (nextgcore #3716).
- gNB: `counter-check <ue-id>` in `nr-cli` compares the COUNTs of a UE's DRBs with those of the UE
  (TS 38.331 §5.3.6) and logs a warning for each DRB that differs. It needs a build with `drb-pdcp`
  (#938).
- gNB: location reporting (TS 38.413 §8.12). The gNB answers LOCATION REPORTING CONTROL, and the
  same request in INITIAL CONTEXT SETUP REQUEST and HANDOVER REQUEST, with LOCATION REPORT:
  directly, at a change of the serving cell, and for the presence in areas of interest. A request
  that cannot be met gets LOCATION REPORTING FAILURE INDICATION (#899).
- gNB: `plmn` of a `handover_neighbours` entry, for a neighbour of another PLMN, and
  `emergency_arp_priority_level`, the ARP with which a QoS flow lifts the restrictions of its UE
  (#1022).
- gNB: downlink data forwarding through the UPF in an N2 handover, with End Marker handling (TS
  38.300 §9.2.3.2.3, TS 23.502 §4.9.1.3). Both gNBs need this change; with an older one the handover
  works as before (#901).
- gNB: UPLINK and DOWNLINK RAN STATUS TRANSFER (TS 38.413 §8.4.6, §8.4.7). The source sends it for
  DRBs in RLC AM with `drb-pdcp`; the target takes it without an ERROR INDICATION (#901).
- gNB: a warning at the start for N2 and for N3 when the address is not loopback and nothing is
  known to protect the link (TS 33.501 §9.2, §9.3). `n2_security.external_protection` and
  `n3_security.external_protection` state that IPsec or a closed network does (#896).
- gNB: `nr-cli <gnb> -e "ng-removal <amf-id>"` asks an AMF to remove the NG interface (TS 38.413
  §8.7.9). After its consent the gNB releases the UEs, closes the associations and does not connect
  again before a restart (#1042).
- gNB: `n3_dscp` in the configuration sets the DSCP of uplink N3 packets per 5QI (#890).
- gNB: `sctp_failure_detection` sets the HEARTBEAT interval, the retransmission time-outs and the
  limit of the userspace SCTP transport (#914).
- gNB and UE: public warnings (ETWS and CMAS). The gNB handles WRITE-REPLACE WARNING REQUEST and PWS
  CANCEL REQUEST, broadcasts the messages in SIB6, SIB7 and SIB8, and sends PWS RESTART INDICATION
  after a start. The UE shows the text in its log and with `nr-cli <ue> warnings`. New gNB setting
  `emergency_area_ids` (#900).
- gNB: DTLS over SCTP on N2 (RFC 6083, TS 33.501 §9.2) with the kernel SCTP transport.
  `n2_security.mode` is `off` (default) or `required`, with `certificate`, `private_key`, `ca` and
  `amf_name`; `amf_configs[].certificate_name` is the name of one AMF (#896).
- gNB and UE: SRB2 is set up with the first DRB, and NAS messages go on it from then on. A handover,
  a resume and a re-establishment restate it (#937).
- gNB: `sen2.nf_address`, the IP address or FQDN in the AF's NRF profile (#909).
- UE: periodic, area and motion events of a deferred location request. The UE answers the LMF's
  request, reports the events with their minimum and maximum intervals, asks for a connection when
  it is idle, and ends the reporting when the network cancels it (#974).
- UE: answers a CounterCheck. It was ignored (#938).
- UE: a PDU session of type `Ethernet` gets a TAP interface (Linux). Its MTU is the Ethernet frame
  payload MTU of the network, which the UE now asks for (#1024).
- UE: `status` and `ps-list` name the QoS flows of each PDU session with 5QI and bit rates (#954).
- `nr-ue`: secondary authentication by a DN-AAA server (nextgcore#2670). With
  `sessions[].secondary_auth` the UE gives its DN-specific identity in the PDU SESSION ESTABLISHMENT
  REQUEST and answers the network with EAP-MD5. Without it the UE answers with an empty identity and
  a Nak, where it sent 5GSM STATUS #98 before.
- UE: steering of roaming and UE parameters update containers are checked with K_AUSF and their
  counter, applied to the operator controlled PLMN list, the default configured NSSAI and disaster
  roaming, and acknowledged when the home network asks (#867).
- Unified access control (TS 38.331 §5.3.14): the gNB broadcasts the access barring of the new
  option `uac_barring` in SIB1, and the UE checks each setup, resume and RNA update against it, with
  T390 for each access category. The new UE option `access_identities` sets the access identities of
  the USIM (#936).
- **UE and gNB: MICO mode and extended DRX (NextgCoreLab/nextgcore#3632).** With `power_saving` the
  UE asks for MICO mode (with an active time and a periodic timer) and for an extended DRX cycle. An
  idle UE in MICO mode does not hear a page once T3324 has expired. In extended DRX the gNB holds a
  page until the UE listens, in its Paging Time Window (TS 38.304 §7.4). SIB1 has `eDRX-AllowedIdle`
  and the Hyper-SFN; `edrx_allowed_idle: false` of the gNB switches it off.
- **LTE UE: attach that takes a PDU session from 5GS to EPS (#1056).** With
  `subscriber.request_type: handover` and `subscriber.pdu_session_id` the UE asks for the session
  that it has in 5GS (TS 23.502 §4.11.2.2). It says that it supports the extended protocol
  configuration options and reads them. After the ESM cause #54 it asks for a new PDN connection.
- gNB, UE: a gNB goes to a satellite and back with one switch (`satellite`, also in nr-cli), and the
  `location` of gNB and UE (latitude, longitude, altitude, optional speed) can change while they
  run. SIB19, timing advance and Doppler pre-compensation follow, and the radio link has the delay
  of the distance. `config/gnb-satellite.yaml` and `config/ue-satellite.yaml` are ready to use
  (#1066).
- gNB: `nia0_enabled` (on by default). With `false` the gNB rejects a UE that the AMF admits for
  emergency services without authentication (#1080).
- UE: `no_default_session` in the configuration, off by default: an empty `sessions` means no PDU
  session. Without it the UE still establishes one IPv4 session with the DNN `internet`. Together
  with entries in `sessions` the UE refuses to start (#1088).
- UE: `default_nssai_inclusion_mode_c` in the configuration, off by default: the home network
  configures the UE for the NSSAI inclusion mode C (#1103).

### Changed
- `sctp-proto` comes from nextgcore 8999e523. The gNB's userspace SCTP reports each end of an
  association once, with its reason, and an ERROR chunk no longer ends one (RFC 9260 §3.3.10). A
  handshake that the AMF refuses with an ABORT fails at once instead of after the connect timeout,
  and the gNB's own shutdown ends with the AMF's answer.
- D442A's scorer follows senfd's new per-epoch rule (nextgcore#2536): the truth is interpolated at
  the report's own time (samples at most 1.2 s apart, never extrapolated), the estimate is no
  longer moved along its velocity, and `cov95` is the reported 95 % ellipsoid without widening.
  The `overconfident` arm now requires {east} to fail `cov95`; two epochs per phase, not one, may
  have truth on one side only, since the last two of a run can be newer than the last truth the AF
  posted. It needs a senfd with that rule: an older one fails on `truth_t`.
- The gNB's agent-demo audit, which `nr-cli <gnb> agent-audit [--json]` shows, now keeps its newest
  1024 entries. Past that the oldest are dropped, and `seq` keeps counting, so a dropped range shows
  as a gap; the `[demo:<key>] audit #N` log lines still record every step. Before, it grew without
  bound. The audit and the command move from D446A's module into one the agent demos share, under
  the internal cargo feature `agent-demo`, which `demo-d446a-agent-conflict` enables. D446A's
  output is unchanged byte for byte. #484
- The intra-gNB and DAPS handover commands restate the UE's DRBs in a `radioBearerConfig` beside
  their `fullConfig`, as the inter-gNB command does since #626, and the UE applies TS 38.331
  §5.3.5.11 as written. A `fullConfig` handover command that names no DRB now releases the UE's
  DRBs; before, the UE kept them. #725
- nr-ue, nr-gnb, lte-ue and lte-enb take their shutdown path on SIGTERM as on Ctrl+C, so
  `docker stop`, `docker compose down` and a pod termination stop them cleanly instead of killing
  them (or, as PID 1, waiting out the grace period). #652
- lte-ue programs a default route and a source rule for its default bearer's PDN address, as nr-ue
  does for a PDU session (#650); `tun.configure_routing: false` turns it off. Before, the setting
  was read by nothing. #653
- nr-ue writes a policy rule (priority 20039) and a route table (`0x4E470000` + the interface index)
  per PDU session into its network namespace unless `-r` / `--no-routing-config` is given (since
  #650). Where policy routing is unsupported (not Linux) it says so at debug level only. #659
- nr-ue puts the UAV's Remote ID (`uav_config.uav_id`) in its UAV tracking report only when
  `uav_config.remote_id_enabled` is set; off, the report carries the position alone. Before, the
  flag was read by nothing. Direct Remote ID broadcast (ASTM F3411 over PC5) is still not
  implemented. #599
- An RLC AM transmitter polls per TS 38.322 §5.3.3: every `pollPDU` new PDUs, every `pollByte`
  new data bytes, and on the PDU that empties its buffers. Before, it polled on the last PDU of
  every SDU. t-PollRetransmit stops only on a STATUS report that covers `POLL_SN`. It counts
  `RETX_COUNT` per SDU and indicates `maxRetxThreshold` to upper layers (§5.3.2). The defaults
  (`p4`, `kB1`, `t32`) are the values the gNB's DRB `RLC-Config` states, and `RlcAmConfig`
  carries configured ones. #680
- nr-gnb has a test fault, `nr-cli gnb up-setup-fail <psi>`: the next resource setup of a PDU
  session with that ID fails once, as radio resources not available, for whichever UE comes first
  (so it is exact only with one UE). It is refused unless the gNB config sets
  `test_faults: true` (default false). The interop-e2e nightly uses it to reach CM-CONNECTED with a
  session's user plane down, and checks that the UE's Service Request from CM-CONNECTED brings it
  back (#601). #609
- nr-ue's NAS treats an RRC suspend as 5GMM-CONNECTED mode with RRC inactive indication
  (TS 24.501 §5.3.1.4), not as a release. The sessions' user plane is suspended, not taken down.
  Uplink data for a suspended session asks RRC to resume (mo-Data) with no NAS message, instead
  of sending a Service Request from CM-IDLE. A resume that falls back to an RRCSetup now names
  those sessions in the Service Request's Uplink data status as active before the fallback. A
  failed resume enters CM-IDLE and sends a Service Request for held uplink, or else a mobility
  registration update. #726
- nr-ue answers an RRCReject of a resume per TS 38.331 §5.3.15.2: T319 stops, the UE stays in
  RRC_INACTIVE, and T302 starts with the reject's `waitTime`. For a resume the NAS asked for, the
  NAS is told access is barred and stays in 5GMM-CONNECTED mode with RRC inactive indication
  (TS 24.501 §5.3.1.4 a)) instead of entering CM-IDLE. While T302 runs, resumes the NAS asks for are
  barred; its expiry alleviates the barring and the held uplink asks again. #738
- nr-ue tells RAN paging from CN paging in RRC_INACTIVE (TS 38.331 §5.3.2.3). A Paging record
  that names the UE's fullI-RNTI resumes the connection (mt-Access), as any page did before. A
  record that names its 5G-S-TMSI is CN paging: the UE discards its RRC_INACTIVE context, goes to
  RRC_IDLE and passes the page to the NAS. The NAS enters CM-IDLE and answers with a Service
  Request for mobile terminated services (TS 24.501 §5.3.1.4), whose Uplink data status names any
  uplink held meanwhile. nr-gnb pages only by the 5G-S-TMSI (on the AMF's Paging), so it never
  sends RAN paging. #739

- nr-ue applies access barring by access category (TS 24.501 §4.5, TS 38.331 §5.3.14.2). The NAS
  gives RRC the access category of each initial NAS message (0 for a paging response, 2 for
  emergency, 7 for data, 3 otherwise), and while T302 runs RRC bars every access attempt except
  categories 0 and 2: a setup from RRC_IDLE as well as a resume from RRC_INACTIVE, where an
  emergency resume now goes. An RRCReject of a setup tells the NAS access barring applies instead
  of reporting a failed establishment. A barred service request or registration from 5GMM-IDLE is
  not started: the uplink stays held, a registration update waits in
  5GMM-REGISTERED.UPDATE-NEEDED, and both start when the barring is alleviated. #743 #744
- nr-ue keeps a pendingRNA-Update (TS 38.331 §5.3.13.2, §5.3.13.8, §5.3.15.2). An RNA update
  (T380 expiry or leaving the RAN Notification Area) is access category 8, so T302 now bars it.
  A barred RNA update, or a rejected RNA-update resume, is owed and goes when the barring is
  alleviated, unless the NAS resumes the connection itself. Any resume, or going to RRC_IDLE,
  clears it. #745
- gNB and UE: AS security (`as_security_enabled`) is on by default and in every shipped
  configuration. RRC messages on SRB1 are integrity protected and ciphered. Update the gNB and the
  UE together, and set the same value on both: with only one end on, the activation fails. `false`
  stays possible for debugging and logs a warning at start (#923).
- gNB and UE: a three-digit MNC above 99 with `long_mnc: false` is refused. Before, another network
  was sent (#911).
- gNB and UE: a key of the configuration file that is not known gives a warning with its path
  (#912).
- gNB: new UEs are shared out among the AMFs in proportion to their Relative AMF Capacity; before,
  the AMF with the highest value got all (#872).
- gNB: the Allowed NSSAI is not in the INITIAL UE MESSAGE any more; the slices of the UE are in its
  NAS message (#873).
- gNB: an AMF that does not answer is given up in about 60 s when idle and in 22 s to 28 s with data
  outstanding. With data it took about 6 minutes, and an idle gNB never noticed (#914).
- gNB: `amf_configs[].secondary_addresses` needs `sctp_backend: kernel`. With the userspace
  transport, which never used them, the gNB no longer starts (#895).
- gNB: `ue-suspend` releases a UE without SRB2 and a DRB; it was suspended (#937).
- RLS: DCCH messages are numbered, acknowledged and repeated, and SRB1 has a PDCP header with an SN
  once AS security is on. The gNB and the UE must be of the same version (#925).
- `sctp-proto` comes from nextgcore f82b0bc4. Data that the AMF takes back after a gap block is sent
  again (RFC 9260 §6.2.1), and what is stored for received data is limited.
- UE: the program refuses to start with a SUPI that is missing, is not an IMSI of at most 15 digits,
  or does not begin with the MCC and MNC of `hplmn`. This holds for `--imsi`, `--num-ue` and MINT
  too. Before, it registered with another identity (#910).
- UE: a radio link failure without SRB2 and a DRB leads to RRC_IDLE and not to a re-establishment
  (#937).
- **The SFN follows the GPS time (NextgCoreLab/nextgcore#3632).** Before, it followed the UNIX time.
- gNB: a file with `ntn_config` gets the delay of the distance; `ntn_config.propagation_delay_us`
  has no effect any more. An unknown `satellite_type` and values that SIB19 cannot carry are refused
  at the start (#1066).
- gNB, UE: a cell with `snpn_config` is an NPN-only cell. A UE without `snpn_config` no longer uses
  it (#1079).
- UE: a `snpn_config.nid` that is not 11 hexadecimal digits is refused at the start (#1079).
- gNB, UE: a 6G flag that is on in a build without its cargo feature gives a warning at the start
  that names the feature (#1062).
- UE: the slices in the RRCSetupComplete are those that the NAS gives, by the NSSAI inclusion mode
  of TS 24.501 §4.6.2.3, and not the ones of the configuration file: the requested NSSAI, the
  allowed one, those of the sessions with uplink data, or none. The mode of the REGISTRATION ACCEPT
  is kept per network, also in the `state_file` (#1103).

### Fixed
- A UE whose radio link is lost is now released, about 7 s after its last heartbeat (#915). Before,
  RRC, NGAP, GTP and the AMF kept it for good. The gNB notices the loss after 2 to 2.5 s, gives the
  UE `radio_link_loss_guard_secs` (new, default 5) to re-establish, and then sends a UE CONTEXT
  RELEASE REQUEST with cause radio-connection-with-ue-lost and the PDU sessions (TS 23.502 §4.2.6).
  A UE the AMF has no id for is released in the gNB. A UE in RRC_INACTIVE may leave the cell, and a
  UE that is being handed over stays with the handover timers. A UE process that is stopped without
  deregistering is therefore released as well.
- A UE that only the gNB lost, for example while the host stalled, keeps its connection (#915). Heard
  again, it was given a new id, and its uplink led to no context. It now goes on under its old id
  while the gNB still waits for it, and its first uplink signalling or data stops the release. A
  connected UE that sends nothing in that time is released to RRC_IDLE and comes back with a Service
  Request.
- The gNB's user plane no longer stops for good when heavy traffic in both directions fills the
  queues of the GTP and RLS tasks (#868). A user data packet that finds the next queue full is
  dropped and counted, in both directions; `nr-cli <gnb> -e status` shows the counts as
  `user-plane-drops`, and the log says so once per burst. The two tasks never wait for another task's
  queue: signalling to RRC and NGAP is kept, in order, until there is room.
- `nextgsim-sbi-client`: the error of a failed access token request no longer quotes the NRF's answer,
  which could put part of a token in the log of a caller (#842). It says where the answer is wrong,
  and an `error` member that is not a code of TS 29.510 is shown as `(unknown code)`. The `Debug`
  output of `SbiResponse` no longer shows header values or the body.
- The gNB's GTP-U Error Indication names its own N3 address (`gtp_advertise_ip`, else `gtp_ip`) as
  GTP-U Peer Address, as TS 29.281 §7.3.1 asks (#826). It named the UPF, so nextgcore's SMF found no
  tunnel toward that address and left the session's user plane active.
- Demo D443B's UE leaves an EAS that stops answering (#472): after two unanswered jobs in a row it
  now forgets what a notification said of that EAS before it selects again. Before, the re-selection
  was re-ranked back to it on its advertised estimate, so an EAS that went away without a DISABLED
  notification kept getting the jobs. Behind `demo-d443b-eas-lifecycle`.
- The gNB refuses to start with an unspecified `gtp_advertise_ip` (`0.0.0.0` or `::`), as it does
  for `gtp_ip` (#834). It announced that address to the core, which gave a dead N3 tunnel.
- **The UE's simulated position travels to the millimetre** (NextgCoreLab/nextgcore#2582). An RLS
  heartbeat carried whole metres, so a moving UE's sensing echoes were up to half a metre off for a
  second at a time, and `sim_truth_log` with them. The heartbeat now ends in three optional
  millimetre offsets, sent only when the position is between whole metres: an older gNB ignores them
  and an older UE sends none. Received levels still come from the whole metres, so measurements and
  handovers are unchanged. `sim_truth_log` writes decimals (`48.25`); nextgcore's AF probe must be
  new enough to read them. The gNB's sensing scene takes a target's velocity from the last heartbeat
  period instead of the last four seconds.
- nr-ue: when RRC resumes on its own (RAN paging, mt-Access, which T302 does not bar) while T302
  still bars the resume the NAS asked for, the uplink held under the barring now asks for its
  Service Request at once. It used to wait for the next uplink packet: the aborted request's
  retry had been spent while barred, and the alleviation at T302's expiry was ignored once the
  resume had ended the barring. #742
- RLC bearers keep working past the wrap of their sequence numbers and while acknowledgements are
  missing (TS 38.322). An AM bearer still retransmits after its first 4096 SDUs (#917); it sends at
  most `AM_Window_Size` SDUs without an acknowledgement, holds at most 2048 behind them and counts
  what it then drops, and ignores a STATUS report that a newer one overtook (#919); it delivers an
  SDU that comes twice once, and a gap that closes late no longer makes it report nearly every SN as
  missing (#918). A STATUS report is acted on at once instead of at the next 500 ms tick. A UM bearer
  no longer uses up a sequence number for an SDU sent whole, which made a RedCap UE lose its large
  downlink packets for a while after a long run of small ones (#920).
- With `sdap-dataplane`, bit 8 of the downlink SDAP header is RDI (TS 37.324 §6.2.2.2), not D/C.
  The UE used to drop every downlink packet with RDI = 0, which is what a conformant gNB sends, and
  the gNB set RDI on every downlink packet. `SdapHeader` has an `rdi` field, and the gNB sends
  RDI = 0. The UE logs RDI and RQI but does not act on them: reflective QoS-flow-to-DRB mapping
  (§5.3.2) is not implemented. #729
- The agent coordinator's in-flight handover count (for a `MaxConcurrentHandovers` safety rule) is
  now the handovers its queue holds, so a blocked, superseded or failed handover no longer stays
  counted. #613
- `nextgsim-nkef`'s `OnnxEmbedder::load_model` returns an error ("ONNX embedding is not
  implemented") instead of reporting a model loaded that it never loaded; the embedder keeps its
  TF-IDF fallback. Source comments that said no `.onnx` ships (the D440B reference graph does), that
  the embedder's default is its hash mock (it is TF-IDF), and that the UE has no UE-to-Network relay
  (L2 relay is there since #190) now match the code. #617
- An RLC AM SDU sent in segments is retransmitted from the whole SDU: a NACK, or its SOstart/SOend
  range, resends the bytes asked for, re-segmented to the grant at that moment (TS 38.322 §5.3.2).
  Before, only the SDU's last segment was kept, so a lost earlier segment was never recovered,
  and a retransmission larger than the grant was held back. The receiver reassembles segments
  whose boundaries overlap. #717
- `config/demo-semantic/ue.yaml` had one setting twice and did not load.
- **fl** (demo D445A): the server's T8 monitoring subscription names an end
  (`maximumNumberOfReports`), which the NEF requires (NextgCoreLab/nextgcore#3018).
- gNB and UE: the PDCP and RLC entities of a released DRB go with it, and a new DRB starts with new
  ones (#988).
- gNB: a new DRB with user-plane security gets an identity that was not used with the current K_gNB.
  When there is none left, the PDU session is refused (#988).
- gNB: OVERLOAD START is applied with its action and its slice list, not only its percentage (#875).
  A UE that is refused is released with a wait time, which the UE respects, or goes to another AMF
  (#874).
- gNB: an overloaded AMF keeps the radio on (#876), and an AMF that loses one of its GUAMIs still
  gets new UEs (#877).
- gNB: a resume that is unknown or cannot be verified is answered with RRCSetup, so the UE does not
  wait for T319 (#927).
- gNB: a UE that resumes under a new RLS id keeps its N2 connection and its tunnels (#928).
- gNB: a release also ends the context of a UE in RRC_INACTIVE, and a UE that misses its periodic
  RNA update is released (#930, #948).
- gNB: a UE that falls back from a re-establishment has the RRC establishment cause notAvailable.
- gNB: a new K_gNB in a UE CONTEXT MODIFICATION REQUEST is taken into use with the UE in an
  intra-cell handover, not with a second SecurityModeCommand that the UE could not verify. The gNB
  keeps the old key until the UE has completed, and tells the AMF with a RESPONSE or a FAILURE
  whether the UE took the new one (#994).
- gNB: at every intra-gNB handover the gNB keeps the old key until the UE has completed it, and
  re-establishes the DRBs, as the UE does (#994).
- gNB: the Mobility Restriction List of the AMF is applied. No handover starts to a forbidden
  tracking area, to a PLMN that is neither the serving nor an equivalent one, or where NR is
  restricted, and a HANDOVER REQUEST with another serving PLMN or SNPN is answered with HANDOVER
  FAILURE (TS 38.413 clauses 8.3.1.2, 8.4.2, 8.6.2.2) (#1022).
- gNB: a target says "data forwarding accepted" only for a QoS flow that it gives a forwarding
  tunnel for (#901).
- gNB: a UE that went to RRC_IDLE by itself, for example after a radio link failure without AS
  security, can connect again at once. Its RRCSetupRequest was dropped while the gNB still held the
  old connection. The old connection is now released through the AMF. A setup or resume that the UE
  does not complete ends after 5 s (#916).
- gNB: a UE that cannot be suspended is released through the AMF, which was not told before (#931).
- gNB: an intra-gNB handover ends when the UE completes it, or 1 s after T304. Before, all later
  measurement reports of the UE were ignored (#932).
- gNB: the SCell and conditional handover configuration is sent again after a suspend, a
  re-establishment or a new setup (#933).
- gNB: `amf-list` shows the AMFs, with their names. It was always empty, and `ran-config-update` was
  always refused (#1042).
- gNB: the New Security Context Indicator and the NASC of a HANDOVER REQUEST are passed on to the UE
  in the handover command, as `keySetChangeIndicator` and `nas-Container` (TS 33.501 clause
  6.9.2.3.3) (#1001).
- gNB: a PDU session modification leaves the default QoS flow (#869), and puts a flow on the DRB
  that its 5QI needs, set up when missing (#952).
- gNB: an uplink packet goes to the UPF with the QFI of its SDAP header (#870) and the DSCP of its
  5QI (#890).
- gNB: a session that is lost on N3 is released in the UE context and at the UE too (#888).
- gNB: a failed N3 path releases its PDU sessions and reports them to the AMF (#889).
- gNB: the UE-AMBR is enforced for the non-GBR flows in both directions (#891).
- gNB: PATH SWITCH REQUEST names every QoS flow (#953).
- gNB: with `up-security`, every DRB of a PDU session gets its keys, not only the default one.
- gNB: N2 messages are received as they arrive, also while the gNB sends. It was one in 10 ms at
  most, and none while it kept sending (#894).
- gNB: the kernel SCTP transport connects to all addresses of an AMF, so that the association
  survives the loss of a path (#895).
- gNB: the SCTP and the NGAP task no longer block each other when both queues are full (#902).
- gNB: `nr-gnb` ends with exit code 1 and names the address when its GTP-U or RLS socket does not
  bind. It ran on without a user plane or radio link before (#946).
- gNB NWDAF: the measurement history and the anomaly windows of a UE that is lost or renamed are
  dropped, and at most 4096 UEs are kept (#905).
- gNB: the NGAP task no longer waits for room in the queues of the RRC and App tasks, which wait for
  room in its own. With several hundred UEs, the loss of an AMF while uplink NAS or CLI commands
  arrived could stop all signalling until a restart. `nr-cli <gnb> status` has the new field
  `signalling-backlogs` (#902).
- gNB: a further association to an AMF that is already set up starts with RAN CONFIGURATION UPDATE
  with the Global RAN Node ID, not with NG SETUP, which would erase the interface configuration (TS
  38.412 §7). UEs use it after the acknowledge; a refused one is closed (#885).
- gNB: New AMF UE NGAP ID and New GUAMI of UE CONTEXT MODIFICATION REQUEST are used. They were
  ignored, and the request was answered with success (#886).
- gNB: PATH SWITCH REQUEST has the security capabilities of the UE instead of fixed ones, and is not
  sent when they are not known (#898).
- gNB: a UE-associated NGAP message with an unknown RAN UE NGAP ID, or an AMF UE NGAP ID that does
  not fit, is answered with ERROR INDICATION and not carried out (#878).
- gNB: with several AMFs, a message reaches only the UEs of the AMF that sent it (#879).
- gNB: an ERROR INDICATION releases the UE only when its cause is about the UE NGAP IDs (#880).
- gNB: HANDOVER CANCEL ACKNOWLEDGE is accepted (#881), and a HANDOVER COMMAND after the cancel is
  ignored (#882).
- gNB: a PDU session setup, modification or release during a handover preparation cancels the
  handover and is then carried out (#883).
- gNB: HANDOVER REQUIRED and HANDOVER NOTIFY use the SCTP stream of the UE (#884).
- gNB: the setup of a PDU session that is active already fails and leaves the session as it is
  (#887).
- gNB NWDAF: a configured model without an installed ONNX Runtime leads to the built-in fallback and
  a warning. The gNB did not start before (#906).
- gNB NWDAF: an anomaly is logged once, with the UE or cell, the metric and the value it belongs to.
  After the first one every later measurement logged it again under its own UE (#907).
- gNB: the {NH, NCC} of PATH SWITCH REQUEST ACKNOWLEDGE is stored for the UE's next key instead of
  being used at once. The keys of the UE no longer differ from those of the gNB after a path switch.
  With the New Security Context Indicator the UE gets the new K_gNB in an intra-cell handover
  (#897).
- gNB, eNB: a PLMN with a 3-digit MNC has the digit order of TS 38.413 §9.3.3.5 and TS 36.413
  §9.2.3.8 on NG and S1 (310/410 is `13 40 01`). Before, it had the order of NAS there
  (NextgCoreLab/nextgcore#3738). **Upgrade note:** a network with a 3-digit MNC updates core and
  simulator together.
- gNB: a UE that acknowledges nothing on an AM DRB has `radio_link_loss_guard_secs` to re-establish
  its connection. Then the gNB requests its release (#921).
- gNB and eNB: the optional fields and extension headers of a GTP-U packet are read only within its
  Length (TS 29.281 §5.1); a packet whose fields do not fit is dropped.
- gNB: a panic in a core task ends `nr-gnb` with a failure code, so that a supervisor can start it
  again.
- GTP-U: a packet with an unknown extension header that may be skipped is delivered. For one that
  must be understood, the gNB sends a Supported Extension Headers Notification, at most once in 10
  seconds (#892).
- GTP-U: the next extension header type is not read when the E flag is 0 (#893).
- `nr-cli`: a reply above 8192 bytes arrives complete, such as `ue-list` with more than about 150
  UEs. `nr-cli` and the gNB or UE must both have this change (#904).
- NWDAF: a small change is no anomaly when most of the window has one same value. Each metric has a
  smallest scale: 1 dB for RSRP, RSRQ and SINR, 1 % for the PRB usage, 1 Mbit/s for the throughput
  (#908).
- PDCP: an SN from before the first hyperframe is discarded and no longer blocks the bearer (#940).
- REGISTRATION REQUEST has the standard IEs for SNPN and disaster roaming: NID (IEI 32) only with a
  5G-GUTI of another SNPN, the PLMN with disaster condition (IEI 16, new option
  `mint_config.disaster_plmn`), and the registration type "disaster roaming initial registration".
  The private IEs 0xA0 to 0xA7 and 0xA9 are gone. **The UE and the AMF of nextgcore must be updated
  together** (#860).
- SHE (demo d443b): the EEC sends `requestorId` of an EAS discovery as the object of TS 24.558. The
  EES has to take it (NextgCoreLab/nextgcore#3727).
- The UE refuses an AUTHENTICATION REQUEST whose ngKSI is already in use with cause #71 and keeps
  its security context (#851).
- The AF profile registered at the NRF has an address (TS 29.510 §6.1.6.2.2 NOTE 1), also when it is
  registered again (#909).
- UE: an unknown IE in a CONFIGURATION UPDATE COMMAND is skipped by its own format, so that the IEs
  after it are read.
- UE: user data waits while a handover, a resume or a reconfiguration changes the DRBs, so that no
  packet leaves without protection or with a COUNT that the new key uses again (#988).
- UE and gNB: a registered UE names its AMF in RRC, and the gNB sends it to that AMF or to one of
  the same AMF Set (#871).
- UE: a handover command with keySetChangeIndicator true is keyed from the K_AMF of the latest NAS
  security mode procedure. A key update that the UE cannot apply leads to a re-establishment (#941).
- UE: a MANAGE UE POLICY COMMAND or a URSP rule with a spare bit set is read, and the bit is
  ignored. A PDU session type of a URSP rule that TS 24.501 Table 9.11.4.11.1 calls unused is IPv4v6
  (#1018).
- UE: an RLC SDU of an AM DRB that is not acknowledged after `maxRetxThreshold` repetitions is a
  radio link failure. The UE re-establishes the connection, or goes to RRC_IDLE without AS security
  (#921).
- UE and gNB: a lost, repeated or swapped RRC message no longer ends an SRB1 with AS security
  (#925); a bad uplink PDU no longer moves the gNB's COUNT (#924).
- UE: a downlink SRB1 message that fails its integrity check starts a re-establishment (#926); every
  way to RRC_IDLE discards the AS keys (#934); a release that answers a resume is handled as TS
  38.331 §5.3.8.3 asks (#935).
- UE and gNB: a resume runs on new AS keys, and the release that suspends the UE is protected
  (#922).
- UE: a NAS message during a handover waits for its end. It was sent with the key of the target and
  a COUNT of the source (#937).
- UE: 5GSM cause #50 or #51 in a PDU SESSION ESTABLISHMENT ACCEPT is remembered, and the other IP
  version is not asked for again. The allowed type counts per DNN and S-NSSAI and ends on a new
  PLMN, also after a reject, for which #58 and #61 are handled as well (TS 24.501 §6.4.1.3,
  §6.4.1.4.3) (#1023).
- UE: a handover command with a NAS container is followed. The UE checks the container and changes
  K_AMF and the NAS algorithms as the target AMF says. Before, it started a re-establishment
  (#1041).
- UE: each SUCI is a new one unless T3519 runs, in registration and de-registration too (#847).
- UE: an IDENTITY REQUEST is answered with the identity it asks for, or with "No identity" (#848).
- UE: an IPv6 or IPv4v6 PDU session gets a TUN interface with the link-local address of the
  network's interface identifier, solicits a router, and takes its global address and default route
  from the Router Advertisement (#866).
- UE: the 5GMM capability says that the UE supports LPP (TS 24.501 §5.5.1.2.2, §5.5.1.3.2), with or
  without RACS (#960).
- UE: 5G AKA and EAP-AKA' use the name of the serving network (with the NID in an SNPN), so a UE can
  authenticate in a visited PLMN and in an SNPN (#844). An EAP-AKA' challenge with another network
  name, another KDF or a wrong AT_MAC is refused (#846).
- UE: a repeated AUTHENTICATION REQUEST gets the same response (#849); after a failed one the timers
  stop, and three failures or T3520 expiry release the connection and bar the cell for 300 s (#850).
  MAC and SQN are no longer logged (#862).
- UE: K_gNB is derived again for a Service Request or registration from idle (#852).
- UE: a reject #11/#73 in a visited PLMN forbids that PLMN, not the home PLMN (#853); every reject
  that de-registers releases the PDU sessions (#845).
- nr-ue: a de-registration by the network deletes the security context and its copy in the state
  file together with the 5G-GUTI, for the causes that say so (TS 24.501 §5.5.2.3.2). #22 with a
  T3346 value and #62 keep them (#1036).
- nr-ue: with "re-registration required" the UE keeps its 5G-GUTI and security context, and
  registers again with them, integrity protected. Before, it sent a SUCI without protection (#1036).
- nr-ue: a de-registration without a cause starts T3502, and the UE registers again when it expires.
  Before, only a cell change did that (#1036).
- nr-ue: #12, #13 and #15 of a DEREGISTRATION REQUEST forbid the tracking area, #22 starts T3346,
  and #27 disables N1 mode (#1036).
- nr-ue: while T3511 or T3502 runs, a cell in another tracking area starts the initial registration
  at once (#1036).
- UE: after a de-registration by the network the S-NSSAIs rejected for the registration area are
  requested again, and with "re-registration required" the 5GSM back-off timers stop. The rejected
  NSSAI and the forbidden TAIs in the message are used (#1038).
- UE: a PDU session request that the AMF sends back with 5GMM cause #91 (DNN not supported or not
  subscribed in the slice) is held back for the time of the back-off timer and a configured session
  is asked for again at its end; without a value it is held back until the UE is switched off (TS
  24.501 clause 6.4.1.4.3). A modification that comes back with #22, #67 or #69 starts the
  congestion timers too (#1019).
- UE: a URSP rule with a component that the UE does not recognize is skipped, and no longer costs
  the whole UE policy section (TS 24.526 §4.2.3). A simulator from before refuses a policy with the
  components of NextgCoreLab/nextgcore#3106. (#1050)
- UE: the authorized QoS rules are used. Each uplink packet goes on the flow of the first rule that
  matches, and a packet that matches none is discarded (#865).
- UE: QoS flow descriptions are read (#954).
- UE: wrong QoS rules or descriptions are answered as TS 24.501 §6.3.2.4 and §6.4.1.3 say, with
  MODIFICATION COMMAND REJECT, a request to delete them, or a release (#865, #954).
- nr-ue: a reject with 5GMM cause #11, #73, #74 or #75 that does not fit the kind of network (PLMN
  or SNPN) no longer ends the registration; the UE tries again (#1033).
- UE: a registration update rejected with #13 or #27 leaves the UE registered (#854).
- UE: T3346 takes a random value of 15 to 30 minutes when a REGISTRATION REJECT #22 is not integrity
  protected. The UE used the value of the message (#855).
- UE: the last visited registered TAI is deleted with the 5G-GUTI for all reject causes that ask for
  it, and the equivalent PLMNs for #73 (#857).
- UE: a CONFIGURATION UPDATE COMMAND stops T3346, and what waited for the timer starts (#859).
- UE: a PDU SESSION RELEASE or MODIFICATION COMMAND that crosses a request of the UE for the same
  session follows the collision rules of TS 24.501. The timer of an old release no longer drops a
  new session with the same PSI (#863).
- UE: the back-off timer value of a PDU session reject is used for all causes of TS 24.501
  §6.4.1.4.3, such as #27 and #29. #8, #27, #32 and #33 without a value wait 12 minutes (#864).
- UE: with AS security on, a cell is used only after its MIB and SIB1 are received. Before, the UE
  could connect with a made-up cell identity, and its resume and re-establishment were then refused.
  A cell without SIB1 is logged, and so is a gNB with `si_broadcast_period_ms: 0` (#972).
- nr-ue: in an SNPN, a reject without integrity protection is handled by TS 24.501 §5.3.20.3, with
  its own causes, T3247 values and attempt counter (#1034).
- nr-ue: the UE no longer registers again at once in an SNPN that rejected it with #74 or #75. A
  temporarily forbidden SNPN is allowed again after T3247 or 60 minutes (#1034).
- nr-ue: #11, #74 and #75 in a DEREGISTRATION REQUEST count only in their kind of network, and make
  the UE leave it (#1034).
- nr-ue: a REGISTRATION ACCEPT resets the counters for rejects without integrity protection (#1034).
- UE: T3512 runs in 5GMM-IDLE mode only, or in both modes with the strictly periodic registration
  timer. A UE registered for emergency services de-registers when it expires, and the periodic
  update waits for normal service (#856).
- UE: the configured NSSAI of the network is stored per PLMN or SNPN, kept in the state file, and
  used for the requested NSSAI (#858).
- UE and gNB: a UE with a simulated motion tells a sensing gNB when it takes off, turns or stops.
  The gNB moved it on at the old velocity for up to a second (#825).
- With a `state_file` the UE keeps the highest accepted SQN over a restart, so it refuses an
  authentication challenge from before the restart with a synch failure (#861).
- **LTE UE: the APN is not in the ATTACH REQUEST any more (#1059).** With `subscriber.apn` the UE
  sets the ESM information transfer flag, and gives the APN once the network asks for it with
  security (TS 24.301 §6.6.1.2). An MME that does not ask uses the default APN of the subscription.
- gNB: a HANDOVER CANCEL goes to the AMF when the UE comes back to the source cell after the
  HANDOVER COMMAND, so that the target frees what it reserved (#1073).
- gNB, UE: an emergency registration without authentication completes with AS security on. The gNB
  takes NIA0 and NEA0 when the capabilities from the AMF have no other integrity algorithm, and
  never for another UE; the UE accepts NIA0 only while its NAS has it (#1080).
- gNB: a HANDOVER REQUEST without UE security capabilities, which are mandatory, is refused (#1080).
- gNB, UE: the gNB broadcasts its SNPN in SIB1 and the UE reads it there, so a UE registers normally
  in its SNPN with AS security on (#1079).
- UE: a cell in a forbidden tracking area is an acceptable cell: after 5GMM cause #15 the UE can
  register for emergency services there (#1081).
- UE: with "Network slicing subscription changed" in a Configuration Update Command or a
  Registration Accept, the UE deletes the rejected NSSAI, the configured NSSAI of the other networks
  and the tracking areas that were forbidden because no slice was left (#1078).
- UE: the T3502 value of a Registration Accept or Reject is read as GPRS timer 2, so 12 minutes are
  not 20 hours any more. "Deactivated", an accept without the value and an unprotected reject give
  the default of 12 minutes (#1065, #1068).
- UE: with a `state_file`, a UE that is killed uses no uplink NAS COUNT again (TS 24.501 §4.4.3.1).
  The COUNT in the file is up to 16 ahead of those in use, and the file is written once per 16
  uplink messages. Before the COUNT wraps the UE deletes the security context and registers again,
  so the network authenticates it (§4.4.3.5) (#1086).
- UE: a PDU session establishment, modification or release that starts in CM-IDLE waits for a
  SERVICE REQUEST, and so does the tracking report of an aerial UE. Before, the AMF dropped the
  message (#1091).
- UE: an AUTHENTICATION REJECT without an EAP message, which has 3 octets, is no longer dropped as
  too short (#1093).
- UE: a UE in RRC_INACTIVE that loses its cell stays suspended, selects a cell again and resumes
  there. Before, it started a re-establishment and lost its connection (#1095).
- gNB, UE: 128-NIA3 gives the MAC of the specification. Before, a UE or gNB with NIA3 worked only
  against the simulator itself (#1096).
- UE: the UE sets the Follow-on request when it has sessions, signalling or data to send after a
  registration, and a request that meets the release of the connection is sent again. Before, a UE
  that started again with a state file could stay without a session (#1098).
- UE: `nr-cli <ue> ps-establish` asks for the session type and the slice that it is given, and takes
  `--sd`. Before, each type became IPv4 and `--sst` had no effect (#1099).
- UE: the REGISTRATION REQUEST says when its Requested NSSAI is made from the default configured
  NSSAI (Network slicing indication, TS 24.501 §8.2.6.19) (#1104).

### Security
- gNB and UE: the resumeMAC-I is not written to the log any more (#939).

### Removed
- gNB and UE: configuration keys that no code read, such as `mbs_enabled`, `xr_config` and
  `v2x_config`. A file that has them still loads, with a warning if the value asks for something.
  `docs/configuration.md` lists them (#913).
- gNB: the `ignore_stream_ids` lines of the shipped configurations, which nothing reads any more
  (#896).
- `nr-loadtest`. It contacted no gNB or AMF, and every result it reported was random. Use `nr-ue -n
  <NUM>` to run several real UEs (#903).
- UE: the session option `requested_5qi`. It never reached the network and named 82 to 85 as XR
  5QIs. Name the DNN with `apn`. An unknown key in `sessions[]` is now an error (#1004).
- gNB, UE: the settings `energy_saving_enabled`, `quic_enabled` and `pqc`, which had no effect. A
  file that has them still loads; one warning at the start names each one that is on (#1062).

## [0.2.0] — 2026-12-10

Entries end with their 3GPP clause, where one applies, then `#issue → PR #n` (`PR #n` alone when
there was no issue). `NextgCoreLab/nextgcore#n` is an issue or PR in the core repository.

### Highlights
- **Thirteen working AI-native and 6G demos** (program anchor #458). Twelve drive real 3GPP core
  procedures against nextgcore; D444C is a crate-level codec comparison. All are off by default and
  have a scripted check and a page in the book. Ten are behind a `demo-*` feature, and eleven have
  revert arms that must fail. See [Demos](#demos-feature-gated-off-by-default).
- **A real LTE RAN.** New crates `nextgsim-enb`, `nextgsim-lte-ue`, `nextgsim-lte-rrc`,
  `nextgsim-eps-nas` and `nextgsim-s1ap` provide an eNB that completes S1 Setup, E-UTRA RRC, EPS NAS
  attach with AS security, and an LTE user plane over PDCP/RLC UM and S1-U GTP-U into a UE TUN
  (PR #221, PR #225, PR #236, PR #239), with container images and a ping self-test (PR #240). Later
  additions are dedicated EPS bearers (PR #407), S1 paging to a SERVICE REQUEST (PR #354), tracking
  area updating (PR #423) and detach in both directions (PR #308, PR #373).
- **N2 handover end to end, under AS security.** Inter-gNB N2 handover can be driven and completes
  (PR #355). Target keys, the UE's NH chain and the DRB re-key are handled (PR #396). T304 expiry
  reverts to the source keys (PR #415), and TNGRELOCoverall and HANDOVER CANCEL follow TS 38.413
  (PR #560, PR #573).
- **AS security on, end to end.** SRB1 PDCP protection works both ways, and re-establishment works
  under NEA2 (PR #373). A re-establishment changes nothing until its Complete verifies (PR #412,
  PR #418, PR #422).
- **5GMM and 5GSM abnormal cases** from TS 24.501 §5.5, §5.6, §6 and §7.5, covering Service Request,
  registration, de-registration, 5GSM retransmission and message errors (PR #331 to PR #611, under
  UE).
- **ASN.1 from NextgCoreLab/asn1-codegen.** The ASN.1 compiler and codecs come from asn1-codegen
  v0.1.0, and the vendored `vendor/asn1-*` copies are gone (PR #263).
- **Paging and Service Request.** PCCH paging works end to end (PR #100), with the paging occasion
  taken from a shared frame clock (PR #130). A Service Request from CM-IDLE follows TS 24.501 §4.4.6
  and answers a page (PR #259), holding the triggering uplink packet until the user plane is back
  (PR #274). Service Request ngKSI/service-type half-octet order and the Notification access type
  are fixed (PR #261). Paging is acted on only from the camped cell (PR #518, PR #563).
- **RACS on the RAN side:** a capability cache, UE Radio Capability ID Mapping and Info Indication,
  and the 5GMM RACS bit (PR #249, PR #251, PR #255).
- **Restart and recovery:**
  - hostname peers, plus AMF reconnect with re-NG-Setup (PR #289);
  - a gNB restarted at a new IP is adopted (PR #294), and one restarted in place is detected
    (PR #370);
  - an AMF restarted at the same address is reconnected (PR #393), and a kernel SCTP peer restart
    tears the association down (PR #431);
  - a `Recreate` strategy for the gNB and UE Deployments (PR #291).
- **Images and SBI.** The four RAN images are published to Docker Hub (PR #429). A feature-gated
  SBI client provides fail-closed NRF OAuth2 (PR #501) and https toward the NRF (PR #582).
- **SLPP sidelink positioning** replaces the simulator-defined LPP EPDU report (PR #592).
- **The whole workspace passes `clippy -D warnings`** in CI, including every feature-gated
  invocation CI runs (PR #547, PR #579, PR #631).

### LTE (eNB, LTE UE, EPS NAS, S1AP)
- The first LTE work, tracked as #186:
  - a generated S1AP codec and S1 Setup (TS 36.413 §8.7.3; PR #221);
  - the E-UTRA RRC connection and NAS relay over RLS (TS 36.331, TS 24.301; PR #225);
  - EPS NAS attach, AS security and Initial Context Setup (TS 24.301, TS 33.401; #237, #238 →
    PR #236);
  - SRB2, DRBs on PDCP/RLC UM, S1-U GTP-U and the UE TUN (TS 36.323, TS 36.322, TS 29.281;
    PR #239);
  - `Dockerfile.enb-local` and `Dockerfile.lte-ue-local`, env overrides and a ping self-test
    (PR #240).
- EMM-IDLE uplink:
  - a SERVICE REQUEST for uplink data, and re-attach after SERVICE REJECT `#9`, `#10` or `#40`
    (TS 24.301 §8.2.25; #300 → PR #307);
  - the uplink that starts a service request from RRC_IDLE is held (TS 24.301 §5.6.1.6; #435 →
    PR #437);
  - uplink NAS is ciphered once a SERVICE REQUEST's bearers are up (TS 24.301 §4.4.2.3; #318 →
    PR #326).
- S1 PAGING leads to RRC Paging, then to a SERVICE REQUEST (TS 36.413 §8.5, TS 36.331 §5.3.2.2;
  #351 → PR #354). The eNB releases on user inactivity with UE CONTEXT RELEASE REQUEST, cause
  user-inactivity (TS 36.413 §8.3.2, TS 23.401 §5.3.5; #350 → PR #353).
- Detach:
  - a network-initiated DETACH REQUEST is handled, and "re-attach required" re-attaches
    (TS 24.301 §5.5.2.3; #301 → PR #308);
  - UE-initiated detach on command, with `lte-ue detach`, `lte-ue-detach` and `nr-ue-deregister`
    (TS 24.301 §5.5.2.2; #365 → PR #373, the content of PR #369).
- Bearers:
  - dedicated EPS bearers (TS 24.301 §6.4.2, TS 24.008 §10.5.6.12; #283 → PR #407);
  - a TFT clash with the default bearer re-attaches, and deleted filters go to the network
    (TS 24.301 §6.4.2.4 d); #408 → PR #417);
  - bearer-modify and bearer-release control commands (TS 24.301 §6.5.4; #434 → PR #436).
- Tracking area updating and the EPS bearer context status (TS 24.301; #356 → PR #423). A TAU that
  answers paging is mt-Access, and T3412 extended is read from the ATTACH ACCEPT (PR #425).
- An undecodable EMM or ESM message is answered with STATUS `#96` (TS 24.301 §7.5.1; #382 →
  PR #400).
- The EPC bring-up test sets the upfd/sgwud PFCP peer allowlists (#357 → PR #358).

### ASN.1 codecs
- Consumed from NextgCoreLab/asn1-codegen v0.1.0, and `vendor/asn1-*` dropped (PR #263).
- Fixes made before the move upstream:
  - CHOICE extension-arm encoding (#117 → PR #181);
  - ENUMERATED extension additions (#213 → PR #216);
  - opt-in skipping of unknown IEs by criticality (TS 38.413 §10.3.4; #214 → PR #217);
  - SEQUENCE OF SIZE (#212 → PR #215);
  - empty extension-set entries (#218 → PR #219);
  - fragment lengths of 16K and over (X.691 §11.9.3.8; #222 → PR #223);
  - variable-size BIT/OCTET STRING alignment (#226 → PR #227);
  - extensible INTEGER past the root (#231 → PR #235);
  - mixed range+value constraint bounds (#241 → PR #242);
  - character-string alignment (#246 → PR #247);
  - SEQUENCE extension additions (#253 → PR #256).
- Other codec work:
  - a generated NRPPa codec that answers the three positioning procedures (TS 38.455; #45 →
    PR #195);
  - the Rel-19 RRC ASN.1, vendored (TS 38.331; #105 → PR #184);
  - the remaining hand-rolled RRC PDUs turned into UPER (#107 → PR #146);
  - property-based codec round trips with proptest (#23 → PR #109).

### gNB
- NGAP (TS 38.413):
  - UE Context Modification with AS re-keying (§8.3.4; #40 → PR #67);
  - Error Indication handling (§8.7.5; #42 → PR #69);
  - for #41:
    - Overload Start/Stop (§8.7.7; PR #70);
    - AMF Status Indication (§8.7.6; PR #71);
    - AMF Configuration Update (§8.7.3; PR #72);
    - RAN Configuration Update (§8.7.2; PR #73, PR #145);
    - slice-aware AMF selection (TS 23.501 §5.15.5.2.1; PR #74);
    - GUAMI/AMF-set with multi-TNLA (TS 38.412 §7; PR #75);
  - guard timers (#42 → PR #92);
  - PDU Session Resource Notify (#98 → PR #144);
  - MBS session procedures (#185 → PR #187, #188 → PR #194);
  - criticality handling (§10.3.4; #244 → PR #245, #268 → PR #269);
  - the Setup Request's message-level NAS-PDU delivered after the DRB (#297 → PR #298).
- NG Setup and AMF loss:
  - NG Setup is retried after a failure without Time to Wait, or with no response (TS 38.413
    §8.7.1.4; #312 → PR #328);
  - a late NG Setup Failure's Time to Wait defers the pending retry (TS 38.413 §8.7.1.3; PR #366);
  - while no AMF is ready the cell is barred, and an unroutable Initial UE's RRC connection is
    released (TS 38.304 §5.3.1, TS 38.413 §8.7.7; #336 → PR #392);
  - each UE's GTP-U tunnels are released when the AMF association goes down (#310 → PR #327).
- User-inactivity release after `inactivity_timer_secs` without user-plane traffic (TS 23.502
  §4.2.6, TS 38.413 §8.3.2; #352 → PR #404).
- RRC re-establishment (TS 38.331 §5.3.7.4 to §5.3.7.6, TS 33.501 §6.11):
  - a re-establishment heard under a new RLS id is rebound to its context (#397 → PR #401);
  - the new id is bound only on the verified Complete (#406 → PR #412);
  - nothing changes until the Complete verifies (#414 → PR #418);
  - DL-DCCH waits for a pending Complete (#421 → PR #422).
- GTP-U Error Indication, the Recovery counter and N3 path supervision (TS 29.281 §7.3.1; #43 →
  PR #90). A restarted GTP-U peer's tunnels are purged (TS 38.413 §8.3.5; #91 → PR #178).
- Cell configuration and RRC:
  - the RedCap restriction set and the 20 MHz ceiling (TS 38.331 §6.3.3; #57 → PR #63, #164 →
    PR #179, #57 → PR #193);
  - SIB19 and NTN timing advance (TS 38.331; #56 → PR #189);
  - MIB/SIB1 on BCCH (TS 38.331 §5.2.1; #21 → PR #108);
  - measConfig from the generated codec (TS 38.331; #170 → PR #182);
  - QoS flows to DRBs with SDAP (TS 37.324 §6.2.2; #44 → PR #183);
  - AS keys handed to RRC before the SecurityModeCommand (#284 → PR #287).
- The initial NAS travels in RRCSetupComplete. The gNB's raw-NAS DCCH leniency is behind a
  strict-RRC flag (TS 38.331 §5.3.3; #30 → PR #124).
- The cell-load window counts downlink RLC PDU octets (#455 → PR #493).
- A cell's broadcast is logged on first sight and on change. Per-packet lines are at TRACE (#602 →
  PR #612).
- The RLS wire coordinate `Vector3` is renamed `SimCoord`, distinct from the float
  `nextgsim_common::Vector3`. The wire format is unchanged (#26 → PR #64).
- The k8s wait-amf `nc` probe is bounded with `-w 2` (#569 → PR #571).
- CLI: the gNB converges on the registering CliServer, so `nr-cli` reaches it (#197 → PR #198).
  `ue-list` and `ue-suspend` work on real UEs (#199 → PR #200).

### UE
- 5GMM:
  - network-initiated de-registration (TS 24.501 §5.5.2.3.2; #36 → PR #60, #265 → PR #273,
    #272 → PR #282);
  - SUCI reuse under T3519 (TS 24.501 §5.4.3.3, TS 33.501 §6.12.4; #52 → PR #61);
  - PDU session status and Uplink data status (TS 24.501 §5.6.1.4.2 a); #51 → PR #93);
  - Annex C.1 non-volatile storage (#53 → PR #94);
  - UE STATE INDICATION and the Payload container (#48 → PR #95);
  - the Configuration Update Command (#19 → PR #102);
  - the radio capability ID in the REGISTRATION REQUEST (TS 24.501 §8.2.6; #101 → PR #121);
  - the UUAA-MM container (TS 24.501 §9.11.3.40; #58 → PR #125);
  - KgNB from the SMComplete COUNT (TS 33.501 §6.2; #203 → PR #204);
  - an integrity-protected Registration Request from 5GMM-IDLE (TS 24.501 §4.4.6; #258 → PR #260);
  - T3510 expiry releases the NAS connection (#275 → PR #279);
  - loss of identity at the network releases the sessions before re-registering (#295 → PR #296).
- Service Request (TS 24.501 §5.6.1):
  - a SERVICE REJECT does not mark the user plane as restored (§5.6.1.5; #313 → PR #331);
  - a SERVICE REJECT is handled cause by cause, and forbidden TAIs reach cell selection
    (§5.6.1.5; #322 → PR #373, the content of PR #361);
  - the request is aborted on release or registration, one per procedure (§5.6.1.2; #316, #317 →
    PR #332);
  - T3517 expiry counts the attempts, starts T3525 and releases locally (§5.6.1.7 a); #323 →
    PR #385);
  - held uplink retries a request that a release aborted, a bounded number of times (§5.6.1.7 l);
    #344 → PR #388).
- Registration (TS 24.501 §5.5.1):
  - a failed mobility or periodic registration update keeps the UE registered (§5.5.1.3.7; #277 →
    PR #373, the content of PR #333);
  - the fifth failed initial registration deletes the registration context (§5.5.1.2.7; #343 →
    PR #390);
  - a registration update from 5GMM-IDLE carries the PDU session status IE (§5.5.1.3.2; #334 →
    PR #387);
  - a cell change starts a mobility update only when one is due (§5.5.1.3.2 a); #372 → PR #391).
- De-registration:
  - from 5GMM-IDLE it is sent integrity protected, not ciphered (TS 24.501 §4.4.6, §4.4.4.3 f),
    TS 33.501 §6.4.6; #600 → PR #604);
  - it is aborted on a release or a lower-layer failure before the Accept (TS 24.501 §5.5.2.2.6 a);
    #606 → PR #611).
- Message errors (TS 24.501 §7.5):
  - a 5GMM message with a bad mandatory IE is answered with 5GMM STATUS `#96` (§7.5.1; #381 →
    PR #384);
  - a bad ESTABLISHMENT ACCEPT gets RELEASE REQUEST `#96`, and a bad RELEASE COMMAND gets RELEASE
    COMPLETE `#96` (§7.5.3 a), c); #383 → PR #386).
- 5GSM:
  - a configured PDU session is requested again after a back-off (TS 24.501 §6.2.7; #379 →
    PR #380);
  - each PDU session keeps its own user-plane state, so uplink in CM-CONNECTED asks for the
    session that has none (TS 24.501 §5.6.1.1; #601 → PR #607);
  - a 5GSM retransmission waits for a NAS signalling connection: only when there is none, never
    for an emergency request, a bounded number of times, and it is flushed on the Service Accept
    (TS 24.501 §6.4.1.6 a), §6.4.1.2; #409 → PR #420, PR #424, PR #426, PR #428);
  - Session-AMBR changes are reported above NAS (TS 24.501 §6.3.2.2; #454 → PR #494, PR #496);
  - the Session-AMBR unit table is read in decimal, so 1 Mbps is 1000 Kbps (TS 24.501; #515 →
    PR #559).
- MINT (TR 23.761): the secondary subscriptions' SM orchestrators are ticked (TS 24.501 §6.4.1.6;
  #409 → PR #413). Each subscription runs as its own UE instance (TS 23.501 §5.38; #419 → PR #427).
- URSP rule evaluation (#47 → PR #96), and uplink traffic classification for it (TS 24.526 §5.2;
  #97 → PR #131).
- RRC:
  - the library RrcTask, driven by the UE binary with T300 (TS 38.331 §5.3.3; #30 → PR #76,
    PR #77);
  - PLMN selection from the live report (TS 23.122 §4.4.3; #49 → PR #78, PR #134);
  - idle-mode reselection parameters and limited service (TS 38.304 §5.2.4.1; #50 → PR #143);
  - measurements A6, B1 and B2, with leaving conditions (TS 38.331 §5.5.4; #20 → PR #114, #111 →
    PR #115, #112 → PR #116, #113 → PR #118);
  - the re-establishment shortMAC-I check (TS 33.501 §6.11; #37 → PR #119);
  - RRC_INACTIVE and authenticated resume (TS 38.300 §9.2.2.2; #38 → PR #149, #201 → PR #202);
  - T300, T301, T311 and T319 taken from the broadcast (TS 38.331 §7.1.1; #176 → PR #177);
  - T310 (#168 → PR #175) and T304 (#167 → PR #172);
  - guard timers that tick (#158 → PR #159);
  - DCCH/CCCH dispatch on the decoded message (#151 → PR #152);
  - cell reselection after a radio link failure (PR #276);
  - after an RLF the UE re-establishes on the cell selected under T311 (TS 38.331 §5.3.7.3; #264 →
    PR #349), and waits for that cell's SIB1 (PR #373, the content of PR #368).
- Idle mode and paging:
  - PCCH paging is acted on only from the camped cell (TS 38.304 §5.2.5; #514 → PR #518), and not
    while camped on an acceptable cell (TS 38.304 §5.2.8, TS 24.501 §5.2.3.2.4; #521 → PR #563);
  - cell suitability counts the registered and equivalent PLMNs, and S is applied to acceptable
    cells (TS 38.304 §4.5; #567 → PR #575);
  - the paging-occasion check reads one pinned SFN (#171 → PR #174), and its test waits on the
    schedule that `handle_paging` used (#299 → PR #303).
- RLS:
  - a gNB restarted in place is detected by its heartbeat-ack incarnation (#337 → PR #370);
  - a HeartbeatAck creates a cell only from a searched address, and the number of cells is capped
    (#345 → PR #389);
  - the "PDU from unknown source" warn set is bounded (#314 → PR #339).
- NAS codec: the SLAR/C2AR bit order is settled as MSB-first, from the vendored TS 24.501 (#126 →
  PR #180). Spec-derived wire goldens cover the PSI bitmaps (TS 24.501; PR #360).
- Fixes from the first cluster runs (PR #83):
  - cell ID 0 is selectable;
  - non-IP `gnb_search_list` entries are rejected;
  - 5G-AKA success is logged;
  - the gNB/UE k8s manifests deploy on a real cluster.
- Config and CLI:
  - `tun_name` is a prefix; the shipped configs set `uesimtun`, and the app logs the real interface
    (#432 → PR #433);
  - `nr-cli` no longer talks to a dead instance after a container restart (#320 → PR #346);
  - `status` reports the real CM state (#270 → PR #281);
  - `deregister` sends a UE-originated DEREGISTRATION REQUEST (#266 → PR #271).
- A configured PDU session that the network released by synchronisation is requested again. The
  release comes from the PDU session status IE in a REGISTRATION ACCEPT, SERVICE ACCEPT or SERVICE
  REJECT, or from a MODIFICATION REJECT `#43`. The back-off doubles for each short-lived cycle, up
  to 64 s. `UeConfig::reestablish_configured_sessions`, on by default, turns this off
  (TS 24.501 §5.5.1.3.4, §5.6.1.4.1, §5.6.1.5, §6.4.2.5 b); #608 → PR #630).
- RRC tells NAS when each PDU session's user-plane resources are established or released. For a
  session RRC has reported, that report decides; the Service Accept and Registration Accept
  inference covers only the other sessions. A PDU SESSION RESOURCE RELEASE COMMAND also releases the
  session's DRBs over Uu (TS 24.501 §5.6.1.1 NOTE 1, TS 38.331 §5.3.5.6.5, TS 38.413 §8.2.2.2; #605
  → PR #641).
- De-registration abnormal cases: a collision (d), a CONFIGURATION UPDATE COMMAND (e) or a TAI
  change (f) during the procedure, and T3519/SUCI handling on the Accept
  (TS 24.501 §5.5.2.2.6, §5.5.2.2.2; #610 → PR #634).

### Mobility
- Inter-gNB handover with re-keying (#39 → PR #150). Conditional handover is armed from the gNB and
  driven end to end (#160 → PR #161, #162 → PR #163, #165 → PR #166). Handover arrival is reported
  to the AMF (#156 → PR #157, #169 → PR #173).
- N2 handover:
  - it can be driven between gNBs and completes end to end (TS 38.331 §5.5.4.4, TS 38.413
    §9.3.1.21; #324 → PR #355);
  - under AS security it handles target keys, the UE's NH chain and the DRB re-key (TS 38.413
    §9.2.3.4, TS 33.501 §6.7.3.1; #325 → PR #396);
  - T304 expiry reverts to the source KgNB, NCC and NH chain (TS 38.331 §5.3.5.8.3, TS 33.501
    §6.11; #399 → PR #415);
  - the source starts TNGRELOCoverall on HANDOVER COMMAND (TS 38.413 §8.4.1.2; #538 → PR #560);
  - a HANDOVER CANCEL keeps the command's to-release PDU sessions (TS 38.413 §8.4.5.1; #570 →
    PR #573).
- DRB L2 entities are released with the RRC connection and re-established on handover (TS 38.323
  §5.1.2, TS 38.331 §5.3.11; #315 → PR #364). Tests cover every release sender (PR #402).
- Measurements: a3-Offset is signalled in 0.5 dB units (TS 38.331; #359 → PR #395).
  numberOfReportsSent is reset for each triggering, so reportAmount no longer caps a UE for its
  whole life (TS 38.331 §5.5.4.1; #541 → PR #542).

### Security and user plane
- AS security for real:
  - one shared SRB PDCP layer, SMC verification and NEA3 (TS 33.501 §5.11.1; #31 → PR #147);
  - DRB user data protected with K_UPenc/K_UPint according to the SMF's SecurityIndication
    (TS 33.501 §6.6.1; #32 → PR #148);
  - the DRB PDCP entity, in the new crate `nextgsim-pdcp` (TS 38.323 §5.2.1; #33 → PR #132).
- SRB1 PDCP protection end to end when AS security is enabled (#285 → PR #373, the content of
  PR #348):
  - downlink protection starts when the SecurityModeCommand is sent (TS 33.501 §6.7.4);
  - a re-establishment under NEA2 suspends SRB1, re-keys with KgNB* and verifies integrity only;
  - a re-establishment with another NCC is refused;
  - a failed re-establishment does not leave SRB1 suspended.
- RLC: per-bearer entities and the UM reassembly window (TS 38.322 §5.2.2.2; #34 → PR #104), AM ARQ
  (#15 → PR #106), and the UMD SN carried only when the SDU is segmented (#103 → PR #133).
- Uplink without NGAP-signalled PDU session resources is dropped, with no invented TEID (#293 →
  PR #329).
- GTP-U uplink forwards any SDU on a signalled session, not only IPv4 (TS 23.501 §5.6.10, TS 29.281
  §5.1; #340 → PR #394).
- QoS Monitoring Packet support in the N3 PDU Session Container (TS 23.501 §5.33.3.2, TS 38.415
  §5.4.1.1; #509 → PR #519).
- A PDU Session Resource Modify's released QoS flows leave the SDAP mapping (TS 38.413 §8.2.3.2,
  TS 37.324 §5.3.1; #522 → PR #561).
- PQC primitives are held to NIST ACVP vectors and gated off (#22 → PR #192). The `pqc` YAML key is
  honoured, and unimplemented algorithms are dropped (PR #84).
- NAS ciphering starts when the secure exchange is established on the connection (by a ciphered
  downlink or an SMC), not as soon as a context is active. It lasts until the N1 connection is
  released, and survives an RRC suspend and resume (TS 24.501 §4.4.5, §4.4.2.5, §5.3.1.4; #603 →
  PR #632).
- A Security Mode Command's MAC is verified with staged keys before anything is applied. A bad
  NAS-MAC leaves the active context's keys, algorithms, ABBA and COUNTs untouched (TS 33.501 §6.7.2,
  TS 24.501 §5.4.2.5; #619 → PR #636).

### Positioning, sidelink and relay
- LPP requests from the LMF are answered (TS 37.355 §5.1.3; #46 → PR #135). The sidelink ranging
  pipeline has an SL-PRS stimulus, a report to the LMF over LPP, and a CI run (#136 → PR #153,
  #137 → PR #154, #139 → PR #155). The LPP EPDU form (TS 37.355 §6.5.7; PR #262) is replaced by
  SLPP below.
- SLPP sidelink positioning (TS 38.355; NextgCoreLab/nextgcore#557 → PR #592):
  - The new `nextgsim-slpp` crate is generated from the verbatim TS 38.355 V19.2.0 ASN.1.
  - The UE's SLPP endpoint (`nas/slpp.rs`) answers the LMF over UL/DL NAS TRANSPORT, payload
    container type 12 (TS 24.501 §9.11.3.40).
  - It handles SL-RTT capability transfer, assistance data, location information transfer, errors
    and aborts. It also handles sequence numbers and acknowledgements per location session (the LCS
    correlation id, forgotten after 10 minutes idle, TS 38.355 §4.3.2).
  - The UE never requests acknowledgements or retransmits, a stated deviation from §4.3.4.
  - The ranging task reports SL-RTT measurements.
  - The simulator-defined sidelink ranging report is removed from LPP's EPDU, so LPP no longer
    carries any simulator-defined payload.
- LPP NR E-CID is answered with the serving NR cell (TS 37.355, TS 38.133 §10.1.6.1; #330 →
  PR #362). A RequestCapabilities naming methods the UE lacks is answered for the ones it has
  (TS 37.355 §5.1.3; #377 → PR #378).
- The gNB half of NR Multi-RTT over NRPPa (TS 38.305 §8.10.3.2, TS 38.455 §8.2.6.2; #347 →
  PR #376). The UE-associated NRPPa transport carries its Routing ID (TS 38.413 §9.2.9.1, §8.10;
  #374 → PR #375).
- Real PC5 procedures (TS 24.554, TS 23.304 §6.3.1.2; #141 → PR #191). L2 UE-to-Network relay with
  SRAP (TS 38.351; #190 → PR #196).

### SCTP
- The shared SCTP core comes from nextgcore and the client half stays here (#205 → PR #210). The
  patched `sctp-proto` comes from nextgcore and the vendored copy is dropped (#230 → PR #234).
  Structs are taken from libc (#209 → PR #211).
- Userspace backend: the PPID is carried verbatim (TS 38.412 §7; #220 → PR #224), and every message
  on a stream is delivered (#228 → PR #229).
- Kernel backend:
  - a PPID warning per association (#232 → PR #233);
  - libsctp's int ABI is honoured, and partial deliveries are reassembled (#243 → PR #248);
  - kernel SCTP notifications decode with `<linux/sctp.h>`'s numbers, and a peer restart tears
    the association down (#430 → PR #431).
- DNS and the SCTP connect run off the gNB SCTP and UE RLS loops (#311 → PR #342). Spawned
  attempts always report back, and a replaced association is closed (PR #373, the content of
  PR #367).
- AMF events:
  - an AMF restarted at the same address is detected and reconnected (#338 → PR #393);
  - an AMF's SHUTDOWN ends the association when it happens (#411 → PR #416);
  - the gNB's outbound stream count is the negotiated one, bounded by the AMF's MIS (#335 →
    PR #398).

### CI and release
- Releases:
  - a nightly interop E2E against nextgcore (#206 → PR #208);
  - a release is cut by promoting an E2E-validated (nextgcore, nextgsim) pair
    (NextgCoreLab/nextgcore#423 → PR #207);
  - the Test job no longer OOMs on the generated RRC codecs (#278 → PR #280).
- Releases publish the `nextgsim-nr-gnb`, `nextgsim-nr-ue`, `nextgsim-lte-enb` and
  `nextgsim-lte-ue` images to Docker Hub (NextgCoreLab/nextgcore#420 → PR #429):
  - On a version tag, `release.yml` pushes every image in `docker/release-images.json` as
    `<namespace>/<image>:<version>`, then moves `latest` once every versioned push has succeeded.
  - Publishing needs the `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` repository secrets. Without
    them it is skipped, with a notice.
  - A CI check fails when a binary, Dockerfile or deployed image is missing from the list.
  - See `docs/ci-and-release.md`, "Docker Hub images".
- Lint gate:
  - a `clippy -D warnings` ratchet (PR #403), with rrc, pdcp and ngap added (PR #410);
  - the whole workspace under clippy 1.95 (#506 → PR #547);
  - every feature-gated clippy invocation denies warnings (#554 → PR #579);
  - integration tests compile under every feature, and CI checks `--all-features` (#319 →
    PR #321).
- `nextgsim-gnb` is clippy-clean with `demo-d446a-agent-conflict`. The 6G job runs that feature's
  tests. It also lints gNB `demo-d446a-agent-conflict`, gNB
  `demo-d441d-predictive-ho,demo-d446a-agent-conflict`, UE `revert-hooks` and integration-tests
  `demo-d441d-predictive-ho` (#623 → PR #631).
- Flake and runner fixes:
  - the guard-timer probes are timed from the timer's own deadline (PR #405);
  - sbi-client count assertions no longer depend on runner speed (#564 → PR #576);
  - registry pulls are retried in image builds, never the push (#448 → PR #450);
  - interop-e2e pre-pulls every registry image with a bounded retry (#449 → PR #549);
  - the sixg-live-e2e and demo nightlies retry their pulls (#548 → PR #572);
  - swap headroom for the jobs that run nextgcore's release builder (PR #595).
- Interop:
  - `GRAFANA_ADMIN_PASSWORD` set for nextgcore's compose (PR #438);
  - the SBI round trip dials the NRF over mTLS with its own certificates (PR #594);
  - the sbi-client AF arm expects a granted token (NextgCoreLab/nextgcore#1412; PR #505);
  - the 6G live E2E raises the gNB NWDAF log level (NextgCoreLab/nextgcore#1436; PR #532);
  - a UE `6g` umbrella feature and a live 6G-featured gNB+UE nightly (#460 → PR #499).
- `.dockerignore` keeps `target/` out of the build context (PR #88). The workspace license is
  declared as AGPL-3.0, matching LICENSE and nextgcore (#306 → PR #309).
- Docs: aligned with `main` before 0.2.0 (PR #305), and a first draft of this changelog
  (PR #302).

### 6G research prototypes (feature-gated, off by default)
- Foundations:
  - the 6G/AI crates are optional gNB dependencies (#24 → PR #68);
  - an in-process pub/sub bus (#16 → PR #122);
  - an ONNX model registry (#17 → PR #123);
  - measured RLS data fed into the gNB NWDAF task (#18 → PR #127);
  - an ISAC EKF (#27 → PR #128);
  - semantic codec traits (#28 → PR #129);
  - a pluggable `ChannelModel` in `nextgsim-rls` (TR 38.901; #25 → PR #110).
- Honesty fixes:
  - NWDAF (TS 23.288; #59 → PR #62, PR #86, PR #87);
  - NKEF vector search (PR #85);
  - ranging and sidelink no longer advertised as compliant (TS 23.586, TS 23.304; #55 → PR #65,
    #54 → PR #66, #55 → PR #140, #54 → PR #142).
- 6G/Rel-18 handles are installed before any task clones the base (#452 → PR #492), and NWDAF
  back-pressure never stalls the RLS task (PR #495).
- RSRP-only measurements are recorded, and RSRQ is optional in analytics (TS 38.215 §5.1.3; #453 →
  PR #497).
- Production producers for the Agent and the UE NWDAF reporter, with an FL hook (#459 → PR #498).
- `nextgsim-sbi-client`:
  - a feature-gated h2c SBI client crate with fail-closed NRF OAuth2 (TS 29.510 §6.3, TS 33.501
    §13.3.8; #457 → PR #501);
  - a response sent before the whole body is taken as the answer (#552 → PR #577).
- `nextgsim-sbi-client` speaks `https://` toward the NRF (NextgCoreLab/nextgcore#1617 → PR #582):
  - HTTP/2 over TLS (ALPN `h2`), with the deployment's CA as the only trust anchor (never public
    roots), a client certificate, and a server-name override that applies only to the NRF's own
    authority.
  - The settings come from the variables nextgcore's NFs read: `NEXTGCORE_NRF_TLS_CA` (else
    `NEXTGCORE_SBI_TLS_CA`, else `/etc/nextgcore/tls/ca.crt`), `NEXTGCORE_NRF_TLS_CLIENT_CERT` and
    `_KEY` (else the `NEXTGCORE_SBI_TLS_CLIENT_*` pair), and `NEXTGCORE_NRF_TLS_SERVER_NAME`.
  - Half a client pair fails every `https` call before anything is dialled.
  - Every NRF consumer uses them: the D441A gNB congestion exporter, the D447A NKEF discovery, the
    D445A FL AF, the D443A EAS sidecar and UE EEC, and `sbi-roundtrip`.
  - `http://` (h2c) is unchanged. An `https://` URI on a client without TLS settings is refused.

### Demos (feature-gated, off by default)
The 13 working demos. Each one has a page in the book
(https://nextgcorelab.github.io/nextgsim/book/) with its components, run recipe and Results; the
demo pages arrive with the regenerated book (PR #622). Demo code that lives in nextgcore is named
`NextgCoreLab/nextgcore#n`.

- **Framework** (#458):
  - the `nextgsim-demo` toggle crate, `nr-cli demo set/show` and a CI guard (#461 → PR #500), with
    guard and error parity with NextgCoreLab/nextgcore#1410 (PR #502);
  - `demo <key> set mode=` runs the startup per-mode checks (#537 → PR #565);
  - the demo check library, the revert harness and the two-gNB N2 handover nightly (TS 23.502
    §4.9.1.3, TS 38.413 §8.4.1; #456 → PR #503).
- **D447A, live-state knowledge exposure (nkef-live).** One question gets one bundle of live state
  (TS 23.502 §4.15.7; #488 → PR #508, PR #512).
  [Page](docs-book/src/demos/d447a-nkef-live.md).
- **D440B, verified model loading** with serving counters (TS 28.623; #463 → PR #504, PR #510).
  [Page](docs-book/src/demos/d440b-model-verify.md).
- **D446A, agent conflict over a booster cell.** Load-balancing and energy-saving agents are
  arbitrated (TS 38.413 §8.4.2.3, TS 38.300 §15.5.1.3; #483 → PR #507, PR #513, PR #517). The arms
  send a deterministic uplink burst for lb-1 (#568 → PR #574, PR #581).
  [Page](docs-book/src/demos/d446a-agent-conflict.md).
- **D441C, UE Mobility analytics from AMF location events** (#466 → PR #511; the producer is in
  nextgcore). [Page](docs-book/src/demos/d441c-amf-mobility.md).
- **D444A, app adaptation to a network-signalled Session-AMBR.** The UE app adapts its UL stream
  (TS 23.502 §4.3.3.2, TS 24.501 §6.3.2.2; #477 → PR #520, PR #523), building on PR #494 and
  PR #559 above. [Page](docs-book/src/demos/d444a-ambr-adapt.md).
- **D441A, RAN-fed User Data Congestion loop.** It adds a capacity-C downlink queue and a RAN
  cell-report exporter (TS 23.288 §6.8.1; #465 → PR #516, PR #529). It builds on PR #493, and its
  results need NextgCoreLab/nextgcore#1481. [Page](docs-book/src/demos/d441a-congestion-loop.md).
- **D441E, MTLF→AnLF model provisioning with an accuracy-triggered retrain** (#468 → PR #526,
  PR #540; the code is in nextgcore). [Page](docs-book/src/demos/d441e-model-retrain.md).
- **D445A, network-assisted federated learning over real PDU sessions** (#480):
  - the demo library: seeded RNG, sorted FedAvg, MLP, non-IID task and Krum selection (PR #528);
  - the `nr-fl-server` AF, the UE FL client and `fl-train`/`fl-status` (TS 29.522; PR #531);
  - the T8 listener (PR #533);
  - EKS results (PR #543);
  - NF Heart-Beats keep the AF's NRF profile alive (TS 29.510 §5.2.2.3.2; #556 → PR #578);
  - the gNB aggregator's removal (PR #530) is under Removed below.

  [Page](docs-book/src/demos/d445a-fl-t8.md).
- **D441D, predictive N2 handover vs A3** (TS 38.300 §16.20.2, TS 38.413 §8.4.1 and cause §9.3.1.2;
  #467):
  - seeded, spatially consistent log-normal shadowing, off by default (PR #524);
  - a least-squares trajectory fit with an R² confidence (PR #527);
  - the predictor in the gNB NWDAF (PR #534);
  - the live K-seed harness, the episode scorer and the `demo-d441d` job (PR #583, PR #586,
    PR #590);
  - results from compose K=24 and devtest1 K=3 (PR #588);
  - the onnx arm predicts (#587 → PR #591).

  [Page](docs-book/src/demos/d441d-predictive-ho.md).
  - Tests (PR #638):
    - two UEs keep independent state;
    - a mode switch mid-grace, or a switch to lsq during an A3 preparation, prepares once
      (TS 38.413 §8.4.1.1);
    - a harness case for mismatched seeds;
    - the scorer's `--min-lead-ms` gate.
  - Pinned ONNX Runtime downloads for aarch64 (`scripts/ort-pins.env`,
    `fetch-onnxruntime.sh ORT_PLATFORM=aarch64`; PR #635).
  - nextgcore's D441D image build sources those pins (NextgCoreLab/nextgcore#2341).
  - 0.2.0 results from compose (K=24) and a local kind cluster (K=3), with every arm, onnx included,
    which complete #467 (PR #640).
- **D440C, NWDAF UE-mobility analytics steer AMF paging** (#464):
  - the gNB decodes Assistance Data for Paging (TS 38.413 §9.3.1.69), with the D440C assistance
    log and a seeded three-gNB lap route (PR #536);
  - the three-gNB compose, a seed table and EKS results (PR #539).

  [Page](docs-book/src/demos/d440c-nwdaf-paging.md).
- **D440A, gNB-predicted paging, recommended RAN nodes first** (#462):
  - `sim_route`, the gNB paging grid and the M0 gate (PR #525);
  - the predictors, the Release Complete paging IE (TS 38.413 §9.3.1.100) and a seeded replay
    table (PR #535);
  - the six-gNB live harness in the nightly (TS 23.502 §4.2.3.3; PR #584);
  - the page and results (PR #585, PR #589).

  [Page](docs-book/src/demos/d440a-ai-paging.md).
- **D444C, task-oriented classification vs raw under an emulated AWGN sweep** (#479):
  - crate level (PR #545);
  - JSCC channel paths draw from a supplied RNG (#546 → PR #550);
  - a portable Kubernetes run with kind and devtest1 results (PR #558).

  [Page](docs-book/src/demos/d444c-task-vs-raw.md).
- **D443A, the EES picks the edge server on a UPF-measured budget** (#471):
  - the EAS sidecar `nr-she-eas` (a STAMP reflector) and the UE EEC client (TS 24.558, TS 29.558;
    PR #555);
  - the latency bound is a ceiling (#544 → PR #551), and `migrate()` honours it (TS 23.558 §8.8.3;
    #553 → PR #566);
  - the page and results (PR #562);
  - the EES tokens name the EES instance, and the EEC takes an https NRF by IP literal (TS 29.510;
    #596 → PR #597);
  - the compose run, a check script, and a CI job that runs the netem preflight first (#580 →
    PR #598).

  [Page](docs-book/src/demos/d443a-edge-budget.md).
- Every demo page gets its components, interfaces (with reference points) and references. A demos
  index adds a compose/kind/EKS status row per demo. The EKS runs are marked historical, because
  devtest1 was retired on 2026-12-06, and kind is the supported path. The models table uses the
  code's names, its UE mobility row gives nwdafd's tie rule (NextgCoreLab/nextgcore#2328), and the
  book is regenerated (PR #622, PR #639).

### Removed
- The vendored `vendor/asn1-*` and the vendored `sctp-proto` (PR #263, PR #234).
- The unreachable `PerformMmCycle` attach path (PR #89).
- The dead RedCap PRB clamp (PR #63).
- The unreachable Xn handover stubs. The docs now describe N2 handover (#341 → PR #363).
- The gNB FL aggregator. Federated learning is an AF on N6 (TS 23.501 §5.46.1; #480 → PR #530).
- The simulator-defined sidelink ranging report in LPP's EPDU (PR #592).
- Compiled simulator binaries are no longer tracked (PR #83).

### Known limitations / deferred to next release
These issues are open in this release:
- #643 ue nas: a session whose setup fails in a new connection's Initial Context Setup is still
  inferred up from the Accept.
- #637 ue nas: a re-authentication replaces the 5G NAS security context in use, instead of creating
  a partial native context beside it (TS 24.501 §4.4.2.1, §5.4.2.5).
- #633 ue nas: before the secure exchange, an integrity-protected (SHT 1) downlink is not gated by
  the TS 24.501 §4.4.4.2 allow-list.
- #629 ue sm: the PDU session status reconcile releases ACTIVE PENDING sessions, which TS 24.501
  excludes.
- #628 `d441d-check.sh`: the onnx arm accepts any "NWDAF: model verified" line without checking the
  pinned sha256.
- #627 gnb: the PDU session release NAS-PDU is sent before the DRB release, not in
  dedicatedNAS-MessageList.
- #626 gnb: the handover command carries no radioBearerConfig, and the UE handover path skips DRB
  handling.
- #625 ue nas: in 5GMM-DEREGISTERED.NO-SUPI the UE refuses an emergency registration.
- #624 ue nas: a USIM-removal de-registration does not indicate "switch off" (TS 24.501
  §5.5.2.2.1).
- #621 ue: a dead collision branch in `deregistration.rs`. Also, a multi-payload DL NAS TRANSPORT
  with a Service-level-AA entry is not ignored during de-registration.
- #620 ue: a switched-off or 5GS-disabled UE (5GMM-NULL) starts an initial registration on its next
  cell change.
- #618 `pages.yml` publishes the committed `docs/book` without building it. The book in this release
  is regenerated by hand (PR #622).
- #617 ai/nkef/ue: source comments contradict the code.
- #616 rrc/gnb: the DRB-setup RLC-BearerConfig omits rlc-Config and mac-LogicalChannelConfig
  (TS 38.331).
- #615 rrc/gnb: the DRB-setup RRCReconfiguration omits PDCP-Config fields that TS 38.331 makes
  mandatory.
- #614 pdcp: the Rel-18 PDCP SN gap report (TS 38.323 §5.16) is not implemented.
- #613 agent: the in-flight handover count leaks on a blocked enqueue, a supersede or a non-Success
  execution (demo-only).
- #609 interop-e2e: there is no deterministic CI test for user-plane reactivation from
  CM-CONNECTED.
- #599 `uav_config.remote_id_enabled` is read by nothing, and the Remote ID broadcast code is
  unreachable.

### Validation
- Validated by the nextgcore CI run named as `validated_run_id` in the GitHub release's Provenance
  table. The release contains the commit pair that run validated; commits merged after it were not
  through that run.

## [0.1.0] — 2026-07-02

First release aligning the simulator with the 3GPP Rel-15/16/17/18 procedures so it
interoperates end-to-end with `nextgcore`. Zero C dependencies; derived from UERANSIM.

### Added
- **gNB AS security** at Initial Context Setup: KgNB → K_RRCint/K_RRCenc, algorithm
  selection, RRC SecurityModeCommand on SRB1 (TS 33.501 A.8 / TS 38.331 5.3.4).
- **gNB DRB** via structured RRCReconfiguration (RadioBearerConfig + SDAP + mapped QoS flows
  + CellGroupConfig) on PDU-session setup (TS 38.331 / 38.300).
- **SRB1** RadioBearerConfig / CellGroupConfig wired into RRCSetup; RRC transaction-id hygiene.
- **AMF-initiated NGAP** procedures (Paging, NG Reset, AMF Config Update, Error Indication) and
  ICS-carried PDU sessions.
- **UE EAP-AKA′** primary authentication.
- **UE UPDP** handling: decode MANAGE UE POLICY COMMAND, store policy sections, answer
  COMPLETE/REJECT (TS 24.501 Annex D).
- Optional native **kernel-SCTP** N2 transport (loopback-validated, no Open5GS).

### Fixed
- Little-endian PSI bitmap on the wire (TS 24.501 §9.11.3.44).
- 38.415 PDU Session Container QFI/RQI wire layout; NH FC value.
- Masked-sum cancellation under unequal sample weights (FL demo).

### Changed
- 6G research crates relabeled as prototypes with honest scope notes + TR 22.837/22.870
  traceability; corrected over-claims (SecAgg crypto strength, DP accounting, ONNX "compliance").
- Documentation synced (README, architecture, nextgcore-integration with correct core IPs).

### Validation
- `cargo test --workspace`: 3273 passed / 0 failed · `clippy`: 0 errors · `fmt`: clean ·
  matched-sim E2E with nextgcore: green.

## [0.0.1] — 2026-03-08
- Initial public tag.
