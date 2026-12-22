# Demos: overview

The demos of the AI-native and 6G demo program (anchor
[nextgsim#458](https://github.com/NextgCoreLab/nextgsim/issues/458)). Most drive
real 3GPP procedures between nextgsim and nextgcore. D441E runs between two nextgcore
NWDAFs and the NRF only, D440B checks a model file inside the gNB (a file drop standing
in for OAM), and D444C runs at crate level. Every demo is off by default: it needs its cargo feature and its `demo:` block
(the #458 toggle convention).

The status column summarises each page's Results section, and the page is the
reference. Each page also states its honesty labels and limitations, which bound what
its result shows. The 3GPP column names the key clauses only; each page's References
section has the full list, and its Components section has the interfaces.

Most Kubernetes results come from the devtest1 EKS cluster, which was retired on
2026-12-06; the status column marks them "devtest1 EKS (historical)". The supported
Kubernetes path is now a local kind cluster (nextgcore `k8s/`; nextgcore#1346,
nextgcore#2325).

| Demo | Ticket | What it shows | Components | Key 3GPP references | Status in 0.2.0 |
|---|---|---|---|---|---|
| [D440A](d440a-ai-paging.md) | nextgsim#462 | The gNB predicts where an idle UE went, and amfd pages the recommended RAN nodes first | gNB (NWDAF task, NGAP), amfd (`recommended-first` and its demo layer) | TS 38.413 §9.3.1.100; TS 23.502 §4.2.3.3; TS 38.300 §16.20.2 | Seeded replay, plus live compose (nightly) and devtest1 EKS (historical) on seed 1: every chain holds. `onnx` has no live arm |
| [D440B](d440b-model-verify.md) | nextgsim#463 | A model artefact is checked (sha256, opset, input and output signature, golden vectors) before it serves, and serving counters show what served | gNB NWDAF task, `nextgsim-ai` model registry, `tools/d440b-model/` | TS 38.300 §16.20.2; TS 28.105 §6.4.1.1 | devtest1 EKS (historical): `verify`, `fallback` and the demo-off control passed |
| [D440C](d440c-nwdaf-paging.md) | nextgsim#464 | nwdafd UE-mobility analytics (first-order transition statistics, not ML) steer amfd's paging | amfd (`nwdaf-mobility` paging), nwdafd, gNB (Assistance Data for Paging) | TS 23.501 §5.4.3.1; TS 38.413 §9.3.1.69, §9.3.1.71, §9.3.1.72 | devtest1 EKS (historical): every arm passed, and the invalid mode failed to deploy, as expected |
| [D441A](d441a-congestion-loop.md) | nextgsim#465 | RAN-fed User Data Congestion analytics drive the Session-AMBR, policed at the UPF | gNB (congestion exporter), nwdafd, pcfd, smfd, upfd, amfd | TS 23.288 §6.8 | devtest1 EKS (historical): all four arms passed with nextgcore#1481 |
| [D441C](d441c-amf-mobility.md) | nextgsim#466 | nwdafd answers UE_MOBILITY from amfd's location events | amfd (LOCATION_REPORT), nwdafd (`amf_mobility`), gNBs (N2 handovers) | TS 29.518 Table 6.2.6.3.3-1 (LOCATION_REPORT); TS 29.520 §5.1.6.2.10 (`UeMobility`); TS 23.288 §6.7.2 | devtest1 EKS (historical): `on`, `baseline` and the demo-off control passed |
| [D441D](d441d-predictive-ho.md) | nextgsim#467 | A gNB mobility predictor triggers the N2 handover earlier than A3, as a seeded A/B | gNB (NWDAF task, RRC shadow A3), amfd | TS 38.331 §5.5.4.4; TS 38.413 §8.4.1; TS 38.300 §16.20 | Compose (24 seeds per arm) and local kind (3 seeds per arm): every arm passed, `onnx` included, with the 250 ms lead gate |
| [D441E](d441e-model-retrain.md) | nextgsim#468 | MTLF→AnLF model provisioning, with a retrain triggered by measured accuracy; the model is OLS in one ONNX `LinearRegressor`, and no claim is made that it is good | nwdafd as MTLF and as AnLF | TS 23.288 §6.2A, §6.2E.2, §6.2E.3.1 | devtest1 EKS (historical): `retrain`, `no-retrain` and the demo-off control passed. Compose: nextgcore CI's `demo-d441e` job passed every arm (on nextgcore#1495's head) |
| [D442A](d442a-senf-tracking.md) | nextgsim#469 | A core SenF (senfd) keeps one drone track while the sensing gNBs change, and scores it against held-back truth | senfd, the AF (`nsenf_af_probe`), two gNBs as Sensing Entities (SEN2 client, RLS Echo), UE (`sim_route`, `sim_truth_log`) | TS 23.137; TR 22.837 Table 7.2-1 (informative) | No live result recorded yet: the OpenShift runs of every arm are pending |
| [D443A](d443a-edge-budget.md) | nextgsim#471 | eesd picks the EAS on a UPF-measured communication budget plus the EAS's compute | eesd, smfd, upfd, amfd, nrfd, gNB, `nr-she-eas`, UE EEC client | TS 24.558 §5.2.2.2; TS 29.558 §5.2.2.2; TS 29.508 §4.2.3.2, §4.2.2.2; TS 29.244 §5.33.8.2, §5.24.4.1 | devtest1 EKS (historical): all eleven arms passed (runs 8 and 10). Compose: the main arm passes on the merged mains (one local run). The CI job has not run yet |
| [D443F](d443f-compute-upf.md) | nextgsim#476 | smfd sends the UE to the UPF whose co-located edge server is least loaded (the EAS's busy % in the UPF's heartbeat LCI), and eesd keeps the EASes of that UPF's data network | upfd, smfd, eesd, `nr-she-eas`, UE EEC client | TS 23.501 §6.3.3.3; TS 29.244 §6.2.3; TS 24.558 §5.2.2.2 | Compose (one local run per arm, 2026-12-18): every arm and all four revert arms behave as expected. No CI job. Kind arms SKIPPED (environment) |
| [D444A](d444a-ambr-adapt.md) | nextgsim#477 | A PCF-changed Session-AMBR reaches the UE over NAS, and a UE application adapts its send rate to it | pcfd, udrd, smfd, upfd, amfd, gNB, UE (NAS, semantic codec task), `semantic-sink` | TS 23.502 §4.3.3.2; TS 29.512 §4.2.3.2; TS 24.501 §6.3.2 | devtest1 EKS (historical): `semantic` and the demo-off control passed (round 2), `raw` passed (round 3) |
| [D444C](d444c-task-vs-raw.md) | nextgsim#479 | A seeded accuracy-vs-bytes-vs-SNR table: task encoder against raw at equal bytes (crate-level) | `nextgsim-semantic` (`task_vs_raw`, `rate_adapt`), `nr-semantic-demo` Job | none (TR 22.870 §9.13 as framing) | A golden test pins the table; the Kubernetes Job reproduces it on kind and reproduced it on devtest1 EKS (historical) |
| [D445A](d445a-fl-t8.md) | nextgsim#480 | An FL AF trains over real PDU sessions, and a NEF T8 Loss-of-Connectivity event removes a departed member | `nr-fl-server` (AF), UE FL client, nefd, bsfd, udmd, udrd, amfd, upfd, nrfd | TS 23.501 §5.46; TS 23.502 §4.15.10, §4.15.3.2.3; TS 29.518 §5.3.2.2.2 | devtest1 EKS (historical): all twelve arms passed |
| [D446A](d446a-agent-conflict.md) | nextgsim#483 | A booster arbitrates a load-balancing and an energy-saving agent into exactly one N2 handover | gNB-A (`lb-1`), gNB-B (`energy-1`), `nextgsim-agent`, amfd, UEs | TS 38.300 §15.5.1.3, §15.4.2.1; TS 38.413 §8.4.1, §8.4.2 | devtest1 EKS (historical): `load-balancing`, `energy-saving` and the demo-off control passed. The compose `runtime-switch` arm passed on #513's head; its dispatch history is mixed |
| [D447A](d447a-nkef-live.md) | nextgsim#488 | One question returns one token-bounded bundle of live RAN, N2 and SBA facts, each with its age | gNB (NKEF task, tees, SBA client), `nextgsim-nkef`, amfd, nrfd, UE | TS 29.518 §5.3.2.2.2; TS 29.510 §5.3.2.2; TS 23.502 §4.15.7 | devtest1 EKS (historical): `on`, `baseline` and the demo-off control passed. Some criteria are covered by unit tests only |
