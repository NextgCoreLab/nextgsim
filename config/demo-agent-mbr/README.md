# Demo D446B: an agent conflict resolved into one PCF MBR request

nextgsim#484, demo key `d446b-agent-mbr`. The convention is in #458.

| file | node | role |
|---|---|---|
| `gnb.yaml` | gNB ID 2, NCI 0x020, PCI 32 (the `gnb-east` service) | agents `fair-1` (fair-share, 1 Mbps) and `premium-1` (premium-qos, 100 Mbps); the PCF; holds the **mode** |
| `ue.yaml` | UE | D446A's UE: camps on this gNB, one PDU session at 10.45.0.2 |

Modes (`demo.d446b-agent-mbr.mode`):

- `arbitrated`: once the cell serves the UE, both agents submit `AdjustQos` on
  `QosFlow:ue:10.45.0.2/dl`. `fair-1` wins on priority (8 against 5) and
  `premium-1` is superseded. The winner's `marBwDl` goes to pcfd as one
  Npcf_PolicyAuthorization_Create. pcfd installs an AF PCC rule, smfd enforces
  it as a downlink SDF PDR with its own QER (`smf.policy.pcc_sdf_enforcement`
  must be true), and upfd polices the UE's UDP downlink to 1 Mbps.
- `no-agents`: the baseline. No intent, no POST, and the downlink is not capped.

Switch at runtime: `nr-cli <gnb-east> demo d446b-agent-mbr set mode=<mode>`.
Read the audit with `nr-cli <gnb-east> agent-audit --json`.

Run it with `scripts/demo/d446b-check.sh <arbitrated|no-agents|off|runtime-switch|invalid>`
and the reverts with `scripts/demo/d446b-reverts.sh`. The gNB must be built
with `--features demo-d446b-agent-mbr`. The UE runs the demo-only
`nextgsim-ue-iperf` image, which the check builds from the UE image with
`docker/demo/build-ue-iperf.sh`. The rate is measured with iperf3: the server
runs in the UPF's network namespace on 10.45.0.1:5201 and sends the downlink
(the client on the UE runs `-R`).

## Honesty labels

- **The gNB acts as a trusted AF.** No NEF and no OAuth2 token: the POST goes
  straight to pcfd over h2c.
- **The UE address comes from config** (`policy_authorization.ue_ipv4`). The
  agents act when the cell serves any UE, not when it serves that address; the
  check asserts the UE got the configured address.
- **`qosReference` is a convention** (`"9"`), and `notifUri` is not served:
  pcfd's notifications to it fail and are logged.
- **The rule matches the iperf3 UDP downlink only** (`permit out 17 from
  10.45.0.1 to 10.45.0.2`); iperf3's TCP control connection is not policed by
  it.
- **The rate is measured** against the MBR with a 10 % tolerance, from second 3
  of a 20 s run. The send rate (20 Mbit/s) and the tolerances are calibrated on
  the operator's clusters.
- **Nothing deletes the app session** when the demo stops: it ends with the PDU
  session.
