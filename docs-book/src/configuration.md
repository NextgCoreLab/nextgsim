# nextgsim Configuration Reference

This is the reference for the YAML configuration files of the four simulator
binaries: `nr-gnb`, `nr-ue`, `lte-enb` and `lte-ue`. The key names, types and
defaults below are those of the structs the files deserialize into:

| Binary | Struct | Source |
|--------|--------|--------|
| `nr-gnb` | `GnbConfig` | `nextgsim-common/src/config.rs` |
| `nr-ue` | `UeConfig` (and `SessionConfig`) | `nextgsim-common/src/config.rs` |
| `lte-enb` | `EnbConfig` | `nextgsim-enb/src/config.rs` |
| `lte-ue` | `LteUeConfig` | `nextgsim-lte-ue/src/config.rs` |

When this page and a struct disagree, the struct wins: every field carries a
doc comment with the full rationale, which this page shortens.

## Configuration File Format

Configuration files are YAML, loaded once at startup.

```bash
nr-gnb -c config/gnb.yaml
nr-ue  -c config/ue.yaml
lte-enb -c config/enb.yaml
lte-ue  -c config/lte-ue.yaml
```

Format rules that are easy to get wrong:

- **`nci` is an integer.** Write it unquoted, in hex or decimal
  (`nci: 0x000000010`). A quoted `'0x000000010'` is a string and is refused.
- **Keys are byte arrays.** `key` and `op` are 16 bytes, written as YAML
  sequences (`[0x46, 0x5B, ...]`), not hex strings.
- **`supi` is a mapping**, `{ supi_type: Imsi, value: "999700000000001" }`, not an
  `imsi-...` string. (The `-i/--imsi` command-line override does take the
  `imsi-` form.)
- **Enum spellings are the Rust variant names**: `op_type: Opc` or `Op`;
  session `type: Ipv4`, `Ipv6`, `Ipv4v6`, `Unstructured` or `Ethernet`.
- **`plmn` / `hplmn` need all three keys**: `mcc`, `mnc` and `long_mnc`. An MNC
  above 99 needs `long_mnc: true`; without it the file is refused.
- **An S-NSSAI** is `{ sst: 1, sd: null }` or `{ sst: 1, sd: [0, 0, 1] }`.
- **A key that is not known is ignored with a warning** at the start that names it
  with its path, for example `` unknown key `snpn_config.cag_id` is ignored ``. A few
  blocks refuse unknown keys; their entry below says so. `demo` is read by the demo
  builds, which refuse unknown keys in it.
- **Keys that no code read are removed** (#913, #1062). A file that still has one loads,
  with a warning if its value asks for something. gNB: `ignore_stream_ids`,
  `energy_saving_enabled`, `quic_enabled`, `mbs_enabled`, `prose_enabled`,
  `lcs_enabled`, `xr_qos_enabled`,
  `ai_ml_nr_enabled`, `ambient_iot_enabled`, `uav_enabled`, `ranging_enabled`; in
  `ntn_config` `satellite_id`, `cell_center_lat`, `cell_center_lon`,
  `cell_radius_km`, `earth_fixed`, `autonomous_ta`, `max_doppler_hz`,
  `propagation_delay_us` (the delay comes from the distance). UE: `amf`,
  `pin_role`, `xr_config`, `ambient_iot_config`, `redcap_r18`, `v2x_config`,
  `uav_config.uss_address`, `uav_config.c2_link_required`,
  `prose_config.peer_timeout_ms`, `ranging_config.target_accuracy_meters`. Both:
  `snpn_config.cag_ids`, `snpn_config.onboarding_enabled`, `pqc`.

"Required" below means the file is refused without the key. A key marked
optional takes the default shown when absent.

The shipped files in `config/` all parse and are the best starting point:

| File | Use |
|------|-----|
| `gnb.yaml`, `ue.yaml` | gNB and UE on the nextgcore Docker network (172.23.0.0/24) |
| `gnb-docker.yaml`, `ue-docker.yaml` | Mounted by `docker/docker-compose.yml` |
| `gnb-local.yaml`, `ue-local.yaml` | gNB and UE on the host (RLS over 127.0.0.1) against the Docker AMF |
| `gnb-satellite.yaml`, `ue-satellite.yaml` | The same with the gNB [on a satellite](#a-cell-on-a-satellite) |
| `gnb-kernel.yaml` | Kernel-SCTP N2 (`sctp_backend: kernel`) |
| `enb.yaml`, `lte-ue.yaml` | LTE eNB and UE for nextgcore's EPC network (172.24.0.0/24) |
| `features/*.yaml` | Rel-17/18 scenarios: RedCap, XR, MINT, SNPN accept/reject, UAV allow/deny |

---

## gNB Configuration

### Example

Cut down from `config/gnb.yaml`; it parses as it stands.

```yaml
nci: 0x000000010            # NR Cell Identity (36-bit)
gnb_id_length: 32           # 22..32
plmn:
  mcc: 999
  mnc: 70
  long_mnc: false
tac: 1
nssai:
  - sst: 1
    sd: null
amf_configs:
  - address: 172.23.0.5     # an IP address or a hostname
    port: 38412
sctp_backend: userspace     # or kernel
link_ip: 172.23.0.100       # RLS (radio) socket
ngap_ip: 172.23.0.100       # N2
gtp_ip: 172.23.0.100        # N3
upf_addr: 172.23.0.7
upf_port: 2152
si_broadcast_period_ms: 80
```

### Core parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `nci` | u64 | Yes | - | NR Cell Identity, at most 36 bits (validated). The upper `gnb_id_length` bits are the gNB ID, the rest the cell ID |
| `gnb_id_length` | u8 | Yes | - | gNB ID length in bits, 22..32 (validated) |
| `plmn` | object | Yes | - | `mcc`, `mnc`, `long_mnc` (all three required) |
| `tac` | u32 | Yes | - | Tracking Area Code, 1..16777215 (validated: 0 is refused) |
| `nssai` | list of S-NSSAI | Yes | - | Slices this gNB supports |
| `slice_groups` | list of `{id, slices}` | No | `[]` | The slice groups (NSAG, TS 23.501 §5.15.14) of the tracking area: `id` from 0 to 255, `slices` of `nssai`. The AMF gets them in the NG SETUP REQUEST and the RAN CONFIGURATION UPDATE. nextgcore's AMF passes them on to the NSSF with `amf.report_slices` |
| `amf_configs` | list | Yes | - | At least one AMF (validated) |
| `amf_configs[].address` | string | Yes | - | IP address **or hostname** (for example a Kubernetes Service name). A hostname is resolved on connect and on every reconnect, so an AMF that restarts at a new address is found again |
| `amf_configs[].port` | u16 | Yes | - | SCTP port, normally 38412 |
| `amf_configs[].secondary_addresses` | list of string | No | `[]` | Further IP addresses of an AMF that has several (SCTP multi-homing, TS 38.412 §7): of the IP version of `ngap_ip`, with the port of the AMF. They need `sctp_backend: kernel`; the gNB does not start with them and `userspace`. The kernel names them all when it connects and moves the association to another one when a path fails, so the UEs stay |
| `link_ip` | IP | Yes | - | Local address of the RLS (radio) UDP socket, port 4997 |
| `ngap_ip` | IP | Yes | - | Local address for N2 |
| `gtp_ip` | IP | Yes | - | Local address for N3 GTP-U (port 2152) |
| `gtp_advertise_ip` | IP | No | none | GTP-U address advertised to the core instead of `gtp_ip` (NAT). It may be of the other IP version than `gtp_ip` (a translator in front of the gNB); `0.0.0.0` and `::` are refused |
| `sctp_backend` | `userspace` \| `kernel` | No | `userspace` | `userspace` is the in-process `sctp-proto` over UDP, which only nextgcore's matching backend speaks. `kernel` is real SCTP (IP protocol 132) via libsctp; it needs a Linux build with `--features kernel-sctp` and fails loudly at run time otherwise. Use it for a real AMF |
| `n2_security.mode` | `off` \| `required` | No | `off` | `required`: NGAP goes over DTLS 1.2 over SCTP only (TS 33.501 §9.2, RFC 6083, PPID 66), with a certificate on both sides. An AMF without it, or with another certificate than the one meant, gets no NGAP message; the gNB tries again as with an AMF that does not answer. It needs `sctp_backend: kernel` and the four settings below. The gNB does not start if one is missing, the files do not fit together, the certificate is not valid now, or the kernel has no SCTP-AUTH. There is no `allowed` as on nextgcore's AMF: whoever is on the path could then make the gNB go on without DTLS. NGAP messages over 16384 octets cannot be sent. What stays readable on the path is the SCTP header with the stream and the size |
| `n2_security.certificate`, `private_key`, `ca` | path | With `required` | none | PEM files: the gNB's certificate with its chain, its key (PKCS#8; RSA, P-256 or P-384), and the CA certificates that the AMF's certificate may come from. They are read again for each association. Keep the key readable for the gNB only; the start warns if everybody can read it |
| `n2_security.amf_name` | string | With `required` | none | The DNS name that the AMF's certificate must have. A valid certificate alone is not enough: another gNB has one of the same CA |
| `amf_configs[].certificate_name` | string | No | `n2_security.amf_name` | The same for one AMF, when several AMFs have certificates with different names |
| `n2_security.external_protection` | bool | No | `false` | States that IPsec or a closed network protects N2. Without this statement and without DTLS the gNB logs a warning at the start when `ngap_ip` is not loopback, because TS 33.501 §9.2 asks for confidentiality, integrity and replay protection. The setting ends the warning and protects nothing itself. An unknown key in the block is refused |
| `n3_security.external_protection` | bool | No | `false` | The same for N3 (`gtp_ip`, TS 33.501 §9.3). The gNB has no IPsec of its own; DTLS is for N2 only |
| `sctp_failure_detection` | object | No | see right | When the `userspace` transport gives up an AMF that does not answer (RFC 9260 §8.1, §8.3). It repeats its data, and with nothing to send it sends a HEARTBEAT; with more than `max_retransmissions` (5) of them in a row without an answer the association is lost, the UEs are released and the gNB connects again. `heartbeat_interval_ms` (5000) is added to the retransmission time-out, which starts at `rto_initial_ms` (3000) and stays between `rto_min_ms` (1000) and `rto_max_ms` (5000). With these values a silent AMF is found in about 60 s when idle (at most 82 s) and in 22 s to 28 s with data outstanding. The `kernel` transport uses the host's `net.sctp` settings |
| `test_faults` | bool | No | `false` | Allow the test-fault `nr-cli` commands (`up-setup-fail`). Leave off outside tests: with it on, the CLI can make the gNB fail sessions it could set up |
| `upf_addr` | string | No | none | UPF GTP-U address (IP or hostname). Unset puts the GTP task in loopback mode (it echoes user data back to the UE) |
| `upf_port` | u16 | No | 2152 | UPF GTP-U port |

### N2, N3 and timers

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ngap_tngreloc_overall_secs` | u64 | 5 | TNGRELOCoverall: at a handover source, from the HANDOVER COMMAND reaching the UE to the UE Context Release Command; on expiry the release is requested (TS 38.413 §8.4.1.2, §8.3.3.4). Must cover UE sync at the target, Handover Notify, the SMF update and the source release. Also the wait for a UE Context Release Command after a UE Context Release Request |
| `ngap_tngreloc_prep_secs` | u64 | 10 | TNGRELOCprep: how long handover preparation may stay in flight (TS 38.413 §8.4.1.2) |
| `radio_link_loss_guard_secs` | u64 | 5 | How long a connected UE that the cell no longer hears may take to come back. Then the gNB requests its release from the AMF, cause radio-connection-with-ue-lost (TS 23.502 §4.2.6). It counts from the loss, 2 to 2.5 s after the last heartbeat, and must cover the UE's re-establishment (T311 and T301, 1 s each by default). A UE heard again in this time keeps its connection once it sends uplink signalling or data. If it sends only heartbeats, it is released to RRC_IDLE and comes back with a Service Request when it has data or is paged. 0 is refused |
| `gtpu_echo_period_secs` | u64 | 0 | GTP-U Echo period for N3 path supervision (TS 29.281 §7.2.1). 0 disables the prober |
| `gtpu_echo_max_misses` | u32 | 3 | Unanswered Echo periods before the N3 path is declared down, which releases the PDU sessions on it and reports them to the AMF |
| `inactivity_timer_secs` | u64 | none | User-inactivity release: after this many seconds without a user packet for a UE with a PDU session, the gNB sends UE CONTEXT RELEASE REQUEST with cause user-inactivity (TS 23.502 §4.2.6, TS 38.413 §8.3.2). Without it a UE goes to CM-IDLE only by `ue-release` or a lost radio link |
| `n3_dscp` | map | `{}` | DSCP (0 to 63) of uplink G-PDUs by the 5QI of their QoS flow, such as `{1: 46, 9: 0}` (TS 38.414 §5.4). A 5QI that is not listed has a default: 46 for 1, 5, 65 and 69, 34 for 2 and 66, 26 for 3, 67 and 75, 18 for 4, 40 for 7 and 82 to 90, 10 for 6 and 8, else 0 |
| `qos_monitoring` | object | off | Per QoS flow QoS monitoring on N3 (TS 23.501 §5.33.3.2, TS 38.415 §5.5.2). `enabled` (false): when true, a QoS Monitoring Packet (QMP) for a flow the SMF asked to monitor (NGAP QoS Monitoring Request) is answered in the UL PDU Session Container with T1, T2 and T3, on the flow's next uplink packet or in a dummy UL G-PDU after `dummy_response_after_ms` (10). `ran_dl_delay_ms` / `ran_ul_delay_ms` (unset): stated RAN-part delays reported as the DL/UL Delay Result; the simulator does not measure them. Off, a QMP is ignored and N3 is unchanged |
| `gtpu_restart_counter_path` | path | none | File that keeps the GTP-U Recovery restart counter across restarts (TS 23.007). Unset advertises a fixed 0 |

### Radio, RRC and mobility

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `si_broadcast_period_ms` | u64 | 80 | BCCH period: MIB every period, SIB1 every second period |
| `reselection` | object | as described | Idle-mode reselection parameters broadcast in SIB2/SIB3/SIB4: `broadcast` (true), `q_hyst_db` (4), `t_reselection_s` (1), `cell_reselection_priority` (4), `s_intra_search_p` (31, in 2 dB: always measure), `thresh_serving_low_p` (4), `intra_freq_neighbours` (list of `{phys_cell_id, q_offset_db}`; a positive offset makes the neighbour less attractive) and `inter_freq_carriers` (list of `{dl_carrier_freq, cell_reselection_priority}` with `thresh_x_high_p` (8), `thresh_x_low_p` (4), `q_rx_lev_min` (-70, in 2 dBm) and `t_reselection_s` (1); empty sends no SIB4) |
| `uac_barring` | object | none | Access barring broadcast in SIB1 for the unified access control of the UEs (TS 38.331 §5.3.14). `info_sets` (1 to 8): `factor_percent` (how many percent of the attempts are allowed: 0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90 or 95), `time_s` (4, 8, 16, ... 512; T390 is 0.7 to 1.3 times this) and `checked_identities` (the access identities of 1, 2 and 11 to 15 that are barred like identity 0; the others always pass). `common`: a list of `access_category` (1 to 63) and `info_set` (place in `info_sets`, from 1). `per_plmn`: `plmn_index` (1) and `categories`, which replace `common` for that PLMN |
| `paging_default_cycle_frames` | u16 | 128 | Default paging cycle in radio frames (32, 64, 128 or 256), used when the AMF supplies no Paging DRX. Must match the UE's value |
| `edrx_allowed_idle` | bool | true | SIB1 allows extended DRX in RRC_IDLE (`eDRX-AllowedIdle`), and the gNB pages a UE that uses it as the NR Paging eDRX Information of the AMF says (TS 38.304 §7.4). `false`: the gNB ignores that, and the UE listens in each DRX cycle |
| `accept_raw_nas_on_dcch` | bool | false | Accept a raw NAS PDU on UL-DCCH from a UE that never sent RRCSetupComplete. `false` is strict TS 38.331 behaviour |
| `as_security_enabled` | bool | true | AS security: SRB1 integrity protection and ciphering (TS 33.501 §6.5). Must match the UE's value: with only one end on, the activation fails. `false` is for debugging and logs a warning at start |
| `nia0_enabled` | bool | true | Whether the gNB can use NIA0, null integrity protection. It does so only for a UE that the AMF admits for emergency services without authentication (TS 33.501 §6.7.3.6). `false` rejects that UE; TS 33.501 §5.3.3 asks for this where such sessions are not a regulatory requirement |
| `dl_arfcn` | u32 | 632448 | Downlink ARFCN of this cell, bound into the KgNB* derivation of a handover and an RRC re-establishment; every gNB and UE must hold the same value (RLS carries no carrier frequency) |
| `sim_position` | `{x, y, z}` (metres, i32) | origin | Where the gNB stands. Each UE's received level is -1 dBm per metre of distance to its own `sim_position`; levels above -31 dBm all report as -31 (RSRP-Range), and a cell below -120 dBm is not heard. A key other than `x`, `y`, `z` is refused (#462) |
| `shadowing` | `{sigma_db, seed, decorrelation_m}` | `sigma_db: 0` (off), `seed: 0`, `decorrelation_m: 20` | Seeded log-normal shadowing added to every received level this gNB reports (nextgsim#467). Non-normative simulator model. The field is keyed by `seed`, this gNB's NCI and the UE's position, so the same seed and route reproduce every level; it is spatially consistent and every point is N(0, `sigma_db`²). `decorrelation_m` is the spacing of a trilinear lattice: the correlation is about 0.3 on average at one spacing and exactly zero from two spacings on (compact-support, not the exponential TR 38.901 kernel, so a `d_cor` value is only roughly comparable). Deterministic per target (the Box-Muller `ln`/`cos` come from the platform libm). Applied once, where the gNB computes the heartbeat ack, so the UE's A3 evaluation and the gNB's NWDAF feed see the same values. `sigma_db` outside 0..=30, or `decorrelation_m` outside 1..=10000, fails startup; an unknown key in the block fails parsing |
| `handover_neighbours` | list of `{nci, tac, plmn?, gnb_id_length?, position?}` | `[]` | Other gNBs' cells that a handover after a measurement report may target. A reported `physCellId` is compared with `nci % 1008`; the match gives the target gNB ID (the upper `gnb_id_length` bits of `nci`, by default as long as this gNB's) and TAC of the HANDOVER REQUIRED. `plmn` is by default this gNB's. A cell that is not listed, or that the Mobility Restriction List of the UE forbids (TS 38.413 §9.3.1.85), is no target. `position` is for demo D441D only |
| `scell_phys_cell_id` | u16 | none | `physCellId` of a secondary cell to configure on each UE (event A6) |
| `conditional_handover` | bool | false | Nominate the configured intra-frequency neighbours as conditional-handover candidates |
| `cho_a3_offset_db` | f64 | 3.0 | `a3-Offset` in dB: of the UE's A3 measurement configuration, the CHO execution condition, and the gNB's handover decision on a MeasurementReport. Signalled in 0.5 dB units (TS 38.331 §6.3.2): -15..15 dB in 0.5 dB steps |
| `cho_hysteresis_db` | f64 | 1.0 | Hysteresis in dB, for the same three |
| `rlc_am_psis` | list of u8 | `[]` | PDU sessions whose DRB uses RLC Acknowledged Mode instead of Unacknowledged Mode. Stated to the UE in each DRB's `rlc-Config` |
| `emergency_area_ids` | list of u32 | `[]` | Emergency Area IDs (24 bits each, at most 256) of this cell. A public warning for one of these areas is broadcast here |
| `emergency_arp_priority_level` | u8 | none | ARP priority level (1 to 15) that the core gives the QoS flows of emergency services. While a UE has such a flow, its Mobility Restriction List does not limit its handovers (TS 38.413 §8.3.1.2) |
| `ims_voice_over_nr` | bool | false | Answer the AMF's UE Radio Capability Check with "IMS voice supported" when the UE also supports it |
| `nrppa_serving_rsrp_dbm` | i32 | -85 | SS-RSRP reported in an NRPPa E-CID measurement result (configured, not measured) |
| `nrppa_trp_ids` | list of u16 | `[1]` | TRP identities reported for NRPPa TRP Information Exchange |

### Rel-17/18 switches

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `satellite` | bool | `true` with `ntn_config`, else `false` | Puts the cell on a **satellite**, see [A cell on a satellite](#a-cell-on-a-satellite). `satellite on` and `satellite off` of `nr-cli` change it while the gNB runs |
| `location` | object | 0°N 0°E | Where the gNB is, on the ground or as a satellite: `latitude_deg`, `longitude_deg` (required), `altitude_m`, `speed_m_s`, `heading_deg`. The `location` command of `nr-cli` changes it |
| `ntn_config.satellite_type` | string | `LEO` | `LEO`, `MEO`, `GEO` or `HAPS`: the altitude of a satellite whose `location` gives none, 600, 10,000, 35,786 or 20 km |
| `ntn_config.ephemeris` | object | none | The place as ECEF `position_m` and `velocity_m_s`, instead of `location`. Both together are refused |
| `ntn_config.common_ta_us` | u64 | 0 | `ta-Common`: the round trip between the satellite and its gateway |
| `ntn_config.k_offset` | u16 | calculated from the altitude | `cellSpecificKoffset`, 1..1023 |
| `ntn_config.ul_sync_validity_s` | u16 | 30 | `ntn-UlSyncValidityDuration` in seconds: one of 5..60 in steps of 5, 120, 180, 240, 900 |
| `snpn_config` | object | none | SNPN cell: `nid` (required inside the block, 11 hexadecimal digits). The cell is then an NPN-only cell: SIB1 has the SNPN in `npn-IdentityInfoList` and `cellReservedForOtherUse`, so a UE without `snpn_config` does not use it (TS 38.304 §5.3.1). The gNB sends the NID to the AMF in NG SETUP REQUEST, RAN CONFIGURATION UPDATE and every user location (TS 38.413) |

### A cell on a satellite

A gNB is on the ground or on a satellite, and the core does not see a difference. With
`satellite: true`:

- The radio link gets the delay of the distance between the UE and the satellite, plus
  half of `common_ta_us`, in both directions. The gNB makes it itself: nothing is
  needed from the kernel or the node, and packets stay in order when the distance
  changes. It is exact to about 1 ms.
- The gNB broadcasts `SIB19` with the place and the velocity of the satellite (TS 38.300
  §16.4), and sends it in an RRCReconfiguration's `dedicatedSystemInformationDelivery`.
- A UE that knows where it is (its `location`) applies the timing advance and the
  Doppler pre-compensation that follow from it (§16.14.2.2).

`config/gnb-satellite.yaml` and `config/ue-satellite.yaml` are ready to use. A satellite
with a `speed_m_s` moves by itself, over the ground and at its altitude; the rotation of
the Earth is not in it. A UE without a `location` counts as standing under the satellite.
A satellite is between 8 and 37,000 km high, and a value that SIB19 cannot carry is
refused at the start.

The signal strength and the handover stay with `sim_position`: a place on the globe
switches no cell on or off, also when the satellite is below the horizon.

### 6G research flags (gNB)

These spawn research-prototype tasks, and only in a gNB built with
`--features 6g`. All default to `false`. A flag that is on in a build without its
feature gives a warning at the start that names the feature.

| Parameter | Description |
|-----------|-------------|
| `she_enabled` | Service Hosting Environment task |
| `nwdaf_enabled` | NWDAF analytics task |
| `nwdaf_model_path` | ONNX trajectory-prediction model for the NWDAF task. No model ships; unset uses linear extrapolation |
| `nkef_enabled` | NKEF knowledge-exposure task |
| `isac_enabled` | ISAC sensing task |
| `isac_ekf_tracking` | Track with the Extended Kalman Filter instead of the scalar smoother |
| `isac_ekf_process_noise_accel` | EKF acceleration process noise; unset uses the crate default |
| `isac_anchors` | Anchor positions `[x, y, z]` in metres; defaults to a 100 m triangle at 10 m height |
| `agent_enabled` | AI agent framework task |
| `federated_learning_enabled` | Removed (nextgsim#480): the gNB has no FL aggregator. `true` fails startup |

---

## UE Configuration

### Example

Cut down from `config/ue.yaml`; it parses as it stands.

```yaml
supi:
  supi_type: Imsi
  value: "999700000000001"
protection_scheme: 0                 # 0 null, 1 Profile A, 2 Profile B
home_network_public_key_id: 0
home_network_public_key: []
routing_indicator: "0000"
hplmn:
  mcc: 999
  mnc: 70
  long_mnc: false
key: [0x46, 0x5B, 0x5C, 0xE8, 0xB1, 0x99, 0xB4, 0x9F, 0xAA, 0x5F, 0x0A, 0x2E, 0xE2, 0x38, 0xA6, 0xBC]
op: [0xE8, 0xED, 0x28, 0x9D, 0xEB, 0xA9, 0x52, 0xE4, 0x28, 0x3B, 0x54, 0xE8, 0x8E, 0x6D, 0x83, 0x4D]
op_type: Opc
imei: "356938035643803"
imei_sv: null
supported_algs:
  nia1: true
  nia2: true
  nia3: true
  nea1: true
  nea2: true
  nea3: true
gnb_search_list:
  - "172.23.0.100"                    # IPs or hostnames, port 4997 by default
sessions:
  - type: Ipv4
    s_nssai:
      sst: 1
      sd: null
    apn: "internet"
    is_emergency: false
configured_nssai:
  slices:
    - sst: 1
      sd: null
tun_name: null
```

### Core parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `supi` | `{supi_type, value}` | Yes | - | Subscription Permanent Identifier: `supi_type: Imsi` and an IMSI of at most 15 digits that begins with the MCC and MNC of `hplmn`. `-i/--imsi` sets it too. The UE refuses to start without one |
| `protection_scheme` | u8 | Yes | - | SUCI scheme: 0 null, 1 Profile A (ECIES X25519), 2 Profile B (ECIES secp256r1). Validated 0..2 |
| `home_network_public_key_id` | u8 | Yes | - | Home-network public key identifier |
| `home_network_public_key` | list of u8 | Yes | - | Home-network public key; `[]` for the null scheme. `config/ue.yaml` carries the TS 33.501 Annex C.4.3/C.4.4 test keys, commented out |
| `routing_indicator` | string | No | none | SUCI routing indicator, 1..4 decimal digits |
| `hplmn` | object | Yes | - | Home PLMN: `mcc`, `mnc`, `long_mnc` |
| `key` | 16 bytes | Yes | - | Subscriber key K. All zeros is refused |
| `op` | 16 bytes | Yes | - | OP or OPc, per `op_type` |
| `op_type` | `Op` \| `Opc` | Yes | - | `Op` is converted to OPc at start-up |
| `imei`, `imei_sv` | string | No | none | Device identities |
| `supported_algs` | object | Yes | - | `nia1`, `nia2`, `nia3`, `nea1`, `nea2`, `nea3` (all six required) |
| `gnb_search_list` | list of string | Yes | - | gNB RLS addresses: IPs or hostnames, optionally `:port` (default 4997). Hostnames are re-resolved periodically and on losing the cell. Must be non-empty (validated) |
| `sessions` | list | Yes | - | PDU sessions to establish after registration. With `[]` the UE establishes one IPv4 session with the DNN `internet`, unless `no_default_session` is set |
| `configured_nssai` | `{slices: [...]}` | Yes | - | Default configured NSSAI. The UE requests these slices until the network gives it a Configured NSSAI, and says so in the REGISTRATION REQUEST (Network slicing indication, TS 24.501 §9.11.3.36), so a network can answer with one |
| `tun_name` | string | No | none | TUN interface name prefix: interfaces are `<tun_name><N>`, the lowest N free in the process (`uesimtun` gives `uesimtun0` first); unset gives `uesimtun<N>` |

#### PDU sessions (`sessions[]`)

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `type` | enum | Yes | - | `Ipv4`, `Ipv6`, `Ipv4v6`, `Unstructured`, `Ethernet`. An `Ethernet` session gets a TAP interface without an address (Linux only); an `Unstructured` one gets no interface |
| `s_nssai` | S-NSSAI | No | none | Slice for the session |
| `apn` | string | No | none | DNN |
| `is_emergency` | bool | Yes | - | Emergency PDU session |
| `secondary_auth` | object | No | none | The credentials of the UE for a DN-AAA server, see below |

##### Secondary authentication (`sessions[].secondary_auth`)

A network can let a DN-AAA server authenticate the UE before it accepts a PDU session (TS 33.501
§11.1.2, TS 24.501 §6.3.1). The UE has an EAP peer for it, with EAP-MD5 only. This is for tests of
the network: EAP-MD5 does not authenticate the server and gives no keys.

```yaml
sessions:
  - type: Ipv4
    s_nssai: null
    apn: "enterprise"
    is_emergency: false
    secondary_auth:
      identity: "ue1@enterprise.example"
      password_file: /etc/nextgsim/enterprise-password
```

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `identity` | string | Yes | - | The DN-specific identity, a network access identifier (RFC 7542) of at most 253 octets |
| `password_file` | path | Yes | - | The file with the password. A line end after it does not count |
| `identity_in_request` | bool | No | true | Whether the PDU SESSION ESTABLISHMENT REQUEST has the identity. `false`: the UE gives it when the network asks for it |

- The credentials belong to the DNN: any session of the UE to it uses them, also one that
  `nr-cli` starts. The session needs an `apn`. An emergency session cannot have them.
- The UE does not start with a file that is missing or empty, or with two different credentials
  for one DNN.
- With `--num-of-UE` and MINT, each UE instance has the credentials of the same configuration.
- Without credentials for the DNN the UE still answers, with an empty identity and with a Nak, and
  logs a warning. The network then refuses the session without waiting for its timers.
- The log says `EAP-Success` or `EAP-Failure` when the network ends an authentication. The
  identity and the password are never logged.

### NAS, RRC and mobility

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `state_file` | path | none | File keeping the TS 24.501 Annex C.1 parameters (5G-GUTI, last visited TAI, update status, native security context) and the highest accepted SQN of the USIM across restarts, with the SUPI they belong to; another SUPI's file is deleted on start. With several UE instances (`--num-of-UE`, MINT secondaries) each uses `<stem>-<supi>.<ext>` beside it. The UE writes a new file beside it and renames it, so mount its directory into a container, not the single file; of a symbolic link, the file that it names is replaced. The uplink NAS COUNT in the file is up to 16 ahead, so that a killed UE uses none twice; the file is written once per 16 uplink messages. What a killed UE leaves (`<file>.<digits>.new`) is removed at a later start, when it is over a minute old. Unset disables persistence, and after a restart the UE accepts an authentication challenge from before it again |
| `racs_store_assigned_id` | bool | true | Keep the network-assigned UE radio capability ID (RACS) from a CONFIGURATION UPDATE COMMAND and present it in later Registration Requests |
| `slice_groups` | bool | false | The UE says that it supports slice groups (NSAG) and stores the ones that the network gives it (TS 24.501 §4.6.2.2). A log line `Slice groups (NSAG)` names them after each change. Cell reselection and random access do not use them |
| `default_nssai_inclusion_mode_c` | bool | false | The home network configures the UE for the NSSAI inclusion mode C (TS 24.501 §4.6.2.3). After its first registration there the UE names the requested slices to the gNB (RRCSetupComplete) with each registration in the home PLMN except a periodic one, unless the AMF names another mode. Without it, and without a mode from the AMF, the gNB learns no slice. The UE keeps the mode in the `state_file` |
| `access_identities` | list | `[]` | Access identities that the USIM configures (TS 24.501 table 4.5.2.1): 1 (multimedia priority service), 2 (mission critical service), 11 to 15 (access classes). 11 and 15 count in the home PLMN, the others in the home country. Used for the access barring check, and such a UE has high priority access |
| `high_priority_access` | bool | false | The UE is configured for high priority access (TS 24.501 §4.5.2): T3346 and a non-allowed area do not stop it. A valid access identity sets it too |
| `paging_default_cycle_frames` | u16 | 128 | Paging cycle for the UE's own paging occasion (TS 38.304 §7.1). Must match the gNB |
| `power_saving` | object | asks for nothing | What the UE asks for in each registration, except one for emergency services. `mico`: MICO mode (TS 24.501 §5.3.6), an idle UE does not listen for pages. With it: `active_time_secs` (T3324, it still listens for so long; the network may give none), `periodic_timer_secs` (T3512, only with an active time) and `strictly_periodic`. `edrx_cycle_ms`: the cycle of extended DRX (§5.3.16), 2560, 5120, 10240 and so on up to 10485760. The two times are rounded up to a value of the GPRS timer 3. The clocks of the hosts have to be right for extended DRX: the frames follow the GPS time |
| `sms` | `{enabled, service_centre, storage}` | off | SMS over NAS (TS 23.040, TS 24.011). With `enabled: true` the UE asks for it in each registration, except one for emergency services, and registers to ask again when a CONFIGURATION UPDATE COMMAND says that SMS is available. `service_centre`: the number that its messages go to, 1 to 20 digits, with a `+` if it is international. `storage`: how many received messages the UE keeps, where each part of a long one counts (default 100); it refuses more with "memory capacity exceeded", and every one with 0 |
| `ims` | `{enabled}` | off | Voice over IMS. With `enabled: true` the UE asks for the addresses of the P-CSCF with each IP session (TS 24.008 §10.5.6.3), marks the session with the DNN `ims`, and an emergency session, as the one for SIP signalling (TS 24.229 §U.2.2.1), and sends its usage setting "data centric" in each registration (TS 24.501 §8.2.6.14). `status` of nr-cli shows the addresses, and whether the network supports voice. The UE has no SIP client |
| `as_security_enabled` | bool | true | AS security on SRB1. Must match the gNB. `false` is for debugging and logs a warning at start |
| `dl_arfcn` | u32 | 632448 | Must match every gNB's (handover and re-establishment key derivation) |
| `sim_position` | `{x, y, z}` (metres, i32) | origin | Where the UE starts; see the gNB's `sim_position` |
| `sim_movement` | `{target: {x, y, z}, speed_mps, start_after_secs}` | none | Straight-line movement from `sim_position` to `target`, starting `start_after_secs` (default 0) after start-up. Drives measurement-triggered handover; `config/ue-n2ho.yaml` is an example |
| `sim_route` | `{waypoints: [{x, y, z}, ...], speed_mps, start_after_secs}` | none | Movement from `sim_position` through each waypoint in order, along straight segments at `speed_mps`, starting `start_after_secs` (default 0) after start-up, stopping at the last waypoint (#462). For curved routes; exclusive with `sim_movement`. At least one and at most 1024 waypoints, and a finite `speed_mps` above 0, or the UE refuses to start; a field `sim_route` does not know, or a waypoint key other than `x`/`y`/`z`, is refused (a misspelt `sim_route:` key itself is ignored like any unknown UE key, so check the UE's `Simulated motion started` log line). `config/ue-d440a-m0.yaml` is an example |
| `sim_truth_log` | path | none | Write the UE's simulated ground truth (#469): each heartbeat round (1 s), and each change of velocity on a `sim_route` or `sim_movement` (#825, at most ten a second), appends one JSON line, `{"t_ms":<Unix-epoch ms>,"x":..,"y":..,"z":..}`, with the position that round's heartbeats carry, in metres to the millimetre (no decimals on a whole metre). No UE identity is written. The file is created or truncated at start-up with mode 0600, and writing stops for the rest of the run once the next line would take it past 10 MB (one WARN). The UE refuses to start if the path is empty, is a symbolic link or other non-regular file, or cannot be created, and if the run starts more than one UE instance (`--num-of-UE` above 1, or MINT subscriptions) |
| `require_broadcast_sib1` | bool | false | Require a decoded broadcast SIB1 before a cell is selectable. With `as_security_enabled: true` the UE always requires it, because keys and MACs are computed over the cell identity in SIB1. With both `false` a detected cell is selectable at once on a simulated SIB1, but an RRC re-establishment still waits for the selected cell's broadcast SIB1 (its shortMAC-I covers the broadcast cell identity, TS 38.331 §5.3.7.3-4): against a gNB that never broadcasts SIB1 the request is not sent, T311 expires and the UE recovers through RRC_IDLE and a new RRCSetup |
| `rlc_am_psis` | list of u8 | `[]` | PDU sessions whose DRB uses RLC AM, for a DRB whose `rlc-Config` the UE did not receive; otherwise the gNB's `rlc-Config` decides |
| `conditional_handover` | bool | false | Store CHO candidates from RRCReconfiguration and execute one when its condition holds |
| `eutra_neighbours` | list | `[]` | E-UTRA neighbour cells that the UE reports for events B1/B2: `earfcn`, `pci` and `rsrp_dbm` (the level it reports), with `cell_individual_offset_db` (0) and `frequency_offset_db` (0) |
| `eutra_b1_threshold_dbm` | i32 | -110 | `b1-ThresholdEUTRA` of the default B1 measurement |
| `lpp_arfcn_eutra` | u32 | 0 | `arfcnEUTRA` reported in an LPP E-CID measurement (configured, not measured) |
| `plmn_user_preferred`, `plmn_operator_preferred` | list of `"mcc-mnc"` | `[]` | Preferred PLMN lists for automatic PLMN selection (TS 23.122). It runs when the UE is on a cell of a PLMN that it does not search for (at the start: any but `hplmn`), and after a rejected registration. So a UE without its home PLMN registers in a visited one |
| `plmn_hp_search_interval_secs` | u32 | none | Higher-priority PLMN search timer T; clamped to 6 min..8 h |
| `ursp_evaluation` | bool | false | Evaluate URSP rules (TS 24.526 §5.2) to pick DNN, S-NSSAI, SSC mode and session type. Off: sessions come from `sessions` only |
| `ursp_rules` | list | `[]` | Locally configured URSP rules: `precedence` (lower goes first), `traffic_descriptor` (text) and `route_descriptors`, a list of `{s_nssai, dnn, session_type, ssc_mode}` |
| `no_default_session` | bool | false | An empty `sessions` means no PDU session (#1088): the UE registers without one and establishes one only when asked to, with `nr-cli <ue> ps-establish`. Together with entries in `sessions` it is refused at the start |
| `reestablish_configured_sessions` | bool | true | Establish a configured PDU session (`sessions`) again after the network released it by synchronisation: a PDU session status IE in a Registration Accept, Service Accept or Service Reject marking it inactive, or a Modification Reject #43 (#608). It goes out after 2 s, doubled up to 64 s while the network keeps releasing it within 64 s of its establishment, and after any back-off timer. A session released with `ps-release` is not re-established |
| `ursp_os_id`, `ursp_os_app_id` | string | none | The OS Id / OS App Id the UE reports to URSP evaluation (the simulator detects no applications) |
| `location` | object | none | Where the UE is: `latitude_deg`, `longitude_deg` (required), `altitude_m`, `speed_m_s`, `heading_deg`. On a [satellite cell](#a-cell-on-a-satellite) the delay, the timing advance and the Doppler pre-compensation follow from it. The `location` command of `nr-cli` changes it. Unset: no pre-compensation, logged |
| `gnss_position_ecef_m` | `[f64; 3]` | none | The same as ECEF metres. Together with `location` it is refused |
| `ntn_uplink_carrier_hz` | f64 | 2e9 | **NTN.** Uplink carrier the Doppler pre-compensation is scaled by |

### Rel-17/18 Feature Configuration (UE)

These optional fields drive the Rel-17/18 features integrated end to end with
nextgcore. Each is inert unless set.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `redcap` | bool | false | **RedCap** (Rel-17). The UE sets up its connection as a RedCap UE and declares it in its capabilities, and the gNB tells the AMF with the NGAP RedCap Indication; the AMF caps UE-AMBR and the SMF reduces session-AMBR (nextgcore knobs `REDCAP_SESS_AMBR_DL_BPS` / `REDCAP_SESS_AMBR_UL_BPS`) |
| `snpn_config` | object | none | **SNPN** (TS 23.501 §5.30). Only a cell whose SIB1 has the UE's PLMN and NID is suitable; in another one the UE gets limited service. The gNB names the SNPN to the AMF (NID in the NGAP User Location Information); the UE sends a NID only with a 5G-GUTI that another SNPN assigned (TS 24.501 §8.2.6.36) |
| `snpn_config.nid` | string | - | Network Identifier (required inside the block, 11 hexadecimal digits), for example `"7AB01234567"`. The AMF accepts it only if it is in `AMF_SNPN_ALLOWED_NIDS` (or that variable is unset), otherwise rejects with 5GMM cause #75 |
| `mint_config` | object | none | **MINT** / disaster roaming (TS 23.761). Each subscription runs as its own UE instance: its own RLS identity, RRC connection, NAS and `uesimtun<N>` interface, so the gNB and core see one UE per SUPI (#419). The instances share a netns; use loose reverse-path filtering (`net.ipv4.conf.all.rp_filter=2`) when their addresses share a subnet |
| `mint_config.enabled` | bool | false | Run one UE instance per subscription |
| `mint_config.secondary_supis` | list of string | `[]` | Secondary SUPIs; each must be provisioned in the core |
| `mint_config.active_subscription` | u8 | 0 | The subscription an instance is; set by the UE per instance, leave 0 |
| `mint_config.simultaneous_registration` | bool | false | Run the secondary subscriptions' instances alongside the primary; without it only the primary registers |
| `mint_config.disaster_roaming` | bool | false | The secondary subscriptions register for disaster roaming services: 5GS registration type "disaster roaming initial registration" (TS 24.501 §5.5.1.2.1) |
| `mint_config.disaster_plmn` | `{mcc, mnc, long_mnc}` | none | The PLMN with disaster condition that the UE has determined. It goes into the Registration Request, except when it is the home PLMN and the UE sends its SUCI, or when the UE sends a 5G-GUTI of it (TS 24.501 §5.5.1.2.2) |
| `mint_config.dnn_subscription_map` | list of `{dnn, subscription_index}` | `[]` | Which subscription's instance establishes a DNN's PDU session |
| `uav_config` | object | none | **UAV** (TS 23.256). Registers an aerial UE and periodically sends a tracking report the AMF checks against its geofence |
| `uav_config.is_aerial_ue` | bool | false | Register as an aerial UE |
| `uav_config.uav_id` | string | none | CAA-level UAV ID |
| `uav_config.max_altitude_meters` | f64 | 120 | Reported altitude. Above the AMF ceiling (`AMF_UAV_GEOFENCE`, default 120 m) the AMF revokes authorization |
| `uav_config.remote_id_enabled` | bool | false | Put the UAV's Remote ID (its `uav_id`) in the tracking report. Off, the report carries the position alone and the AMF geofence still runs. Direct Remote ID broadcast (ASTM F3411 over PC5) is not implemented |
| `uav_config.uuaa_payload_hex` | string | none | Opaque UUAA payload for the service-level authentication procedure. UUAA-MM over NAS transport needs a UE built with `--features uuaa-mm` |
| `ranging_config` | object | none | Rel-18 ranging prototype. Needs `--features sidelink`. `enabled` (false), `method` (required: `Rtt`, `Rsrp`, `AoA`, `CarrierPhase` or `MultiRtt`), `max_distance_meters` (200), `interval_ms` (100), `own_position` (`[0, 0, 0]`), `anchors` (list of `{ue_id, position}`; without one nothing is measured) and `carrier_frequencies_mhz` (`[3500, 3600]`; carrier phase needs two different ones) |
| `prose_enabled` | bool | false | Run PC5 at all (needs `--features sidelink`) |
| `prose_config` | object | as described | PC5 parameters when `prose_enabled`: `local_l2_id` (1, 24 bits), `prose_app_code` (0x1000; both UEs need the same), `discovery_model` (`a` announces, `b` asks), `relay_service_code` (none: the UE is no relay), `ue_to_network_relay` (false: UE-to-UE) and `rx_interested_freqs` (`[1]`) |

> The nextgcore env knobs (`AMF_SNPN_ALLOWED_NIDS`, `AMF_UAV_GEOFENCE`,
> `REDCAP_SESS_AMBR_DL_BPS`/`_UL_BPS`) and the matching
> example configs are documented in nextgcore's `docker/rust/README.md` and in
> `config/features/`.

### 6G research flags (UE)

All default to `false`. The task also needs the matching cargo feature
(`nextgsim-she`, `nextgsim-nwdaf`, `nextgsim-isac`, `nextgsim-fl`,
`nextgsim-semantic`) in the `nr-ue` build. A flag that is on without it gives a
warning at the start that names the feature.

| Parameter | Description |
|-----------|-------------|
| `she_enabled` | Service Hosting Environment client |
| `ai_ml_enabled` | NWDAF reporter. It gets the RSRP of the serving cell from the RRC task at each cycle, and logs it: the first one at `info`, the others at `debug`. Nothing goes to an NWDAF |
| `isac_enabled` | ISAC sensor |
| `federated_learning_enabled` | Federated-learning participant; it trains only with the `fl` block of demo D445A |
| `semantic_comm_enabled` | Semantic codec |

---

## LTE eNB Configuration (`lte-enb`)

Example: `config/enb.yaml`. The eNB must be built on Linux with
`--features kernel-sctp`: S1-MME is kernel SCTP, and a build without the
feature exits with an error.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `enb_id` | u32 | Yes | - | eNB ID (decimal or `0x` hex), interpreted as `enb_id_type`'s bit width |
| `enb_id_type` | `macro` \| `home` \| `short_macro` \| `long_macro` | No | `macro` | Which `ENB-ID` alternative to send |
| `plmn` | object | Yes | - | PLMN of the Global eNB ID |
| `tac` | u16 | Yes | - | Primary TAC (used when `supported_tas` is empty) |
| `supported_tas` | list of `{tac, broadcast_plmns}` | No | `[{tac, [plmn]}]` | Explicit Supported TAs |
| `enb_name` | string | No | none | eNB name in S1 SETUP REQUEST |
| `paging_drx` | `v32` \| `v64` \| `v128` \| `v256` | No | `v128` | Default Paging DRX |
| `mme_configs` | list of `{address, port}` | Yes | - | MMEs (port 36412) |
| `s1ap_ip` | IP | Yes | - | Local S1-MME address |
| `gtp_ip` | IP | No | `s1ap_ip` | S1-U GTP-U address sent in INITIAL CONTEXT SETUP RESPONSE |
| `s1_setup_retry_secs` | u64 | No | 10 | Retry delay after an S1 Setup failure without Time To Wait, or a lost association |
| `s1_setup_response_timeout_ms` | u64 | No | 5000 | Wait for S1 SETUP RESPONSE/FAILURE |
| `inactivity_timer_secs` | u64 | No | none (off) | User-inactivity release: after this many seconds with no user data and no signalling for an RRC-connected UE with an S1 connection, send UE CONTEXT RELEASE REQUEST with cause user-inactivity (TS 36.413 §8.3.2). The MME's release command then releases RRC and the UE goes ECM-IDLE. 0 is refused |
| `radio` | object | No | as described | `link_ip` (127.0.0.1), `rls_port` (4997), `cell_id` (1), `freq_band` (7), `dl_bandwidth` (`n50`; `n6`, `n15`, `n25`, `n75`, `n100`), `q_rx_lev_min_dbm` (-140), `t300_ms` (1000), `si_broadcast_period_ms` (160) |
| `security` | object | No | as described | The allowed AS algorithms, the preferred one first: `integrity` (`[2, 1]`; 0 is refused) and `ciphering` (`[2, 1, 0]`) |

## LTE UE Configuration (`lte-ue`)

Example: `config/lte-ue.yaml`.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `plmn` | object | Yes | - | The PLMN NAS selected |
| `enb_search_list` | list of string | Yes | - | eNB RLS endpoints, `"ip"` or `"ip:port"` |
| `sti` | u64 | No | random | RLS sender identity |
| `position` | `[i32; 3]` | No | origin | Simulated position (signal level) |
| `subscriber` | object | No | none | USIM and attach parameters: `imsi`, `key` and `op` (required), `op_type` (`Opc`), `sqn` (0), `imei_sv`, `eea` and `eia` (`[0, 1, 2, 3]`), `apn` (none: the default APN of the subscription), `pdn_type` (`ipv4`, `ipv6`, `ipv4v6`), `request_type` (`initial`, or `handover` for a PDU session that the UE takes from 5GS to EPS), `pdu_session_id` (1 to 15, sent in the protocol configuration options; the UE then says that it supports the ePCO). After a handover, or the ESM cause #54, the next attach is an `initial` one. Without it the UE camps and never attaches |
| `tun` | object | No | none | `name` (default `lteuetun<EBI>`) and `configure_routing` (default `true`: the PDN connection's default route in a table of its own and a rule `from <PDN address>`, as the NR UE programs for a PDU session; removed on detach and stop). Absent, no TUN is created |

### Environment overrides (LTE containers)

`lte-enb` and `lte-ue` read `NEXTGSIM_*` variables after loading the file and
before validating it, so a bad value is refused like a bad file:

| Variable | Node | Overrides |
|---|---|---|
| `NEXTGSIM_ENB_MME_ADDR` | eNB | `mme_configs` (comma-separated `ip` or `ip:port`, port 36412 by default) |
| `NEXTGSIM_ENB_IP` | eNB | `s1ap_ip` and `radio.link_ip` |
| `NEXTGSIM_ENB_GTP_IP` | eNB | `gtp_ip` |
| `NEXTGSIM_ENB_ID` | eNB | `enb_id` (decimal or `0x` hex) |
| `NEXTGSIM_PLMN` | both | `plmn`, written `MCC-MNC` |
| `NEXTGSIM_TAC` | eNB | `tac` |
| `NEXTGSIM_ENB_INACTIVITY_TIMER_SECS` | eNB | `inactivity_timer_secs` (seconds; empty or `off` disables it) |
| `NEXTGSIM_UE_ENB_ADDR` | UE | `enb_search_list` |
| `NEXTGSIM_UE_IMSI` | UE | `subscriber.imsi` |
| `NEXTGSIM_UE_KEY` | UE | `subscriber.key`, 32 hex digits |
| `NEXTGSIM_UE_OPC` | UE | `subscriber.op`, 32 hex digits, with `op_type: Opc` |
| `NEXTGSIM_UE_APN` | UE | `subscriber.apn` |
| `NEXTGSIM_UE_REQUEST_TYPE` | UE | `subscriber.request_type`, `initial` or `handover` |
| `NEXTGSIM_UE_PDU_SESSION_ID` | UE | `subscriber.pdu_session_id` |
| `NEXTGSIM_UE_TUN_NAME` | UE | `tun.name` |

The subscriber variables need a `subscriber` section in the file. `nr-gnb` and `nr-ue` read no such
variables.

## Environment variables

Besides the ones above:

| Variable | Read by | Meaning |
|---|---|---|
| `RUST_LOG` | all | The log level, see the [nr-cli Reference](cli-reference.md#logging) |
| `LTE_UE_CONTROL_SOCKET` | `lte-ue` | The control socket, default `/run/nextgsim/lte-ue.sock` |
| `ORT_DYLIB_PATH` | builds with ONNX inference | The ONNX Runtime library to load |

The parts that call nextgcore's SBI (SEN2 and the demos) read these for an `https://` NRF. They have
the names that nextgcore's NFs use:

| Variable | Without it |
|---|---|
| `NEXTGCORE_NRF_TLS_CA` | `NEXTGCORE_SBI_TLS_CA`, then `/etc/nextgcore/tls/ca.crt` |
| `NEXTGCORE_NRF_TLS_CLIENT_CERT`, `NEXTGCORE_NRF_TLS_CLIENT_KEY` | `NEXTGCORE_SBI_TLS_CLIENT_CERT`, `NEXTGCORE_SBI_TLS_CLIENT_KEY`, then no client certificate |
| `NEXTGCORE_NRF_TLS_SERVER_NAME` | The host of the URI |

---

## Settings of the 6G prototypes and the demos

A demo runs only in a build with its cargo feature and with its block in the file. A key or mode that
the build does not know stops the start:

```yaml
demo:
  enabled: true
  d441a-congestion-loop:
    enabled: true
    mode: baseline
```

The blocks below belong to one demo each. Without the demo they are ignored. An unknown key in one of
them is refused in every build. The [demo pages](demos/index.md) say what each run needs.

### gNB

| Block | Demo | Keys (default) |
|---|---|---|
| `sen2` | none; D442A and D442S use it | The gNB as a Sensing Entity reporting to a SenF over SEN2 (#713). Absent by default. Read only by a gNB built with `6g` and `sbi-client`, with `isac_enabled: true`; another build reports the block once and ignores it. Keys: `nrf_uri` (required), `senf_uri` (unset: discovered at the NRF as nfType `SENF` offering `sen2`), `nf_instance_id` (the AF id registered at the NRF), `nf_address` (the IP address or FQDN in the AF's NRF profile; unset: the local address of the connection to the NRF), `sene_id` (required; names the gNB, never a UE), `position_enu_m` `[x, y, z]` and `sensing_range_m` (required), `model` (`sigma_range_m` 0.5, `sigma_az_deg` 0.3, `sigma_el_deg` 0.3, `sigma_doppler_mps` 0.2, `carrier_hz` 3.5e9, `pd` 0.98, `fa_rate` 0.02, `ghost_rate` 0, `ghost_extra_range_m` 5; rates per report period), `seed` (XORed with the NCI), `cca_key_file` and `cca_public_jwk_dir` (the AF's token-request key, as for `congestion_export`). `sene_id`, the position, the range and the sigmas must also be within what the SenF accepts (`sene_id` 1-64 of `[A-Za-z0-9._-]`, ±100 km, (0, 10 km], each sigma above 0). An invalid block or an unusable key file fails startup. The client sets up at the SenF's `/sen2/v0/setup` and posts one report per period to `/sen2/v0/reports` with an NRF token for SENF/`sen2`; each answer's `state` (ACTIVE or IDLE, where it only polls) and period rule, and its commands ride along. Detections are cut at 64, or the SenF's `maxDetections`, after a shuffle, so the cut drops at random; `sen2-status` counts it, and also the detections dropped for a range beyond `sensing_range_m` and the Dopplers left out for being beyond ±300 m/s (sen2/v0 §4.2). SEN2's routes and JSON are nextgcore's non-normative stand-in, as is the AF registration (deregistered at shutdown). With `--features demo-d442a-senf-tracking` and the `demo.d442a-senf-tracking` block on (#469), `position_enu_m` must equal the gNB's `sim_position` (the demo's ENU frame is the simulator's; startup refuses anything else), the scene is the UEs the gNB hears (an identity-free Echo per acknowledged heartbeat), and the demo's mode perturbs what is encoded (`biased` +2 m on each range, `overconfident` each sigma halved); the demo's runs use `ghost_rate: 0.05` and `ghost_extra_range_m: 4.0`. `link_consent: {default: false}` belongs to demo D442S (`--features demo-d442s-sense-to-connect`, #451): whether a UE's detections may be linked to it until `nr-cli <gnb> isac-consent <ue> on\|off` overrides it; without D442S active it is ignored with a WARN. `nr-cli <gnb> sen2-status` shows the client; `isac-config disable` stops reporting and `enable` sets up again |
| `n3_relay` | D443A | N3 runs behind an `nr-delay-relay` in the network namespace of the gNB. `bind_ip`: the loopback address that the gNB binds, port 2152, in place of `gtp_ip`, where the relay listens. `uplink`: the relay's listener for uplink G-PDUs. The addresses and TEIDs in NGAP stay the same. It needs `gtpu_echo_period_secs: 0` |
| `paging_grid` | D440A | Demo D440A (#462): the neighbouring gNBs' cells, with where each stands, that a paging recommendation is resolved against (kept apart from `handover_neighbours`, whose optional `position` is D441D's). Read only by a gNB built with `--features demo-d440a-ai-paging` with the `demo.d440a-ai-paging` block on; otherwise ignored. Its predictor modes (`last-served`; `ct`, a per-axis constant-velocity Kalman filter, a least-squares turn-rate fit on the filtered heading, and a constant-turn arc extrapolation (not a CT-state filter); `lsq`, least-squares constant velocity; `onnx`) need it non-empty and `nwdaf_enabled: true`, or startup fails: at UE CONTEXT RELEASE the NWDAF task predicts the UE's position 20 s ahead, takes the nearest cell of this gNB and the grid, and the Release Complete carries it in *Information on Recommended Cells and RAN Nodes for Paging* (TS 38.413 §9.3.1.100). `onnx` needs `d440b-model-verify` in mode `verify`. Mode `page-all` sends no IE. Validated in every build: an NCI over 36 bits, a `gnb_id_length` outside 22..32, a duplicate cell, this gNB's own cell or more than 256 entries fails startup. `config/demo-ai-paging/` is an example |
| `congestion_export` | D441A | `cell_capacity_mbps` and `nrf_uri` (both required with the demo), `queue_limit_bytes` (200000), `window_ms` (1000), `prediction_horizon_ms` (5000), `nwdaf_uri` (none: found at the NRF), `nf_instance_id`, `cca_key_file` (`/tmp/nextgsim-d441a-cca.key`, created when absent), `cca_public_jwk_dir` (none) |
| `nkef_live` | D447A, D447F | `supi`, `amf_sbi_uri` (none: nothing from the SBI, the NRF included), `nrf_uri`, `nrf_poll_secs` (5), `nf_types` (AMF, SMF, AUSF, UDM, PCF, NSSF, BSF), `budget_tokens` (400). For D447F: `history_max` (64), `history_subjects_max` (256), `congestion_debounce_windows` (2), `max_budget_tokens` (4096) and `consumers`, a list of `{name, class, sources}`: `class` is `internal` or `external`, `sources` are of `nrf-profiles`, `ran-load`, `network-changes` and `handover-boundary` |
| `agents` | D446A, D446B | A list. `id`, `kind` and `cell` are required. `kind`: `load-balancing` and `energy-saving` (D446A), `fair-share` and `premium-qos` (D446B). `priority` (8 for `load-balancing` and `fair-share`, else 5), `load_threshold_ues` (1), `grace_s` (20), `handback_hold_s` (60), `peers` (list of `{gnb_id, agent}`), `mar_bw_dl` (a bit rate such as `"1 Mbps"`, for D446B) |
| `policy_authorization` | D446B | All required: `pcf_uri`, `ue_ipv4`, `flow_description` (an IPFilterRule, downlink only), `notif_uri` (the gNB serves nothing there) |
| `agent_oauth` | D446C | `nrf_uri` (`https://`), `nrf_ca_cert` and `agents` are required. `nrf_server_name`, `cca_public_jwk_dir`, `discovery_timeout_s` (120), `trust_timeout_s` (120), `retry_interval_s` (3). An agent: `id`, `nf_instance_id`, `behaviour` (`client-credentials` or `forged-bearer`), and optionally `cca_key_file`, `client_cert`, `client_key` |

### UE

| Block | Demo | Keys (default) |
|---|---|---|
| `eec` | D443A | `ees`, `eec_id` and `eass` (list of EAS IDs) are required. `device` (none: by the routing table), `ue_id`, `ac_id` (`ac-d443a`), `req_comp` (100), `deadline_ms` (15), `job_port` (9471), `job_timeout_ms` (1000), `oauth2`, `ees_nf_instance_id` |
| `eec.oauth2` | D443A | `nrf`, `nf_instance_id` and `cca_key_file` are required. `public_jwk_dir`, `register` (false) |
| `eec.cascade` | D443A | `small_sha256` and `tau_percent` are required. `deadline_ms` (25), `infer_port` (9474), `answer_timeout_ms` (1000) |
| `eec.notify` | D443B | `listen` and `ees_sources` are required. `advertise` (`listen`), `token_file`, `liveness_s` (10) |
| `eec.act1` | D443B | `ac_id` and `eas_id` are required. `req_comp` (100), `wait_ms` (15000), `bodies_dir` |
| `fl` | D445A, D445D | `server` and `member` (from 1) are required. `device`, `seed` (480), `clients` (3), `samples` (240), `autostart` (true), `idle_timeout_s` (600), `leak_raw` (false, for a test build), and for D445D `hold_submit_round` and `hold_timeout_s` (75) |
| `semantic_stream` | D444A | `sink` is required. `device`, `psi` (1), `rate_hz` (50), `epoch_datagrams` (500), `seed` (444), `follow_session_ambr` (true) |

### Files of the demo programs

| Program | Keys (default) |
|---|---|
| `nr-fl-server` (D445A) | `listen` (127.0.0.1:7480), `t8_listen` (127.0.0.1:7481), `t8_notify_base` (`http://` and `t8_listen`), `seed` (480), `members` (3, or 5 in `poisoned-ue`), `rounds` (10), `samples` (240), `held_out_per_client` (200), `rules` (`fedavg`, `median`, `trimmed-mean`, `krum`; `[fedavg]`, or all four in `poisoned-ue`), `krum_f` (1), `trim_ratio` (0.4), `round_deadline_ms` (30000), `round_interval_ms` (0), `join_timeout_s` (300), `holds` (list of `{before_round, until, timeout_s}`, `until` is `member-excluded` or `members-full`), `max_connections` (16), `max_update_norm` (1000) |
| `nr-fl-server`, block `nef` | `api_root` is required. `scs_as_id` (`fl-af`), `ueid_path` (`/3gpp-ueid/v1/retrieve`), `ueid_scope` (`nnef-ueid`), `monitoring_scope` (`nnef-eventexposure`), `timeout_ms` (5000), and `oauth2` with the keys of `eec.oauth2` |
| `nr-she-eas` (D443A) | `eas_id`, `max_resp_time_ms`, `avl_comp` and `ees.api_root` are required. `address` (127.0.0.1), `bind_address` (`address`), `stamp_port` (862), `job_port` (9471), `infer_port` (9474), `ac_ids`, `check_interval_s` (5), `ees.nf_instance_id`, and `ees.oauth2` with the keys of `eec.oauth2` |
| `semantic-sink` (D444A) | `listen` (127.0.0.1:5444), `seed` (444), `rate_hz` (50), `epoch_datagrams` (500) |

---

## Command-line options

The flags of every binary are listed in the [nr-cli Reference](cli-reference.md#binaries-and-flags).

---

## Troubleshooting

1. **The file is refused.** The error names the key and line. The usual causes
   are a quoted `nci`, hex-string keys, an `imsi-...` string for `supi`, a
   missing `long_mnc`, or other spellings of the enum values (`IPv4`, `OPC`).
2. **PLMN mismatch.** `plmn` (gNB) must match the core. A UE with another
   `hplmn` registers as a roaming UE, so the core needs a roaming agreement.
3. **NSSAI mismatch.** The UE's `configured_nssai` must include a slice the gNB's
   `nssai` supports.
4. **Authentication failure.** `key`, `op` and `op_type` must match the
   subscriber in the core's database.
5. **No NG Setup against a real AMF.** The default `sctp_backend: userspace` is
   SCTP over UDP. Build with `--features kernel-sctp` and set
   `sctp_backend: kernel`.
6. **gNB not found.** `gnb_search_list` must contain the gNB's `link_ip`.
7. **A paired setting differs.** `as_security_enabled`, `dl_arfcn`
   and `paging_default_cycle_frames` must agree between gNB and UE.

Enable debug logging with `RUST_LOG`:

```bash
RUST_LOG=debug nr-ue -c config/ue.yaml
RUST_LOG=nextgsim_nas=trace nr-ue -c config/ue.yaml
```
