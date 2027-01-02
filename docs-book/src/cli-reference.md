# nr-cli Reference

This page covers the command-line binaries and `nr-cli`, the control tool for
running gNB and UE instances. Flags are taken from each binary's clap `Args`
struct; `nr-cli` commands from the gNB and UE command parsers.

## Binaries and flags

`cargo build --release` produces these binaries:

| Binary | Crate | Description |
|--------|-------|-------------|
| `nr-gnb` | `nextgsim-gnb` | 5G gNodeB simulator |
| `nr-ue` | `nextgsim-ue` | 5G UE simulator |
| `nr-cli` | `nextgsim-cli` | Control interface for running `nr-gnb` / `nr-ue` instances |
| `lte-enb` | `nextgsim-enb` | LTE eNB simulator (needs `--features kernel-sctp` on Linux to do anything) |
| `lte-ue` | `nextgsim-lte-ue` | LTE UE simulator |
| `nr-delay-relay` | `nextgsim-delay-relay` | Relay that delays UDP and TCP, for the demos |

---

## nr-gnb

Connects to one or more AMFs and serves UEs over RLS.

```bash
nr-gnb [OPTIONS] --config <FILE>
```

| Option | Description |
|--------|-------------|
| `-c, --config <FILE>` | gNB configuration file (required) |
| `-l, --disable-cmd` | Do not open the `nr-cli` command interface |
| `-h, --help` | Print help |
| `-V, --version` | Print version |

```bash
nr-gnb -c config/gnb.yaml
nr-gnb -c config/gnb.yaml --disable-cmd
RUST_LOG=debug nr-gnb -c config/gnb.yaml
```

---

## nr-ue

Finds a gNB over RLS, registers, and establishes the configured PDU sessions.
It creates a TUN interface per PDU session, so it needs `CAP_NET_ADMIN`.

```bash
nr-ue [OPTIONS] --config <FILE>
```

| Option | Description |
|--------|-------------|
| `-c, --config <FILE>` | UE configuration file (required) |
| `-i, --imsi <IMSI>` | Use this IMSI instead of the config's: 15 digits, optionally prefixed `imsi-` |
| `-n, --num-of-UE <NUM>` | Run NUM UEs (1..512, default 1), the IMSI incremented for each |
| `-t, --tempo <TEMPO>` | Delay in ms between UE starts (default 0) |
| `-l, --disable-cmd` | Do not open the `nr-cli` command interface |
| `-r, --no-routing-config` | Do not program the default route and source rule of each PDU session's TUN interface. Without them, where reverse-path filtering (`rp_filter`) is on, the kernel drops the session's downlink from an address the namespace has no other route to (loose mode), and also from an address whose route back leaves through another interface, such as a pod's `eth0` (strict mode) |
| `-h, --help` | Print help |
| `-V, --version` | Print version |

```bash
nr-ue -c config/ue.yaml
nr-ue -c config/ue.yaml -i imsi-999700000000099
nr-ue -c config/ue.yaml -n 10 -t 100
RUST_LOG=nextgsim_nas=trace nr-ue -c config/ue.yaml
```

With `-n 5` and a config SUPI of `999700000000001` the UEs are
`999700000000001` .. `999700000000005`, registered with `nr-cli` as `ue0` ..
`ue4`.

---

## lte-enb and lte-ue

```bash
lte-enb --config <FILE>
lte-ue  --config <FILE>
```

Each takes `-c, --config <FILE>` (plus `-h` and `-V`); `lte-ue` also has the
subcommands below. Their configuration,
and the `NEXTGSIM_*` environment overrides they read, are in
[configuration.md](configuration.md#lte-enb-configuration-lte-enb). Neither
registers with `nr-cli`.

The `lte-ue` container image also ships `lte-ue-ping-check <target> [count]`,
which waits for the default bearer's PDN address and asserts a 0%-loss ping
(exit 0 pass, 1 no bearer, 2 loss).

`lte-ue detach [--switch-off] [--timeout SECS]` (in the image also as
`lte-ue-detach`) asks the running UE to detach (TS 24.301 §5.5.2.2) through its
control socket (`LTE_UE_CONTROL_SOCKET`, default `/run/nextgsim/lte-ue.sock`):
an integrity-protected DETACH REQUEST, "EPS detach", with the switch-off bit as
asked. `--timeout` is 60 by default, and `--socket PATH` names another socket; the same goes for the
commands below. It exits 0 once the UE is EMM-DEREGISTERED (after DETACH ACCEPT, or at
once for switch-off), 1 otherwise. The detached UE does not attach again, and
its TUN interface goes down.

`lte-ue bearer-modify <EBI> <GBR_KBPS>` asks the network for another bit rate of a dedicated EPS bearer
(TS 24.301 §6.5.4), as GBR and MBR in both directions. `lte-ue bearer-release <EBI>` asks for the release
of one. Both exit 0 once the network has done it, 1 when it refuses or does not answer.

---

## Demo programs

`nr-delay-relay` relays each route with a delay in both directions:

| Option | Description |
|--------|-------------|
| `--route <ROUTE>` | Required, repeatable: `name=..,proto=udp\|tcp,listen=IP:port,target=IP:port,delay_ms=F`, and optionally `jitter_ms` (0), `max_flows` (64), `queue_packets` (4096), `queue_bytes` (4194304) |
| `--control <IP:port>` | A loopback address for `nr-delay-relay ctl` |
| `--src-map <MODE>` | `off` (default), or `loopback24`: the target sees client a.b.c.d as 127.b.c.d (Linux only) |
| `--seed <N>` | Seed of the jitter (default: from the clock) |
| `--stats-interval-s <N>` | Seconds between two statistics lines (default 30); 0 for none |

`nr-delay-relay ctl --control <IP:port> [--timeout-ms 2000] <COMMAND>` changes a running relay: `set
<name> delay_ms=F [jitter_ms=F]`, where `name` may be `*` or end in `*`, or `stats [<name>]`.

The others need a cargo feature of their demo and take `-c, --config <FILE>`:

| Program | Further options |
|---------|-----------------|
| `nr-fl-server` | `--no-t8` and `--freeze-global`, in a test build only |
| `nr-she-eas` | `--load <AVLCOMP>` (applied on SIGUSR1) with `--load-after <S>` and `--no-kpi-patch`; `--load-file <PATH>` with `--refresh-s <S>` (5); `--load-in <PATH>`; `--kpi-log-s <S>` (5); `--infer <SHA256>` |
| `semantic-sink` | none |

---

## nr-cli

`nr-cli` connects to running `nr-gnb` / `nr-ue` instances on the same host.
Each instance registers its node names in `/tmp/nextgsim.proc-table/`; `nr-cli`
reads that directory and talks to the node's command port over UDP on
127.0.0.1. Entries written by a different nextgsim version are skipped.

```bash
nr-cli [OPTIONS] [NODE]
```

| Argument / option | Description |
|-------------------|-------------|
| `NODE` | Node to connect to: `gnb` for a gNB, `ue0`, `ue1`, ... for UEs |
| `-d, --dump` | List the running nodes and exit |
| `-e, --exec <COMMAND>` | Run one command and exit (non-zero exit code on a command error) |
| `-h, --help` | Print help |
| `-V, --version` | Print version |

With a node and no `--exec`, `nr-cli` opens an interactive prompt; `help` lists
commands and `exit` / `quit` leaves. The interactive help also lists some 6G
commands (`nwdaf-query`, `she-offload`, ...) that the node parsers do not accept;
they return `Unknown command`.

```bash
nr-cli --dump
nr-cli ue0 -e status
nr-cli gnb                # interactive
```

The `nr-ue` image includes `nr-cli` when `binaries/nr-cli` is present at build
time; otherwise copy it into the container and run it there (nextgcore's
`docker/rust/ue-flow-check.sh` does exactly this). The image also ships
`nr-ue-deregister [NODE] [normal|switch-off|disable-5g|remove-sim]`, which runs `deregister` and waits
until the UE is RM-DEREGISTERED (exit 0), the 5G counterpart of `lte-ue-detach`.

### UE commands

| Command | Description |
|---------|-------------|
| `info` | UE information (SUPI, sessions, pending procedures) as YAML |
| `status` | RM, CM and MM state and the PDU sessions, as YAML. With SMS on also `sms: allowed` or `sms: not allowed`. With IMS on also `ims-voice: supported` or `ims-voice: not supported`, as the last REGISTRATION ACCEPT says, and `p-cscf`: for each IP session its `psi` and the `addresses` from the network, `[]` if it sent none. Of each IP version the first three are kept |
| `ps-list` | Same as `status` |
| `timers` | Running NAS session-management timers |
| `warnings` | The last 50 public warning messages (ETWS and CMAS) received, as YAML: `kind`, `message-identifier`, `serial-number`, and the `text` |
| `deregister [normal\|switch-off\|disable-5g\|remove-sim]` | UE-originated de-registration. `normal` (the default) waits for DEREGISTRATION ACCEPT; `switch-off` (also `--switch-off`, `-s`) does not. `disable-5g` is a normal one that ends in 5GMM-NULL (`enable-5gs` leaves it); `remove-sim` is a "switch off" one that drops the USIM's 5G-GUTI, keys and stored state. Both also work when not registered, applied locally with nothing sent |
| `ps-establish [--type\|-t <type>] [--apn\|-a <apn>] [--sst\|-s <sst> [--sd <sd>]]` | Establish a PDU session. The type is `IPv4` (the default), `IPv6`, `IPv4v6`, `Unstructured` or `Ethernet`; the SD has 6 hex digits. Without an APN or a slice, those of the first configured session. `--dnn` or `-n` works as `--apn`, and the type also without `--type`, as in UERANSIM. A value or option that the command cannot use is refused |
| `ps-release <psi>` | Release the PDU session with this PSI (1..15) |
| `ps-release-all` | Release every PDU session |
| `emergency-register` | Emergency registration (only from DEREGISTERED) |
| `enable-5gs` | Enable 5GS services again after `deregister switch-off` (only from 5GMM-NULL); the UE then registers on its cell |
| `location` | Where the UE is on the globe, as YAML. On a satellite cell also the timing advance and the Doppler pre-compensation it applies |
| `location <latitude> <longitude> [altitude_m] [speed_m_s] [heading_deg]` | Move the UE there. Without an altitude it stays at the one it has; without a speed it stands still |
| `sms-send --to <number> [--report] [--force] --text <text>` | Send a [short message](#short-messages) |
| `sms-list` | The short messages sent and received |
| `sms-clear` | Delete the received ones. If one was refused for want of memory, the network is told that there is some again |
| `usim-auth <RAND> <AUTN>` | The [answer of the USIM](#challenges-for-the-usim) to a challenge of the IMS |

#### Challenges for the USIM

`usim-auth <RAND> <AUTN>`, with 32 hex digits each, is for a SIP client that registers in the IMS
and has no key of its own (TS 33.203 §6.1). It needs `ims.enabled: true` in the
[UE configuration](configuration.md). The answer is one line of JSON, with the octets in hex:

- `{"result":"success","res":"...","ck":"...","ik":"..."}`
- `{"result":"synchronisation-failure","auts":"..."}`: the sequence number is too old, or too far
  ahead. The home network finds the one of the USIM in the AUTS.
- `{"result":"mac-failure"}`: the challenge is not from the home network.

The USIM has one sequence number for the registration in 5GS and for the IMS, and keeps it in the
state file. So each challenge is good once, and a client has to keep the answer as long as it uses
the challenge. Whoever can use nr-cli gets RES and keys: this is for a laboratory. They are in the
answer alone, never in the log.

#### Short messages

They need `sms.enabled: true` in the [UE configuration](configuration.md). Each answer is one line
of JSON. Line breaks, control characters and characters that change the direction of the text are
escaped in it (`\n`, `\u001b`). The log of the UE has neither texts nor numbers.

`sms-send` takes the rest of the line after `--text` as the text, with its spaces and line breaks. A
file goes with `--text "$(cat FILE)"`. `--report` asks for a status report. A text that is too long
for one message is sent in parts; the whole command has 8192 octets at most. The command fails when
the network has not allowed SMS; `--force` sends the message all the same. The answer has the number
of the message and of its parts: `{"id":1,"parts":1}`. It does not wait for the network.

`sms-list` answers with these fields:

- `allowed`: whether the UE is registered with "SMS over NAS allowed".
- `sent`: for each message `id`, `to`, `text`, `parts`, `state`, `reason` and `report`.
  - `state`: `sending`, `accepted` (the service centre has it) or `failed`.
  - `reason`: why it failed, as `rp-cause 21`, `cp-cause 97`, `5gmm-cause 90`, `timeout`,
    `no connection`, or `not allowed` if the network took SMS away before the message went out;
    else `null`.
  - `report`: `null` if none was asked for, else `waiting`, `delivered`, `trying`, or `failed 46`
    with the TP-Status in hex.
- `received`: for each message `id`, `from`, `text` (`null` if it is no text), `time` at the service
  centre, `parts`, and `times`, which is more than 1 if the same message came again.
- `incomplete`: long messages of which a part has not come, with `from`, `parts` and the numbers in
  `missing`.
- `omitted`: how many sent messages the UE does not remember any more. It keeps the last 1000.

### gNB commands

| Command | Description |
|---------|-------------|
| `info` | gNB configuration as YAML |
| `status` | gNB runtime status as YAML. `user-plane-drops` counts the user data packets the gNB dropped, by direction, because its next task's queue was full. `signalling-backlogs` counts how often signalling had to wait for a task whose queue stayed full; none of it is dropped |
| `amf-list` | The AMFs with an NG interface: the ID for other commands, and the name |
| `ue-list` | UEs served by this gNB |
| `ue-info <ue-id>` | One UE's details |
| `ue-release <ue-id>` | Release one UE's context |
| `counter-check <ue-id>` | Compare the COUNTs of a UE's DRBs with those of the UE (TS 38.331 §5.3.6). The gNB log has the result, with a warning for each DRB that differs. TS 33.501 §6.13 calls the check superfluous for DRBs with integrity protection, and leaves it to the visited network at which COUNT values it runs; here it runs by this command only. Needs a build with `drb-pdcp` and `as_security_enabled: true` |
| `ue-suspend <ue-id> [t380-minutes]` | Move a UE to RRC_INACTIVE, optionally with a periodic RNAU timer. A UE without SRB2 and a DRB, so without a PDU session, is released instead (TS 38.331 §5.3.8.1) |
| `ran-config-update [amf-id]` | Send a RAN Configuration Update (TS 38.413 §8.7.2) to this AMF, or to all |
| `xn-path-switch <ue-id> <source-amf-ue-ngap-id>` | Send a Path Switch Request for a UE, as after an Xn handover |
| `ng-removal <amf-id>` | Ask an AMF to remove the NG interface (TS 38.413 §8.7.9). When it agrees, the gNB releases the UEs of this AMF, closes the associations and does not connect again before a restart. When it refuses, the interface stays and the gNB log has the cause |
| `satellite` | Whether the cell is on a satellite and, if so, its type, place, K_offset, the one-way delay to a UE below it, and the packets dropped because too many were on the way, as YAML |
| `satellite on [leo\|meo\|geo\|haps]`, `satellite off` | Put the cell on a satellite, or back on the ground at the place it had there. UEs stay connected |
| `location` | Where the gNB (the satellite) is on the globe, as YAML |
| `location <latitude> <longitude> [altitude_m] [speed_m_s] [heading_deg]` | Move it there. Without an altitude it stays at the one it has; without a speed it stands still |
| `up-setup-fail <psi>` | Test fault: fail the next resource setup of a PDU session with ID `psi` once, as radio resources not available, for whichever UE's setup of that PSI comes first. It names no UE, so it is exact only when one UE is served. Refused unless the config sets `test_faults: true` |

The demo builds have further commands, such as `sen2-status`, `agent-audit` and `fl-train`; the
[demo pages](demos/index.md) list them.

```bash
nr-cli ue0 -e "ps-establish --type IPv4 --apn internet --sst 1"
nr-cli ue0 -e "ps-release 1"
nr-cli ue0 -e "deregister switch-off"
nr-cli ue0 -e "sms-send --to +15550100002 --report --text Hello, how are you?"
nr-cli gnb -e ue-list
nr-cli gnb -e "ue-suspend 1 5"
nr-cli gnb -e "satellite on leo"
nr-cli gnb -e "location 48.14 11.58 600000 7000 90"
nr-cli ue0 -e "location 52.52 13.40"
```

---

> **Scope note:** these commands drive the simulator's own UE and gNB processes. Their behaviour is checked by the project's tests and the matched-simulator E2E runs, not by a third party.

## Logging

All binaries log through `tracing`; set the level with `RUST_LOG`.

```bash
RUST_LOG=debug nr-ue -c config/ue.yaml
RUST_LOG=nextgsim_nas=trace,nextgsim_rrc=debug nr-ue -c config/ue.yaml
RUST_LOG=info,nextgsim_gnb=debug,nextgsim_ngap=debug nr-gnb -c config/gnb.yaml
```

---

## Quick start

1. Start a core. The nextgcore Docker stack (`../nextgcore/docker/rust`) is the
   matched peer; with any other AMF use `sctp_backend: kernel` and a
   `kernel-sctp` build.
2. Start the gNB and wait for the NG Setup Response in its log:
   `nr-gnb -c config/gnb.yaml`
3. Start the UE: `sudo nr-ue -c config/ue.yaml`. It searches for the gNB, sets
   up RRC, registers and establishes the configured PDU sessions.
4. Check it: `nr-cli ue0 -e status`.
5. Send traffic through the session: `ping -I uesimtun0 <address>`.

## Troubleshooting

### gNB does not connect to the AMF

1. Check the AMF address and port in `amf_configs`.
2. Check the SCTP backend: `userspace` only talks to nextgcore's userspace backend.
3. Check the PLMN matches the AMF's.
4. `RUST_LOG=nextgsim_sctp=debug,nextgsim_ngap=debug`.

### UE does not find the gNB

1. `gnb_search_list` must contain the gNB's `link_ip`.
2. `RUST_LOG=nextgsim_rls=debug`.

### Registration fails

1. The UE's `hplmn` must match the gNB's `plmn`.
2. `key`, `op` and `op_type` must match the subscriber in the core.
3. `RUST_LOG=nextgsim_nas=trace`.

### PDU session fails

1. The session's S-NSSAI and DNN must be configured in the core.
2. `RUST_LOG=nextgsim_ue=debug`.
