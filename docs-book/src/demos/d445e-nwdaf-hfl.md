# D445E: horizontal federated learning among NWDAFs

Demo key `d445e-nwdaf-hfl`, ticket
[nextgsim#482](https://github.com/NextgCoreLab/nextgsim/issues/482), program
anchor [nextgsim#458](https://github.com/NextgCoreLab/nextgsim/issues/458).
All the code is in nextgcore's nwdafd; no nextgsim crate runs in it.

> **Status:** built, and not yet run on a cluster. The numbers below come from
> nwdafd and nrfd run as local processes with the overlay's configuration, and
> from unit tests.

## Purpose

To show TS 23.288 §6.2C.2 between real NWDAF instances. An FL server NWDAF finds
two FL client NWDAFs at the NRF, each client trains on its own data, and only
model weights and sample counts travel. The server averages them round by round
and provisions the result to the NWDAF that asked for a model.

- **Success signal:** nine rounds with both clients, a stop on the target
  accuracy, and one sha256 and one score, equal to the bit, at the server and at
  the consumer.
- **Not the point:** that federation makes a better model in general. The test
  data favour it by construction; see
  [Read this before the numbers](#read-this-before-the-numbers).

## How it works

```mermaid
sequenceDiagram
  participant C as nwdaf-hfl-consumer (AnLF)
  participant NRF as nrfd
  participant S as nwdaf-fl-server (MTLF)
  participant A as nwdaf-fl-c1 (600 samples)
  participant B as nwdaf-fl-c2 (200 samples)
  C->>NRF: discover an NWDAF with flCapabilityType FL_SERVER for NF_LOAD
  C->>S: Nnwdaf_MLModelProvision_Subscribe (ONE_TIME, ACCURACY)
  S-->>C: 201
  S->>NRF: discover the FL_CLIENTs for NF_LOAD
  S->>A: Nnwdaf_MLModelTraining_Subscribe (round 1, the global model)
  S->>B: the same
  loop rounds 1 to K
    A-->>S: Notify (its model, 600)
    B-->>S: Notify (its model, 200)
    S->>S: average, weighted by sample count
    S->>A: update (round k+1, the new global model)
    S->>B: the same
  end
  Note over S: accuracy >= 73: stop
  S->>A: Unsubscribe (FL_FINISHED)
  S->>B: Unsubscribe (FL_FINISHED)
  S-->>C: Nnwdaf_MLModelProvision_Notify (the model's URL)
  C->>S: GET the model, check its sha256, score it
```

- **Data.** Two synthetic NF-load series, each with its own level, dynamics and
  noise, one per client. They depend on the seed (482) and nothing else.
- **Model.** A linear predictor of the next sample from the last five. A round is
  five gradient steps from the global model.
- **Accuracy.** `(1 - MSE / variance) * 100` on 600 held-out samples, half from
  each series. The clients never train on them.
- **Tokens.** The four NWDAFs refuse a request with no access token. Each signs
  its token requests with a key made in its own pod; the scenario copies the
  public halves into the NRF's trust store.

### Modes and variants

| Arm | How to select it | What happens |
|---|---|---|
| `federated` | mode | The run above |
| `local-only` | mode | No run. The server holds the consumer's provision and the consumer is notified of nothing. Each client still logs the score of a model of its own data |
| `off` | mode | No FL line, and no FL capability at the NRF |
| `delay-notified` | `federated` with `DEMO_VARIANT` | Client 2 takes 13 s in round 3, past the 10 s maximum response time. It sends a Delay Event Notification, the server waits, and the result is the same to the bit |
| `delay-silent` | the same | Client 2 says nothing for 20 s. The server averages client 1 alone in round 3, then both again. It needs one round more |
| `c2-no-fl` | the same | The negative control: client 2 has no FL capability. The server finds one client, needs two, and gives up after about 150 s without training |

## Components

| Component | Where | Role in this demo | Gate |
|---|---|---|---|
| FL server | nextgcore `nextgcore-nwdafd` (`fl/server.rs`) | Discovery, the rounds, the weighted mean, the termination | feature `hfl`; `nwdaf.fl.capability: server` |
| FL client | `fl/client.rs` | Produces `Nnwdaf_MLModelTraining`, trains, sends the Delay Event | feature `hfl`; `nwdaf.fl.capability: client` |
| Data, trainer, scoring | `fl/demo/` | The seeded series, the training step, the baselines and the scorecard | feature `demo-d445e-nwdaf-hfl`; `nwdaf.hfl_data` |
| Consumer | `fl/demo/consumer.rs` | Finds the server, subscribes, verifies and scores the model. It does not load it | the same feature; `nwdaf.hfl_consumer` |
| NRF | `nextgcore-nrfd` | Registration and discovery by FL capability, access tokens | base |
| Kubernetes overlay | `deploy/eks/overlays/demo-d445e-nwdaf-hfl/` | The four NWDAFs over the demo base, and `scenario.sh` | demo harness |
| Log check | `docker/rust/configs/demo-d445e/chain.py` | Asserts each arm's chain; `golden-digest` pins the run | demo harness |

All of it is off by default and also needs the `demo:` block:

```yaml
demo:
  enabled: true
  d445e-nwdaf-hfl:
    enabled: true
    mode: federated      # or local-only
```

### Interfaces and procedures

| Interface | Procedure or service operation | 3GPP reference |
|---|---|---|
| Nnrf | NFRegister with `flCapabilityType`; NFDiscover by analytics ID and FL capability | TS 23.288 §6.2C.2.1 |
| Nnwdaf (consumer to server) | Nnwdaf_MLModelProvision_Subscribe and _Notify | TS 23.288 §6.2C.2.2; TS 29.520 §4.5.2.2.2, §4.5.2.4 |
| Nnwdaf (server to client) | Nnwdaf_MLModelTraining Subscribe, update, Notify, Unsubscribe | TS 23.288 §6.2C.2.2; TS 29.520 §4.6 |
| Nnwdaf (client to server) | Delay Event Notification | TS 23.288 §6.2C.2.2 step 4 |

**Not from 3GPP:** the data, the model, the training step, the accuracy metric,
the target and the format of the weights.

## How to run it

### On Kubernetes

From nextgcore, with an nwdaf image built for this overlay
(`DEMO_OVERLAY=demo-d445e-nwdaf-hfl` adds the cargo feature):

```bash
k8s/demo-check.sh d445e-nwdaf-hfl federated
k8s/demo-check.sh d445e-nwdaf-hfl local-only
k8s/demo-check.sh d445e-nwdaf-hfl off
DEMO_VARIANT=delay-notified k8s/demo-check.sh d445e-nwdaf-hfl federated   # or delay-silent, c2-no-fl
```

The overlay is the same on EKS, kind and OpenShift (`PLATFORM=eks|kind|openshift`).
It adds ClusterIP Services only, and needs no privilege, host path or node change.

### Without a cluster

```bash
deploy/eks/overlays/demo-d445e-nwdaf-hfl/test-scenario.sh   # the scenario against a stub kubectl
cd src && cargo build -p nextgcore-nrfd
cargo test -p nextgcore-nwdafd --features demo-d445e-nwdaf-hfl
```

`tests/d445e_hfl_chain.rs` in the last command starts a real nrfd and four
nwdafd, with access tokens required.

## Results

### Read this before the numbers

- **The held-out data favour federation by construction.** They are half client
  1's series and half client 2's. A model of one series meets data it has never
  seen in the other half, so a model that has learnt from both starts ahead.
- **Each client's own model wins on its own data.** Tested on client 1's series
  alone, client 1's own model has the lower error, and the same holds for client
  2. A client that only ever needs to predict its own load gains nothing here.
- **The stop is judged on the data that are reported.** The server ends the run
  when the accuracy on these same held-out samples reaches the target, so the
  final accuracy is not an independent measurement.
- **"All the data together" is the simulator's reference.** No NWDAF in a real
  deployment could compute it, because the clients never share their samples.

### The seeded run

Seed 482, target 73, mean squared error (lower is better):

| Model | Both series (held out) | Client 1's series | Client 2's series |
|---|---|---|---|
| Federated, 9 rounds | 0.003320 | 0.003773 | 0.002868 |
| Client 1's own | 0.005122 | **0.003271** | |
| Client 2's own | 0.003663 | | **0.002318** |
| All the data together | 0.003082 | | |

The run is deterministic: the final weights' digest, `009cc61f734a7715`, was the
same on arm64 and x86_64. With `delay-silent` the server needs 10 rounds and the
weights differ, at the same error to six decimals.

### Other seeds

One seed proves little, so a unit test runs the training for 41 seeds (0 to 39,
and 482):

| | After 9 rounds | After 50 rounds |
|---|---|---|
| Lower error than both clients' own models | 39 of 41 | 41 of 41 |
| At most 1.2 times the error of all the data together | 41 of 41 | 41 of 41 |

These are errors on the same kind of mixed held-out data, so the first point above
applies to them too.

### The log chain, `federated`

From nwdafd and nrfd as local processes on 2026-12-23, driven by the overlay's
`scenario.sh`, cut to one line per step:

```text
consumer  hfl consumer discovery FL_SERVER found=d445e000-0482-4000-8000-00000000f001
server    hfl run start sub=... event=NF_LOAD target_accuracy=73 suppFeats=9
server    hfl discovery flCapabilityType=FL_CLIENT found=2 [...]
server    hfl training subscribe client=...c001 round=1 maxResTime=10
client 1  hfl local trained sub=... round=1 samples=600 loss=...
server    hfl round=1 clients=2 aggregated weights=600,200 acc=61.1480
server    MLModelProvision: provision held sub=... (fl run in progress)
server    hfl round=9 clients=2 aggregated weights=600,200 acc=73.0112
server    hfl stop reason=target-accuracy round=9 acc=73.0112>=73
server    hfl unsubscribe client=...c001 termCause=FL_FINISHED status=204
server    MLModelProvision: model v2 published sha256=6cc4ebd5...
consumer  hfl consumer verified sha256=6cc4ebd5... mse=0.003320 mse_bits=0x3f6b338ccc187d92
server    hfl scorecard fed_mse=0.003320 fed_mse_bits=0x3f6b338ccc187d92 pooled=0.003082 digest=009cc61f734a7715
client 1  hfl own_regime local_only_mse=0.003271 fed_mse=0.003773 shard=1
```

All six arms passed their check in that setting. **No arm has run on a cluster
yet**, on EKS, kind or OpenShift; there, the renders and the offline test are what
has been checked.

## Honesty labels and limitations

- The data are synthetic and seeded. No real NF load is involved.
- The model is linear, with six parameters. It shows the procedure, not what
  federated learning can do for a large model.
- Two clients, one FL server, one PLMN. Vertical FL and roaming are out of scope.
- Weights are sent as they are. There is no secure aggregation or differential
  privacy, and model weights can reveal something about the data behind them.
- The consumer scores the model and does not use it for its own analytics.
- nwdafd's MLModelProvision producer does not enforce the `ONE_TIME` the consumer
  asks for. The consumer enforces it, by giving up its callback token once it has
  a verified model.
- There is no compose stack for this demo.

## References

### 3GPP specifications

- TS 23.288 §6.2C.2.1 (FL server and client discovery), §6.2C.2.2 (the training
  procedure; NOTE 4 on termination)
- TS 29.520 §4.5 (Nnwdaf_MLModelProvision), §4.6 (Nnwdaf_MLModelTraining)
- TS 33.501 §13.4.1 (access tokens), §13.3.8 (client credentials assertions)

### Tickets and pull requests

- [nextgsim#482](https://github.com/NextgCoreLab/nextgsim/issues/482), the ticket
- [nextgcore#2564](https://github.com/NextgCoreLab/nextgcore/pull/2564), the weighted average
- [nextgcore#2568](https://github.com/NextgCoreLab/nextgcore/pull/2568), the configuration and NF profile
- [nextgcore#2574](https://github.com/NextgCoreLab/nextgcore/pull/2574), the FL client
- [nextgcore#2599](https://github.com/NextgCoreLab/nextgcore/pull/2599), the FL server
- [nextgcore#2606](https://github.com/NextgCoreLab/nextgcore/pull/2606), the data, trainer and scoring
- [nextgcore#2610](https://github.com/NextgCoreLab/nextgcore/pull/2610), the consumer
- [nextgcore#2615](https://github.com/NextgCoreLab/nextgcore/pull/2615), the Kubernetes overlay
