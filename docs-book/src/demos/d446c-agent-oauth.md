# D446C: agents authorised by the core

Demo key `d446c-agent-oauth`, ticket
[nextgsim#485](https://github.com/NextgCoreLab/nextgsim/issues/485), split from
[nextgsim#446](https://github.com/NextgCoreLab/nextgsim/issues/446), program
anchor [nextgsim#458](https://github.com/NextgCoreLab/nextgsim/issues/458).

> **Status:** built, and **not yet run on a cluster**. What has been checked is
> the code, by tests that start a real nrfd and nwdafd as local processes, and
> the Kubernetes overlay's renders and offline tests.

## Purpose

To show that the network, not the agent's own software, decides whether a
third-party AI agent may use a core service. The NRF issues a scoped access
token, the NWDAF verifies it, and the answer is no unless the agent was granted
access by name.

- **Success signal:** agent A reads NF load analytics from the NWDAF. Agent B,
  just as well authenticated, is refused a token. Agent C's forged token is
  refused by the NWDAF.
- **Not the point:** what the analytics say. Nor is this the path for an
  application function outside the operator's trust domain, which goes through
  the NEF and CAPIF (TS 33.122).

## How it works

```mermaid
sequenceDiagram
  participant A as agent A (granted)
  participant B as agent B (no grant)
  participant C as agent C (forger)
  participant NRF as nrfd
  participant W as nwdafd
  W->>NRF: NFRegister, granting nnwdaf-analyticsinfo to A's instance ID
  A->>NRF: discover an NWDAF, NFRegister (AF)
  A->>NRF: AccessToken_Get, signed with A's key
  NRF-->>A: 200, a token
  A->>W: AnalyticsInfo_Request NF_LOAD (Bearer)
  W-->>A: 200 (204 when it has no data yet)
  B->>NRF: the same, signed with B's key
  NRF-->>B: 400 unauthorized_client
  C->>W: AnalyticsInfo_Request with a token C signed itself
  W-->>C: 401 invalid_token
```

- **Identity.** A and B each have a TLS client certificate and a signing key.
  The key is made in the gNB's pod and stays there. The public half goes into the
  NRF's trust store, and the NRF checks each token request's client credentials
  assertion (CCA) against it. An agent that names another agent's instance ID
  with its own key is not that agent, and is refused.
- **Grant.** nwdafd registers with a per-instance grant (TS 29.510, Table
  6.1.6.2.3-1) for the instance IDs listed in `nwdaf.demo_d446c.granted_instances`.
  In the demo profile that is A's alone. The NF type `AF` as a whole is granted
  nothing.
- **Verification.** nwdafd requires and verifies an access token on every
  request, in both modes. With the demo on it refuses to start if that is off.
- **Before the NRF trusts a key,** it answers `invalid_client`. The agents retry
  at a configured spacing until a configured deadline, and log the first failure
  and the outcome only.

### Modes and variants

| Arm | How to select it | What must happen |
|---|---|---|
| `granted` | mode | The run above |
| `deny-default` | mode | No grant: A is refused `unauthorized_client` like B. C still gets 401 |
| `off` | mode | No agent starts, and no key is published |
| `no-producer` | `granted` with `DEMO_VARIANT` | The NWDAF is stopped. A and B end at discovery and never ask for a token; C has nowhere to send its own |
| `no-instance-map` | the same, revert image | nwdafd without the per-instance grant: A must be refused |
| `af-in-type-map` | the same, revert image | nwdafd grants the type `AF`: B must get a token |
| `no-verification` | the same, revert image | nwdafd does not verify tokens: C must be served |

The last three show that the checks can fail. Each runs an nwdaf image built with
one patch of the overlay's `reverts/`.

## Components

| Component | Where | Role in this demo | Gate |
|---|---|---|---|
| Agents | nextgsim `nextgsim-gnb/src/agent/d446c.rs` | A, B and C, and their audit lines | feature `demo-d446c-agent-oauth`; `agent_oauth` |
| SBA client | `nextgsim-sbi-client` | Assertions, token requests, HTTP/2. Sending a forged token needs its feature `raw-bearer` | `raw-bearer`: this demo only |
| Producer | nextgcore `nextgcore-nwdafd` | The grant in its NF profile, token verification, NF load analytics | feature `demo-d446c-agent-oauth`; `nwdaf.demo_d446c` |
| NRF | `nextgcore-nrfd` | Checks the assertion and the grant, issues or refuses the token, logs why | base |
| Kubernetes overlay | `deploy/eks/overlays/demo-d446c-agent-oauth/` | The NWDAF and the agents over the demo base, `scenario.sh`, `chain.py`, `reverts/` | demo harness |

All of it is off by default and also needs the `demo:` block, in nwdafd and in
the gNB:

```yaml
demo:
  enabled: true
  d446c-agent-oauth:
    enabled: true
    mode: granted      # or deny-default
```

nwdafd holds the mode. Switching is a change of its configuration and a restart;
a runtime switch on the gNB is refused.

`raw-bearer` is absent from every normal build. `scripts/check_raw_bearer.sh`
checks that in CI.

### Interfaces and procedures

| Interface | Procedure or service operation | 3GPP reference |
|---|---|---|
| Nnrf | NFRegister, NFDiscover | TS 29.510 §5.2.2, §5.3.2 |
| Nnrf | AccessToken_Get with a client credentials assertion | TS 33.501 §13.4.1, §13.3.8; TS 29.510 §5.4.2.2 |
| Nnwdaf | AnalyticsInfo_Request, `NF_LOAD` | TS 29.520 §4.3 |

## How to run it

### On Kubernetes

The gNB image needs the demo's feature, so build it with the overlay's
`build-images.sh`. The nwdaf image comes from nextgcore's `build-and-push.sh` with
`DEMO_OVERLAY=demo-d446c-agent-oauth`. Then, from nextgcore:

```bash
k8s/demo-check.sh d446c-agent-oauth granted
k8s/demo-check.sh d446c-agent-oauth deny-default
k8s/demo-check.sh d446c-agent-oauth off
DEMO_VARIANT=no-producer k8s/demo-check.sh d446c-agent-oauth granted
```

Deploy afresh for each arm: the check reads the NRF's log from the deploy on. The
overlay is the same on EKS, kind and OpenShift (`PLATFORM=eks|kind|openshift`).
Its Service is ClusterIP, and it needs no privilege, host path or node change of
its own.

**There is no compose stack for this demo, and no compose check script.**

### Without a cluster

From nextgcore, then from nextgsim:

```bash
deploy/eks/overlays/demo-d446c-agent-oauth/test-scenario.sh   # the scenario against a stub kubectl
(cd src && cargo build --bin nextgcore-nrfd)
(cd src && cargo test -p nextgcore-nwdafd --features demo-d446c-agent-oauth)
```

```bash
cargo test -p nextgsim-gnb --features demo-d446c-agent-oauth d446c
```

`d446c_agent_oauth` in the nwdafd tests starts a real nrfd and nwdafd and asks for
tokens as the agents do. The gNB's tests run the agents against a stub.

## Results

No cluster run yet, so there are no results to show.

## Honesty labels and limitations

- **The agents are trusted application functions**, inside the operator's domain
  and running in the gNB's process. They stand in for third-party agents.
- **The requirements are adapted.** TR 22.870 PR 6.41.6-1 and PR 6.41.6-2 ask for
  authentication and authorisation of third-party agents, but are written about
  agents on the UE side.
- **NEF and CAPIF are out of scope.**
- The tokens, assertions and checks are the real code paths of nrfd and nwdafd.
  The scenario puts the public keys into the NRF's trust store, in place of an
  operator's onboarding.
- **The NRF grants a scope if any registered NWDAF permits it.** A second NWDAF
  with a wider grant would admit B, so the scenario checks that the NRF lists the
  demo's NWDAF and no other.
- **The token reaches the NWDAF in cleartext in this overlay.** The agents call the
  NWDAF over the scheme its profile at the NRF names, and here that is `http`. The
  calls to the NRF, the token request among them, use TLS.
- **A token outlives its grant.** Removing a grant stops new tokens. One already
  issued is valid until it expires.
- NF load analytics can be empty at first. A 204 means A was authorised and there
  was no data; the check then reports `data=INCONCLUSIVE` and does not fail,
  because the demo is about who is admitted.
- **The agents reach the NWDAF at an IPv4 address only.** If it registered just an
  fqdn or an IPv6 address, the gNB logs `DiscoveryFailed` with "has no IPv4 address
  at the NRF", and no agent asks for a token. The overlay registers the pod's IP, so
  on an IPv6-only cluster the run ends there.
- The agents' NF profiles are not deregistered when the gNB stops.

## References

### 3GPP specifications

- TS 33.501 §13.4.1 (access tokens), §13.3.8 (client credentials assertions)
- TS 29.510 Table 6.1.6.2.3-1 (what a producer's profile permits)
- TS 29.520 §4.3 (Nnwdaf_AnalyticsInfo)
- TR 22.870 PR 6.41.6-1, PR 6.41.6-2 (study)

### Tickets and pull requests

- [nextgsim#485](https://github.com/NextgCoreLab/nextgsim/issues/485), the ticket
- [nextgsim#836](https://github.com/NextgCoreLab/nextgsim/pull/836), the forged-token call and its CI guard
- [nextgcore#2621](https://github.com/NextgCoreLab/nextgcore/pull/2621), the NRF's log of a refused token
- [nextgcore#2622](https://github.com/NextgCoreLab/nextgcore/pull/2622), the per-instance grant in nwdafd
