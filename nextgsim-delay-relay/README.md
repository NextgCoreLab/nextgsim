# nr-delay-relay

A userspace UDP/TCP relay that adds a fixed delay plus jitter to **each
direction** of a route. It is used by the edge demos where `tc netem` is not
available (`D443_NETEM=relay`, nextgsim#472 P4).

It needs no capabilities and no node changes: it uses ordinary sockets only,
binds ports at or above 1024, and opens no raw sockets or TUN devices. It is
demo tooling, built into the demo image by nextgcore's overlays and never
published.

```text
nr-delay-relay \
  --route name=eas-local-stamp,proto=udp,listen=10.60.0.11:8620,target=127.0.0.1:8620,delay_ms=2 \
  --route name=eas-local-job,proto=udp,listen=10.60.0.11:9471,target=127.0.0.1:9471,delay_ms=2 \
  --control 127.0.0.1:9479 --src-map loopback24

nr-delay-relay ctl --control 127.0.0.1:9479 set 'eas-local-*' delay_ms=10
nr-delay-relay ctl --control 127.0.0.1:9479 stats
```

## Routes

Each `--route` takes these fields:

| Field | Meaning |
|---|---|
| `name` | Used in logs and in `set` and `stats`; a pattern may end in `*` |
| `proto` | `udp` or `tcp` |
| `listen` | The address clients use; a wildcard is refused |
| `target` | Where traffic is relayed to |
| `delay_ms` | One-way delay, applied in both directions; fractional values are allowed, to the µs |
| `jitter_ms` | Uniform jitter within ±jitter (default 0) |
| `max_flows` | UDP clients or TCP connections per route (default 64) |
| `queue_packets`, `queue_bytes` | The queue bound per direction (default 4096 packets, 4 MiB) |

Because the delay applies in both directions, an RTT grows by 2×`delay_ms`. To
reproduce a one-way `netem delay D` on one side, use `delay_ms = D/2`.

UDP flows are keyed by the client's address and port, and close after 60 s
idle. With UDP, a full queue drops the packet and counts it in
`dropped_queue`. With TCP, a full queue stops reading, so TCP flow control
pushes back, and the end of stream is delivered after the data.

## Ordering and jitter

A flow is never reordered. A packet's due time is `arrival + delay + U(−jitter,
+jitter)`, never earlier than its arrival, and raised to the previous due time
of the same flow when it would come earlier. Different flows do not wait for
each other.

As with netem when it keeps order, this **biases a busy flow's delay upward**
by part of the jitter. At 1 ms packet spacing and ±2 ms of jitter, that is
about 1 ms per round trip. With jitter, then, each one-way delay stays within
`[delay − jitter, delay + jitter]`, but the median sits above `delay`.

## Run-time changes

`--control` must be a loopback address. Its commands are:

- `set <name|prefix*|*> delay_ms=F [jitter_ms=F]`
- `stats [<name|prefix*|*>]`

A change applies to packets that arrive after it. Queued packets keep their due
times, so a decrease drains without reordering.

## `--src-map loopback24` (Linux only)

An L4 relay hides the client's address from the target. With `loopback24`,
each flow's upstream socket binds `127.b.c.d` for client `a.b.c.d`. Any 127/8
address is local on `lo` on Linux, so this needs no privilege, and the target
sees one address per client, derived from it. The demo analysis maps it back
only when the route line says `src_map=loopback24`.

- Two clients that differ only in their first octet are refused while the
  other is active, and counted in `dropped_src_conflict`.
- IPv6 clients are refused the same way.
- The target must be a loopback IPv4 address.
- The flag is refused on other OSes.

## Output

The banner starts with `delay emulated in userspace relay (no tc/netem)`. The
D443 verdict quotes that text verbatim, so it is kept stable. Every other INFO
line and every control answer ends with `(delay emulated in userspace relay)`.
Nothing is logged per packet at INFO.

```text
nr-delay-relay: delay emulated in userspace relay (no tc/netem), routes=2 seed=7 control=127.0.0.1:9479 src_map=loopback24 src_map_rule=a.b.c.d->127.b.c.d
relay route name=eas-local-job proto=udp listen=10.60.0.11:9471 target=127.0.0.1:9471 delay_ms=2 jitter_ms=0 src_map=loopback24 (delay emulated in userspace relay)
relay route update name=eas-local-job delay_ms=10 jitter_ms=0 was_delay_ms=2 was_jitter_ms=0 (delay emulated in userspace relay)
relay stats name=eas-local-job to_target=… to_client=… dropped_queue=0 dropped_flows=0 dropped_src_conflict=0 queue_depth=0 queue_max=… flows=… (delay emulated in userspace relay)
```

Stats lines are logged every `--stats-interval-s` (default 30; 0 turns the
periodic lines off), and once more on SIGTERM or SIGINT.

Exit status:

- 0 after a signal;
- 1 when a socket cannot be bound;
- 2 for a bad command line.

## Accuracy

`tests/accuracy.rs` measures the relay on a loopback pair at about 1000 pps.
With jitter 0, the median added RTT is within ±1 ms of 2×delay for UDP, TCP
and after a run-time `set`. With jitter, the gates are:

- strict order and no loss, at 1000 and at 100 pps;
- every added RTT at least 2×(delay−jitter), at both rates;
- at 100 pps (10 ms apart, more than delay+jitter), the median added RTT within
  ±1 ms of 2×delay. At that spacing the ordering clamp never lifts a due time,
  so the offsets stay symmetric and a range shifted or widened upward moves
  the median.

The p95 at 1000 pps is reported, not gated. At 1 ms spacing the clamp lifts
most due times toward the flow's previous one, so the distribution sits near
the 2×(delay+jitter) bound by design, and its p95 then measures the host's
scheduling more than the relay.

The timing gates are set for Linux, where the demos run. On a loaded macOS host
(load 20+ on 16 cores, `nice 10`) the 100 pps median has come out at 15-20 ms
when the test runs alone: macOS defers the timer wakeups of a mostly idle,
low-priority process. Treat a macOS miss there as the host, not the relay.

The tests print the mean, p95 and max, which are not gated; they measure the
host's scheduling as much as the relay. Run them with
`cargo test -p nextgsim-delay-relay --test accuracy -- --nocapture`.
