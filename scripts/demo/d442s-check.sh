#!/usr/bin/env bash
# scripts/demo/d442s-check.sh: demo d442s sense-to-connect (nextgsim#451). This
# PR (S0) carries only the `baseline` arm. It runs no sensing; it is the A3 chain
# the demo is measured against.
#
#   NEXTGCORE_DIR=../nextgcore scripts/demo/d442s-check.sh baseline p1   # 2.5 m/s
#   NEXTGCORE_DIR=../nextgcore scripts/demo/d442s-check.sh baseline p2   # 1.5 m/s
#
# The stack is nextgcore's docker/rust/docker-compose.demo-n2ho.yml (no published
# port: asserted before `up`). Its config directory is staged as NEXTGSIM_DIR:
#   gnb-west  config/gnb.yaml               (NCI 0x10, PCI 16, x 0)
#   gnb-east  config/gnb-n2ho-target.yaml   (NCI 0x20, PCI 32, x 120)
#   ue        config/demo-d442s/ue-drone.yaml (p1) or ue-drone-slow.yaml (p2),
#             as ue-n2ho.yaml: a 30 s hover at (35,-30,40), then the plan §5
#             route at 2.5 or 1.5 m/s, with sim_truth_log on.
#
# One episode:
#   1. the UE registers on gnb-west and has a PDU session;
#   2. optionally (D442S_PROBE), nextgcore's namf_event_probe runs its
#      presence-aoi phase for east's cell, 000000020, from inside the smf
#      container, subscribed before the route starts;
#   3. the run waits for amfd's `handover COMPLETED at the SMF`, then
#      D442S_SETTLE_S more, so a second HandoverRequired would be seen;
#   4. it captures the timestamped logs (`docker compose logs -t`) and the
#      truth file, and d442s_baseline.py scores them against t_c, the moment
#      the UE is equidistant from both gNBs.
#
# Pass:
#   * `MEAS: A3 entering pci=32` (S1's line) then `Measurement report generated`;
#   * exactly one amfd HandoverRequired, after that report, then `relocated`;
#   * 20 of 20 pings from the UE through gnb-east after the relocation;
#   * with D442S_PROBE, the probe exits 0 with its PASS line: the UE was
#     OUT_OF_AREA of cell 000000020 and was then notified IN_AREA (nextgcore
#     #2476), and the control SUPI got nothing.
# The timeline goes to $DEMO_ARTEFACTS/d442s/baseline-<path>/<UTC>/window.txt
# (and window.json), next to the logs, truth.jsonl, ping.txt and probe.txt.
#
# Environment:
#   NEXTGCORE_DIR     nextgcore checkout (default: ../nextgcore beside this repo)
#   DEMO_ARTEFACTS    where evidence goes (default /tmp/demo-artefacts)
#   D442S_PROBE       a Linux build of nextgcore's namf_event_probe example
#                     (`cargo build --release -p nextgcore-sbi --example
#                     namf_event_probe`); unset: the probe is not run
#   D442S_TIMEOUT     seconds to wait for the handover after the PDU session (180)
#   D442S_SETTLE_S    seconds to keep listening after it (10)
#   D442S_KEEP=1      leave the stack running afterwards
#   D442S_DRY_RUN=1   no docker: stage the configs, check them, print the plan
#   DEMO_N2HO_NET     the stack's /24 as a.b.c (default 172.23.0)
# Exit status: 0 when every assertion holds, 1 otherwise (DEMO CHECK FAILED: ...),
# 2 on a usage error.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"
sim="$(cd "$here/../.." && pwd)"

usage() { echo "usage: $0 baseline p1|p2" >&2; exit 2; }
[ $# -eq 2 ] || usage
arm="$1" path="$2"
[ "$arm" = baseline ] || { echo "d442s-check.sh: unknown arm '$arm' (this version has: baseline)" >&2; exit 2; }
case "$path" in
    p1) ue_src="$sim/config/demo-d442s/ue-drone.yaml" ;;
    p2) ue_src="$sim/config/demo-d442s/ue-drone-slow.yaml" ;;
    *) usage ;;
esac

timeout_s="${D442S_TIMEOUT:-180}"
settle_s="${D442S_SETTLE_S:-10}"
net="${DEMO_N2HO_NET:-172.23.0}"
probe="${D442S_PROBE:-}"
if [ -n "$probe" ] && [ ! -x "$probe" ]; then
    demo_fail "D442S_PROBE=$probe is not an executable file"
    exit 1
fi
demo_artefacts "${DEMO_ARTEFACTS:-/tmp/demo-artefacts}/d442s/baseline-$path/$(date -u +%Y%m%dT%H%M%SZ)"

# The staged config directory: the n2ho pair unchanged, the drone as ue-n2ho.yaml.
stage="$(mktemp -d)"
mkdir -p "$stage/config"
cp "$sim/config/gnb.yaml" "$stage/config/gnb.yaml"
cp "$sim/config/gnb-n2ho-target.yaml" "$stage/config/gnb-n2ho-target.yaml"
cp "$ue_src" "$stage/config/ue-n2ho.yaml"
cp "$stage/config/ue-n2ho.yaml" "$DEMO_ARTEFACTS/ue-n2ho.yaml"
if ! grep -q '^sim_route:' "$stage/config/ue-n2ho.yaml" \
    || ! grep -q '^sim_truth_log: /tmp/d442s-truth.jsonl$' "$stage/config/ue-n2ho.yaml"; then
    demo_fail "the staged UE has no sim_route or no sim_truth_log"; exit 1
fi

if [ "${D442S_DRY_RUN:-0}" = 1 ]; then
    demo_info "dry run: baseline $path, UE $(basename "$ue_src"), staged in $stage/config"
    demo_info "dry run: probe ${probe:-not run}, timeout ${timeout_s}s, settle ${settle_s}s"
    rm -r "$stage"
    exit 0
fi

core="$(cd "${NEXTGCORE_DIR:-$sim/../nextgcore}" && pwd)"
export NEXTGSIM_DIR="$stage"
demo_compose_init "$core/docker/rust/docker-compose.demo-n2ho.yml"
demo_seed "${DEMO_SEED:-}"
demo_assert_private

teardown() {
    local rc=$?
    for s in amf smf upf gnb-west gnb-east ue; do
        demo_compose logs -t --no-color "$s" > "$DEMO_ARTEFACTS/$s.tlog" 2>&1 || true
    done
    if [ "${D442S_KEEP:-0}" != 1 ]; then demo_compose down -v --remove-orphans >/dev/null 2>&1 || true; fi
    rm -r "$stage" 2>/dev/null || true
    exit "$rc"
}
trap teardown EXIT

demo_compose up -d
demo_wait_log gnb-west 'Received NG Setup Response' 120
demo_wait_log gnb-east 'Received NG Setup Response' 60
demo_wait_log ue 'Received Registration Accept' 120
demo_wait_log ue 'is now ACTIVE' 60
demo_info "registered on gnb-west with a PDU session (the route starts 30 s after the UE)"

if [ -n "$probe" ]; then
    # As nextgcore's Docker E2E runs it: copied into the smf container, whose
    # address is on the core network the AMF POSTs notifications to.
    docker cp "$probe" "$(demo_compose ps -q smf):/tmp/namf_event_probe"
    demo_compose exec -T --user root smf chmod 0755 /tmp/namf_event_probe
    demo_compose exec -T smf sh -c "/tmp/namf_event_probe presence-aoi 000000020 \
        $net.5:7777 8451 $net.4 imsi-999700000000001 imsi-999700000000999 999 70 0001 \
        $timeout_s > /tmp/probe.log 2>&1; echo \$? > /tmp/probe.rc" &
    deadline=$(( $(date +%s) + 20 ))
    until demo_compose exec -T smf sh -c 'grep -q "^SUBSCRIBED" /tmp/probe.log 2>/dev/null'; do
        if [ "$(date +%s)" -ge "$deadline" ]; then
            demo_compose exec -T smf cat /tmp/probe.log > "$DEMO_ARTEFACTS/probe.txt" 2>&1 || true
            cat "$DEMO_ARTEFACTS/probe.txt" >&2
            demo_fail "[probe] never printed SUBSCRIBED within 20s"
            exit 1
        fi
        sleep 1
    done
    demo_info "[probe] presence-aoi subscribed for cell 000000020"
fi

demo_wait_log amf 'handover COMPLETED at the SMF' "$timeout_s" 2>/dev/null \
    || demo_info "no completed handover within ${timeout_s}s"
demo_info "listening ${settle_s}s more for a second HandoverRequired"
sleep "$settle_s"

for s in amf ue gnb-west; do demo_compose logs -t --no-color "$s" > "$DEMO_ARTEFACTS/$s.tlog" 2>&1 || true; done
demo_compose cp ue:/tmp/d442s-truth.jsonl "$DEMO_ARTEFACTS/truth.jsonl" >/dev/null \
    || { demo_fail "[ue] could not copy the truth log"; exit 1; }

# Evidence first, verdicts after, so a failing episode still leaves every file
# and names every assertion that does not hold.
demo_compose exec -T ue ping -I uesimtun0 -c 20 -i 0.5 -W 2 10.45.0.1 > "$DEMO_ARTEFACTS/ping.txt" 2>&1 || true
if [ -n "$probe" ]; then
    # The probe exits at its verdict: at once on a move into the cell, at its
    # timeout otherwise.
    deadline=$(( $(date +%s) + timeout_s ))
    until demo_compose exec -T smf sh -c 'test -s /tmp/probe.rc'; do
        [ "$(date +%s)" -lt "$deadline" ] || break
        sleep 2
    done
    demo_compose exec -T smf cat /tmp/probe.log > "$DEMO_ARTEFACTS/probe.txt" 2>&1 || true
    probe_rc="$(demo_compose exec -T smf cat /tmp/probe.rc 2>/dev/null | tr -d '\r\n' || true)"
fi

failed=0
python3 "$here/d442s_baseline.py" --path "$path" --truth "$DEMO_ARTEFACTS/truth.jsonl" \
    --ue "$DEMO_ARTEFACTS/ue.tlog" --amf "$DEMO_ARTEFACTS/amf.tlog" \
    --json "$DEMO_ARTEFACTS/window.json" > "$DEMO_ARTEFACTS/window.txt" || failed=1
cat "$DEMO_ARTEFACTS/window.txt"

tail -3 "$DEMO_ARTEFACTS/ping.txt"
received="$(sed -nE 's/.* ([0-9]+) received.*/\1/p' "$DEMO_ARTEFACTS/ping.txt")"
[ "${received:-0}" = 20 ] \
    || { demo_fail "[ue] ${received:-0}/20 pings crossed gnb-east after the relocation" || true; failed=1; }

if [ -n "$probe" ]; then
    cat "$DEMO_ARTEFACTS/probe.txt"
    if [ "$probe_rc" != 0 ] || ! grep -q '^PASS: ' "$DEMO_ARTEFACTS/probe.txt"; then
        demo_fail "[probe] presence-aoi exited ${probe_rc:-unknown} without PASS" || true; failed=1
    fi
fi
[ "$failed" = 0 ] || exit 1

demo_info "d442s baseline $path: every assertion holds (evidence in $DEMO_ARTEFACTS)"
