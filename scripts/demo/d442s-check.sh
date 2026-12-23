#!/usr/bin/env bash
# scripts/demo/d442s-check.sh: demo D442S sense-to-connect (nextgsim#451): senfd
# predicts the drone's crossing from west to east and sends gnb-west a SEN2 HINT,
# and gnb-west hands the drone's UE over before its A3 would.
#
#   d442s-check.sh baseline p1|p2                 the A3 chain alone (S0, below)
#   d442s-check.sh ARM p1|p2                      a D442S arm (S3)
#   d442s-check.sh off-senf|off-gnb p1|p2 SHAPE   SHAPE demo-disabled | key-disabled
#                                                 | key-absent
#
# p1 flies the route at 2.5 m/s (t_c 44.92 s after the UE starts), p2 at 1.5 m/s
# (54.86 s): config/demo-d442s/ue.yaml and ue-slow.yaml.
#
# The D442S arms (d442s_score.py names every failure; its header has each
# signature). Scored from the run directory layout d442s-run/1
# (specs/451-k8s-d442s.md §10), which nextgcore's k8s scenario writes too:
#   main            senf HINTs obj=$OID validation=PASS, gnb-west acts on it, and
#                   amfd's one HandoverRequired falls in [t_c - 1.3 s, t_c + 0.45 s],
#                   before any A3; 20/20 pings through gnb-east.
#   no-hints        senf in mode no-hints: the HINT logged, not sent; the A3
#                   chain; window.json records A3 and HandoverRequired against t_c.
#   observe         both gNBs in mode observe from start-up: `observe`, the A3 chain.
#   runtime-switch  gnb-west switched act -> observe with nr-cli once the UE is up.
#   truth-offset    the AF's truth D442S_TRUTH_OFFSET_M (15) m off: validation
#                   FAIL, refused, the A3 chain.
#   consent-off     `isac-consent D442S_CONSENT_UE off` on gnb-west once the UE is
#                   up: unlinked, the A3 chain.
#   senf-restart    senf restarted while the drone hovers, D442S_SENF_RUN_ON_S
#                   after its first life confirmed a track; the hover is held
#                   D442S_SENF_HOLD_S longer, and senf's second life must be
#                   ready within it of the restart (d442s-gates.sh): its
#                   second start and confirmed track,
#                   gnb-west's SEN2 set up again, the AF subscribed again. Then
#                   the drone moves: the second life has validated the rest of
#                   the hover on its own epochs, so its HINT is PASS and gnb-west
#                   hands the UE over on it, with nothing of the first life
#                   carried over. A gate not met fails the run (1), naming each
#                   missing event.
#   off-all         every demo off (senf off-kill, both gNBs demo.enabled false):
#                   D442A's off checks, no D442S trace, the A3 chain.
#   off-senf SHAPE  senf's D442S off (off, off-disabled, off-kill for key-absent,
#                   key-disabled, demo-disabled), the gNBs' on.
#   off-gnb SHAPE   the gNBs' D442S key off in SHAPE, senf's on.
#   off-both        the D442S key absent on both sides, D442A on.
#   mixed           gNBs built without D442S (nextgsim-gnb:$D442S_MIXED_TAG, the
#                   key absent) under senf's HINTs.
#
# Stack (S3): nextgcore's docker-compose.demo-n2ho.yml, demo-d442a.yml and
# demo-d442s.yml (N3: senf-d442s, D442S_SENF_MODE, the AF's --truth-offset-m),
# then scripts/demo/d442a.compose.yml and d442s.compose.yml (the gNBs and the UE
# on config/demo-d442s/). Staged up as D442A's: everything but the UE, both SEN2
# setups and both AF subscriptions, then the UE. The run ends D442S_SETTLE_S
# after amfd's relocation (or at D442S_RUN_S), then the pings, both gNBs'
# isac-hints, senf's metrics, and the capture into
# $DEMO_ARTEFACTS/d442s/<arm>-<path>[-<shape>]/<UTC>.
#
# Runbook (no CI job; on demand, evidence to files):
#   nextgcore at NEXTGCORE_TAG (ci.yml's NEXTGCORE_DEMO_REF): the n2ho images,
#     the AF as docker-compose.demo-d442a.yml says, and senf-d442s as
#     docker-compose.demo-d442s.yml says.
#   nextgsim:  cargo build --release --locked -p nextgsim-gnb \
#                --features demo-d442s-sense-to-connect --bin nr-gnb
#              cargo build --release --locked -p nextgsim-cli --bin nr-cli
#              and the gNB image tagged nextgsim-gnb:$D442S_TAG (mixed: a
#              demo-d442a-senf-tracking build tagged $D442S_MIXED_TAG).
#   for p in p1 p2; do scripts/demo/d442s-check.sh main $p; done   # then each arm
#   Reverts (nextgsim code, through revert-run.sh): scripts/demo/reverts/451-*.patch.
#
# Environment (the arms; the baseline's are below):
#   NEXTGCORE_DIR       nextgcore checkout (default ../nextgcore beside this repo)
#   DEMO_ARTEFACTS      where the run goes (default /tmp/demo-artefacts)
#   DEMO_SEED           sen2.seed on both gNBs (default: fresh, recorded)
#   D442S_TAG           the gNB image tag (default d442s)
#   D442S_MIXED_TAG     the D442A-only gNB image tag for mixed (default d442a)
#   NR_CLI              nr-cli to copy into a gNB (default binaries/nr-cli)
#   D442S_SETUP_WAIT_S  wait for each SEN2 setup (default 120)
#   D442S_RUN_S         the longest run from the UE's start (default 80 p1, 100 p2;
#                       senf-restart adds D442S_SENF_HOLD_S)
#   D442S_SENF_HOLD_S   senf-restart: the hover's extra seconds, and the bound for
#                       senf's second life after the restart (default 40)
#   D442S_GATE1_S       senf-restart: the bound for senf's first confirmed track
#                       after the UE's registration (default 60)
#   D442S_SENF_RUN_ON_S senf-restart: senf's run after that track, before its
#                       restart (default 15; the scorer associates each life's
#                       track over 10 S-P epochs)
#   D442S_SETTLE_S      seconds after the relocation, for a second HandoverRequired (10)
#   D442S_CONSENT_UE    gnb-west's UE id for consent-off (default: from gnb-west's
#                       first Initial UE line, either form)
#   D442S_TRUTH_OFFSET_M  truth-offset's offset (default 15)
#   D442S_KEEP=1        leave the stack running
#   D442S_DRY_RUN=1     no docker: stage the arm's configs, check them, print the plan
# Exit status (the arms): 0 the arm's signature holds; 1 DEMO CHECK FAILED:
# <reason>; 2 usage; 3 a harness error (the run cannot be scored).
#
# The baseline (S0) runs no sensing; it is the A3 chain the demo is measured
# against:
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

usage() {
    cat >&2 <<'EOF'
usage: d442s-check.sh baseline|ARM p1|p2
       d442s-check.sh off-senf|off-gnb p1|p2 demo-disabled|key-disabled|key-absent
  ARM: main | no-hints | observe | runtime-switch | truth-offset | consent-off
       | senf-restart | off-all | off-both | mixed
EOF
    exit 2
}
arm="${1:-}" path="${2:-}" shape=""
case "$arm" in
    baseline|main|no-hints|observe|runtime-switch|truth-offset|consent-off|senf-restart|off-all|off-both|mixed)
        [ $# -eq 2 ] || usage ;;
    off-senf|off-gnb)
        [ $# -eq 3 ] || usage
        shape="$3"
        case "$shape" in demo-disabled|key-disabled|key-absent) ;; *) usage ;; esac ;;
    *) usage ;;
esac
case "$path" in p1|p2) ;; *) usage ;; esac

if [ "$arm" != baseline ]; then
    # It runs the arm and exits with the arm's status.
    # shellcheck source=scripts/demo/d442s-arms.sh
    . "$here/d442s-arms.sh"
fi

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
