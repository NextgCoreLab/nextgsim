#!/usr/bin/env bash
# scripts/demo/d446b-check.sh: demo D446B (nextgsim#484), two agents contest a
# UE's downlink MBR, and the winner becomes one Npcf_PolicyAuthorization_Create
# that pcfd, smfd and upfd enforce as a QER, against nextgcore's two-gNB stack.
#
#   NEXTGCORE_DIR=../nextgcore NEXTGCORE_TAG=<tag> NEXTGSIM_TAG=<tag> \
#     scripts/demo/d446b-check.sh <arm>
#
# The stack is nextgcore docker/rust/docker-compose.demo-n2ho.yml with
# scripts/demo/d446b.compose.yml (no published port: asserted before `up`), and
# a staged config directory as NEXTGSIM_DIR:
#   gnb-east = the D446B gNB (config/demo-agent-mbr/gnb.yaml): fair-1 (fair-share,
#              1 Mbps) and premium-1 (premium-qos, 100 Mbps), the PCF, the mode
#   gnb-west = config/gnb.yaml, unchanged
#   ue       = config/demo-agent-mbr/ue.yaml, camped on gnb-east, on the
#              nextgsim-ue-iperf image (iperf3 client)
#   iperf-dn = the same image in the UPF's netns: the iperf3 server on
#              10.45.0.1:5201, and the downlink sender (the client runs -R)
#   smf      = smf.policy.pcc_sdf_enforcement true (D446B_SMF_SDF)
# Every arm collects all its evidence first, then d446b-verdict.sh evaluates
# every item and prints every failure (a revert arm therefore always shows the
# rate). A wait that times out is not fatal: the verdict says what happened.
#
# Arms:
#   arbitrated      The demo. After the UE's PDU session, an uplink ping burst
#                   makes it a served UE; the contest, the POST and the QER
#                   install follow; then one iperf3 run (-u -R, D446B_RATE,
#                   20 s). Must show the gNB chain, one PCF create, the core
#                   chain on one SEID, the rate capped at the MBR, and the
#                   qer_gate drops matching iperf3's losses.
#   no-agents       The baseline (mode no-agents): no intent, no POST, no AF
#                   rule; the rate is not capped and qer_gate drops nothing.
#   off             demo.enabled false (the kill switch): no demo line or metric
#                   on either gNB; the rate is not capped.
#   runtime-switch  Starts in no-agents: an uncapped iperf3 run, then
#                   `nr-cli <gnb-east> demo d446b-agent-mbr set mode=arbitrated`,
#                   another burst, the chain, and a capped run.
#   invalid         mode bogus: gnb-east refuses to start, naming the mode.
#
# Revert arms (d446b-reverts.sh runs them; each must FAIL on its item):
#   D446B_REVERT=knob-off  (arbitrated) smfd with pcc_sdf_enforcement false: pcfd
#                          installs the rule, nothing enforces it -> "rate:"
#   D446B_GNB_TAG=<tag>    (arbitrated) gnb-east from a patched gNB image
#                          (446-supersede -> "count:", 446b-post -> "rate:")
#
# Images: nextgcore-rust/<nf>:$NEXTGCORE_TAG; nextgsim-gnb:$NEXTGSIM_TAG built
# with --features demo-d446b-agent-mbr; nextgsim-ue:$NEXTGSIM_TAG (the stock
# Dockerfile.ue-local), from which this check builds nextgsim-ue-iperf:
# $NEXTGSIM_TAG with docker/demo/build-ue-iperf.sh before `up` (cached after
# the first build; the helper proves the base was reused).
#
# Environment:
#   NEXTGCORE_DIR    nextgcore checkout (default: ../nextgcore beside this repo)
#   NEXTGCORE_TAG, NEXTGSIM_TAG, NEXTGSIM_IMAGE_PREFIX   image tags and names
#   DEMO_ARTEFACTS   evidence root (default /tmp/demo-artefacts); this arm's go
#                    to $DEMO_ARTEFACTS/d446b/<arm>[+<revert>]/
#   D446B_RATE       iperf3 -b, the downlink send rate (default 20M: 20 x the MBR,
#                    under the simulated user plane's ceiling; calibration item)
#   D446B_TIMEOUT    seconds to wait for the 201 after the burst (default 180)
#   D446B_REVERT     knob-off (above)
#   D446B_GNB_TAG    gnb-east's image tag (a revert arm's patched gNB)
#   D446B_KEEP=1     leave the stack running afterwards
#   NR_CLI           an nr-cli binary to copy into gnb-east for `set mode`,
#                    `agent-audit --json` and `demo metrics` (default:
#                    binaries/nr-cli; runtime-switch needs it)
#   D446B_MBR_BPS, D446B_UE_IP, D446B_RATE_TOL, D446B_XCHECK_TOL   d446b-verdict.sh
# Evidence: <service>.log for every service, ss.txt, iperf*.json,
# upf-metrics*-{before,after}.prom, agent-audit.json, demo-metrics.prom,
# config/ (the staged files), images.txt (build-ue-iperf.sh's image ids),
# meta.txt, chain.txt and verdict.txt.
# Exit status: 0 when the arm holds, 1 otherwise (DEMO CHECK FAILED: ...),
# 2 a refused invocation (before any docker call).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"
# shellcheck source=scripts/demo/d446b-verdict.sh
. "$here/d446b-verdict.sh"

arm="${1:-}"
case "$arm" in
    arbitrated|no-agents|off|runtime-switch|invalid) ;;
    *) echo "usage: $0 arbitrated|no-agents|off|runtime-switch|invalid" >&2; exit 2 ;;
esac
revert="${D446B_REVERT:-}"
case "$revert" in
    '') ;;
    knob-off) [ "$arm" = arbitrated ] || { demo_fail "D446B_REVERT=knob-off runs under arbitrated, not $arm" || true; exit 2; } ;;
    *) demo_fail "unknown D446B_REVERT '$revert' (knob-off; the patch arms set D446B_GNB_TAG)" || true; exit 2 ;;
esac
sim="$(cd "$here/../.." && pwd)"
nr_cli="${NR_CLI:-$sim/binaries/nr-cli}"
if [ "$arm" = runtime-switch ] && [ ! -x "$nr_cli" ]; then
    demo_fail "runtime-switch needs nr-cli to switch the mode: none at $nr_cli (set NR_CLI)" || true
    exit 2
fi
rate="${D446B_RATE:-20M}"
case "$rate" in *[!0-9KMG]*|'') demo_fail "D446B_RATE '$rate' is not an iperf3 -b rate such as 20M" || true; exit 2 ;; esac
core="$(cd "${NEXTGCORE_DIR:-$sim/../nextgcore}" && pwd)"
timeout_s="${D446B_TIMEOUT:-180}"
demo_artefacts "${DEMO_ARTEFACTS:-/tmp/demo-artefacts}/d446b/$arm${revert:++$revert}${D446B_GNB_TAG:++gnb-$D446B_GNB_TAG}"
A="$DEMO_ARTEFACTS"
ue_ip="${D446B_UE_IP:-10.45.0.2}"
[ "$revert" != knob-off ] || export D446B_SMF_SDF=false

# The staged NEXTGSIM_DIR: the compose mounts its config/ under the file names
# of the N2 handover stack.
stage="$(mktemp -d -t d446b-XXXXXX)"
mkdir -p "$stage/config"
src="$sim/config/demo-agent-mbr"
cp "$sim/config/gnb.yaml" "$stage/config/gnb.yaml"
cp "$src/ue.yaml" "$stage/config/ue-n2ho.yaml"
case "$arm" in
    arbitrated) cp "$src/gnb.yaml" "$stage/config/gnb-n2ho-target.yaml" ;;
    off) sed -E 's/^  enabled: true$/  enabled: false/' "$src/gnb.yaml" > "$stage/config/gnb-n2ho-target.yaml" ;;
    no-agents|runtime-switch) sed -E 's/^    mode: arbitrated$/    mode: no-agents/' "$src/gnb.yaml" > "$stage/config/gnb-n2ho-target.yaml" ;;
    invalid) sed -E 's/^    mode: arbitrated$/    mode: bogus/' "$src/gnb.yaml" > "$stage/config/gnb-n2ho-target.yaml" ;;
esac
case "$arm" in
    off) want='^  enabled: false$' ;;
    no-agents|runtime-switch) want='^    mode: no-agents$' ;;
    invalid) want='^    mode: bogus$' ;;
    *) want='^    mode: arbitrated$' ;;
esac
grep -qE "$want" "$stage/config/gnb-n2ho-target.yaml" || { demo_fail "the staged gNB config lacks /$want/"; exit 1; }
cp -r "$stage/config" "$A/config"
export NEXTGSIM_DIR="$stage"

prefix="${NEXTGSIM_IMAGE_PREFIX:-nextgsim}" tag="${NEXTGSIM_TAG:-latest}"
"$sim/docker/demo/build-ue-iperf.sh" "$prefix-ue:$tag" "$prefix-ue-iperf:$tag" > "$A/images.txt" \
    || { demo_fail "setup: could not build $prefix-ue-iperf:$tag from $prefix-ue:$tag (see above)"; exit 1; }
cat "$A/images.txt"
{
    echo "arm=$arm revert=${revert:-none} gnb_tag=${D446B_GNB_TAG:-$tag} rate=$rate"
    echo "nextgsim=$(git -C "$sim" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "nextgcore=$(git -C "$core" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$A/meta.txt"

demo_compose_init "$core/docker/rust/docker-compose.demo-n2ho.yml" "$here/d446b.compose.yml"
demo_seed "${DEMO_SEED:-}"
demo_assert_private

services="amf pcf smf upf gnb-west gnb-east ue iperf-dn"
capture() { local s; for s in $services; do demo_logs "$s" "$A/$s.log"; done; }
# shellcheck disable=SC2329  # the EXIT trap
teardown() {
    local rc=$?
    capture
    if [ "${D446B_KEEP:-0}" != 1 ]; then demo_compose down -v --remove-orphans >/dev/null 2>&1 || true; fi
    rm -r "$stage" 2>/dev/null || true
    exit "$rc"
}
trap teardown EXIT

# Ask gnb-east's nr-cli; output to FILE.
cli_east() {
    local out="$1" id node; shift
    [ -x "$nr_cli" ] || { echo "(no nr-cli at $nr_cli)" > "$out"; return 0; }
    id="$(demo_compose ps -q gnb-east)"
    docker cp "$nr_cli" "$id:/tmp/nr-cli" >/dev/null 2>&1 || true
    node="$(demo_compose exec -T gnb-east /tmp/nr-cli --dump 2>/dev/null | head -1 | tr -d '\r')"
    demo_compose exec -T gnb-east /tmp/nr-cli "$node" -e "$*" > "$out" 2>&1 || true
}
# A wait that does not end the run: the verdict reports what is missing.
wait_soft() { demo_wait_log "$@" 2>/dev/null || demo_info "no /$2/ from $1 within ${3}s"; }

if [ "$arm" = invalid ]; then
    demo_compose up -d gnb-east || true
    wait_soft gnb-east 'unknown mode "bogus" for demo' 120
    capture
    d446b_verdict "$A" invalid
    exit
fi

demo_compose up -d
demo_wait_log gnb-east 'Received NG Setup Response' 120
demo_wait_log gnb-west 'Received NG Setup Response' 60
demo_wait_log ue 'Received Registration Accept' 120
demo_wait_log ue 'is now ACTIVE' 60
got_ip="$(d446b_ue_ip "$A/ue.log")"
demo_info "the UE has a PDU session on gnb-east, address ${got_ip:-unknown}; arm $arm"

# iperf-dn is up once 10.45.0.1 exists in the UPF's netns; its listener is
# saved for the verdict (only 10.45.0.1:5201).
for _ in $(seq 60); do
    demo_compose exec -T iperf-dn ss -ltnu > "$A/ss.txt" 2>&1 || true
    grep -qE '[[:space:]]10\.45\.0\.1:5201[[:space:]]' "$A/ss.txt" && break
    sleep 1
done

scrape() { demo_compose exec -T upf curl -s --max-time 5 http://127.0.0.1:9090/metrics > "$1" 2>&1 || true; }
# The uplink that makes the UE a served UE (the agents act on served UEs only).
burst() {
    demo_compose exec -T ue ping -I uesimtun0 -c 5 -i 0.2 -W 2 10.45.0.1 > "$A/ping-burst$1.txt" 2>&1 || true
}
# SUFFIX: one iperf3 run, the UE receiving (-R) UDP the server sends, between
# two scrapes of upfd's /metrics. The server must still listen (an upf restart
# leaves iperf-dn in a dead netns).
run_iperf() {
    demo_compose exec -T iperf-dn ss -ltnu > "$A/ss$1.txt" 2>&1 || true
    grep -qE '[[:space:]]10\.45\.0\.1:5201[[:space:]]' "$A/ss$1.txt" \
        || demo_info "iperf-dn no longer listens on 10.45.0.1:5201 before run '$1'"
    scrape "$A/upf-metrics$1-before.prom"
    demo_compose exec -T ue timeout 60 iperf3 -c 10.45.0.1 -B "${got_ip:-$ue_ip}" -u -R \
        -b "$rate" -l 1200 -t 20 -J > "$A/iperf$1.json" 2> "$A/iperf$1.err" || true
    scrape "$A/upf-metrics$1-after.prom"
    demo_info "iperf3 run '$1': $(jq -r '"\(.end.sum.bits_per_second // "?") bps, lost \(.end.sum.lost_packets // "?")/\(.end.sum.packets // "?")\(if .error then ", error: " + .error else "" end)"' "$A/iperf$1.json" 2>/dev/null || echo 'no JSON')"
}
# The 201 and smfd's install, then at least 30 s from the 201 before the end,
# so a late second PCF create is counted.
wait_actuation() {
    wait_soft gnb-east 'audit #[0-9]+: ActuationSucceeded \(fair-1\)' "$timeout_s"
    actuated_at="$(date +%s)"
    wait_soft smf 'Installed PCF PCC rule PccRule-af-' 60
}
actuated_at=""
hold_after_actuation() {
    [ -n "$actuated_at" ] || return 0
    local left=$((actuated_at + 30 - $(date +%s)))
    if [ "$left" -gt 0 ]; then sleep "$left"; fi
}

case "$arm" in
    arbitrated)
        burst ""
        wait_actuation
        run_iperf ""
        hold_after_actuation ;;
    no-agents|off)
        burst ""
        # Time for the contest to have run, had the mode or the kill switch not
        # held it.
        sleep 30
        run_iperf "" ;;
    runtime-switch)
        burst "-1"
        sleep 15
        run_iperf "-1"
        cli_east "$A/set.txt" demo d446b-agent-mbr set mode=arbitrated
        cat "$A/set.txt"
        wait_soft gnb-east 'audit: mode no-agents -> arbitrated from nr-cli' 30
        burst "-2"
        wait_actuation
        run_iperf "-2"
        hold_after_actuation ;;
esac
capture
cli_east "$A/agent-audit.json" agent-audit --json
cli_east "$A/demo-metrics.prom" demo metrics
echo "ended=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$A/meta.txt"

rc=0
d446b_verdict "$A" "$arm" || rc=$?
if [ "$rc" = 0 ]; then
    demo_info "D446B $arm: every item holds (evidence in $A)"
else
    demo_info "D446B $arm: FAIL (evidence in $A, verdict.txt)"
fi
exit "$rc"
