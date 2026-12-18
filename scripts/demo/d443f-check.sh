#!/usr/bin/env bash
# scripts/demo/d443f-check.sh: demo D443F, compute-aware UPF selection with a
# co-located EAS (nextgsim#476), on nextgcore's compose stack
# docker/rust/docker-compose.demo-d443f.yml (#476 P6).
#
#   NEXTGCORE_DIR=../nextgcore NEXTGCORE_TAG=<tag> NEXTGSIM_TAG=<tag> \
#     scripts/demo/d443f-check.sh <arm>
#
# The stack: smfd with the pool upf-b,upf-a; upf-a with eas-a on dn-a, upf-b
# with eas-b on dn-b (each UPF --max-sessions 10, each reading its EAS's load
# file); eesd mapping a request's source (the UPF that masqueraded it) to that
# UPF's data network. The UEs are in the compose profile `ues` and are started
# by this check, the tenant first and then the demo UE, each after its gate.
#
# Arms (plan §8):
#   colocated-eas  The demo. Load act (SIGUSR1 to eas-a: avlComp 50 -> 5), gated
#                  on upfd-a's and smfd's LCI metric=90; the tenant UE (to upf-b),
#                  gated on smfd's LCI peer=upf-b metric=10; the demo UE; 10 jobs.
#                  Must show: the demo UE on upf-b, its jobs on eas-b, >= 8/10 ok.
#   sessions       The baseline: upfd sends occupancy only. After the load act, a
#                  12 s wait (a heartbeat and a margin) instead of the LCI gate.
#                  Must show: upf-a's load stays 0, the demo UE on upf-a, its jobs
#                  on eas-a, >= 8/10 answered late (compute=20ms > 15 ms).
#   order-flip     colocated-eas with the pool upf-a,upf-b: still upf-b.
#   switch         colocated-eas, then both UPFs and smfd restarted in sessions
#                  with eas-a's load unchanged, the UEs restarted: the demo UE on
#                  upf-a (two phases, phase1/ and phase2/).
#   upf-b-down     The load act, then upf-b stopped until smfd marks it down; the
#                  demo UE alone: upf-a (reason=only-associated), eas-a.
#   off            D443F_MODE=off: no d443f block, no load file. No d443f line,
#                  banner or metric anywhere; both UEs still get sessions and the
#                  10 jobs end.
#   gates          D443F_MODE=bogus: smfd, upfd, eesd and nr-she-eas each refuse
#                  to start with `unknown mode "bogus" for demo "d443f-compute-upf"`.
#   caps           No listener the demo adds (each NF's `ss -ltnu`, on against
#                  off), the load file read-only in its UPF, each EAS's own uid
#                  and volume.
# Every arm but gates and caps ends in d443f-verdict.sh's verdict: the
# behaviour (B1-B4) and the evidence chain (C1-C7), both always evaluated. A gate
# that times out is a failure but does not stop the run: the verdict still says
# what happened.
#
# Revert arms (D443F_REVERT, each must FAIL; d443f-reverts.sh runs them):
#   no-edn-map          (colocated-eas) eesd without ees.edn_policy: the AC
#                       profile's order picks eas-a, which upf-b cannot reach.
#   single-upf          (colocated-eas) the pool is upf-b alone.
#   garbage-load        (colocated-eas) after the LCI gate, eas-a is SIGSTOPped
#                       (so its refresh cannot repair the file) and its load file
#                       replaced by a malformed one: upfd-a falls back to occupancy.
#   no-compute-feature  (order-flip) smfd from D443F_REVERT_SMF_IMAGE, an image
#                       built without the compute-aware-upf feature, with no
#                       d443f block.
# Each changes the stack only (an override file, an env value, an act); the
# verdict is the arm's own.
#
# Images: nextgcore-rust/<nf>:$NEXTGCORE_TAG with the 6G profile's features
# (smfd and upfd also demo-d443f-compute-upf, eesd demo-d443a-edge-budget and
# demo-d443f-compute-upf); nextgsim-gnb:$NEXTGSIM_TAG; nextgsim-ue:$NEXTGSIM_TAG
# with nr-ue (demo-d443a-edge-budget), nr-cli and nr-she-eas
# (demo-d443f-compute-upf), nextgcore's Dockerfile.ue-d443a.
#
# Environment:
#   NEXTGCORE_DIR   nextgcore checkout (default: ../nextgcore beside this repo)
#   NEXTGSIM_DIR    nextgsim checkout the UEs mount config/ from (default: this repo)
#   NEXTGCORE_TAG, NEXTGSIM_TAG   image tags (read by the compose file)
#   DEMO_D443F_NET, DEMO_D443F_DN_A_NET, DEMO_D443F_DN_B_NET   the networks
#   DEMO_ARTEFACTS  evidence root (default /tmp/demo-artefacts); this arm's go to
#                   $DEMO_ARTEFACTS/<arm>[+<revert>]/
#   D443F_REVERT, D443F_REVERT_SMF_IMAGE   a revert arm (above)
#   D443F_KEEP=1    leave the stack running afterwards
# Evidence: logs/ (every service, whole run), the phase's logs (<svc>.log, from
# the phase's start), metrics/ (smf, upf-a, upf-b, ees before and after each
# act), load-<act>.txt, ps-list.txt, rtt.csv, behaviour.txt, chain.txt,
# verdict.txt and meta.txt.
# Exit status: 0 when the arm holds, 1 otherwise (DEMO CHECK FAILED: ...).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"
# shellcheck source=scripts/demo/d443f-verdict.sh
. "$here/d443f-verdict.sh"

arms="colocated-eas|sessions|order-flip|switch|upf-b-down|off|gates|caps"
arm="${1:-}"
case "$arm" in
    colocated-eas | sessions | order-flip | switch | upf-b-down | off | gates | caps) ;;
    *) demo_fail "usage: $0 $arms (D443F_REVERT=<revert> for a revert arm)"; exit 1 ;;
esac
revert="${D443F_REVERT:-}"
case "$revert" in
    "") ;;
    no-edn-map | single-upf | garbage-load)
        [ "$arm" = colocated-eas ] || { demo_fail "D443F_REVERT=$revert runs under colocated-eas, not $arm"; exit 1; } ;;
    no-compute-feature)
        [ "$arm" = order-flip ] || { demo_fail "D443F_REVERT=$revert runs under order-flip, not $arm"; exit 1; }
        [ -n "${D443F_REVERT_SMF_IMAGE:-}" ] \
            || { demo_fail "D443F_REVERT=no-compute-feature needs D443F_REVERT_SMF_IMAGE (an smfd image without compute-aware-upf)"; exit 1; } ;;
    *) demo_fail "unknown D443F_REVERT '$revert' (no-edn-map, single-upf, garbage-load, no-compute-feature)"; exit 1 ;;
esac

d="${NEXTGCORE_DIR:-$here/../../../nextgcore}"
NEXTGCORE_DIR="$(cd "$d" && pwd)" || { demo_fail "NEXTGCORE_DIR=$d is not a directory"; exit 1; }
# Absolute before the cd below: compose resolves a relative NEXTGSIM_DIR against
# the compose file's directory.
d="${NEXTGSIM_DIR:-$here/../..}"
NEXTGSIM_DIR="$(cd "$d" && pwd)" || { demo_fail "NEXTGSIM_DIR=$d is not a directory"; exit 1; }
export NEXTGSIM_DIR
compose_dir="$NEXTGCORE_DIR/docker/rust"
file=docker-compose.demo-d443f.yml
[ -f "$compose_dir/$file" ] || { demo_fail "no $file under $compose_dir (nextgcore#476 P6)"; exit 1; }

A="$DEMO_ARTEFACTS/$arm${revert:++$revert}"
mkdir -p "$A"
A="$(cd "$A" && pwd)"
# Whatever an earlier run of this arm left: its verdict must not be read as this one's.
find "$A" -mindepth 1 -delete
DEMO_ARTEFACTS="$A"
mkdir -p "$A/logs" "$A/metrics"

# The stack's knobs, for this arm. The UEs' profile is on, so the model has
# every service (and `config --services` lists the UEs); the stack is started
# by name without them.
export COMPOSE_PROFILES=ues
export EAS_A_ARGS="--load 5" EAS_B_ARGS=""
export D443F_UPF_ORDER=upf-b,upf-a D443F_MODE=colocated-eas
case "$arm" in
    sessions) D443F_MODE=sessions ;;
    order-flip) D443F_UPF_ORDER=upf-a,upf-b ;;
    off) D443F_MODE=off ;;
    gates) D443F_MODE=bogus ;;
esac
[ "$revert" = single-upf ] && D443F_UPF_ORDER=upf-b

cd "$compose_dir"
overrides=()
case "$revert" in
    no-edn-map)
        # ees.yaml.in without its ees.edn_policy block, over the template the
        # configs service renders.
        sed '/^  edn_policy:/,/^demo:/{/^demo:/!d;}' configs/demo-d443f/ees.yaml.in > "$A/ees.yaml.in"
        if grep -q edn_policy "$A/ees.yaml.in" || ! grep -q '^demo:' "$A/ees.yaml.in"; then
            demo_fail "no-edn-map: could not drop ees.edn_policy from configs/demo-d443f/ees.yaml.in"; exit 1
        fi
        printf 'services:\n  configs:\n    volumes:\n      - %s/ees.yaml.in:/src/d443f/ees.yaml.in:ro\n' "$A" > "$A/override.yml"
        overrides=("$A/override.yml") ;;
    no-compute-feature)
        printf 'services:\n  smf:\n    image: %s\n    environment:\n      D443F_MODE: "off"\n' \
            "$D443F_REVERT_SMF_IMAGE" > "$A/override.yml"
        overrides=("$A/override.yml") ;;
esac
demo_compose_init "$file" "${overrides[@]}"

net="$(d443f_net)"
pool=()
IFS=, read -r -a pool <<< "$D443F_UPF_ORDER"
stack=()
while read -r s; do stack+=("$s"); done < <(demo_compose config --services | grep -vx -e ue -e ue-tenant)
[ "${#stack[@]}" -gt 0 ] || { demo_fail "docker compose config listed no service"; exit 1; }

# --- evidence and teardown ------------------------------------------------------
# Strip the ANSI colours nextgsim's tracing writes (BSD and GNU awk alike).
nocolor() { awk '{ gsub(/\033\[[0-9;]*m/, ""); print }'; }
logs_of() { # SERVICE OUT [SINCE]
    if [ -n "${3:-}" ]; then
        demo_compose logs --no-color --since "$3" "$1" 2>&1 | nocolor > "$2" || true
    else
        demo_compose logs --no-color "$1" 2>&1 | nocolor > "$2" || true
    fi
}
# shellcheck disable=SC2329  # reached through the EXIT trap
capture() {
    local s
    for s in $(demo_compose config --services); do logs_of "$s" "$A/logs/$s.log"; done
}
meta() {
    local img
    {
        echo "arm=$arm revert=${revert:-none} mode=$D443F_MODE pool=$D443F_UPF_ORDER net=$net"
        echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "nextgcore=$(git -C "$NEXTGCORE_DIR" rev-parse HEAD 2>/dev/null || echo ?)$(git -C "$NEXTGCORE_DIR" diff --quiet HEAD -- 2>/dev/null || echo ' (modified)')"
        echo "nextgsim=$(git -C "$NEXTGSIM_DIR" rev-parse HEAD 2>/dev/null || echo ?)$(git -C "$NEXTGSIM_DIR" diff --quiet HEAD -- 2>/dev/null || echo ' (modified)')"
        demo_compose config --images 2>/dev/null | sort -u | while read -r img; do
            echo "image $img $(docker image inspect -f '{{.Id}}' "$img" 2>/dev/null || echo absent)"
        done
    } > "$A/meta.txt"
}
# shellcheck disable=SC2329  # the EXIT trap
teardown() {
    capture
    if [ "${D443F_KEEP:-}" != 1 ]; then
        demo_compose down -v --remove-orphans >/dev/null 2>&1 || true
    fi
}

# --- helpers --------------------------------------------------------------------
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
failures=0
# A compose call an act needs: its failure is a named check failure.  WHAT ARGS...
act() {
    local what="$1"
    shift
    demo_compose "$@" > "$A/act.log" 2>&1 \
        || { cat "$A/act.log" >&2; demo_fail "$what: docker compose $* failed"; return 1; }
}
# Poll until SERVICE logs ERE after SINCE (RFC 3339). A timeout is a failure,
# counted, but the run goes on to its verdict.         SINCE SERVICE ERE SECS WHAT
gate() {
    local t="$1" svc="$2" re="$3" secs="$4" what="$5" f deadline
    f="$A/wait-$svc.log"
    deadline=$(( $(date +%s) + secs ))
    while :; do
        logs_of "$svc" "$f" "$t"
        if grep -qE -- "$re" "$f"; then
            demo_info "gate: $what"
            return 0
        fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
            tail -5 "$f" >&2
            demo_fail "gate: $what: $svc logged no /$re/ within ${secs}s" || true
            failures=$((failures + 1))
            printf 'FAIL gate: %s: %s logged no /%s/ within %ss\n' "$what" "$svc" "$re" "$secs" >> "$A/gates.txt"
            return 0
        fi
        sleep 2
    done
}
# A named check outside the gates and the verdict.     OK? MESSAGE
# 0 if CMD... succeeds, else 1: check's first argument.
ok_if() { if "$@"; then echo 0; else echo 1; fi; }
check() {
    if [ "$1" = 0 ]; then
        demo_info "$2"
        printf 'PASS %s\n' "$2" >> "$A/checks.txt"
    else
        demo_fail "$2" || true
        printf 'FAIL %s\n' "$2" >> "$A/checks.txt"
        failures=$((failures + 1))
    fi
}
scrape() { # SERVICE OUT
    local url=http://127.0.0.1:9090/metrics
    [ "$1" = ees ] && url="http://$net.31:9090/metrics"
    demo_compose exec -T "$1" curl -s --max-time 5 "$url" > "$2" 2>&1 || true
}
scrape_all() { # TAG
    local s
    for s in smf upf-a upf-b ees; do scrape "$s" "$A/metrics/$1-$s.txt"; done
}
load_file() { # ACT: both views of eas-a's load file
    {
        echo "# eas-a (writer)"
        demo_compose exec -T eas-a cat /run/d443f/eas-load 2>&1 || true
        echo "# upf-a (reader, ro)"
        demo_compose exec -T upf-a cat /run/d443f/eas-load 2>&1 || true
    } > "$A/load-$1.txt"
}
# SECS OUT CMD...: CMD with its output in OUT, killed after SECS (macOS has no timeout(1)).
bounded() {
    local secs="$1" out="$2" pid i=0
    shift 2
    "$@" > "$out" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$i" -ge "$secs" ]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            return 124
        fi
        sleep 1
        i=$((i + 1))
    done
    wait "$pid"
}

up_stack() {
    demo_info "up: ${#stack[@]} services, mode $D443F_MODE, pool $D443F_UPF_ORDER${revert:+, revert $revert}"
    if ! demo_compose up -d "${stack[@]}" > "$A/up.log" 2>&1; then
        tail -30 "$A/up.log" >&2
        demo_fail "the stack did not come up (up.log)"
        exit 1
    fi
}
# The stack is ready: smfd associated with every UPF of its pool, both EASes
# registered, and (unless off) every d443f NF on in MODE.     SINCE MODE
ready() {
    local t="$1" mode="$2" p s ip
    for p in "${pool[@]}"; do
        ip="$(d443f_ere "$(d443f_upf_ip "$p")")"
        gate "$t" smf "PFCP association established with ${ip}:8805" 180 "smfd associated with $p"
    done
    for s in eas-a eas-b; do gate "$t" "$s" "EAS-REG eas=$s registrationId=" 180 "$s registered"; done
    if [ "$mode" != off ]; then
        for s in smf upf-a upf-b ees eas-a eas-b; do
            gate "$t" "$s" "DEMO MODE ACTIVE: ([a-z0-9=-]+,)*d443f-compute-upf=${mode}(,|\$)" 30 "$s runs d443f-compute-upf=$mode"
        done
        for p in "${pool[@]}"; do gate "$t" smf "LCI peer=$p metric=[0-9]+ seq=" 30 "smfd has $p's first LCI"; done
    fi
}
run_jobs() {
    act "jobs: she-offload job count=$1" exec -T ue sh -c "nr-cli \$(nr-cli --dump | head -1) -e 'she-offload job count=$1'"
}
# The demo UE's PDU session, from the UE itself: ps-list and its tunnel's address.
ps_list() { # OUT
    # shellcheck disable=SC2016  # expanded by the UE container's sh
    demo_compose exec -T ue sh -c 'nr-cli $(nr-cli --dump | head -1) -e ps-list; ip -4 -o addr show uesimtun0' \
        > "$1" 2>&1 || true
}
# The phase's logs (from SINCE) and scrapes, for the verdict.    SINCE DIR TAG
phase_inputs() {
    local t="$1" dir="$2" tag="$3" s
    mkdir -p "$dir"
    for s in smf upf-a upf-b ees eas-a eas-b ue ue-tenant; do logs_of "$s" "$dir/$s.log" "$t"; done
    cp "$A/metrics/$tag-end-smf.txt" "$dir/metrics-smf.txt"
    cp "$A/metrics/$tag-end-upf-a.txt" "$dir/metrics-upf-a.txt"
    if [ -f "$A/metrics/$tag-before-load-upf-a.txt" ]; then
        cp "$A/metrics/$tag-before-load-upf-a.txt" "$dir/metrics-upf-a.before.txt"
    fi
}

# The load act and what follows it, by KIND (compute, sessions, upf-b-down).
load_act() { # KIND TAG
    local kind="$1" tag="$2" t b_ip
    scrape_all "$tag-before-load"
    load_file "$tag-before"
    demo_info "load: SIGUSR1 to eas-a (--load 5)"
    t="$(now)"
    act "load: SIGUSR1 to eas-a" kill -s USR1 eas-a
    gate "$t" eas-a 'LOAD eas=eas-a avlComp 50 -> 5' 30 "eas-a avlComp 50 -> 5"
    if [ "$kind" = sessions ]; then
        # No LCI change to wait for: one heartbeat (10 s) and a margin.
        sleep 12
    else
        gate "$t" upf-a 'LCI metric=90 lci_seq=[0-9]+ \(eas busy 90%' 30 "upfd-a LCI metric=90 (eas busy 90%)"
        gate "$t" smf 'LCI peer=upf-a metric=90 seq=[0-9]+' 30 "smfd LCI peer=upf-a metric=90"
    fi
    load_file "$tag-after"
    if [ "$revert" = garbage-load ]; then garbage_load; fi
    if [ "$kind" = upf-b-down ]; then
        b_ip="$(d443f_ere "$(d443f_upf_ip upf-b)")"
        demo_info "upf-b-down: stopping upf-b"
        t="$(now)"
        act "upf-b-down: stop upf-b" stop upf-b
        gate "$t" smf "Marking PFCP association with ${b_ip}:8805 as DOWN|PFCP association with ${b_ip}:8805 lost" 60 \
            "smfd marked upf-b down"
    fi
    scrape_all "$tag-after-load"
}
# garbage-load: eas-a stopped (its refresh would repair the file), then its load
# file replaced, atomically and as the EAS's uid, by a malformed one.
garbage_load() {
    local t cid vol img
    cid="$(demo_compose ps -q eas-a)"
    vol="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/d443f"}}{{.Name}}{{end}}{{end}}' "$cid")"
    img="$(docker inspect -f '{{.Config.Image}}' "$cid")"
    [ -n "$vol" ] || { demo_fail "garbage-load: eas-a has no /run/d443f volume"; exit 1; }
    demo_info "garbage-load: SIGSTOP to eas-a, a malformed load file in $vol"
    t="$(now)"
    act "garbage-load: SIGSTOP to eas-a" kill -s STOP eas-a
    # shellcheck disable=SC2016  # expanded by the helper container's sh
    docker run --rm --network none -u 65531:65531 -v "$vol:/run/d443f" --entrypoint sh "$img" -c \
        'printf "avl_comp=five capacity=50 ts=%s\n" "$(date +%s)" > /run/d443f/.junk && mv /run/d443f/.junk /run/d443f/eas-load' \
        || { demo_fail "garbage-load: could not write the malformed load file"; exit 1; }
    load_file garbage
    gate "$t" upf-a 'LCI metric=0 lci_seq=[0-9]+ \(eas load unusable: malformed' 30 "upfd-a fell back (malformed)"
    gate "$t" smf 'LCI peer=upf-a metric=0 seq=[0-9]+' 30 "smfd LCI peer=upf-a metric=0"
}
# The tenant, then the demo UE, then 10 jobs. KIND TAG
ues_and_jobs() {
    local kind="$1" tag="$2" t ip
    if [ "$kind" != upf-b-down ]; then
        demo_info "tenant UE"
        t="$(now)"
        act "start ue-tenant" up -d --no-deps ue-tenant
        gate "$t" ue-tenant 'PDU Session [0-9]+ established with IP' 60 "the tenant has a PDU session"
        if [ "$D443F_MODE" != off ]; then
            gate "$t" smf 'LCI peer=upf-b metric=10 seq=[0-9]+' 30 "smfd LCI peer=upf-b metric=10 (the tenant's session)"
        fi
    fi
    demo_info "demo UE"
    t="$(now)"
    act "start ue" up -d --no-deps ue
    gate "$t" ue 'PDU Session [0-9]+ established with IP' 60 "the demo UE has a PDU session"
    gate "$t" ue 'EEC eec-d443f-ue1 -> EES' 60 "the demo UE's EEC is up"
    ps_list "$A/ps-list${tag:+-$tag}.txt"
    logs_of ue "$A/wait-ue.log" "$t"
    ip="$(d443f_ue_ip "$A/wait-ue.log")"
    if [ -n "$ip" ] && grep -q "inet $(d443f_ere "$ip")/" "$A/ps-list${tag:+-$tag}.txt"; then
        check 0 "the demo UE's address $ip is on its uesimtun0"
    else
        check 1 "the demo UE's logged address '${ip:-none}' is not on its uesimtun0 (ps-list.txt)"
    fi
    demo_info "10 jobs"
    t="$(now)"
    run_jobs 10 || failures=$((failures + 1))
    gate "$t" ue 'JOB job=10 ' 60 "the 10th job ended"
}
# One verdict phase. With carry-load, eas-a's LOAD line and eesd's banner of an
# earlier phase are this phase's too (switch restarts neither: eas-a's load
# must stand into phase 2, as load-switch.txt shows, avl_comp=5, and eesd
# behaves the same in both modes).
#                           SINCE KIND TAG DIR [carry-load]
verdict() {
    local t="$1" kind="$2" tag="$3" dir="$4"
    scrape_all "$tag-end"
    phase_inputs "$t" "$dir" "$tag"
    if [ "${5:-}" = carry-load ]; then
        logs_of eas-a "$A/logs/eas-a.now.log"
        logs_of ees "$A/logs/ees.now.log"
        { grep -h 'LOAD eas=eas-a avlComp 50 -> 5' "$A/logs/eas-a.now.log" || true; cat "$dir/eas-a.log"; } > "$dir/eas-a.log.new"
        { grep -h 'DEMO MODE ACTIVE' "$A/logs/ees.now.log" || true; cat "$dir/ees.log"; } > "$dir/ees.log.new"
        mv "$dir/eas-a.log.new" "$dir/eas-a.log"
        mv "$dir/ees.log.new" "$dir/ees.log"
    fi
    d443f_verdict "$dir" "$kind" "$D443F_UPF_ORDER" || failures=$((failures + 1))
}
# The arm's verdict.txt and exit status.
finish() {
    {
        echo "arm=$arm revert=${revert:-none} mode=$D443F_MODE pool=$D443F_UPF_ORDER"
        if [ "$failures" -eq 0 ]; then echo PASS; else echo "FAIL ($failures)"; fi
        cat "$A/gates.txt" "$A/checks.txt" 2>/dev/null || true
        if [ -d "$A/phase1" ]; then
            for p in phase1 phase2; do echo "--- $p"; cat "$A/$p/verdict.txt" 2>/dev/null || echo "no verdict"; done
        elif [ -f "$A/behaviour.txt" ]; then
            grep -h '^FAIL' "$A/behaviour.txt" "$A/chain.txt" || true
        fi
    } > "$A/verdict.txt.new"
    # The phase verdict (d443f_verdict) wrote $A/verdict.txt for one-phase arms.
    if [ -f "$A/verdict.txt" ] && [ ! -d "$A/phase1" ]; then
        { cat "$A/verdict.txt.new"; echo "--- phase"; cat "$A/verdict.txt"; } > "$A/verdict.txt.all"
        mv "$A/verdict.txt.all" "$A/verdict.txt"
        rm -f "$A/verdict.txt.new"
    else
        mv "$A/verdict.txt.new" "$A/verdict.txt"
    fi
    if [ "$failures" -eq 0 ]; then
        demo_info "D443F $arm${revert:+ (revert $revert)}: PASS ($A)"
        exit 0
    fi
    demo_fail "D443F $arm${revert:+ (revert $revert)}: $failures failure(s); see $A/verdict.txt" || true
    exit 1
}

# --- the arms -------------------------------------------------------------------
demo_assert_private
meta
trap teardown EXIT

case "$arm" in
gates)
    # The one-shots and the NRF (eesd's entry waits for its JWKS); then each
    # demo NF alone, with its config rendered in mode bogus.
    act "gates: the NRF" up -d nrf d443f-load-dirs
    for s in smf upf-a ees eas-a; do
        rc=0
        bounded 120 "$A/gates-$s.log" demo_compose run --rm --no-deps -T "$s" || rc=$?
        if [ "$rc" -ne 0 ] && grep -qF 'unknown mode "bogus" for demo "d443f-compute-upf"' "$A/gates-$s.log"; then
            check 0 "gates: $s refuses mode bogus (exit $rc)"
        else
            tail -5 "$A/gates-$s.log" >&2
            check 1 "gates: $s did not refuse mode bogus with 'unknown mode \"bogus\" for demo \"d443f-compute-upf\"' (exit $rc)"
        fi
    done
    finish ;;
caps)
    t0="$(now)"
    up_stack
    ready "$t0" "$D443F_MODE"
    for u in upf-a upf-b; do
        out="$(demo_compose exec -T "$u" sh -c 'touch /run/d443f/caps-probe' 2>&1 || true)"
        case "$out" in
            *"Read-only file system"*) check 0 "caps: $u cannot write its EAS's load file directory (read-only)" ;;
            *) check 1 "caps: $u wrote to /run/d443f or failed otherwise: $out" ;;
        esac
    done
    for pair in eas-a:65531:eas-load-a:eas-load-b eas-b:65532:eas-load-b:eas-load-a \
        upf-a:0:eas-load-a:eas-load-b upf-b:0:eas-load-b:eas-load-a; do
        IFS=: read -r s uid own other <<< "$pair"
        mounts="$(docker inspect -f '{{range .Mounts}}{{.Name}}:{{.Destination}}:{{.RW}} {{end}}' "$(demo_compose ps -q "$s")")"
        echo "$s $mounts" >> "$A/caps-mounts.txt"
        want=true
        case "$s" in upf-*) want=false ;; esac
        case " $mounts" in
            *"_$other:"*) check 1 "caps: $s mounts $other ($mounts)" ;;
            *"_$own:/run/d443f:$want "*) check 0 "caps: $s mounts only $own at /run/d443f (rw=$want)" ;;
            *) check 1 "caps: $s does not mount $own at /run/d443f with rw=$want ($mounts)" ;;
        esac
        if [ "$uid" != 0 ]; then
            # shellcheck disable=SC2016  # awk's own $2
            got="$(demo_compose exec -T "$s" awk '/^Uid:/ { print $2 }' /proc/1/status 2>&1 || true)"
            check "$(ok_if [ "$got" = "$uid" ])" "caps: $s runs as uid $uid (got $got)"
            got="$(demo_compose exec -T "$s" stat -c '%u %a' /run/d443f/eas-load 2>&1 || true)"
            check "$(ok_if [ "$got" = "$uid 644" ])" "caps: $s's load file is uid $uid mode 644 (got $got)"
        fi
    done
    # Listeners, on and then off (the same NFs recreated with no d443f block).
    listeners() { # TAG
        local s
        for s in smf upf-a upf-b ees eas-a eas-b; do
            demo_compose exec -T "$s" ss -Hltnu 2>&1 \
                | awk '$5 !~ /^127\.0\.0\.11:/ { print $1, $5 }' | sort > "$A/listeners-$1-$s.txt" || true
        done
    }
    listeners on
    export D443F_MODE=off
    t1="$(now)"
    # --no-deps: without it compose re-runs the configs one-shot, which empties
    # the configs volume under the running NRF and so detaches the NRF's
    # cca-trusted mount; every EAS recreated after that is refused
    # invalid_client (NextgCoreLab/nextgcore#2463).
    act "caps: the d443f NFs recreated with no d443f block" up -d --no-deps --force-recreate smf upf-a upf-b ees eas-a eas-b
    for p in "${pool[@]}"; do
        ip="$(d443f_ere "$(d443f_upf_ip "$p")")"
        gate "$t1" smf "PFCP association established with ${ip}:8805" 120 "smfd re-associated with $p (off)"
    done
    for s in eas-a eas-b; do
        gate "$t1" "$s" 'job listener on' 60 "$s is listening (off)"
        gate "$t1" "$s" "EAS-REG eas=$s registrationId=" 60 "$s registered again (off)"
    done
    listeners off
    for s in smf upf-a upf-b ees eas-a eas-b; do
        if [ -s "$A/listeners-on-$s.txt" ] && diff "$A/listeners-off-$s.txt" "$A/listeners-on-$s.txt" > "$A/listeners-diff-$s.txt"; then
            check 0 "caps: $s listens on the same sockets with d443f on and off ($(tr '\n' ' ' < "$A/listeners-on-$s.txt"))"
        else
            check 1 "caps: $s's listeners differ with d443f on (listeners-diff-$s.txt)"
        fi
    done
    finish ;;
off)
    t0="$(now)"
    up_stack
    ready "$t0" off
    load_act sessions main
    ues_and_jobs sessions main
    scrape_all main-end
    for s in smf upf-a upf-b ees eas-a eas-b ue ue-tenant; do logs_of "$s" "$A/$s.log" "$t0"; done
    for s in smf upf-a upf-b ees eas-a eas-b; do
        n="$(d443f_count 'd443f-compute-upf' "$A/$s.log")"
        check "$(ok_if [ "$n" -eq 0 ])" "off: $s logged $n d443f-compute-upf line(s)"
    done
    for s in smf upf-a upf-b ees; do
        n="$(d443f_count 'd443f' "$A/metrics/main-end-$s.txt")"
        m="$(d443f_count '' "$A/metrics/main-end-$s.txt")"
        check "$(ok_if [ "$((n == 0 && m > 0))" = 1 ])" "off: $s's /metrics ($m lines) has $n d443f series"
    done
    out="$(demo_compose exec -T eas-a sh -c 'test -e /run/d443f/eas-load && echo present || echo absent' 2>&1 || true)"
    check "$(ok_if [ "$out" = absent ])" "off: eas-a writes no load file ($out)"
    n="$(d443f_count 'DEMO MODE ACTIVE: d443a-edge-budget=static$' "$A/ees.log")"
    check "$(ok_if [ "$n" -ge 1 ])" "off: eesd keeps D443A's static mode alone"
    for u in ue ue-tenant; do
        ip="$(d443f_ue_ip "$A/$u.log")"
        check "$(ok_if [ -n "$ip" ])" "off: $u has a PDU session (${ip:-none})"
    done
    n="$(d443f_count 'JOB job=10 ' "$A/ue.log")"
    check "$(ok_if [ "$n" -ge 1 ])" "off: the demo UE's 10 jobs ended"
    ip="$(d443f_ue_ip "$A/ue.log")"
    where="$(sed -n "s/.*PFCP Session Establishment: UPF=\([0-9.]*\):[0-9]*, UE IP=$(d443f_ere "${ip:-none}")\$/\1/p" "$A/smf.log" | tail -1)"
    demo_info "off: the demo UE is on $(d443f_upf_name "${where:-?}") (${where:-?}): the demo is off, so not compute-aware"
    finish ;;
switch)
    t0="$(now)"
    up_stack
    ready "$t0" colocated-eas
    load_act compute p1
    ues_and_jobs compute p1
    verdict "$t0" compute p1 "$A/phase1"
    demo_info "switch: sessions, eas-a's load unchanged"
    load_file switch
    export D443F_MODE=sessions
    t1="$(now)"
    act "switch: remove the UEs" rm -sf ue ue-tenant
    act "switch: restart the UPFs in sessions" up -d --no-deps --force-recreate upf-a upf-b
    t2="$(now)"
    act "switch: restart smfd in sessions" up -d --no-deps --force-recreate smf
    for p in "${pool[@]}"; do
        ip="$(d443f_ere "$(d443f_upf_ip "$p")")"
        gate "$t2" smf "PFCP association established with ${ip}:8805" 120 "smfd re-associated with $p"
        gate "$t2" smf "LCI peer=$p metric=[0-9]+ seq=" 30 "smfd has $p's first LCI after the restart"
    done
    for s in smf upf-a upf-b; do
        gate "$t1" "$s" 'DEMO MODE ACTIVE: ([a-z0-9=-]+,)*d443f-compute-upf=sessions(,|$)' 30 "$s runs sessions"
    done
    ues_and_jobs sessions p2
    verdict "$t1" sessions p2 "$A/phase2" carry-load
    finish ;;
*)
    kind=compute
    case "$arm" in sessions) kind=sessions ;; upf-b-down) kind=upf-b-down ;; esac
    t0="$(now)"
    up_stack
    ready "$t0" "$D443F_MODE"
    load_act "$kind" main
    ues_and_jobs "$kind" main
    verdict "$t0" "$kind" main "$A"
    finish ;;
esac
