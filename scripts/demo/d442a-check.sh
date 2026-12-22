#!/usr/bin/env bash
# scripts/demo/d442a-check.sh: demo D442A, the drone sensing story's Act 1
# (nextgsim#469 S3). senfd tracks a drone (the UE on its route) from the two
# gNBs' SEN2 reports, hands it from west to east, and validates itself against
# the UE's ground truth, which the AF feeds back as assistance.
#
#   d442a-check.sh ARM
#
# ARM, each with its positive signature (d442a_score.py names every failure):
#   story             one truth-associated objectId ($OID), the selection chain
#                     {west} -> {west,east} -> {east} once each, validation PASS
#                     with n >= 30 per phase and its sums matching the epoch
#                     lines, a prediction PASS and none FAIL, S-P notifies
#                     with $OID >= E - 5, one ENTERING and one LEAVING, east's
#                     ACTIVATE before its first report, no UE identity in senf's
#                     log, the SEN2 capture or the Nsenf bodies.
#   biased            gnb-east switched to biased at runtime (nr-cli, after both
#   overconfident     setups, before the UE). biased fails {east} on acc_* and
#                     {west,east} on cov95 (east's bias fuses into the overlap),
#                     with still one truth-associated id. overconfident: the
#                     false precision reaches senfd's output, an {east} ellipse
#                     at most 0.8 of {west}'s (median semiMajor); its {east}
#                     cov95 verdict and any track split are recorded, not
#                     asserted.
#   runtime-switch    honest, then gnb-east biased 60 s into the flight: east's
#                     range error is ~0 before and ~+2 m from the next report.
#   per-sene | static-selection | hold | one-of-one
#                     senf's demo mode (D442A_SENF_MODE): two associated ids;
#                     no predicted-entry/exit; prediction FAIL; a ghost confirmed.
#   no-assistance     the AF without --truth: no assistance, no validation PASS,
#                     tracking unchanged.
#   senf-restart      senf restarted mid-flight: a second `SENF started with no
#                     track state` (senfd logs one at every start), the drone
#                     truth-associated and confirmed in each senfd life, and
#                     S-P notifies again after the restart (the AF subscribes
#                     again on SUBSCRIPTION_NOT_FOUND). senfd numbers objects
#                     from 1 in each life, so each life is associated apart.
#   east-restart      gnb-east restarted inside {west,east}: a second east setup
#                     there and still one truth-associated objectId.
#   unlisted          gnb-east as sene_id east-unlisted: 403 SENE_NOT_ALLOWED,
#                     west still tracks.
#   off SIDE SHAPE    SIDE gnb or senf; SHAPE demo-disabled (demo.enabled false),
#                     key-disabled (the key's enabled false) or key-absent (no
#                     key). The UE still flies (the positive stimulus). gnb: no
#                     d442a line, the base SEN2 setups, and no report senses the
#                     drone (the Echo is the demo). senf: SEN2, Nsenf and the
#                     NRF registration are platform behaviour, so the gNBs set
#                     up and the AF subscribes; every assistance POST meets 404,
#                     capture_path is ignored with a WARN and nothing is
#                     captured (C8's off checks), and the drone is still tracked.
#   off-gnb | off-senf | off-both
#                     the same with demo.enabled false on both gNBs, C7's
#                     D442A_SENF_MODE=off (no demo block), or both.
#   switch            gnb-east set to biased at runtime (and a bogus mode
#                     refused, the mode unchanged), then restarted: it is honest
#                     again (a restart loses a runtime change).
#   invalid           gnb-east configured with mode bogus refuses to start.
#
# Stack: nextgcore's docker-compose.demo-n2ho.yml, its docker-compose.demo-d442a.yml
# (C7: senf, the AF, each gNB's NRF certificate and AF instance id) and
# scripts/demo/d442a.compose.yml (the gNBs and the UE on config/demo-d442a/).
# Staged up (plan §7.1): everything but the UE; both `SEN2 setup sene=<x>`
# lines and both `AF: SUBSCRIBED` lines; then the UE. The run ends
# D442A_RUN_S after the UE starts, and is captured into $DEMO_ARTEFACTS/d442a/ARM.
#
# Runbook (no CI job; on demand, evidence to files):
#   nextgcore: build the n2ho images at NEXTGCORE_TAG, and senf and the AF as
#     docker-compose.demo-d442a.yml's header says (senfd with
#     demo-d442a-senf-tracking, nextgcore-sbi's nsenf_af_probe example).
#   nextgsim:  cargo build --release --locked -p nextgsim-gnb \
#                --features demo-d442a-senf-tracking --bin nr-gnb
#              cargo build --release --locked -p nextgsim-cli --bin nr-cli
#              and the gNB image tagged nextgsim-gnb:$D442A_TAG.
#   export NEXTGCORE_DIR=$PWD/nextgcore DEMO_ARTEFACTS=/tmp/demo-artefacts DEMO_SEED=1
#   scripts/demo/d442a-check.sh story            # then each arm above
#   for i in $(seq 1 10); do DEMO_SEED=$i scripts/demo/d442a-check.sh story || break; done
#   Reverts (nextgsim code, through revert-run.sh):
#     revert-run.sh --expect 'first echo from RLS' scripts/demo/reverts/442a-echo.patch -- scripts/demo/d442a-check.sh story
#     revert-run.sh --expect 'first echo from RLS' scripts/demo/reverts/442a-rls-handles.patch -- scripts/demo/d442a-check.sh story
#     revert-run.sh --expect 'validation {east}' scripts/demo/reverts/442a-frame.patch -- scripts/demo/d442a-check.sh story
#
# Environment:
#   NEXTGCORE_DIR       nextgcore checkout (default ../nextgcore beside this repo)
#   DEMO_ARTEFACTS      where the capture goes (default /tmp/demo-artefacts)
#   DEMO_SEED           sen2.seed on both gNBs (default: fresh, recorded)
#   D442A_TAG           the gNB image tag (default d442a)
#   NR_CLI              nr-cli to copy into a gNB (default binaries/nr-cli; the
#                       runtime arms need it)
#   D442A_SETUP_WAIT_S  wait for each SEN2 setup (default 120: the NRF, the
#                       token and senf's healthcheck come first)
#   D442A_RUN_S         the run, from the UE's start (default 140: the route ends
#                       at 110 s, the {east} phase at ~130 s)
#   D442A_KEEP=1        leave the stack running
#   D442A_DRY_RUN=1     no docker: stage the arm's configs, check them, print the plan
# Exit status: 0 the arm's signature holds; 1 DEMO CHECK FAILED: <reason>;
# 2 usage; 3 a harness error (the run cannot be scored: a late AF, no metrics).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"

usage() {
    cat >&2 <<'EOF'
usage: d442a-check.sh ARM
  story | biased | overconfident | runtime-switch | per-sene | static-selection | hold
  | one-of-one | no-assistance | senf-restart | east-restart | unlisted | switch | invalid
  | off <gnb|senf> <demo-disabled|key-disabled|key-absent> | off-gnb | off-senf | off-both
EOF
    exit 2
}

arm="${1:-}"
off_side="" off_shape=""
case "$arm" in
    story|biased|overconfident|runtime-switch|per-sene|static-selection|hold|one-of-one) ;;
    no-assistance|senf-restart|east-restart|unlisted|switch|invalid) ;;
    off)
        [ $# -eq 3 ] || usage
        off_side="$2" off_shape="$3"
        case "$off_side" in gnb|senf) ;; *) usage ;; esac
        case "$off_shape" in demo-disabled|key-disabled|key-absent) ;; *) usage ;; esac
        ;;
    off-gnb) off_side=gnb off_shape=demo-disabled ;;
    off-senf) off_side=senf off_shape=c7-off ;;
    off-both) off_side=both off_shape=demo-disabled ;;
    *) usage ;;
esac
case "$arm" in off) ;; *) [ $# -eq 1 ] || usage ;; esac
label="$arm"
if [ "$arm" = off ]; then label="off-$off_side-$off_shape"; fi

sim="$(cd "$here/../.." && pwd)"
core="${NEXTGCORE_DIR:-$sim/../nextgcore}"
demo_artefacts "${DEMO_ARTEFACTS:-/tmp/demo-artefacts}/d442a/$label"
src="$sim/config/demo-d442a"
core_cfg="$core/docker/rust/configs/demo-d442a"
score_py="$here/d442a_score.py"
nr_cli="${NR_CLI:-$sim/binaries/nr-cli}"
setup_wait="${D442A_SETUP_WAIT_S:-120}"
run_s="${D442A_RUN_S:-140}"
for v in "$setup_wait" "$run_s"; do
    case "$v" in '' | *[!0-9]*) echo "D442A_SETUP_WAIT_S and D442A_RUN_S must be decimal integers, got '$v'" >&2; exit 2 ;; esac
done
dry="${D442A_DRY_RUN:-0}"
case "$arm" in biased|overconfident|runtime-switch|switch)
    if [ "$dry" != 1 ] && [ ! -x "$nr_cli" ]; then
        echo "the $arm arm needs nr-cli at $nr_cli (NR_CLI)" >&2; exit 2
    fi ;;
esac

# The scorer's arm and the senf mode C7's entrypoint writes.
score_arm="$arm"
senf_mode=honest
case "$arm" in
    per-sene|static-selection|hold|one-of-one) senf_mode="$arm" ;;
    off|off-gnb|off-senf|off-both) score_arm=off ;;
esac
# C7's own off: D442A_SENF_MODE=off cuts senf.yaml's demo block.
case "$arm" in off-senf|off-both) senf_mode=off ;; esac

# --- staging ----------------------------------------------------------------
# set_exactly FILE ERE REPLACEMENT: rewrite the one line matching ERE, or fail:
# a config that drifted from what the harness expects never runs unedited.
set_exactly() {
    local f="$1" re="$2" to="$3" n
    n="$(grep -cE -- "$re" "$f" || true)"
    [ "$n" = 1 ] || { demo_fail "$(basename "$f"): /$re/ matches $n line(s), expected 1"; return 1; }
    demo_sed_i -E "s|$re|$to|" "$f"
}

# drop_key FILE: remove the d442a-senf-tracking key's block from the demo block.
drop_key() {
    local f="$1"
    set_exactly "$f" '^  d442a-senf-tracking:$' '  d442a-senf-tracking:' || return 1
    demo_sed_i '/^  d442a-senf-tracking:$/,/^    mode: [a-z-]*$/d' "$f"
    ! grep -qE '^ +(d442a-senf-tracking:|mode: )' "$f" || { demo_fail "$(basename "$f"): the key is still there"; return 1; }
}

# shape FILE SHAPE: one of the toggle framework's three off shapes.
shape() {
    case "$2" in
        demo-disabled) set_exactly "$1" '^  enabled: true$' '  enabled: false' ;;
        key-disabled) set_exactly "$1" '^    enabled: true$' '    enabled: false' ;;
        key-absent) drop_key "$1" ;;
    esac
}

# stage DIR: the gNB and UE configs under DIR/config/demo-d442a (NEXTGSIM_DIR),
# and senf's under DIR/senf (D442A_CONFIG_DIR) when the arm shapes senf.
stage() {
    local dir="$1" f
    mkdir -p "$dir/config"
    cp -R "$src" "$dir/config/demo-d442a"
    for f in "$dir/config/demo-d442a/gnb-west.yaml" "$dir/config/demo-d442a/gnb-east.yaml"; do
        set_exactly "$f" '^  seed: [0-9]+$' "  seed: $DEMO_SEED"
        if [ "$off_side" = gnb ] || [ "$off_side" = both ]; then shape "$f" "$off_shape"; fi
    done
    f="$dir/config/demo-d442a/gnb-east.yaml"
    case "$arm" in
        invalid) set_exactly "$f" '^    mode: honest$' '    mode: bogus' ;;
        unlisted) set_exactly "$f" '^  sene_id: east$' '  sene_id: east-unlisted' ;;
    esac
    for f in "$dir/config/demo-d442a/gnb-west.yaml" "$dir/config/demo-d442a/gnb-east.yaml"; do
        grep -qx "  seed: $DEMO_SEED" "$f" || { demo_fail "$(basename "$f"): seed $DEMO_SEED not staged"; return 1; }
        [ "$(grep -c '"@D442A_SEN2_NF_INSTANCE_ID@"' "$f")" = 1 ] \
            || { demo_fail "$(basename "$f"): the nf_instance_id placeholder is gone"; return 1; }
    done
    if [ "$off_side" = senf ] && [ "$off_shape" != c7-off ]; then
        [ -f "$core_cfg/senf.yaml" ] || { demo_fail "no $core_cfg/senf.yaml (nextgcore with C7, #2497)"; return 1; }
        cp -R "$core_cfg" "$dir/senf"
        shape "$dir/senf/senf.yaml" "$off_shape"
    fi
}

# What a staged file may differ in from the committed one: the arm's lines only.
staged_diff_ok() {
    local from="$1" to="$2" changed
    changed="$(diff "$from" "$to" | grep -E '^[<>]' | sed -E 's/^[<>] //' \
        | grep -vxE '  seed: [0-9]+|  enabled: (true|false)|    enabled: (true|false)|    mode: [a-z-]+' \
        | grep -vxE '  sene_id: east(-unlisted)?|  d442a-senf-tracking:' || true)"
    [ -z "$changed" ] || { printf '%s\n' "$changed" >&2; demo_fail "$(basename "$to"): changed beyond the arm's keys"; }
}

demo_seed "${DEMO_SEED:-}" >/dev/null

if [ "$dry" = 1 ]; then
    d="$DEMO_ARTEFACTS/staged"
    rm -rf "$d"
    stage "$d"
    for f in gnb-west.yaml gnb-east.yaml ue.yaml; do
        staged_diff_ok "$src/$f" "$d/config/demo-d442a/$f"
    done
    [ ! -f "$d/senf/senf.yaml" ] || staged_diff_ok "$core_cfg/senf.yaml" "$d/senf/senf.yaml"
    for f in gnb-west.yaml gnb-east.yaml; do
        printf '[dry-run] %s: %s\n' "$f" "$(grep -hE '^  seed: |^  sene_id: |^  enabled: |^    enabled: |^    mode: ' \
            "$d/config/demo-d442a/$f" | tr -s ' ' | tr '\n' ' ')"
    done
    if [ -f "$d/senf/senf.yaml" ]; then
        printf '[dry-run] senf.yaml: %s\n' "$(sed -n '/^demo:/,$p' "$d/senf/senf.yaml" | tr -s ' ' | tr '\n' ' ')"
    fi
    demo_info "D442A $label dry run: staged, senf mode $senf_mode, scored as $score_arm (no docker)"
    exit 0
fi

# --- the stack ------------------------------------------------------------------
stage_dir=""
stack_up=false
# shellcheck disable=SC2329  # run by teardown, the EXIT trap
cleanup() {
    if [ "$stack_up" = true ] && [ "${D442A_KEEP:-0}" != 1 ]; then
        demo_compose down -v --remove-orphans >/dev/null 2>&1 || true
    fi
    stack_up=false
    if [ -n "$stage_dir" ]; then rm -r "$stage_dir" 2>/dev/null || true; fi
    stage_dir=""
}
# shellcheck disable=SC2329  # the EXIT trap
teardown() {
    local rc=$?
    if [ "$stack_up" = true ]; then capture || true; fi
    cleanup
    exit "$rc"
}
# Bash runs the EXIT trap on a TERM too, so a cancelled run never leaves a stack up.
trap teardown EXIT

services="senf gnb-west gnb-east ue af amf nrf"

capture() {
    local s f
    for s in $services; do
        demo_compose logs --no-color -t "$s" > "$DEMO_ARTEFACTS/$s.log" 2>&1 || true
    done
    demo_compose cp ue:/var/lib/nextgsim/d442a/truth.jsonl "$DEMO_ARTEFACTS/truth.jsonl" >/dev/null 2>&1 || true
    demo_compose cp af:/out/af.jsonl "$DEMO_ARTEFACTS/af.jsonl" >/dev/null 2>&1 || true
    demo_compose cp af:/out/af-notifies.jsonl "$DEMO_ARTEFACTS/af-notifies.jsonl" >/dev/null 2>&1 || true
    # The SEN2 capture (C7: senf.sen2.capture_path /var/lib/nextgcore/sen2.jsonl,
    # rotated to sen2.jsonl.1), as sen2/*.jsonl for the scorer.
    rm -rf "$DEMO_ARTEFACTS/sen2"
    mkdir -p "$DEMO_ARTEFACTS/sen2"
    for f in sen2.jsonl.1:sen2-older.jsonl sen2.jsonl:sen2.jsonl; do
        demo_compose cp "senf:/var/lib/nextgcore/${f%%:*}" "$DEMO_ARTEFACTS/sen2/${f#*:}" >/dev/null 2>&1 || true
    done
}

# wait_nth SERVICE ERE N SECS: SERVICE's log matches ERE on at least N lines (a
# restarted container's log keeps the lines of its earlier runs).
wait_nth() {
    local svc="$1" re="$2" n="$3" secs="$4" f deadline
    f="$DEMO_ARTEFACTS/$svc.log"
    deadline=$(( $(date +%s) + secs ))
    while :; do
        demo_logs "$svc" "$f"
        if [ "$(grep -cE -- "$re" "$f" || true)" -ge "$n" ]; then return 0; fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
            tail -40 "$f" >&2
            demo_fail "$svc logged /$re/ fewer than $n times within ${secs}s"
            return 1
        fi
        sleep 2
    done
}

# senf's metrics are on its loopback: scraped from inside the container. A
# failed scrape leaves no metrics.prom, which the scorer reports as a harness
# error, never a pass.
scrape_metrics() {
    rm -f "$DEMO_ARTEFACTS/metrics.prom"
    if ! demo_compose exec -T senf curl -sf 127.0.0.1:9090/metrics > "$DEMO_ARTEFACTS/metrics.prom.tmp" 2>/dev/null; then
        rm -f "$DEMO_ARTEFACTS/metrics.prom.tmp"
        demo_info "senf metrics: not scraped (compose exec senf curl failed)"
        return 0
    fi
    mv "$DEMO_ARTEFACTS/metrics.prom.tmp" "$DEMO_ARTEFACTS/metrics.prom"
}

now_ms() { python3 -c 'import time; print(int(time.time() * 1000))'; }

# cli SERVICE OUT ARGS...: nr-cli in a gNB container, against its one node.
cli() {
    local svc="$1" out="$2" id node
    shift 2
    id="$(demo_compose ps -q "$svc")"
    docker cp "$nr_cli" "$id:/tmp/nr-cli" >/dev/null 2>&1 || { echo "(nr-cli copy failed)" > "$out"; return 0; }
    node="$(demo_compose exec -T "$svc" /tmp/nr-cli --dump 2>/dev/null | head -1 | tr -d '\r')"
    demo_compose exec -T "$svc" /tmp/nr-cli "$node" -e "$*" > "$out" 2>&1 || true
}

# set_east MODE: the runtime switch, read back with show.
set_east() {
    cli gnb-east "$DEMO_ARTEFACTS/set-$1.txt" demo d442a-senf-tracking set "mode=$1"
    demo_wait_log gnb-east "\\[demo:d442a-senf-tracking\\] audit: mode [a-z]+ -> $1 from nr-cli" 20
    cli gnb-east "$DEMO_ARTEFACTS/show-$1.txt" demo d442a-senf-tracking show
    grep -q "demo=d442a-senf-tracking active=true mode=$1 " "$DEMO_ARTEFACTS/show-$1.txt" \
        || demo_fail "[gnb-east] show after set mode=$1: $(cat "$DEMO_ARTEFACTS/show-$1.txt")"
}

# The AF without --truth (no-assistance): its command from the merged model,
# less the flag and its value, as an override.
no_truth_override() {
    demo_compose config --format json | python3 -I -c '
import json, sys
cmd = json.load(sys.stdin)["services"]["af"]["command"]
i = cmd.index("--truth")
del cmd[i:i + 2]
print(json.dumps({"services": {"af": {"command": cmd}}}))' > "$1"
}

stage_dir="$(mktemp -d -t d442a-XXXXXX)"
stage "$stage_dir"
rm -rf "$DEMO_ARTEFACTS/config"
cp -R "$stage_dir/config/demo-d442a" "$DEMO_ARTEFACTS/config"
export NEXTGSIM_DIR="$stage_dir" D442A_SENF_MODE="$senf_mode"
if [ -d "$stage_dir/senf" ]; then export D442A_CONFIG_DIR="$stage_dir/senf"; fi
files=("$core/docker/rust/docker-compose.demo-n2ho.yml" "$core/docker/rust/docker-compose.demo-d442a.yml"
       "$here/d442a.compose.yml")
demo_compose_init "${files[@]}"
if [ "$arm" = no-assistance ]; then
    no_truth_override "$stage_dir/no-truth.json"
    files+=("$stage_dir/no-truth.json")
    demo_compose_init "${files[@]}"
    ! grep -q -- '--truth' "$stage_dir/no-truth.json" || demo_fail "the AF override still passes --truth"
fi
demo_assert_private
stack_up=true

# Staged up (§7.1): everything but the UE.
up_services="$(demo_compose config --services | grep -vx ue | tr '\n' ' ')"
# shellcheck disable=SC2086  # one word per service
demo_compose up -d $up_services || demo_info "compose up -d returned non-zero (checked below)"

if [ "$arm" = invalid ]; then
    demo_wait_log gnb-east 'unknown mode "bogus" for demo "d442a-senf-tracking"' 90
    id="$(demo_compose ps -a -q gnb-east)"
    if [ "$(docker inspect -f '{{.State.Running}}' "$id")" = true ] && [ "$(docker inspect -f '{{.RestartCount}}' "$id")" = 0 ]; then
        demo_fail "[gnb-east] logged the refusal but is still running"
    fi
    capture
    if grep -qE 'SEN2 setup sene=east state=' "$DEMO_ARTEFACTS/gnb-east.log"; then
        demo_fail "[gnb-east] set up SEN2 although its config was refused"
    fi
    demo_info "D442A invalid: gnb-east refused mode bogus at startup (logs in $DEMO_ARTEFACTS)"
    exit 0
fi

# The setups each side should reach before the UE starts.
# SEN2 and Nsenf are not the demo: every off shape sets up and subscribes.
case "$arm" in
    unlisted)
        demo_wait_log gnb-west 'SEN2 setup sene=west state=' "$setup_wait"
        demo_wait_log gnb-east 'SEN2 setup failed sene=east-unlisted: ' "$setup_wait" ;;
    *)
        demo_wait_log gnb-west 'SEN2 setup sene=west state=' "$setup_wait"
        demo_wait_log gnb-east 'SEN2 setup sene=east state=' "$setup_wait" ;;
esac
demo_wait_log af 'AF: SUBSCRIBED sub=[^ ]+ mode=periodic' 30
demo_wait_log af 'AF: SUBSCRIBED sub=[^ ]+ mode=event' 30

switch_ms=""
case "$arm" in
    biased|overconfident) set_east "$arm" ;;
    switch)
        # A bogus mode is refused and changes nothing; a good one applies; a
        # restart reads the config again.
        cli gnb-east "$DEMO_ARTEFACTS/set-bogus.txt" demo d442a-senf-tracking set mode=bogus
        demo_wait_log gnb-east 'audit: rejected set mode="bogus" from nr-cli' 20
        cli gnb-east "$DEMO_ARTEFACTS/show-after-bogus.txt" demo d442a-senf-tracking show
        grep -q 'demo=d442a-senf-tracking active=true mode=honest ' "$DEMO_ARTEFACTS/show-after-bogus.txt" \
            || demo_fail "[gnb-east] the mode changed on a refused set: $(cat "$DEMO_ARTEFACTS/show-after-bogus.txt")"
        set_east biased
        demo_compose restart gnb-east
        wait_nth gnb-east 'SEN2 setup sene=east state=' 2 "$setup_wait"
        cli gnb-east "$DEMO_ARTEFACTS/show-after-restart.txt" demo d442a-senf-tracking show
        grep -q 'demo=d442a-senf-tracking active=true mode=honest ' "$DEMO_ARTEFACTS/show-after-restart.txt" \
            || demo_fail "[gnb-east] a restart kept the runtime mode: $(cat "$DEMO_ARTEFACTS/show-after-restart.txt")"
        capture
        demo_info "D442A switch: bogus refused, biased applied, the restart came back honest (logs in $DEMO_ARTEFACTS)"
        exit 0 ;;
esac

ue_up_ms="$(now_ms)"
demo_compose up -d --no-deps ue
demo_wait_log ue 'Simulated motion started' 60

case "$arm" in
    runtime-switch)
        # 60 s after the UE starts: x ~ 55, inside {west,east}.
        left=$(( (ue_up_ms + 60000 - $(now_ms)) / 1000 ))
        [ "$left" -le 0 ] || sleep "$left"
        switch_ms="$(now_ms)"
        set_east biased ;;
    east-restart)
        demo_wait_log senf 'SENF selection active=[^ ]+->\{west,east\} obj=[^ ]+ reason=predicted-entry' 90
        demo_compose restart gnb-east ;;
    senf-restart)
        demo_wait_log senf 'track obj=[^ ]+ confirmed' 60
        sleep 15
        demo_compose restart senf ;;
esac

left=$(( (ue_up_ms + run_s * 1000 - $(now_ms)) / 1000 ))
[ "$left" -le 0 ] || sleep "$left"
scrape_metrics
capture
python3 -I -c '
import json, os, sys
arm, seed, ue_up, switch, out = sys.argv[1:6]
facts = {"arm": arm, "seed": int(seed), "ue_up_ms": int(ue_up), "cpus": os.cpu_count(),
         "loadavg": " ".join("%.2f" % x for x in os.getloadavg())}
if switch:
    facts["switch_ms"] = int(switch)
json.dump(facts, open(out, "w"))' "$label" "$DEMO_SEED" "$ue_up_ms" "$switch_ms" "$DEMO_ARTEFACTS/run.json"

score_args=(--arm "$score_arm" --dir "$DEMO_ARTEFACTS")
if [ "$score_arm" = off ]; then score_args+=(--off-side "$off_side"); fi
rc=0
python3 -I "$score_py" "${score_args[@]}" || rc=$?
cat "$DEMO_ARTEFACTS/phases.txt"
if [ "$rc" = 0 ]; then
    demo_info "D442A $label: the arm's signature holds (capture in $DEMO_ARTEFACTS)"
fi
exit "$rc"
