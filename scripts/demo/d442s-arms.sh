# shellcheck shell=bash
# shellcheck disable=SC2154  # arm, path, shape, here and sim: set by d442s-check.sh
# scripts/demo/d442s-arms.sh: the D442S arms of d442s-check.sh (nextgsim#451 S3),
# sourced by it after it has parsed ARM, PATH and SHAPE into $arm, $path and
# $shape; d442s-check.sh's header documents them. Not run on its own.
#
# Every helper here is D442S's own: the d442s gNB configs carry two demo keys
# with an `    enabled: true` and a `    mode:` line each, so D442A's bare-pattern
# shape() would match two lines and refuse; key_set and key_drop edit inside one
# key's block.

label="$arm-$path${shape:+-$shape}"
demo_artefacts "${DEMO_ARTEFACTS:-/tmp/demo-artefacts}/d442s/$label/$(date -u +%Y%m%dT%H%M%SZ)"
src_a="$sim/config/demo-d442a"
src_s="$sim/config/demo-d442s"
score_py="$here/d442s_score.py"
nr_cli="${NR_CLI:-$sim/binaries/nr-cli}"
key=d442s-sense-to-connect
setup_wait="${D442S_SETUP_WAIT_S:-120}"
settle_s="${D442S_SETTLE_S:-10}"
consent_ue="${D442S_CONSENT_UE:-}"
truth_offset="${D442S_TRUTH_OFFSET_M:-15}"
# The two lines nextgsim-gnb (rrc/task.rs) logs as it sends a UE's Initial UE
# Message, as a sed -E expression whose second group is the gNB's ue_id: the
# RRCSetupComplete path's `Initial UE Message via <decode path> RRCSetupComplete
# path (ue_id=<n>, nas_len=<k>)`, which a UE that sets up through RRC gets, and
# the raw-NAS path's `forwarding to NGAP as Initial UE (ue_id=<n>)` (#781).
initial_ue_re='(Initial UE Message via [^ ]+ RRCSetupComplete path|forwarding to NGAP as Initial UE) \(ue_id=([0-9]+)[,)]'
# shellcheck source=scripts/demo/d442s-gates.sh
. "$here/d442s-gates.sh"
# restart_s: the offset (s after the UE's start) the senf-restart arm used before
# its event gates. Unused here; nextgcore's d442s k8s test-scenario.sh still
# parses this line for its own offset-timed arm, and the line goes when that
# arm moves to the gates (the nextgcore change that follows this one).
# shellcheck disable=SC2034
if [ "$path" = p1 ]; then run_s="${D442S_RUN_S:-80}" restart_s=33; else run_s="${D442S_RUN_S:-100}" restart_s=43; fi
# senf-restart: the drone's hover is held this much longer (the UE's route
# start_after_secs), and senfd's second life must be ready within it of the
# restart (d442s-gates.sh). The relocation's wait grows by it.
hold_s="${D442S_SENF_HOLD_S:-$D442S_SENF_HOLD_S_DEFAULT}"
gate1_s="${D442S_GATE1_S:-60}"
# senf-restart: how long senfd runs on after gate 1 before its restart.
run_on_s="${D442S_SENF_RUN_ON_S:-$D442S_SENF_RUN_ON_S_DEFAULT}"
for v in "$setup_wait" "$settle_s" "${consent_ue:-0}" "$run_s" "$hold_s" "$gate1_s" "$run_on_s"; do
    case "$v" in '' | *[!0-9]*) echo "D442S_SETUP_WAIT_S, D442S_SETTLE_S, D442S_CONSENT_UE, D442S_RUN_S, D442S_SENF_HOLD_S, D442S_GATE1_S and D442S_SENF_RUN_ON_S must be decimal integers, got '$v'" >&2; exit 2 ;; esac
done
if [ "$arm" = senf-restart ]; then run_s=$((run_s + hold_s)); fi
case "$truth_offset" in '' | *[!0-9.]*) echo "D442S_TRUTH_OFFSET_M must be a number of metres, got '$truth_offset'" >&2; exit 2 ;; esac
dry="${D442S_DRY_RUN:-0}"

# senf's D442S mode (N3's D442S_SENF_MODE) and the gNB image, per arm.
senf_mode=hints
gnb_tag="${D442S_TAG:-d442s}"
case "$arm" in
    no-hints) senf_mode=no-hints ;;
    off-all) senf_mode=off-kill ;;
    off-both) senf_mode=off ;;
    off-senf)
        case "$shape" in key-absent) senf_mode=off ;; key-disabled) senf_mode=off-disabled ;; demo-disabled) senf_mode=off-kill ;; esac ;;
    mixed) gnb_tag="${D442S_MIXED_TAG:-d442a}" ;;
esac
score_args=(--arm "$arm" --dir "$DEMO_ARTEFACTS" --path "$path")
if [ -n "$shape" ]; then score_args+=(--off-shape "$shape"); fi

# --- staging ----------------------------------------------------------------
# set_exactly FILE ERE REPLACEMENT: rewrite the one line matching ERE, or fail.
set_exactly() {
    local f="$1" re="$2" to="$3" n
    n="$(grep -cE -- "$re" "$f" || true)"
    [ "$n" = 1 ] || { demo_fail "$(basename "$f"): /$re/ matches $n line(s), expected 1"; return 1; }
    demo_sed_i -E "s|$re|$to|" "$f"
}

# key_set FILE KEY FIELD VALUE: in the demo block's `  KEY:` entry, rewrite its
# one `    FIELD: ...` line, or fail.
key_set() {
    local f="$1" k="$2" field="$3" value="$4" n
    n="$(awk -v k="  $k:" -v field="    $field: " -v out="$f.key-set.$$" -v value="$value" '
        $0 == k { inkey = 1; print > out; next }
        inkey && substr($0, 1, 4) != "    " { inkey = 0 }
        inkey && index($0, field) == 1 { print field value > out; n++; next }
        { print > out }
        END { print n + 0 }' "$f")"
    if [ "$n" != 1 ]; then
        rm -f "$f.key-set.$$"
        demo_fail "$(basename "$f"): $k.$field matches $n line(s), expected 1"
        return 1
    fi
    cat "$f.key-set.$$" > "$f"
    rm -f "$f.key-set.$$"
}

# key_drop FILE KEY: remove the `  KEY:` entry and its lines from the demo block.
key_drop() {
    local f="$1" k="$2"
    set_exactly "$f" "^  $k:\$" "  $k:" || return 1
    awk -v k="  $k:" '
        $0 == k { inkey = 1; next }
        inkey && substr($0, 1, 4) == "    " { next }
        { inkey = 0; print }' "$f" > "$f.key-drop.$$"
    cat "$f.key-drop.$$" > "$f"
    rm -f "$f.key-drop.$$"
    ! grep -qx "  $k:" "$f" || { demo_fail "$(basename "$f"): $k is still there"; return 1; }
}

# gnb_shape FILE SHAPE: the toggle framework's three off shapes for the D442S key.
gnb_shape() {
    case "$2" in
        demo-disabled) set_exactly "$1" '^  enabled: true$' '  enabled: false' ;;
        key-disabled) key_set "$1" "$key" enabled false ;;
        key-absent) key_drop "$1" "$key" ;;
    esac
}

# The UE's committed hover (sim_route.start_after_secs in ue.yaml and
# ue-slow.yaml); senf-restart stages it plus hold_s.
route_start_s=30
route_start_re="^  start_after_secs: $route_start_s\$"

# stage DIR: config/demo-d442a (gnb-start.sh) and config/demo-d442s under
# DIR/config (NEXTGSIM_DIR), the path's UE as demo-d442s/ue.yaml; for
# senf-restart, its hover held hold_s longer.
stage() {
    local dir="$1" f
    mkdir -p "$dir/config"
    cp -R "$src_a" "$dir/config/demo-d442a"
    cp -R "$src_s" "$dir/config/demo-d442s"
    if [ "$path" = p2 ]; then cp "$src_s/ue-slow.yaml" "$dir/config/demo-d442s/ue.yaml"; fi
    if [ "$arm" = senf-restart ]; then
        set_exactly "$dir/config/demo-d442s/ue.yaml" "$route_start_re" "  start_after_secs: $((route_start_s + hold_s))" || return 1
    fi
    for f in "$dir/config/demo-d442s/gnb-west.yaml" "$dir/config/demo-d442s/gnb-east.yaml"; do
        set_exactly "$f" '^  seed: [0-9]+$' "  seed: $DEMO_SEED" || return 1
        case "$arm" in
            observe) key_set "$f" "$key" mode observe || return 1 ;;
            off-all) gnb_shape "$f" demo-disabled || return 1 ;;
            off-gnb) gnb_shape "$f" "$shape" || return 1 ;;
            off-both | mixed) gnb_shape "$f" key-absent || return 1 ;;
        esac
        grep -qx "  seed: $DEMO_SEED" "$f" || { demo_fail "$(basename "$f"): seed $DEMO_SEED not staged"; return 1; }
        [ "$(grep -c '"@D442A_SEN2_NF_INSTANCE_ID@"' "$f")" = 1 ] \
            || { demo_fail "$(basename "$f"): the nf_instance_id placeholder is gone"; return 1; }
    done
}

# What a staged file may differ in from the committed one: the arm's lines only.
staged_diff_ok() {
    local from="$1" to="$2" changed
    changed="$(diff "$from" "$to" | grep -E '^[<>]' | sed -E 's/^[<>] //' \
        | grep -vxE '  seed: [0-9]+|  enabled: (true|false)|    enabled: (true|false)|    mode: [a-z-]+' \
        | grep -vxE "  $key:" || true)"
    [ -z "$changed" ] || { printf '%s\n' "$changed" >&2; demo_fail "$(basename "$to"): changed beyond the arm's keys"; }
}

demo_seed "${DEMO_SEED:-}" >/dev/null

if [ "$dry" = 1 ]; then
    d="$DEMO_ARTEFACTS/staged"
    rm -rf "$d"
    stage "$d"
    ue_src=ue.yaml
    if [ "$path" = p2 ]; then ue_src=ue-slow.yaml; fi
    staged_diff_ok "$src_s/gnb-west.yaml" "$d/config/demo-d442s/gnb-west.yaml"
    staged_diff_ok "$src_s/gnb-east.yaml" "$d/config/demo-d442s/gnb-east.yaml"
    ue_want="$src_s/$ue_src" ue_what="config/demo-d442s/$ue_src"
    if [ "$arm" = senf-restart ]; then
        ue_what="$ue_what with start_after_secs $((route_start_s + hold_s))"
        sed -E "s|$route_start_re|  start_after_secs: $((route_start_s + hold_s))|" "$ue_want" > "$d/ue-want.yaml"
        ue_want="$d/ue-want.yaml"
        demo_info "senf-restart: hover $((route_start_s + hold_s)) s (held ${hold_s} s for senfd's second life), relocation awaited ${run_s} s from the UE's start, senf restarted ${run_on_s} s after its first confirmed track"
    fi
    cmp -s "$ue_want" "$d/config/demo-d442s/ue.yaml" \
        || demo_fail "the staged ue.yaml is not $ue_what"
    for f in gnb-west.yaml gnb-east.yaml; do
        printf '[dry-run] %s: %s\n' "$f" "$(sed -n '/^demo:/,$p' "$d/config/demo-d442s/$f" | tr '\n' ' ' | tr -s ' ')"
    done
    demo_info "D442S $label dry run: UE $ue_src, senf mode $senf_mode, gNB image nextgsim-gnb:$gnb_tag, scored as ${score_args[*]:0:2} ${score_args[*]:4} (no docker)"
    exit 0
fi

[ -x "$nr_cli" ] || { echo "the D442S arms need nr-cli at $nr_cli (NR_CLI): isac-hints is part of the run" >&2; exit 2; }
core="$(cd "${NEXTGCORE_DIR:-$sim/../nextgcore}" && pwd)"

# --- the stack ------------------------------------------------------------------
stage_dir=""
stack_up=false
# shellcheck disable=SC2329  # run by teardown, the EXIT trap
cleanup() {
    if [ "$stack_up" = true ] && [ "${D442S_KEEP:-0}" != 1 ]; then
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
trap teardown EXIT

# capture: the run directory (layout d442s-run/1). Every name is there, empty
# if need be, except metrics.prom: a failed scrape leaves none, a harness error.
capture() {
    local s f
    for s in senf gnb-west gnb-east ue af amf nrf; do
        demo_compose logs --no-color -t "$s" > "$DEMO_ARTEFACTS/$s.log" 2>&1 || true
    done
    demo_compose cp ue:/var/lib/nextgsim/d442a/truth.jsonl "$DEMO_ARTEFACTS/truth.jsonl" >/dev/null 2>&1 || true
    demo_compose cp af:/out/af.jsonl "$DEMO_ARTEFACTS/af.jsonl" >/dev/null 2>&1 || true
    demo_compose cp af:/out/af-notifies.jsonl "$DEMO_ARTEFACTS/af-notifies.jsonl" >/dev/null 2>&1 || true
    rm -rf "$DEMO_ARTEFACTS/sen2"
    mkdir -p "$DEMO_ARTEFACTS/sen2"
    for f in sen2.jsonl.1:sen2-older.jsonl sen2.jsonl:sen2.jsonl; do
        demo_compose cp "senf:/var/lib/nextgcore/${f%%:*}" "$DEMO_ARTEFACTS/sen2/${f#*:}" >/dev/null 2>&1 || true
    done
    for f in truth.jsonl af.jsonl af-notifies.jsonl sen2/sen2.jsonl ping.txt gnb-west.isac-hints gnb-east.isac-hints; do
        [ -e "$DEMO_ARTEFACTS/$f" ] || : > "$DEMO_ARTEFACTS/$f"
    done
}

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

# cli SERVICE OUT ARGS...: nr-cli in a gNB container, against its one node;
# stdout and stderr (a refusal) into OUT.
cli() {
    local svc="$1" out="$2" id node
    shift 2
    id="$(demo_compose ps -q "$svc")"
    docker cp "$nr_cli" "$id:/tmp/nr-cli" >/dev/null 2>&1 || { echo "(nr-cli copy failed)" > "$out"; return 0; }
    node="$(demo_compose exec -T "$svc" /tmp/nr-cli --dump 2>/dev/null | head -1 | tr -d '\r')"
    demo_compose exec -T "$svc" /tmp/nr-cli "$node" -e "$*" > "$out" 2>&1 || true
}

stage_dir="$(mktemp -d -t d442s-XXXXXX)"
stage "$stage_dir"
rm -rf "$DEMO_ARTEFACTS/config"
mkdir -p "$DEMO_ARTEFACTS/config"
for f in gnb-west.yaml gnb-east.yaml ue.yaml; do cp "$stage_dir/config/demo-d442s/$f" "$DEMO_ARTEFACTS/config/$f"; done
D442S_AF_TRUTH_OFFSET_M=""
if [ "$arm" = truth-offset ]; then D442S_AF_TRUTH_OFFSET_M="$truth_offset"; fi
export NEXTGSIM_DIR="$stage_dir" D442S_SENF_MODE="$senf_mode" D442S_TAG="$gnb_tag" D442S_AF_TRUTH_OFFSET_M
demo_compose_init "$core/docker/rust/docker-compose.demo-n2ho.yml" "$core/docker/rust/docker-compose.demo-d442a.yml" \
    "$core/docker/rust/docker-compose.demo-d442s.yml" "$here/d442a.compose.yml" "$here/d442s.compose.yml"
demo_assert_private
stack_up=true

up_services="$(demo_compose config --services | grep -vx ue | tr '\n' ' ')"
# shellcheck disable=SC2086  # one word per service
demo_compose up -d $up_services || demo_info "compose up -d returned non-zero (checked below)"
demo_wait_log gnb-west 'SEN2 setup sene=west state=' "$setup_wait"
demo_wait_log gnb-east 'SEN2 setup sene=east state=' "$setup_wait"
demo_wait_log af 'AF: SUBSCRIBED sub=[^ ]+ mode=periodic' 30
demo_wait_log af 'AF: SUBSCRIBED sub=[^ ]+ mode=event' 30

ue_up_ms="$(now_ms)"
demo_compose up -d --no-deps ue
# senf-restart's drone hovers until senfd's second life is ready: its motion
# is waited for after the gates.
if [ "$arm" != senf-restart ]; then demo_wait_log ue 'Simulated motion started' 60; fi
demo_wait_log ue 'is now ACTIVE' 120

switch_ms="" consent_off_ms="" restart_ms="" gate1_ms="" gate2_ms=""
case "$arm" in
    runtime-switch)
        switch_ms="$(now_ms)"
        cli gnb-west "$DEMO_ARTEFACTS/set-observe.txt" demo "$key" set mode=observe
        demo_wait_log gnb-west "\\[demo:$key\\] audit: mode act -> observe from nr-cli" 20
        cli gnb-west "$DEMO_ARTEFACTS/show-observe.txt" demo "$key" show
        grep -q "demo=$key active=true mode=observe " "$DEMO_ARTEFACTS/show-observe.txt" \
            || demo_fail "[gnb-west] show after set mode=observe: $(cat "$DEMO_ARTEFACTS/show-observe.txt")" ;;
    consent-off)
        if [ -z "$consent_ue" ]; then
            # gnb-west's id for the drone's UE, from its first Initial UE.
            demo_logs gnb-west "$DEMO_ARTEFACTS/gnb-west.log"
            consent_ue="$(sed -nE "s/.*${initial_ue_re}.*/\\2/p" "$DEMO_ARTEFACTS/gnb-west.log" | head -1)"
            # demo_fail returns 1, which set -e would take as the exit status.
            [ -n "$consent_ue" ] || { demo_fail "[gnb-west] no Initial UE line to read the UE id from (D442S_CONSENT_UE)" || true; exit 3; }
        fi
        consent_off_ms="$(now_ms)"
        cli gnb-west "$DEMO_ARTEFACTS/consent-off.txt" isac-consent "$consent_ue" off
        demo_wait_log gnb-west "\\[demo:$key\\] isac-consent UE $consent_ue off \\(from " 20 ;;
    senf-restart)
        # Gate 1: senfd's first life has a confirmed track; it runs on
        # run_on_s (the scorer's truth association needs that life's epochs),
        # then is restarted, while the drone hovers.
        deadline=$(( $(date +%s) + gate1_s ))
        until demo_logs senf "$DEMO_ARTEFACTS/senf.log"; missing="$(d442s_gate1_missing "$DEMO_ARTEFACTS/senf.log")"; [ -z "$missing" ]; do
            if [ "$(date +%s)" -ge "$deadline" ]; then demo_fail "senf-restart: not restarted, nothing confirmed within ${gate1_s}s of the UE's registration; missing: $missing" || true; exit 1; fi
            sleep 1
        done
        gate1_ms="$(now_ms)"
        demo_info "senf-restart: senfd confirmed a track; restarting it in ${run_on_s} s"
        sleep "$run_on_s"
        demo_logs gnb-west "$DEMO_ARTEFACTS/gnb-west.log"
        west_before="$(d442s_gate_count "$DEMO_ARTEFACTS/gnb-west.log" "$D442S_GATE_WEST_SETUP_RE")"
        restart_ms="$(now_ms)"
        # demo_fail returns 1, which set -e would take as the exit status:
        # each exit below is explicit.
        demo_compose restart senf || { demo_fail "senf-restart: docker compose restart senf failed" || true; exit 3; }
        # Gate 2: senfd's second life ready before the drone moves, within hold_s.
        deadline=$(( restart_ms / 1000 + hold_s ))
        while :; do
            for s in senf gnb-west af; do demo_logs "$s" "$DEMO_ARTEFACTS/$s.log"; done
            missing="$(d442s_gate2_missing "$DEMO_ARTEFACTS/senf.log" "$DEMO_ARTEFACTS/gnb-west.log" "$DEMO_ARTEFACTS/af.log" "$west_before")"
            [ -n "$missing" ] || break
            if [ "$(date +%s)" -ge "$deadline" ]; then
                demo_fail "senf-restart: senfd's second life not ready within ${hold_s}s of the restart; missing: $(printf '%s' "$missing" | tr '\n' ';' | sed 's/;/; /g')" || true
                exit 1
            fi
            sleep 1
        done
        gate2_ms="$(now_ms)"
        demo_logs ue "$DEMO_ARTEFACTS/ue.log"
        if grep -q 'Simulated motion started' "$DEMO_ARTEFACTS/ue.log"; then
            demo_fail "senf-restart: the drone moved before senfd's second life was ready" || true
            exit 1
        fi
        demo_info "senf-restart: second life ready $(( (gate2_ms - restart_ms) / 1000 )) s after the restart"
        demo_wait_log ue 'Simulated motion started' $(( route_start_s + hold_s + 30 )) ;;
esac

# The relocation, then D442S_SETTLE_S for a second HandoverRequired, within D442S_RUN_S.
deadline=$(( ue_up_ms / 1000 + run_s ))
until demo_logs amf "$DEMO_ARTEFACTS/amf.log"; grep -qE 'UE [0-9]+ relocated to target gNB' "$DEMO_ARTEFACTS/amf.log"; do
    if [ "$(date +%s)" -ge "$deadline" ]; then demo_info "no relocation within ${run_s}s of the UE's start"; break; fi
    sleep 2
done
sleep "$settle_s"

demo_compose exec -T ue ping -I uesimtun0 -c 20 -i 0.5 -W 2 10.45.0.1 > "$DEMO_ARTEFACTS/ping.txt" 2>&1 || true
cli gnb-west "$DEMO_ARTEFACTS/gnb-west.isac-hints" isac-hints
cli gnb-east "$DEMO_ARTEFACTS/gnb-east.isac-hints" isac-hints
scrape_metrics
capture
python3 -I -c '
import json, os, sys
arm, path, seed, ue_up, switch, consent, consent_ue, restart, offset, hold, run_on, gate1, gate2, out = sys.argv[1:15]
facts = {"arm": arm, "path": path, "variant": "compose", "seed": int(seed), "ue_up_ms": int(ue_up),
         "cpus": os.cpu_count(), "loadavg": " ".join("%.2f" % x for x in os.getloadavg())}
for k, v in (("switch_ms", switch), ("consent_off_ms", consent), ("restart_ms", restart),
             ("gate1_ms", gate1), ("gate2_ms", gate2)):
    if v:
        facts[k] = int(v)
if consent:
    facts["consent_ue"] = int(consent_ue)
if offset:
    facts["truth_offset_m"] = float(offset)
if restart:
    facts["hold_s"] = int(hold)
    facts["run_on_s"] = int(run_on)
json.dump(facts, open(out, "w"))' "$arm" "$path" "$DEMO_SEED" "$ue_up_ms" "$switch_ms" "$consent_off_ms" \
    "$consent_ue" "$restart_ms" "$D442S_AF_TRUTH_OFFSET_M" "$hold_s" "$run_on_s" "$gate1_ms" "$gate2_ms" "$DEMO_ARTEFACTS/run.json"

rc=0
python3 -I "$score_py" "${score_args[@]}" || rc=$?
if [ "$rc" = 0 ]; then
    demo_info "D442S $label: the arm's signature holds (run in $DEMO_ARTEFACTS)"
fi
exit "$rc"
