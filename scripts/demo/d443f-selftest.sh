#!/usr/bin/env bash
# scripts/demo/d443f-selftest.sh: the canned-timeline self-test of D443F's
# verdict (nextgsim#476 plan §6 P7). No docker, no network: test-harness.sh runs
# it on every PR.
#
#   scripts/demo/d443f-selftest.sh
#
# Each case writes one phase's logs, in the formats the merged code logs
# (smfd and upfd demo_d443f.rs, eesd compute_upf.rs and edge_budget.rs,
# nextgsim-she's d443a job and EEC lines; the lines are copied from a real
# compose run), changes one thing, and runs d443f_verdict on them. A good
# timeline must pass with no failure line; a broken one must fail with the
# message a revert arm's --expect names. Covered: the LCI pair matched by
# equal seq and not by line order, every B1-B4 outcome (wrong UPF, single UPF,
# tie-break, no select line, wrong EAS, too few jobs, a session on both UPFs,
# an address that is a prefix of another), C4 under both pool orders, C6, C7,
# and the sessions and upf-b-down kinds.
# `cond && ok ... || not_ok ...` throughout: ok only prints and cannot fail.
# shellcheck disable=SC2015
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"
# shellcheck source=scripts/demo/d443f-verdict.sh
. "$here/d443f-verdict.sh"
unset DEMO_D443F_NET
work="$(mktemp -d)"
trap 'find "$work" -mindepth 1 -delete 2>/dev/null; rmdir "$work" 2>/dev/null || true' EXIT

pass=0
ok() { pass=$((pass + 1)); printf 'ok %d - %s\n' "$pass" "$*"; }
not_ok() { printf 'not ok - %s\n' "$*" >&2; exit 1; }

ts() { printf '2026-12-18T11:42:08.043Z'; }
# SERVICE MESSAGE...: nextgcore's log format, as `docker compose logs` prints it.
core() { local s="$1"; shift; printf '%s-1  | [%s INFO  nextgcore] %s\n' "$s" "$(ts)" "$*"; }
# SERVICE MESSAGE...: nextgsim's (tracing) format, colours stripped.
sim() { local s="$1"; shift; printf '%s-1  | %s  INFO nextgsim: %s\n' "$s" "$(ts)" "$*"; }

# DIR KIND: one good phase of KIND (compute, sessions, upf-b-down) under the
# default pool order upf-b,upf-a.
timeline() {
    local d="$1" kind="$2" mode=colocated-eas a=90 up=upf-b ip=172.23.0.8 eas=eas-b other=eas-a dn=dn-b
    local cands="upf-b load=10 assoc=true, upf-a load=90 assoc=true" reason=least-loaded
    local rtt=5 res=ok avl=50 compute=2ms seq0=1797594078 seq=1797594128 i
    case "$kind" in
        sessions) mode=sessions a=0 up=upf-a ip=172.23.0.7 eas=eas-a other=eas-b dn=dn-a
            cands="upf-b load=10 assoc=true, upf-a load=0 assoc=true" rtt=24 res=deadline-miss avl=5 compute=20ms ;;
        upf-b-down) up=upf-a ip=172.23.0.7 eas=eas-a other=eas-b dn=dn-a
            cands="upf-b load=none assoc=false, upf-a load=90 assoc=true" reason=only-associated
            rtt=24 res=deadline-miss avl=5 compute=20ms ;;
    esac
    mkdir -p "$d"
    {
        core smf "DEMO MODE ACTIVE: d443f-compute-upf=$mode"
        core smf "PFCP association established with 172.23.0.8:8805 (UP features=Some((true, true, false)))"
        core smf "PFCP association established with 172.23.0.7:8805 (UP features=Some((true, true, false)))"
        core smf "[demo:d443f-compute-upf] LCI peer=upf-a metric=0 seq=$seq0"
        core smf "[demo:d443f-compute-upf] LCI peer=upf-b metric=0 seq=$seq0"
        if [ "$kind" != sessions ]; then core smf "[demo:d443f-compute-upf] LCI peer=upf-a metric=90 seq=$seq"; fi
        if [ "$kind" = upf-b-down ]; then
            core smf "Marking PFCP association with 172.23.0.8:8805 as DOWN"
        else
            core smf "[demo:d443f-compute-upf] select_upf pool=2 candidates=[upf-b load=0 assoc=true, upf-a load=$a assoc=true] chosen=upf-b mode=$mode reason=$([ "$a" = 0 ] && echo tie-break || echo least-loaded)"
            core smf "PFCP Session Establishment: UPF=172.23.0.8:8805, UE IP=10.45.0.2"
            core smf "[demo:d443f-compute-upf] LCI peer=upf-b metric=10 seq=1797594158"
        fi
        core smf "[demo:d443f-compute-upf] select_upf pool=2 candidates=[$cands] chosen=$up mode=$mode reason=$reason"
        core smf "PFCP Session Establishment: UPF=$ip:8805, UE IP=10.45.0.3"
    } > "$d/smf.log"
    {
        core upf-a "DEMO MODE ACTIVE: d443f-compute-upf=$mode"
        core upf-a "[demo:d443f-compute-upf] LCI metric=0 lci_seq=$seq0 (eas load unusable: missing; occupancy 0% of 10)"
        if [ "$kind" != sessions ]; then
            core upf-a "[demo:d443f-compute-upf] LCI metric=90 lci_seq=$seq (eas busy 90%, occupancy 0% of 10)"
        fi
        if [ "$up" = upf-a ]; then
            core upf-a "Session established: UPF_SEID=0x1, SMF_SEID=0x1000000000002, UE_IP=Some(10.45.0.3), UL_TEID=0x10000, DL_TEID=0x0"
        fi
    } > "$d/upf-a.log"
    {
        core upf-b "DEMO MODE ACTIVE: d443f-compute-upf=$mode"
        core upf-b "[demo:d443f-compute-upf] LCI metric=0 lci_seq=$seq0 (eas load unusable: missing; occupancy 0% of 10)"
        if [ "$kind" != upf-b-down ]; then
            core upf-b "Session established: UPF_SEID=0x1, SMF_SEID=0x1000000000001, UE_IP=Some(10.45.0.2), UL_TEID=0x10000, DL_TEID=0x0"
            core upf-b "[demo:d443f-compute-upf] LCI metric=10 lci_seq=1797594158 (eas busy 0%, occupancy 10% of 10)"
        fi
        if [ "$up" = upf-b ]; then
            core upf-b "Session established: UPF_SEID=0x2, SMF_SEID=0x1000000000002, UE_IP=Some(10.45.0.3), UL_TEID=0x10001, DL_TEID=0x0"
        fi
    } > "$d/upf-b.log"
    {
        core ees "DEMO MODE ACTIVE: d443a-edge-budget=static,d443f-compute-upf=$mode"
        for i in 1 2 3 4 5 6 7 8 9 10; do
            core ees "[demo:d443f-compute-upf] EES-EDN src=$ip edn=$dn kept=[$eas] dropped=[$other]"
            core ees "[demo:d443a-edge-budget] EES-SEL ac=ac-d443f src=static selected=[$eas] budget=[$eas=10] deadline=15 result=201"
        done
    } > "$d/ees.log"
    {
        sim eas-a "DEMO MODE ACTIVE: d443a-edge-budget=static,d443f-compute-upf=$mode"
        sim eas-a "[demo:d443a-edge-budget] LOAD eas=eas-a avlComp 50 -> 5"
    } > "$d/eas-a.log"
    sim eas-b "DEMO MODE ACTIVE: d443a-edge-budget=static,d443f-compute-upf=$mode" > "$d/eas-b.log"
    {
        sim ue "PDU Session 1 established with IP 10.45.0.3"
        sim ue "[demo:d443a-edge-budget] EEC eec-d443f-ue1 -> EES http://172.23.0.31:7777 via uesimtun0"
        for i in 1 2 3 4 5 6 7 8 9 10; do
            sim ue "[demo:d443a-edge-budget] JOB job=$i eas=$eas rtt=$rtt predicted=10 src=static deadline=15 mode=static result=$res"
        done
    } > "$d/ue.log"
    for i in 1 2 3 4 5 6 7 8 9 10; do
        sim "$eas" "[demo:d443a-edge-budget] EAS-EXEC job=$i src=10.45.0.3 eas=$eas reqComp=100 avlComp=$avl compute=$compute"
    done >> "$d/$eas.log"
    if [ "$kind" = upf-b-down ]; then
        : > "$d/ue-tenant.log"
    else
        sim ue-tenant "PDU Session 1 established with IP 10.45.0.2" > "$d/ue-tenant.log"
    fi
    printf 'upf_d443f_lci_fallback_total{why="missing"} 1\nupf_d443f_lci_fallback_total{why="stale"} 0\n' > "$d/metrics-upf-a.before.txt"
    cp "$d/metrics-upf-a.before.txt" "$d/metrics-upf-a.txt"
    printf 'smf_d443f_upf_load{peer="upf-a"} %s\nsmf_d443f_upf_load{peer="upf-b"} 20\n' "$a" > "$d/metrics-smf.txt"
}

# Portable in-place edit of FILE with sed SCRIPT.
edit() { demo_sed_i "$1" "$2"; }

# NAME KIND ORDER [WANT]: d443f_verdict on $work/NAME must pass (no WANT) or
# fail with WANT among its failure lines.
expect() {
    local name="$1" kind="$2" order="$3" want="${4:-}" rc=0 err
    err="$(d443f_verdict "$work/$name" "$kind" "$order" 2>&1 >/dev/null)" || rc=$?
    if [ -z "$want" ]; then
        [ "$rc" -eq 0 ] && [ -z "$err" ] && grep -qx PASS "$work/$name/verdict.txt" \
            && ok "$name: passes" || not_ok "$name: should pass (rc=$rc): $err"
    else
        [ "$rc" -ne 0 ] && printf '%s\n' "$err" | grep -qF -- "DEMO CHECK FAILED: $want" \
            && grep -qx FAIL "$work/$name/verdict.txt" \
            && ok "$name: fails with '$want'" || not_ok "$name: should fail with '$want' (rc=$rc): $err"
    fi
}
# NAME KIND ORDER UNWANTED: the run must not print UNWANTED.
expect_not() {
    local err
    err="$(d443f_verdict "$work/$1" "$2" "$3" 2>&1 >/dev/null)" || true
    printf '%s\n' "$err" | grep -qF -- "$4" && not_ok "$1: printed '$4': $err" || ok "$1: no '$4'"
}

# --- the good timelines -------------------------------------------------------
timeline "$work/good" compute
expect good compute upf-b,upf-a
grep -q '^1,eas-b,5,10,ok$' "$work/good/rtt.csv" && [ "$(wc -l < "$work/good/rtt.csv")" -eq 11 ] \
    && ok "rtt.csv: a header and one row per job" || not_ok "rtt.csv: $(cat "$work/good/rtt.csv")"
grep -q 'C2: upfd-a LCI metric=90 lci_seq=1797594128 .* seq=1797594128' "$work/good/chain.txt" \
    && ok "chain.txt names the seq pair" || not_ok "chain.txt: $(cat "$work/good/chain.txt")"
timeline "$work/sessions" sessions
expect sessions sessions upf-b,upf-a
timeline "$work/down" upf-b-down
expect down upf-b-down upf-b,upf-a

# --- C2: the LCI pair, by equal seq -------------------------------------------
timeline "$work/seq-off" compute
edit 's/LCI peer=upf-a metric=90 seq=1797594128/LCI peer=upf-a metric=90 seq=1797594129/' "$work/seq-off/smf.log"
expect seq-off compute upf-b,upf-a "C2: no smf 'LCI peer=upf-a metric=90 seq=<s>' with upfd-a's lci_seq (upfd-a: 1797594128; smf: 1797594129)"
# Two 90s from upfd-a (90, fell back to 0, 90 again); smf's line, logged first
# in its own file, carries the second seq. Equal seq pairs them; order does not.
timeline "$work/seq-any-order" compute
cat >> "$work/seq-any-order/upf-a.log" <<'EOF'
upf-a-1  | [2026-12-18T11:50:00.000Z INFO  nextgcore] [demo:d443f-compute-upf] LCI metric=0 lci_seq=1797594600 (eas load unusable: stale; occupancy 0% of 10)
upf-a-1  | [2026-12-18T11:50:10.000Z INFO  nextgcore] [demo:d443f-compute-upf] LCI metric=90 lci_seq=1797594610 (eas busy 90%, occupancy 0% of 10)
EOF
edit 's/LCI peer=upf-a metric=90 seq=1797594128/LCI peer=upf-a metric=90 seq=1797594610/' "$work/seq-any-order/smf.log"
expect seq-any-order compute upf-b,upf-a
# A 90 in upfd-a's log for another reason is not the colocated-eas line.
timeline "$work/seq-why" compute
edit 's/LCI metric=90 lci_seq=1797594128 (eas busy 90%, occupancy 0% of 10)/LCI metric=90 lci_seq=1797594128 (eas busy 0%, occupancy 90% of 10)/' "$work/seq-why/upf-a.log"
expect seq-why compute upf-b,upf-a "C2: upfd-a logged no 'LCI metric=90 lci_seq=<s> (eas busy 90%, occupancy 0% of 10)'"
timeline "$work/sessions-load" sessions
echo "smf-1  | [2026-12-18T11:50:00.000Z INFO  nextgcore] [demo:d443f-compute-upf] LCI peer=upf-a metric=90 seq=1797594600" >> "$work/sessions-load/smf.log"
expect sessions-load sessions upf-b,upf-a "C2: sessions mode let the EAS load reach upf-a's LCI: smf non-zero LCI lines 1"

# --- B1 -----------------------------------------------------------------------
timeline "$work/upf-a" compute
edit 's/chosen=upf-b mode=colocated-eas reason=least-loaded$/chosen=upf-a mode=colocated-eas reason=least-loaded/; s/UPF=172.23.0.8:8805, UE IP=10.45.0.3$/UPF=172.23.0.7:8805, UE IP=10.45.0.3/' "$work/upf-a/smf.log"
expect upf-a compute upf-b,upf-a "B1: demo UE on upf-a (172.23.0.7), expected upf-b (172.23.0.8)"
# No select_upf line at all (smfd without the demo or the compute feature).
timeline "$work/no-select" compute
edit '/select_upf/d; s/UPF=172.23.0.8:8805, UE IP=10.45.0.3$/UPF=172.23.0.7:8805, UE IP=10.45.0.3/' "$work/no-select/smf.log"
expect no-select compute upf-a,upf-b "B1: demo UE on upf-a (172.23.0.7), expected upf-b (172.23.0.8)"
expect_not no-select compute upf-a,upf-b "B1: single UPF"
timeline "$work/single" compute
edit 's/select_upf pool=2 candidates=\[upf-b load=10 assoc=true, upf-a load=90 assoc=true\] chosen=upf-b mode=colocated-eas reason=least-loaded/select_upf pool=1 candidates=[upf-b load=10 assoc=true] chosen=upf-b mode=colocated-eas (single UPF: default peer)/' "$work/single/smf.log"
expect single compute upf-b "B1: single UPF: the demo UE's select_upf had a pool of one"
timeline "$work/tie" compute
edit 's/upf-b load=10 assoc=true, upf-a load=90 assoc=true\] chosen=upf-b mode=colocated-eas reason=least-loaded/upf-b load=10 assoc=true, upf-a load=10 assoc=true] chosen=upf-b mode=colocated-eas reason=tie-break/' "$work/tie/smf.log"
expect tie compute upf-b,upf-a "B1: decided by tie-break, not by load"
# The tenant's tie-break (sessions: both UPFs at 0) is not the demo UE's.
expect_not sessions sessions upf-b,upf-a "tie-break"
# The demo UE's own select_upf line missing: the tenant's (a tie-break, just
# before the tenant's session) must not be read as the demo UE's.
timeline "$work/demo-no-select" sessions
edit '/chosen=upf-a mode=sessions/d' "$work/demo-no-select/smf.log"
expect demo-no-select sessions upf-b,upf-a "[C4] step 1/2 missing"
expect_not demo-no-select sessions upf-b,upf-a "B1:"
# Another UE's session at 10.45.0.30 on upf-a does not count as the demo UE's.
timeline "$work/prefix" compute
echo "smf-1  | [2026-12-18T11:50:00.000Z INFO  nextgcore] PFCP Session Establishment: UPF=172.23.0.7:8805, UE IP=10.45.0.30" >> "$work/prefix/smf.log"
echo "upf-a-1  | [2026-12-18T11:50:00.000Z INFO  nextgcore] Session established: UPF_SEID=0x9, SMF_SEID=0x9, UE_IP=Some(10.45.0.30), UL_TEID=0x1, DL_TEID=0x0" >> "$work/prefix/upf-a.log"
expect prefix compute upf-b,upf-a
timeline "$work/no-ip" compute
edit '/established with IP/d' "$work/no-ip/ue.log"
expect no-ip compute upf-b,upf-a "B1: the demo UE logged no 'PDU Session N established with IP'"

# --- B2 -----------------------------------------------------------------------
timeline "$work/both" compute
echo "upf-a-1  | [2026-12-18T11:50:00.000Z INFO  nextgcore] Session established: UPF_SEID=0x9, SMF_SEID=0x9, UE_IP=Some(10.45.0.3), UL_TEID=0x1, DL_TEID=0x0" >> "$work/both/upf-a.log"
expect both compute upf-b,upf-a "B2: demo UE's session (10.45.0.3) established on upf-b 1 time(s), on upf-a 1 time(s)"

# --- B3 -----------------------------------------------------------------------
# No edn_policy: the AC profile's order picks eas-a, which upf-b cannot reach.
timeline "$work/eas-a" compute
edit 's/JOB job=\([0-9]*\) eas=eas-b rtt=5 predicted=10 src=static deadline=15 mode=static result=ok/JOB job=\1 eas=eas-a rtt=? deadline=15 mode=static result=deadline-miss (no answer)/' "$work/eas-a/ue.log"
edit '/EAS-EXEC/d' "$work/eas-a/eas-b.log"
expect eas-a compute upf-b,upf-a "B3: eesd selected eas-a for the demo UE's jobs, expected eas-b (EAS-EXEC from 10.45.0.3: eas-a 0, eas-b 0; no job reached an EAS)"
# The wrong EAS, reached: the counts say so, and nothing claims that no job ran.
cp -R "$work/eas-a" "$work/eas-a-ran"
for i in 1 2 3 4 5 6 7 8 9 10; do
    sim eas-a "[demo:d443a-edge-budget] EAS-EXEC job=$i src=10.45.0.3 eas=eas-a reqComp=100 avlComp=5 compute=20ms"
done >> "$work/eas-a-ran/eas-a.log"
expect eas-a-ran compute upf-b,upf-a "B3: eesd selected eas-a for the demo UE's jobs, expected eas-b (EAS-EXEC from 10.45.0.3: eas-a 10, eas-b 0)"
expect_not eas-a-ran compute upf-b,upf-a "no job reached an EAS"
timeline "$work/exec-other" compute
echo "eas-a-1  | 2026-12-18T11:50:00.000Z  INFO nextgsim: [demo:d443a-edge-budget] EAS-EXEC job=3 src=10.45.0.3 eas=eas-a reqComp=100 avlComp=5 compute=20ms" >> "$work/exec-other/eas-a.log"
expect exec-other compute upf-b,upf-a "B3: EAS-EXEC on eas-a for the demo UE, expected eas-b only"
timeline "$work/on-device" compute
edit 's/JOB job=\([0-9]*\) eas=eas-b .*/JOB job=\1 on-device fallback reason=ees-unreachable mode=static/' "$work/on-device/ue.log"
expect on-device compute upf-b,upf-a "B3: the demo UE ran its jobs on-device, expected eas-b"

# --- B4 -----------------------------------------------------------------------
timeline "$work/seven" compute
edit 's/JOB job=\([123]\) eas=eas-b rtt=5 predicted=10 src=static deadline=15 mode=static result=ok/JOB job=\1 eas=eas-b rtt=17 predicted=10 src=static deadline=15 mode=static result=deadline-miss/' "$work/seven/ue.log"
expect seven compute upf-b,upf-a "B4: 7/10 jobs result=ok on eas-b, need 8 of 10"
timeline "$work/eight" compute
edit 's/JOB job=\([12]\) eas=eas-b rtt=5 predicted=10 src=static deadline=15 mode=static result=ok/JOB job=\1 eas=eas-b rtt=17 predicted=10 src=static deadline=15 mode=static result=deadline-miss/' "$work/eight/ue.log"
expect eight compute upf-b,upf-a
# sessions: late answers, not lost ones, and the EAS's 20 ms compute.
timeline "$work/sessions-lost" sessions
edit 's/rtt=24 predicted=10 src=static/rtt=?/' "$work/sessions-lost/ue.log"
expect sessions-lost sessions upf-b,upf-a "B4: 0/10 jobs answered late (deadline-miss) by eas-a"
timeline "$work/sessions-fast" sessions
edit 's/compute=20ms/compute=2ms/' "$work/sessions-fast/eas-a.log"
expect sessions-fast sessions upf-b,upf-a "B4: 10/10 jobs answered late (deadline-miss) by eas-a and 0 EAS-EXEC with compute=20ms"

# --- C4: the pool order -------------------------------------------------------
timeline "$work/flip" compute
edit 's/candidates=\[upf-b load=10 assoc=true, upf-a load=90 assoc=true\]/candidates=[upf-a load=90 assoc=true, upf-b load=10 assoc=true]/' "$work/flip/smf.log"
expect flip compute upf-a,upf-b
expect flip compute upf-b,upf-a "[C4] step 1/2 missing"

# --- C6, C7 -------------------------------------------------------------------
timeline "$work/fallback" compute
printf 'upf_d443f_lci_fallback_total{why="missing"} 1\nupf_d443f_lci_fallback_total{why="stale"} 2\n' > "$work/fallback/metrics-upf-a.txt"
expect fallback compute upf-b,upf-a "C6: upf-a fell back to occupancy from the load act on: upf_d443f_lci_fallback_total 1 -> 3"
timeline "$work/mismatch" compute
edit 's/DEMO MODE ACTIVE: d443f-compute-upf=colocated-eas/DEMO MODE ACTIVE: d443f-compute-upf=sessions/' "$work/mismatch/upf-b.log"
expect mismatch compute upf-b,upf-a "C7: upf-b runs 'DEMO MODE ACTIVE: d443f-compute-upf=sessions', expected d443f-compute-upf=colocated-eas"

# eesd in the other mode is fine (it behaves the same in both); with no d443f
# banner at all it is not.
timeline "$work/ees-other" compute
edit 's/d443f-compute-upf=colocated-eas/d443f-compute-upf=sessions/' "$work/ees-other/ees.log"
expect ees-other compute upf-b,upf-a
timeline "$work/ees-none" compute
edit 's/,d443f-compute-upf=colocated-eas//' "$work/ees-none/ees.log"
expect ees-none compute upf-b,upf-a "C7: ees runs 'DEMO MODE ACTIVE: d443a-edge-budget=static', expected d443f-compute-upf=colocated-eas|sessions"

echo "all ${pass} d443f verdict checks passed"
