#!/usr/bin/env bash
# scripts/demo/d446b-selftest.sh: the canned-evidence self-test of D446B's
# verdict (nextgsim#484). No docker, no network: test-harness.sh runs it on
# every PR.
#
#   scripts/demo/d446b-selftest.sh
#
# Each case writes one arm's evidence in the formats the merged code logs
# (d446b-fixtures.sh), changes one thing, and runs d446b_verdict on it. A good arm must pass with no
# failure line; a broken one must fail with the item a revert arm's --expect
# names. Covered: every kind; the establishment-time QER install that must not
# satisfy the chain; a SEID mismatch; timestamp ties (allowed); a second PCF
# create; the rate above the MBR, starved, or errored; the qer_gate delta at 0
# and out of tolerance; the shapes of the three revert arms (supersede, no POST,
# smfd knob off); and the log forms the k8s scenario collects (`kubectl logs`
# with and without --timestamps, one gNB named gnb), for every kind and for the
# timestamp-ordered core chain.
# `cond && ok ... || not_ok ...` throughout: ok only prints and cannot fail.
# shellcheck disable=SC2015
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"
# shellcheck source=scripts/demo/d446b-verdict.sh
. "$here/d446b-verdict.sh"
# shellcheck source=scripts/demo/d446b-fixtures.sh
. "$here/d446b-fixtures.sh"
unset D446B_MBR_BPS D446B_UE_IP D446B_RATE_TOL D446B_XCHECK_TOL D446B_DEMO_GNB D446B_FIXTURE_FORM GITHUB_ACTIONS
work="$(mktemp -d)"
trap 'find "$work" -mindepth 1 -delete 2>/dev/null; rmdir "$work" 2>/dev/null || true' EXIT

pass=0
ok() { pass=$((pass + 1)); printf 'ok %d - %s\n' "$pass" "$*"; }
not_ok() { printf 'not ok - %s\n' "$*" >&2; exit 1; }

# The builders (d446b-fixtures.sh), under the short names the cases use.
core() { d446b_fx_core "$@"; }
sim() { d446b_fx_sim "$@"; }
iperf_json() { d446b_fx_iperf_json "$@"; }
metrics() { d446b_fx_metrics "$@"; }
audit() { d446b_fx_audit "$@"; }
arm() { d446b_fx_arm "$@"; }

# KIND: a new directory holding a good arm of KIND. Called as $(fresh ...), so a
# counter would not survive the subshell: mktemp names the directory.
fresh() { local d; d="$(mktemp -d "$work/arm.XXXXXX")"; arm "$d" "$1"; printf '%s' "$d"; }
# NAME DIR KIND: the arm passes, with no failure line.
passes() {
    local out rc=0
    out="$(d446b_verdict "$2" "$3" 2>&1)" || rc=$?
    [ "$rc" = 0 ] || { printf '%s\n' "$out" >&2; not_ok "$1: failed (rc $rc)"; }
    case "$out" in *"DEMO CHECK FAILED"*) printf '%s\n' "$out" >&2; not_ok "$1: a failure line on a pass" ;; esac
    grep -qx 'VERDICT: PASS' "$2/verdict.txt" || not_ok "$1: verdict.txt does not say PASS"
    ok "$1"
}
# NAME DIR KIND WANT...: the arm fails, and prints `DEMO CHECK FAILED: <WANT>`
# for each WANT.
fails() {
    local name="$1" d="$2" kind="$3" out rc=0 w
    shift 3
    out="$(d446b_verdict "$d" "$kind" 2>&1)" || rc=$?
    [ "$rc" = 1 ] || { printf '%s\n' "$out" >&2; not_ok "$name: rc $rc, expected 1"; }
    for w in "$@"; do
        case "$out" in *"DEMO CHECK FAILED: $w"*) ;; *) printf '%s\n' "$out" >&2; not_ok "$name: no 'DEMO CHECK FAILED: $w'" ;; esac
    done
    grep -qx 'VERDICT: FAIL' "$d/verdict.txt" || not_ok "$name: verdict.txt does not say FAIL"
    ok "$name (fails on: $*)"
}
# FILE ERE: drop FILE's lines matching ERE (one at least).
drop() { grep -qE -- "$2" "$1" || not_ok "drop: /$2/ not in $1"; grep -vE -- "$2" "$1" > "$1.new" || true; mv "$1.new" "$1"; }

# --- every kind, as it must be ---------------------------------------------
for k in arbitrated no-agents off runtime-switch invalid; do
    d="$(fresh "$k")"
    passes "a good $k arm passes" "$d" "$k"
done
d="$(fresh arbitrated)"
d446b_verdict "$d" arbitrated > /dev/null 2>&1 || not_ok "chain.txt: the good arm failed"
[ "$(grep -c '^\[core\] [123]/3 ' "$d/chain.txt")" = 3 ] \
    && grep -q '^\[core\] 3/3 .*Installed PCF PCC rule PccRule-af-1-1-1 on ref=1 (SEID=0x1)' "$d/chain.txt" \
    && grep -q '^\[gnb-east\] 6/6 .*ActuationSucceeded' "$d/chain.txt" \
    && ok "chain.txt records the gNB chain and the core chain's three lines" || not_ok "chain.txt lacks a chain"

# --- the core chain ---------------------------------------------------------
d="$(fresh arbitrated)"
drop "$d/upf.log" '10:00:19\.510Z'
fails "only the establishment-time 'Installed 1 QERs' does not satisfy the chain" "$d" arbitrated \
    "core-chain: upfd logged no Installed ... QERs for SEID=0x1 at or after"
d="$(fresh arbitrated)"
demo_sed_i 's/10:00:19\.510Z INFO  nextgcore_upf\] Installed 1 QERs for SEID=0x1/10:00:19.510Z INFO  nextgcore_upf] Installed 1 QERs for SEID=0x2/' "$d/upf.log"
fails "a QER install on another SEID does not satisfy the chain" "$d" arbitrated "core-chain: upfd logged no"
d="$(fresh arbitrated)"
demo_sed_i 's/19\.510Z INFO  nextgcore_upf\] Installed 1 QERs for SEID=0x1$/19.510Z INFO  nextgcore_upf] Installed 1 QERs for SEID=0x1f/' "$d/upf.log"
fails "a QER install for SEID=0x1f does not match SEID=0x1" "$d" arbitrated "core-chain: upfd logged no Installed ... QERs for SEID=0x1 "
d="$(fresh arbitrated)"
demo_sed_i -e 's/19\.510Z/19.500Z/' "$d/upf.log"
demo_sed_i -e 's/19\.520Z/19.500Z/' "$d/smf.log"
passes "three lines in one millisecond: ties are allowed" "$d" arbitrated
d="$(fresh arbitrated)"
demo_sed_i -e 's/19\.520Z/19.505Z/' "$d/smf.log"
fails "smfd's Installed line before upfd's QER install" "$d" arbitrated "core-chain: smfd logged no Installed PCF PCC rule"
d="$(fresh arbitrated)"
demo_sed_i 's|MBR UL/DL=0/1000000 bps|MBR UL/DL=0/100000000 bps|' "$d/smf.log"
fails "an MBR other than fair-1's" "$d" arbitrated "core-chain: smfd never logged Requesting"
d="$(fresh arbitrated)"
core smf 19 530 "PCF PCC rule PccRule-af-1-1-2 not installed on ref=1 (SEID=0x1): no downlink flow" >> "$d/smf.log"
fails "a rule smfd did not install" "$d" arbitrated "smf-warn: smfd logged 1"

# --- the gNB chain and the counts ---------------------------------------------
d="$(fresh arbitrated)"
core pcf 50 0 "App session create installed 1 AF PCC rule(s) on sess_id=1" >> "$d/pcf.log"
fails "a second PCF create" "$d" arbitrated "count: 1 Executed audit(s) on gnb-east and 2 pcfd"
d="$(fresh arbitrated)"
drop "$d/gnb-east.log" 'Superseded \(premium-1\)'
fails "no Superseded record" "$d" arbitrated "gnb-chain: [gnb-east] step 4/6 missing"
d="$(fresh arbitrated)"
drop "$d/gnb-east.log" 'IntentSubmitted \(fair-1\)'
fails "fair-1 never submitted" "$d" arbitrated "gnb-chain: [gnb-east] step 1/2 missing"
d="$(fresh arbitrated)"
drop "$d/gnb-east.log" 'ActuationSucceeded'
audit 30 9 "ActuationFailed (fair-1) intent 7b1c attempt 3/3: 500 PDU_SESSION_NOT_AVAILABLE; not signalled, attempts exhausted" >> "$d/gnb-east.log"
fails "no 201" "$d" arbitrated "gnb-chain: [gnb-east] step 6/6 missing"
d="$(fresh arbitrated)"
drop "$d/gnb-east.log" 'DEMO MODE ACTIVE'
fails "no banner" "$d" arbitrated "banner: gnb-east did not log DEMO MODE ACTIVE"

# --- setup, listener, posture -------------------------------------------------
d="$(fresh arbitrated)"
demo_sed_i 's/with IP 10\.45\.0\.2/with IP 10.45.0.3/' "$d/ue.log"
fails "the UE's address is not the one the POST names" "$d" arbitrated "setup: the UE's PDU session has '10.45.0.3'"
d="$(fresh arbitrated)"
echo 'tcp   LISTEN 0      5              0.0.0.0:5201       0.0.0.0:*' >> "$d/ss.txt"
fails "iperf3 also on 0.0.0.0:5201" "$d" arbitrated "listener: iperf3 on 10.45.0.1:5201: 1 socket(s); on another :5201 address: 1"
d="$(fresh arbitrated)"
drop "$d/ss.txt" '5201'
fails "no iperf3 listener" "$d" arbitrated "listener: iperf3 on 10.45.0.1:5201: 0 socket(s)"
d="$(fresh arbitrated)"
demo_sed_i 's/pcc_sdf_enforcement=true: the/pcc_sdf_enforcement=false: the/' "$d/smf.log"
fails "smfd's knob off" "$d" arbitrated "posture: smfd did not log"

# --- rate and cross-check -----------------------------------------------------
d="$(fresh arbitrated)"
iperf_json "$d/iperf.json" 1200000 20 1900 2000
fails "intervals 3-20 above MBR x 1.1" "$d" arbitrated "rate: mean 1200000 bps over 17 s"
d="$(fresh arbitrated)"
jq '.intervals |= [.[] | if .sum.start < 3 then .sum.bits_per_second = 9000000 else . end]' "$d/iperf.json" > "$d/i" && mv "$d/i" "$d/iperf.json"
passes "a burst in seconds 0-2 is not counted" "$d" arbitrated
d="$(fresh arbitrated)"
iperf_json "$d/iperf.json" 400000 20 1900 2000
fails "received under half the MBR: starved, not capped (vacuous pass)" "$d" arbitrated "rate: only 6800000 bits in 17 s"
d="$(fresh arbitrated)"
iperf_json "$d/iperf.json" 990000 20 1900 2000 "control socket has closed unexpectedly"
fails "an iperf3 error is a failure, not a pass on partial intervals" "$d" arbitrated "rate: iperf3 reported an error: control socket"
d="$(fresh arbitrated)"
rm "$d/iperf.json"
fails "no iperf3 JSON" "$d" arbitrated "rate: no iperf3 JSON" "cross-check: no iperf3 JSON"
d="$(fresh arbitrated)"
iperf_json "$d/iperf.json" 990000 2 1900 2000
fails "no interval from second 3 on" "$d" arbitrated "rate: iperf3 has no interval from second 3 on"
d="$(fresh arbitrated)"
metrics "$d/upf-metrics-after.prom" 0
fails "qer_gate delta 0 while capped" "$d" arbitrated "cross-check: qer_gate dropped 0, iperf3 lost 1900"
d="$(fresh arbitrated)"
metrics "$d/upf-metrics-after.prom" 1500
fails "lost_packets and the qer_gate delta 21% apart" "$d" arbitrated "cross-check: qer_gate dropped 1500, iperf3 lost 1900"
d="$(fresh arbitrated)"
metrics "$d/upf-metrics-before.prom" 100
metrics "$d/upf-metrics-after.prom" 2000
passes "the delta, not the absolute count" "$d" arbitrated
d="$(fresh arbitrated)"
rm "$d/upf-metrics-before.prom"
fails "no scrape before the run" "$d" arbitrated "cross-check: no upf_dataplane_dropped_packets_by_reason_total"

# --- the baseline, the kill switch, the runtime switch, the gate ---------------
d="$(fresh no-agents)"
core pcf 30 0 "App session create installed 1 AF PCC rule(s) on sess_id=1" >> "$d/pcf.log"
fails "no-agents with a PCF create" "$d" no-agents "count: 0 IntentSubmitted, 0 Executed, 1 pcfd"
d="$(fresh no-agents)"
iperf_json "$d/iperf.json" 1500000 20 3 33000
fails "no-agents under 2 x MBR" "$d" no-agents "rate: mean 1500000 bps"
d="$(fresh no-agents)"
metrics "$d/upf-metrics-after.prom" 7
fails "no-agents with qer_gate drops" "$d" no-agents "cross-check: qer_gate dropped 7 packets with no AF rule"
d="$(fresh no-agents)"
drop "$d/gnb-east.log" 'DEMO MODE ACTIVE'
sim gnb-east 2 "DEMO MODE ACTIVE: d446b-agent-mbr=arbitrated" >> "$d/gnb-east.log"
fails "no-agents announced as arbitrated" "$d" no-agents "banner: gnb-east did not log DEMO MODE ACTIVE: ...d446b-agent-mbr=no-agents"
d="$(fresh off)"
sim gnb-west 20 "[demo:d446a-agent-conflict] audit #1: IntentSubmitted (energy-1)" >> "$d/gnb-west.log"
fails "off with a demo line on gnb-west" "$d" off "banner: kill switch: 1 demo line(s)"
d="$(fresh off)"
printf 'nextg_demo_enabled{demo="d446b-agent-mbr",mode="arbitrated"} 1\n' > "$d/demo-metrics.prom"
fails "off with a demo metric" "$d" off "banner: kill switch: 0 demo line(s) on the gNBs, and a nextg_demo_enabled series"
d="$(fresh runtime-switch)"
drop "$d/gnb-east.log" 'from nr-cli'
fails "runtime-switch with no switch line" "$d" runtime-switch "switch: gnb-east never logged" "gnb-chain: [gnb-east] step 1/7 missing"
d="$(fresh runtime-switch)"
iperf_json "$d/iperf-2.json" 19500000 20 3 33000
fails "runtime-switch still uncapped after the switch" "$d" runtime-switch "rate: after the switch: mean 19500000 bps"
d="$(fresh runtime-switch)"
iperf_json "$d/iperf-1.json" 990000 20 1900 2000
fails "runtime-switch capped before the switch" "$d" runtime-switch "rate: before the switch: mean 990000 bps"
d="$(fresh invalid)"
drop "$d/gnb-east.log" 'unknown mode'
fails "invalid without the refusal" "$d" invalid "gate: gnb-east did not log"
d="$(fresh invalid)"
sim gnb-east 2 "DEMO MODE ACTIVE: d446b-agent-mbr=bogus" >> "$d/gnb-east.log"
fails "invalid with a banner" "$d" invalid "gate: gnb-east announced a demo mode"
d="$(fresh arbitrated)"
err="$(d446b_verdict "$d" sideways 2>&1)" && not_ok "an unknown kind passed" || true
case "$err" in *"unknown kind 'sideways'"*) ok "an unknown kind is refused" ;; *) not_ok "unknown kind: $err" ;; esac

# --- the revert arms' shapes: each fails on its --expect item -----------------
# 446-supersede (d446b-reverts.sh): the queue is bypassed, both intents execute,
# and the last executed (premium-1, the lower priority, sorted last) is POSTed.
d="$(fresh arbitrated)"
audit 18 6 "Executed (premium-1) AdjustQos ue:10.45.0.2/dl marBwDl=100 Mbps: Npcf_PolicyAuthorization_Create to http://172.23.0.13:7777" >> "$d/gnb-east.log"
demo_sed_i 's|MBR UL/DL=0/1000000 bps|MBR UL/DL=0/100000000 bps|' "$d/smf.log"
iperf_json "$d/iperf.json" 19500000 20 3 33000
metrics "$d/upf-metrics-after.prom" 0
fails "the 446-supersede shape" "$d" arbitrated "count: 2 Executed" "rate:"
# 446b-post: the POST is never sent.
d="$(fresh arbitrated)"
drop "$d/gnb-east.log" 'ActuationSucceeded'
drop "$d/pcf.log" 'App session create'
drop "$d/smf.log" 'PCF PCC rule'
drop "$d/upf.log" '19\.510Z'
iperf_json "$d/iperf.json" 19500000 20 3 33000
metrics "$d/upf-metrics-after.prom" 0
fails "the 446b-post shape" "$d" arbitrated "rate:" "count:" "core-chain:"
# knob-off: pcfd installs the rule, smfd does not enforce it.
d="$(fresh arbitrated)"
demo_sed_i 's/pcc_sdf_enforcement=true: the PCF.s PCC rules are enforced/pcc_sdf_enforcement=false: the PCF'"'"'s PCC rules are not enforced/' "$d/smf.log"
drop "$d/smf.log" 'PCF PCC rule'
drop "$d/upf.log" '19\.510Z'
iperf_json "$d/iperf.json" 19500000 20 3 33000
metrics "$d/upf-metrics-after.prom" 0
fails "the knob-off shape" "$d" arbitrated "rate:" "posture:" "core-chain:"

# --- the k8s log forms (C484-k8s): kubectl logs, with and without --timestamps,
# one gNB named gnb (D446B_DEMO_GNB) and no gnb-west.log ------------------------
for form in kubectl kubectl-ts; do
    export D446B_FIXTURE_FORM="$form" D446B_DEMO_GNB=gnb
    for k in arbitrated no-agents off runtime-switch invalid; do
        d="$(fresh "$k")"
        [ ! -e "$d/gnb-east.log" ] && [ ! -e "$d/gnb-west.log" ] || not_ok "$form: a gnb-east or gnb-west log was written"
        passes "$form: a good $k arm passes" "$d" "$k"
    done
    d="$(fresh arbitrated)"
    want='^\[2026-'
    [ "$form" = kubectl ] || want='^2026-[^ ]+Z \[2026-'
    head -1 "$d/smf.log" | grep -qE -- "$want" || not_ok "$form: smf.log is not in the $form form: $(head -1 "$d/smf.log")"
    d446b_verdict "$d" arbitrated > /dev/null 2>&1 || not_ok "$form: the good arm failed"
    grep -q '^\[core\] 3/3 .*Installed PCF PCC rule PccRule-af-1-1-1' "$d/chain.txt" \
        && grep -q '^\[gnb\] 6/6 .*ActuationSucceeded' "$d/chain.txt" \
        && ok "$form: chain.txt records the core chain and the gNB chain under the label gnb" \
        || not_ok "$form: chain.txt lacks a chain"
    d="$(fresh arbitrated)"
    drop "$d/upf.log" '10:00:19\.510Z'
    fails "$form: only the establishment-time QER install does not satisfy the chain" "$d" arbitrated \
        "core-chain: upfd logged no Installed ... QERs for SEID=0x1 at or after"
    d="$(fresh arbitrated)"
    demo_sed_i -e 's/\[2026-12-19T10:00:19\.510Z/[2026-12-19T10:00:19.500Z/' "$d/upf.log"
    demo_sed_i -e 's/\[2026-12-19T10:00:19\.520Z/[2026-12-19T10:00:19.500Z/' "$d/smf.log"
    passes "$form: three lines in one millisecond: ties are allowed" "$d" arbitrated
    d="$(fresh arbitrated)"
    demo_sed_i -e 's/\[2026-12-19T10:00:19\.520Z/[2026-12-19T10:00:19.505Z/' "$d/smf.log"
    fails "$form: smfd's Installed line before upfd's QER install" "$d" arbitrated "core-chain: smfd logged no Installed PCF PCC rule"
    d="$(fresh arbitrated)"
    drop "$d/gnb.log" 'Superseded \(premium-1\)'
    fails "$form: no Superseded record, named under gnb" "$d" arbitrated "gnb-chain: [gnb] step 4/6 missing"
    d="$(fresh off)"
    : > "$d/gnb.log"
    fails "$form: off with a silent gNB proves nothing" "$d" off "banner: kill switch: gnb never logged Received NG Setup Response"
done
# kubectl --timestamps: the kubectl timestamp is not the one compared. Here it
# runs backwards (upfd's line stamped earlier by kubectl than smfd's Requesting)
# while nextgcore's own timestamps are in order: the chain holds.
d="$(fresh arbitrated)"
demo_sed_i -e 's/^2026-12-19T10:00:19\.510417000Z /2026-12-19T10:00:01.000000000Z /' "$d/upf.log"
grep -q '^2026-12-19T10:00:01\.000000000Z \[2026-12-19T10:00:19\.510Z' "$d/upf.log" || not_ok "kubectl-ts: the kubectl timestamp was not rewritten"
passes "kubectl-ts: the chain is ordered by nextgcore's timestamp, not kubectl's" "$d" arbitrated
unset D446B_FIXTURE_FORM D446B_DEMO_GNB
d="$(fresh arbitrated)"
D446B_FIXTURE_FORM=sideways d446b_fx_prefix smf 1 0 2> "$work/err" && not_ok "an unknown fixture form passed" || true
grep -q "unknown D446B_FIXTURE_FORM 'sideways'" "$work/err" && ok "an unknown fixture form is refused" || not_ok "unknown form: $(cat "$work/err")"

echo "d446b-selftest: all $pass cases passed"
