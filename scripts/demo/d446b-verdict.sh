#!/usr/bin/env bash
# scripts/demo/d446b-verdict.sh: the verdict of one D446B arm (nextgsim#484),
# read from that arm's evidence alone. Sourced by d446b-check.sh (after a run)
# and d446b-selftest.sh (canned evidence); it needs no docker, only jq.
#
#   d446b_verdict DIR KIND
#
# KIND is what the arm must show:
#   arbitrated      fair-1 wins, one POST, one AF PCC rule enforced at the UPF on
#                   the UE's session, and the downlink capped at the MBR.
#   no-agents       the baseline: the demo is on, no intent, no POST, no AF rule;
#                   the downlink is not capped.
#   off             demo.enabled false: no demo line or metric anywhere; the
#                   downlink is not capped.
#   runtime-switch  no-agents, an uncapped iperf run, `set mode=arbitrated` from
#                   nr-cli, then the arbitrated chain and a capped iperf run.
#   invalid         mode bogus: the demo gNB refuses to start, naming the mode.
#
# DIR holds the logs of the demo gNB (<D446B_DEMO_GNB>.log), gnb-west (compose
# only; a missing file counts as no line), pcf, smf, upf and ue (<service>.log),
# as `docker compose logs` or `kubectl logs [--timestamps]` writes them, ss.txt
# (`ss -ltnu` in the UPF's netns), demo-metrics.prom (nr-cli `demo metrics` on
# the demo gNB), and per iperf run the UE's iperf3 JSON
# and upfd's /metrics right before and after it:
#   one run (arbitrated, no-agents, off): iperf.json, upf-metrics-before.prom,
#     upf-metrics-after.prom
#   runtime-switch: iperf-1.json, upf-metrics-1-{before,after}.prom (before the
#     switch) and iperf-2.json, upf-metrics-2-{before,after}.prom (after it)
#
# Environment (the defaults are config/demo-agent-mbr/gnb.yaml's and compose's):
#   D446B_DEMO_GNB     the demo gNB's service: its log file's name and the label
#                      in every message (gnb-east; the k8s scenario's is gnb)
#   D446B_MBR_BPS      fair-1's marBwDl in bit/s (1000000)
#   D446B_UE_IP        policy_authorization.ue_ipv4 (10.45.0.2)
#   D446B_RATE_TOL     capped: mean <= MBR x (1 + tol) (0.10)
#   D446B_XCHECK_TOL   capped: iperf lost_packets within this fraction of the
#                      qer_gate drop delta (0.15)
#
# It writes DIR/chain.txt (the matched evidence chain) and DIR/verdict.txt (one
# PASS or FAIL line per item, then VERDICT), prints every failure as
# `DEMO CHECK FAILED: <item>: <why>` (a revert arm's --expect names the item),
# and returns 1 if any item failed. Every item is always evaluated: a broken
# chain does not hide the rate, and the reverse.
#
# Items:
#   setup        the UE's PDU session has D446B_UE_IP (the address the POST names)
#   listener     iperf3 listens on 10.45.0.1:5201 and on no other :5201 address
#   posture      smfd logged smf.policy.pcc_sdf_enforcement=true
#   banner       the demo gNB logged DEMO MODE ACTIVE for d446b-agent-mbr (off:
#                it is up (NG Setup Response), and no demo line on any gNB and
#                no nextg_demo_enabled series)
#   gnb-chain    the audit, in order: IntentSubmitted premium-1 and fair-1 ->
#                ConflictDetected on QosFlow:ue:<ip>/dl -> Resolved winner fair-1
#                -> Superseded premium-1 -> Executed fair-1 -> ActuationSucceeded
#                fair-1 201
#   count        exactly one Executed audit and one pcfd `App session create
#                installed 1 AF PCC rule(s)` (none of either without a contest)
#   core-chain   on one UPF SEID, by timestamp (ties allowed): smfd Requesting
#                PCF PCC rule PccRule-af-... (SEID=s) ... MBR UL/DL=<u>/<MBR> ->
#                upfd Installed <n> QERs for SEID=s -> smfd Installed PCF PCC rule
#                <same rule> (SEID=s). upfd's establishment-time QER install
#                comes before the Requesting line, so it cannot stand in.
#   smf-warn     no smfd `PCF PCC rule ... not installed`
#   rate         iperf3 JSON, intervals from second 3 on: no `error`; capped:
#                mean <= MBR x (1 + tol) and >= 0.5 x MBR x window received;
#                uncapped: mean >= 2 x MBR
#   cross-check  upfd's upf_dataplane_dropped_packets_by_reason_total
#                {reason="qer_gate"} delta over the run: capped: > 0 and within
#                tol of iperf's lost_packets; uncapped: 0
#   switch       runtime-switch: nextgsim-demo's `audit: mode no-agents ->
#                arbitrated from nr-cli` before the chain
#   gate         invalid: the demo gNB logged `unknown mode "bogus" for demo
#                "d446b-agent-mbr"` and no DEMO MODE ACTIVE

D446B_KEY=d446b-agent-mbr

# TEXT as a POSIX ERE matching it literally.
# shellcheck disable=SC2016  # a literal sed bracket expression
d446b_ere() { printf '%s' "$1" | sed 's/[][\.*^$()+?{}|]/\\&/g'; }
# Lines of FILE matching ERE (0 when FILE is missing).
d446b_count() { if [ -f "$2" ]; then grep -cE -- "$1" "$2" || true; else echo 0; fi; }
# The address of the last `PDU Session N established with IP <a>` in FILE.
d446b_ue_ip() {
    [ -f "$1" ] || return 0
    sed -n 's/.*PDU Session [0-9][0-9]* established with IP \([0-9][0-9.]*\).*/\1/p' "$1" | tail -1
}
# A Prometheus sample's value in FILE: the line starting with SERIES (the
# family name and its labels, as rendered) and a space. Empty when absent.
d446b_sample() {
    [ -f "$2" ] || return 0
    D446B_S="$1 " awk 'index($0, ENVIRON["D446B_S"]) == 1 { v = $NF } END { if (v != "") print v }' "$2"
}
# The first line of FILE matching ERE whose `[<ts> ` timestamp (nextgcore's
# env_logger format) is not before AFTER, printed as `<ts>\t<line>`. AFTER
# empty: any. The `[<ts> ` opens the line (`kubectl logs`), or follows
# compose's `<svc>-1  | `, an RFC 3339 `<ts>Z ` (`kubectl logs --timestamps`,
# `docker compose logs -t`), or both. The nextgcore timestamp is the one
# compared, so every form agrees. Timestamps are one UTC ISO-8601 format, so
# they compare as strings.
d446b_first_at_or_after() {
    local file="$1" re="$2" after="${3:-}"
    [ -f "$file" ] || return 0
    D446B_RE="$re" awk -v after="$after" '
        $0 ~ ENVIRON["D446B_RE"] {
            ts = ""
            if (match($0, /^([^ ]+-[0-9]+ +[|] )?([0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9:.]+Z )?[[][0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[^ ]+ /)) {
                m = substr($0, RSTART, RLENGTH)
                i = index(m, "[")
                ts = substr(m, i + 1, RLENGTH - i - 1)
            }
            if (ts == "") next
            if (after == "" || ts >= after) { print ts "\t" $0; exit }
        }' "$file"
}

d446b_verdict() {
    local dir="$1" kind="$2"
    local mbr="${D446B_MBR_BPS:-1000000}" ue_ip="${D446B_UE_IP:-10.45.0.2}"
    local tol="${D446B_RATE_TOL:-0.10}" xtol="${D446B_XCHECK_TOL:-0.15}"
    case "$kind" in
        arbitrated|no-agents|off|runtime-switch|invalid) ;;
        *) demo_fail "d446b_verdict: unknown kind '$kind'"; return 1 ;;
    esac
    local V="$dir/verdict.txt" C="$dir/chain.txt" failed=0
    : > "$V"
    : > "$C"
    bad() { printf 'FAIL %s\n' "$1" >> "$V"; demo_fail "$1" || true; failed=1; }
    good() { printf 'PASS %s\n' "$1" >> "$V"; demo_info "$1"; }
    local gnb="${D446B_DEMO_GNB:-gnb-east}"
    local east="$dir/$gnb.log" west="$dir/gnb-west.log" smf="$dir/smf.log"
    local upf="$dir/upf.log" pcf="$dir/pcf.log" ip_re audit
    ip_re="$(d446b_ere "$ue_ip")"
    audit="\\[demo:$D446B_KEY\\] audit #[0-9]+: "

    # --- gate (invalid) ------------------------------------------------------
    if [ "$kind" = invalid ]; then
        if grep -qF -- "unknown mode \"bogus\" for demo \"$D446B_KEY\"" "$east" 2>/dev/null; then
            good "gate: $gnb refused mode bogus: $(grep -F -- 'unknown mode "bogus"' "$east" | head -1 | sed 's/.*demo config: //')"
        else
            bad "gate: $gnb did not log 'unknown mode \"bogus\" for demo \"$D446B_KEY\"'"
        fi
        if [ "$(d446b_count 'DEMO MODE ACTIVE' "$east")" -eq 0 ]; then
            good "gate: $gnb never announced a demo mode"
        else
            bad "gate: $gnb announced a demo mode although its mode is bogus"
        fi
        d446b_end "$V" "$failed"
        return "$failed"
    fi

    # --- setup ---------------------------------------------------------------
    local got_ip
    got_ip="$(d446b_ue_ip "$dir/ue.log")"
    if [ "$got_ip" = "$ue_ip" ]; then
        good "setup: the UE's PDU session has $ue_ip, the address the POST names"
    else
        bad "setup: the UE's PDU session has '${got_ip:-no address}', not $ue_ip (policy_authorization.ue_ipv4)"
    fi

    # --- listener --------------------------------------------------------------
    local on others
    on="$(d446b_count '[[:space:]]10\.45\.0\.1:5201[[:space:]]' "$dir/ss.txt")"
    others="$(grep -E ':5201[[:space:]]' "$dir/ss.txt" 2>/dev/null | grep -vcE '[[:space:]]10\.45\.0\.1:5201[[:space:]]' || true)"
    if [ "$on" -gt 0 ] && [ "${others:-0}" -eq 0 ]; then
        good "listener: iperf3 listens on 10.45.0.1:5201 only"
    else
        bad "listener: iperf3 on 10.45.0.1:5201: $on socket(s); on another :5201 address: ${others:-0} (ss.txt)"
    fi

    # --- posture ---------------------------------------------------------------
    if grep -q 'smf.policy.pcc_sdf_enforcement=true:' "$smf" 2>/dev/null; then
        good "posture: smfd enforces the PCF's PCC rules at the UPF (pcc_sdf_enforcement=true)"
    else
        bad "posture: smfd did not log smf.policy.pcc_sdf_enforcement=true ($(grep -o 'smf.policy.pcc_sdf_enforcement=[a-z]*' "$smf" 2>/dev/null | head -1 || true))"
    fi

    # --- banner ----------------------------------------------------------------
    local want_mode=arbitrated
    [ "$kind" = arbitrated ] || want_mode=no-agents
    if [ "$kind" = off ]; then
        local f n
        n=0
        for f in "$east" "$west"; do
            n=$((n + $(d446b_count 'DEMO MODE ACTIVE|\[demo:' "$f")))
        done
        if ! grep -q 'Received NG Setup Response' "$east" 2>/dev/null; then
            bad "banner: kill switch: $gnb never logged Received NG Setup Response, so its silence proves nothing"
        elif [ "$n" -eq 0 ] && ! grep -q 'nextg_demo_enabled' "$dir/demo-metrics.prom" 2>/dev/null; then
            good "banner: kill switch: $gnb is up; no demo line on the gNBs, no nextg_demo_enabled series"
        else
            bad "banner: kill switch: $n demo line(s) on the gNBs$(grep -q 'nextg_demo_enabled' "$dir/demo-metrics.prom" 2>/dev/null && echo ', and a nextg_demo_enabled series')"
        fi
    elif grep -qE "DEMO MODE ACTIVE: .*$D446B_KEY=$want_mode" "$east" 2>/dev/null; then
        good "banner: $gnb runs $D446B_KEY=$want_mode"
    else
        bad "banner: $gnb did not log DEMO MODE ACTIVE: ...$D446B_KEY=$want_mode"
    fi

    # --- switch ----------------------------------------------------------------
    local switch_re="audit: mode no-agents -> arbitrated from nr-cli"
    if [ "$kind" = runtime-switch ]; then
        if grep -qF -- "$switch_re" "$east" 2>/dev/null; then
            good "switch: $gnb switched no-agents -> arbitrated from nr-cli"
        else
            bad "switch: $gnb never logged '$switch_re'"
        fi
    fi

    # --- gnb-chain and count -----------------------------------------------------
    local contest=0 executed creates
    case "$kind" in arbitrated|runtime-switch) contest=1 ;; esac
    executed="$(d446b_count "${audit}Executed " "$east")"
    creates="$(d446b_count 'App session create installed 1 AF PCC rule\(s\) on sess_id=' "$pcf")"
    if [ "$contest" = 1 ]; then
        local chain_out
        local steps=()
        [ "$kind" = runtime-switch ] && steps+=("$(d446b_ere "$switch_re")")
        steps+=(
            "${audit}IntentSubmitted \\(premium-1\\) AdjustQos target=ue:${ip_re}/dl marBwDl=100 Mbps"
            "${audit}ConflictDetected \\([a-z0-9-]+\\) .* on QosFlow:ue:${ip_re}/dl"
            "${audit}Resolved \\(fair-1\\) winner fair-1 "
            "${audit}Superseded \\(premium-1\\) by fair-1: not executed"
            "${audit}Executed \\(fair-1\\) AdjustQos ue:${ip_re}/dl marBwDl=1 Mbps: Npcf_PolicyAuthorization_Create to "
            "${audit}ActuationSucceeded \\(fair-1\\) intent [^ ]+ attempt [1-3]/3: 201 Created"
        )
        if chain_out="$(assert_log_order "$east" "$gnb" "${steps[@]}" 2>&1)" \
            && chain_out="$chain_out"$'\n'"$(assert_log_order "$east" "$gnb" \
                "${audit}IntentSubmitted \\(fair-1\\) AdjustQos target=ue:${ip_re}/dl marBwDl=1 Mbps" \
                "${audit}ConflictDetected " 2>&1)"; then
            printf '%s\n' "$chain_out" >> "$C"
            good "gnb-chain: submitted, conflict on QosFlow:ue:$ue_ip/dl, fair-1 wins, premium-1 superseded, one POST, 201"
        else
            printf '%s\n' "$chain_out" >> "$C"
            bad "gnb-chain: $(printf '%s\n' "$chain_out" | sed -n 's/^DEMO CHECK FAILED: //p' | head -1)"
        fi
        if [ "$executed" -eq 1 ] && [ "$creates" -eq 1 ]; then
            good "count: one Executed audit, one pcfd app session create with 1 AF PCC rule"
        else
            bad "count: $executed Executed audit(s) on $gnb and $creates pcfd app session create(s) with 1 AF PCC rule, expected 1 and 1"
        fi
    else
        local submitted
        submitted="$(d446b_count "${audit}IntentSubmitted " "$east")"
        if [ "$submitted" -eq 0 ] && [ "$executed" -eq 0 ] && [ "$creates" -eq 0 ] \
            && [ "$(d446b_count 'App session create' "$pcf")" -eq 0 ]; then
            good "count: no intent, no Executed audit, no pcfd app session"
        else
            bad "count: $submitted IntentSubmitted, $executed Executed, $(d446b_count 'App session create' "$pcf") pcfd app session line(s), expected none in $kind"
        fi
    fi

    # --- core-chain and smf-warn ---------------------------------------------------
    if [ "$contest" = 1 ]; then
        local a b c rule seid ts_a ts_b
        a="$(d446b_first_at_or_after "$smf" "Requesting PCF PCC rule PccRule-af-[0-9]+-[0-9]+-1 on ref=[^ ]+ \\(SEID=0x[0-9a-f]+\\): .*MBR UL/DL=[0-9]+/$mbr bps" '')"
        if [ -z "$a" ]; then
            bad "core-chain: smfd never logged Requesting PCF PCC rule PccRule-af-... (SEID=...) with MBR DL $mbr bps"
        else
            ts_a="${a%%$'\t'*}"
            rule="$(printf '%s' "$a" | sed -E 's/.*Requesting PCF PCC rule ([^ ]+) on .*/\1/')"
            seid="$(printf '%s' "$a" | sed -E 's/.*\(SEID=(0x[0-9a-f]+)\).*/\1/')"
            printf '[core] 1/3 %s\n' "${a#*$'\t'}" >> "$C"
            b="$(d446b_first_at_or_after "$upf" "Installed [0-9]+ QERs for SEID=${seid}([^0-9a-fx]|\$)" "$ts_a")"
            if [ -z "$b" ]; then
                bad "core-chain: upfd logged no Installed ... QERs for SEID=$seid at or after smfd's Requesting line ($ts_a)"
            else
                ts_b="${b%%$'\t'*}"
                printf '[core] 2/3 %s\n' "${b#*$'\t'}" >> "$C"
                c="$(d446b_first_at_or_after "$smf" "Installed PCF PCC rule $(d446b_ere "$rule") on ref=[^ ]+ \\(SEID=${seid}\\)" "$ts_b")"
                if [ -z "$c" ]; then
                    bad "core-chain: smfd logged no Installed PCF PCC rule $rule (SEID=$seid) at or after upfd's QER install ($ts_b)"
                else
                    printf '[core] 3/3 %s\n' "${c#*$'\t'}" >> "$C"
                    good "core-chain: $rule on UPF SEID $seid: smfd requested MBR DL $mbr bps, upfd installed its QER, smfd confirmed"
                fi
            fi
        fi
        local warn
        warn="$(d446b_count 'PCF PCC rule [^ ]+ not installed' "$smf")"
        if [ "$warn" -eq 0 ]; then
            good "smf-warn: no PCF PCC rule was left not installed"
        else
            bad "smf-warn: smfd logged $warn 'PCF PCC rule ... not installed' line(s)"
        fi
    fi

    # --- rate and cross-check ------------------------------------------------------
    case "$kind" in
        arbitrated) d446b_rate "" capped "" ;;
        no-agents|off) d446b_rate "" uncapped "" ;;
        runtime-switch)
            d446b_rate "-1" uncapped "before the switch: "
            d446b_rate "-2" capped "after the switch: " ;;
    esac

    d446b_end "$V" "$failed"
    return "$failed"
}

# SUFFIX WANT LABEL: the rate and cross-check items of one iperf run, the files
# iperf${SUFFIX}.json and upf-metrics${SUFFIX}-{before,after}.prom. WANT capped
# or uncapped. Uses d446b_verdict's locals (dir, mbr, tol, xtol, bad, good).
d446b_rate() {
    local sfx="$1" want="$2" label="$3"
    local json="$dir/iperf$sfx.json" err stats n secs bits mean lost packets
    if [ ! -s "$json" ] || ! jq -e . "$json" > /dev/null 2>&1; then
        bad "rate: ${label}no iperf3 JSON (iperf$sfx.json)"
        bad "cross-check: ${label}no iperf3 JSON (iperf$sfx.json)"
        return 0
    fi
    err="$(jq -r '.error // empty' "$json")"
    stats="$(jq -r '[.intervals[]? | .sum | select(.start >= 3)]
        | "\(length) \(map(.seconds) | add // 0) \(map(.bits_per_second * .seconds) | add // 0)"' "$json")"
    read -r n secs bits <<< "$stats"
    lost="$(jq -r '.end.sum.lost_packets // empty' "$json")"
    packets="$(jq -r '.end.sum.packets // empty' "$json")"
    if [ -n "$err" ]; then
        bad "rate: ${label}iperf3 reported an error: $err"
    elif [ "$n" -eq 0 ] || ! awk -v s="$secs" 'BEGIN { exit !(s > 0) }'; then
        bad "rate: ${label}iperf3 has no interval from second 3 on"
    else
        mean="$(awk -v b="$bits" -v s="$secs" 'BEGIN { printf "%.0f", b / s }')"
        if [ "$want" = capped ]; then
            if awk -v m="$mean" -v r="$mbr" -v t="$tol" 'BEGIN { exit !(m <= r * (1 + t)) }'; then
                if awk -v b="$bits" -v r="$mbr" -v s="$secs" 'BEGIN { exit !(b >= 0.5 * r * s) }'; then
                    good "rate: ${label}mean $mean bps over ${secs} s (from second 3) <= MBR $mbr x (1 + $tol), and not starved"
                else
                    bad "rate: ${label}only $bits bits in ${secs} s, under half of MBR $mbr x ${secs} s: the flow is starved, not capped"
                fi
            else
                bad "rate: ${label}mean $mean bps over ${secs} s (from second 3) is above MBR $mbr x (1 + $tol)"
            fi
        else
            if awk -v m="$mean" -v r="$mbr" 'BEGIN { exit !(m >= 2 * r) }'; then
                good "rate: ${label}mean $mean bps over ${secs} s (from second 3) >= 2 x MBR $mbr: not capped"
            else
                bad "rate: ${label}mean $mean bps over ${secs} s (from second 3) is under 2 x MBR $mbr, uncapped"
            fi
        fi
    fi
    local series='upf_dataplane_dropped_packets_by_reason_total{reason="qer_gate"}' before after delta
    before="$(d446b_sample "$series" "$dir/upf-metrics$sfx-before.prom")"
    after="$(d446b_sample "$series" "$dir/upf-metrics$sfx-after.prom")"
    if [ -z "$before" ] || [ -z "$after" ]; then
        bad "cross-check: ${label}no $series sample in upf-metrics$sfx-before.prom and -after.prom"
        return 0
    fi
    delta="$(awk -v a="$after" -v b="$before" 'BEGIN { printf "%.0f", a - b }')"
    if [ "$want" = capped ]; then
        if [ -z "$lost" ]; then
            bad "cross-check: ${label}iperf3 JSON has no end.sum.lost_packets"
        elif awk -v l="$lost" -v d="$delta" -v t="$xtol" 'BEGIN {
                m = (l > d) ? l : d; diff = (l > d) ? l - d : d - l
                exit !(d > 0 && diff <= t * m) }'; then
            good "cross-check: ${label}qer_gate dropped $delta, iperf3 lost $lost (within $xtol)"
        else
            bad "cross-check: ${label}qer_gate dropped $delta, iperf3 lost $lost: not > 0 and within $xtol of each other"
        fi
    else
        if [ "$delta" -eq 0 ]; then
            good "cross-check: ${label}qer_gate dropped nothing (iperf3 lost ${lost:-?} of ${packets:-?})"
        else
            bad "cross-check: ${label}qer_gate dropped $delta packets with no AF rule"
        fi
    fi
}

d446b_end() {
    if [ "$2" -eq 0 ]; then echo "VERDICT: PASS" >> "$1"; else echo "VERDICT: FAIL" >> "$1"; fi
}
