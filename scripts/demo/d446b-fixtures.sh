#!/usr/bin/env bash
# scripts/demo/d446b-fixtures.sh: canned D446B evidence (nextgsim#484), in the
# formats the merged code logs, for d446b-verdict.sh's self-tests. Sourced by
# d446b-selftest.sh, and by the k8s scenario's test (nextgcore, C484-k8s) to
# build its canned runs from the same lines. Needs jq. Defines only d446b_fx_*.
#
#   d446b_fx_arm DIR KIND     one good arm of KIND (d446b_verdict's kinds) in DIR
#
# The log lines are written in one of three forms (D446B_FIXTURE_FORM):
#   compose      `docker compose logs`: `<svc>-1  | <line>` (default)
#   kubectl      `kubectl logs`: the line as the process wrote it
#   kubectl-ts   `kubectl logs --timestamps`: `<RFC 3339 ts>Z <line>`
# D446B_DEMO_GNB names the demo gNB (gnb-east; the k8s scenario's is gnb): its
# log file and its compose prefix. gnb-west.log is written in the compose form
# only (the k8s scenario runs one gNB).
#
# Sources: the gNB audit, nextgsim-gnb agent/d446b.rs and agent/audit.rs; pcfd
# app.rs's app session create; smfd pcc_sdf.rs rule_line and main.rs's posture
# line; upfd session_apply.rs's QER install; upfd's drop-by-reason series;
# iperf3's JSON.

# SERVICE SECOND MILLIS: the prefix the form puts before a line.
d446b_fx_prefix() {
    case "${D446B_FIXTURE_FORM:-compose}" in
        compose) printf '%s-1  | ' "$1" ;;
        kubectl) ;;
        kubectl-ts) printf '2026-12-19T10:00:%02d.%03d417000Z ' "$2" "$3" ;;
        *) echo "d446b_fx_prefix: unknown D446B_FIXTURE_FORM '$D446B_FIXTURE_FORM'" >&2; return 1 ;;
    esac
}
# SERVICE SECOND MILLIS MESSAGE...: nextgcore's env_logger format (millisecond
# timestamps).
d446b_fx_core() {
    local s="$1" sec="$2" ms="$3"; shift 3
    printf '%s[2026-12-19T10:00:%02d.%03dZ INFO  nextgcore_%s] %s\n' \
        "$(d446b_fx_prefix "$s" "$sec" "$ms")" "$sec" "$ms" "$s" "$*"
}
# SERVICE SECOND MESSAGE...: nextgsim's (tracing) format, colours stripped.
d446b_fx_sim() {
    local s="$1" sec="$2"; shift 2
    printf '%s2026-12-19T10:00:%02d.000000Z  INFO nextgsim_gnb::agent::audit: %s\n' \
        "$(d446b_fx_prefix "$s" "$sec" 0)" "$sec" "$*"
}
# SERVICE TEXT: a line with no timestamp of the process's own (an error chain
# printed at exit).
d446b_fx_raw() { printf '%s%s\n' "$(d446b_fx_prefix "$1" 3 0)" "$2"; }
# FILE BPS N LOST PACKETS [ERROR]: an iperf3 -R -u client JSON of N 1-second
# intervals at BPS.
d446b_fx_iperf_json() {
    jq -n --argjson bps "$2" --argjson n "$3" --argjson lost "$4" --argjson packets "$5" --arg err "${6:-}" '
        { start: {}, intervals: [range(0; $n) | { sum: { start: ., end: (. + 1), seconds: 1, bits_per_second: $bps } }],
          end: { sum: { lost_packets: $lost, packets: $packets, lost_percent: (100 * $lost / $packets) } } }
        + (if $err == "" then {} else { error: $err } end)' > "$1"
}
# FILE QER_GATE: upfd's /metrics with the qer_gate drop count.
d446b_fx_metrics() {
    {
        echo '# TYPE upf_dataplane_dropped_packets_by_reason_total counter'
        echo 'upf_dataplane_dropped_packets_by_reason_total{reason="no_pdr"} 4'
        echo "upf_dataplane_dropped_packets_by_reason_total{reason=\"qer_gate\"} $2"
    } > "$1"
}
# SECOND N TEXT: the demo gNB's audit record #N.
d446b_fx_audit() {
    local sec="$1" n="$2"; shift 2
    d446b_fx_sim "${D446B_DEMO_GNB:-gnb-east}" "$sec" "[demo:d446b-agent-mbr] audit #$n: $*"
}
# SECOND N: the contest, from audit #N at second SECOND.
d446b_fx_contest() {
    local sec="$1" n="$2"
    d446b_fx_audit "$sec" "$n" "IntentSubmitted (premium-1) AdjustQos target=ue:10.45.0.2/dl marBwDl=100 Mbps priority=5"
    d446b_fx_audit "$sec" $((n + 1)) "IntentSubmitted (fair-1) AdjustQos target=ue:10.45.0.2/dl marBwDl=1 Mbps priority=8"
    d446b_fx_audit "$sec" $((n + 2)) "ConflictDetected (premium-1) premium-1 vs fair-1 on QosFlow:ue:10.45.0.2/dl"
    d446b_fx_audit "$sec" $((n + 3)) "Resolved (fair-1) winner fair-1 (PriorityBased; priorities are configured policy)"
    d446b_fx_audit "$sec" $((n + 4)) "Superseded (premium-1) by fair-1: not executed"
    d446b_fx_audit "$sec" $((n + 5)) "Executed (fair-1) AdjustQos ue:10.45.0.2/dl marBwDl=1 Mbps: Npcf_PolicyAuthorization_Create to http://172.23.0.13:7777"
    d446b_fx_audit $((sec + 1)) $((n + 6)) "ActuationSucceeded (fair-1) intent 7b1c attempt 1/3: 201 Created, appSessionId=1"
}
# VERB SEID [MBR]: smfd's rule line (pcc_sdf.rs), Requesting or Installed.
d446b_fx_rule_line() {
    printf '%s PCF PCC rule PccRule-af-1-1-1 on ref=1 (SEID=%s): DL SDF PDRs [3] at precedence 101, QER 2 MBR UL/DL=0/%s bps' "$1" "$2" "${3:-1000000}"
}

# DIR KIND: one good arm of KIND.
d446b_fx_arm() {
    local d="$1" kind="$2" mode=arbitrated gnb="${D446B_DEMO_GNB:-gnb-east}"
    mkdir -p "$d"
    [ "$kind" = arbitrated ] || mode=no-agents
    {
        if [ "$kind" = invalid ]; then
            d446b_fx_raw "$gnb" 'Error: Invalid demo block in /etc/nextgsim/gnb-n2ho-target.yaml'
            d446b_fx_raw "$gnb" ''
            d446b_fx_raw "$gnb" 'Caused by:'
            d446b_fx_raw "$gnb" '    demo config: unknown mode "bogus" for demo "d446b-agent-mbr" (known modes ["arbitrated", "no-agents"])'
        elif [ "$kind" != off ]; then
            d446b_fx_sim "$gnb" 2 "DEMO MODE ACTIVE: d446b-agent-mbr=$mode"
        fi
        d446b_fx_sim "$gnb" 3 "Received NG Setup Response"
        case "$kind" in
            arbitrated) d446b_fx_contest 18 1 ;;
            runtime-switch)
                d446b_fx_sim "$gnb" 40 "[demo:d446b-agent-mbr] audit: mode no-agents -> arbitrated from nr-cli"
                d446b_fx_contest 41 1 ;;
        esac
    } > "$d/$gnb.log"
    if [ "${D446B_FIXTURE_FORM:-compose}" = compose ]; then
        d446b_fx_sim gnb-west 3 "Received NG Setup Response" > "$d/gnb-west.log"
    fi
    d446b_fx_sim ue 12 "PDU Session 1 established with IP 10.45.0.2" > "$d/ue.log"
    {
        d446b_fx_core smf 1 0 "smf.policy.pcc_sdf_enforcement=true: the PCF's PCC rules are enforced at the UPF"
        d446b_fx_core smf 12 0 "PFCP session established: UPF SEID=0x1"
        case "$kind" in
            arbitrated)
                d446b_fx_core smf 19 500 "$(d446b_fx_rule_line Requesting 0x1)"
                d446b_fx_core smf 19 520 "$(d446b_fx_rule_line Installed 0x1)" ;;
            runtime-switch)
                d446b_fx_core smf 42 500 "$(d446b_fx_rule_line Requesting 0x1)"
                d446b_fx_core smf 42 520 "$(d446b_fx_rule_line Installed 0x1)" ;;
        esac
    } > "$d/smf.log"
    {
        d446b_fx_core upf 12 0 "Installed 1 QERs for SEID=0x1"
        case "$kind" in
            arbitrated) d446b_fx_core upf 19 510 "Installed 1 QERs for SEID=0x1" ;;
            runtime-switch) d446b_fx_core upf 42 510 "Installed 1 QERs for SEID=0x1" ;;
        esac
    } > "$d/upf.log"
    case "$kind" in
        arbitrated) d446b_fx_core pcf 19 400 "App session create installed 1 AF PCC rule(s) on sess_id=1" > "$d/pcf.log" ;;
        runtime-switch) d446b_fx_core pcf 42 400 "App session create installed 1 AF PCC rule(s) on sess_id=1" > "$d/pcf.log" ;;
        *) d446b_fx_core pcf 5 0 "PCF started" > "$d/pcf.log" ;;
    esac
    {
        echo 'Netid State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process'
        echo 'udp   UNCONN 0      0           172.23.0.7:2152       0.0.0.0:*'
        echo 'tcp   LISTEN 0      5            10.45.0.1:5201       0.0.0.0:*'
        echo 'tcp   LISTEN 0      128          127.0.0.1:9090       0.0.0.0:*'
    } > "$d/ss.txt"
    if [ "$kind" = off ]; then
        printf '# no demo is active\n' > "$d/demo-metrics.prom"
    else
        printf 'nextg_demo_enabled{demo="d446b-agent-mbr",mode="%s"} 1\n' "$mode" > "$d/demo-metrics.prom"
    fi
    case "$kind" in
        arbitrated)
            d446b_fx_iperf_json "$d/iperf.json" 990000 20 1900 2000
            d446b_fx_metrics "$d/upf-metrics-before.prom" 0
            d446b_fx_metrics "$d/upf-metrics-after.prom" 1880 ;;
        no-agents|off)
            d446b_fx_iperf_json "$d/iperf.json" 19500000 20 3 33000
            d446b_fx_metrics "$d/upf-metrics-before.prom" 0
            d446b_fx_metrics "$d/upf-metrics-after.prom" 0 ;;
        runtime-switch)
            d446b_fx_iperf_json "$d/iperf-1.json" 19500000 20 3 33000
            d446b_fx_metrics "$d/upf-metrics-1-before.prom" 0
            d446b_fx_metrics "$d/upf-metrics-1-after.prom" 0
            d446b_fx_iperf_json "$d/iperf-2.json" 990000 20 1900 2000
            d446b_fx_metrics "$d/upf-metrics-2-before.prom" 0
            d446b_fx_metrics "$d/upf-metrics-2-after.prom" 1880 ;;
    esac
}
