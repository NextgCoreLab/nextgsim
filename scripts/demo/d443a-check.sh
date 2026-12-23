#!/usr/bin/env bash
# scripts/demo/d443a-check.sh: demo D443A (nextgsim#471) on nextgcore's compose
# stack, docker/rust/docker-compose.demo-d443a.yml (nextgsim#580).
#
#   NEXTGCORE_DIR=../nextgcore scripts/demo/d443a-check.sh preflight   # the delay preflight only
#   NEXTGCORE_DIR=../nextgcore scripts/demo/d443a-check.sh main        # preflight, stack, acts
#
# The delays (each EAS's emulated distance, Act 2, Act 3) are set by D443_NETEM:
#   relay      the default: nr-delay-relay, in userspace, half of a delay each way.
#              Nothing is asked of the host (NextgCoreLab/nextgcore#2571, #795).
#   required   tc netem, an opt-in for a host that has sch_netem.
#
# preflight  In an eas-local container (`compose run --no-deps`: the stack is not
#            started). relay: the ue image has nr-delay-relay. required: nextgcore's
#            configs/demo-d443a/netem-preflight.sh, which fails, by name, with
#            "NET_ADMIN missing" or "sch_netem missing".
# main       The preflight first, then the stack (no published port: asserted
#            before `up`), eas-local started with --load 5, and the acts:
#   start-up  EAS-REG from eas-local, eas-regional and eas-cloud; QOS_MON at eesd
#             carrying the three N6 delays.
#   Act 1     10 jobs: EES-SEL src=upf-n3+upf-n6 selected=[eas-local,...]
#             result=201, and all 10 jobs ok on eas-local.
#   Act 2     eas-local's distance 4 -> 20 ms: once eesd is notified of it
#             (two QOS_MON with n6 10.60.0.11 >= 9 ms), 3 jobs: EES-SEL selected=[eas-regional]
#             result=201 and the jobs ok on eas-regional; meanwhile eas-local
#             logs no EAS-REG and no EAS-KPI-PATCH (its registration stays
#             byte-identical). Reverted after.
#   Act 3     20 ms on the gNB's N3 round trip (n3-relay; required: netem on
#             the gNB's egress, gnb-netem): 2 jobs: EES-SEL
#             selected=[] result=404 and the jobs on-device (reason=ees-404).
#             Reverted after.
#   load      SIGUSR1 to eas-local (--load 5): EAS-KPI-PATCH svcKpi.avlComp=5
#             (200), then 2 jobs: EES-SEL selected=[eas-regional] result=201 and
#             the jobs ok on eas-regional.
#   delays    relay: no relay exited, and N3 went through its own both ways.
# The last line names the delay: delay=relay or delay=netem.
# On any exit, `main` captures every service's log and the UE's kernel state
# (ue-netstate.log, #650) and tears the stack down; `preflight`, pass or fail,
# tears down what its `compose run` created.
#
# Images: nextgcore-rust/<nf>:$NEXTGCORE_TAG (the 6G profile's features, eesd and
# smfd with demo-d443a-edge-budget), nextgsim-gnb:$NEXTGSIM_TAG (nr-gnb with
# demo-d443a-edge-budget) and nextgsim-ue:$NEXTGSIM_TAG (nextgcore's
# Dockerfile.ue-d443a: nr-ue and nr-she-eas with demo-d443a-edge-budget, nr-cli,
# nr-delay-relay). Tags default to latest.
#
# Environment:
#   NEXTGCORE_DIR   nextgcore checkout (default: ../nextgcore beside this repo)
#   NEXTGSIM_DIR    nextgsim checkout the UE mounts config/ from (default: this
#                   repo; a relative path is taken from the caller's directory)
#   NEXTGCORE_TAG, NEXTGSIM_TAG
#                   the image tags (read by the compose file; default latest)
#   D443_NETEM      relay (default) or required, above
#   DEMO_ARTEFACTS  where logs are captured (default /tmp/demo-artefacts)
#   D443A_KEEP=1    leave the stack running afterwards
# Exit status: 0 when every assertion holds, 1 otherwise (DEMO CHECK FAILED: ...).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"

mode="${1:-}"
case "$mode" in
    preflight | main) ;;
    *) demo_fail "usage: $0 preflight|main"; exit 1 ;;
esac

export D443_NETEM="${D443_NETEM:-relay}"
case "$D443_NETEM" in
    relay) delay=relay ;;
    required)
        delay=netem
        # gnb-netem, Act 3's, is in this profile only.
        export COMPOSE_PROFILES="${COMPOSE_PROFILES:+$COMPOSE_PROFILES,}netem"
        ;;
    *) demo_fail "D443_NETEM=$D443_NETEM: relay or required"; exit 1 ;;
esac

d="${NEXTGCORE_DIR:-$here/../../../nextgcore}"
NEXTGCORE_DIR="$(cd "$d" && pwd)" || { demo_fail "NEXTGCORE_DIR=$d is not a directory"; exit 1; }
# Absolute before the cd below: compose resolves a relative NEXTGSIM_DIR against
# the compose file's directory, so the UE would mount nextgcore's docker/rust/config.
d="${NEXTGSIM_DIR:-$here/../..}"
NEXTGSIM_DIR="$(cd "$d" && pwd)" || { demo_fail "NEXTGSIM_DIR=$d is not a directory"; exit 1; }
export NEXTGSIM_DIR
[ -f "$NEXTGSIM_DIR/config/ue.yaml" ] \
    || { demo_fail "no config/ue.yaml under NEXTGSIM_DIR=$NEXTGSIM_DIR (the UE mounts its config/)"; exit 1; }
compose_dir="$NEXTGCORE_DIR/docker/rust"
[ -f "$compose_dir/docker-compose.demo-d443a.yml" ] \
    || { demo_fail "no docker-compose.demo-d443a.yml under $compose_dir"; exit 1; }
[ -f "$compose_dir/configs/demo-d443a/n3-relay.sh" ] \
    || { demo_fail "this nextgcore has no configs/demo-d443a/n3-relay.sh (NextgCoreLab/nextgcore#2571)"; exit 1; }
cd "$compose_dir"
demo_compose_init docker-compose.demo-d443a.yml
mkdir -p "$DEMO_ARTEFACTS"

preflight() {
    local out rc=0
    if [ "$delay" = relay ]; then
        out="$(demo_compose run --rm --no-deps --entrypoint nr-delay-relay eas-local --help 2>&1)" || rc=$?
        printf '%s\n' "$out" > "$DEMO_ARTEFACTS/relay-preflight.log"
        if [ "$rc" -ne 0 ]; then
            printf '%s\n' "$out" >&2
            demo_fail "relay preflight: nr-delay-relay does not run in the nextgsim-ue image (exit $rc)"
            return 1
        fi
        demo_info "delay=relay: delay emulated in userspace relay"
        return 0
    fi
    out="$(demo_compose run --rm --no-deps --entrypoint sh eas-local \
        /etc/d443a/netem-preflight.sh ci-preflight 2>&1)" || rc=$?
    printf '%s\n' "$out" > "$DEMO_ARTEFACTS/netem-preflight.log"
    if [ "$rc" -ne 0 ]; then
        printf '%s\n' "$out" >&2
        case "$out" in
            *"NET_ADMIN missing"*) demo_fail "netem preflight: NET_ADMIN missing in the EAS container" ;;
            *"sch_netem missing"*) demo_fail "netem preflight: sch_netem missing on the host (modprobe sch_netem)" ;;
            *) demo_fail "netem preflight could not run (exit $rc)" ;;
        esac
        return 1
    fi
    demo_info "$(printf '%s\n' "$out" | grep 'D443A netem preflight' | tail -1)"
}

if [ "$mode" = preflight ]; then
    # `compose run` has created the project's networks and volumes by now, pass
    # or fail: a leftover core network (172.23.0.0/24) blocks every other stack
    # on that subnet.
    rc=0
    preflight || rc=$?
    demo_compose down -v --remove-orphans >/dev/null 2>&1 || true
    exit "$rc"
fi

# The kernel's side of the UE's user plane (#650), which no service logs: the
# reverse-path filter of the UE's namespace (inherited from the host: 2 on
# Ubuntu, 0 on Docker Desktop), the rule and route the UE holds for its PDU
# session, and how many packets the filter has dropped there. A job answer the
# filter drops is, in every service's log, an answer that never came.
ue_netstate() {
    local f="$DEMO_ARTEFACTS/ue-netstate.log" dropped
    # shellcheck disable=SC2016  # expanded by the UE container's sh, on purpose
    demo_compose exec -T ue sh -c '
        for c in all default uesimtun0; do
            echo "rp_filter $c=$(cat /proc/sys/net/ipv4/conf/$c/rp_filter 2>/dev/null || echo absent)"
        done
        echo "IPReversePathFilter=$(nstat -az TcpExtIPReversePathFilter | sed -n "s/^TcpExtIPReversePathFilter  *\([0-9][0-9]*\).*/\1/p")"
        echo "--- ip -4 rule"
        ip -4 rule
        echo "--- ip -4 route show table all (but local)"
        ip -4 route show table all | grep -v "table local"
    ' > "$f" 2>&1 || true
    dropped="$(sed -n 's/^IPReversePathFilter=\([0-9][0-9]*\)$/\1/p' "$f")"
    if [ "${dropped:-0}" -gt 0 ]; then
        demo_info "ue: the kernel dropped $dropped downlink packet(s) on the reverse-path filter ($(grep '^rp_filter ' "$f" | tr '\n' ' ')); see ue-netstate.log"
    fi
}
# Every service's log, the one-shots (sbi-tls) and the 5GC's included.
capture() {
    local s
    while read -r s; do
        demo_logs "$s" "$DEMO_ARTEFACTS/$s.log"
    done < <(demo_compose config --services)
    ue_netstate
}
teardown() {
    capture
    if [ "${D443A_KEEP:-}" != 1 ]; then
        demo_compose down -v --remove-orphans >/dev/null 2>&1 || true
    fi
}
trap teardown EXIT

# The lines a service logged since $1 (RFC 3339), into $DEMO_ARTEFACTS/$2.
since() { demo_compose logs --no-color --since "$1" "$3" > "$DEMO_ARTEFACTS/$2" 2>&1 || true; }
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
run_jobs() {
    demo_compose exec -T ue sh -c "nr-cli \$(nr-cli --dump | head -1) -e 'she-offload job count=$1'" \
        > /dev/null || { demo_fail "nr-cli she-offload job count=$1 failed in the ue container"; return 1; }
}
# A compose exec or kill an act needs; its failure is a named check failure.
#                                                   WHAT COMPOSE-ARGS...
act_cmd() {
    local what="$1"
    shift
    demo_compose "$@" > /dev/null || { demo_fail "$what: docker compose $* failed"; return 1; }
}
# Set the relays' delay: MS each way on both routes PATTERN names.
#                                            WHAT SERVICE CONTROL PATTERN MS
relay_set() {
    local out
    out="$(demo_compose exec -T "$2" nr-delay-relay ctl --control "$3" set "$4" "delay_ms=$5" 2>&1)" \
        || { demo_fail "$1: nr-delay-relay ctl in $2 failed: $out"; return 1; }
    printf '%s\n' "$out" >> "$DEMO_ARTEFACTS/relay-ctl.log"
    [ "$(grep -c '^ok relay route update' <<< "$out")" -eq 2 ] \
        || { demo_fail "$1: not both routes $4 of $2 took delay_ms=$5: $out"; return 1; }
}
# eas-local's distance: MS on the round trip.                         WHAT MS
eas_local_away() {
    if [ "$delay" = relay ]; then
        relay_set "$1" eas-local 127.0.0.1:9479 'eas-local-*' $(($2 / 2))
    else
        act_cmd "$1" exec -T eas-local tc qdisc change dev eth0 root netem delay "${2}ms"
    fi
}
# Act 3: 20 ms on the round trip between the gNB and the UPF.     WHAT add|del
gnb_away() {
    if [ "$delay" = relay ]; then
        if [ "$2" = add ]; then relay_set "$1" n3-relay 127.0.0.1:9478 'n3-*' 10
        else relay_set "$1" n3-relay 127.0.0.1:9478 'n3-*' 0; fi
    elif [ "$2" = add ]; then
        act_cmd "$1" exec -T gnb-netem tc qdisc add dev eth0 root netem delay 20ms
    else
        act_cmd "$1" exec -T gnb-netem tc qdisc del dev eth0 root
    fi
}
# relay: no relay exited, and N3 went through its relay in both directions.
relays_held() {
    local eas leg stats
    [ "$delay" = relay ] || return 0
    for eas in eas-local eas-regional eas-cloud; do
        demo_logs "$eas" "$DEMO_ARTEFACTS/$eas.log"
        if grep -q 'nr-delay-relay exited' "$DEMO_ARTEFACTS/$eas.log"; then
            demo_fail "$eas: its nr-delay-relay exited"; return 1
        fi
    done
    stats="$(demo_compose exec -T n3-relay nr-delay-relay ctl --control 127.0.0.1:9478 stats 2>&1)" \
        || { demo_fail "n3-relay does not answer: $stats"; return 1; }
    printf '%s\n' "$stats" > "$DEMO_ARTEFACTS/n3-relay-stats.log"
    for leg in n3-dl n3-ul; do
        grep -qE "^ok relay stats name=$leg to_target=[1-9]" <<< "$stats" \
            || { demo_fail "$leg carried no packet: N3 did not go through its relay"; return 1; }
    done
}
# Poll until SERVICE logs N lines (default 1) matching ERE after SINCE, or fail:
# an act's own lines, not the ones from before it.  SINCE SERVICE ERE SECS [N]
wait_since() {
    local t="$1" svc="$2" re="$3" secs="$4" n="${5:-1}" f deadline
    f="$DEMO_ARTEFACTS/wait-$svc.log"
    deadline=$(( $(date +%s) + secs ))
    while :; do
        demo_compose logs --no-color --since "$t" "$svc" > "$f" 2>&1 || true
        if [ "$(grep -cE -- "$re" "$f")" -ge "$n" ]; then return 0; fi
        if [ "$(date +%s)" -ge "$deadline" ]; then
            tail -20 "$f" >&2
            demo_fail "$svc logged /$re/ fewer than $n time(s) within ${secs}s after $t"
            return 1
        fi
        sleep 2
    done
}
# Wait until the UE has logged JOB job=$1 (the last of a batch).
wait_job() { demo_wait_log ue "JOB job=$1 " 60; }
count() { grep -cE -- "$1" "$2" || true; }

demo_assert_private
preflight
demo_info "up (eas-local with --load 5)"
EAS_LOCAL_ARGS="--load 5" demo_compose up -d >/dev/null
for eas in eas-local eas-regional eas-cloud; do
    demo_wait_log "$eas" "EAS-REG eas=$eas registrationId=" 180
done
# eas-local on dn: DEMO_D443A_DN_NET (default 10.60.0), NextgCoreLab/nextgcore#2337.
eas_local_re="$(demo_addr_re "${DEMO_D443A_DN_NET:-10.60.0}" 11)"
demo_wait_log ees "QOS_MON rt=[0-9]+ ms n6=\\[$eas_local_re=" 180
demo_wait_log ue 'EEC eec-d443a-ue1 -> EES' 180

# Act 1.
demo_info "Act 1: 10 jobs"
t1="$(now)"
run_jobs 10
wait_job 10
since "$t1" act1-ees.log ees
since "$t1" act1-ue.log ue
grep -m1 -E 'EES-SEL .*src=upf-n3\+upf-n6 selected=\[eas-local,' "$DEMO_ARTEFACTS/act1-ees.log" \
    || { demo_fail "Act 1: no EES-SEL selecting eas-local first on the UPF budget"; exit 1; }
ok1="$(count 'JOB job=([1-9]|10) eas=eas-local .*result=ok' "$DEMO_ARTEFACTS/act1-ue.log")"
[ "$ok1" -eq 10 ] || { demo_fail "Act 1: $ok1 of 10 jobs ok on eas-local"; exit 1; }
demo_info "Act 1: 10/10 jobs ok on eas-local"

# Act 2.
demo_info "Act 2: eas-local 4 -> 20 ms"
t2="$(now)"
eas_local_away "Act 2: eas-local 20 ms away" 20
# eesd ranks on the median of its last three QOS_MON reports (every 2 s): a new
# delay counts from the second report that carries it, here and in the acts below.
wait_since "$t2" ees "QOS_MON rt=[0-9]+ ms n6=\\[$eas_local_re=(9|[1-9][0-9])ms" 60 2
run_jobs 3
wait_job 13
since "$t2" act2-ees.log ees
since "$t2" act2-ue.log ue
since "$t2" act2-eas-local.log eas-local
grep -E 'EES-SEL .*src=upf-n3\+upf-n6 selected=\[eas-regional\] .*result=201' "$DEMO_ARTEFACTS/act2-ees.log" | tail -1 \
    || { demo_fail "Act 2: no EES-SEL selected=[eas-regional] on the UPF budget"; exit 1; }
ok2="$(count 'JOB job=1[123] eas=eas-regional .*result=ok' "$DEMO_ARTEFACTS/act2-ue.log")"
[ "$ok2" -eq 3 ] || { demo_fail "Act 2: $ok2 of 3 jobs ok on eas-regional"; exit 1; }
touched="$(count 'EAS-REG|EAS-KPI-PATCH' "$DEMO_ARTEFACTS/act2-eas-local.log")"
[ "$touched" -eq 0 ] || { demo_fail "Act 2: eas-local re-registered or patched its KPI ($touched lines)"; exit 1; }
demo_info "Act 2: eas-regional selected, eas-local's registration untouched"
t2r="$(now)"
eas_local_away "Act 2 revert: eas-local 4 ms away" 4
wait_since "$t2r" ees "QOS_MON rt=[0-9]+ ms n6=\\[$eas_local_re=[1-5]ms" 60 2

# Act 3.
demo_info "Act 3: 20 ms on the gNB's N3 round trip"
t3="$(now)"
gnb_away "Act 3: the N3 delay" add
wait_since "$t3" ees 'QOS_MON rt=(1[5-9]|[2-9][0-9]) ms' 60 2
run_jobs 2
wait_job 15
since "$t3" act3-ees.log ees
since "$t3" act3-ue.log ue
grep -E 'EES-SEL .*selected=\[\] .*result=404' "$DEMO_ARTEFACTS/act3-ees.log" | tail -1 \
    || { demo_fail "Act 3: no EES-SEL result=404"; exit 1; }
od="$(count 'JOB job=1[45] on-device fallback reason=ees-404' "$DEMO_ARTEFACTS/act3-ue.log")"
[ "$od" -eq 2 ] || { demo_fail "Act 3: $od of 2 jobs on-device"; exit 1; }
demo_info "Act 3: 404, both jobs on-device"
t3r="$(now)"
gnb_away "Act 3 revert: the N3 delay off" del
wait_since "$t3r" ees 'QOS_MON rt=[1-9] ms' 60 2

# Load act.
demo_info "load: SIGUSR1 to eas-local"
t4="$(now)"
act_cmd "load: SIGUSR1 to eas-local" kill -s USR1 eas-local
demo_wait_log eas-local 'EAS-KPI-PATCH eas=eas-local svcKpi\.avlComp=5 \(200\)' 30
run_jobs 2
wait_job 17
since "$t4" load-ees.log ees
since "$t4" load-ue.log ue
grep -E 'EES-SEL .*selected=\[eas-regional\] .*result=201' "$DEMO_ARTEFACTS/load-ees.log" | tail -1 \
    || { demo_fail "load: no EES-SEL selected=[eas-regional] after the KPI patch"; exit 1; }
ok4="$(count 'JOB job=1[67] eas=eas-regional .*result=ok' "$DEMO_ARTEFACTS/load-ue.log")"
[ "$ok4" -eq 2 ] || { demo_fail "load: $ok4 of 2 jobs ok on eas-regional"; exit 1; }
demo_info "load: eas-regional selected after eas-local's KPI patch, 2/2 jobs ok on it"
relays_held
demo_info "D443A compose: every act passed (delay=$delay)"
