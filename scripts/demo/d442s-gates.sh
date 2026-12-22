# shellcheck shell=bash
# scripts/demo/d442s-gates.sh: the event gates of D442S's senf-restart arm
# (nextgsim#451), sourced by d442s-arms.sh (compose). Each gate reads log files
# only, so nextgcore's d442s k8s scenario can source it from NEXTGSIM_DIR, as it
# takes the scorer from there, and wait for the same lines. senf's file must
# hold both lives (compose's `logs` does; on k8s, the previous container's log
# and then the current one's).
#
# The arm restarts senfd while the drone hovers and holds its motion (a longer
# hover, D442S_SENF_HOLD_S) until senfd's second life is ready, so the life-2
# HINT and the handover it hints fall in that life. Each gate reads one
# process's own log, in file order: no clock is compared across processes.
#   gate 1, before the restart: senfd confirmed a track in its first life;
#     senfd then runs on D442S_SENF_RUN_ON_S (15) before the restart, so the
#     scorer can associate that life's track with the truth (10 matched S-P
#     epochs, TRUTH_ASSOCIATION_M, at a 1 s period);
#   gate 2, before the motion: senfd started again, confirmed a track in its
#     second life, gnb-west set SEN2 up again, and the AF subscribed again
#     after `AF: RESUBSCRIBING` (senfd keeps Nsenf subscriptions in memory).
# Not run on its own; it defines constants and functions only.

# shellcheck disable=SC2034  # read by the sourcing scripts
D442S_SENF_HOLD_S_DEFAULT=40
D442S_SENF_RUN_ON_S_DEFAULT=15
D442S_GATE_START_RE='SENF started with no track state'
D442S_GATE_CONFIRMED_RE='track obj=[0-9]+ confirmed'
D442S_GATE_WEST_SETUP_RE='SEN2 setup sene=west state='
D442S_GATE_AF_RESUB_RE='AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND'
D442S_GATE_AF_SUBSCRIBED_RE='AF: SUBSCRIBED sub=[^ ]+ mode='

# d442s_gate_count FILE ERE: how many lines of FILE match ERE (0 for no file).
d442s_gate_count() {
    [ -f "$1" ] || { echo 0; return 0; }
    grep -cE -- "$2" "$1" || true
}

# d442s_gate_after FILE FIRST_ERE THEN_ERE [NTH]: whether a THEN_ERE line comes
# after the NTH (default 1) FIRST_ERE line of FILE. The EREs go through the
# environment: `awk -v` would expand their escapes.
d442s_gate_after() {
    [ -f "$1" ] || return 1
    D442S_A="$2" D442S_B="$3" D442S_N="${4:-1}" awk '
        $0 ~ ENVIRON["D442S_A"] { seen++; next }
        seen >= ENVIRON["D442S_N"] + 0 && $0 ~ ENVIRON["D442S_B"] { found = 1; exit }
        END { exit found ? 0 : 1 }' "$1"
}

# d442s_gate1_missing SENF_LOG: nothing when senfd's first life has confirmed
# a track, else the missing event.
d442s_gate1_missing() {
    d442s_gate_after "$1" "$D442S_GATE_START_RE" "$D442S_GATE_CONFIRMED_RE" 1 \
        || echo "senfd's first-life track confirmation ('track obj=<n> confirmed')"
}

# d442s_gate2_missing SENF_LOG WEST_LOG AF_LOG WEST_SETUPS_BEFORE: nothing when
# senfd's second life is ready, else one line per missing event.
# WEST_SETUPS_BEFORE is gnb-west's count of SEN2 setups when senfd was restarted.
d442s_gate2_missing() {
    local senf="$1" west="$2" af="$3" before="$4"
    if [ "$(d442s_gate_count "$senf" "$D442S_GATE_START_RE")" -lt 2 ]; then
        echo "senfd's second start ('$D442S_GATE_START_RE')"
    fi
    d442s_gate_after "$senf" "$D442S_GATE_START_RE" "$D442S_GATE_CONFIRMED_RE" 2 \
        || echo "senfd's second-life track confirmation ('track obj=<n> confirmed' after its second start)"
    if [ "$(d442s_gate_count "$west" "$D442S_GATE_WEST_SETUP_RE")" -le "$before" ]; then
        echo "gnb-west's SEN2 setup after the restart ('SEN2 setup sene=west' #$((before + 1)))"
    fi
    d442s_gate_after "$af" "$D442S_GATE_AF_RESUB_RE" "$D442S_GATE_AF_SUBSCRIBED_RE" 1 \
        || echo "the AF's re-subscription ('AF: SUBSCRIBED' after 'AF: RESUBSCRIBING')"
    return 0
}
