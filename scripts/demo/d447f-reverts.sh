#!/usr/bin/env bash
# scripts/demo/d447f-reverts.sh: the D447F revert arms (nextgsim#491).
#
# Each arm applies scripts/demo/reverts/<arm>.patch through revert-run.sh and
# passes only if the named test then FAILS (and the tree is restored after):
#
#   447f-budget        an answer takes lines past the consumer's budget
#                      -> no_answer_costs_more_than_its_budget
#   447f-meter         the entries are counted, not the tokens
#                      -> what_was_not_granted_is_denied_and_counted
#   447f-history       no change is kept
#                      -> a_run_lists_what_changed_in_order
#   447f-derived       the raw throughput of every window is a change
#                      -> a_level_counts_once_seen_in_two_windows_in_a_row
#   447f-evict         a subject keeps every change
#                      -> a_dropped_change_makes_the_time_before_it_unknown_and_nothing_else
#   447f-release-tee   NKEF is not told of a UE's release
#                      -> a_successful_handover_gives_its_boundary
#   447f-n2-tee        NKEF is not told of the HANDOVER COMMAND
#                      -> a_successful_handover_gives_its_boundary
#   447f-release-gate  a boundary is derived at the HANDOVER COMMAND
#                      -> a_handover_that_ends_another_way_leaves_nothing_waiting
#
# On a cluster 447f-release-gate, 447f-history and 447f-budget run as well: an
# image built with the patch must fail d447f_score.py's checks `after-release`,
# `level-history` and `budget`. The other five are proven here and by the faults
# test_d447f_score.py plants.
#
# Docker-free: each arm rebuilds and runs one test. ARMS="a b" runs a subset.
# Exit 0 when every arm fails its named test as it must.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
nkef="-p nextgsim-nkef --lib"
gnb="-p nextgsim-gnb --features 6g,nkef-sba --lib"
# The cargo test arguments of an arm, its test's name last. No associative
# array: bash 3.2 has none, and a script that declares one there runs no arm and
# still reaches its last line.
test_of() {
    case "$1" in
        447f-budget) echo "$nkef no_answer_costs_more_than_its_budget" ;;
        447f-meter) echo "$nkef what_was_not_granted_is_denied_and_counted" ;;
        447f-history) echo "$nkef a_run_lists_what_changed_in_order" ;;
        447f-derived) echo "$nkef a_level_counts_once_seen_in_two_windows_in_a_row" ;;
        447f-evict) echo "$nkef a_dropped_change_makes_the_time_before_it_unknown_and_nothing_else" ;;
        447f-release-tee | 447f-n2-tee) echo "$gnb a_successful_handover_gives_its_boundary" ;;
        447f-release-gate) echo "$gnb a_handover_that_ends_another_way_leaves_nothing_waiting" ;;
        *) echo "unknown arm $1" >&2; return 1 ;;
    esac
}
arms="${ARMS:-447f-budget 447f-meter 447f-history 447f-derived 447f-evict 447f-release-tee 447f-n2-tee 447f-release-gate}"
held=0
for arm in $arms; do
    args="$(test_of "$arm")"
    name="${args##* }"
    echo "[demo] revert arm $arm: $name must fail"
    # shellcheck disable=SC2086
    "$here/revert-run.sh" --expect "$name ... FAILED" "$here/reverts/$arm.patch" -- \
        cargo test $args
    held=$((held + 1))
done
[ "$held" -gt 0 ] || { echo "[demo] no revert arm ran" >&2; exit 1; }
echo "[demo] $held D447F revert arms failed their named tests"
