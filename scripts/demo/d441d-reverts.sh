#!/usr/bin/env bash
# scripts/demo/d441d-reverts.sh: the D441D revert arm, docker-free (nextgsim#467).
#
# scripts/demo/reverts/d441d-tick-off.patch makes the NWDAF tick do nothing
# (an early return in NwdafTask::d441d_tick, the ticket's revert arm). Through
# revert-run.sh it must make the named unit test FAIL, and the tree is restored
# after:
#
#   d441d-tick-off  -> a_predictive_tick_recommends_the_neighbour_to_rrc
#                      (mode_a3_predicts_nothing_until_switched and
#                      onnx_without_a_verified_model_is_labelled_fallback fail too;
#                      the other 35 d441d tests, the RRC A3 ones included, pass)
#   d441d-one-ue-map -> two_ues_keep_independent_state: the decision core keeps
#                      one state for every UE (its map keyed by a constant); every
#                      other d441d test passes, the two-UE ue_state_is_evicted
#                      included (#467 plan §7 case 7)
#   d441d-no-a3-hold -> d441d_mode_switch_mid_grace_prepares_once: in lsq/onnx
#                      an A3 report acts at once instead of being held for the
#                      predictor (the d441d_a3_pending hold dropped); the three
#                      older RRC hold/fallback tests fail too (#467 plan §7 case 13)
#
# A first form of the patch, the run loop's call to the tick replaced, left
# that test green: the task tests drive d441d_tick directly, not the loop.
# The same patch is the LIVE revert arm of ci.yml's demo-d441d job: the gNB
# rebuilt under it, `d441d-check.sh lsq` on one seed must fail at its first
# link (`chain=prediction`). The A3 tests stay green under it: they do not
# need the tick (mode a3 and the demo off take the #162 path).
#
# Exit 0 when every arm fails its named test as it must.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."

arm() { # PATCH TEST: the named test must FAIL under the patch
    echo "[demo] revert arm $1: $2 must fail"
    "$here/revert-run.sh" --expect "$2 ... FAILED" "$here/reverts/$1.patch" -- \
        cargo test -p nextgsim-gnb --features demo-d441d-predictive-ho --lib "$2"
}
arm d441d-tick-off a_predictive_tick_recommends_the_neighbour_to_rrc
arm d441d-one-ue-map two_ues_keep_independent_state
arm d441d-no-a3-hold d441d_mode_switch_mid_grace_prepares_once
echo "[demo] every D441D revert arm failed its named test"
