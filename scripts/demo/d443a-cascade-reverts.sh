#!/usr/bin/env bash
# scripts/demo/d443a-cascade-reverts.sh: the code reverts of D443A's cascade run
# (nextgsim#474), offline.
#
# Each arm applies scripts/demo/reverts/<arm>.patch through revert-run.sh and
# passes only if the gate's unit test then FAILS (and the tree is restored after):
#
#   d443a-cascade-static-eas        the UE sends to eas-local, not to the EAS
#                                   eesd selected
#   d443a-cascade-no-deadline-gate  the UE ignores its deadline
#     -> the_selection_is_taken_only_within_the_deadline_474
#
# The live arms, on nr-ue images built with the same patches, are nextgcore's
# (deploy/eks/overlays/demo-d443a-edge-budget, arms cascade-static-eas and
# cascade-no-deadline-gate). ARMS="a b" runs a subset. Exit 0 when every arm
# fails its test as it must.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
name=the_selection_is_taken_only_within_the_deadline_474
for arm in ${ARMS:-d443a-cascade-static-eas d443a-cascade-no-deadline-gate}; do
    echo "[demo] revert arm $arm: $name must fail"
    "$here/revert-run.sh" --expect "$name ... FAILED" "$here/reverts/$arm.patch" -- \
        cargo test -p nextgsim-she --features demo-d443a-edge-budget --lib "$name"
done
echo "[demo] every cascade code revert failed its named test"
