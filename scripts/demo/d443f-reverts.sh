#!/usr/bin/env bash
# scripts/demo/d443f-reverts.sh: D443F's revert arms (nextgsim#476 plan §8), on
# nextgcore's compose stack. Each takes away one thing the demo depends on and
# runs d443f-check.sh, which must then FAIL, and fail on the behaviour (the
# named B-line), not on a stack that never came up:
#
#   no-edn-map          colocated-eas, eesd without ees.edn_policy
#                       -> "B3: eesd selected eas-a for the demo UE's jobs, expected eas-b"
#   single-upf          colocated-eas, the pool upf-b alone
#                       -> "B1: single UPF"
#   garbage-load        colocated-eas, eas-a stopped and its load file malformed
#                       -> "B1: demo UE on upf-a"
#   no-compute-feature  order-flip, smfd built without compute-aware-upf
#                       (D443F_REVERT_SMF_IMAGE) and with no d443f block
#                       -> "B1: demo UE on upf-a"
#
#   NEXTGCORE_DIR=... NEXTGCORE_TAG=... NEXTGSIM_TAG=... \
#     D443F_REVERT_SMF_IMAGE=nextgcore-rust/smf:<default-features tag> \
#     scripts/demo/d443f-reverts.sh [ARM...]
#
# With no ARM, all four. The reverts change the stack, not either tree (an
# override file, an env value, an act: d443f-check.sh's D443F_REVERT), so
# revert-run.sh's patch-and-restore is not needed; the pass rule is its own: an
# arm holds only if the check exits non-zero AND prints `DEMO CHECK FAILED:
# <expected>`. Exit 0 when every arm holds.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"

expect_of() {
    case "$1" in
        no-edn-map) echo "colocated-eas|B3: eesd selected eas-a for the demo UE's jobs, expected eas-b" ;;
        single-upf) echo "colocated-eas|B1: single UPF" ;;
        garbage-load) echo "colocated-eas|B1: demo UE on upf-a" ;;
        no-compute-feature) echo "order-flip|B1: demo UE on upf-a" ;;
        *) return 1 ;;
    esac
}
if [ "$#" -eq 0 ]; then set -- no-edn-map single-upf garbage-load no-compute-feature; fi
for r in "$@"; do
    expect_of "$r" > /dev/null || { demo_fail "unknown revert arm '$r' (no-edn-map, single-upf, garbage-load, no-compute-feature)" || true; exit 2; }
done

broken=0
out="$(mktemp)"
trap 'rm -f "$out"' EXIT
for r in "$@"; do
    e="$(expect_of "$r")"
    arm="${e%%|*}" want="${e#*|}"
    demo_info "revert arm $r: d443f-check.sh $arm must fail with '$want'"
    rc=0
    D443F_REVERT="$r" "$here/d443f-check.sh" "$arm" > "$out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        tail -20 "$out" >&2
        demo_fail "revert arm $r BROKEN: d443f-check.sh $arm PASSED with the revert" || true
        broken=$((broken + 1))
    elif grep -qF -- "DEMO CHECK FAILED: $want" "$out"; then
        demo_info "revert arm $r holds: $(grep -F -- "DEMO CHECK FAILED: $want" "$out" | head -1)"
    else
        grep 'DEMO CHECK FAILED' "$out" >&2 || tail -20 "$out" >&2
        demo_fail "revert arm $r BROKEN: d443f-check.sh $arm failed (exit $rc), but not with '$want'" || true
        broken=$((broken + 1))
    fi
done
[ "$broken" -eq 0 ] || { demo_fail "$broken D443F revert arm(s) broken"; exit 1; }
demo_info "every D443F revert arm failed on its behaviour"
