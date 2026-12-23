#!/usr/bin/env bash
# scripts/demo/d446b-reverts.sh: D446B's revert arms (nextgsim#484), on
# nextgcore's compose stack. Each takes away one thing the demo depends on and
# runs `d446b-check.sh arbitrated`, which must then FAIL, and fail on the named
# item (the evidence is all collected first, so every arm still shows the rate):
#
#   knob-off       smfd with smf.policy.pcc_sdf_enforcement false: pcfd installs
#                  the AF rule, nothing enforces it at the UPF
#                  -> "rate:" (also posture:, core-chain:)
#   446-supersede  reverts/446-supersede.patch (D446A's, on nextgsim-agent): the
#                  conflict-checked queue is bypassed, so both intents execute
#                  and the lower-priority premium-1's 100 Mbps is POSTed last
#                  -> "count:" (two Executed audits)
#   446b-post      reverts/446b-post.patch: the gNB never sends the POST
#                  -> "rate:" (also count:, core-chain:)
#
#   NEXTGCORE_DIR=... NEXTGCORE_TAG=... NEXTGSIM_TAG=... scripts/demo/d446b-reverts.sh [ARM...]
#   scripts/demo/d446b-reverts.sh --check     every patch applies; no docker
#
# With no ARM, all three. knob-off changes the stack only (D446B_REVERT). A
# patch arm runs through revert-run.sh, which applies the patch, runs this
# script's --patched-run (it rebuilds nr-gnb with --features
# demo-d446b-agent-mbr in the pinned rust:1.95.0-bookworm image, the toolchain
# and glibc of the release images, then builds Dockerfile.gnb-local from it as
# nextgsim-gnb:<NEXTGSIM_TAG>-<arm>, and runs the check with D446B_GNB_TAG set),
# and restores the tree after, even when interrupted. The build writes only to
# D446B_TARGET_DIR (default /tmp/d446b-revert-target) and a temporary build
# context, never to binaries/. An arm holds only if the check exits non-zero
# AND prints `DEMO CHECK FAILED: <item>`. Exit 0 when every arm holds.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sim="$(cd "$here/../.." && pwd)"
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"

RUST_IMAGE=rust:1.95.0-bookworm@sha256:6258907abe69656e41cd992e0b705cdcfabcbbe3db374f92ed2d47121282d4a1

expect_of() {
    case "$1" in
        knob-off) echo "rate:" ;;
        446-supersede) echo "count:" ;;
        446b-post) echo "rate:" ;;
        *) return 1 ;;
    esac
}
patch_of() {
    case "$1" in
        446-supersede|446b-post) echo "$here/reverts/$1.patch" ;;
        *) return 1 ;;
    esac
}

# --check: every patch arm's patch applies to this tree (test-harness.sh
# applies every patch under reverts/ too; this names the arms').
if [ "${1:-}" = --check ]; then
    for a in 446-supersede 446b-post; do
        p="$(patch_of "$a")"
        git -C "$sim" apply --check "$p" || { demo_fail "revert arm $a: $(basename "$p") does not apply"; exit 1; }
        demo_info "revert arm $a: $(basename "$p") applies"
    done
    exit 0
fi

# --patched-run ARM: inside revert-run.sh, with ARM's patch applied.
if [ "${1:-}" = --patched-run ]; then
    a="${2:?--patched-run needs an arm}"
    patch_of "$a" > /dev/null || { demo_fail "unknown patch arm '$a'" || true; exit 2; }
    tgt="${D446B_TARGET_DIR:-/tmp/d446b-revert-target}"
    mkdir -p "$tgt/registry"
    docker run --rm -v "$sim:/src:ro" -v "$tgt:/tgt" -v "$tgt/registry:/usr/local/cargo/registry" \
        -w /src -e CARGO_TARGET_DIR=/tgt "$RUST_IMAGE" \
        cargo build --release --locked -p nextgsim-gnb --features demo-d446b-agent-mbr --bin nr-gnb \
        || { demo_fail "setup: the patched nr-gnb did not build"; exit 1; }
    ctx="$(mktemp -d -t d446b-gnb-XXXXXX)"
    mkdir -p "$ctx/binaries"
    cp "$tgt/release/nr-gnb" "$ctx/binaries/nr-gnb"
    gtag="${NEXTGSIM_TAG:-latest}-$a"
    docker build -f "$sim/Dockerfile.gnb-local" -t "${NEXTGSIM_IMAGE_PREFIX:-nextgsim}-gnb:$gtag" "$ctx" \
        || { rm -rf "$ctx"; demo_fail "setup: the patched gNB image did not build"; exit 1; }
    rm -rf "$ctx"
    D446B_GNB_TAG="$gtag" exec "$here/d446b-check.sh" arbitrated
fi

if [ "$#" -eq 0 ]; then set -- knob-off 446-supersede 446b-post; fi
for r in "$@"; do
    expect_of "$r" > /dev/null || { demo_fail "unknown revert arm '$r' (knob-off, 446-supersede, 446b-post)" || true; exit 2; }
done

broken=0
out="$(mktemp)"
trap 'rm -f "$out"' EXIT
for r in "$@"; do
    want="$(expect_of "$r")"
    demo_info "revert arm $r: d446b-check.sh arbitrated must fail with '$want'"
    rc=0
    if [ "$r" = knob-off ]; then
        D446B_REVERT=knob-off "$here/d446b-check.sh" arbitrated > "$out" 2>&1 || rc=$?
        if [ "$rc" -eq 0 ]; then
            why="d446b-check.sh arbitrated PASSED with the revert"
        elif grep -qF -- "DEMO CHECK FAILED: $want" "$out"; then
            why=""
        else
            why="d446b-check.sh arbitrated failed (exit $rc), but not with '$want'"
        fi
    else
        # revert-run.sh applies the patch, runs --patched-run, restores the tree
        # whatever happens, and exits 0 only if the check failed with the text:
        # 1 the check passed or failed for another reason, 2 the tree was dirty
        # or the patch did not apply, 3 the tree could not be restored.
        "$here/revert-run.sh" --expect "DEMO CHECK FAILED: $want" "$(patch_of "$r")" -- \
            "$here/d446b-reverts.sh" --patched-run "$r" > "$out" 2>&1 || rc=$?
        case "$rc" in
            0) why="" ;;
            1) why="d446b-check.sh arbitrated passed, or failed without '$want', with the patch" ;;
            *) why="revert-run.sh exit $rc (2: dirty tree or stale patch; 3: tree not restored)" ;;
        esac
    fi
    if [ -z "$why" ]; then
        demo_info "revert arm $r holds: $(grep -F -- "DEMO CHECK FAILED: $want" "$out" | head -1)"
    else
        grep 'DEMO CHECK FAILED' "$out" >&2 || tail -20 "$out" >&2
        demo_fail "revert arm $r BROKEN: $why" || true
        broken=$((broken + 1))
    fi
done
[ "$broken" -eq 0 ] || { demo_fail "$broken D446B revert arm(s) broken"; exit 1; }
demo_info "every D446B revert arm failed on its item"
