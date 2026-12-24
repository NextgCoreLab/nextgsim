#!/usr/bin/env bash
# The `raw-bearer` feature of nextgsim-sbi-client (#485) sends bearer tokens the
# NRF did not issue. It is for one demo's negative arm and must never be in a
# release or default build.
#
#   scripts/check_raw_bearer.sh             features only: no build, seconds
#   scripts/check_raw_bearer.sh --binaries  also builds every release binary and
#                                           looks for the code in it
#
# Checked:
#   1. Who enables it: only the pairs in ALLOWED, in any workspace manifest.
#   2. The resolved features of every build in docker/release-images.json and of
#      the default workspace build do not have it. Control: a build that asks for
#      it shows it, so the search can see it.
#   3. --binaries: no binary of those builds holds the function's symbol or its log
#      text. Control: a build with the feature holds both.
#
# Needs cargo, python3 and, for --binaries, libsctp on Linux (kernel-sctp).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# The line of the crate in features(), with the feature in its resolved list.
FEATURE='^nextgsim-sbi-client .*\[(.*,)?raw-bearer(,.*)?\]'
SYMBOL=request_with_raw_bearer
TEXT='raw bearer sent to'
fail() { echo "FAIL: $*" >&2; exit 1; }

echo "== 1. who enables raw-bearer"
cargo metadata --no-deps --format-version 1 | python3 -c '
import json, sys
ALLOWED = {("nextgsim-gnb", "demo-d446c-agent-oauth")}
SPELLINGS = {"nextgsim-sbi-client/raw-bearer", "nextgsim-sbi-client?/raw-bearer"}
bad, seen = [], []
for p in json.load(sys.stdin)["packages"]:
    own = p["name"] == "nextgsim-sbi-client"
    if own and "raw-bearer" not in p["features"]:
        sys.exit("FAIL: nextgsim-sbi-client has no raw-bearer feature; this check is stale")
    for feature, enables in p["features"].items():
        if SPELLINGS & set(enables) or (own and "raw-bearer" in enables):
            pair = (p["name"], feature)
            (seen if pair in ALLOWED else bad).append(pair)
    for d in p["dependencies"]:
        if d["name"] == "nextgsim-sbi-client" and "raw-bearer" in d["features"]:
            bad.append((p["name"], "its %s dependency" % (d["kind"] or "normal")))
for package, what in seen:
    print(f"allowed: {package} {what}")
if not seen and not bad:
    print("nobody")
if bad:
    sys.exit(f"FAIL: raw-bearer is enabled by {bad}")
'

# One line per release build: "<binary> <cargo args>", from the list release.yml builds.
builds=$(python3 - <<'P'
import json
for image in json.load(open("docker/release-images.json"))["images"]:
    for b in [image, *image.get("extra_binaries", [])]:
        print(b["binary"], b["cargo_args"])
P
)
[ "$(wc -l <<<"$builds")" -ge 2 ] || fail "docker/release-images.json lists fewer than 2 builds"

# The crates of the build with these cargo arguments, each with its resolved
# features. (`-e features` would not do: it leaves out a feature that only the
# command line asks for.)
features() { cargo tree --locked -e no-dev --prefix none -f '{p} [{f}]' "$@"; }

echo "== 2. resolved features"
while read -r binary args; do
  # cargo tree takes no --bin: a build's features do not depend on it.
  args=$(sed -E 's/ --bin [^ ]+//' <<<"$args")
  # shellcheck disable=SC2086  # the arguments are words
  tree=$(features $args)
  grep -q '^nextgsim' <<<"$tree" || fail "$binary: cargo tree printed no nextgsim crate"
  if grep -qE "$FEATURE" <<<"$tree"; then fail "$binary ($args) has raw-bearer"; fi
  echo "absent: $binary ($args)"
done <<<"$builds"
tree=$(features --workspace)
grep -q '^nextgsim-sbi-client ' <<<"$tree" || fail "the workspace build shows no nextgsim-sbi-client"
if grep -qE "$FEATURE" <<<"$tree"; then fail "the default workspace build has raw-bearer"; fi
echo "absent: the default workspace build"
# The control enables the feature through a dependency, as a demo build would.
tree=$(features -p nextgsim-gnb --features sbi-client,nextgsim-sbi-client/raw-bearer)
grep -qE "$FEATURE" <<<"$tree" || fail "control: a build with raw-bearer does not show it"
echo "control: present in nextgsim-gnb with nextgsim-sbi-client/raw-bearer"

[ "${1:-}" = --binaries ] || { echo "PASS (features)"; exit 0; }

echo "== 3. binaries"
target=${CARGO_TARGET_DIR:-target}
# has <file> <text>: whether the file holds the text.
has() { LC_ALL=C grep -aqF -- "$2" "$1"; }
while read -r binary args; do
  # shellcheck disable=SC2086
  cargo build --locked -q $args
  file=$target/debug/$binary
  [ -s "$file" ] || fail "$file was not built"
  # A binary whose names were stripped could not show the symbol.
  has "$file" "nextgsim" || fail "$file holds no nextgsim name"
  for text in "$SYMBOL" "$TEXT"; do
    if has "$file" "$text"; then fail "$binary holds \"$text\""; fi
  done
  echo "absent: $binary"
done <<<"$builds"
control=$(cargo test --locked -q -p nextgsim-sbi-client --features raw-bearer --lib --no-run \
  --message-format=json | python3 -c '
import json, sys
for line in sys.stdin:
    m = json.loads(line) if line.startswith("{") else {}
    if m.get("executable") and m["target"]["name"] == "nextgsim_sbi_client":
        print(m["executable"])')
[ -s "$control" ] || fail "control: the test binary was not built"
for text in "$SYMBOL" "$TEXT"; do
  has "$control" "$text" || fail "control: the build with raw-bearer does not hold \"$text\""
done
echo "control: present in the nextgsim-sbi-client tests with raw-bearer"
echo "PASS (features and binaries)"
