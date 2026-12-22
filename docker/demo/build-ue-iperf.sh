#!/usr/bin/env bash
# Build the demo-only nextgsim-ue-iperf image of demo D446B (nextgsim#484) from
# a UE image that is already built, and prove what was built.
#
#   docker/demo/build-ue-iperf.sh <base-ref> <out-tag>
#   docker/demo/build-ue-iperf.sh nextgsim-ue:latest nextgsim-ue-iperf:latest
#
# <base-ref> is a UE image built from Dockerfile.ue-local (the stock nr-ue; the
# demo's UE needs no feature). <out-tag> is the tag to give the result. The
# callers are scripts/demo/d446b-check.sh (compose), the nightly docker-build
# job, and nextgcore's deploy/eks/overlays/demo-d446b-agent-mbr/build-images.sh
# (through SIM_DIR): one copy of these steps, not three.
#
# Steps, each of which must pass:
#   1. <base-ref> is already in the local image store. Nothing is pulled: when
#      a FROM name is missing locally docker pulls it, and an unqualified
#      nextgsim/... name resolves to a Docker Hub namespace this repo does not
#      control.
#   2. docker build -f docker/demo/Dockerfile.ue-iperf --build-arg
#      UE_IMAGE=<base-ref>, with docker/demo as the context (the Dockerfile has
#      no COPY; the repo root would send binaries/ and the sources for nothing).
#   3. The base was reused: its RootFS layers are an exact prefix of the
#      result's, and the result has exactly one layer more (the apt RUN). A
#      FROM that resolved to another image fails here.
#   4. The result holds iperf3 at the Dockerfile's IPERF3_VERSION (its upstream
#      part, e.g. 3.12), nr-ue, ip and ss (the demo reads `ss -ltnu` and the TUN
#      address in it).
#   5. Nothing else changed: the result's Entrypoint, Cmd, User, WorkingDir
#      and ExposedPorts equal the base's, so it is a drop-in for the UE image.
# Then it prints, on stdout and nothing else:
#   base=<base-ref> base_id=<image id>
#   image=<out-tag> image_id=<image id> iperf3=<iperf3 --version, first line>
# for the caller's evidence. The build log goes to stderr.
#
# Exit: 0 all passed; 1 a build or proof failed; 2 <base-ref> is not local;
# 64 usage. It never pushes, and never tags anything but <out-tag>.
# Needs docker. Runs under bash 3.2 too.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
dockerfile="$here/Dockerfile.ue-iperf"

usage() { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 64; }
fail() { echo "build-ue-iperf: FAIL: $*" >&2; exit 1; }

[ "$#" -eq 2 ] || usage
base="$1"
out="$2"
[ -n "$base" ] && [ -n "$out" ] || usage
command -v docker >/dev/null || fail "docker not found"
[ -f "$dockerfile" ] || fail "$dockerfile not found"

# The upstream part of the pinned Debian version: 3.12-1+deb12u2 -> 3.12.
pin="$(sed -n 's/^ARG IPERF3_VERSION=//p' "$dockerfile")"
[ -n "$pin" ] || fail "no ARG IPERF3_VERSION= line in $dockerfile"
upstream="${pin%%-*}"

# 1. The base is local.
if ! docker image inspect "$base" >/dev/null 2>&1; then
  echo "build-ue-iperf: base image $base is not in the local image store; build the UE image first (Dockerfile.ue-local). Nothing was pulled." >&2
  exit 2
fi

# 2. Build.
docker build -f "$dockerfile" --build-arg "UE_IMAGE=$base" -t "$out" "$here" >&2 \
  || fail "docker build of $out from $base failed"

inspect() { docker image inspect -f "$1" "$2"; }

# 3. The base's layers are a prefix of the result's, plus exactly one.
base_layers="$(inspect '{{range .RootFS.Layers}}{{println .}}{{end}}' "$base" | sed '/^$/d')"
out_layers="$(inspect '{{range .RootFS.Layers}}{{println .}}{{end}}' "$out" | sed '/^$/d')"
nb="$(printf '%s\n' "$base_layers" | wc -l | tr -d ' ')"
no="$(printf '%s\n' "$out_layers" | wc -l | tr -d ' ')"
[ -n "$base_layers" ] || fail "$base reports no RootFS layers"
[ "$no" -eq $((nb + 1)) ] \
  || fail "$out has $no layers, $base has $nb: expected exactly one more (was $base the FROM?)"
[ "$(printf '%s\n' "$out_layers" | head -n "$nb")" = "$base_layers" ] \
  || fail "$base's layers are not a prefix of $out's: the build did not reuse $base"

# 4. The contents. --network none: the probe needs nothing from outside.
version="$(docker run --rm --network none --entrypoint sh "$out" -c 'iperf3 --version' 2>&1)" \
  || fail "iperf3 --version did not run in $out: $version"
version="${version%%$'\n'*}"
case "$version" in
  "iperf $upstream "*|"iperf $upstream") ;;
  *) fail "$out: iperf3 --version says '$version', expected iperf $upstream (IPERF3_VERSION=$pin)" ;;
esac
missing="$(docker run --rm --network none --entrypoint sh "$out" -c \
  'for t in nr-ue ip ss; do command -v "$t" >/dev/null || printf "%s " "$t"; done')" \
  || fail "the tool probe did not run in $out"
[ -z "$missing" ] || fail "$out lacks: $missing"

# 5. Nothing else changed.
for field in Entrypoint Cmd User WorkingDir ExposedPorts; do
  b="$(inspect "{{json .Config.$field}}" "$base")"
  o="$(inspect "{{json .Config.$field}}" "$out")"
  [ "$b" = "$o" ] || fail "$out's Config.$field is $o, $base's is $b: the image must be a drop-in for the UE image"
done

echo "base=$base base_id=$(inspect '{{.Id}}' "$base")"
echo "image=$out image_id=$(inspect '{{.Id}}' "$out") iperf3=$version"
