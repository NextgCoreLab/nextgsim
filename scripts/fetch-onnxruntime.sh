#!/usr/bin/env bash
# scripts/fetch-onnxruntime.sh: fetch the pinned ONNX Runtime C library (#463, #467).
#
#   lib="$(scripts/fetch-onnxruntime.sh /tmp/ort)"                       # x86_64
#   lib="$(ORT_PLATFORM=aarch64 scripts/fetch-onnxruntime.sh /tmp/ort)"  # arm64 hosts
#   scripts/fetch-onnxruntime.sh --help                                  # the pins
#
# From PyPI's onnxruntime wheel (cp311, manylinux_2_27, ORT_PLATFORM x86_64 by
# default, or aarch64 for an arm64 host's Linux containers), with the pins in
# scripts/ort-pins.env, shared with nextgcore's D441D image build. The wheel's
# sha256 is checked before anything is extracted, then the sha256 of the
# libonnxruntime it carries; either mismatch fails before anything uses the
# library. Only the C library is extracted. It replaced the GitHub release
# tarball, whose asset returned 404 on 2026-11-18 (nextgsim#583). Any other
# ORT_PLATFORM is refused by name.
#
# Prints the library's path, OUTDIR/<platform>/libonnxruntime.so.1.23.2, on
# stdout (one OUTDIR can hold both platforms); the platform and both sha256s go
# to stderr. Needs python3 with pip, and sha256sum.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=scripts/ort-pins.env
. "$here/ort-pins.env"
if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    printf 'onnxruntime %s, %s:\n' "$ORT_VERSION" "$ORT_LIB"
    printf '  x86_64   wheel %s\n           lib   %s\n' "$ORT_WHEEL_SHA256_X86_64" "$ORT_LIB_SHA256_X86_64"
    printf '  aarch64  wheel %s\n           lib   %s\n' "$ORT_WHEEL_SHA256_AARCH64" "$ORT_LIB_SHA256_AARCH64"
    exit 0
fi
platform="${ORT_PLATFORM:-x86_64}"
case "$platform" in
    x86_64) WHEEL_SHA256="$ORT_WHEEL_SHA256_X86_64"; LIB_SHA256="$ORT_LIB_SHA256_X86_64" ;;
    aarch64) WHEEL_SHA256="$ORT_WHEEL_SHA256_AARCH64"; LIB_SHA256="$ORT_LIB_SHA256_AARCH64" ;;
    *) echo "ORT_PLATFORM=$platform: no pinned ONNX Runtime for it (x86_64 or aarch64)" >&2; exit 2 ;;
esac
out="${1:?usage: $0 OUTDIR (or --help)}"
lib="${out}/${platform}/${ORT_LIB}"
mkdir -p "${out}/wheel" "${out}/${platform}"
python3 -m pip download -q "onnxruntime==${ORT_VERSION}" --no-deps --only-binary=:all: \
    --platform "manylinux_2_27_${platform}" --python-version 3.11 -d "${out}/wheel" >&2
wheels=("${out}"/wheel/onnxruntime-"${ORT_VERSION}"-*"${platform}"*.whl)
if [ "${#wheels[@]}" != 1 ] || [ ! -f "${wheels[0]}" ]; then
    echo "expected one onnxruntime ${ORT_VERSION} ${platform} wheel in ${out}/wheel" >&2; exit 1
fi
echo "ORT ${ORT_VERSION} ${platform}: wheel sha256 ${WHEEL_SHA256}" >&2
echo "${WHEEL_SHA256}  ${wheels[0]}" | sha256sum -c - >&2
python3 -I - "${wheels[0]}" "${lib}" "${ORT_LIB}" <<'PY'
import sys, zipfile
open(sys.argv[2], "wb").write(zipfile.ZipFile(sys.argv[1]).read("onnxruntime/capi/" + sys.argv[3]))
PY
echo "ORT ${ORT_VERSION} ${platform}: library sha256 ${LIB_SHA256}" >&2
if ! echo "${LIB_SHA256}  ${lib}" | sha256sum -c - >&2; then
    rm -f "${lib}"
    exit 1
fi
echo "${lib}"
