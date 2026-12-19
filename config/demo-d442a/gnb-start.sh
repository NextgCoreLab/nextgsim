#!/bin/sh
# config/demo-d442a/gnb-start.sh: the D442A gNBs' entrypoint (nextgsim#469 S3).
#
#   sh /etc/nextgsim/demo-d442a/gnb-start.sh CONFIG
#
# Copies CONFIG (gnb-west.yaml or gnb-east.yaml of this directory) to
# $D442A_GNB_OUT (default /tmp/gnb.yaml) with the one placeholder
# "@D442A_SEN2_NF_INSTANCE_ID@" replaced by $D442A_SEN2_NF_INSTANCE_ID, then
# execs $D442A_GNB_BIN (default nr-gnb) on the copy.
#
# The id is the AF instance id the gNB registers at the NRF and asks its SEN2
# token for: nextgcore's docker-compose.demo-d442a.yml (C7) sets it per gNB, the
# id its NRF client certificate names, so the NRF accepts the registration.
# Refuses to start (exit 64) on an unset, empty or non-UUID id, or a CONFIG
# without exactly one placeholder: a gNB started with the placeholder would
# fail at its NRF registration, much later and less plainly.
#
# POSIX sh: the gNB image has no bash. scripts/demo/test-harness.sh runs it with
# a stub binary.
set -eu

die() {
    echo "d442a-gnb-start: $*" >&2
    exit 64
}

[ $# -eq 1 ] || die "usage: gnb-start.sh CONFIG"
config="$1"
out="${D442A_GNB_OUT:-/tmp/gnb.yaml}"
id="${D442A_SEN2_NF_INSTANCE_ID:-}"
placeholder='"@D442A_SEN2_NF_INSTANCE_ID@"'

[ -n "$id" ] || die "D442A_SEN2_NF_INSTANCE_ID is unset or empty (nextgcore's docker-compose.demo-d442a.yml sets it)"
# A lowercase RFC 4122 UUID, 8-4-4-4-12 hex digits.
h='[0-9a-f]'
h4="$h$h$h$h"
printf '%s\n' "$id" | grep -qx "$h4$h4-$h4-$h4-$h4-$h4$h4$h4" \
    || die "D442A_SEN2_NF_INSTANCE_ID='$id' is not a lowercase UUID"
[ -r "$config" ] || die "no config at $config"
n="$(grep -cF "nf_instance_id: $placeholder" "$config" || true)"
[ "$n" = 1 ] || die "$config: expected one 'nf_instance_id: $placeholder' line, found $n"

sed "s/nf_instance_id: $placeholder\$/nf_instance_id: \"$id\"/" "$config" > "$out"
n="$(grep -cxF "  nf_instance_id: \"$id\"" "$out" || true)"
[ "$n" = 1 ] || die "$out: the id was not written (found $n line(s))"
! grep -qF '@D442A_SEN2_NF_INSTANCE_ID@' "$out" || die "$out: the placeholder is still there"
echo "d442a-gnb-start: $config -> $out with sen2.nf_instance_id $id"
exec "${D442A_GNB_BIN:-nr-gnb}" -c "$out"
