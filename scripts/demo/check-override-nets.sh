#!/usr/bin/env bash
# scripts/demo/check-override-nets.sh: the demo overrides run on a moved /24
# (NextgCoreLab/nextgcore#2337).
#
# nextgcore's demo stacks take their /24s from variables (n2ho: DEMO_N2HO_NET;
# d443a: DEMO_D443A_NET, DEMO_D443A_DN_NET) and render nextgsim's config/ onto
# them into a configs-nextgsim volume. This models every compose set a demo
# check here runs (nextgcore's file, then this repo's overrides) as two copies
# at once, each with its own project name, /24s and image tags
# (`docker compose -p <set>-<a|b> config`; nothing runs), and fails unless:
#
#   1. no model names a default /24 or an address on it (172.23.0, 10.60.0,
#      as a.b.c or a.b.c.d), the configs service's command aside;
#   2. every service that mounts /etc/nextgsim mounts configs-nextgsim, and
#      every /etc/nextgsim/ path a service's entrypoint or command names is in
#      config/ (what configs-nextgsim holds);
#   3. no two copies, of any set, share a container, network or volume name, or a
#      subnet;
#   4. every nextgcore-rust/ and nextgsim- image is at its copy's tag.
#
# Usage: scripts/demo/check-override-nets.sh [--self-test]
#   NEXTGCORE_DIR  nextgcore checkout (default ../nextgcore beside this repo)
# --self-test plants a mistake of each kind in a copy of the overrides, one at
# a time; each must fail the check, and the files as they are must pass it.
# Needs docker compose (config only) and jq. Runs under bash 3.2 too.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
sim="$(cd "$here/../.." && pwd)"
core="$(cd "${NEXTGCORE_DIR:-$sim/../nextgcore}" && pwd)"
RE='(^|[^0-9.])(172\.23\.0|10\.60\.0)(\.[0-9]|[^.0-9]|$)'

# The compose sets the demo checks run: name, the nextgcore file, then the
# overrides (relative to DIR, this repo or a copy of it). An override written
# core:<file> is another nextgcore file (docker/rust/<file>), as C7's
# docker-compose.demo-d442a.yml is for d442a (nextgsim#469) and N3's
# docker-compose.demo-d442s.yml for d442s (nextgsim#451).
sets() {
    cat <<'EOF'
n2ho docker-compose.demo-n2ho.yml
d440a docker-compose.demo-n2ho.yml scripts/demo/d440a.compose.yml
d440a-m0 docker-compose.demo-n2ho.yml scripts/demo/d440a-m0.compose.yml scripts/demo/d440a-page-all.compose.yml
d440c docker-compose.demo-n2ho.yml scripts/demo/d440c.compose.yml
d446a docker-compose.demo-n2ho.yml scripts/demo/d446a.compose.yml
d446b docker-compose.demo-n2ho.yml scripts/demo/d446b.compose.yml
semantic docker-compose.demo-n2ho.yml config/demo-semantic/compose.override.yml
nkef docker-compose.demo-n2ho.yml config/demo-nkef/compose.override.yml
d443a docker-compose.demo-d443a.yml
d442a docker-compose.demo-n2ho.yml core:docker-compose.demo-d442a.yml scripts/demo/d442a.compose.yml
d442s docker-compose.demo-n2ho.yml core:docker-compose.demo-d442a.yml core:docker-compose.demo-d442s.yml scripts/demo/d442a.compose.yml scripts/demo/d442s.compose.yml
EOF
}

fail=0
err() { echo "check-override-nets: $*" >&2; fail=1; }

# check DIR WORK: every set, with overrides from DIR.
check() {
    local dir="$1" T="$2" k=0 name base files copy model svc img path p t
    fail=0
    rm -rf "${T:?}"/*; : >"$T/names"; : >"$T/subnets"
    while read -r name base rest; do
        k=$((k + 1))
        files=(-f "$core/docker/rust/$base")
        for f in $rest; do
            case "$f" in
                core:*) files+=(-f "$core/docker/rust/${f#core:}") ;;
                *) files+=(-f "$dir/$f") ;;
            esac
        done
        for copy in a b; do
            local n=$((10 * k + $([ "$copy" = a ] && echo 1 || echo 2)))
            local envs=(DEMO_N2HO_NET="10.79.$n" DEMO_D443A_NET="10.79.$n" DEMO_D443A_DN_NET="10.80.$n"
                        NEXTGCORE_TAG="t$copy$k" NEXTGSIM_TAG="t$copy$k" D440C_TAG="t$copy$k" D442A_TAG="t$copy$k" D442S_TAG="t$copy$k")
            model="$T/$name-$copy.json"
            if ! env "${envs[@]}" NEXTGSIM_DIR="$dir" docker compose -p "ovr-$name-$copy" "${files[@]}" \
                    config --format json >"$model" 2>"$T/cerr"; then
                err "$name-$copy: docker compose config failed: $(cat "$T/cerr")"; continue
            fi
            # 1.
            if jq 'del(.services.configs.command)' "$model" | grep -nE "$RE" >"$T/hits"; then
                err "$name-$copy still names a default /24 (lines below):"
                sed 's/^/    /' "$T/hits" >&2
            fi
            # 2.
            while read -r svc t src; do
                [ "$t" = volume ] && [ "$src" = configs-nextgsim ] \
                    || err "$name-$copy: $svc mounts $src ($t) at /etc/nextgsim, not the rendered configs-nextgsim"
            done < <(jq -r '.services | to_entries[] | .key as $s | .value.volumes[]?
                            | select(.target == "/etc/nextgsim") | "\($s) \(.type) \(.source)"' "$model")
            while read -r svc path; do
                p="${path#/etc/nextgsim/}"
                [ -e "$dir/config/$p" ] || err "$name-$copy: $svc reads $path, not in config/"
                jq -e --arg s "$svc" '.services[$s].volumes[]? | select(.target == "/etc/nextgsim")' "$model" >/dev/null \
                    || err "$name-$copy: $svc reads $path but mounts nothing at /etc/nextgsim"
            done < <(jq -r '.services | to_entries[] | select(.key != "configs") | .key as $s
                            | ((.value.entrypoint // []) + (.value.command // [])) | .[]
                            | scan("/etc/nextgsim/[A-Za-z0-9_./-]*") | "\($s) \(.)"' "$model" | sort -u)
            # 3.
            jq -r --arg m "$name-$copy" '.name, (.networks // {} | .[].name), (.volumes // {} | .[].name),
                (.services[] | .container_name // empty) | "\(.) \($m)"' "$model" >>"$T/names"
            jq -r --arg m "$name-$copy" '.networks // {} | .[] | .ipam.config[]? | "\(.subnet) \($m)"' "$model" >>"$T/subnets"
            # 4.
            while read -r svc img; do
                [[ "$img" == *":t$copy$k" ]] || err "$name-$copy: $svc runs $img, not at tag t$copy$k"
            done < <(jq -r '.services | to_entries[] | "\(.key) \(.value.image // "")"' "$model" \
                     | awk '$2 ~ /^(nextgcore-rust\/|nextgsim-)/')
        done
    done < <(sets)
    t="$(awk '{print $1}' "$T/names" | sort | uniq -d | tr '\n' ' ')"
    [ -z "$t" ] || err "copies share these names: ${t% }"
    t="$(awk '{print $1}' "$T/subnets" | sort | uniq -d | tr '\n' ' ')"
    [ -z "$t" ] || err "copies share these subnets: ${t% }"
    [ "$fail" = 0 ] && echo "check-override-nets: $(sets | wc -l | tr -d ' ') compose sets, two copies each: on their own /24s, configs-nextgsim mounted, no shared name, subnet or tag"
    return "$fail"
}

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/check"

if [ "${1:-}" != --self-test ]; then
    check "$sim" "$WORK/check"
    exit
fi

# A copy of the files the sets read (config/ linked), edited one plant at a time.
copy="$WORK/sim"
mkdir -p "$copy/scripts/demo" "$copy/config/demo-semantic" "$copy/config/demo-nkef"
for f in "$sim"/config/*; do
    case "${f##*/}" in demo-semantic|demo-nkef) ;; *) ln -s "$f" "$copy/config/${f##*/}" ;; esac
done
for d in demo-semantic demo-nkef; do
    for f in "$sim/config/$d"/*; do ln -s "$f" "$copy/config/$d/${f##*/}"; done
done
reset() {
    local f
    for f in $(sets | cut -d' ' -f3-); do
        case "$f" in core:*) continue ;; esac
        rm -f "${copy:?}/${f:?}"; cp "$sim/$f" "$copy/$f"
    done
}
bad=0
# plant FILE PYTHON-EXPR WANT NAME
plant() {
    local f="$copy/$1" rc=0
    reset
    python3 -c 'import sys
p = sys.argv[1]; s = open(p).read(); n = eval(sys.argv[2])
assert n != s, "the plant changed nothing"
open(p, "w").write(n)' "$f" "$2" || { echo "FAIL $4: could not plant"; bad=1; return; }
    check "$copy" "$WORK/check" >"$WORK/out" 2>&1 || rc=$?
    if [ "$rc" = 1 ] && grep -qF -- "$3" "$WORK/out"; then echo "ok   $4"
    else echo "FAIL $4 (rc $rc, wanted: $3)"; sed 's/^/     | /' "$WORK/out"; bad=1; fi
}
# shellcheck disable=SC2016  # python, and compose's ${...}
plant scripts/demo/d440a.compose.yml 's.replace("ipv4_address: ${DEMO_N2HO_NET:-172.23.0}.103", "ipv4_address: 172.23.0.103", 1)' \
    "d440a-a still names a default /24" "d440a: a gNB at a literal 172.23.0.103"
# shellcheck disable=SC2016
plant scripts/demo/d440c.compose.yml 's.replace("      - configs-nextgsim:/etc/nextgsim:ro", "      - ${NEXTGSIM_DIR:-../../../nextgsim}/config:/etc/nextgsim:ro", 1)' \
    "gnb-c mounts" "d440c: gnb-c bind-mounting config/ instead of configs-nextgsim"
plant config/demo-semantic/compose.override.yml 's.replace("    entrypoint: [\"semantic-sink\"]", "    container_name: nextgsim-semantic-sink\n    entrypoint: [\"semantic-sink\"]", 1)' \
    "copies share these names: nextgsim-semantic-sink" "semantic: a fixed container name"
# shellcheck disable=SC2016
plant scripts/demo/d440a.compose.yml 's.replace("${NEXTGSIM_IMAGE_PREFIX:-nextgsim}-gnb:${NEXTGSIM_TAG:-latest}", "nextgsim-gnb:latest", 1)' \
    "runs nextgsim-gnb:latest, not at tag" "d440a: the extra gNBs at a hard-coded :latest"
plant scripts/demo/d440a-m0.compose.yml 's.replace("/etc/nextgsim/ue-d440a-m0.yaml", "/etc/nextgsim/ue-no-such.yaml", 1)' \
    "reads /etc/nextgsim/ue-no-such.yaml, not in config/" "d440a-m0: the UE reading a config that does not exist"
# shellcheck disable=SC2016
plant scripts/demo/d440c.compose.yml 's.replace("--nrf-uri http://${DEMO_N2HO_NET:-172.23.0}.10:7777", "--nrf-uri http://172.23.0.10:7777", 1)' \
    "d440c-a still names a default /24" "d440c: nwdafd's NRF URI at a literal address"
# shellcheck disable=SC2016
plant scripts/demo/d442a.compose.yml 's.replace("nextgsim-gnb:${D442A_TAG:-d442a}", "nextgsim-gnb:d442a", 1)' \
    "runs nextgsim-gnb:d442a, not at tag" "d442a: the SenE gNBs at a hard-coded :d442a"
plant scripts/demo/d442a.compose.yml 's.replace("/etc/nextgsim/demo-d442a/gnb-east.yaml", "/etc/nextgsim/demo-d442a/gnb-nope.yaml", 1)' \
    "reads /etc/nextgsim/demo-d442a/gnb-nope.yaml, not in config/" "d442a: gnb-east reading a config that does not exist"
# shellcheck disable=SC2016
plant scripts/demo/d442s.compose.yml 's.replace("nextgsim-gnb:${D442S_TAG:-d442s}", "nextgsim-gnb:d442s", 1)' \
    "runs nextgsim-gnb:d442s, not at tag" "d442s: the SenE gNBs at a hard-coded :d442s"
plant scripts/demo/d442s.compose.yml 's.replace("/etc/nextgsim/demo-d442s/ue.yaml", "/etc/nextgsim/demo-d442s/ue-nope.yaml", 1)' \
    "reads /etc/nextgsim/demo-d442s/ue-nope.yaml, not in config/" "d442s: the drone reading a config that does not exist"
reset
rc=0; check "$copy" "$WORK/check" >"$WORK/out" 2>&1 || rc=$?
if [ "$rc" = 0 ]; then echo "ok   the files as they are pass"
else echo "FAIL the files as they are (rc $rc)"; sed 's/^/     | /' "$WORK/out"; bad=1; fi
[ "$bad" = 0 ] && echo "check-override-nets self-test ok"
exit "$bad"
