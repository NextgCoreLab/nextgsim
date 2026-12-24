#!/usr/bin/env bash
# scripts/demo/test-harness.sh: self-test of the demo check library and the revert
# harness (#456). No docker, no network: runs on every PR (ci.yml `demo-harness`).
#
#   scripts/demo/test-harness.sh
#
# Covers assert_log_order (in order, missing step, out of order, GNU escape, literal
# parentheses), demo_seed, demo_assert_private against a planted publish, every
# revert-run.sh exit path (arm holds, arm broken, --expect mismatch, stale patch,
# dirty tree, a TERM in the middle of the check), D441D's episode scorer and the
# staging of every d441d-check.sh arm (dry run), its check that both gNBs run
# the same shadowing seed, its check that the onnx arm's model is the pinned one,
# that every committed patch under reverts/ still applies to this tree, D443A's
# check against a stand-in docker, and D443F's verdict on canned timelines (d443f-selftest.sh) and its refusals.
# `cond && ok ... || not_ok ...` throughout: ok only prints and cannot fail.
# shellcheck disable=SC2015
set -euo pipefail
# The self-test runs with d441d-check.sh's defaults. A CI job that exports a knob
# (the demo-d441d job sets D441D_SEEDS from its dispatch input) must not leak
# into it: with D441D_SEEDS=1, the staging check found no seed-24 and failed
# (dispatch 44348931667).
while read -r v; do unset "$v"; done < <(compgen -e | grep -E '^(D441D|D442A)_' || true)

# The d440a cases read the live seeds with PyYAML, as d440a-check.sh does.
# Without it the seed loop ran over nothing and still passed (#654).
python3 -c 'import yaml' 2>/dev/null || {
    echo "test-harness.sh needs PyYAML for python3 ($(command -v python3)): pip3 install pyyaml" >&2
    exit 2
}

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
work="$(mktemp -d)"
trap 'find "$work" -mindepth 1 -delete 2>/dev/null; rmdir "$work" 2>/dev/null || true' EXIT

pass=0
ok() { pass=$((pass + 1)); printf 'ok %d - %s\n' "$pass" "$*"; }
not_ok() { printf 'not ok - %s\n' "$*" >&2; exit 1; }

# --- lib.sh -----------------------------------------------------------------
# shellcheck source=scripts/demo/lib.sh
. "$here/lib.sh"
export DEMO_ARTEFACTS="$work/artefacts"

log="$work/chain.log"
printf '%s\n' 'boot' 'HandoverRequired (amf_ue_ngap_id=1, type=Intra5gs)' 'noise' \
    'HandoverCommand sent to source association 1' 'HandoverNotify from association 2' > "$log"

assert_log_order "$log" t 'HandoverRequired \(amf_ue_ngap_id=1' 'HandoverCommand sent' 'HandoverNotify from' >/dev/null \
    && ok "assert_log_order: a chain in order passes" || not_ok "in-order chain failed"

if err="$(assert_log_order "$log" t 'HandoverRequired' 'HandoverRequest forwarded' 'HandoverNotify' 2>&1 >/dev/null)"; then
    not_ok "a missing step passed"
fi
case "$err" in *"step 2/3 missing"*) ok "assert_log_order: names the missing step" ;; *) not_ok "missing: $err" ;; esac

if err="$(assert_log_order "$log" t 'HandoverNotify' 'HandoverRequired' 2>&1 >/dev/null)"; then
    not_ok "an out-of-order chain passed"
fi
case "$err" in *"step 2/2 out of order"*) ok "assert_log_order: names an out-of-order step" ;; *) not_ok "order: $err" ;; esac

# `\(` must stay a literal parenthesis (awk -v would have unescaped it into a group).
printf '%s\n' 'HandoverRequired amf_ue_ngap_id=1' > "$work/noparen.log"
if assert_log_order "$work/noparen.log" t 'HandoverRequired \(amf_ue_ngap_id' >/dev/null 2>&1; then
    not_ok "an escaped parenthesis matched a line without one"
fi
ok "assert_log_order: escaped parentheses are literal"

# #568: `\b` is a word boundary to grep -E and a backspace to awk; the step must
# be named non-portable, not "out of order" (run 43908256776), and the POSIX
# form must pass.
printf '%s\n' 'Uplink data (RLC): ue_id=0, drb_id=1, psi=1, len=475' 'IntentSubmitted (lb-1)' > "$work/gnu.log"
if err="$(assert_log_order "$work/gnu.log" t 'len=475\b' 'IntentSubmitted' 2>&1 >/dev/null)"; then
    not_ok "a GNU-escape step passed under awk"
fi
case "$err" in *"step 1/2: "*"grep -E but not awk"*) ok "assert_log_order: names a non-portable (GNU escape) step" ;; *) not_ok "gnu escape: $err" ;; esac
assert_log_order "$work/gnu.log" t 'len=475([^0-9]|$)' 'IntentSubmitted \(lb-1\)' >/dev/null \
    && ok "assert_log_order: the POSIX boundary passes" || not_ok "POSIX boundary failed"

demo_seed 4242 >/dev/null
[ "$DEMO_SEED" = 4242 ] && [ "$(cat "$DEMO_ARTEFACTS/seed")" = 4242 ] \
    && ok "demo_seed: exports and records a given seed" || not_ok "demo_seed 4242"
if (demo_seed 'x1' >/dev/null 2>&1); then not_ok "a non-numeric seed was accepted"; fi
ok "demo_seed: rejects a non-numeric seed"
unset DEMO_SEED
demo_seed >/dev/null
case "$DEMO_SEED" in '' | *[!0-9]*) not_ok "fresh seed '$DEMO_SEED'" ;; *) ok "demo_seed: draws a fresh seed" ;; esac

# demo_compose_init merges override files, in order (#462), and refuses a missing one.
: > "$work/base.yml"
: > "$work/over.yml"
demo_compose_init "$work/base.yml" "$work/over.yml"
[ "${DEMO_COMPOSE[*]}" = "docker compose -f $work/base.yml -f $work/over.yml" ] \
    && ok "demo_compose_init: base then overrides, in order" || not_ok "init: ${DEMO_COMPOSE[*]}"
if (demo_compose_init "$work/base.yml" "$work/absent.yml" >/dev/null 2>&1); then
    not_ok "a missing override was accepted"
fi
ok "demo_compose_init: refuses a missing override"

# demo_n2ho_addr_re: the n2ho stack's address of a host, DEMO_N2HO_NET's /24.
re="$(unset DEMO_N2HO_NET; demo_n2ho_addr_re 100)"
[ "$re" = '172\.23\.0\.100' ] || not_ok "demo_n2ho_addr_re 100, unset: '$re'"
re="$(DEMO_N2HO_NET=10.77.3 demo_n2ho_addr_re 102)"
printf 'gNB=10.77.3.102:2152\n' | grep -qE "gNB=$re:2152" \
    && ! printf 'gNB=10x77x3x102:2152\ngNB=172.23.0.102:2152\n' | grep -qE "gNB=$re:2152" \
    || not_ok "demo_n2ho_addr_re 102 on 10.77.3: '$re'"
ok "demo_n2ho_addr_re: <net>.<host> on DEMO_N2HO_NET (default 172.23.0), dots literal"
# demo_addr_re: any /24's address of a host (d443a's dn: DEMO_D443A_DN_NET).
re="$(demo_addr_re 10.232.21 11)"
printf 'n6=[10.232.21.11=3ms\n' | grep -qE "n6=\\[$re=" \
    && ! printf 'n6=[10.60.0.11=3ms\nn6=[10x232x21x11=3ms\nn6=[10.232.21.115=3ms\n' | grep -qE "n6=\\[$re=" \
    || not_ok "demo_addr_re 10.232.21 11: '$re'"
ok "demo_addr_re: NET.HOST, dots literal"

# demo_assert_private reads `docker compose config --format json`; a stub stands in.
fake_config() { cat "$work/model.json"; }
DEMO_COMPOSE=(fake_config)
printf '%s' '{"services":{"amf":{"image":"a"},"upf":{"image":"u","ports":[{"target":2152,"published":"2152","protocol":"udp"}]}}}' > "$work/model.json"
if demo_assert_private >/dev/null 2>&1; then not_ok "a published port passed"; fi
ok "demo_assert_private: fails on a published port"
printf '%s' '{"services":{"gnb":{"image":"g","network_mode":"host"}}}' > "$work/model.json"
if demo_assert_private >/dev/null 2>&1; then not_ok "host networking passed"; fi
ok "demo_assert_private: fails on host networking"
printf '%s' '{"services":{"amf":{"image":"a"},"gnb":{"image":"g","ports":[]}}}' > "$work/model.json"
demo_assert_private >/dev/null && ok "demo_assert_private: passes a private stack" || not_ok "private stack failed"

# --- revert-run.sh ----------------------------------------------------------
rr="$here/revert-run.sh"
t="$work/tree"
mkdir -p "$t"
git -C "$t" init -q
git -C "$t" config user.email t@example.invalid
git -C "$t" config user.name t
printf 'feature: on\n' > "$t/conf.yaml"
printf '#!/bin/sh\necho checking\ngrep -q "feature: on" conf.yaml || { echo "DEMO CHECK FAILED: feature off"; exit 1; }\n' > "$t/check.sh"
chmod +x "$t/check.sh"
git -C "$t" add -A
git -C "$t" commit -qm init
touch "$t/untracked.txt"          # an untracked file must survive, status unchanged
status0="$(git -C "$t" status --porcelain)"

demo_sed_i 's/on/off/' "$t/conf.yaml"
git -C "$t" diff > "$work/breaks.patch"
git -C "$t" checkout -q conf.yaml
printf 'feature: on\nother: 1\n' > "$t/conf.yaml"
git -C "$t" diff > "$work/harmless.patch"
git -C "$t" checkout -q conf.yaml

clean() { # the tree is exactly HEAD plus the untracked file
    git -C "$t" diff --quiet HEAD -- && [ "$(git -C "$t" status --porcelain)" = "$status0" ] \
        && grep -qx 'feature: on' "$t/conf.yaml" && [ "$(wc -l < "$t/conf.yaml")" -eq 1 ]
}
run() { (cd "$t" && "$rr" "$@") >"$work/rr.out" 2>&1; }

run "$work/breaks.patch" -- ./check.sh && clean \
    && ok "revert-run: an arm whose patch breaks the check holds (exit 0), tree clean" \
    || not_ok "breaks.patch: $(cat "$work/rr.out")"

run --expect 'feature off' "$work/breaks.patch" -- ./check.sh && clean \
    && ok "revert-run: --expect matches the named failure" || not_ok "--expect match: $(cat "$work/rr.out")"

rc=0; run --expect 'no such reason' "$work/breaks.patch" -- ./check.sh || rc=$?
[ "$rc" -eq 1 ] && clean && ok "revert-run: a failure without the --expect text breaks the arm (exit 1)" \
    || not_ok "--expect mismatch rc=$rc"

rc=0; run "$work/harmless.patch" -- ./check.sh || rc=$?
[ "$rc" -eq 1 ] && clean && grep -q 'ARM BROKEN' "$work/rr.out" \
    && ok "revert-run: a check that still passes under the patch breaks the arm (exit 1), tree clean" \
    || not_ok "harmless.patch rc=$rc"

printf -- '--- a/conf.yaml\n+++ b/conf.yaml\n@@ -1 +1 @@\n-feature: missing\n+feature: off\n' > "$work/stale.patch"
rc=0; run "$work/stale.patch" -- ./check.sh || rc=$?
[ "$rc" -eq 2 ] && clean && ok "revert-run: a stale patch is an error (exit 2), never a passing arm" \
    || not_ok "stale.patch rc=$rc"

printf 'feature: on\n# edit\n' > "$t/conf.yaml"
rc=0; run "$work/breaks.patch" -- ./check.sh || rc=$?
[ "$rc" -eq 2 ] && grep -qx '# edit' "$t/conf.yaml" && ok "revert-run: refuses a dirty tree (exit 2) and leaves it alone" \
    || not_ok "dirty tree rc=$rc"
git -C "$t" checkout -q conf.yaml

# A TERM while the check runs: the trap restores the tree.
printf '#!/bin/sh\necho started > %s\nsleep 30\n' "$work/started" > "$work/slow.sh"
chmod +x "$work/slow.sh"
(cd "$t" && exec "$rr" "$work/breaks.patch" -- "$work/slow.sh") >"$work/rr.out" 2>&1 &
rpid=$!
for _ in $(seq 1 50); do [ -s "$work/started" ] && break; sleep 0.1; done
[ -s "$work/started" ] || not_ok "the slow check never started"
grep -qx 'feature: off' "$t/conf.yaml" || not_ok "the patch was not applied while the check ran"
kill -TERM "$rpid"
rc=0; wait "$rpid" || rc=$?
[ "$rc" -eq 143 ] && clean && ok "revert-run: a TERM mid-check restores the tree (exit 143)" \
    || not_ok "TERM rc=$rc: $(cat "$work/rr.out")"

# --- d442f (#798): the scorer --------------------------------------------------
python3 -I "$here/test_d442f_score.py" >"$work/d442f-score.out" 2>&1 \
    && ok "d442f_score.py: layout d442f-run/1, each arm's healthy run and every planted failure (test_d442f_score.py)" \
    || { cat "$work/d442f-score.out" >&2; not_ok "test_d442f_score.py"; }

# --- d442s (#451 S0, S3): the scorers and the check's dry run ------------------
python3 -I "$here/test_d442s_baseline.py" >"$work/d442s-score.out" 2>&1 \
    && ok "d442s_baseline.py: t_c from the truth file and each broken link (test_d442s_baseline.py)" \
    || { cat "$work/d442s-score.out" >&2; not_ok "test_d442s_baseline.py"; }
python3 -I "$here/test_d442s_score.py" >"$work/d442s-run-score.out" 2>&1 \
    && ok "d442s_score.py: layout d442s-run/1, each arm's healthy run and every planted failure (test_d442s_score.py)" \
    || { cat "$work/d442s-run-score.out" >&2; not_ok "test_d442s_score.py"; }
# --- d447f (#491): the scorer -------------------------------------------------
python3 -I "$here/test_d447f_score.py" >"$work/d447f-score.out" 2>&1 \
    && ok "d447f_score.py: layout d447f-run/1, each arm's healthy run and one planted fault per check (test_d447f_score.py)" \
    || { cat "$work/d447f-score.out" >&2; not_ok "test_d447f_score.py"; }
for path in p1 p2; do
    out="$(D442S_DRY_RUN=1 DEMO_ARTEFACTS="$work/d442s" "$here/d442s-check.sh" baseline "$path" 2>&1)" \
        || not_ok "d442s-check.sh baseline $path dry run: $out"
    ue="ue-drone.yaml"; [ "$path" = p2 ] && ue="ue-drone-slow.yaml"
    staged="$(ls "$work"/d442s/d442s/baseline-"$path"/*/ue-n2ho.yaml)"
    case "$out" in *"UE $ue"*) ;; *) not_ok "d442s baseline $path staged the wrong UE: $out" ;; esac
    cmp -s "$staged" "$repo/config/demo-d442s/$ue" \
        || not_ok "d442s baseline $path: the staged ue-n2ho.yaml is not config/demo-d442s/$ue"
done
ok "d442s-check.sh baseline p1|p2: stages ue-drone.yaml or ue-drone-slow.yaml as ue-n2ho.yaml (dry run)"
for args in "" "baseline" "baseline p3" "hints p1"; do
    rc=0
    # shellcheck disable=SC2086
    D442S_DRY_RUN=1 DEMO_ARTEFACTS="$work/d442s" "$here/d442s-check.sh" $args >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq 2 ] || not_ok "d442s-check.sh '$args' exited $rc, expected the usage error 2"
done
ok "d442s-check.sh: no arm, no path, an unknown path or arm is a usage error (exit 2)"
# The D442S arms (S3): each stages its configs and names its senf mode and scorer
# arm. key_set and key_drop edit inside one demo key, so D442A's lines stay.
d442s() {
    D442S_DRY_RUN=1 DEMO_SEED=17 DEMO_ARTEFACTS="$work/d442s-arms" "$here/d442s-check.sh" "$@"
}
d442a_on='d442a-senf-tracking: enabled: true mode: honest'
# arm|what its dry run must say (grep -F)
while IFS='|' read -r args want; do
    # shellcheck disable=SC2086  # the arm's words
    out="$(d442s $args 2>&1)" || not_ok "d442s-check.sh $args dry run: $out"
    want="${want//@A@/$d442a_on}"
    case "$out" in *"$want"*) ;; *) not_ok "d442s-check.sh $args dry run lacks '$want': $out" ;; esac
done <<'ARMS'
main p1|gnb-west.yaml: demo: enabled: true @A@ d442s-sense-to-connect: enabled: true mode: act
main p1|UE ue.yaml, senf mode hints, gNB image nextgsim-gnb:d442s, scored as --arm main --path p1
main p2|UE ue-slow.yaml, senf mode hints, gNB image nextgsim-gnb:d442s, scored as --arm main --path p2
no-hints p1|senf mode no-hints, gNB image nextgsim-gnb:d442s, scored as --arm no-hints
observe p2|gnb-east.yaml: demo: enabled: true @A@ d442s-sense-to-connect: enabled: true mode: observe
runtime-switch p1|scored as --arm runtime-switch --path p1
truth-offset p2|scored as --arm truth-offset --path p2
consent-off p1|scored as --arm consent-off --path p1
senf-restart p2|scored as --arm senf-restart --path p2
off-all p1|gnb-west.yaml: demo: enabled: false @A@ d442s-sense-to-connect: enabled: true mode: act
off-all p1|senf mode off-kill
off-both p2|senf mode off,
mixed p1|senf mode hints, gNB image nextgsim-gnb:d442a, scored as --arm mixed
off-senf p1 key-absent|senf mode off, gNB image nextgsim-gnb:d442s, scored as --arm off-senf --path p1 --off-shape key-absent
off-senf p1 key-disabled|senf mode off-disabled,
off-senf p2 demo-disabled|senf mode off-kill,
off-gnb p1 demo-disabled|gnb-west.yaml: demo: enabled: false @A@ d442s-sense-to-connect: enabled: true mode: act
off-gnb p1 key-disabled|gnb-west.yaml: demo: enabled: true @A@ d442s-sense-to-connect: enabled: false mode: act
off-gnb p2 key-absent|scored as --arm off-gnb --path p2 --off-shape key-absent
ARMS
ok "d442s-check.sh: every D442S arm and off shape stages (dry run), D442A's key untouched"
for label in off-both-p2 off-gnb-p2-key-absent mixed-p1; do
    for f in "$work"/d442s-arms/d442s/"$label"/*/staged/config/demo-d442s/gnb-*.yaml; do
        grep -q '"@D442A_SEN2_NF_INSTANCE_ID@"' "$f" && grep -qx '    mode: honest' "$f" \
            && ! grep -qE '^  d442s-sense-to-connect:|^    mode: (act|observe)$' "$f" \
            || not_ok "d442s $label: $f still has the D442S key, or lost D442A's"
    done
done
ok "d442s-check.sh: key-absent drops the D442S key alone and keeps the id placeholder"
for args in "main" "main p3" "main p1 extra" "off-gnb p1" "off-gnb p1 nope" "off-all p1 key-absent"; do
    rc=0
    # shellcheck disable=SC2086  # the arm's words
    d442s $args >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq 2 ] || not_ok "d442s-check.sh '$args' exited $rc, expected the usage error 2"
done
ok "d442s-check.sh: a D442S arm without its path or shape, or with an extra word, is a usage error"
# A drifted config (a second D442S key) fails staging, never runs unedited.
mkdir -p "$work/d442s-drift/scripts/demo" "$work/d442s-drift/config"
cp "$here"/d442s-check.sh "$here"/d442s-arms.sh "$here"/d442s-gates.sh "$here"/lib.sh "$work/d442s-drift/scripts/demo/"
cp -R "$repo/config/demo-d442a" "$repo/config/demo-d442s" "$work/d442s-drift/config/"
printf '  d442s-sense-to-connect:\n    enabled: true\n    mode: act\n' >> "$work/d442s-drift/config/demo-d442s/gnb-west.yaml"
for arm in observe off-both; do
    if D442S_DRY_RUN=1 DEMO_SEED=17 DEMO_ARTEFACTS="$work/d442s-drift/out" \
        "$work/d442s-drift/scripts/demo/d442s-check.sh" "$arm" p1 >"$work/d442s-dry.out" 2>&1; then
        not_ok "d442s-check.sh $arm staged a config with two D442S keys"
    fi
    grep -qE 'gnb-west.yaml: (d442s-sense-to-connect\.mode|/\^  d442s-sense-to-connect:\$/) matches 2 line\(s\), expected 1' \
        "$work/d442s-dry.out" || not_ok "d442s drift ($arm): $(cat "$work/d442s-dry.out")"
done
ok "d442s-check.sh: a drifted config (two D442S keys) fails key_set and key_drop"
# consent-off reads gnb-west's id for the UE from its first Initial UE line, in
# either form nextgsim-gnb logs (#781: a UE set up through RRCSetupComplete gets
# only `Initial UE Message via ... (ue_id=<n>, ...)`). Each such format string in
# the gNB's source, filled in, must give its id, so a reworded line fails here.
eval "$(grep -E '^initial_ue_re=' "$here/d442s-arms.sh")"
[ -n "${initial_ue_re:-}" ] || not_ok "d442s-arms.sh defines no initial_ue_re"
ue_id_of() { sed -nE "s/.*${initial_ue_re}.*/\\2/p" "$1" | head -1; }
{
    echo 'gnb-west-1  | 2026-12-22T10:33:09.641270Z  INFO nextgsim_gnb::rrc::task: Initial UE Message via ASN.1 RRCSetupComplete path (ue_id=3, nas_len=23)'
    echo 'gnb-west-1  | 2026-12-22T10:33:09.641290Z  INFO nextgsim_gnb::ngap::task: Sending Initial UE Message: ue_id=3, ran_ue_ngap_id=1, amf_id=0, stream=1, len=76'
    echo 'gnb-west-1  | 2026-12-22T10:36:32.627181Z  INFO nextgsim_gnb::rrc::task: Initial UE Message via ASN.1 RRCSetupComplete path (ue_id=4, nas_len=23)'
} >"$work/initial-ue.log"
[ "$(ue_id_of "$work/initial-ue.log")" = 3 ] || not_ok "d442s-arms.sh: no ue_id 3 from the first RRCSetupComplete Initial UE line"
grep -v 'Initial UE Message via' "$work/initial-ue.log" >"$work/initial-ue-ngap.log"
[ -z "$(ue_id_of "$work/initial-ue-ngap.log")" ] || not_ok "d442s-arms.sh read a ue_id from the ngap task's Sending Initial UE Message"
mkdir -p "$work/initial-ue-src"
n_fmt="$(python3 -I - "$repo/nextgsim-gnb/src" "$work/initial-ue-src" <<'PY'
import pathlib, re, sys
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
fmts = sorted({m for f in src.rglob("*.rs") for m in re.findall(r'"([^"]*Initial UE[^"]*\(ue_id=\{\}[^"]*)"', f.read_text())})
for i, fmt in enumerate(fmts):
    (out / f"src-{i}.log").write_text(f"gnb-west-1  | INFO nextgsim_gnb::rrc::task: {fmt.replace('{}', '7')}\n")
print(len(fmts))
PY
)" || not_ok "the Initial UE format strings in nextgsim-gnb's source"
[ "${n_fmt:-0}" -ge 2 ] || not_ok "nextgsim-gnb's source has ${n_fmt:-0} Initial UE line(s) with a (ue_id=, expected the RRCSetupComplete and raw-NAS ones"
for f in "$work"/initial-ue-src/src-*.log; do
    [ "$(ue_id_of "$f")" = 7 ] || not_ok "d442s-arms.sh reads no ue_id from: $(cat "$f")"
done
old_re='(forwarding to NGAP as Initial UE) \(ue_id=([0-9]+)\)'
[ -z "$(initial_ue_re="$old_re" ue_id_of "$work/initial-ue.log")" ] \
    || not_ok "control: the raw-NAS-only expression read the RRCSetupComplete line"
ok "d442s-arms.sh: consent-off's UE id from the first Initial UE line, either form (${n_fmt:-0} in nextgsim-gnb's source)"
# senf-restart holds the drone's hover D442S_SENF_HOLD_S (40) longer: its staged
# ue.yaml differs from the path's committed UE in start_after_secs alone, and
# another arm's does not differ at all; the relocation's wait (D442S_RUN_S, 80
# or 100) grows by the hold.
for path_ue in p1:ue.yaml:120 p2:ue-slow.yaml:140; do
    IFS=: read -r p ue run <<<"$path_ue"
    out="$(d442s senf-restart "$p" 2>&1)" || not_ok "d442s-check.sh senf-restart $p dry run: $out"
    case "$out" in *"senf-restart: hover 70 s (held 40 s for senfd's second life), relocation awaited $run s from the UE's start, senf restarted 15 s after its first confirmed track"*) ;;
        *) not_ok "senf-restart $p: no 70 s hover or $run s run in: $out" ;; esac
    runs=("$work"/d442s-arms/d442s/senf-restart-"$p"/*/staged/config/demo-d442s/ue.yaml)
    staged="${runs[${#runs[@]}-1]}"
    d="$( { diff "$repo/config/demo-d442s/$ue" "$staged" || true; } | grep -E '^[<>]' | tr '\n' '|')"
    [ "$d" = "<   start_after_secs: 30|>   start_after_secs: 70|" ] || not_ok "senf-restart $p: staged ue.yaml differs by: $d"
done
out="$(D442S_SENF_HOLD_S=12 d442s senf-restart p1 2>&1)" || not_ok "senf-restart p1 with D442S_SENF_HOLD_S=12: $out"
case "$out" in *"hover 42 s (held 12 s"*) ;; *) not_ok "D442S_SENF_HOLD_S=12 not staged: $out" ;; esac
runs=("$work"/d442s-arms/d442s/main-p1/*/staged/config/demo-d442s/ue.yaml)
staged="${runs[${#runs[@]}-1]}"
cmp -s "$repo/config/demo-d442s/ue.yaml" "$staged" || not_ok "main p1 staged a changed ue.yaml"
for v in D442S_SENF_HOLD_S=4x D442S_SENF_RUN_ON_S=-1; do
    rc=0; (export "${v?}"; d442s senf-restart p1) >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq 2 ] || not_ok "$v exited $rc, expected the usage error 2"
done
ok "d442s-check.sh senf-restart: the hover held D442S_SENF_HOLD_S (40) longer, start_after_secs alone; other arms unchanged"
# senf-restart's run-on covers the scorer's truth association (#797): life 1
# needs TRUTH_ASSOCIATION_M matched S-P epochs (d442a_score.py, at the AF's
# 1 s period) between its confirmation and the restart, plus 2 s of slack.
covers() { [ "$1" -ge $(( $2 + 2 )) ]; }
assoc_m="$(sed -nE 's/^TRUTH_ASSOCIATION_M = ([0-9]+)$/\1/p' "$here/d442a_score.py")"
run_on="$(sed -nE 's/^D442S_SENF_RUN_ON_S_DEFAULT=([0-9]+)$/\1/p' "$here/d442s-gates.sh")"
[ -n "$assoc_m" ] && [ -n "$run_on" ] || not_ok "no TRUTH_ASSOCIATION_M in d442a_score.py ('$assoc_m') or D442S_SENF_RUN_ON_S_DEFAULT in d442s-gates.sh ('$run_on')"
covers "$run_on" "$assoc_m" || not_ok "D442S_SENF_RUN_ON_S_DEFAULT $run_on < TRUTH_ASSOCIATION_M $assoc_m + 2: life 1 cannot associate its track"
! covers $(( assoc_m + 1 )) "$assoc_m" || not_ok "control: a run-on of TRUTH_ASSOCIATION_M + 1 passed"
ok "d442s-gates.sh: senf-restart's run-on ($run_on s) >= TRUTH_ASSOCIATION_M ($assoc_m) + 2 (control: M + 1 fails)"

# senf-restart's event gates (d442s-gates.sh) on real lines of a k8s run
# (2026-12-22, kubectl --timestamps, the gNB's ANSI colours) and their compose
# form: every gate met, then each event taken away must be named, alone.
# shellcheck source=scripts/demo/d442s-gates.sh
. "$here/d442s-gates.sh"
g="$work/gates"
mkdir -p "$g"
esc="$(printf '\033')"
gates_fixture() {   # DIR FORM: kubectl or compose
    local dir="$1" pre_senf="" pre_west="" pre_af=""
    mkdir -p "$dir"
    if [ "$2" = compose ]; then pre_senf='senf-1  | ' pre_west='gnb-west-1  | ' pre_af='af-1  | '; fi
    {
        echo "${pre_senf}2026-12-22T16:02:51.240855562Z [2026-12-22T16:02:51.240Z INFO  nextgcore_senfd] SENF started with no track state mode=Honest origin=set"
        echo "${pre_senf}2026-12-22T16:05:52.742191378Z [2026-12-22T16:05:52.742Z INFO  nextgcore_senfd::tracking] track obj=1 confirmed (seneId west)"
        echo "${pre_senf}2026-12-22T16:06:39.321088979Z [2026-12-22T16:06:39.321Z INFO  nextgcore_senfd] SENF started with no track state mode=Honest origin=set"
        echo "${pre_senf}2026-12-22T16:06:54.622Z [2026-12-22T16:06:54.622Z INFO  nextgcore_senfd::tracking] track obj=1 confirmed (seneId west)"
    } >"$dir/senf.log"
    {
        echo "${pre_west}2026-12-22T16:03:24.233836164Z ${esc}[2m2026-12-22T16:03:24.233798Z${esc}[0m ${esc}[33m WARN${esc}[0m ${esc}[2mnextgsim_gnb::sene${esc}[0m${esc}[2m:${esc}[0m SEN2 setup failed sene=west: the NRF refused the access token request"
        echo "${pre_west}2026-12-22T16:05:46.184880632Z ${esc}[2m2026-12-22T16:05:46.184778Z${esc}[0m ${esc}[32m INFO${esc}[0m ${esc}[2mnextgsim_gnb::sene${esc}[0m${esc}[2m:${esc}[0m SEN2 setup sene=west state=IDLE period_ms=1000"
        echo "${pre_west}2026-12-22T16:06:51.184357918Z ${esc}[2m2026-12-22T16:06:51.184329Z${esc}[0m ${esc}[32m INFO${esc}[0m ${esc}[2mnextgsim_gnb::sene${esc}[0m${esc}[2m:${esc}[0m SEN2 setup sene=west state=IDLE period_ms=1000"
    } >"$dir/gnb-west.log"
    {
        echo "${pre_af}2026-12-22T16:05:51.707471573Z AF: SUBSCRIBED sub=72f5f74f154bde80 mode=periodic"
        echo "${pre_af}2026-12-22T16:05:51.714275398Z AF: SUBSCRIBED sub=1d130b1a0310675b mode=event"
        echo "${pre_af}2026-12-22T16:06:53.190886071Z AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND sub=72f5f74f154bde80 attempt=1/3"
        echo "${pre_af}2026-12-22T16:06:53.197975664Z AF: SUBSCRIBED sub=ff24a531bb265431 mode=periodic"
    } >"$dir/af.log"
}
gate2() { d442s_gate2_missing "$1/senf.log" "$1/gnb-west.log" "$1/af.log" "${2:-1}"; }
# gate_names DIR [BEFORE]: the missing events, as a short word each.
gate_names() {
    gate2 "$@" | sed -E "s/^senfd's second start.*/start2/; s/^senfd's second-life.*/confirm2/; s/^gnb-west's.*/west/; s/^the AF's.*/af/" | tr '\n' ' '
}
for form in kubectl compose; do
    gates_fixture "$g/$form" "$form"
    [ -z "$(d442s_gate1_missing "$g/$form/senf.log")" ] || not_ok "gates ($form): gate 1 not met on a confirmed first-life track"
    [ -z "$(gate_names "$g/$form")" ] || not_ok "gates ($form): gate 2 not met on the full run: $(gate2 "$g/$form")"
    # One event taken away at a time: only it is named.
    c="$g/$form-no-start2"; gates_fixture "$c" "$form"; sed -i.bak '3d' "$c/senf.log"
    [ "$(gate_names "$c")" = "start2 confirm2 " ] || not_ok "gates ($form): no second start gave: $(gate_names "$c")"
    c="$g/$form-no-confirm2"; gates_fixture "$c" "$form"; sed -i.bak '4d' "$c/senf.log"
    [ "$(gate_names "$c")" = "confirm2 " ] || not_ok "gates ($form): a first-life confirmation counted for life 2: $(gate_names "$c")"
    c="$g/$form-no-west2"; gates_fixture "$c" "$form"; sed -i.bak '3d' "$c/gnb-west.log"
    [ "$(gate_names "$c")" = "west " ] || not_ok "gates ($form): one setup counted as the second: $(gate_names "$c")"
    c="$g/$form-east"; gates_fixture "$c" "$form"; sed -i.bak '3s/sene=west/sene=east/' "$c/gnb-west.log"
    [ "$(gate_names "$c")" = "west " ] || not_ok "gates ($form): sene=east counted as gnb-west's setup: $(gate_names "$c")"
    c="$g/$form-no-resub"; gates_fixture "$c" "$form"; sed -i.bak '4d' "$c/af.log"
    [ "$(gate_names "$c")" = "af " ] || not_ok "gates ($form): the AF's first subscriptions counted as its re-subscription: $(gate_names "$c")"
    c="$g/$form-resub-only"; gates_fixture "$c" "$form"; sed -i.bak '3d' "$c/af.log"
    [ "$(gate_names "$c")" = "af " ] || not_ok "gates ($form): a SUBSCRIBED with no RESUBSCRIBING before counted: $(gate_names "$c")"
    c="$g/$form-life1"; gates_fixture "$c" "$form"; sed -i.bak '2,$d' "$c/senf.log"
    [ -n "$(d442s_gate1_missing "$c/senf.log")" ] || not_ok "gates ($form): gate 1 met with no confirmed track"
done
[ "$(gate_names "$g/kubectl" 2)" = "west " ] || not_ok "gates: two setups before the restart, two after, counted as a new one"
[ "$(gate_names "$g/absent")" = "start2 confirm2 west af " ] || not_ok "gates: no logs at all gave: $(gate_names "$g/absent")"
case "$(d442s_gate1_missing "$g/absent/senf.log")" in "senfd's first-life track confirmation"*) ;; *) not_ok "gates: gate 1 on no log" ;; esac
# The gNB's own format string, filled in, is what gate 2 counts.
fmt="$(sed -nE 's/^ *"(SEN2 setup sene=\{\} state=\{\}[^"]*)",?$/\1/p' "$repo/nextgsim-gnb/src/sene/mod.rs" | head -1)"
[ -n "$fmt" ] || not_ok "nextgsim-gnb/src/sene/mod.rs has no \"SEN2 setup sene={} state={}\" format string"
line="$(printf '%s\n' "$fmt" | sed 's/{}/west/; s/{}/IDLE/; s/{}/1000/')"
[ "$(printf '%s\n' "$line" | grep -cE "$D442S_GATE_WEST_SETUP_RE")" = 1 ] || not_ok "gate 2 does not count the gNB's own line: $line"
ok "d442s-gates.sh: senf-restart's gates on real k8s and compose lines; each missing event named alone (gnb-west's format from its source)"
# senf-restart's run against a fake docker whose logs follow the restart: senf
# restarted only once its first life confirmed a track, the drone's motion
# waited for after gate 2; a gate not met is a failed run (1) naming each
# missing event, a failed `compose restart` a harness error (3). FAKE_LIFE2
# lists what the logs hold after the restart: start2 confirm2 west af, and
# motion (the UE's from its second read after the restart, as when the hover
# ends after gate 2) or early-motion (from its first); FAKE_MOTION, the UE's
# motion with no restart (the other arms).
# The run is a copy of the scripts and configs, so the scorer's imports leave no
# __pycache__ in the tree (python3 -I ignores PYTHONDONTWRITEBYTECODE).
mkdir -p "$work/fakebin-d442s" "$work/core-d442s/docker/rust" "$work/tree-d442s/scripts/demo" "$work/tree-d442s/config"
for f in n2ho d442a d442s; do : > "$work/core-d442s/docker/rust/docker-compose.demo-$f.yml"; done
cp "$here"/*.sh "$here"/*.py "$here"/*.compose.yml "$work/tree-d442s/scripts/demo/"
cp -R "$repo/config/demo-d442a" "$repo/config/demo-d442s" "$work/tree-d442s/config/"
cat > "$work/fakebin-d442s/docker" <<'FAKE'
#!/bin/sh
echo "$*" >> "$FAKE_DOCKER_LOG"
case "$*" in
    *" config --format json"*) echo '{"services":{"amf":{"image":"a"}}}'; exit 0 ;;
    *" config --services"*) printf '%s\n' nrf amf senf af gnb-west gnb-east ue; exit 0 ;;
    *" restart senf"*) : > "$FAKE_STATE/restarted"; exit "${FAKE_RESTART_RC:-0}" ;;
    *" logs "*) ;;
    *) exit 0 ;;
esac
for svc; do :; done
after=0; [ -e "$FAKE_STATE/restarted" ] && after=1
has() { [ "$after" = 1 ] && case " $FAKE_LIFE2 " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
p="$svc-1  | 2026-12-22T16:06:00.000000Z INFO"
case "$svc" in
    senf)
        echo "$p nextgcore_senfd] SENF started with no track state mode=Honest origin=set"
        [ -n "${FAKE_NO_CONFIRM1:-}" ] || echo "$p nextgcore_senfd::tracking] track obj=1 confirmed (seneId west)"
        if has start2; then echo "$p nextgcore_senfd] SENF started with no track state mode=Honest origin=set"; fi
        if has confirm2; then echo "$p nextgcore_senfd::tracking] track obj=1 confirmed (seneId west)"; fi ;;
    gnb-west)
        echo "$p nextgsim_gnb::sene: SEN2 setup sene=west state=IDLE period_ms=1000"
        if has west; then echo "$p nextgsim_gnb::sene: SEN2 setup sene=west state=IDLE period_ms=1000"; fi ;;
    gnb-east) echo "$p nextgsim_gnb::sene: SEN2 setup sene=east state=IDLE period_ms=1000" ;;
    af)
        echo "af-1  | AF: SUBSCRIBED sub=72f5f74f154bde80 mode=periodic"
        echo "af-1  | AF: SUBSCRIBED sub=1d130b1a0310675b mode=event"
        if has af; then
            echo "af-1  | AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND sub=72f5f74f154bde80 attempt=1/3"
            echo "af-1  | AF: SUBSCRIBED sub=ff24a531bb265431 mode=periodic"
        fi ;;
    ue)
        echo "$p nextgsim_ue: [nas] UE imsi-001010000000001 is now ACTIVE"
        n=0
        if [ "$after" = 1 ]; then n=$(( $(cat "$FAKE_STATE/ue-reads" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$FAKE_STATE/ue-reads"; fi
        if [ -n "${FAKE_MOTION:-}" ] || has early-motion || { has motion && [ "$n" -ge 2 ]; }; then
            echo "$p nextgsim_ue::rls::task: Simulated motion started: route from (0, 0, 30) at 73.0 s after start-up"
        fi ;;
    amf) if has motion; then echo "$p UE 1 relocated to target gNB"; fi ;;
esac
exit 0
FAKE
chmod +x "$work/fakebin-d442s/docker"
# d442s_fake NAME [VAR=VALUE...]: one senf-restart p1 run; its rc in $rc, its
# output in $work/fake-NAME.out, the fake's calls in $work/fake-NAME.docker.
# d442s_fake_arm NAME ARM [VAR=VALUE...]: the same for another arm.
d442s_fake() {
    local name="$1"
    shift
    d442s_fake_arm "$name" senf-restart "$@"
}
d442s_fake_arm() {
    local name="$1" arm="$2"
    shift 2
    rm -rf "$work/fake-$name.state"; mkdir -p "$work/fake-$name.state"
    : > "$work/fake-$name.docker"
    rc=0
    env PATH="$work/fakebin-d442s:$PATH" FAKE_DOCKER_LOG="$work/fake-$name.docker" FAKE_STATE="$work/fake-$name.state" \
        NEXTGCORE_DIR="$work/core-d442s" NR_CLI=/bin/sh DEMO_SEED=17 DEMO_ARTEFACTS="$work/fake-$name" \
        D442S_SETTLE_S=0 D442S_SENF_HOLD_S=3 D442S_GATE1_S=2 D442S_SENF_RUN_ON_S=1 "$@" \
        "$work/tree-d442s/scripts/demo/d442s-check.sh" "$arm" p1 >"$work/fake-$name.out" 2>&1 || rc=$?
}
d442s_fake met FAKE_LIFE2="start2 confirm2 west af motion"
grep -q "second life ready" "$work/fake-met.out" || not_ok "senf-restart, every gate met (rc $rc): $(cat "$work/fake-met.out")"
# The restart follows gate 1's read of senf's log, the run-on (run.json: at
# least D442S_SENF_RUN_ON_S after gate 1) and the count of gnb-west's setups;
# the motion wait follows gate 2's reads of all three logs.
seq_of() { sed -nE 's/.* (logs --no-color [a-z-]+|restart senf)$/\1/p' "$1" | tr '\n' '|'; }
case "$(seq_of "$work/fake-met.docker")" in
    *"|logs --no-color senf|logs --no-color gnb-west|restart senf|logs --no-color senf|logs --no-color gnb-west|logs --no-color af|logs --no-color ue|logs --no-color ue|logs --no-color amf|"*) ;;
    *) not_ok "senf-restart's reads and restart out of order: $(seq_of "$work/fake-met.docker")" ;;
esac
run_json="$(ls "$work"/fake-met/d442s/senf-restart-p1/*/run.json)"
python3 -I - "$run_json" <<'PY' || not_ok "senf-restart run.json: $(cat "$run_json")"
import json, sys
f = json.load(open(sys.argv[1]))
assert f["hold_s"] == 3 and f["run_on_s"] == 1, f
assert f["ue_up_ms"] <= f["gate1_ms"] and f["gate1_ms"] + 1000 <= f["restart_ms"] <= f["gate2_ms"], f
PY
grep -qx '  start_after_secs: 33' "$(dirname "$run_json")/config/ue.yaml" || not_ok "senf-restart ran a UE without the held hover (33 s)"
d442s_fake nores FAKE_LIFE2="start2 west motion"
[ "$rc" -eq 1 ] || not_ok "senf-restart, no confirmation nor AF re-subscription in life 2: exit $rc, expected 1: $(cat "$work/fake-nores.out")"
m="$(grep 'DEMO CHECK FAILED' "$work/fake-nores.out")"
case "$m" in *"not ready within 3s of the restart; missing: senfd's second-life track confirmation "*"; the AF's re-subscription"*) ;;
    *) not_ok "senf-restart gate 2's message: $m" ;; esac
case "$m" in *"senfd's second start"*|*"gnb-west's SEN2"*) not_ok "senf-restart gate 2 named an event it saw: $m" ;; esac
d442s_fake early FAKE_LIFE2="start2 confirm2 west af early-motion"
[ "$rc" -eq 1 ] && grep -q "the drone moved before senfd's second life was ready" "$work/fake-early.out" \
    || not_ok "senf-restart, the drone moving before gate 2: exit $rc: $(cat "$work/fake-early.out")"
d442s_fake norestart FAKE_LIFE2="start2 confirm2 west af motion" FAKE_RESTART_RC=1
[ "$rc" -eq 3 ] && grep -q "docker compose restart senf failed" "$work/fake-norestart.out" \
    || not_ok "senf-restart, a failed compose restart: exit $rc, expected 3: $(cat "$work/fake-norestart.out")"
d442s_fake noconfirm FAKE_LIFE2="start2 confirm2 west af motion" FAKE_NO_CONFIRM1=1
[ "$rc" -eq 1 ] && grep -q "not restarted, nothing confirmed within 2s" "$work/fake-noconfirm.out" \
    && ! grep -q ' restart senf' "$work/fake-noconfirm.docker" \
    || not_ok "senf-restart, no first-life track: exit $rc, or senf restarted: $(cat "$work/fake-noconfirm.out")"
ok "d442s-check.sh senf-restart (fake docker): restarted D442S_SENF_RUN_ON_S after gate 1, motion after gate 2; a gate not met fails (1) by name, a failed restart is 3"
# consent-off with no UE id to revoke (gnb-west logged no Initial UE line, and
# D442S_CONSENT_UE is unset): the run cannot be scored, a harness error (3),
# and nr-cli is never asked to revoke anything.
d442s_fake_arm noue consent-off FAKE_LIFE2="" FAKE_MOTION=1
[ "$rc" -eq 3 ] && grep -q "no Initial UE line to read the UE id from" "$work/fake-noue.out" \
    && [ -z "$(find "$work/fake-noue" -name consent-off.txt)" ] \
    && ! grep -q 'isac-consent' "$work/fake-noue.docker" \
    || not_ok "consent-off, no Initial UE line: exit $rc, expected 3: $(cat "$work/fake-noue.out")"
ok "d442s-check.sh consent-off (fake docker): no Initial UE line for the UE id is a harness error (3)"

# --- D441D (#467): the episode scorer and the check's dry run ------------------
python3 -I "$here/test_d441d_score.py" >"$work/d441d-score.out" 2>&1 \
    && ok "d441d_score.py: every outcome and every missing link (test_d441d_score.py)" \
    || { cat "$work/d441d-score.out" >&2; not_ok "test_d441d_score.py"; }
for arm in a3 lsq onnx off invalid conflict runtime-switch; do
    D441D_DRY_RUN=1 NEXTGCORE_DIR="$work" DEMO_ARTEFACTS="$work/d441d" "$here/d441d-check.sh" "$arm" \
        >"$work/d441d-dry.out" 2>&1 || { cat "$work/d441d-dry.out" >&2; not_ok "d441d-check.sh $arm dry run"; }
done
# R14 MINOR 6: a pass bar outside 1..K is refused before anything runs.
for bad in 0 25 x; do
    rc=0; D441D_MIN_CHAINS="$bad" D441D_DRY_RUN=1 NEXTGCORE_DIR="$work" DEMO_ARTEFACTS="$work/d441d-mc" \
        "$here/d441d-check.sh" lsq >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq 2 ] || not_ok "D441D_MIN_CHAINS=$bad was accepted (rc $rc)"
done
D441D_DRY_RUN=1 NEXTGCORE_DIR="$work" DEMO_ARTEFACTS="$work/d441d-mc" D441D_SEEDS="1 2 3" "$here/d441d-check.sh" lsq \
    | grep -q 'pass needs 3 chained with lead lower bound > 250 ms' && ok "d441d-check.sh: D441D_MIN_CHAINS outside 1..K is refused; lsq at K=3 needs 3/3" \
    || not_ok "the K=3 lsq bar is not 3"
grep -qx '  seed: 24' "$work/d441d/d441d/lsq/seed-24/config/gnb-n2ho-target.yaml" \
    && grep -qx '    mode: a3' "$work/d441d/d441d/a3/seed-1/config/gnb.yaml" \
    && ok "d441d-check.sh: every arm stages (dry run), seeds 1-24 on both gNBs" \
    || not_ok "d441d staging"
# A config that drifted from the harness's expectations fails, never runs unseeded.
mkdir -p "$work/d441d-drift/scripts/demo" "$work/d441d-drift/config"
cp "$here"/d441d-check.sh "$here"/lib.sh "$work/d441d-drift/scripts/demo/"
cp -r "$repo/config/demo-predictive-ho" "$work/d441d-drift/config/"
# A newline in a replacement is backslash-newline: `\n` there is GNU-only (#654).
demo_sed_i 's/^  seed: 1$/&\
  seed: 2/' "$work/d441d-drift/config/demo-predictive-ho/gnb-east.yaml"
if D441D_DRY_RUN=1 NEXTGCORE_DIR="$work" DEMO_ARTEFACTS="$work/d441d-drift/out" \
    "$work/d441d-drift/scripts/demo/d441d-check.sh" lsq >"$work/d441d-dry.out" 2>&1; then
    not_ok "a config with two seed lines staged"
fi
grep -q 'matches 2 line(s), expected 1' "$work/d441d-dry.out" \
    && ok "d441d-check.sh: a drifted config fails staging" || not_ok "drift: $(cat "$work/d441d-dry.out")"
# Staging that changes more than the arm's keys fails the dry run's diff check.
cp "$repo/config/demo-predictive-ho/gnb-east.yaml" "$work/d441d-drift/config/demo-predictive-ho/"
# shellcheck disable=SC2016  # the planted line is shell text for the copied script
demo_sed_i 's|^    # The staged mode and seed are what the gNBs read.*|    printf "tac: 2\\n" >> "$dir/config/gnb.yaml"|' \
    "$work/d441d-drift/scripts/demo/d441d-check.sh"
grep -q '"tac: 2' "$work/d441d-drift/scripts/demo/d441d-check.sh" || not_ok "the planted staging change did not land"
if D441D_DRY_RUN=1 NEXTGCORE_DIR="$work" DEMO_ARTEFACTS="$work/d441d-drift/out2" \
    "$work/d441d-drift/scripts/demo/d441d-check.sh" lsq >"$work/d441d-dry.out" 2>&1; then
    not_ok "staging with an extra change passed the dry run"
fi
grep -q "changed beyond the arm's keys" "$work/d441d-dry.out" \
    && ok "d441d-check.sh: staging that changes more than the arm's keys fails the dry run" \
    || not_ok "extra change: $(cat "$work/d441d-dry.out")"

# A TERM mid-episode tears the stack down (`compose down`), against a fake docker.
mkdir -p "$work/fakebin"
cat > "$work/fakebin/docker" <<'FAKE'
#!/bin/sh
echo "$*" >> "$FAKE_DOCKER_LOG"
case "$*" in
    *" config --format json"*) echo '{"services":{"amf":{"image":"a"}}}' ;;
esac
exit 0
FAKE
chmod +x "$work/fakebin/docker"
: > "$work/fake-docker.log"
mkdir -p "$work/core/docker/rust"
: > "$work/core/docker/rust/docker-compose.demo-n2ho.yml"
PATH="$work/fakebin:$PATH" FAKE_DOCKER_LOG="$work/fake-docker.log" NEXTGCORE_DIR="$work/core" \
    DEMO_ARTEFACTS="$work/d441d-term" D441D_SEEDS=1 "$here/d441d-check.sh" a3 >"$work/d441d-term.out" 2>&1 &
cpid=$!
for _ in $(seq 1 100); do grep -q ' up -d' "$work/fake-docker.log" && break; sleep 0.1; done
grep -q ' up -d' "$work/fake-docker.log" || not_ok "the fake stack never came up: $(cat "$work/d441d-term.out")"
kill -TERM "$cpid"
rc=0; wait "$cpid" || rc=$?
[ "$rc" -eq 143 ] && grep -q ' down -v --remove-orphans' "$work/fake-docker.log" \
    && ok "d441d-check.sh: a TERM mid-episode takes the stack down (exit 143)" \
    || not_ok "TERM rc=$rc: $(cat "$work/fake-docker.log")"

# The two gNBs must run the same shadowing field (#534 review m4, nextgsim#467
# plan §7 case 6): the replica reads east's level from west's copy of it. A
# fake docker plays one a3 episode from canned logs; each gNB's shadowing line
# carries the seed it read from its own staged config, and FAKE_EAST_SEED makes
# gnb-east log another one (a stale image, or a config it did not read). The
# check must fail on the mismatch by name, and pass it when the seeds agree
# (the seed then reaches the scorer). For another arm's episode, FAKE_BANNER
# is what gnb-west's banner lists, and FAKE_WEST_LINES and FAKE_EAST_LINES are
# files of further lines for that gNB's log (the onnx cases below).
mkdir -p "$work/fakebin-shadow"
cat > "$work/fakebin-shadow/docker" <<'FAKE'
#!/bin/sh
echo "$*" >> "$FAKE_DOCKER_LOG"
case "$*" in
    *" config --format json"*) echo '{"services":{"amf":{"image":"a"}}}'; exit 0 ;;
    *" logs "*) ;;
    *) exit 0 ;;
esac
for svc; do :; done   # the last argument (POSIX; "${*##* }" is dash-only)
seed_of() { sed -n 's/^  seed: \([0-9][0-9]*\)$/\1/p' "$NEXTGSIM_DIR/config/$1"; }
t="2026-12-08T10:00:00.000000000Z"
shadow() { echo "$1-1  | $t INFO RLS: seeded log-normal shadowing on: sigma=4 dB seed=$2 decorrelation=20 m (non-normative simulator model)"; }
extra() { [ -z "$2" ] || while IFS= read -r l; do printf '%s\n' "$1-1  | $t $l"; done < "$2"; }
case "$svc" in
    gnb-west)
        echo "gnb-west-1  | $t INFO Received NG Setup Response"
        echo "gnb-west-1  | $t WARN DEMO MODE ACTIVE: ${FAKE_BANNER:-d441d-predictive-ho=a3}"
        shadow gnb-west "$(seed_of gnb.yaml)"
        extra gnb-west "${FAKE_WEST_LINES:-}" ;;
    gnb-east)
        echo "gnb-east-1  | $t INFO Received NG Setup Response"
        shadow gnb-east "${FAKE_EAST_SEED:-$(seed_of gnb-n2ho-target.yaml)}"
        extra gnb-east "${FAKE_EAST_LINES:-}" ;;
    ue)
        echo "ue-1  | $t INFO Received Registration Accept"
        echo "ue-1  | $t INFO PDU session 1 is now ACTIVE"
        echo "ue-1  | $t INFO Simulated motion started" ;;
    amf) echo "amf-1  | $t INFO HandoverNotify from association 2 (amf_ue_ngap_id=1, ran_ue_ngap_id=1)" ;;
esac
FAKE
chmod +x "$work/fakebin-shadow/docker"
shadow_run() { # EAST_SEED|"" OUT: one fake a3 episode on seed 3
    : > "$work/fake-docker-shadow.log"
    env ${1:+FAKE_EAST_SEED="$1"} PATH="$work/fakebin-shadow:$PATH" FAKE_DOCKER_LOG="$work/fake-docker-shadow.log" \
        NEXTGCORE_DIR="$work/core" DEMO_ARTEFACTS="$work/d441d-shadow" NR_CLI=/nonexistent \
        D441D_SEEDS=3 D441D_SETTLE_S=0 "$here/d441d-check.sh" a3 >"$2" 2>&1
}
if shadow_run 4 "$work/d441d-shadow.out"; then not_ok "mismatched shadowing seeds passed"; fi
grep -qF "DEMO CHECK FAILED: the gNBs' shadowing lines differ: west 'RLS: seeded log-normal shadowing on: sigma=4 dB seed=3 decorrelation=20 m ', east 'RLS: seeded log-normal shadowing on: sigma=4 dB seed=4 decorrelation=20 m '" \
    "$work/d441d-shadow.out" && ! grep -q 'outcome=' "$work/d441d-shadow.out" \
    && grep -q ' down -v --remove-orphans' "$work/fake-docker-shadow.log" \
    && ok "d441d-check.sh: mismatched shadowing seeds on the two gNBs fail the seed by name, before scoring" \
    || not_ok "shadowing mismatch: $(cat "$work/d441d-shadow.out")"
shadow_run "" "$work/d441d-shadow-ok.out" || true
! grep -q 'shadowing lines differ' "$work/d441d-shadow-ok.out" \
    && grep -q '^\[demo\] seed 3: outcome=' "$work/d441d-shadow-ok.out" \
    && ok "d441d-check.sh: agreeing shadowing seeds pass that check (the seed reaches the scorer)" \
    || not_ok "shadowing agree: $(cat "$work/d441d-shadow-ok.out")"
# The lead gate is D441D_A3_SLACK_MS (nextgsim#467 plan §5; PR 1 review M1):
# the table the check prints must carry the operator's slack, not the
# scorer's 250 ms default.
: > "$work/fake-docker-shadow.log"
env D441D_A3_SLACK_MS=400 PATH="$work/fakebin-shadow:$PATH" FAKE_DOCKER_LOG="$work/fake-docker-shadow.log" \
    NEXTGCORE_DIR="$work/core" DEMO_ARTEFACTS="$work/d441d-slack" NR_CLI=/nonexistent \
    D441D_SEEDS=3 D441D_SETTLE_S=0 "$here/d441d-check.sh" a3 >"$work/d441d-slack.out" 2>&1 || true
grep -qF '| lead lower bound > 400 ms |' "$work/d441d-slack.out" \
    && ok "d441d-check.sh: D441D_A3_SLACK_MS=400 is also the scorer's lead gate (the table reads > 400 ms)" \
    || not_ok "the lead gate did not follow D441D_A3_SLACK_MS: $(cat "$work/d441d-slack.out")"

# The onnx arm's model is the pinned one (nextgsim#628). The gNB checks the
# model against the manifest it finds beside it, so `NWDAF: model verified`
# alone is what any model with its own manifest gets; the check holds the
# line's sha256 to the committed manifest's. The pin here is the digest of the
# committed .onnx itself, not read the way the check reads it.
pin="$(python3 -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' \
    "$repo/tools/d440b-model/nwdaf-trajectory-cv.onnx")"
other=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855   # the sha256 of no bytes
onnx_dry() { # CHECK: the onnx dry run of that copy of the check, one seed
    D441D_DRY_RUN=1 NEXTGCORE_DIR="$work" DEMO_ARTEFACTS="$work/d441d-pin-out" D441D_SEEDS=1 "$1" onnx >"$work/d441d-dry.out" 2>&1
}
onnx_dry "$here/d441d-check.sh" \
    && grep -qxF "[demo] D441D onnx dry run: gnb-west and gnb-east must report the pinned model, sha256=$pin" "$work/d441d-dry.out" \
    && ok "d441d-check.sh onnx: the pin is the committed manifest's sha256, and that is the committed model's digest" \
    || not_ok "onnx pin: $(cat "$work/d441d-dry.out")"
# A re-pin is the manifest's edit alone; a manifest without a well-formed
# sha256 is refused before anything is staged.
mkdir -p "$work/d441d-pin/scripts/demo" "$work/d441d-pin/config" "$work/d441d-pin/tools"
cp "$here"/d441d-check.sh "$here"/lib.sh "$work/d441d-pin/scripts/demo/"
cp -r "$repo/config/demo-predictive-ho" "$work/d441d-pin/config/"
cp -r "$repo/tools/d440b-model" "$work/d441d-pin/tools/"
manifest="$work/d441d-pin/tools/d440b-model/nwdaf-trajectory-cv.manifest.json"
demo_sed_i "s/\"$pin\"/\"$other\"/" "$manifest"
onnx_dry "$work/d441d-pin/scripts/demo/d441d-check.sh" \
    && grep -qxF "[demo] D441D onnx dry run: gnb-west and gnb-east must report the pinned model, sha256=$other" "$work/d441d-dry.out" \
    || not_ok "the pin did not follow the manifest: $(cat "$work/d441d-dry.out")"
for bad in "${pin%????}" "$(printf '%s' "$pin" | tr 'abcdef' 'ABCDEF')" "sha256:$pin"; do
    demo_sed_i "s/\"sha256\": \"[^\"]*\"/\"sha256\": \"$bad\"/" "$manifest"
    grep -qF "\"sha256\": \"$bad\"" "$manifest" || not_ok "the planted sha256 '$bad' did not land"
    if onnx_dry "$work/d441d-pin/scripts/demo/d441d-check.sh"; then not_ok "a manifest with the sha256 '$bad' staged"; fi
    grep -qF "DEMO CHECK FAILED: tools/d440b-model/nwdaf-trajectory-cv.manifest.json: no sha256 of 64 lowercase hex digits to pin the model to (read '$bad')" \
        "$work/d441d-dry.out" || not_ok "manifest sha256 '$bad': $(cat "$work/d441d-dry.out")"
done
ok "d441d-check.sh onnx: the pin follows the manifest; a short, an uppercase or a prefixed sha256 there is refused"

# One onnx episode from the fake docker above. Its chain holds (the lines are
# test_d441d_score.py's), so gnb-west's model lines alone decide the arm: the
# pinned digest passes it, exit 0, and any other line fails the seed by name
# before it is scored. GITHUB_STEP_SUMMARY is emptied: a canned PASS table has
# no place in a job summary.
t0=1796724000000   # the fake's timestamp, 2026-12-08T10:00:00Z, in Unix ms
tick="INFO nextgsim_gnb::nwdaf::task: [demo:d441d-predictive-ho]"
printf '%s\n' \
    "$tick NWDAF: handover prediction ue=1 predictor=onnx target=32 conf=0.98 attempt=1/3" \
    'INFO nextgsim_gnb::rrc::task: RRC: NWDAF-recommended handover for UE 1 to cell 32 (confidence 0.98)' \
    'INFO nextgsim_gnb::ngap::task: Sent Handover Required: amf_ue_ngap_id=1, ran_ue_ngap_id=1' \
    "$tick A3 would trigger t=$((t0 + 2400))..$((t0 + 5000)) ue=1 target=32 serving=-80 dBm neighbour=-75 dBm (the UE's A3 on its 2.5 s cycle, at an unknown phase)" \
    "$tick lead time ue=1 target=32 predictive_t=$t0 a3_t=$((t0 + 2400))..$((t0 + 5000)) lead_ms=2400..5000" \
    > "$work/onnx-chain.log"
printf '%s\n' 'INFO nextgsim_gnb::ngap::task: Sent Handover Notify: amf_ue_ngap_id=1, ran_ue_ngap_id=1' > "$work/onnx-east.log"
: > "$work/ort.so"
# gnb-west's line as nextgsim-nwdaf logs it (VerifiedModel::summary), with
# SHA256 as its `sha256=<hex> ` field and GOLDEN as its `golden=ok ` field.
verified() { # SHA256 GOLDEN
    printf '%s\n' "INFO nextgsim_nwdaf: NWDAF: model verified id=nwdaf-trajectory-cv version=1.0.0 ${1}opset=13 inputs=[positions:float32[1, -1, 3]] outputs=[next_position:float32[1, 1, 3]] ${2}(3 vectors, tolerance 0.00001) path=/etc/nextgsim/models/nwdaf-trajectory-cv.onnx; trajectory predictions use the model"
}
good="$(verified "sha256=$pin " 'golden=ok ')"
# gnb-east's model lines in onnx_run: a healthy gnb-east verified the pinned model
# too. east_fails replaces them for one run.
east_model="$good"
onnx_run() { # [LINE...]: one fake onnx episode on seed 3; gnb-west logs each LINE, then the chain
    : > "$work/fake-docker-shadow.log"
    { [ $# -eq 0 ] || printf '%s\n' "$@"; cat "$work/onnx-chain.log"; } > "$work/onnx-west.log"
    { [ -z "$east_model" ] || printf '%s\n' "$east_model"; cat "$work/onnx-east.log"; } > "$work/onnx-east-run.log"
    env GITHUB_STEP_SUMMARY='' PATH="$work/fakebin-shadow:$PATH" FAKE_DOCKER_LOG="$work/fake-docker-shadow.log" \
        FAKE_BANNER='d440b-model-verify=verify,d441d-predictive-ho=onnx' \
        FAKE_WEST_LINES="$work/onnx-west.log" FAKE_EAST_LINES="$work/onnx-east-run.log" \
        NEXTGCORE_DIR="$work/core" DEMO_ARTEFACTS="$work/d441d-onnx" NR_CLI=/nonexistent D441D_ORT_LIB="$work/ort.so" \
        D441D_SEEDS=3 D441D_SETTLE_S=0 "$here/d441d-check.sh" onnx >"$work/d441d-onnx.out" 2>&1
}
onnx_fails() { # WHAT WANT [LINE...]: the seed fails with WANT, unscored, and the stack comes down
    local what="$1" want="$2" rc=0
    shift 2
    onnx_run "$@" || rc=$?
    [ "$rc" -eq 1 ] && grep -qF "DEMO CHECK FAILED: [gnb-west] $want" "$work/d441d-onnx.out" \
        && ! grep -q 'outcome=' "$work/d441d-onnx.out" && grep -q ' down -v --remove-orphans' "$work/fake-docker-shadow.log" \
        && ok "d441d-check.sh onnx: $what" || not_ok "onnx, $what (rc $rc): $(cat "$work/d441d-onnx.out")"
}
east_fails() { # WHAT WANT [LINE...]: gnb-west reports the pin and gnb-east logs the LINEs: the seed fails on gnb-east
    local what="$1" want="$2" rc=0
    shift 2
    east_model="$([ $# -eq 0 ] || printf '%s\n' "$@")"
    onnx_run "$good" || rc=$?
    east_model="$good"
    [ "$rc" -eq 1 ] && grep -qF "DEMO CHECK FAILED: [gnb-east] $want" "$work/d441d-onnx.out" \
        && grep -qxF "[demo] seed 3: gnb-west verified the pinned model (sha256=$pin, golden=ok, 1 line(s))" "$work/d441d-onnx.out" \
        && ! grep -q 'outcome=' "$work/d441d-onnx.out" && grep -q ' down -v --remove-orphans' "$work/fake-docker-shadow.log" \
        && ok "d441d-check.sh onnx: $what" || not_ok "onnx, $what (rc $rc): $(cat "$work/d441d-onnx.out")"
}
rc=0; onnx_run "$good" || rc=$?
[ "$rc" -eq 0 ] \
    && grep -qxF "[demo] seed 3: gnb-west verified the pinned model (sha256=$pin, golden=ok, 1 line(s))" "$work/d441d-onnx.out" \
    && grep -qxF "[demo] seed 3: gnb-east verified the pinned model (sha256=$pin, golden=ok, 1 line(s))" "$work/d441d-onnx.out" \
    && grep -qx '\[demo\] seed 3: outcome=predictive chain=ok' "$work/d441d-onnx.out" \
    && grep -qF '[demo] D441D onnx: 1 seed(s) scored, the arm passes' "$work/d441d-onnx.out" \
    && ok "d441d-check.sh onnx: the pinned model's digest passes the seed and the arm (exit 0)" \
    || not_ok "onnx, the pinned digest (rc $rc): $(cat "$work/d441d-onnx.out")"
onnx_fails "another model's digest fails the seed, naming the expected and the reported digest" \
    "the verified model is not the pinned one: expected sha256=$pin, reported sha256=$other" \
    "$(verified "sha256=$other " 'golden=ok ')"
onnx_fails "a digest that only starts with the pin fails the seed" \
    "the verified model is not the pinned one: expected sha256=$pin, reported sha256=${pin}0" \
    "$(verified "sha256=${pin}0 " 'golden=ok ')"
onnx_fails "a 'model verified' line without a sha256 fails the seed" \
    "'NWDAF: model verified' reports no sha256 (expected sha256=$pin): id=nwdaf-trajectory-cv version=1.0.0 opset=13 " \
    "$(verified '' 'golden=ok ')"
onnx_fails "the pinned digest without golden=ok fails the seed" \
    "'NWDAF: model verified' with the pinned sha256=$pin but no golden=ok after it: id=nwdaf-trajectory-cv " \
    "$(verified "sha256=$pin " '')"
onnx_fails "a second 'model verified' line with another digest fails the seed (a restarted gNB)" \
    "the verified model is not the pinned one: expected sha256=$pin, reported sha256=$other" \
    "$(verified "sha256=$pin " 'golden=ok ')" "$(verified "sha256=$other " 'golden=ok ')"
onnx_fails "another digest first and the pin second fails the seed: every line counts, not the last" \
    "the verified model is not the pinned one: expected sha256=$pin, reported sha256=$other" \
    "$(verified "sha256=$other " 'golden=ok ')" "$good"
onnx_fails "a second 'model verified' line without golden=ok fails the seed" \
    "'NWDAF: model verified' with the pinned sha256=$pin but no golden=ok after it: id=nwdaf-trajectory-cv " \
    "$(verified "sha256=$pin " 'golden=ok ')" "$(verified "sha256=$pin " '')"
onnx_fails "no 'model verified' line fails the seed, as before, and names the pin" \
    "onnx arm without 'NWDAF: model verified' (expected sha256=$pin)"
east_fails "gnb-east with another model's digest fails the seed, naming gnb-east and both digests" \
    "the verified model is not the pinned one: expected sha256=$pin, reported sha256=$other" \
    "$(verified "sha256=$other " 'golden=ok ')"
east_fails "gnb-east without a 'model verified' line fails the seed, naming gnb-east and the pin" \
    "onnx arm without 'NWDAF: model verified' (expected sha256=$pin)"

# --- the committed revert patches still apply --------------------------------
n=0
for p in "$here"/reverts/*.patch; do
    [ -e "$p" ] || continue
    git -C "$repo" apply --check "$p" || not_ok "$(basename "$p") no longer applies to this tree"
    n=$((n + 1))
done
[ "$n" -gt 0 ] && ok "every patch under reverts/ applies ($n)" || not_ok "no revert patch found"

# --- D443F's verdict on canned timelines, and its refusals (#476 P7) ---------
"$here/d443f-selftest.sh" > "$work/d443f-selftest.out" 2>&1 \
    || { cat "$work/d443f-selftest.out" >&2; not_ok "d443f-selftest.sh failed"; }
ok "d443f-selftest.sh: $(tail -1 "$work/d443f-selftest.out")"
# Refused before any docker call. The stderr is kept (stdout is dropped).
# shellcheck disable=SC2069
d443f() { "$here/d443f-check.sh" "$@" 2>&1 >/dev/null; }
for bad in "|bogus|usage:" "single-upf|sessions|runs under colocated-eas, not sessions" \
    "no-compute-feature|order-flip|needs D443F_REVERT_SMF_IMAGE" "bogus|colocated-eas|unknown D443F_REVERT 'bogus'"; do
    r="${bad%%|*}" rest="${bad#*|}"
    a="${rest%%|*}" want="${rest#*|}"
    if err="$(D443F_REVERT="$r" D443F_REVERT_SMF_IMAGE='' d443f "$a")"; then not_ok "d443f-check.sh $a (revert '$r') passed"; fi
    case "$err" in *"$want"*) ok "d443f-check.sh $a (revert '$r'): refused ($want)" ;; *) not_ok "d443f-check.sh $a (revert '$r'): $err" ;; esac
done
# A refusal is a usage error: exit 2, not demo_fail's 1 under set -e (#801).
rc=0; err="$("$here/d443f-reverts.sh" sideways 2>&1)" || rc=$?
case "$rc:$err" in 2:*"unknown revert arm 'sideways'"*) ok "d443f-reverts.sh: an unknown arm is refused, rc 2" ;; *) not_ok "d443f-reverts.sh sideways: rc $rc: $err" ;; esac

# --- D446B's verdict on canned evidence, and its refusals (#484) --------------
"$here/d446b-selftest.sh" > "$work/d446b-selftest.out" 2>&1 \
    || { cat "$work/d446b-selftest.out" >&2; not_ok "d446b-selftest.sh failed"; }
ok "d446b-selftest.sh: $(tail -1 "$work/d446b-selftest.out")"
# Refused before any docker call. The stderr is kept (stdout is dropped).
# shellcheck disable=SC2069
d446b() { "$here/d446b-check.sh" "$@" 2>&1 >/dev/null; }
for bad in "||bogus|usage:" "sideways||arbitrated|unknown D446B_REVERT 'sideways'" \
    "knob-off||off|runs under arbitrated, not off" "|/nonexistent|runtime-switch|needs nr-cli" \
    "|fast|arbitrated|D446B_RATE 'fast'"; do
    IFS='|' read -r r x a want <<< "$bad"
    rc=0
    case "$want" in
        *nr-cli*) err="$(D446B_REVERT="$r" NR_CLI="$x" d446b "$a")" || rc=$? ;;
        *D446B_RATE*) err="$(D446B_REVERT="$r" D446B_RATE="$x" d446b "$a")" || rc=$? ;;
        *) err="$(D446B_REVERT="$r" d446b "$a")" || rc=$? ;;
    esac
    case "$rc:$err" in 2:*"$want"*) ok "d446b-check.sh $a: refused, rc 2 ($want)" ;; *) not_ok "d446b-check.sh $a: rc $rc: $err" ;; esac
done
rc=0; err="$("$here/d446b-reverts.sh" sideways 2>&1)" || rc=$?
case "$rc:$err" in 2:*"unknown revert arm 'sideways'"*) ok "d446b-reverts.sh: an unknown arm is refused, rc 2" ;; *) not_ok "d446b-reverts.sh sideways: rc $rc: $err" ;; esac
# Refused before the patched build's docker run.
rc=0; err="$("$here/d446b-reverts.sh" --patched-run sideways 2>&1)" || rc=$?
case "$rc:$err" in 2:*"unknown patch arm 'sideways'"*) ok "d446b-reverts.sh --patched-run: an unknown arm is refused, rc 2" ;; *) not_ok "d446b-reverts.sh --patched-run sideways: rc $rc: $err" ;; esac
"$here/d446b-reverts.sh" --check > "$work/d446b-reverts-check.out" 2>&1 \
    || { cat "$work/d446b-reverts-check.out" >&2; not_ok "d446b-reverts.sh --check failed"; }
ok "d446b-reverts.sh --check: both patch arms apply"

# --- d440a-check.sh refuses a bad run before it touches docker (#462 PR 3c) ---
# Only the refusal on stderr is kept (stdout is dropped), hence the order.
# shellcheck disable=SC2069
d440a() { NR_CLI=/nonexistent "$here/d440a-check.sh" "$@" 2>&1 >/dev/null; }
for bad in "bogus 1|usage:" "onnx 1|usage:" "ct 999|is not a live seed" \
    "page-all 1 revert-amf|needs a predictor mode" "ct 1 sideways|unknown variant"; do
    args="${bad%%|*}"; want="${bad#*|}"
    # shellcheck disable=SC2086 # the arguments are meant to split
    if err="$(d440a $args)"; then not_ok "d440a-check.sh $args passed"; fi
    case "$err" in *"$want"*) ok "d440a-check.sh $args: refused ($want)" ;; *) not_ok "d440a-check.sh $args: $err" ;; esac
done
# Every live seed resolves to its clock; nr-cli is the first missing thing. The
# list is read first: in `for x in $(cmd)` a failing cmd is an empty list, not
# an error (#654).
live_seeds="$(python3 -c "import yaml,sys; print(' '.join(str(s['seed']) for s in yaml.safe_load(open(sys.argv[1]))['seeds']))" \
    "$repo/config/demo-ai-paging/d440a-live-seeds.yaml")" || not_ok "reading the d440a live seeds"
[ -n "$live_seeds" ] || not_ok "no d440a live seed"
for seed in $live_seeds; do
    err="$(d440a ct "$seed" || true)"
    case "$err" in *"no nr-cli at /nonexistent"*) ;; *) not_ok "d440a-check.sh ct $seed: $err" ;; esac
done
ok "d440a-check.sh: every live seed resolves to its release and page times"

# --- d442a (nextgsim#469 S3) ---------------------------------------------------
python3 -I "$here/test_d442a_score.py" >"$work/d442a-score.out" 2>&1 \
    && ok "d442a_score.py: the healthy story, every planted failure and each arm's signature (test_d442a_score.py)" \
    || { cat "$work/d442a-score.out" >&2; not_ok "test_d442a_score.py"; }
# A stand-in nextgcore with C7's senf.yaml shape (NextgCoreLab/nextgcore#2497):
# its demo block last, its mode on the one `    mode: honest` line.
mkdir -p "$work/d442a-core/docker/rust/configs/demo-d442a"
cat > "$work/d442a-core/docker/rust/configs/demo-d442a/senf.yaml" <<'YAML'
# senfd for demo d442a-senf-tracking (stand-in)
senf:
  sen2:
    sene_ids: [west, east]
    capture_path: /var/lib/nextgcore/sen2.jsonl
demo:
  enabled: true
  d442a-senf-tracking:
    enabled: true
    mode: honest
YAML
d442a() {
    D442A_DRY_RUN=1 DEMO_SEED=17 NEXTGCORE_DIR="$work/d442a-core" DEMO_ARTEFACTS="$work/d442a" \
        "$here/d442a-check.sh" "$@"
}
# arm|what its staged files must say (grep -F on the dry-run output)
while IFS='|' read -r args want; do
    # shellcheck disable=SC2086  # the arm's words
    out="$(d442a $args 2>&1)" || not_ok "d442a-check.sh $args dry run: $out"
    case "$out" in *"$want"*) ;; *) not_ok "d442a-check.sh $args dry run lacks '$want': $out" ;; esac
done <<'ARMS'
story|gnb-east.yaml:  sene_id: east  seed: 17  enabled: true  enabled: true  mode: honest
biased|scored as biased
overconfident|scored as overconfident
runtime-switch|scored as runtime-switch
per-sene|senf mode per-sene
static-selection|senf mode static-selection
hold|senf mode hold
one-of-one|senf mode one-of-one
no-assistance|scored as no-assistance
senf-restart|scored as senf-restart
east-restart|scored as east-restart
unlisted|sene_id: east-unlisted
switch|scored as switch
invalid|gnb-east.yaml:  sene_id: east  seed: 17  enabled: true  enabled: true  mode: bogus
off-gnb|gnb-west.yaml:  sene_id: west  seed: 17  enabled: false  enabled: true  mode: honest
off-senf|senf mode off, scored as off
off-both|gnb-east.yaml:  sene_id: east  seed: 17  enabled: false
off gnb demo-disabled|gnb-west.yaml:  sene_id: west  seed: 17  enabled: false  enabled: true
off gnb key-disabled|gnb-west.yaml:  sene_id: west  seed: 17  enabled: true  enabled: false
off gnb key-absent|gnb-west.yaml:  sene_id: west  seed: 17  enabled: true
off senf demo-disabled|senf.yaml: demo:  enabled: false  d442a-senf-tracking:
off senf key-disabled|senf.yaml: demo:  enabled: true  d442a-senf-tracking:  enabled: false
off senf key-absent|senf.yaml: demo:  enabled: true
ARMS
ok "d442a-check.sh: every arm and off shape stages (dry run), the seed on both gNBs"
absent="$work/d442a/d442a/off-gnb-key-absent/staged/config/demo-d442a/gnb-east.yaml"
grep -q '"@D442A_SEN2_NF_INSTANCE_ID@"' "$absent" && ! grep -qE '^ +(d442a-senf-tracking:|mode: )' "$absent" \
    && ok "d442a-check.sh: key-absent drops the key and keeps the id placeholder" \
    || not_ok "d442a key-absent staging"
for args in "" "bogus" "off" "off gnb" "off gnb nope" "off x demo-disabled" "story extra"; do
    rc=0
    # shellcheck disable=SC2086  # the arm's words
    d442a $args >/dev/null 2>&1 || rc=$?
    [ "$rc" = 2 ] || not_ok "d442a-check.sh '$args': exit $rc, expected 2 (usage)"
done
ok "d442a-check.sh: a bad arm or off shape is a usage error (exit 2)"
# A drifted config (a second seed line) fails staging, never runs unedited.
mkdir -p "$work/d442a-drift/scripts/demo" "$work/d442a-drift/config"
cp "$here"/d442a-check.sh "$here"/lib.sh "$work/d442a-drift/scripts/demo/"
cp -R "$repo/config/demo-d442a" "$work/d442a-drift/config/"
printf '  seed: 3\n' >> "$work/d442a-drift/config/demo-d442a/gnb-west.yaml"
if D442A_DRY_RUN=1 NEXTGCORE_DIR="$work/d442a-core" DEMO_ARTEFACTS="$work/d442a-drift/out" \
    "$work/d442a-drift/scripts/demo/d442a-check.sh" story >"$work/d442a-dry.out" 2>&1; then
    not_ok "d442a-check.sh staged a config with two seed lines"
fi
grep -qF 'gnb-west.yaml: /^  seed: [0-9]+$/ matches 2 line(s), expected 1' "$work/d442a-dry.out" \
    && ok "d442a-check.sh: a drifted config fails staging" || not_ok "d442a drift: $(cat "$work/d442a-dry.out")"
# The gNB start script (config/demo-d442a/gnb-start.sh) with a stand-in nr-gnb.
start="$repo/config/demo-d442a/gnb-start.sh"
printf '#!/bin/sh\necho "nr-gnb $*"\n' > "$work/nr-gnb-stub"
chmod +x "$work/nr-gnb-stub"
gstart() {
    D442A_GNB_BIN="$work/nr-gnb-stub" D442A_GNB_OUT="$work/gnb-started.yaml" sh "$start" "$@"
}
uuid=6b1d7e3c-0000-4000-8000-0000000713a2
east_cfg="$repo/config/demo-d442a/gnb-east.yaml"
out="$(D442A_SEN2_NF_INSTANCE_ID="$uuid" gstart "$east_cfg" 2>&1)" || not_ok "gnb-start.sh with a good id: $out"
case "$out" in *"nr-gnb -c $work/gnb-started.yaml"*) ;; *) not_ok "gnb-start.sh did not exec nr-gnb: $out" ;; esac
grep -qx "  nf_instance_id: \"$uuid\"" "$work/gnb-started.yaml" \
    && [ "$(diff "$east_cfg" "$work/gnb-started.yaml" | grep -c '^[<>]')" = 2 ] \
    && ok "gnb-start.sh: writes the id into sen2.nf_instance_id, nothing else, and execs nr-gnb" \
    || not_ok "gnb-start.sh output: $(diff "$east_cfg" "$work/gnb-started.yaml")"
grep -v 'nf_instance_id' "$east_cfg" > "$work/no-placeholder.yaml"
cat "$east_cfg" "$east_cfg" > "$work/two-placeholders.yaml"
while IFS='|' read -r id cfg want; do
    rc=0
    out="$(D442A_SEN2_NF_INSTANCE_ID="$id" gstart "$cfg" 2>&1)" || rc=$?
    [ "$rc" = 64 ] || not_ok "gnb-start.sh (id '$id', $cfg): exit $rc, expected 64: $out"
    case "$out" in *"$want"*) ;; *) not_ok "gnb-start.sh (id '$id'): '$out' lacks '$want'" ;; esac
    case "$out" in *"nr-gnb -c"*) not_ok "gnb-start.sh started nr-gnb on a refusal" ;; esac
done <<REFUSALS
|$east_cfg|unset or empty
not-a-uuid|$east_cfg|is not a lowercase UUID
6B1D7E3C-0000-4000-8000-0000000713A2|$east_cfg|is not a lowercase UUID
$uuid|$work/no-placeholder.yaml|found 0
$uuid|$work/two-placeholders.yaml|found 2
$uuid|$work/absent.yaml|no config at
REFUSALS
ok "gnb-start.sh: refuses an empty or non-UUID id and a config without exactly one placeholder (exit 64)"

# --- d443a-check.sh (NextgCoreLab/nextgcore#2571) ------------------------------
# The whole check against a stand-in docker: which delay each act sets, and where.
# Its logs hold every line the acts wait for; with --since, eas-local's hold none
# (Act 2 asserts that it neither registered nor patched).
mkdir -p "$work/d443a/bin" "$work/d443a/core/docker/rust/configs/demo-d443a"
: > "$work/d443a/core/docker/rust/docker-compose.demo-d443a.yml"
: > "$work/d443a/core/docker/rust/configs/demo-d443a/n3-relay.sh"
{
    for eas in eas-local eas-regional eas-cloud; do echo "EAS-REG eas=$eas registrationId=1"; done
    echo 'EAS-KPI-PATCH eas=eas-local svcKpi.avlComp=5 (200)'
    echo 'EEC eec-d443a-ue1 -> EES'
    for _ in 1 2; do
        printf 'QOS_MON rt=%s ms n6=[10.60.0.11=%sms\n' 3 3 3 11 23 3
    done
    echo 'EES-SEL a src=upf-n3+upf-n6 selected=[eas-local,eas-regional] result=201'
    echo 'EES-SEL b src=upf-n3+upf-n6 selected=[eas-regional] result=201'
    echo 'EES-SEL c selected=[] result=404'
    for n in 1 2 3 4 5 6 7 8 9 10; do echo "JOB job=$n eas=eas-local x result=ok"; done
    for n in 11 12 13 16 17; do echo "JOB job=$n eas=eas-regional x result=ok"; done
    for n in 14 15; do echo "JOB job=$n on-device fallback reason=ees-404"; done
} > "$work/d443a/lines"
cat > "$work/d443a/bin/docker" <<'STUB'
#!/usr/bin/env bash
a="$*"; a="${a#*docker-compose.demo-d443a.yml }"
case "$a" in
    "config --format json") echo '{"services":{"ue":{}}}' ;;
    "config --services") echo ue ;;
    "logs "*--since*eas-local) ;;
    "logs "*) cat "$D443A_STUB/lines" "$D443A_STUB/extra" 2>/dev/null ;;
    *) echo "$a [${COMPOSE_PROFILES:-}]" >> "$D443A_STUB/calls" ;;
esac
case "$a" in
    *" ctl "*" set "*)
        echo "ok relay route update name=a"
        [ -e "$D443A_STUB/one-route" ] || echo "ok relay route update name=b" ;;
    *" ctl "*" stats")
        echo "ok relay stats name=n3-dl to_target=5 to_client=0"
        echo "ok relay stats name=n3-ul to_target=$(cat "$D443A_STUB/ul" 2>/dev/null || echo 5) to_client=0" ;;
esac
STUB
chmod +x "$work/d443a/bin/docker"
d443a() {
    : > "$work/d443a/calls"
    env -u DEMO_D443A_DN_NET -u COMPOSE_PROFILES -u D443_NETEM -u D443A_KEEP PATH="$work/d443a/bin:$PATH" \
        D443A_STUB="$work/d443a" NEXTGCORE_DIR="$work/d443a/core" NEXTGSIM_DIR="$repo" \
        DEMO_ARTEFACTS="$work/d443a/out" "$@" "$here/d443a-check.sh" main > "$work/d443a.out" 2>&1
}
d443a env || not_ok "d443a-check.sh main under relay: $(tail -5 "$work/d443a.out")"
grep -qF 'every act passed (delay=relay)' "$work/d443a.out" || not_ok "d443a relay verdict"
grep -qF 'delay emulated in userspace relay' "$work/d443a.out" || not_ok "d443a relay label"
want="exec -T eas-local nr-delay-relay ctl --control 127.0.0.1:9479 set eas-local-* delay_ms=10 []
exec -T eas-local nr-delay-relay ctl --control 127.0.0.1:9479 set eas-local-* delay_ms=2 []
exec -T n3-relay nr-delay-relay ctl --control 127.0.0.1:9478 set n3-* delay_ms=10 []
exec -T n3-relay nr-delay-relay ctl --control 127.0.0.1:9478 set n3-* delay_ms=0 []"
[ "$(grep ' set ' "$work/d443a/calls")" = "$want" ] && ! grep -qE ' tc |netem' "$work/d443a/calls" \
    && ok "d443a-check.sh: relay by default, half of each delay each way, no tc" \
    || not_ok "d443a relay calls: $(cat "$work/d443a/calls")"
d443a env D443_NETEM=required || not_ok "d443a-check.sh main under netem: $(tail -5 "$work/d443a.out")"
grep -qF 'every act passed (delay=netem)' "$work/d443a.out" \
    && [ "$(grep -c ' tc qdisc .*\[netem\]$' "$work/d443a/calls")" = 4 ] \
    && grep -q 'netem-preflight.sh ci-preflight' "$work/d443a/calls" && ! grep -q nr-delay-relay "$work/d443a/calls" \
    && ok "d443a-check.sh: D443_NETEM=required runs the preflight and tc, in the netem profile" \
    || not_ok "d443a netem calls: $(cat "$work/d443a/calls")"
d443a_fails() {  # WHAT WANT ENV...
    local what="$1" want="$2"
    shift 2
    if d443a env "$@"; then not_ok "d443a-check.sh passed with $what"; fi
    grep -qF "DEMO CHECK FAILED: $want" "$work/d443a.out" || not_ok "d443a, $what: $(tail -5 "$work/d443a.out")"
}
d443a_fails "D443_NETEM=optional" 'D443_NETEM=optional: relay or required' D443_NETEM=optional
echo 'D443A eas-cloud: FATAL: nr-delay-relay exited' > "$work/d443a/extra"
d443a_fails "a relay that exited" 'eas-local: its nr-delay-relay exited'
rm "$work/d443a/extra"
echo 0 > "$work/d443a/ul"
d443a_fails "no N3 uplink through the relay" 'n3-ul carried no packet'
rm "$work/d443a/ul"
: > "$work/d443a/one-route"
d443a_fails "one route moved of two" 'Act 2: eas-local 20 ms away: not both routes'
rm "$work/d443a/one-route"
ok "d443a-check.sh: a bad D443_NETEM, an exited relay, an idle N3 leg and a half-set delay each fail by name"

echo "all ${pass} harness checks passed"
