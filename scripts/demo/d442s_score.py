#!/usr/bin/env python3
"""Score one demo D442S run (nextgsim#451 S3): senfd's HINT hands the drone's UE over.

    d442s_score.py --arm ARM --dir DIR [--path p1|p2] [--off-shape SHAPE]

The run directory is layout `d442s-run/1` (specs/451-k8s-d442s.md §10), which
scripts/demo/d442s-check.sh (compose) and nextgcore's D442S k8s scenario both
write, so one scorer judges both stacks. RUN_FILES names it; every name is
there on every arm, empty if need be, except run.json (always JSON) and
config/ (always the three deployed configs):

  senf.log gnb-west.log gnb-east.log ue.log af.log amf.log
                     timestamped logs, `docker compose logs -t` (with the
                     `<svc> |` prefix) or `kubectl logs --timestamps`; on
                     senf-restart senf.log holds both lives
  truth.jsonl        the UE's sim_truth_log (#469): {"t_ms", "x", "y", "z"}
  af-notifies.jsonl af.jsonl
                     the AF's Nsenf notifies and its actions (D442A's)
  sen2/              senfd's SEN2 capture, sorted *.jsonl; an empty file is no
                     capture
  metrics.prom       senfd's metrics
  run.json           {"arm", "seed", "ue_up_ms", "cpus", "loadavg", "path",
                     "variant", ...}; per arm "switch_ms" (runtime-switch),
                     "truth_offset_m", "consent_off_ms" and "consent_ue",
                     "restart_ms" (and senf-restart's "hold_s", "run_on_s", "gate1_ms"
                     and "gate2_ms", the event gates of d442s-gates.sh, which
                     this scorer does not read). The time keys are the harness's clock and
                     are facts only: every order is judged inside one log
                     (§10 A1). Unknown keys are ignored.
  config/            gnb-west.yaml, gnb-east.yaml, ue.yaml as deployed
  gnb-west.isac-hints gnb-east.isac-hints
                     `nr-cli <gnb> isac-hints` after the pings: the
                     nextgsim.isac-hints/1 JSON, or the refusal text
  ping.txt           `ping -I uesimtun0 -c 20` after the relocation

The arms (K's are the first seven; the rest are compose-only):

  main               senf HINT obj=$OID validation=PASS n>=20 after the
                     {west}->{west,east} predicted-entry; in the capture the
                     HINT answers a west report after east's first report;
                     gnb-west's sensing-hinted handover then `acted` for one
                     UE; amfd's one HandoverRequired inside [t_c - 1.3 s,
                     t_c + 0.45 s] then `relocated`; the UE's handover
                     command before any A3 entering for pci 32;
                     isac-hints counting one sent and one acted, its
                     record that hint or a refusal after it; 20/20 pings;
                     one truth-associated objectId; no AF event; no UE
                     identity in senf's log, the capture or the notifies.
  no-hints           senf logs the HINT `not sent (no-hints)`, the capture
                     holds none, gnb-west logs `no HINT received yet` once,
                     then the A3 chain. Writes window.json (A3 and
                     HandoverRequired against t_c), for the record only.
  runtime-switch     gnb-west switched act -> observe at runtime: the audit
                     line, then `observe` for $OID before t_c, isac-hints
                     counting it (observed >= 1, $OID's record observed or
                     a later refusal), no hinted handover, the A3 chain. A
                     HINT refused after the observe is allowed: the UE stays
                     on west past t_c, so senfd's next HINT can land inside
                     the late cap with the overlap's verdict.
  truth-offset       the AF's truth 15 m off: senf HINT validation=FAIL,
                     gnb-west `refused validation=FAIL`, the A3 chain.
  consent-off        gnb-west's `isac-consent UE <u> off` before `unlinked`
                     for $OID, the A3 chain.
  senf-restart       D442A's senf-restart checks (the drone truth-associated
                     and confirmed in each senfd life, S-P notifies after the
                     restart), gnb-west set up again, and the second life
                     earning its own trust before gnb-west acts on it: the
                     hover is held until that life is ready, so it has a full
                     hover phase to validate on. Nothing of the first life
                     carries over: every validation epoch after the restart is
                     from after it, under the re-subscription; no PASS HINT
                     nor hinted handover before the second life's first
                     validation verdict; the HINT's n is at most the epochs
                     that life has matched; no HINT for a track that life did
                     not confirm; nothing acted before gnb-west's second
                     setup. Then its first HINT is validation=PASS n>=20 and
                     sent, gnb-west's one sensing-hinted handover to cell 32
                     then `acted`, the UE's handover command before any A3
                     entering for pci 32, one HandoverRequired then
                     `relocated`, isac-hints counting one sent and one acted.
  off-all            no demo anywhere: D442A's off checks for both sides, no
                     D442S line (bar each gNB's one audit line, after the
                     relocation, for the harness's own isac-hints read),
                     HINT or metric, both isac-hints refused,
                     both SEN2 setups, the A3 chain, 20/20 pings.
  observe            gnb-west in mode observe from start-up: as
                     runtime-switch without the switch.
  off-senf SHAPE     senf's D442S off (key-absent, key-disabled,
                     demo-disabled), the gNBs' on: no HINT, `no HINT
                     received yet` once, the A3 chain.
  off-gnb SHAPE      the gNBs' D442S off, senf's on: no D442S line on the
                     gNBs, isac-hints refused; with D442A still on
                     (key-*), D442A's `SEN2 HINT ignored` once; the A3 chain.
  off-both           D442S off on both sides, D442A on: no D442S line or
                     HINT anywhere, one truth-associated objectId, the A3
                     chain.
  mixed              the gNBs built without D442S under senf's HINTs:
                     `SEN2 HINT ignored` once, the link_consent WARN, the
                     A3 chain.

Exit status: 0 the arm's signature holds; 1 DEMO CHECK FAILED: <reason>, one
line per failed check; 3 DEMO CHECK FAILED: harness error: <what>, when the
run cannot be scored (a missing run file, no path, a path other than
--path). Writes DIR/score.json, and DIR/window.json on no-hints. Standard
library only; run it with `python3 -I`.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d442a_score as a  # noqa: E402
import d442s_baseline as b  # noqa: E402

# Bumped whenever the run layout (specs/451-k8s-d442s.md §10) changes: K's
# d442s_scorer_ok refuses a scorer without this exact string.
LAYOUT = "d442s-run/1"

RUN_FILES = ("senf.log", "gnb-west.log", "gnb-east.log", "ue.log", "af.log", "amf.log", "truth.jsonl",
             "af-notifies.jsonl", "af.jsonl", "sen2", "metrics.prom", "run.json", "config",
             "gnb-west.isac-hints", "gnb-east.isac-hints", "ping.txt")
CONFIG_FILES = ("gnb-west.yaml", "gnb-east.yaml", "ue.yaml")

K_ARMS = ("main", "no-hints", "runtime-switch", "truth-offset", "consent-off", "senf-restart", "off-all")
ARMS = K_ARMS + ("observe", "off-senf", "off-gnb", "off-both", "mixed")
OFF_SHAPES = ("key-absent", "key-disabled", "demo-disabled")
PATHS = ("p1", "p2")

TARGET_PCI = 32
TARGET_NCI = "000000020"
# A HINT counts only on n >= 20 matched epochs (plan §8, N2b's rolling verdict).
MIN_HINT_N = 20
# The design window for amfd's HandoverRequired around t_c (S3 plan D1: main keeps
# the design window; no-hints' window.json is reported only).
WINDOW_MS = (-1300, 450)
PINGS = 20

KEY = "d442s-sense-to-connect"
D442S_LINE = re.compile(r"\[demo:d442s-sense-to-connect\]")
D442S_BANNER = re.compile(r"DEMO MODE ACTIVE: .*d442s-sense-to-connect")
# senfd (N2b, nextgcore mobility_hint.rs `log_line`, sen2.rs HINT_LOG_PREFIX).
SENF_HINT = re.compile(r"\[demo:d442s-sense-to-connect\] SENF mobility-hint obj=(\S+) senE=(\S+) to=(\S+) "
                       r"nci=(\S+) in_ms=(-?\d+) validation=(PASS|FAIL|UNKNOWN) n=(\d+)( not sent \(no-hints\))?\s*$")
ANY_SENF_HINT = re.compile(r"SENF mobility-hint ")
HINT_METRIC = re.compile(r"^senf_mobility_hints_total", re.M)
# The gNB (#451 S2: sene/mod.rs, ngap/task.rs, rrc/task.rs, sensing_hints.rs).
GNB_HINT = re.compile(r"\[demo:d442s-sense-to-connect\] ISAC: SEN2 hint obj=(\S+) (.*?)\s*$")
# senfd's track confirmation (tracking.rs).
TRACK_CONFIRMED = re.compile(r"track obj=(\S+) confirmed")
# gnb-west's SEN2 setup: a second one follows a senf restart.
WEST_SETUP = re.compile(r"SEN2 setup sene=west state=")
RRC_HINTED = re.compile(r"RRC: sensing-hinted handover for UE (\d+) to cell (\d+) \(obj (\S+), crossing in (-?\d+) ms\)")
NO_HINT_YET = re.compile(r"\[demo:d442s-sense-to-connect\] no HINT received yet sene=(\S+) \(is senfd d442s on\?\)")
HINT_IGNORED = re.compile(r"\[demo:d442a-senf-tracking\] SEN2 HINT ignored: d442s-sense-to-connect not enabled")
CONSENT_SET = re.compile(r"\[demo:d442s-sense-to-connect\] isac-consent UE (\d+) (on|off) \(from ")
# The audit line a gNB logs when the harness reads isac-hints with the demo off
# (sensing_hints.rs): the refusal the off arms require, so not a D442S line.
ISAC_READ_REFUSED = re.compile(r"\[demo:d442s-sense-to-connect\] audit: rejected isac-hints from nr-cli: "
                               r"the demo is not active\s*$")
MODE_SWITCH = re.compile(r"\[demo:d442s-sense-to-connect\] audit: mode act -> observe from ")
LINK_CONSENT_WARN = re.compile(r"sen2\.link_consent ignored: it belongs to demo d442s-sense-to-connect")
REFUSED_INACTIVE = "demo d442s-sense-to-connect is not active in this gNB"
ISAC_SCHEMA = "nextgsim.isac-hints/1"
# The UE (S1) and amfd, as S0's baseline reads them.
A3_ENTERING = re.compile(r"MEAS: A3 entering pci=(\d+) serving=(-?\d+) neighbour=(-?\d+)")
HO_COMMAND = re.compile(r"Received handover command: target_pci=(\d+).* serving=(-?\d+|none) target=(-?\d+|none)")
# iputils `20 received` and busybox `20 packets received` (§10 L4).
PING_SUMMARY = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")


class Run(a.Run):
    """D442A's run plus D442S's files; raises a.Unscorable when run.json is
    not JSON (a.Run would)."""

    def __init__(self, d):
        try:
            super().__init__(d)
        except ValueError as e:
            raise a.Unscorable(f"run.json is not JSON: {e}") from e
        self.isac = {sene: read_text(os.path.join(d, f"gnb-{sene}.isac-hints")) for sene in ("west", "east")}
        self.ping = read_text(os.path.join(d, "ping.txt"))
        self.capture_present = any(os.path.getsize(f) > 0 for f in self.capture_files)


def read_text(path):
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def isac_hints(text):
    """The nextgsim.isac-hints/1 object in nr-cli's output, or None."""
    i = text.find("{")
    if i < 0:
        return None
    try:
        v = json.loads(text[i:text.rfind("}") + 1])
    except ValueError:
        return None
    return v if isinstance(v, dict) and v.get("schema") == ISAC_SCHEMA else None


def capture_hints(run):
    """Every HINT command in the capture: (arrivalMs, seneId of the report it
    answers, the command)."""
    out = []
    for rec in run.capture:
        if rec.get("endpoint") != "reports":
            continue
        cmds = (rec.get("response") or {}).get("commands") or []
        for c in cmds:
            if isinstance(c, dict) and c.get("type") == "HINT":
                out.append((rec.get("arrivalMs"), (rec.get("request") or {}).get("seneId"), c))
    return out


def gnb_hints(log, oid=None):
    """gnb-<x>'s `ISAC: SEN2 hint` lines: (ms, obj, the decision text)."""
    return [(ms, m.group(1), m.group(2)) for ms, m in a.every(log, GNB_HINT) if oid is None or m.group(1) == oid]


# ---- harness ------------------------------------------------------------------

def harness(d, run, s, arm, want_path):
    for name in RUN_FILES:
        if not os.path.exists(os.path.join(d, name)):
            s.harness.append(f"run file missing: {name} (layout {LAYOUT})")
    if os.path.exists(os.path.join(d, "run.json")) and not run.facts:
        s.harness.append("run.json is empty")
    for f in CONFIG_FILES:
        p = os.path.join(d, "config", f)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            s.harness.append(f"config/{f} missing or empty (the deployed config)")
    path = run.facts.get("path")
    s.facts["path"] = path
    if path not in PATHS:
        s.harness.append(f"run.json path is {path!r}, not p1 or p2")
    elif want_path is not None and want_path != path:
        s.harness.append(f"run.json path is {path}, --path says {want_path}")
    a.harness_checks(run, s, arm)


def t_c_ms(run):
    """When the drone is equidistant from both gNBs, from truth.jsonl and the
    deployed gNB positions."""
    west, east = run.stands.get("west"), run.stands.get("east")
    if not run.truth or west is None or east is None:
        return None
    return b.crossing_ms([(t, (x, y, z)) for t, x, y, z in run.truth], 0.0, west, east)


# ---- checks ------------------------------------------------------------------

def check_a3_chain(run, s, label):
    """The UE's A3 entering for pci 32, then its measurement report and the
    handover command (the UE's log); amfd's one HandoverRequired, then
    `relocated` (amfd's log). No order across the two logs (§10 L7)."""
    a3 = next(((ms, m) for ms, m in a.every(run.ue, A3_ENTERING) if int(m.group(1)) == TARGET_PCI), None)
    if not s.check(a3 is not None, f"{label}: the UE logged A3 entering pci={TARGET_PCI}",
                   f"{label}: no `MEAS: A3 entering pci={TARGET_PCI}` in the UE's log"):
        return None
    rep = a.first(run.ue, b.REPORT_RE, a3[0])
    cmd = a.first(run.ue, HO_COMMAND, a3[0])
    s.check(rep is not None, f"{label}: a measurement report after A3",
            f"{label}: no `Measurement report generated` after A3 entering")
    s.check(cmd is not None and int(cmd[1].group(1)) == TARGET_PCI,
            f"{label}: the handover command to pci {TARGET_PCI} after A3",
            f"{label}: no handover command to pci {TARGET_PCI} after A3 entering")
    check_one_ho(run, s, label)
    return a3[0]


def check_one_ho(run, s, label):
    req = [ms for ms, _ in a.every(run.amf, b.HO_REQUIRED_RE)]
    s.facts["handover_required"] = len(req)
    s.check(len(req) == 1, f"{label}: amfd logged one HandoverRequired",
            f"{label}: amfd logged {len(req)} HandoverRequired, expected exactly one")
    rel = a.first(run.amf, b.RELOCATED_RE, req[0] if req else None)
    s.check(bool(req) and rel is not None, f"{label}: relocated to target gNB after it",
            f"{label}: no `relocated to target gNB` after the HandoverRequired")
    return req[0] if req else None


def check_pings(run, s, label):
    m = PING_SUMMARY.search(run.ping)
    got = int(m.group(2)) if m else 0
    s.facts["pings"] = got
    s.check(got == PINGS, f"{label}: {got}/{PINGS} pings after the relocation",
            f"{label}: {got}/{PINGS} pings after the relocation")


def check_no_hinted_ho(run, s, label):
    for sene in ("west", "east"):
        hit = a.first(run.gnb[sene], RRC_HINTED)
        s.check(hit is None, f"{label}: no sensing-hinted handover on gnb-{sene}",
                f"{label}: gnb-{sene} started a sensing-hinted handover")


def check_no_hint_yet_once(run, s, label):
    k = sum(1 for _, m in a.every(run.west, NO_HINT_YET) if m.group(1) == "west")
    s.check(k == 1, f"{label}: gnb-west logged `no HINT received yet` once",
            f"{label}: gnb-west logged `no HINT received yet sene=west` {k} times, expected 1")


def check_no_capture_hints(run, s, label):
    n = len(capture_hints(run))
    s.check(n == 0, f"{label}: no HINT in the SEN2 capture", f"{label}: {n} HINT(s) in the SEN2 capture")


def check_no_d442s(run, s, label, logs):
    """No D442S line or banner in `logs`. A gNB's one `audit: rejected
    isac-hints` line is the harness's own isac-hints read (the refusal
    check_isac_refused wants), not the demo. The harness reads isac-hints
    after the pings, which follow the relocation, so that line counts as the
    read only at or after amfd's `relocated`; one before it fails. This
    compares amfd's clock with the gNB's, which holds because the stack runs
    on one host (compose) or one node (k8s, the one-clock pod affinity)."""
    rel = a.first(run.amf, b.RELOCATED_RE)
    for name in logs:
        log = getattr(run, name.replace("gnb-", ""))
        lines = [(ms, m.string) for ms, m in a.every(log, D442S_LINE)]
        reads = [ms for ms, x in lines if ISAC_READ_REFUSED.search(x)]
        other = [x for _, x in lines if not ISAC_READ_REFUSED.search(x)]
        hit = other or a.first(log, D442S_BANNER) is not None
        s.check(not hit, f"{label}: {name} logged no D442S line", f"{label}: {name} logged a D442S line")
        if name.startswith("gnb-") and reads:
            s.check(len(reads) == 1, f"{label}: {name} refused the harness's isac-hints read once",
                    f"{label}: {name} logged `audit: rejected isac-hints` {len(reads)} times, expected at most 1")
            s.check(rel is not None and reads[0] >= rel[0],
                    f"{label}: {name}'s isac-hints refusal is the harness's read (after the relocation)",
                    f"{label}: {name} logged `audit: rejected isac-hints` before the relocation, "
                    f"so not the harness's read")


def check_isac_refused(run, s, label):
    for sene in ("west", "east"):
        s.check(REFUSED_INACTIVE in run.isac[sene], f"{label}: gnb-{sene} isac-hints refused (demo not active)",
                f"{label}: gnb-{sene} isac-hints is not the not-active refusal")


def check_isac_record(run, s, label, oid, decision, reason=None, outcome=None):
    v = isac_hints(run.isac["west"])
    if v is None:
        s.fail(f"{label}: gnb-west isac-hints is not {ISAC_SCHEMA}")
        return
    rec = (v.get("hints") or {}).get(oid)
    s.facts["isac_hints_west"] = rec
    got = None if rec is None else (rec.get("decision"), rec.get("reason"),
                                    (rec.get("outcome") or {}).get("outcome") if rec.get("outcome") else None)
    want = (decision, reason, outcome)
    s.check(got == want, f"{label}: isac-hints obj={oid} {decision}/{reason}/{outcome}",
            f"{label}: isac-hints obj={oid} is {got}, expected {want}")


def check_isac_observed(run, s, label, oid):
    """gnb-west's isac-hints counted an observe, and oid's record (the latest
    decision) is that observe or a later refusal: never sent, dropped or
    waiting."""
    v = isac_hints(run.isac["west"])
    if v is None:
        s.fail(f"{label}: gnb-west isac-hints is not {ISAC_SCHEMA}")
        return
    rec = (v.get("hints") or {}).get(oid)
    s.facts["isac_hints_west"] = rec
    n = (v.get("counters") or {}).get("observed")
    s.check(isinstance(n, int) and n >= 1, f"{label}: isac-hints counted {n} observe(s)",
            f"{label}: isac-hints counters.observed is {n!r}, expected >= 1")
    got = None if rec is None else rec.get("decision")
    s.check(got in ("observed", "refused"), f"{label}: isac-hints obj={oid} last decision {got}",
            f"{label}: isac-hints obj={oid} last decision is {got!r}, expected observed or a later refused")


def drone(run, s, label):
    """The one truth-associated objectId ($OID)."""
    d, associated, ghosts, matched = a.associate(run)
    s.facts.update({"associated": associated, "ghosts": len(ghosts), "matched": matched})
    if not s.check(len(associated) == 1, f"{label}: one truth-associated objectId ({d})",
                   f"{label}: objectIds associated with truth: {len(associated)}"):
        return None
    return d


def senf_hint(run, s, label, oid, validation, sent, since=None):
    """senfd's first HINT line for oid (at or after `since`): its validation
    and n, sent or not."""
    lines = [(ms, m) for ms, m in a.every(run.senf, SENF_HINT)
             if m.group(1) == oid and (since is None or ms >= since)]
    if not s.check(bool(lines), f"{label}: senf logged a HINT for obj={oid}",
                   f"{label}: no `SENF mobility-hint obj={oid}` line"):
        return None
    ms, m = lines[0]
    s.facts["senf_hint"] = m.group(0)
    s.check((m.group(2), m.group(3), m.group(4)) == ("west", "east", TARGET_NCI),
            f"{label}: the HINT names west -> east, nci {TARGET_NCI}",
            f"{label}: the HINT names {m.group(2)} -> {m.group(3)}, nci {m.group(4)}")
    s.check(m.group(6) == validation, f"{label}: HINT validation={validation}",
            f"{label}: HINT validation={m.group(6)}, expected {validation}")
    if validation == "PASS":
        s.check(int(m.group(7)) >= MIN_HINT_N, f"{label}: HINT n={m.group(7)} >= {MIN_HINT_N}",
                f"{label}: vacuous: HINT n={m.group(7)} < {MIN_HINT_N}")
    s.check((m.group(8) is None) == sent, f"{label}: the HINT {'sent' if sent else 'not sent (no-hints)'}",
            f"{label}: the HINT {'not sent' if sent else 'sent'}, expected {'sent' if sent else 'not sent (no-hints)'}")
    return ms


def check_no_af_event(run, s, label):
    n = len(a.every(run.af, a.AF_EVENT))
    s.check(n == 0, f"{label}: no AF event (the route stays clear of the no-fly area)",
            f"{label}: {n} AF EVENT line(s): the route entered an S-E area")


def check_gnb_decision(run, s, label, oid, text):
    hits = [d for _, _, d in gnb_hints(run.west, oid) if d.startswith(text)]
    s.check(bool(hits), f"{label}: gnb-west `ISAC: SEN2 hint obj={oid} {text}`",
            f"{label}: expected {text} for obj={oid} on gnb-west, got "
            f"{[d for _, _, d in gnb_hints(run.west, oid)] or 'no hint line'}")
    return bool(hits)


def check_hinted_ho(run, s, label, oid):
    """gnb-west's one sensing-hinted handover for oid, then acted, for one
    UE; none on gnb-east."""
    rrc = [(ms, m) for ms, m in a.every(run.west, RRC_HINTED) if m.group(3) == oid]
    acted = [(ms, d) for ms, _, d in gnb_hints(run.west, oid) if d.startswith("acted (UE ")]
    if s.check(len(rrc) == 1 and int(rrc[0][1].group(2)) == TARGET_PCI and len(acted) == 1,
               f"{label}: gnb-west's one sensing-hinted handover to cell {TARGET_PCI}, then acted",
               f"{label}: gnb-west: {len(rrc)} sensing-hinted handover(s), {len(acted)} acted, for obj={oid}"):
        ue = rrc[0][1].group(1)
        s.check(rrc[0][0] <= acted[0][0] and acted[0][1] == f"acted (UE {ue})",
                f"{label}: acted (UE {ue}) after the RRC line", f"{label}: acted is not for UE {ue} after the RRC line")
    failed = [d for _, _, d in gnb_hints(run.west, oid) if d.startswith("failed")]
    s.check(not failed, f"{label}: no failed outcome", f"{label}: gnb-west logged {failed[0] if failed else ''}")
    check_no_hinted_east(run, s, label)


def check_command_before_a3(run, s, label):
    """The UE: the handover command before any A3 entering for the target."""
    cmd = a.first(run.ue, HO_COMMAND)
    a3 = next((ms for ms, m in a.every(run.ue, A3_ENTERING) if int(m.group(1)) == TARGET_PCI), None)
    s.check(cmd is not None and int(cmd[1].group(1)) == TARGET_PCI and (a3 is None or cmd[0] < a3),
            f"{label}: the UE's handover command came before any A3 entering",
            f"{label}: the UE logged A3 entering pci={TARGET_PCI} before the handover command (or no command)")


# ---- arms ----------------------------------------------------------------------

def arm_main(run, s):
    L = "main"
    oid = drone(run, s, L)
    t_c = t_c_ms(run)
    s.facts["t_c_ms"] = t_c
    if oid is None:
        return
    entry = next((ms for ms, m in a.every(run.senf, a.SELECTION)
                  if m.group(3) == oid and m.group(2) == "{west,east}" and m.group(4) == "predicted-entry"), None)
    t_hint = senf_hint(run, s, L, oid, "PASS", True)
    s.check(entry is not None and t_hint is not None and entry <= t_hint,
            f"{L}: {{west}}->{{west,east}} predicted-entry for obj={oid} before its HINT",
            f"{L}: no {{west}}->{{west,east}} predicted-entry for obj={oid} before its HINT")
    # The capture is one clock: east's first report, then the HINT on a west answer.
    ch = [(t, sene) for t, sene, c in capture_hints(run) if str(c.get("objectId")) == oid]
    east_first = next((r.get("arrivalMs") for r in run.capture
                       if r.get("endpoint") == "reports" and (r.get("request") or {}).get("seneId") == "east"), None)
    west_hint = next((t for t, sene in ch if sene == "west"), None)
    s.check(west_hint is not None, f"{L}: a HINT for obj={oid} answers a west report",
            f"{L}: no HINT for obj={oid} on a west answer in the capture")
    s.check(east_first is not None and west_hint is not None and east_first <= west_hint,
            f"{L}: east reported before the HINT", f"{L}: east's first report is not before the HINT")
    check_hinted_ho(run, s, L, oid)
    # amfd's one HandoverRequired inside the design window around t_c.
    req = check_one_ho(run, s, L)
    if req is not None and t_c is not None:
        off = req - t_c
        s.facts["ho_required_minus_tc_ms"] = round(off)
        s.check(WINDOW_MS[0] <= off <= WINDOW_MS[1],
                f"{L}: HandoverRequired at t_c{off:+.0f} ms, inside [{WINDOW_MS[0]}, +{WINDOW_MS[1]}]",
                f"{L}: HandoverRequired at t_c{off:+.0f} ms, outside [{WINDOW_MS[0]}, +{WINDOW_MS[1]}] ms")
    elif t_c is None:
        s.fail(f"{L}: no t_c (the truth never reaches the point equidistant from both gNBs)")
    check_command_before_a3(run, s, L)
    check_isac_acted(run, s, L, oid)
    check_pings(run, s, L)
    check_no_af_event(run, s, L)
    a.check_privacy(run, s)


def check_no_hinted_east(run, s, label):
    hit = a.first(run.east, RRC_HINTED)
    s.check(hit is None, f"{label}: gnb-east started no hinted handover", f"{label}: gnb-east started a hinted handover")


def arm_no_hints(run, s, d):
    L = "no-hints"
    oid = drone(run, s, L)
    if oid is not None:
        senf_hint(run, s, L, oid, "PASS", False)
    check_no_capture_hints(run, s, L)
    check_no_hint_yet_once(run, s, L)
    check_no_hinted_ho(run, s, L)
    a3 = check_a3_chain(run, s, L)
    check_pings(run, s, L)
    t_c = t_c_ms(run)
    req = [ms for ms, _ in a.every(run.amf, b.HO_REQUIRED_RE)]
    window = {"layout": LAYOUT, "path": run.facts.get("path"), "t_c_ms": None if t_c is None else round(t_c),
              "a3_logged_minus_tc_ms": None if (a3 is None or t_c is None) else round(a3 - t_c),
              "ho_required_minus_tc_ms": None if (not req or t_c is None) else round(req[0] - t_c)}
    s.facts["window"] = window
    with open(os.path.join(d, "window.json"), "w", encoding="utf-8") as f:
        json.dump(window, f, indent=1, sort_keys=True)


def arm_observe(run, s, switched):
    L = "runtime-switch" if switched else "observe"
    oid = drone(run, s, L)
    if switched:
        sw = a.first(run.west, MODE_SWITCH)
        s.check(sw is not None, f"{L}: gnb-west's audit line act -> observe",
                f"{L}: no `audit: mode act -> observe` on gnb-west")
        if not a._num(run.facts.get("switch_ms")):
            s.harness.append("runtime-switch: run.json has no switch_ms")
    if oid is not None:
        obs = [ms for ms, _, dd in gnb_hints(run.west, oid) if dd.startswith("observe (validation=PASS, in_ms=")]
        t_c = t_c_ms(run)
        s.check(bool(obs), f"{L}: gnb-west observed obj={oid}", f"{L}: no `observe` decision for obj={oid}")
        if obs:
            s.check(t_c is not None and obs[0] <= t_c, f"{L}: the observe decision before t_c",
                    f"{L}: the first observe for obj={oid} is not before t_c ({t_c})")
        if switched and obs:
            sw = a.first(run.west, MODE_SWITCH)
            s.check(sw is not None and sw[0] <= obs[0], f"{L}: the switch before the observe line",
                    f"{L}: the observe line is not after the switch")
        check_isac_observed(run, s, L, oid)
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_truth_offset(run, s):
    L = "truth-offset"
    s.facts["truth_offset_m"] = run.facts.get("truth_offset_m")
    oid = drone(run, s, L)
    if oid is not None:
        senf_hint(run, s, L, oid, "FAIL", True)
        hits = [dd for _, _, dd in gnb_hints(run.west, oid) if re.fullmatch(r"refused validation=FAIL n=(\d+)", dd)]
        n = int(hits[0].rsplit("=", 1)[1]) if hits else 0
        s.check(bool(hits) and n >= MIN_HINT_N, f"{L}: gnb-west refused validation=FAIL n={n}",
                f"{L}: expected refused validation=FAIL with n >= {MIN_HINT_N} on gnb-west for obj={oid}")
        check_isac_record(run, s, L, oid, "refused", "validation_not_pass")
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_consent_off(run, s):
    L = "consent-off"
    oid = drone(run, s, L)
    want_ue = run.facts.get("consent_ue")
    offs = [(ms, m.group(1)) for ms, m in a.every(run.west, CONSENT_SET) if m.group(2) == "off"]
    s.facts["consent_off"] = offs[:1]
    ok = s.check(bool(offs) and (want_ue is None or str(want_ue) == offs[0][1]),
                 f"{L}: gnb-west logged isac-consent UE {offs[0][1] if offs else '?'} off",
                 f"{L}: no `isac-consent UE {want_ue if want_ue is not None else '<u>'} off` on gnb-west")
    if oid is not None:
        unl = [ms for ms, _, dd in gnb_hints(run.west, oid) if dd == "unlinked"]
        s.check(ok and bool(unl) and offs[0][0] <= unl[0], f"{L}: unlinked for obj={oid} after the consent change",
                f"{L}: expected unlinked for obj={oid} after `isac-consent ... off` on gnb-west")
        acted = [dd for _, _, dd in gnb_hints(run.west, oid) if dd.startswith("acted")]
        s.check(not acted, f"{L}: nothing acted", f"{L}: gnb-west acted on obj={oid} without consent")
        check_isac_record(run, s, L, oid, "refused", "unlinked")
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_senf_restart(run, s):
    L = "senf-restart"
    _, associated, ghosts, matched = a.associate(run)
    s.facts.update({"associated": associated, "ghosts": len(ghosts), "matched": matched})
    oid2 = a.check_senf_restart(run, s, L)
    # gnb-west sets SEN2 up again with the new senf, so after senf's second
    # start; what it does after that setup is the second life's. The objectId
    # alone cannot tell the lives apart (senfd numbers from 1 in each life),
    # and gnb-west's own log orders them without comparing clocks across
    # processes.
    setups = [ms for ms, _ in a.every(run.west, WEST_SETUP)]
    if s.check(len(setups) >= 2, f"{L}: gnb-west set SEN2 up again after the restart ({len(setups)} setups)",
               f"{L}: {len(setups)} 'SEN2 setup sene=west' line(s) on gnb-west, expected 2"):
        early = [ms for ms, _ in a.every(run.west, RRC_HINTED) if ms < setups[1]]
        early += [ms for ms, _, dd in gnb_hints(run.west) if dd.startswith("acted") and ms < setups[1]]
        s.check(not early, f"{L}: gnb-west acted on nothing before its second setup",
                f"{L}: gnb-west acted on a hint before its second setup (the first life's)")
    starts = [ms for ms, _ in a.every(run.senf, a.NO_TRACK_STATE)]
    if len(starts) >= 2 and oid2 is not None:
        check_recovered(run, s, L, oid2, starts[1])
        check_hinted_ho(run, s, L, oid2)
        others = sorted({m.group(3) for _, m in a.every(run.west, RRC_HINTED)} - {oid2})
        s.check(not others, f"{L}: no hinted handover for another object",
                f"{L}: gnb-west started a hinted handover for obj={','.join(others)}, not {oid2}@life2")
    check_one_ho(run, s, L)
    check_command_before_a3(run, s, L)
    check_isac_acted_once(run, s, L)
    check_pings(run, s, L)


def check_recovered(run, s, label, oid, second):
    """senfd's second life (from `second`, its start) re-earned the trust its
    HINT for oid carries, on its own epochs alone. Read in senf.log, but for
    gnb-west's handover against the first verdict: that compares two
    processes' clocks, which holds because the stack runs on one host
    (compose) or one node (k8s, the one-clock pod affinity)."""
    again = run.sp_subscriptions()[1]
    epochs = [(m.group(1), a.parse_rfc3339_ms(m.group(3)), m) for ms, m in a.every(run.senf, a.VALIDATION_EPOCH)
              if ms >= second]
    stale = [m.group(3) for sub, t, m in epochs if t is None or t < second or sub not in again]
    s.check(bool(epochs) and not stale,
            f"{label}: the second life validated on its own epochs only ({len(epochs)})",
            f"{label}: {len(stale)} of the second life's {len(epochs)} validation epoch(s) are not its own "
            f"(before its start, or another subscription's){': ' + stale[0] if stale else ''}")
    verdict = a.first(run.senf, a.VALIDATION, second)
    s.check(verdict is not None, f"{label}: the second life reached a validation verdict",
            f"{label}: no `SENF validation phase=` verdict after the second start")
    hints = [(ms, m) for ms, m in a.every(run.senf, SENF_HINT) if ms >= second]
    confirmed = {m.group(1) for ms, m in a.every(run.senf, TRACK_CONFIRMED) if ms >= second}
    foreign = sorted({m.group(1) for _, m in hints} - confirmed)
    s.check(not foreign, f"{label}: every HINT of the second life is for a track it confirmed",
            f"{label}: a HINT for obj={','.join(foreign)}, which the second life never confirmed")
    if verdict is not None:
        passed = [ms for ms, m in hints if m.group(6) == "PASS"]
        s.check(not passed or passed[0] >= verdict[0],
                f"{label}: no PASS HINT before the second life's first verdict",
                f"{label}: a PASS HINT {verdict[0] - passed[0] if passed else 0:.0f} ms before the second life's "
                "first verdict")
        rrc = a.first(run.west, RRC_HINTED, second)
        s.check(rrc is None or rrc[0] >= verdict[0],
                f"{label}: no hinted handover before the second life's first verdict",
                f"{label}: gnb-west acted before the second life's first verdict")
    at = senf_hint(run, s, label, oid, "PASS", True, since=second)
    if at is None:
        return
    n = next(int(m.group(7)) for ms, m in hints if m.group(1) == oid)
    own = sum(1 for _, t, m in epochs if t is not None and second <= t <= at and m.group(4) == oid
              and m.group(5) != "-")
    s.facts["life2_epochs_before_hint"] = own
    s.check(n <= own, f"{label}: the HINT's n={n} is within the second life's {own} matched epochs",
            f"{label}: the HINT's n={n} exceeds the second life's {own} matched epochs: the first life's carried over")


def check_isac_acted_once(run, s, label):
    """gnb-west's isac-hints counted one hint sent to RRC and one acted, none
    failed. The object's record is its latest decision, and senfd repeats the
    HINT until the crossing, so a later one may have been refused in the
    holdoff: the record is not checked."""
    v = isac_hints(run.isac["west"])
    if v is None:
        s.fail(f"{label}: gnb-west isac-hints is not {ISAC_SCHEMA}")
        return
    c = v.get("counters") or {}
    got = tuple(c.get(k) for k in ("sent", "acted", "failed"))
    s.facts["isac_counters_west"] = c
    s.check(got[:2] == (1, 1) and not got[2], f"{label}: isac-hints counted one sent, one acted, none failed",
            f"{label}: isac-hints counters sent/acted/failed are {got}, expected (1, 1, 0)")


def check_isac_acted(run, s, label, oid):
    """One hint sent and one acted, and oid's record is that hint, or a refusal
    after the act: senfd repeats the HINT each second until 1 s past the
    crossing, and the record is the object's latest decision."""
    check_isac_acted_once(run, s, label)
    rec = ((isac_hints(run.isac["west"]) or {}).get("hints") or {}).get(oid) or {}
    acted = next((ms for ms, _, d in gnb_hints(run.west, oid) if d.startswith("acted (UE ")), None)
    if rec.get("decision") == "refused" and acted is not None and rec.get("t_ms", 0) >= acted:
        s.facts["isac_hints_west"] = rec
        s.ok(f"{label}: isac-hints obj={oid} refused/{rec.get('reason')} after the act")
    else:
        check_isac_record(run, s, label, oid, "sent", None, "acted")


def arm_off_all(run, s):
    L = "off-all"
    # D442A's off checks with --off-side both: SEN2 and Nsenf stay up, no Echo,
    # no capture, every assistance POST a dropped 404.
    _, associated, _, _ = a.associate(run)
    a.check_off(run, s, "both", associated)
    check_no_d442s(run, s, L, ("senf", "gnb-west", "gnb-east"))
    s.check(a.first(run.senf, ANY_SENF_HINT) is None, f"{L}: senf logged no HINT", f"{L}: senf logged a HINT")
    s.check(not HINT_METRIC.search(run.metrics or ""), f"{L}: no senf_mobility_hints_total series",
            f"{L}: senf exports senf_mobility_hints_total")
    check_isac_refused(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_off_senf(run, s, shape):
    L = f"off-senf {shape}"
    check_no_d442s(run, s, L, ("senf",))
    if shape == "demo-disabled":
        # off-kill: D442A goes too, so no capture; senf's log and metrics instead.
        s.check(a.first(run.senf, ANY_SENF_HINT) is None, f"{L}: senf logged no HINT", f"{L}: senf logged a HINT")
        s.check(not HINT_METRIC.search(run.metrics or ""), f"{L}: no senf_mobility_hints_total series",
                f"{L}: senf exports senf_mobility_hints_total")
        s.check(not run.capture_present, f"{L}: no capture (D442A off)", f"{L}: a SEN2 capture with senf's demo off")
    else:
        check_no_capture_hints(run, s, L)
        drone(run, s, L)
    check_no_hint_yet_once(run, s, L)
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_off_gnb(run, s, shape):
    L = f"off-gnb {shape}"
    check_no_d442s(run, s, L, ("gnb-west", "gnb-east"))
    check_isac_refused(run, s, L)
    if shape == "demo-disabled":
        # demo.enabled false turns D442A off on the gNBs too: no Echo, no track.
        _, associated, _, _ = a.associate(run)
        s.check(not associated, f"{L}: no truth-associated track (no Echo)",
                f"{L}: {len(associated)} truth-associated objectId(s) with the gNBs' demo off")
    else:
        k = len(a.every(run.west, HINT_IGNORED))
        s.check(k == 1, f"{L}: gnb-west logged D442A's `SEN2 HINT ignored` once",
                f"{L}: gnb-west logged `SEN2 HINT ignored: d442s-sense-to-connect not enabled` {k} times, expected 1")
        s.check(bool(capture_hints(run)), f"{L}: senf still sent HINTs", f"{L}: no HINT in the capture (senf's D442S is on)")
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_off_both(run, s):
    L = "off-both"
    check_no_d442s(run, s, L, ("senf", "gnb-west", "gnb-east"))
    check_no_capture_hints(run, s, L)
    drone(run, s, L)
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def arm_mixed(run, s):
    L = "mixed"
    k = len(a.every(run.west, HINT_IGNORED))
    s.check(k == 1, f"{L}: gnb-west logged D442A's `SEN2 HINT ignored` once",
            f"{L}: gnb-west logged `SEN2 HINT ignored: d442s-sense-to-connect not enabled` {k} times, expected 1")
    s.check(a.first(run.west, LINK_CONSENT_WARN) is not None, f"{L}: gnb-west's link_consent WARN",
            f"{L}: no `sen2.link_consent ignored` WARN on gnb-west")
    s.check(bool(capture_hints(run)), f"{L}: senf sent HINTs", f"{L}: no HINT in the capture")
    check_no_d442s(run, s, L, ("gnb-west", "gnb-east"))
    check_no_hinted_ho(run, s, L)
    check_a3_chain(run, s, L)
    check_pings(run, s, L)


def finish(s, d):
    verdict = "HARNESS-ERROR" if s.harness else ("FAIL" if s.fails else "PASS")
    with open(os.path.join(d, "score.json"), "w", encoding="utf-8") as f:
        json.dump({"layout": LAYOUT, "verdict": verdict, "fails": s.fails, "harness": s.harness, "facts": s.facts},
                  f, indent=1, sort_keys=True, default=str)
    for h in s.harness:
        print(f"DEMO CHECK FAILED: harness error: {h}", file=sys.stderr)
    for r in s.fails:
        print(f"DEMO CHECK FAILED: {r}", file=sys.stderr)
    if s.harness:
        return 3
    return 1 if s.fails else 0


def score(arm, d, path=None, off_shape=None):
    s = a.Score()
    s.facts.update({"arm": arm, "layout": LAYOUT})
    try:
        run = Run(d)
    except a.Unscorable as e:
        s.harness.append(str(e))
        return finish(s, d)
    harness(d, run, s, arm, path)
    s.facts.update({"seed": run.facts.get("seed"), "variant": run.facts.get("variant"),
                    "cpus": run.facts.get("cpus"), "loadavg": run.facts.get("loadavg")})
    for k in ("switch_ms", "consent_off_ms", "consent_ue", "restart_ms", "truth_offset_m"):
        if k in run.facts:
            s.facts[k] = run.facts[k]
    if s.harness:
        return finish(s, d)
    if arm == "main":
        arm_main(run, s)
    elif arm == "no-hints":
        arm_no_hints(run, s, d)
    elif arm in ("observe", "runtime-switch"):
        arm_observe(run, s, arm == "runtime-switch")
    elif arm == "truth-offset":
        arm_truth_offset(run, s)
    elif arm == "consent-off":
        arm_consent_off(run, s)
    elif arm == "senf-restart":
        arm_senf_restart(run, s)
    elif arm == "off-all":
        arm_off_all(run, s)
    elif arm == "off-senf":
        arm_off_senf(run, s, off_shape)
    elif arm == "off-gnb":
        arm_off_gnb(run, s, off_shape)
    elif arm == "off-both":
        arm_off_both(run, s)
    elif arm == "mixed":
        arm_mixed(run, s)
    return finish(s, d)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--path", choices=PATHS)
    ap.add_argument("--off-shape", choices=OFF_SHAPES)
    x = ap.parse_args(argv)
    if x.arm in ("off-senf", "off-gnb") and not x.off_shape:
        ap.error(f"--arm {x.arm} needs --off-shape")
    if not os.path.isdir(x.dir):
        ap.error(f"no run directory {x.dir}")
    return score(x.arm, x.dir, x.path, x.off_shape)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
