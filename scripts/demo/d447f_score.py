#!/usr/bin/env python3
"""Score one demo D447F run (nextgsim#491): what NKEF's live knowledge tells.

    d447f_score.py --arm on|legacy|off --dir DIR

The run directory is layout `d447f-run/1`, written by nextgcore's scenario
(deploy/eks/overlays/demo-d447f-nkef-knowledge). A UE walks from gnb-west (cell
0x010, at x=0) to gnb-east (cell 0x020, at x=120), and is handed over between
them. Every arm has:

  run.json           {"layout", "arm", ...}; arm `on` adds "bsf" (the BSF's
                     nfInstanceId), "policy_enforced" (whether the BSF was seen
                     to be cut off: true, false, or null when that is not
                     known), and "amf_subs_before" and "amf_subs_after" (the
                     AMF's event subscriptions around the retrievals)
  gnb-west.log gnb-east.log
                     timestamped logs
  status-west.txt status-east.txt boundary-west.txt boundary-east.txt
  bins-west.txt bins-east.txt changes-level.txt
                     nr-cli replies at the end of the run (nkef-status,
                     nkef-boundary, nkef-bins, and gnb-west's
                     `nkef-changes --entity cell-16 --kind level`), standard
                     error included
  ping-after.txt     20 pings over the PDU session after the handover

Arm `on` adds:

  nrf.log
  changes-ues.txt    `--entity cell-16 --kind membership`
  changes-nf.txt     `--entity nf-<bsf>`
  changes-external.txt
                     `--as external`
  at-burst.txt       `nkef-at cell-16` for a time inside the first burst
  at-before.txt at-after.txt
                     the same for a time before and after the UE left
  ping-burst-1.txt ping-burst-2.txt ...
                     the bursts (`ping -D`), all before the walk
  sources.txt        `nkef-sources`
  usage-start.txt usage-end.txt
                     `nkef-usage` before and after the retrievals
  queries.tsv        one line per `nkef-retrieve`, written before it is sent and
                     never sent again: consumer, its class, source, budget, what
                     must come of it (ok, small, restriction, unknown-consumer,
                     unknown-source) and the file its reply is in

Arm `legacy` (NKEF live, the knowledge demo in mode legacy) adds at-now.txt and
retrieve.txt, and sources-on.txt, read after a switch to `on`. Arm `off` adds
refused.txt, the replies of every command of the demo.

Exit status: 0 every check holds; 1 DEMO CHECK FAILED: <check>: <reason>, one
line per failed check; 3 the run cannot be scored (a file is missing); 4 nothing
failed but a check is inconclusive, for a reason it names. Writes DIR/score.json.
Standard library only; run it with `python3 -I`.
"""

import argparse
import json
import os
import re
import sys

LAYOUT = "d447f-run/1"
ARMS = ("on", "legacy", "off")

COMMON_FILES = ("run.json", "gnb-west.log", "gnb-east.log", "status-west.txt", "status-east.txt",
                "boundary-west.txt", "boundary-east.txt", "bins-west.txt", "bins-east.txt",
                "changes-level.txt", "ping-after.txt")
ARM_FILES = {
    "on": ("nrf.log", "changes-ues.txt", "changes-nf.txt", "changes-external.txt", "at-burst.txt",
           "at-before.txt", "at-after.txt", "ping-burst-1.txt", "ping-burst-2.txt", "sources.txt",
           "usage-start.txt", "usage-end.txt", "queries.tsv"),
    "legacy": ("at-now.txt", "retrieve.txt", "sources-on.txt"),
    "off": ("refused.txt",),
}

WEST_NCI, EAST_NCI, EAST_PCI = 0x010, 0x020, 32
SOURCES = ("nrf-profiles", "ran-load", "network-changes", "handover-boundary")

# Fixed before any run was seen (plan section 5).
# A3-1 (TS 38.331 section 5.5.4.4): the neighbour is better by more than this.
MARGIN_DB = 4
# The walk.
ROUTE_M = (35.0, 85.0)
# Bins that must be on each side of the crossing.
MIN_BINS = 3
# How far past the crossing the UE reports. At 2.5 m/s it evaluates A3 every
# 2.5 s, reports at the second evaluation that holds, and its position is up to
# 1 s old.
LAG_M = (2.5, 15.0)
# A burst with a longer silence did not keep the load up for one RLS window.
MAX_PING_GAP_S = 0.5
PINGS = 20

LEAK = re.compile(r"imsi-|ncgi|nrCellId|tac|nci|ngap_id|cell-|\bue-|\bnf-|seq=|subject="
                  r"|\b[0-9]{1,3}(\.[0-9]{1,3}){3}\b"
                  r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PAIR = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=("(?:[^"\\]|\\.)*"|\S*)')


class Unscorable(Exception):
    """The run directory cannot be judged."""


class Failed(Exception):
    """A check does not hold."""


class Inconclusive(Exception):
    """A check cannot tell, and why."""


def need(holds, why):
    if not holds:
        raise Failed(why)


def pairs(line):
    """The key=value words of a line."""
    return dict(PAIR.findall(line))


class Run:
    """One run directory."""

    def __init__(self, path, arm):
        self.path, self.arm, self.facts = path, arm, {}
        for name in COMMON_FILES + ARM_FILES[arm]:
            if not os.path.isfile(os.path.join(path, name)):
                raise Unscorable(f"no {name}")
        try:
            self.run = json.loads(self.text("run.json"))
        except ValueError as e:
            raise Unscorable(f"run.json: {e}") from e
        if not isinstance(self.run, dict) or self.run.get("layout") != LAYOUT:
            raise Unscorable(f"run.json is not layout {LAYOUT}")
        if self.run.get("arm") != arm:
            raise Unscorable(f"the run is arm {self.run.get('arm')}, not {arm}")

    def text(self, name):
        with open(os.path.join(self.path, name), encoding="utf-8", errors="replace") as f:
            return ANSI.sub("", f.read())

    def lines(self, name):
        return self.text(name).splitlines()

    def reply(self, name):
        """The NKEF header of a reply and the lines after it."""
        lines = self.lines(name)
        for i, line in enumerate(lines):
            if line.startswith("NKEF "):
                return line, [x for x in lines[i + 1:] if x.strip()]
        said = " ".join(self.text(name).split())[:200]
        raise Failed(f"{name} is no answer of NKEF: {said or 'empty'}")

    def rows(self, name, prefix):
        """The rows of a complete reply."""
        head, rows = self.reply(name)
        need(pairs(head).get("truncated") == "false", f"{name} was cut: {head}")
        need(all(r.startswith(prefix) for r in rows), f"{name} has a line that is no {prefix.strip()}")
        return pairs(head), rows

    def ping_replies(self, name):
        return [float(m) for m in re.findall(r"^\[(\d+\.\d+)\] .*icmp_seq=", self.text(name), re.M)]


# --- the handover -------------------------------------------------------------

def handover(run):
    """The N2 handover ran, in order, on gnb-west."""
    at = -1
    lines = run.lines("gnb-west.log")
    for step in ("Sent Handover Required:", "Handover Command received:", "UE Context Release Command:"):
        at = next((i for i in range(at + 1, len(lines)) if step in lines[i]), None)
        need(at is not None, f"gnb-west has no '{step.rstrip(':')}' in its place")
    need(any("Sent Handover Notify:" in x for x in run.lines("gnb-east.log")),
         "gnb-east sent no Handover Notify")


def session(run):
    """The PDU session survived the handover."""
    m = re.search(r"(\d+) packets transmitted, (\d+) (?:packets )?received", run.text("ping-after.txt"))
    need(m, "ping-after.txt has no summary")
    need(int(m[1]) >= PINGS and m[1] == m[2], f"{m[2]} of {m[1]} pings came back after the handover")


# --- arm on -------------------------------------------------------------------

def demo_on(run):
    """Both gNBs have the demo on, with its boundaries."""
    for side in ("west", "east"):
        head, _ = run.reply(f"status-{side}.txt")
        s = pairs(head)
        need(s.get("knowledge") == "on", f"gnb-{side}: the demo is not on: {head}")
        need(s.get("boundary") == "on", f"gnb-{side}: the boundaries are off beside another demo: {head}")


def nothing_dropped(run):
    """No message to NKEF was lost and no level was refused."""
    names = [n for n in sorted(os.listdir(run.path)) if n.endswith(".txt")]
    for name in names:
        for n in re.findall(r"\b(?:tees_dropped|bins_rejected|rejected)=(\d+)", run.text(name)):
            need(n == "0", f"{name} tells of {n} dropped or refused messages")
    for side in ("west", "east"):
        head, _ = run.reply(f"status-{side}.txt")
        need("tees_dropped" in pairs(head), f"status-{side}.txt does not say what was dropped")


def boundary_row(run):
    head, rows = run.reply("boundary-west.txt")
    need(len(rows) == 1, f"gnb-west has {len(rows)} boundaries, not one: {head}")
    fact = pairs(rows[0])
    try:
        return {"ue": fact["ue"], "x": float(fact["x"]), "from": int(fact["source_nci"], 16),
                "to": int(fact["target_nci"], 16), "serving": int(fact["serving_rsrp"]),
                "neighbour": int(fact["neighbour_rsrp"]), "seq": int(fact["a3_seq"]), "row": rows[0]}
    except (KeyError, ValueError) as e:
        raise Failed(f"the boundary cannot be read ({e}): {rows[0]}") from e


def one_boundary(run):
    """One handover gives one boundary, on the gNB the UE left."""
    fact = boundary_row(run)
    need((fact["from"], fact["to"]) == (WEST_NCI, EAST_NCI),
         f"the boundary is from {fact['from']:#05x} to {fact['to']:#05x}")
    need(fact["neighbour"] - fact["serving"] > MARGIN_DB,
         f"A3 does not hold with {fact['serving']} and {fact['neighbour']} dBm")
    west, _ = run.reply("boundary-west.txt")
    need(pairs(west).get("not_derived") == "0" and pairs(west).get("pending") == "0",
         f"gnb-west has more handovers than boundaries: {west}")
    east, rows = run.reply("boundary-east.txt")
    need(not rows and pairs(east).get("count") == "0", f"gnb-east has a boundary: {east}")


def after_release(run):
    """The boundary is derived once the handover is known to have succeeded."""
    lines = run.lines("gnb-west.log")
    derived = [i for i, x in enumerate(lines) if "NKEF HandoverBoundary " in x]
    need(len(derived) == 1, f"gnb-west logged {len(derived)} boundaries, not one")
    released = next((i for i, x in enumerate(lines) if "UE Context Release Command:" in x), None)
    need(released is not None and released < derived[0],
         "the boundary was derived before the UE Context Release Command")


def from_the_report(run):
    """The boundary is the A3 report the handover followed from."""
    fact = boundary_row(run)
    lines = run.lines("gnb-west.log")
    command = next((i for i, x in enumerate(lines) if "Handover Command received:" in x), None)
    need(command is not None, "gnb-west received no Handover Command")
    reports = {}
    for i, line in enumerate(lines):
        if "NKEF a3-report " in line:
            r = pairs(line)
            cells = [n.split(":")[0] for n in r.get("neighbours", "").split(",")]
            if r.get("ue") == fact["ue"] and str(EAST_PCI) in cells:
                reports[int(r["seq"])] = (i, r)
    need(fact["seq"] in reports, f"gnb-west logged no report {fact['seq']} that names cell {EAST_PCI}")
    later = [s for s, (i, _) in reports.items() if s > fact["seq"] and i < command]
    need(not later, f"report {later} came after report {fact['seq']} and before the Handover Command")
    x = reports[fact["seq"]][1].get("x")
    need(x == f"{fact['x']:.3f}", f"report {fact['seq']} was made at x={x}, the boundary says {fact['x']}")


def crossing(run):
    """Where A3 starts to hold, by both cells' own levels along the route."""
    levels = {}
    for side in ("west", "east"):
        _, rows = run.rows(f"bins-{side}.txt", "bin ")
        for row in rows:
            b = pairs(row)
            levels.setdefault((b["sti"], float(b["x"])), {})[side] = float(b["mean_dbm"])
    routes = {}
    for (sti, x), by in levels.items():
        if len(by) == 2:
            routes.setdefault(sti, []).append((x, by["east"] - by["west"] > MARGIN_DB))
    need(len(routes) == 1, f"{len(routes)} UEs have a route in both cells, not one")
    route = sorted(next(iter(routes.values())))
    holds = [h for _, h in route]
    before = holds.index(True) if True in holds else len(holds)
    need(all(holds[before:]), "A3 stops holding again further along the route")
    need(before >= MIN_BINS and len(holds) - before >= MIN_BINS,
         f"{before} bins before the crossing and {len(holds) - before} after it, not {MIN_BINS} of each")
    return route[before][0]


def bins_cross(run):
    """The two cells' levels cross once along the route."""
    run.facts["x_cross_m"] = crossing(run)


def boundary_place(run):
    """The boundary lies where the levels say, plus the UE's reporting lag."""
    x, x_cross = boundary_row(run)["x"], crossing(run)
    run.facts.update(x_boundary_m=x, lag_m=round(x - x_cross, 3))
    need(ROUTE_M[0] < x < ROUTE_M[1], f"x={x} is not on the walk")
    need(LAG_M[0] <= x - x_cross <= LAG_M[1],
         f"x={x} is {x - x_cross:+.3f} m from the crossing at {x_cross}, "
         f"not {LAG_M[0]} to {LAG_M[1]} m past it")


def amf_moved(run):
    """The AMF held the UE at gnb-west, then at gnb-east."""
    def readings(side, trigger):
        found = [pairs(x) for x in run.lines(f"gnb-{side}.log") if f"NKEF amf-location trigger={trigger} " in x]
        return [(int(r["ncgi"], 16), r["ueLocationTimestamp"]) for r in found
                if re.fullmatch("[0-9a-fA-F]+", r.get("ncgi", ""))]
    first = readings("west", "query")
    need(first and first[0][0] == WEST_NCI, f"the AMF did not hold the UE at gnb-west at first: {first}")
    for side, trigger in (("west", "post-ho"), ("east", "arrival")):
        now = readings(side, trigger)
        need(now and now[-1][0] == EAST_NCI, f"{trigger}: the AMF does not hold the UE at gnb-east: {now}")
        need(now[-1][1] > first[0][1], f"{trigger}: the AMF's location is as old as before the walk")


# --- arm on: the history ------------------------------------------------------

CHANGE = re.compile(r"change seq=(\d+) subject=(\S+) kind=(\S+) (\S+) (\S+)->(\S+) at=(\S+)$")


def changes(run, name, subject, kind, key):
    _, rows = run.rows(name, "change ")
    found = []
    for row in rows:
        m = CHANGE.match(row)
        need(m, f"{name}: cannot read {row}")
        need((m[2], m[3], m[4]) == (subject, kind, key), f"{name}: a change of something else: {row}")
        found.append((int(m[1]), m[5], m[6], m[7]))
    need(found == sorted(found), f"{name}: not in order")
    return found


def level_changes(run):
    return changes(run, "changes-level.txt", "cell-16", "level", "congestion")


def bursts(run):
    names = []
    while os.path.isfile(os.path.join(run.path, f"ping-burst-{len(names) + 1}.txt")):
        names.append(f"ping-burst-{len(names) + 1}.txt")
    return names


def first_burst(run):
    """The two changes of the first burst: it starts and it ends."""
    found = level_changes(run)
    need(len(found) >= 3, f"{len(found)} level changes, the first burst alone gives 3 with the first level")
    first, up, down = found[:3]
    need(first[1:3] == ("none", "Low"), f"the first level is {first[1]}->{first[2]}, not none->Low")
    need(up[1] == "Low" and up[2] in ("Medium", "High") and down[1:3] == (up[2], "Low"),
         f"the first burst went {up[1]}->{up[2]}, {down[1]}->{down[2]}")
    return up, down


def level_history(run):
    """Each burst changes the level twice, and nothing else does."""
    first_burst(run)
    found, names = level_changes(run), bursts(run)
    levels = [c[2] for c in found]
    want = 1 + 2 * len(names)
    run.facts["level_changes"] = len(found)
    if len(found) == want and all(x == "Low" for x in levels[::2]) and "Low" not in levels[1::2]:
        return
    for name in names:
        at = run.ping_replies(name)
        gap = max((b - a for a, b in zip(at, at[1:])), default=None)
        if gap is None or gap > MAX_PING_GAP_S:
            raise Inconclusive(f"{name}: the load stalled for {gap} s, so its level may change more often")
    raise Failed(f"{len(names)} steady bursts gave {len(found)} level changes, not {want}: {'->'.join(levels)}")


def state_at(run):
    """nkef-at tells the state of the past as the changes give it."""
    def state(name):
        head, _ = run.reply(name)
        s = pairs(head)
        need(s.get("subject") == "cell-16" and s.get("source") == "history" and s.get("complete") == "true",
             f"{name} is not a complete answer from the history: {head}")
        return s
    up, down = first_burst(run)
    burst = state("at-burst.txt")
    need(up[3] <= burst["at"] < down[3], "at-burst.txt was not asked for a time inside the first burst")
    need(burst["congestion"] == up[2], f"inside the first burst it tells {burst['congestion']}, not {up[2]}")
    left = [c for c in changes(run, "changes-ues.txt", "cell-16", "membership", "ues") if c[1:3] == ("1", "0")]
    need(len(left) == 1, f"the last UE left gnb-west {len(left)} times, not once")
    before, after = state("at-before.txt"), state("at-after.txt")
    need(before["at"] < left[0][3] <= after["at"], "at-before.txt and at-after.txt are not around the UE's leaving")
    need((before["ues"], after["ues"]) == ("1", "0"), f"ues={before['ues']} before, ues={after['ues']} after")


def nf_expired(run):
    """The BSF went silent, the NRF suspended it, and the history tells."""
    bsf, log = run.run.get("bsf"), run.text("nrf.log")
    need(bsf, "run.json names no BSF")
    if f"NF instance {bsf} missed heartbeat, marking SUSPENDED" not in log:
        policy = "NetworkPolicy bsf-no-egress"
        enforced = run.run.get("policy_enforced")
        if enforced is False:
            raise Failed(f"the NRF never marked the BSF SUSPENDED, and the BSF still reached it under "
                         f"{policy}: the cluster's network plugin does not enforce NetworkPolicy")
        if enforced is True:
            raise Failed(f"the NRF never marked the BSF SUSPENDED although {policy} cut it off: "
                         "the network plugin enforces the policy, look at the NRF")
        raise Failed(f"the NRF never marked the BSF SUSPENDED, and it is not known whether {policy} cut it "
                     "off: check that the cluster's network plugin enforces NetworkPolicy")
    need(f"NF Deregister: {bsf}" not in log, "the BSF deregistered, so this was no silent failure")
    found = changes(run, "changes-nf.txt", f"nf-{bsf}", "status", "status")
    need([c[1:3] for c in found] == [("none", "live"), ("live", "expired")],
         f"the history of the BSF is {[f'{c[1]}->{c[2]}' for c in found]}")


def outside(run):
    """An external consumer sees the areas' levels and nothing else."""
    head, rows = run.rows("changes-external.txt", "area-")
    names = [("changes-external.txt", [" ".join(f"{k}={v}" for k, v in head.items())] + rows)]
    names += [(q["file"], run.lines(q["file"])) for q in queries(run) if q["class"] == "external"]
    need(len(names) > 1, "no external consumer asked")
    for name, lines in names:
        for line in lines:
            leak = LEAK.search(line)
            need(not leak, f"{name} tells an external consumer {leak and leak[0]!r}")
    got = [m[1] for m in (re.match(r"area-1 congestion (\S+->\S+) at=\S+$", r) for r in rows) if m]
    need(got == [f"{c[1]}->{c[2]}" for c in level_changes(run)] and len(got) == len(rows),
         f"outside the levels went {got}")


# --- arm on: the sources ------------------------------------------------------

QUERY_KEYS = ("consumer", "class", "source", "budget", "expect", "file")
EXPECTED = ("ok", "small", "restriction", "unknown-consumer", "unknown-source")


def queries(run):
    asked = []
    for line in run.lines("queries.tsv"):
        q = dict(zip(QUERY_KEYS, line.split("\t")))
        if len(q) != len(QUERY_KEYS) or q["expect"] not in EXPECTED or not q["budget"].isdigit():
            raise Unscorable(f"queries.tsv: {line!r}")
        if not os.path.isfile(os.path.join(run.path, q["file"])):
            raise Unscorable(f"no {q['file']}")
        q["budget"] = int(q["budget"])
        asked.append(q)
    if not asked:
        raise Unscorable("queries.tsv is empty")
    return asked


def tokens_of(run, q):
    """The words of an answer, counted here."""
    if q["expect"] != "ok":
        return 0
    head, rows = run.reply(q["file"])
    return len(" ".join([head] + rows).split())


def catalogue(run):
    """All sources are listed and have been filled."""
    _, rows = run.reply("sources.txt")
    listed = {pairs(r).get("source"): pairs(r) for r in rows}
    need(sorted(listed, key=str) == sorted(SOURCES), f"the sources are {list(listed)}")
    for name, s in listed.items():
        need(s["last_refresh"] != "never" and int(s["entries"]) >= 1, f"{name} is empty")


def budget(run):
    """No answer costs more than the consumer's budget, or other than it says."""
    asked = queries(run)
    for q in asked:
        if q["expect"] == "ok":
            head, rows = run.reply(q["file"])
            h, tokens = pairs(head), tokens_of(run, q)
            need((h.get("consumer"), h.get("source")) == (q["consumer"], q["source"]), f"{q['file']}: {head}")
            need(tokens <= q["budget"], f"{q['file']} has {tokens} tokens, the budget is {q['budget']}")
            need(h.get("tokens") == f"{tokens}/{q['budget']}",
                 f"{q['file']} has {tokens} tokens and says {h.get('tokens')}")
            need(h.get("entries") == str(len(rows)), f"{q['file']} has {len(rows)} entries and says {h.get('entries')}")
        elif q["expect"] == "small":
            m = re.search(r"an answer costs at least (\d+) tokens, more than the budget of (\d+)",
                          run.text(q["file"]))
            need(m and int(m[2]) == q["budget"] < int(m[1]), f"{q['file']}: no refusal of a budget too small")
    for source in SOURCES:
        full = [q for q in asked if q["source"] == source and q["expect"] == "ok"]
        need(full, f"{source} was never asked")
        most = max(full, key=lambda q: q["budget"])
        need(run.reply(most["file"])[1], f"{source} has no entry within {most['budget']} tokens")
    need(any(q["expect"] == "small" for q in asked), "no budget too small for an answer was tried")


def denials(run):
    """A consumer gets only what it was granted, and a denial is logged."""
    log = run.text("gnb-west.log")
    asked = [q for q in queries(run) if q["expect"] not in ("ok", "small")]
    need(any(q["expect"] == "restriction" for q in asked), "no restricted source was asked")
    for q in asked:
        text = run.text(q["file"])
        need(f"denied: {q['expect']}" in text and "NKEF retrieval" not in text,
             f"{q['file']}: {q['consumer']} was not denied {q['source']} for {q['expect']}")
        need(f"NKEF denied consumer={q['consumer']} source={q['source']} reason={q['expect']}" in log,
             f"the denial of {q['source']} to {q['consumer']} is not in gnb-west's log")


def metered(run):
    """The usage is what was asked and answered, to the token."""
    def usage(name):
        head, rows = run.reply(name)
        used = {(None, None): (0, int(pairs(head)["unknown_denials"]), 0)}
        for r in map(pairs, rows):
            used[r["consumer"], r["source"]] = tuple(int(r[k]) for k in ("retrievals", "denials", "tokens"))
        return used
    want = {}
    for q in queries(run):
        key = (None, None) if q["expect"].startswith("unknown-") else (q["consumer"], q["source"])
        n, denied, tokens = want.get(key, (0, 0, 0))
        answered = q["expect"] in ("ok", "small")
        want[key] = (n + answered, denied + (not answered), tokens + tokens_of(run, q))
    start, end = usage("usage-start.txt"), usage("usage-end.txt")
    for key in sorted(set(want) | set(end), key=str):
        got = tuple(e - s for e, s in zip(end.get(key, (0, 0, 0)), start.get(key, (0, 0, 0))))
        need(got == want.get(key, (0, 0, 0)),
             f"{key[0] or 'unknown'} {key[1] or ''}: counted {got}, asked and answered {want.get(key, (0, 0, 0))} "
             "(retrievals, denials, tokens)")
    run.facts["tokens"] = sum(t for _, _, t in want.values())


def from_the_store(run):
    """A retrieval asks no NF."""
    before, after = run.run.get("amf_subs_before"), run.run.get("amf_subs_after")
    need(isinstance(before, int) and isinstance(after, int), "run.json has no count of the AMF's subscriptions")
    need(before > 0, "the AMF never had a subscription, so its count proves nothing")
    need(before == after, f"the AMF got {after - before} subscriptions while the sources were read")


def no_identity(run):
    """Neither the demo's log lines nor its answers name the subscriber."""
    for side in ("west", "east"):
        for line in run.lines(f"gnb-{side}.log"):
            if "demo:d447f-nkef-knowledge" in line:
                need("imsi-" not in line, f"gnb-{side} logs the subscriber: {line[:80]}")
    for name in sorted(n for n in os.listdir(run.path) if n.endswith(".txt")):
        need("imsi-" not in run.text(name), f"{name} names the subscriber")


# --- arms legacy and off ------------------------------------------------------

def legacy_status(run):
    """Both gNBs have the demo in mode legacy."""
    for side in ("west", "east"):
        head, _ = run.reply(f"status-{side}.txt")
        need(pairs(head).get("knowledge") == "legacy", f"gnb-{side}: {head}")


def legacy_forgets(run):
    """Without a history only the present is told."""
    head, rows = run.reply("changes-level.txt")
    need(not rows and pairs(head).get("history") == "off", f"legacy tells changes: {head}")
    now, _ = run.reply("at-now.txt")
    need(pairs(now).get("source") == "current" and pairs(now).get("complete") == "false", f"legacy tells: {now}")


def legacy_no_sources(run):
    """There are no sources, until the mode is `on`."""
    text = run.text("retrieve.txt")
    need("there are no knowledge sources in this mode" in text and "NKEF retrieval" not in text,
         "legacy answered a retrieval")
    head, _ = run.reply("sources-on.txt")
    need(pairs(head).get("count") == str(len(SOURCES)), f"after the switch to on: {head}")


def legacy_no_boundary(run):
    """The handover gives no boundary, and the levels are kept."""
    head, rows = run.reply("boundary-west.txt")
    need(not rows and pairs(head).get("last_reason") == "rule-off", f"legacy: {head}")
    for side in ("west", "east"):
        need(run.reply(f"bins-{side}.txt")[1], f"gnb-{side} kept no levels")


def off_silent(run):
    """With the demo off its commands are refused and nothing is logged."""
    refused = [x for x in run.lines("refused.txt") if x.strip()]
    need(refused and all("demo d447f-nkef-knowledge is not active" in x for x in refused),
         f"a command was answered: {[x for x in refused if 'is not active' not in x][:1]}")
    for side in ("west", "east"):
        head, _ = run.reply(f"status-{side}.txt")
        need("knowledge" not in pairs(head), f"gnb-{side}'s status tells of the demo: {head}")
        need("demo:d447f-nkef-knowledge" not in run.text(f"gnb-{side}.log"), f"gnb-{side} logs the demo")


CHECKS = {
    "on": (("demo-on", demo_on), ("nothing-dropped", nothing_dropped), ("handover", handover),
           ("session", session), ("one-boundary", one_boundary), ("after-release", after_release),
           ("from-the-report", from_the_report), ("bins-cross", bins_cross),
           ("boundary-place", boundary_place), ("amf-moved", amf_moved), ("level-history", level_history),
           ("state-at", state_at), ("nf-expired", nf_expired), ("outside", outside),
           ("catalogue", catalogue), ("budget", budget), ("denials", denials), ("metered", metered),
           ("from-the-store", from_the_store), ("no-identity", no_identity)),
    "legacy": (("legacy-status", legacy_status), ("handover", handover), ("session", session),
               ("legacy-forgets", legacy_forgets), ("legacy-no-sources", legacy_no_sources),
               ("legacy-no-boundary", legacy_no_boundary), ("no-identity", no_identity)),
    "off": (("off-silent", off_silent), ("handover", handover), ("session", session)),
}


def score(path, arm):
    """Judge a run: (failed, inconclusive, facts), the first two by check."""
    run = Run(path, arm)
    failed, unclear = {}, {}
    for name, check in CHECKS[arm]:
        try:
            check(run)
        except Failed as e:
            failed[name] = str(e)
        except Inconclusive as e:
            unclear[name] = str(e)
        except (KeyError, ValueError, IndexError) as e:
            failed[name] = f"cannot be read: {type(e).__name__} {e}"
    return failed, unclear, run.facts


def main(argv=None):
    p = argparse.ArgumentParser(description="Score one demo D447F run.")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--dir", required=True)
    args = p.parse_args(argv)
    try:
        failed, unclear, facts = score(args.dir, args.arm)
    except Unscorable as e:
        print(f"DEMO CHECK FAILED: harness error: {e}")
        return 3
    for name, _ in CHECKS[args.arm]:
        if name in failed:
            print(f"DEMO CHECK FAILED: {name}: {failed[name]}")
        elif name in unclear:
            print(f"INCONCLUSIVE: {name}: {unclear[name]}")
        else:
            print(f"ok: {name}")
    print("facts: " + json.dumps(facts, sort_keys=True))
    with open(os.path.join(args.dir, "score.json"), "w", encoding="utf-8") as f:
        json.dump({"layout": LAYOUT, "arm": args.arm, "failed": failed, "inconclusive": unclear,
                   "facts": facts}, f, indent=2, sort_keys=True)
        f.write("\n")
    return 1 if failed else 4 if unclear else 0


if __name__ == "__main__":
    sys.exit(main())
