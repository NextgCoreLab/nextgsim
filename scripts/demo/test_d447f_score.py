#!/usr/bin/env python3
"""Self-test of d447f_score.py (nextgsim#491) on synthetic runs. No docker.

    python3 -I scripts/demo/test_d447f_score.py

`Run(arm)` holds a healthy run in layout d447f-run/1 as a dict of files. The
tests pass each arm's healthy run, then plant one fault at a time and demand
that exactly the check made for it fails. `test_every_check_has_a_control`
demands that no check is without such a fault.
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d447f_score as s  # noqa: E402

BSF = "3fa85f64-5717-4562-b3fc-2c963f66afa6"
DEMO = "2026-12-23T10:00:00.000Z  INFO gnb: [demo:d447f-nkef-knowledge] "
LOG = "2026-12-23T10:00:00.000Z  INFO gnb: "
KNOW = "knowledge=on boundary=on bins_rejected=0 history_since=2026-12-23T10:00:00.000Z last_seq=30 " \
       "history_dropped=0 level_changes=5 tees_dropped=0"
STATUS = "NKEF status mode=on started_at=2026-12-23T10:00:00Z facts=12 live_domains=ran,n2,sba sba=on"


def at(second):
    return f"2026-12-23T10:{second // 60:02d}:{second % 60:02d}.000Z"


def bins(side):
    rows = []
    for i in range(14, 35):
        x = i * 2.5
        level = -(x + 1.25) if side == "west" else -(120 - x - 1.25)
        rows.append(f"bin sti=00000000000000aa ue=1 x={x:.1f} mean_dbm={level:.3f} "
                    f"min_dbm={int(level) - 1} max_dbm={int(level) + 1} n=2")
    nci = "0x010" if side == "west" else "0x020"
    return "\n".join([f"NKEF bins count={len(rows)} nci={nci} rejected=0 tees_dropped=0 truncated=false"] + rows) + "\n"


def change(seq, subject, kind, key, old, new, second):
    return f"change seq={seq} subject={subject} kind={kind} {key} {old}->{new} at={at(second)}"


def changes(*rows):
    return "\n".join([f"NKEF changes count={len(rows)} history=on history_since={at(0)} tees_dropped=0 "
                      "truncated=false"] + list(rows)) + "\n"


def state(second, rest):
    return f"NKEF state subject=cell-16 at={at(second)} source=history complete=true tees_dropped=0 {rest}\n"


def ping(start, gap=None):
    times = [start + i * 0.05 for i in range(80)]
    if gap:
        times = [t if i < 40 else t + gap for i, t in enumerate(times)]
    return "".join(f"[{t:.6f}] 1208 bytes from 8.8.8.8: icmp_seq={i + 1} ttl=63 time=1.2 ms\n"
                   for i, t in enumerate(times))


def answer(consumer, source, budget, rows):
    head = f"NKEF retrieval consumer={consumer} source={source} entries={len(rows)}"
    tokens = len(" ".join([head] + rows).split()) + 1
    return "\n".join([f"{head} tokens={tokens}/{budget}"] + rows) + "\n", tokens


ROWS = {"nrf-profiles": ["NfInstance nfType=AMF nfInstanceId=x age=1s"], "ran-load": ["CellLoad cell-16 congestion=Low"],
        "network-changes": ["change seq=1 subject=cell-16 kind=level congestion none->Low"],
        "handover-boundary": ["HandoverBoundary ue=1 x=70.000"]}
FACT = "HandoverBoundary ue=1 x=70.000 source_nci=0x010 target_nci=0x020 serving_rsrp=-70 neighbour_rsrp=-50 " \
       f"margin_db=20 a3_seq=4 observed_at={at(110)}"


def west_log(demo=True, sources=()):
    lines = [LOG + "Received NG Setup Response from AMF 1: name=amf"]
    if demo:
        lines += [DEMO + f"NKEF amf-location trigger=query ncgi=000000010 ueLocationTimestamp={at(5)}",
                  DEMO + "NKEF a3-report ue=1 seq=4 x=70.000 serving_rsrp=-70 neighbours=32:-50"]
    lines += [LOG + "Sent Handover Required: amf_ue_ngap_id=1, ran_ue_ngap_id=1",
              LOG + "Handover Command received: amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs",
              LOG + "UE Context Release Command: ids=Pair, cause=SuccessfulHandover"]
    if demo:
        lines += [DEMO + "NKEF " + FACT,
                  DEMO + f"NKEF amf-location trigger=post-ho ncgi=000000020 ueLocationTimestamp={at(110)}"]
    return "\n".join(lines + list(sources)) + "\n"


class Run:
    """A healthy run of `arm`, file by file."""

    def __init__(self, arm):
        self.arm = arm
        self.run = {"layout": s.LAYOUT, "arm": arm}
        on = arm == "on"
        demo = arm != "off"
        know = {"on": " " + KNOW, "legacy": " " + KNOW.replace("=on b", "=legacy b", 1), "off": ""}[arm]
        off = "ERROR: demo d447f-nkef-knowledge is not active\n"
        empty = "NKEF boundary count=0 pending=0 not_derived=0 last_reason=none tees_dropped=0 truncated=false rule=on\n"
        east = [LOG + "Sent Handover Notify: amf_ue_ngap_id=1, ran_ue_ngap_id=1"]
        if on:
            east.append(DEMO + f"NKEF amf-location trigger=arrival ncgi=000000020 ueLocationTimestamp={at(110)}")
        west = west_log(demo)
        if arm == "legacy":
            west = west.replace(DEMO + "NKEF " + FACT, DEMO + "NKEF boundary not derived ue=1 reason=rule-off")
        self.files = {
            "gnb-west.log": west, "gnb-east.log": "\n".join(east) + "\n",
            "status-west.txt": STATUS + know + "\n", "status-east.txt": STATUS + know + "\n",
            "boundary-west.txt": empty.replace("count=0", "count=1") + FACT + "\n",
            "boundary-east.txt": empty,
            "bins-west.txt": bins("west"), "bins-east.txt": bins("east"),
            "changes-level.txt": changes(change(3, "cell-16", "level", "congestion", "none", "Low", 1),
                                         change(8, "cell-16", "level", "congestion", "Low", "High", 20),
                                         change(9, "cell-16", "level", "congestion", "High", "Low", 28),
                                         change(10, "cell-16", "level", "congestion", "Low", "Medium", 40),
                                         change(11, "cell-16", "level", "congestion", "Medium", "Low", 48)),
            "ping-after.txt": "20 packets transmitted, 20 received, 0% packet loss, time 3804ms\n",
        }
        if on:
            self.run.update(bsf=BSF, policy_enforced=True, amf_subs_before=6, amf_subs_after=6)
            self.arm_on()
        elif arm == "legacy":
            self.files.update({
                "changes-level.txt": "NKEF changes count=0 history=off history_since=none tees_dropped=0 truncated=false\n",
                "boundary-west.txt": empty.replace("not_derived=0 last_reason=none", "not_derived=1 last_reason=rule-off")
                .replace("rule=on", "rule=off"),
                "at-now.txt": state(60, "congestion=Low ues=0").replace("history complete=true", "current complete=false"),
                "retrieve.txt": "ERROR: there are no knowledge sources in this mode\n",
                "sources-on.txt": "NKEF sources count=4 consumer=any tees_dropped=0\n"})
        else:
            self.files.update({n: off for n in ("boundary-west.txt", "boundary-east.txt", "bins-west.txt",
                                                "bins-east.txt", "changes-level.txt")})
            self.files["refused.txt"] = off * 5

    def arm_on(self):
        f = self.files
        f["nrf.log"] = LOG + f"NF instance {BSF} missed heartbeat, marking SUSPENDED\n"
        f["changes-ues.txt"] = changes(change(1, "cell-16", "membership", "ues", "none", "0", 0),
                                       change(5, "cell-16", "membership", "ues", "0", "1", 4),
                                       change(20, "cell-16", "membership", "ues", "1", "0", 110))
        f["changes-nf.txt"] = changes(change(2, f"nf-{BSF}", "status", "status", "none", "live", 1),
                                      change(30, f"nf-{BSF}", "status", "status", "live", "expired", 200))
        outside = [r.split("congestion ")[1] for r in f["changes-level.txt"].splitlines()[1:]]
        f["changes-external.txt"] = (f"NKEF changes count=5 history=on history_since={at(0)} tees_dropped=0 "
                                     "truncated=false\n" + "".join(f"area-1 congestion {r}\n" for r in outside))
        f["at-burst.txt"] = state(24, "congestion=High ues=1")
        f["at-before.txt"] = state(100, "congestion=Low ues=1")
        f["at-after.txt"] = state(120, "congestion=Low ues=0")
        f["ping-burst-1.txt"], f["ping-burst-2.txt"] = ping(1000.0), ping(1020.0)
        f["sources.txt"] = "NKEF sources count=4 consumer=any tees_dropped=0\n" + "".join(
            f"source={n} nature=dynamic owner=gnb entries=2 max_entry_tokens=9 last_refresh={at(50)} "
            f"consumers=agent-a description=\"what it is\"\n" for n in s.SOURCES)
        self.asked, self.used, denied = [], {}, []
        for source in s.SOURCES:
            self.ask("agent-a", "internal", source, 1024, "ok")
        self.ask("agent-a", "internal", "ran-load", 3, "small")
        self.ask("agent-b", "external", "ran-load", 64, "ok")
        for consumer, cls, source, why in (("agent-b", "external", "nrf-profiles", "restriction"),
                                           ("agent-c", "external", "ran-load", "unknown-consumer")):
            self.ask(consumer, cls, source, 64, why)
            denied.append(DEMO + f"NKEF denied consumer={consumer} source={source} reason={why}")
        f["gnb-west.log"] += "\n".join(denied) + "\n"
        f["queries.tsv"] = "".join("\t".join(map(str, q)) + "\n" for q in self.asked)
        f["usage-start.txt"] = "NKEF usage count=0 unknown_denials=0\n"
        f["usage-end.txt"] = f"NKEF usage count={len(self.used)} unknown_denials=1\n" + "".join(
            f"usage consumer={c} source={src} retrievals={r} denials={d} tokens={t}\n"
            for (c, src), (r, d, t) in self.used.items())

    def ask(self, consumer, cls, source, budget, expect):
        name = f"q{len(self.asked) + 1:02d}.txt"
        tokens = 0
        if expect == "ok":
            rows = ["area-1 congestion=Low age=1s"] if cls == "external" else ROWS[source]
            self.files[name], tokens = answer(consumer, source, budget, rows)
        elif expect == "small":
            self.files[name] = f"ERROR: an answer costs at least 6 tokens, more than the budget of {budget}\n"
        else:
            self.files[name] = f"ERROR: denied: {expect}\n"
        self.asked.append((consumer, cls, source, budget, expect, name))
        if not expect.startswith("unknown-"):
            r, d, t = self.used.get((consumer, source), (0, 0, 0))
            answered = expect in ("ok", "small")
            self.used[consumer, source] = (r + answered, d + (not answered), t + tokens)

    def swap(self, name, old, new, count=-1):
        assert old in self.files[name], f"{old!r} is not in {name}"
        self.files[name] = self.files[name].replace(old, new, count)
        return self

    def drop(self, name, text):
        """Without the lines that hold `text`."""
        kept = [x for x in self.files[name].splitlines(True) if text not in x]
        assert len(kept) < len(self.files[name].splitlines()), f"{text!r} is not in {name}"
        self.files[name] = "".join(kept)
        return self

    def write(self, to):
        for name, text in {**self.files, "run.json": json.dumps(self.run)}.items():
            with open(os.path.join(to, name), "w", encoding="utf-8") as f:
                f.write(text)


def move_x(run, x):
    """The report, and so the boundary, at another place."""
    for name in ("gnb-west.log", "boundary-west.txt"):
        run.swap(name, "x=70.000", f"x={x}")


def one_more_token(run):
    """An answer of 65 tokens to a budget of 64, honestly told and counted."""
    name = next(q[5] for q in run.asked if q[0] == "agent-b" and q[4] == "ok")
    old = run.used["agent-b", "ran-load"][2]
    run.files[name] = re.sub(r"tokens=\d+/64", "tokens=65/64", run.files[name].rstrip("\n")) + " x" * (65 - old) + "\n"
    run.swap("usage-end.txt", f"source=ran-load retrievals=1 denials=0 tokens={old}\n",
             "source=ran-load retrievals=1 denials=0 tokens=65\n")


# (arm, what is planted, the check that must fail, how)
CONTROLS = [
    ("on", "the demo is off on the target", "demo-on",
     lambda r: r.swap("status-east.txt", "knowledge=on", "knowledge=legacy")),
    ("on", "another demo hands over", "demo-on", lambda r: r.swap("status-west.txt", "boundary=on", "boundary=off")),
    ("on", "a dropped message", "nothing-dropped",
     lambda r: r.swap("status-east.txt", "tees_dropped=0", "tees_dropped=1")),
    ("on", "a refused level", "nothing-dropped", lambda r: r.swap("bins-east.txt", "rejected=0", "rejected=2")),
    ("on", "no Handover Notify", "handover", lambda r: r.drop("gnb-east.log", "Handover Notify")),
    ("on", "a lost ping", "session", lambda r: r.swap("ping-after.txt", "20 received", "19 received")),
    ("on", "a boundary on the target too", "one-boundary",
     lambda r: r.swap("boundary-east.txt", "count=0", "count=1")),
    ("on", "a handover without a boundary", "one-boundary",
     lambda r: r.swap("boundary-west.txt", "not_derived=0", "not_derived=1")),
    ("on", "a level at which A3 does not hold", "one-boundary",
     lambda r: r.swap("boundary-west.txt", "neighbour_rsrp=-50", "neighbour_rsrp=-66")),
    # Revert arm 447f-release-gate.
    ("on", "derived at the Handover Command", "after-release",
     lambda r: r.drop("gnb-west.log", "HandoverBoundary").swap(
         "gnb-west.log", LOG + "UE Context", DEMO + "NKEF " + FACT + "\n" + LOG + "UE Context")),
    ("on", "a later report before the command", "from-the-report",
     lambda r: r.swap("gnb-west.log", LOG + "Sent Handover Req",
                      DEMO + "NKEF a3-report ue=1 seq=5 x=72.500 serving_rsrp=-72 neighbours=32:-48\n"
                      + LOG + "Sent Handover Req")),
    ("on", "another x than the report's", "from-the-report",
     lambda r: r.swap("gnb-west.log", "seq=4 x=70.000", "seq=4 x=69.000")),
    ("on", "the AMF still has the UE at the source", "amf-moved",
     lambda r: r.swap("gnb-west.log", "trigger=post-ho ncgi=000000020", "trigger=post-ho ncgi=000000010")),
    ("on", "an old location", "amf-moved",
     lambda r: r.swap("gnb-east.log", f"ueLocationTimestamp={at(110)}", f"ueLocationTimestamp={at(5)}")),
    ("on", "the crossing too near", "boundary-place", lambda r: move_x(r, "64.999")),
    ("on", "the crossing too far", "boundary-place", lambda r: move_x(r, "77.501")),
    ("on", "a boundary off the walk", "boundary-place", lambda r: move_x(r, "85.000")),
    ("on", "the BSF deregistered", "nf-expired",
     lambda r: r.swap("nrf.log", "\n", f"\n{LOG}NF Deregister: {BSF}\n")),
    ("on", "the history missed the BSF", "nf-expired", lambda r: r.drop("changes-nf.txt", "live->expired")),
    ("on", "a source outside its grant", "denials",
     lambda r: r.swap("q07.txt", "ERROR: denied: restriction", "ERROR: denied: unknown-source")),
    ("on", "a denial nobody logged", "denials", lambda r: r.drop("gnb-west.log", "reason=restriction")),
    ("on", "an empty source", "catalogue", lambda r: r.swap("sources.txt", "entries=2", "entries=0", 1)),
    ("on", "a source never filled", "catalogue",
     lambda r: r.swap("sources.txt", f"last_refresh={at(50)}", "last_refresh=never", 1)),
    # Revert arm 447f-budget.
    ("on", "an answer over its budget", "budget", one_more_token),
    # Revert arm 447f-meter's control.
    ("on", "one token miscounted", "metered",
     lambda r: r.swap("usage-end.txt", "retrievals=2 denials=0 tokens=", "retrievals=2 denials=0 tokens=1")),
    ("on", "an ask that was not written down", "metered",
     lambda r: r.swap("usage-end.txt", "retrievals=2", "retrievals=3")),
    ("on", "a denial not counted", "metered", lambda r: r.swap("usage-end.txt", "denials=1", "denials=0", 1)),
    ("on", "an unknown consumer not counted", "metered",
     lambda r: r.swap("usage-end.txt", "unknown_denials=1", "unknown_denials=0")),
    ("on", "a retrieval that asked the AMF", "from-the-store", lambda r: r.run.update(amf_subs_after=7)),
    ("on", "an AMF log that was never read", "from-the-store",
     lambda r: r.run.update(amf_subs_before=0, amf_subs_after=0)),
    ("on", "the subscriber in a log line", "no-identity",
     lambda r: r.swap("gnb-west.log", "trigger=post-ho", "trigger=post-ho supi=imsi-001010000000001")),
    ("on", "the past told wrongly", "state-at",
     lambda r: r.swap("at-burst.txt", "congestion=High", "congestion=Low")),
    ("on", "the present told as the past", "state-at", lambda r: r.swap("at-before.txt", "ues=1", "ues=0")),
    # Revert arm 447f-history's control on an answer.
    ("on", "an incomplete answer", "state-at",
     lambda r: r.swap("at-before.txt", "complete=true", "complete=false")),
    ("on", "a cell's name outside", "outside",
     lambda r: r.swap("changes-external.txt", "area-1 congestion Low->High", "area-1 cell-16 congestion Low->High")),
    ("on", "a level changed outside only", "outside",
     lambda r: r.swap("changes-external.txt", "Medium->Low", "Medium->High")),
    ("legacy", "the demo is on", "legacy-status",
     lambda r: r.swap("status-west.txt", "knowledge=legacy", "knowledge=on")),
    ("legacy", "no handover", "handover", lambda r: r.drop("gnb-west.log", "Handover Command")),
    ("legacy", "a history", "legacy-forgets", lambda r: r.swap("changes-level.txt", "history=off", "history=on")),
    ("legacy", "a source", "legacy-no-sources",
     lambda r: r.swap("retrieve.txt", "ERROR: there are no", "NKEF retrieval no")),
    ("legacy", "no sources after the switch", "legacy-no-sources",
     lambda r: r.swap("sources-on.txt", "count=4", "count=0")),
    ("legacy", "a boundary", "legacy-no-boundary",
     lambda r: r.swap("boundary-west.txt", "last_reason=rule-off", "last_reason=none")),
    ("legacy", "no levels", "legacy-no-boundary", lambda r: r.drop("bins-east.txt", "bin sti=")),
    ("off", "a command answered", "off-silent",
     lambda r: r.files.update({"refused.txt": r.files["refused.txt"] + "NKEF usage count=0 unknown_denials=0\n"})),
    ("off", "a log line of the demo", "off-silent",
     lambda r: r.files.update({"gnb-east.log": r.files["gnb-east.log"] + DEMO + "NKEF x\n"})),
    ("off", "a status of the demo", "off-silent", lambda r: r.swap("status-west.txt", "sba=on", "sba=on knowledge=on")),
]


class Scorer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="d447f-score-")
        self.addCleanup(shutil.rmtree, self.dir)

    def judge(self, run):
        run.write(self.dir)
        return s.score(self.dir, run.arm)

    def main(self, arm):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = s.main(["--arm", arm, "--dir", self.dir])
        return rc, out.getvalue()

    def test_a_healthy_run_passes(self):
        for arm in s.ARMS:
            with self.subTest(arm=arm):
                Run(arm).write(self.dir)
                rc, out = self.main(arm)
                self.assertEqual(rc, 0, out)
                self.assertEqual(out.count("ok: "), len(s.CHECKS[arm]))
        _, _, facts = self.judge(Run("on"))
        self.assertEqual((facts["x_cross_m"], facts["x_boundary_m"], facts["lag_m"]), (62.5, 70.0, 7.5))

    def test_each_fault_fails_its_own_check(self):
        for arm, planted, check, plant in CONTROLS:
            with self.subTest(arm=arm, planted=planted):
                run = Run(arm)
                plant(run)
                failed, unclear, _ = self.judge(run)
                self.assertEqual((sorted(failed), unclear), ([check], {}), failed)

    def test_every_check_has_a_control(self):
        controlled = {check for _, _, check, _ in CONTROLS} | {"bins-cross", "level-history"}
        self.assertEqual({name for checks in s.CHECKS.values() for name, _ in checks}, controlled)

    def test_the_edges_of_the_lag_hold(self):
        for x in ("65.000", "77.500"):
            run = Run("on")
            move_x(run, x)
            self.assertEqual(self.judge(run)[0], {}, x)

    # Without a crossing there is no place to compare the boundary with, so
    # both checks fail.
    def test_levels_that_do_not_cross_once(self):
        east = "x=45.0 mean_dbm=-73.750"
        cases = {
            "again further along": lambda r: r.swap("bins-east.txt", "x=80.0 mean_dbm=-38.750", "x=80.0 mean_dbm=-99.0"),
            "already before": lambda r: r.swap("bins-east.txt", east, "x=45.0 mean_dbm=-20.000"),
            "too few before": lambda r: [r.drop("bins-west.txt", f"x={i * 2.5:.1f} ") for i in range(14, 23)],
            "too few after": lambda r: [r.drop("bins-east.txt", f"x={i * 2.5:.1f} ") for i in range(27, 35)],
            "another UE": lambda r: [r.swap(f"bins-{side}.txt", "00aa ue=1 x=35.0", "00bb ue=2 x=35.0")
                                     for side in ("west", "east")],
        }
        for name, plant in cases.items():
            with self.subTest(name):
                run = Run("on")
                plant(run)
                self.assertEqual(sorted(self.judge(run)[0]), ["bins-cross", "boundary-place"])

    # Revert arm 447f-history: with no level recorded, every check that reads
    # the level's history fails, first of all the one that is about it.
    def test_no_level_history(self):
        run = Run("on")
        run.files["changes-level.txt"] = changes(change(3, "cell-16", "level", "congestion", "none", "Low", 1))
        failed, _, _ = self.judge(run)
        self.assertEqual(sorted(failed), ["level-history", "outside", "state-at"])

    # Revert arms 447f-release-tee and 447f-n2-tee: NKEF is not told of a step of
    # the handover, so there is no boundary, and nothing that can be said of it.
    def test_no_boundary(self):
        run = Run("on").drop("gnb-west.log", "HandoverBoundary").drop("boundary-west.txt", "HandoverBoundary")
        run.swap("boundary-west.txt", "count=1", "count=0")
        failed, _, _ = self.judge(run)
        self.assertEqual(sorted(failed), ["after-release", "boundary-place", "from-the-report", "one-boundary"])
        self.assertIn("gnb-west has 0 boundaries, not one", failed["one-boundary"])

    # A change more, inside as outside: revert arm 447f-derived's control.
    def flap(self, run):
        more = [("Low", "Medium", 60), ("Medium", "Low", 62)]
        for i, (old, new, second) in enumerate(more):
            run.files["changes-level.txt"] += change(12 + i, "cell-16", "level", "congestion", old, new, second) + "\n"
            run.files["changes-external.txt"] += f"area-1 congestion {old}->{new} at={at(second)}\n"
        return run

    def test_a_level_that_flaps(self):
        failed, unclear, _ = self.judge(self.flap(Run("on")))
        self.assertEqual((sorted(failed), unclear), (["level-history"], {}))
        self.assertIn("2 steady bursts gave 7 level changes, not 5", failed["level-history"])

    def test_a_stalled_burst_is_inconclusive(self):
        run = self.flap(Run("on"))
        run.files["ping-burst-2.txt"] = ping(1020.0, gap=0.6)
        run.write(self.dir)
        rc, out = self.main("on")
        self.assertEqual(rc, 4, out)
        self.assertIn("INCONCLUSIVE: level-history: ping-burst-2.txt: the load stalled", out)
        # It is no excuse for the first burst, and none when the count is right.
        run = Run("on")
        run.files["ping-burst-2.txt"] = ping(1020.0, gap=0.6)
        self.assertEqual(self.judge(run)[:2], ({}, {}))
        run.files["changes-level.txt"] = changes(change(3, "cell-16", "level", "congestion", "none", "Low", 1))
        self.assertIn("level-history", self.judge(run)[0])

    def test_no_suspension_tells_the_policy_from_a_bug(self):
        said = {False: "the cluster's network plugin does not enforce NetworkPolicy",
                True: "the network plugin enforces the policy, look at the NRF",
                None: "check that the cluster's network plugin enforces NetworkPolicy"}
        for enforced, words in said.items():
            run = Run("on")
            run.files["nrf.log"] = ""
            run.run["policy_enforced"] = enforced
            failed, _, _ = self.judge(run)
            self.assertEqual(sorted(failed), ["nf-expired"])
            self.assertIn(words, failed["nf-expired"])
            self.assertIn("NetworkPolicy bsf-no-egress", failed["nf-expired"])

    def test_no_reply_fails_and_does_not_pass(self):
        for name in Run("on").files:
            if name.endswith((".txt", ".log")):
                with self.subTest(name):
                    run = Run("on")
                    run.files[name] = ""
                    failed, unclear, _ = self.judge(run)
                    # Only a stalled burst needs the pings of a burst.
                    if name.startswith("ping-burst-"):
                        self.assertEqual((failed, unclear), ({}, {}))
                    else:
                        self.assertTrue(failed)

    def test_a_reply_that_was_cut_fails(self):
        run = Run("on").swap("bins-west.txt", "truncated=false", "truncated=true")
        self.assertIn("bins-cross", self.judge(run)[0])

    def test_a_run_that_cannot_be_scored(self):
        for name in s.COMMON_FILES + s.ARM_FILES["on"]:
            with self.subTest(name):
                Run("on").write(self.dir)
                os.remove(os.path.join(self.dir, name))
                rc, out = self.main("on")
                self.assertEqual(rc, 3)
                self.assertIn(f"harness error: no {name}", out)
        Run("on").write(self.dir)
        self.assertEqual(self.main("legacy")[0], 3)
        for bad in ("", "agent-a\tinternal\tran-load\t64\tok\n", "agent-a\tinternal\tran-load\tx\tok\tq01.txt\n"):
            run = Run("on")
            run.files["queries.tsv"] = bad
            run.write(self.dir)
            self.assertEqual(self.main("on")[0], 3, bad)


if __name__ == "__main__":
    unittest.main()
