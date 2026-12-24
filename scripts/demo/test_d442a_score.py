#!/usr/bin/env python3
"""Self-test of d442a_score.py (nextgsim#469 S3) on synthetic captures. No docker.

    python3 -I scripts/demo/test_d442a_score.py

A healthy story run is built from the plan's geometry (the drone at (15, 0, 30),
then along x at 1 m/s; west at (0, 22, 10), east at (120, -22, 10)), with every
file d442a-check.sh captures. Each test plants one failure in it and checks
the scorer names it with its fixed reason, or that a harmless difference (a
ghost below M) still passes.
"""
import datetime as dt
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d442a_score as s  # noqa: E402

T0 = 1_797_595_200_000  # the UE's start, Unix ms
OID = "7"
# The AF's S-P subscription after a senf restart (nextgcore #2545): senfd's 16
# hex digits, sorting before sp-1 so that no order of ids splits the lives.
SP_RESUB = "0a3f9c2e7b1d4856"
E = "\x1b[32m INFO\x1b[0m "
W = "\x1b[33m WARN\x1b[0m "


def stamp(ms, svc, text):
    t = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")
    return f"{svc}-1  | {t}123Z {text}"


def rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f]


def text(path):
    with open(path) as f:
        return f.read()


def drone_at(t_s):
    """The route: hover at x 15 for 20 s, then 1 m/s to x 105."""
    x = 15.0 if t_s < 20 else min(105.0, 15.0 + (t_s - 20))
    return (x, 0.0, 30.0)


_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)


def _ecef(lat, lon, h):
    la, lo = math.radians(lat), math.radians(lon)
    n = _A / math.sqrt(1 - _E2 * math.sin(la) ** 2)
    return ((n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
            (n * (1 - _E2) + h) * math.sin(la))


def enu_to_geo(p, o=(37.5665, 126.9780, 0.0)):
    """ENU about o to WGS-84 (the C4b evidence's enu.py,
    written independently of the scorer's forward transform)."""
    e, n, u = p
    la, lo = math.radians(o[0]), math.radians(o[1])
    x0, y0, z0 = _ecef(*o)
    sl, cl, so, co = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
    x, y, z = x0 - so * e - sl * co * n + cl * co * u, y0 + co * e - sl * so * n + cl * so * u, z0 + cl * n + sl * u
    lon = math.atan2(y, x)
    q = math.hypot(x, y)
    lat = math.atan2(z, q * (1 - _E2))
    for _ in range(10):
        nn = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
        h = q / math.cos(lat) - nn
        lat = math.atan2(z, q * (1 - _E2 * nn / (nn + h)))
    nn = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
    return math.degrees(lat), math.degrees(lon), q / math.cos(lat) - nn


def rfc3339(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def wire_object(oid, p, t_ms, a=2.0, b=2.0, theta=0, h=2.0, h_speed=0.0, bearing=0, v_speed=0.0,
                v_dir="UPWARD", s_mps=0.2):
    """An S-P object in senfd's wire form (report.rs object_json)."""
    lat, lon, alt = enu_to_geo(p)
    o = {"objectId": str(oid), "location": {
        "shape": "POINT_ALTITUDE_UNCERTAINTY", "point": {"lat": lat, "lon": lon}, "altitude": alt,
        "uncertaintyEllipse": {"semiMajor": a, "semiMinor": b, "orientationMajor": theta},
        "uncertaintyAltitude": h, "confidence": 95},
        "timestampOfLocationEstimate": rfc3339(t_ms),
        "reportedSpp": {"positionAccuracyM": a, "velocityAccuracyMps": s_mps}}
    if h_speed is not None:
        o["velocity"] = {"hSpeed": h_speed, "bearing": bearing, "vSpeed": v_speed, "vDirection": v_dir}
    return o


def phase_at(k):
    return "searching" if k < 4 else "{west}" if k < 43.5 else "{west,east}" if k < 90 else "{east}"


def polar(sene, p):
    d = [p[i] - sene[i] for i in range(3)]
    r = math.sqrt(sum(x * x for x in d))
    return {"rangeM": r, "azDeg": math.degrees(math.atan2(d[0], d[1])),
            "elDeg": math.degrees(math.asin(d[2] / r)),
            "sigma": {"rangeM": 0.5, "azDeg": 0.3, "elDeg": 0.3}}


class Capture:
    """A healthy story run; tests mutate the parts, then write()."""

    def __init__(self):
        self.senf, self.west, self.east, self.ue, self.af, self.amf = [], [], [], [], [], []
        self.truth, self.notifies, self.actions, self.sen2 = [], [], [], []
        self.metrics = "# TYPE senf_sen2_late_dropped_total counter\nsenf_sen2_late_dropped_total 0\n"
        self.facts = {"arm": "story", "seed": 1, "ue_up_ms": T0, "cpus": 8, "loadavg": "1.0 1.0 1.0"}
        self.bias_east_from = None
        self.ghost_epochs = 0
        self.extra_track_epochs = 0
        # senf restarted at this time: no S-P notify from then on (senfd keeps
        # its subscriptions in memory) until notifies_resume, when the AF has
        # subscribed again; from then on the drone is resume_oid (senfd
        # numbers its objects from 1 in each life, so often the same id).
        self.notifies_until = None
        self.notifies_resume = None
        self.resume_oid = OID
        # mode-switch's per-sene second life: from notifies_resume on, a
        # second object on the drone under this id (one track per SenE).
        self.resume_twin = None
        self.no_echo = False
        self.no_capture = False
        # The validation-epoch lines: (k -> dict of overrides), and k to drop.
        self.epoch_edit = {}
        self.epoch_drop = set()
        # The phase lines are the sums of the epoch lines (C5b2c); a test
        # overrides a field with phase_edit {phase: {field: value}}.
        self.phase_edit = {}
        # {phase: k}: the phase is left after its first k epochs and entered
        # again, so it has two phase lines (#809).
        self.phase_split = {}
        self.first_edit = {}  # overrides the first of the two, as phase_edit
        # The prediction line per phase: (n, within, floor, verdict).
        self.predictions = {"searching": (0, 0, 0, "UNKNOWN"), "{west}": (24, 24, 19, "PASS"), "{west,east}": (46, 45, 41, "PASS"),
                            "{east}": (20, 20, 15, "PASS")}
        # "acc" (biased) or "cov" (overconfident): east's first 20 epochs are
        # estimated off by 2.3 m with 6 m axes, or 0.36 m off with 0.25 m axes.
        self.east_bad = None
        # biased's overlap: {west,east} epochs 50-79 fuse honest west with
        # biased east, 0.92 m off with 0.5 m axes (acc_h holds, cov95 fails),
        # as the first live run and senfd's calibration show. None follows
        # east_bad == "acc", so a fixture that only sets east_bad (nextgcore's
        # k8s score_fixtures.py) keeps the arm's whole signature.
        self.overlap_bias = None
        # The other {east} epochs' axes, times the honest 2 m: the false
        # precision overconfident leaves in senfd's output (live: 0.61). None
        # follows east_bad == "cov".
        self.east_axes_scale = None
        # Epochs whose object comes without a velocity member (no_velocity).
        self.no_velocity_ks = set()
        # (k_from, k_to, oid): senf's per-phase drone choice names oid for
        # these epochs (a split control), its object 1.5 m north of truth.
        self.split = None
        # senf's demo off: no validation line of any kind.
        self.no_validation = False
        self.build()

    def build(self):
        self.senf.append((T0 - 31_000, E + "nextgcore_senfd: SENF started with no track state mode=Honest origin=set"))
        self.senf.append((T0 - 30_000, E + "nextgcore_senfd: SENF registered with NRF (nfType SENF, id=6b1d)"))
        for sene, log in (("west", self.west), ("east", self.east)):
            log.append((T0 - 20_000, E + "nextgsim_gnb::sene: SEN2 registered at the NRF as AF 6b1d7e3c"))
            log.append((T0 - 19_000, E + f"nextgsim_gnb::sene: SEN2 setup sene={sene} state=IDLE period_ms=100"))
        self.af.append((T0 - 10_000, "AF: SENF at senf:7820"))
        self.af.append((T0 - 9_000, "AF: SUBSCRIBED sub=sp-1 mode=periodic"))
        self.af.append((T0 - 9_000, "AF: SUBSCRIBED sub=se-1 mode=event"))
        self.ue.append((T0, E + "nextgsim_ue: UE started"))
        self.ue.append((T0 + 5_000, E + "nextgsim_ue: Creating TUN interface for PDU session 1 with IP 10.45.0.2"))
        self.ue.append((T0 + 20_000, E + "nextgsim_ue: Simulated motion started"))
        self.amf.append((T0 + 3_000, "INFO amfd: Registration of imsi-999700000000001 accepted"))
        self.senf.append((T0 + 4_000, E + f"nextgcore_senfd: track obj={OID} confirmed (seneId west)"))
        self.senf.append((T0 + 4_000, E + f"nextgcore_senfd: SENF selection active=searching->{{west}} obj={OID} reason=track-confirmed"))
        self.senf.append((T0 + 43_500, E + f"nextgcore_senfd: SENF selection active={{west}}->{{west,east}} obj={OID} reason=predicted-entry"))
        self.east.append((T0 + 43_600, E + "nextgsim_gnb::sene: SEN2 ACTIVATE received sene=east"))
        self.east.append((T0 + 43_700, E + "nextgsim_gnb::sene: SEN2 report sent (first) sene=east"))
        self.senf.append((T0 + 90_000, E + f"nextgcore_senfd: SENF selection active={{west,east}}->{{east}} obj={OID} reason=exit"))
        self.af.append((T0 + 30_000, f"AF: EVENT ENTERING obj={OID} sub=se-1"))
        self.af.append((T0 + 50_000, f"AF: EVENT LEAVING obj={OID} sub=se-1"))
        for sene, nci, (e, n, u) in (("west", 16, (0, 22, 10)), ("east", 32, (120, -22, 10))):
            self.sen2.append({"arrivalMs": T0 - 19_000, "endpoint": "setup",
                              "request": {"seneId": sene, "nci": nci, "positionEnuM": {"e": e, "n": n, "u": u}},
                              "response": {"state": "IDLE"}})

    def epochs(self):
        for k in range(0, 131):
            yield T0 + k * 1000, drone_at(k)

    def write(self, d):
        epoch_lines = []
        for t, p in self.epochs():
            self.truth.append({"t_ms": t, "x": int(round(p[0])), "y": int(p[1]), "z": int(p[2])})
        for k, (t, p) in enumerate(self.epochs()):
            objs = []
            moving = 20 <= k < 110
            vel = {"h_speed": 3.6 if moving else 0.0, "bearing": 90 if moving else 0}
            bad = self.east_bad if 90 <= k < 110 else None
            overlap_bias = self.east_bad == "acc" if self.overlap_bias is None else self.overlap_bias
            fused = overlap_bias and 50 <= k < 80
            scale = (0.61 if self.east_bad == "cov" else 1.0) if self.east_axes_scale is None else self.east_axes_scale
            east_axes = {"a": 2.0 * scale, "b": 2.0 * scale} if k >= 90 else {}
            if fused:
                objs.append(wire_object(OID, (p[0] + 0.9, p[1] - 0.2, p[2]), t, a=0.5, b=0.5, h=0.5, **vel))
            elif k >= 4 and bad == "acc":
                objs.append(wire_object(OID, (p[0] + 2.3, p[1] - 0.2, p[2]), t, a=6.0, b=6.0, h=6.0, **vel))
            elif k >= 4 and bad == "cov":
                objs.append(wire_object(OID, (p[0] + 0.3, p[1] - 0.2, p[2]), t, a=0.25, b=0.25, **vel))
            elif k >= 4:
                if k in self.no_velocity_ks:
                    vel = {"h_speed": None}
                objs.append(wire_object(OID, (p[0] + 0.3, p[1] - 0.2, p[2]), t, **east_axes, **vel))
            if self.ghost_epochs and 10 <= k < 10 + self.ghost_epochs:
                objs.append(wire_object(8, (p[0] + 1.0, p[1], p[2]), t, **vel))
            if self.extra_track_epochs and 60 <= k < 60 + self.extra_track_epochs:
                objs.append(wire_object(9, (p[0], p[1] + 1.5, p[2]), t, **vel))
            if k not in self.epoch_drop and not self.no_validation:
                line = {"sub": "sp-1", "phase": phase_at(k), "t": rfc3339(t), "drone": OID if k >= 4 else "-",
                        "truth_t": rfc3339(t) if k >= 4 else "-", "err_h": "0.361" if k >= 4 else "-",
                        "err_v": "0.000" if k >= 4 else "-", "acc_h": "1" if k >= 4 else "-",
                        "acc_v": "1" if k >= 4 else "-", "cov95": "1" if k >= 4 else "-"}
                if k in self.no_velocity_ks:
                    line.update({"err_h": "-", "err_v": "-", "acc_h": "-", "acc_v": "-", "cov95": "-"})
                if self.split and self.split[0] <= k < self.split[1]:
                    line.update({"drone": str(self.split[2]), "err_h": "1.500", "acc_h": "0"})
                elif self.split and phase_at(k) == phase_at(self.split[0]):
                    # The phase's drone is the split id; this epoch has no such object.
                    line.update({k2: "-" for k2 in ("drone", "truth_t", "err_h", "err_v", "acc_h", "acc_v",
                                                     "cov95")})
                if fused:
                    line.update({"err_h": "0.922", "cov95": "0"})
                elif bad == "acc":
                    line.update({"err_h": "2.309", "acc_h": "0"})
                elif bad == "cov":
                    line["cov95"] = "0"
                line.update(self.epoch_edit.get(k, {}))
                epoch_lines.append(line)
                self.senf.append((t + 40, E + "nextgcore_senfd: SENF validation-epoch " + " ".join(
                    f"{key}={line[key]}" for key in ("sub", "phase", "t", "drone", "truth_t", "err_h", "err_v",
                                                     "acc_h", "acc_v", "cov95"))))
            stopped = self.notifies_until is not None and t + 30 >= self.notifies_until
            resumed = stopped and self.notifies_resume is not None and t + 30 >= self.notifies_resume
            if resumed:
                objs = [dict(o, objectId=self.resume_oid) if o["objectId"] == OID else o for o in objs]
                if self.resume_twin is not None:
                    objs += [dict(o, objectId=self.resume_twin) for o in objs if o["objectId"] == self.resume_oid]
            if not stopped or resumed:
                self.notifies.append({"kind": "report", "role": "periodic", "sub": SP_RESUB if resumed else "sp-1",
                                      "correlationId": "c", "status": 204,
                                      "body": {"reportId": k, "objects": objs}, "tMs": t + 30})
            for sene in ("west", "east"):
                pos = s.SENES[sene]
                det = polar(pos, p)
                if det["rangeM"] > 90 or self.no_echo:
                    dets = []
                else:
                    if sene == "east" and self.bias_east_from is not None and t >= self.bias_east_from:
                        det["rangeM"] += 2.0
                    dets = [dict(det, detectionId=0)]
                if self.no_capture:
                    continue
                self.sen2.append({"arrivalMs": t + 5, "endpoint": "reports",
                                  "request": {"seneId": sene, "seq": k, "tMs": t, "detections": dets},
                                  "response": {"state": "ACTIVE"}})
        for phase, at in (("searching", 3_500), ("{west}", 43_400), ("{west,east}", 90_000), ("{east}", 130_500)):
            if self.no_validation:
                break
            every_line = [ln for ln in epoch_lines if ln["phase"] == phase]
            k = self.phase_split.get(phase)
            # (its epochs, ms before the phase's last line)
            for part, again in [(every_line, 0)] if k is None else [(every_line[:k], 1_000), (every_line[k:], 0)]:
                mine = [ln for ln in part if ln["err_h"] != "-"]
                v = {"n": len(mine)}
                v.update({key: sum(1 for ln in mine if ln[key] == "1") for key in ("acc_h", "acc_v", "cov95")})
                v["no_drone"] = sum(1 for ln in part if ln["drone"] == "-")
                v["no_truth"] = sum(1 for ln in part if ln["drone"] != "-" and ln["truth_t"] == "-")
                v["no_velocity"] = sum(1 for ln in part if ln["truth_t"] != "-" and ln["err_h"] == "-")
                v["floor"] = max(0, v["n"] - 4)
                v["verdict"] = ("UNKNOWN" if v["n"] < 30 else
                                "PASS" if min(v["acc_h"], v["acc_v"], v["cov95"]) >= v["floor"] else "FAIL")
                v.update((self.first_edit if again else self.phase_edit).get(phase, {}))
                self.senf.append((T0 + at - again, E + f"nextgcore_senfd: SENF validation phase={phase} n={v['n']} "
                                  f"acc_h={v['acc_h']}/{v['n']} acc_v={v['acc_v']}/{v['n']} "
                                  f"cov95={v['cov95']}/{v['n']} no_drone={v['no_drone']} no_truth={v['no_truth']} "
                                  f"no_velocity={v['no_velocity']} floor={v['floor']} verdict={v['verdict']}"))
            n, w, fl, verdict = self.predictions[phase]
            self.senf.append((T0 + at + 5_700, E + f"nextgcore_senfd: SENF validation-prediction phase={phase} "
                              f"n={n} within={w}/{n} floor={fl} verdict={verdict}"))
        self.actions.append({"action": "assistance", "sub": "sp-1", "n": 10, "tMs": T0 + 2000})
        os.makedirs(os.path.join(d, "sen2"), exist_ok=True)
        for name, lines in (("senf", self.senf), ("gnb-west", self.west), ("gnb-east", self.east),
                            ("ue", self.ue), ("af", self.af), ("amf", self.amf)):
            with open(os.path.join(d, f"{name}.log"), "w") as f:
                for ms, text in sorted(lines, key=lambda x: x[0]):
                    f.write(stamp(ms, name, text) + "\n")
        for name, recs in (("truth.jsonl", self.truth), ("af-notifies.jsonl", self.notifies),
                           ("af.jsonl", self.actions), ("sen2/sen2-capture.jsonl", self.sen2)):
            with open(os.path.join(d, name), "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
        if self.metrics is not None:
            with open(os.path.join(d, "metrics.prom"), "w") as f:
                f.write(self.metrics)
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump(self.facts, f)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="d442a-score-")
        self.c = Capture()

    def tearDown(self):
        shutil.rmtree(self.d)

    def run_arm(self, arm="story", off_side=None):
        self.c.write(self.d)
        devnull = open(os.devnull, "w")
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            rc = s.score(arm, self.d, off_side)
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            devnull.close()
        with open(os.path.join(self.d, "score.json")) as f:
            return rc, json.load(f)

    def assertFailsWith(self, text, arm="story", off_side=None):
        rc, got = self.run_arm(arm, off_side)
        self.assertEqual(rc, 1, got)
        self.assertTrue(any(text in r for r in got["fails"]), f"wanted {text!r} in {got['fails']}")

    # ---- the healthy run -----------------------------------------------------

    def test_a_healthy_story_passes(self):
        rc, got = self.run_arm()
        self.assertEqual((rc, got["verdict"]), (0, "PASS"), got)
        self.assertEqual(got["facts"]["associated"], [OID])
        phases = text(os.path.join(self.d, "phases.txt"))
        for part in ("phase {west} n=40", "late_dropped 0", "ghosts 0", "t_subscribe_minus_t_ue_start_ms -9000"):
            self.assertIn(part, phases)

    def test_ghosts_below_m_are_counted_and_pass(self):
        self.c.ghost_epochs = s.TRUTH_ASSOCIATION_M - 1
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["ghosts"], 1)

    # ---- planted failures ----------------------------------------------------

    def test_a_second_track_at_m_fails_as_two(self):
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        self.assertFailsWith("objectIds associated with truth: 2")

    def test_empty_notifies_fail(self):
        self.c.write(self.d)
        rows_ = rows(os.path.join(self.d, "af-notifies.jsonl"))
        with open(os.path.join(self.d, "af-notifies.jsonl"), "w") as f:
            for r in rows_:
                r["body"]["objects"] = []
                f.write(json.dumps(r) + "\n")
        self.c.write = lambda d: None
        self.assertFailsWith("objectIds associated with truth: 0")

    def test_notifies_that_stop_early_are_vacuous(self):
        self.c.write(self.d)
        rows_ = rows(os.path.join(self.d, "af-notifies.jsonl"))
        with open(os.path.join(self.d, "af-notifies.jsonl"), "w") as f:
            for r in rows_:
                if r["body"]["reportId"] > 60:
                    r["body"]["objects"] = []
                f.write(json.dumps(r) + "\n")
        self.c.write = lambda d: None
        self.assertFailsWith("S-P notifies with $OID:")

    def test_a_late_af_is_a_harness_error(self):
        self.c.af = [(T0 + 2_000, t) if "SUBSCRIBED" in t else (ms, t) for ms, t in self.c.af]
        rc, got = self.run_arm()
        self.assertEqual((rc, got["verdict"]), (3, "HARNESS-ERROR"), got)
        self.assertTrue(any("late AF" in h for h in got["harness"]), got)

    def test_no_metrics_scrape_is_a_harness_error(self):
        self.c.metrics = None
        rc, got = self.run_arm()
        self.assertEqual(rc, 3, got)
        self.assertTrue(any("metrics not scraped" in h for h in got["harness"]), got)

    def test_a_missing_east_setup_is_named(self):
        self.c.east = [x for x in self.c.east if "SEN2 setup sene=east" not in x[1]]
        self.assertFailsWith("no SEN2 setup sene=east")

    def test_a_setup_after_the_first_confirmation_fails(self):
        self.c.east = [(T0 + 10_000, t) if "SEN2 setup sene=east" in t else (ms, t) for ms, t in self.c.east]
        self.assertFailsWith("SEN2 setup sene=east after the first track confirmation")

    def test_a_missing_selection_step_is_named(self):
        self.c.senf = [x for x in self.c.senf if "reason=predicted-entry" not in x[1]]
        self.assertFailsWith("selection chain: ->{west,east}")

    def test_a_doubled_selection_step_is_named(self):
        self.c.senf.append((T0 + 95_000, E + f"SENF selection active={{west,east}}->{{east}} obj={OID} reason=exit"))
        self.assertFailsWith("selection chain: ->{east} obj=7 reason=exit seen 2 times")

    def test_a_validation_with_n_below_30_fails(self):
        self.c.epoch_drop = set(range(90, 102))
        self.assertFailsWith("validation {east}: n=29 < 30")

    def test_late_drops_are_named_as_the_cause(self):
        self.c.epoch_drop = set(range(90, 102))
        self.c.metrics = "senf_sen2_late_dropped_total 12\n"
        self.assertFailsWith("validation {east}: n=29 < 30 (late drops 12)")

    def test_a_failed_phase_is_named(self):
        self.c.east_bad = "acc"
        self.assertFailsWith("validation {east}: FAIL")

    # nextgsim#809: a phase entered twice has two phase lines (one-of-one on
    # OpenShift, 2026-12-23: {west,east} n=48, 2 and 3, {east} n=2, 85 and 47).
    def test_a_phase_entered_twice_scores_on_all_its_lines(self):
        for k in (2, 38):
            with self.subTest(first=k):
                self.c = Capture()
                self.c.phase_split["{east}"] = k
                rc, got = self.run_arm("story")
                self.assertEqual(rc, 0, got)

    def test_a_fail_on_a_phases_first_line_is_seen(self):
        self.c.phase_split["{west,east}"] = 5
        self.c.first_edit["{west,east}"] = {"verdict": "FAIL"}
        self.c.write(self.d)
        with open(os.path.join(self.d, "senf.log")) as f:
            self.assertEqual(f.read().count("SENF validation phase={west,east} "), 2)
        self.c.write = lambda d: None
        self.assertFailsWith("validation {west,east}: ")

    def test_the_sum_is_over_all_lines_of_a_phase(self):
        self.c.phase_split["{east}"] = 2
        self.c.first_edit["{east}"] = {"n": 1}
        self.assertFailsWith("validation: phase line and epoch lines disagree: {east} says n=40")

    def test_no_assistance_refuses_a_pass_on_any_line(self):
        self.c.phase_split = {"{west}": 35, "{west,east}": 40, "{east}": 38}
        for phase in ("{west}", "{west,east}", "{east}", "searching"):
            self.c.phase_edit[phase] = {"verdict": "UNKNOWN"}
        self.assertFailsWith("no-assistance: validation passed without truth", arm="no-assistance")

    def test_an_identity_in_the_capture_fails(self):
        self.c.sen2.append({"arrivalMs": T0, "endpoint": "setup", "request": {"seneId": "imsi-999700000000001"},
                            "response": {}})
        self.assertFailsWith("identity in sen2/sen2-capture.jsonl: SUPI")

    def test_the_ue_ip_in_a_notify_fails(self):
        self.c.af.append((T0, "AF: noise"))
        self.c.write(self.d)
        with open(os.path.join(self.d, "af-notifies.jsonl"), "a") as f:
            f.write(json.dumps({"kind": "report", "role": "periodic", "body": {"reportId": 999, "objects": [], "note": "10.45.0.2"}, "tMs": T0}) + "\n")
        self.c.write = lambda d: None
        self.assertFailsWith("identity in af-notifies.jsonl: UE IPv4")

    # A k8s ue.log (#778): the overlays run nr_ue at warn, so its "with IP"
    # lines are gone and only tun::task's line names the address. Verbatim from
    # the first live OpenShift story run (nextgsim 5fd42d2c).
    K8S_TUN_LINE = ("2026-12-22T01:13:29.695392870Z \x1b[2m2026-12-22T01:13:29.695359Z\x1b[0m "
                    "\x1b[32m INFO\x1b[0m \x1b[2mnextgsim_ue::tun::task\x1b[0m\x1b[2m:\x1b[0m "
                    "Created TUN interface uesimtun0 for PSI 1 with address 10.45.0.2/255.255.255.0")

    def _k8s_ue_log(self, tun_line, leak):
        self.c.ue = [(ms, t) for ms, t in self.c.ue if "with IP" not in t]
        self.c.write(self.d)
        if tun_line:
            with open(os.path.join(self.d, "ue.log"), "a") as f:
                f.write(tun_line + "\n")
        if leak:
            with open(os.path.join(self.d, "af-notifies.jsonl"), "a") as f:
                f.write(json.dumps({"kind": "report", "role": "periodic", "body": {"reportId": 999, "objects": [], "note": "10.45.0.2"}, "tMs": T0}) + "\n")
        self.c.write = lambda d: None

    def test_a_k8s_ue_log_without_a_leak_passes(self):
        self._k8s_ue_log(self.K8S_TUN_LINE, leak=False)
        rc, got = self.run_arm()
        self.assertEqual((rc, got["verdict"]), (0, "PASS"), got)

    def test_the_ue_ip_from_the_tun_line_alone_is_scanned(self):
        self._k8s_ue_log(self.K8S_TUN_LINE, leak=True)
        self.assertFailsWith("identity in af-notifies.jsonl: UE IPv4")

    def test_without_an_address_line_the_ue_ip_is_not_known(self):
        # The control: with neither line, the scan cannot know the address, so
        # the same leak goes unseen (the k8s runs before #778).
        self._k8s_ue_log(None, leak=True)
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)

    def test_an_empty_scanned_file_fails(self):
        self.c.write(self.d)
        with open(os.path.join(self.d, "sen2", "sen2-capture.jsonl"), "w"):
            pass
        self.c.write = lambda d: None
        self.assertFailsWith("identity scan: sen2/sen2-capture.jsonl is empty")

    def test_no_echo_from_rls_is_named(self):
        self.c.write(self.d)
        rows_ = rows(os.path.join(self.d, "sen2", "sen2-capture.jsonl"))
        with open(os.path.join(self.d, "sen2", "sen2-capture.jsonl"), "w") as f:
            for r in rows_:
                if r["endpoint"] == "reports":
                    r["request"]["detections"] = [{"detectionId": 0, "rangeM": 70.0, "azDeg": -150.0, "elDeg": 1.0,
                                                   "sigma": {"rangeM": 0.5, "azDeg": 0.3, "elDeg": 0.3}}]
                f.write(json.dumps(r) + "\n")
        self.c.write = lambda d: None
        self.assertFailsWith("first echo from RLS: no SEN2 report from sene=west")

    def test_area_events_once_each(self):
        self.c.af.append((T0 + 55_000, f"AF: EVENT ENTERING obj={OID} sub=se-1"))
        self.assertFailsWith("S-E ENTERING obj=$OID seen 2 times")

    def test_east_reporting_before_activation_fails(self):
        self.c.east = [(T0 + 43_800, t) if "ACTIVATE" in t else (ms, t) for ms, t in self.c.east]
        self.assertFailsWith("east activation: east reported before its ACTIVATE")

    def test_a_setup_away_from_the_gnb_fails_the_frame(self):
        # 442a-frame: east senses from 3 m north of where it stands.
        self.c.sen2[1]["request"]["positionEnuM"]["n"] = -19
        self.assertFailsWith("frame: sene=east set up at (120.0, -19.0, 10.0)")

    def test_the_frame_reads_the_staged_config(self):
        os.makedirs(os.path.join(self.d, "config"))
        with open(os.path.join(self.d, "config", "gnb-east.yaml"), "w") as f:
            f.write("nci: 0x20\nsim_position: { x: 120, y: -19, z: 10 }\n")
        self.assertFailsWith("its gNB stands at (120.0, -19.0, 10.0)")

    def test_the_shipped_gnb_configs_name_the_built_in_positions(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config", "demo-d442a")
        for sene in ("west", "east"):
            with open(os.path.join(root, f"gnb-{sene}.yaml")) as f:
                self.assertEqual(s.sim_position(f.read()), s.SENES[sene], sene)

    def test_sim_position_reads_the_flow_and_block_forms(self):
        cases = {
            "sim_position: { x: 120, y: -22, z: 10 }\n": (120.0, -22.0, 10.0),
            "sim_position: {z: 10,x: 120 , y: -22}\n": (120.0, -22.0, 10.0),
            # A k8s ConfigMap's data block: everything indented, block form.
            "data:\n  gnb.yaml: |\n    nci: 0x20\n    sim_position:   # metres\n      x: 120\n"
            "      # the y axis\n      y: -22\n\n      z: 10\n    tac: 1\n": (120.0, -22.0, 10.0),
            # A nested one (a neighbour's) does not win over the gNB's own.
            "handover_neighbours:\n  - nci: 1\n    sim_position: { x: 9, y: 9, z: 9 }\n"
            "sim_position:\n  x: 0\n  y: 22\n  z: 10\n": (0.0, 22.0, 10.0),
            "sim_position:\n  x: 0\n  y: 22\ntac: 1\n  z: 10\n": None,
            "sim_position: { x: 0, y: 22 }\n": None,
            "# sim_position: { x: 0, y: 22, z: 10 }\n": None,
            "nci: 0x20\n": None,
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(s.sim_position(text), want)

    def _write_east_config(self, text):
        orig = self.c.write

        def write(d):
            orig(d)
            os.makedirs(os.path.join(d, "config"), exist_ok=True)
            with open(os.path.join(d, "config", "gnb-east.yaml"), "w") as f:
                f.write(text)
        self.c.write = write

    def test_the_frame_reads_a_k8s_block_form_config(self):
        # C8 (NextgCoreLab/nextgcore#2511) copies each gNB's YAML as mounted
        # (the ConfigMap's data key): the block form at column 0.
        orig = self.c.write

        def write(d):
            orig(d)
            os.makedirs(os.path.join(d, "config"), exist_ok=True)
            for sene, (x, y, z) in (("west", (0, 22, 10)), ("east", (120, -22, 10))):
                with open(os.path.join(d, "config", f"gnb-{sene}.yaml"), "w") as f:
                    f.write(f"nci: 0x10\nsim_position:\n  x: {x}\n  y: {y}\n  z: {z}\ntac: 1\n")
        self.c.write = write
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["gnb_positions_from"], {"west": "config", "east": "config"})
        shutil.rmtree(self.d)
        self.d = tempfile.mkdtemp(prefix="d442a-score-")
        self.c = Capture()
        self._write_east_config("data:\n  gnb.yaml: |\n    sim_position:\n      x: 120\n      y: -22\n"
                                "      z: 10\n")
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["gnb_positions_from"], {"west": "built-in", "east": "config"})
        self.c = Capture()
        self._write_east_config("sim_position:\n  x: 120\n  y: -19\n  z: 10\n")
        self.assertFailsWith("its gNB stands at (120.0, -19.0, 10.0)")

    def test_an_unreadable_gnb_config_is_a_harness_error(self):
        self._write_east_config("nci: 0x20\nsim_position: somewhere\n")
        rc, got = self.run_arm()
        self.assertEqual(rc, 3, got)
        self.assertIn("config/gnb-east.yaml names no sim_position the scorer can read", got["harness"])

    def test_run_json_sim_positions_win(self):
        # C8's run.json: whole metres as ints, read from each deployed config.
        self.c.facts["sim_positions"] = {"west": [0, 22, 10], "east": [120, -22, 10]}
        self._write_east_config("sim_position: { x: 1, y: 2, z: 3 }\n")
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["gnb_positions_from"], {"west": "run.json", "east": "run.json"})
        self.c = Capture()
        self.c.facts["sim_positions"] = {"east": [120, -19, 10]}
        self.assertFailsWith("its gNB stands at (120.0, -19.0, 10.0)")
        self.c = Capture()
        self.c.facts["sim_positions"] = {"east": [120, -22]}
        rc, got = self.run_arm()
        self.assertEqual(rc, 3, got)
        self.assertIn("run.json sim_positions.east is not [x, y, z]: [120, -22]", got["harness"])

    def test_a_missing_setup_in_the_capture_fails_the_frame(self):
        del self.c.sen2[1]
        self.assertFailsWith("frame: no SEN2 setup from sene=east in the capture")

    # ---- the controls --------------------------------------------------------

    def _east_fail(self, acc=None, cov=None):
        # East's first 20 epochs are off (acc) or overconfident (cov), so its
        # phase line FAILs with 21 of 41 hits against a floor of 37. A biased
        # east also fails the overlap's cov95 (16 of 46 against 42).
        self.c.east_bad = "acc" if acc else "cov"

    def test_biased_needs_an_acc_failure_in_east(self):
        self._east_fail(acc=20)
        rc, got = self.run_arm("biased")
        self.assertEqual(rc, 0, got)

    def test_biased_without_its_signature_fails(self):
        self.assertFailsWith("validation {east}: biased control not caught", arm="biased")

    def test_biased_with_a_passing_overlap_fails(self):
        # A biased east fuses into {west,east}: an overlap that PASSes means
        # the bias never reached it (calibration: cov95 0.0139).
        self._east_fail(acc=20)
        self.c.overlap_bias = False
        self.assertFailsWith("validation {west,east}: biased control not caught (cov95=46 floor=42 "
                             "verdict=PASS)", arm="biased")

    def test_biased_overlap_failing_on_acc_only_fails(self):
        # The overlap's signature is cov95; an acc-only FAIL is not it.
        self._east_fail(acc=20)
        self.c.phase_edit["{west,east}"] = {"cov95": 46, "acc_h": 10, "verdict": "FAIL"}
        self.assertFailsWith("validation {west,east}: biased control not caught", arm="biased")

    def test_an_unknown_phase_expectation_is_a_scorer_error(self):
        with self.assertRaisesRegex(ValueError, "unknown expectation"):
            s.check_phases(None, None, {"{east}": "PASS-or-any"})

    def test_each_arm_records_its_semimajor_ratio(self):
        # {east}/{west} median semiMajor: honest 1.0 (live story 0.99,
        # biased 0.96), overconfident 0.61 as live.
        for arm, bad, want in (("story", None, 1.0), ("biased", "acc", 1.0), ("overconfident", "cov", 0.61)):
            with self.subTest(arm=arm):
                self.c = Capture()
                self.c.east_bad = bad
                rc, got = self.run_arm(arm)
                self.assertEqual(rc, 0, got)
                self.assertEqual(got["facts"]["semimajor_east_over_west"], want)

    def test_overconfident_needs_a_cov_failure_in_east(self):
        self._east_fail(cov=20)
        rc, got = self.run_arm("overconfident")
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["east_validation"][0]["verdict"], "FAIL")
        self.assertFalse(got["facts"]["split"])
        # The false precision alone, with {east} passing, is a miss: what
        # validation did until nextgcore#2536.
        self.c = Capture()
        self.c.east_axes_scale = 0.61
        self.assertFailsWith("validation {east}: overconfident control not caught (cov95=41 floor=37 verdict=PASS)",
                             arm="overconfident")

    def test_overconfident_failing_on_acc_only_fails(self):
        self._east_fail(cov=20)
        self.c.phase_edit["{east}"] = {"cov95": 41, "acc_h": 10, "verdict": "FAIL"}
        self.assertFailsWith("validation {east}: overconfident control not caught (cov95=41", arm="overconfident")

    def test_overconfident_ratio_above_the_bound_fails(self):
        # 0.85 > 0.8: the halved sigmas did not reach senfd's output.
        self._east_fail(cov=20)
        self.c.east_axes_scale = 0.85
        self.assertFailsWith("overconfident control not caught: the false precision did not reach senfd's "
                             "output ({east}/{west} median semiMajor 0.85 > 0.8)", arm="overconfident")

    def test_overconfident_with_honest_ellipses_fails(self):
        # biased's capture scored as overconfident: the ellipses are honest.
        self._east_fail(acc=20)
        self.assertFailsWith("overconfident control not caught", arm="overconfident")

    def test_a_control_that_broke_tracking_is_named(self):
        self._east_fail(acc=20)
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        self.assertFailsWith("objectIds associated with truth: 2 (control broke tracking)", arm="biased")

    def test_runtime_switch_reads_the_bias_from_the_next_report(self):
        self._east_fail(acc=20)
        self.c.bias_east_from = T0 + 60_000
        self.c.facts["switch_ms"] = T0 + 60_000
        rc, got = self.run_arm("runtime-switch")
        self.assertEqual(rc, 0, got)
        before, after = got["facts"]["east_range_bias_before_after"]
        self.assertAlmostEqual(before, 0.0, places=6)
        self.assertAlmostEqual(after, 2.0, places=6)

    def test_runtime_switch_with_no_bias_fails(self):
        self._east_fail(acc=20)
        self.c.facts["switch_ms"] = T0 + 60_000
        self.assertFailsWith("runtime-switch: east's median range error", arm="runtime-switch")

    def test_hold_needs_a_prediction_failure(self):
        self.assertFailsWith("validation prediction: searching UNKNOWN, {west} PASS, {west,east} PASS, {east} PASS, "
                             "expected a FAIL",
                             arm="hold")
        self.c = Capture()
        self.c.predictions["{west,east}"] = (46, 12, 41, "FAIL")
        self.c.senf.append((T0 - 29_000, W + "nextgcore_senfd: Tracking: mode Hold (a demo arm, not the story)"))
        rc, got = self.run_arm("hold")
        self.assertEqual(rc, 0, got)

    def test_static_selection_refuses_a_selection_change(self):
        self.assertFailsWith("static-selection: 2 selection change(s)", arm="static-selection")

    def test_one_of_one_needs_a_ghost(self):
        self.assertFailsWith("one-of-one: no ghost confirmed", arm="one-of-one")
        self.c = Capture()
        self.c.ghost_epochs = 3
        self.c.senf.append((T0 - 29_000, W + "nextgcore_senfd: Tracking: mode OneOfOne (a demo arm, not the story)"))
        rc, got = self.run_arm("one-of-one")
        self.assertEqual(rc, 0, got)

    def test_per_sene_needs_two_associated_ids(self):
        self.assertFailsWith("objectIds associated with truth: 1", arm="per-sene")

    def _restarted(self, start=True, confirm=True, at=60_000, resume=8_000, oid=OID, mode="Honest"):
        """senf restarted `at` ms in: its second start line and the notifies
        stop; `resume` ms later (None: never) the AF has subscribed again and
        they resume with the drone as `oid`; (confirm) its new track is
        confirmed 6 s after the restart."""
        c = Capture()
        c.notifies_until = T0 + at
        c.resume_oid = oid
        if resume is not None:
            c.notifies_resume = T0 + at + resume
            c.af.append((T0 + at + resume - 1_010,
                         "AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND sub=sp-1 attempt=1/3"))
            c.af.append((T0 + at + resume - 1_000, f"AF: SUBSCRIBED sub={SP_RESUB} mode=periodic"))
            c.af.append((T0 + at + resume - 990, "AF: SUBSCRIBED sub=5e0b8d61c4a7f392 mode=event"))
        if start:
            c.senf.append((T0 + at, E + f"nextgcore_senfd: SENF started with no track state mode={mode} origin=set"))
        if confirm:
            c.senf.append((T0 + at + 6_000, E + f"nextgcore_senfd: track obj={oid} confirmed (seneId west)"))
        return c

    def test_senf_restart_needs_a_start_line_per_life(self):
        # Every start logs the line (nextgcore #2520): the healthy run's one
        # start line is not a restart.
        self.c = self._restarted(start=False)
        self.assertFailsWith("senf-restart: 1 'SENF started with no track state' line(s), one per life expected (2)",
                             arm="senf-restart")

    def test_senf_restart_tracks_the_drone_in_each_life_under_one_id(self):
        # senfd numbers from 1 in each life, so the drone is often the same
        # objectId twice: associated per life, it is two tracks in sequence
        # (over the whole run it would look like one).
        self.c = self._restarted()
        rc, got = self.run_arm("senf-restart")
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["associated_by_life"], [f"{OID}@life1", f"{OID}@life2"])
        self.assertGreater(got["facts"]["sp_notifies_after_restart"], 0)
        self.assertEqual(got["facts"]["associated"], [OID])

    def test_senf_restart_tracks_the_drone_in_each_life_under_two_ids(self):
        self.c = self._restarted(oid="1")
        rc, got = self.run_arm("senf-restart")
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["associated_by_life"], [f"{OID}@life1", "1@life2"])

    def test_senf_restart_needs_the_notifies_to_resume(self):
        # The AF never subscribes again (before nextgcore's resubscribe):
        # nothing is notified after the restart, so nothing is associated.
        self.c = self._restarted(resume=None)
        self.assertFailsWith("senf-restart: no 'AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND' then "
                             "'AF: SUBSCRIBED' in af.log (the AF did not subscribe again)",
                             arm="senf-restart")
        self.c = self._restarted(resume=None)
        self.assertFailsWith("senf-restart: no S-P notify under the re-subscription", arm="senf-restart")
        self.c = self._restarted(resume=None)
        self.assertFailsWith("senf-restart: objectIds associated with truth after the restart: 0",
                             arm="senf-restart")

    def test_senf_restart_a_new_subscription_without_resubscribing_is_not_a_life(self):
        # The control: the second subscription is there and reports, but the
        # AF never logged losing the first; it does not open a second life.
        self.c = self._restarted()
        self.c.af = [x for x in self.c.af if "RESUBSCRIBING" not in x[1]]
        self.assertFailsWith(f"senf-restart: S-P subscription(s) {SP_RESUB} logged with no 'AF: RESUBSCRIBING "
                             "after SUBSCRIPTION_NOT_FOUND' before", arm="senf-restart")
        self.c = self._restarted()
        self.c.af = [x for x in self.c.af if "RESUBSCRIBING" not in x[1]]
        self.assertFailsWith("senf-restart: no S-P notify under the re-subscription", arm="senf-restart")

    def test_senf_restart_a_spurious_subscription_in_the_first_life_fails(self):
        # A second periodic subscription inside the first life, with no
        # RESUBSCRIBING before it (the window-end race): never life 2.
        self.c = self._restarted()
        self.c.af.append((T0 + 20_000, "AF: SUBSCRIBED sub=77e1c0d2a9b84f36 mode=periodic"))
        rc, got = self.run_arm("senf-restart")
        self.assertEqual(rc, 1, got)
        self.assertEqual(got["fails"], ["senf-restart: S-P subscription(s) 77e1c0d2a9b84f36 logged with no "
                                        "'AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND' before"])
        self.assertEqual(got["facts"]["sp_subscriptions"],
                         {"first": "sp-1", "resubscribed": [SP_RESUB], "unexplained": ["77e1c0d2a9b84f36"]})

    def test_senf_restart_needs_a_track_after_the_restart(self):
        self.c = self._restarted(confirm=False)
        self.assertFailsWith(f"senf-restart: the truth-associated obj={OID}@life2 was not confirmed "
                             "after the second start",
                             arm="senf-restart")

    def test_senf_restart_needs_the_drone_tracked_before_it(self):
        # Two tracks associated before an 80 s restart (a second one at
        # 60-69 s) are not one drone in the first life.
        self.c = self._restarted(at=80_000)
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        self.assertFailsWith("senf-restart: objectIds associated with truth before the restart: 2",
                             arm="senf-restart")
        # The first life's track must be confirmed before the second start.
        self.c = self._restarted(oid="1")
        self.c.senf = [x for x in self.c.senf if f"track obj={OID} confirmed" not in x[1]]
        self.c.senf.append((T0 + 70_000, E + f"nextgcore_senfd: track obj={OID} confirmed (seneId west)"))
        self.assertFailsWith(f"senf-restart: the truth-associated obj={OID}@life1 was not confirmed "
                             "before the second start",
                             arm="senf-restart")

    # ---- mode-switch: senfd's pod replaced with its mode edited -----------

    def _switched(self, mode="PerSene", warn=True, twin="2", confirm_twin=True, **kw):
        """senfd's pod replaced 60 s in with mode `mode`: life 2 starts with
        that mode, (warn) its Tracking WARN, and tracks the drone as "1" and
        (twin) a second id, each confirmed 6 s after the second start."""
        c = self._restarted(oid="1", mode=mode, **kw)
        at = kw.get("at", 60_000)
        if warn:
            c.senf.append((T0 + at + 1, W + f"nextgcore_senfd: Tracking: mode {mode} (a demo arm, not the story)"))
        if twin is not None:
            c.resume_twin = twin
            if confirm_twin:
                c.senf.append((T0 + at + 6_000, E + f"nextgcore_senfd: track obj={twin} confirmed (seneId east)"))
        return c

    def test_mode_switch_tracks_one_id_honest_then_two_per_sene(self):
        self.c = self._switched()
        rc, got = self.run_arm("mode-switch")
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["start_modes"], ["Honest", "PerSene"])
        self.assertEqual(got["facts"]["associated_by_life"], [[f"{OID}@life1"], ["1@life2", "2@life2"]])
        self.assertGreater(got["facts"]["sp_notifies_after_restart"], 0)

    def test_mode_switch_needs_a_second_life(self):
        self.c = self._switched(start=False)
        self.assertFailsWith("mode-switch: 1 'SENF started with no track state' line(s), one per life expected (2)",
                             arm="mode-switch")

    def test_mode_switch_a_restart_without_the_edit_fails(self):
        # The control: the container restarted on the old (subPath) file, so
        # life 2 is honest again, with no WARN and one id.
        self.c = self._switched(mode="Honest", warn=False, twin=None)
        rc, got = self.run_arm("mode-switch")
        self.assertEqual(rc, 1, got)
        self.assertEqual(got["fails"], ["mode-switch: senf's start modes ['Honest', 'Honest'], expected "
                                        "['Honest', 'PerSene']",
                                        "mode-switch: senf tracking mode WARNs none, expected ['PerSene']",
                                        "mode-switch: objectIds associated with truth after the switch: 1, "
                                        "expected 2"])

    def test_mode_switch_needs_the_warn_once(self):
        self.c = self._switched(warn=False)
        self.assertFailsWith("mode-switch: senf tracking mode WARNs none, expected ['PerSene']", arm="mode-switch")
        self.c = self._switched()
        self.c.senf.append((T0 - 29_000, W + "nextgcore_senfd: Tracking: mode PerSene (a demo arm, not the story)"))
        self.assertFailsWith("mode-switch: senf tracking mode WARNs ['PerSene', 'PerSene'], expected ['PerSene']",
                             arm="mode-switch")

    def test_mode_switch_needs_two_ids_after_the_switch(self):
        self.c = self._switched(twin=None)
        self.assertFailsWith("mode-switch: objectIds associated with truth after the switch: 1, expected 2",
                             arm="mode-switch")

    def test_mode_switch_needs_one_id_before_the_switch(self):
        # A second track at 60-69 s, before an 80 s switch: life 1 was not
        # honest's one track.
        self.c = self._switched(at=80_000)
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        self.assertFailsWith("mode-switch: objectIds associated with truth before the switch: 2, expected 1",
                             arm="mode-switch")

    def test_mode_switch_needs_each_id_confirmed_in_its_life(self):
        self.c = self._switched(confirm_twin=False)
        self.assertFailsWith("mode-switch: obj=2@life2 not confirmed after the second start", arm="mode-switch")
        self.c = self._switched()
        self.c.senf = [x for x in self.c.senf if f"track obj={OID} confirmed" not in x[1]]
        self.c.senf.append((T0 + 70_000, E + f"nextgcore_senfd: track obj={OID} confirmed (seneId west)"))
        self.assertFailsWith(f"mode-switch: obj={OID}@life1 not confirmed before the second start",
                             arm="mode-switch")

    def test_mode_switch_needs_the_af_to_subscribe_again(self):
        self.c = self._switched(resume=None)
        self.assertFailsWith("mode-switch: no S-P notify under the re-subscription", arm="mode-switch")

    def test_no_assistance_refuses_assistance_and_a_pass(self):
        self.assertFailsWith("no-assistance: the AF sent assistance", arm="no-assistance")

    def test_east_restart_needs_a_second_setup_inside_both(self):
        self.assertFailsWith("east-restart: 1 SEN2 setup sene=east line(s), expected 2", arm="east-restart")
        self.c = Capture()
        self.c.east.append((T0 + 60_000, E + "SEN2 setup sene=east state=ACTIVE period_ms=100"))
        rc, got = self.run_arm("east-restart")
        self.assertEqual(rc, 0, got)
        self.c = Capture()
        self.c.east.append((T0 + 100_000, E + "SEN2 setup sene=east state=ACTIVE period_ms=100"))
        self.assertFailsWith("east-restart: the second setup is outside {west,east}", arm="east-restart")

    # ---- off and unlisted ----------------------------------------------------

    def _off(self, side):
        c = Capture()
        if side in ("gnb", "both"):
            # The Echo is the gNB demo: no report senses the drone, so the
            # AF's S-P reports carry no object.
            c.no_echo = True
        if side in ("senf", "both"):
            # senf's demo is its capture and assistance route; setups and the
            # Subscribe are platform behaviour and stay as in a healthy run.
            c.senf.append((T0 - 30_000, W + "nextgcore_senfd::capture: senf.sen2.capture_path "
                           "/var/lib/nextgcore/sen2.jsonl ignored: the SEN2 capture belongs to demo "
                           "d442a-senf-tracking, which is not built or not active"))
            c.no_capture = True
            c.sen2 = []
            c.senf = [x for x in c.senf if "SENF validation" not in x[1]]
            c.no_validation = True
        orig = c.write

        def write(d):
            orig(d)
            if side in ("senf", "both"):
                with open(os.path.join(d, "af.jsonl"), "w") as f:
                    f.writelines(json.dumps({"action": "assistance", "sub": "sp-1", "n": 10, "status": 404,
                                             "cause": "", "dropped": True, "tMs": T0 + 2000 + 1000 * k})
                                 + "\n" for k in range(3))
            if side in ("gnb", "both"):
                with open(os.path.join(d, "af-notifies.jsonl"), "w"):
                    pass
        c.write = write
        return c

    def test_each_off_side_passes_with_its_stimulus(self):
        for side in ("gnb", "senf", "both"):
            with self.subTest(side=side):
                shutil.rmtree(self.d)
                os.makedirs(self.d)
                self.c = self._off(side)
                rc, got = self.run_arm("off", side)
                self.assertEqual(rc, 0, got)

    def test_off_gnb_with_the_drone_sensed_fails(self):
        self.c = self._off("gnb")
        self.c.no_echo = False
        self.assertFailsWith("off: the drone was sensed with the gNB demo off (west, east)", arm="off",
                             off_side="gnb")

    def test_off_gnb_with_a_demo_line_fails(self):
        self.c = self._off("gnb")
        self.c.west.append((T0, E + "[demo:d442a-senf-tracking] SEN2 sensing mode=honest"))
        self.assertFailsWith("off: gnb-west ran the demo with it off", arm="off", off_side="gnb")

    def test_off_needs_the_base_sen2_setup_on_every_side(self):
        for side in ("gnb", "senf", "both"):
            with self.subTest(side=side):
                self.c = self._off(side)
                self.c.east = [x for x in self.c.east if "SEN2 setup" not in x[1]]
                self.assertFailsWith("off: no SEN2 setup sene=east (SEN2 is not the demo)", arm="off",
                                     off_side=side)

    def test_off_needs_the_af_subscribed_on_every_side(self):
        for side in ("gnb", "senf", "both"):
            with self.subTest(side=side):
                self.c = self._off(side)
                self.c.af = [(T0 - 9_000, "AF: SUBSCRIBE REFUSED mode=periodic status=404 cause=")]
                self.assertFailsWith("off: the AF did not subscribe, or was refused", arm="off",
                                     off_side=side)

    def test_off_with_no_motion_fails(self):
        self.c = self._off("gnb")
        self.c.ue = [x for x in self.c.ue if "motion" not in x[1]]
        self.assertFailsWith("positive stimulus: no Simulated motion started", arm="off", off_side="gnb")

    def test_off_gnb_with_a_track_fails(self):
        self.c = self._off("gnb")
        orig = self.c.write

        def write(d):
            orig(d)
            with open(os.path.join(d, "af-notifies.jsonl"), "w") as f:
                for n in self.c.notifies:
                    f.write(json.dumps(n) + "\n")
        self.c.write = write
        self.assertFailsWith("off: 1 truth-associated objectId(s)", arm="off", off_side="gnb")

    def test_off_senf_alone_still_tracks_the_drone(self):
        self.c = self._off("senf")
        orig = self.c.write

        def write(d):
            orig(d)
            with open(os.path.join(d, "af-notifies.jsonl"), "w"):
                pass
        self.c.write = write
        self.assertFailsWith("off: no truth-associated track with the gNB demo on", arm="off",
                             off_side="senf")

    def test_off_senf_needs_every_assistance_post_a_dropped_404(self):
        for status, dropped in ((404, False), (204, False), (500, True)):
            with self.subTest(status=status):
                self.c = self._off("senf")
                orig = self.c.write

                def write(d, orig=orig, status=status, dropped=dropped):
                    orig(d)
                    acts = rows(os.path.join(d, "af.jsonl"))
                    acts[-1].update(status=status, dropped=dropped)
                    with open(os.path.join(d, "af.jsonl"), "w") as f:
                        f.writelines(json.dumps(a) + "\n" for a in acts)
                self.c.write = write
                self.assertFailsWith("not all a dropped 404", arm="off", off_side="senf")
        self.c = self._off("senf")
        orig = self.c.write

        def write(d):
            orig(d)
            with open(os.path.join(d, "af.jsonl"), "w"):
                pass
        self.c.write = write
        self.assertFailsWith("off: assistance POSTs 0", arm="off", off_side="senf")

    def test_off_senf_with_a_validation_or_demo_line_fails(self):
        for line in ("nextgcore_senfd: SENF validation phase={west} n=39 acc_h=39/39 acc_v=39/39 "
                     "cov95=38/39 floor=35 verdict=PASS",
                     "nextgcore_senfd: SENF validation-prediction phase={west} n=24 within=24/24 floor=19 verdict=PASS",
                     f"nextgcore_senfd: SENF validation-epoch sub=sp-1 phase={{west}} t={rfc3339(T0 + 50_000)} "
                     f"drone=- truth_t=- err_h=- err_v=- acc_h=- acc_v=- cov95=-",
                     "nextgcore_senfd: [demo:d442a-senf-tracking] mode honest",
                     "nextgcore_demo: DEMO MODE ACTIVE: d442a-senf-tracking=honest"):
            with self.subTest(line=line):
                self.c = self._off("senf")
                self.c.senf.append((T0 + 50_000, E + line))
                self.assertFailsWith("off: senf logged a validation or demo-mode line", arm="off",
                                     off_side="senf")

    def test_off_senf_needs_senf_at_the_nrf(self):
        self.c = self._off("senf")
        self.c.senf = [x for x in self.c.senf if "registered with NRF" not in x[1]]
        self.assertFailsWith("off: senf did not register with the NRF", arm="off", off_side="senf")

    def test_off_senf_needs_the_capture_warn_and_no_capture(self):
        self.c = self._off("senf")
        self.c.senf = [x for x in self.c.senf if "capture_path" not in x[1]]
        self.assertFailsWith("off: capture opened False, WARN False, 0 captured lines", arm="off",
                             off_side="senf")
        self.c = self._off("senf")
        self.c.senf.append((T0 - 29_000, E + "nextgcore_senfd: SEN2 capture to /var/lib/nextgcore/sen2.jsonl "
                            "(at most 2 files of 1048576 bytes)"))
        self.assertFailsWith("off: capture opened True, WARN True", arm="off", off_side="senf")
        self.c = self._off("senf")
        orig = self.c.write

        def write(d):
            orig(d)
            with open(os.path.join(d, "sen2", "sen2.jsonl"), "w") as f:
                f.write(json.dumps({"arrivalMs": T0, "endpoint": "setup", "request": {}}) + "\n")
        self.c.write = write
        self.assertFailsWith("off: capture opened False, WARN True, 1 captured lines", arm="off",
                             off_side="senf")

    def test_unlisted_needs_a_403(self):
        self.c.east = [(T0 - 19_000, W + "SEN2 setup failed sene=east-unlisted: 403 Forbidden: SENE_NOT_ALLOWED")]
        rc, got = self.run_arm("unlisted")
        self.assertEqual(rc, 0, got)
        self.c = Capture()
        self.c.east = [(T0 - 19_000, W + "SEN2 setup failed sene=east-unlisted: 500 INSUFFICIENT_RESOURCES")]
        self.assertFailsWith("unlisted: expected 403", arm="unlisted")

    # ---- the tracking modes and the split controls ----------------------------

    def test_each_tracking_arm_needs_its_warn_once(self):
        for arm, mode in (("per-sene", "PerSene"), ("hold", "Hold"), ("one-of-one", "OneOfOne")):
            self.c = Capture()
            self.assertFailsWith(f"senf tracking mode: no Tracking WARN, expected [{mode}]", arm=arm)

    def test_the_story_refuses_a_tracking_warn(self):
        self.c.senf.append((T0 - 29_000, W + "nextgcore_senfd: Tracking: mode PerSene (a demo arm, not the story)"))
        self.assertFailsWith("senf tracking mode ['PerSene'] in a story arm")

    def test_overconfident_may_split_the_drone(self):
        self._east_fail(cov=20)
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        rc, got = self.run_arm("overconfident")
        self.assertEqual(rc, 0, got)
        self.assertTrue(got["facts"]["split"])

    def test_static_selection_needs_its_line(self):
        self.c.senf = [x for x in self.c.senf if "SENF selection active" not in x[1]]
        self.assertFailsWith("static-selection: no 'SENF selection mode=static-selection' line", arm="static-selection")
        self.c = Capture()
        self.c.senf = [x for x in self.c.senf if "SENF selection active" not in x[1]]
        self.c.senf.append((T0 - 29_000, E + "nextgcore_senfd: SENF selection mode=static-selection: every SenE stays active"))
        rc, got = self.run_arm("static-selection")
        self.assertEqual(rc, 0, got)

    def test_a_searching_selection_and_an_unknown_verdict_are_read(self):
        m = s.SELECTION.search("SENF selection active={east}->searching obj=- reason=track-lost")
        self.assertEqual((m.group(1), m.group(2), m.group(3)), ("{east}", "searching", "-"))
        self.c.phase_edit["{east}"] = {"verdict": "UNKNOWN"}
        self.assertFailsWith("validation {east}: UNKNOWN")

    # ---- the per-epoch check against senfd (2026-12-18) -----------------------

    def test_the_per_epoch_verdicts_are_reproduced(self):
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        ep = got["facts"]["epochs"]
        self.assertEqual(ep["{west}"]["scorer_matched"], ep["{west}"]["senf_matched"])
        self.assertEqual(sum(c["reported"] for c in ep.values()), 131)

    def test_a_per_epoch_disagreement_fails_and_names_the_epoch(self):
        self.c.epoch_edit[50] = {"cov95": "0"}
        self.assertFailsWith(f"validation-epoch: scorer and senf disagree: cov95 at t={T0 + 50_000} obj={OID}")

    def test_no_epoch_line_fails(self):
        self.c.epoch_drop = set(range(131))
        self.assertFailsWith("validation-epoch: no SENF validation-epoch line")

    def test_two_unpaired_epochs_per_phase_pass_and_three_fail(self):
        no_truth = {k: "-" for k in ("truth_t", "err_h", "err_v", "acc_h", "acc_v", "cov95")}
        for k in (129, 130):  # the run's end: senfd got no truth for them
            self.c.epoch_edit[k] = dict(no_truth)
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.c = Capture()
        for k in (10, 11, 12):
            self.c.epoch_edit[k] = dict(no_truth)
        self.assertFailsWith("validation-epoch: unpaired epochs {west} 3 > 2")

    def test_a_truth_time_that_is_not_the_epochs_own_fails(self):
        # A senfd from before nextgcore#2536 names the nearest sample's time.
        self.c.epoch_edit[60] = {"truth_t": rfc3339(T0 + 60_300)}
        self.assertFailsWith(f"truth_t at t={T0 + 60_000} obj={OID}: senf {T0 + 60_300}, not the epoch's own time")

    def test_a_phase_line_that_is_not_the_sum_of_its_epoch_lines_fails(self):
        self.c.phase_edit["{west}"] = {"n": 39, "acc_h": 39}
        self.assertFailsWith("validation: phase line and epoch lines disagree: {west} says n=39 acc_h=39 "
                             "acc_v=40 cov95=40 no_drone=0 no_truth=0 no_velocity=0, its epoch lines n=40 "
                             "acc_h=40 acc_v=40 cov95=40 no_drone=0 no_truth=0 no_velocity=0")
        self.c = Capture()
        self.c.epoch_edit[50] = {"acc_v": "0"}
        self.c.phase_edit["{west,east}"] = {"acc_v": 46}
        self.assertFailsWith("{west,east} says n=46 acc_h=46 acc_v=46 cov95=46 no_drone=0 no_truth=0 "
                             "no_velocity=0, its epoch lines n=46 acc_h=46 acc_v=45 cov95=46")
        for key, line in (("no_drone", {"drone": "-", "truth_t": "-"}), ("no_truth", {"truth_t": "-"}),
                          ("no_velocity", {})):
            with self.subTest(reason=key):
                # The epoch becomes unmatched for this reason; the phase line
                # keeps counting it as matched.
                self.c = Capture()
                self.c.epoch_edit[20] = dict(line, err_h="-", err_v="-", acc_h="-", acc_v="-", cov95="-")
                self.c.phase_edit["{west}"] = {"n": 40, "acc_h": 40, "acc_v": 40, "cov95": 40, key: 0}
                self.assertFailsWith(f"{{west}} says n=40 acc_h=40 acc_v=40 cov95=40")
        self.c = Capture()
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertIn("phase {west} n=40 acc_h=40 acc_v=40 cov95=40 no_drone=0 no_truth=0 no_velocity=0",
                      text(os.path.join(self.d, "phases.txt")))

    def test_a_no_velocity_epoch_is_left_unmatched_on_both_sides(self):
        self.c.no_velocity_ks = {20, 21, 22}
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertIn("phase {west} n=37 acc_h=37 acc_v=37 cov95=37 no_drone=0 no_truth=0 no_velocity=3",
                      text(os.path.join(self.d, "phases.txt")))
        # senf scored an epoch whose object has no velocity: a disagreement.
        self.c = Capture()
        self.c.no_velocity_ks = {20}
        self.c.epoch_edit[20] = {"err_h": "0.361", "err_v": "0.000", "acc_h": "1", "acc_v": "1", "cov95": "1"}
        self.assertFailsWith(f"no_velocity at t={T0 + 20_000} obj={OID}: scorer no_velocity, senf values")
        # senf left an epoch with a velocity unmatched as no_velocity.
        self.c = Capture()
        self.c.epoch_edit[20] = {"err_h": "-", "err_v": "-", "acc_h": "-", "acc_v": "-", "cov95": "-"}
        self.assertFailsWith(f"no_velocity at t={T0 + 20_000} obj={OID}: scorer values, senf no_velocity")

    def test_the_split_arms_score_with_senfs_per_phase_drone(self):
        # senf's cumulative association picks the split id 9 for {west,east}:
        # its epochs name 9 where 9 is present and drone=- elsewhere.
        self._east_fail(cov=20)
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        self.c.split = (60, 60 + s.TRUTH_ASSOCIATION_M, 9)
        rc, got = self.run_arm("overconfident")
        self.assertEqual(rc, 0, got)
        self.assertTrue(got["facts"]["split"])
        self.assertIn(f"phase {{west,east}} n={s.TRUTH_ASSOCIATION_M} acc_h=0", text(os.path.join(self.d, "phases.txt")))
        # A wrong verdict on the split id is still caught, in both split arms.
        for arm, mode in (("overconfident", None), ("one-of-one", "OneOfOne")):
            with self.subTest(arm=arm):
                self.c = Capture()
                self._east_fail(cov=20)
                self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
                self.c.split = (60, 60 + s.TRUTH_ASSOCIATION_M, 9)
                self.c.ghost_epochs = s.TRUTH_ASSOCIATION_M
                self.c.epoch_edit[61] = {"acc_h": "1"}
                if mode:
                    self.c.senf.append((T0 - 29_000, W + f"nextgcore_senfd: Tracking: mode {mode} (a demo arm, "
                                                         "not the story)"))
                self.assertFailsWith(f"acc_h at t={T0 + 61_000} obj=9: scorer 0, senf 1", arm=arm)

    # ---- the prediction lines (C5b2c's final grammar) -------------------------

    def test_the_prediction_line_is_read_per_phase(self):
        m = s.PREDICTION.search("nextgcore_senfd: SENF validation-prediction phase={west,east} n=46 "
                                "within=45/46 floor=41 verdict=UNKNOWN")
        self.assertEqual((m.group(1), m.group(2), m.group(3), m.group(5), m.group(6)),
                         ("{west,east}", "46", "45", "41", "UNKNOWN"))
        self.assertIsNone(s.PREDICTION.search("SENF validation prediction n=46 within=45/46 floor=41 verdict=PASS"))
        for line in ("SENF validation-prediction phase={east} n=1 within=1/1 floor=0 verdict=PASS",
                     "SENF validation-epoch sub=sp-1 phase={east} t=x drone=- truth_t=-",
                     "SENF validation phase={east} n=1"):
            self.assertIsNotNone(s.SENF_VALIDATION.search(line), line)

    def test_the_story_needs_no_prediction_fail_and_a_pass(self):
        self.c.predictions["{east}"] = (20, 3, 15, "FAIL")
        self.assertFailsWith("validation prediction: searching UNKNOWN, {west} PASS, {west,east} PASS, {east} FAIL, "
                             "expected no FAIL and a PASS")
        self.c = Capture()
        for ph in self.c.predictions:
            self.c.predictions[ph] = (0, 0, 0, "UNKNOWN")
        self.assertFailsWith("validation prediction: searching UNKNOWN, {west} UNKNOWN, {west,east} UNKNOWN, "
                             "{east} UNKNOWN, expected no FAIL and a PASS")
        self.c = Capture()
        self.c.predictions["{west}"] = (3, 3, 0, "UNKNOWN")
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.assertEqual(got["facts"]["prediction"], "searching UNKNOWN, {west} UNKNOWN, {west,east} PASS, {east} PASS")

    # ---- the truth rule and the alignment (the C5b2c golden rows) -------------

    def test_truth_is_on_the_line_between_the_samples_around_it(self):
        tr = [(1000, 0.0, -2.0, 30.0), (2000, 1.0, 2.0, 30.0), (3200, 2.2, 2.0, 30.0), (4401, 9.0, 9.0, 9.0)]
        self.assertEqual(s.truth_at(tr, 1000), (0.0, -2.0, 30.0))  # a sample's own
        self.assertEqual(s.truth_at(tr, 2000), (1.0, 2.0, 30.0))
        self.assertEqual(s.truth_at(tr, 1250), (0.25, -1.0, 30.0))
        self.assertIsNotNone(s.truth_at(tr, 2600))  # a 1.2 s gap
        self.assertIsNone(s.truth_at(tr, 3201))  # a 1.201 s gap
        self.assertEqual(s.truth_at(tr, 4401), (9.0, 9.0, 9.0))
        self.assertIsNone(s.truth_at(tr, 999))  # never extrapolated
        self.assertIsNone(s.truth_at(tr, 4402))
        self.assertIsNone(s.truth_at([], 1000))

    def test_an_extra_sample_at_a_take_off_puts_the_truth_on_the_real_path(self):
        # nextgsim#825: the UE adds a sample when its velocity changes, here a
        # 2.5 m/s take-off at 1900, 100 ms before the next heartbeat's sample.
        heartbeats = [(1000, 0.0, 0.0, 30.0), (2000, 0.25, 0.0, 30.0), (3000, 2.75, 0.0, 30.0)]
        both = sorted(heartbeats + [(1900, 0.0, 0.0, 30.0)])
        self.assertEqual(s.truth_at(both, 1500), (0.0, 0.0, 30.0))
        self.assertEqual(s.truth_at(both, 1900), (0.0, 0.0, 30.0))
        self.assertAlmostEqual(s.truth_at(both, 1960)[0], 0.15)
        # Every other time reads as before.
        for t in (1000, 2000, 2400, 3000):
            self.assertEqual(s.truth_at(both, t), s.truth_at(heartbeats, t))

    # senfd's alignment.rs has the same rows (the_golden_rows_g1_to_g8_2536).
    GOLDEN = {
        # row: (theta, truth, err_h, err_v, q, acc_h, acc_v, cov95); the
        # object is at (10, 20, 30) with a 2, b 1, h 3.
        "G1": (90, (10.6, 20.3, 30.4), 0.6708203932499369, 0.4, 0.18 + 0.16 / 9, True, True, True),
        "G2": (90, (11.999, 20, 30), 1.999, 0, 0.99900025, False, True, True),
        "G3": (90, (12.001, 20, 30), 2.001, 0, 1.00100025, False, True, False),
        "G4": (0, (11.5, 20, 30), 1.5, 0, 2.25, False, True, False),
        "G5": (90, (10, 20, 32.999), 0, 2.999, (2.999 / 3) ** 2, True, False, True),
        "G6": (90, (11.6, 20, 32.1), 1.6, 2.1, 1.13, False, False, False),
        "G7": (90, (11.2, 20, 32.1), 1.2, 2.1, 0.85, False, False, True),
        "G8": (45, (11.4, 21.4, 30), 1.979898987322333, 0, 0.98, False, True, True),
    }

    def _golden_object(self, theta=90, **over):
        kw = dict({"a": 2.0, "b": 1.0, "theta": theta, "h": 3.0, "h_speed": 9.0, "bearing": 90, "s_mps": 0.4}, **over)
        return s.decode_object(wire_object("1", (10.0, 20.0, 30.0), T0, **kw))

    def test_the_golden_rows_g1_to_g8(self):
        for row, (theta, truth, eh, ev, q, ah, av, cov) in self.GOLDEN.items():
            with self.subTest(row=row):
                obj = self._golden_object(theta)
                # The ENU round trip through the GAD wire form is exact to ~1e-9 m;
                # the rule itself is checked on the exact position.
                self.assertLess(s.dist(obj["p"], (10.0, 20.0, 30.0)), 1e-6)
                obj["p"] = (10.0, 20.0, 30.0)
                got = s.align_check(obj, truth)
                self.assertAlmostEqual(got["err_h"], eh, delta=1e-9)
                self.assertAlmostEqual(got["err_v"], ev, delta=1e-9)
                self.assertAlmostEqual(got["q"], q, delta=1e-9)
                self.assertEqual((got["acc_h"], got["acc_v"], got["cov95"]), (ah, av, cov))

    def test_the_velocity_and_its_accuracy_do_not_move_the_verdict(self):
        # Until nextgcore#2536 the estimate moved along its velocity and the
        # ellipse grew by velocityAccuracyMps x |dt|.
        obj = self._golden_object(h_speed=90.0, s_mps=50.0)
        self.assertFalse(s.align_check(obj, (12.001, 20, 30))["cov95"])

    def test_the_geodetic_golden_row_g9(self):
        # senfd's G9: a wire object about the demo's origin, decoded from its
        # own lat/lon/alt.
        o = wire_object("1", (0.0, 0.0, 0.0), T0, a=1.8, b=0.9, theta=80, h=2.5, h_speed=3.6, bearing=90,
                        v_speed=0.72, v_dir="DOWNWARD", s_mps=0.3)
        o["location"]["point"] = {"lat": 37.56646305866772, "lon": 126.97839842700748}
        o["location"]["altitude"] = 30.000098331831396
        obj = s.decode_object(o)
        for got, want in zip(obj["p"], (35.2, -4.1, 30.0)):
            self.assertAlmostEqual(got, want, delta=2e-9)
        got = s.align_check(obj, (35.4, -4.0, 29.5))
        self.assertAlmostEqual(got["err_h"], 0.2236067994062, delta=1e-9)
        self.assertAlmostEqual(got["err_v"], 0.499999999497, delta=1e-9)
        self.assertEqual((got["acc_h"], got["acc_v"], got["cov95"]), (True, True, True))
        # The test's own inverse lands on the same point.
        lat, lon, alt = enu_to_geo((35.2, -4.1, 30.0))
        self.assertAlmostEqual(lat, 37.56646305866772, delta=1e-12)
        self.assertAlmostEqual(lon, 126.97839842700748, delta=1e-12)
        self.assertAlmostEqual(alt, 30.000098331831396, delta=1e-6)

    def test_the_wire_decode(self):
        obj = self._golden_object()
        self.assertEqual(obj["t"], T0)
        self.assertEqual((obj["a"], obj["b"], obj["h"], obj["has_v"]), (2.0, 1.0, 3.0, True))
        self.assertAlmostEqual(obj["theta"], math.radians(90), delta=1e-12)
        self.assertFalse(self._golden_object(h_speed=None)["has_v"])
        self.assertIsNone(self._golden_object(h_speed="fast"))
        self.assertIsNone(s.decode_object({"objectId": "1", "positionEnuM": {"e": 0, "n": 0, "u": 0}}))
        bad = wire_object("1", (0.0, 0.0, 0.0), T0)
        bad["timestampOfLocationEstimate"] = "yesterday"
        self.assertIsNone(s.decode_object(bad))

    def test_the_association_gate_uses_the_joint_95_scale(self):
        # semiMajor 2.7955 is 1-sigma 1 m: a 5 m miss is d2 25, the gate's edge.
        body = {"objects": [wire_object("1", (0.0, 0.0, 30.0), T0, a=2.7955, b=2.7955, h=2.7955)]}
        (_, gate), = s.objects_of(body)
        self.assertAlmostEqual(gate((4.99, 0.0, 30.0)), 4.99 ** 2, delta=1e-6)
        self.assertLess(gate((0.0, 4.99, 30.0)), s.TRUTH_GATE_D2)
        self.assertGreater(gate((0.0, 0.0, 35.01)), s.TRUTH_GATE_D2)

    # ---- the encodings ---------------------------------------------------------

    def test_a_gad_object_is_read_about_the_origin(self):
        lat, lon = 37.5665 + 30 / 111_000, 126.9780 + 40 / 88_200
        body = {"objects": [{"objectId": "uav", "location": {
            "shape": "POINT_ALTITUDE_UNCERTAINTY", "point": {"lat": lat, "lon": lon}, "altitude": 30.0,
            "uncertaintyEllipse": {"semiMajor": 2.0, "semiMinor": 2.0, "orientationMajor": 0},
            "uncertaintyAltitude": 2.0, "confidence": 95}}]}
        (oid, gate), = s.objects_of(body)
        e, n, u = s.geodetic_to_enu(lat, lon, 30.0)
        self.assertEqual(oid, "uav")
        self.assertLess(gate((e, n, u)), 1e-9)
        self.assertLess(gate((e + 1.0, n, u)), s.TRUTH_GATE_D2)
        self.assertGreater(gate((e + 6.0, n, u)), s.TRUTH_GATE_D2)

    def test_the_enu_round_trip_at_the_origin(self):
        self.assertTrue(all(abs(v) < 1e-6 for v in s.geodetic_to_enu(*s.ORIGIN)))

    def test_a_polar_detection_maps_back_to_enu(self):
        sene, p = (120.0, -22.0, 10.0), (80.0, 0.0, 30.0)
        got = s.detection_enu(sene, polar(sene, p))
        self.assertLess(s.dist(got, p), 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=1)
