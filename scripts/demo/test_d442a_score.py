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
        self.no_echo = False
        self.no_capture = False
        # The validation-epoch lines: (k -> dict of overrides), and k to drop.
        self.epoch_edit = {}
        self.epoch_drop = set()
        self.build()

    def build(self):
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
        for phase, n, t in (("{west}", 39, 43_400), ("{west,east}", 46, 90_000), ("{east}", 40, 130_000)):
            self.senf.append((T0 + t, E + f"nextgcore_senfd: SENF validation phase={phase} n={n} acc_h={n}/{n} acc_v={n}/{n} cov95={n - 1}/{n} floor={n - 4} verdict=PASS"))
        self.senf.append((T0 + 130_100, E + "nextgcore_senfd: SENF validation prediction n=46 within=45/46 floor=41 verdict=PASS"))
        for sene, nci, (e, n, u) in (("west", 16, (0, 22, 10)), ("east", 32, (120, -22, 10))):
            self.sen2.append({"arrivalMs": T0 - 19_000, "endpoint": "setup",
                              "request": {"seneId": sene, "nci": nci, "positionEnuM": {"e": e, "n": n, "u": u}},
                              "response": {"state": "IDLE"}})

    def epochs(self):
        for k in range(0, 131):
            yield T0 + k * 1000, drone_at(k)

    def write(self, d):
        for t, p in self.epochs():
            self.truth.append({"t_ms": t, "x": int(round(p[0])), "y": int(p[1]), "z": int(p[2])})
        for k, (t, p) in enumerate(self.epochs()):
            objs = []
            moving = 20 <= k < 110
            vel = {"h_speed": 3.6 if moving else 0.0, "bearing": 90 if moving else 0}
            if k >= 4:
                objs.append(wire_object(OID, (p[0] + 0.3, p[1] - 0.2, p[2]), t, **vel))
            if self.ghost_epochs and 10 <= k < 10 + self.ghost_epochs:
                objs.append(wire_object(8, (p[0] + 1.0, p[1], p[2]), t, **vel))
            if self.extra_track_epochs and 60 <= k < 60 + self.extra_track_epochs:
                objs.append(wire_object(9, (p[0], p[1] + 1.5, p[2]), t, **vel))
            if k not in self.epoch_drop:
                line = {"sub": "sp-1", "phase": phase_at(k), "t": rfc3339(t), "drone": OID if k >= 4 else "-",
                        "truth_t": rfc3339(t) if k >= 4 else "-", "err_h": "0.361" if k >= 4 else "-",
                        "err_v": "0.000" if k >= 4 else "-", "acc_h": "1" if k >= 4 else "-",
                        "acc_v": "1" if k >= 4 else "-", "cov95": "1" if k >= 4 else "-"}
                line.update(self.epoch_edit.get(k, {}))
                self.senf.append((t + 40, E + "nextgcore_senfd: SENF validation-epoch " + " ".join(
                    f"{key}={line[key]}" for key in ("sub", "phase", "t", "drone", "truth_t", "err_h", "err_v",
                                                     "acc_h", "acc_v", "cov95"))))
            self.notifies.append({"kind": "report", "role": "periodic", "sub": "sp-1", "correlationId": "c",
                                  "status": 204, "body": {"reportId": k, "objects": objs}, "tMs": t + 30})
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
        for part in ("phase {west} n=39", "late_dropped 0", "ghosts 0", "t_subscribe_minus_t_ue_start_ms -9000"):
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
        self.c.senf = [(ms, t.replace("phase={east} n=40", "phase={east} n=29")) for ms, t in self.c.senf]
        self.assertFailsWith("validation {east}: n=29 < 30")

    def test_late_drops_are_named_as_the_cause(self):
        self.c.senf = [(ms, t.replace("phase={east} n=40", "phase={east} n=29")) for ms, t in self.c.senf]
        self.c.metrics = "senf_sen2_late_dropped_total 12\n"
        self.assertFailsWith("validation {east}: n=29 < 30 (late drops 12)")

    def test_a_failed_phase_is_named(self):
        self.c.senf = [(ms, t.replace("{east} n=40 acc_h=40/40", "{east} n=40 acc_h=20/40").replace(
            "floor=36 verdict=PASS", "floor=36 verdict=FAIL")) for ms, t in self.c.senf]
        self.assertFailsWith("validation {east}: FAIL")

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

    def test_a_missing_setup_in_the_capture_fails_the_frame(self):
        del self.c.sen2[1]
        self.assertFailsWith("frame: no SEN2 setup from sene=east in the capture")

    # ---- the controls --------------------------------------------------------

    def _east_fail(self, acc=None, cov=None):
        def edit(t):
            if "phase={east}" not in t:
                return t
            if acc:
                t = t.replace("acc_h=40/40", f"acc_h={acc}/40")
            if cov:
                t = t.replace("cov95=39/40", f"cov95={cov}/40")
            return t.replace("verdict=PASS", "verdict=FAIL")
        self.c.senf = [(ms, edit(t)) for ms, t in self.c.senf]

    def test_biased_needs_an_acc_failure_in_east(self):
        self._east_fail(acc=20)
        rc, got = self.run_arm("biased")
        self.assertEqual(rc, 0, got)

    def test_biased_without_its_signature_fails(self):
        self.assertFailsWith("validation {east}: biased control not caught", arm="biased")

    def test_overconfident_needs_a_cov_failure_in_east(self):
        self._east_fail(cov=20)
        rc, got = self.run_arm("overconfident")
        self.assertEqual(rc, 0, got)
        self._east_fail(acc=20)

    def test_overconfident_with_an_acc_failure_only_fails(self):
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
        self.assertFailsWith("validation prediction: PASS, expected FAIL", arm="hold")
        self.c = Capture()
        self.c.senf = [(ms, t.replace("prediction n=46 within=45/46 floor=41 verdict=PASS",
                                      "prediction n=46 within=12/46 floor=41 verdict=FAIL")) for ms, t in self.c.senf]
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

    def test_senf_restart_needs_its_line_and_two_ids(self):
        self.c.extra_track_epochs = s.TRUTH_ASSOCIATION_M
        self.assertFailsWith("senf-restart: no 'SENF started with no track state'", arm="senf-restart")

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
                     "nextgcore_senfd: SENF validation prediction n=46 within=45/46 floor=41 verdict=PASS",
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
        self.c.senf = [(ms, t.replace("phase={east} n=40", "phase={east} n=40").replace(
            "floor=36 verdict=PASS", "floor=36 verdict=UNKNOWN")) for ms, t in self.c.senf]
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

    def test_one_unpaired_epoch_per_phase_passes_and_two_fail(self):
        self.c.epoch_edit[10] = {"truth_t": "-", "acc_h": "-", "acc_v": "-", "cov95": "-"}
        rc, got = self.run_arm()
        self.assertEqual(rc, 0, got)
        self.c = Capture()
        for k in (10, 11):
            self.c.epoch_edit[k] = {"truth_t": "-", "acc_h": "-", "acc_v": "-", "cov95": "-"}
        self.assertFailsWith("validation-epoch: unpaired epochs {west} 2 > 1")

    def test_an_epoch_matched_to_another_truth_sample_is_unpaired(self):
        for k in (60, 61):
            self.c.epoch_edit[k] = {"truth_t": rfc3339(T0 + k * 1000 - 1000)}
        self.assertFailsWith("validation-epoch: unpaired epochs {west,east} 2 > 1")

    # ---- the truth rule and the alignment (the C5b2c golden rows) -------------

    def test_truth_is_the_nearest_sample_within_600_ms_never_interpolated(self):
        tr = [(1000, 0.0, 0.0, 0.0), (2300, 13.0, 0.0, 0.0)]
        self.assertEqual(s.truth_sample(tr, 1600), (1000, (0.0, 0.0, 0.0)))
        self.assertIsNone(s.truth_sample(tr, 1601))  # 601 from 1000, 699 from 2300
        self.assertEqual(s.truth_sample(tr, 1700), (2300, (13.0, 0.0, 0.0)))  # 600 from 2300
        self.assertIsNone(s.truth_sample(tr, 1699))
        self.assertIsNone(s.truth_sample(tr, 1650))  # the 1.3 s gap's middle: 650 from each
        self.assertEqual(s.truth_sample(tr, 400), (1000, (0.0, 0.0, 0.0)))
        self.assertIsNone(s.truth_sample(tr, 399))
        self.assertEqual(s.truth_sample(tr, 2900), (2300, (13.0, 0.0, 0.0)))
        self.assertIsNone(s.truth_sample(tr, 2901))
        tie = [(1000, 1.0, 0.0, 0.0), (2000, 2.0, 0.0, 0.0)]
        self.assertEqual(s.truth_sample(tie, 1500)[0], 1000)

    GOLDEN = {
        # row: (overrides, dt_ms, T, err_h, err_v, (a', b', h'), q, acc_h, acc_v, cov95)
        "G1": ({}, 0, (10.6, 20.3, 30.4), 0.6708203932499369, 0.4, (2, 1, 3), 0.18, True, True, True),
        "G2": ({}, 500, (11.25, 20, 30), 0, 0, (2.2, 1.2, 3.2), 0, True, True, True),
        "G3": ({}, -600, (8.5, 20.5, 30.2), 0.5, 0.2, (2.24, 1.24, 3.24), 0.16259105098855361, True, True, True),
        "G4": ({"v_speed": 3.6, "v_dir": "DOWNWARD"}, 400, (11, 20, 29.6), 0, 0, (2.16, 1.16, 3.16), 0,
               True, True, True),
        "G5": ({"theta": 0}, 250, (10.625, 22.099, 30), 2.099, 0, (2.1, 1.1, 3.1), 0.9990478458049888,
               False, True, True),
        "G6": ({"theta": 0}, 250, (10.625, 22.101, 30), 2.101, 0, (2.1, 1.1, 3.1), 1.0009526077097497,
               False, True, False),
        "G7": ({"theta": 0}, 250, (10.625, 20, 33.101), 0, 3.101, (2.1, 1.1, 3.1), 0, True, False, False),
        "G8": ({"bearing": 45}, 600, (11.068039068986494, 21.053229579492744, 30), 0.010471954245671721, 0,
               (2.24, 1.24, 3.24), 4.676044294899228e-05, True, True, True),
    }

    def _golden_object(self, over):
        kw = {"a": 2.0, "b": 1.0, "theta": 90, "h": 3.0, "h_speed": 9.0, "bearing": 90, "v_speed": 0.0,
              "v_dir": "UPWARD", "s_mps": 0.4}
        kw.update(over)
        return s.decode_object(wire_object("1", (10.0, 20.0, 30.0), T0, **kw))

    def test_builder_pcc_golden_rows(self):
        for row, (over, dtm, truth, eh, ev, grown, q, ah, av, cov) in self.GOLDEN.items():
            with self.subTest(row=row):
                obj = self._golden_object(over)
                # The ENU round trip through the GAD wire form is exact to ~1e-9 m;
                # the rule itself is checked on the exact position.
                self.assertLess(s.dist(obj["p"], (10.0, 20.0, 30.0)), 1e-6)
                obj["p"] = (10.0, 20.0, 30.0)
                got = s.align_check(obj, T0 + dtm, truth)
                self.assertAlmostEqual(got["err_h"], eh, delta=1e-9)
                self.assertAlmostEqual(got["err_v"], ev, delta=1e-9)
                self.assertAlmostEqual(got["q"], q, delta=1e-9)
                for k, want in zip(("a", "b", "h"), grown):
                    self.assertAlmostEqual(got[k], want, delta=1e-9)
                self.assertEqual((got["acc_h"], got["acc_v"], got["cov95"]), (ah, av, cov))

    def test_g2_without_the_alignment_is_out(self):
        obj = self._golden_object({})
        obj["p"] = (10.0, 20.0, 30.0)
        got = s.align_check(obj, T0, (11.25, 20, 30))
        self.assertAlmostEqual(got["err_h"], 1.25, delta=1e-9)
        self.assertFalse(got["acc_h"])

    def test_the_wire_decode(self):
        obj = self._golden_object({"bearing": 45, "v_speed": 7.2, "v_dir": "DOWNWARD"})
        self.assertEqual(obj["t"], T0)
        self.assertAlmostEqual(obj["v"][0], 2.5 * math.sin(math.radians(45)), delta=1e-12)
        self.assertAlmostEqual(obj["v"][1], 2.5 * math.cos(math.radians(45)), delta=1e-12)
        self.assertAlmostEqual(obj["v"][2], -2.0, delta=1e-12)
        self.assertEqual((obj["a"], obj["b"], obj["h"], obj["s"]), (2.0, 1.0, 3.0, 0.4))
        self.assertAlmostEqual(obj["theta"], math.radians(90), delta=1e-12)
        no_v = s.decode_object(wire_object("1", (0.0, 0.0, 0.0), T0, h_speed=None))
        self.assertEqual(no_v["v"], (0.0, 0.0, 0.0))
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
