#!/usr/bin/env python3
"""Self-test of d442s_baseline.py (nextgsim#451 S0) on canned logs. No docker.

    python3 -I scripts/demo/test_d442s_baseline.py

A truth file on the plan §5 route and logs with the strings the code emits,
under `docker compose logs -t`'s prefix and the UE's ANSI level colour: a good
episode passes with t_c where the route puts it, and each broken link fails
with its own reason.
"""
import datetime as dt
import json
import math
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d442s_baseline as s  # noqa: E402

T0 = 1_766_000_000_000  # epoch ms of the UE's start
E = "\x1b[32m INFO\x1b[0m "
ROUTE = [(35, -30, 40), (48, -14, 40), (60, -5, 40), (72, -1, 40), (85, 0, 40)]


def position(t_s, speed, hover_s=30.0):
    """The UE's sim_route position t_s after its start."""
    left = max(0.0, t_s - hover_s) * speed
    for a, b in zip(ROUTE, ROUTE[1:]):
        seg = math.dist(a, b)
        if left <= seg:
            k = left / seg
            return tuple(a[i] + (b[i] - a[i]) * k for i in range(3))
        left -= seg
    return ROUTE[-1]


def truth(speed, until_s=80):
    return [
        {"t_ms": T0 + 1000 * k, **dict(zip("xyz", position(k, speed)))} for k in range(until_s)
    ]


def at(t_s, text, svc):
    stamp = dt.datetime.fromtimestamp((T0 + t_s * 1000) / 1000, dt.timezone.utc)
    return f"{svc}  | {stamp.strftime('%Y-%m-%dT%H:%M:%S.%f')}123Z {E}{text}"


def ue_log(a3=True, report=True):
    lines = [at(1, "Received Registration Accept", "ue-1"),
             at(2, "Applying signalled measConfig: measId=1, a3Offset=3 dB, hysteresis=1 dB, "
                   "timeToTrigger=640 ms", "ue-1")]
    if a3:
        lines.append(at(45.5, "MEAS: A3 entering pci=32 serving=-73 neighbour=-68", "ue-1"))
    if report:
        lines.append(at(46.2, "Measurement report generated: meas_id=1, event=Event(A3), "
                              "cells_triggered=1, reports_sent=1", "ue-1"))
    lines.append(at(46.6, "Received handover command: target_pci=32 (local cell resolved later) "
                          "serving=-74 target=-67", "ue-1"))
    return lines


def amf_log(required=(46.4,), relocated=True):
    lines = [at(0.5, "NG Setup", "amf-1")]
    for t in required:
        lines.append(at(t, "HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs) "
                           "source_gnb_id=1 cause=HandoverDesirableForRadioReason", "amf-1"))
    if relocated:
        t = (required[-1] if required else 46.4) + 0.6
        lines.append(at(t, "UE 1 relocated to target gNB (association 2)", "amf-1"))
    return lines


class Baseline(unittest.TestCase):
    def run_score(self, speed=2.5, ue=None, amf=None, path="p1", truth_rows=None):
        with tempfile.TemporaryDirectory() as d:
            files = {}
            for name, rows in (("truth.jsonl", truth_rows if truth_rows is not None else truth(speed)),):
                with open(os.path.join(d, name), "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
                files[name] = os.path.join(d, name)
            for name, lines in (("ue.tlog", ue if ue is not None else ue_log()),
                                ("amf.tlog", amf if amf is not None else amf_log())):
                with open(os.path.join(d, name), "w") as f:
                    f.write("\n".join(lines) + "\n")
                files[name] = os.path.join(d, name)
            return s.score(s.read_truth(files["truth.jsonl"]), s.read_tlog(files["ue.tlog"]),
                           s.read_tlog(files["amf.tlog"]), path)

    def test_a_good_episode_passes_with_t_c_where_the_route_puts_it(self):
        tl, fails = self.run_score()
        self.assertEqual(fails, [])
        self.assertAlmostEqual(tl["t_c_after_start_s"], 44.25, delta=0.05)
        self.assertEqual(tl["t_c_planned_s"], 44.25)
        self.assertAlmostEqual(tl["a3_entering_s"], 45.5 - tl["t_c_after_start_s"], delta=0.01)
        self.assertEqual((tl["a3_entering_serving_dbm"], tl["a3_entering_neighbour_dbm"]), (-73, -68))
        self.assertEqual(tl["handover_required_count"], 1)
        self.assertEqual((tl["ho_command_serving"], tl["ho_command_target"]), ("-74", "-67"))
        self.assertGreater(tl["relocated_s"], tl["handover_required_s"])
        self.assertEqual(tl["route_moving_after_start_s"], 31.0, "the first sample off the hover")
        # 4 dB past t_c, on the route's geometry: about 1 s at 2.5 m/s.
        self.assertEqual(tl["a3_margin_db"], 4.0)
        self.assertTrue(0.8 < tl["a3_condition_s"] < 1.4, tl["a3_condition_s"])
        self.assertAlmostEqual(tl["a3_cycle_lag_s"], tl["a3_entering_s"] - tl["a3_condition_s"], delta=0.002)

    def test_p2_t_c_is_later(self):
        tl, fails = self.run_score(speed=1.5, path="p2",
                                   ue=[at(54.5, "MEAS: A3 entering pci=32 serving=-73 neighbour=-68", "ue-1"),
                                       at(55.2, "Measurement report generated: meas_id=1", "ue-1")],
                                   amf=amf_log(required=(55.4,)))
        self.assertEqual(fails, [])
        self.assertAlmostEqual(tl["t_c_after_start_s"], 53.74, delta=0.05)

    def test_a_second_handover_required_fails(self):
        _, fails = self.run_score(amf=amf_log(required=(46.4, 50.0)))
        self.assertIn("amfd logged 2 HandoverRequired, expected exactly one", fails)

    def test_no_handover_required_fails(self):
        _, fails = self.run_score(amf=amf_log(required=(), relocated=False))
        self.assertIn("amfd logged 0 HandoverRequired, expected exactly one", fails)

    def test_a_handover_required_before_the_report_fails(self):
        _, fails = self.run_score(amf=amf_log(required=(46.0,)))
        self.assertIn("amfd's HandoverRequired precedes the UE's measurement report", fails)

    def test_no_a3_entering_line_fails(self):
        _, fails = self.run_score(ue=ue_log(a3=False))
        self.assertTrue(any("never logged `MEAS: A3 entering pci=32`" in f for f in fails), fails)

    def test_an_a3_line_for_another_cell_does_not_count(self):
        ue = [at(45.5, "MEAS: A3 entering pci=16 serving=-73 neighbour=-68", "ue-1")] + ue_log(a3=False)
        _, fails = self.run_score(ue=ue)
        self.assertTrue(any("pci=32" in f for f in fails), fails)

    def test_no_report_after_the_a3_line_fails(self):
        _, fails = self.run_score(ue=ue_log(report=False))
        self.assertIn("no `Measurement report generated` after the A3 entering line", fails)

    def test_no_relocation_fails(self):
        _, fails = self.run_score(amf=amf_log(relocated=False))
        self.assertIn("amfd never logged `relocated to target gNB` after the HandoverRequired", fails)

    def test_a_ue_that_never_crosses_has_no_t_c(self):
        rows = [{"t_ms": T0 + 1000 * k, "x": 35, "y": -30, "z": 40} for k in range(80)]
        tl, fails = self.run_score(truth_rows=rows)
        self.assertIsNone(tl)
        self.assertEqual(fails, ["the truth log never reaches the point equidistant from both gNBs"])

    def test_the_crossing_is_interpolated_between_samples(self):
        # d_w - d_e: -10 at t 0, +10 at t 1000 -> crossing at 500.
        a = (55.0, 0.0, 0.0)  # d_w 55, d_e 65
        b = (65.0, 0.0, 0.0)  # d_w 65, d_e 55
        self.assertAlmostEqual(s.crossing_ms([(0.0, a), (1000.0, b)]), 500.0)
        # An extra sample on the way (nextgsim#825) leaves the crossing there.
        for t in (100.0, 499.0, 500.0, 900.0):
            extra = (t, (55.0 + t / 100.0, 0.0, 0.0))
            self.assertAlmostEqual(s.crossing_ms([(0.0, a), extra, (1000.0, b)]), 500.0)

    def test_without_the_meas_config_line_there_is_no_condition_time(self):
        tl, fails = self.run_score(ue=ue_log()[:1] + ue_log()[2:])
        self.assertEqual(fails, [])
        self.assertNotIn("a3_condition_s", tl)

    def test_a_report_before_the_a3_line_does_not_count(self):
        ue = ue_log(report=False)
        ue.insert(1, at(20.0, "Measurement report generated: meas_id=1, event=Event(A3)", "ue-1"))
        _, fails = self.run_score(ue=ue)
        self.assertIn("no `Measurement report generated` after the A3 entering line", fails)

    def test_a_relocation_before_the_handover_required_does_not_count(self):
        amf = amf_log(relocated=False)
        amf.insert(1, at(10.0, "UE 1 relocated to target gNB (association 2)", "amf-1"))
        _, fails = self.run_score(amf=amf)
        self.assertIn("amfd never logged `relocated to target gNB` after the HandoverRequired", fails)

    def test_main_exits_1_with_the_reason_and_2_on_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = lambda n: os.path.join(d, n)  # noqa: E731
            with open(p("t.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in truth(2.5))
            with open(p("ue.tlog"), "w") as f:
                f.write("\n".join(ue_log()) + "\n")
            with open(p("amf.tlog"), "w") as f:
                f.write("\n".join(amf_log(required=())) + "\n")
            self.assertEqual(s.main(["--truth", p("t.jsonl"), "--ue", p("ue.tlog"), "--amf", p("amf.tlog")]), 1)
            with open(p("bad.jsonl"), "w") as f:
                f.write("{not json\n")
            self.assertEqual(s.main(["--truth", p("bad.jsonl"), "--ue", p("ue.tlog"), "--amf", p("amf.tlog")]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
