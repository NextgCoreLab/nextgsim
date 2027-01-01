#!/usr/bin/env python3
"""Self-test of d442f_score.py (nextgsim#798) on synthetic runs. No docker.

    python3 -I scripts/demo/test_d442f_score.py

`Flight(arm)` is a healthy run of that arm: D442A's synthetic flight
(test_d442a_score.py; ENTERING at 30 s, LEAVING at 50 s) with the policy's logs
and the traffic on top. The tests pass each arm's healthy run, then plant one
failure and check that the scorer names it.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d442f_score as s  # noqa: E402
import test_d442a_score as ta  # noqa: E402

T0, OID, E = ta.T0, ta.OID, ta.E
CAP, SUB, OFFERED = 1_000_000, 1_000_000_000, 4_000_000
TAG = "[demo:d442f-geofence-policy] geofence: "
APP, POLICY = "17", "3"
IN, OUT, RESTART = 30_000, 50_000, 40_000


class Flight(ta.Capture):
    def __init__(self, arm):
        self.arm = arm
        super().__init__()
        self.facts.update({"arm": arm, "cap_bps": [CAP, CAP], "offered_bps": OFFERED, "hold_s": 10})
        self.pcf, self.smf = [(T0 - 40_000, "INFO pcfd: started")], [(T0 - 40_000, "INFO smfd: started")]
        capped = arm in ("restrict", "track-lost", "pcf-restart")
        self.up = OUT
        if arm == "track-lost":
            # The last report that lists the drone is k = 35.
            self.up = 45_100
            self.notifies_until = T0 + 36_000
            self.af = [x for x in self.af if "LEAVING" not in x[1]]
        self.traffic = [[T0 + k * 1000, OFFERED * 0.99] for k in range(10, 131)]
        self.drops = [[T0 + k * 1000, 0] for k in range(10, 131)]
        if capped:
            for row in self.traffic:
                if IN + 500 < row[0] - T0 <= self.up + 500:
                    row[1] = CAP * 0.97
            for row in self.drops:
                row[1] = 250 * max(0, min(row[0] - T0, self.up) - IN) // 1000
        if arm == "off-all":
            self.nothing_sensed()
        elif arm not in ("off", "invalid"):
            self.policy(capped)

    def nothing_sensed(self):
        """Every demo off, as D442A's own off run of both sides
        (test_d442a_score.py `_off`): no Echo, no capture, no validation."""
        self.no_echo = self.no_capture = self.no_validation = True
        self.sen2 = []
        self.senf = [x for x in self.senf if "SENF validation" not in x[1]]
        self.senf.append((T0 - 30_000, ta.W + "nextgcore_senfd::capture: senf.sen2.capture_path "
                          "/var/lib/nextgcore/sen2.jsonl ignored: the SEN2 capture belongs to demo "
                          "d442a-senf-tracking, which is not built or not active"))
        self.af = [x for x in self.af if "EVENT" not in x[1]]
        self.actions = []
        for k in range(3):
            self.act(2_000 + 1_000 * k, "assistance", sub="sp-1", n=10, status=404, cause="", dropped=True)

    def policy(self, capped):
        mode = "restrict" if capped else "observe"
        on = f"on (mode={mode}; afAppId=\"d442f-no-fly\", cap {CAP}/{CAP} bps)"
        self.pcf.append((T0 - 39_000, TAG + on))
        now = f"{CAP}/{CAP}" if capped else f"{SUB}/{SUB}"
        tail = f"sm_policy_id={POLICY} ambr={{}} bps (subscribed {SUB}/{SUB} bps)"
        self.act(IN + 10, "geofence-restrict", object=OID, distanceM=0.4)
        self.act(IN + 60, "app-session-created", appSession=APP)
        reason = "track-lost" if self.arm == "track-lost" else "leaving"
        self.act(self.up + 10, "geofence-lift", reason=reason, object=OID)
        self.act(self.up + 60, "app-session-deleted", appSession=APP, status=204)
        self.act(130_000, "geofence-ended", entering=1, rejected=0, clean=True)
        self.pcf.append((T0 + IN + 40, TAG + f"action={mode} app_session={APP} " + tail.format(now)))
        back = "restore" if capped else "observe"
        self.pcf.append((T0 + self.up + 40, TAG + f"action={back} app_session={APP} deleted "
                         + tail.format(f"{SUB}/{SUB}")))
        if not capped:
            return
        self.confirmed(IN + 90, "in-force", CAP)
        self.confirmed(self.up + 90, "lifted", SUB)
        self.change(IN + 70, SUB, CAP, 1, 6)
        self.change(self.up + 70, CAP, SUB, 1, 11)
        if self.arm == "pcf-restart":
            self.pcf.append((T0 + RESTART, TAG + on))
            self.pcf.append((T0 + RESTART + 50, TAG + "action=reinstate " + tail.format(now)))
            self.confirmed(RESTART + 90, "in-force", CAP)

    def act(self, at, action, **kv):
        self.actions.append({"action": action, "tMs": T0 + at, **kv})

    def confirmed(self, at, cap, bps):
        self.pcf.append((T0 + at, TAG + f"confirmed by the SMF sm_policy_id={POLICY} cap={cap} ambr={bps}/{bps} bps"))

    def change(self, at, old, new, value, unit):
        self.smf.append((T0 + at, "ref=1: network-requested PDU Session Modification (AMBR UL/DL "
                         f"{old}/{old} -> {new}/{new} bps, 5QI 9 -> 9, ARP PL 8 -> 8)"))
        self.ue.append((T0 + at + 60, E + "nextgsim_ue::app::task: PDU session 1: network set Session-AMBR "
                        f"DL {value} (unit {unit}) / UL {value} (unit {unit})"))

    def write(self, d):
        actions = list(self.actions)
        super().write(d)
        if self.arm == "off-all":
            open(os.path.join(d, "af-notifies.jsonl"), "w").close()
            with open(os.path.join(d, "af.jsonl"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in actions)
        for name, lines in (("pcf", self.pcf), ("smf", self.smf)):
            with open(os.path.join(d, name + ".log"), "w") as f:
                f.writelines(ta.stamp(ms, name, t) + "\n" for ms, t in sorted(lines, key=lambda x: x[0]))
        for name, key, rows in (("traffic", "bps", self.traffic), ("upf-drops", "qer_gate", self.drops)):
            with open(os.path.join(d, name + ".jsonl"), "w") as f:
                f.writelines(json.dumps({"t_ms": t, key: v}) + "\n" for t, v in rows)

    def gnb_drops(self, at, n):
        """The gNB's line about its n-th uplink packet over the UE-AMBR."""
        self.west.append((T0 + at, ta.W + "nextgsim_gnb::gtp::qos: Uplink packet dropped: UE[1] PSI 1 QFI 9 is over "
                          f"the UE-AMBR; {n} such packet(s) dropped so far"))

    def edit(self, log, old, new):
        """Replace `old` in the lines of `log`; `new` None drops them."""
        lines = getattr(self, log)
        assert any(old in t for _, t in lines), old
        setattr(self, log, [(ms, t.replace(old, new or "")) for ms, t in lines if new is not None or old not in t])


class ScoreTest(unittest.TestCase):
    def go(self, f, arm=None, expect=None):
        d = tempfile.mkdtemp(prefix="d442f-score-")
        self.addCleanup(shutil.rmtree, d)
        f.write(d)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = s.main(["--arm", arm or f.arm, "--dir", d] + (["--expect-fail", expect] if expect else []))
        with open(os.path.join(d, "score.json")) as j:
            self.facts = json.load(j)["facts"]
        self.out = out.getvalue()
        return rc, err.getvalue()

    def passes(self, f, **kv):
        rc, err = self.go(f, **kv)
        self.assertEqual((rc, err), (0, ""))

    def fails(self, f, text, rc=1, **kv):
        got, err = self.go(f, **kv)
        self.assertIn("DEMO CHECK FAILED: " + text, err)
        self.assertEqual(got, rc)
        return err

    def test_every_healthy_arm_passes(self):
        for arm in s.FLIGHT_ARMS:
            with self.subTest(arm):
                self.passes(Flight(arm))

    def test_no_arm_passes_as_another(self):
        for arm in s.FLIGHT_ARMS:
            for other in s.FLIGHT_ARMS:
                if arm != other:
                    with self.subTest(run=arm, scored_as=other):
                        self.assertEqual(self.go(Flight(arm), arm=other)[0], 1)

    def test_the_facts(self):
        self.passes(Flight("restrict"))
        self.assertEqual(self.facts["subscribed_bps"], [SUB, SUB])
        self.assertEqual(self.facts["cap_chain_ms"], [0, 30, 60, 120])
        self.assertIn("the AF took 0 of 1 ENTERING(s)", self.out)

    def test_rejections_are_reported(self):
        f = Flight("restrict")
        f.act(20_000, "geofence-reject", object="9", reason="not-the-drone", distanceM=40.0)
        f.actions = [dict(x, entering=2) if x["action"] == "geofence-ended" else x for x in f.actions]
        self.passes(f)
        self.assertEqual(self.facts["af_rejected"],
                         {"entering": 2, "rejected": 1, "reasons": {"not-the-drone": 1}})
        self.assertIn("the AF took 1 of 2 ENTERING(s) for another object", self.out)

    def no_cap(self):
        """What pcfd without the cap leaves (its revert arm)."""
        f = Flight("restrict")
        f.smf, f.ue = f.smf[:1], [x for x in f.ue if "Session-AMBR" not in x[1]]
        f.edit("pcf", "confirmed by", None)
        f.edit("pcf", f"ambr={CAP}/{CAP}", f"ambr={SUB}/{SUB}")
        f.edit("pcf", "action=restore", "action=none")
        f.traffic = [[t, OFFERED] for t, _ in f.traffic]
        f.drops = [[t, 0] for t, _ in f.drops]
        return f

    def no_restore(self):
        f = Flight("restrict")
        for log, line in (("pcf", "action=restore"), ("pcf", "cap=lifted"), ("smf", f"-> {SUB}/"), ("ue", "unit 11")):
            f.edit(log, line, None)
        f.traffic = [[t, CAP if t > T0 + IN else v] for t, v in f.traffic]
        return f

    def test_the_reverts_fail_their_named_check(self):
        self.fails(self.no_cap(), "cap: ")
        self.passes(self.no_cap(), expect="cap")
        err = self.fails(self.no_restore(), "restore: ")
        self.assertNotIn("FAILED: cap:", err)
        self.passes(self.no_restore(), expect="restore")
        self.fails(self.no_restore(), "revert: the cap check did not fail", expect="cap")
        self.fails(Flight("restrict"), "revert: the cap check did not fail", expect="cap")

    def test_a_broken_run_is_not_an_expected_failure(self):
        f = self.no_cap()
        f.traffic = []
        self.fails(f, "harness error: traffic.jsonl", rc=3, expect="cap")

    def test_the_reason_is_judged_apart_from_the_time(self):
        f = Flight("track-lost")
        f.actions = [dict(x, reason="left-unseen") if x["action"] == "geofence-lift" else x for x in f.actions]
        err = self.fails(f, "reason: the AF lifted with left-unseen, expected track-lost")
        self.assertNotIn("FAILED: hold:", err)
        f = Flight("track-lost")
        f.facts["hold_s"] = 20
        err = self.fails(f, "hold: lifted 10")
        self.assertNotIn("FAILED: reason:", err)

    def test_a_leaving_in_track_lost_fails(self):
        f = Flight("track-lost")
        f.af.append((T0 + 45_000, f"AF: EVENT LEAVING obj={OID} sub=se-1"))
        self.fails(f, f"events: LEAVING obj={OID} seen 1 time(s), expected 0")

    def test_each_link_is_needed(self):
        for log, line, text in (
                ("pcf", "action=restrict", "cap: pcfd: 0 action=restrict"),
                ("pcf", "cap=in-force", "cap: pcfd: 1 action=restrict for app session 17, 0 confirmed"),
                ("pcf", "cap=lifted", "restore: pcfd: 1 action=restore for app session 17, 0 confirmed"),
                ("smf", f"-> {CAP}/", "cap: smfd made 0 change(s)"),
                ("smf", f"-> {SUB}/", "restore: smfd made 0 change(s)"),
                ("ue", "unit 6", "cap: the UE was never told"),
                ("ue", "unit 11", "restore: the UE was told")):
            with self.subTest(line):
                f = Flight("restrict")
                f.edit(log, line, None)
                self.fails(f, text)

    def test_another_app_session_does_not_count(self):
        f = Flight("restrict")
        f.edit("pcf", f"app_session={APP}", "app_session=99")
        self.fails(f, "cap: pcfd: 0 action=restrict for app session 17")

    def test_the_wrong_object_fails(self):
        f = Flight("restrict")
        f.actions = [dict(x, object="9") if x["action"] == "geofence-restrict" else x for x in f.actions]
        self.fails(f, f"af: it restricted object 9, the drone is {OID}")

    def test_a_second_app_session_fails(self):
        f = Flight("restrict")
        f.act(35_000, "app-session-created", appSession="18")
        self.fails(f, "af: 2 app-session-created(s), expected 1")

    def test_a_changed_5qi_fails(self):
        f = Flight("restrict")
        f.edit("smf", "5QI 9 -> 9", "5QI 9 -> 7")
        self.fails(f, "5qi: changed")

    def test_out_of_order_fails(self):
        f = Flight("restrict")
        f.ue = [(ms - 5_000 if "unit 6" in t else ms, t) for ms, t in f.ue]
        self.fails(f, "order: AF, pcfd, smfd, UE for the cap")

    def test_the_rate_must_follow(self):
        for what, k0, k1, bps, text in (
                ("ignored cap", 32, 50, OFFERED, "rate: 4000000 bps while capped"),
                ("cut off", 32, 50, 0, "rate: 0 bps while capped"),
                ("slow before", 10, 29, CAP, "rate: 1000000 bps before"),
                ("no recovery", 52, 130, CAP, "rate: 1000000 bps after")):
            with self.subTest(what):
                f = Flight("restrict")
                f.traffic = [[t, bps if k0 <= (t - T0) // 1000 <= k1 else v] for t, v in f.traffic]
                self.fails(f, text)

    def test_the_drops_must_be_the_caps(self):
        f = Flight("restrict")
        f.drops = [[t, 0] for t, _ in f.drops]
        self.fails(f, "drops: neither qer_gate (0) nor the gNB dropped while capped")
        f = Flight("restrict")
        f.drops = [[t, (t - T0) // 1000] for t, _ in f.drops]
        self.fails(f, "drops: qer_gate grew by 19 before the cap")

    def test_the_gnb_can_be_the_one_that_drops(self):
        """Its bucket is empty long before that of the UPF, which then drops nothing."""
        def at_the_gnb(*more):
            f = Flight("restrict")
            f.drops = [[t, 0] for t, _ in f.drops]
            for at, n in ((IN + 300, 1), *more):
                f.gnb_drops(at, n)
            return f

        self.passes(at_the_gnb())
        self.assertEqual(self.facts["gnb_drop_lines"], {"before": 0, "capped": 1, "after": 0})
        self.passes(at_the_gnb((IN + 3_500, 1000)))
        self.fails(at_the_gnb((20_000, 1)), "drops: the gNB wrote 1 drop line(s) before the cap")
        self.fails(at_the_gnb((60_000, 1000)), "drops: the gNB wrote 1 drop line(s) after the cap")
        f = Flight("observe")
        f.gnb_drops(40_000, 1)
        self.fails(f, "observe: the gNB wrote 1 drop line(s)")

    def test_the_line_is_the_gnbs(self):
        with open(os.path.join(HERE, "..", "..", "nextgsim-gnb", "src", "gtp", "qos.rs"), encoding="utf-8") as q:
            text = " ".join(q.read().replace("\\\n", " ").split())
        self.assertIn("is over the UE-AMBR; {n} such packet(s) dropped so far", text)

    def test_observe_that_caps_fails(self):
        f = Flight("observe")
        f.change(IN + 70, SUB, CAP, 1, 6)
        self.fails(f, "observe: smfd changed the Session-AMBR 1 time(s)")

    def test_pcf_restart(self):
        f = Flight("pcf-restart")
        f.edit("pcf", "action=reinstate", None)
        self.fails(f, "restart: 0 action=reinstate")
        f = Flight("pcf-restart")
        f.confirmed(RESTART + 60, "lifted", SUB)
        self.fails(f, "restart: 1 action=reinstate, then ['lifted', 'in-force', 'lifted'] confirmed")
        f = Flight("pcf-restart")
        f.pcf = [(ms + 15_000 if ms >= T0 + RESTART and "app_session" not in t and "lifted" not in t else ms, t)
                 for ms, t in f.pcf]
        self.fails(f, "restart: pcfd did not restart between the cap and the restore")

    def test_off_with_a_trace_of_the_demo_fails(self):
        f = Flight("off")
        f.pcf.append((T0, TAG + "on (mode=observe; x)"))
        self.fails(f, "off: pcfd logged a demo line")
        f = Flight("off")
        f.af.append((T0, "AF: GEOFENCE on afAppId=x"))
        self.fails(f, "off: the AF logged GEOFENCE")

    def test_off_all(self):
        for plant, text in (
                (lambda f: f.pcf.append((T0, TAG + "on (mode=observe; x)")), "off-all: pcfd logged a demo line"),
                (lambda f: f.af.append((T0, "AF: GEOFENCE on afAppId=x")), "off-all: the AF logged GEOFENCE"),
                (lambda f: f.change(IN + 70, SUB, CAP, 1, 6), "off-all: smfd changed the Session-AMBR 1 time(s)"),
                (lambda f: f.actions[0].update(status=200), "off: assistance POSTs 3, statuses"),
                (lambda f: f.west.append((T0, ta.E + "nextgsim_gnb: [demo:d442a-senf-tracking] x")),
                 "off: gnb-west ran the demo with it off")):
            with self.subTest(text):
                f = Flight("off-all")
                plant(f)
                self.fails(f, text)

    def test_each_check_is_needed(self):
        def act(f, action, **kv):
            f.actions = [dict(x, **kv) if x["action"] == action else x for x in f.actions]

        def twice_told(f):
            f.ue += [(ms + 200, t) for ms, t in f.ue if "unit 6" in t]

        def short(f):
            f.traffic = [r for r in f.traffic if not T0 + 34_000 <= r[0] <= T0 + 50_000]

        def same_subscribed(f):
            f.edit("pcf", f"subscribed {SUB}/{SUB}", f"subscribed {CAP}/{CAP}")

        for arm, plant, text in (
                ("restrict", lambda f: act(f, "app-session-deleted", tMs=T0 + IN), "af: out of order"),
                ("restrict", lambda f: act(f, "app-session-deleted", appSession="18"), "af: created 17 but deleted 18"),
                ("restrict", same_subscribed, "cap: the subscribed (1000000, 1000000) bps is not above"),
                ("restrict", lambda f: f.edit("pcf", f"subscribed {SUB}/{SUB}", f"subscribed {CAP}/{SUB}"),
                 "cap: the subscribed (1000000, 1000000000) bps is not above"),
                ("restrict", lambda f: f.edit("pcf", f"subscribed {SUB}/{SUB}", f"subscribed {SUB}/{CAP}"),
                 "cap: the subscribed (1000000000, 1000000) bps is not above"),
                ("restrict", lambda f: f.change(70_000, SUB, 2 * SUB, 2, 11), "smf: 1 other Session-AMBR change(s)"),
                ("restrict", twice_told, "ue: 3 Session-AMBR change(s), expected 2"),
                ("restrict", short, "rate: only 1 second(s) of traffic capped"),
                ("restrict", lambda f: f.senf.append((T0 + 9_000, "INFO x: supi imsi-999700000000001")),
                 "identity in senf.log"),
                ("observe", lambda f: setattr(f, "traffic", [[t, CAP] for t, _ in f.traffic]),
                 "observe: 1000000 bps, expected about 4000000"),
                ("observe", lambda f: f.drops[-1].__setitem__(1, 5), "observe: qer_gate grew by 5"),
                ("observe", lambda f: f.ue.append((T0 + IN, "PDU session 1: network set Session-AMBR DL 1 (unit 6) "
                                                   "/ UL 1 (unit 6)")), "observe: the UE was told 1 Session-AMBR(s)"),
                ("observe", lambda f: f.edit("pcf", "action=observe", None), "observe: pcfd logged []")):
            with self.subTest(text):
                f = Flight(arm)
                plant(f)
                self.fails(f, text)

    def test_observe_must_fail_as_the_story(self):
        """An observe run that carries a whole capped story is caught by that check too."""
        f, story = Flight("observe"), Flight("restrict")
        f.pcf += [x for x in story.pcf if "action=" in x[1] or "confirmed" in x[1]]
        f.smf, f.ue = story.smf, story.ue
        self.fails(f, "observe: scored as the story it does not fail the cap check")

    def test_two_tracks_fail(self):
        f = Flight("restrict")
        f.extra_track_epochs = 12
        self.fails(f, "track: 2 objectIds associated with truth")

    def test_invalid(self):
        f = Flight("invalid")
        f.facts["pcf_started"] = False
        f.pcf.append((T0, 'ERROR demo config: unknown mode "bogus" for demo "d442f-geofence-policy" (known modes [])'))
        self.passes(f)
        f.facts["pcf_started"] = True
        self.fails(f, "invalid: run.json pcf_started is True")
        self.fails(Flight("invalid"), "invalid: pcfd named no unknown mode")
        f.pcf.append((T0, TAG + "on (mode=bogus; x)"))
        self.fails(f, "invalid: the policy ran")

    def test_an_unscorable_run_is_a_harness_error(self):
        for key in ("cap_bps", "offered_bps", "hold_s"):
            with self.subTest(key):
                f = Flight("restrict")
                del f.facts[key]
                self.fails(f, f"harness error: run.json has no {key}", rc=3)
        f = Flight("restrict")
        f.facts["offered_bps"] = CAP
        self.fails(f, "harness error: offered_bps", rc=3)
        f = Flight("restrict")
        f.pcf = []
        self.fails(f, "harness error: pcf.log", rc=3)

    def test_the_units(self):
        for value, unit, bps in ((1, 1, 10**3), (1, 5, 256 * 10**3), (1, 6, 10**6), (3, 7, 12 * 10**6),
                                 (1, 11, 10**9), (1, 0, None), (1, 26, None)):
            self.assertEqual(s.unit_bps(value, unit), bps)


if __name__ == "__main__":
    unittest.main()
