#!/usr/bin/env python3
"""Self-test of d442s_score.py (nextgsim#451 S3) on synthetic runs. No docker.

    python3 -I scripts/demo/test_d442s_score.py

`Run(arm, path)` builds a healthy run of that arm in layout d442s-run/1 from
the shipped config/demo-d442s files (the drone hovers at (30, -32, 40), then
flies the four waypoints at 2.5 m/s on p1 or 1.5 m/s on p2; west at
(0, 22, 10), east at (120, -22, 10)), with every file the layout names. The
tests pass each arm's healthy run, then plant one failure in it and check
the scorer names it, or exits 3 for a run it cannot score.
"""
import json
import math
import os
import re
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d442s_score as s  # noqa: E402
import test_d442a_score as ta  # noqa: E402

T0 = ta.T0
OID, OID2 = "7", "12"
SP_RESUB = ta.SP_RESUB
E, W = ta.E, ta.W
CONFIG = os.path.join(HERE, "..", "..", "config", "demo-d442s")
WEST, EAST = (0.0, 22.0, 10.0), (120.0, -22.0, 10.0)
HOVER = (30.0, -32.0, 40.0)
WAYPOINTS = [(48.0, -14.0, 40.0), (60.0, -5.0, 40.0), (72.0, -1.0, 40.0), (85.0, 0.0, 40.0)]
SPEED = {"p1": 2.5, "p2": 1.5}
START_S = 30.0
# senf-restart holds the hover this much longer (d442s-gates.sh).
HOLD_S = 40.0
UE_ID = 1


def drone_at(t_s, speed, start=START_S):
    """Where the drone is t_s after the UE starts: the hover, then the route."""
    if t_s <= start:
        return HOVER
    left = (t_s - start) * speed
    here = HOVER
    for wp in WAYPOINTS:
        leg = math.dist(here, wp)
        if left <= leg:
            f = left / leg
            return tuple(here[i] + f * (wp[i] - here[i]) for i in range(3))
        left -= leg
        here = wp
    return WAYPOINTS[-1]


def t_c_s(speed, start=START_S):
    """t_c by bisection on d_west - d_east, written apart from the scorer's
    interpolation."""
    f = lambda t: math.dist(drone_at(t, speed, start), WEST) - math.dist(drone_at(t, speed, start), EAST)  # noqa: E731
    lo, hi = start, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) >= 0 else (mid, hi)
    return hi


def isac(hints, consent=True, counters=None):
    return "Response:\n" + json.dumps({"schema": "nextgsim.isac-hints/1", "consentDefault": consent,
                                       "counters": counters or {"received": len(hints)}, "hints": hints},
                                      indent=2) + "\n"


REFUSAL = "Error: isac-hints: demo d442s-sense-to-connect is not active in this gNB\n"
IPUTILS = ("PING 10.45.0.1 (10.45.0.1) from 10.45.0.2 uesimtun0: 56(84) bytes of data.\n\n"
           "--- 10.45.0.1 ping statistics ---\n20 packets transmitted, {n} received, 0% packet loss, time 9512ms\n")
BUSYBOX = ("PING 10.45.0.1 (10.45.0.1): 56 data bytes\n\n--- 10.45.0.1 ping statistics ---\n"
           "20 packets transmitted, {n} packets received, 0% packet loss\n")


class Run:
    """A healthy run of `arm`; tests mutate the parts, then write()."""

    def __init__(self, arm="main", path="p1", shape=None):
        self.arm, self.path, self.shape = arm, path, shape
        self.speed = SPEED[path]
        self.start = START_S + (HOLD_S if arm == "senf-restart" else 0)
        self.t_c = T0 + int(round(t_c_s(self.speed, self.start) * 1000))
        self.end = T0 + 80_000 + int(self.start - START_S) * 1000
        self.senf, self.west, self.east, self.ue, self.af, self.amf = [], [], [], [], [], []
        self.truth, self.notifies, self.actions, self.sen2 = [], [], [], []
        self.metrics = "# TYPE senf_sen2_late_dropped_total counter\nsenf_sen2_late_dropped_total 0\n"
        self.isac = {"west": isac({}), "east": isac({})}
        self.ping = IPUTILS.format(n=20)
        self.facts = {"arm": arm, "seed": 1, "ue_up_ms": T0, "cpus": 8, "loadavg": "1.0 1.0 1.0",
                      "path": path, "variant": "compose", "platform": "docker"}
        self.kubectl = False
        self.drop = set()
        self.empty_config = None
        self.build()

    # -- the common parts --------------------------------------------------------

    def tracked(self):
        """Whether D442A tracks the drone (both its sides on)."""
        return not (self.arm == "off-all" or (self.arm in ("off-senf", "off-gnb") and self.shape == "demo-disabled"))

    def build(self):
        tc = self.t_c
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
        self.ue.append((T0 + int(self.start) * 1000, E + "nextgsim_ue: Simulated motion started"))
        self.amf.append((T0 + 3_000, "INFO amfd: Registration of imsi-999700000000001 accepted"))
        for sene, nci, (e, n, u) in (("west", 16, WEST), ("east", 32, EAST)):
            self.sen2.append({"arrivalMs": T0 - 19_000, "endpoint": "setup",
                              "request": {"seneId": sene, "nci": nci, "positionEnuM": {"e": e, "n": n, "u": u}},
                              "response": {"state": "IDLE"}})
        if self.tracked():
            self.senf.append((T0 + 4_000, E + f"nextgcore_senfd: track obj={OID} confirmed (seneId west)"))
            self.senf.append((T0 + 4_000, E + f"nextgcore_senfd: SENF selection active=searching->{{west}} "
                              f"obj={OID} reason=track-confirmed"))
            self.senf.append((tc - 3_000, E + f"nextgcore_senfd: SENF selection active={{west}}->{{west,east}} "
                              f"obj={OID} reason=predicted-entry"))
            self.east.append((tc - 2_950, E + "nextgsim_gnb::sene: SEN2 ACTIVATE received sene=east"))
            self.east.append((tc - 2_900, E + "nextgsim_gnb::sene: SEN2 report sent (first) sene=east"))
            self.actions.append({"action": "assistance", "sub": "sp-1", "n": 10, "tMs": T0 + 2000})
        getattr(self, "arm_" + self.arm.replace("-", "_"))()

    def senf_hint(self, at, validation="PASS", n=34, sent=True, oid=OID):
        tail = "" if sent else " not sent (no-hints)"
        self.senf.append((at, E + f"nextgcore_senfd: [demo:d442s-sense-to-connect] SENF mobility-hint obj={oid} "
                          f"senE=west to=east nci=000000020 in_ms=1000 validation={validation} n={n}{tail}"))
        if sent:
            self.hint_at = at
            self.hint_cmd = {"type": "HINT", "objectId": oid, "reportSeq": 1, "detectionIds": [0],
                             "nextSenE": {"seneId": "east", "nci": "000000020"}, "crossingInMs": 1000,
                             "validation": validation, "validationN": n}
        label = "true" if sent else "false"
        self.metrics += f'senf_mobility_hints_total{{validation="{validation}",sent="{label}"}} 1\n'

    def gnb(self, text, at, log=None):
        (self.west if log is None else log).append(
            (at, E + "nextgsim_gnb::sene: [demo:d442s-sense-to-connect] " + text))

    def a3_chain(self, at=None):
        """No hint acted: the UE's A3 for pci 32 just after t_c, then the
        report, the command, amfd's HandoverRequired and the relocation."""
        at = self.t_c + 600 if at is None else at
        self.ue.append((at, E + "nextgsim_ue::rrc: MEAS: A3 entering pci=32 serving=-80 neighbour=-77"))
        self.ue.append((at + 5, E + "nextgsim_ue::rrc: Measurement report generated: meas_id=1, event=A3, "
                        "cells_triggered=1, reports_sent=1"))
        self.amf.append((at + 40, "INFO amfd: HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs)"))
        self.ue.append((at + 120, E + "nextgsim_ue::rrc: Received handover command: target_pci=32 "
                        "(local cell resolved later) serving=-80 target=-77"))
        self.amf.append((at + 300, "INFO amfd: UE 1 relocated to target gNB (association 2)"))

    def hinted_ho(self, oid=OID):
        """gnb-west acts on the HINT: RRC, amfd, the UE, then acted."""
        at = self.hint_at
        self.west.append((at + 50, E + f"nextgsim_gnb::rrc: RRC: sensing-hinted handover for UE {UE_ID} to cell 32 "
                          f"(obj {oid}, crossing in 1000 ms)"))
        self.amf.append((at + 90, "INFO amfd: HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs)"))
        self.ue.append((at + 170, E + "nextgsim_ue::rrc: Received handover command: target_pci=32 "
                        "(local cell resolved later) serving=-84 target=-87"))
        self.gnb(f"ISAC: SEN2 hint obj={oid} acted (UE {UE_ID})", at + 180)
        self.amf.append((at + 350, "INFO amfd: UE 1 relocated to target gNB (association 2)"))

    def record(self, decision, reason=None, outcome=None, oid=OID):
        rec = {"t_ms": self.t_c - 1000, "ue_id": UE_ID, "target_cell": 32, "crossing_in_ms": 1000,
               "decision": decision}
        if reason:
            rec["reason"] = reason
        rec["outcome"] = {"outcome": outcome} if outcome else None
        counters = {"received": 1, "refused": {reason: 1} if reason else {}}
        counters.update({"observed": 1} if decision == "observed" else {decision: 1} if decision != "refused" else {})
        if outcome:
            counters[outcome] = 1
        self.isac["west"] = isac({oid: rec}, counters=counters)

    # -- the arms ------------------------------------------------------------------

    def arm_main(self):
        self.senf_hint(self.t_c - 1_100)
        self.hinted_ho()
        self.record("sent", outcome="acted")

    def arm_no_hints(self):
        self.senf_hint(self.t_c - 1_100, sent=False)
        self.gnb("no HINT received yet sene=west (is senfd d442s on?)", T0 + 34_000)
        self.a3_chain()

    def arm_runtime_switch(self):
        self.facts["switch_ms"] = self.t_c - 20_000
        self.west.append((self.t_c - 19_990, W + "nextgsim_demo: [demo:d442s-sense-to-connect] audit: mode act -> "
                          "observe from nr-cli; applies to the next decision"))
        self.senf_hint(self.t_c - 1_100)
        self.gnb(f"ISAC: SEN2 hint obj={OID} observe (validation=PASS, in_ms=1000)", self.t_c - 1_050)
        self.record("observed")
        self.a3_chain()

    def arm_observe(self):
        self.senf_hint(self.t_c - 1_100)
        self.gnb(f"ISAC: SEN2 hint obj={OID} observe (validation=PASS, in_ms=1000)", self.t_c - 1_050)
        self.record("observed")
        self.a3_chain()

    def arm_truth_offset(self):
        self.facts["truth_offset_m"] = 15
        self.senf_hint(self.t_c - 1_100, validation="FAIL", n=34)
        self.gnb(f"ISAC: SEN2 hint obj={OID} refused validation=FAIL n=34", self.t_c - 1_050)
        self.record("refused", reason="validation_not_pass")
        self.a3_chain()

    def arm_consent_off(self):
        self.facts.update({"consent_off_ms": self.t_c - 20_000, "consent_ue": UE_ID})
        self.gnb(f"isac-consent UE {UE_ID} off (from nr-cli)", self.t_c - 19_990)
        self.senf_hint(self.t_c - 1_100)
        self.gnb(f"ISAC: SEN2 hint obj={OID} unlinked", self.t_c - 1_050)
        self.record("refused", reason="unlinked")
        self.a3_chain()

    def arm_senf_restart(self, oid2=OID2):
        # The hover is held HOLD_S longer. senf dies at r, 15 s after its
        # first life's track, and starts again 2 s later; gnb-west sets SEN2
        # up again, the AF subscribes again (SUBSCRIPTION_NOT_FOUND) and the
        # notifies resume 8 s after r, with the drone as oid2 (senfd numbers
        # from 1 in each life, so it may be OID again). The second life
        # validates the rest of the hover, so its HINT is PASS and gnb-west
        # acts on it; senfd repeats the HINT, refused in the holdoff.
        r = T0 + 19_000
        self.facts["restart_ms"] = r
        self.restart_at = r
        self.resume_at = r + 8_000
        self.resume_oid = oid2
        self.senf.append((r + 2_000, E + "nextgcore_senfd: SENF started with no track state mode=Honest origin=set"))
        self.west.append((r + 3_000, E + "nextgsim_gnb::sene: SEN2 setup sene=west state=IDLE period_ms=100"))
        self.af.append((r + 6_990, "AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND sub=sp-1 attempt=1/3"))
        self.af.append((r + 7_000, f"AF: SUBSCRIBED sub={SP_RESUB} mode=periodic"))
        self.af.append((r + 7_010, "AF: SUBSCRIBED sub=5e0b8d61c4a7f392 mode=event"))
        self.senf.append((r + 6_000, E + f"nextgcore_senfd: track obj={oid2} confirmed (seneId west)"))
        # The {west} phase ends at the predicted entry; its lines come once
        # its last epoch settles.
        ends, settled = self.t_c - 9_000, self.t_c - 6_000
        self.verdict_at = settled
        for t in range(self.resume_at, ends, 1_000):
            self.epoch(t, settled, oid2)
        self.verdict(settled, (ends - self.resume_at) // 1_000)
        for t in range(self.resume_at + ((ends - self.resume_at) // 1_000 + 1) * 1_000, self.t_c + 2_000, 1_000):
            self.epoch(t, self.t_c + 8_000, oid2, phase="{west,east}")
        self.senf_hint(self.t_c - 1_100, n=28, oid=oid2)
        self.hinted_ho(oid2)
        self.gnb(f"ISAC: SEN2 hint obj={oid2} refused reason=duplicate_in_holdoff (in_ms=-163)", self.t_c - 100)
        self.record("refused", reason="duplicate_in_holdoff", oid=oid2)
        self.isac["west"] = isac(s.isac_hints(self.isac["west"])["hints"],
                                 counters={"received": 2, "sent": 1, "acted": 1, "failed": 0,
                                           "refused": {"duplicate_in_holdoff": 1}})

    def epoch(self, t, at, oid, phase="{west}", sub=SP_RESUB):
        """senfd's line, logged at `at`, for the matched epoch at t."""
        self.senf.append((at, E + f"nextgcore_senfd::validating: SENF validation-epoch sub={sub} phase={phase} "
                          f"t={ta.rfc3339(t)} drone={oid} truth_t={ta.rfc3339(t)} err_h=0.300 err_v=0.100 "
                          "acc_h=1 acc_v=1 cov95=1"))

    def verdict(self, at, n, phase="{west}"):
        self.senf.append((at, E + f"nextgcore_senfd::validating: SENF validation phase={phase} n={n} "
                          f"acc_h={n}/{n} acc_v={n}/{n} cov95={n}/{n} no_drone=0 no_truth=0 no_velocity=0 "
                          "floor=20 verdict=PASS"))

    def arm_off_all(self):
        self.senf.append((T0 - 31_500, W + "nextgcore_senfd: senf.sen2.capture_path /var/lib/senf/sen2.jsonl "
                          "ignored: the SEN2 capture belongs to demo d442a-senf-tracking"))
        self.actions.append({"action": "assistance", "sub": "sp-1", "n": 10, "tMs": T0 + 2000,
                             "status": 404, "dropped": True})
        self.isac = {"west": REFUSAL, "east": REFUSAL}
        self.sen2 = []
        self.a3_chain()

    def arm_off_senf(self):
        self.gnb("no HINT received yet sene=west (is senfd d442s on?)", T0 + 34_000)
        if self.shape == "demo-disabled":
            self.sen2 = []
        self.a3_chain()

    def arm_off_gnb(self):
        self.isac = {"west": REFUSAL, "east": REFUSAL}
        if self.shape != "demo-disabled":
            self.senf_hint(self.t_c - 1_100)
            self.west.append((self.t_c - 1_095, E + "nextgsim_gnb::sene: [demo:d442a-senf-tracking] SEN2 HINT "
                              "ignored: d442s-sense-to-connect not enabled"))
        else:
            self.senf_hint(self.t_c - 1_100, validation="UNKNOWN", n=0)
        self.a3_chain()

    def arm_off_both(self):
        self.isac = {"west": REFUSAL, "east": REFUSAL}
        self.a3_chain()

    def arm_mixed(self):
        self.west.append((T0 - 18_000, W + "nextgsim_gnb::sene: sen2.link_consent ignored: it belongs to demo "
                          "d442s-sense-to-connect, which is not built or not active"))
        self.senf_hint(self.t_c - 1_100)
        self.west.append((self.t_c - 1_095, E + "nextgsim_gnb::sene: [demo:d442a-senf-tracking] SEN2 HINT "
                          "ignored: d442s-sense-to-connect not enabled"))
        self.isac = {"west": REFUSAL, "east": REFUSAL}
        self.a3_chain()

    # -- writing -----------------------------------------------------------------

    def objects(self, k, t, p):
        if not self.tracked() or k < 4:
            return []
        if getattr(self, "second_track", False) and 50 <= k < 50 + ta.s.TRUTH_ASSOCIATION_M:
            return [ta.wire_object(OID, (p[0] + 0.3, p[1] - 0.2, p[2]), t),
                    ta.wire_object(OID2, (p[0], p[1] + 1.5, p[2]), t)]
        oid = OID
        if getattr(self, "resume_at", None) is not None and t + 30 >= self.resume_at:
            oid = self.resume_oid
        return [ta.wire_object(oid, (p[0] + 0.3, p[1] - 0.2, p[2]), t, h_speed=self.speed * 3.6 if t > T0 + self.start * 1000
                               else 0.0, bearing=45)]

    def write(self, d):
        self.truth = []
        for k in range(0, (self.end - T0) // 200 + 1):
            t = T0 + k * 200
            p = drone_at(k * 0.2, self.speed, self.start)
            self.truth.append({"t_ms": t, "x": round(p[0], 3), "y": round(p[1], 3), "z": round(p[2], 3)})
        notifies = list(self.notifies)
        sen2 = list(self.sen2)
        east_first = self.t_c - 2_900
        hint_at = getattr(self, "hint_at", None)
        for k in range(0, (self.end - T0) // 1000 + 1):
            t = T0 + k * 1000
            p = drone_at(k, self.speed, self.start)
            # senfd keeps its Nsenf subscriptions in memory: no S-P notify
            # follows a senf restart until the AF has subscribed again.
            restarted = self.arm == "senf-restart" and t + 30 >= self.restart_at
            resumed = restarted and self.resume_at is not None and t + 30 >= self.resume_at
            if not restarted or resumed:
                notifies.append({"kind": "report", "role": "periodic", "sub": SP_RESUB if resumed else "sp-1",
                                 "correlationId": "c",
                                 "status": 204, "body": {"reportId": k, "objects": self.objects(k, t, p)},
                                 "tMs": t + 30})
            if not self.sen2:
                continue
            for sene, pos in (("west", WEST), ("east", EAST)):
                if sene == "east" and t < east_first:
                    continue
                det = ta.polar(pos, p)
                sen2.append({"arrivalMs": t + 5, "endpoint": "reports",
                             "request": {"seneId": sene, "seq": k, "tMs": t,
                                         "detections": [dict(det, detectionId=0)] if det["rangeM"] <= 90 else []},
                             "response": {"state": "ACTIVE", "commands": []}})
        if hint_at is not None and self.sen2:
            sen2.append({"arrivalMs": hint_at, "endpoint": "reports",
                         "request": {"seneId": "west", "seq": 999, "tMs": hint_at - 5, "detections": []},
                         "response": {"state": "ACTIVE", "commands": [self.hint_cmd]}})
            sen2.sort(key=lambda r: r["arrivalMs"])
        os.makedirs(os.path.join(d, "sen2"), exist_ok=True)
        os.makedirs(os.path.join(d, "config"), exist_ok=True)
        for name, lines in (("senf", self.senf), ("gnb-west", self.west), ("gnb-east", self.east),
                            ("ue", self.ue), ("af", self.af), ("amf", self.amf)):
            with open(os.path.join(d, f"{name}.log"), "w") as f:
                for ms, text in sorted(lines, key=lambda x: x[0]):
                    line = ta.stamp(ms, name, text)
                    f.write((line.split(" | ", 1)[1] if self.kubectl else line) + "\n")
        for name, recs in (("truth.jsonl", self.truth), ("af-notifies.jsonl", notifies),
                           ("af.jsonl", self.actions), ("sen2/sen2.jsonl", sen2)):
            with open(os.path.join(d, name), "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
        for name, body in (("metrics.prom", self.metrics), ("gnb-west.isac-hints", self.isac["west"]),
                           ("gnb-east.isac-hints", self.isac["east"]), ("ping.txt", self.ping)):
            with open(os.path.join(d, name), "w") as f:
                f.write(body)
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump(self.facts, f)
        ue = "ue.yaml" if self.path == "p1" else "ue-slow.yaml"
        for dst, src in (("gnb-west.yaml", "gnb-west.yaml"), ("gnb-east.yaml", "gnb-east.yaml"), ("ue.yaml", ue)):
            shutil.copyfile(os.path.join(CONFIG, src), os.path.join(d, "config", dst))
        if self.empty_config:
            open(os.path.join(d, "config", self.empty_config), "w").close()
        for name in self.drop:
            p = os.path.join(d, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)


class SameIdRestart(Run):
    """The senf-restart run with the drone as OID in both senfd lives."""

    def arm_senf_restart(self, oid2=OID):
        super().arm_senf_restart(oid2)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="d442s-score-")

    def tearDown(self):
        shutil.rmtree(self.d)

    def score(self, run, arm=None, path=None):
        shutil.rmtree(self.d)
        os.makedirs(self.d)
        run.write(self.d)
        devnull = open(os.devnull, "w")
        old = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = devnull
        try:
            rc = s.score(arm or run.arm, self.d, path, run.shape)
        finally:
            sys.stdout, sys.stderr = old
            devnull.close()
        with open(os.path.join(self.d, "score.json")) as f:
            return rc, json.load(f)

    def assertPasses(self, run, arm=None, path=None):
        rc, got = self.score(run, arm, path)
        self.assertEqual((rc, got["verdict"]), (0, "PASS"), got)
        return got

    def assertFailsWith(self, run, text, arm=None):
        rc, got = self.score(run, arm)
        self.assertEqual(rc, 1, got)
        self.assertTrue(any(text in f for f in got["fails"]), (text, got["fails"]))
        return got

    def assertHarness(self, run, text, path=None):
        rc, got = self.score(run, path=path)
        self.assertEqual(rc, 3, got)
        self.assertTrue(any(text in h for h in got["harness"]), (text, got["harness"]))

    # -- the geometry and the layout ---------------------------------------------------

    def test_the_plan_crossing_times(self):
        # S3 plan D1: t_c 44.92 s on p1, 54.86 s on p2.
        self.assertAlmostEqual(t_c_s(2.5), 44.92, delta=0.01)
        self.assertAlmostEqual(t_c_s(1.5), 54.86, delta=0.01)

    def test_the_layout_is_pinned(self):
        self.assertEqual(s.LAYOUT, "d442s-run/1")
        self.assertEqual(s.RUN_FILES, (
            "senf.log", "gnb-west.log", "gnb-east.log", "ue.log", "af.log", "amf.log", "truth.jsonl",
            "af-notifies.jsonl", "af.jsonl", "sen2", "metrics.prom", "run.json", "config",
            "gnb-west.isac-hints", "gnb-east.isac-hints", "ping.txt"))
        self.assertEqual(s.K_ARMS, ("main", "no-hints", "runtime-switch", "truth-offset", "consent-off",
                                    "senf-restart", "off-all"))

    # -- every arm's healthy run passes ----------------------------------------------------

    def test_main_passes_on_both_paths(self):
        for path in ("p1", "p2"):
            got = self.assertPasses(Run("main", path), path=path)
            self.assertEqual(got["facts"]["path"], path)
            self.assertAlmostEqual(got["facts"]["t_c_ms"], Run("main", path).t_c, delta=60)
            self.assertEqual(got["facts"]["ho_required_minus_tc_ms"], -1010)

    def test_every_k_arm_passes(self):
        for arm in s.K_ARMS[1:]:
            with self.subTest(arm=arm):
                self.assertPasses(Run(arm))

    def test_observe_passes(self):
        self.assertPasses(Run("observe"))

    def test_the_compose_only_off_arms_pass(self):
        for arm in ("off-senf", "off-gnb"):
            for shape in s.OFF_SHAPES:
                with self.subTest(arm=arm, shape=shape):
                    self.assertPasses(Run(arm, shape=shape))
        for arm in ("off-both", "mixed"):
            with self.subTest(arm=arm):
                self.assertPasses(Run(arm))

    def test_kubectl_timestamps_and_busybox_ping_pass(self):
        r = Run("main", "p2")
        r.kubectl = True
        r.ping = BUSYBOX.format(n=20)
        self.assertPasses(r)

    def test_no_hints_writes_window_json(self):
        r = Run("no-hints", "p2")
        self.assertPasses(r)
        with open(os.path.join(self.d, "window.json")) as f:
            w = json.load(f)
        self.assertEqual(set(w), {"layout", "path", "t_c_ms", "a3_logged_minus_tc_ms", "ho_required_minus_tc_ms"})
        self.assertEqual((w["layout"], w["path"]), ("d442s-run/1", "p2"))
        self.assertAlmostEqual(w["a3_logged_minus_tc_ms"], 600, delta=60)
        self.assertAlmostEqual(w["ho_required_minus_tc_ms"], 640, delta=60)

    def test_unknown_run_json_keys_are_ignored(self):
        r = Run("main")
        r.facts.update({"nodes": ["kind-worker"], "senf_restart_count": 0})
        self.assertPasses(r)

    # -- harness errors: exit 3 --------------------------------------------------------

    def test_a_path_other_than_the_run_is_a_harness_error(self):
        self.assertHarness(Run("main", "p1"), "run.json path is p1, --path says p2", path="p2")

    def test_no_path_is_a_harness_error(self):
        r = Run("main")
        del r.facts["path"]
        self.assertHarness(r, "run.json path is None")

    def test_every_missing_run_file_is_a_harness_error(self):
        for name in s.RUN_FILES:
            with self.subTest(name=name):
                r = Run("main")
                r.drop = {name}
                self.assertHarness(r, f"run file missing: {name}")

    def test_an_empty_config_is_a_harness_error(self):
        r = Run("main")
        r.empty_config = "ue.yaml"
        self.assertHarness(r, "config/ue.yaml missing or empty")

    def test_an_empty_capture_is_no_capture_but_scorable(self):
        r = Run("no-hints")
        r.sen2 = []
        self.assertPasses(r)

    # -- main's controls -----------------------------------------------------------------

    def test_main_two_handovers_fail(self):
        r = Run("main")
        r.a3_chain()
        self.assertFailsWith(r, "main: amfd logged 2 HandoverRequired, expected exactly one")

    def test_main_a3_before_the_command_fails(self):
        r = Run("main")
        r.ue.append((r.hint_at + 100, E + "nextgsim_ue::rrc: MEAS: A3 entering pci=32 serving=-84 neighbour=-87"))
        self.assertFailsWith(r, "main: the UE logged A3 entering pci=32 before the handover command")

    def test_main_validation_fail_fails(self):
        r = Run("main")
        r.senf = [x for x in r.senf if "mobility-hint" not in x[1]]
        r.senf_hint(r.t_c - 1_100, validation="FAIL")
        self.assertFailsWith(r, "main: HINT validation=FAIL, expected PASS")

    def test_main_a_hint_on_few_epochs_is_vacuous(self):
        r = Run("main")
        r.senf = [x for x in r.senf if "mobility-hint" not in x[1]]
        r.senf_hint(r.t_c - 1_100, n=19)
        self.assertFailsWith(r, "main: vacuous: HINT n=19 < 20")

    def test_main_a_handover_outside_the_window_fails(self):
        r = Run("main")
        r.hint_at = r.t_c - 1_500
        r.amf = [x for x in r.amf if "HandoverRequired" not in x[1] and "relocated" not in x[1]]
        r.amf.append((r.t_c - 1_400, "INFO amfd: HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs)"))
        r.amf.append((r.t_c - 1_100, "INFO amfd: UE 1 relocated to target gNB (association 2)"))
        self.assertFailsWith(r, "main: HandoverRequired at t_c-1400 ms, outside [-1300, +450] ms")

    def test_main_no_acted_fails(self):
        r = Run("main")
        r.west = [x for x in r.west if "acted (UE" not in x[1]]
        self.assertFailsWith(r, "main: gnb-west: 1 sensing-hinted handover(s), 0 acted, for obj=7")

    def test_main_hint_not_in_the_capture_fails(self):
        r = Run("main")
        r.hint_cmd = dict(r.hint_cmd, objectId="99")
        self.assertFailsWith(r, "main: no HINT for obj=7 on a west answer in the capture")

    def test_main_hint_before_east_reports_fails(self):
        r = Run("main")
        r.hint_at = r.t_c - 3_500
        self.assertFailsWith(r, "main: east's first report is not before the HINT")

    def test_main_19_pings_fail(self):
        r = Run("main")
        r.ping = IPUTILS.format(n=19)
        self.assertFailsWith(r, "main: 19/20 pings after the relocation")

    def test_main_isac_hints_must_show_acted(self):
        r = Run("main")
        r.record("sent")
        self.assertFailsWith(r, "main: isac-hints obj=7 is ('sent', None, None), expected ('sent', None, 'acted')")

    def main_as_k8s(self):
        """The main arm as 20261231T225320Z-hints logged it on k8s: waiting,
        waiting, acted, then senfd's next HINT past the crossing, refused in the
        holdoff. isac-hints keeps the refusal as obj's record."""
        r = Run("main")
        r.gnb(f"ISAC: SEN2 hint obj={OID} waiting (in_ms=2779)", r.t_c - 2_779)
        r.gnb(f"ISAC: SEN2 hint obj={OID} waiting (in_ms=1789)", r.t_c - 1_789)
        r.gnb(f"ISAC: SEN2 hint obj={OID} refused reason=duplicate_in_holdoff (in_ms=-271)", r.t_c + 162)
        r.isac["west"] = isac(
            {OID: {"crossing_in_ms": -271, "decision": "refused", "outcome": None, "reason": "duplicate_in_holdoff",
                   "t_ms": round(r.t_c + 162), "target_cell": 32, "ue_id": None}},
            counters={"acted": 1, "dropped": 0, "failed": 0, "links_evicted": 0, "observed": 0, "received": 4,
                      "refused": {"duplicate_in_holdoff": 1}, "sent": 1, "superseded": 0, "waiting": 2})
        return r

    def test_main_a_later_refused_hint_passes(self):
        self.assertPasses(self.main_as_k8s())

    def test_main_a_refusal_before_the_act_fails(self):
        r = self.main_as_k8s()
        r.isac["west"] = re.sub(r'"t_ms": \d+', f'"t_ms": {round(r.t_c - 2_000)}', r.isac["west"])
        self.assertFailsWith(r, "main: isac-hints obj=7 is ('refused', 'duplicate_in_holdoff', None), expected")

    def test_main_a_later_refusal_needs_one_sent_and_acted(self):
        for bad in ('"sent": 1', "2"), ('"sent": 1', "0"), ('"acted": 1', "0"), ('"failed": 0', "1"):
            with self.subTest(bad=bad):
                r = self.main_as_k8s()
                r.isac["west"] = r.isac["west"].replace(bad[0], bad[0][:-1] + bad[1])
                self.assertFailsWith(r, "main: isac-hints counters sent/acted/failed are")

    def test_main_an_area_event_fails(self):
        r = Run("main")
        r.af.append((r.t_c, f"AF: EVENT ENTERING obj={OID} sub=se-1"))
        self.assertFailsWith(r, "main: 1 AF EVENT line(s)")

    def test_main_two_tracks_fail(self):
        r = Run("main")
        r.second_track = True
        self.assertFailsWith(r, "main: objectIds associated with truth: 2")

    # -- the other arms' controls ----------------------------------------------------------

    def test_no_hints_a_sent_hint_fails(self):
        r = Run("no-hints")
        r.senf = [x for x in r.senf if "mobility-hint" not in x[1]]
        r.senf_hint(r.t_c - 1_100)
        self.assertFailsWith(r, "no-hints: 1 HINT(s) in the SEN2 capture")

    def test_no_hints_without_the_no_hint_line_fails(self):
        r = Run("no-hints")
        r.west = [x for x in r.west if "no HINT received yet" not in x[1]]
        self.assertFailsWith(r, "no-hints: gnb-west logged `no HINT received yet sene=west` 0 times, expected 1")

    def test_a_hinted_handover_fails_an_a3_arm(self):
        r = Run("truth-offset")
        r.west.append((r.t_c - 1_000, E + "nextgsim_gnb::rrc: RRC: sensing-hinted handover for UE 1 to cell 32 "
                       "(obj 7, crossing in 1000 ms)"))
        self.assertFailsWith(r, "truth-offset: gnb-west started a sensing-hinted handover")

    def test_runtime_switch_observe_before_the_switch_fails(self):
        r = Run("runtime-switch")
        r.west = [x for x in r.west if "audit: mode" not in x[1]]
        r.west.append((r.t_c - 900, W + "nextgsim_demo: [demo:d442s-sense-to-connect] audit: mode act -> "
                       "observe from nr-cli; applies to the next decision"))
        self.assertFailsWith(r, "runtime-switch: the observe line is not after the switch")

    def observe_as_k8s(self, arm):
        """The observe decision as 20261222T102122Z-observe logged it on k8s:
        waiting, waiting, observe at in_ms=804, then senfd's next HINT 184 ms
        past the crossing with the overlap's verdict, refused. isac-hints keeps
        the refusal as obj's record and counts the observe."""
        r = Run(arm)
        r.west = [x for x in r.west if "ISAC: SEN2 hint" not in x[1]]
        r.gnb(f"ISAC: SEN2 hint obj={OID} waiting (in_ms=2790)", r.t_c - 2_790)
        r.gnb(f"ISAC: SEN2 hint obj={OID} waiting (in_ms=1296)", r.t_c - 1_296)
        r.gnb(f"ISAC: SEN2 hint obj={OID} observe (validation=PASS, in_ms=804)", r.t_c - 804)
        r.gnb(f"ISAC: SEN2 hint obj={OID} refused validation=FAIL n=29", r.t_c + 184)
        r.isac["west"] = isac(
            {OID: {"crossing_in_ms": -184, "decision": "refused", "outcome": None, "reason": "validation_not_pass",
                   "t_ms": r.t_c + 184, "target_cell": None, "ue_id": None}},
            counters={"acted": 0, "dropped": 0, "failed": 0, "links_evicted": 0, "observed": 1, "received": 4,
                      "refused": {"validation_not_pass": 1}, "sent": 0, "superseded": 0, "waiting": 2})
        return r

    def test_observe_a_later_refused_hint_passes(self):
        for arm in ("runtime-switch", "observe"):
            with self.subTest(arm=arm):
                self.assertPasses(self.observe_as_k8s(arm))

    def test_observe_never_observed_fails(self):
        for arm in ("runtime-switch", "observe"):
            with self.subTest(arm=arm):
                r = self.observe_as_k8s(arm)
                r.west = [x for x in r.west if " observe (validation=PASS" not in x[1]]
                r.isac["west"] = r.isac["west"].replace('"observed": 1', '"observed": 0')
                got = self.assertFailsWith(r, f"{arm}: no `observe` decision for obj={OID}")
                self.assertTrue(any("counters.observed is 0" in f for f in got["fails"]), got["fails"])

    def test_observe_after_t_c_fails(self):
        r = self.observe_as_k8s("observe")
        r.west = [(r.t_c + 100 if " observe (validation=PASS" in t else ms, t) for ms, t in r.west]
        self.assertFailsWith(r, f"observe: the first observe for obj={OID} is not before t_c")

    def test_observe_isac_hints_without_the_observe_count_fails(self):
        r = self.observe_as_k8s("observe")
        r.isac["west"] = r.isac["west"].replace('"observed": 1', '"observed": 0')
        self.assertFailsWith(r, "observe: isac-hints counters.observed is 0, expected >= 1")

    def test_observe_a_sent_record_fails(self):
        r = self.observe_as_k8s("observe")
        r.isac["west"] = r.isac["west"].replace('"decision": "refused"', '"decision": "sent"')
        self.assertFailsWith(r, f"observe: isac-hints obj={OID} last decision is 'sent'")

    def test_runtime_switch_without_switch_ms_is_a_harness_error(self):
        r = Run("runtime-switch")
        del r.facts["switch_ms"]
        rc, got = self.score(r)
        self.assertEqual(rc, 3, got)
        self.assertIn("runtime-switch: run.json has no switch_ms", got["harness"])

    def test_consent_off_acted_fails(self):
        r = Run("consent-off")
        r.gnb(f"ISAC: SEN2 hint obj={OID} acted (UE {UE_ID})", r.t_c - 900)
        self.assertFailsWith(r, "consent-off: gnb-west acted on obj=7 without consent")

    def test_consent_off_unlinked_before_the_change_fails(self):
        r = Run("consent-off")
        r.west = [x for x in r.west if "isac-consent" not in x[1]]
        r.gnb(f"isac-consent UE {UE_ID} off (from nr-cli)", r.t_c - 500)
        self.assertFailsWith(r, "consent-off: expected unlinked for obj=7 after `isac-consent ... off`")

    def test_consent_off_names_the_ue(self):
        r = Run("consent-off")
        r.facts["consent_ue"] = 2
        self.assertFailsWith(r, "consent-off: no `isac-consent UE 2 off` on gnb-west")

    def test_senf_restart_needs_a_start_line_per_life(self):
        r = Run("senf-restart")
        r.senf = [x for x in r.senf if not (x[0] > T0 and "SENF started with no track state" in x[1])]
        self.assertFailsWith(r, "senf-restart: 1 'SENF started with no track state' line(s), one per life expected (2)")

    def test_senf_restart_needs_a_track_after_the_restart(self):
        r = Run("senf-restart")
        r.senf = [x for x in r.senf if f"track obj={OID2} confirmed" not in x[1]]
        self.assertFailsWith(r, f"senf-restart: the truth-associated obj={OID2}@life2 was not confirmed after "
                                "the second start")

    def test_senf_restart_tracks_the_drone_in_each_life(self):
        got = self.assertPasses(Run("senf-restart"))
        self.assertGreater(got["facts"]["sp_notifies_after_restart"], 0)
        self.assertEqual(got["facts"]["associated_by_life"], [f"{OID}@life1", f"{OID2}@life2"])

    def test_senf_restart_with_the_same_objectid_in_each_life(self):
        # senfd numbers from 1 in each life: the drone may be OID in both.
        got = self.assertPasses(SameIdRestart("senf-restart"))
        self.assertEqual(got["facts"]["associated_by_life"], [f"{OID}@life1", f"{OID}@life2"])

    def test_senf_restart_needs_the_notifies_to_resume(self):
        # Before the AF subscribed again (nextgcore), nothing followed.
        r = Run("senf-restart")
        r.resume_at = None
        self.assertFailsWith(r, "senf-restart: no S-P notify under the re-subscription")

    def rehint(self, r, **kw):
        """r with its HINT line and command replaced."""
        r.senf = [x for x in r.senf if "mobility-hint" not in x[1]]
        r.senf_hint(kw.pop("at", r.t_c - 1_100), oid=kw.pop("oid", OID2), **kw)
        return r

    def test_senf_restart_passes_on_both_paths(self):
        for path in ("p1", "p2"):
            with self.subTest(path=path):
                got = self.assertPasses(Run("senf-restart", path), path=path)
                self.assertGreaterEqual(got["facts"]["life2_epochs_before_hint"], 28)

    def test_senf_restart_needs_the_second_life_to_re_earn_pass(self):
        for validation in ("UNKNOWN", "FAIL"):
            with self.subTest(validation=validation):
                self.assertFailsWith(self.rehint(Run("senf-restart"), validation=validation),
                                     f"senf-restart: HINT validation={validation}, expected PASS")
        self.assertFailsWith(self.rehint(Run("senf-restart"), n=19), "senf-restart: vacuous: HINT n=19 < 20")

    def test_senf_restart_needs_a_hint_of_the_second_life(self):
        # A first-life HINT for the same objectId is not the second life's.
        r = SameIdRestart("senf-restart")
        self.rehint(r, oid=OID, at=r.restart_at - 500)
        self.assertFailsWith(r, f"senf-restart: no `SENF mobility-hint obj={OID}` line")

    def test_senf_restart_a_stale_first_life_pass_fails(self):
        # A PASS on the first life's epochs: sent before the second life has
        # a verdict, and resting on more epochs than that life has matched.
        r = Run("senf-restart")
        got = self.assertFailsWith(self.rehint(r, at=r.resume_at + 3_000, n=28),
                                   "senf-restart: a PASS HINT")
        self.assertTrue(any("the HINT's n=28 exceeds the second life's 4 matched epochs" in f
                            for f in got["fails"]), got["fails"])

    def test_senf_restart_n_counts_only_the_second_lifes_epochs(self):
        # Boundary: n may equal the life's matched epochs, not exceed them.
        own = self.assertPasses(Run("senf-restart"))["facts"]["life2_epochs_before_hint"]
        self.assertPasses(self.rehint(Run("senf-restart"), n=own))
        self.assertFailsWith(self.rehint(Run("senf-restart"), n=own + 1),
                             f"senf-restart: the HINT's n={own + 1} exceeds the second life's {own} matched epochs")

    def test_senf_restart_a_first_life_epoch_after_the_restart_fails(self):
        text = "validation epoch(s) are not its own"
        r = Run("senf-restart")
        r.epoch(r.restart_at - 3_000, r.verdict_at, OID2)
        self.assertFailsWith(r, text)
        r = Run("senf-restart")
        r.epoch(r.resume_at + 5_000, r.verdict_at, OID2, sub="sp-1")
        self.assertFailsWith(r, text)
        r = Run("senf-restart")
        r.senf = [x for x in r.senf if "validation-epoch" not in x[1]]
        self.assertFailsWith(r, "senf-restart: 0 of the second life's 0 " + text)

    def test_senf_restart_needs_a_second_life_verdict(self):
        r = Run("senf-restart")
        r.senf = [x for x in r.senf if "SENF validation phase=" not in x[1]]
        # The first life's own verdict does not stand in for it.
        r.verdict(r.restart_at - 1_000, 14)
        self.assertFailsWith(r, "senf-restart: no `SENF validation phase=` verdict after the second start")

    def test_senf_restart_an_action_before_the_first_verdict_fails(self):
        r = Run("senf-restart")
        r.senf = [x for x in r.senf if "SENF validation phase=" not in x[1]]
        r.verdict(r.hint_at + 100, 30)
        self.assertFailsWith(r, "senf-restart: gnb-west acted before the second life's first verdict")

    def test_senf_restart_an_action_before_the_second_setup_fails(self):
        text = "senf-restart: gnb-west acted on a hint before its second setup (the first life's)"
        r = Run("senf-restart")
        r.gnb(f"ISAC: SEN2 hint obj={OID} acted (UE {UE_ID})", r.restart_at - 500)
        self.assertFailsWith(r, text)
        r = Run("senf-restart")
        r.west.append((r.restart_at - 500, E + f"nextgsim_gnb::rrc: RRC: sensing-hinted handover for UE {UE_ID} "
                       f"to cell 32 (obj {OID}, crossing in 1000 ms)"))
        self.assertFailsWith(r, text)

    def test_senf_restart_a_first_life_object_after_the_restart_fails(self):
        r = Run("senf-restart")
        r.senf_hint(r.t_c - 1_000, oid=OID)
        self.assertFailsWith(r, f"senf-restart: a HINT for obj={OID}, which the second life never confirmed")
        r = Run("senf-restart")
        r.west.append((r.t_c - 500, E + f"nextgsim_gnb::rrc: RRC: sensing-hinted handover for UE {UE_ID} "
                       f"to cell 32 (obj {OID}, crossing in 1000 ms)"))
        self.assertFailsWith(r, f"senf-restart: gnb-west started a hinted handover for obj={OID}, not {OID2}@life2")

    def test_senf_restart_needs_the_hinted_handover(self):
        r = Run("senf-restart")
        r.west = [x for x in r.west if "sensing-hinted" not in x[1]]
        self.assertFailsWith(r, f"senf-restart: gnb-west: 0 sensing-hinted handover(s), 1 acted, for obj={OID2}")
        r = Run("senf-restart")
        r.west = [(ms, x.replace("to cell 32", "to cell 16")) for ms, x in r.west]
        self.assertFailsWith(r, "senf-restart: gnb-west: 1 sensing-hinted handover(s), 1 acted")
        r = Run("senf-restart")
        r.ue.append((r.hint_at + 100, E + "nextgsim_ue::rrc: MEAS: A3 entering pci=32 serving=-84 neighbour=-87"))
        self.assertFailsWith(r, "senf-restart: the UE logged A3 entering pci=32 before the handover command")

    def test_senf_restart_needs_one_handover_and_its_relocation(self):
        r = Run("senf-restart")
        r.amf.append((r.t_c + 5_000, "INFO amfd: HandoverRequired (amf_ue_ngap_id=1, ran_ue_ngap_id=1, type=Intra5gs)"))
        self.assertFailsWith(r, "senf-restart: amfd logged 2 HandoverRequired, expected exactly one")
        r = Run("senf-restart")
        r.amf = [x for x in r.amf if "relocated" not in x[1]]
        self.assertFailsWith(r, "senf-restart: no `relocated to target gNB` after the HandoverRequired")

    def test_senf_restart_needs_one_sent_and_acted_in_isac_hints(self):
        for bad in ({"sent": 2, "acted": 1, "failed": 0}, {"sent": 1, "acted": 0, "failed": 0},
                    {"sent": 1, "acted": 1, "failed": 1}):
            with self.subTest(counters=bad):
                r = Run("senf-restart")
                r.isac["west"] = isac({}, counters=bad)
                self.assertFailsWith(r, "senf-restart: isac-hints counters sent/acted/failed are")
        r = Run("senf-restart")
        r.isac["west"] = REFUSAL
        self.assertFailsWith(r, "senf-restart: gnb-west isac-hints is not nextgsim.isac-hints/1")

    def test_senf_restart_needs_gnb_west_set_up_again(self):
        r = Run("senf-restart")
        r.west.remove([x for x in r.west if "SEN2 setup sene=west" in x[1]][-1])
        self.assertFailsWith(r, "senf-restart: 1 'SEN2 setup sene=west' line(s) on gnb-west, expected 2")

    def test_off_all_a_d442s_line_fails(self):
        r = Run("off-all")
        r.gnb("no HINT received yet sene=west (is senfd d442s on?)", T0 + 34_000)
        self.assertFailsWith(r, "off-all: gnb-west logged a D442S line")

    # The gNBs' audit line for the harness's own isac-hints read, as
    # 20261222T104558Z-off logged it on k8s.
    ISAC_READ = "nextgsim_gnb::sensing_hints: [demo:d442s-sense-to-connect] audit: rejected isac-hints from nr-cli: " \
        "the demo is not active"

    def test_off_arms_the_harness_isac_read_line_passes(self):
        for arm, shape in (("off-all", None), ("off-both", None), ("mixed", None), ("off-gnb", "key-absent")):
            with self.subTest(arm=arm):
                r = Run(arm, shape=shape)
                r.west.append((r.end - 2_000, W + self.ISAC_READ))
                r.east.append((r.end - 1_998, W + self.ISAC_READ))
                self.assertPasses(r)

    def test_off_all_the_isac_read_line_twice_fails(self):
        r = Run("off-all")
        r.west += [(r.end - 2_000, W + self.ISAC_READ), (r.end - 1_000, W + self.ISAC_READ)]
        self.assertFailsWith(r, "off-all: gnb-west logged `audit: rejected isac-hints` 2 times, expected at most 1")

    def test_off_all_the_isac_read_line_before_the_relocation_fails(self):
        r = Run("off-all")
        r.west.append((r.t_c - 5_000, W + self.ISAC_READ))
        self.assertFailsWith(r, "off-all: gnb-west logged `audit: rejected isac-hints` before the relocation")

    def test_off_all_another_audit_line_fails(self):
        r = Run("off-all")
        r.west.append((r.end - 2_000, W + self.ISAC_READ))
        r.west.append((r.end - 1_000, W + "nextgsim_gnb::sensing_hints: [demo:d442s-sense-to-connect] audit: "
                       "rejected isac-consent from nr-cli: the demo is not active"))
        self.assertFailsWith(r, "off-all: gnb-west logged a D442S line")

    def test_off_all_a_hint_metric_fails(self):
        r = Run("off-all")
        r.metrics += 'senf_mobility_hints_total{validation="PASS",sent="true"} 1\n'
        self.assertFailsWith(r, "off-all: senf exports senf_mobility_hints_total")

    def test_off_all_an_isac_answer_fails(self):
        r = Run("off-all")
        r.isac["east"] = isac({})
        self.assertFailsWith(r, "off-all: gnb-east isac-hints is not the not-active refusal")

    def test_off_all_runs_d442a_off_checks(self):
        r = Run("off-all")
        r.actions[-1]["status"] = 200
        self.assertFailsWith(r, "off: assistance POSTs 1, statuses")

    def test_off_senf_a_hint_in_the_capture_fails(self):
        r = Run("off-senf", shape="key-absent")
        r.senf_hint(r.t_c - 1_100)
        self.assertFailsWith(r, "off-senf key-absent: 1 HINT(s) in the SEN2 capture")

    def test_off_senf_kill_a_capture_fails(self):
        r = Run("off-senf", shape="key-absent")
        r.shape = "demo-disabled"
        self.assertFailsWith(r, "off-senf demo-disabled: a SEN2 capture with senf's demo off")

    def test_off_gnb_needs_the_ignored_line_once(self):
        r = Run("off-gnb", shape="key-disabled")
        r.west = [x for x in r.west if "SEN2 HINT ignored" not in x[1]]
        self.assertFailsWith(r, "off-gnb key-disabled: gnb-west logged `SEN2 HINT ignored: "
                                "d442s-sense-to-connect not enabled` 0 times, expected 1")

    def test_off_gnb_demo_disabled_a_track_fails(self):
        r = Run("off-gnb", shape="demo-disabled")
        r.tracked = lambda: True
        self.assertFailsWith(r, "off-gnb demo-disabled: 1 truth-associated objectId(s) with the gNBs' demo off")

    def test_off_both_a_senf_d442s_line_fails(self):
        r = Run("off-both")
        r.senf_hint(r.t_c - 1_100, sent=False)
        self.assertFailsWith(r, "off-both: senf logged a D442S line")

    def test_mixed_needs_the_link_consent_warn(self):
        r = Run("mixed")
        r.west = [x for x in r.west if "link_consent" not in x[1]]
        self.assertFailsWith(r, "mixed: no `sen2.link_consent ignored` WARN on gnb-west")

    def test_off_all_needs_the_a3_chain(self):
        r = Run("off-all")
        r.ue = [x for x in r.ue if "A3 entering" not in x[1]]
        self.assertFailsWith(r, "off-all: no `MEAS: A3 entering pci=32` in the UE's log")

    # -- the reverts' --expect lines (scripts/demo/reverts/451-*.patch) --------------------

    def revert_runs(self):
        """What each 451 revert does to its arm's run, as the scorer sees it."""
        def hint_arm():
            r = Run("main")
            r.west = [x for x in r.west if "sensing-hinted" not in x[1] and "acted" not in x[1]]
            r.amf = [x for x in r.amf if "HandoverRequired" not in x[1] and "relocated" not in x[1]]
            r.ue = [x for x in r.ue if "handover command" not in x[1]]
            r.a3_chain()
            return r

        def lead():
            # The first PASS HINT, 2.8 s ahead (a live p1 run's), acted on.
            r = Run("main")
            for log in (r.senf, r.west, r.amf, r.ue):
                log[:] = [(ms - 1_700 if ms >= r.hint_at else ms, x) for ms, x in log]
            return r

        def validation_gate():
            r = Run("truth-offset")
            r.west = [x for x in r.west if "refused validation" not in x[1]]
            r.amf = [x for x in r.amf if "HandoverRequired" not in x[1] and "relocated" not in x[1]]
            r.ue = [x for x in r.ue if "A3 entering" not in x[1] and "report generated" not in x[1]
                    and "handover command" not in x[1]]
            r.hint_at = r.t_c - 1_100
            r.hinted_ho()
            return r

        def consent():
            r = Run("consent-off")
            r.west = [x for x in r.west if "unlinked" not in x[1]]
            r.amf = [x for x in r.amf if "HandoverRequired" not in x[1] and "relocated" not in x[1]]
            r.ue = [x for x in r.ue if "A3 entering" not in x[1] and "report generated" not in x[1]
                    and "handover command" not in x[1]]
            r.hint_at = r.t_c - 1_100
            r.hinted_ho()
            return r

        return {"451-hint-arm": hint_arm, "451-lead": lead, "451-validation-gate": validation_gate,
                "451-consent": consent}

    def test_the_lead_revert_hands_over_too_early(self):
        """Early, not late: a late HandoverRequired is the A3's, which any
        dead hint chain gives."""
        rc, got = self.score(self.revert_runs()["451-lead"]())
        self.assertEqual(rc, 1, got)
        self.assertTrue(any("main: HandoverRequired at t_c-" in x and "outside" in x for x in got["fails"]), got["fails"])

    def test_each_revert_expect_is_a_scorer_failure(self):
        runs = self.revert_runs()
        seen = set()
        for p in sorted(os.listdir(os.path.join(HERE, "reverts"))):
            if not p.startswith("451-"):
                continue
            name = p[:-len(".patch")]
            with open(os.path.join(HERE, "reverts", p)) as f:
                head = f.read().split("\n--- a/", 1)[0]
            m = re.search(r"--expect '([^']+)' scripts/demo/reverts/" + re.escape(p) +
                          r" \\\n +-- scripts/demo/d442s-check\.sh (\S+) p1", head)
            self.assertIsNotNone(m, head)
            with self.subTest(revert=name):
                r = runs[name]()
                self.assertEqual(r.arm, m.group(2))
                rc, got = self.score(r)
                self.assertEqual(rc, 1, got)
                self.assertTrue(any(m.group(1) in x for x in got["fails"]), (m.group(1), got["fails"]))
            seen.add(name)
        self.assertEqual(seen, set(runs))


class CliTest(unittest.TestCase):
    def test_the_off_arms_need_a_shape(self):
        with self.assertRaises(SystemExit):
            devnull = open(os.devnull, "w")
            old = sys.stderr
            sys.stderr = devnull
            try:
                s.main(["--arm", "off-senf", "--dir", "/"])
            finally:
                sys.stderr = old
                devnull.close()


if __name__ == "__main__":
    unittest.main()
