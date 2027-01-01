#!/usr/bin/env python3
"""Score one demo D442F run (nextgsim#798): the drone entering a no-fly area lowers its Session-AMBR.

    d442f_score.py --arm ARM --dir DIR [--expect-fail CHECK]

The run directory is layout `d442f-run/1`: D442A's (d442a_score.py reads those
files) plus

  pcf.log smf.log    timestamped logs; on pcf-restart pcf.log holds both lives
  traffic.jsonl      the uplink as its receiver counted it, one row a second:
                     {"t_ms": end of the second, "bps": received}
  upf-drops.jsonl    upfd's drop counter for reason qer_gate, one row a second:
                     {"t_ms", "qer_gate"}
  run.json           also {"cap_bps": [ul, dl], "offered_bps", "hold_s"}

The arms:

  restrict     the story. AF: ENTERING of the drone's object, `GEOFENCE restrict`,
               one app session created, LEAVING, `lift reason=leaving`, deleted.
               pcfd: that app session restricts, the SMF confirms the cap, its
               delete restores, the SMF confirms. smfd: exactly two Session-AMBR
               changes, subscribed to cap and back, the 5QI unchanged. The UE:
               the same two values. Traffic: full, at most the cap, full again,
               with drops for the rate only under the cap. In that order.
               The gNB and the UPF police the same uplink rate, and the one whose
               bucket is empty first drops: at 4 Mbps under a cap of 1 Mbps that
               is the gNB (65535 octets, empty after 0.2 s), and the UPF with its
               two seconds of the rate (TS 23.501 5.7.3.6: 250000 octets) may drop
               nothing at all. So drops of either count.
  observe      pcfd in mode observe: it logs the same app session and nothing
               changes. Scored as the story, the run must fail its `cap` check.
  track-lost   sensing stops while the drone is inside. No LEAVING; the AF
               lifts with `reason=track-lost`, hold_s after the last report that
               listed the drone. The reason is judged on its own check, the time
               on another.
  pcf-restart  pcfd restarts under the cap: it reinstates the cap for the same
               app session, the traffic stays capped, and LEAVING restores.
  off          pcfd without its demo block and no geofence flags, D442A as it
               is: the area events come, and no app session, cap, drop or rate
               change does.
  off-all      the unchanged default: no demo block in any NF and none of the
               flags. D442A's off checks (nothing senses the drone), and the
               same absence of any change.
  invalid      an unknown mode: pcfd names it and does not start. Only pcf.log
               is read.

Every failure starts with the name of its check (`cap: ...`, `restore: ...`).
--expect-fail CHECK is for the revert arms: 0 only if that check failed.

The AF finds the drone's object by the simulated ground truth, which is a demo
aid and non-normative. How often it rejected an object is printed on every arm
with a geofence, and is in score.json.

Exit status: 0 the arm's signature holds; 1 DEMO CHECK FAILED: <reason>, one
line per failed check; 3 DEMO CHECK FAILED: harness error: <what>, when the run
cannot be scored. Writes DIR/score.json. Standard library only; run it with
`python3 -I`.
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d442a_score as a  # noqa: E402

# Bumped whenever the run layout changes; nextgcore's scenario checks for it.
LAYOUT = "d442f-run/1"
FLIGHT_ARMS = ("restrict", "observe", "track-lost", "pcf-restart", "off", "off-all")
ARMS = FLIGHT_ARMS + ("invalid",)
CHECKS = ("cap", "restore")

KEY = "d442f-geofence-policy"
TAG = rf"\[demo:{KEY}\] geofence: "
AMBR = r"ambr=(\d+)/(\d+) bps"
PCF_ON = re.compile(TAG + r"on \(mode=(\w+);")
PCF_ACTION = re.compile(TAG + r"action=(\S+) app_session=(\S+) (deleted )?sm_policy_id=(\S+) " + AMBR
                        + r" \(subscribed (\d+)/(\d+) bps\)( already in force)?")
PCF_REINSTATE = re.compile(TAG + r"action=reinstate sm_policy_id=(\S+) " + AMBR)
PCF_CONFIRMED = re.compile(TAG + r"confirmed by the SMF sm_policy_id=(\S+) cap=(in-force|lifted) " + AMBR)
PCF_ANY = re.compile(rf"\[demo:{KEY}\]")
PCF_UNKNOWN_MODE = re.compile(rf'unknown mode "([^"]*)" for demo "{KEY}"')
SMF_AMBR = re.compile(r"network-requested PDU Session Modification \(AMBR UL/DL (\d+)/(\d+) -> (\d+)/(\d+) bps, "
                      r"5QI (\d+) -> (\d+),")
# The gNB writes its first drop of this kind and every 1000th (nextgsim-gnb gtp/qos.rs).
GNB_DROPS = re.compile(r"over the UE-AMBR; (\d+) such packet\(s\) dropped so far")
UE_AMBR = re.compile(r"network set Session-AMBR DL (\d+) \(unit (\d+)\) / UL (\d+) \(unit (\d+)\)")

# One node, one clock; a container's log lines are stamped when they are read.
ORDER_SLACK_MS = 200
# The rate is judged this long after a change, and up to this long before one.
SETTLE_MS = 2000
MIN_SAMPLES = 5
# The capped rate is at most the cap plus the policer's burst, and not zero.
CAPPED = (0.5, 1.15)
FULL = 0.9
# The AF looks every 250 ms, and senfd reports once a second.
HOLD_SLACK_MS = 1500


def unit_bps(value, unit):
    """TS 24.501 §9.11.4.14: units 1 to 5 are 1, 4, 16, 64, 256 kbps, then the
    same steps of Mbps, Gbps, Tbps and Pbps."""
    if not 1 <= unit <= 25:
        return None
    return value * 1000 ** ((unit - 1) // 5 + 1) * 4 ** ((unit - 1) % 5)


class Run(a.Run):
    def __init__(self, d):
        super().__init__(d)
        self.pcf = a.read_log(os.path.join(d, "pcf.log"))
        self.smf = a.read_log(os.path.join(d, "smf.log"))
        self.traffic = self._rows("traffic.jsonl", "bps")
        self.drops = self._rows("upf-drops.jsonl", "qer_gate")
        self.gnb_drops = [t for log in (self.west, self.east) for t, _ in a.every(log, GNB_DROPS)]
        # (ms, (ul, dl) before, (ul, dl) after, 5QI before, 5QI after)
        self.smf_changes = []
        for ms, m in a.every(self.smf, SMF_AMBR):
            v = [int(x) for x in m.groups()]
            if v[:2] != v[2:4]:
                self.smf_changes.append((ms, (v[0], v[1]), (v[2], v[3]), v[4], v[5]))
        self.ue_changes = []
        for ms, m in a.every(self.ue, UE_AMBR):
            dl, dlu, ul, ulu = (int(x) for x in m.groups())
            self.ue_changes.append((ms, (unit_bps(ul, ulu), unit_bps(dl, dlu))))

    def _rows(self, name, key):
        rows = a.read_jsonl(os.path.join(self.dir, name))
        return sorted((r["t_ms"], r[key]) for r in rows
                      if isinstance(r, dict) and a._num(r.get("t_ms")) and a._num(r.get(key)))

    def acts(self, action):
        return [r for r in self.actions if isinstance(r, dict) and r.get("action") == action and a._num(r.get("tMs"))]


def harness_checks(run, s, arm):
    a.harness_checks(run, s, arm)
    for name, rows in (("pcf.log", run.pcf), ("smf.log", run.smf), ("ue.log", run.ue), ("af.log", run.af),
                       ("traffic.jsonl", run.traffic), ("upf-drops.jsonl", run.drops)):
        if len(rows) < (1 if name.endswith(".log") else 2 * MIN_SAMPLES):
            s.harness.append(f"{name}: {len(rows)} usable line(s)")
    cap = run.facts.get("cap_bps")
    if not (isinstance(cap, list) and len(cap) == 2 and all(a._num(c) and c > 0 for c in cap)):
        s.harness.append("run.json has no cap_bps [ul, dl]")
    for k in ("offered_bps", "hold_s"):
        if not a._num(run.facts.get(k)):
            s.harness.append(f"run.json has no {k}")
    if not s.harness and run.facts["offered_bps"] < 2 * cap[0]:
        s.harness.append(f"offered_bps {run.facts['offered_bps']} is not above the cap {cap[0]}: nothing to police")


def rejections(run, s):
    """How often the AF refused to take an object for the drone (a fact)."""
    end = run.acts("geofence-ended")
    why = {}
    for r in run.acts("geofence-reject"):
        why[r.get("reason")] = why.get(r.get("reason"), 0) + 1
    entering = end[-1].get("entering") if end else None
    s.facts["af_rejected"] = {"entering": entering, "rejected": sum(why.values()), "reasons": why}
    print(f"[score] info the AF took {sum(why.values())} of {'?' if entering is None else entering} ENTERING(s) "
          f"for another object {why or ''}".rstrip())


def one(s, check, what, found):
    """The only element of `found`, or None and a failure of `check`."""
    if s.check(len(found) == 1, f"{check}: one {what}", f"{check}: {len(found)} {what}(s), expected 1"):
        return found[0]
    return None


def samples(rows, t_from, t_to):
    return [v for t, v in rows if t_from <= t <= t_to]


def check_rate(run, s, t_down, t_up):
    """Full, capped, full; and drops for the rate only while capped, at the gNB or the UPF."""
    offered, cap = run.facts["offered_bps"], run.facts["cap_bps"][0]
    windows = (("before", run.traffic[0][0], t_down - 1000), ("capped", t_down + SETTLE_MS, t_up),
               ("after", t_up + SETTLE_MS, run.traffic[-1][0]))
    for name, t0, t1 in windows:
        got = samples(run.traffic, t0, t1)
        if not s.check(len(got) >= MIN_SAMPLES, f"rate: {len(got)} seconds {name}",
                       f"rate: only {len(got)} second(s) of traffic {name}, expected at least {MIN_SAMPLES}"):
            continue
        m = a.median(got)
        s.facts[f"rate_{name}_bps"] = m
        if name == "capped":
            s.check(CAPPED[0] * cap <= m <= CAPPED[1] * cap, f"rate: {m:.0f} bps under the {cap} bps cap",
                    f"rate: {m:.0f} bps while capped at {cap} bps")
        else:
            s.check(m >= FULL * offered, f"rate: {m:.0f} bps {name}",
                    f"rate: {m:.0f} bps {name}, expected about {offered:.0f}")
    grown = {}
    for name, t0, t1 in windows:
        c = samples(run.drops, t0, t1)
        grown[name] = c[-1] - c[0] if len(c) >= 2 else None
    s.facts["qer_gate_drops"] = grown
    # The gNB's first line comes as soon as its bucket is empty, so its window is the whole cap.
    said = {"before": sum(t < t_down - ORDER_SLACK_MS for t in run.gnb_drops),
            "after": sum(t > t_up + SETTLE_MS for t in run.gnb_drops)}
    said["capped"] = sum(t_down - ORDER_SLACK_MS <= t <= t_up for t in run.gnb_drops)
    s.facts["gnb_drop_lines"] = said
    s.check((grown["capped"] or 0) > 0 or said["capped"] > 0,
            f"drops: {grown['capped']} qer_gate drops and {said['capped']} line(s) of the gNB while capped",
            f"drops: neither qer_gate ({grown['capped']}) nor the gNB dropped while capped")
    for name in ("before", "after"):
        s.check(grown[name] == 0, f"drops: none {name}", f"drops: qer_gate grew by {grown[name]} {name} the cap")
        s.check(said[name] == 0, f"drops: none at the gNB {name}",
                f"drops: the gNB wrote {said[name]} drop line(s) {name} the cap")


def check_nothing_changed(run, s, arm):
    s.check(not run.smf_changes, f"{arm}: smfd changed no Session-AMBR",
            f"{arm}: smfd changed the Session-AMBR {len(run.smf_changes)} time(s)")
    s.check(not run.ue_changes, f"{arm}: the UE was told no Session-AMBR",
            f"{arm}: the UE was told {len(run.ue_changes)} Session-AMBR(s)")
    offered = run.facts["offered_bps"]
    m = a.median([v for _, v in run.traffic])
    s.facts["rate_bps"] = m
    s.check(m >= FULL * offered, f"{arm}: {m:.0f} bps throughout", f"{arm}: {m:.0f} bps, expected about {offered:.0f}")
    grown = run.drops[-1][1] - run.drops[0][1]
    s.check(grown == 0, f"{arm}: no qer_gate drop", f"{arm}: qer_gate grew by {grown}")
    s.check(not run.gnb_drops, f"{arm}: the gNB dropped nothing for the rate",
            f"{arm}: the gNB wrote {len(run.gnb_drops)} drop line(s)")


def check_af(run, s, oid, reason):
    """The AF's own order, in af.jsonl. Returns (app session, lift record)."""
    restrict = one(s, "af", "geofence-restrict", run.acts("geofence-restrict"))
    created = one(s, "af", "app-session-created", run.acts("app-session-created"))
    lift = one(s, "af", "geofence-lift", run.acts("geofence-lift"))
    deleted = one(s, "af", "app-session-deleted", run.acts("app-session-deleted"))
    if restrict is not None:
        s.check(restrict.get("object") == oid, f"af: it restricted the drone's object {oid}",
                f"af: it restricted object {restrict.get('object')}, the drone is {oid}")
    if lift is not None:
        s.check(lift.get("reason") == reason, f"reason: the AF lifted with {reason}",
                f"reason: the AF lifted with {lift.get('reason')}, expected {reason}")
    if None in (restrict, created, lift, deleted):
        return None, lift
    order = [r["tMs"] for r in (restrict, created, lift, deleted)]
    s.check(order == sorted(order), "af: restrict, created, lift, deleted in order", f"af: out of order {order}")
    s.check(created.get("appSession") == deleted.get("appSession"), f"af: app session {created.get('appSession')}",
            f"af: created {created.get('appSession')} but deleted {deleted.get('appSession')}")
    return created.get("appSession"), lift


def check_policy(run, s, app, restart_ms=None):
    """pcfd, smfd and the UE: down to the cap and back up. Returns (t_down, t_up),
    smfd's two changes."""
    cap = tuple(run.facts["cap_bps"])
    acts = a.every(run.pcf, PCF_ACTION)
    down = [(t, m) for t, m in acts if m.group(1) == "restrict" and m.group(2) == app and not m.group(9)]
    up = [(t, m) for t, m in acts if m.group(1) == "restore" and m.group(2) == app and m.group(3)]
    conf = [(t, m.group(1), m.group(2), (int(m.group(3)), int(m.group(4)))) for t, m in a.every(run.pcf, PCF_CONFIRMED)]
    sub = policy = None
    if down:
        policy, sub = down[0][1].group(4), (int(down[0][1].group(7)), int(down[0][1].group(8)))
        s.facts["subscribed_bps"] = list(sub)
        s.check(sub[0] > cap[0] and sub[1] > cap[1], f"cap: the subscribed {sub} bps is above it",
                f"cap: the subscribed {sub} bps is not above the cap {cap}")
    in_force = [t for t, p, c, v in conf if c == "in-force" and v == cap and p == policy]
    lifted = [t for t, p, c, v in conf if c == "lifted" and v == sub and p == policy]
    s.check(len(down) == 1 and bool(in_force) and in_force[0] >= down[0][0],
            f"cap: pcfd capped app session {app} at {cap} bps and the SMF confirmed",
            f"cap: pcfd: {len(down)} action=restrict for app session {app}, {len(in_force)} confirmed cap of {cap} bps")
    s.check(len(up) == 1 and len(lifted) == 1 and lifted[0] >= up[0][0],
            f"restore: pcfd restored {sub} bps and the SMF confirmed",
            f"restore: pcfd: {len(up)} action=restore for app session {app}, {len(lifted)} confirmed lift to {sub} bps")

    sd = [c for c in run.smf_changes if c[2] == cap]
    su = [c for c in run.smf_changes if c[1] == cap]
    s.check(len(sd) == 1 and sd[0][1] == sub, f"cap: smfd modified the session {sub} -> {cap} bps",
            f"cap: smfd made {len(sd)} change(s) to {cap} bps, expected one from {sub}")
    s.check(len(su) == 1 and su[0][2] == sub, f"restore: smfd modified the session {cap} -> {sub} bps",
            f"restore: smfd made {len(su)} change(s) from {cap} bps, expected one to {sub}")
    others = [c for c in run.smf_changes if c not in sd and c not in su]
    s.check(not others, "smf: no other Session-AMBR change", f"smf: {len(others)} other Session-AMBR change(s)")
    s.check(all(c[3] == c[4] for c in run.smf_changes), "5qi: unchanged",
            f"5qi: changed {[(c[3], c[4]) for c in run.smf_changes if c[3] != c[4]]}")

    ue = [v for _, v in run.ue_changes]
    s.check(cap in ue, f"cap: the UE was told {cap} bps", f"cap: the UE was never told {cap} bps ({ue})")
    s.check(sub is not None and ue[-1:] == [sub], f"restore: the UE was told {sub} bps last",
            f"restore: the UE was told {ue[-1] if ue else 'nothing'} last, expected {sub}")
    s.check(len(ue) == 2, "ue: two Session-AMBR changes", f"ue: {len(ue)} Session-AMBR change(s), expected 2")

    if not (len(down) == len(up) == len(sd) == len(su) == 1 and len(ue) == 2):
        return None
    created, deleted = run.acts("geofence-restrict"), run.acts("geofence-lift")
    for name, chain in (("cap", [created[0]["tMs"], down[0][0], sd[0][0], run.ue_changes[0][0]]),
                        ("restore", [deleted[0]["tMs"], up[0][0], su[0][0], run.ue_changes[1][0]])):
        s.facts[f"{name}_chain_ms"] = [t - chain[0] for t in chain]
        s.check(all(y - x >= -ORDER_SLACK_MS for x, y in zip(chain, chain[1:])),
                f"order: AF, pcfd, smfd, UE for the {name} ({chain[-1] - chain[0]} ms)",
                f"order: AF, pcfd, smfd, UE for the {name} came at {s.facts[f'{name}_chain_ms']} ms")
    if restart_ms is not None:
        s.check(down[0][0] < restart_ms < up[0][0], "restart: pcfd restarted under the cap",
                "restart: pcfd did not restart between the cap and the restore")
    return sd[0][0], su[0][0]


def check_restart(run, s):
    """pcfd's second life puts the cap back, and lifts nothing before the delete."""
    lives = a.every(run.pcf, PCF_ON)
    if not s.check(len(lives) == 2, "restart: two pcfd lives", f"restart: {len(lives)} pcfd start(s) with the demo on"):
        return None
    t = lives[1][0]
    again = [x for x, _ in a.every(run.pcf, PCF_REINSTATE) if x >= t]
    conf = [(x, m.group(2)) for x, m in a.every(run.pcf, PCF_CONFIRMED) if x >= t]
    s.check(len(again) == 1 and conf[:1] != [] and conf[0][1] == "in-force" and conf[0][0] >= again[0],
            "restart: the cap was reinstated and the SMF confirmed it",
            f"restart: {len(again)} action=reinstate, then {[c for _, c in conf]} confirmed")
    return t


def check_hold(run, s, oid, lift):
    """track-lost: hold_s after the last report that listed the drone, no sooner."""
    hold = int(run.facts["hold_s"] * 1000)
    listed = [n["tMs"] for n in run.notifies
              if n.get("role") == "periodic" and n.get("kind") == "report" and a._num(n.get("tMs"))
              and any(o == oid for o, _ in a.objects_of(n.get("body")))]
    if lift is None or not listed:
        s.fail("hold: no lift, or no report that listed the drone")
        return
    waited = lift["tMs"] - max(listed)
    s.facts["track_lost_after_ms"] = waited
    s.check(hold - 100 <= waited <= hold + HOLD_SLACK_MS, f"hold: lifted {waited} ms after the drone's last report",
            f"hold: lifted {waited} ms after the drone's last report, expected {hold} to {hold + HOLD_SLACK_MS}")


def check_events(run, s, oid, leaving):
    ev = [(m.group(1), m.group(2)) for _, m in a.every(run.af, a.AF_EVENT)]
    for d, want in (("ENTERING", 1), ("LEAVING", leaving)):
        k = ev.count((d, oid))
        s.check(k == want, f"events: {d} obj={oid} {want} time(s)",
                f"events: {d} obj={oid} seen {k} time(s), expected {want}")


def check_no_policy(run, s, arm):
    s.check(a.first(run.pcf, PCF_ANY) is None, f"{arm}: no demo line from pcfd", f"{arm}: pcfd logged a demo line")
    s.check(not any("GEOFENCE" in t for _, t in run.af), f"{arm}: the AF has no geofence",
            f"{arm}: the AF logged GEOFENCE")
    check_nothing_changed(run, s, arm)


def check_mode(run, s, mode, lives=1):
    on = [m.group(1) for _, m in a.every(run.pcf, PCF_ON)]
    s.check(on == [mode] * lives, f"mode: pcfd started in {mode}, {lives} time(s)",
            f"mode: pcfd started in {on}, expected {mode} {lives} time(s)")


def check_story(run, s, oid, arm="restrict"):
    app, lift = check_af(run, s, oid, "track-lost" if arm == "track-lost" else "leaving")
    restart = check_restart(run, s) if arm == "pcf-restart" else None
    times = check_policy(run, s, app, restart)
    if times:
        check_rate(run, s, *times)
    if arm == "track-lost":
        check_hold(run, s, oid, lift)


class Quiet(a.Score):
    """A verdict taken only to see that it fails."""

    def ok(self, what):
        pass

    def fail(self, reason):
        self.fails.append(reason)


def named(fails, check):
    return [f for f in fails if f.startswith(check + ":")]


def score(arm, d):
    run, s = Run(d), a.Score()
    s.facts["arm"] = arm
    if arm == "invalid":
        if not run.pcf:
            s.harness.append("pcf.log: no usable line")
        bad = a.first(run.pcf, PCF_UNKNOWN_MODE)
        s.check(bad is not None, "invalid: pcfd named the unknown mode", "invalid: pcfd named no unknown mode")
        s.check(a.first(run.pcf, PCF_ON) is None, "invalid: the policy never ran", "invalid: the policy ran")
        s.check(run.facts.get("pcf_started") is False, "invalid: pcfd did not start",
                f"invalid: run.json pcf_started is {run.facts.get('pcf_started')}, expected false")
        return s, run
    harness_checks(run, s, arm)
    if s.harness:
        return s, run
    drone, associated, ghosts, matched = a.associate(run)
    s.facts.update({"drone": drone, "associated": associated, "ghosts": len(ghosts), "matched": matched})
    if arm == "off-all":
        a.check_off(run, s, "both", associated)
        check_no_policy(run, s, arm)
        return s, run
    a.check_privacy(run, s)
    if not s.check(len(associated) == 1, f"track: the drone is object {drone}",
                   f"track: {len(associated)} objectIds associated with truth, expected 1"):
        return s, run
    check_events(run, s, drone, 0 if arm == "track-lost" else 1)
    if arm == "off":
        check_no_policy(run, s, arm)
        return s, run
    rejections(run, s)
    if arm == "observe":
        check_mode(run, s, "observe")
        app, _ = check_af(run, s, drone, "leaving")
        seen = [m.group(2) for _, m in a.every(run.pcf, PCF_ACTION) if m.group(1) == "observe"]
        s.check(seen == [app, app], "observe: pcfd saw the create and the delete",
                f"observe: pcfd logged {seen}, expected {app} twice")
        check_nothing_changed(run, s, arm)
        q = Quiet()
        check_story(run, q, drone)
        s.facts["as_the_story"] = q.fails
        s.check(bool(named(q.fails, "cap")), "observe: scored as the story it fails the cap check",
                "observe: scored as the story it does not fail the cap check")
        return s, run
    check_mode(run, s, "restrict", 2 if arm == "pcf-restart" else 1)
    check_story(run, s, drone, arm)
    return s, run


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--expect-fail", choices=CHECKS)
    o = ap.parse_args(argv)
    if not os.path.isdir(o.dir):
        ap.error(f"no run directory {o.dir}")
    s, run = score(o.arm, o.dir)
    if o.expect_fail and not s.harness:
        s.facts["expected_fails"], fails = s.fails, named(s.fails, o.expect_fail)
        s.fails = []
        s.check(bool(fails), f"revert: the {o.expect_fail} check failed as it must ({len(fails)})",
                f"revert: the {o.expect_fail} check did not fail")
    return a.finish(s, o.dir, run)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
