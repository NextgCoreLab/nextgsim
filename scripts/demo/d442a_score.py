#!/usr/bin/env python3
"""Score one run of demo D442A, the drone sensing story's Act 1 (nextgsim#469 S3).

    d442a_score.py --arm ARM --dir DIR [--off-side gnb|senf|both]

DIR is what scripts/demo/d442a-check.sh captured from one stack:

  senf.log gnb-west.log gnb-east.log ue.log af.log [amf.log]
                     `docker compose logs -t` (or `kubectl logs --timestamps`):
                     every line carries the receive time, RFC 3339.
  truth.jsonl        the UE's sim_truth_log (#469 S1): {"t_ms", "x", "y", "z"},
                     whole metres, Unix-epoch ms.
  af-notifies.jsonl  every Notify the AF accepted: {"kind": report|event|
                     termination, "role": periodic|event, "sub", "body", "tMs"}.
  af.jsonl           the AF's actions ({"action": ..., "tMs"}).
  sen2/*.jsonl       senfd's SEN2 capture (C3c2): {"arrivalMs", "endpoint":
                     setup|reports, "request", "response"}, one line each.
  metrics.prom       senfd's /metrics, scraped at the end (absent: the scrape
                     failed, a harness error).
  run.json           the check's own facts: {"arm", "seed", "ue_up_ms",
                     "switch_ms", "cpus", "loadavg"}.

It writes DIR/score.json and DIR/phases.txt, prints one `[score] ...` line per
check, and exits 0 when the arm's signature holds, 1 with
`DEMO CHECK FAILED: <reason>` (one per failed check) otherwise, and 3 with
`DEMO CHECK FAILED: harness error: <what>` when the run cannot be scored (a
late AF, no metrics scrape, a missing capture). Every reason is a fixed string
the revert arms' --expect texts key on.

**Truth association** is C4a2's (nextgcore senfd tracker/truth.rs, merged in
e965b277): an objectId is associated with truth when the truth lies inside its
position gate, d2 <= 25, in at least M = 10 S-P report epochs. The drone,
$OID, is the associated objectId with the most matched epochs (ties: the
lower id). Every other objectId is a ghost: counted, never failed. A truth
sample is matched as senfd matches it: the nearest within 600 ms, the earlier
on a tie, never interpolated.

**The per-epoch check** reproduces senfd's own (nextgcore C5b2c,
2026-12-18): each S-P object is decoded from its wire form (a GAD location
about ORIGIN, timestampOfLocationEstimate, the velocity and
velocityAccuracyMps), moved along its velocity to the truth sample's time,
its ellipse and altitude uncertainty grown by velocityAccuracyMps x |dt|,
and judged for acc_h, acc_v and cov95. On every epoch senfd and the scorer
both matched to one truth sample, the three verdicts must equal senfd's
`SENF validation-epoch` line; per phase, at most one epoch may be matched by
one side only. Each phase line's n and hits must be the sums of its epoch
lines.

**senfd's strings.** The selection line is C5b2a's (NextgCoreLab/
nextgcore#2502); the validation, validation-epoch and validation-prediction
lines are C5b2c's (NextgCoreLab/nextgcore#2517); the Tracking WARN is C4b3's
(#2509); the "no track state" line is #2519's (NextgCoreLab/nextgcore#2520,
`SENF started with no track state mode=<m> origin=<set|none>`). Each is one
constant below, checked against senfd at the pinned nextgcore
(1b8be27e, #2520's merge). objects_of() also reads
the plan's `positionEnuM` form.

Standard library only; run it with `python3 -I`.
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import re
import sys

# ---- the constants (each cited) ----------------------------------------------

# C4a2's threshold and gate (nextgcore senfd tracker/truth.rs, e965b277).
TRUTH_ASSOCIATION_M = 10
TRUTH_GATE_D2 = 25.0
# The demo's validation floor on n per phase (plan §7.13, §8).
MIN_PHASE_N = 30
# Vacuous-pass slack: S-P notifies carrying $OID must be at least E - 5 (§7.13).
VACUOUS_SLACK = 5
# The S-P period the AF subscribes with (C7: --period-ms 1000).
PERIOD_MS = 1000
# A truth sample is matched to an epoch when it is the nearest within this,
# the earlier on a tie, never interpolated: senfd's rule
# (2026-12-18; nextgcore C5b2c, specs/senfd-validation-469-c5.md "DECIDED
# (final)"). The truth is one sample per heartbeat round (1 s), so 600 ms
# covers a late round of up to 1.2 s.
TRUTH_MATCH_MS = 600
# Every GAD axis senfd sends (semiMajor, semiMinor, uncertaintyAltitude) is
# 1-sigma times sqrt(chi2_3(0.95)), the joint 3-D 95 % scale (C4b2
# after nextgcore #2499); 1-sigma = axis / this.
GAD_AXIS_SCALE = 2.7955
# The accuracy thresholds of the per-epoch check (C5b2c; plan §7.13).
ACC_H_M = 1.0
ACC_V_M = 1.0
# Per phase, epochs that only one of senfd and the scorer matched to truth (or
# matched to different samples): AF truth posts can drop.
EPOCH_UNPAIRED_SLACK = 1
KMH_PER_MPS = 3.6
# Where each gNB stands, its sim_position (config/demo-d442a/); the staged
# copy in DIR/config overrides these when present.
SENES = {"west": (0.0, 22.0, 10.0), "east": (120.0, -22.0, 10.0)}
# A gNB config's sim_position, at any indentation (the compose stack mounts
# config/demo-d442a/; a k8s run copies what it deployed): the flow form
# `sim_position: { x: 0, y: 22, z: 10 }` (any spacing or key order), or the
# block form with x, y and z each on its own deeper-indented line.
SIM_POSITION_FLOW = re.compile(r"^[ \t]*sim_position:[ \t]*\{([^}\n]*)\}", re.M)
SIM_POSITION_BLOCK = re.compile(r"^([ \t]*)sim_position:[ \t]*(?:#.*)?$", re.M)
SIM_AXIS = re.compile(r"^[ \t]*([xyz])[ \t]*:[ \t]*(-?\d+(?:\.\d+)?)[ \t]*(?:#.*)?$")
# An echo near the drone: within this of the truth at the report's time.
ECHO_NEAR_M = 5.0
# The demo's bias (S2b `biased`: +2 m on every range).
BIAS_M = 2.0
# The overconfident signature (#469; operator decision 2026-12-22): the
# demo no longer claims that validation catches overconfidence, only that the
# false precision reaches senfd's output. gnb-east reports every sigma halved,
# so the drone's {east} ellipse is smaller than its {west} one: the median
# semiMajor ratio was 0.61 in the first live run (story 0.99, biased 0.96).
# Live validation's widened wire-form check still passed {east} cov95 there,
# as it does in about 3 of 4 replays (NextgCoreLab/nextgcore#2536).
SEMIMAJOR_RATIO_MAX = 0.8
# senf.tracking.origin (C7's areas, nextgsim#469 C4b): the ENU frame's origin.
ORIGIN = (37.5665, 126.9780, 0.0)

# ---- the log strings ----------------------------------------------------------

SENF_REGISTERED = re.compile(r"SENF registered with NRF \(nfType SENF")
TRACK_CONFIRMED = re.compile(r"track obj=(\S+) confirmed")
# C5b2a (#2502 selection.rs): `SENF selection active=<old>-><new>
# obj=<id|-> reason=<r>`; a state is a set `{a,b}` or `searching`.
STATE = r"(\{[^}]*\}|searching)"
SELECTION = re.compile(r"SENF selection active=" + STATE + "->" + STATE + r" obj=(\S+) reason=([a-z-]+)")
STATIC_SELECTION = re.compile(r"SENF selection mode=static-selection: every SenE stays active")
# C5b2c (final grammar, 2026-12-19): one line per phase segment, searching
# included. n counts the epochs with values; no_drone, no_truth and
# no_velocity count the others, so the four add up to the phase's epoch
# lines. floor is senfd's binomial k(n) (validation.rs binomial_floor), read
# from the line, never recomputed here.
VALIDATION = re.compile(
    r"SENF validation phase=" + STATE + r" n=(\d+) acc_h=(\d+)/(\d+) acc_v=(\d+)/(\d+) "
    r"cov95=(\d+)/(\d+) no_drone=(\d+) no_truth=(\d+) no_velocity=(\d+) floor=(\d+) "
    r"verdict=(PASS|FAIL|UNKNOWN)"
)
# C5b2c: one line per S-P Notify, INFO while the demo is active, written when
# the epoch settles (the AF's truth reaches t + 600 ms, or 10 s stale).
# drone=- (no_drone): every value after it is `-`; drone=<id> truth_t=-
# (no_truth); a truth_t with err_h=- (no_velocity: the object came without a
# velocity member, never taken as still). err_* are 3 dp for reading only;
# the 0/1 verdicts are what is compared.
VALIDATION_EPOCH = re.compile(
    r"SENF validation-epoch sub=(\S+) phase=" + STATE + r" t=(\S+) drone=(\S+) truth_t=(\S+) "
    r"err_h=(\S+) err_v=(\S+) acc_h=([01-]) acc_v=([01-]) cov95=([01-])\s*$"
)
# C4b3 (#2509): exactly one at senfd's start-up in a tracking arm.
TRACKING_MODE = re.compile(r"Tracking: mode (PerSene|Hold|OneOfOne) \(a demo arm, not the story\)")
# C5b2c (final grammar, 2026-12-19): one line per phase segment, verdict last,
# once the phase's predictions have settled (>= 5.6 s after its phase line).
# It counts the drone's predictedLocations made at >= 0.5 m/s, each scored
# against the truth nearest t + 5 s after the same velocity shift (3-D error
# <= 3 m); UNKNOWN below n = 30. The scorer reads the verdicts and does not
# re-score them.
PREDICTION = re.compile(
    r"SENF validation-prediction phase=" + STATE + r" n=(\d+) within=(\d+)/(\d+) floor=(\d+) "
    r"verdict=(PASS|FAIL|UNKNOWN)"
)
# Any of senfd's validation lines: per phase, per epoch or the prediction.
SENF_VALIDATION = re.compile(r"SENF validation[ -]")
# nextgcore #2520: `SENF started with no track state mode=<m> origin=<set|none>`,
# once at every start.
NO_TRACK_STATE = re.compile(r"SENF started with no track state")
# The same line's tracking mode (#2520): one per senfd life.
START_MODE = re.compile(r"SENF started with no track state mode=(\w+)")
GNB_SETUP = re.compile(r"SEN2 setup sene=(\S+) state=(\S+)")
GNB_SETUP_FAILED = re.compile(r"SEN2 setup failed sene=(\S+): (.*)")
GNB_ACTIVATE = re.compile(r"SEN2 ACTIVATE received sene=(\S+)")
GNB_FIRST_REPORT = re.compile(r"SEN2 report sent \(first\) sene=(\S+)")
GNB_REGISTERED = re.compile(r"SEN2 registered at the NRF as AF ")
DEMO_LINE = re.compile(r"\[demo:d442a-senf-tracking\]")
DEMO_BANNER = re.compile(r"DEMO MODE ACTIVE: .*d442a-senf-tracking")
AF_SUBSCRIBED = re.compile(r"AF: SUBSCRIBED sub=(\S+) mode=(periodic|event)")
# nextgcore #2545: the AF lost its S-P subscription (an assistance POST
# answered 404 SUBSCRIPTION_NOT_FOUND, re-checked after a settle) and is
# subscribing again; its next `AF: SUBSCRIBED` lines are the new ones.
AF_RESUBSCRIBING = re.compile(r"AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND sub=(\S+) attempt=(\d+)/(\d+)")
AF_REFUSED = re.compile(r"AF: SUBSCRIBE REFUSED mode=(\S+) status=(\d+) cause=(\S*)")
CAPTURE_OPENED = re.compile(r"SEN2 capture to ")
CAPTURE_IGNORED = re.compile(r"WARN.*senf\.sen2\.capture_path \S+ ignored: the SEN2 capture belongs to demo d442a-senf-tracking")
AF_EVENT = re.compile(r"AF: EVENT (ENTERING|LEAVING) obj=(\S+) sub=(\S+)")
UE_MOTION = re.compile(r"Simulated motion started")
# The UE's address: nr_ue's "with IP <ip>" lines (compose) or tun::task's
# "with address <ip>/<mask>" (the k8s overlays run nr_ue at warn, #778).
UE_IPV4 = re.compile(r"with IP (\d+\.\d+\.\d+\.\d+)|with address (\d+\.\d+\.\d+\.\d+)/")
TMSI = re.compile(r"(?i)5G-S-TMSI \[?([0-9a-f, x]+)\]?")
SUPI = re.compile(r"imsi-\d{15}")
LATE_DROPPED = re.compile(r"^senf_sen2_late_dropped_total(?:\{[^}]*\})?\s+(\d+(?:\.\d+)?)", re.M)

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# `<svc> | <RFC 3339> text` (compose -t) or `<RFC 3339> text` (kubectl).
STAMP = re.compile(
    r"^(?:\S+\s*\|\s*)?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:?\d\d)\s(.*)$"
)


class Unscorable(Exception):
    """The run cannot be scored: a harness error, not a verdict."""


# ---- readers -----------------------------------------------------------------


def parse_ms(stamp, frac, zone):
    zone = "+00:00" if zone == "Z" else (zone if ":" in zone else zone[:3] + ":" + zone[3:])
    ms = int(dt.datetime.fromisoformat(stamp + zone).timestamp()) * 1000
    if frac:
        ms += int((frac + "000")[:3])
    return ms


def read_log(path):
    """[(ms, text)] for every stamped line; [] when the file is absent."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = STAMP.match(ANSI.sub("", raw.rstrip("\n")))
            if m:
                out.append((parse_ms(m.group(1), m.group(2), m.group(3)), m.group(4)))
    return out


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a torn last line of a file still being written
    return out


def read_truth(path):
    pts = []
    for r in read_jsonl(path):
        try:
            pts.append((int(r["t_ms"]), float(r["x"]), float(r["y"]), float(r["z"])))
        except (KeyError, TypeError, ValueError):
            continue
    pts.sort()
    return pts


def truth_sample(truth, t_ms):
    """The truth sample matched to t_ms, (t_truth_ms, (x, y, z)): the nearest
    within TRUTH_MATCH_MS, the earlier on a tie, never interpolated (senfd's
    rule); None when there is none."""
    if not truth:
        return None
    lo, hi = 0, len(truth)
    while lo < hi:
        mid = (lo + hi) // 2
        if truth[mid][0] < t_ms:
            lo = mid + 1
        else:
            hi = mid
    best = None
    for p in (truth[lo - 1] if lo > 0 else None, truth[lo] if lo < len(truth) else None):
        # The earlier candidate comes first, so a tie keeps it.
        if p is not None and abs(p[0] - t_ms) <= TRUTH_MATCH_MS and (
                best is None or abs(p[0] - t_ms) < abs(best[0] - t_ms)):
            best = p
    return None if best is None else (best[0], best[1:])


def truth_at(truth, t_ms):
    """The matched truth position at t_ms (truth_sample's), or None."""
    m = truth_sample(truth, t_ms)
    return None if m is None else m[1]


def first(lines, rx, after_ms=None):
    for ms, text in lines:
        if (after_ms is None or ms >= after_ms) and rx.search(text):
            return ms, rx.search(text)
    return None


def every(lines, rx):
    return [(ms, rx.search(t)) for ms, t in lines if rx.search(t)]


# ---- geometry ----------------------------------------------------------------

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)


def _ecef(lat, lon, h):
    la, lo = math.radians(lat), math.radians(lon)
    n = _A / math.sqrt(1 - _E2 * math.sin(la) ** 2)
    return ((n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo),
            (n * (1 - _E2) + h) * math.sin(la))


def geodetic_to_enu(lat, lon, h, origin=ORIGIN):
    """WGS-84 degrees and metres to ENU metres about origin (exact, via ECEF)."""
    x, y, z = _ecef(lat, lon, h)
    x0, y0, z0 = _ecef(*origin)
    dx, dy, dz = x - x0, y - y0, z - z0
    la, lo = math.radians(origin[0]), math.radians(origin[1])
    e = -math.sin(lo) * dx + math.cos(lo) * dy
    n = -math.sin(la) * math.cos(lo) * dx - math.sin(la) * math.sin(lo) * dy + math.cos(la) * dz
    u = math.cos(la) * math.cos(lo) * dx + math.cos(la) * math.sin(lo) * dy + math.sin(la) * dz
    return e, n, u


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _enu(v):
    if isinstance(v, dict) and all(_num(v.get(k)) for k in "enu"):
        return float(v["e"]), float(v["n"]), float(v["u"])
    if isinstance(v, list) and len(v) == 3 and all(_num(x) for x in v):
        return tuple(float(x) for x in v)
    return None


def objects_of(body):
    """[(objectId, gate)] for each object of an S-P report, where gate(truth)
    is d2 of the truth against the object, or None when it cannot be read.

    Two encodings (the plan's; re-verified at C5 merge):
      - `positionEnuM` {e, n, u} with `covarianceEnuM2` (3x3, row-major) or,
        without one, 1 m sigma per axis (truth.rs's own test object);
      - a GAD location (TS 29.572: `location` or `geographicArea`) of shape
        POINT_ALTITUDE_UNCERTAINTY about ORIGIN, senfd's wire form: every
        axis is 1-sigma times GAD_AXIS_SCALE, so d2 is the sum of the
        along-major, across and vertical distances over their 1-sigmas. The
        e-u and n-u covariance terms are not on the wire, so this is an
        approximation of truth.rs's d2.
    """
    out = []
    objs = body.get("objects") if isinstance(body, dict) else None
    for o in objs if isinstance(objs, list) else []:
        if not isinstance(o, dict):
            continue
        oid = o.get("objectId")
        if isinstance(oid, bool) or not isinstance(oid, (int, str)) or oid == "":
            continue
        out.append((str(oid), _gate(o)))
    return out


def _gate(o):
    p = _enu(o.get("positionEnuM"))
    if p is not None:
        cov = o.get("covarianceEnuM2")
        if isinstance(cov, list) and len(cov) == 9 and all(_num(c) for c in cov):
            inv = _inv3([[cov[0], cov[1], cov[2]], [cov[3], cov[4], cov[5]], [cov[6], cov[7], cov[8]]])
        else:
            inv = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        if inv is None:
            return lambda t: None

        def d2(t, p=p, inv=inv):
            d = [t[i] - p[i] for i in range(3)]
            return sum(d[i] * inv[i][j] * d[j] for i in range(3) for j in range(3))
        return d2
    g = o.get("location", o.get("geographicArea"))
    if isinstance(g, dict) and g.get("shape") == "POINT_ALTITUDE_UNCERTAINTY":
        w = _gad(g)
        if w is None:
            return lambda t: None
        (e, n, u), a, b, ang, ua = w["p"], w["a"], w["b"], w["theta"], w["h"]
        sa, sb, sh = a / GAD_AXIS_SCALE, b / GAD_AXIS_SCALE, ua / GAD_AXIS_SCALE

        def d2(t, e=e, n=n, u=u):
            de, dn = t[0] - e, t[1] - n
            along = de * math.sin(ang) + dn * math.cos(ang)
            across = de * math.cos(ang) - dn * math.sin(ang)
            return (along / sa) ** 2 + (across / sb) ** 2 + ((t[2] - u) / sh) ** 2
        return d2
    return lambda t: None


def _gad(g):
    """A POINT_ALTITUDE_UNCERTAINTY location as {p (ENU about ORIGIN), a, b,
    theta (radians, clockwise from north), h}, or None when unreadable."""
    try:
        pt, ell = g["point"], g["uncertaintyEllipse"]
        p = geodetic_to_enu(float(pt["lat"]), float(pt["lon"]), float(g["altitude"]))
        a, b = float(ell["semiMajor"]), float(ell["semiMinor"])
        theta = math.radians(float(ell["orientationMajor"]))
        h = float(g["uncertaintyAltitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (a > 0 and b > 0 and h > 0) or not all(map(math.isfinite, (*p, a, b, theta, h))):
        return None
    return {"p": p, "a": a, "b": b, "theta": theta, "h": h}


def parse_rfc3339_ms(text):
    """An RFC 3339 time (`...Z` or an offset, any fraction) as Unix ms, or None."""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:?\d\d)", text or "")
    return None if m is None else parse_ms(m.group(1), m.group(2), m.group(3))


def decode_object(o):
    """An S-P object as senfd sends it, decoded for the per-epoch check: {t,
    p, a, b, theta, h, v, s}, or None when it is not the wire form (a GAD
    location and timestampOfLocationEstimate). Only bearing and
    orientationMajor are whole degrees on the wire; hSpeed and vSpeed are
    km/h floats. No velocity member: v = 0 and has_v False (senfd then
    leaves the epoch unmatched as no_velocity). No velocityAccuracyMps: s = 0."""
    if not isinstance(o, dict):
        return None
    g = o.get("location", o.get("geographicArea"))
    if not isinstance(g, dict) or g.get("shape") != "POINT_ALTITUDE_UNCERTAINTY":
        return None
    w = _gad(g)
    t = parse_rfc3339_ms(o.get("timestampOfLocationEstimate"))
    if w is None or t is None:
        return None
    v = (0.0, 0.0, 0.0)
    vel = o.get("velocity")
    if isinstance(vel, dict):
        try:
            hs = float(vel["hSpeed"]) / KMH_PER_MPS
            br = math.radians(float(vel["bearing"]))
            vs = float(vel.get("vSpeed", 0.0)) / KMH_PER_MPS
        except (KeyError, TypeError, ValueError):
            return None
        if vel.get("vDirection") == "DOWNWARD":
            vs = -vs
        v = (hs * math.sin(br), hs * math.cos(br), vs)
    spp = o.get("reportedSpp")
    sacc = spp.get("velocityAccuracyMps", 0.0) if isinstance(spp, dict) else 0.0
    sacc = float(sacc) if _num(sacc) else 0.0
    return dict(w, t=t, v=v, s=sacc, has_v=isinstance(vel, dict))


def align_check(obj, t_truth_ms, truth):
    """The per-epoch check on a decoded object against the truth sample at
    t_truth_ms (C5b2c, decided 2026-12-18): the estimate is moved
    along its own velocity to the truth's time, its ellipse and altitude
    uncertainty grow by velocityAccuracyMps x |dt|, then acc_h, acc_v
    (ACC_H_M, ACC_V_M) and cov95 (inside the grown ellipse and band)."""
    dts = (t_truth_ms - obj["t"]) / 1000.0
    p = tuple(obj["p"][i] + obj["v"][i] * dts for i in range(3))
    d = tuple(truth[i] - p[i] for i in range(3))
    g = obj["s"] * abs(dts)
    a, b, h = obj["a"] + g, obj["b"] + g, obj["h"] + g
    th = obj["theta"]
    x = d[0] * math.sin(th) + d[1] * math.cos(th)
    y = d[0] * math.cos(th) - d[1] * math.sin(th)
    q = (x / a) ** 2 + (y / b) ** 2
    err_h, err_v = math.hypot(d[0], d[1]), abs(d[2])
    return {"err_h": err_h, "err_v": err_v, "a": a, "b": b, "h": h, "q": q,
            "acc_h": err_h <= ACC_H_M, "acc_v": err_v <= ACC_V_M, "cov95": q <= 1.0 and err_v <= h}


def _inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def detection_enu(sene_pos, det):
    """A SEN2 detection (sen2/v0 §2: azDeg the bearing from north, clockwise;
    elDeg above the e-n plane) as an ENU point."""
    r, az, el = float(det["rangeM"]), math.radians(float(det["azDeg"])), math.radians(float(det["elDeg"]))
    return (sene_pos[0] + r * math.cos(el) * math.sin(az),
            sene_pos[1] + r * math.cos(el) * math.cos(az),
            sene_pos[2] + r * math.sin(el))


def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


# ---- the run -------------------------------------------------------------------


def sim_position(text):
    """(x, y, z) of a gNB config's sim_position, flow or block form; None
    when there is none or it is incomplete. With several (a key nested in
    some other block), the least-indented one is the gNB's, the first on a
    tie."""
    found = []
    for m in SIM_POSITION_FLOW.finditer(text):
        axes = {}
        for part in m.group(1).split(","):
            k, _, v = part.partition(":")
            k, v = k.strip(), v.strip()
            if k in ("x", "y", "z") and re.fullmatch(r"-?\d+(?:\.\d+)?", v):
                axes[k] = float(v)
        indent = len(m.group(0)) - len(m.group(0).lstrip(" \t"))
        found.append((indent, m.start(), axes))
    for m in SIM_POSITION_BLOCK.finditer(text):
        indent, axes = len(m.group(1).expandtabs()), {}
        for line in text[m.end():].split("\n")[1:]:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if len(line.expandtabs()) - len(line.expandtabs().lstrip()) <= indent:
                break
            a = SIM_AXIS.match(line)
            if a:
                axes[a.group(1)] = float(a.group(2))
        found.append((indent, m.start(), axes))
    if not found:
        return None
    _, _, axes = min(found, key=lambda x: (x[0], x[1]))
    return tuple(axes[k] for k in "xyz") if len(axes) == 3 else None


def gnb_positions(d, facts):
    """Where each gNB stands, and where that came from: run.json's
    sim_positions {sene: [x, y, z]} when present, else the run's
    config/gnb-<sene>.yaml, else SENES. A config that is there but names no
    sim_position is an error (the run's frame would be unchecked)."""
    stands, src, errors = dict(SENES), {}, []
    given = facts.get("sim_positions") if isinstance(facts.get("sim_positions"), dict) else {}
    for sene in ("west", "east"):
        v = given.get(sene)
        if isinstance(v, list) and len(v) == 3 and all(_num(x) for x in v):
            stands[sene], src[sene] = tuple(float(x) for x in v), "run.json"
            continue
        if v is not None:
            errors.append(f"run.json sim_positions.{sene} is not [x, y, z]: {v!r}")
            continue
        p = os.path.join(d, "config", f"gnb-{sene}.yaml")
        if not os.path.exists(p):
            src[sene] = "built-in"
            continue
        with open(p, encoding="utf-8") as f:
            pos = sim_position(f.read())
        if pos is None:
            errors.append(f"config/gnb-{sene}.yaml names no sim_position the scorer can read")
            src[sene] = "built-in"
        else:
            stands[sene], src[sene] = pos, "config"
    return stands, src, errors


class Run:
    def __init__(self, d):
        self.dir = d
        self.senf = read_log(os.path.join(d, "senf.log"))
        self.west = read_log(os.path.join(d, "gnb-west.log"))
        self.east = read_log(os.path.join(d, "gnb-east.log"))
        self.ue = read_log(os.path.join(d, "ue.log"))
        self.af = read_log(os.path.join(d, "af.log"))
        self.amf = read_log(os.path.join(d, "amf.log"))
        self.truth = read_truth(os.path.join(d, "truth.jsonl"))
        self.notifies = read_jsonl(os.path.join(d, "af-notifies.jsonl"))
        self.actions = read_jsonl(os.path.join(d, "af.jsonl"))
        self.capture = []
        self.capture_files = sorted(glob.glob(os.path.join(d, "sen2", "*.jsonl")))
        for f in self.capture_files:
            self.capture += read_jsonl(f)
        self.metrics = None
        p = os.path.join(d, "metrics.prom")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.metrics = f.read()
        self.facts = {}
        p = os.path.join(d, "run.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.facts = json.load(f)
        self.gnb = {"west": self.west, "east": self.east}
        self.stands, self.stands_from, self.stands_errors = gnb_positions(d, self.facts)

    def reports(self, sub=None):
        """The S-P report epochs: (t_ms, body); with `sub`, only those whose
        record's subscription id passes sub(id)."""
        out = []
        for n in self.notifies:
            if n.get("role") == "periodic" and n.get("kind") == "report" and isinstance(n.get("body"), dict) \
                    and (sub is None or sub(n.get("sub"))):
                b = n["body"]
                t = b.get("tMs") if _num(b.get("tMs")) else n.get("tMs")
                if _num(t):
                    out.append((int(t), b))
        out.sort(key=lambda r: r[0])
        return out

    def sp_subscriptions(self):
        """The AF's periodic subscriptions in af.log's order: (the first one,
        those re-subscribed after senfd lost it, the others). A later
        subscription is a re-subscription only when an `AF: RESUBSCRIBING
        after SUBSCRIPTION_NOT_FOUND` line comes between it and the one
        before: one log, read in order."""
        first_sub, again, stray = None, [], []
        lost = False
        for _, text in self.af:
            if AF_RESUBSCRIBING.search(text):
                lost = True
                continue
            m = AF_SUBSCRIBED.search(text)
            if not m or m.group(2) != "periodic":
                continue
            if first_sub is None:
                first_sub = m.group(1)
            else:
                (again if lost else stray).append(m.group(1))
            lost = False
        return first_sub, again, stray


def associate(run, m=TRUTH_ASSOCIATION_M, reports=None):
    """C4a2's truth association over the S-P epochs (`reports`, default
    all of them): (drone, associated, ghosts, matched)."""
    matched = {}
    for t, body in run.reports() if reports is None else reports:
        truth = truth_at(run.truth, t)
        for oid, gate in objects_of(body):
            matched.setdefault(oid, 0)
            if truth is not None:
                d2 = gate(truth)
                if d2 is not None and d2 <= TRUTH_GATE_D2:
                    matched[oid] += 1
    key = lambda o: (int(o), o) if o.isdigit() else (float("inf"), o)  # noqa: E731
    associated = sorted((o for o, n in matched.items() if n >= max(m, 1)), key=key)
    ghosts = sorted((o for o in matched if o not in associated), key=key)
    drone = None
    for o in associated:
        if drone is None or matched[o] > matched[drone]:
            drone = o
    return drone, associated, ghosts, matched


class Score:
    def __init__(self):
        self.fails = []
        self.harness = []
        self.facts = {}

    def ok(self, what):
        print(f"[score] ok   {what}")

    def fail(self, reason):
        print(f"[score] FAIL {reason}")
        self.fails.append(reason)

    def check(self, cond, ok_text, fail_reason):
        if cond:
            self.ok(ok_text)
        else:
            self.fail(fail_reason)
        return cond


def harness_checks(run, s, arm):
    s.facts["gnb_positions_from"] = run.stands_from
    for e in run.stands_errors:
        s.harness.append(e)
    """What makes a run unscorable: a late AF, no metrics, no capture."""
    subs = every(run.af, AF_SUBSCRIBED)
    ue_up = run.ue[0][0] if run.ue else run.facts.get("ue_up_ms")
    if subs and ue_up is not None:
        # The AF's first subscription of each mode: after a senf restart it
        # subscribes again, and that later line is not a late start.
        firsts = {}
        for ms, m in subs:
            firsts.setdefault(m.group(2), ms)
        t_sub = max(firsts.values())
        s.facts["t_subscribe_minus_t_ue_start_ms"] = t_sub - int(ue_up)
        if t_sub > int(ue_up):
            s.harness.append(f"late AF: subscribed {t_sub - int(ue_up)} ms after the UE started")
    if run.metrics is None:
        s.harness.append("senf metrics not scraped (compose exec senf curl failed)")
    if not run.truth:
        s.harness.append("no truth.jsonl from the UE")


def check_setups_before_confirm(run, s, senes):
    conf = first(run.senf, TRACK_CONFIRMED)
    for sene in senes:
        setup = first(run.gnb[sene], re.compile(r"SEN2 setup sene=" + re.escape(sene) + r" state="))
        if setup is None:
            s.fail(f"no SEN2 setup sene={sene}")
        elif conf is not None and setup[0] > conf[0]:
            s.fail(f"SEN2 setup sene={sene} after the first track confirmation")
        else:
            s.ok(f"SEN2 setup sene={sene} before the first track confirmation")


def check_frame(run, s):
    """Each SEN2 setup senses from where its gNB stands: positionEnuM is the
    gNB's sim_position. The gNB's startup check enforces it (S2b); this is the
    end-to-end view, which 442a-frame shows by removing that check."""
    seen = set()
    for rec in run.capture:
        req = rec.get("request") or {}
        sene = req.get("seneId")
        if rec.get("endpoint") != "setup" or sene not in run.stands:
            continue
        seen.add(sene)
        got = _enu(req.get("positionEnuM"))
        if got is None or dist(got, run.stands[sene]) > 1e-6:
            s.fail(f"frame: sene={sene} set up at {got}, its gNB stands at {run.stands[sene]}")
            return
    for sene in ("west", "east"):
        if sene not in seen:
            s.fail(f"frame: no SEN2 setup from sene={sene} in the capture")
            return
    s.ok("frame: every SEN2 setup senses from its gNB's sim_position")


def check_echo(run, s, sene):
    """Some report from SENE carries a detection near the drone: the Echo reached
    the SEN2 client (442a-echo reverts it)."""
    pos = run.stands.get(sene)
    for rec in run.capture:
        if rec.get("endpoint") != "reports":
            continue
        req = rec.get("request") or {}
        if req.get("seneId") != sene or not _num(req.get("tMs")):
            continue
        truth = truth_at(run.truth, int(req["tMs"]))
        if truth is None:
            continue
        for det in req.get("detections") or []:
            try:
                if dist(detection_enu(pos, det), truth) <= ECHO_NEAR_M:
                    s.ok(f"first echo from RLS: sene={sene} sensed the drone")
                    return True
            except (KeyError, TypeError, ValueError):
                continue
    s.fail(f"first echo from RLS: no SEN2 report from sene={sene} carried a detection within "
           f"{ECHO_NEAR_M:g} m of the drone")
    return False


def check_selection_chain(run, s, oid):
    steps = [("{west}", "track-confirmed"), ("{west,east}", "predicted-entry"), ("{east}", "exit")]
    lines = [(ms, m) for ms, m in every(run.senf, SELECTION) if m.group(3) == oid]
    after = -1
    for new, reason in steps:
        hits = [(ms, m) for ms, m in lines if m.group(2) == new and m.group(4) == reason]
        if len(hits) != 1:
            s.fail(f"selection chain: ->{new} obj={oid} reason={reason} seen {len(hits)} times, expected 1")
            return None
        if hits[0][0] < after:
            s.fail(f"selection chain: ->{new} reason={reason} out of order")
            return None
        after = hits[0][0]
    s.ok(f"selection chain {{west}} -> {{west,east}} -> {{east}} for obj={oid}, once each")
    return {r: [ms for ms, m in lines if m.group(4) == r][0] for _, r in steps}


def validations(run):
    """{phase: its phase lines, in order}. senfd writes one each time a phase
    ends, so a phase entered again has several."""
    out = {}
    for ms, m in every(run.senf, VALIDATION):
        out.setdefault(m.group(1), []).append({
            "t_ms": ms, "n": int(m.group(2)), "acc_h": int(m.group(3)), "acc_v": int(m.group(5)),
            "cov95": int(m.group(7)), "no_drone": int(m.group(9)), "no_truth": int(m.group(10)),
            "no_velocity": int(m.group(11)), "floor": int(m.group(12)), "verdict": m.group(13),
        })
    return out


def late_dropped(run):
    if run.metrics is None:
        return None
    m = LATE_DROPPED.search(run.metrics)
    return int(float(m.group(1))) if m else 0


def check_phases(run, s, want, control="biased"):
    """want: {phase: "PASS" | "FAIL-acc" | "FAIL-cov"}; any other value is a
    scorer bug, so it raises rather than leave the phase unchecked. control
    names the arm in a missed FAIL."""
    unknown = sorted({e for e in want.values() if e not in ("PASS", "FAIL-acc", "FAIL-cov")})
    if unknown:
        raise ValueError(f"check_phases: unknown expectation(s) {unknown}")
    v = validations(run)
    late = late_dropped(run)
    for phase, expect in want.items():
        if phase not in v:
            s.fail(f"validation {phase}: no SENF validation line")
            continue
        # A phase entered again: any FAIL counts, else its longest line.
        line = max(v[phase], key=lambda x: (x["verdict"] == "FAIL", x["n"]))
        if line["n"] < MIN_PHASE_N:
            cause = f"late drops {late}" if late else "too few epochs"
            s.fail(f"validation {phase}: n={line['n']} < {MIN_PHASE_N} ({cause})")
            continue
        acc_fail = line["acc_h"] < line["floor"] or line["acc_v"] < line["floor"]
        cov_fail = line["cov95"] < line["floor"]
        if expect == "PASS":
            s.check(line["verdict"] == "PASS", f"validation {phase}: PASS n={line['n']}",
                    f"validation {phase}: {line['verdict']}")
        elif expect == "FAIL-acc":
            s.check(line["verdict"] == "FAIL" and acc_fail, f"validation {phase}: acc FAIL (the control)",
                    f"validation {phase}: {control} control not caught (acc_h={line['acc_h']} "
                    f"acc_v={line['acc_v']} floor={line['floor']} verdict={line['verdict']})")
        elif expect == "FAIL-cov":
            s.check(line["verdict"] == "FAIL" and cov_fail, f"validation {phase}: cov95 FAIL (the control)",
                    f"validation {phase}: {control} control not caught (cov95={line['cov95']} "
                    f"floor={line['floor']} verdict={line['verdict']})")
    return v


def sp_objects(run):
    """The periodic S-P objects as sent, decoded: {(sub, t, objectId): obj}."""
    objs = {}
    for n in run.notifies:
        b = n.get("body")
        if n.get("role") != "periodic" or n.get("kind") != "report" or not isinstance(b, dict):
            continue
        for o in b.get("objects") or []:
            d = decode_object(o)
            if d is not None and isinstance(o.get("objectId"), (int, str)):
                objs[(str(n.get("sub")), d["t"], str(o["objectId"]))] = d
    return objs


def semimajor_ratio(run):
    """The median uncertaintyEllipse.semiMajor of each phase's drone, as its
    validation-epoch lines name it, {east} over {west}; None without both."""
    objs = sp_objects(run)
    per = {}
    for ln in epoch_lines(run):
        o = objs.get((ln["sub"], ln["t"], ln["drone"])) if ln["drone"] else None
        if o is not None:
            per.setdefault(ln["phase"], []).append(o["a"])
    east, west = median(per.get("{east}", [])), median(per.get("{west}", []))
    if east is None or not west:
        return None
    return round(east / west, 3)


def check_false_precision(run, s, arm):
    """Record the {east}/{west} semiMajor ratio; for overconfident, require
    it at most SEMIMAJOR_RATIO_MAX: the false precision reaches senfd's
    output."""
    r = semimajor_ratio(run)
    s.facts["semimajor_east_over_west"] = r
    if arm != "overconfident":
        return
    if r is None:
        s.fail("overconfident control not caught: no {west} and {east} drone ellipses to compare")
        return
    s.check(r <= SEMIMAJOR_RATIO_MAX,
            f"overconfident: the false precision reaches senfd's output ({{east}}/{{west}} median "
            f"semiMajor {r} <= {SEMIMAJOR_RATIO_MAX})",
            f"overconfident control not caught: the false precision did not reach senfd's output "
            f"({{east}}/{{west}} median semiMajor {r} > {SEMIMAJOR_RATIO_MAX})")


def epoch_lines(run):
    """senfd's validation-epoch lines: [{sub, phase, t, drone, truth_t,
    values, acc_h, acc_v, cov95}] with times in Unix ms (None for `-`);
    values is whether err_h has one (False on no_drone, no_truth and
    no_velocity)."""
    out = []
    for _, m in every(run.senf, VALIDATION_EPOCH):
        t = parse_rfc3339_ms(m.group(3))
        if t is None:
            continue
        tt = None if m.group(5) == "-" else parse_rfc3339_ms(m.group(5))
        bits = [None if m.group(i) == "-" else m.group(i) == "1" for i in (8, 9, 10)]
        out.append({"sub": m.group(1), "phase": m.group(2), "t": t,
                    "drone": None if m.group(4) == "-" else m.group(4), "truth_t": tt,
                    "values": m.group(6) != "-",
                    "acc_h": bits[0], "acc_v": bits[1], "cov95": bits[2]})
    return out


def check_epochs(run, s):
    """The scorer's own per-epoch check against senfd's (2026-12-18).
    Each validation-epoch line is joined to the S-P object it names, by (sub,
    t = timestampOfLocationEstimate, drone). On an epoch both matched to the
    same truth sample, acc_h, acc_v and cov95 must agree exactly: a FAIL
    names the epoch. Per phase, at most EPOCH_UNPAIRED_SLACK epochs may be
    matched by one side only, or to different samples (an AF truth post can
    drop). The scorer's matched/reported counts go to the facts either way."""
    lines = epoch_lines(run)
    if not lines:
        s.fail("validation-epoch: no SENF validation-epoch line")
        return
    objs = sp_objects(run)
    unpaired, counts, disagree = {}, {}, []
    for ln in lines:
        c = counts.setdefault(ln["phase"], {"reported": 0, "scorer_matched": 0, "senf_matched": 0})
        c["reported"] += 1
        c["senf_matched"] += ln["truth_t"] is not None
        obj = objs.get((ln["sub"], ln["t"], ln["drone"])) if ln["drone"] else None
        mine = truth_sample(run.truth, obj["t"]) if obj else None
        c["scorer_matched"] += mine is not None
        if mine is None and ln["truth_t"] is None:
            continue
        if mine is None or ln["truth_t"] is None or mine[0] != ln["truth_t"]:
            unpaired[ln["phase"]] = unpaired.get(ln["phase"], 0) + 1
            continue
        if obj["has_v"] != ln["values"]:
            disagree.append(f"no_velocity at t={ln['t']} obj={ln['drone']}: scorer "
                            f"{'values' if obj['has_v'] else 'no_velocity'}, "
                            f"senf {'values' if ln['values'] else 'no_velocity'}")
            continue
        if not obj["has_v"]:
            continue
        got = align_check(obj, mine[0], mine[1])
        for k in ("acc_h", "acc_v", "cov95"):
            if got[k] != ln[k]:
                disagree.append(f"{k} at t={ln['t']} obj={ln['drone']}: scorer {int(got[k])}, "
                                f"senf {'-' if ln[k] is None else int(ln[k])}")
    s.facts["epochs"] = counts
    check_phase_sums(run, s, lines)
    s.check(not disagree, f"validation-epoch: senfd's per-epoch verdicts reproduced "
                          f"({sum(c['reported'] for c in counts.values())} lines)",
            "validation-epoch: scorer and senf disagree: " + "; ".join(disagree[:3])
            + (f" (+{len(disagree) - 3} more)" if len(disagree) > 3 else ""))
    over = {ph: k for ph, k in unpaired.items() if k > EPOCH_UNPAIRED_SLACK}
    s.check(not over, "validation-epoch: matched epochs pair up (at most "
                      f"{EPOCH_UNPAIRED_SLACK} unpaired per phase)",
            "validation-epoch: unpaired epochs " + ", ".join(f"{ph} {k}" for ph, k in sorted(over.items()))
            + f" > {EPOCH_UNPAIRED_SLACK}")


def check_tracking_mode(run, s, want):
    """C4b3's start-up WARN: exactly one naming `want`, or none (`want` None)."""
    modes = [m.group(1) for _, m in every(run.senf, TRACKING_MODE)]
    if want is None:
        s.check(not modes, "senf tracks in the story's mode (no Tracking WARN)",
                f"senf tracking mode {modes} in a story arm")
    else:
        s.check(modes == [want], f"senf tracking mode {want}, once",
                f"senf tracking mode: {modes or 'no Tracking WARN'}, expected [{want}]")


def check_prediction(run, s, want):
    """senfd's per-phase prediction verdicts. want "PASS": no phase FAILs and
    at least one PASSes (a phase without enough >= 0.5 m/s predictions, such
    as the hover, may be UNKNOWN). want "FAIL": at least one phase FAILs."""
    lines = [(m.group(1), m.group(6)) for _, m in every(run.senf, PREDICTION)]
    if not lines:
        s.fail("validation prediction: no SENF validation-prediction line")
        return
    verdicts = [v for _, v in lines]
    desc = ", ".join(f"{ph} {v}" for ph, v in lines)
    s.facts["prediction"] = desc
    if want == "PASS":
        s.check("FAIL" not in verdicts and "PASS" in verdicts, f"validation prediction: PASS ({desc})",
                f"validation prediction: {desc}, expected no FAIL and a PASS")
    else:
        s.check("FAIL" in verdicts, f"validation prediction: a FAIL ({desc})",
                f"validation prediction: {desc}, expected a FAIL")


PHASE_SUM_KEYS = ("n", "acc_h", "acc_v", "cov95", "no_drone", "no_truth", "no_velocity")


def check_phase_sums(run, s, lines):
    """C5b2c: a phase's lines add up to its epoch lines. n counts
    the lines with values and each hit count their 1s; no_drone, no_truth and
    no_velocity count the rest by reason."""
    bad = []
    for phase, entries in validations(run).items():
        v = {k: sum(e[k] for e in entries) for k in PHASE_SUM_KEYS}
        mine = [ln for ln in lines if ln["phase"] == phase]
        vals = [ln for ln in mine if ln["values"]]
        sums = {"n": len(vals)}
        sums.update({k: sum(1 for ln in vals if ln[k]) for k in ("acc_h", "acc_v", "cov95")})
        sums["no_drone"] = sum(1 for ln in mine if ln["drone"] is None)
        sums["no_truth"] = sum(1 for ln in mine if ln["drone"] is not None and ln["truth_t"] is None)
        sums["no_velocity"] = sum(1 for ln in mine if ln["truth_t"] is not None and not ln["values"])
        if any(v[k] != sums[k] for k in PHASE_SUM_KEYS):
            bad.append(f"{phase} says " + " ".join(f"{k}={v[k]}" for k in PHASE_SUM_KEYS)
                       + ", its epoch lines " + " ".join(f"{k}={sums[k]}" for k in PHASE_SUM_KEYS))
    s.check(not bad, "validation: each phase line is the sum of its epoch lines",
            "validation: phase line and epoch lines disagree: " + "; ".join(bad))


def check_vacuous(run, s, oid):
    conf = first(run.senf, re.compile(r"track obj=" + re.escape(oid) + r" confirmed"))
    if conf is None or not run.truth:
        s.fail(f"S-P notifies with {oid}: no confirmation of it, or no truth")
        return
    e = max(0, (run.truth[-1][0] - conf[0]) // PERIOD_MS)
    n = sum(1 for _, b in run.reports() if any(o == oid for o, _ in objects_of(b)))
    s.facts["sp_notifies_with_oid"], s.facts["E"] = n, e
    s.check(n >= e - VACUOUS_SLACK, f"S-P notifies with {oid}: {n} >= E-{VACUOUS_SLACK} = {e - VACUOUS_SLACK}",
            f"S-P notifies with $OID: {n} < {e - VACUOUS_SLACK}")


def check_area_events(run, s, oid):
    ev = every(run.af, AF_EVENT)
    for d in ("ENTERING", "LEAVING"):
        k = sum(1 for _, m in ev if m.group(1) == d and m.group(2) == oid)
        s.check(k == 1, f"S-E {d} obj={oid} once", f"S-E {d} obj=$OID seen {k} times, expected 1")
    ent = [ms for ms, m in ev if m.group(1) == "ENTERING" and m.group(2) == oid]
    lea = [ms for ms, m in ev if m.group(1) == "LEAVING" and m.group(2) == oid]
    if ent and lea and lea[0] < ent[0]:
        s.fail("S-E LEAVING before ENTERING")


def check_east_activation(run, s):
    act = first(run.east, GNB_ACTIVATE)
    rep = first(run.east, re.compile(r"SEN2 report sent \(first\) sene=east"))
    if act is None or rep is None:
        s.fail("east activation: no SEN2 ACTIVATE received or no first report from east")
    else:
        s.check(act[0] <= rep[0], "east activation: ACTIVATE before east's first report",
                "east activation: east reported before its ACTIVATE")


def identities(run):
    ids = {}
    for _, t in run.ue + run.amf:
        for m in SUPI.finditer(t):
            ids[m.group(0)] = "SUPI"
            ids[m.group(0)[5:]] = "SUPI digits"
        m = UE_IPV4.search(t)
        if m:
            ids[m.group(1) or m.group(2)] = "UE IPv4"
        m = TMSI.search(t)
        if m:
            hexs = "".join(re.findall(r"[0-9a-f]{2}", m.group(1).lower().replace("0x", "")))
            if len(hexs) >= 8:
                ids[hexs[-8:]] = "5G-S-TMSI"
    return ids


def check_privacy(run, s):
    """No UE identity in senfd's log, the SEN2 capture or the Nsenf bodies
    (plan §7.12); af.jsonl may hold the UE's IPv4 and is not scanned. Each
    scanned file must be non-empty."""
    ids = identities(run)
    if not any(k == "SUPI" for k in ids.values()):
        ids["imsi-999700000000001"] = "SUPI"
        ids["999700000000001"] = "SUPI digits"
    files = [("senf.log", os.path.join(run.dir, "senf.log")),
             ("af-notifies.jsonl", os.path.join(run.dir, "af-notifies.jsonl"))]
    files += [("sen2/" + os.path.basename(f), f) for f in run.capture_files]
    if not run.capture_files:
        s.fail("identity scan: no SEN2 capture to scan")
    for label, path in files:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            s.fail(f"identity scan: {label} is empty")
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        hit = [kind for ident, kind in ids.items() if re.search(r"(?<![0-9A-Za-z.])" + re.escape(ident) + r"(?![0-9A-Za-z])", text)]
        s.check(not hit, f"identity scan: {label} clean ({len(ids)} identities)", f"identity in {label}: {', '.join(sorted(set(hit)))}")


def check_positive_stimulus(run, s):
    s.check(first(run.ue, UE_MOTION) is not None, "the UE moved (Simulated motion started)",
            "positive stimulus: no Simulated motion started")
    s.check(any(p[1] >= 25 for p in run.truth), "the truth crossed x = 25",
            "positive stimulus: truth never crossed x = 25")


def range_residuals(run, sene, t_from=None, t_to=None):
    """Range minus the true range for the detection nearest the drone in each
    of SENE's reports in [t_from, t_to)."""
    pos, out = run.stands[sene], []
    for rec in run.capture:
        req = rec.get("request") or {}
        if rec.get("endpoint") != "reports" or req.get("seneId") != sene or not _num(req.get("tMs")):
            continue
        t = int(req["tMs"])
        if (t_from is not None and t < t_from) or (t_to is not None and t >= t_to):
            continue
        truth = truth_at(run.truth, t)
        if truth is None:
            continue
        best = None
        for det in req.get("detections") or []:
            try:
                d = dist(detection_enu(pos, det), truth)
            except (KeyError, TypeError, ValueError):
                continue
            if d <= ECHO_NEAR_M + BIAS_M and (best is None or d < best[0]):
                best = (d, float(det["rangeM"]) - dist(pos, truth))
        if best:
            out.append(best[1])
    return out


def median(xs):
    xs = sorted(xs)
    return None if not xs else (xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2)


# ---- the arms ------------------------------------------------------------------

TRACKING_ARMS = ("story", "biased", "overconfident", "runtime-switch", "per-sene", "static-selection",
                 "hold", "one-of-one", "no-assistance", "senf-restart", "east-restart", "mode-switch")
ARMS = TRACKING_ARMS + ("off", "unlisted")


def check_senf_restart(run, s, label="senf-restart"):
    """senf restarted mid-flight (plan §7.2): a start line in each life and
    the drone truth-associated in each, the first life's track confirmed
    before the restart and the second's after it, with S-P notifies resuming
    after it. Returns the second life's objectId, or None. Every order is
    read inside one log: the confirmations in senf.log, the subscriptions in
    af.log, and the notifies by their subscription (af-notifies.jsonl's
    `sub`).

    nextgcore #2520: senfd logs `SENF started with no track state` at every
    start, and senf.log keeps both lives (the restarted container's log keeps
    its earlier run), so one line is any run; the restart is the second.
    senfd keeps its Nsenf subscriptions in memory, so the notifies resume
    only once the AF has subscribed again (nextgcore #2545: on an assistance
    POST answered 404 SUBSCRIPTION_NOT_FOUND), under a new subscription id
    (the AF reuses its correlationId). The AF's first periodic subscription
    is the first life's; one it logs after `AF: RESUBSCRIBING` is the
    second's, and any other later one fails the arm (a re-subscribe within
    the first life must not split it). senfd numbers
    its objects from 1 in every life (nextgcore #2548), so the drone may
    carry the same objectId in both: the truth association runs on each
    life's reports apart, never on the run as a whole, and an id is shown as
    <id>@life<n>."""
    got = senf_lives(run, s, label)
    if got is None:
        return None
    second, lives = got
    found = []
    for life, (name, reps) in enumerate((("before", lives[0]), ("after", lives[1]))):
        _, assoc, _, _ = associate(run, reports=reps)
        tag = f"@life{life + 1}"
        shown = assoc[0] + tag if assoc else "-"
        if not s.check(len(assoc) == 1, f"{label}: one truth-associated objectId {name} the restart (obj={shown})",
                       f"{label}: objectIds associated with truth {name} the restart: {len(assoc)}"):
            found.append(None)
            continue
        oid = assoc[0]
        ok = confirmed_in_life(run, oid, second, life)
        s.check(ok, f"{label}: obj={oid}{tag} confirmed {name} the restart",
                f"{label}: the truth-associated obj={oid}{tag} was not confirmed {name} the second start")
        found.append(oid if ok else None)
    s.facts["associated_by_life"] = [f"{oid}@life{n}" if oid else None for n, oid in enumerate(found, 1)]
    return found[1]


def confirmed_in_life(run, oid, second, life):
    """Whether senf.log confirms obj=oid in that life: before the second start
    (life 0) or from it on (life 1)."""
    conf = first(run.senf, re.compile(r"track obj=" + re.escape(oid) + r" confirmed"), second if life else None)
    return conf is not None and (conf[0] >= second if life else conf[0] < second)


def senf_lives(run, s, label):
    """senfd's two lives (senf-restart, mode-switch): the second start line,
    the AF's re-subscription, and each life's S-P reports. Returns
    (second start ms, (life-1 reports, life-2 reports)), or None without a
    second start."""
    starts = [ms for ms, _ in every(run.senf, NO_TRACK_STATE)]
    if not s.check(len(starts) >= 2, f"{label}: started with no track state in each life ({len(starts)})",
                   f"{label}: {len(starts)} 'SENF started with no track state' line(s), one per life expected (2)"):
        return None
    second = starts[1]
    first_sub, again, stray = run.sp_subscriptions()
    s.facts["sp_subscriptions"] = {"first": first_sub, "resubscribed": again, "unexplained": stray}
    s.check(not stray, f"{label}: no S-P subscription but the first and its re-subscriptions",
            f"{label}: S-P subscription(s) {', '.join(stray)} logged with no 'AF: RESUBSCRIBING after "
            "SUBSCRIPTION_NOT_FOUND' before")
    s.check(bool(again), f"{label}: the AF subscribed again after RESUBSCRIBING ({', '.join(again)})",
            f"{label}: no 'AF: RESUBSCRIBING after SUBSCRIPTION_NOT_FOUND' then 'AF: SUBSCRIBED' in af.log "
            "(the AF did not subscribe again)")
    lives = (run.reports(lambda sub: first_sub is not None and sub == first_sub),
             run.reports(lambda sub: sub in again))
    s.facts["sp_notifies_after_restart"] = len(lives[1])
    s.check(bool(lives[1]), f"{label}: S-P notifies resumed after the restart ({len(lives[1])})",
            f"{label}: no S-P notify under the re-subscription")
    return second, lives


def check_mode_switch(run, s, label="mode-switch"):
    """senfd switched from honest to per-sene mid-flight: its config's mode
    edited and its pod replaced (the config is a subPath mount, so a
    restarted container would read the old file). Two lives, as senf-restart
    reads them (senf_lives): the first starts `mode=Honest` and tracks the
    drone under one truth-associated objectId, confirmed before the second
    start; the second starts `mode=PerSene`, with the run's one PerSene
    Tracking WARN, and tracks it under two (one track per SenE), each
    confirmed after the second start. Each life is associated on its own
    reports: senfd numbers its objects from 1 in every life."""
    got = senf_lives(run, s, label)
    if got is None:
        return
    second, lives = got
    modes = [m.group(1) for _, m in every(run.senf, START_MODE)][:2]
    s.facts["start_modes"] = modes
    s.check(modes == ["Honest", "PerSene"], f"{label}: senf started Honest, then PerSene",
            f"{label}: senf's start modes {modes}, expected ['Honest', 'PerSene']")
    warns = [m.group(1) for _, m in every(run.senf, TRACKING_MODE)]
    s.check(warns == ["PerSene"], f"{label}: senf's PerSene Tracking WARN, once",
            f"{label}: senf tracking mode WARNs {warns or 'none'}, expected ['PerSene']")
    shown = []
    for life, (name, want, reps) in enumerate((("before", 1, lives[0]), ("after", 2, lives[1]))):
        _, assoc, _, _ = associate(run, reports=reps)
        shown.append([f"{oid}@life{life + 1}" for oid in assoc])
        if not s.check(len(assoc) == want,
                       f"{label}: {want} truth-associated objectId(s) {name} the switch ({', '.join(shown[-1])})",
                       f"{label}: objectIds associated with truth {name} the switch: {len(assoc)}, expected {want}"):
            continue
        late = [oid for oid in assoc if not confirmed_in_life(run, oid, second, life)]
        s.check(not late, f"{label}: each confirmed {name} the second start",
                f"{label}: obj={', '.join(late)}@life{life + 1} not confirmed {name} the second start")
    s.facts["associated_by_life"] = shown


def check_off(run, s, off_side, associated):
    """The off arm's checks, for D442A's off arm and D442S's off-all
    (d442s_score.py, which runs both demos off with --off-side both)."""
    # SEN2, Nsenf and senf's NRF registration are platform behaviour (#713,
    # nextgcore #2438): whatever either demo key says, the gNBs set up and
    # report and the AF subscribes. The gNB demo is the Echo, so with it
    # off no report senses the drone. senf's demo is its modes, the SEN2
    # capture, the assistance route and its validation: with it off every
    # assistance POST meets 404, capture_path is ignored with a WARN (the
    # C8 off checks) and senf logs no validation or demo-mode line.
    check_positive_stimulus(run, s)
    gnb_off = off_side in ("gnb", "both")
    senf_off = off_side in ("senf", "both")
    for sene in ("west", "east"):
        log = run.gnb[sene]
        if gnb_off:
            s.check(first(log, DEMO_LINE) is None and first(log, DEMO_BANNER) is None,
                    f"off: gnb-{sene} logged no d442a line", f"off: gnb-{sene} ran the demo with it off")
        s.check(first(log, re.compile(r"SEN2 setup sene=" + sene + r" state=")) is not None,
                f"off: gnb-{sene} set up (SEN2 is not the demo)",
                f"off: no SEN2 setup sene={sene} (SEN2 is not the demo)")
    s.check(first(run.af, AF_SUBSCRIBED) is not None and first(run.af, AF_REFUSED) is None,
            "off: the AF subscribed (Nsenf is not the demo)",
            "off: the AF did not subscribe, or was refused")
    if gnb_off and not senf_off:
        near = [sene for sene in ("west", "east") if range_residuals(run, sene)]
        s.check(not near and any(r.get("endpoint") == "reports" for r in run.capture),
                "off: reports arrived, none sensed the drone (no Echo)",
                f"off: the drone was sensed with the gNB demo off ({', '.join(near) or 'no reports'})")
    if senf_off:
        posts = [a for a in run.actions if a.get("action") == "assistance"]
        st = sorted({str(a.get("status")) for a in posts})
        s.check(bool(posts) and st == ["404"] and all(a.get("dropped") for a in posts),
                f"off: every assistance POST met 404 ({len(posts)})",
                f"off: assistance POSTs {len(posts)}, statuses {st}, not all a dropped 404")
        opened = first(run.senf, CAPTURE_OPENED) is not None
        warned = first(run.senf, CAPTURE_IGNORED) is not None
        s.check(not opened and warned and not run.capture,
                "off: senf ignored capture_path with its WARN and captured nothing",
                f"off: capture opened {opened}, WARN {warned}, {len(run.capture)} captured lines")
        s.check(first(run.senf, SENF_VALIDATION) is None and first(run.senf, DEMO_LINE) is None
                and first(run.senf, DEMO_BANNER) is None,
                "off: senf logged no validation or demo-mode line",
                "off: senf logged a validation or demo-mode line with its demo off")
        s.check(first(run.senf, SENF_REGISTERED) is not None,
                "off: senf is still at the NRF (registration is not the demo)",
                "off: senf did not register with the NRF")
    if gnb_off:
        s.check(not associated, "off: no truth-associated track",
                f"off: {len(associated)} truth-associated objectId(s)")
    else:
        s.check(bool(associated), "off: the platform still tracked the drone (the Echo is on)",
                "off: no truth-associated track with the gNB demo on")


def score(arm, d, off_side=None):
    run, s = Run(d), Score()
    harness_checks(run, s, arm)
    drone, associated, ghosts, matched = associate(run)
    s.facts.update({"arm": arm, "drone": drone, "associated": associated, "ghosts": len(ghosts),
                    "matched": matched, "late_dropped": late_dropped(run),
                    "cpus": run.facts.get("cpus"), "loadavg": run.facts.get("loadavg"),
                    "seed": run.facts.get("seed")})

    if arm == "off":
        check_off(run, s, off_side, associated)
        return finish(s, d, run)

    if arm == "unlisted":
        f = first(run.east, GNB_SETUP_FAILED)
        s.check(f is not None and f[1].group(1) == "east-unlisted" and "403" in f[1].group(2)
                and "SENE_NOT_ALLOWED" in f[1].group(2),
                "unlisted: east-unlisted refused, 403 SENE_NOT_ALLOWED", "unlisted: expected 403")
        s.check(first(run.east, re.compile(r"SEN2 setup sene=east-unlisted state=")) is None,
                "unlisted: east-unlisted never set up", "unlisted: east-unlisted was set up")
        check_setups_before_confirm(run, s, ["west"])
        s.check(len(associated) == 1, "unlisted: west alone still tracks the drone",
                f"objectIds associated with truth: {len(associated)}")
        return finish(s, d, run)

    # The tracking arms.
    s.check(first(run.senf, SENF_REGISTERED) is not None, "SENF registered with the NRF",
            "senf never registered with the NRF")
    check_setups_before_confirm(run, s, ["west", "east"])
    check_frame(run, s)
    check_echo(run, s, "west")
    check_privacy(run, s)

    if arm == "mode-switch":
        # Its own mode checks, per life: check_tracking_mode is one mode a run.
        check_mode_switch(run, s)
        return finish(s, d, run)
    check_tracking_mode(run, s, {"per-sene": "PerSene", "hold": "Hold",
                                 "one-of-one": "OneOfOne"}.get(arm))
    if arm == "per-sene":
        s.check(len(associated) == 2, "per-sene: two truth-associated objectIds",
                f"objectIds associated with truth: {len(associated)}")
        return finish(s, d, run)
    if arm == "senf-restart":
        check_senf_restart(run, s)
        return finish(s, d, run)

    if arm in ("overconfident", "one-of-one"):
        # #2505 (calibration_live, 100 ms): these controls split
        # the drone (727/1000 and 17/1000 replays), so neither asserts one
        # objectId; the count is a fact.
        s.facts["split"] = len(associated) > 1
        if not s.check(drone is not None, f"{arm}: the drone is tracked ({drone})",
                       f"{arm}: no objectId associated with truth"):
            return finish(s, d, run)
        if arm == "one-of-one":
            s.check(len(ghosts) >= 1, f"one-of-one: {len(ghosts)} ghost(s) confirmed",
                    "one-of-one: no ghost confirmed")
            check_epochs(run, s)
            return finish(s, d, run)
        # The {east} verdict is a fact, not asserted: live validation's
        # widened check passes it in about 3 of 4 runs (see
        # SEMIMAJOR_RATIO_MAX).
        east = validations(run).get("{east}")
        s.facts["east_validation"] = (None if east is None else
                                      [{k: e[k] for k in ("n", "cov95", "floor", "verdict")} for e in east])
        check_false_precision(run, s, arm)
        check_epochs(run, s)
        check_echo(run, s, "east")
        return finish(s, d, run)

    if not s.check(len(associated) == 1, f"exactly one objectId associated with truth: {drone} "
                   f"({matched.get(drone, 0)} matched epochs, {len(ghosts)} ghost(s))",
                   f"objectIds associated with truth: {len(associated)}"
                   + (" (control broke tracking)" if arm == "biased" else "")):
        return finish(s, d, run)
    oid = drone
    check_vacuous(run, s, oid)
    check_east_activation(run, s)

    if arm == "static-selection":
        s.check(first(run.senf, STATIC_SELECTION) is not None, "static-selection: its start-up line",
                "static-selection: no 'SENF selection mode=static-selection' line")
        sel = every(run.senf, SELECTION)
        moving = [m for _, m in sel if m.group(4) in ("predicted-entry", "exit")]
        s.check(not moving, "static-selection: no predicted-entry or exit",
                f"static-selection: {len(moving)} selection change(s)")
        return finish(s, d, run)

    chain = check_selection_chain(run, s, oid)
    check_area_events(run, s, oid)

    if arm == "hold":
        check_prediction(run, s, "FAIL")
        return finish(s, d, run)
    if arm == "no-assistance":
        s.check(not any(a.get("action") == "assistance" for a in run.actions),
                "no-assistance: the AF sent no truth", "no-assistance: the AF sent assistance")
        s.check(not any(e["verdict"] == "PASS" for v in validations(run).values() for e in v),
                "no-assistance: no validation PASS without truth",
                "no-assistance: validation passed without truth")
        return finish(s, d, run)
    if arm == "east-restart":
        setups = every(run.east, re.compile(r"SEN2 setup sene=east state="))
        s.check(len(setups) >= 2, f"east-restart: {len(setups)} east setups",
                f"east-restart: {len(setups)} SEN2 setup sene=east line(s), expected 2")
        if chain and len(setups) >= 2:
            t = setups[1][0]
            s.check(chain["predicted-entry"] <= t <= chain["exit"],
                    "east-restart: the second setup is inside {west,east}",
                    "east-restart: the second setup is outside {west,east}")
        return finish(s, d, run)

    want = {"{west}": "PASS", "{west,east}": "PASS", "{east}": "PASS"}
    if arm == "biased":
        # gnb-east is biased from before the flight, so {west,east} fuses
        # honest west with biased east: about half the bias reaches the
        # fused estimate (0.94 m live) while the covariance, with no bias
        # state, stays as small as the honest one. senfd's calibration
        # (NextgCoreLab/nextgcore#2505, calibration_live Biased, 1000 replays
        # at 100 ms) measured {west,east} cov95 0.0139 and acc_h 0.78; per
        # replay, on the same seeds, cov95 fails in 1000 of 1000 and acc in
        # about half, so only cov95 is asserted there. The first live run
        # (OpenShift, 2026-12-22) had cov95 5/48 and acc_h 37/48 against a
        # floor of 38.
        want["{west,east}"] = "FAIL-cov"
        want["{east}"] = "FAIL-acc"
    elif arm == "runtime-switch":
        want = {"{west}": "PASS", "{east}": "FAIL-acc"}
        sw = run.facts.get("switch_ms")
        if not _num(sw):
            s.harness.append("runtime-switch: run.json has no switch_ms")
        else:
            before = range_residuals(run, "east", t_to=int(sw))
            after = range_residuals(run, "east", t_from=int(sw) + 2 * PERIOD_MS)
            mb, ma = median(before), median(after)
            s.facts["east_range_bias_before_after"] = [mb, ma]
            held = (mb is not None and ma is not None and abs(mb) < BIAS_M / 2
                    and abs(ma - BIAS_M) < BIAS_M / 2)
            s.check(held, f"runtime-switch: east's median range error {mb} m before, {ma} m after",
                    f"runtime-switch: east's median range error before/after is {mb}/{ma} m, "
                    f"expected about 0/+{BIAS_M:g} m")
    check_phases(run, s, want)
    check_false_precision(run, s, arm)
    check_epochs(run, s)
    check_prediction(run, s, "PASS")
    check_echo(run, s, "east")
    return finish(s, d, run)


def write_phases(s, d, v):
    lines = [f"arm {s.facts.get('arm')} seed {s.facts.get('seed')}"]
    for phase in ("{west}", "{west,east}", "{east}"):
        if phase not in v:
            lines.append(f"phase {phase} no line")
        for x in v.get(phase, []):
            lines.append(f"phase {phase} n={x['n']} acc_h={x['acc_h']} acc_v={x['acc_v']} cov95={x['cov95']} "
                         f"no_drone={x['no_drone']} no_truth={x['no_truth']} no_velocity={x['no_velocity']} "
                         f"floor={x['floor']} verdict={x['verdict']}")
    for phase, c in sorted(s.facts.get("epochs", {}).items()):
        lines.append(f"epochs {phase} reported={c['reported']} scorer_matched={c['scorer_matched']} "
                     f"senf_matched={c['senf_matched']}")
    late = s.facts.get("late_dropped")
    lines.append(f"late_dropped {'not scraped' if late is None else late}")
    lines.append(f"ghosts {s.facts.get('ghosts')}")
    lines.append(f"t_subscribe_minus_t_ue_start_ms {s.facts.get('t_subscribe_minus_t_ue_start_ms', 'unknown')}")
    lines.append(f"cpus {s.facts.get('cpus')} loadavg {s.facts.get('loadavg')}")
    with open(os.path.join(d, "phases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def finish(s, d, run):
    write_phases(s, d, validations(run))
    verdict = "HARNESS-ERROR" if s.harness else ("FAIL" if s.fails else "PASS")
    with open(os.path.join(d, "score.json"), "w", encoding="utf-8") as f:
        json.dump({"verdict": verdict, "fails": s.fails, "harness": s.harness, "facts": s.facts},
                  f, indent=1, sort_keys=True, default=str)
    for h in s.harness:
        print(f"DEMO CHECK FAILED: harness error: {h}", file=sys.stderr)
    for r in s.fails:
        print(f"DEMO CHECK FAILED: {r}", file=sys.stderr)
    if s.harness:
        return 3
    return 1 if s.fails else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--off-side", choices=("gnb", "senf", "both"))
    a = ap.parse_args(argv)
    if a.arm == "off" and not a.off_side:
        ap.error("--arm off needs --off-side")
    if not os.path.isdir(a.dir):
        ap.error(f"no capture directory {a.dir}")
    return score(a.arm, a.dir, a.off_side)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
