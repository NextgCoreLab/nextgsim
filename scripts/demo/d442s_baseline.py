#!/usr/bin/env python3
"""Score one d442s baseline episode (nextgsim#451 S0): the A3 chain against t_c.

    d442s_baseline.py --truth truth.jsonl --ue ue.tlog --amf amf.tlog [--path p1]

Inputs:
  truth.jsonl  the UE's sim_truth_log (#469): {"t_ms": <Unix-epoch ms>, "x", "y", "z"},
               one line per heartbeat round, and one per change of velocity (#825).
  *.tlog       `docker compose logs -t --no-color <service>`: each line carries
               docker's receive time (RFC 3339, UTC) after the `<service> | ` prefix.

t_c is when the UE is equidistant from gnb-west (0,0,0) and gnb-east (120,0,0): the
first sign change of d_west - d_east over the truth samples, linearly interpolated
between the two samples around it. Every event is reported as seconds after t_c.

The episode passes when:
  * the UE logs `MEAS: A3 entering pci=32` (S1's line), then `Measurement report
    generated` after it;
  * amfd logs exactly one `HandoverRequired (amf_ue_ngap_id=`, after that report;
  * amfd logs `relocated to target gNB` after it.

Prints the timeline, writes it as JSON with --json, and exits 0 on a pass, 1 with
`DEMO CHECK FAILED: <why>` on stderr otherwise, 2 on unusable input.
"""

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone

WEST = (0.0, 0.0, 0.0)
EAST = (120.0, 0.0, 0.0)
TARGET_PCI = 32

# t_c after the UE's start, from the route (plan §5): 30 s hover plus 35.6 m at 2.5 or 1.5 m/s.
PLANNED_T_C_S = {"p1": 44.25, "p2": 53.74}

TS_RE = re.compile(r"\|\s+(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z\s(.*)$")
A3_RE = re.compile(r"MEAS: A3 entering pci=(\d+) serving=(-?\d+) neighbour=(-?\d+)")
MEAS_CONFIG_RE = re.compile(r"a3Offset=(-?\d+(?:\.\d+)?) dB, hysteresis=(\d+(?:\.\d+)?) dB")
REPORT_RE = re.compile(r"Measurement report generated")
HO_CMD_RE = re.compile(r"Received handover command: target_pci=(\d+).* serving=(\S+) target=(\S+)")
HO_REQUIRED_RE = re.compile(r"HandoverRequired \(amf_ue_ngap_id=")
RELOCATED_RE = re.compile(r"UE \d+ relocated to target gNB")


def parse_ts(stamp):
    """Docker's RFC 3339 receive time, nanoseconds cut to microseconds, as epoch ms."""
    whole, _, frac = stamp.partition(".")
    dt = datetime.strptime(whole, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return dt.timestamp() * 1000.0 + (float("0." + frac) * 1000.0 if frac else 0.0)


def read_tlog(path):
    """[(epoch ms, message)] in file order; lines without a timestamp are skipped."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS_RE.search(line.rstrip("\n"))
            if m:
                out.append((parse_ts(m.group(1)), m.group(2)))
    return out


def read_truth(path):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                samples.append((float(d["t_ms"]), (float(d["x"]), float(d["y"]), float(d["z"]))))
    return samples


def crossing_ms(samples, margin_db=0.0, west=WEST, east=EAST):
    """The interpolated time at which d_west - d_east first reaches `margin_db`.

    RSRP is -1 dBm per metre here, so with `margin_db` 0 this is t_c (the UE
    equidistant from both gNBs), and with A3's a3Offset + hysteresis it is the
    first moment A3's entering condition can hold. West is nearer at the start;
    None when the UE never gets there. `west` and `east` default to the n2ho
    pair this baseline runs on; d442s_score.py passes D442A's gNBs (S3, D1).
    """
    prev = None
    for t, p in samples:
        f = math.dist(p, west) - math.dist(p, east) - margin_db
        if prev is not None and prev[1] < 0 <= f:
            (t0, f0) = prev
            return t0 + (t - t0) * (-f0) / (f - f0)
        prev = (t, f)
    return None


def first(events, regex, after_ms=None):
    for t, msg in events:
        if after_ms is not None and t < after_ms:
            continue
        m = regex.search(msg)
        if m:
            return t, m
    return None


def score(truth, ue, amf, path=None):
    """The timeline and the list of failures for one episode."""
    if not truth:
        return None, ["the truth log is empty"]
    t_c = crossing_ms(truth)
    if t_c is None:
        return None, ["the truth log never reaches the point equidistant from both gNBs"]
    start = truth[0][0]
    hover = truth[0][1]
    moving = next((t for t, p in truth if math.dist(p, hover) > 0.01), None)
    rel = lambda t: round((t - t_c) / 1000.0, 3)  # noqa: E731
    tl = {
        "path": path,
        "t_c_after_start_s": round((t_c - start) / 1000.0, 3),
        "t_c_planned_s": PLANNED_T_C_S.get(path),
        "route_moving_after_start_s": None if moving is None else round((moving - start) / 1000.0, 3),
        "truth_samples": len(truth),
    }
    fails = []

    # When A3's entering condition (neighbour - serving > a3Offset + hysteresis)
    # first holds on the truth: the earliest an evaluation could log entering.
    # The UE evaluates once per RRC cycle (2.5 s), so it logs entering at the
    # first cycle at or after this moment.
    meas = first(ue, MEAS_CONFIG_RE)
    if meas is not None:
        margin = float(meas[1].group(1)) + float(meas[1].group(2))
        tl["a3_margin_db"] = margin
        cond = crossing_ms(truth, margin)
        tl["a3_condition_s"] = None if cond is None else rel(cond)

    a3 = None
    for t, msg in ue:
        m = A3_RE.search(msg)
        if m and int(m.group(1)) == TARGET_PCI:
            a3 = (t, m)
            break
    a3_lines = sum(1 for _, msg in ue if (m := A3_RE.search(msg)) and int(m.group(1)) == TARGET_PCI)
    tl["a3_entering_lines"] = a3_lines
    if a3 is None:
        fails.append(f"the UE never logged `MEAS: A3 entering pci={TARGET_PCI}`")
    else:
        tl["a3_entering_s"] = rel(a3[0])
        if tl.get("a3_condition_s") is not None:
            tl["a3_cycle_lag_s"] = round(tl["a3_entering_s"] - tl["a3_condition_s"], 3)
        tl["a3_entering_serving_dbm"] = int(a3[1].group(2))
        tl["a3_entering_neighbour_dbm"] = int(a3[1].group(3))

    report = first(ue, REPORT_RE, a3[0] if a3 else None)
    if report is None:
        fails.append("no `Measurement report generated` after the A3 entering line")
    else:
        tl["report_s"] = rel(report[0])

    ho_cmd = first(ue, HO_CMD_RE)
    if ho_cmd is not None:
        tl["ho_command_s"] = rel(ho_cmd[0])
        tl["ho_command_target_pci"] = int(ho_cmd[1].group(1))
        tl["ho_command_serving"] = ho_cmd[1].group(2)
        tl["ho_command_target"] = ho_cmd[1].group(3)

    required = [t for t, msg in amf if HO_REQUIRED_RE.search(msg)]
    tl["handover_required_count"] = len(required)
    if len(required) != 1:
        fails.append(f"amfd logged {len(required)} HandoverRequired, expected exactly one")
    if required:
        tl["handover_required_s"] = rel(required[0])
        if report is not None and required[0] < report[0]:
            fails.append("amfd's HandoverRequired precedes the UE's measurement report")

    relocated = first(amf, RELOCATED_RE, required[0] if required else None)
    if relocated is None:
        fails.append("amfd never logged `relocated to target gNB` after the HandoverRequired")
    else:
        tl["relocated_s"] = rel(relocated[0])
    return tl, fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--truth", required=True)
    ap.add_argument("--ue", required=True)
    ap.add_argument("--amf", required=True)
    ap.add_argument("--path", choices=sorted(PLANNED_T_C_S))
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        truth = read_truth(a.truth)
        ue = read_tlog(a.ue)
        amf = read_tlog(a.amf)
    except (OSError, ValueError, KeyError) as e:
        print(f"d442s_baseline: unusable input: {e}", file=sys.stderr)
        return 2
    tl, fails = score(truth, ue, amf, a.path)
    if tl is not None:
        for k, v in tl.items():
            print(f"{k}: {v}")
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(tl, f, indent=2, sort_keys=True)
    for why in fails:
        print(f"DEMO CHECK FAILED: {why}", file=sys.stderr)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
