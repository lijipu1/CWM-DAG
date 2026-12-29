#!/usr/bin/env python3
"""Compare the planner's HDV occupancy intervals with what the HDV then did.

Input: pair directories run with ``hdv_interval_log``.  For every logged
interval (HDV, conflict point, time t) the realised entry/clear times are read
from the HDV's own track.  ``early_slack`` = realised entry - predicted
earliest entry (>0: the planner assumed the HDV could arrive earlier than it
did); ``late_slack`` = predicted clear - realised clear (>0: the planner kept
the conflict point blocked longer than needed; <0: under-prediction).
"""
from __future__ import annotations

import argparse
import bisect
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def load(pair: Path):
    rt = pair / "controlled" / "runtime"
    tracks = defaultdict(lambda: ([], []))
    with (rt / "hdv_tracks.csv").open() as fh:
        for r in csv.DictReader(fh):
            ts, ss = tracks[r["vehicle_id"]]
            ts.append(float(r["t"])); ss.append(float(r["s"]))
    rows = list(csv.DictReader((rt / "hdv_intervals.csv").open()))
    return tracks, rows


def first_reach(ts, ss, t0, s_target):
    i = bisect.bisect_left(ts, t0 - 1e-6)
    for j in range(i, len(ts)):
        if ss[j] >= s_target:
            return ts[j]
        if j > i and ts[j] - ts[j - 1] > 1.0:  # left the logged zone
            return None
    return None


def analyse(pairs):
    out = []
    for pair in pairs:
        tracks, rows = load(pair)
        for r in rows:
            ts, ss = tracks.get(r["vehicle_id"], ([], []))
            t = float(r["t"]); sp = float(r["s_point"]); b = float(r["buffer"])
            enter = first_reach(ts, ss, t, sp - b)
            clear = first_reach(ts, ss, t, sp + b + 5.0)
            i = bisect.bisect_left(ts, t - 1e-6)
            s_now = ss[i] if i < len(ss) else None
            out.append({
                "pair": pair.parent.name + "/" + pair.name,
                "t": t, "start": float(r["start"]), "end": float(r["end"]),
                "enter": enter, "clear": clear, "merge": int(r["merge"]),
                "dist": (sp - b - s_now) if s_now is not None else None,
            })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", type=Path, nargs="+")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = analyse(a.pairs)
    ok = [r for r in rows if r["enter"] is not None and r["clear"] is not None and r["dist"] is not None and r["dist"] > 0]
    early = np.array([r["enter"] - r["start"] for r in ok])
    late = np.array([r["end"] - r["clear"] for r in ok])
    width_pred = np.array([r["end"] - r["start"] for r in ok])
    width_real = np.array([r["clear"] - r["enter"] for r in ok])
    q = lambda x: {p: round(float(np.percentile(x, p)), 2) for p in (1, 5, 25, 50, 75, 95, 99)}
    rep = {
        "intervals": len(rows), "resolved_ahead_of_point": len(ok),
        "early_slack_s": q(early), "late_slack_s": q(late),
        "late_underpredicted_frac": round(float((late < 0).mean()), 4),
        "predicted_width_s": q(width_pred), "realised_width_s": q(width_real),
    }
    bins = [(0, 10), (10, 30), (30, 60), (60, 150)]
    rep["by_distance"] = {}
    for lo, hi in bins:
        m = np.array([lo <= r["dist"] < hi for r in ok])
        if m.sum():
            rep["by_distance"][f"{lo}-{hi}m"] = {"n": int(m.sum()), "early_med": round(float(np.median(early[m])), 2),
                "late_med": round(float(np.median(late[m])), 2), "late_p5": round(float(np.percentile(late[m], 5)), 2),
                "pred_w_med": round(float(np.median(width_pred[m])), 2), "real_w_med": round(float(np.median(width_real[m])), 2)}
    print(json.dumps(rep, indent=1))
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
