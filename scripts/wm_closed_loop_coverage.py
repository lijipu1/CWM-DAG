#!/usr/bin/env python3
"""Closed-loop coverage of the HDV entry bounds actually used by the planner.

For runs with ``hdv_interval_log`` and an occupancy model: a violation is an
HDV whose front reached the conflict entry earlier than the bound (minus one
0.2 s logging step).  Reported for the analytical start, the planning bound
and the certificate bound (min(planning, analytical + max_raise)).
"""
from __future__ import annotations

import argparse
import bisect
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--max-raise", type=float, default=1.0)
    a = ap.parse_args()
    for run in a.runs:
        stats = defaultdict(list)
        for pair in sorted(run.glob("penetration_*/seed_*")):
            rt = pair / "controlled" / "runtime"
            if not (rt / "hdv_tracks.csv").exists():  # 100 % ICV: no HDVs
                continue
            tracks = defaultdict(lambda: ([], []))
            for r in csv.DictReader((rt / "hdv_tracks.csv").open()):
                tracks[r["vehicle_id"]][0].append(float(r["t"]))
                tracks[r["vehicle_id"]][1].append(float(r["s"]))
            for r in csv.DictReader((rt / "hdv_intervals.csv").open()):
                if float(r["f_d_enter_m"]) <= 0.0:
                    continue
                ts, ss = tracks[r["vehicle_id"]]
                t = float(r["t"])
                target = float(r["s_point"]) - float(r["buffer"])
                i = bisect.bisect_left(ts, t - 1e-6)
                enter = next((ts[j] for j in range(i, len(ts)) if ss[j] >= target), None)
                if enter is None:
                    continue
                start = float(r["start"])
                used = float(r.get("used_start") or start)
                cert = min(used, start + a.max_raise)
                for name, bound in (("analytic", start), ("planning", used), ("certificate", cert)):
                    stats[name].append((enter - bound, float(r["f_speed_mps"])))
        report = {"run": str(run)}
        for name, rows in stats.items():
            margin = np.array([m for m, _ in rows])
            viol = margin < -0.2
            report[name] = {
                "n": len(rows),
                "violation_rate": round(float(viol.mean()), 4),
                "violation_depth_p90_s": round(float(np.percentile(-margin[viol], 90)), 2) if viol.any() else 0.0,
                "violation_depth_max_s": round(float((-margin[viol]).max()), 2) if viol.any() else 0.0,
            }
        print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
