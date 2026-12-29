#!/usr/bin/env python3
"""Print a compact time line of one vehicle's event and everything near it.

Usage: trace_event.py PAIR_DIR VEHICLE_ID T_END [--window S]
Uses the controlled trajectory (all vehicles) and the plan log (ICVs).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", type=Path)
    ap.add_argument("vehicle")
    ap.add_argument("t_end", type=float)
    ap.add_argument("--window", type=float, default=6.0)
    ap.add_argument("--near-m", type=float, default=40.0)
    a = ap.parse_args()
    t0 = a.t_end - a.window
    rows = defaultdict(list)
    with (a.pair / "controlled" / "vehicle_trajectory.csv").open() as fh:
        for r in csv.DictReader(fh):
            t = float(r["simulation_time"])
            if t0 <= t <= a.t_end + 1.0:
                rows[r["vehicle_id"]].append(r)
    plans = defaultdict(dict)
    with (a.pair / "controlled" / "runtime" / "plan_log.jsonl").open() as fh:
        for line in fh:
            p = json.loads(line)
            if t0 <= p["simulation_time"] <= a.t_end + 1.0:
                plans[p["vehicle_id"]][round(p["simulation_time"], 1)] = p
    for vid, rs in sorted(rows.items()):
        near = any(
            r["lane_id"].startswith(":82")
            or (r["distance_to_stop_line"] not in ("", "None") and float(r["distance_to_stop_line"]) < a.near_m)
            for r in rs
        )
        if not near:
            continue
        print(f"--- {vid} {rs[0]['vehicle_type']}")
        for r in rs[::5]:
            t = round(float(r["simulation_time"]), 1)
            p = plans[vid].get(t)
            extra = ""
            if p:
                extra = (
                    f" {p['control_mode'][:4]} plan={p['planned_entry_time']:.1f} cert={int(p['certificate'])}"
                    f" comm={int(p['committed'])} blk={p['precedence_vehicle_ids']}"
                )
            print(f"{t:7.1f} {r['lane_id']:10s} pos={float(r['lane_position']):6.1f} v={float(r['speed']):5.2f} a={float(r['acceleration']):5.2f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
