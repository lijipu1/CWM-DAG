#!/usr/bin/env python3
"""Offline diagnosis of conflict-gap tail vehicles (vehicle IDs used offline only)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pair_dir", type=Path)
    parser.add_argument("--top", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    pair = args.pair_dir
    deltas = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open(encoding="utf-8")))
    deltas.sort(key=lambda r: -float(r["time_loss_delta"]))
    traj = {}
    for row in csv.DictReader((pair / "controlled" / "vehicle_trajectory.csv").open(encoding="utf-8")):
        traj.setdefault(row["vehicle_id"], []).append(row)
    plan_path = pair / "controlled" / "runtime" / "plan_log.jsonl"
    plans = {}
    if plan_path.is_file():
        for line in plan_path.open(encoding="utf-8"):
            row = json.loads(line)
            plans.setdefault(row["vehicle_id"], []).append(row)
    log = (pair / "controlled" / "sumo_stderr.log").read_text(encoding="utf-8", errors="replace")
    emergencies = [line for line in log.splitlines() if "emergency" in line.lower()]
    print("emergency lines:", *emergencies[:6], sep="\n  ")
    for row in deltas[: args.top]:
        vid = row["vehicle_id"]
        rows = traj.get(vid, [])
        crawl = sum(0.2 for r in rows if 0.1 < float(r["speed"]) < 2.0 and r["inside_target_junction"] == "False")
        stop = sum(0.2 for r in rows if float(r["speed"]) <= 0.1)
        inside_stop = sum(0.2 for r in rows if float(r["speed"]) <= 2.0 and r["inside_target_junction"] == "True")
        blockers = Counter()
        modes = Counter()
        for p in plans.get(vid, []):
            modes[p["control_mode"]] += 1
            for b in json.loads(p["precedence_vehicle_ids"]):
                blockers[b] += 1
        print(
            f"{vid} {row['vehicle_type']} dW={float(row['waiting_time_delta']):.1f} "
            f"dTL={float(row['time_loss_delta']):.1f} crawl={crawl:.1f}s stop={stop:.1f}s "
            f"slow_inside={inside_stop:.1f}s modes={dict(modes)} blockers={blockers.most_common(5)}"
        )
        if args.trace:
            plan_by_t = {round(p["simulation_time"], 1): p for p in plans.get(vid, [])}
            for r in rows[::5]:
                p = plan_by_t.get(round(float(r["simulation_time"]), 1), {})
                # Older traces used commanded_speed for the planner output before execution.
                planned = p.get("planned_next_speed", p.get("commanded_speed"))
                sent = p.get("commanded_speed") if "speed_command_status" in p else None
                print(
                    "   ", r["simulation_time"], r["lane_id"], r["distance_to_stop_line"][:6], r["speed"][:5],
                    p.get("control_mode", "")[:4], p.get("planned_entry_time"), p.get("shadow_entry_time"),
                    p.get("free_flow_entry_time"), f"plan_mps={planned}", f"setSpeed_mps={sent}",
                    p.get("speed_command_status", "unrecorded"), f"speedMode={p.get('speed_mode_bits')}", p.get("certificate"),
                    p.get("precedence_vehicle_ids", "")[:90],
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
