#!/usr/bin/env python3
"""Offline split of paired delay by what a vehicle was queued behind.

For every vehicle of a pair, each 0.2 s step spent slow (< 2 m/s) on the
approach is charged to one class, in the native and the controlled run:
``head`` (first in its lane: waiting for a gap or a plan), ``behind_icv`` or
``behind_hdv`` (the contiguous queue ahead of it is led by that type).  The
report shows controlled minus native seconds per vehicle.  Research tool, it
reads existing outputs and never affects a run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import glob
from pathlib import Path

QUEUE_GAP_M = 12.0
SLOW_MPS = 2.0
STEP_S = 0.2


def classify(path: Path) -> dict[str, dict[str, float]]:
    frames = defaultdict(lambda: defaultdict(list))
    with path.open() as fh:
        for r in csv.DictReader(fh):
            if r["inside_target_junction"] == "True":
                continue
            d = float(r["distance_to_stop_line"] or 1e9)
            if d > 200.0:
                continue
            frames[r["simulation_time"]][r["lane_id"]].append((d, float(r["speed"]), r["vehicle_id"], r["vehicle_type"]))
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for lanes in frames.values():
        for cars in lanes.values():
            cars.sort()
            head_type, prev_d = None, None
            for i, (d, v, vid, kind) in enumerate(cars):
                if i == 0 or d - prev_d > QUEUE_GAP_M:
                    head_type = None  # starts a new queue
                if v < SLOW_MPS:
                    if head_type is None:
                        out[vid]["head"] += STEP_S
                    else:
                        out[vid]["behind_icv" if head_type == "ICV" else "behind_hdv"] += STEP_S
                if head_type is None:
                    head_type = kind
                prev_d = d
    return out


def group(movement: str) -> str:
    approach, turn = movement[0], movement[-1]
    return f"{'EW' if approach in 'EW' else 'NS'}_{turn}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matrix", nargs="+")
    ap.add_argument("--min-delta", type=float, default=-1e9)
    a = ap.parse_args()
    table = defaultdict(lambda: defaultdict(float))
    for m in a.matrix:
        for pair in sorted(glob.glob(f"{m}/penetration_*/seed_*")):
            pair = Path(pair)
            native = classify(pair / "native_baseline" / "vehicle_trajectory.csv")
            controlled = classify(pair / "controlled" / "vehicle_trajectory.csv")
            for r in csv.DictReader((pair / "paired_vehicle_deltas.csv").open()):
                if float(r["time_loss_delta"]) < a.min_delta:
                    continue
                key = ("ICV" if r["vehicle_type"] == "ICV" else "HDV", group(r["movement_id"]))
                t = table[key]
                t["n"] += 1
                t["dTL"] += float(r["time_loss_delta"])
                for c in ("head", "behind_icv", "behind_hdv"):
                    t[c] += controlled[r["vehicle_id"]][c] - native[r["vehicle_id"]][c]
    print(f"{'type':4s} {'group':6s} {'n':>6s} {'dTL':>7s} {'head':>7s} {'b_icv':>7s} {'b_hdv':>7s}")
    for (kind, g), t in sorted(table.items()):
        n = t["n"]
        print(f"{kind:4s} {g:6s} {int(n):6d} {t['dTL']/n:+7.2f} {t['head']/n:+7.2f} {t['behind_icv']/n:+7.2f} {t['behind_hdv']/n:+7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
