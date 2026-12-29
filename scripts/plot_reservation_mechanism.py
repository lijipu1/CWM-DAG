"""Plot an observed rolling crossing pair, selected offline from baseline data."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    pairs = {r["vehicle_id"]: r for r in csv.DictReader(
        (a.scene / "paired_vehicle_deltas.csv").open(encoding="utf-8")) if r["vehicle_type"] == "ICV"}
    trajectories, internal = defaultdict(list), defaultdict(list)
    minimum = defaultdict(lambda: math.inf)
    for row in csv.DictReader((a.scene / "controlled/vehicle_trajectory.csv").open(encoding="utf-8")):
        vid = row["vehicle_id"]
        if vid not in pairs:
            continue
        inside = row["inside_target_junction"].lower() == "true"
        d = row["distance_to_stop_line"]
        if not (inside or d and 0 <= float(d) <= 150):
            continue
        r = {**row, **{k: float(row[k]) for k in ("simulation_time", "speed", "x", "y")}}
        trajectories[vid].append(r)
        minimum[vid] = min(minimum[vid], r["speed"])
        if inside:
            internal[r["simulation_time"]].append(r)
    flagged = set()
    for conflict in ET.parse(a.scene / "controlled/ssm.xml").getroot().findall("conflict"):
        flagged.add(frozenset((conflict.get("ego"), conflict.get("foe"))))
    overlaps = defaultdict(list)
    for t, rows in internal.items():
        for x, y in itertools.combinations(rows, 2):
            ids = tuple(sorted((x["vehicle_id"], y["vehicle_id"])))
            if (x["turn"] != "S" or y["turn"] != "S"
                    or {x["approach"], y["approach"]} in ({"N", "S"}, {"E", "W"})
                    or x["approach"] == y["approach"]
                    or min(minimum[v] for v in ids) < 4
                    or frozenset(ids) in flagged
                    or sum(float(pairs[v]["time_loss_delta"]) for v in ids) >= -.25):
                continue
            overlaps[ids].append((t, math.hypot(x["x"]-y["x"], x["y"]-y["y"])))
    candidates = [(min(d for _, d in rows), ids, rows) for ids, rows in overlaps.items() if len(rows) >= 5]
    if not candidates:
        raise RuntimeError("No pair meets the fixed offline illustration criteria")
    closest, ids, overlap = min(candidates)
    time = min(overlap, key=lambda r: r[1])[0]
    fig, (path_ax, speed_ax) = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for vid, color in zip(ids, ("#007f8b", "#d17c00")):
        rows = trajectories[vid]
        inside = [r for r in rows if r["inside_target_junction"].lower() == "true"]
        label = pairs[vid]["movement_id"]
        path_ax.plot([r["x"] for r in inside], [r["y"] for r in inside], color=color, lw=2, label=label)
        r = next(r for r in rows if abs(r["simulation_time"]-time) < 1e-8)
        path_ax.scatter([r["x"]], [r["y"]], color=color, s=65)
        speed_ax.plot([r["simulation_time"] for r in rows], [r["speed"] for r in rows], color=color, lw=2, label=label)
    path_ax.set(xlabel="x (m)", ylabel="y (m)", title=f"Observed simultaneous passage at {time:.1f} s")
    path_ax.set_aspect("equal")
    speed_ax.axhline(2, color="#666666", ls=":", label="Creep boundary")
    speed_ax.axvspan(overlap[0][0], overlap[-1][0], color="#cccccc", alpha=.35)
    speed_ax.set(xlabel="Simulation time (s)", ylabel="Speed (m/s)", ylim=(0, 15), title="Both vehicles keep moving through the control area")
    for ax in (path_ax, speed_ax):
        ax.grid(alpha=.2); ax.legend()
    a.output.mkdir(parents=True, exist_ok=False)
    for extension in ("png", "svg"):
        fig.savefig(a.output / f"rolling_pair.{extension}", dpi=170)
    evidence = {"offline_selection_only": True, "scene": str(a.scene), "vehicle_ids": ids,
        "minimum_control_area_speed_mps": {v: minimum[v] for v in ids},
        "closest_sampled_center_distance_m": closest, "highlight_time": time,
        "simultaneously_inside_sample_count": len(overlap), "paired_trip_results": {v: pairs[v] for v in ids},
        "ssm_pair_record_present": False,
        "limitation": "Illustrates observed motion, not a proof of physical safety or a general no-stop guarantee."}
    (a.output / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in evidence.items() if k not in ("paired_trip_results", "scene")}))


if __name__ == "__main__":
    main()
