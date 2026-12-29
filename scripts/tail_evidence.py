#!/usr/bin/env python3
"""Two-world evidence cards for ICVs that regressed against native (offline).

For every ICV over the threshold the card aligns both worlds: when it reached
the line, when it entered, whether the planner kept it, what bound the plan,
and every other vehicle that entered the junction around that time, with the
same vehicle's timing and approach speed in the other world.  Vehicle IDs are
replaced by per-card labels.  Cards feed statistics and the LLM miner; they
never reach the controller.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path


def load_tracks(path: Path) -> dict:
    tracks: dict = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            d = r["distance_to_stop_line"]
            tracks.setdefault(r["vehicle_id"], []).append(
                (float(r["simulation_time"]), r["inside_target_junction"] == "True",
                 float(d) if d else None, float(r["speed"]), r["movement_id"], r["vehicle_type"])
            )
    return tracks


def entry(rows) -> float | None:
    return next((x[0] for x in rows if x[1]), None)


def line_arrival(rows) -> float | None:
    """First time slower than 2 m/s within 15 m of the line, else the entry."""

    t = next((x[0] for x in rows if not x[1] and x[2] is not None and x[2] < 15 and x[3] < 2.0), None)
    return t if t is not None else entry(rows)


def speed_at(rows, t: float) -> float | None:
    near = [x for x in rows if abs(x[0] - t) < 0.15]
    return near[0][3] if near else None


def dist_at(rows, t: float) -> float | None:
    near = [x for x in rows if abs(x[0] - t) < 0.15]
    return near[0][2] if near else None


def cards_for_pair(pair: Path, threshold: float) -> list[dict]:
    rows = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open()))
    tails = [r for r in rows if r["vehicle_type"] == "ICV"
             and max(float(r["time_loss_delta"]), float(r["waiting_time_delta"])) > threshold]
    if not tails:
        return []
    native = load_tracks(pair / "native_baseline" / "vehicle_trajectory.csv")
    controlled = load_tracks(pair / "controlled" / "vehicle_trajectory.csv")
    plans: dict = {}
    with (pair / "controlled" / "runtime" / "plan_log.jsonl").open() as fh:
        for line in fh:
            p = json.loads(line)
            plans.setdefault(p["vehicle_id"], []).append(p)
    cards = []
    for r in tails:
        vid = r["vehicle_id"]
        en, ec = entry(native.get(vid, [])), entry(controlled.get(vid, []))
        if en is None or ec is None:
            continue
        ps = plans.get(vid, [])
        last = ps[-1] if ps else None
        if not ps:
            status = "deferred_before_first_plan"
        elif not last["inside_conflict_zone"] and last["distance_to_stop_line"] > 2:
            status = f"deferred_at_{last['distance_to_stop_line']:.0f}m"
        else:
            status = "planned_to_entry"
        lo, hi = min(en, ec) - 8.0, max(en, ec) + 2.0
        labels: dict = {}
        foes = []
        for u in sorted(set(native) | set(controlled)):
            if u == vid:
                continue
            a, b = entry(native.get(u, [])), entry(controlled.get(u, []))
            if not ((a is not None and lo <= a <= hi) or (b is not None and lo <= b <= hi)):
                continue
            src = controlled.get(u) or native.get(u)
            labels[u] = f"v{len(labels)}"
            foes.append({
                "id": labels[u], "movement": src[0][4], "type": src[0][5],
                "planned": u in plans,
                "entry_native": a, "entry_controlled": b,
                "entry_shift": None if a is None or b is None else round(b - a, 1),
                "speed_at_entry_native": None if a is None else speed_at(native[u], a),
                "speed_at_entry_controlled": None if b is None else speed_at(controlled[u], b),
                "dist_at_native_entry_of_subject_native": dist_at(native.get(u, []), en),
                "dist_at_native_entry_of_subject_controlled": dist_at(controlled.get(u, []), en),
                "speed_at_native_entry_of_subject_native": speed_at(native.get(u, []), en),
                "speed_at_native_entry_of_subject_controlled": speed_at(controlled.get(u, []), en),
            })
        binding: dict = {}
        for p in ps:
            if p["planned_entry_time"] - p["free_flow_entry_time"] > 1.0:
                for b in p["binding_vehicle_ids"]:
                    binding[labels.get(b, b if b == "__leader__" else "outside_window")] = (
                        binding.get(labels.get(b, b if b == "__leader__" else "outside_window"), 0) + 1)
        cards.append({
            "pair": f"{pair.parent.name}/{pair.name}",
            "vehicle": vid,  # dropped before the LLM sees the card
            "movement": r["movement_id"],
            "time_loss_delta": round(float(r["time_loss_delta"]), 2),
            "waiting_delta": round(float(r["waiting_time_delta"]), 2),
            "native_time_loss": round(float(r["native_time_loss"]), 2),
            "status": status,
            "line_arrival_native": line_arrival(native[vid]),
            "line_arrival_controlled": line_arrival(controlled[vid]),
            "entry_native": en,
            "entry_controlled": ec,
            "plan_binding_steps": dict(sorted(binding.items(), key=lambda kv: -kv[1])[:5]),
            "others": sorted(foes, key=lambda f: f["entry_controlled"] or f["entry_native"] or 0),
        })
    return cards


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", nargs="+", help="glob(s) of pair directories")
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    n = 0
    with a.output.open("w", encoding="utf-8") as fh:
        for g in a.pairs:
            for pair in sorted(glob.glob(g)):
                for card in cards_for_pair(Path(pair), a.threshold):
                    fh.write(json.dumps(card, ensure_ascii=False) + "\n")
                    n += 1
    print("cards", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
