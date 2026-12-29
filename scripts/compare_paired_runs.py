#!/usr/bin/env python3
"""Score paired runs of any controller with one vehicle-weighted method.

Each argument is ``label=glob`` where the glob matches pair directories that
contain ``paired_vehicle_deltas.csv`` and ``paired_comparison.json`` produced
by the unchanged historical evaluator.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import glob
import json
from pathlib import Path

GATES_SAFETY = (
    "collision_noninferiority",
    "teleport_noninferiority",
    "critical_conflict_noninferiority",
    "control_relevant_overlap_free",
    "emergency_braking_noninferiority",
    "trajectory_emergency_deceleration_noninferiority",
    "completion_noninferiority",
)


def score(pattern: str) -> dict:
    pairs = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "paired_comparison.json").is_file())
    icv, hdv, failed = [], [], Counter()
    safety_failed_pairs = 0
    critical_delta = 0
    for pair in pairs:
        rows = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open(encoding="utf-8")))
        icv += [r for r in rows if r["vehicle_type"] == "ICV"]
        hdv += [r for r in rows if r["vehicle_type"] != "ICV"]
        comparison = json.loads((pair / "paired_comparison.json").read_text(encoding="utf-8"))
        gates = comparison["supervision_gates"]
        failed.update(k for k, v in gates.items() if not v)
        safety_failed_pairs += any(not gates[k] for k in GATES_SAFETY)
        critical_delta += int(comparison["safety_delta"]["control_relevant_critical_encounter_count"])

    def mean(rows, key):
        return round(sum(float(r[key]) for r in rows) / len(rows), 3) if rows else None

    def tails(rows, wait, loss):
        return sum(
            1 for r in rows
            if float(r["waiting_time_delta"]) > wait or float(r["time_loss_delta"]) > loss
        )

    return {
        "pairs": len(pairs),
        "icv": len(icv),
        "icv_native_wait": mean(icv, "native_waiting_time"),
        "icv_wait_delta": mean(icv, "waiting_time_delta"),
        "icv_native_time_loss": mean(icv, "native_time_loss"),
        "icv_time_loss_delta": mean(icv, "time_loss_delta"),
        "icv_tails_original_2s_6.5s": tails(icv, 2.0, 6.5),
        "icv_regressed_over_2s_time_loss": tails(icv, 1e9, 2.0),
        "icv_max_time_loss_regression": max((float(r["time_loss_delta"]) for r in icv), default=0.0),
        "hdv_wait_delta": mean(hdv, "waiting_time_delta"),
        "hdv_time_loss_delta": mean(hdv, "time_loss_delta"),
        "pairs_with_safety_or_completion_failure": safety_failed_pairs,
        "control_relevant_critical_delta_total": critical_delta,
        "failed_gate_counts": dict(failed),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="label=glob")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = {}
    for item in args.runs:
        label, pattern = item.split("=", 1)
        result[label] = score(pattern)
        print(label, json.dumps(result[label], ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
