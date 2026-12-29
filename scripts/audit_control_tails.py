"""Offline tail diagnostics; never imported by the online controller.

Keep original paired thresholds and retain every vehicle, including HDVs.
Log labels are observations, not proof that a safety constraint was unnecessary.
Only exactly matching (time, vehicle) records are joined; stale plans are not
carried forward across an unlogged rollback.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}: {row}")
    return value


def key(row):
    return row["simulation_time"], row["vehicle_id"]


def index_rows(path, selected):
    result = {}
    for row in read_rows(path):
        if row["vehicle_id"] not in selected:
            continue
        identity = key(row)
        if identity in result:
            raise ValueError(f"Duplicate log identity in {path}: {identity}")
        result[identity] = row
    return result


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def audit(matrix, output):
    paths = sorted(matrix.glob("penetration_*/seed_*/paired_vehicle_deltas.csv"))
    if not paths:
        raise ValueError(f"No paired scenes in {matrix}")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    scenes, vehicles, tails, sources = [], [], [], {}
    for path in paths:
        scene = path.parent.relative_to(matrix).as_posix()
        rows = read_rows(path)
        if len({r["vehicle_id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate paired vehicle in {path}")
        icvs = [r for r in rows if r["vehicle_type"] == "ICV"]
        bad = [r for r in icvs if number(r, "waiting_time_delta") > 2.0 + 1e-9
               or number(r, "time_loss_delta") > 6.5 + 1e-9]
        scenes.append({
            "scene": scene, "paired_vehicles": len(rows), "icvs": len(icvs),
            "tail_vehicles": len(bad),
            "mean_wait_improvement": -sum(number(r, "waiting_time_delta") for r in icvs) / len(icvs),
            "mean_loss_improvement": -sum(number(r, "time_loss_delta") for r in icvs) / len(icvs),
            "max_wait_regression": max(number(r, "waiting_time_delta") for r in icvs),
            "max_loss_regression": max(number(r, "time_loss_delta") for r in icvs),
        })
        vehicles.extend(dict(scene=scene, **r) for r in rows)
        sources[path.relative_to(matrix).as_posix()] = digest(path)
        if not bad:
            continue
        selected = {r["vehicle_id"] for r in bad}
        logs = {}
        for name in ("control_modes", "joint_coordination_plans", "safety_decisions", "vehicle_trajectory"):
            log = path.parent / "controlled" / f"{name}.csv"
            logs[name] = index_rows(log, selected)
            sources[log.relative_to(matrix).as_posix()] = digest(log)
        timeline = []
        for identity, mode in logs["control_modes"].items():
            joined = dict(mode)
            for name, prefix in (("joint_coordination_plans", "plan"),
                                 ("safety_decisions", "safety"),
                                 ("vehicle_trajectory", "trajectory")):
                record = logs[name].get(identity)
                joined[f"{prefix}_record_present"] = record is not None
                if record:
                    joined.update({f"{prefix}_{k}": v for k, v in record.items()
                                   if k not in ("simulation_time", "vehicle_id")})
            timeline.append(joined)
        scene_output = output / scene
        scene_output.mkdir(parents=True)
        timeline.sort(key=lambda r: (r["vehicle_id"], float(r["simulation_time"])))
        write_csv(scene_output / "tail_timeline.csv", timeline)
        for row in bad:
            modes = [r for r in timeline if r["vehicle_id"] == row["vehicle_id"]]
            stopped = [r for r in modes if number(r, "speed") < 0.1]
            reasons = Counter(r["transition_reason"] for r in stopped)
            # This is deliberately a conjunction of log facts, not a causal label.
            non_stop_stopped = [r for r in stopped if r.get("plan_requires_stop") == "False"]
            tails.append(dict(scene=scene, **row,
                stopped_control_samples=len(stopped),
                stopped_with_same_tick_no_stop_plan=len(non_stop_stopped),
                stopped_without_slot_samples=sum(not r["grant_reserved_entry_time"] for r in stopped),
                stopped_reason_counts=json.dumps(dict(reasons), ensure_ascii=False)))
    icvs = [r for r in vehicles if r["vehicle_type"] == "ICV"]
    summary = {
        "input": str(matrix.resolve()), "observed_scene_count": len(scenes),
        "paired_vehicle_count": len(vehicles), "paired_icv_count": len(icvs),
        "tail_vehicle_count": len(tails),
        "mean_icv_wait_improvement": -sum(number(r, "waiting_time_delta") for r in icvs) / len(icvs),
        "mean_icv_loss_improvement": -sum(number(r, "time_loss_delta") for r in icvs) / len(icvs),
        "max_icv_wait_regression": max(number(r, "waiting_time_delta") for r in icvs),
        "max_icv_loss_regression": max(number(r, "time_loss_delta") for r in icvs),
        "thresholds": {"maximum_wait_regression": 2.0, "maximum_loss_regression": 6.5},
        "interpretation": "Offline observations only. No safety exemptions; no counterfactual or formal acceptance claim.",
        "source_sha256": sources,
    }
    report_path = matrix / "paired_matrix_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary["reported_formal_acceptance"] = report.get("aggregate", {}).get("formal_acceptance_passed")
        sources[report_path.name] = digest(report_path)
    write_csv(output / "scenes.csv", scenes)
    write_csv(output / "all_paired_vehicles.csv", vehicles)
    tails.sort(key=lambda r: number(r, "time_loss_delta"), reverse=True)
    write_csv(output / "tails.csv", tails)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = audit(args.matrix, args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "source_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
