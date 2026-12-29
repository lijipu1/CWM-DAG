"""Offline substitutions of observed entry errors; never an online controller."""
import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.control.spatiotemporal_reservation import (
    SpatiotemporalReservationManager, ReservationConfig, ReservationWindow,
)
from src.control.transactional_st_graph import PreparedResidualPassage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controlled = args.scene / "controlled"
    base_path = ROOT / "configs/rule_baseline_reservation.yaml"
    effective_path = controlled / "effective_config.yaml"
    matrix_path = ROOT / "data/metadata/junction_82_conflict_matrix.json"
    plan_path = controlled / "joint_coordination_plans.csv"
    probe_path = next(controlled.rglob("control_probe.jsonl"))
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    effective = yaml.safe_load(effective_path.read_text(encoding="utf-8"))
    override = effective["rule_baseline"]["overrides"]
    config = {**base["coordination"], **override["coordination"]}
    safety = {**base["safety"], **override.get("safety", {})}
    integration = {**base["integration"], **override.get("integration", {})}
    config["conflict_clearance_buffer_m"] = safety.get("conflict_point_clearance_buffer_m", 1.)
    config["minimum_conflict_occupancy_seconds"] = integration.get("minimum_conflict_occupancy_seconds", 1.)
    reservation_config = ReservationConfig(**{
        f.name: config[f.name] for f in fields(ReservationConfig) if f.name in config})
    manager = SpatiotemporalReservationManager(
        json.loads(matrix_path.read_text(encoding="utf-8"))["matrix"], reservation_config)
    plans = defaultdict(list)
    with plan_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["vehicle_id"] and row["target_stopline_time"]:
                plans[row["vehicle_id"]].append(row)
    rows = []
    with probe_path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] != "drop_passage" or not event["passage"]:
                continue
            candidate = PreparedResidualPassage(**event["passage"]).as_window()
            for window in event["conflicting_windows"]:
                if window["source"] != "icv_internal_geometry":
                    continue
                observed = ReservationWindow(**window)
                earlier = [p for p in plans[observed.vehicle_id]
                           if float(p["simulation_time"]) <= observed.entry_time]
                if not earlier:
                    continue
                plan = earlier[-1]
                entry = float(plan["target_stopline_time"])
                speed = float(plan["predicted_stopline_speed"] or plan["target_crossing_speed"])
                planned = replace(observed, entry_time=entry,
                    exit_time=entry+reservation_config.traversal_seconds,
                    predicted_entry_speed_mps=speed,
                    lane_id=plan["lane_id"], geometry_lane_id=plan["lane_id"])

                def margin(blocker):
                    intervals = manager.pair_conflict_intervals(candidate, blocker)
                    return min((max(a[0]-b[1], b[0]-a[1])
                                - manager.minimum_pet_for_pair(candidate, blocker)
                                for a, b in intervals), default=None)

                rows.append({"time": event["simulation_time"],
                    "vehicle_id": candidate.vehicle_id, "blocker_id": observed.vehicle_id,
                    "entry_time_error": observed.entry_time-entry,
                    "entry_speed_error": observed.predicted_entry_speed_mps-speed,
                    "lane_changed": plan["lane_id"] != observed.geometry_lane_id,
                    "actual_margin": margin(observed),
                    "planned_blocker_margin": margin(planned),
                    "entry_only_corrected_margin": margin(replace(observed, entry_time=entry,
                        exit_time=entry+reservation_config.traversal_seconds)),
                    "cascade_count": len(event["removed_passages"])})
    summary = {"internal_geometry_conflict_occurrences": len(rows),
        "shortfall_up_to_one_simulation_tick": sum(
            r["actual_margin"] is not None and -.200001 <= r["actual_margin"] < 0 for r in rows),
        "lane_changed": sum(r["lane_changed"] for r in rows),
        "entry_time_substitution_removes_model_conflict": sum(
            r["entry_only_corrected_margin"] is not None
            and r["entry_only_corrected_margin"] >= -1e-7 for r in rows)}
    result = {"summary": summary, "reservation_config": asdict(reservation_config), "rows": rows,
        "interpretation": "Offline model substitutions, not closed-loop counterfactual or permission to retain conflicting slots. Latest logged plan is not a complete reservation-state snapshot.",
        "input_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (base_path, effective_path, matrix_path, plan_path, probe_path)}}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
