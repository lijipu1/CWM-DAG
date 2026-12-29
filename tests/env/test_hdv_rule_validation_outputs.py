import csv
import json
from pathlib import Path
import subprocess
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hdv_rule_validation"


def test_formal_capacity_levels_frozen() -> None:
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "experiments" / "formal_traffic_levels.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert config["formal_traffic_levels"] == {"low": 1400, "medium": 2200, "high": 3100}
    assert config["capacity_reference"]["robust_stable_demand"] == 3390
    assert config["capacity_reference"]["estimated_capacity_region"] == [3390, 3400]


def test_rule_decision_log_fields_complete() -> None:
    rows = _decision_rows()
    required = {
        "simulation_time",
        "vehicle_id",
        "movement_id",
        "current_action",
        "previous_action",
        "reason_code",
        "conflicting_vehicle_ids",
        "conflict_zones",
        "distance_to_stop_line",
        "inside_conflict_zone",
        "downstream_available",
        "rule_trace",
    }

    assert rows
    assert required <= set(rows[0])
    assert all(row["rule_trace"] for row in rows)


def test_rule_validation_has_no_illegal_entries() -> None:
    summary = _summary()

    assert summary["stop_line_violation_count"] == 0
    assert summary["illegal_conflict_entry_count"] == 0
    assert summary["collision_count"] == 0
    assert summary["teleport_count"] == 0
    assert summary["deadlock_count"] == 0


def test_rule_validation_outputs_are_deterministic_scenarios() -> None:
    summary = _summary()
    names = {row["scenario"] for row in summary["scenarios"]}

    assert names == {
        "single_hdv_no_conflict",
        "hdv_follow_leader",
        "hdv_conflict_zone_occupied",
        "opposing_straight_left_conflict",
        "different_arrival_order",
        "priority_vehicle_clears_then_proceed",
        "downstream_blocked",
        "vehicle_already_inside_conflict_zone",
        "non_conflicting_right_turn",
        "multiple_hdv_no_deadlock",
    }


def _decision_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    with (OUTPUT_DIR / "hdv_rule_decisions.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _summary() -> dict:
    _ensure_outputs()
    return json.loads((OUTPUT_DIR / "hdv_rule_summary.json").read_text(encoding="utf-8"))


def _ensure_outputs() -> None:
    if (OUTPUT_DIR / "hdv_rule_summary.json").exists():
        return
    subprocess.run(
        [sys.executable, "scripts/13_build_hdv_rule_model.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/14_validate_hdv_rules.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
