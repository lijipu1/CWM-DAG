import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "icv_gate_validation" / "summary.json"
M5_MANIFEST_PATH = PROJECT_ROOT / "outputs" / "hdv_rule_validation" / "m5_manifest.json"


def test_icv_gate_output_files_exist() -> None:
    summary = _summary()

    for path in summary["outputs"].values():
        assert Path(path).exists()
    assert M5_MANIFEST_PATH.exists()


def test_icv_gate_hard_error_counts_zero() -> None:
    summary = _summary()

    assert all(value == 0 for value in summary["hard_counters"].values())
    assert summary["collision_count"] == 0
    assert summary["teleport_count"] == 0
    assert summary["deadlock_count"] == 0


def test_icv_gate_deterministic_scenarios_match() -> None:
    summary = _summary()
    names = {row["scenario"] for row in summary["scenarios"]}

    assert summary["scenario_count"] == 12
    assert summary["action_match_count"] == 12
    assert names == {
        "single_icv_granted_enter",
        "single_icv_not_granted_wait",
        "granted_icv_tactical_wait",
        "grant_expires_before_enter",
        "enter_blocked_by_hdv",
        "enter_released_after_hdv_clears",
        "downstream_blocked_icv",
        "two_non_conflicting_icvs_parallel_grant",
        "two_conflicting_icvs_not_granted_together",
        "phase_change_does_not_stop_vehicle_inside",
        "expired_request_removed",
        "multiple_icvs_no_deadlock",
    }


def test_icv_gate_logs_required_fields() -> None:
    _ensure_outputs()
    required = {
        "simulation_time",
        "vehicle_id",
        "vehicle_type",
        "movement_id",
        "request_status",
        "selected_phase_id",
        "grant_id",
        "grant_valid",
        "tactical_action",
        "control_mode",
        "previous_control_mode",
        "safety_allowed",
        "stop_constraint_active",
        "inside_conflict_zone",
        "transition_reason",
    }
    with (PROJECT_ROOT / "outputs" / "icv_gate_validation" / "control_modes.csv").open(
        newline="",
        encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))

    assert rows
    assert required <= set(rows[0])


def test_m5_manifest_records_hashes_without_overwriting_m5() -> None:
    _ensure_outputs()
    manifest = json.loads(M5_MANIFEST_PATH.read_text(encoding="utf-8"))

    assert manifest["stage"] == "M5_HDV_rule_model"
    assert manifest["hashes"]["hdv_rules_config"]["exists"] is True
    assert manifest["hashes"]["sumo_net"]["exists"] is True
    assert manifest["hashes"]["movement_map"]["exists"] is True
    assert manifest["hashes"]["conflict_matrix"]["exists"] is True


def _summary() -> dict:
    _ensure_outputs()
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _ensure_outputs() -> None:
    if SUMMARY_PATH.exists() and M5_MANIFEST_PATH.exists():
        return
    subprocess.run(
        [sys.executable, "scripts/15_build_phase_library.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/16_validate_icv_gate.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
