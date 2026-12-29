import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "rule_baseline"
SCENARIO_DIR = OUTPUT_DIR / "scenarios"
SCENARIOS = (
    "rule_low_30_seed7",
    "rule_low_50_seed7",
    "rule_low_80_seed7",
    "rule_medium_30_seed7",
    "rule_medium_50_seed7",
    "rule_medium_80_seed7",
    "rule_high_30_seed7",
    "rule_high_50_seed7",
    "rule_high_80_seed7",
)


def test_grant_log_matches_control_mode_log() -> None:
    _ensure_matrix()
    scenario_dir = SCENARIO_DIR / "rule_low_50_seed7"
    control_rows = _csv_rows(scenario_dir / "control_modes.csv")
    grant_rows = _csv_rows(scenario_dir / "grant_log.csv")
    control_grants = {row["grant_id"] for row in control_rows if row["grant_id"]}

    assert grant_rows
    assert {row["grant_id"] for row in grant_rows} <= control_grants


def test_phase_log_matches_grant_log() -> None:
    _ensure_matrix()
    scenario_dir = SCENARIO_DIR / "rule_low_50_seed7"
    phase_by_time = {
        row["simulation_time"]: row["selected_phase_id"]
        for row in _csv_rows(scenario_dir / "phase_decisions.csv")
    }
    grant_rows = _csv_rows(scenario_dir / "grant_log.csv")

    assert grant_rows
    assert all(phase_by_time[row["simulation_time"]] == row["phase_id"] for row in grant_rows)


def test_nine_rule_scenarios_created() -> None:
    rows = _scenario_rows()

    assert {row["scenario"] for row in rows} == set(SCENARIOS)
    assert len(rows) == 9


def test_nine_output_directories_unique() -> None:
    _ensure_matrix()
    dirs = [SCENARIO_DIR / scenario for scenario in SCENARIOS]

    assert len(set(dirs)) == 9
    assert all((directory / "episode_summary.json").exists() for directory in dirs)


def test_no_cross_episode_state_pollution() -> None:
    _ensure_matrix()
    first_grant_ids = []
    for scenario in SCENARIOS:
        grant_rows = _csv_rows(SCENARIO_DIR / scenario / "grant_log.csv")
        if grant_rows:
            first_grant_ids.append(grant_rows[0]["grant_id"])

    assert first_grant_ids
    assert set(first_grant_ids) == {"grant_000001"}


def test_deadlock_detector_not_triggered_by_normal_queue() -> None:
    rows = _scenario_rows()

    assert any(int(row["maximum_queue_length"]) > 0 for row in rows)
    assert all(int(row["deadlock_count"]) == 0 for row in rows)


def test_all_rule_runs_use_libsumo() -> None:
    rows = _scenario_rows()

    assert all(row["actual_backend"] == "libsumo" for row in rows)
    assert all(row["backend_fallback_used"] == "False" for row in rows)


def test_summary_matches_raw_logs() -> None:
    _ensure_matrix()
    for scenario in SCENARIOS:
        scenario_dir = SCENARIO_DIR / scenario
        summary = json.loads((scenario_dir / "episode_summary.json").read_text(encoding="utf-8"))
        vehicle_rows = _csv_rows(scenario_dir / "vehicle_summary.csv")
        completed = sum(1 for row in vehicle_rows if row["completed"] == "True")
        departed = sum(1 for row in vehicle_rows if row["depart"])

        assert len(vehicle_rows) == summary["generated_vehicle_count"]
        assert completed == summary["arrived_vehicle_count"]
        assert departed == summary["departed_vehicle_count"]


def test_m7_manifest_records_frozen_hashes() -> None:
    _ensure_matrix()
    manifest = json.loads((OUTPUT_DIR / "m7_manifest.json").read_text(encoding="utf-8"))

    assert manifest["git_commit"]["available"] is False
    for key in (
        "sumo_net",
        "movement_map",
        "conflict_matrix",
        "phase_library",
        "hdv_rules_config",
        "icv_gate_config",
    ):
        assert manifest["hashes"][key]["exists"] is True
        assert manifest["hashes"][key]["sha256"]


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_matrix()
    return _csv_rows(OUTPUT_DIR / "scenario_summary.csv")


def _ensure_matrix() -> None:
    if (OUTPUT_DIR / "scenario_summary.csv").exists():
        return
    subprocess.run(
        [sys.executable, "scripts/18_run_rule_baseline_matrix.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
