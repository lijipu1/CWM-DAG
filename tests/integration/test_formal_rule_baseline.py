import csv
import json
from math import isclose
from pathlib import Path
import statistics
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_DIR = PROJECT_ROOT / "outputs" / "rule_baseline_formal"
SCENARIO_DIR = FORMAL_DIR / "scenarios"
LEVELS = ("low", "medium", "high")
PENETRATIONS = (0.3, 0.5, 0.8)
SEEDS = (7, 13, 21, 42, 100)
REJECTION_REASONS = {
    "internal_movement_conflict",
    "occupied_conflict_zone",
    "predicted_hdv_conflict",
    "downstream_blocked",
    "minimum_phase_hold",
    "clearance_active",
    "TTC_failed",
    "PET_failed",
    "no_active_request",
    "grant_constraint",
}
HARD_FIELDS = (
    "unauthorized_stopline_crossing_count",
    "wait_vehicle_motion_proxy_call_count",
    "wait_motion_action_leakage_count",
    "invalid_grant_count",
    "expired_grant_enter_count",
    "conflicting_parallel_grant_count",
    "safety_gate_bypass_count",
    "wrong_control_mode_count",
    "hdv_received_icv_grant_count",
    "inside_vehicle_returned_to_wait_count",
    "phase_hold_violation_count",
    "clearance_violation_count",
    "duplicate_active_grant_count",
    "collision_count",
    "teleport_count",
    "deadlock_count",
)


def test_formal_warmup_measurement_cooldown() -> None:
    for summary in _episode_summaries():
        assert summary["warmup_seconds"] == 300
        assert summary["measurement_seconds"] == 900
        assert summary["cooldown_seconds"] == 300
        assert summary["demand_generation_seconds"] == 1200
        assert summary["run_type"] == "formal_rule_baseline"


def test_no_vehicle_generation_during_cooldown() -> None:
    for row in _csv_rows(FORMAL_DIR / "timing_window_audit.csv"):
        assert int(row["cooldown_scheduled"]) == 0


def test_throughput_uses_measurement_window_only() -> None:
    for row in _csv_rows(FORMAL_DIR / "timing_window_audit.csv"):
        expected = int(row["measurement_arrived"]) / 900 * 3600
        scenario = _scenario_row(row["scenario"])
        assert isclose(float(scenario["throughput_vph"]), expected, rel_tol=0, abs_tol=1e-6)
        assert float(row["throughput_denominator_seconds"]) == 900.0


def test_expected_vehicle_count_matches_demand() -> None:
    for row in _scenario_rows():
        assert 0.85 <= float(row["demand_generation_ratio"]) <= 1.15
        assert int(row["actual_vehicle_count"]) > 0


def test_45_formal_scenarios_created() -> None:
    rows = _scenario_rows()
    expected = {
        f"rule_formal_{level}_{int(pen * 100)}_seed{seed}"
        for level in LEVELS
        for pen in PENETRATIONS
        for seed in SEEDS
    }
    assert {row["scenario"] for row in rows} == expected
    assert len(rows) == 45


def test_five_seeds_per_condition() -> None:
    grouped: dict[tuple[str, str], set[str]] = {}
    for row in _scenario_rows():
        grouped.setdefault((row["traffic_level"], row["icv_penetration"]), set()).add(row["seed"])
    assert all(seeds == {str(seed) for seed in SEEDS} for seeds in grouped.values())
    assert len(grouped) == 9


def test_all_output_directories_unique() -> None:
    output_dirs = [row["output_dir"] for row in _scenario_rows()]
    assert len(output_dirs) == len(set(output_dirs)) == 45
    assert all((Path(path) / "episode_summary.json").exists() for path in output_dirs)


def test_candidate_rejection_reasons_complete() -> None:
    rows = _csv_rows(FORMAL_DIR / "candidate_rejection_statistics.csv")
    by_scenario: dict[str, set[str]] = {}
    for row in rows:
        by_scenario.setdefault(row["scenario"], set()).add(row["reason"])
    assert by_scenario
    assert all(reasons == REJECTION_REASONS for reasons in by_scenario.values())


def test_feasible_candidate_histogram_matches_raw_logs() -> None:
    for row in _csv_rows(FORMAL_DIR / "candidate_feasibility_statistics.csv")[:5]:
        phase_rows = _csv_rows(SCENARIO_DIR / row["scenario"] / "phase_decisions.csv")
        histogram: dict[str, int] = {}
        for phase_row in phase_rows:
            feasible = phase_row["feasible_candidate_count"]
            histogram[feasible] = histogram.get(feasible, 0) + 1
        assert json.loads(row["feasible_candidate_histogram"]) == histogram


def test_grant_consumed_only_after_conflict_entry() -> None:
    for scenario in [row["scenario"] for row in _scenario_rows()[:5]]:
        first_inside = {}
        for row in _csv_rows(SCENARIO_DIR / scenario / "vehicle_trajectory.csv"):
            if row["inside_target_junction"] == "True":
                first_inside.setdefault(row["vehicle_id"], float(row["simulation_time"]))
        for grant in _csv_rows(SCENARIO_DIR / scenario / "grant_log.csv"):
            if grant["grant_status"] != "CONSUMED":
                continue
            assert grant["vehicle_id"] in first_inside
            assert float(grant["consumed_time"]) >= first_inside[grant["vehicle_id"]] - 0.2


def test_grant_accounting_identity() -> None:
    for row in _csv_rows(FORMAL_DIR / "grant_statistics.csv"):
        issued = int(row["grant_issued_count"])
        accounted = (
            int(row["grant_consumed_count"])
            + int(row["grant_expired_count"])
            + int(row["grant_revoked_count"])
            + int(row["active_end_grant_count"])
        )
        assert issued == accounted


def test_hdv_following_state_is_observable() -> None:
    dynamics = _csv_rows(FORMAL_DIR / "hdv_dynamics_statistics.csv")
    rules = _csv_rows(FORMAL_DIR / "hdv_rule_statistics.csv")
    assert sum(int(row["following_state_count"]) for row in dynamics) > 0
    assert sum(int(row["rule_follow_count"]) for row in rules) > 0


def test_phase_switch_rate_uses_measurement_time() -> None:
    for row in _csv_rows(FORMAL_DIR / "phase_statistics.csv"):
        expected = int(row["phase_switch_count"]) / 900 * 3600
        assert isclose(float(row["phase_switches_per_hour"]), expected, rel_tol=0, abs_tol=1e-6)


def test_control_mode_duration_matches_trajectory() -> None:
    for row in _csv_rows(FORMAL_DIR / "icv_control_mode_statistics.csv")[:5]:
        control_rows = _csv_rows(SCENARIO_DIR / row["scenario"] / "control_modes.csv")
        measurement_rows = [
            item
            for item in control_rows
            if 300 <= float(item["simulation_time"]) < 1200
        ]
        wait_duration = sum(item["control_mode"] == "SUMO_WAIT" for item in measurement_rows) * 0.2
        enter_duration = sum(item["control_mode"] == "RULE_ENTER" for item in measurement_rows) * 0.2
        assert isclose(float(row["SUMO_WAIT_duration"]), wait_duration, rel_tol=0, abs_tol=1e-6)
        assert isclose(float(row["RULE_ENTER_duration"]), enter_duration, rel_tol=0, abs_tol=1e-6)


def test_all_formal_runs_use_libsumo() -> None:
    for row in _scenario_rows():
        assert row["actual_backend"] == "libsumo"
        assert row["backend_fallback_used"] == "False"
        summary = json.loads((Path(row["output_dir"]) / "episode_summary.json").read_text(encoding="utf-8"))
        assert summary["actual_backend"] == "libsumo"
        assert summary["backend_fallback_used"] is False


def test_all_hard_constraints_zero_or_fail_reported() -> None:
    for row in _csv_rows(FORMAL_DIR / "hard_constraint_summary.csv"):
        assert all(int(row[field]) == 0 for field in HARD_FIELDS)
        assert int(row["hard_error_total"]) == 0


def test_seed_statistics_match_raw_results() -> None:
    scenario_rows = _scenario_rows()
    stats = _csv_rows(FORMAL_DIR / "seed_statistics.csv")
    for stat in stats:
        if stat["metric"] not in {"actual_vehicle_count", "measurement_arrived", "throughput_vph"}:
            continue
        values = [
            float(row[stat["metric"]])
            for row in scenario_rows
            if row["traffic_level"] == stat["traffic_level"]
            and row["icv_penetration"] == stat["icv_penetration"]
        ]
        assert len(values) == 5
        assert isclose(float(stat["mean"]), round(statistics.mean(values), 6), rel_tol=0, abs_tol=1e-6)
        assert float(stat["min"]) == min(values)
        assert float(stat["max"]) == max(values)


def test_smoke_manifest_preserves_m7_outputs() -> None:
    _ensure_formal_outputs()
    manifest = json.loads(
        (PROJECT_ROOT / "outputs" / "rule_baseline_smoke" / "m7_smoke_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["run_type"] == "smoke_test"
    assert manifest["generation_duration_seconds"] == 120
    assert Path(manifest["source_output_dir"]).name == "rule_baseline"


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_formal_outputs()
    return _csv_rows(FORMAL_DIR / "scenario_summary.csv")


def _scenario_row(scenario: str) -> dict[str, str]:
    return next(row for row in _scenario_rows() if row["scenario"] == scenario)


def _episode_summaries() -> list[dict]:
    return [
        json.loads((Path(row["output_dir"]) / "episode_summary.json").read_text(encoding="utf-8"))
        for row in _scenario_rows()
    ]


def _ensure_formal_outputs() -> None:
    summary = FORMAL_DIR / "scenario_summary.csv"
    if summary.exists() and len(_csv_rows(summary)) == 45:
        return
    subprocess.run(
        [sys.executable, "scripts/19_run_formal_rule_baseline.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
