import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import (
    aggregate_extended_statistics,
    compute_queue_metrics,
    diagnose_extended_capacity,
    queue_length_at,
)


CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "demand_sweep_extended.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "traffic_calibration_extended"


def test_measurement_and_cooldown_metrics_separated() -> None:
    rows = _scenario_rows()

    for row in rows:
        assert "vehicles_remaining_at_measurement_end" in row
        assert "vehicles_remaining_after_cooldown" in row
        assert "end_queue_length_at_measurement_end" in row
        assert "end_queue_length_after_cooldown" in row
        assert int(row["vehicles_remaining_at_measurement_end"]) >= 0
        assert int(row["vehicles_remaining_after_cooldown"]) >= 0


def test_throughput_demand_ratio_computed() -> None:
    rows = _scenario_rows()

    for row in rows:
        expected = float(row["throughput_vph"]) / float(row["requested_demand_vph"])
        assert abs(float(row["throughput_demand_ratio"]) - expected) < 1e-6


def test_remaining_vehicle_count_matches_logs() -> None:
    rows = _scenario_rows()

    for row in rows:
        vehicles = _read_csv(Path(row["output_dir"]) / "vehicle_summary.csv")
        departed_by_measurement = sum(float(v["depart"] or 0) <= 1200 for v in vehicles)
        arrived_by_measurement = sum(
            v["arrival"] not in ("", None) and float(v["arrival"]) <= 1200
            for v in vehicles
        )
        arrived_after_cooldown = sum(v["completed"] == "True" for v in vehicles)
        assert int(row["vehicles_remaining_at_measurement_end"]) == (
            departed_by_measurement - arrived_by_measurement
        )
        assert int(row["vehicles_remaining_after_cooldown"]) == (
            len(vehicles) - arrived_after_cooldown
        )


def test_multi_seed_statistics_correct() -> None:
    rows = _scenario_rows()
    stats = aggregate_extended_statistics([_typed(row) for row in rows])
    csv_stats = _stats_rows()

    assert len(stats) == len(csv_stats) == 11
    for expected, actual in zip(stats, csv_stats, strict=True):
        assert expected["requested_demand_vph"] == int(actual["requested_demand_vph"])
        assert expected["seed_count"] == int(actual["seed_count"])
        for key in (
            "throughput_vph_mean",
            "throughput_vph_std",
            "vehicles_remaining_at_measurement_end_mean",
            "end_queue_length_at_measurement_end_mean",
        ):
            assert abs(float(expected[key]) - float(actual[key])) < 1e-6


def test_capacity_not_reported_without_saturation() -> None:
    synthetic_stats = [
        {
            "requested_demand_vph": demand,
            "throughput_vph_mean": demand * 0.98,
            "throughput_demand_ratio_mean": 0.98,
            "vehicles_remaining_at_measurement_end_mean": 0,
            "end_queue_length_at_measurement_end_mean": 0,
            "queue_growth_slope_mean": 0,
            "average_delay_mean": 2.0,
            "average_waiting_time_mean": 0.1,
            "completion_ratio_mean": 1.0,
        }
        for demand in (2000, 2200, 2400, 2600)
    ]
    synthetic_rows = [
        {
            "requested_demand_vph": row["requested_demand_vph"],
            "route_error_count": 0,
            "teleport_count": 0,
            "collision_count": 0,
            "stuck_vehicle_count": 0,
        }
        for row in synthetic_stats
    ]

    diagnosis = diagnose_extended_capacity(
        synthetic_stats,
        scenario_rows=synthetic_rows,
        max_configured_demand=2600,
    )

    assert diagnosis["capacity_estimated"] is False
    assert diagnosis["capacity_interval_identified"] is False
    assert diagnosis["capacity_interval_vph"] is None


def test_third_sweep_suggested_when_unsaturated() -> None:
    diagnosis = _diagnosis()

    if not diagnosis["capacity_interval_identified"]:
        assert diagnosis["capacity_estimated"] is False
        assert diagnosis["third_round_recommended_demands_vph"] == [4400, 4800, 5200, 5600, 6000]


def test_every_extended_scenario_uses_libsumo() -> None:
    rows = _scenario_rows()

    assert len(rows) == 33
    for row in rows:
        assert row["requested_backend"] == "libsumo"
        assert row["actual_backend"] == "libsumo"
        assert row["backend_fallback_used"] == "False"
        assert row["penetration_assignment"] == "exact"
        assert float(row["target_icv_penetration"]) == 0.5


def test_no_cross_scenario_output_overwrite() -> None:
    rows = _scenario_rows()
    output_dirs = [row["output_dir"] for row in rows]

    assert len(output_dirs) == 33
    assert len(set(output_dirs)) == 33
    for output_dir in output_dirs:
        assert (Path(output_dir) / "episode_summary.json").exists()


def test_measurement_end_queue_matches_global_state() -> None:
    rows = _scenario_rows()

    for row in rows:
        global_rows = _read_csv(Path(row["output_dir"]) / "global_state.csv")
        assert int(row["end_queue_length_at_measurement_end"]) == queue_length_at(global_rows, 1200)
        assert int(row["end_queue_length_after_cooldown"]) == queue_length_at(global_rows, 1500)
        metrics = compute_queue_metrics(global_rows, warmup_seconds=300)
        assert float(row["queue_growth_slope"]) == metrics["queue_growth_slope"]


def test_seed_aggregation_matches_raw_results() -> None:
    rows = [_typed(row) for row in _scenario_rows()]
    stats = _stats_rows()
    for demand in sorted({row["requested_demand_vph"] for row in rows}):
        demand_rows = [row for row in rows if row["requested_demand_vph"] == demand]
        stat = next(row for row in stats if int(row["requested_demand_vph"]) == demand)
        mean_ratio = sum(row["throughput_demand_ratio"] for row in demand_rows) / len(demand_rows)
        max_remaining = max(row["vehicles_remaining_at_measurement_end"] for row in demand_rows)
        assert abs(float(stat["throughput_demand_ratio_mean"]) - mean_ratio) < 1e-6
        assert int(float(stat["vehicles_remaining_at_measurement_end_max"])) == max_remaining


def _ensure_outputs() -> None:
    scenario_path = OUTPUT_DIR / "scenario_results.csv"
    diagnosis_path = OUTPUT_DIR / "capacity_diagnosis.json"
    if scenario_path.exists() and diagnosis_path.exists():
        rows = _read_csv(scenario_path)
        if len(rows) == 33 and all(row.get("actual_backend") == "libsumo" for row in rows):
            return
    subprocess.run(
        [
            sys.executable,
            "scripts/09_run_extended_demand_sweep.py",
            "--config",
            str(CONFIG_PATH),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "scenario_results.csv")


def _stats_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "demand_seed_statistics.csv")


def _diagnosis() -> dict:
    _ensure_outputs()
    return json.loads((OUTPUT_DIR / "capacity_diagnosis.json").read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _typed(row: dict[str, str]) -> dict:
    typed = dict(row)
    for key, value in row.items():
        if key in {"scenario", "requested_backend", "actual_backend", "penetration_assignment", "output_dir"}:
            continue
        if value in ("True", "False"):
            typed[key] = value == "True"
        else:
            try:
                number = float(value)
            except ValueError:
                continue
            typed[key] = int(number) if number.is_integer() else number
    return typed
