import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import (
    compute_approach_queue_metrics,
    compute_window_counts,
    derive_capacity_region_from_stability_rates,
    vehicle_accounting_at,
)
from src.traffic.config import load_traffic_config


CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "capacity_refinement.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "capacity_refinement"


def test_vehicle_accounting_identity() -> None:
    for row in _scenario_rows():
        measurement = _accounting(row, 1200)
        cooldown = _accounting(row, 1500)
        assert (
            int(row["measurement_end_pending"])
            + int(row["measurement_end_active"])
            + measurement["arrived_vehicle_count"]
            == measurement["scheduled_vehicle_count"]
        )
        assert (
            int(row["cooldown_end_pending"])
            + int(row["cooldown_end_active"])
            + cooldown["arrived_vehicle_count"]
            == cooldown["scheduled_vehicle_count"]
        )


def test_pending_and_active_are_separated() -> None:
    rows = _scenario_rows()

    assert all(int(row["measurement_end_pending"]) >= 0 for row in rows)
    assert all(int(row["measurement_end_active"]) >= 0 for row in rows)
    assert any(
        int(row["measurement_end_pending"]) != int(row["measurement_end_unfinished"])
        or int(row["measurement_end_active"]) != int(row["measurement_end_unfinished"])
        for row in rows
    )


def test_unfinished_is_not_automatically_stuck() -> None:
    rows = _scenario_rows()

    assert all(int(row["real_stuck_vehicle_count"]) <= int(row["cooldown_end_unfinished"]) for row in rows)
    assert any(
        int(row["cooldown_end_unfinished"]) > int(row["real_stuck_vehicle_count"])
        for row in rows
    )


def test_stuck_requires_duration_threshold() -> None:
    report = _report()

    definition = report["queue_metric_definition"]
    assert definition["stuck_speed_threshold_mps"] == 0.1
    assert definition["stuck_duration_threshold_seconds"] == 60.0


def test_measurement_window_counts() -> None:
    for row in _scenario_rows():
        vehicles = _read_csv(Path(row["output_dir"]) / "vehicle_summary.csv")
        counts = compute_window_counts(
            vehicles,
            warmup_end=300,
            measurement_end=1200,
            cooldown_end=1500,
        )
        assert int(row["generated_during_measurement"]) == counts["generated_during_measurement"]
        assert int(row["departed_during_measurement"]) == counts["departed_during_measurement"]
        assert int(row["arrived_during_measurement"]) == counts["arrived_during_measurement"]


def test_cooldown_window_counts() -> None:
    for row in _scenario_rows():
        vehicles = _read_csv(Path(row["output_dir"]) / "vehicle_summary.csv")
        counts = compute_window_counts(
            vehicles,
            warmup_end=300,
            measurement_end=1200,
            cooldown_end=1500,
        )
        assert int(row["generated_during_cooldown"]) == counts["generated_during_cooldown"]
        assert int(row["departed_during_cooldown"]) == counts["departed_during_cooldown"]
        assert int(row["arrived_during_cooldown"]) == counts["arrived_during_cooldown"]


def test_effective_departure_demand() -> None:
    for row in _scenario_rows():
        expected = int(row["departed_during_measurement"]) / (900 / 3600)
        assert abs(float(row["effective_departure_demand_vph"]) - expected) < 1e-6


def test_net_accumulation() -> None:
    for row in _scenario_rows():
        expected = int(row["departed_during_measurement"]) - int(row["arrived_during_measurement"])
        assert int(row["net_accumulation"]) == expected


def test_queue_only_uses_target_incoming_lanes() -> None:
    for row in _scenario_rows():
        global_rows = _read_csv(Path(row["output_dir"]) / "global_state.csv")
        metrics = compute_approach_queue_metrics(global_rows, start_time=300, end_time=1200)
        queue_sum = sum(int(metrics[approach]["maximum_queue_length"]) for approach in "ESWN")
        assert int(row["maximum_queue_length"]) == queue_sum
    details = _queue_detail_rows()
    assert {row["approach"] for row in details} == {"E", "S", "W", "N"}
    assert {row["timepoint"] for row in details} == {"measurement_end", "cooldown_end"}


def test_five_capacity_levels() -> None:
    rows = _scenario_rows()

    assert sorted({int(row["requested_demand_vph"]) for row in rows}) == [
        3400,
        3450,
        3500,
        3550,
        3600,
    ]


def test_five_seeds_per_level() -> None:
    rows = _scenario_rows()

    for demand in {row["requested_demand_vph"] for row in rows}:
        seeds = sorted(int(row["seed"]) for row in rows if row["requested_demand_vph"] == demand)
        assert seeds == [7, 13, 21, 42, 100]


def test_twenty_five_unique_output_dirs() -> None:
    rows = _scenario_rows()
    output_dirs = [row["output_dir"] for row in rows]

    assert len(rows) == 25
    assert len(set(output_dirs)) == 25
    assert all((Path(output_dir) / "episode_summary.json").exists() for output_dir in output_dirs)


def test_stability_requires_no_pending_or_active() -> None:
    for row in _scenario_rows():
        stable = row["stable"] == "True"
        if stable:
            assert int(row["cooldown_end_pending"]) == 0
            assert int(row["cooldown_end_active"]) == 0
            assert row["actual_backend"] == "libsumo"
            assert row["backend_fallback_used"] == "False"
            assert int(row["teleport_count"]) == 0


def test_robust_capacity_not_fabricated() -> None:
    stats = _stats_rows()
    report = _report()
    expected = max(
        (
            int(row["requested_demand_vph"])
            for row in stats
            if float(row["stability_rate"]) == 1.0
        ),
        default=None,
    )

    assert report["robust_stable_demand"] == expected


def test_capacity_region_derived_from_stability_rates() -> None:
    synthetic = [
        {"requested_demand_vph": 3400, "stability_rate": 1.0},
        {"requested_demand_vph": 3450, "stability_rate": 1.0},
        {"requested_demand_vph": 3500, "stability_rate": 0.6},
        {"requested_demand_vph": 3550, "stability_rate": 0.0},
    ]

    assert derive_capacity_region_from_stability_rates(synthetic) == [3450, 3550]
    assert _report()["estimated_capacity_region"] == derive_capacity_region_from_stability_rates(
        _typed_stats_rows()
    )


def test_all_capacity_runs_use_libsumo() -> None:
    for row in _scenario_rows():
        assert row["requested_backend"] == "libsumo"
        assert row["actual_backend"] == "libsumo"
        assert row["backend_fallback_used"] == "False"
        assert int(row["route_error_count"]) == 0
        assert int(row["collision_count"]) == 0


def _accounting(row: dict[str, str], simulation_time: float) -> dict[str, int]:
    vehicles = _read_csv(Path(row["output_dir"]) / "vehicle_summary.csv")
    return vehicle_accounting_at(vehicles, simulation_time)


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "scenario_results.csv")


def _stats_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "demand_statistics.csv")


def _typed_stats_rows() -> list[dict]:
    rows = []
    for row in _stats_rows():
        typed = dict(row)
        typed["requested_demand_vph"] = int(row["requested_demand_vph"])
        typed["stability_rate"] = float(row["stability_rate"])
        rows.append(typed)
    return rows


def _queue_detail_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "approach_queue_details.csv")


def _report() -> dict:
    _ensure_outputs()
    return json.loads((OUTPUT_DIR / "capacity_final_report.json").read_text(encoding="utf-8"))


def _ensure_outputs() -> None:
    scenario_path = OUTPUT_DIR / "scenario_results.csv"
    if scenario_path.exists():
        rows = _read_csv(scenario_path)
        if len(rows) == 25 and all(row.get("actual_backend") == "libsumo" for row in rows):
            first = rows[0]
            required = {
                "measurement_end_pending",
                "measurement_end_active",
                "cooldown_end_pending",
                "cooldown_end_active",
                "real_stuck_vehicle_count",
                "effective_departure_demand_vph",
            }
            if required <= set(first):
                return
    subprocess.run(
        [
            sys.executable,
            "scripts/10_refine_capacity.py",
            "--config",
            str(CONFIG_PATH),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_capacity_refinement_config_valid() -> None:
    config = load_traffic_config(CONFIG_PATH, PROJECT_ROOT)

    assert config.raw["sumo"]["backend"] == "libsumo"
    assert config.raw["sumo"]["allow_subprocess_fallback"] is False
    assert config.raw["traffic"]["penetration_assignment"] == "exact"
