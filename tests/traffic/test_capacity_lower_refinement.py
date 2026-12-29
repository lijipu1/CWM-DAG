import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.traffic.config import load_traffic_config


CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "capacity_lower_refinement.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "capacity_lower_refinement"


def test_total_demand_equals_sum_of_approaches() -> None:
    for scenario in _scenario_rows():
        rows = [
            row
            for row in _demand_by_approach_rows()
            if row["scenario"] == scenario["scenario"]
        ]
        total = sum(float(row["requested_approach_demand_vph"]) for row in rows)
        assert abs(total - float(scenario["requested_demand_vph"])) < 1e-6
        assert len(rows) == 4


def test_depart_lane_is_movement_compatible() -> None:
    rows = _depart_lane_rows()

    assert rows
    assert all(row["movement_compatible"] == "True" for row in rows)
    for row in rows:
        selected = set(row["selected_depart_lanes"].split())
        allowed = set(row["allowed_depart_lanes"].split())
        assert selected <= allowed
    straight_rows = [row for row in rows if row["movement_id"].endswith("_S")]
    assert any(len(row["selected_depart_lanes"].split()) > 1 for row in straight_rows)


def test_pending_grouped_by_approach_matches_total() -> None:
    for scenario in _scenario_rows():
        for timepoint, field in (
            ("measurement_end", "measurement_end_pending"),
            ("cooldown_end", "cooldown_end_pending"),
        ):
            grouped = sum(
                int(row["pending_count"])
                for row in _pending_by_approach_rows()
                if row["scenario"] == scenario["scenario"] and row["timepoint"] == timepoint
            )
            assert grouped == int(scenario[field])


def test_pending_grouped_by_movement_matches_total() -> None:
    for scenario in _scenario_rows():
        for timepoint, field in (
            ("measurement_end", "measurement_end_pending"),
            ("cooldown_end", "cooldown_end_pending"),
        ):
            grouped = sum(
                int(row["pending_count"])
                for row in _pending_by_movement_rows()
                if row["scenario"] == scenario["scenario"] and row["timepoint"] == timepoint
            )
            assert grouped == int(scenario[field])


def test_pending_grouped_by_lane_matches_total() -> None:
    for scenario in _scenario_rows():
        for timepoint, field in (
            ("measurement_end", "measurement_end_pending"),
            ("cooldown_end", "cooldown_end_pending"),
        ):
            grouped = sum(
                int(row["pending_count"])
                for row in _pending_by_lane_rows()
                if row["scenario"] == scenario["scenario"] and row["timepoint"] == timepoint
            )
            assert grouped == int(scenario[field])


def test_seven_demand_levels() -> None:
    assert sorted({int(row["requested_demand_vph"]) for row in _scenario_rows()}) == [
        2800,
        2900,
        3000,
        3100,
        3200,
        3300,
        3350,
    ]


def test_five_seeds_each() -> None:
    rows = _scenario_rows()

    for demand in {row["requested_demand_vph"] for row in rows}:
        seeds = sorted(int(row["seed"]) for row in rows if row["requested_demand_vph"] == demand)
        assert seeds == [7, 13, 21, 42, 100]


def test_thirty_five_unique_output_dirs() -> None:
    rows = _scenario_rows()
    output_dirs = [row["output_dir"] for row in rows]

    assert len(rows) == 35
    assert len(set(output_dirs)) == 35
    assert all((Path(output_dir) / "episode_summary.json").exists() for output_dir in output_dirs)


def test_robust_stable_demand_requires_five_of_five() -> None:
    stats = _stats_rows()
    report = _report()
    expected = max(
        (
            int(row["requested_demand_vph"])
            for row in stats
            if int(row["stable_seed_count"]) == 5
        ),
        default=None,
    )

    assert report["robust_stable_demand"] == expected


def test_throughput_capacity_is_separate_from_request_capacity() -> None:
    report = _report()

    assert isinstance(report["throughput_capacity"], dict)
    assert "estimated_vph" in report["throughput_capacity"]
    if report["robust_stable_demand"] is not None:
        assert report["throughput_capacity"]["estimated_vph"] != report["robust_stable_demand"]


def test_cooldown_sensitivity_preserves_original_results() -> None:
    report = _report()
    base_rows = _scenario_rows()
    sensitivity = _cooldown_sensitivity_rows()

    assert len(base_rows) == 35
    for row in sensitivity:
        assert row["base_cooldown_seconds"] == "300.0"
        assert row["sensitivity_cooldown_seconds"] == "600.0"
        assert "_cooldown600" in row["output_dir"]
        base = next(item for item in base_rows if item["scenario"] == row["scenario"])
        assert int(base["cooldown_end_unfinished"]) == int(row["base_cooldown_end_unfinished"])
    assert report["cooldown_sensitivity"] == _typed_sensitivity_rows()


def test_all_runs_use_libsumo() -> None:
    for row in _scenario_rows():
        assert row["requested_backend"] == "libsumo"
        assert row["actual_backend"] == "libsumo"
        assert row["backend_fallback_used"] == "False"
        assert int(row["teleport_count"]) == 0
        assert int(row["collision_count"]) == 0
        assert int(row["route_error_count"]) == 0
        assert int(row["real_stuck_vehicle_count"]) == 0


def test_lower_capacity_config_valid() -> None:
    config = load_traffic_config(CONFIG_PATH, PROJECT_ROOT)

    assert config.raw["sumo"]["backend"] == "libsumo"
    assert config.raw["sumo"]["allow_subprocess_fallback"] is False
    assert config.raw["traffic"]["penetration_assignment"] == "exact"


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "scenario_results.csv")


def _stats_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "demand_statistics.csv")


def _demand_by_approach_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "demand_by_approach.csv")


def _depart_lane_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "depart_lane_audit.csv")


def _pending_by_approach_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "pending_by_approach.csv")


def _pending_by_movement_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "pending_by_movement.csv")


def _pending_by_lane_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "pending_by_lane.csv")


def _cooldown_sensitivity_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "cooldown_sensitivity.csv")


def _typed_sensitivity_rows() -> list[dict]:
    rows = []
    for row in _cooldown_sensitivity_rows():
        typed = dict(row)
        for key in (
            "requested_demand_vph",
            "seed",
            "base_cooldown_end_pending",
            "base_cooldown_end_active",
            "base_cooldown_end_unfinished",
            "sensitivity_cooldown_end_pending",
            "sensitivity_cooldown_end_active",
            "sensitivity_cooldown_end_unfinished",
        ):
            typed[key] = int(row[key])
        typed["base_cooldown_seconds"] = float(row["base_cooldown_seconds"])
        typed["sensitivity_cooldown_seconds"] = float(row["sensitivity_cooldown_seconds"])
        typed["tail_clearance_resolved"] = row["tail_clearance_resolved"] == "True"
        rows.append(typed)
    return rows


def _report() -> dict:
    _ensure_outputs()
    return json.loads((OUTPUT_DIR / "capacity_report.json").read_text(encoding="utf-8"))


def _ensure_outputs() -> None:
    scenario_path = OUTPUT_DIR / "scenario_results.csv"
    if scenario_path.exists():
        rows = _read_csv(scenario_path)
        if len(rows) == 35 and all(row.get("actual_backend") == "libsumo" for row in rows):
            required = [
                OUTPUT_DIR / "pending_by_approach.csv",
                OUTPUT_DIR / "pending_by_movement.csv",
                OUTPUT_DIR / "pending_by_lane.csv",
                OUTPUT_DIR / "depart_lane_audit.csv",
                OUTPUT_DIR / "capacity_report.json",
            ]
            if all(path.exists() for path in required):
                return
    subprocess.run(
        [
            sys.executable,
            "scripts/11_refine_lower_capacity.py",
            "--config",
            str(CONFIG_PATH),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
