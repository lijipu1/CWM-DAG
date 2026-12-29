import csv
import json
from pathlib import Path
import subprocess
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "capacity_final_refinement.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "capacity_final_refinement"
ORIGINAL_OUTPUTS = [
    PROJECT_ROOT / "outputs" / "traffic_calibration" / "demand_sweep.csv",
    PROJECT_ROOT / "outputs" / "traffic_calibration_extended" / "scenario_results.csv",
    PROJECT_ROOT / "outputs" / "capacity_refinement" / "scenario_results.csv",
    PROJECT_ROOT / "outputs" / "capacity_lower_refinement" / "scenario_results.csv",
]


def test_final_five_demand_levels() -> None:
    assert sorted({int(row["requested_demand_vph"]) for row in _scenario_rows()}) == [
        3360,
        3370,
        3380,
        3390,
        3400,
    ]


def test_final_five_seeds_each() -> None:
    rows = _scenario_rows()
    for demand in {row["requested_demand_vph"] for row in rows}:
        seeds = sorted(int(row["seed"]) for row in rows if row["requested_demand_vph"] == demand)
        assert seeds == [7, 13, 21, 42, 100]


def test_twenty_five_unique_final_outputs() -> None:
    rows = _scenario_rows()
    output_dirs = [row["output_dir"] for row in rows]

    assert len(rows) == 25
    assert len(set(output_dirs)) == 25
    assert all((Path(output_dir) / "episode_summary.json").exists() for output_dir in output_dirs)


def test_final_capacity_uses_all_available_results() -> None:
    report = _report()
    all_rows = _all_rows()

    assert {
        "initial_sweep",
        "extended_sweep",
        "capacity_refinement",
        "capacity_lower_refinement",
        "capacity_final_refinement",
    } <= set(report["all_capacity_sources"])
    assert {3360, 3370, 3380, 3390, 3400} <= {
        int(row["requested_demand_vph"]) for row in all_rows
    }
    assert min(int(row["requested_demand_vph"]) for row in all_rows) <= 400
    assert max(int(row["requested_demand_vph"]) for row in all_rows) >= 4000


def test_robust_demand_requires_five_of_five() -> None:
    report = _report()
    all_rows = _all_rows()
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in all_rows:
        grouped.setdefault(int(row["requested_demand_vph"]), []).append(row)
    expected = max(
        (
            demand
            for demand, rows in grouped.items()
            if len(rows) >= 5 and sum(row["stable"] == "True" for row in rows) == len(rows)
        ),
        default=None,
    )

    assert report["robust_stable_demand"] == expected


def test_recommended_high_below_robust_capacity() -> None:
    report = _report()
    recommended = report["recommended_main_demands"]

    assert recommended["high"] < report["robust_stable_demand"]


def test_recommended_levels_are_ordered() -> None:
    rec = _report()["recommended_main_demands"]

    assert rec["low"] < rec["medium"] < rec["high"]


def test_recommended_levels_are_rounded() -> None:
    for value in _report()["recommended_main_demands"].values():
        assert value % 100 == 0


def test_final_configs_match_capacity_report() -> None:
    report = _report()
    rec = report["recommended_main_demands"]
    for level in ("low", "medium", "high"):
        path = PROJECT_ROOT / "configs" / "experiments" / f"traffic_{level}.yaml"
        assert path.exists()
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert int(config["target_vehicles_per_hour"]) == int(rec[level])
        assert config["icv_penetration"] == 0.5
        assert config["seed"] == 7
        assert config["traffic"]["penetration_assignment"] == "exact"
        assert config["sumo"]["backend"] == "libsumo"
        assert config["sumo"]["allow_subprocess_fallback"] is False


def test_all_final_runs_use_libsumo() -> None:
    for row in _scenario_rows():
        assert row["requested_backend"] == "libsumo"
        assert row["actual_backend"] == "libsumo"
        assert row["backend_fallback_used"] == "False"
        assert int(row["route_error_count"]) == 0
        assert int(row["collision_count"]) == 0
        assert int(row["real_stuck_vehicle_count"]) == 0
        if int(row["teleport_count"]) > 0:
            assert row["stable"] == "False"


def test_no_original_capacity_results_overwritten() -> None:
    mtimes_before = {path: path.stat().st_mtime_ns for path in ORIGINAL_OUTPUTS if path.exists()}
    _ensure_outputs()
    mtimes_after = {path: path.stat().st_mtime_ns for path in ORIGINAL_OUTPUTS if path.exists()}

    assert mtimes_before == mtimes_after


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "scenario_results.csv")


def _all_rows() -> list[dict[str, str]]:
    _ensure_outputs()
    return _read_csv(OUTPUT_DIR / "all_capacity_results.csv")


def _report() -> dict:
    _ensure_outputs()
    return json.loads((OUTPUT_DIR / "final_capacity_report.json").read_text(encoding="utf-8"))


def _ensure_outputs() -> None:
    scenario_path = OUTPUT_DIR / "scenario_results.csv"
    if scenario_path.exists():
        rows = _read_csv(scenario_path)
        if len(rows) == 25 and all(row.get("actual_backend") == "libsumo" for row in rows):
            required = [
                OUTPUT_DIR / "demand_statistics.csv",
                OUTPUT_DIR / "final_capacity_report.json",
                OUTPUT_DIR / "all_capacity_results.csv",
            ]
            if all(path.exists() for path in required):
                return
    subprocess.run(
        [
            sys.executable,
            "scripts/12_finalize_capacity.py",
            "--config",
            str(CONFIG_PATH),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
