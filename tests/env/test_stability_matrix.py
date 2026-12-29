import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.traffic_calibration import compute_queue_metrics


STABILITY_DIR = PROJECT_ROOT / "outputs" / "stability_matrix"
CALIBRATION_CONFIG = PROJECT_ROOT / "configs" / "experiments" / "demand_sweep.yaml"


def test_actual_penetration_matches_target() -> None:
    rows = _scenario_rows()

    for row in rows:
        summary = _episode_summary(row)
        expected_icv = round(summary["vehicle_count"] * float(row["target_icv_penetration"]))
        assert summary["penetration_assignment"] == "exact"
        assert summary["icv_count"] == expected_icv
        assert abs(
            float(row["actual_icv_penetration"]) - float(row["target_icv_penetration"])
        ) <= 1.0 / max(summary["vehicle_count"], 1)


def test_no_backend_fallback_in_matrix() -> None:
    rows = _backend_rows()

    assert len(rows) == 9
    assert all(row["requested_backend"] == "libsumo" for row in rows)
    assert all(row["actual_backend"] == "libsumo" for row in rows)
    assert all(row["backend_fallback_used"] == "False" for row in rows)


def test_no_cross_scenario_registry_pollution() -> None:
    _scenario_rows()
    state = json.loads((STABILITY_DIR / "cross_scenario_state.json").read_text(encoding="utf-8"))

    assert len(state["clean_state_before_each_scenario"]) == 9
    for row in state["clean_state_before_each_scenario"]:
        assert row["departed"] == 0
        assert row["arrived"] == 0
        assert row["teleported"] == 0
        assert row["collided"] == 0
        assert row["trajectory_rows"] == 0
        assert row["global_rows"] == 0
        assert row["registry_vehicle_count"] > 0


def test_summary_counts_match_vehicle_logs() -> None:
    rows = _scenario_rows()

    for row in rows:
        summary = _episode_summary(row)
        vehicle_rows = _read_csv(Path(row["output_dir"]) / "vehicle_summary.csv")
        assert summary["vehicle_count"] == len(vehicle_rows)
        assert summary["departed_count"] == len(vehicle_rows)
        assert summary["arrived_count"] == sum(vehicle["completed"] == "True" for vehicle in vehicle_rows)
        assert summary["stuck_count"] == sum(vehicle["stuck"] == "True" for vehicle in vehicle_rows)
        assert summary["teleport_count"] == sum(vehicle["teleport"] == "True" for vehicle in vehicle_rows)
        assert summary["collision_count"] == sum(vehicle["collision"] == "True" for vehicle in vehicle_rows)


def test_queue_metrics_match_global_state() -> None:
    rows = _scenario_rows()

    for row in rows:
        global_rows = _read_csv(Path(row["output_dir"]) / "global_state.csv")
        metrics = compute_queue_metrics(global_rows, warmup_seconds=300)
        assert float(row["average_queue_length"]) == metrics["average_queue_length"]
        assert int(row["maximum_queue_length"]) == metrics["maximum_queue_length"]
        assert int(row["end_queue_length"]) == metrics["end_queue_length"]
        assert float(row["queue_growth_slope"]) == metrics["queue_growth_slope"]


def _scenario_rows() -> list[dict[str, str]]:
    _ensure_stability_outputs()
    return _read_csv(STABILITY_DIR / "scenario_summary.csv")


def _backend_rows() -> list[dict[str, str]]:
    _ensure_stability_outputs()
    return _read_csv(STABILITY_DIR / "backend_validation.csv")


def _episode_summary(row: dict[str, str]) -> dict:
    return json.loads((Path(row["output_dir"]) / "episode_summary.json").read_text(encoding="utf-8"))


def _ensure_stability_outputs() -> None:
    summary_path = STABILITY_DIR / "scenario_summary.csv"
    if summary_path.exists():
        rows = _read_csv(summary_path)
        if len(rows) == 9 and all(row.get("actual_backend") == "libsumo" for row in rows):
            return
    subprocess.run(
        [
            sys.executable,
            "scripts/07_calibrate_traffic_levels.py",
            "--config",
            str(CALIBRATION_CONFIG),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/08_run_stability_matrix.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
