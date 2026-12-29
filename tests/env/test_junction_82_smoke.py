import csv
import json
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "network_validation" / "junction_82_smoke_summary.json"
CSV_PATH = PROJECT_ROOT / "outputs" / "network_validation" / "junction_82_smoke_vehicles.csv"


def test_smoke_all_vehicles_complete() -> None:
    summary = _load_summary()

    assert summary["vehicle_count"] == 12
    assert summary["completed_count"] == 12
    assert summary["all_completed"]
    assert len(_load_rows()) == 12
    assert all(row["completed"] == "True" for row in _load_rows())


def test_no_route_error() -> None:
    summary = _load_summary()

    assert summary["route_error_count"] == 0
    assert all(row["route_error"] == "False" for row in _load_rows())


def test_no_teleport() -> None:
    summary = _load_summary()

    assert summary["teleport_count"] == 0
    assert all(row["teleport"] == "False" for row in _load_rows())


def test_no_wrong_turn() -> None:
    summary = _load_summary()

    assert summary["wrong_turn_count"] == 0
    assert all(row["wrong_turn"] == "False" for row in _load_rows())
    assert all(":82_" in row["traversed_edges"] for row in _load_rows())


def test_no_stuck() -> None:
    summary = _load_summary()

    assert summary["stuck_count"] == 0
    assert all(row["stuck"] == "False" for row in _load_rows())


def _load_summary() -> dict:
    _ensure_smoke_outputs()
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _load_rows() -> list[dict[str, str]]:
    _ensure_smoke_outputs()
    with CSV_PATH.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _ensure_smoke_outputs() -> None:
    if SUMMARY_PATH.exists() and CSV_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        if (
            summary.get("vehicle_count") == 12
            and summary.get("route_error_count") == 0
            and summary.get("teleport_count") == 0
            and summary.get("wrong_turn_count") == 0
            and summary.get("stuck_count") == 0
        ):
            return
    subprocess.run(
        [sys.executable, "scripts/04_smoke_test_movements.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
