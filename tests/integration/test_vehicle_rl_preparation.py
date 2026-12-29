from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
M8A_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation"


def test_emergency_braking_events_preserved() -> None:
    audit = json.loads((M8A_DIR / "emergency_braking_audit.json").read_text(encoding="utf-8"))
    assert audit["event_count"] == 6
    assert audit["events_preserved"] is True
    rows = list(csv.DictReader((M8A_DIR / "emergency_braking_events.csv").open(newline="", encoding="utf-8")))
    assert len(rows) == 6


def test_all_m8a_runs_use_libsumo() -> None:
    manifest = json.loads((M8A_DIR / "m8a_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((M8A_DIR / "replay" / "replay_summary.json").read_text(encoding="utf-8"))
    assert manifest["libsumo"]["importable"] is True
    assert summary["actual_backend"] == "libsumo"
    assert summary["backend_fallback_used"] is False


def test_all_m8a_hard_errors_zero() -> None:
    summary = json.loads((M8A_DIR / "replay" / "replay_summary.json").read_text(encoding="utf-8"))
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
