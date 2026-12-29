from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROBE = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "safety_denial_probe.json"


def test_safety_denial_for_occupied_zone() -> None:
    assert "conflict_zone_occupied" in _case("occupied_zone")["failed_checks"]


def test_safety_denial_for_low_ttc() -> None:
    assert "ttc" in _case("low_ttc")["failed_checks"]


def test_safety_denial_for_low_pet() -> None:
    assert "pet" in _case("low_pet")["failed_checks"]


def test_safety_denial_for_downstream_block() -> None:
    assert "downstream_blocked" in _case("downstream_block")["failed_checks"]


def test_safety_denial_has_motion_mask_zero() -> None:
    data = json.loads(PROBE.read_text(encoding="utf-8"))
    assert data["all_denied"] is True
    assert data["all_motion_mask_zero"] is True
    assert data["all_control_mode_sumo_wait"] is True


def _case(name: str) -> dict:
    data = json.loads(PROBE.read_text(encoding="utf-8"))
    return next(row for row in data["rows"] if row["case"] == name)

