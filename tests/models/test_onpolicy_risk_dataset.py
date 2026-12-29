from __future__ import annotations

import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/113_build_reservation_onpolicy_risk_dataset.py"
SPEC = importlib.util.spec_from_file_location("onpolicy_risk_dataset_builder", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_online_risk_dataset_excludes_controller_hard_errors() -> None:
    summary = {
        "hard_counters": {
            "unauthorized_stopline_crossing_count": 1,
            "collision_count": 0,
        },
        "sumo_warning_counts": {
            "controlled_emergency_braking_count": 1,
            "background_emergency_braking_count": 2,
        },
    }

    assert MODULE._episode_hard_error_reasons(summary) == (
        "hard_counter:unauthorized_stopline_crossing_count",
        "controlled_emergency_braking",
    )


def test_online_risk_dataset_retains_background_emergency_braking() -> None:
    summary = {
        "hard_counters": {},
        "sumo_warning_counts": {
            "emergency_braking_count": 1,
            "controlled_emergency_braking_count": 0,
            "background_emergency_braking_count": 1,
        },
    }

    assert MODULE._episode_hard_error_reasons(summary) == ()
