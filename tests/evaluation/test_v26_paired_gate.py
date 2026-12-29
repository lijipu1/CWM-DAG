from __future__ import annotations

import pytest

from src.evaluation.v26_paired_gate import projection_intervention_rate


def test_projection_intervention_rate_uses_active_intents() -> None:
    assert projection_intervention_rate(
        {
            "joint_planned_vehicle_steps": 176,
            "joint_projection_hold_vehicle_steps": 35,
        }
    ) == pytest.approx(35.0 / 211.0)


def test_projection_intervention_rate_handles_no_active_intents() -> None:
    assert projection_intervention_rate({}) == 0.0

    with pytest.raises(ValueError, match="finite and non-negative"):
        projection_intervention_rate(
            {"joint_planned_vehicle_steps": -1}
        )
