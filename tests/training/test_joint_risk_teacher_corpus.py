from __future__ import annotations

from src.traffic.joint_seed_contract import (
    JOINT_RISK_V2_DESIGN_SEED,
    JOINT_RISK_V2_GRADIENT_SEEDS,
)


def test_risk_v2_gradient_and_design_seed_roles_are_disjoint() -> None:
    assert JOINT_RISK_V2_DESIGN_SEED == 67
    assert JOINT_RISK_V2_DESIGN_SEED not in JOINT_RISK_V2_GRADIENT_SEEDS
    assert JOINT_RISK_V2_GRADIENT_SEEDS == (7, 13, 17, 29, 37, 53, 61)
