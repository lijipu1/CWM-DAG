from __future__ import annotations

import pytest

from src.traffic.joint_seed_contract import (
    JOINT_RISK_V2_FORMAL_GATE_SEED,
    JOINT_RISK_V2_PRE_GATE_SEEDS,
    validate_audited_joint_seed,
    validate_joint_seed_access,
)


def test_risk_v2_pre_gate_contract_excludes_formal_seed() -> None:
    assert JOINT_RISK_V2_FORMAL_GATE_SEED not in JOINT_RISK_V2_PRE_GATE_SEEDS
    assert validate_audited_joint_seed(JOINT_RISK_V2_FORMAL_GATE_SEED) == 73
    with pytest.raises(RuntimeError, match="outside"):
        validate_joint_seed_access(
            JOINT_RISK_V2_FORMAL_GATE_SEED,
            allowed_seeds=JOINT_RISK_V2_PRE_GATE_SEEDS,
        )


@pytest.mark.parametrize("seed", [0, 22, 100])
def test_unregistered_or_forbidden_joint_seed_is_rejected(seed: int) -> None:
    with pytest.raises(ValueError, match="Forbidden or unregistered"):
        validate_audited_joint_seed(seed)
