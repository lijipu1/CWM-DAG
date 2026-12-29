from __future__ import annotations

from collections.abc import Iterable


LEGACY_JOINT_SEEDS = (7, 13, 21, 42)

# Risk-head v2 replaces the failed seed-42 protocol. Seed 42 is therefore never
# reused for design or selection. Seed 73 remains untouched until the complete
# v2 candidate, calibrator, threshold, and gate protocol have been frozen.
JOINT_RISK_V2_GRADIENT_SEEDS = (7, 13, 17, 29, 37, 53, 61)
JOINT_RISK_V2_DESIGN_SEED = 67
JOINT_RISK_V2_FORMAL_GATE_SEED = 73
JOINT_RISK_V2_PRE_GATE_SEEDS = (
    *JOINT_RISK_V2_GRADIENT_SEEDS,
    JOINT_RISK_V2_DESIGN_SEED,
)

FORBIDDEN_JOINT_SEEDS = frozenset({100})
AUDITED_JOINT_SEEDS = frozenset(
    {
        *LEGACY_JOINT_SEEDS,
        *JOINT_RISK_V2_PRE_GATE_SEEDS,
        JOINT_RISK_V2_FORMAL_GATE_SEED,
    }
)


def validate_audited_joint_seed(seed: int) -> int:
    value = int(seed)
    if value in FORBIDDEN_JOINT_SEEDS or value not in AUDITED_JOINT_SEEDS:
        raise ValueError(f"Forbidden or unregistered Joint seed: {value}.")
    return value


def validate_joint_seed_access(seed: int, *, allowed_seeds: Iterable[int]) -> int:
    value = validate_audited_joint_seed(seed)
    allowed = tuple(int(candidate) for candidate in allowed_seeds)
    if len(set(allowed)) != len(allowed):
        raise ValueError("Joint seed access list contains duplicates.")
    if value not in allowed:
        raise RuntimeError(
            f"Joint seed {value} is outside this run's frozen access contract."
        )
    return value
