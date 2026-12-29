from __future__ import annotations

import numpy as np

from src.control.v39_contract import (
    V39_CONTROL_SEMANTICS,
    V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS,
)
from src.control.v39_dreamer_runtime import (
    v39_action_exploration_scales,
    v39_checkpoint_control_transfer_allowed,
)


def test_v39_residual_exploration_does_not_increase_service_noise() -> None:
    scales = v39_action_exploration_scales(
        maximum_icvs=2,
        fields_per_icv=4,
        decision_standard_deviation=0.08,
        residual_standard_deviation=0.30,
    )

    np.testing.assert_allclose(
        scales,
        np.asarray((0.08, 0.08, 0.30, 0.30) * 2, np.float32),
    )


def test_v39_control_transfer_requires_explicit_compatible_predecessor() -> None:
    predecessor = V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS[0]

    assert v39_checkpoint_control_transfer_allowed(
        V39_CONTROL_SEMANTICS,
        allow_compatible_transfer=False,
    )
    assert not v39_checkpoint_control_transfer_allowed(
        predecessor,
        allow_compatible_transfer=False,
    )
    assert v39_checkpoint_control_transfer_allowed(
        predecessor,
        allow_compatible_transfer=True,
    )
    assert v39_checkpoint_control_transfer_allowed(
        "v77_continuous_route_alignment_learned_residual_coordination_v77",
        allow_compatible_transfer=True,
    )
    assert not v39_checkpoint_control_transfer_allowed(
        "unrelated_contract",
        allow_compatible_transfer=True,
    )
