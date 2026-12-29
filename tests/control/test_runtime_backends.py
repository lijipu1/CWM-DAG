from __future__ import annotations

import numpy as np
import pytest

from src.control.runtime_backends import _vehicle_action
from src.control.safety_gate import SafetyGate, SafetyGateConfig
from src.env.safety_checker import HierarchicalSafetyChecker
from src.models.dreamerv3_rs import DreamerV3RoadsideAgent


class _Generator:
    pass


class _Risk:
    checkpoint_id = "risk"
    control_approved = True


class _ShadowPolicy:
    checkpoint_id = "actor"
    control_approved = False
    shadow_approved = True


def test_runtime_safety_config_inherits_predictive_release_contract() -> None:
    config = SafetyGateConfig.from_rule_config(
        {
            "safety": {
                "minimum_leader_gap": 6.0,
                "minimum_ttc": 1.5,
                "minimum_pet": 1.5,
                "maximum_acceleration": 3.0,
                "maximum_deceleration": -6.0,
            },
            "integration": {
                "sumo_native_longitudinal_safety": True,
                "predictive_conflict_zone_release": True,
            },
        }
    )

    assert config.delegate_leader_gap_to_sumo
    assert config.occupancy_requires_predicted_overlap


def test_vehicle_wait_action_matches_world_model_13d_contract() -> None:
    action = _vehicle_action(
        tactical="WAIT",
        motion="",
        control_mode="SUMO_WAIT",
        safety_allowed=False,
    )
    assert action.shape == (13,)
    assert np.array_equal(action[:2], [1.0, 0.0])
    assert not action[2:10].any()
    assert np.array_equal(action[10:12], [1.0, 0.0])
    assert action[12] == 0.0


def test_dreamer_enter_is_encoded_as_trained_rule_enter_mode() -> None:
    action = _vehicle_action(
        tactical="ENTER",
        motion="DECELERATE",
        control_mode="DREAMER_ENTER",
        safety_allowed=True,
    )
    assert np.array_equal(action[:2], [0.0, 1.0])
    assert np.array_equal(action[2:6], [0.0, 0.0, 1.0, 0.0])
    assert action[6:10].all()
    assert np.array_equal(action[10:12], [0.0, 1.0])
    assert action[12] == 1.0


def test_shadow_eligible_roadside_actor_requires_explicit_shadow_scope() -> None:
    checker = HierarchicalSafetyChecker(SafetyGate())
    with pytest.raises(ValueError, match="not approved"):
        DreamerV3RoadsideAgent(
            phase_generator=_Generator(),
            safety_checker=checker,
            risk_backend=_Risk(),
            policy=_ShadowPolicy(),
        )
    agent = DreamerV3RoadsideAgent(
        phase_generator=_Generator(),
        safety_checker=checker,
        risk_backend=_Risk(),
        policy=_ShadowPolicy(),
        allow_shadow_checkpoint=True,
    )
    assert agent.policy.shadow_approved
