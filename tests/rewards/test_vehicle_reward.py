from __future__ import annotations

from math import isclose

from src.rewards.vehicle_reward import VehicleRewardCalculator, VehicleRewardConfig


def test_reward_components_sum_to_total() -> None:
    reward = VehicleRewardCalculator().compute(
        current={"lane_position": "10", "lane_id": "a", "acceleration": "0", "inside_target_junction": "False"},
        next_state={"lane_position": "12", "lane_id": "a", "acceleration": "0", "inside_target_junction": "False"},
        tactical_action="ENTER",
        motion_action="KEEP",
        safety_allowed=True,
    )
    assert isclose(sum(reward.components.values()), reward.total_reward, rel_tol=0, abs_tol=1e-9)


def test_reasonable_wait_not_heavily_penalized() -> None:
    reward = VehicleRewardCalculator().compute(
        current={"lane_position": "10", "lane_id": "a", "acceleration": "0", "inside_target_junction": "False"},
        next_state={"lane_position": "10", "lane_id": "a", "acceleration": "0", "inside_target_junction": "False"},
        tactical_action="WAIT",
        motion_action=None,
        safety_allowed=False,
        downstream_blocked=False,
    )
    assert reward.components["unnecessary_wait_penalty"] == 0.0
    assert reward.components["safe_enter_reward"] > 0.0
    assert reward.total_reward > -1.0


def test_progress_uses_longitudinal_speed_ratio_when_available() -> None:
    reward = VehicleRewardCalculator().compute(
        current={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        next_state={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        tactical_action="ENTER",
        motion_action="KEEP",
        safety_allowed=True,
        longitudinal_speed=5.0,
        maximum_speed=10.0,
    )
    assert reward.components["progress_reward"] == 0.5


def test_authorized_wait_penalty_grows_after_threshold() -> None:
    calculator = VehicleRewardCalculator()
    short = calculator.compute(
        current={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        next_state={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        tactical_action="WAIT",
        motion_action=None,
        safety_allowed=True,
        authorized=True,
        authorized_wait_frames=1,
    )
    long = calculator.compute(
        current={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        next_state={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        tactical_action="WAIT",
        motion_action=None,
        safety_allowed=True,
        authorized=True,
        authorized_wait_frames=45,
    )
    assert long.components["unnecessary_wait_penalty"] < short.components[
        "unnecessary_wait_penalty"
    ]


def test_curriculum_profile_strongly_penalizes_unnecessary_authorized_wait() -> None:
    calculator = VehicleRewardCalculator(
        VehicleRewardConfig.for_curriculum_stage(2)
    )
    reward = calculator.compute(
        current={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        next_state={"lane_position": "10", "lane_id": "a", "acceleration": "0"},
        tactical_action="WAIT",
        motion_action=None,
        safety_allowed=True,
        authorized=True,
        authorized_wait_frames=30,
    )

    assert reward.components["unnecessary_wait_penalty"] <= -4.5


def test_vehicle_reward_penalizes_native_counterfactual_regression() -> None:
    calculator = VehicleRewardCalculator(
        VehicleRewardConfig.for_curriculum_stage(5)
    )
    reward = calculator.compute(
        current={
            "lane_position": 10.0,
            "lane_id": "a",
            "acceleration": 0.0,
            "waiting_time": 1.0,
        },
        next_state={
            "lane_position": 10.5,
            "lane_id": "a",
            "acceleration": 0.0,
            "waiting_time": 2.0,
        },
        tactical_action="WAIT",
        motion_action=None,
        safety_allowed=True,
        native_counterfactual_progress=2.0,
        native_counterfactual_wait_seconds=1.0,
        reservation_delay_seconds=2.0,
    )

    assert reward.components["unnecessary_wait_penalty"] <= -20.0
