from __future__ import annotations

from src.rewards.rs_reward import (
    JointRoadsideRewardCalculator,
    JointRoadsideRewardConfig,
    RoadsideRewardCalculator,
    RoadsideRewardConfig,
)


def test_roadside_reward_has_expected_signs() -> None:
    reward = RoadsideRewardCalculator().compute(
        completed_vehicle_count=2,
        waiting_times=(0.0, 9.0),
        maximum_predicted_collision_probability=0.1,
        phase_changed=True,
    )
    assert reward.raw["throughput"] == 2.0
    assert reward.raw["delay"] < 0.0
    assert reward.raw["safety"] < 0.0
    assert reward.raw["smooth_phase"] < 0.0


def test_roadside_reward_applies_only_bounded_registered_vlm_multipliers() -> None:
    reward = RoadsideRewardCalculator().compute(
        completed_vehicle_count=1,
        waiting_times=(),
        maximum_predicted_collision_probability=0.0,
        phase_changed=False,
        reward_multipliers={"throughput": 1.2},
    )
    assert reward.effective_weights["throughput"] == 1.2
    assert reward.total == 1.2


def test_curriculum_roadside_profile_penalizes_switching_and_safety() -> None:
    config = RoadsideRewardConfig.for_curriculum_stage(
        2, training_preset={"safety_weight_multiplier": 1.2}
    )

    assert config.weights["throughput"] == 5.0
    assert config.weights["smooth_phase"] == 2.0
    assert config.weights["safety"] == 12.0


def test_paired_roadside_reward_penalizes_regression_against_native() -> None:
    reward = RoadsideRewardCalculator().compute(
        completed_vehicle_count=1,
        baseline_completed_vehicle_count=2,
        waiting_times=(4.0,),
        baseline_waiting_times=(1.0,),
        maximum_individual_wait_regression_seconds=3.0,
        maximum_predicted_collision_probability=0.0,
        critical_conflict_count=2,
        baseline_critical_conflict_count=1,
        phase_changed=False,
    )

    assert reward.raw["throughput"] == -1.0
    assert reward.raw["delay"] < 0.0
    assert reward.raw["safety"] < 0.0


def test_joint_reward_replaces_phase_switch_with_trajectory_stability() -> None:
    calculator = JointRoadsideRewardCalculator(JointRoadsideRewardConfig.default())

    reward = calculator.compute(
        completed_vehicle_count=2,
        waiting_times=(0.0, 2.0),
        maximum_predicted_collision_probability=0.1,
        target_retime_seconds=0.4,
        unnecessary_stop_count=1,
        reward_multipliers={"coordination_stability": 1.2},
    )

    assert set(reward.raw) == {
        "throughput",
        "delay",
        "safety",
        "coordination_stability",
    }
    assert reward.raw["throughput"] == 2.0
    assert reward.raw["coordination_stability"] < 0.0
    assert reward.effective_weights["coordination_stability"] == 0.6


def test_joint_reward_strongly_penalizes_observed_collision() -> None:
    reward = JointRoadsideRewardCalculator().compute(
        completed_vehicle_count=0,
        waiting_times=(),
        maximum_predicted_collision_probability=0.0,
        observed_collision_count=1,
    )

    assert reward.raw["safety"] == -100.0


def test_joint_reward_penalizes_scheduled_delay_and_free_flow_speed_loss() -> None:
    reward = JointRoadsideRewardCalculator().compute(
        completed_vehicle_count=0,
        waiting_times=(),
        maximum_predicted_collision_probability=0.0,
        scheduled_arrival_delay_seconds=2.0,
        speed_reduction_mps=2.0,
        avoidable_speed_loss_seconds=0.5,
    )

    assert reward.raw["delay"] == -4.5


def test_joint_reward_assigns_execution_failures_to_safety_and_stability() -> None:
    reward = JointRoadsideRewardCalculator().compute(
        completed_vehicle_count=0,
        waiting_times=(),
        maximum_predicted_collision_probability=0.0,
        grant_revocation_count=1,
        native_fallback_count=1,
        tracking_safety_rejection_count=1,
    )

    assert reward.raw["safety"] == -5.0
    assert reward.raw["coordination_stability"] == -7.0


def test_joint_reward_supports_full_ten_stage_online_curriculum() -> None:
    config = JointRoadsideRewardConfig.for_curriculum_stage(10)

    assert config.weights["throughput"] == 6.0
    assert config.weights["safety"] == 30.0
