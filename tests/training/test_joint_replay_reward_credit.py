from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.agents.roadside.joint_replay import (
    JointReplayConfig,
    JointReplayRecorder,
    _agent_reward_components,
    _integrated_no_stop_speed_loss_seconds,
    _terminal_safety_penalty,
)
from src.rewards.rs_reward import (
    JOINT_RS_COMPONENTS,
    JointRoadsideRewardCalculator,
    JointRoadsideRewardConfig,
)


def test_no_stop_speed_loss_penalizes_sustained_creeping_not_only_deceleration() -> (
    None
):
    states = {
        "creeping": SimpleNamespace(speed=2.0, inside_target_junction=False),
        "inside": SimpleNamespace(speed=2.0, inside_target_junction=True),
    }

    loss = _integrated_no_stop_speed_loss_seconds(
        target_states=states,
        no_stop_vehicle_ids=frozenset({"creeping", "inside"}),
        transition_seconds=0.2,
        speed_normalizer=10.0,
    )

    assert np.isclose(loss, 0.16)


def test_execution_events_are_assigned_to_the_active_pending_action() -> None:
    recorder = object.__new__(JointReplayRecorder)
    recorder.pending = SimpleNamespace(
        grant_revocation_count=0,
        native_fallback_count=0,
        tracking_safety_rejection_count=0,
    )
    recorder.last_execution_event_counters = {
        "grant_revocation_count": 1,
        "native_fallback_count": 2,
        "tracking_safety_rejection_count": 3,
    }
    recorder.assigned_execution_event_counts = {
        key: 0 for key in recorder.last_execution_event_counters
    }
    recorder.unattributed_execution_event_counts = {
        key: 0 for key in recorder.last_execution_event_counters
    }

    recorder.record_execution_events(
        cumulative_grant_revocation_count=2,
        cumulative_native_fallback_count=4,
        cumulative_tracking_safety_rejection_count=6,
    )

    assert recorder.pending.grant_revocation_count == 1
    assert recorder.pending.native_fallback_count == 2
    assert recorder.pending.tracking_safety_rejection_count == 3
    assert recorder.assigned_execution_event_counts == {
        "grant_revocation_count": 1,
        "native_fallback_count": 2,
        "tracking_safety_rejection_count": 3,
    }


def test_agent_reward_separates_each_icv_efficiency_but_shares_safety() -> None:
    config = JointRoadsideRewardConfig.default()
    components = _agent_reward_components(
        slot_vehicle_ids=np.asarray(["icv_a", "icv_b", ""]),
        action_mask=np.asarray([1.0, 1.0, 0.0], np.float32),
        target_states={
            "icv_a": SimpleNamespace(waiting_time=2.0),
            "icv_b": SimpleNamespace(waiting_time=5.0),
        },
        newly_passed_vehicle_ids=frozenset({"icv_a"}),
        scheduled_arrival_delay_by_vehicle={"icv_a": 1.0, "icv_b": 2.0},
        speed_loss_by_vehicle={"icv_a": 0.5},
        unnecessary_stop_vehicle_ids={"icv_b"},
        shared_safety_reward=-20.0,
        shared_coordination_reward_without_stops=-1.0,
        reward_config=config,
    )

    np.testing.assert_allclose(components[:, 0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        components[:2, 1],
        [
            -np.log1p(2.0) - 1.5 - 2.0 * 0.5,
            -np.log1p(5.0) - 1.5 * 2.0,
        ],
    )
    np.testing.assert_allclose(components[:, 2], [-20.0, -20.0, 0.0])
    np.testing.assert_allclose(components[:, 3], [-1.0, -3.0, 0.0])


def test_deferred_completion_is_credited_to_latest_causal_icv_action() -> None:
    recorder = object.__new__(JointReplayRecorder)
    recorder.agent_completion_credit_count = 0
    recorder.deferred_agent_completion_credit_count = 0
    recorder.rows = [
        {
            "source_icv_slot_ids": np.asarray(["icv_a", ""]),
            "joint_action_mask": np.asarray([1.0, 0.0], np.float32),
            "agent_reward": np.zeros(2, np.float32),
            "agent_reward_components": np.zeros(
                (2, len(JOINT_RS_COMPONENTS)), np.float32
            ),
            "effective_reward_weights": np.asarray([5.0, 1.0, 1.0, 1.0], np.float32),
        }
    ]

    recorder._credit_deferred_agent_completions(
        frozenset({"icv_a", "hdv_b"}), already_credited_vehicle_ids=set()
    )

    assert recorder.rows[0]["agent_reward_components"][0, 0] == 1.0
    assert recorder.rows[0]["agent_reward"][0] == 5.0
    assert recorder.agent_completion_credit_count == 1
    assert recorder.deferred_agent_completion_credit_count == 1


def test_post_episode_icv_critical_conflict_receives_safety_penalty() -> None:
    config = JointRoadsideRewardConfig.default()

    penalty = _terminal_safety_penalty(
        "surrogate_safety_critical_icv_conflict",
        config=config,
        collision_already_recorded=False,
    )

    assert penalty == -config.predicted_collision_penalty


def test_post_episode_conflict_is_credited_to_latest_causal_icv_action() -> None:
    config = JointRoadsideRewardConfig.default()
    recorder = object.__new__(JointReplayRecorder)
    recorder.pending = None
    recorder.previous_collision_count = 0
    recorder.reward_calculator = JointRoadsideRewardCalculator(config)
    recorder.replay_config = JointReplayConfig(
        seed=42,
        scenario_id="credit_test",
        icv_penetration=0.1,
        target_vehicles_per_hour=1000.0,
        traffic_level="test",
    )
    recorder.dropped_unclosed_action_count = 0
    recorder.terminal_collision_penalty_count = 0
    recorder.terminal_failure_penalty_count = 0
    recorder.terminal_safety_failure_penalty_count = 0
    recorder.post_episode_safety_credit_event_count = 0
    recorder.post_episode_safety_credit_row_count = 0
    recorder.post_episode_safety_credit_unattributed_event_count = 0
    recorder.terminal_failure_code = None

    def row(simulation_time: float, vehicle_id: str) -> dict[str, object]:
        return {
            "simulation_time": simulation_time,
            "source_icv_slot_ids": np.asarray([vehicle_id, ""], dtype="<U32"),
            "joint_action_mask": np.asarray([1.0, 0.0], np.float32),
            "reward_components": np.zeros(len(JOINT_RS_COMPONENTS), np.float32),
            "effective_reward_weights": np.ones(len(JOINT_RS_COMPONENTS), np.float32),
            "reward": 0.0,
            "agent_reward": np.zeros(2, np.float32),
            "agent_reward_components": np.zeros(
                (2, len(JOINT_RS_COMPONENTS)), np.float32
            ),
            "continuation": 1.0,
            "is_terminal": False,
        }

    recorder.rows = [
        row(1.0, "icv_1"),
        row(2.0, "icv_1"),
        row(10.0, "icv_2"),
    ]
    recorder.finalize(
        terminal_failure_code="surrogate_safety_critical_icv_conflict",
        post_episode_safety_events=(
            {
                "classification": "control_relevant",
                "measure_time": 5.0,
                "icv_ids": ["icv_1"],
            },
        ),
    )

    safety_index = JOINT_RS_COMPONENTS.index("safety")
    assert recorder.rows[0]["reward_components"][safety_index] == 0.0
    assert (
        recorder.rows[1]["reward_components"][safety_index]
        == -config.predicted_collision_penalty
    )
    assert recorder.rows[2]["reward_components"][safety_index] == 0.0
    assert (
        recorder.rows[1]["agent_reward_components"][0, safety_index]
        == -config.predicted_collision_penalty
    )
    assert recorder.rows[1]["agent_reward"][0] == -config.predicted_collision_penalty
    assert recorder.rows[2]["is_terminal"] is True
    assert recorder.post_episode_safety_credit_event_count == 1
    assert recorder.post_episode_safety_credit_row_count == 1
    assert recorder.post_episode_safety_credit_unattributed_event_count == 0


def test_post_episode_conflict_is_credited_without_terminal_failure() -> None:
    config = JointRoadsideRewardConfig.default()
    recorder = object.__new__(JointReplayRecorder)
    recorder.pending = None
    recorder.previous_collision_count = 0
    recorder.reward_calculator = JointRoadsideRewardCalculator(config)
    recorder.replay_config = JointReplayConfig(
        seed=42,
        scenario_id="nonterminal_credit_test",
        icv_penetration=0.1,
        target_vehicles_per_hour=1000.0,
        traffic_level="test",
    )
    recorder.dropped_unclosed_action_count = 0
    recorder.terminal_collision_penalty_count = 0
    recorder.terminal_failure_penalty_count = 0
    recorder.terminal_safety_failure_penalty_count = 0
    recorder.post_episode_safety_credit_event_count = 0
    recorder.post_episode_safety_credit_row_count = 0
    recorder.post_episode_safety_credit_unattributed_event_count = 0
    recorder.terminal_failure_code = None
    recorder.rows = [
        {
            "simulation_time": 2.0,
            "source_icv_slot_ids": np.asarray(["icv_1", ""], dtype="<U32"),
            "joint_action_mask": np.asarray([1.0, 0.0], np.float32),
            "reward_components": np.zeros(len(JOINT_RS_COMPONENTS), np.float32),
            "effective_reward_weights": np.ones(
                len(JOINT_RS_COMPONENTS), np.float32
            ),
            "reward": 0.0,
            "agent_reward": np.zeros(2, np.float32),
            "agent_reward_components": np.zeros(
                (2, len(JOINT_RS_COMPONENTS)), np.float32
            ),
            "continuation": 1.0,
            "is_terminal": False,
        }
    ]

    recorder.finalize(
        post_episode_safety_events=(
            {
                "classification": "control_relevant",
                "measure_time": 2.5,
                "icv_ids": ["icv_1"],
            },
        )
    )

    safety_index = JOINT_RS_COMPONENTS.index("safety")
    assert recorder.rows[0]["reward_components"][safety_index] == (
        -config.predicted_collision_penalty
    )
    assert recorder.post_episode_safety_credit_event_count == 1
    assert recorder.terminal_failure_penalty_count == 0
