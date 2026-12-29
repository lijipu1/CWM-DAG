from __future__ import annotations

from types import SimpleNamespace

import src.control.joint_counterfactual_planner_runtime as planner_runtime
from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    VehiclePassageIntent,
)
from src.control.joint_counterfactual_planner_runtime import (
    JointCounterfactualPlannerIntentProvider,
    JointCounterfactualPlannerConfig,
    JointPlanningCandidate,
    committed_joint_action,
    confidence_bounded_q_statistics,
    generate_joint_counterfactual_candidates,
)

import numpy as np


def _intent(vehicle_id: str, arrival: float) -> VehiclePassageIntent:
    return VehiclePassageIntent(
        vehicle_id=vehicle_id,
        priority=0.5,
        desired_arrival_time=arrival,
        target_crossing_speed=8.0,
        flexibility=0.5,
    )


def test_confidence_bounded_q_rejects_overlapping_candidate() -> None:
    lower, upper, improvement, eligible = confidence_bounded_q_statistics(
        np.asarray([-1.10, -0.95], np.float32),
        np.asarray([-0.90, -1.02], np.float32),
    )

    assert np.allclose(lower, [-1.10, -1.02])
    assert np.allclose(upper, [-0.90, -0.95])
    assert np.allclose(improvement, [-0.20, -0.12])
    assert eligible.tolist() == [True, False]


def test_confidence_bounded_q_accepts_candidate_above_base_upper_bound() -> None:
    _lower, _upper, improvement, eligible = confidence_bounded_q_statistics(
        np.asarray([-1.10, -0.60, -0.75], np.float32),
        np.asarray([-0.90, -0.70, -0.65], np.float32),
        minimum_improvement=0.1,
    )

    assert np.allclose(improvement, [-0.20, 0.20, 0.15])
    assert eligible.tolist() == [True, True, True]


def test_candidate_planner_changes_only_selected_conflict_pair() -> None:
    base = JointCoordinationAction(
        simulation_time=10.0,
        intents=(_intent("a", 12.0), _intent("b", 12.2), _intent("c", 11.0)),
        source="actor",
    )
    requests = (
        SimpleNamespace(vehicle_id="a", movement_id="N_S"),
        SimpleNamespace(vehicle_id="b", movement_id="E_S"),
        SimpleNamespace(vehicle_id="c", movement_id="N_R"),
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    candidates = generate_joint_counterfactual_candidates(
        base_action=base,
        context=context,
        movements_conflict=lambda left, right: {left, right} == {"N_S", "E_S"},
        config=JointCounterfactualPlannerConfig(maximum_conflict_pairs=1),
    )

    assert candidates[0].strategy == "base_actor"
    assert {item.strategy for item in candidates[1:]} == {
        "boundary_minimum_pet",
        "boundary_intermediate_buffer",
        "boundary_extra_buffer",
        "boundary_reverse_minimum_pet",
        "boundary_reverse_extra_buffer",
    }
    for candidate in candidates[1:]:
        by_id = {intent.vehicle_id: intent for intent in candidate.action.intents}
        assert by_id["c"] == base.intents[2]
        assert candidate.conflict_pair_ids in (("a", "b"), ("b", "a"))


def test_nonconflicting_icvs_are_not_serialized_into_candidates() -> None:
    base = JointCoordinationAction(
        simulation_time=0.0,
        intents=(_intent("a", 2.0), _intent("b", 2.1)),
        source="actor",
    )
    context = JointCoordinationContext(
        simulation_time=0.0,
        requests=(
            SimpleNamespace(vehicle_id="a", movement_id="N_R"),
            SimpleNamespace(vehicle_id="b", movement_id="S_R"),
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    candidates = generate_joint_counterfactual_candidates(
        base_action=base,
        context=context,
        movements_conflict=lambda _left, _right: False,
    )

    assert len(candidates) == 1
    assert candidates[0].action.intents == base.intents


def test_event_candidates_only_reorder_pairs_containing_new_request() -> None:
    base = JointCoordinationAction(
        simulation_time=10.0,
        intents=(_intent("old_a", 12.0), _intent("old_b", 12.1), _intent("new", 12.2)),
        source="actor",
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=tuple(
            SimpleNamespace(vehicle_id=vehicle_id, movement_id="N_S")
            for vehicle_id in ("old_a", "old_b", "new")
        ),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    candidates = generate_joint_counterfactual_candidates(
        base_action=base,
        context=context,
        movements_conflict=lambda _left, _right: True,
        required_pair_vehicle_ids=frozenset({"new"}),
    )

    assert len(candidates) > 1
    assert all("new" in candidate.conflict_pair_ids for candidate in candidates[1:])


def test_committed_action_holds_projected_pair_and_leaves_other_actor_intent() -> None:
    base = JointCoordinationAction(
        simulation_time=10.2,
        intents=(_intent("a", 12.4), _intent("b", 13.0), _intent("c", 11.5)),
        source="actor",
    )
    committed = {
        "a": VehiclePassageIntent(
            vehicle_id="a",
            priority=1.0,
            desired_arrival_time=12.0,
            target_crossing_speed=9.0,
            flexibility=1.0,
        ),
        "b": VehiclePassageIntent(
            vehicle_id="b",
            priority=0.99,
            desired_arrival_time=13.2,
            target_crossing_speed=9.0,
            flexibility=1.0,
        ),
    }

    action = committed_joint_action(
        base_action=base,
        committed_intents=committed,
        simulation_time=10.2,
        strategy="boundary_minimum_pet",
        projection_step_seconds=0.1,
    )

    assert action is not None
    by_id = {intent.vehicle_id: intent for intent in action.intents}
    assert by_id["a"].desired_arrival_time == 12.0
    assert by_id["b"].desired_arrival_time == 13.2
    assert by_id["c"] == base.intents[2]
    assert "/counterfactual_planner_commitment/" in action.source


def test_committed_action_releases_after_all_pair_slots_are_stale() -> None:
    base = JointCoordinationAction(
        simulation_time=14.0,
        intents=(_intent("a", 14.5), _intent("b", 15.0)),
        source="actor",
    )

    action = committed_joint_action(
        base_action=base,
        committed_intents={"a": _intent("a", 12.0), "b": _intent("b", 13.0)},
        simulation_time=14.0,
        strategy="boundary_minimum_pet",
        projection_step_seconds=0.1,
    )

    assert action is None


def test_accepted_protected_action_starts_commitment_from_executed_timing() -> None:
    class _ModelProvider:
        config = SimpleNamespace(projection_step_seconds=0.1)

        def record_executed(self, *_args, **_kwargs) -> None:
            return None

    provider = JointCounterfactualPlannerIntentProvider.__new__(
        JointCounterfactualPlannerIntentProvider
    )
    provider.model_provider = _ModelProvider()
    provider.config = JointCounterfactualPlannerConfig(commitment_horizon_seconds=10.0)
    provider._active_commitment = None
    provider._pending_candidate = JointPlanningCandidate(
        strategy="boundary_minimum_pet",
        action=JointCoordinationAction(
            simulation_time=10.0,
            intents=(_intent("a", 12.0), _intent("b", 13.0)),
            source="actor/counterfactual_planner/boundary_minimum_pet",
        ),
        conflict_pair_ids=("a", "b"),
    )
    provider._pending_projected_plan = SimpleNamespace(passages=())
    provider.commitment_started_count = 0
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=(),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    executed = JointCoordinationAction(
        simulation_time=10.0,
        intents=(_intent("a", 12.4), _intent("b", 13.6)),
        source="dreamerv3_rs_joint_protected_timing_teacher_speed",
    )

    provider.record_executed(context, executed)

    assert provider.commitment_started_count == 1
    assert provider._active_commitment is not None
    assert provider._active_commitment.started_at == 10.0
    assert provider._active_commitment.expires_at == 20.0
    assert (
        provider._active_commitment.intents_by_vehicle_id["a"].desired_arrival_time
        == 12.4
    )


def test_runtime_trajectory_rollout_is_conditioned_on_each_candidate_plan(
    monkeypatch,
) -> None:
    class _Predictor:
        trainer = SimpleNamespace(
            config=SimpleNamespace(
                condition_dimension=132,
                maximum_agents=64,
                agent_condition_dimension=27,
            )
        )

        @staticmethod
        def predict(condition, agent_mask, agent_condition):
            assert condition.shape == (2, 132)
            assert agent_mask.shape == (2, 64)
            assert agent_condition.shape == (2, 64, 27)
            prediction = np.zeros((2, 25, 64, 4), np.float32)
            prediction[:, :, 0, 0] = condition[:, -1, None]
            prediction[:, :, 0, 2] = 0.5
            return prediction

    provider = JointCounterfactualPlannerIntentProvider.__new__(
        JointCounterfactualPlannerIntentProvider
    )
    provider.trajectory_mean_predictor = _Predictor()
    provider.risk_scene_builder = SimpleNamespace(planning_horizon_seconds=12.0)
    provider.critic = SimpleNamespace(
        preprocessing={"trajectory_rollout_node_dimension": 19}
    )
    action = JointCoordinationAction(0.0, (_intent("a", 2.0),), "actor")
    feasible = [
        (JointPlanningCandidate("base_actor", action), SimpleNamespace(marker=0.0)),
        (JointPlanningCandidate("graph_wave", action), SimpleNamespace(marker=1.0)),
    ]
    states = np.zeros((64, 27), np.float32)
    masks = np.zeros(64, np.float32)
    masks[0] = 1.0
    scenes = [
        SimpleNamespace(agent_state=states.copy(), agent_mask=masks.copy())
        for _ in feasible
    ]
    monkeypatch.setattr(
        planner_runtime,
        "projected_joint_action",
        lambda candidate_action, _plan: candidate_action,
    )
    monkeypatch.setattr(
        planner_runtime,
        "encode_joint_plan_embedding",
        lambda plan, _action, *, dimension, planning_horizon_seconds: np.full(
            dimension,
            plan.marker,
            np.float32,
        ),
    )

    rollout = provider._trajectory_rollout_features(
        actor_inputs={"latent": np.zeros(4, np.float32)},
        feasible=feasible,
        risk_scenes=scenes,
    )

    assert rollout is not None
    assert rollout.shape == (2, 64, 19)
    np.testing.assert_array_equal(rollout[0, 0, 0:15:3], 0.0)
    np.testing.assert_array_equal(rollout[1, 0, 0:15:3], 1.0)
