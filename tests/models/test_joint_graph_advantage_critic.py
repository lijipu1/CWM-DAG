from __future__ import annotations

import numpy as np

from src.agents.roadside.joint_graph_advantage_critic import (
    build_joint_graph_advantage_inputs,
    joint_graph_edge_summary_features,
    JointGraphAdvantageBatch,
    JointGraphAdvantageCriticConfig,
    JointGraphAdvantageCriticTrainer,
    JointGraphAdvantageInputs,
)
from src.control.joint_counterfactual_planner_runtime import graph_input_z_statistics
from src.training.joint_graph_advantage_critic_training import (
    _actor_anchored_pairs,
    _confidence_policy_metrics,
    _graph_gate_checks,
    _weighted_graph_training_pairs,
    JointGraphAdvantageTrainingConfig,
)


def _inputs() -> JointGraphAdvantageInputs:
    rng = np.random.default_rng(7)
    count = 6
    base = rng.normal(size=(count, 64, 100)).astype(np.float32)
    candidate = base.copy()
    candidate[1:, 0, -4:] += rng.normal(size=(count - 1, 4)).astype(np.float32)
    mask = np.zeros((count, 64), np.float32)
    mask[:, (0, 1, 32)] = 1.0
    collision = np.zeros((count, 64, 64), np.float32)
    for left, right in ((0, 32), (1, 32)):
        collision[:, left, right] = 1.0
        collision[:, right, left] = 1.0
    request = np.zeros((count, 32), np.float32)
    request[:, :2] = 1.0
    return JointGraphAdvantageInputs(
        base,
        candidate,
        mask,
        collision,
        request,
        rng.normal(size=(count, 80)).astype(np.float32),
        rng.normal(size=(count, 4)).astype(np.float32),
        rng.normal(size=(count, 8)).astype(np.float32),
    )


def _trainer() -> JointGraphAdvantageCriticTrainer:
    return JointGraphAdvantageCriticTrainer(
        JointGraphAdvantageCriticConfig(
            node_input_dimension=100,
            latent_dimension=4,
            node_hidden_dimension=8,
            message_passing_layers=1,
            head_hidden_dimensions=(8,),
            learning_rate=1.0e-3,
        ),
        seed=7,
    )


def _batch() -> JointGraphAdvantageBatch:
    inputs = _inputs()
    target = np.asarray((0.0, 1.0, -0.5, 0.2, -1.0, 0.5), np.float32)
    left = np.asarray((1, 3, 5), np.int32)
    right = np.asarray((2, 4, 2), np.int32)
    preference = np.sign(target[left] - target[right]).astype(np.float32)
    return JointGraphAdvantageBatch(
        *inputs,
        target,
        np.ones(6, np.float32),
        np.ones((6, 2), np.float32),
        left,
        right,
        preference,
        np.ones(3, np.float32),
    )


def test_graph_advantage_actor_identity_is_exactly_zero() -> None:
    output = _trainer().outputs(_inputs())

    assert output["normalized_q1"][0] == 0.0
    assert output["normalized_q2"][0] == 0.0
    assert np.isfinite(output["normalized_q1"]).all()


def test_graph_advantage_critic_updates_and_restores(tmp_path) -> None:
    trainer = _trainer()
    metrics = trainer.update(_batch())
    before = trainer.outputs(_inputs())
    trainer.save_checkpoint(
        tmp_path,
        dependencies={"dataset": "abc"},
        preprocessing={"utility_standard_deviation": 1.0},
    )
    restored = JointGraphAdvantageCriticTrainer.restore(tmp_path)

    assert metrics["gradient_norm"] > 0.0
    assert metrics["update_norm"] > 0.0
    assert np.isfinite(tuple(metrics.values())).all()
    for key, value in before.items():
        np.testing.assert_array_equal(value, restored.outputs(_inputs())[key])


def test_graph_input_builder_matches_actor_anchor_and_runtime_ood_mask() -> None:
    count = 2
    observation = np.zeros((64, 22), np.float32)
    base_condition = np.zeros((64, 27), np.float32)
    candidate_condition = np.repeat(base_condition[None], count, axis=0)
    candidate_condition[1, 0, 20] = 0.5
    mask = np.zeros((count, 64), np.float32)
    mask[:, (0, 32)] = 1.0
    collision = np.zeros((count, 64, 64), np.float32)
    collision[:, 0, 32] = collision[:, 32, 0] = 1.0
    inputs = build_joint_graph_advantage_inputs(
        base_agent_observation=observation,
        base_agent_condition=base_condition,
        candidate_agent_condition=candidate_condition,
        agent_mask=mask,
        collision_pair_mask=collision,
        request_mask=np.ones((count, 32), np.float32),
        candidate_schedule_node=np.zeros((count, 64, 5), np.float32),
        candidate_schedule_context=np.zeros((count, 11), np.float32),
        global_context=np.zeros((count, 80), np.float32),
        latent=np.zeros((count, 6), np.float32),
        guidance=np.zeros((count, 8), np.float32),
        preprocessing={
            "node_mean": np.zeros(100, np.float32),
            "node_scale": np.ones(100, np.float32),
            "latent_mean": np.zeros(6, np.float32),
            "latent_scale": np.ones(6, np.float32),
            "latent_components": np.eye(4, 6, dtype=np.float32),
            "guidance_mean": np.zeros(8, np.float32),
            "guidance_scale": np.ones(8, np.float32),
            "global_mean": np.zeros(80, np.float32),
            "global_scale": np.ones(80, np.float32),
            "standardized_feature_clip": 5.0,
        },
    )
    inputs.base_node[:, 1, :] = 1.0e6
    inputs.candidate_node[:, 1, :] = 1.0e6
    rms, maximum = graph_input_z_statistics(inputs)

    np.testing.assert_array_equal(inputs.base_node[0, 0], inputs.candidate_node[0, 0])
    assert inputs.candidate_node[1, 0, 69] == 0.5
    assert np.isfinite(rms).all()
    assert np.all(maximum <= 1.0)


def test_graph_input_builder_actor_anchors_trajectory_rollout_features() -> None:
    count = 2
    rollout_dimension = 19
    base_rollout = np.ones((64, rollout_dimension), np.float32)
    candidate_rollout = np.repeat(base_rollout[None], count, axis=0)
    candidate_rollout[1, 0, 3] = 2.5
    preprocessing = {
        "node_mean": np.zeros(100 + 2 * rollout_dimension, np.float32),
        "node_scale": np.ones(100 + 2 * rollout_dimension, np.float32),
        "latent_mean": np.zeros(6, np.float32),
        "latent_scale": np.ones(6, np.float32),
        "latent_components": np.eye(4, 6, dtype=np.float32),
        "guidance_mean": np.zeros(8, np.float32),
        "guidance_scale": np.ones(8, np.float32),
        "global_mean": np.zeros(80, np.float32),
        "global_scale": np.ones(80, np.float32),
        "standardized_feature_clip": 5.0,
        "trajectory_rollout_node_dimension": rollout_dimension,
    }

    inputs = build_joint_graph_advantage_inputs(
        base_agent_observation=np.zeros((64, 22), np.float32),
        base_agent_condition=np.zeros((64, 27), np.float32),
        candidate_agent_condition=np.zeros((count, 64, 27), np.float32),
        agent_mask=np.ones((count, 64), np.float32),
        collision_pair_mask=np.zeros((count, 64, 64), np.float32),
        request_mask=np.ones((count, 32), np.float32),
        candidate_schedule_node=np.zeros((count, 64, 5), np.float32),
        candidate_schedule_context=np.zeros((count, 11), np.float32),
        global_context=np.zeros((count, 80), np.float32),
        latent=np.zeros((count, 6), np.float32),
        guidance=np.zeros((count, 8), np.float32),
        preprocessing=preprocessing,
        base_trajectory_rollout_node=base_rollout,
        candidate_trajectory_rollout_node=candidate_rollout,
    )

    np.testing.assert_array_equal(inputs.base_node[..., 100:119], 1.0)
    np.testing.assert_array_equal(inputs.base_node[..., 119:], 0.0)
    np.testing.assert_array_equal(inputs.candidate_node[0], inputs.base_node[0])
    assert inputs.candidate_node[1, 0, 122] == 1.5


def test_graph_edge_summary_preserves_conflict_time_geometry() -> None:
    observation = np.zeros((1, 64, 22), np.float32)
    condition = np.zeros((1, 64, 27), np.float32)
    mask = np.zeros((1, 64), np.float32)
    mask[0, :3] = 1.0
    collision = np.zeros((1, 64, 64), np.float32)
    collision[0, 0, 1] = collision[0, 1, 0] = 1.0
    collision[0, 0, 2] = collision[0, 2, 0] = 1.0
    condition[0, :3, 19] = 1.0
    condition[0, :3, 20] = (0.2, 0.5, 0.1)
    condition[0, :3, 21] = (0.4, 0.7, 0.3)
    schedule = np.zeros((1, 64, 5), np.float32)
    schedule[0, 1, 1] = 1.0

    edge = joint_graph_edge_summary_features(
        agent_observation=observation,
        agent_condition=condition,
        agent_mask=mask,
        collision_pair_mask=collision,
        schedule_node=schedule,
    )

    np.testing.assert_allclose(
        edge[0, 0],
        (2.0 / 63.0, 0.1, 0.2, -0.1, 0.0, 0.5, 0.5, 0.5),
        atol=1.0e-6,
    )
    np.testing.assert_array_equal(edge[0, 3:], 0.0)


def test_confidence_policy_does_not_use_posthoc_safety_label_for_selection() -> None:
    arrays = {
        "group_id": np.asarray(("g", "g")),
        "branch_strategy": np.asarray(("actor_base", "graph_parallel_fair")),
        "utility": np.asarray((0.0, -10.0), np.float32),
        "safe_candidate": np.asarray((1, 0), np.int32),
        "seed": np.asarray((7, 7), np.int32),
    }

    metrics = _confidence_policy_metrics(
        arrays,
        lower_advantage=np.asarray((0.0, 1.0), np.float32),
        indices=np.asarray((0, 1), np.int64),
    )

    assert metrics["confidence_intervention_count"] == 1.0
    assert metrics["confidence_harm_rate"] == 1.0
    assert metrics["confidence_unsafe_selection_rate"] == 1.0


def test_graph_pair_objective_is_actor_anchored_with_auxiliary_alternative_weight() -> (
    None
):
    arrays = {
        "branch_strategy": np.asarray(
            ("actor_base", "graph_parallel_fair", "graph_parallel_throughput")
        )
    }
    pairs = (
        np.asarray((0, 0, 1), np.int32),
        np.asarray((1, 2, 2), np.int32),
        np.ones(3, np.float32),
        np.ones(3, np.float32),
    )

    anchored = _actor_anchored_pairs(arrays, pairs)
    weighted = _weighted_graph_training_pairs(
        arrays,
        pairs,
        alternative_pair_weight=0.25,
    )

    assert anchored[0].tolist() == [0, 0]
    assert weighted[3].tolist() == [1.0, 1.0, 0.25]


def test_graph_gate_requires_active_safe_actor_improvement() -> None:
    metrics = {
        "pairwise_accuracy": 0.8,
        "actor_anchored_pairwise_accuracy": 0.8,
        "confidence_intervention_rate": 0.1,
        "confidence_mean_utility_delta_vs_actor": 0.2,
        "confidence_harm_rate": 0.0,
        "confidence_unsafe_selection_rate": 0.0,
        "confidence_minimum_seed_total_utility_delta": 0.2,
        "unsafe_top1_selection_rate": 0.0,
    }

    checks = _graph_gate_checks(
        metrics,
        config=JointGraphAdvantageTrainingConfig(),
        prefix="blind_test",
    )

    assert all(checks.values())
    metrics["confidence_unsafe_selection_rate"] = 0.01
    assert not all(
        _graph_gate_checks(
            metrics,
            config=JointGraphAdvantageTrainingConfig(),
            prefix="blind_test",
        ).values()
    )
