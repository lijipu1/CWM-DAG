from __future__ import annotations

import numpy as np

from src.training.joint_counterfactual_critic_training import (
    JointCounterfactualCriticTrainingConfig,
    _actor_base_index_by_row,
    _critic_gate_checks,
    _group_choice_metrics,
    _regression_target,
)
from src.training.joint_counterfactual_policy_dataset import (
    JointCounterfactualPolicyDatasetConfig,
    _encoded_minimum_pet,
    _group_split,
    _outcome_horizon_seconds,
)

import pytest


def test_independent_seed_split_keeps_blind_seed_out_of_training() -> None:
    records = [
        {"seed": 7, "simulation_time": 1.0},
        {"seed": 37, "simulation_time": 2.0},
        {"seed": 53, "simulation_time": 3.0},
        {"seed": 61, "simulation_time": 4.0},
    ]
    groups = {f"g{index}": [index] for index in range(len(records))}
    config = JointCounterfactualPolicyDatasetConfig(
        validation_seeds=(37, 53),
        blind_test_seeds=(61,),
    )

    split = _group_split(records, groups=groups, config=config)

    assert split == {
        "g0": "train",
        "g1": "validation",
        "g2": "validation",
        "g3": "blind_test",
    }


def test_development_split_allows_validation_seed_without_blind_access() -> None:
    records = [
        {"seed": 7, "simulation_time": 1.0},
        {"seed": 37, "simulation_time": 2.0},
    ]
    groups = {"train": [0], "validation": [1]}
    config = JointCounterfactualPolicyDatasetConfig(validation_seeds=(37,))

    assert _group_split(records, groups=groups, config=config) == {
        "train": "train",
        "validation": "validation",
    }


def test_blind_seed_can_use_temporal_validation_on_development_seeds() -> None:
    records = [
        {"seed": 7, "simulation_time": 1.0},
        {"seed": 7, "simulation_time": 2.0},
        {"seed": 7, "simulation_time": 3.0},
        {"seed": 53, "simulation_time": 1.0},
    ]
    groups = {f"g{index}": [index] for index in range(len(records))}
    config = JointCounterfactualPolicyDatasetConfig(
        validation_group_fraction=0.34,
        blind_test_seeds=(53,),
    )

    assert _group_split(records, groups=groups, config=config) == {
        "g0": "train",
        "g1": "train",
        "g2": "validation",
        "g3": "blind_test",
    }


def test_counterfactual_outcome_horizon_uses_actual_rollout_window() -> None:
    manifest = {
        "scenario_manifests": [
            {
                "safety_outcome_horizon_steps": 50,
                "trajectory_stride_steps": 2,
                "trajectory_step_seconds": 0.4,
            }
        ]
    }

    assert _outcome_horizon_seconds(manifest) == 10.0


def test_no_resolved_geometry_pair_is_safe_pet_censoring_not_missing_data() -> None:
    value, available = _encoded_minimum_pet(
        {
            "minimum_executed_geometry_pet_seconds": None,
            "resolved_executed_geometry_pet_pair_count": 0,
        },
        statutory_minimum_pet_seconds=1.5,
    )

    assert value == 1.5
    assert not available


def test_missing_pet_with_claimed_resolved_pair_is_rejected() -> None:
    with pytest.raises(ValueError, match="lacks an executed geometry PET"):
        _encoded_minimum_pet(
            {
                "minimum_executed_geometry_pet_seconds": None,
                "resolved_executed_geometry_pet_pair_count": 1,
            },
            statutory_minimum_pet_seconds=1.5,
        )


def test_critic_gate_names_the_unseen_approval_split() -> None:
    metrics = {
        "pairwise_accuracy": 0.8,
        "best_safe_top1_accuracy": 0.7,
        "relative_utility_mae": 0.8,
        "safe_count": 10.0,
        "unsafe_count": 0.0,
        "unsafe_auc": float("nan"),
        "unsafe_brier": 0.1,
        "unsafe_top1_selection_rate": 0.0,
        "actor_base_mean_safe_regret_reduction": 0.2,
    }

    checks = _critic_gate_checks(
        metrics,
        config=JointCounterfactualCriticTrainingConfig(),
        hard_errors={"blind_test_row_gradient_access_count": 0},
        prefix="blind_test",
    )

    assert checks["blind_test_pairwise_accuracy"]
    assert checks["blind_test_best_safe_top1_accuracy"]
    assert not checks["blind_test_safety_has_both_classes"]
    assert checks["blind_test_actor_base_regret_reduction"]
    assert checks["hard_errors_zero"]


def test_group_metrics_compare_critic_with_actor_base_on_identical_groups() -> None:
    arrays = {
        "group_id": np.asarray(["g0", "g0", "g1", "g1"]),
        "utility": np.asarray([1.0, 3.0, 4.0, 2.0], np.float32),
        "safe_candidate": np.ones(4, np.int8),
        "is_group_best_safe": np.asarray([0, 1, 1, 0], np.int8),
        "branch_strategy": np.asarray(
            ["actor_base", "alternative", "alternative", "actor_base"]
        ),
    }

    metrics = _group_choice_metrics(
        arrays,
        q_value=np.asarray([0.0, 2.0, 3.0, 0.0], np.float32),
        indices=np.arange(4),
    )

    assert metrics["best_safe_top1_accuracy"] == 1.0
    assert metrics["actor_base_best_safe_top1_accuracy"] == 0.0
    assert metrics["actor_base_mean_safe_regret"] == 2.0
    assert metrics["comparable_model_mean_safe_regret"] == 0.0
    assert metrics["actor_base_mean_safe_regret_reduction"] == 2.0


def test_actor_relative_target_anchors_each_group_at_zero() -> None:
    arrays = {
        "group_id": np.asarray(["g0", "g0", "g1", "g1"]),
        "branch_strategy": np.asarray(
            ["actor_base", "alternative", "alternative", "actor_base"]
        ),
        "utility": np.asarray([2.0, 5.0, 1.0, 4.0], np.float32),
    }

    base = _actor_base_index_by_row(arrays)
    target = _regression_target(
        arrays,
        use_group_relative_utility=False,
        use_actor_relative_utility=True,
    )

    np.testing.assert_array_equal(base, np.asarray([0, 0, 3, 3]))
    np.testing.assert_array_equal(target, np.asarray([0.0, 3.0, -3.0, 0.0]))
