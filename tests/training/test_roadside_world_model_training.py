from pathlib import Path

import numpy as np
import pytest

from src.agents.roadside.world_model_training import (
    _action_conditioning_migration_candidate_admissible,
    _causal_boundary_positions,
    _causal_priority_samples,
    _causal_option_heads_candidate_admissible,
    _causal_option_resume_checkpoint_approved,
    _causal_option_transfer_baseline_admissible,
    _causal_countertrend_positions,
    _aggregate_validation_metrics,
    _active_reward_calibration_acceptable,
    _active_reward_mae_within_bound,
    _active_action_positions,
    _inverse_frequency_cost_field_weights,
    _online_adaptation_review_improved,
    _model_parameter_transfer_allowed,
    _non_reward_parameter_hash,
    _optimizer_objective_changed,
    _online_replay_transfer_allowed,
    _replay_validation_split,
    _reward_base_parameter_hash,
    _reward_semantics_migration_candidate_admissible,
    _online_adaptation_candidate_admissible,
    _option_advantage_contract,
    _option_environment_contract_changed,
    _option_return_contract,
    _option_target_contract_changed,
    _resume_config_compatible,
    _safety_event_row_mask,
    _safety_priority_event_calibration_noninferior,
    _safety_priority_positions,
    _sample_dual_priority_training_positions,
    _sample_focal_priority_training_positions,
    _sample_quadruple_priority_training_positions,
    _sample_triple_priority_training_positions,
    _sample_training_positions,
    _save_checkpoint,
    _stratified_validation_positions,
    _unique_safety_validation_samples,
    _validation_candidate_preferred_for_actor,
    _validation_selection_weights,
    _validation_selection_score,
    _write_csv,
    _world_model_bootstrap_is_untrained,
    action_conditioned_cost_weight_norm,
    action_conditioned_reward_weight_norm,
    actor_imagination_holdout_recertification_admissible,
    actor_imagination_transfer_baseline_admissible,
    formal_world_model_review_checks,
    mask_world_model_parameter_updates,
    migrate_action_conditioned_cost_head,
    migrate_action_conditioned_reward_head,
    migrate_cost_hurdle_heads,
    migrate_option_cost_head,
    migrate_option_advantage_head,
    migrate_option_reward_head,
    reset_reward_head_for_semantics,
)
from src.agents.roadside.v26_replay import (
    V26_EXECUTION_DYNAMICS_CONTRACT,
    V26_REPLAY_SCHEMA,
)
from src.agents.roadside.v39_replay import (
    V39_MODEL_REWARD_SEMANTICS,
    V39_OPTION_ADVANTAGE_SEMANTICS,
    V39_OPTION_RETURN_DISCOUNT,
    V39_OPTION_RETURN_HORIZON_STEPS,
    V39_OPTION_RETURN_SEMANTICS,
    V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS,
    V39_REPLAY_SCHEMA,
)
from src.agents.roadside.world_model import (
    balanced_positive_cost_loss,
    hurdle_cost_prediction,
    positive_only_cost_loss,
    roadside_safety_event_rows,
)
from src.control.v39_contract import V39_CONTROL_SEMANTICS


def test_optimizer_objective_change_invalidates_adam_moments() -> None:
    baseline = {
        "model_learning_rate": 8.0e-5,
        "active_reward_loss_weight": 5.0,
        "safety_event_reward_loss_weight": 8.0,
        "positive_cost_loss_weight": 8.0,
        "active_cost_loss_weight": 25.0,
        "option_advantage_loss_weight": 5.0,
        "option_advantage_causal_focus_loss_weight": 1.0,
    }

    assert not _optimizer_objective_changed(baseline, dict(baseline))
    for key, value in (
        ("model_learning_rate", 3.0e-5),
        ("safety_event_reward_loss_weight", 1.0),
        ("positive_cost_loss_weight", 64.0),
    ):
        changed = dict(baseline)
        changed[key] = value
        assert _optimizer_objective_changed(baseline, changed)


def test_sparse_stage_active_cost_does_not_enable_safety_priority_gate() -> None:
    metrics = {
        "total_model_loss": 1.0,
        "reward_loss": 0.5,
        "active_reward_mean_calibration_error": 0.1,
        "active_cost_prediction_mae": 0.2,
        "safety_priority_cost_loss": 0.3,
        "safety_priority_safety_event_reward_loss": 0.4,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.1,
    }

    weights = _validation_selection_weights(
        metrics,
        metrics,
        include_safety_priority_metrics=False,
        include_option_metrics=False,
        include_option_reward_metrics=False,
        include_option_advantage_metrics=False,
    )

    assert set(weights) == {
        "total_model_loss",
        "reward_loss",
        "active_reward_mean_calibration_error",
    }


def test_partial_safety_priority_metrics_still_fail_closed() -> None:
    metrics = {
        "total_model_loss": 1.0,
        "reward_loss": 0.5,
        "active_reward_mean_calibration_error": 0.1,
        "active_cost_prediction_mae": 0.2,
        "safety_priority_cost_loss": 0.3,
    }

    with pytest.raises(ValueError, match="incomplete"):
        _validation_selection_weights(
            metrics,
            metrics,
            include_option_metrics=False,
            include_option_reward_metrics=False,
            include_option_advantage_metrics=False,
        )


def test_v39_option_label_contract_includes_execution_semantics() -> None:
    manifest = {
        "control_semantics": V39_CONTROL_SEMANTICS,
        "reward_semantics": "tail_fair_reward",
        "option_reward_target_key": "return",
        "option_return_semantics": "return_semantics",
        "option_advantage_target_key": "advantage",
        "option_advantage_semantics": "advantage_semantics",
    }

    assert _option_return_contract(manifest)["control_semantics"] == (
        V39_CONTROL_SEMANTICS
    )
    assert _option_return_contract(manifest)["reward_semantics"] == ("tail_fair_reward")
    assert _option_advantage_contract(manifest)["control_semantics"] == (
        V39_CONTROL_SEMANTICS
    )
    assert _option_advantage_contract(manifest)["reward_semantics"] == (
        "tail_fair_reward"
    )


def test_v39_execution_version_change_preserves_unchanged_label_heads() -> None:
    previous = {
        "control_semantics": "v24",
        "semantics": V39_OPTION_RETURN_SEMANTICS,
        "target_key": "option_return_target",
        "horizon_steps": 64,
        "discount": 0.997,
    }
    current = {**previous, "control_semantics": "v25"}

    assert _option_environment_contract_changed(previous, current)
    assert not _option_target_contract_changed(previous, current)


def test_v39_label_formula_change_requires_prediction_head_reset() -> None:
    previous = {
        "control_semantics": "v25",
        "semantics": V39_OPTION_RETURN_SEMANTICS,
        "horizon_steps": 64,
    }

    assert _option_target_contract_changed(
        previous,
        {**previous, "horizon_steps": 32},
    )
    assert _option_target_contract_changed(None, previous)


def test_roadside_world_model_checkpoint_is_not_auto_approved(tmp_path: Path) -> None:
    payload = {
        "schema_version": "roadside_official_dreamerv3_world_model_v1",
        "config": {},
        "params": {"x": 1},
        "optimizer_state": {},
        "rng": 0,
        "global_step": 100,
        "replay_sha256": "abc",
    }
    manifest = _save_checkpoint(
        tmp_path,
        payload,
        approved_for_downstream=False,
        eligible_for_downstream_review=True,
    )
    assert manifest["approved_for_downstream"] is False
    assert manifest["eligible_for_downstream_review"] is True


def test_roadside_world_model_stage_limits_are_guarded(tmp_path: Path) -> None:
    from src.agents.roadside.world_model_training import train_roadside_world_model

    with pytest.raises(ValueError, match="maximum"):
        train_roadside_world_model(
            replay_path=tmp_path / "missing.npz",
            replay_manifest_path=tmp_path / "missing.json",
            output_dir=tmp_path,
            stage="smoke",
            max_updates=201,
        )


def test_roadside_world_model_honors_multiple_fixed_validation_seeds() -> None:
    seeds, tail_fraction = _replay_validation_split(
        {"validation_seed": None, "validation_seeds": [42, 73]}
    )

    assert seeds == (42, 73)
    assert tail_fraction == 0.0


def test_roadside_world_model_keeps_legacy_tail_validation_contract() -> None:
    seeds, tail_fraction = _replay_validation_split({"validation_seed": None})

    assert seeds == ()
    assert tail_fraction == 0.1


def test_roadside_world_model_excludes_structurally_untrained_initial_checkpoint() -> (
    None
):
    assert _world_model_bootstrap_is_untrained(
        {
            "continuation_mae": 0.56,
            "reconstruction_loss": 0.36,
            "dynamics_kl_loss": 9.2,
        }
    )
    assert not _world_model_bootstrap_is_untrained(
        {
            "continuation_mae": 0.002,
            "reconstruction_loss": 0.014,
            "dynamics_kl_loss": 1.0,
        }
    )


def test_roadside_validation_sampling_covers_all_seed42_episodes() -> None:
    import numpy as np

    dataset = {
        "starts": {"validation": [0, 1, 2, 3, 4, 5], "train": []},
        "arrays": {
            "episode_id": np.asarray([10, 10, 20, 20, 30, 30]),
            "reward": np.zeros(6, np.float32),
        },
        "sequence_length": 1,
    }
    selected = _stratified_validation_positions(dataset, 6)
    episodes = {
        int(dataset["arrays"]["episode_id"][dataset["starts"]["validation"][position]])
        for position in selected
    }
    assert len(selected) == 6
    assert episodes == {10, 20, 30}
    assert selected == _stratified_validation_positions(dataset, 6)


def test_safety_priority_rows_and_sequences_include_shield_and_reward_events() -> None:
    import numpy as np

    dataset = {
        "starts": {"train": [0, 1, 2, 3, 4], "validation": []},
        "sequence_length": 3,
        "arrays": {
            "reward": np.zeros(7, np.float32),
            "reward_components": np.asarray(
                [[0.0, 0.0, -5.0, 0.0]] + [[0.0, 0.0, 0.0, 0.0]] * 6,
                np.float32,
            ),
            "shield_intervention_count": np.asarray([0, 0, 0, 0, 0, 1, 0], np.int32),
        },
    }

    assert _safety_event_row_mask(dataset).tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
    ]
    assert _safety_priority_positions(dataset, "train") == [0, 3, 4]


def test_causal_countertrend_positions_select_larger_winning_residual() -> None:
    import numpy as np

    actions = np.zeros((8, 8), np.float32)
    references = np.zeros_like(actions)
    actions[3, 3] = 0.6
    actions[5, 3] = 0.1
    references[5, 3] = 0.7
    actions[7, 2] = 0.6
    references[7, 3] = 0.7
    selected = np.zeros((8, 2), np.float32)
    selected[[3, 5, 7], 0] = 1.0
    targets = np.zeros(8, np.float32)
    targets[3] = 0.2
    targets[5] = 0.2
    targets[7] = 0.2
    pairs = np.zeros(8, np.float32)
    pairs[[3, 5, 7]] = 1.0
    dataset = {
        "starts": {"train": list(range(6)), "validation": []},
        "sequence_length": 3,
        "arrays": {
            "joint_action": actions,
            "joint_action_mask": selected,
            "selected_action_mask": selected,
            "option_reference_action": references,
            "option_reference_selected_action_mask": selected,
            "option_advantage_target": targets,
            "option_advantage_mask": pairs,
        },
    }

    assert _causal_countertrend_positions(dataset, "train") == [1, 2, 3]
    assert _causal_boundary_positions(dataset, "train") == [3, 4, 5]
    countertrend_rows = np.zeros(8, dtype=bool)
    countertrend_rows[3] = True
    boundary_rows = np.zeros(8, dtype=bool)
    boundary_rows[5] = True
    assert _causal_priority_samples(dataset, "train", countertrend_rows) == [(1, 2, 3)]
    assert _causal_priority_samples(dataset, "train", boundary_rows) == [(3, 2, 5)]


def test_v39_safety_rows_ignore_delay_and_dense_hdv_disturbance() -> None:
    import numpy as np

    costs = np.zeros((4, 9), np.float32)
    costs[1, 4] = 1.0
    costs[1, 1] = 1.0
    costs[2, 5] = 1.0
    costs[3, 8] = 1.0
    mask = roadside_safety_event_rows(
        {
            "reward": np.zeros(4, np.float32),
            "reward_components": np.asarray(
                [[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]] * 4,
                np.float32,
            ),
            "cost_vector": costs,
        }
    )

    assert mask.tolist() == [False, False, True, True]


def test_balanced_cost_loss_upweights_rare_positive_within_each_field() -> None:
    import numpy as np

    target = np.zeros((1, 10, 2), np.float32)
    target[0, :, 0] = 1.0
    target[0, 0, 1] = 1.0
    element_loss = target.copy()

    balanced = balanced_positive_cost_loss(
        element_loss,
        target,
        positive_weight=4.0,
        array_module=np,
    )
    unbalanced = balanced_positive_cost_loss(
        element_loss,
        target,
        positive_weight=0.0,
        array_module=np,
    )

    assert balanced == pytest.approx((1.0 + 4.0 / 13.0) / 2.0)
    assert unbalanced == pytest.approx(0.55)


def test_balanced_cost_loss_can_focus_active_option_rows() -> None:
    import numpy as np

    element_loss = np.asarray([[[1.0], [4.0]]], np.float32)
    target = np.zeros_like(element_loss)
    row_weight = np.asarray([[1.0, 10.0]], np.float32)

    focused = balanced_positive_cost_loss(
        element_loss,
        target,
        positive_weight=1.0,
        array_module=np,
        row_weight=row_weight,
    )

    assert focused == pytest.approx(41.0 / 11.0)


def test_inverse_frequency_cost_weights_use_train_rows_and_cap_rare_fields() -> None:
    import numpy as np

    costs = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        np.float32,
    )
    seeds = np.asarray([7, 7, 7, 42], np.int32)

    assert _inverse_frequency_cost_field_weights(
        costs,
        seeds,
        training_seeds=[7],
        maximum_weight=4.0,
    ) == pytest.approx((2.0, 2.0, 4.0))


def test_balanced_cost_loss_accepts_independent_field_weights() -> None:
    import numpy as np

    target = np.asarray([[[1.0, 1.0], [0.0, 0.0]]], np.float32)
    element_loss = np.asarray([[[4.0, 4.0], [1.0, 1.0]]], np.float32)

    weighted = balanced_positive_cost_loss(
        element_loss,
        target,
        positive_weight=(1.0, 3.0),
        array_module=np,
    )

    assert weighted == pytest.approx((2.5 + 13.0 / 4.0) / 2.0)


def test_hurdle_cost_prediction_separates_occurrence_and_severity() -> None:
    import numpy as np

    class Output:
        def __init__(self, value: list[float]) -> None:
            self.value = np.asarray(value, np.float32)

        def pred(self) -> np.ndarray:
            return self.value

    expected, probability, severity = hurdle_cost_prediction(
        Output([0.0, np.log(np.expm1(2.0))]),
        Output([0.0, np.log(3.0)]),
        array_module=np,
    )

    assert probability == pytest.approx([0.5, 0.75])
    assert severity == pytest.approx([np.log(2.0), 2.0])
    assert expected == pytest.approx(probability * severity)


def test_positive_only_cost_loss_ignores_zero_targets() -> None:
    import numpy as np

    target = np.asarray([[[1.0, 0.0], [0.0, 2.0]]], np.float32)
    element_loss = np.asarray([[[4.0, 100.0], [100.0, 9.0]]], np.float32)

    assert positive_only_cost_loss(
        element_loss,
        target,
        array_module=np,
    ) == pytest.approx(6.5)


def test_cost_hurdle_migration_resets_severity_and_adds_occurrence_head() -> None:
    import numpy as np

    params = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
    }
    template = {
        "roadside/enc/kernel": np.zeros(2, np.float32),
        "roadside/cost/mlp/kernel": np.full(2, 2.0, np.float32),
        "roadside/cost_event/mlp/kernel": np.full(2, 3.0, np.float32),
    }

    migrated, changed = migrate_cost_hurdle_heads(
        params,
        template,
        enabled=True,
        previously_enabled=False,
    )

    assert changed
    np.testing.assert_array_equal(migrated["roadside/enc/kernel"], np.ones(2))
    np.testing.assert_array_equal(migrated["roadside/cost/mlp/kernel"], np.full(2, 2.0))
    np.testing.assert_array_equal(
        migrated["roadside/cost_event/mlp/kernel"], np.full(2, 3.0)
    )


def test_option_cost_head_migration_adds_only_missing_branch() -> None:
    import numpy as np

    existing = {
        "roadside/enc/kernel": np.ones((2, 2), np.float32),
        "roadside/cost/mlp/linear0/kernel": np.ones((3, 2), np.float32),
    }
    template = {
        **existing,
        "roadside/option_cost/mlp/linear0/kernel": np.full((4, 2), 2.0, np.float32),
        "roadside/option_cost/mlp/linear1/bias": np.zeros(9, np.float32),
    }

    migrated, changed = migrate_option_cost_head(existing, template, enabled=True)

    assert changed is True
    assert set(migrated) == set(template)
    np.testing.assert_array_equal(
        migrated["roadside/enc/kernel"], existing["roadside/enc/kernel"]
    )
    np.testing.assert_array_equal(
        migrated["roadside/option_cost/mlp/linear0/kernel"],
        template["roadside/option_cost/mlp/linear0/kernel"],
    )

    unchanged, changed_again = migrate_option_cost_head(
        migrated, template, enabled=True
    )
    assert changed_again is False
    assert set(unchanged) == set(template)


def test_option_cost_head_migration_reinitializes_changed_input_shape() -> None:
    import numpy as np

    action_only = {
        "roadside/option_cost/mlp/linear0/kernel": np.ones((128, 16), np.float32),
        "roadside/option_cost/mlp/linear1/bias": np.zeros(9, np.float32),
    }
    state_conditioned = {
        "roadside/option_cost/mlp/linear0/kernel": np.full((1664, 16), 2.0, np.float32),
        "roadside/option_cost/mlp/linear1/bias": np.zeros(9, np.float32),
    }

    migrated, changed = migrate_option_cost_head(
        action_only, state_conditioned, enabled=True
    )

    assert changed is True
    assert migrated["roadside/option_cost/mlp/linear0/kernel"].shape == (1664, 16)
    np.testing.assert_array_equal(
        migrated["roadside/option_cost/mlp/linear0/kernel"],
        state_conditioned["roadside/option_cost/mlp/linear0/kernel"],
    )


def test_option_cost_head_migration_resets_legacy_interaction_contract() -> None:
    legacy = {
        "roadside/enc/kernel": np.ones((2, 2), np.float32),
        "roadside/option_cost/mlp/linear0/kernel": np.ones((4, 2), np.float32),
    }
    interaction = {
        "roadside/enc/kernel": np.zeros((2, 2), np.float32),
        "roadside/option_cost/state/linear0/kernel": np.full((8, 4), 2.0, np.float32),
        "roadside/option_cost/action/linear0/kernel": np.full((4, 4), 3.0, np.float32),
    }

    migrated, changed = migrate_option_cost_head(
        legacy,
        interaction,
        enabled=True,
        force_reset=True,
    )

    assert changed is True
    assert "roadside/option_cost/mlp/linear0/kernel" not in migrated
    np.testing.assert_array_equal(
        migrated["roadside/enc/kernel"], legacy["roadside/enc/kernel"]
    )
    np.testing.assert_array_equal(
        migrated["roadside/option_cost/action/linear0/kernel"],
        interaction["roadside/option_cost/action/linear0/kernel"],
    )


def test_option_reward_head_migration_adds_only_causal_reward_branch() -> None:
    import numpy as np

    existing = {
        "roadside/enc/kernel": np.ones((2, 2), np.float32),
        "roadside/option_cost/mlp/kernel": np.ones((3, 2), np.float32),
    }
    template = {
        **existing,
        "roadside/option_rew/mlp/linear0/kernel": np.full((12, 4), 3.0, np.float32),
        "roadside/option_rew/mlp/linear1/bias": np.zeros(255, np.float32),
    }

    migrated, changed = migrate_option_reward_head(existing, template, enabled=True)

    assert changed is True
    assert set(migrated) == set(template)
    np.testing.assert_array_equal(migrated["roadside/enc/kernel"], np.ones((2, 2)))


def test_option_reward_target_change_resets_only_option_reward_branch() -> None:
    import numpy as np

    existing = {
        "roadside/enc/kernel": np.ones((2, 2), np.float32),
        "roadside/option_rew/mlp/kernel": np.ones((3, 2), np.float32),
    }
    template = {
        "roadside/enc/kernel": np.zeros((2, 2), np.float32),
        "roadside/option_rew/mlp/kernel": np.full((3, 2), 7.0, np.float32),
    }

    migrated, changed = migrate_option_reward_head(
        existing,
        template,
        enabled=True,
        force_reset=True,
    )

    assert changed is True
    np.testing.assert_array_equal(migrated["roadside/enc/kernel"], np.ones((2, 2)))
    np.testing.assert_array_equal(
        migrated["roadside/option_rew/mlp/kernel"],
        np.full((3, 2), 7.0),
    )


def test_option_reward_architecture_change_removes_obsolete_branch_keys() -> None:
    import numpy as np

    existing = {
        "roadside/enc/kernel": np.ones((2, 2), np.float32),
        "roadside/option_rew/mlp/kernel": np.ones((3, 2), np.float32),
    }
    template = {
        "roadside/enc/kernel": np.zeros((2, 2), np.float32),
        "roadside/option_rew/state/kernel": np.full((3, 2), 5.0, np.float32),
    }

    migrated, changed = migrate_option_reward_head(
        existing,
        template,
        enabled=True,
        force_reset=True,
    )

    assert changed is True
    assert "roadside/option_rew/mlp/kernel" not in migrated
    np.testing.assert_array_equal(
        migrated["roadside/option_rew/state/kernel"],
        np.full((3, 2), 5.0),
    )


def test_option_advantage_migration_adds_only_linear_scale_branch() -> None:
    import numpy as np

    existing = {"roadside/enc/kernel": np.ones((2, 2), np.float32)}
    template = {
        **existing,
        "roadside/option_adv/mlp/kernel": np.full((3, 2), 4.0, np.float32),
    }

    migrated, changed = migrate_option_advantage_head(existing, template, enabled=True)

    assert changed is True
    np.testing.assert_array_equal(migrated["roadside/enc/kernel"], np.ones((2, 2)))
    np.testing.assert_array_equal(
        migrated["roadside/option_adv/mlp/kernel"], np.full((3, 2), 4.0)
    )


def test_causal_option_mask_updates_only_reward_and_cost_option_heads() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        causal_option_heads_only=True,
        array_module=np,
    )

    np.testing.assert_array_equal(masked["roadside/enc/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/rew/mlp/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/cost/mlp/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/option_rew/mlp/kernel"], np.ones(2))
    np.testing.assert_array_equal(masked["roadside/option_adv/mlp/kernel"], np.ones(2))
    np.testing.assert_array_equal(masked["roadside/option_cost/mlp/kernel"], np.ones(2))


def test_actor_prediction_mask_updates_every_head_used_by_imagined_actor() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/dyn/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        actor_prediction_heads_only=True,
        array_module=np,
    )

    np.testing.assert_array_equal(masked["roadside/enc/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/dyn/kernel"], np.zeros(2))
    for key in updates.keys() - {
        "roadside/enc/kernel",
        "roadside/dyn/kernel",
    }:
        np.testing.assert_array_equal(masked[key], np.ones(2))


def test_actor_calibration_mask_preserves_latent_and_causal_advantage() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/dyn/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        actor_calibration_heads_only=True,
        array_module=np,
    )

    for key in (
        "roadside/enc/kernel",
        "roadside/dyn/kernel",
        "roadside/option_adv/mlp/kernel",
    ):
        np.testing.assert_array_equal(masked[key], np.zeros(2))
    for key in updates.keys() - {
        "roadside/enc/kernel",
        "roadside/dyn/kernel",
        "roadside/option_adv/mlp/kernel",
    }:
        np.testing.assert_array_equal(masked[key], np.ones(2))


def test_actor_calibration_updates_only_reward_action_rows_and_cost_heads() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/linear0/kernel": np.ones((5, 2), np.float32),
        "roadside/rew/mlp/linear1/kernel": np.ones((2, 2), np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        actor_calibration_heads_only=True,
        reward_action_conditioned=True,
        feature_dimension=3,
        array_module=np,
    )

    assert not masked["roadside/rew/mlp/linear0/kernel"][:3].any()
    assert masked["roadside/rew/mlp/linear0/kernel"][3:].all()
    assert not masked["roadside/rew/mlp/linear1/kernel"].any()
    assert masked["roadside/cost/mlp/kernel"].all()
    assert masked["roadside/option_cost/mlp/kernel"].all()
    for key in (
        "roadside/enc/kernel",
        "roadside/option_rew/mlp/kernel",
        "roadside/option_adv/mlp/kernel",
    ):
        assert not masked[key].any()


def test_actor_calibration_updates_residual_reward_branch_but_freezes_base() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/rew/base/mlp/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/rew/action/linear0/kernel": np.ones((2, 2), np.float32),
        "roadside/rew/state/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/rew/fusion/linear0/kernel": np.ones((6, 2), np.float32),
        "roadside/rew/delta/pred/kernel": np.ones((2, 1), np.float32),
        "roadside/cost/base/mlp/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        actor_calibration_heads_only=True,
        reward_action_conditioned=True,
        feature_dimension=3,
        array_module=np,
    )

    assert not masked["roadside/enc/kernel"].any()
    assert not masked["roadside/rew/base/mlp/linear0/kernel"].any()
    assert not masked["roadside/option_adv/mlp/kernel"].any()
    for key in (
        "roadside/rew/action/linear0/kernel",
        "roadside/rew/state/linear0/kernel",
        "roadside/rew/fusion/linear0/kernel",
        "roadside/rew/delta/pred/kernel",
        "roadside/cost/base/mlp/linear0/kernel",
    ):
        assert masked[key].all()


def test_reward_head_adaptation_freezes_rssm_and_every_cost_head() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/dyn/kernel": np.ones(2, np.float32),
        "roadside/rew/base/mlp/kernel": np.ones(2, np.float32),
        "roadside/rew/action/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost_event/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        reward_head_only=True,
        array_module=np,
    )

    assert masked["roadside/rew/base/mlp/kernel"].all()
    assert masked["roadside/rew/action/mlp/kernel"].all()
    for key in set(updates) - {
        "roadside/rew/base/mlp/kernel",
        "roadside/rew/action/mlp/kernel",
    }:
        assert not masked[key].any()


def test_reward_action_calibration_freezes_rssm_base_and_all_cost_heads() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/dyn/kernel": np.ones(2, np.float32),
        "roadside/rew/base/mlp/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/rew/action/linear0/kernel": np.ones((2, 2), np.float32),
        "roadside/rew/state/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/rew/fusion/linear0/kernel": np.ones((6, 2), np.float32),
        "roadside/rew/delta/pred/kernel": np.ones((2, 1), np.float32),
        "roadside/cost/base/mlp/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/cost_event/mlp/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        reward_action_calibration_only=True,
        reward_action_conditioned=True,
        feature_dimension=3,
        array_module=np,
    )

    for key in (
        "roadside/rew/action/linear0/kernel",
        "roadside/rew/state/linear0/kernel",
        "roadside/rew/fusion/linear0/kernel",
        "roadside/rew/delta/pred/kernel",
    ):
        assert masked[key].all()
    for key in set(updates) - {
        "roadside/rew/action/linear0/kernel",
        "roadside/rew/state/linear0/kernel",
        "roadside/rew/fusion/linear0/kernel",
        "roadside/rew/delta/pred/kernel",
    }:
        assert not masked[key].any()


def test_reward_action_calibration_requires_action_conditioning() -> None:
    import numpy as np

    with pytest.raises(ValueError, match="requires action conditioning"):
        mask_world_model_parameter_updates(
            {"roadside/rew/mlp/linear0/kernel": np.ones((5, 2), np.float32)},
            cost_head_only=False,
            reward_action_calibration_only=True,
            reward_action_conditioned=False,
            feature_dimension=3,
            array_module=np,
        )


def test_reward_base_hash_excludes_only_action_conditioning_rows() -> None:
    import jax
    import numpy as np

    base = {
        "roadside/rew/mlp/linear0/kernel": np.arange(10, dtype=np.float32).reshape(
            5, 2
        ),
        "roadside/rew/mlp/linear1/kernel": np.arange(4, dtype=np.float32).reshape(2, 2),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
    }
    changed_action = {
        **base,
        "roadside/rew/mlp/linear0/kernel": np.concatenate(
            (
                base["roadside/rew/mlp/linear0/kernel"][:3],
                np.full((2, 2), 99.0, dtype=np.float32),
            ),
            axis=0,
        ),
    }
    changed_latent = {
        **base,
        "roadside/rew/mlp/linear0/kernel": base[
            "roadside/rew/mlp/linear0/kernel"
        ].copy(),
    }
    changed_latent["roadside/rew/mlp/linear0/kernel"][0, 0] = -1.0

    expected = _reward_base_parameter_hash(
        base, feature_dimension=3, action_conditioned=True, jax=jax
    )
    assert expected == _reward_base_parameter_hash(
        changed_action, feature_dimension=3, action_conditioned=True, jax=jax
    )
    assert expected != _reward_base_parameter_hash(
        changed_latent, feature_dimension=3, action_conditioned=True, jax=jax
    )
    assert _reward_base_parameter_hash(
        base, feature_dimension=3, action_conditioned=False, jax=jax
    ) != _reward_base_parameter_hash(
        changed_action, feature_dimension=3, action_conditioned=False, jax=jax
    )


def test_reward_base_hash_excludes_gated_residual_reward_branch() -> None:
    import jax
    import numpy as np

    base = {
        "roadside/rew/base/mlp/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/rew/action/linear0/kernel": np.ones((2, 2), np.float32),
        "roadside/rew/state/linear0/kernel": np.ones((3, 2), np.float32),
        "roadside/rew/fusion/linear0/kernel": np.ones((6, 2), np.float32),
        "roadside/rew/delta/pred/kernel": np.ones((2, 1), np.float32),
    }
    changed_residual = {
        key: np.full_like(value, 7.0) if "/rew/base/" not in key else value.copy()
        for key, value in base.items()
    }
    changed_base = {key: value.copy() for key, value in base.items()}
    changed_base["roadside/rew/base/mlp/linear0/kernel"][0, 0] = 2.0

    expected = _reward_base_parameter_hash(
        base, feature_dimension=3, action_conditioned=True, jax=jax
    )
    assert expected == _reward_base_parameter_hash(
        changed_residual, feature_dimension=3, action_conditioned=True, jax=jax
    )
    assert expected != _reward_base_parameter_hash(
        changed_base, feature_dimension=3, action_conditioned=True, jax=jax
    )


def test_non_reward_hash_audits_complete_reward_head_only_freeze() -> None:
    import jax

    base = {
        "roadside/rssm/kernel": np.ones((2, 2), np.float32),
        "roadside/decoder/kernel": np.ones((2, 2), np.float32),
        "roadside/cost/mlp/kernel": np.ones((2, 1), np.float32),
        "roadside/rew/base/kernel": np.ones((2, 1), np.float32),
        "roadside/rew/action/kernel": np.ones((2, 1), np.float32),
    }
    reward_changed = {key: value.copy() for key, value in base.items()}
    reward_changed["roadside/rew/action/kernel"][0, 0] = 2.0
    dynamics_changed = {key: value.copy() for key, value in base.items()}
    dynamics_changed["roadside/rssm/kernel"][0, 0] = 2.0

    expected = _non_reward_parameter_hash(base, jax)
    assert expected == _non_reward_parameter_hash(reward_changed, jax)
    assert expected != _non_reward_parameter_hash(dynamics_changed, jax)


def test_option_reward_only_mask_freezes_world_and_option_cost() -> None:
    import numpy as np

    updates = {
        "roadside/dyn/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        option_reward_head_only=True,
        array_module=np,
    )

    np.testing.assert_array_equal(masked["roadside/dyn/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/option_rew/mlp/kernel"], np.ones(2))
    np.testing.assert_array_equal(masked["roadside/option_adv/mlp/kernel"], np.ones(2))
    np.testing.assert_array_equal(
        masked["roadside/option_cost/mlp/kernel"], np.zeros(2)
    )


def test_cost_only_mask_updates_both_absolute_and_option_cost_heads() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=True,
        array_module=np,
    )

    np.testing.assert_array_equal(masked["roadside/enc/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/rew/mlp/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/cost/mlp/kernel"], np.ones(2))
    np.testing.assert_array_equal(masked["roadside/option_cost/mlp/kernel"], np.ones(2))


def test_option_cost_only_mask_freezes_absolute_cost_head() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        option_cost_head_only=True,
        array_module=np,
    )

    np.testing.assert_array_equal(masked["roadside/enc/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/cost/mlp/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/option_cost/mlp/kernel"], np.ones(2))


def test_reward_option_mask_freezes_absolute_cost_and_shared_model() -> None:
    import numpy as np

    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        reward_option_heads_only=True,
        array_module=np,
    )

    np.testing.assert_array_equal(masked["roadside/enc/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/cost/mlp/kernel"], np.zeros(2))
    np.testing.assert_array_equal(masked["roadside/rew/mlp/kernel"], np.ones(2))
    np.testing.assert_array_equal(masked["roadside/option_cost/mlp/kernel"], np.ones(2))


def test_reward_semantics_mask_updates_reward_targets_and_freezes_safety() -> None:
    updates = {
        "roadside/enc/kernel": np.ones(2, np.float32),
        "roadside/rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost/mlp/kernel": np.ones(2, np.float32),
        "roadside/cost_event/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_rew/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_adv/mlp/kernel": np.ones(2, np.float32),
        "roadside/option_cost/mlp/kernel": np.ones(2, np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        reward_semantics_heads_only=True,
        array_module=np,
    )

    for key in (
        "roadside/rew/mlp/kernel",
        "roadside/option_rew/mlp/kernel",
        "roadside/option_adv/mlp/kernel",
    ):
        np.testing.assert_array_equal(masked[key], np.ones(2))
    for key in updates.keys() - {
        "roadside/rew/mlp/kernel",
        "roadside/option_rew/mlp/kernel",
        "roadside/option_adv/mlp/kernel",
    }:
        np.testing.assert_array_equal(masked[key], np.zeros(2))


def test_reward_semantics_gate_requires_reward_gain_and_frozen_safety() -> None:
    initial = {
        "total_model_loss": 10.0,
        "reward_loss": 4.0,
        "active_reward_mae": 1.0,
        "active_reward_mean_calibration_error": 0.5,
        "safety_priority_safety_event_reward_loss": 4.0,
        "safety_priority_safety_event_reward_mae": 1.0,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.5,
        "cost_loss": 0.4,
        "safety_priority_cost_loss": 0.3,
        "safety_priority_safety_event_cost_loss": 0.2,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.1,
    }
    candidate = {
        **initial,
        "total_model_loss": 8.0,
        "reward_loss": 2.0,
        "active_reward_mae": 0.6,
        "active_reward_mean_calibration_error": 0.2,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 0.7,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.2,
    }

    assert _reward_semantics_migration_candidate_admissible(candidate, initial)
    assert not _reward_semantics_migration_candidate_admissible(
        {**candidate, "safety_priority_safety_event_cost_loss": 0.201},
        initial,
    )
    assert not _reward_semantics_migration_candidate_admissible(
        {**candidate, "reward_loss": 4.0},
        initial,
    )


def test_causal_option_candidate_requires_reward_gain_and_bounded_cost() -> None:
    initial = {
        "reward_loss": 2.0,
        "active_reward_mae": 1.0,
        "active_reward_mean_calibration_error": 0.4,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 1.0,
        "option_reward_loss": 2.0,
        "option_reward_active_prediction_mae": 1.5,
        "option_reward_active_mean_calibration_error": 0.8,
        "option_reward_active_residual_sensitivity": 0.0,
        "option_advantage_loss": 0.02,
        "option_advantage_prediction_mae": 0.10,
        "option_advantage_target_magnitude": 0.08,
        "option_advantage_prediction_sensitivity": 0.0,
        "option_advantage_sign_accuracy": 0.0,
        "option_cost_loss": 0.10,
        "option_cost_active_prediction_mae": 0.20,
        "safety_priority_option_cost_loss": 0.12,
        "total_model_loss": 4.0,
    }
    improved = {
        **initial,
        "option_reward_loss": 1.8,
        "option_reward_active_residual_sensitivity": 0.01,
        "option_advantage_loss": 0.015,
        "option_advantage_prediction_mae": 0.08,
        "option_advantage_prediction_sensitivity": 0.02,
        "option_advantage_sign_accuracy": 0.65,
        "option_cost_loss": 0.102,
    }

    assert _causal_option_heads_candidate_admissible(improved, initial)
    assert not _causal_option_heads_candidate_admissible(initial, initial)
    assert not _causal_option_heads_candidate_admissible(
        {**improved, "option_cost_loss": 0.131}, initial
    )
    assert _causal_option_heads_candidate_admissible(
        {
            **improved,
            "option_cost_active_prediction_mae": 0.24,
        },
        {**initial, "option_cost_active_prediction_mae": 0.10},
    )
    assert not _causal_option_heads_candidate_admissible(
        {
            **improved,
            "option_cost_active_prediction_mae": 0.251,
        },
        {**initial, "option_cost_active_prediction_mae": 0.10},
    )
    assert not _causal_option_heads_candidate_admissible(
        {**improved, "safety_priority_option_cost_loss": 0.127}, initial
    )
    assert not _causal_option_heads_candidate_admissible(
        {**improved, "option_advantage_prediction_sensitivity": 0.001},
        initial,
    )
    assert _causal_option_heads_candidate_admissible(
        {**improved, "option_reward_active_residual_sensitivity": 0.0},
        initial,
    )
    assert not _causal_option_heads_candidate_admissible(
        {**improved, "option_advantage_sign_accuracy": 0.50}, initial
    )


def test_causal_option_candidate_rejects_uncalibrated_imagination_reward() -> None:
    initial = {
        "reward_loss": 2.0,
        "active_reward_mae": 2.3,
        "active_reward_mean_calibration_error": 1.3,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 1.0,
        "option_reward_loss": 2.0,
        "option_reward_active_prediction_mae": 1.5,
        "option_reward_active_mean_calibration_error": 0.8,
        "option_reward_active_residual_sensitivity": 0.0,
        "option_advantage_loss": 0.02,
        "option_advantage_prediction_mae": 0.10,
        "option_advantage_target_magnitude": 0.08,
        "option_advantage_prediction_sensitivity": 0.0,
        "option_advantage_sign_accuracy": 0.0,
        "option_cost_loss": 0.10,
        "option_cost_active_prediction_mae": 0.20,
        "safety_priority_option_cost_loss": 0.12,
        "total_model_loss": 4.0,
    }
    option_only_improved = {
        **initial,
        "option_reward_loss": 1.8,
        "option_advantage_loss": 0.015,
        "option_advantage_prediction_mae": 0.07,
        "option_advantage_prediction_sensitivity": 0.02,
        "option_advantage_sign_accuracy": 0.65,
    }

    assert not _causal_option_heads_candidate_admissible(option_only_improved, initial)


def test_causal_option_candidate_allows_calibrated_bimodal_reward_mae_tradeoff() -> (
    None
):
    initial = {
        "reward_loss": 2.4,
        "active_reward_mae": 2.3,
        "active_reward_mean_calibration_error": 1.3,
        "safety_priority_safety_event_reward_loss": 3.0,
        "safety_priority_safety_event_reward_mae": 1.45,
        "option_reward_loss": 2.7,
        "option_reward_active_prediction_mae": 0.42,
        "option_reward_active_mean_calibration_error": 0.36,
        "option_reward_active_residual_sensitivity": 0.01,
        "option_advantage_loss": 0.05,
        "option_advantage_prediction_mae": 0.12,
        "option_advantage_target_magnitude": 0.14,
        "option_advantage_prediction_sensitivity": 0.03,
        "option_advantage_sign_accuracy": 0.68,
        "option_cost_loss": 0.11,
        "option_cost_active_prediction_mae": 0.245,
        "safety_priority_option_cost_loss": 0.12,
        "total_model_loss": 6.9,
    }
    calibrated = {
        **initial,
        "reward_loss": 2.18,
        "active_reward_mae": 2.55,
        "active_reward_mean_calibration_error": 0.45,
        "safety_priority_safety_event_reward_loss": 2.45,
        "safety_priority_safety_event_reward_mae": 1.39,
        "option_reward_loss": 2.2,
        "option_advantage_loss": 0.049,
        "option_cost_active_prediction_mae": 0.255,
    }

    assert _causal_option_heads_candidate_admissible(calibrated, initial)


def test_causal_option_candidate_accepts_absolute_advantage_quality_noninferiority() -> (
    None
):
    initial = {
        "reward_loss": 2.4,
        "active_reward_mae": 2.3,
        "active_reward_mean_calibration_error": 1.3,
        "safety_priority_safety_event_reward_loss": 3.0,
        "safety_priority_safety_event_reward_mae": 1.45,
        "option_reward_loss": 2.7,
        "option_reward_active_prediction_mae": 0.42,
        "option_reward_active_mean_calibration_error": 0.36,
        "option_reward_active_residual_sensitivity": 0.01,
        "option_advantage_loss": 0.049,
        "option_advantage_prediction_mae": 0.117,
        "option_advantage_target_magnitude": 0.139,
        "option_advantage_prediction_sensitivity": 0.032,
        "option_advantage_sign_accuracy": 0.68,
        "option_cost_loss": 0.113,
        "option_cost_active_prediction_mae": 0.245,
        "safety_priority_option_cost_loss": 0.116,
        "total_model_loss": 6.9,
    }
    calibrated = {
        **initial,
        "reward_loss": 2.1,
        "active_reward_mae": 2.65,
        "active_reward_mean_calibration_error": 0.03,
        "safety_priority_safety_event_reward_loss": 2.4,
        "safety_priority_safety_event_reward_mae": 1.35,
        "option_reward_loss": 2.05,
        "option_advantage_loss": 0.050,
        "option_advantage_prediction_mae": 0.121,
        "option_advantage_sign_accuracy": 0.63,
        "option_cost_active_prediction_mae": 0.256,
    }

    assert _causal_option_heads_candidate_admissible(calibrated, initial)


def test_causal_option_transfer_requires_provenance_and_absolute_quality(
    tmp_path: Path,
) -> None:
    world = tmp_path / "world_model"
    checkpoint = world / "best_checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "manifest.json").write_text(
        '{"global_step": 3950, "checkpoint_sha256": "approved-sha"}',
        encoding="utf-8",
    )
    (world / "run_manifest.json").write_text(
        """{
          "best_step": 3950,
          "best_checkpoint_post_update": true,
          "causal_option_best_improved": true,
          "best_checkpoint": {"checkpoint_sha256": "approved-sha"}
        }""",
        encoding="utf-8",
    )
    metrics = {
        "option_reward_active_prediction_mae": 0.32,
        "option_cost_loss": 0.07,
        "option_cost_active_prediction_mae": 0.13,
        "option_advantage_prediction_mae": 0.07,
        "option_advantage_target_magnitude": 0.09,
        "option_advantage_prediction_sensitivity": 0.04,
        "option_advantage_sign_accuracy": 0.78,
        "total_model_loss": 5.7,
        "safety_priority_option_cost_loss": 0.12,
        "safety_priority_option_advantage_prediction_mae": 0.08,
        "safety_priority_option_advantage_target_magnitude": 0.10,
        "safety_priority_option_advantage_prediction_sensitivity": 0.03,
        "safety_priority_option_advantage_sign_accuracy": 0.63,
    }

    assert _causal_option_resume_checkpoint_approved(checkpoint)
    assert _causal_option_transfer_baseline_admissible(metrics)
    assert not _causal_option_transfer_baseline_admissible(
        {**metrics, "option_advantage_sign_accuracy": 0.50}
    )
    (world / "run_manifest.json").write_text(
        (world / "run_manifest.json")
        .read_text(encoding="utf-8")
        .replace('"approved-sha"', '"different-sha"', 1),
        encoding="utf-8",
    )
    assert not _causal_option_resume_checkpoint_approved(checkpoint)


def test_cost_head_only_update_mask_freezes_shared_world_model() -> None:
    import numpy as np

    updates = {
        "roadside_world_model/dyn/kernel": np.ones((2,), np.float32),
        "roadside_world_model/rew/kernel": np.ones((2,), np.float32),
        "roadside_world_model/cost/kernel": np.ones((2,), np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=True,
        array_module=np,
    )

    assert not masked["roadside_world_model/dyn/kernel"].any()
    assert not masked["roadside_world_model/rew/kernel"].any()
    assert masked["roadside_world_model/cost/kernel"].all()


def test_reward_cost_head_update_mask_preserves_only_control_heads() -> None:
    import numpy as np

    updates = {
        "roadside_world_model/dyn/kernel": np.ones((2,), np.float32),
        "roadside_world_model/rew/kernel": np.ones((2,), np.float32),
        "roadside_world_model/cost/kernel": np.ones((2,), np.float32),
        "roadside_world_model/con/kernel": np.ones((2,), np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        reward_cost_heads_only=True,
        array_module=np,
    )

    assert not masked["roadside_world_model/dyn/kernel"].any()
    assert masked["roadside_world_model/rew/kernel"].all()
    assert masked["roadside_world_model/cost/kernel"].all()
    assert not masked["roadside_world_model/con/kernel"].any()


def test_dynamics_reward_update_mask_freezes_safety_heads() -> None:
    import numpy as np

    updates = {
        "roadside_world_model/enc/kernel": np.ones((2,), np.float32),
        "roadside_world_model/dyn/kernel": np.ones((2,), np.float32),
        "roadside_world_model/dec/kernel": np.ones((2,), np.float32),
        "roadside_world_model/rew/kernel": np.ones((2,), np.float32),
        "roadside_world_model/option_rew/kernel": np.ones((2,), np.float32),
        "roadside_world_model/con/kernel": np.ones((2,), np.float32),
        "roadside_world_model/cost/kernel": np.ones((2,), np.float32),
        "roadside_world_model/option_cost/kernel": np.ones((2,), np.float32),
    }

    masked = mask_world_model_parameter_updates(
        updates,
        cost_head_only=False,
        dynamics_reward_only=True,
        array_module=np,
    )

    for key in (
        "roadside_world_model/enc/kernel",
        "roadside_world_model/dyn/kernel",
        "roadside_world_model/dec/kernel",
        "roadside_world_model/rew/kernel",
        "roadside_world_model/option_rew/kernel",
        "roadside_world_model/con/kernel",
    ):
        assert masked[key].all()
    assert not masked["roadside_world_model/cost/kernel"].any()
    assert not masked["roadside_world_model/option_cost/kernel"].any()


def test_action_conditioned_cost_head_migration_preserves_state_weights() -> None:
    import numpy as np

    original = np.arange(12, dtype=np.float32).reshape(3, 4)
    params = {"roadside_world_model/cost/mlp/linear0/kernel": original}

    migrated, changed = migrate_action_conditioned_cost_head(
        params,
        feature_dimension=3,
        action_dimension=2,
        enabled=True,
        array_module=np,
    )

    assert changed
    kernel = migrated["roadside_world_model/cost/mlp/linear0/kernel"]
    assert kernel.shape == (5, 4)
    np.testing.assert_array_equal(kernel[:3], original)
    assert not kernel[3:].any()
    assert (
        action_conditioned_cost_weight_norm(
            migrated,
            feature_dimension=3,
            enabled=True,
            array_module=np,
        )
        == 0.0
    )


def test_action_conditioned_reward_head_migration_preserves_predictions() -> None:
    import numpy as np

    original = np.arange(12, dtype=np.float32).reshape(3, 4)
    params = {"roadside_world_model/rew/mlp/linear0/kernel": original}

    migrated, changed = migrate_action_conditioned_reward_head(
        params,
        feature_dimension=3,
        action_dimension=2,
        enabled=True,
        array_module=np,
    )

    assert changed
    kernel = migrated["roadside_world_model/rew/mlp/linear0/kernel"]
    assert kernel.shape == (5, 4)
    np.testing.assert_array_equal(kernel[:3], original)
    assert not kernel[3:].any()
    assert (
        action_conditioned_reward_weight_norm(
            migrated,
            feature_dimension=3,
            enabled=True,
            array_module=np,
        )
        == 0.0
    )


def test_reward_semantics_migration_resets_only_immediate_reward_head() -> None:
    reward_key = "roadside_world_model/rew/mlp/linear0/kernel"
    dynamics_key = "roadside_world_model/dyn/kernel"
    params = {
        reward_key: np.ones((5, 4), np.float32),
        dynamics_key: np.ones((2, 2), np.float32),
    }
    template = {
        reward_key: np.zeros((5, 4), np.float32),
        dynamics_key: np.zeros((2, 2), np.float32),
    }

    migrated, changed = reset_reward_head_for_semantics(
        params,
        template,
        force_reset=True,
    )

    assert changed
    np.testing.assert_array_equal(migrated[reward_key], template[reward_key])
    np.testing.assert_array_equal(migrated[dynamics_key], params[dynamics_key])


def test_action_conditioning_migration_requires_nonzero_bounded_weights() -> None:
    initial = {
        "total_model_loss": 3.0,
        "reward_loss": 2.0,
        "active_reward_mae": 1.0,
        "active_reward_mean_calibration_error": 0.4,
        "safety_priority_safety_event_reward_loss": 4.0,
        "safety_priority_safety_event_reward_mae": 1.0,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.8,
        "safety_priority_cost_loss": 0.05,
        "cost_action_weight_norm": 0.0,
    }
    candidate = {
        **initial,
        "total_model_loss": 3.2,
        "reward_loss": 2.2,
        "safety_priority_safety_event_reward_loss": 3.8,
        "safety_priority_cost_loss": 0.055,
        "cost_action_weight_norm": 0.1,
    }

    assert _action_conditioning_migration_candidate_admissible(candidate, initial)
    assert not _action_conditioning_migration_candidate_admissible(
        {**candidate, "cost_action_weight_norm": 0.0}, initial
    )
    assert not _action_conditioning_migration_candidate_admissible(
        {**candidate, "safety_priority_cost_loss": 0.07}, initial
    )


def test_active_action_positions_find_safe_option_windows() -> None:
    import numpy as np

    dataset = {
        "starts": {"train": [0, 3, 6], "validation": []},
        "sequence_length": 2,
        "arrays": {
            "joint_action_mask": np.asarray(
                [[0.0] * 32, [1.0] + [0.0] * 31] + [[0.0] * 32] * 6,
                np.float32,
            )
        },
    }

    assert _active_action_positions(dataset, "train") == [0]


def test_stratified_validation_forces_priority_window_into_each_episode() -> None:
    import numpy as np

    dataset = {
        "starts": {"train": [], "validation": list(range(12))},
        "sequence_length": 1,
        "arrays": {
            "episode_id": np.asarray([10] * 6 + [20] * 6, np.int32),
            "reward": np.zeros(12, np.float32),
            "trajectory_feasibility_rejection_count": np.asarray(
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], np.int32
            ),
        },
    }

    selected = _stratified_validation_positions(dataset, 4)

    assert 0 in selected
    assert 11 in selected


def test_training_sampler_guarantees_requested_priority_share() -> None:
    import numpy as np

    positions, guaranteed = _sample_training_positions(
        np.random.default_rng(7),
        available_count=100,
        priority_positions=[3, 9],
        batch_size=16,
        priority_fraction=0.25,
    )

    assert guaranteed == 4
    assert len(positions) == 16
    assert sum(int(value) in {3, 9} for value in positions) >= 4


def test_training_sampler_guarantees_independent_active_action_share() -> None:
    import numpy as np

    positions, safety_count, active_count = _sample_dual_priority_training_positions(
        np.random.default_rng(7),
        available_count=100,
        safety_positions=[3, 9],
        active_positions=[20, 21],
        batch_size=16,
        safety_fraction=0.25,
        active_fraction=0.5,
    )

    assert len(positions) == 16
    assert safety_count == 4
    assert active_count == 8
    assert sum(int(value) in {20, 21} for value in positions) >= 8


def test_training_sampler_guarantees_causal_countertrend_share() -> None:
    import numpy as np

    positions, safety_count, causal_count, active_count = (
        _sample_triple_priority_training_positions(
            np.random.default_rng(7),
            available_count=100,
            safety_positions=[3, 9],
            causal_positions=[30, 31],
            active_positions=[20, 21],
            batch_size=16,
            safety_fraction=0.25,
            causal_fraction=0.5,
            active_fraction=0.25,
        )
    )

    assert len(positions) == 16
    assert (safety_count, causal_count, active_count) == (4, 8, 4)
    assert sum(int(value) in {30, 31} for value in positions) >= 8


def test_training_sampler_balances_both_causal_residual_directions() -> None:
    import numpy as np

    positions, safety_count, countertrend_count, boundary_count, active_count = (
        _sample_quadruple_priority_training_positions(
            np.random.default_rng(7),
            available_count=100,
            safety_positions=[3, 9],
            countertrend_positions=[30, 31],
            boundary_positions=[40, 41],
            active_positions=[20, 21],
            batch_size=20,
            safety_fraction=0.10,
            countertrend_fraction=0.30,
            boundary_fraction=0.30,
            active_fraction=0.30,
        )
    )

    assert len(positions) == 20
    assert (
        safety_count,
        countertrend_count,
        boundary_count,
        active_count,
    ) == (2, 6, 6, 6)
    assert sum(int(value) in {30, 31} for value in positions) >= 6
    assert sum(int(value) in {40, 41} for value in positions) >= 6


def test_training_sampler_preserves_atomic_causal_focus_offsets() -> None:
    import numpy as np

    (
        positions,
        countertrend_offsets,
        boundary_offsets,
        safety_count,
        countertrend_count,
        boundary_count,
        active_count,
    ) = _sample_focal_priority_training_positions(
        np.random.default_rng(7),
        available_count=100,
        safety_positions=[3, 9],
        countertrend_samples=[(30, 7, 37), (31, 9, 40)],
        boundary_samples=[(40, 11, 51), (41, 13, 54)],
        active_positions=[20, 21],
        batch_size=20,
        safety_fraction=0.10,
        countertrend_fraction=0.30,
        boundary_fraction=0.30,
        active_fraction=0.30,
    )

    assert len(positions) == 20
    assert (safety_count, countertrend_count, boundary_count, active_count) == (
        2,
        6,
        6,
        6,
    )
    assert np.sum(countertrend_offsets >= 0) == 6
    assert np.sum(boundary_offsets >= 0) == 6
    assert set(countertrend_offsets[countertrend_offsets >= 0]) <= {7, 9}
    assert set(boundary_offsets[boundary_offsets >= 0]) <= {11, 13}
    assert not np.any((countertrend_offsets >= 0) & (boundary_offsets >= 0))


def test_training_sampler_small_priority_share_is_unbiased_across_batches() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    batch_size = 8
    batch_count = 10_000
    priority_count = sum(
        _sample_training_positions(
            rng,
            available_count=100,
            priority_positions=[3, 9],
            batch_size=batch_size,
            priority_fraction=0.01,
        )[1]
        for _ in range(batch_count)
    )

    observed_fraction = priority_count / (batch_count * batch_size)
    assert 0.008 <= observed_fraction <= 0.012


def test_safety_validation_samples_each_unique_event_once_with_causal_context() -> None:
    import numpy as np

    dataset = {
        "starts": {"train": [], "validation": list(range(7))},
        "sequence_length": 4,
        "arrays": {
            "episode_id": np.zeros(10, np.int32),
            "reward": np.zeros(10, np.float32),
            "safety_event_mask": np.asarray(
                [False, False, False, True, False, True, False, False, False, False]
            ),
        },
    }

    samples = _unique_safety_validation_samples(dataset, 8)

    assert [sample[2] for sample in samples] == [3, 5]
    assert len({sample[2] for sample in samples}) == len(samples)
    assert all(position >= 0 and 0 <= offset < 4 for position, offset, _ in samples)
    assert all(
        dataset["starts"]["validation"][position] + offset == event_row
        for position, offset, event_row in samples
    )


def test_roadside_resume_allows_only_optimizer_curriculum_changes() -> None:
    previous = {
        "observation_dimension": 328,
        "model_learning_rate": 1.0e-4,
        "active_reward_loss_weight": 5.0,
    }
    assert _resume_config_compatible(
        previous,
        {
            "observation_dimension": 328,
            "model_learning_rate": 5.0e-5,
            "active_reward_loss_weight": 5.0,
        },
    )
    assert not _resume_config_compatible(
        previous,
        {
            "observation_dimension": 329,
            "model_learning_rate": 5.0e-5,
            "active_reward_loss_weight": 5.0,
        },
    )
    assert _resume_config_compatible(
        previous,
        {
            "observation_dimension": 328,
            "model_learning_rate": 5.0e-5,
            "active_reward_loss_weight": 16.0,
        },
    )
    assert _resume_config_compatible(
        previous,
        {
            "observation_dimension": 328,
            "model_learning_rate": 5.0e-5,
            "active_reward_loss_weight": 5.0,
            "safety_event_reward_loss_weight": 5.0,
            "positive_cost_loss_weight": 4.0,
        },
    )
    assert not _resume_config_compatible(
        {**previous, "hidden_dimension": 512},
        {
            "observation_dimension": 328,
            "model_learning_rate": 5.0e-5,
            "active_reward_loss_weight": 5.0,
            "hidden_dimension": 256,
        },
    )
    assert _resume_config_compatible(
        previous,
        {**previous, "cost_action_conditioned": True},
    )
    assert not _resume_config_compatible(
        {**previous, "cost_action_conditioned": True},
        previous,
    )
    assert _resume_config_compatible(
        previous,
        {**previous, "reward_action_conditioned": True},
    )
    assert not _resume_config_compatible(
        {**previous, "reward_action_conditioned": True},
        previous,
    )
    assert _resume_config_compatible(
        previous,
        {**previous, "option_reward_head": True},
    )
    assert not _resume_config_compatible(
        {**previous, "option_reward_head": True},
        previous,
    )
    assert _resume_config_compatible(
        previous,
        {**previous, "option_advantage_head": True},
    )
    assert not _resume_config_compatible(
        {**previous, "option_advantage_head": True},
        previous,
    )
    assert _resume_config_compatible(
        {**previous, "option_reward_action_scale": 1.0},
        {**previous, "option_reward_action_scale": 16.0},
    )
    assert not _resume_config_compatible(
        {**previous, "option_reward_action_scale": 16.0},
        {**previous, "option_reward_action_scale": 1.0},
    )
    assert _resume_config_compatible(
        previous,
        {**previous, "option_action_semantic_canonicalization": True},
    )
    assert not _resume_config_compatible(
        {**previous, "option_action_semantic_canonicalization": True},
        previous,
    )
    semantic = {**previous, "option_action_semantic_canonicalization": True}
    assert _resume_config_compatible(
        semantic,
        {**semantic, "option_state_action_interaction": True},
    )
    assert not _resume_config_compatible(
        {**semantic, "option_state_action_interaction": True},
        semantic,
    )
    assert _resume_config_compatible(
        previous,
        {
            **previous,
            "option_cost_head": True,
            "option_cost_state_conditioned": True,
        },
    )
    assert not _resume_config_compatible(
        {
            **previous,
            "option_cost_head": True,
            "option_cost_state_conditioned": True,
        },
        previous,
    )


def test_v26_replay_transfer_requires_frozen_execution_dynamics() -> None:
    manifest = {
        "schema_version": V26_REPLAY_SCHEMA,
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "world_model_reward_key": "model_reward",
        "teacher_target_count": 0,
        "projected_action_target_count": 0,
        "raw_actor_action_count": 1,
        "transition_count": 1,
        "execution_dynamics_contract": V26_EXECUTION_DYNAMICS_CONTRACT,
    }
    assert _online_replay_transfer_allowed(manifest)

    manifest["execution_dynamics_contract"] = {
        "moving_irreversible_fallback": "sumo_native_until_entry_or_clearance"
    }
    assert not _online_replay_transfer_allowed(manifest)


def test_v39_replay_transfer_requires_vehicle_option_safety_credit() -> None:
    manifest = {
        "schema_version": V39_REPLAY_SCHEMA,
        "model_reward_semantics": V39_MODEL_REWARD_SEMANTICS,
        "raw_actor_action_is_world_model_input": False,
        "decoded_semantic_action_is_world_model_input": True,
        "executed_action_is_actor_target": False,
        "teacher_target_count": 0,
        "behavior_cloning_loss_enabled": False,
        "projected_action_nll_enabled": False,
        "policy_failures_retained": True,
        "post_episode_safety_credit_semantics": (
            V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
        ),
        "option_reward_target_key": "option_return_target",
        "option_return_semantics": V39_OPTION_RETURN_SEMANTICS,
        "option_return_horizon_steps": V39_OPTION_RETURN_HORIZON_STEPS,
        "option_return_discount": V39_OPTION_RETURN_DISCOUNT,
        "option_return_normalized_by_discount_mass": True,
        "option_advantage_semantics": V39_OPTION_ADVANTAGE_SEMANTICS,
        "option_advantage_target_key": "option_advantage_target",
        "option_advantage_reference_action_key": "option_reference_action",
        "option_advantage_mask_key": "option_advantage_mask",
        "option_advantage_pair_count": 1,
        "transition_count": 1,
    }
    assert _online_replay_transfer_allowed(manifest)

    old_schema = {
        **manifest,
        "schema_version": "roadside_v39_all_policy_outcomes_replay_v1",
    }
    assert not _online_replay_transfer_allowed(old_schema)

    missing_vehicle_credit = {
        key: value
        for key, value in manifest.items()
        if key != "post_episode_safety_credit_semantics"
    }
    assert not _online_replay_transfer_allowed(missing_vehicle_credit)


def test_v39_model_parameter_transfer_allows_initial_zero_option_pairs() -> None:
    """A fresh online stage may adapt RSSM before matched options exist."""

    manifest = {
        "schema_version": V39_REPLAY_SCHEMA,
        "model_reward_semantics": V39_MODEL_REWARD_SEMANTICS,
        "raw_actor_action_is_world_model_input": False,
        "decoded_semantic_action_is_world_model_input": True,
        "executed_action_is_actor_target": False,
        "teacher_target_count": 0,
        "behavior_cloning_loss_enabled": False,
        "projected_action_nll_enabled": False,
        "policy_failures_retained": True,
        "post_episode_safety_credit_semantics": (
            V39_POST_EPISODE_SAFETY_CREDIT_SEMANTICS
        ),
        "option_reward_target_key": "option_return_target",
        "option_return_semantics": V39_OPTION_RETURN_SEMANTICS,
        "option_return_horizon_steps": V39_OPTION_RETURN_HORIZON_STEPS,
        "option_return_discount": V39_OPTION_RETURN_DISCOUNT,
        "option_return_normalized_by_discount_mass": True,
        "option_advantage_semantics": V39_OPTION_ADVANTAGE_SEMANTICS,
        "option_advantage_target_key": "option_advantage_target",
        "option_advantage_reference_action_key": "option_reference_action",
        "option_advantage_mask_key": "option_advantage_mask",
        "option_advantage_pair_count": 0,
        "transition_count": 10,
    }
    assert _model_parameter_transfer_allowed(manifest)
    assert not _online_replay_transfer_allowed(manifest)

    manifest["policy_failures_retained"] = False
    assert not _model_parameter_transfer_allowed(manifest)


def test_roadside_checkpoint_selection_cannot_hide_reward_head_regression() -> None:
    initial = {
        "total_model_loss": 10.0,
        "reward_loss": 5.0,
        "active_reward_mean_calibration_error": 5.0,
    }
    reconstruction_only = {
        "total_model_loss": 2.0,
        "reward_loss": 5.5,
        "active_reward_mean_calibration_error": 10.0,
    }
    control_usable = {
        "total_model_loss": 2.5,
        "reward_loss": 2.0,
        "active_reward_mean_calibration_error": 2.0,
    }

    assert _validation_selection_score(
        control_usable, initial
    ) < _validation_selection_score(reconstruction_only, initial)


def test_world_selection_ignores_audit_only_option_heads_for_base_actor() -> None:
    initial = {
        "total_model_loss": 10.0,
        "reward_loss": 5.0,
        "active_reward_mean_calibration_error": 1.0,
        "option_cost_loss": 1.0,
        "option_cost_active_prediction_mae": 1.0,
        "option_reward_loss": 1.0,
        "option_reward_active_prediction_mae": 1.0,
        "option_reward_active_mean_calibration_error": 1.0,
        "option_advantage_loss": 1.0,
        "option_advantage_prediction_mae": 1.0,
    }
    candidate = {
        **initial,
        "total_model_loss": 9.0,
        "reward_loss": 4.5,
        "active_reward_mean_calibration_error": 0.9,
        "option_cost_loss": 2.0,
        "option_cost_active_prediction_mae": 2.0,
        "option_reward_loss": 2.0,
        "option_reward_active_prediction_mae": 2.0,
        "option_reward_active_mean_calibration_error": 2.0,
        "option_advantage_loss": 2.0,
        "option_advantage_prediction_mae": 2.0,
    }

    assert _validation_selection_score(
        candidate,
        initial,
        include_option_metrics=False,
    ) < _validation_selection_score(
        initial,
        initial,
        include_option_metrics=False,
    )
    assert _validation_selection_score(
        candidate,
        initial,
        include_option_metrics=True,
    ) > _validation_selection_score(
        initial,
        initial,
        include_option_metrics=True,
    )


def test_world_selection_uses_only_option_heads_consumed_by_actor() -> None:
    initial = {
        "total_model_loss": 1.0,
        "reward_loss": 1.0,
        "active_reward_mean_calibration_error": 0.2,
        "option_cost_loss": 1.0,
        "option_cost_active_prediction_mae": 1.0,
        "option_reward_loss": 1.0,
        "option_reward_active_prediction_mae": 1.0,
        "option_reward_active_mean_calibration_error": 1.0,
        "option_advantage_loss": 1.0,
        "option_advantage_prediction_mae": 1.0,
    }
    candidate = {
        **initial,
        "option_cost_loss": 0.8,
        "option_cost_active_prediction_mae": 0.8,
        "option_reward_loss": 1.2,
        "option_reward_active_prediction_mae": 1.2,
        "option_reward_active_mean_calibration_error": 1.2,
        "option_advantage_loss": 1.2,
        "option_advantage_prediction_mae": 1.2,
    }

    assert _validation_selection_score(
        candidate,
        initial,
        include_option_metrics=True,
        include_option_reward_metrics=False,
        include_option_advantage_metrics=False,
    ) < _validation_selection_score(
        initial,
        initial,
        include_option_metrics=True,
        include_option_reward_metrics=False,
        include_option_advantage_metrics=False,
    )


def test_world_selection_prefers_attributed_positive_option_risk_progress() -> None:
    positive_key = "safety_priority_safety_event_option_cost_positive_prediction_mae"
    initial = {
        "total_model_loss": 1.0,
        "reward_loss": 1.0,
        "active_reward_mean_calibration_error": 1.0,
        "option_cost_loss": 1.0,
        "option_cost_active_prediction_mae": 1.0,
        positive_key: 1.0,
    }
    risk_sensitive = {
        **initial,
        "option_cost_loss": 1.2,
        "option_cost_active_prediction_mae": 1.2,
        positive_key: 0.5,
    }

    assert _validation_selection_score(
        risk_sensitive,
        initial,
        include_option_metrics=True,
    ) < _validation_selection_score(
        initial,
        initial,
        include_option_metrics=True,
    )


def test_online_adaptation_candidate_requires_bounded_pareto_improvement() -> None:
    initial = {
        "total_model_loss": 2.1,
        "reward_loss": 0.96,
        "active_reward_mae": 1.73,
        "active_reward_mean_calibration_error": 0.13,
        "safety_priority_safety_event_reward_loss": 6.7,
        "safety_priority_safety_event_reward_mae": 49.8,
        "safety_priority_safety_event_reward_mean_calibration_error": 49.8,
        "safety_priority_cost_loss": 0.10,
    }
    candidate = {
        "total_model_loss": 2.08,
        "reward_loss": 0.961,
        "active_reward_mae": 1.85,
        "active_reward_mean_calibration_error": 0.27,
        "safety_priority_safety_event_reward_loss": 6.3,
        "safety_priority_safety_event_reward_mae": 49.6,
        "safety_priority_safety_event_reward_mean_calibration_error": 49.6,
        "safety_priority_cost_loss": 0.09,
    }

    assert _online_adaptation_candidate_admissible(candidate, initial)
    assert not _online_adaptation_candidate_admissible(
        {**candidate, "active_reward_mean_calibration_error": 0.29}, initial
    )
    assert not _online_adaptation_candidate_admissible(
        {**candidate, "safety_priority_safety_event_reward_loss": 6.68}, initial
    )
    assert not _online_adaptation_candidate_admissible(
        {**candidate, "safety_priority_cost_loss": 0.101}, initial
    )
    cost_only_candidate = {
        **candidate,
        "safety_priority_safety_event_reward_loss": initial[
            "safety_priority_safety_event_reward_loss"
        ],
    }
    assert _online_adaptation_candidate_admissible(
        cost_only_candidate,
        initial,
        maximum_safety_reward_loss_ratio=1.0,
    )


def test_online_adaptation_gates_cost_events_not_conditional_efficiency_reward() -> (
    None
):
    initial = {
        "total_model_loss": 4.0,
        "reward_loss": 1.7,
        "active_reward_mae": 0.8,
        "active_reward_mean_calibration_error": 0.2,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 0.8,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.01,
        "safety_priority_cost_loss": 0.12,
        "safety_priority_safety_event_cost_loss": 0.20,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.40,
    }
    candidate = {
        **initial,
        "total_model_loss": 3.9,
        # Risk occurrence does not change the six-component efficiency target.
        # This conditional diagnostic may fluctuate while the true cost target
        # must improve.
        "safety_priority_safety_event_reward_loss": 2.08,
        "safety_priority_safety_event_reward_mae": 0.82,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.03,
        "safety_priority_cost_loss": 0.10,
        "safety_priority_safety_event_cost_loss": 0.18,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.39,
    }

    assert _online_adaptation_candidate_admissible(candidate, initial)
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_cost_loss": 0.1995,
        },
        initial,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_positive_cost_prediction_mae": 0.401,
        },
        initial,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_reward_loss": 2.101,
        },
        initial,
    )


def test_validation_selection_uses_focal_cost_metrics_when_available() -> None:
    initial = {
        "total_model_loss": 4.0,
        "reward_loss": 1.7,
        "active_reward_mean_calibration_error": 0.2,
        "active_cost_prediction_mae": 0.25,
        "safety_priority_cost_loss": 0.12,
        "safety_priority_safety_event_cost_loss": 0.20,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.40,
    }
    safer = {
        **initial,
        "safety_priority_cost_loss": 0.10,
        "safety_priority_safety_event_cost_loss": 0.16,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.35,
    }

    assert _validation_selection_score(
        safer, initial, include_option_metrics=False
    ) < _validation_selection_score(initial, initial, include_option_metrics=False)


def test_hurdle_online_gate_checks_occurrence_and_conditional_severity() -> None:
    initial = {
        "total_model_loss": 5.0,
        "reward_loss": 1.7,
        "active_reward_mae": 0.8,
        "active_reward_mean_calibration_error": 0.2,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 0.8,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.01,
        "safety_priority_cost_loss": 1.0,
        "safety_priority_safety_event_cost_loss": 0.20,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.40,
        "safety_priority_safety_event_cost_occurrence_loss": 0.70,
        "safety_priority_safety_event_positive_cost_severity_mae": 0.30,
    }
    candidate = {
        **initial,
        "total_model_loss": 4.8,
        "safety_priority_cost_loss": 0.9,
        "safety_priority_safety_event_cost_loss": 0.18,
        # Expected realized-positive error can rise as occurrence probability
        # becomes calibrated; conditional severity itself may not regress.
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.50,
        "safety_priority_safety_event_cost_occurrence_loss": 0.65,
        "safety_priority_safety_event_positive_cost_severity_mae": 0.29,
    }

    assert _online_adaptation_candidate_admissible(candidate, initial)
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_cost_occurrence_loss": 0.699,
        },
        initial,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_positive_cost_severity_mae": 0.301,
        },
        initial,
    )
    # The expected cost is the product of the two primary hurdle heads. Once
    # occurrence improves and severity is non-inferior, that product need only
    # remain non-inferior instead of independently improving by another 0.5%.
    assert _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_cost_loss": 0.1998,
        },
        initial,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_cost_loss": 0.2001,
        },
        initial,
    )


def test_reward_only_adaptation_allows_only_numerical_frozen_cost_drift() -> None:
    initial = {
        "total_model_loss": 5.0,
        "reward_loss": 1.7,
        "active_reward_mae": 0.8,
        "active_reward_mean_calibration_error": 0.7,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 0.8,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.08,
        "safety_priority_cost_loss": 1.0,
        "safety_priority_safety_event_cost_loss": 0.20,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.40,
        "safety_priority_safety_event_cost_occurrence_loss": 0.70,
        "safety_priority_safety_event_positive_cost_severity_mae": 0.30,
    }
    candidate = {
        **initial,
        "total_model_loss": 4.8,
        "reward_loss": 1.6,
        "active_reward_mae": 0.7,
        "active_reward_mean_calibration_error": 0.5,
        "safety_priority_safety_event_reward_loss": 1.9,
    }

    assert not _online_adaptation_candidate_admissible(candidate, initial)
    assert _online_adaptation_candidate_admissible(
        candidate,
        initial,
        frozen_cost_heads=True,
    )
    assert _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_cost_loss": 1.0 + 5.0e-7,
            "safety_priority_safety_event_cost_loss": 0.20 + 5.0e-7,
            "safety_priority_safety_event_cost_occurrence_loss": 0.70 + 5.0e-7,
        },
        initial,
        frozen_cost_heads=True,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_cost_occurrence_loss": 0.7001,
        },
        initial,
        frozen_cost_heads=True,
    )


def test_reward_action_calibration_review_uses_its_trainable_causal_metrics() -> None:
    initial = {
        "total_model_loss": 2.0,
        "reward_loss": 0.60,
        "active_reward_mae": 0.17,
        "active_reward_mean_calibration_error": 0.071,
        "safety_priority_safety_event_reward_loss": 0.16,
        "safety_priority_safety_event_reward_mae": 0.32,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.01,
        "safety_priority_cost_loss": 0.70,
    }
    calibrated = {
        **initial,
        "total_model_loss": 2.001,
        "reward_loss": 0.599,
        "active_reward_mae": 0.114,
        "active_reward_mean_calibration_error": 0.001,
        "safety_priority_safety_event_reward_loss": 0.15,
        "actor_imagination_transfer_admissible": True,
    }
    initial_score = _validation_selection_score(
        initial,
        initial,
        include_safety_priority_metrics=False,
        include_option_metrics=False,
    )

    assert not _online_adaptation_review_improved(
        enabled=True,
        best_step=50,
        start_step=0,
        # Sparse action-head updates cannot move the aggregate score by 0.5%.
        best_validation_score=0.999 * initial_score,
        best_validation_metrics=calibrated,
        initial_validation=initial,
        include_safety_priority_metrics=False,
        include_option_metrics=False,
        frozen_cost_heads=True,
    )
    assert _online_adaptation_review_improved(
        enabled=True,
        best_step=50,
        start_step=0,
        best_validation_score=0.999 * initial_score,
        best_validation_metrics=calibrated,
        initial_validation=initial,
        include_safety_priority_metrics=False,
        include_option_metrics=False,
        frozen_cost_heads=True,
        reward_action_calibration_only=True,
    )
    assert not _online_adaptation_review_improved(
        enabled=True,
        best_step=50,
        start_step=0,
        best_validation_score=0.999 * initial_score,
        best_validation_metrics={
            **calibrated,
            "active_reward_mean_calibration_error": 0.072,
        },
        initial_validation=initial,
        include_safety_priority_metrics=False,
        include_option_metrics=False,
        frozen_cost_heads=True,
        reward_action_calibration_only=True,
    )


def test_hurdle_gate_bounds_conditional_efficiency_without_replacing_risk() -> None:
    initial = {
        "total_model_loss": 5.270979,
        "reward_loss": 1.649854,
        "active_reward_mae": 0.731755,
        "active_reward_mean_calibration_error": 0.172324,
        "safety_priority_safety_event_reward_loss": 2.101143,
        "safety_priority_safety_event_reward_mae": 0.812950,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.002531,
        "safety_priority_cost_loss": 0.824368,
        "safety_priority_safety_event_cost_loss": 0.165886,
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.6626,
        "safety_priority_safety_event_cost_occurrence_loss": 0.782332,
        "safety_priority_safety_event_positive_cost_severity_mae": 0.322520,
    }
    candidate = {
        **initial,
        "total_model_loss": 4.981860,
        "reward_loss": 1.652345,
        "active_reward_mae": 0.801171,
        "active_reward_mean_calibration_error": 0.035610,
        "safety_priority_safety_event_reward_loss": 2.077491,
        "safety_priority_safety_event_reward_mae": 0.868974,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.085620,
        "safety_priority_cost_loss": 0.541591,
        "safety_priority_safety_event_cost_loss": 0.150624,
        # Expected cost on realized-positive rows is not a conditional-severity
        # estimate. The two hurdle diagnostics below are the safety contract.
        "safety_priority_safety_event_positive_cost_prediction_mae": 0.6351,
        "safety_priority_safety_event_cost_occurrence_loss": 0.658767,
        "safety_priority_safety_event_positive_cost_severity_mae": 0.155547,
    }

    assert _online_adaptation_candidate_admissible(candidate, initial)
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_reward_mae": 1.001,
        },
        initial,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_reward_mean_calibration_error": 0.1001,
        },
        initial,
    )
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_cost_occurrence_loss": 0.79,
        },
        initial,
    )


def test_online_checkpoint_selection_prioritizes_actor_usable_candidate() -> None:
    assert _validation_candidate_preferred_for_actor(
        candidate_bounded=True,
        candidate_score=0.80,
        candidate_actor_admissible=True,
        incumbent_score=0.70,
        incumbent_actor_admissible=False,
    )
    assert not _validation_candidate_preferred_for_actor(
        candidate_bounded=True,
        candidate_score=0.60,
        candidate_actor_admissible=False,
        incumbent_score=0.70,
        incumbent_actor_admissible=True,
    )


def test_online_checkpoint_selection_keeps_pareto_and_score_bounds() -> None:
    assert not _validation_candidate_preferred_for_actor(
        candidate_bounded=False,
        candidate_score=0.40,
        candidate_actor_admissible=True,
        incumbent_score=0.70,
        incumbent_actor_admissible=False,
    )
    assert _validation_candidate_preferred_for_actor(
        candidate_bounded=True,
        candidate_score=0.69,
        candidate_actor_admissible=True,
        incumbent_score=0.70,
        incumbent_actor_admissible=True,
    )
    assert not _validation_candidate_preferred_for_actor(
        candidate_bounded=True,
        candidate_score=0.71,
        candidate_actor_admissible=False,
        incumbent_score=0.70,
        incumbent_actor_admissible=False,
    )


def test_actor_holdout_recertification_requires_large_independent_evidence() -> None:
    metrics = {
        "reward_loss": 1.0,
        "active_reward_mae": 0.5,
        "active_reward_mean_calibration_error": 0.2,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 0.8,
        "cost_loss": 0.05,
        "active_cost_prediction_mae": 0.18,
        "safety_priority_cost_loss": 0.08,
        "safety_priority_active_cost_prediction_mae": 0.22,
    }
    run = {
        "start_step": 100,
        "best_step": 100,
        "completed_updates": 300,
        "best_checkpoint_post_update": False,
        "best_checkpoint": {"global_step": 100, "replay_sha256": "new"},
        "checkpoint_selection_contract": (
            "actor_ready_bounded_pareto_online_adaptation"
        ),
        "compatible_online_replay_transfer_applied": True,
        "resume_source_replay_sha256": "old",
        "training_replay_sha256": "new",
        "validation_sample_count": 1024,
        "validation_episode_count": 4,
        "safety_priority_validation_sample_count": 96,
        "validation_sequence_overlap_count": 0,
        "validation_strategy": "independent_seed",
        "training_seeds": [7, 13],
        "validation_seeds": [42, 73],
        "seed42_training_sample_count": 0,
        "validation_selection_sha256": "validation",
        "safety_priority_validation_selection_sha256": "safety",
        "initial_checkpoint_was_structurally_untrained": False,
        "all_hard_errors_zero": True,
        "best_actor_imagination_transfer_admissible": True,
        "initial_validation": metrics,
    }

    assert actor_imagination_holdout_recertification_admissible(run)
    assert not actor_imagination_holdout_recertification_admissible(
        {**run, "validation_sample_count": 1023}
    )
    assert not actor_imagination_holdout_recertification_admissible(
        {**run, "validation_seeds": [13, 73]}
    )
    assert not actor_imagination_holdout_recertification_admissible(
        {**run, "option_reward_head_migrated": True}
    )


def test_actor_reward_calibration_gate_is_scale_aware_and_action_sensitive() -> None:
    metrics = {
        "reward_loss": 1.55,
        "active_reward_mae": 0.65,
        "active_reward_mean_calibration_error": 0.31,
        "safety_priority_safety_event_reward_loss": 2.1,
        "safety_priority_safety_event_reward_mae": 0.62,
        "cost_loss": 0.06,
        "active_cost_prediction_mae": 0.18,
        "safety_priority_cost_loss": 0.09,
        "safety_priority_active_cost_prediction_mae": 0.19,
        "reward_action_weight_norm": 0.04,
    }

    assert actor_imagination_transfer_baseline_admissible(metrics)
    assert not actor_imagination_transfer_baseline_admissible(
        {**metrics, "active_reward_mean_calibration_error": 0.326}
    )
    assert not actor_imagination_transfer_baseline_admissible(
        {**metrics, "reward_action_weight_norm": 0.0}
    )


def test_actor_reward_calibration_gate_uses_unique_action_uncertainty() -> None:
    metrics = {
        "reward_loss": 1.0,
        "active_reward_mae": 0.528,
        "active_reward_mean_calibration_error": 0.40,
        "active_reward_unique_transition_count": 32.0,
        "safety_priority_safety_event_reward_loss": 1.0,
        "safety_priority_safety_event_reward_mae": 0.5,
        "cost_loss": 0.05,
        "active_cost_prediction_mae": 0.18,
        "safety_priority_cost_loss": 0.08,
        "safety_priority_active_cost_prediction_mae": 0.22,
        "reward_action_weight_norm": 0.04,
    }

    assert actor_imagination_transfer_baseline_admissible(metrics)
    assert not actor_imagination_transfer_baseline_admissible(
        {**metrics, "active_reward_unique_transition_count": 31.0}
    )
    assert not actor_imagination_transfer_baseline_admissible(
        {**metrics, "active_reward_unique_transition_count": 1024.0}
    )


def test_actor_reward_calibration_gate_accepts_sparse_scale_aware_error_above_half() -> (
    None
):
    metrics = {
        "reward_loss": 1.03,
        "active_reward_mae": 1.141,
        "active_reward_mean_calibration_error": 0.799,
        "active_reward_unique_transition_count": 76.0,
        "safety_priority_safety_event_reward_loss": 1.16,
        "safety_priority_safety_event_reward_mae": 0.44,
        "cost_occurrence_loss": 0.29,
        "active_cost_prediction_mae": 0.15,
        "safety_priority_active_cost_prediction_mae": 0.18,
        "safety_priority_safety_event_cost_prediction_mae": 0.15,
        "reward_action_weight_norm": 22.0,
    }

    # 0.799 is below 0.5 * MAE + 1.96 * MAE / sqrt(76) ~= 0.827.
    assert actor_imagination_transfer_baseline_admissible(
        metrics,
        include_option_metrics=False,
    )
    assert not actor_imagination_transfer_baseline_admissible(
        {**metrics, "active_reward_mean_calibration_error": 0.83},
        include_option_metrics=False,
    )


def test_sparse_stage_actor_transfer_does_not_require_disabled_safety_head() -> None:
    metrics = {
        "reward_loss": 0.5,
        "active_reward_mae": 0.32,
        "active_reward_mean_calibration_error": 0.07,
        "active_reward_unique_transition_count": 58.0,
        "cost_loss": 0.01,
        "active_cost_prediction_mae": 0.05,
        "reward_action_weight_norm": 0.04,
    }

    assert actor_imagination_transfer_baseline_admissible(
        metrics,
        include_safety_priority_metrics=False,
        include_option_metrics=False,
    )
    assert not actor_imagination_transfer_baseline_admissible(
        metrics,
        include_option_metrics=False,
    )


def test_actor_transfer_ignores_audit_only_option_cost_when_not_selected() -> None:
    metrics = {
        "reward_loss": 1.55,
        "active_reward_mae": 0.65,
        "active_reward_mean_calibration_error": 0.20,
        "safety_priority_safety_event_reward_loss": 2.1,
        "safety_priority_safety_event_reward_mae": 0.62,
        "cost_loss": 0.06,
        "active_cost_prediction_mae": 0.18,
        "safety_priority_cost_loss": 0.09,
        "safety_priority_active_cost_prediction_mae": 0.19,
        "reward_action_weight_norm": 0.04,
        "option_cost_loss": 0.12,
        "option_cost_active_prediction_mae": 0.29,
    }

    assert not actor_imagination_transfer_baseline_admissible(metrics)
    assert actor_imagination_transfer_baseline_admissible(
        metrics,
        include_option_metrics=False,
    )


def test_online_adaptation_allows_small_total_tradeoff_for_safety_gain() -> None:
    initial = {
        "total_model_loss": 3.10,
        "reward_loss": 1.88,
        "active_reward_mae": 0.86,
        "active_reward_mean_calibration_error": 0.28,
        "safety_priority_safety_event_reward_loss": 2.50,
        "safety_priority_safety_event_reward_mae": 0.92,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.74,
        "safety_priority_cost_loss": 0.10,
    }
    candidate = {
        **initial,
        "total_model_loss": 3.11,
        "safety_priority_safety_event_reward_loss": 2.47,
        "safety_priority_safety_event_reward_mae": 0.90,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.70,
    }

    assert _online_adaptation_candidate_admissible(candidate, initial)
    assert not _online_adaptation_candidate_admissible(
        {**candidate, "total_model_loss": 3.12}, initial
    )


def test_online_adaptation_reward_tradeoff_is_stage_bounded() -> None:
    initial = {
        "total_model_loss": 5.0,
        "reward_loss": 1.0,
        "active_reward_mae": 0.5,
        "active_reward_mean_calibration_error": 0.2,
        "safety_priority_safety_event_reward_loss": 1.0,
        "safety_priority_safety_event_reward_mae": 0.5,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.1,
        "safety_priority_cost_loss": 0.2,
    }
    candidate = {
        **initial,
        "total_model_loss": 4.9,
        "reward_loss": 1.01,
        "safety_priority_safety_event_reward_loss": 0.99,
        "safety_priority_cost_loss": 0.19,
    }

    assert not _online_adaptation_candidate_admissible(candidate, initial)
    assert _online_adaptation_candidate_admissible(
        candidate,
        initial,
        maximum_reward_loss_ratio=1.015,
    )


def test_online_adaptation_bounds_sparse_safety_calibration_noise() -> None:
    initial = {
        "total_model_loss": 5.69,
        "reward_loss": 1.76,
        "active_reward_mae": 1.49,
        "active_reward_mean_calibration_error": 0.049,
        "safety_priority_safety_event_reward_loss": 2.58,
        "safety_priority_safety_event_reward_mae": 1.67,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.295,
        "safety_priority_cost_loss": 0.100,
    }
    bounded = {
        **initial,
        "total_model_loss": 5.56,
        "reward_loss": 1.74,
        "safety_priority_safety_event_reward_loss": 2.54,
        "safety_priority_safety_event_reward_mae": 1.68,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.308,
        "safety_priority_cost_loss": 0.099,
    }

    assert _online_adaptation_candidate_admissible(bounded, initial)
    assert not _online_adaptation_candidate_admissible(
        {
            **bounded,
            "safety_priority_safety_event_reward_mean_calibration_error": 0.311,
        },
        initial,
    )


def test_online_adaptation_uses_absolute_bound_for_near_zero_safety_calibration() -> (
    None
):
    initial = {
        "total_model_loss": 5.0,
        "reward_loss": 1.0,
        "active_reward_mae": 0.5,
        "active_reward_mean_calibration_error": 0.1,
        "safety_priority_safety_event_reward_loss": 2.0,
        "safety_priority_safety_event_reward_mae": 0.8,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.005,
        "safety_priority_cost_loss": 0.1,
    }
    candidate = {
        **initial,
        "safety_priority_safety_event_reward_loss": 1.9,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.049,
    }

    assert _online_adaptation_candidate_admissible(candidate, initial)
    assert not _online_adaptation_candidate_admissible(
        {
            **candidate,
            "safety_priority_safety_event_reward_mean_calibration_error": 0.0501,
        },
        initial,
    )


def test_fresh_world_model_run_does_not_read_transfer_only_metrics() -> None:
    assert not _online_adaptation_review_improved(
        enabled=False,
        best_step=50,
        start_step=0,
        best_validation_score=0.25,
        best_validation_metrics={"total_model_loss": 1.0},
        initial_validation={"total_model_loss": 10.0},
    )


def test_cost_only_online_review_allows_frozen_reward_with_improved_cost() -> None:
    initial = {
        "total_model_loss": 3.0,
        "reward_loss": 0.93,
        "active_reward_mae": 0.53,
        "active_reward_mean_calibration_error": 0.21,
        "safety_priority_safety_event_reward_loss": 1.8,
        "safety_priority_safety_event_reward_mae": 0.46,
        "safety_priority_safety_event_reward_mean_calibration_error": 0.11,
        "safety_priority_cost_loss": 0.16,
        "active_cost_prediction_mae": 0.22,
    }
    candidate = {
        **initial,
        "total_model_loss": 2.8,
        "safety_priority_cost_loss": 0.13,
        "active_cost_prediction_mae": 0.18,
    }
    initial_score = _validation_selection_score(
        initial,
        initial,
        include_option_metrics=False,
    )

    assert _online_adaptation_review_improved(
        enabled=True,
        best_step=50,
        start_step=0,
        best_validation_score=0.9 * initial_score,
        best_validation_metrics=candidate,
        initial_validation=initial,
        include_option_metrics=False,
        maximum_safety_reward_loss_ratio=1.0,
    )
    assert not _online_adaptation_review_improved(
        enabled=True,
        best_step=50,
        start_step=0,
        best_validation_score=0.9 * initial_score,
        best_validation_metrics=candidate,
        initial_validation=initial,
        include_option_metrics=False,
    )


def test_safety_event_distribution_gate_requires_noninferior_calibration() -> None:
    key = "safety_priority_safety_event_reward_mean_calibration_error"
    initial = {key: 40.0}
    assert _safety_priority_event_calibration_noninferior({key: 39.99}, initial)
    assert not _safety_priority_event_calibration_noninferior({key: 40.01}, initial)
    assert _safety_priority_event_calibration_noninferior({}, {}, enabled=False)


def test_safety_event_calibration_uses_absolute_near_zero_bound() -> None:
    key = "safety_priority_safety_event_reward_mean_calibration_error"
    initial = {key: 0.0026}

    assert _safety_priority_event_calibration_noninferior({key: 0.0216}, initial)
    assert not _safety_priority_event_calibration_noninferior({key: 0.0501}, initial)


def test_formal_review_recomputes_distributional_safety_contract() -> None:
    initial = {
        "total_model_loss": 10.0,
        "reward_loss": 5.0,
        "active_reward_mae": 1.0,
        "active_reward_mean_calibration_error": 1.0,
        "safety_priority_safety_event_reward_loss": 5.0,
        "safety_priority_safety_event_reward_mae": 40.0,
        "safety_priority_safety_event_reward_mean_calibration_error": 40.0,
    }
    best = {
        "total_model_loss": 2.0,
        "reward_loss": 2.0,
        "active_reward_mae": 1.1,
        "active_reward_mean_calibration_error": 0.8,
        "safety_priority_safety_event_reward_loss": 4.8,
        "safety_priority_safety_event_reward_mae": 39.9,
        "safety_priority_safety_event_reward_mean_calibration_error": 39.9,
    }
    run = {
        "stage": "roadside_world_model_full_offline",
        "completed_updates": 500,
        "validation_early_stop_is_reviewable": True,
        "stop_reason": "validation_reward_aware_score_three_eval_worsening",
        "best_step": 75,
        "initial_validation": initial,
        "best_validation_metrics": best,
        "all_hard_errors_zero": True,
    }
    assert all(formal_world_model_review_checks(run).values())
    failed = formal_world_model_review_checks(
        {
            **run,
            "best_validation_metrics": {
                **best,
                "safety_priority_safety_event_reward_loss": 5.1,
            },
        }
    )
    assert not failed["safety_event_distribution_loss_improved_at_least_half_percent"]


def test_validation_candidate_cannot_trade_away_active_reward_mae_bound() -> None:
    initial = {"active_reward_mae": 1.0}
    assert _active_reward_mae_within_bound({"active_reward_mae": 1.25}, initial)
    assert not _active_reward_mae_within_bound({"active_reward_mae": 1.26}, initial)


def test_validation_active_reward_bound_is_stable_near_zero() -> None:
    initial = {"active_reward_mae": 0.05}
    assert _active_reward_mae_within_bound({"active_reward_mae": 0.5}, initial)
    assert not _active_reward_mae_within_bound({"active_reward_mae": 0.5011}, initial)


def test_validation_active_reward_calibration_uses_absolute_near_zero_bound() -> None:
    near_zero = {"active_reward_mean_calibration_error": 0.05}
    assert _active_reward_calibration_acceptable(
        {"active_reward_mean_calibration_error": 0.5}, near_zero
    )
    assert not _active_reward_calibration_acceptable(
        {"active_reward_mean_calibration_error": 0.5011}, near_zero
    )

    ordinary = {"active_reward_mean_calibration_error": 2.0}
    assert _active_reward_calibration_acceptable(
        {"active_reward_mean_calibration_error": 1.99}, ordinary
    )
    assert not _active_reward_calibration_acceptable(
        {"active_reward_mean_calibration_error": 1.991}, ordinary
    )


def test_validation_active_reward_mae_aggregates_by_active_rows() -> None:
    aggregate = _aggregate_validation_metrics(
        (
            (
                {
                    "total_model_loss": 4.0,
                    "active_reward_fraction": 0.0,
                    "active_reward_mae": 0.0,
                    "active_reward_target_mean": 0.0,
                    "active_reward_prediction_mean": 0.0,
                    "inactive_reward_mae": 1.0,
                },
                100,
            ),
            (
                {
                    "total_model_loss": 2.0,
                    "active_reward_fraction": 0.5,
                    "active_reward_mae": 2.0,
                    "active_reward_target_mean": -4.0,
                    "active_reward_prediction_mean": -2.0,
                    "inactive_reward_mae": 3.0,
                },
                100,
            ),
        )
    )

    assert aggregate["total_model_loss"] == 3.0
    assert aggregate["active_reward_fraction"] == 0.25
    assert aggregate["active_reward_mae"] == 2.0
    assert aggregate["active_reward_target_mean"] == -4.0
    assert aggregate["active_reward_prediction_mean"] == -2.0
    assert aggregate["active_reward_mean_calibration_error"] == 2.0
    assert aggregate["inactive_reward_mae"] == pytest.approx(5.0 / 3.0)


def test_validation_option_advantage_aggregates_by_paired_rows() -> None:
    base = {
        "active_reward_fraction": 0.5,
        "active_reward_mae": 1.0,
        "active_reward_target_mean": 0.0,
        "active_reward_prediction_mean": 0.0,
        "inactive_reward_mae": 1.0,
    }
    aggregate = _aggregate_validation_metrics(
        (
            (
                {
                    **base,
                    "option_advantage_fraction": 0.01,
                    "option_advantage_informative_fraction": 1.0,
                    "option_advantage_loss": 0.02,
                    "option_advantage_prediction_mae": 0.1,
                    "option_advantage_target_magnitude": 0.2,
                    "option_advantage_prediction_sensitivity": 0.05,
                    "option_advantage_sign_accuracy": 0.5,
                },
                100,
            ),
            (
                {
                    **base,
                    "option_advantage_fraction": 0.5,
                    "option_advantage_informative_fraction": 0.5,
                    "option_advantage_loss": 0.04,
                    "option_advantage_prediction_mae": 0.3,
                    "option_advantage_target_magnitude": 0.4,
                    "option_advantage_prediction_sensitivity": 0.2,
                    "option_advantage_sign_accuracy": 0.8,
                },
                20,
            ),
        )
    )

    assert aggregate["option_advantage_fraction"] == pytest.approx(11.0 / 120.0)
    assert aggregate["option_advantage_loss"] == pytest.approx(0.42 / 11.0)
    assert aggregate["option_advantage_prediction_mae"] == pytest.approx(3.1 / 11.0)
    assert aggregate["option_advantage_target_magnitude"] == pytest.approx(4.2 / 11.0)
    assert aggregate["option_advantage_prediction_sensitivity"] == pytest.approx(
        2.05 / 11.0
    )
    assert aggregate["option_advantage_informative_fraction"] == pytest.approx(
        6.0 / 11.0
    )
    assert aggregate["option_advantage_sign_accuracy"] == pytest.approx(0.75)


def test_validation_positive_option_cost_aggregates_by_positive_rows() -> None:
    base = {
        "active_reward_fraction": 0.5,
        "active_reward_mae": 1.0,
        "active_reward_target_mean": 0.0,
        "active_reward_prediction_mean": 0.0,
        "inactive_reward_mae": 1.0,
        "option_cost_active_prediction_mae": 0.2,
    }
    aggregate = _aggregate_validation_metrics(
        (
            (
                {
                    **base,
                    "option_cost_positive_fraction": 0.01,
                    "option_cost_positive_prediction_mae": 0.9,
                    "option_cost_positive_prediction_mean": 0.1,
                    "safety_event_option_cost_positive_fraction": 0.005,
                    "safety_event_option_cost_positive_prediction_mae": 0.8,
                    "safety_event_option_cost_positive_prediction_mean": 0.2,
                },
                100,
            ),
            (
                {
                    **base,
                    "option_cost_positive_fraction": 0.10,
                    "option_cost_positive_prediction_mae": 0.4,
                    "option_cost_positive_prediction_mean": 0.6,
                    "safety_event_option_cost_positive_fraction": 0.05,
                    "safety_event_option_cost_positive_prediction_mae": 0.3,
                    "safety_event_option_cost_positive_prediction_mean": 0.7,
                },
                20,
            ),
        )
    )

    assert aggregate["option_cost_positive_fraction"] == pytest.approx(3.0 / 120.0)
    assert aggregate["option_cost_positive_prediction_mae"] == pytest.approx(1.7 / 3.0)
    assert aggregate["option_cost_positive_prediction_mean"] == pytest.approx(1.3 / 3.0)
    assert aggregate["safety_event_option_cost_positive_fraction"] == pytest.approx(
        1.5 / 120.0
    )
    assert aggregate[
        "safety_event_option_cost_positive_prediction_mae"
    ] == pytest.approx(0.7 / 1.5)
    assert aggregate[
        "safety_event_option_cost_positive_prediction_mean"
    ] == pytest.approx(0.8 / 1.5)


def test_validation_safety_metrics_aggregate_by_event_rows() -> None:
    aggregate = _aggregate_validation_metrics(
        (
            (
                {
                    "active_reward_fraction": 0.5,
                    "active_reward_mae": 1.0,
                    "active_reward_target_mean": -1.0,
                    "active_reward_prediction_mean": -0.5,
                    "inactive_reward_mae": 0.0,
                    "safety_event_fraction": 0.1,
                    "safety_event_reward_loss": 4.0,
                    "safety_event_reward_mae": 3.0,
                    "safety_event_reward_target_mean": -5.0,
                    "safety_event_reward_prediction_mean": -2.0,
                    "safety_event_cost_loss": 2.0,
                    "safety_event_cost_prediction_mae": 1.0,
                    "safety_event_positive_cost_fraction": 0.2,
                    "safety_event_positive_cost_prediction_mae": 0.5,
                    "safety_event_cost_occurrence_loss": 0.8,
                    "safety_event_positive_cost_severity_mae": 0.4,
                },
                100,
            ),
            (
                {
                    "active_reward_fraction": 0.5,
                    "active_reward_mae": 1.0,
                    "active_reward_target_mean": -1.0,
                    "active_reward_prediction_mean": -0.5,
                    "inactive_reward_mae": 0.0,
                    "safety_event_fraction": 0.5,
                    "safety_event_reward_loss": 2.0,
                    "safety_event_reward_mae": 1.0,
                    "safety_event_reward_target_mean": -3.0,
                    "safety_event_reward_prediction_mean": -2.0,
                    "safety_event_cost_loss": 4.0,
                    "safety_event_cost_prediction_mae": 3.0,
                    "safety_event_positive_cost_fraction": 0.4,
                    "safety_event_positive_cost_prediction_mae": 1.5,
                    "safety_event_cost_occurrence_loss": 0.6,
                    "safety_event_positive_cost_severity_mae": 1.2,
                },
                20,
            ),
        )
    )

    assert aggregate["safety_event_fraction"] == pytest.approx(1.0 / 6.0)
    assert aggregate["safety_event_reward_loss"] == 3.0
    assert aggregate["safety_event_reward_mae"] == 2.0
    assert aggregate["safety_event_reward_target_mean"] == -4.0
    assert aggregate["safety_event_reward_prediction_mean"] == -2.0
    assert aggregate["safety_event_reward_mean_calibration_error"] == 2.0
    assert aggregate["safety_event_cost_loss"] == 3.0
    assert aggregate["safety_event_cost_prediction_mae"] == 2.0
    assert aggregate["safety_event_positive_cost_fraction"] == pytest.approx(0.3)
    assert aggregate["safety_event_positive_cost_prediction_mae"] == pytest.approx(
        7.0 / 6.0
    )
    assert aggregate["safety_event_cost_occurrence_loss"] == pytest.approx(0.7)
    assert aggregate["safety_event_positive_cost_severity_mae"] == pytest.approx(
        14.0 / 15.0
    )


def test_roadside_reward_aware_validation_history_has_stable_csv_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "validation.csv"
    rows = [
        {"global_step": 0, "total_model_loss": 10.0, "selection_score": 1.0},
        {"global_step": 25, "total_model_loss": 5.0, "selection_score": 0.5},
    ]

    _write_csv(path, rows)

    assert path.read_text(encoding="utf-8").splitlines() == [
        "global_step,total_model_loss,selection_score",
        "0,10.0,1.0",
        "25,5.0,0.5",
    ]
