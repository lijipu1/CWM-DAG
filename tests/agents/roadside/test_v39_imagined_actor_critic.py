from __future__ import annotations

import json

import numpy as np

from src.agents.roadside.v39_imagined_actor_critic import (
    V39_IMAGINED_ACTOR_SCHEMA,
    V39ImaginedActorCriticConfig,
    _save_actor_evaluation_checkpoint,
    _action_conditioned_transition_features,
    active_slot_action_statistics,
    actor_candidate_checkpoint_due,
    actor_control_semantics_reset_required,
    actor_lagrange_reset_required,
    actor_optimizer_reset_required,
    actor_policy_reset_required,
    actor_resume_data_reset_requirements,
    actor_resume_config_is_compatible,
    actor_value_state_reset_required,
    init_v39_actor_critic_params,
    lambda_trace_normalization_mass,
    load_v39_actor_checkpoint,
    matched_environment_winner_residual_metrics,
    matched_preference_ranking_metrics,
    one_shot_option_action_sequence,
    quantize_imagined_service_priority,
    v39_actor_objective_semantics,
    v39_actor_mean,
)
from src.control.v39_contract import V39_CONTROL_SEMANTICS
from src.agents.roadside.world_model import pre_action_posterior_entries


def test_v39_actor_transfers_only_across_parameter_compatible_semantics() -> None:
    predecessor = "v39_static_network_priority_conflict_point_residual_coordination_v25"

    assert not actor_control_semantics_reset_required(predecessor)
    assert actor_value_state_reset_required(predecessor)
    assert actor_control_semantics_reset_required("unrelated_absolute_action_contract")
    assert not actor_control_semantics_reset_required(V39_CONTROL_SEMANTICS)
    assert not actor_value_state_reset_required(V39_CONTROL_SEMANTICS)


def test_v39_reservation_option_is_applied_once_in_imagination() -> None:
    option = np.asarray([[0.9, 0.2, 0.3, 0.1]], np.float32)

    sequence = one_shot_option_action_sequence(
        option,
        imagination_horizon=5,
        array_module=np,
    )

    assert sequence.shape == (1, 5, 4)
    np.testing.assert_array_equal(sequence[:, 0], option)
    np.testing.assert_array_equal(sequence[:, 1:], np.zeros((1, 4, 4)))


def test_v104_imagination_uses_the_deployment_priority_rank() -> None:
    action = np.asarray(
        [[0.9, 0.49498695, 0.3, 0.1, 0.8, 0.511, 0.0, 0.2]],
        np.float32,
    )

    quantized = quantize_imagined_service_priority(
        action,
        step=0.02,
        array_module=np,
    )

    np.testing.assert_allclose(quantized[0, (1, 5)], (0.5, 0.52))
    np.testing.assert_array_equal(
        quantized[0, (0, 2, 3, 4, 6, 7)],
        action[0, (0, 2, 3, 4, 6, 7)],
    )


def test_v39_action_statistics_exclude_posterior_starts_without_active_icvs() -> None:
    rows = np.zeros((4, 2, 4), np.float32)
    rows[2, 1] = (0.8, 0.5, 0.25, 0.1)
    mask = np.zeros((4, 2), np.float32)
    mask[2, 1] = 1.0

    service, delay, speed = active_slot_action_statistics(
        rows,
        mask,
        array_module=np,
    )

    assert np.isclose(service, 0.8)
    assert np.isclose(delay, 0.25)
    assert np.isclose(speed, 0.1)


def test_v39_actor_uses_posterior_state_before_each_replay_action() -> None:
    entries = {
        "deter": np.asarray([[[10.0], [20.0], [30.0], [40.0]]]),
        "stoch": np.asarray([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]]),
    }
    initial = {
        "deter": np.asarray([[0.0]]),
        "stoch": np.asarray([[[0.0]]]),
    }

    shifted = pre_action_posterior_entries(
        entries,
        initial,
        array_module=np,
    )

    np.testing.assert_array_equal(
        shifted["deter"], np.asarray([[[0.0], [10.0], [20.0], [30.0]]])
    )
    np.testing.assert_array_equal(
        shifted["stoch"],
        np.asarray([[[[0.0]], [[1.0]], [[2.0]], [[3.0]]]]),
    )


def test_v39_imagined_action_conditioning_uses_pre_action_state() -> None:
    state = np.asarray([[[10.0], [20.0]]], np.float32)
    action = np.asarray([[[0.1], [0.2]]], np.float32)

    features = _action_conditioned_transition_features(
        state,
        action,
        enabled=True,
        array_module=np,
    )

    np.testing.assert_array_equal(
        features,
        np.asarray([[[10.0, 0.1], [20.0, 0.2]]], np.float32),
    )


def test_v39_safety_dual_starts_at_a_scale_that_can_affect_return() -> None:
    config = V39ImaginedActorCriticConfig()

    assert config.cost_limits[5] == 0.0
    assert config.initial_cost_multipliers[5] == 10.0
    assert config.lagrange_learning_rate == 0.005
    assert config.service_denial_regularization == 2.0
    assert config.delay_regularization == 0.5
    assert config.speed_regularization == 0.0
    assert config.speed_logit_temperature == 1.0
    assert 0.25 < 1.0 / (1.0 + np.exp(-config.delay_residual_bias)) < 0.30


def test_v39_actor_initialized_residual_logits_represent_exact_efss_boundary() -> None:
    import jax
    import jax.numpy as jnp

    config = V39ImaginedActorCriticConfig(
        latent_dimension=2,
        action_dimension=4,
        maximum_icvs=1,
        hidden_dimensions=(),
    )
    params = (
        {
            "weight": jnp.zeros((2, 4), jnp.float32),
            "bias": jnp.asarray(
                (
                    config.service_bias,
                    config.priority_bias,
                    config.delay_residual_bias,
                    config.speed_reduction_bias,
                ),
                jnp.float32,
            ),
        },
    )

    action = np.asarray(
        v39_actor_mean(
            params,
            jnp.zeros((1, 2), jnp.float32),
            config,
            jax=jax,
            jnp=jnp,
        )
    )[0]

    assert action[0] > 0.5
    assert action[1] == 0.5
    np.testing.assert_array_equal(action[2:], np.zeros(2, np.float32))


def test_v39_actor_residual_can_recover_from_below_physical_boundary() -> None:
    import jax
    import jax.numpy as jnp

    config = V39ImaginedActorCriticConfig(
        latent_dimension=1,
        action_dimension=4,
        maximum_icvs=1,
        hidden_dimensions=(),
        delay_residual_bias=-4.59512,
        delay_logit_temperature=1.0,
    )

    def delay_residual(delay_logit):
        params = (
            {
                "weight": jnp.zeros((1, 4), jnp.float32),
                "bias": jnp.asarray((2.0, 0.0, delay_logit, -4.59512)),
            },
        )
        return v39_actor_mean(
            params,
            jnp.zeros((1, 1), jnp.float32),
            config,
            jax=jax,
            jnp=jnp,
        )[0, 2]

    assert float(delay_residual(-5.0)) == 0.0
    assert float(jax.grad(delay_residual)(-5.0)) > 0.0


def test_v39_actor_initial_policy_is_defined_by_bias_on_large_latents() -> None:
    import jax
    import jax.numpy as jnp

    config = V39ImaginedActorCriticConfig(
        latent_dimension=8,
        action_dimension=8,
        maximum_icvs=2,
        hidden_dimensions=(16,),
    )
    actor, _reward_critic, _cost_critic = init_v39_actor_critic_params(
        jax.random.PRNGKey(17),
        config,
        jax=jax,
        jnp=jnp,
    )

    action = np.asarray(
        v39_actor_mean(
            actor,
            jnp.full((3, 8), 1.0e4, jnp.float32),
            config,
            jax=jax,
            jnp=jnp,
        )
    ).reshape(3, 2, 4)

    np.testing.assert_allclose(action[..., 0], 1.0 / (1.0 + np.exp(-2.0)))
    np.testing.assert_allclose(action[..., 1], 0.5)
    np.testing.assert_array_equal(action[..., 2:], np.zeros((3, 2, 2)))


def test_v39_curriculum_can_update_parameter_compatible_objective() -> None:
    previous = V39ImaginedActorCriticConfig(
        imagination_horizon=40,
        service_denial_regularization=0.25,
    )
    extended = V39ImaginedActorCriticConfig(imagination_horizon=64)
    changed_semantics = V39ImaginedActorCriticConfig(
        imagination_horizon=64,
        cost_limits=(0.0,) * 9,
    )

    assert actor_resume_config_is_compatible(previous, extended)
    assert actor_optimizer_reset_required(previous, extended)
    assert not actor_resume_config_is_compatible(previous, changed_semantics)


def test_v39_actor_keeps_optimizer_only_for_identical_resume_objective() -> None:
    config = V39ImaginedActorCriticConfig()

    assert not actor_optimizer_reset_required(config, config)


def test_v39_actor_resets_dual_when_initial_risk_multipliers_change() -> None:
    previous = V39ImaginedActorCriticConfig()
    current = V39ImaginedActorCriticConfig(
        initial_cost_multipliers=(50.0,) * 9,
    )

    assert actor_lagrange_reset_required(previous, current)
    assert not actor_lagrange_reset_required(previous, previous)


def test_v39_full_cost_lambda_trace_has_finite_mean_normalization() -> None:
    mass = lambda_trace_normalization_mass(
        horizon=64,
        discount=0.997,
        lambda_=0.95,
    )

    expected = sum((0.997 * 0.95) ** index for index in range(64))
    assert np.isclose(mass, expected)
    assert 18.0 < mass < 19.0


def test_v39_dual_rate_migration_preserves_policy_and_resets_optimizer() -> None:
    previous = V39ImaginedActorCriticConfig(lagrange_learning_rate=0.1)
    current = V39ImaginedActorCriticConfig(lagrange_learning_rate=0.005)

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert not actor_policy_reset_required(previous, current)


def test_v39_imagination_exploration_migration_preserves_policy() -> None:
    previous = V39ImaginedActorCriticConfig(exploration_standard_deviation=0.08)
    current = V39ImaginedActorCriticConfig(exploration_standard_deviation=0.25)

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert not actor_policy_reset_required(previous, current)


def test_v39_removing_speed_regularization_resets_collapsed_policy() -> None:
    previous = V39ImaginedActorCriticConfig(
        delay_regularization=0.5,
        speed_regularization=0.5,
    )
    current = V39ImaginedActorCriticConfig(
        delay_regularization=0.04,
        speed_regularization=0.0,
    )

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert actor_policy_reset_required(previous, current)


def test_v39_actor_resume_resets_state_when_replay_or_world_changes() -> None:
    resume = {
        "replay_sha256": "replay-a",
        "world_model_checkpoint_sha256": "world-a",
    }

    assert actor_resume_data_reset_requirements(
        resume,
        replay_sha256="replay-a",
        world_model_checkpoint_sha256="world-a",
    ) == (False, False)
    assert actor_resume_data_reset_requirements(
        resume,
        replay_sha256="replay-b",
        world_model_checkpoint_sha256="world-a",
    ) == (True, False)
    assert actor_resume_data_reset_requirements(
        resume,
        replay_sha256="replay-a",
        world_model_checkpoint_sha256="world-b",
    ) == (True, True)


def test_v39_counterfactual_cost_objective_is_parameter_compatible_but_resets() -> None:
    previous = V39ImaginedActorCriticConfig()
    current = V39ImaginedActorCriticConfig(counterfactual_incremental_cost=True)

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)


def test_v39_attributed_option_cost_is_compatible_but_resets_optimizer() -> None:
    previous = V39ImaginedActorCriticConfig()
    current = V39ImaginedActorCriticConfig(option_cost_auxiliary_scale=1.0)

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert not actor_policy_reset_required(previous, current)
    assert v39_actor_objective_semantics(current).startswith(
        "attributed_option_cost_regularized_"
    )


def test_v39_option_cost_auxiliary_cannot_duplicate_counterfactual_cost() -> None:
    with np.testing.assert_raises(ValueError):
        V39ImaginedActorCriticConfig(
            counterfactual_incremental_cost=True,
            option_cost_auxiliary_scale=1.0,
        )


def test_v39_causal_reward_objective_is_parameter_compatible_but_resets() -> None:
    previous = V39ImaginedActorCriticConfig()
    current = V39ImaginedActorCriticConfig(causal_option_reward=True)

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert actor_policy_reset_required(previous, current)


def test_v39_causal_advantage_resume_keeps_parameters_after_upgrade() -> None:
    previous = V39ImaginedActorCriticConfig(causal_option_reward=True)
    current = V39ImaginedActorCriticConfig(
        causal_option_reward=True,
        causal_option_advantage_scale=6.0,
    )

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert not actor_policy_reset_required(previous, current)


def test_v39_detached_absolute_value_upgrade_resets_old_causal_policy() -> None:
    previous = V39ImaginedActorCriticConfig(causal_option_reward=True)
    current = V39ImaginedActorCriticConfig(
        causal_option_reward=True,
        detach_absolute_option_reward_for_actor=True,
    )

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert actor_policy_reset_required(previous, current)


def test_v39_environment_preference_upgrade_resets_old_policy() -> None:
    previous = V39ImaginedActorCriticConfig(causal_option_reward=True)
    current = V39ImaginedActorCriticConfig(
        causal_option_reward=True,
        causal_preference_ranking_scale=1.0,
    )

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert actor_policy_reset_required(previous, current)
    assert v39_actor_objective_semantics(current).startswith(
        "environment_return_pairwise_preference_regularized_"
    )


def test_v39_environment_winner_anchor_upgrade_preserves_old_policy() -> None:
    previous = V39ImaginedActorCriticConfig(causal_option_reward=True)
    current = V39ImaginedActorCriticConfig(
        causal_option_reward=True,
        environment_winner_residual_anchor_scale=4.0,
    )

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert not actor_policy_reset_required(previous, current)
    assert v39_actor_objective_semantics(current).startswith(
        "environment_winner_residual_anchored_"
    )


def test_v39_physical_boundary_initialization_resets_old_policy() -> None:
    previous = V39ImaginedActorCriticConfig()
    current = V39ImaginedActorCriticConfig(
        delay_residual_bias=-2.944439,
        speed_reduction_bias=-2.944439,
        delay_logit_temperature=1.0,
        speed_logit_temperature=1.0,
    )

    assert actor_resume_config_is_compatible(previous, current)
    assert actor_optimizer_reset_required(previous, current)
    assert actor_policy_reset_required(previous, current)
    probability = 1.0 / (1.0 + np.exp(2.944439))
    assert 0.049 < probability < 0.051


def test_v39_matched_preference_ranks_same_state_environment_winner() -> None:
    behavior = np.asarray([[0.8, 0.7, 0.4, 0.3]], np.float32)
    reference = np.asarray([[0.2, 0.3, 0.1, 0.0]], np.float32)
    mask = np.ones_like(behavior)
    target = np.asarray([0.4], np.float32)
    pair_mask = np.ones((1,), np.float32)

    winner = matched_preference_ranking_metrics(
        policy_action=behavior,
        behavior_action=behavior,
        reference_action=reference,
        advantage_target=target,
        pair_mask=pair_mask,
        field_mask=mask,
        temperature=0.05,
        array_module=np,
    )
    loser = matched_preference_ranking_metrics(
        policy_action=reference,
        behavior_action=behavior,
        reference_action=reference,
        advantage_target=target,
        pair_mask=pair_mask,
        field_mask=mask,
        temperature=0.05,
        array_module=np,
    )

    assert float(winner["loss"]) < float(loser["loss"])
    assert float(winner["gap"]) > 0.0
    assert float(winner["accuracy"]) == 1.0
    assert float(loser["accuracy"]) == 0.0


def test_v39_matched_preference_reverses_winner_for_negative_advantage() -> None:
    behavior = np.asarray([[0.8, 0.7, 0.4, 0.3]], np.float32)
    reference = np.asarray([[0.2, 0.3, 0.1, 0.0]], np.float32)

    metrics = matched_preference_ranking_metrics(
        policy_action=reference,
        behavior_action=behavior,
        reference_action=reference,
        advantage_target=np.asarray([-0.4], np.float32),
        pair_mask=np.ones((1,), np.float32),
        field_mask=np.ones_like(behavior),
        temperature=0.05,
        array_module=np,
    )

    assert float(metrics["gap"]) > 0.0
    assert float(metrics["accuracy"]) == 1.0


def test_v39_environment_winner_anchor_targets_only_selected_residuals() -> None:
    behavior = np.asarray([[0.9, 0.8, 0.6, 0.7]], np.float32)
    reference = np.asarray([[0.1, 0.2, 0.1, 0.1]], np.float32)
    selected = np.ones((1, 1), np.float32)
    pair_mask = np.ones((1,), np.float32)
    target = np.asarray([0.4], np.float32)

    winner = matched_environment_winner_residual_metrics(
        policy_action=behavior,
        behavior_action=behavior,
        reference_action=reference,
        behavior_selected_mask=selected,
        reference_selected_mask=selected,
        advantage_target=target,
        pair_mask=pair_mask,
        array_module=np,
    )
    wrong_residual = matched_environment_winner_residual_metrics(
        policy_action=reference,
        behavior_action=behavior,
        reference_action=reference,
        behavior_selected_mask=selected,
        reference_selected_mask=selected,
        advantage_target=target,
        pair_mask=pair_mask,
        array_module=np,
    )
    service_priority_only = behavior.copy()
    service_priority_only[:, :2] = 0.0
    ignored_fields = matched_environment_winner_residual_metrics(
        policy_action=service_priority_only,
        behavior_action=behavior,
        reference_action=reference,
        behavior_selected_mask=selected,
        reference_selected_mask=selected,
        advantage_target=target,
        pair_mask=pair_mask,
        array_module=np,
    )

    assert float(winner["loss"]) == 0.0
    assert float(winner["count"]) == 1.0
    assert float(wrong_residual["loss"]) > 0.1
    assert float(ignored_fields["loss"]) == 0.0


def test_v39_environment_winner_anchor_uses_reference_selection_when_it_wins() -> None:
    behavior = np.asarray([[0.8, 0.7, 0.1, 0.1]], np.float32)
    reference = np.asarray([[0.2, 0.3, 0.5, 0.6]], np.float32)

    metrics = matched_environment_winner_residual_metrics(
        policy_action=reference,
        behavior_action=behavior,
        reference_action=reference,
        behavior_selected_mask=np.zeros((1, 1), np.float32),
        reference_selected_mask=np.ones((1, 1), np.float32),
        advantage_target=np.asarray([-0.3], np.float32),
        pair_mask=np.ones((1,), np.float32),
        array_module=np,
    )

    assert float(metrics["loss"]) == 0.0
    assert float(metrics["count"]) == 1.0


def test_v39_real_environment_candidate_checkpoint_has_runtime_contract(
    tmp_path,
) -> None:
    config = V39ImaginedActorCriticConfig(
        causal_preference_ranking_scale=1.0,
        environment_winner_residual_anchor_scale=4.0,
    )
    payload = {
        "schema_version": V39_IMAGINED_ACTOR_SCHEMA,
        "control_semantics": V39_CONTROL_SEMANTICS,
        "global_step": 25,
        "replay_sha256": "replay",
        "world_model_checkpoint_sha256": "world",
        "config": config.__dict__,
    }

    _save_actor_evaluation_checkpoint(
        tmp_path,
        payload,
        config=config,
        constrained_imagined_return=3.5,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["imagined_rollout_optimization"] is True
    assert manifest["imagined_start_semantics"] == "pre_action_posterior_t"
    assert manifest["behavior_cloning_loss_enabled"] is False
    assert manifest["projected_action_nll_enabled"] is False
    assert (
        manifest["environment_return_pairwise_preference_regularization_enabled"]
        is True
    )
    assert manifest["causal_preference_ranking_scale"] == 1.0
    assert manifest["causal_preference_temperature"] == 0.05
    assert manifest["environment_return_winner_residual_anchor_enabled"] is True
    assert manifest["environment_winner_residual_anchor_scale"] == 4.0
    assert manifest["teacher_action_regression_enabled"] is False
    assert manifest["actor_objective_semantics"].startswith(
        "environment_winner_residual_anchored_"
    )
    assert manifest["checkpoint_role"] == "real_environment_candidate"
    assert manifest["constrained_imagined_return"] == 3.5
    assert load_v39_actor_checkpoint(tmp_path)["global_step"] == 25


def test_v39_actor_candidate_checkpoint_cadence_is_independent_of_validation() -> None:
    assert actor_candidate_checkpoint_due(
        local_step=25,
        max_updates=200,
        checkpoint_every=25,
    )
    assert not actor_candidate_checkpoint_due(
        local_step=20,
        max_updates=200,
        checkpoint_every=25,
    )
    assert actor_candidate_checkpoint_due(
        local_step=183,
        max_updates=183,
        checkpoint_every=25,
    )
    assert not actor_candidate_checkpoint_due(
        local_step=25,
        max_updates=200,
        checkpoint_every=0,
    )


def test_v39_actor_delay_temperature_preserves_zero_centered_gradient() -> None:
    import jax
    import jax.numpy as jnp

    config = V39ImaginedActorCriticConfig(
        latent_dimension=1,
        hidden_dimensions=(),
        maximum_icvs=1,
        action_dimension=4,
        delay_logit_temperature=4.0,
    )
    params = (
        {
            "weight": jnp.zeros((1, 4), jnp.float32),
            "bias": jnp.full((4,), 8.0, jnp.float32),
        },
    )
    action = v39_actor_mean(
        params,
        jnp.ones((1, 1), jnp.float32),
        config,
        jax=jax,
        jnp=jnp,
    )[0]

    assert float(action[0]) > 0.999
    assert 0.78 < float(action[2]) < 0.80
    assert float(action[3]) > 0.999


def test_v39_actor_delay_temperature_restores_boundary_gradient() -> None:
    import jax
    import jax.numpy as jnp

    bias = -4.59512

    def residual_and_gradient(temperature: float) -> tuple[float, float]:
        config = V39ImaginedActorCriticConfig(
            latent_dimension=1,
            hidden_dimensions=(),
            maximum_icvs=1,
            action_dimension=4,
            delay_residual_bias=bias,
            delay_logit_temperature=temperature,
        )

        def delay_residual(logit):
            params = (
                {
                    "weight": jnp.zeros((1, 4), jnp.float32),
                    "bias": jnp.asarray((2.0, 0.0, logit, 0.0)),
                },
            )
            return v39_actor_mean(
                params,
                jnp.zeros((1, 1), jnp.float32),
                config,
                jax=jax,
                jnp=jnp,
            )[0, 2]

        return float(delay_residual(bias)), float(jax.grad(delay_residual)(bias))

    saturated_action, saturated_gradient = residual_and_gradient(1.0)
    restored_action, restored_gradient = residual_and_gradient(4.0)

    assert saturated_action == restored_action == 0.0
    assert restored_gradient > 0.05
    assert restored_gradient > 5.0 * saturated_gradient


def test_v39_actor_speed_temperature_restores_gradient_from_low_saturation() -> None:
    import jax
    import jax.numpy as jnp

    config = V39ImaginedActorCriticConfig(
        latent_dimension=1,
        hidden_dimensions=(),
        maximum_icvs=1,
        action_dimension=4,
        speed_reduction_bias=-16.0,
        speed_logit_temperature=8.0,
    )
    params = (
        {
            "weight": jnp.zeros((1, 4), jnp.float32),
            "bias": jnp.asarray((8.0, 8.0, 8.0, -8.0), jnp.float32),
        },
    )

    action = v39_actor_mean(
        params,
        jnp.ones((1, 1), jnp.float32),
        config,
        jax=jax,
        jnp=jnp,
    )[0]

    assert float(action[0]) > 0.999
    assert 0.16 < float(action[3]) < 0.18
