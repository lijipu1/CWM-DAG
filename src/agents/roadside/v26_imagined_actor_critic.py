from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.actor_critic import _init_mlp, _mlp
from src.agents.roadside.world_model import (
    RoadsideWorldModelConfig,
    load_roadside_sequences,
    make_official_roadside_world_model,
    roadside_sequence_batch,
)
from src.agents.roadside.world_model_training import _load_checkpoint
from src.control.efss_residual import V26_CONTROL_SEMANTICS
from src.agents.roadside.v26_replay import (
    V26_EXECUTION_DYNAMICS_CONTRACT,
    V26_REPLAY_ACTION_SEMANTICS,
    V26_REPLAY_SCHEMA,
)


V26_IMAGINED_ACTOR_SCHEMA = (
    "roadside_v38_imagined_actor_critic_v34_native_yield_commit_transaction"
)

V26_MINIMUM_POLICY_RELEVANT_VALIDATION_IMPROVEMENT = 0.005
V26_MINIMUM_OVERALL_VALIDATION_IMPROVEMENT = 0.0


@dataclass(frozen=True)
class V26ImaginedActorCriticConfig:
    latent_dimension: int = 1536
    action_dimension: int = 96
    maximum_icvs: int = 32
    action_fields_per_icv: int = 3
    hidden_dimensions: tuple[int, ...] = (256, 256)
    imagination_horizon: int = 15
    posterior_starts_per_sequence: int = 1
    coordination_start_fraction: float = 0.5
    discount: float = 0.997
    lambda_return: float = 0.95
    actor_learning_rate: float = 3.0e-5
    critic_learning_rate: float = 3.0e-5
    entropy_scale: float = 1.0e-5
    exploration_standard_deviation: float = 0.08
    slow_critic_tau: float = 0.01
    gradient_clip: float = 100.0
    maximum_slot_delay_seconds: float = 8.0
    scheduled_delay_cost_per_second: float = 0.75
    maximum_speed_reduction_mps: float = 2.0
    speed_reduction_cost_per_mps: float = 0.125
    minimum_effective_slot_delay_seconds: float = 0.2
    minimum_effective_speed_reduction_mps: float = 0.1
    # sigmoid(-6) * 8 s ~= 0.02 s, well below one 0.2 s control step.
    neutral_residual_logit_bias: float = -6.0
    action_lower_bound_by_field: tuple[float, float, float] = (0.0, 0.0, 0.0)
    action_upper_bound_by_field: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.action_dimension != self.maximum_icvs * self.action_fields_per_icv:
            raise ValueError("v26 imagined Actor action dimensions are inconsistent.")
        if self.action_fields_per_icv != 3:
            raise ValueError("v26 imagined Actor requires three residual fields.")
        if (
            min(
                self.latent_dimension,
                self.action_dimension,
                *self.hidden_dimensions,
                self.imagination_horizon,
                self.posterior_starts_per_sequence,
                self.actor_learning_rate,
                self.critic_learning_rate,
                self.gradient_clip,
                self.maximum_slot_delay_seconds,
                self.maximum_speed_reduction_mps,
                self.minimum_effective_slot_delay_seconds,
                self.minimum_effective_speed_reduction_mps,
            )
            <= 0.0
        ):
            raise ValueError("v26 imagined Actor-Critic values must be positive.")
        if not 0.0 < self.discount <= 1.0 or not 0.0 <= self.lambda_return <= 1.0:
            raise ValueError("v26 imagined return parameters are invalid.")
        if not 0.0 <= self.coordination_start_fraction <= 1.0:
            raise ValueError("v26 coordination start fraction must be in [0, 1].")
        if (
            not 0.0 <= self.entropy_scale
            or not 0.0 <= self.exploration_standard_deviation <= 0.5
        ):
            raise ValueError("v26 imagined policy exploration is invalid.")
        if not 0.0 < self.slow_critic_tau <= 1.0:
            raise ValueError("v26 slow Critic tau must be in (0, 1].")
        if (
            min(
                self.scheduled_delay_cost_per_second,
                self.speed_reduction_cost_per_mps,
            )
            < 0.0
        ):
            raise ValueError("v26 analytic residual costs must be non-negative.")
        if (
            self.minimum_effective_slot_delay_seconds > self.maximum_slot_delay_seconds
            or self.minimum_effective_speed_reduction_mps
            > self.maximum_speed_reduction_mps
        ):
            raise ValueError("v26 residual resolution exceeds its action bound.")
        if not math.isfinite(self.neutral_residual_logit_bias):
            raise ValueError("v26 neutral residual bias must be finite.")
        if any(
            not 0.0 <= lower < upper <= 1.0
            for lower, upper in zip(
                self.action_lower_bound_by_field,
                self.action_upper_bound_by_field,
                strict=True,
            )
        ):
            raise ValueError("v26 Actor action support bounds are invalid.")


def init_v26_actor_critic_params(
    key: Any,
    config: V26ImaginedActorCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> tuple[Any, Any]:
    actor_key, critic_key = jax.random.split(key)
    actor = list(
        _init_mlp(
            actor_key,
            (
                config.latent_dimension,
                *config.hidden_dimensions,
                config.action_dimension,
            ),
            final_scale=0.01,
            jax=jax,
            jnp=jnp,
        )
    )
    # EFSS is the physically fastest safe baseline. Delay and speed reduction
    # therefore start near zero, while priority remains unbiased.
    actor[-1] = {
        **actor[-1],
        "bias": jnp.tile(
            jnp.asarray(
                (
                    0.0,
                    config.neutral_residual_logit_bias,
                    config.neutral_residual_logit_bias,
                ),
                jnp.float32,
            ),
            config.maximum_icvs,
        ),
    }
    critic = _init_mlp(
        critic_key,
        (config.latent_dimension, *config.hidden_dimensions, 1),
        final_scale=0.0,
        jax=jax,
        jnp=jnp,
    )
    return tuple(actor), critic


def v26_actor_mean(
    params: Any,
    latent: Any,
    config: V26ImaginedActorCriticConfig,
    *,
    jax: Any,
    jnp: Any,
) -> Any:
    logits = _mlp(params, latent, jnp)
    lower, upper = _actor_action_bounds(config, jnp)
    return lower + (upper - lower) * jax.nn.sigmoid(logits)


def _actor_action_bounds(
    config: V26ImaginedActorCriticConfig, jnp: Any
) -> tuple[Any, Any]:
    lower = jnp.tile(
        jnp.asarray(config.action_lower_bound_by_field, jnp.float32),
        config.maximum_icvs,
    )
    upper = jnp.tile(
        jnp.asarray(config.action_upper_bound_by_field, jnp.float32),
        config.maximum_icvs,
    )
    return lower, upper


def _bounded_support_scaled_action(
    mean: Any,
    noise: Any,
    lower: Any,
    upper: Any,
    exploration_standard_deviation: float,
    *,
    jnp: Any,
) -> Any:
    """Apply exploration in normalized feasible-support coordinates."""

    support_span = upper - lower
    return jnp.clip(
        mean + exploration_standard_deviation * support_span * noise,
        lower,
        upper,
    )


def neutralize_singleton_service_priority(
    action: Any,
    slot_mask: Any,
    *,
    maximum_icvs: int,
    action_fields_per_icv: int,
    jnp: Any,
) -> Any:
    """Remove an unidentifiable priority action when no ordering choice exists."""

    rows = action.reshape((*action.shape[:-1], maximum_icvs, action_fields_per_icv))
    active_count = slot_mask.sum(axis=-1, keepdims=True)
    priority = jnp.where(active_count < 2.0, 0.5, rows[..., 0])
    rows = jnp.stack((priority, rows[..., 1], rows[..., 2]), axis=-1)
    return rows.reshape(action.shape)


def _replay_actor_action_bounds(
    manifest: Mapping[str, Any], *, lower: bool
) -> tuple[float, float, float]:
    support = dict(manifest.get("empirical_active_action_support") or {})
    expected_fields = [
        "service_priority_residual",
        "slot_delay_residual",
        "speed_reduction_residual",
    ]
    if support.get("field_order") != expected_fields:
        raise ValueError("v26 Replay has no compatible empirical action support.")
    minimum = tuple(float(value) for value in support.get("minimum", ()))
    maximum = tuple(float(value) for value in support.get("maximum", ()))
    if (
        len(minimum) != 3
        or len(maximum) != 3
        or not all(math.isfinite(value) for value in (*minimum, *maximum))
    ):
        raise ValueError("v26 Replay empirical action support is invalid.")
    margin = 0.01
    lower_bounds = (max(0.0, minimum[0] - margin), 0.0, 0.0)
    upper_bounds = tuple(min(1.0, value + margin) for value in maximum)
    if any(
        left + 1.0e-6 >= right
        for left, right in zip(lower_bounds, upper_bounds, strict=True)
    ):
        raise ValueError("v26 Replay empirical action support is degenerate.")
    return lower_bounds if lower else upper_bounds


def lambda_returns(
    reward: Any,
    continuation: Any,
    bootstrap_value: Any,
    *,
    discount: float,
    lambda_: float,
    jnp: Any,
) -> Any:
    """Backward λ-return for rewards produced by imagined next states."""

    if reward.shape != continuation.shape or reward.shape != bootstrap_value.shape:
        raise ValueError("Imagined return tensors must have identical shapes.")
    next_return = bootstrap_value[:, -1]
    reversed_returns = []
    for index in range(reward.shape[1] - 1, -1, -1):
        mixed_bootstrap = (1.0 - lambda_) * bootstrap_value[
            :, index
        ] + lambda_ * next_return
        next_return = reward[:, index] + (
            discount * continuation[:, index] * mixed_bootstrap
        )
        reversed_returns.append(next_return)
    return jnp.stack(tuple(reversed(reversed_returns)), axis=1)


def actor_validation_gate(
    *,
    start_step: int,
    best_step: int,
    initial_overall_return: float,
    best_overall_return: float,
    initial_coordination_return: float | None,
    best_coordination_return: float | None,
    inherited_eligibility: bool = False,
) -> dict[str, Any]:
    """Apply the improvement threshold only where an ordering choice exists."""

    overall_relative_improvement = (best_overall_return - initial_overall_return) / max(
        abs(initial_overall_return), 1.0
    )
    has_coordination_validation = (
        initial_coordination_return is not None and best_coordination_return is not None
    )
    if has_coordination_validation:
        policy_relevant_relative_improvement = (
            float(best_coordination_return) - float(initial_coordination_return)
        ) / max(abs(float(initial_coordination_return)), 1.0)
        selection_metric = "coordination_imagined_truncated_return"
    else:
        policy_relevant_relative_improvement = overall_relative_improvement
        selection_metric = "overall_imagined_truncated_return_fallback"
    current_run_eligible = bool(
        best_step > start_step
        and policy_relevant_relative_improvement
        >= V26_MINIMUM_POLICY_RELEVANT_VALIDATION_IMPROVEMENT
        and overall_relative_improvement >= V26_MINIMUM_OVERALL_VALIDATION_IMPROVEMENT
    )
    return {
        "eligible_for_online_evaluation": bool(
            current_run_eligible or inherited_eligibility
        ),
        "current_run_eligible": current_run_eligible,
        "selection_metric": selection_metric,
        "policy_relevant_relative_improvement": (policy_relevant_relative_improvement),
        "overall_relative_improvement": overall_relative_improvement,
        "minimum_policy_relevant_relative_improvement": (
            V26_MINIMUM_POLICY_RELEVANT_VALIDATION_IMPROVEMENT
        ),
        "minimum_overall_relative_improvement": (
            V26_MINIMUM_OVERALL_VALIDATION_IMPROVEMENT
        ),
    }


def train_v26_imagined_actor_critic(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    world_model_checkpoint: Path,
    output_dir: Path,
    max_updates: int,
    sequence_length: int = 16,
    batch_size: int = 16,
    validation_batch_size: int = 16,
    validation_every: int = 25,
    seed: int = 7,
    config: V26ImaginedActorCriticConfig | None = None,
    imagination_horizon: int | None = None,
    resume_actor_checkpoint: Path | None = None,
) -> dict[str, Any]:
    if max_updates <= 0 or sequence_length <= 1 or batch_size <= 0:
        raise ValueError("v26 imagined training sizes must be positive.")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj
    import optax

    project_root = Path(__file__).resolve().parents[3]
    dreamer_root = project_root / "third_party" / "dreamerv3"
    if str(dreamer_root) not in sys.path:
        sys.path.insert(0, str(dreamer_root))
    import embodied
    import embodied.jax.nets as dreamer_nets
    from dreamerv3 import rssm

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    dreamer_nets.COMPUTE_DTYPE = jnp.float32
    if jax.default_backend() != "gpu":
        raise RuntimeError("v26 imagined Actor-Critic training requires JAX GPU.")

    manifest = json.loads(Path(replay_manifest_path).read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != V26_REPLAY_SCHEMA
        or manifest.get("control_semantics") != V26_CONTROL_SEMANTICS
        or manifest.get("action_semantics") != V26_REPLAY_ACTION_SEMANTICS
        or manifest.get("world_model_reward_key") != "model_reward"
        or manifest.get("execution_dynamics_contract")
        != V26_EXECUTION_DYNAMICS_CONTRACT
    ):
        raise ValueError("v26 Actor training received an incompatible Replay.")
    if (
        int(manifest.get("projected_action_target_count", -1)) != 0
        or int(manifest.get("teacher_target_count", -1)) != 0
    ):
        raise ValueError("v26 Replay contains prohibited imitation targets.")
    training_seeds = tuple(
        int(item) for item in manifest.get("train_seeds", (7, 13, 21))
    )
    validation_seed_value = manifest.get("validation_seed", 42)
    validation_seeds = (
        () if validation_seed_value is None else (int(validation_seed_value),)
    )
    dataset = load_roadside_sequences(
        replay_path,
        sequence_length=sequence_length,
        train_seeds=training_seeds,
        validation_seeds=validation_seeds,
        validation_tail_fraction=(0.1 if not validation_seeds else 0.0),
    )
    if len(dataset["starts"]["train"]) < batch_size:
        raise ValueError("v26 Replay has insufficient imagined training sequences.")
    actor_start_positions = {
        split: _motion_eligible_start_positions(
            dataset,
            split=split,
            sequence_length=sequence_length,
        )
        for split in ("train", "validation")
    }
    coordination_start_positions = {
        split: _coordination_eligible_start_positions(
            dataset,
            split=split,
            sequence_length=sequence_length,
        )
        for split in ("train", "validation")
    }
    if len(actor_start_positions["train"]) < batch_size:
        raise ValueError(
            "v26 Replay has insufficient active-ICV imagined training starts."
        )
    validation_batch_size = min(
        validation_batch_size, len(actor_start_positions["validation"])
    )
    if validation_batch_size <= 0:
        raise ValueError("v26 Replay has no isolated validation sequences.")
    _require_approved_world_model_checkpoint(Path(world_model_checkpoint))
    world_payload = _load_checkpoint(Path(world_model_checkpoint))
    world_config = RoadsideWorldModelConfig(**world_payload["config"])
    if (
        world_config.action_key != "joint_action"
        or world_config.action_dimension != int(manifest["action_dimension"])
        or world_config.observation_dimension != int(manifest["observation_dimension"])
    ):
        raise ValueError("v26 World Model and Replay contracts differ.")
    analytic_contract = dict(manifest.get("analytic_residual_cost_contract") or {})
    if config is None and not analytic_contract:
        raise ValueError("v26 Replay has no analytic residual cost contract.")
    actor_config = config or V26ImaginedActorCriticConfig(
        latent_dimension=(
            world_config.deterministic_state_dimension
            + world_config.stochastic_state_dimension * world_config.stochastic_classes
        ),
        action_dimension=world_config.action_dimension,
        maximum_icvs=world_config.action_dimension // 3,
        maximum_slot_delay_seconds=float(
            analytic_contract["maximum_slot_delay_seconds"]
        ),
        scheduled_delay_cost_per_second=float(
            analytic_contract["scheduled_delay_cost_per_second"]
        ),
        maximum_speed_reduction_mps=float(
            analytic_contract["maximum_speed_reduction_mps"]
        ),
        speed_reduction_cost_per_mps=float(
            analytic_contract["speed_reduction_cost_per_mps"]
        ),
        minimum_effective_slot_delay_seconds=float(
            manifest["feasible_action_contract"]["minimum_effective_slot_delay_seconds"]
        ),
        minimum_effective_speed_reduction_mps=float(
            manifest["feasible_action_contract"][
                "minimum_effective_speed_reduction_mps"
            ]
        ),
        action_lower_bound_by_field=_replay_actor_action_bounds(manifest, lower=True),
        action_upper_bound_by_field=_replay_actor_action_bounds(manifest, lower=False),
    )
    if imagination_horizon is not None:
        if imagination_horizon <= 0:
            raise ValueError("v26 imagination horizon must be positive.")
        actor_config = replace(
            actor_config,
            imagination_horizon=int(imagination_horizon),
        )
    fixed_validation_positions = _stratified_motion_validation_positions(
        dataset,
        eligible_positions=actor_start_positions["validation"],
        coordination_positions=coordination_start_positions["validation"],
        sample_count=validation_batch_size,
        minimum_coordination_fraction=actor_config.coordination_start_fraction,
    )
    validation_coordination_set = set(coordination_start_positions["validation"])
    fixed_coordination_validation_positions = [
        position
        for position in fixed_validation_positions
        if position in validation_coordination_set
    ]
    model = make_official_roadside_world_model(
        world_config,
        elements=elements,
        embodied=embodied,
        rssm=rssm,
        jnp=jnp,
    )
    world_params = jax.tree.map(jnp.asarray, world_payload["params"])
    frozen_world_hash = _tree_hash(world_params, jax)
    rng = jax.random.PRNGKey(seed)
    rng, init_key = jax.random.split(rng)
    actor_params, critic_params = init_v26_actor_critic_params(
        init_key, actor_config, jax=jax, jnp=jnp
    )
    slow_critic_params = jax.tree.map(lambda value: value.copy(), critic_params)
    resume_source: str | None = None
    resume_source_sha256: str | None = None
    resume_payload: dict[str, Any] | None = None
    start_step = 0
    if resume_actor_checkpoint is not None:
        resume_directory = Path(resume_actor_checkpoint)
        resume_payload = load_v26_actor_checkpoint(resume_directory)
        if resume_payload.get("replay_sha256") != manifest.get("replay_sha256"):
            raise ValueError("v26 Actor transfer Replay hash mismatch.")
        if resume_payload.get("world_model_checkpoint_sha256") != _sha256(
            Path(world_model_checkpoint) / "checkpoint.pkl"
        ):
            raise ValueError("v26 Actor transfer World Model hash mismatch.")
        previous_config = V26ImaginedActorCriticConfig(**resume_payload["config"])
        invariant_fields = (
            "latent_dimension",
            "action_dimension",
            "maximum_icvs",
            "action_fields_per_icv",
            "hidden_dimensions",
            "imagination_horizon",
        )
        if any(
            getattr(previous_config, field) != getattr(actor_config, field)
            for field in invariant_fields
        ):
            raise ValueError("v26 Actor transfer architecture is incompatible.")
        actor_params = jax.tree.map(jnp.asarray, resume_payload["actor_params"])
        critic_params = jax.tree.map(jnp.asarray, resume_payload["critic_params"])
        slow_critic_params = jax.tree.map(
            jnp.asarray, resume_payload["slow_critic_params"]
        )
        rng = jnp.asarray(resume_payload["rng"])
        start_step = int(resume_payload["global_step"])
        resume_source = str(resume_directory.resolve())
        resume_source_sha256 = _sha256(resume_directory / "checkpoint.pkl")
    actor_optimizer = optax.chain(
        optax.clip_by_global_norm(actor_config.gradient_clip),
        optax.adam(actor_config.actor_learning_rate),
    )
    critic_optimizer = optax.chain(
        optax.clip_by_global_norm(actor_config.gradient_clip),
        optax.adam(actor_config.critic_learning_rate),
    )
    actor_optimizer_state = actor_optimizer.init(actor_params)
    critic_optimizer_state = critic_optimizer.init(critic_params)
    if resume_payload is not None:
        actor_optimizer_state = jax.tree.map(
            jnp.asarray, resume_payload["actor_optimizer_state"]
        )
        critic_optimizer_state = jax.tree.map(
            jnp.asarray, resume_payload["critic_optimizer_state"]
        )

    def world_rollout(
        batch: Mapping[str, Any],
        current_actor_params: Any,
        current_critic_params: Any,
        current_slow_critic_params: Any,
        exploration_standard_deviation: float,
    ) -> Mapping[str, Any]:
        starts = model.posterior_starts(
            batch,
            actor_config.posterior_starts_per_sequence,
            False,
        )
        start_tensor = model.feat2tensor(starts)
        slot_mask = batch["action_mask"][
            :, -actor_config.posterior_starts_per_sequence :
        ]
        slot_mask = slot_mask.reshape((-1, actor_config.maximum_icvs))
        field_mask = jnp.repeat(slot_mask, actor_config.action_fields_per_icv, axis=-1)

        def policy(feat: Mapping[str, Any]) -> Mapping[str, Any]:
            latent = model.feat2tensor(feat)
            mean = v26_actor_mean(
                current_actor_params,
                latent,
                actor_config,
                jax=jax,
                jnp=jnp,
            )
            noise = jax.random.normal(nj.seed(), mean.shape)
            action_lower, action_upper = _actor_action_bounds(actor_config, jnp)
            action = _bounded_support_scaled_action(
                mean,
                noise,
                action_lower,
                action_upper,
                exploration_standard_deviation,
                jnp=jnp,
            )
            action = neutralize_singleton_service_priority(
                action,
                slot_mask,
                maximum_icvs=actor_config.maximum_icvs,
                action_fields_per_icv=actor_config.action_fields_per_icv,
                jnp=jnp,
            )
            return {world_config.action_key: action * field_mask}

        _carry, imagined_feat, imagined_action = model.dyn.imagine(
            starts,
            policy,
            actor_config.imagination_horizon,
            True,
        )
        next_tensor = model.feat2tensor(imagined_feat)
        state_tensor = jnp.concatenate(
            (start_tensor[:, None], next_tensor[:, :-1]), axis=1
        )
        action_tensor = imagined_action[world_config.action_key]
        reward_features = (
            jnp.concatenate((next_tensor, action_tensor), axis=-1)
            if world_config.reward_action_conditioned
            else next_tensor
        )
        model_reward = model.rew(reward_features, 2).pred()
        action_rows = action_tensor.reshape(
            (
                action_tensor.shape[0],
                action_tensor.shape[1],
                actor_config.maximum_icvs,
                actor_config.action_fields_per_icv,
            )
        )
        active_slot_mask = slot_mask[:, None, :]
        delay_seconds = (
            action_rows[..., 1]
            * active_slot_mask
            * actor_config.maximum_slot_delay_seconds
        )
        delay_seconds = jnp.where(
            delay_seconds + 1.0e-9 >= actor_config.minimum_effective_slot_delay_seconds,
            delay_seconds,
            0.0,
        ).sum(-1)
        speed_reduction_mps = (
            action_rows[..., 2]
            * active_slot_mask
            * actor_config.maximum_speed_reduction_mps
        )
        speed_reduction_mps = jnp.where(
            speed_reduction_mps + 1.0e-9
            >= actor_config.minimum_effective_speed_reduction_mps,
            speed_reduction_mps,
            0.0,
        ).sum(-1)
        analytic_residual_cost = (
            actor_config.scheduled_delay_cost_per_second * delay_seconds
            + actor_config.speed_reduction_cost_per_mps * speed_reduction_mps
        )
        reward = model_reward - analytic_residual_cost
        continuation_dist = model.con(next_tensor, 2)
        continuation = continuation_dist.prob(jnp.ones_like(reward))
        # Critic regression must not update the Actor through imagined states.
        # The Actor receives gradients only from pathwise imagined return (and
        # entropy); the Critic treats those states as fixed training examples.
        critic_tensor = jax.lax.stop_gradient(state_tensor)
        critic_symlog = _mlp(current_critic_params, critic_tensor, jnp)[..., 0]
        next_slow_symlog = _mlp(current_slow_critic_params, next_tensor, jnp)[..., 0]
        next_slow_value = jnp.sign(next_slow_symlog) * jnp.expm1(
            jnp.abs(next_slow_symlog)
        )
        returns = lambda_returns(
            reward,
            continuation,
            jax.lax.stop_gradient(next_slow_value),
            discount=actor_config.discount,
            lambda_=actor_config.lambda_return,
            jnp=jnp,
        )
        policy_mean = v26_actor_mean(
            current_actor_params,
            state_tensor,
            actor_config,
            jax=jax,
            jnp=jnp,
        )
        active_field_mask = field_mask[:, None, :]
        probability = jnp.clip(policy_mean, 1.0e-6, 1.0 - 1.0e-6)
        entropy = -(
            probability * jnp.log(probability)
            + (1.0 - probability) * jnp.log1p(-probability)
        )
        entropy = (entropy * active_field_mask).sum(-1) / jnp.maximum(
            active_field_mask.sum(-1), 1.0
        )
        weights = jnp.concatenate(
            (
                jnp.ones_like(continuation[:, :1]),
                jnp.cumprod(actor_config.discount * continuation[:, :-1], axis=1),
            ),
            axis=1,
        )
        truncated_return = (weights * reward).sum(-1)
        return {
            "actions": imagined_action[world_config.action_key],
            "reward": reward,
            "model_reward": model_reward,
            "analytic_residual_cost": analytic_residual_cost,
            "delay_fraction": (
                delay_seconds / actor_config.maximum_slot_delay_seconds
            ).sum()
            / jnp.maximum(active_slot_mask.sum() * action_rows.shape[1], 1.0),
            "speed_reduction_fraction": (
                speed_reduction_mps / actor_config.maximum_speed_reduction_mps
            ).sum()
            / jnp.maximum(active_slot_mask.sum() * action_rows.shape[1], 1.0),
            "truncated_return": truncated_return,
            "continuation": continuation,
            "returns": returns,
            "weights": weights,
            "entropy": entropy,
            "critic_symlog": critic_symlog,
            "active_slot_count": slot_mask.sum(),
            "exploration_standard_deviation": jnp.asarray(
                exploration_standard_deviation, jnp.float32
            ),
        }

    pure_rollout = nj.pure(world_rollout)

    def total_loss(
        current_actor_params: Any,
        current_critic_params: Any,
        current_slow_critic_params: Any,
        batch: Mapping[str, Any],
        update_seed: Any,
        exploration_standard_deviation: float,
    ):
        _unused_params, rollout = pure_rollout(
            world_params,
            batch,
            current_actor_params,
            current_critic_params,
            current_slow_critic_params,
            exploration_standard_deviation,
            seed=update_seed,
        )
        returns = rollout["returns"]
        weights = jax.lax.stop_gradient(rollout["weights"])
        return_scale = jax.lax.stop_gradient(jnp.maximum(jnp.std(returns), 1.0))
        actor_objective = (
            weights * returns / return_scale
            + actor_config.entropy_scale * rollout["entropy"]
        ).sum() / jnp.maximum(weights.sum(), 1.0)
        target_symlog = jax.lax.stop_gradient(
            jnp.sign(returns) * jnp.log1p(jnp.abs(returns))
        )
        critic_error = rollout["critic_symlog"] - target_symlog
        critic_loss = (weights * jnp.square(critic_error)).sum() / jnp.maximum(
            weights.sum(), 1.0
        )
        actor_loss = -actor_objective
        total = actor_loss + critic_loss
        metrics = {
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "imagined_reward_mean": rollout["reward"].mean(),
            "imagined_model_reward_mean": rollout["model_reward"].mean(),
            "analytic_residual_cost_mean": rollout["analytic_residual_cost"].mean(),
            "imagined_truncated_return_mean": rollout["truncated_return"].mean(),
            "delay_fraction_mean": rollout["delay_fraction"],
            "speed_reduction_fraction_mean": rollout["speed_reduction_fraction"],
            "imagined_return_mean": returns.mean(),
            "imagined_return_std": returns.std(),
            "imagined_continuation_mean": rollout["continuation"].mean(),
            "actor_entropy": rollout["entropy"].mean(),
            "active_slot_count": rollout["active_slot_count"],
            "exploration_standard_deviation": rollout["exploration_standard_deviation"],
            "action_mean": rollout["actions"].mean(),
            "action_standard_deviation": rollout["actions"].std(),
        }
        return total, metrics

    @jax.jit
    def update(
        current_actor_params: Any,
        current_critic_params: Any,
        current_slow_critic_params: Any,
        current_actor_optimizer_state: Any,
        current_critic_optimizer_state: Any,
        batch: Mapping[str, Any],
        update_seed: Any,
    ):
        (loss_and_metrics, gradients) = jax.value_and_grad(
            total_loss, argnums=(0, 1), has_aux=True
        )(
            current_actor_params,
            current_critic_params,
            current_slow_critic_params,
            batch,
            update_seed,
            actor_config.exploration_standard_deviation,
        )
        total, metrics = loss_and_metrics
        actor_gradients, critic_gradients = gradients
        actor_updates, next_actor_optimizer_state = actor_optimizer.update(
            actor_gradients,
            current_actor_optimizer_state,
            current_actor_params,
        )
        critic_updates, next_critic_optimizer_state = critic_optimizer.update(
            critic_gradients,
            current_critic_optimizer_state,
            current_critic_params,
        )
        next_actor_params = optax.apply_updates(current_actor_params, actor_updates)
        next_critic_params = optax.apply_updates(current_critic_params, critic_updates)
        next_slow_critic_params = jax.tree.map(
            lambda slow, online: (
                (1.0 - actor_config.slow_critic_tau) * slow
                + actor_config.slow_critic_tau * online
            ),
            current_slow_critic_params,
            next_critic_params,
        )
        return (
            next_actor_params,
            next_critic_params,
            next_slow_critic_params,
            next_actor_optimizer_state,
            next_critic_optimizer_state,
            {
                **metrics,
                "total_loss": total,
                "actor_gradient_norm": optax.tree.norm(actor_gradients),
                "critic_gradient_norm": optax.tree.norm(critic_gradients),
                "actor_update_norm": optax.tree.norm(actor_updates),
                "critic_update_norm": optax.tree.norm(critic_updates),
            },
        )

    guaranteed_coordination_start_sample_count = 0
    observed_coordination_start_sample_count = 0

    def batch_for(split: str, size: int, rng_np: np.random.Generator):
        nonlocal guaranteed_coordination_start_sample_count
        nonlocal observed_coordination_start_sample_count
        positions, guaranteed_count, observed_count = _sample_actor_start_positions(
            rng_np,
            eligible_positions=actor_start_positions[split],
            coordination_positions=coordination_start_positions[split],
            size=size,
            coordination_fraction=actor_config.coordination_start_fraction,
        )
        if split == "train":
            guaranteed_coordination_start_sample_count += guaranteed_count
            observed_coordination_start_sample_count += observed_count
        return {
            key: jnp.asarray(value)
            for key, value in roadside_sequence_batch(
                dataset,
                split=split,
                batch_size=size,
                start_positions=positions,
            ).items()
        }

    fixed_validation_batch = {
        key: jnp.asarray(value)
        for key, value in roadside_sequence_batch(
            dataset,
            split="validation",
            batch_size=len(fixed_validation_positions),
            start_positions=np.asarray(fixed_validation_positions),
        ).items()
    }
    fixed_coordination_validation_batch = None
    if fixed_coordination_validation_positions:
        fixed_coordination_validation_batch = {
            key: jnp.asarray(value)
            for key, value in roadside_sequence_batch(
                dataset,
                split="validation",
                batch_size=len(fixed_coordination_validation_positions),
                start_positions=np.asarray(fixed_coordination_validation_positions),
            ).items()
        }
    fixed_validation_rng = jax.random.PRNGKey(seed + 104_729)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sampling_rng = np.random.default_rng(seed)
    if resume_payload is not None:
        sampling_rng.bit_generator.state = resume_payload["sampling_rng_state"]
    initial_actor_hash = _tree_hash(actor_params, jax)
    history: list[dict[str, Any]] = []
    _initial_loss, initial_validation_metrics = total_loss(
        actor_params,
        critic_params,
        slow_critic_params,
        fixed_validation_batch,
        fixed_validation_rng,
        0.0,
    )
    initial_validation_host = {
        key: float(np.asarray(value))
        for key, value in jax.device_get(initial_validation_metrics).items()
    }
    initial_coordination_validation_host: dict[str, float] | None = None
    if fixed_coordination_validation_batch is not None:
        _coordination_loss, coordination_metrics = total_loss(
            actor_params,
            critic_params,
            slow_critic_params,
            fixed_coordination_validation_batch,
            fixed_validation_rng,
            0.0,
        )
        initial_coordination_validation_host = {
            key: float(np.asarray(value))
            for key, value in jax.device_get(coordination_metrics).items()
        }
    initial_validation_row = {
        "global_step": start_step,
        **initial_validation_host,
        **(
            {
                f"coordination_{key}": value
                for key, value in initial_coordination_validation_host.items()
            }
            if initial_coordination_validation_host is not None
            else {}
        ),
    }
    validation_history: list[dict[str, Any]] = [initial_validation_row]
    initial_selection_host = (
        initial_coordination_validation_host
        if initial_coordination_validation_host is not None
        else initial_validation_host
    )
    best_validation = -initial_selection_host["imagined_truncated_return_mean"]
    best_overall_return = initial_validation_host["imagined_truncated_return_mean"]
    best_coordination_return = (
        initial_coordination_validation_host["imagined_truncated_return_mean"]
        if initial_coordination_validation_host is not None
        else None
    )
    best_step = start_step
    best_payload: dict[str, Any] = _checkpoint_payload(
        actor_params,
        critic_params,
        slow_critic_params,
        actor_optimizer_state,
        critic_optimizer_state,
        actor_config,
        start_step,
        manifest,
        world_model_checkpoint,
        rng,
        sampling_rng.bit_generator.state,
        jax,
    )
    started = time.monotonic()
    for local_step in range(1, max_updates + 1):
        step = start_step + local_step
        batch = batch_for("train", batch_size, sampling_rng)
        rng, update_rng = jax.random.split(rng)
        (
            actor_params,
            critic_params,
            slow_critic_params,
            actor_optimizer_state,
            critic_optimizer_state,
            metrics,
        ) = update(
            actor_params,
            critic_params,
            slow_critic_params,
            actor_optimizer_state,
            critic_optimizer_state,
            batch,
            update_rng,
        )
        host = {
            key: float(np.asarray(value))
            for key, value in jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in host.values()):
            raise RuntimeError(f"v26 imagined training produced NaN/Inf: {host}")
        history.append({"global_step": step, **host})
        if step % validation_every == 0 or local_step == max_updates:
            _loss, validation_metrics = total_loss(
                actor_params,
                critic_params,
                slow_critic_params,
                fixed_validation_batch,
                fixed_validation_rng,
                0.0,
            )
            validation_host = {
                key: float(np.asarray(value))
                for key, value in jax.device_get(validation_metrics).items()
            }
            coordination_validation_host: dict[str, float] | None = None
            if fixed_coordination_validation_batch is not None:
                _coordination_loss, coordination_metrics = total_loss(
                    actor_params,
                    critic_params,
                    slow_critic_params,
                    fixed_coordination_validation_batch,
                    fixed_validation_rng,
                    0.0,
                )
                coordination_validation_host = {
                    key: float(np.asarray(value))
                    for key, value in jax.device_get(coordination_metrics).items()
                }
            validation_history.append(
                {
                    "global_step": step,
                    **validation_host,
                    **(
                        {
                            f"coordination_{key}": value
                            for key, value in coordination_validation_host.items()
                        }
                        if coordination_validation_host is not None
                        else {}
                    ),
                }
            )
            selection_host = (
                coordination_validation_host
                if coordination_validation_host is not None
                else validation_host
            )
            score = -selection_host["imagined_truncated_return_mean"]
            if score < best_validation:
                best_validation = score
                best_step = step
                best_overall_return = validation_host["imagined_truncated_return_mean"]
                best_coordination_return = (
                    coordination_validation_host["imagined_truncated_return_mean"]
                    if coordination_validation_host is not None
                    else None
                )
                best_payload = _checkpoint_payload(
                    actor_params,
                    critic_params,
                    slow_critic_params,
                    actor_optimizer_state,
                    critic_optimizer_state,
                    actor_config,
                    step,
                    manifest,
                    world_model_checkpoint,
                    rng,
                    sampling_rng.bit_generator.state,
                    jax,
                )
    final_actor_hash = _tree_hash(actor_params, jax)
    if final_actor_hash == initial_actor_hash:
        raise RuntimeError("v26 imagined Actor parameters did not update.")
    if _tree_hash(world_params, jax) != frozen_world_hash:
        raise RuntimeError(
            "v26 imagined training mutated frozen World Model parameters."
        )
    initial_overall_return = initial_validation_host["imagined_truncated_return_mean"]
    initial_coordination_return = (
        initial_coordination_validation_host["imagined_truncated_return_mean"]
        if initial_coordination_validation_host is not None
        else None
    )
    initial_policy_relevant_return = (
        initial_coordination_return
        if initial_coordination_return is not None
        else initial_overall_return
    )
    best_policy_relevant_return = -best_validation
    validation_gate = actor_validation_gate(
        start_step=start_step,
        best_step=best_step,
        initial_overall_return=initial_overall_return,
        best_overall_return=best_overall_return,
        initial_coordination_return=initial_coordination_return,
        best_coordination_return=best_coordination_return,
        inherited_eligibility=bool(
            resume_payload is not None
            and resume_payload.get("eligible_for_online_evaluation", False)
        ),
    )
    relative_validation_improvement = validation_gate[
        "policy_relevant_relative_improvement"
    ]
    eligible_for_online_evaluation = validation_gate["eligible_for_online_evaluation"]
    best_payload["eligible_for_online_evaluation"] = eligible_for_online_evaluation
    best_payload["validation_gate"] = validation_gate
    checkpoint_manifest = _save_checkpoint(output_dir / "best_checkpoint", best_payload)
    _write_csv(output_dir / "training_history.csv", history)
    _write_csv(output_dir / "validation_history.csv", validation_history)
    result = {
        "schema_version": V26_IMAGINED_ACTOR_SCHEMA,
        "control_semantics": V26_CONTROL_SEMANTICS,
        "training_objective": "rssm_imagined_lambda_return_pathwise_actor_critic",
        "training_action_mode": "support_scaled_bounded_gaussian_exploration",
        "validation_action_mode": "deterministic_actor_mean",
        "validation_exploration_standard_deviation": 0.0,
        "singleton_service_priority_semantics": "forced_neutral_without_ordering_choice",
        "coordination_start_sampling_contract": (
            "guaranteed_multi_icv_fraction_when_available"
        ),
        "imagination_horizon": actor_config.imagination_horizon,
        "action_lower_bound_by_field": list(actor_config.action_lower_bound_by_field),
        "action_upper_bound_by_field": list(actor_config.action_upper_bound_by_field),
        "behavior_cloning_loss_enabled": False,
        "projected_action_nll_enabled": False,
        "critic_gradient_isolated_from_actor": True,
        "world_model_frozen": True,
        "actor_parameters_updated": True,
        "updates_completed": len(history),
        "start_step": start_step,
        "final_step": start_step + len(history),
        "parameter_transfer_applied": resume_actor_checkpoint is not None,
        "resume_actor_checkpoint": resume_source,
        "resume_actor_checkpoint_sha256": resume_source_sha256,
        "best_validation_score": best_validation,
        "best_step": best_step,
        "initial_validation_metrics": validation_history[0],
        "validation_selection_metric": validation_gate["selection_metric"],
        "validation_gate": validation_gate,
        "best_validation_return_improvement": (
            best_policy_relevant_return - initial_policy_relevant_return
        ),
        "best_validation_relative_improvement": relative_validation_improvement,
        "best_overall_validation_return": best_overall_return,
        "best_overall_validation_relative_improvement": validation_gate[
            "overall_relative_improvement"
        ],
        "best_coordination_validation_return": best_coordination_return,
        "best_coordination_validation_relative_improvement": (
            validation_gate["policy_relevant_relative_improvement"]
            if initial_coordination_return is not None
            else None
        ),
        "eligible_for_online_evaluation": eligible_for_online_evaluation,
        "fixed_validation_position_count": len(fixed_validation_positions),
        "fixed_validation_coordination_position_count": len(
            fixed_coordination_validation_positions
        ),
        "fixed_validation_coordination_position_fraction": (
            len(fixed_coordination_validation_positions)
            / len(fixed_validation_positions)
        ),
        "fixed_validation_position_sha256": hashlib.sha256(
            np.asarray(fixed_validation_positions, np.int64).tobytes()
        ).hexdigest(),
        "fixed_validation_episode_count": len(
            {
                int(
                    dataset["arrays"]["episode_id"][
                        dataset["starts"]["validation"][position]
                    ]
                )
                for position in fixed_validation_positions
            }
        ),
        "fixed_validation_rng_seed": seed + 104_729,
        "train_active_start_count": len(actor_start_positions["train"]),
        "train_coordination_start_count": len(coordination_start_positions["train"]),
        "validation_active_start_count": len(actor_start_positions["validation"]),
        "validation_coordination_start_count": len(
            coordination_start_positions["validation"]
        ),
        "guaranteed_coordination_start_sample_count": (
            guaranteed_coordination_start_sample_count
        ),
        "observed_coordination_start_sample_count": (
            observed_coordination_start_sample_count
        ),
        "elapsed_seconds": time.monotonic() - started,
        "checkpoint": checkpoint_manifest,
        "final_training_metrics": history[-1],
        "final_validation_metrics": validation_history[-1],
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _checkpoint_payload(
    actor_params: Any,
    critic_params: Any,
    slow_critic_params: Any,
    actor_optimizer_state: Any,
    critic_optimizer_state: Any,
    config: V26ImaginedActorCriticConfig,
    global_step: int,
    replay_manifest: Mapping[str, Any],
    world_model_checkpoint: Path,
    rng: Any,
    sampling_rng_state: Mapping[str, Any],
    jax: Any,
) -> dict[str, Any]:
    return {
        "schema_version": V26_IMAGINED_ACTOR_SCHEMA,
        "config": asdict(config),
        "actor_params": jax.device_get(actor_params),
        "critic_params": jax.device_get(critic_params),
        "slow_critic_params": jax.device_get(slow_critic_params),
        "actor_optimizer_state": jax.device_get(actor_optimizer_state),
        "critic_optimizer_state": jax.device_get(critic_optimizer_state),
        "rng": jax.device_get(rng),
        "sampling_rng_state": dict(sampling_rng_state),
        "global_step": int(global_step),
        "replay_sha256": replay_manifest["replay_sha256"],
        "world_model_checkpoint": str(Path(world_model_checkpoint).resolve()),
        "world_model_checkpoint_sha256": _sha256(
            Path(world_model_checkpoint) / "checkpoint.pkl"
        ),
    }


def _save_checkpoint(directory: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pkl"
    with checkpoint.open("wb") as handle:
        pickle.dump(dict(payload), handle)
    digest = _sha256(checkpoint)
    manifest = {
        "schema_version": V26_IMAGINED_ACTOR_SCHEMA,
        "global_step": int(payload["global_step"]),
        "checkpoint_sha256": digest,
        "control_semantics": V26_CONTROL_SEMANTICS,
        "action_dimension": int(payload["config"]["action_dimension"]),
        "imagination_horizon": int(payload["config"]["imagination_horizon"]),
        "behavior_cloning_loss_enabled": False,
        "projected_action_nll_enabled": False,
        "critic_gradient_isolated_from_actor": True,
        "fixed_validation_windows_and_rng": True,
        "validation_action_mode": "deterministic_actor_mean",
        "singleton_service_priority_semantics": "forced_neutral_without_ordering_choice",
        "coordination_start_fraction": float(
            payload["config"]["coordination_start_fraction"]
        ),
        "validation_selection_metric": dict(payload.get("validation_gate") or {}).get(
            "selection_metric"
        ),
        "minimum_policy_relevant_validation_improvement": (
            V26_MINIMUM_POLICY_RELEVANT_VALIDATION_IMPROVEMENT
        ),
        "overall_validation_non_regression_required": True,
        "eligible_for_online_evaluation": bool(
            payload.get("eligible_for_online_evaluation", False)
        ),
        "approved_for_online_control": False,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def load_v26_actor_checkpoint(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = directory / "checkpoint.pkl"
    if manifest.get("schema_version") != V26_IMAGINED_ACTOR_SCHEMA or _sha256(
        checkpoint
    ) != manifest.get("checkpoint_sha256"):
        raise ValueError("v26 imagined Actor checkpoint schema/hash mismatch.")
    with checkpoint.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != V26_IMAGINED_ACTOR_SCHEMA:
        raise ValueError("v26 imagined Actor payload schema mismatch.")
    return payload


def _require_approved_world_model_checkpoint(directory: Path) -> None:
    manifest = json.loads(
        (Path(directory) / "manifest.json").read_text(encoding="utf-8")
    )
    if not bool(manifest.get("approved_for_downstream", False)):
        raise RuntimeError(
            "v26 Actor training requires a reviewed World Model checkpoint."
        )


def _tree_hash(tree: Any, jax: Any) -> str:
    digest = hashlib.sha256()
    for value in jax.tree.leaves(tree):
        array = np.asarray(jax.device_get(value))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _motion_eligible_start_positions(
    dataset: Mapping[str, Any],
    *,
    split: str,
    sequence_length: int,
) -> list[int]:
    """Return indices into ``dataset['starts'][split]`` with an active last slot."""

    action_mask = dataset["arrays"].get("joint_action_mask")
    if action_mask is None:
        raise ValueError("v26 imagined training requires joint_action_mask.")
    positions: list[int] = []
    for position, start in enumerate(dataset["starts"][split]):
        final_index = int(start) + int(sequence_length) - 1
        if float(np.asarray(action_mask[final_index]).sum()) > 0.5:
            positions.append(position)
    return positions


def _coordination_eligible_start_positions(
    dataset: Mapping[str, Any],
    *,
    split: str,
    sequence_length: int,
) -> list[int]:
    """Return active starts whose final state has an actual ordering choice."""

    action_mask = dataset["arrays"].get("joint_action_mask")
    if action_mask is None:
        raise ValueError("v26 imagined training requires joint_action_mask.")
    return [
        position
        for position, start in enumerate(dataset["starts"][split])
        if float(np.asarray(action_mask[int(start) + int(sequence_length) - 1]).sum())
        > 1.5
    ]


def _sample_actor_start_positions(
    rng: np.random.Generator,
    *,
    eligible_positions: list[int],
    coordination_positions: list[int],
    size: int,
    coordination_fraction: float,
) -> tuple[np.ndarray, int, int]:
    if size <= 0 or not eligible_positions:
        raise ValueError("v26 Actor start sample is empty.")
    if not 0.0 <= coordination_fraction <= 1.0:
        raise ValueError("v26 Actor coordination fraction must be in [0, 1].")
    eligible = np.asarray(eligible_positions, np.int64)
    coordination = np.asarray(coordination_positions, np.int64)
    if coordination.size and not set(coordination.tolist()) <= set(eligible.tolist()):
        raise ValueError("v26 coordination starts are not active starts.")
    guaranteed = (
        min(size, int(math.ceil(size * coordination_fraction)))
        if coordination.size
        else 0
    )
    selected = np.concatenate(
        (
            rng.choice(coordination, size=guaranteed, replace=True),
            rng.choice(eligible, size=size - guaranteed, replace=True),
        )
    )
    rng.shuffle(selected)
    coordination_set = set(coordination.tolist())
    observed = sum(int(position) in coordination_set for position in selected)
    return selected, guaranteed, observed


def _stratified_motion_validation_positions(
    dataset: Mapping[str, Any],
    *,
    eligible_positions: list[int],
    coordination_positions: list[int] | None = None,
    sample_count: int,
    minimum_coordination_fraction: float = 0.0,
) -> list[int]:
    """Fix held-out windows with episode and coordination coverage."""

    available = dataset["starts"]["validation"]
    if sample_count <= 0 or not eligible_positions:
        raise ValueError("v26 fixed validation selection is empty.")
    if not 0.0 <= minimum_coordination_fraction <= 1.0:
        raise ValueError("v26 validation coordination fraction must be in [0, 1].")
    coordination_set = set(coordination_positions or ())
    if not coordination_set <= set(eligible_positions):
        raise ValueError("v26 validation coordination starts are not active starts.")
    episodes = dataset["arrays"]["episode_id"]
    by_episode: dict[int, list[int]] = {}
    for position in eligible_positions:
        if position < 0 or position >= len(available):
            raise ValueError("v26 validation position is out of range.")
        episode_id = int(episodes[available[position]])
        by_episode.setdefault(episode_id, []).append(position)
    target = min(int(sample_count), len(eligible_positions))
    episode_ids = sorted(by_episode)
    if target < len(episode_ids):
        raise ValueError(
            "v26 fixed validation batch cannot cover every held-out episode."
        )
    selected: list[int] = []
    for episode_id in episode_ids:
        positions = by_episode[episode_id]
        coordinated = [
            position for position in positions if position in coordination_set
        ]
        pool = coordinated or positions
        selected.append(pool[len(pool) // 2])
    desired_coordination_count = min(
        len(coordination_set),
        int(math.ceil(target * minimum_coordination_fraction)),
    )
    selected_set = set(selected)
    remaining_coordination = sorted(coordination_set - selected_set)
    needed_coordination = max(
        0,
        desired_coordination_count
        - sum(position in coordination_set for position in selected),
    )
    if needed_coordination:
        selected.extend(
            remaining_coordination[int(index)]
            for index in np.linspace(
                0,
                len(remaining_coordination) - 1,
                min(needed_coordination, len(remaining_coordination)),
            )
        )
    if len(selected) < target:
        selected_set = set(selected)
        remaining = [
            position for position in eligible_positions if position not in selected_set
        ]
        selected.extend(
            remaining[int(index)]
            for index in np.linspace(
                0,
                len(remaining) - 1,
                min(target - len(selected), len(remaining)),
            )
        )
    return sorted(set(selected))[:target]
