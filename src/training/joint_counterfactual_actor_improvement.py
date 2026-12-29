from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import pickle
import time
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_actor_critic import (
    JointActorCriticBatch,
    JointActorCriticTrainer,
    joint_actor_critic_outputs,
)
from src.agents.roadside.joint_counterfactual_critic import (
    JointCounterfactualCriticTrainer,
)
from src.training.joint_actor_training import _causal_continuity_inputs
from src.training.joint_counterfactual_critic_training import (
    _critic_features,
)
from src.training.joint_counterfactual_policy_dataset import (
    COUNTERFACTUAL_POLICY_DATASET_SCHEMAS,
)


JOINT_COUNTERFACTUAL_ACTOR_IMPROVEMENT_SCHEMA = (
    "roadside_joint_counterfactual_actor_improvement_v2_all_safe_validation"
)


@dataclass(frozen=True)
class JointCounterfactualActorImprovementConfig:
    updates: int = 600
    evaluation_interval: int = 10
    early_stop_patience: int = 30
    learning_rate: float = 1.0e-4
    gradient_clip: float = 10.0
    counterfactual_loss_weight: float = 1.0
    anchor_loss_weight: float = 2.0
    parameter_trust_region_weight: float = 1.0e-3
    q_advantage_temperature: float = 0.05
    minimum_candidate_weight: float = 0.05
    anchor_training_sample_count: int = 1_024
    anchor_validation_sample_count: int = 512
    minimum_validation_arrival_improvement: float = 0.05
    maximum_validation_priority_mae_ratio: float = 1.05
    maximum_anchor_active_drift: float = 0.03
    maximum_anchor_field_drift: float = 0.05
    maximum_anchor_maximum_active_drift: float = 0.15
    minimum_validation_on_support_utility_improvement: float = 0.0

    def __post_init__(self) -> None:
        positive = (
            self.updates,
            self.evaluation_interval,
            self.early_stop_patience,
            self.learning_rate,
            self.gradient_clip,
            self.counterfactual_loss_weight,
            self.anchor_loss_weight,
            self.q_advantage_temperature,
            self.minimum_candidate_weight,
            self.anchor_training_sample_count,
            self.anchor_validation_sample_count,
        )
        if min(positive) <= 0.0 or self.parameter_trust_region_weight < 0.0:
            raise ValueError("Counterfactual Actor optimizer values are invalid.")
        unit = (
            self.minimum_validation_arrival_improvement,
            self.maximum_validation_priority_mae_ratio,
            self.maximum_anchor_active_drift,
            self.maximum_anchor_field_drift,
            self.maximum_anchor_maximum_active_drift,
        )
        if any(value < 0.0 for value in unit):
            raise ValueError("Counterfactual Actor gate thresholds are invalid.")


def improve_joint_actor_from_counterfactuals(
    *,
    base_actor_checkpoint: Path,
    critic_checkpoint: Path,
    counterfactual_dataset_dir: Path,
    anchor_replay_dir: Path,
    anchor_latent_dir: Path,
    output_dir: Path,
    config: JointCounterfactualActorImprovementConfig | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import optax

    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Formal counterfactual Actor improvement requires GPU, got {jax.default_backend()}."
        )
    cfg = config or JointCounterfactualActorImprovementConfig()
    base_actor_checkpoint = Path(base_actor_checkpoint).resolve()
    critic_checkpoint = Path(critic_checkpoint).resolve()
    dataset_dir = Path(counterfactual_dataset_dir).resolve()
    anchor_replay_dir = Path(anchor_replay_dir).resolve()
    anchor_latent_dir = Path(anchor_latent_dir).resolve()
    output_dir = Path(output_dir).resolve()
    base_manifest = _read_json(base_actor_checkpoint / "manifest.json")
    critic_manifest = _read_json(critic_checkpoint / "manifest.json")
    dataset_manifest = _read_json(dataset_dir / "manifest.json")
    if not bool(critic_manifest.get("approved_for_actor_improvement")):
        raise RuntimeError(
            "Counterfactual Actor requires an approved efficiency Critic."
        )
    if bool(critic_manifest.get("approved_for_risk_screening")):
        raise RuntimeError(
            "Initial Actor improvement expects the sparse-risk Critic to remain unapproved."
        )
    if dataset_manifest.get("schema_version") not in (
        COUNTERFACTUAL_POLICY_DATASET_SCHEMAS
    ):
        raise ValueError("Counterfactual Actor dataset schema is incompatible.")
    dataset_path = _resolve_payload(
        dataset_manifest,
        "data_path",
        dataset_dir,
        "joint_counterfactual_policy_v1.npz",
    )
    if _sha256(dataset_path) != dataset_manifest.get("data_sha256"):
        raise ValueError("Counterfactual Actor dataset hash mismatch.")
    with np.load(dataset_path, allow_pickle=False) as source:
        counterfactual = {key: np.asarray(source[key]) for key in source.files}
    _validate_counterfactual_split(counterfactual)

    critic = JointCounterfactualCriticTrainer.restore(critic_checkpoint)
    with (critic_checkpoint / "checkpoint.pkl").open("rb") as handle:
        critic_payload = pickle.load(handle)
    critic_preprocessing = critic_payload["preprocessing"]
    critic_features = _critic_features(
        counterfactual,
        preprocessing=critic_preprocessing,
    )
    critic_output = critic.outputs(critic_features)
    conservative_q = np.minimum(
        critic_output["normalized_q1"], critic_output["normalized_q2"]
    )
    candidate_weight = _counterfactual_candidate_weights(
        counterfactual,
        conservative_q=conservative_q,
        q_temperature=cfg.q_advantage_temperature,
        minimum_weight=cfg.minimum_candidate_weight,
    )
    counterfactual_train_indices = np.flatnonzero(
        (counterfactual["split"] == "train") & (counterfactual["safe_candidate"] == 1)
    )
    counterfactual_validation_target_indices = np.flatnonzero(
        (counterfactual["split"] == "validation")
        & (counterfactual["is_group_best_safe"] == 1)
    )
    counterfactual_validation_candidate_indices = np.flatnonzero(
        (counterfactual["split"] == "validation")
        & (counterfactual["safe_candidate"] == 1)
    )
    if (
        not len(counterfactual_train_indices)
        or not len(counterfactual_validation_target_indices)
        or not len(counterfactual_validation_candidate_indices)
    ):
        raise ValueError("Counterfactual Actor split has no safe policy targets.")

    anchor_replay_manifest = _read_json(anchor_replay_dir / "manifest.json")
    anchor_latent_manifest = _read_json(anchor_latent_dir / "manifest.json")
    anchor_replay_path = _resolve_payload(
        anchor_replay_manifest,
        "replay_path",
        anchor_replay_dir,
        "roadside_joint_replay_v1.npz",
    )
    anchor_latent_path = _resolve_payload(
        anchor_latent_manifest,
        "latent_path",
        anchor_latent_dir,
        "roadside_joint_source_posterior_latent_v1.npz",
    )
    _validate_anchor_manifests(
        replay_manifest=anchor_replay_manifest,
        latent_manifest=anchor_latent_manifest,
        replay_path=anchor_replay_path,
        latent_path=anchor_latent_path,
    )
    with np.load(anchor_replay_path, allow_pickle=False) as source:
        anchor_replay = {key: np.asarray(source[key]) for key in source.files}
    with np.load(anchor_latent_path, allow_pickle=False) as source:
        anchor_latent = {key: np.asarray(source[key]) for key in source.files}
    if len(anchor_replay["reward"]) != len(anchor_latent["latent"]):
        raise ValueError("Counterfactual Actor anchor rows do not align.")
    anchor_continuity_action, anchor_continuity_mask = _causal_continuity_inputs(
        anchor_replay,
        maximum_icvs=int(anchor_replay_manifest["maximum_icvs"]),
        planning_horizon_seconds=30.0,
    )
    anchor_training_indices, anchor_validation_indices = _anchor_indices(
        anchor_replay,
        training_count=cfg.anchor_training_sample_count,
        validation_count=cfg.anchor_validation_sample_count,
        seed=seed,
    )

    actor = JointActorCriticTrainer.restore(base_actor_checkpoint)
    if actor.config.action_dimension != 128 or not (
        actor.config.causal_continuity_input
        and actor.config.separate_continuity_residual_head
        and actor.config.bounded_continuity_residual
    ):
        raise ValueError("Counterfactual Actor base architecture is incompatible.")
    base_actor_params = jax.tree.map(lambda value: value.copy(), actor.actor_params)
    base_value_params = actor.value_params
    fixed_trunk = tuple(base_actor_params[:-1])
    final_layer = base_actor_params[-1]
    mean_dimension = 2 * actor.config.action_dimension
    trainable = {
        "weight": final_layer["weight"][:, :mean_dimension].copy(),
        "bias": final_layer["bias"][:mean_dimension].copy(),
    }
    initial_trainable = jax.tree.map(lambda value: value.copy(), trainable)
    fixed_scale = {
        "weight": final_layer["weight"][:, mean_dimension:].copy(),
        "bias": final_layer["bias"][mean_dimension:].copy(),
    }
    train_column_mask = np.asarray(
        [
            float((index % actor.config.action_dimension) % 4 in (0, 1))
            for index in range(mean_dimension)
        ],
        np.float32,
    )
    train_column_mask_device = jnp.asarray(train_column_mask)

    counterfactual_train_batch = _actor_batch(
        counterfactual,
        counterfactual_train_indices,
        slot_mask_key="request_mask",
        target_key="proposed_action",
    )
    counterfactual_validation_batch = _actor_batch(
        counterfactual,
        counterfactual_validation_target_indices,
        slot_mask_key="request_mask",
        target_key="proposed_action",
    )
    counterfactual_validation_candidate_batch = _actor_batch(
        counterfactual,
        counterfactual_validation_candidate_indices,
        slot_mask_key="request_mask",
        target_key="proposed_action",
    )
    anchor_training_batch = _anchor_batch(
        replay=anchor_replay,
        latent=anchor_latent["latent"],
        continuity_action=anchor_continuity_action,
        continuity_mask=anchor_continuity_mask,
        indices=anchor_training_indices,
    )
    anchor_validation_batch = _anchor_batch(
        replay=anchor_replay,
        latent=anchor_latent["latent"],
        continuity_action=anchor_continuity_action,
        continuity_mask=anchor_continuity_mask,
        indices=anchor_validation_indices,
    )

    device_cf_train = _device_batch(counterfactual_train_batch, jnp=jnp)
    device_anchor_train = _device_batch(anchor_training_batch, jnp=jnp)
    base_anchor_train_output = joint_actor_critic_outputs(
        {"actor": base_actor_params, "value": base_value_params},
        device_anchor_train,
        actor.config,
        actor.support,
        jax=jax,
        jnp=jnp,
    )["action_mean"]
    sample_weight = jnp.asarray(
        candidate_weight[counterfactual_train_indices], jnp.float32
    )

    def assemble_actor(trainable_params: Mapping[str, Any]):
        return (
            *fixed_trunk,
            {
                "weight": jnp.concatenate(
                    (trainable_params["weight"], fixed_scale["weight"]), axis=-1
                ),
                "bias": jnp.concatenate(
                    (trainable_params["bias"], fixed_scale["bias"]), axis=-1
                ),
            },
        )

    def actor_loss(trainable_params: Mapping[str, Any]):
        assembled = assemble_actor(trainable_params)
        cf_output = joint_actor_critic_outputs(
            {"actor": assembled, "value": base_value_params},
            device_cf_train,
            actor.config,
            actor.support,
            jax=jax,
            jnp=jnp,
        )["action_mean"]
        anchor_output = joint_actor_critic_outputs(
            {"actor": assembled, "value": base_value_params},
            device_anchor_train,
            actor.config,
            actor.support,
            jax=jax,
            jnp=jnp,
        )["action_mean"]
        action_field_index = jnp.arange(actor.config.action_dimension) % 4
        learned_field = ((action_field_index == 0) | (action_field_index == 1)).astype(
            jnp.float32
        )
        cf_mask = (
            jnp.repeat(device_cf_train.slot_mask, 4, axis=-1) * (learned_field[None, :])
        )
        cf_error = cf_output - device_cf_train.behavior_action
        cf_huber = jnp.where(
            jnp.abs(cf_error) <= 0.1,
            0.5 * jnp.square(cf_error) / 0.1,
            jnp.abs(cf_error) - 0.05,
        )
        cf_weight = cf_mask * sample_weight[:, None]
        cf_loss = (cf_huber * cf_weight).sum() / jnp.maximum(cf_weight.sum(), 1.0)
        anchor_mask = (
            jnp.repeat(device_anchor_train.slot_mask, 4, axis=-1)
            * (learned_field[None, :])
        )
        anchor_loss = (
            jnp.square(anchor_output - base_anchor_train_output) * anchor_mask
        ).sum() / jnp.maximum(anchor_mask.sum(), 1.0)
        parameter_loss = sum(
            jnp.square(value - initial_trainable[key]).mean()
            for key, value in trainable_params.items()
        )
        loss = (
            cfg.counterfactual_loss_weight * cf_loss
            + cfg.anchor_loss_weight * anchor_loss
            + cfg.parameter_trust_region_weight * parameter_loss
        )
        return loss, {
            "loss": loss,
            "counterfactual_loss": cf_loss,
            "anchor_loss": anchor_loss,
            "parameter_trust_region_loss": parameter_loss,
        }

    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.gradient_clip),
        optax.adam(cfg.learning_rate),
    )
    optimizer_state = optimizer.init(trainable)

    @jax.jit
    def update(trainable_params: Mapping[str, Any], optimizer_state_value: Any):
        (_, metrics), gradients = jax.value_and_grad(actor_loss, has_aux=True)(
            trainable_params
        )
        gradients = {
            "weight": gradients["weight"] * train_column_mask_device[None, :],
            "bias": gradients["bias"] * train_column_mask_device,
        }
        updates, optimizer_state_value = optimizer.update(
            gradients,
            optimizer_state_value,
            trainable_params,
        )
        trainable_params = optax.apply_updates(trainable_params, updates)
        metrics = dict(metrics)
        metrics.update(
            {
                "gradient_norm": optax.tree.norm(gradients),
                "update_norm": optax.tree.norm(updates),
            }
        )
        return trainable_params, optimizer_state_value, metrics

    def predict(
        trainable_params: Mapping[str, Any], batch: JointActorCriticBatch
    ) -> np.ndarray:
        output = joint_actor_critic_outputs(
            {"actor": assemble_actor(trainable_params), "value": base_value_params},
            _device_batch(batch, jnp=jnp),
            actor.config,
            actor.support,
            jax=jax,
            jnp=jnp,
        )["action_mean"]
        return np.asarray(jax.device_get(output), np.float32)

    base_cf_validation_output = predict(
        initial_trainable, counterfactual_validation_batch
    )
    base_cf_validation_candidate_output = predict(
        initial_trainable, counterfactual_validation_candidate_batch
    )
    base_anchor_validation_output = predict(initial_trainable, anchor_validation_batch)
    initial_validation = _actor_validation_metrics(
        output=base_cf_validation_output,
        target=np.asarray(counterfactual_validation_batch.behavior_action, np.float32),
        slot_mask=np.asarray(counterfactual_validation_batch.slot_mask, np.float32),
    )
    initial_on_support = _actor_on_support_metrics(
        counterfactual,
        indices=counterfactual_validation_candidate_indices,
        actor_output=base_cf_validation_candidate_output,
    )
    initial_validation.update(initial_on_support)
    best_validation = dict(initial_validation)
    best_trainable = jax.tree.map(lambda value: value.copy(), initial_trainable)
    best_score = _actor_validation_score(
        initial_validation,
        maximum_anchor_maximum_active_drift=(cfg.maximum_anchor_maximum_active_drift),
    )
    best_step = 0
    patience = 0
    history: list[dict[str, Any]] = []
    started = time.monotonic()
    stop_reason = "completed_requested_updates"
    hard_errors = {
        "sumo_access_count": 0,
        "world_model_update_count": 0,
        "value_update_count": 0,
        "risk_model_update_count": 0,
        "critic_update_count": 0,
        "validation_row_gradient_access_count": 0,
        "seed100_access_count": 0,
        "cpu_fallback_count": 0,
        "nan_inf_count": 0,
        "masked_action_leakage_count": 0,
        "action_bound_violation_count": 0,
        "frozen_parameter_change_count": 0,
    }
    for step in range(1, cfg.updates + 1):
        trainable, optimizer_state, metrics = update(trainable, optimizer_state)
        metric_values = {
            key: float(np.asarray(value))
            for key, value in jax.device_get(metrics).items()
        }
        if not all(math.isfinite(value) for value in metric_values.values()):
            hard_errors["nan_inf_count"] += 1
            stop_reason = "non_finite_training_metric"
            break
        if step == 1 or step % cfg.evaluation_interval == 0 or step == cfg.updates:
            cf_validation_output = predict(trainable, counterfactual_validation_batch)
            cf_validation_candidate_output = predict(
                trainable, counterfactual_validation_candidate_batch
            )
            anchor_validation_output = predict(trainable, anchor_validation_batch)
            validation = _actor_validation_metrics(
                output=cf_validation_output,
                target=np.asarray(
                    counterfactual_validation_batch.behavior_action,
                    np.float32,
                ),
                slot_mask=np.asarray(
                    counterfactual_validation_batch.slot_mask, np.float32
                ),
            )
            validation.update(
                _actor_on_support_metrics(
                    counterfactual,
                    indices=counterfactual_validation_candidate_indices,
                    actor_output=cf_validation_candidate_output,
                )
            )
            validation.update(
                _anchor_drift_metrics(
                    output=anchor_validation_output,
                    base_output=base_anchor_validation_output,
                    slot_mask=np.asarray(anchor_validation_batch.slot_mask, np.float32),
                )
            )
            row = {
                "step": step,
                **{f"train_{key}": value for key, value in metric_values.items()},
                **{f"validation_{key}": value for key, value in validation.items()},
            }
            history.append(row)
            score = _actor_validation_score(
                validation,
                maximum_anchor_maximum_active_drift=(
                    cfg.maximum_anchor_maximum_active_drift
                ),
            )
            if score < best_score - 1.0e-7:
                best_score = score
                best_validation = dict(validation)
                best_trainable = jax.tree.map(lambda value: value.copy(), trainable)
                best_step = step
                patience = 0
            else:
                patience += 1
            if patience >= cfg.early_stop_patience:
                stop_reason = "validation_patience_exhausted"
                break

    final_actor_params = assemble_actor(best_trainable)
    if not _frozen_actor_parameters_equal(
        base_actor_params,
        final_actor_params,
        action_dimension=actor.config.action_dimension,
    ):
        hard_errors["frozen_parameter_change_count"] += 1
    final_cf_output = predict(best_trainable, counterfactual_validation_batch)
    final_cf_candidate_output = predict(
        best_trainable, counterfactual_validation_candidate_batch
    )
    final_anchor_output = predict(best_trainable, anchor_validation_batch)
    restored_metrics = _actor_validation_metrics(
        output=final_cf_output,
        target=np.asarray(counterfactual_validation_batch.behavior_action, np.float32),
        slot_mask=np.asarray(counterfactual_validation_batch.slot_mask, np.float32),
    )
    restored_metrics.update(
        _actor_on_support_metrics(
            counterfactual,
            indices=counterfactual_validation_candidate_indices,
            actor_output=final_cf_candidate_output,
        )
    )
    restored_metrics.update(
        _anchor_drift_metrics(
            output=final_anchor_output,
            base_output=base_anchor_validation_output,
            slot_mask=np.asarray(anchor_validation_batch.slot_mask, np.float32),
        )
    )
    if best_step > 0 and not _metrics_close(best_validation, restored_metrics):
        raise RuntimeError(
            "Counterfactual Actor best parameters did not restore exactly."
        )
    best_validation = restored_metrics
    improvement = (
        initial_validation["arrival_offset_mae"] - best_validation["arrival_offset_mae"]
    ) / max(initial_validation["arrival_offset_mae"], 1.0e-8)
    on_support_utility_improvement = (
        best_validation["on_support_mean_utility"]
        - initial_validation["on_support_mean_utility"]
    )
    checks = {
        "updated_from_base": best_step > 0,
        "validation_arrival_improved": improvement
        >= cfg.minimum_validation_arrival_improvement,
        "validation_priority_noninferior": best_validation["priority_mae"]
        <= cfg.maximum_validation_priority_mae_ratio
        * initial_validation["priority_mae"],
        "validation_on_support_utility_noninferior": (
            on_support_utility_improvement
            >= cfg.minimum_validation_on_support_utility_improvement
        ),
        "validation_on_support_regret_noninferior": best_validation[
            "on_support_mean_regret"
        ]
        <= initial_validation["on_support_mean_regret"] + 1.0e-9,
        "anchor_active_drift_bounded": best_validation["anchor_active_action_mae"]
        <= cfg.maximum_anchor_active_drift,
        "anchor_priority_drift_bounded": best_validation["anchor_priority_mae"]
        <= cfg.maximum_anchor_field_drift,
        "anchor_arrival_drift_bounded": best_validation["anchor_arrival_mae"]
        <= cfg.maximum_anchor_field_drift,
        "anchor_maximum_active_drift_bounded": best_validation[
            "anchor_maximum_active_drift"
        ]
        <= cfg.maximum_anchor_maximum_active_drift,
        "masked_action_leakage_zero": best_validation["masked_action_leakage"] == 0.0,
        "action_bounds_valid": best_validation["action_bound_violation_count"] == 0.0,
        "hard_errors_zero": not any(hard_errors.values()),
    }
    eligible = all(checks.values())
    actor.actor_params = final_actor_params
    actor.actor_optimizer_state = actor.actor_optimizer.init(actor.actor_params)
    actor.global_step += best_step
    dependencies = dict(base_manifest.get("dependencies", {}))
    dependencies.update(
        {
            "base_actor_checkpoint": _sha256(base_actor_checkpoint / "checkpoint.pkl"),
            "counterfactual_efficiency_critic": _sha256(
                critic_checkpoint / "checkpoint.pkl"
            ),
            "counterfactual_policy_dataset": str(dataset_manifest["data_sha256"]),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_manifest = actor.save_checkpoint(
        output_dir / "best_checkpoint",
        dependencies=dependencies,
    )
    checkpoint_path = output_dir / "best_checkpoint/manifest.json"
    checkpoint_manifest.update(
        {
            "eligible_for_shadow_review": eligible,
            "approved_for_control": False,
            "counterfactual_actor_improvement": True,
            "trainable_actor_fields": ["priority", "arrival_offset"],
            "frozen_actor_fields": ["target_speed", "flexibility", "scale"],
            "frozen_actor_trunk": True,
            "validation_metrics": best_validation,
            "gate_checks": checks,
        }
    )
    checkpoint_path.write_text(
        json.dumps(checkpoint_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    result = {
        "schema_version": JOINT_COUNTERFACTUAL_ACTOR_IMPROVEMENT_SCHEMA,
        "stage": "roadside_joint_counterfactual_conservative_policy_improvement",
        "backend": jax.default_backend(),
        "config": asdict(cfg),
        "base_actor_checkpoint": str(base_actor_checkpoint),
        "base_actor_checkpoint_sha256": dependencies["base_actor_checkpoint"],
        "critic_checkpoint": str(critic_checkpoint),
        "critic_checkpoint_sha256": dependencies["counterfactual_efficiency_critic"],
        "counterfactual_dataset": str(dataset_dir),
        "counterfactual_dataset_sha256": dataset_manifest["data_sha256"],
        "anchor_replay_sha256": anchor_replay_manifest["replay_sha256"],
        "anchor_latent_sha256": anchor_latent_manifest["latent_sha256"],
        "counterfactual_train_sample_count": int(len(counterfactual_train_indices)),
        "counterfactual_validation_group_count": int(
            len(
                np.unique(
                    counterfactual["group_id"][
                        counterfactual_validation_candidate_indices
                    ]
                )
            )
        ),
        "counterfactual_validation_target_sample_count": int(
            len(counterfactual_validation_target_indices)
        ),
        "counterfactual_validation_candidate_sample_count": int(
            len(counterfactual_validation_candidate_indices)
        ),
        "anchor_training_sample_count": int(len(anchor_training_indices)),
        "anchor_validation_sample_count": int(len(anchor_validation_indices)),
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "relative_validation_arrival_improvement": improvement,
        "validation_on_support_utility_improvement": (on_support_utility_improvement),
        "best_step": best_step,
        "completed_updates": int(history[-1]["step"] if history else 0),
        "stop_reason": stop_reason,
        "gate_checks": checks,
        "eligible_for_shadow_review": eligible,
        "approved_for_control": False,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": not any(hard_errors.values()),
        "world_model_frozen": True,
        "value_head_frozen": True,
        "risk_model_frozen": True,
        "efficiency_critic_frozen": True,
        "actor_trunk_frozen": True,
        "actor_scale_head_frozen": True,
        "actor_target_speed_frozen": True,
        "actor_flexibility_frozen": True,
        "sumo_access_count": 0,
        "seed100_access_count": 0,
        "runtime_seconds": time.monotonic() - started,
        "best_checkpoint": str(output_dir / "best_checkpoint"),
        "best_checkpoint_sha256": _sha256(
            output_dir / "best_checkpoint/checkpoint.pkl"
        ),
        "history": history,
        "dependencies": dependencies,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _counterfactual_candidate_weights(
    arrays: Mapping[str, np.ndarray],
    *,
    conservative_q: np.ndarray,
    q_temperature: float,
    minimum_weight: float,
) -> np.ndarray:
    result = np.zeros(len(conservative_q), np.float32)
    split = np.asarray(arrays["split"])
    safe = np.asarray(arrays["safe_candidate"], bool)
    group_id = np.asarray(arrays["group_id"])
    empirical_advantage = np.asarray(arrays["empirical_advantage"], np.float32)
    for group in sorted(set(str(value) for value in group_id[split == "train"])):
        indices = np.flatnonzero((group_id == group) & (split == "train") & safe)
        if not len(indices):
            continue
        q_advantage = conservative_q[indices] - conservative_q[indices].max()
        raw = np.exp(
            np.clip(empirical_advantage[indices], -5.0, 0.0)
            + np.clip(q_advantage / q_temperature, -5.0, 0.0)
        )
        raw = np.maximum(raw, minimum_weight)
        result[indices] = raw / raw.sum()
    if not np.any(result > 0.0):
        raise ValueError("Counterfactual Actor candidate weights are empty.")
    return result


def _anchor_indices(
    replay: Mapping[str, np.ndarray],
    *,
    training_count: int,
    validation_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train: list[int] = []
    validation: list[int] = []
    episode_ids = sorted(int(value) for value in np.unique(replay["episode_id"]))
    per_episode_train = max(1, int(math.ceil(training_count / len(episode_ids))))
    per_episode_validation = max(1, int(math.ceil(validation_count / len(episode_ids))))
    for episode_id in episode_ids:
        episode = np.flatnonzero(replay["episode_id"] == episode_id)
        active = episode[np.asarray(replay["joint_action_mask"])[episode].sum(1) > 0]
        if len(active) < per_episode_train + per_episode_validation:
            raise ValueError("Counterfactual Actor anchor episode is too small.")
        ordered = rng.permutation(active)
        validation.extend(ordered[:per_episode_validation].tolist())
        train.extend(
            ordered[
                per_episode_validation : per_episode_validation + per_episode_train
            ].tolist()
        )
    train_values = np.asarray(train[:training_count], np.int64)
    validation_values = np.asarray(validation[:validation_count], np.int64)
    if len(np.intersect1d(train_values, validation_values)):
        raise RuntimeError("Counterfactual Actor anchor validation entered gradients.")
    return train_values, validation_values


def _actor_batch(
    arrays: Mapping[str, np.ndarray],
    indices: np.ndarray,
    *,
    slot_mask_key: str,
    target_key: str,
) -> JointActorCriticBatch:
    count = len(indices)
    return JointActorCriticBatch(
        np.asarray(arrays["latent"][indices], np.float32),
        np.asarray(arrays["guidance"][indices], np.float32),
        np.asarray(arrays[slot_mask_key][indices], np.float32),
        np.asarray(arrays[target_key][indices], np.float32),
        np.zeros(count, np.float32),
        np.zeros(count, np.float32),
        np.asarray(arrays["continuity_action"][indices], np.float32),
        np.asarray(arrays["continuity_slot_mask"][indices], np.float32),
    )


def _anchor_batch(
    *,
    replay: Mapping[str, np.ndarray],
    latent: np.ndarray,
    continuity_action: np.ndarray,
    continuity_mask: np.ndarray,
    indices: np.ndarray,
) -> JointActorCriticBatch:
    count = len(indices)
    return JointActorCriticBatch(
        np.asarray(latent[indices], np.float32),
        np.asarray(replay["guidance"][indices], np.float32),
        np.asarray(replay["joint_action_mask"][indices], np.float32),
        np.zeros((count, 128), np.float32),
        np.zeros(count, np.float32),
        np.zeros(count, np.float32),
        np.asarray(continuity_action[indices], np.float32),
        np.asarray(continuity_mask[indices], np.float32),
    )


def _device_batch(batch: JointActorCriticBatch, *, jnp: Any) -> JointActorCriticBatch:
    return JointActorCriticBatch(*(jnp.asarray(value, jnp.float32) for value in batch))


def _actor_validation_metrics(
    *,
    output: np.ndarray,
    target: np.ndarray,
    slot_mask: np.ndarray,
) -> dict[str, float]:
    output = np.asarray(output, np.float32)
    target = np.asarray(target, np.float32)
    slot_mask = np.asarray(slot_mask, np.float32)
    mask = np.repeat(slot_mask, 4, axis=-1)
    error = np.abs(output - target).reshape(len(output), -1, 4)
    denominator = max(float(slot_mask.sum()), 1.0)
    field_mae = (error * slot_mask[..., None]).sum((0, 1)) / denominator
    return {
        "active_action_mae": float(
            (np.abs(output - target) * mask).sum() / max(mask.sum(), 1.0)
        ),
        "priority_mae": float(field_mae[0]),
        "arrival_offset_mae": float(field_mae[1]),
        "target_speed_mae": float(field_mae[2]),
        "flexibility_mae": float(field_mae[3]),
        "masked_action_leakage": float((np.abs(output) * (1.0 - mask)).sum()),
        "action_bound_violation_count": float(
            np.count_nonzero((output < 0.0) | (output > 1.0))
        ),
    }


def _anchor_drift_metrics(
    *,
    output: np.ndarray,
    base_output: np.ndarray,
    slot_mask: np.ndarray,
) -> dict[str, float]:
    error = np.abs(np.asarray(output) - np.asarray(base_output)).reshape(
        len(output), -1, 4
    )
    mask = np.asarray(slot_mask, np.float32)
    denominator = max(float(mask.sum()), 1.0)
    field = (error * mask[..., None]).sum((0, 1)) / denominator
    return {
        "anchor_active_action_mae": float(field.mean()),
        "anchor_priority_mae": float(field[0]),
        "anchor_arrival_mae": float(field[1]),
        "anchor_target_speed_mae": float(field[2]),
        "anchor_flexibility_mae": float(field[3]),
        "anchor_maximum_active_drift": float(error[mask.astype(bool)].max()),
    }


def _actor_on_support_metrics(
    arrays: Mapping[str, np.ndarray],
    *,
    indices: np.ndarray,
    actor_output: np.ndarray,
) -> dict[str, float]:
    groups = np.asarray(arrays["group_id"])[indices]
    safe = np.asarray(arrays["safe_candidate"])[indices].astype(bool)
    actions = np.asarray(arrays["proposed_action"])[indices]
    request_mask = np.asarray(arrays["request_mask"])[indices]
    utility = np.asarray(arrays["utility"])[indices]
    best = np.asarray(arrays["is_group_best_safe"])[indices].astype(bool)
    actor_output = np.asarray(actor_output, np.float32)
    selected_utility: list[float] = []
    regret: list[float] = []
    top1: list[float] = []
    distance: list[float] = []
    field_weight = np.tile(np.asarray([1.0, 2.0, 0.0, 0.0], np.float32), 32)
    for group in sorted(set(str(value) for value in groups)):
        members = np.flatnonzero((groups == group) & safe)
        if not len(members):
            continue
        mask = np.repeat(request_mask[members], 4, axis=-1)
        weighted_mask = mask * field_weight[None, :]
        squared = np.square(actor_output[members] - actions[members])
        candidate_distance = (squared * weighted_mask).sum(1) / np.maximum(
            weighted_mask.sum(1), 1.0
        )
        selected = int(members[np.argmin(candidate_distance)])
        selected_utility.append(float(utility[selected]))
        regret.append(float(utility[members].max() - utility[selected]))
        top1.append(float(best[selected]))
        distance.append(float(np.sqrt(candidate_distance.min())))
    return {
        "on_support_mean_utility": float(np.mean(selected_utility)),
        "on_support_mean_regret": float(np.mean(regret)),
        "on_support_best_safe_top1_rate": float(np.mean(top1)),
        "on_support_mean_action_distance": float(np.mean(distance)),
    }


def _actor_validation_score(
    metrics: Mapping[str, float],
    *,
    maximum_anchor_maximum_active_drift: float,
) -> float:
    tail_excess = max(
        0.0,
        metrics.get("anchor_maximum_active_drift", 0.0)
        - maximum_anchor_maximum_active_drift,
    )
    return float(
        2.0 * metrics["arrival_offset_mae"]
        + metrics["priority_mae"]
        + 2.0 * metrics.get("anchor_active_action_mae", 0.0)
        + 0.1 * metrics["on_support_mean_regret"]
        + 10.0 * tail_excess
    )


def _frozen_actor_parameters_equal(
    base: Any,
    updated: Any,
    *,
    action_dimension: int,
) -> bool:
    if any(
        not np.array_equal(np.asarray(left), np.asarray(right))
        for left, right in zip(base[:-1], updated[:-1], strict=True)
        for left, right in (
            (left["weight"], right["weight"]),
            (left["bias"], right["bias"]),
        )
    ):
        return False
    mean_dimension = 2 * action_dimension
    base_final = base[-1]
    updated_final = updated[-1]
    if not np.array_equal(
        np.asarray(base_final["weight"][:, mean_dimension:]),
        np.asarray(updated_final["weight"][:, mean_dimension:]),
    ) or not np.array_equal(
        np.asarray(base_final["bias"][mean_dimension:]),
        np.asarray(updated_final["bias"][mean_dimension:]),
    ):
        return False
    frozen_columns = np.asarray(
        [(index % action_dimension) % 4 in (2, 3) for index in range(mean_dimension)],
        bool,
    )
    return bool(
        np.array_equal(
            np.asarray(base_final["weight"][:, :mean_dimension])[:, frozen_columns],
            np.asarray(updated_final["weight"][:, :mean_dimension])[:, frozen_columns],
        )
        and np.array_equal(
            np.asarray(base_final["bias"][:mean_dimension])[frozen_columns],
            np.asarray(updated_final["bias"][:mean_dimension])[frozen_columns],
        )
    )


def _validate_counterfactual_split(arrays: Mapping[str, np.ndarray]) -> None:
    train_groups = set(arrays["group_id"][arrays["split"] == "train"])
    validation_groups = set(arrays["group_id"][arrays["split"] == "validation"])
    if not train_groups or not validation_groups or train_groups & validation_groups:
        raise ValueError("Counterfactual Actor group split is invalid.")
    if np.any(np.asarray(arrays["seed"]) == 100):
        raise RuntimeError("seed100 entered counterfactual Actor improvement.")


def _validate_anchor_manifests(
    *,
    replay_manifest: Mapping[str, Any],
    latent_manifest: Mapping[str, Any],
    replay_path: Path,
    latent_path: Path,
) -> None:
    checks = {
        "replay_hash": _sha256(replay_path) == replay_manifest.get("replay_sha256"),
        "latent_hash": _sha256(latent_path) == latent_manifest.get("latent_sha256"),
        "latent_replay": latent_manifest.get("replay_sha256")
        == replay_manifest.get("replay_sha256"),
        "row_count": int(replay_manifest.get("transition_count", -1))
        == int(latent_manifest.get("sample_count", -2)),
        "seed100_absent": int(replay_manifest.get("seed100_access_count", -1)) == 0
        and int(latent_manifest.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Counterfactual Actor anchor contract failed: {checks}")


def _metrics_close(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    return left.keys() == right.keys() and all(
        np.isclose(left[key], right[key], atol=1.0e-6, equal_nan=True) for key in left
    )


def _resolve_payload(
    manifest: Mapping[str, Any],
    key: str,
    parent: Path,
    default_name: str,
) -> Path:
    candidates: list[Path] = []
    if manifest.get(key):
        configured = Path(str(manifest[key]))
        candidates.extend(
            (configured, Path.cwd() / configured, parent / configured.name)
        )
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
