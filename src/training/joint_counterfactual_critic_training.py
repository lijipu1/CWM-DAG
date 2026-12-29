from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_counterfactual_critic import (
    JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA,
    JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA,
    JointCounterfactualCriticBatch,
    JointCounterfactualCriticConfig,
    JointCounterfactualCriticTrainer,
    joint_counterfactual_critic_features,
)
from src.training.joint_counterfactual_policy_dataset import (
    COUNTERFACTUAL_POLICY_DATASET_SCHEMAS,
    COUNTERFACTUAL_POLICY_RUNTIME_DATASET_SCHEMA,
)


JOINT_COUNTERFACTUAL_CRITIC_TRAINING_SCHEMA = (
    "roadside_joint_counterfactual_critic_training_v1"
)


@dataclass(frozen=True)
class JointCounterfactualCriticTrainingConfig:
    updates: int = 2_000
    evaluation_interval: int = 25
    early_stop_patience: int = 20
    latent_pca_dimension: int = 48
    utility_pair_minimum_delta: float = 0.05
    standardized_feature_clip: float = 0.0
    bootstrap_weight_floor: float = 0.25
    minimum_validation_pairwise_accuracy: float = 0.70
    minimum_validation_best_safe_top1_accuracy: float = 0.60
    maximum_validation_relative_mae: float = 0.95
    minimum_validation_unsafe_auc: float = 0.65
    maximum_validation_unsafe_brier: float = 0.30
    minimum_validation_actor_base_regret_reduction: float = 0.0
    use_conflict_graph_features: bool = True
    use_group_relative_utility: bool = True
    use_actor_anchored_features: bool = False
    use_actor_relative_utility: bool = False
    evaluate_blind_test: bool = True

    def __post_init__(self) -> None:
        if (
            min(
                self.updates,
                self.evaluation_interval,
                self.early_stop_patience,
            )
            <= 0
        ):
            raise ValueError("Counterfactual Critic training sizes must be positive.")
        if self.latent_pca_dimension < 0:
            raise ValueError("Counterfactual Critic latent PCA size is invalid.")
        if self.utility_pair_minimum_delta < 0.0:
            raise ValueError("Counterfactual Critic pair delta is invalid.")
        if self.standardized_feature_clip < 0.0:
            raise ValueError("Counterfactual Critic feature clip is invalid.")
        if self.bootstrap_weight_floor <= 0.0:
            raise ValueError("Counterfactual Critic bootstrap floor is invalid.")
        unit_interval = (
            self.minimum_validation_pairwise_accuracy,
            self.minimum_validation_best_safe_top1_accuracy,
            self.maximum_validation_relative_mae,
            self.minimum_validation_unsafe_auc,
            self.maximum_validation_unsafe_brier,
        )
        if any(not 0.0 <= value <= 1.0 for value in unit_interval):
            raise ValueError("Counterfactual Critic gate thresholds are invalid.")
        if self.minimum_validation_actor_base_regret_reduction < 0.0:
            raise ValueError("Counterfactual Critic Actor-regret gate is invalid.")
        if self.use_actor_anchored_features and not self.use_conflict_graph_features:
            raise ValueError("Actor-anchored Critic requires conflict-graph features.")
        if self.use_actor_relative_utility and self.use_group_relative_utility:
            raise ValueError("Counterfactual Critic utility targets are ambiguous.")


def train_joint_counterfactual_critic(
    *,
    dataset_dir: Path,
    output_dir: Path,
    training_config: JointCounterfactualCriticTrainingConfig | None = None,
    critic_config: JointCounterfactualCriticConfig | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Formal counterfactual Critic training requires GPU, got {jax.default_backend()}."
        )
    cfg = training_config or JointCounterfactualCriticTrainingConfig()
    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest = _read_json(dataset_dir / "manifest.json")
    data_path = _resolve_payload(
        manifest,
        "data_path",
        dataset_dir,
        "joint_counterfactual_policy_v1.npz",
    )
    _validate_dataset_manifest(manifest, data_path=data_path)
    with np.load(data_path, allow_pickle=False) as source:
        arrays = {key: np.asarray(source[key]) for key in source.files}
    graph_fields = {
        "agent_condition",
        "agent_observation_condition",
        "agent_mask",
        "collision_pair_mask",
    }
    if cfg.use_conflict_graph_features and not graph_fields.issubset(arrays):
        raise ValueError(
            "Conflict-graph Critic dataset is missing candidate graph fields."
        )
    train_indices = np.flatnonzero(arrays["split"] == "train")
    validation_indices = np.flatnonzero(arrays["split"] == "validation")
    blind_test_indices = np.flatnonzero(arrays["split"] == "blind_test")
    _validate_split(
        arrays,
        train_indices,
        validation_indices,
        blind_test_indices,
    )

    preprocessing = _fit_preprocessing(
        arrays,
        train_indices=train_indices,
        latent_pca_dimension=cfg.latent_pca_dimension,
        use_conflict_graph_features=cfg.use_conflict_graph_features,
        use_group_relative_utility=cfg.use_group_relative_utility,
        use_actor_anchored_features=cfg.use_actor_anchored_features,
        use_actor_relative_utility=cfg.use_actor_relative_utility,
        standardized_feature_clip=cfg.standardized_feature_clip,
    )
    features = _critic_features(arrays, preprocessing=preprocessing)
    regression_target = _regression_target(
        arrays,
        use_group_relative_utility=cfg.use_group_relative_utility,
        use_actor_relative_utility=cfg.use_actor_relative_utility,
    )
    normalized_utility = (
        (regression_target - float(preprocessing["utility_mean"]))
        / float(preprocessing["utility_standard_deviation"])
    ).astype(np.float32)
    unsafe_target = (1 - np.asarray(arrays["safe_candidate"], np.int32)).astype(
        np.float32
    )
    safety_weight = _balanced_binary_weights(
        unsafe_target,
        fit_indices=train_indices,
    )
    rng = np.random.default_rng(seed)
    bootstrap_weight = (
        rng.poisson(1.0, size=(len(features), 2)).astype(np.float32)
        + cfg.bootstrap_weight_floor
    )
    train_pairs = _pair_indices(
        arrays,
        train_indices,
        minimum_delta=cfg.utility_pair_minimum_delta,
        utility_standard_deviation=float(preprocessing["utility_standard_deviation"]),
    )
    validation_pairs = _pair_indices(
        arrays,
        validation_indices,
        minimum_delta=cfg.utility_pair_minimum_delta,
        utility_standard_deviation=float(preprocessing["utility_standard_deviation"]),
    )
    blind_test_pairs = (
        _pair_indices(
            arrays,
            blind_test_indices,
            minimum_delta=cfg.utility_pair_minimum_delta,
            utility_standard_deviation=float(
                preprocessing["utility_standard_deviation"]
            ),
        )
        if cfg.evaluate_blind_test and len(blind_test_indices)
        else (
            np.zeros(0, np.int32),
            np.zeros(0, np.int32),
            np.zeros(0, np.float32),
            np.zeros(0, np.float32),
        )
    )
    if (
        not train_pairs[0].size
        or not validation_pairs[0].size
        or (
            cfg.evaluate_blind_test
            and len(blind_test_indices)
            and not blind_test_pairs[0].size
        )
    ):
        raise ValueError("Counterfactual Critic split lacks comparable action pairs.")
    remapped_train_pairs = _remap_pairs(train_pairs, train_indices)
    trainer = JointCounterfactualCriticTrainer(
        critic_config
        or JointCounterfactualCriticConfig(feature_dimension=features.shape[-1]),
        seed=seed,
    )
    if trainer.config.feature_dimension != features.shape[-1]:
        raise ValueError("Counterfactual Critic feature dimension is incompatible.")
    train_batch = JointCounterfactualCriticBatch(
        features[train_indices],
        normalized_utility[train_indices],
        unsafe_target[train_indices],
        np.ones(len(train_indices), np.float32),
        safety_weight[train_indices],
        bootstrap_weight[train_indices],
        *remapped_train_pairs,
    )
    dependencies = {
        "counterfactual_policy_dataset": str(manifest["data_sha256"]),
        "roadside_world_model": str(
            manifest["source_dependencies"]["world_model_checkpoint_sha256"]
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_checkpoint"
    trainer.save_checkpoint(
        best_dir,
        dependencies=dependencies,
        preprocessing=preprocessing,
    )
    initial_metrics = _evaluate_critic(
        trainer,
        arrays=arrays,
        features=features,
        indices=validation_indices,
        pairs=validation_pairs,
        regression_target=regression_target,
        utility_mean=float(preprocessing["utility_mean"]),
        utility_standard_deviation=float(preprocessing["utility_standard_deviation"]),
    )
    best_metrics = dict(initial_metrics)
    best_score = _validation_score(initial_metrics)
    best_step = 0
    patience = 0
    history: list[dict[str, Any]] = []
    stopped_reason = "completed_requested_updates"
    started = time.monotonic()
    hard_errors = {
        "sumo_access_count": 0,
        "world_model_update_count": 0,
        "actor_update_count": 0,
        "validation_row_gradient_access_count": 0,
        "blind_test_row_gradient_access_count": 0,
        "seed100_access_count": 0,
        "nan_inf_count": 0,
        "train_validation_group_overlap_count": 0,
        "cpu_fallback_count": 0,
    }
    for update in range(1, cfg.updates + 1):
        train_metrics = trainer.update(train_batch)
        if not all(math.isfinite(float(value)) for value in train_metrics.values()):
            hard_errors["nan_inf_count"] += 1
            stopped_reason = "non_finite_training_metric"
            break
        if (
            update == 1
            or update % cfg.evaluation_interval == 0
            or update == cfg.updates
        ):
            validation_metrics = _evaluate_critic(
                trainer,
                arrays=arrays,
                features=features,
                indices=validation_indices,
                pairs=validation_pairs,
                regression_target=regression_target,
                utility_mean=float(preprocessing["utility_mean"]),
                utility_standard_deviation=float(
                    preprocessing["utility_standard_deviation"]
                ),
            )
            row = {
                "global_step": trainer.global_step,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                },
            }
            history.append(row)
            score = _validation_score(validation_metrics)
            if score < best_score - 1.0e-6:
                best_score = score
                best_metrics = dict(validation_metrics)
                best_step = trainer.global_step
                patience = 0
                trainer.save_checkpoint(
                    best_dir,
                    dependencies=dependencies,
                    preprocessing=preprocessing,
                )
            else:
                patience += 1
            if patience >= cfg.early_stop_patience:
                stopped_reason = "validation_patience_exhausted"
                break

    best_trainer = JointCounterfactualCriticTrainer.restore(best_dir)
    final_best_metrics = _evaluate_critic(
        best_trainer,
        arrays=arrays,
        features=features,
        indices=validation_indices,
        pairs=validation_pairs,
        regression_target=regression_target,
        utility_mean=float(preprocessing["utility_mean"]),
        utility_standard_deviation=float(preprocessing["utility_standard_deviation"]),
    )
    if not all(
        np.isclose(
            final_best_metrics[key],
            best_metrics[key],
            atol=1.0e-6,
            equal_nan=True,
        )
        for key in best_metrics
    ):
        raise RuntimeError(
            "Counterfactual Critic best checkpoint did not restore exactly."
        )
    blind_test_metrics = (
        _evaluate_critic(
            best_trainer,
            arrays=arrays,
            features=features,
            indices=blind_test_indices,
            pairs=blind_test_pairs,
            regression_target=regression_target,
            utility_mean=float(preprocessing["utility_mean"]),
            utility_standard_deviation=float(
                preprocessing["utility_standard_deviation"]
            ),
        )
        if cfg.evaluate_blind_test and len(blind_test_indices)
        else None
    )
    gate_metrics = blind_test_metrics or final_best_metrics
    gate_prefix = "blind_test" if blind_test_metrics is not None else "validation"
    validation_checks = _critic_gate_checks(
        final_best_metrics,
        config=cfg,
        hard_errors=hard_errors,
        prefix="validation",
    )
    gate_checks = _critic_gate_checks(
        gate_metrics,
        config=cfg,
        hard_errors=hard_errors,
        prefix=gate_prefix,
    )
    checks = {**validation_checks, **gate_checks}
    efficiency_check_names = (
        f"{gate_prefix}_pairwise_accuracy",
        f"{gate_prefix}_best_safe_top1_accuracy",
        f"{gate_prefix}_relative_mae",
        f"{gate_prefix}_actor_base_regret_reduction",
        "hard_errors_zero",
    )
    safety_check_names = (
        f"{gate_prefix}_safety_has_both_classes",
        f"{gate_prefix}_unsafe_auc",
        f"{gate_prefix}_unsafe_brier",
        f"{gate_prefix}_unsafe_top1_zero",
        "hard_errors_zero",
    )
    blind_test_evaluated = blind_test_metrics is not None
    approved = blind_test_evaluated and all(
        checks[name] for name in efficiency_check_names
    )
    safety_approved = blind_test_evaluated and all(
        checks[name] for name in safety_check_names
    )
    best_manifest_path = best_dir / "manifest.json"
    best_manifest = _read_json(best_manifest_path)
    best_manifest.update(
        {
            "approved_for_actor_improvement": approved,
            "approved_for_risk_screening": safety_approved,
            "approved_for_control": False,
            "validation_metrics": final_best_metrics,
            "blind_test_metrics": blind_test_metrics,
            "approval_metric_split": gate_prefix,
            "blind_test_evaluated": blind_test_evaluated,
            "development_only": not blind_test_evaluated,
            "gate_checks": checks,
            "training_manifest_path": str(output_dir / "run_manifest.json"),
        }
    )
    best_manifest_path.write_text(
        json.dumps(best_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    result = {
        "schema_version": JOINT_COUNTERFACTUAL_CRITIC_TRAINING_SCHEMA,
        "training_config": asdict(cfg),
        "critic_config": asdict(best_trainer.config),
        "dataset_manifest": str(dataset_dir / "manifest.json"),
        "dataset_sha256": manifest["data_sha256"],
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "blind_test_sample_count": int(len(blind_test_indices)),
        "train_group_count": int(
            len(set(str(value) for value in arrays["group_id"][train_indices]))
        ),
        "validation_group_count": int(
            len(set(str(value) for value in arrays["group_id"][validation_indices]))
        ),
        "blind_test_group_count": int(
            len(set(str(value) for value in arrays["group_id"][blind_test_indices]))
        ),
        "train_pair_count": int(len(train_pairs[0])),
        "validation_pair_count": int(len(validation_pairs[0])),
        "blind_test_pair_count": int(len(blind_test_pairs[0])),
        "train_unsafe_count": int(unsafe_target[train_indices].sum()),
        "validation_unsafe_count": int(unsafe_target[validation_indices].sum()),
        "validation_safe_count": int(
            len(validation_indices) - unsafe_target[validation_indices].sum()
        ),
        "blind_test_unsafe_count": (
            int(unsafe_target[blind_test_indices].sum())
            if blind_test_evaluated
            else None
        ),
        "blind_test_safe_count": (
            int(len(blind_test_indices) - unsafe_target[blind_test_indices].sum())
            if blind_test_evaluated
            else None
        ),
        "initial_validation_metrics": initial_metrics,
        "best_validation_metrics": final_best_metrics,
        "blind_test_metrics": blind_test_metrics,
        "approval_metric_split": gate_prefix,
        "blind_test_evaluated": blind_test_evaluated,
        "development_only": not blind_test_evaluated,
        "best_step": best_step,
        "completed_updates": trainer.global_step,
        "stopped_reason": stopped_reason,
        "wall_time_seconds": time.monotonic() - started,
        "gate_checks": checks,
        "hard_error_counts": hard_errors,
        "approved_for_actor_improvement": approved,
        "approved_for_risk_screening": safety_approved,
        "approved_for_control": False,
        "utility_target_semantics": preprocessing["utility_target_semantics"],
        "actor_frozen_during_critic_training": True,
        "world_model_frozen_during_critic_training": True,
        "sumo_access_count": 0,
        "seed100_access_count": 0,
        "best_checkpoint": str(best_dir),
        "best_checkpoint_sha256": _sha256(best_dir / "checkpoint.pkl"),
        "history": history,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _fit_preprocessing(
    arrays: Mapping[str, np.ndarray],
    *,
    train_indices: np.ndarray,
    latent_pca_dimension: int,
    use_conflict_graph_features: bool = False,
    use_group_relative_utility: bool = False,
    use_actor_anchored_features: bool = False,
    use_actor_relative_utility: bool = False,
    standardized_feature_clip: float = 0.0,
) -> dict[str, Any]:
    train_groups = np.asarray(arrays["group_id"])[train_indices]
    representatives = np.asarray(
        [
            indices[0]
            for group_id in sorted(set(str(value) for value in train_groups))
            if len(indices := train_indices[train_groups == group_id])
        ],
        np.int64,
    )
    latent = np.asarray(arrays["latent"], np.float32)
    latent_mean = latent[representatives].mean(axis=0)
    latent_scale = np.maximum(latent[representatives].std(axis=0), 1.0e-3)
    standardized = (latent[representatives] - latent_mean) / latent_scale
    maximum_rank = min(
        latent_pca_dimension,
        len(representatives) - 1,
        standardized.shape[-1],
    )
    if latent_pca_dimension == 0:
        components = np.zeros((0, latent.shape[-1]), np.float32)
    else:
        if maximum_rank <= 0:
            raise ValueError("Counterfactual Critic has too few train groups for PCA.")
        _left, _singular, right = np.linalg.svd(
            standardized,
            full_matrices=False,
        )
        components = np.asarray(right[:maximum_rank], np.float32)
    raw_feature = _raw_critic_features(
        arrays,
        latent_mean=latent_mean,
        latent_scale=latent_scale,
        latent_components=components,
        use_conflict_graph_features=use_conflict_graph_features,
        use_actor_anchored_features=use_actor_anchored_features,
    )
    feature_mean = raw_feature[train_indices].mean(axis=0)
    feature_scale = np.maximum(raw_feature[train_indices].std(axis=0), 0.05)
    utility = _regression_target(
        arrays,
        use_group_relative_utility=use_group_relative_utility,
        use_actor_relative_utility=use_actor_relative_utility,
    )
    utility_mean = float(utility[train_indices].mean())
    utility_standard_deviation = max(float(utility[train_indices].std()), 0.25)
    return {
        "latent_mean": np.asarray(latent_mean, np.float32),
        "latent_scale": np.asarray(latent_scale, np.float32),
        "latent_components": components,
        "feature_mean": np.asarray(feature_mean, np.float32),
        "feature_scale": np.asarray(feature_scale, np.float32),
        "standardized_feature_clip": float(standardized_feature_clip),
        "utility_mean": utility_mean,
        "utility_standard_deviation": utility_standard_deviation,
        "utility_target_semantics": (
            "same_state_actor_relative_sumo_advantage"
            if use_actor_relative_utility
            else
            "same_state_group_relative_empirical_advantage"
            if use_group_relative_utility
            else "absolute_sumo_utility"
        ),
        "fit_sample_count": int(len(train_indices)),
        "fit_group_count": int(len(representatives)),
        "validation_access_count": 0,
        "feature_schema": (
            JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA
            if use_actor_anchored_features
            else
            JOINT_COUNTERFACTUAL_GRAPH_FEATURE_SCHEMA
            if use_conflict_graph_features
            else "flat_v1"
        ),
    }


def _raw_critic_features(
    arrays: Mapping[str, np.ndarray],
    *,
    latent_mean: np.ndarray,
    latent_scale: np.ndarray,
    latent_components: np.ndarray,
    use_conflict_graph_features: bool = False,
    use_actor_anchored_features: bool = False,
) -> np.ndarray:
    latent = np.asarray(arrays["latent"], np.float32)
    latent_projection = ((latent - latent_mean) / latent_scale) @ latent_components.T
    if use_conflict_graph_features:
        from src.agents.roadside.joint_counterfactual_critic import (
            joint_counterfactual_graph_summary,
        )

        graph = joint_counterfactual_graph_summary(
            agent_condition=np.asarray(arrays["agent_condition"], np.float32),
            agent_observation_condition=np.asarray(
                arrays["agent_observation_condition"], np.float32
            ),
            agent_mask=np.asarray(arrays["agent_mask"], np.float32),
            collision_pair_mask=np.asarray(arrays["collision_pair_mask"], np.float32),
            request_mask=np.asarray(arrays["request_mask"], np.float32),
            proposed_action=np.asarray(arrays["proposed_action"], np.float32),
            continuity_action=np.asarray(arrays["continuity_action"], np.float32),
            guidance=np.asarray(arrays["guidance"], np.float32),
        )
        if use_actor_anchored_features:
            base_index = _actor_base_index_by_row(arrays)
            base_graph = graph[base_index]
            return np.concatenate(
                (latent_projection, base_graph, graph - base_graph), axis=-1
            ).astype(np.float32)
        return np.concatenate((latent_projection, graph), axis=-1).astype(np.float32)
    return np.concatenate(
        (
            latent_projection,
            np.asarray(arrays["guidance"], np.float32),
            np.asarray(arrays["request_mask"], np.float32),
            np.asarray(arrays["continuity_action"], np.float32),
            np.asarray(arrays["continuity_slot_mask"], np.float32),
            np.asarray(arrays["proposed_action"], np.float32),
        ),
        axis=-1,
    ).astype(np.float32)


def _critic_features(
    arrays: Mapping[str, np.ndarray],
    *,
    preprocessing: Mapping[str, Any],
) -> np.ndarray:
    return joint_counterfactual_critic_features(
        latent=np.asarray(arrays["latent"], np.float32),
        guidance=np.asarray(arrays["guidance"], np.float32),
        request_mask=np.asarray(arrays["request_mask"], np.float32),
        continuity_action=np.asarray(arrays["continuity_action"], np.float32),
        continuity_slot_mask=np.asarray(arrays["continuity_slot_mask"], np.float32),
        proposed_action=np.asarray(arrays["proposed_action"], np.float32),
        preprocessing=preprocessing,
        agent_condition=(
            np.asarray(arrays["agent_condition"], np.float32)
            if "agent_condition" in arrays
            else None
        ),
        agent_observation_condition=(
            np.asarray(arrays["agent_observation_condition"], np.float32)
            if "agent_observation_condition" in arrays
            else None
        ),
        agent_mask=(
            np.asarray(arrays["agent_mask"], np.float32)
            if "agent_mask" in arrays
            else None
        ),
        collision_pair_mask=(
            np.asarray(arrays["collision_pair_mask"], np.float32)
            if "collision_pair_mask" in arrays
            else None
        ),
        actor_base_index_by_row=(
            _actor_base_index_by_row(arrays)
            if preprocessing.get("feature_schema")
            == JOINT_COUNTERFACTUAL_ACTOR_ANCHORED_GRAPH_FEATURE_SCHEMA
            else None
        ),
    )


def _actor_base_index_by_row(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    group_id = np.asarray(arrays["group_id"])
    strategy = np.asarray(arrays["branch_strategy"])
    result = np.empty(len(group_id), np.int64)
    for group in sorted(set(str(value) for value in group_id)):
        members = np.flatnonzero(group_id == group)
        actor = members[strategy[members] == "actor_base"]
        if len(actor) != 1:
            raise ValueError(
                f"Counterfactual group {group} must contain one Actor base."
            )
        result[members] = int(actor[0])
    return result


def _regression_target(
    arrays: Mapping[str, np.ndarray],
    *,
    use_group_relative_utility: bool,
    use_actor_relative_utility: bool,
) -> np.ndarray:
    if use_actor_relative_utility:
        utility = np.asarray(arrays["utility"], np.float32)
        base_index = _actor_base_index_by_row(arrays)
        return np.asarray(utility - utility[base_index], np.float32)
    return np.asarray(
        arrays[
            "empirical_advantage" if use_group_relative_utility else "utility"
        ],
        np.float32,
    )


def _pair_indices(
    arrays: Mapping[str, np.ndarray],
    indices: np.ndarray,
    *,
    minimum_delta: float,
    utility_standard_deviation: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected_groups = sorted(
        set(str(value) for value in np.asarray(arrays["group_id"])[indices])
    )
    allowed = set(int(value) for value in indices)
    left: list[int] = []
    right: list[int] = []
    preference: list[float] = []
    weight: list[float] = []
    utility = np.asarray(arrays["utility"], np.float32)
    group_id = np.asarray(arrays["group_id"])
    for group in selected_groups:
        members = [
            int(value)
            for value in np.flatnonzero(group_id == group)
            if int(value) in allowed
        ]
        for position, first in enumerate(members):
            for second in members[position + 1 :]:
                delta = float(utility[first] - utility[second])
                if abs(delta) < minimum_delta:
                    continue
                left.append(first)
                right.append(second)
                preference.append(1.0 if delta > 0.0 else -1.0)
                weight.append(
                    float(
                        np.clip(
                            abs(delta) / utility_standard_deviation,
                            0.25,
                            4.0,
                        )
                    )
                )
    return (
        np.asarray(left, np.int32),
        np.asarray(right, np.int32),
        np.asarray(preference, np.float32),
        np.asarray(weight, np.float32),
    )


def _remap_pairs(
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    local = {int(global_index): local for local, global_index in enumerate(indices)}
    return (
        np.asarray([local[int(value)] for value in pairs[0]], np.int32),
        np.asarray([local[int(value)] for value in pairs[1]], np.int32),
        pairs[2],
        pairs[3],
    )


def _balanced_binary_weights(
    target: np.ndarray,
    *,
    fit_indices: np.ndarray,
) -> np.ndarray:
    fit = np.asarray(target[fit_indices], np.float32)
    positive = int(fit.sum())
    negative = len(fit) - positive
    if positive == 0 or negative == 0:
        return np.ones(len(target), np.float32)
    positive_weight = len(fit) / (2.0 * positive)
    negative_weight = len(fit) / (2.0 * negative)
    return np.where(
        np.asarray(target) > 0.5,
        positive_weight,
        negative_weight,
    ).astype(np.float32)


def _evaluate_critic(
    trainer: JointCounterfactualCriticTrainer,
    *,
    arrays: Mapping[str, np.ndarray],
    features: np.ndarray,
    indices: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    regression_target: np.ndarray,
    utility_mean: float,
    utility_standard_deviation: float,
) -> dict[str, float]:
    output = trainer.outputs(features)
    normalized_q = np.minimum(output["normalized_q1"], output["normalized_q2"])
    raw_q = utility_mean + utility_standard_deviation * normalized_q
    unsafe_probability = np.maximum(
        _sigmoid(output["unsafe_logit1"]),
        _sigmoid(output["unsafe_logit2"]),
    )
    target = np.asarray(regression_target, np.float32)
    unsafe = 1 - np.asarray(arrays["safe_candidate"], np.int32)
    left, right, preference, _weight = pairs
    pair_margin = preference * (raw_q[left] - raw_q[right])
    baseline_mae = float(np.mean(np.abs(target[indices] - utility_mean)))
    raw_mae = float(np.mean(np.abs(raw_q[indices] - target[indices])))
    group_metrics = _group_choice_metrics(
        arrays,
        q_value=raw_q,
        indices=indices,
    )
    selected_unsafe = unsafe[indices]
    selected_probability = unsafe_probability[indices]
    return {
        "raw_utility_mae": raw_mae,
        "baseline_utility_mae": baseline_mae,
        "relative_utility_mae": raw_mae / max(baseline_mae, 1.0e-6),
        "pairwise_accuracy": float(np.mean(pair_margin > 0.0)),
        "mean_positive_pair_margin": float(np.mean(pair_margin)),
        **group_metrics,
        "unsafe_auc": _binary_auc(selected_probability, selected_unsafe),
        "unsafe_brier": float(
            np.mean(np.square(selected_probability - selected_unsafe))
        ),
        "unsafe_balanced_accuracy": _balanced_accuracy(
            selected_probability >= 0.5,
            selected_unsafe,
        ),
        "mean_twin_q_disagreement": float(
            np.mean(
                np.abs(
                    output["normalized_q1"][indices] - output["normalized_q2"][indices]
                )
            )
        ),
        "safe_count": float(np.count_nonzero(selected_unsafe == 0)),
        "unsafe_count": float(np.count_nonzero(selected_unsafe == 1)),
    }


def _group_choice_metrics(
    arrays: Mapping[str, np.ndarray],
    *,
    q_value: np.ndarray,
    indices: np.ndarray,
) -> dict[str, float]:
    group_ids = np.asarray(arrays["group_id"])
    utility = np.asarray(arrays["utility"], np.float32)
    safe = np.asarray(arrays["safe_candidate"], bool)
    best = np.asarray(arrays["is_group_best_safe"], bool)
    top1_correct: list[float] = []
    regret: list[float] = []
    unsafe_top1: list[float] = []
    comparable_model_top1: list[float] = []
    comparable_model_regret: list[float] = []
    actor_base_top1: list[float] = []
    actor_base_regret: list[float] = []
    actor_base_unsafe: list[float] = []
    branch_strategy = np.asarray(arrays.get("branch_strategy", []))
    allowed = set(int(value) for value in indices)
    for group_id in sorted(set(str(value) for value in group_ids[indices])):
        members = np.asarray(
            [
                int(value)
                for value in np.flatnonzero(group_ids == group_id)
                if int(value) in allowed
            ],
            np.int64,
        )
        predicted = int(members[np.argmax(q_value[members])])
        unsafe_top1.append(float(not safe[predicted]))
        safe_members = members[safe[members]]
        if not len(safe_members):
            continue
        predicted_safe = int(safe_members[np.argmax(q_value[safe_members])])
        top1_correct.append(float(best[predicted_safe]))
        best_safe_utility = float(utility[safe_members].max())
        model_regret = max(0.0, best_safe_utility - float(utility[predicted_safe]))
        regret.append(model_regret)
        if branch_strategy.shape == group_ids.shape:
            base_members = members[branch_strategy[members] == "actor_base"]
            if len(base_members) == 1:
                actor_base = int(base_members[0])
                comparable_model_top1.append(float(best[predicted_safe]))
                comparable_model_regret.append(model_regret)
                actor_base_top1.append(float(best[actor_base]))
                actor_base_regret.append(
                    max(0.0, best_safe_utility - float(utility[actor_base]))
                )
                actor_base_unsafe.append(float(not safe[actor_base]))
    model_comparable_regret = (
        float(np.mean(comparable_model_regret))
        if comparable_model_regret
        else float("inf")
    )
    base_regret = (
        float(np.mean(actor_base_regret)) if actor_base_regret else float("inf")
    )
    return {
        "best_safe_top1_accuracy": (
            float(np.mean(top1_correct)) if top1_correct else 0.0
        ),
        "mean_safe_regret": float(np.mean(regret)) if regret else float("inf"),
        "unsafe_top1_selection_rate": float(np.mean(unsafe_top1)),
        "actor_base_comparable_group_count": float(len(actor_base_regret)),
        "actor_base_best_safe_top1_accuracy": (
            float(np.mean(actor_base_top1)) if actor_base_top1 else 0.0
        ),
        "actor_base_mean_safe_regret": base_regret,
        "actor_base_unsafe_selection_rate": (
            float(np.mean(actor_base_unsafe)) if actor_base_unsafe else 0.0
        ),
        "comparable_model_best_safe_top1_accuracy": (
            float(np.mean(comparable_model_top1)) if comparable_model_top1 else 0.0
        ),
        "comparable_model_mean_safe_regret": model_comparable_regret,
        "actor_base_mean_safe_regret_reduction": (
            base_regret - model_comparable_regret
            if actor_base_regret
            else float("-inf")
        ),
    }


def _critic_gate_checks(
    metrics: Mapping[str, float],
    *,
    config: JointCounterfactualCriticTrainingConfig,
    hard_errors: Mapping[str, int],
    prefix: str = "validation",
) -> dict[str, bool]:
    safety_identifiable = metrics["safe_count"] > 0.0 and metrics["unsafe_count"] > 0.0
    return {
        f"{prefix}_pairwise_accuracy": metrics["pairwise_accuracy"]
        >= config.minimum_validation_pairwise_accuracy,
        f"{prefix}_best_safe_top1_accuracy": metrics["best_safe_top1_accuracy"]
        >= config.minimum_validation_best_safe_top1_accuracy,
        f"{prefix}_relative_mae": metrics["relative_utility_mae"]
        <= config.maximum_validation_relative_mae,
        f"{prefix}_actor_base_regret_reduction": metrics[
            "actor_base_mean_safe_regret_reduction"
        ]
        >= config.minimum_validation_actor_base_regret_reduction,
        f"{prefix}_safety_has_both_classes": safety_identifiable,
        f"{prefix}_unsafe_auc": safety_identifiable
        and metrics["unsafe_auc"] >= config.minimum_validation_unsafe_auc,
        f"{prefix}_unsafe_brier": metrics["unsafe_brier"]
        <= config.maximum_validation_unsafe_brier,
        f"{prefix}_unsafe_top1_zero": metrics["unsafe_top1_selection_rate"] == 0.0,
        "hard_errors_zero": not any(hard_errors.values()),
    }


def _validation_score(metrics: Mapping[str, float]) -> float:
    return float(
        (1.0 - metrics["pairwise_accuracy"])
        + (1.0 - metrics["best_safe_top1_accuracy"])
        + 0.5 * metrics["relative_utility_mae"]
    )


def _binary_auc(probability: np.ndarray, target: np.ndarray) -> float:
    positive = np.asarray(probability)[np.asarray(target) == 1]
    negative = np.asarray(probability)[np.asarray(target) == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    comparison = positive[:, None] - negative[None, :]
    return float(np.mean((comparison > 0.0) + 0.5 * (comparison == 0.0)))


def _balanced_accuracy(prediction: np.ndarray, target: np.ndarray) -> float:
    target = np.asarray(target, bool)
    prediction = np.asarray(prediction, bool)
    positive = target
    negative = ~target
    if not np.any(positive) or not np.any(negative):
        return float("nan")
    return 0.5 * (
        float(np.mean(prediction[positive])) + float(np.mean(~prediction[negative]))
    )


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(value, np.float64), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def _validate_dataset_manifest(manifest: Mapping[str, Any], *, data_path: Path) -> None:
    checks = {
        "schema": manifest.get("schema_version")
        in COUNTERFACTUAL_POLICY_DATASET_SCHEMAS,
        "hash": _sha256(data_path) == manifest.get("data_sha256"),
        "same_run": bool(manifest.get("parent_replay_same_run_contract")),
        "strict_split": bool(manifest.get("strict_group_split")),
        "seed100_absent": int(manifest.get("seed100_access_count", -1)) == 0,
        "sumo_access_zero": int(manifest.get("sumo_access_count", -1)) == 0,
        "runtime_actor_latent": bool(
            manifest.get("runtime_posterior_exact_equivalence_contract")
        )
        if manifest.get("schema_version")
        == COUNTERFACTUAL_POLICY_RUNTIME_DATASET_SCHEMA
        else True,
    }
    if not all(checks.values()):
        raise ValueError(f"Counterfactual Critic dataset contract failed: {checks}")


def _validate_split(
    arrays: Mapping[str, np.ndarray],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    blind_test_indices: np.ndarray | None = None,
) -> None:
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("Counterfactual Critic split is empty.")
    train_groups = set(str(value) for value in arrays["group_id"][train_indices])
    validation_groups = set(
        str(value) for value in arrays["group_id"][validation_indices]
    )
    blind_test_indices = (
        np.asarray(blind_test_indices, np.int64)
        if blind_test_indices is not None
        else np.asarray((), np.int64)
    )
    blind_test_groups = set(
        str(value) for value in arrays["group_id"][blind_test_indices]
    )
    if (
        train_groups & validation_groups
        or train_groups & blind_test_groups
        or validation_groups & blind_test_groups
    ):
        raise RuntimeError(
            "Counterfactual Critic evaluation groups entered another split."
        )
    if np.any(np.asarray(arrays["seed"]) == 100):
        raise RuntimeError("seed100 entered counterfactual Critic training.")
    required = {
        "latent",
        "guidance",
        "request_mask",
        "proposed_action",
        "continuity_action",
        "continuity_slot_mask",
        "utility",
        "safe_candidate",
        "is_group_best_safe",
        "group_id",
        "split",
    }
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"Counterfactual Critic dataset is missing: {sorted(missing)}")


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
