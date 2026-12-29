from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.joint_observation import JOINT_GLOBAL_FEATURES
from src.agents.roadside.joint_graph_advantage_critic import (
    build_joint_graph_advantage_inputs,
    JOINT_GRAPH_EDGE_SUMMARY_DIMENSION,
    joint_graph_edge_summary_features,
    JointGraphAdvantageBatch,
    JointGraphAdvantageCriticConfig,
    JointGraphAdvantageCriticTrainer,
    JointGraphAdvantageInputs,
)
from src.control.joint_graph_schedule_features import (
    JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION,
    JOINT_GRAPH_SCHEDULE_NODE_DIMENSION,
)
from src.models.joint_trajectory_rollout_features import (
    JOINT_TRAJECTORY_ROLLOUT_FEATURE_SCHEMA,
)
from src.training.joint_counterfactual_critic_training import (
    _actor_base_index_by_row,
    _group_choice_metrics,
    _pair_indices,
    _read_json,
    _remap_pairs,
    _resolve_payload,
    _sha256,
    _validate_dataset_manifest,
    _validate_split,
)


JOINT_GRAPH_ADVANTAGE_TRAINING_SCHEMA = (
    "roadside_joint_graph_advantage_critic_training_v3"
)
JOINT_GRAPH_NODE_INPUT_DIMENSION = (
    22
    + 27
    + 27
    + JOINT_GRAPH_SCHEDULE_NODE_DIMENSION
    + JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION
    + JOINT_GRAPH_EDGE_SUMMARY_DIMENSION
)
JOINT_GRAPH_GLOBAL_INPUT_DIMENSION = len(JOINT_GLOBAL_FEATURES)


@dataclass(frozen=True)
class JointGraphAdvantageTrainingConfig:
    updates: int = 3_000
    evaluation_interval: int = 10
    early_stop_patience: int = 100
    latent_pca_dimension: int = 16
    standardized_feature_clip: float = 5.0
    utility_pair_minimum_delta: float = 0.5
    alternative_pair_weight: float = 0.25
    bootstrap_weight_floor: float = 0.25
    evaluate_blind_test: bool = False
    minimum_pairwise_accuracy: float = 0.65
    minimum_confidence_intervention_rate: float = 0.05
    minimum_confidence_mean_utility_delta: float = 0.0
    maximum_confidence_harm_rate: float = 0.0
    maximum_confidence_unsafe_selection_rate: float = 0.0
    minimum_per_seed_total_utility_delta: float = 0.0
    allow_final_approval: bool = False

    def __post_init__(self) -> None:
        if min(self.updates, self.evaluation_interval, self.early_stop_patience) <= 0:
            raise ValueError("Graph advantage Critic training sizes are invalid.")
        if self.latent_pca_dimension < 0 or self.standardized_feature_clip <= 0.0:
            raise ValueError("Graph advantage Critic preprocessing is invalid.")
        if self.utility_pair_minimum_delta < 0.0:
            raise ValueError("Graph advantage Critic pair delta is invalid.")
        if not 0.0 <= self.alternative_pair_weight <= 1.0:
            raise ValueError("Graph alternative-pair weight must be in [0, 1].")
        if self.bootstrap_weight_floor <= 0.0:
            raise ValueError("Graph advantage Critic bootstrap floor is invalid.")
        rates = (
            self.minimum_pairwise_accuracy,
            self.minimum_confidence_intervention_rate,
            self.maximum_confidence_harm_rate,
            self.maximum_confidence_unsafe_selection_rate,
        )
        if any(not 0.0 <= value <= 1.0 for value in rates):
            raise ValueError("Graph advantage Critic gate rates are invalid.")


def train_joint_graph_advantage_critic(
    *,
    dataset_dir: Path,
    output_dir: Path,
    training_config: JointGraphAdvantageTrainingConfig | None = None,
    critic_config: JointGraphAdvantageCriticConfig | None = None,
    seed: int = 7,
    trajectory_rollout_dir: Path | None = None,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Graph advantage Critic training requires GPU, got {jax.default_backend()}."
        )
    cfg = training_config or JointGraphAdvantageTrainingConfig()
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
    rollout_manifest = _attach_trajectory_rollout_features(
        arrays=arrays,
        policy_manifest=manifest,
        rollout_dir=trajectory_rollout_dir,
    )
    schedule_fields = {
        "graph_schedule_node_condition",
        "graph_schedule_context_condition",
    }
    if not bool(manifest.get("contains_closed_loop_graph_schedule_condition")) or (
        not schedule_fields.issubset(arrays)
    ):
        raise ValueError(
            "Graph advantage Critic dataset lacks closed-loop schedule semantics."
        )
    train_indices = np.flatnonzero(arrays["split"] == "train")
    validation_indices = np.flatnonzero(arrays["split"] == "validation")
    blind_indices = np.flatnonzero(arrays["split"] == "blind_test")
    _validate_split(arrays, train_indices, validation_indices, blind_indices)
    if bool(len(blind_indices)) != cfg.evaluate_blind_test:
        raise ValueError("Graph Critic blind-test rows and evaluation mode must agree.")

    preprocessing = _fit_graph_preprocessing(
        arrays,
        train_indices=train_indices,
        latent_pca_dimension=cfg.latent_pca_dimension,
        standardized_feature_clip=cfg.standardized_feature_clip,
    )
    inputs = graph_advantage_inputs(arrays, preprocessing=preprocessing)
    actor_index = _actor_base_index_by_row(arrays)
    advantage = np.zeros(len(arrays["utility"]), np.float32)
    development_indices = np.concatenate((train_indices, validation_indices))
    advantage[development_indices] = np.asarray(
        arrays["utility"][development_indices]
        - arrays["utility"][actor_index[development_indices]],
        np.float32,
    )
    normalized_advantage = (
        advantage / float(preprocessing["utility_standard_deviation"])
    ).astype(np.float32)
    all_train_pairs = _pair_indices(
        arrays,
        train_indices,
        minimum_delta=cfg.utility_pair_minimum_delta,
        utility_standard_deviation=float(preprocessing["utility_standard_deviation"]),
    )
    all_validation_pairs = _pair_indices(
        arrays,
        validation_indices,
        minimum_delta=cfg.utility_pair_minimum_delta,
        utility_standard_deviation=float(preprocessing["utility_standard_deviation"]),
    )
    pairs = _weighted_graph_training_pairs(
        arrays,
        all_train_pairs,
        alternative_pair_weight=cfg.alternative_pair_weight,
    )
    validation_pairs = _actor_anchored_pairs(arrays, all_validation_pairs)
    if not len(pairs[0]) or not len(validation_pairs[0]):
        raise ValueError("Graph advantage Critic split has no material pairs.")
    local_pairs = _remap_pairs(pairs, train_indices)
    rng = np.random.default_rng(seed)
    bootstrap = (
        rng.poisson(1.0, size=(len(arrays["utility"]), 2)).astype(np.float32)
        + cfg.bootstrap_weight_floor
    )
    config = critic_config or JointGraphAdvantageCriticConfig(
        node_input_dimension=int(len(preprocessing["node_mean"])),
        latent_dimension=int(preprocessing["latent_components"].shape[0]),
    )
    if config.node_input_dimension != int(len(preprocessing["node_mean"])):
        raise ValueError("Graph Critic node dimension differs from preprocessing.")
    trainer = JointGraphAdvantageCriticTrainer(config, seed=seed)
    train_batch = JointGraphAdvantageBatch(
        *(np.asarray(value)[train_indices] for value in inputs),
        normalized_advantage[train_indices],
        np.ones(len(train_indices), np.float32),
        bootstrap[train_indices],
        *local_pairs,
    )
    dependencies = {
        "counterfactual_policy_dataset": str(manifest["data_sha256"]),
        "roadside_world_model": str(
            manifest["source_dependencies"]["world_model_checkpoint_sha256"]
        ),
        "trajectory_rollout_features": (
            None
            if rollout_manifest is None
            else str(rollout_manifest["content_sha256"])
        ),
        "trajectory_mean_checkpoint": (
            None
            if rollout_manifest is None
            else str(
                rollout_manifest["source_dependencies"][
                    "trajectory_mean_checkpoint_sha256"
                ]
            )
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_checkpoint"
    trainer.save_checkpoint(
        best_dir,
        dependencies=dependencies,
        preprocessing=preprocessing,
    )
    initial = _evaluate_graph_critic(
        trainer,
        arrays=arrays,
        inputs=inputs,
        indices=validation_indices,
        pairs=validation_pairs,
        auxiliary_pairs=all_validation_pairs,
        advantage=advantage,
        utility_scale=float(preprocessing["utility_standard_deviation"]),
        gate_config=cfg,
        calibrate_decision_guard=True,
    )
    best_metrics = dict(initial)
    best_score = _selection_score(best_metrics)
    best_step = 0
    patience = 0
    history: list[dict[str, Any]] = []
    stopped_reason = "completed_requested_updates"
    started = time.monotonic()
    for update in range(1, cfg.updates + 1):
        train_metrics = trainer.update(train_batch)
        if not all(math.isfinite(value) for value in train_metrics.values()):
            stopped_reason = "non_finite_training_metric"
            break
        if (
            update == 1
            or update % cfg.evaluation_interval == 0
            or update == cfg.updates
        ):
            validation = _evaluate_graph_critic(
                trainer,
                arrays=arrays,
                inputs=inputs,
                indices=validation_indices,
                pairs=validation_pairs,
                auxiliary_pairs=all_validation_pairs,
                advantage=advantage,
                utility_scale=float(preprocessing["utility_standard_deviation"]),
                gate_config=cfg,
                calibrate_decision_guard=True,
            )
            history.append(
                {
                    "global_step": trainer.global_step,
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                    **{f"validation_{key}": value for key, value in validation.items()},
                }
            )
            score = _selection_score(validation)
            if score < best_score - 1.0e-6:
                best_score = score
                best_metrics = dict(validation)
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

    best_trainer = JointGraphAdvantageCriticTrainer.restore(best_dir)
    restored = _evaluate_graph_critic(
        best_trainer,
        arrays=arrays,
        inputs=inputs,
        indices=validation_indices,
        pairs=validation_pairs,
        auxiliary_pairs=all_validation_pairs,
        advantage=advantage,
        utility_scale=float(preprocessing["utility_standard_deviation"]),
        gate_config=cfg,
        calibrate_decision_guard=True,
    )
    if not all(
        np.isclose(restored[key], best_metrics[key], atol=1.0e-6, equal_nan=True)
        for key in best_metrics
    ):
        raise RuntimeError("Graph advantage Critic checkpoint restore drifted.")
    blind_metrics: dict[str, float] | None = None
    blind_pair_count = 0
    if cfg.evaluate_blind_test:
        advantage[blind_indices] = np.asarray(
            arrays["utility"][blind_indices]
            - arrays["utility"][actor_index[blind_indices]],
            np.float32,
        )
        all_blind_pairs = _pair_indices(
            arrays,
            blind_indices,
            minimum_delta=cfg.utility_pair_minimum_delta,
            utility_standard_deviation=float(
                preprocessing["utility_standard_deviation"]
            ),
        )
        blind_pairs = _actor_anchored_pairs(arrays, all_blind_pairs)
        if not len(blind_pairs[0]):
            raise ValueError(
                "Graph advantage Critic blind split has no material pairs."
            )
        blind_pair_count = int(len(blind_pairs[0]))
        blind_metrics = _evaluate_graph_critic(
            best_trainer,
            arrays=arrays,
            inputs=inputs,
            indices=blind_indices,
            pairs=blind_pairs,
            auxiliary_pairs=all_blind_pairs,
            advantage=advantage,
            utility_scale=float(preprocessing["utility_standard_deviation"]),
            gate_config=cfg,
            decision_guard={
                "minimum_normalized_q_improvement": restored[
                    "confidence_minimum_normalized_q_improvement"
                ],
                "maximum_normalized_twin_disagreement": restored[
                    "confidence_maximum_normalized_twin_disagreement"
                ],
            },
        )
    gate_metrics = blind_metrics or restored
    gate_prefix = "blind_test" if blind_metrics is not None else "validation"
    gate_checks = _graph_gate_checks(gate_metrics, config=cfg, prefix=gate_prefix)
    approved = bool(
        cfg.allow_final_approval
        and blind_metrics is not None
        and all(gate_checks.values())
    )
    best_manifest_path = best_dir / "manifest.json"
    best_manifest = _read_json(best_manifest_path)
    best_manifest.update(
        {
            "approved_for_actor_improvement": approved,
            "approved_for_control": False,
            "development_only": not cfg.allow_final_approval,
            "validation_metrics": restored,
            "blind_test_metrics": blind_metrics,
            "approval_metric_split": gate_prefix,
            "gate_checks": gate_checks,
            "decision_guard": {
                "minimum_normalized_q_improvement": restored[
                    "confidence_minimum_normalized_q_improvement"
                ],
                "maximum_normalized_twin_disagreement": restored[
                    "confidence_maximum_normalized_twin_disagreement"
                ],
                "calibrated_on": "validation",
            },
            "training_manifest_path": str(output_dir / "run_manifest.json"),
        }
    )
    best_manifest_path.write_text(
        json.dumps(best_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    result = {
        "schema_version": JOINT_GRAPH_ADVANTAGE_TRAINING_SCHEMA,
        "training_config": asdict(cfg),
        "critic_config": asdict(best_trainer.config),
        "dataset_manifest": str(dataset_dir / "manifest.json"),
        "dataset_sha256": manifest["data_sha256"],
        "trajectory_rollout_feature_sha256": (
            None if rollout_manifest is None else rollout_manifest["content_sha256"]
        ),
        "train_group_count": len(
            set(str(value) for value in arrays["group_id"][train_indices])
        ),
        "validation_group_count": len(
            set(str(value) for value in arrays["group_id"][validation_indices])
        ),
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "train_pair_count": int(len(pairs[0])),
        "validation_pair_count": int(len(validation_pairs[0])),
        "train_all_material_pair_count": int(len(all_train_pairs[0])),
        "validation_all_material_pair_count": int(len(all_validation_pairs[0])),
        "blind_test_group_count": int(
            len(set(str(value) for value in arrays["group_id"][blind_indices]))
        ),
        "blind_test_sample_count": int(len(blind_indices)),
        "blind_test_pair_count": blind_pair_count,
        "initial_validation_metrics": initial,
        "best_validation_metrics": restored,
        "blind_test_metrics": blind_metrics,
        "approval_metric_split": gate_prefix,
        "final_approval_explicitly_enabled": cfg.allow_final_approval,
        "gate_checks": gate_checks,
        "decision_guard": best_manifest["decision_guard"],
        "best_step": best_step,
        "completed_updates": trainer.global_step,
        "stopped_reason": stopped_reason,
        "wall_time_seconds": time.monotonic() - started,
        "development_only": not cfg.allow_final_approval,
        "blind_test_access_count": int(blind_metrics is not None),
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "actor_update_count": 0,
        "world_model_update_count": 0,
        "approved_for_actor_improvement": approved,
        "approved_for_control": False,
        "best_checkpoint": str(best_dir),
        "best_checkpoint_sha256": _sha256(best_dir / "checkpoint.pkl"),
        "history": history,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _fit_graph_preprocessing(
    arrays: Mapping[str, np.ndarray],
    *,
    train_indices: np.ndarray,
    latent_pca_dimension: int,
    standardized_feature_clip: float,
) -> dict[str, Any]:
    base_index = _actor_base_index_by_row(arrays)
    groups = np.asarray(arrays["group_id"])[train_indices]
    representatives = np.asarray(
        [
            members[0]
            for group in sorted(set(str(value) for value in groups))
            if len(members := train_indices[groups == group])
        ],
        np.int64,
    )
    latent = np.asarray(arrays["latent"], np.float32)
    latent_mean = latent[representatives].mean(axis=0)
    latent_scale = np.maximum(latent[representatives].std(axis=0), 1.0e-3)
    standardized = (latent[representatives] - latent_mean) / latent_scale
    rank = min(latent_pca_dimension, len(representatives) - 1, latent.shape[-1])
    if latent_pca_dimension and rank <= 0:
        raise ValueError("Graph advantage Critic has too few groups for PCA.")
    components = (
        np.asarray(
            np.linalg.svd(standardized, full_matrices=False)[2][:rank], np.float32
        )
        if latent_pca_dimension
        else np.zeros((0, latent.shape[-1]), np.float32)
    )
    observation = np.asarray(arrays["agent_observation_condition"], np.float32)
    condition = np.asarray(arrays["agent_condition"], np.float32)
    base_condition = condition[base_index]
    base_observation = observation[base_index]
    delta = condition - base_condition
    schedule_node = np.asarray(arrays["graph_schedule_node_condition"], np.float32)
    schedule_context = np.asarray(
        arrays["graph_schedule_context_condition"], np.float32
    )
    schedule_context_by_node = np.repeat(schedule_context[:, None, :], 64, axis=1)
    mask = np.asarray(arrays["agent_mask"], np.float32)
    pair_mask = np.asarray(arrays["collision_pair_mask"], np.float32)
    base_edge = joint_graph_edge_summary_features(
        agent_observation=base_observation,
        agent_condition=base_condition,
        agent_mask=mask,
        collision_pair_mask=pair_mask,
        schedule_node=np.zeros_like(schedule_node),
    )
    candidate_edge = joint_graph_edge_summary_features(
        agent_observation=base_observation,
        agent_condition=condition,
        agent_mask=mask,
        collision_pair_mask=pair_mask,
        schedule_node=schedule_node,
    )
    base_node = np.concatenate(
        (
            base_observation,
            base_condition,
            np.zeros_like(delta),
            np.zeros_like(schedule_node),
            np.zeros_like(schedule_context_by_node),
            base_edge,
        ),
        axis=-1,
    )
    candidate_node = np.concatenate(
        (
            base_observation,
            base_condition,
            delta,
            schedule_node,
            schedule_context_by_node,
            candidate_edge,
        ),
        axis=-1,
    )
    rollout_dimension = 0
    if "trajectory_rollout_node_condition" in arrays:
        rollout = np.asarray(arrays["trajectory_rollout_node_condition"], np.float32)
        if rollout.ndim != 3 or rollout.shape[:2] != (len(mask), 64):
            raise ValueError("Graph trajectory rollout feature shape is invalid.")
        rollout_dimension = int(rollout.shape[-1])
        base_rollout = rollout[base_index]
        base_node = np.concatenate(
            (base_node, base_rollout, np.zeros_like(base_rollout)), axis=-1
        )
        candidate_node = np.concatenate(
            (candidate_node, base_rollout, rollout - base_rollout), axis=-1
        )
    active_mask = mask.astype(bool)
    active_base = base_node[train_indices][active_mask[train_indices]]
    active_candidate = candidate_node[train_indices][active_mask[train_indices]]
    active = np.concatenate((active_base, active_candidate), axis=0)
    node_mean = active.mean(axis=0)
    node_scale = np.maximum(active.std(axis=0), 0.05)
    guidance = np.asarray(arrays["guidance"], np.float32)
    guidance_mean = guidance[train_indices].mean(axis=0)
    guidance_scale = np.maximum(guidance[train_indices].std(axis=0), 0.05)
    global_context = np.asarray(arrays["global_observation_condition"], np.float32)
    global_mean = global_context[representatives].mean(axis=0)
    global_scale = np.maximum(global_context[representatives].std(axis=0), 0.05)
    utility = np.asarray(arrays["utility"], np.float32)
    advantage = utility - utility[base_index]
    return {
        "latent_mean": np.asarray(latent_mean, np.float32),
        "latent_scale": np.asarray(latent_scale, np.float32),
        "latent_components": components,
        "node_mean": np.asarray(node_mean, np.float32),
        "node_scale": np.asarray(node_scale, np.float32),
        "guidance_mean": np.asarray(guidance_mean, np.float32),
        "guidance_scale": np.asarray(guidance_scale, np.float32),
        "global_mean": np.asarray(global_mean, np.float32),
        "global_scale": np.asarray(global_scale, np.float32),
        "standardized_feature_clip": float(standardized_feature_clip),
        "utility_standard_deviation": max(float(advantage[train_indices].std()), 0.25),
        "feature_semantics": (
            "actor_base_node_state_plus_candidate_plan_delta_plus_closed_loop_"
            "graph_waves_and_commitment_plus_conflict_edge_time_geometry"
            + (
                "_plus_plan_conditioned_trajectory_rollout_response"
                if rollout_dimension
                else ""
            )
        ),
        "trajectory_rollout_node_dimension": rollout_dimension,
        "fit_group_count": int(len(representatives)),
        "validation_access_count": 0,
    }


def graph_advantage_inputs(
    arrays: Mapping[str, np.ndarray],
    *,
    preprocessing: Mapping[str, Any],
) -> JointGraphAdvantageInputs:
    base_index = _actor_base_index_by_row(arrays)
    observation = np.asarray(arrays["agent_observation_condition"], np.float32)
    condition = np.asarray(arrays["agent_condition"], np.float32)
    base_condition = condition[base_index]
    base_observation = observation[base_index]
    rollout = (
        np.asarray(arrays["trajectory_rollout_node_condition"], np.float32)
        if "trajectory_rollout_node_condition" in arrays
        else None
    )
    return build_joint_graph_advantage_inputs(
        base_agent_observation=base_observation,
        base_agent_condition=base_condition,
        candidate_agent_condition=condition,
        agent_mask=np.asarray(arrays["agent_mask"], np.float32),
        collision_pair_mask=np.asarray(arrays["collision_pair_mask"], np.float32),
        request_mask=np.asarray(arrays["request_mask"], np.float32),
        candidate_schedule_node=np.asarray(
            arrays["graph_schedule_node_condition"], np.float32
        ),
        candidate_schedule_context=np.asarray(
            arrays["graph_schedule_context_condition"], np.float32
        ),
        global_context=np.asarray(arrays["global_observation_condition"], np.float32),
        latent=np.asarray(arrays["latent"], np.float32),
        guidance=np.asarray(arrays["guidance"], np.float32),
        preprocessing=preprocessing,
        base_trajectory_rollout_node=(None if rollout is None else rollout[base_index]),
        candidate_trajectory_rollout_node=rollout,
    )


def _attach_trajectory_rollout_features(
    *,
    arrays: dict[str, np.ndarray],
    policy_manifest: Mapping[str, Any],
    rollout_dir: Path | None,
) -> Mapping[str, Any] | None:
    if rollout_dir is None:
        return None
    directory = Path(rollout_dir).resolve()
    manifest = _read_json(directory / "manifest.json")
    checks = {
        "schema": manifest.get("schema_version")
        == JOINT_TRAJECTORY_ROLLOUT_FEATURE_SCHEMA,
        "training_approved": bool(manifest.get("approved_for_outcome_head_training")),
        "control_unapproved": not bool(manifest.get("approved_for_control")),
        "policy_hash": manifest.get("source_dependencies", {}).get(
            "policy_dataset_sha256"
        )
        == policy_manifest.get("data_sha256"),
        "seed100_absent": int(manifest.get("seed100_access_count", -1)) == 0,
        "content_hash": _directory_hash(
            directory,
            tuple(str(value) for value in manifest.get("content_files", ())),
        )
        == manifest.get("content_sha256"),
    }
    if not all(checks.values()):
        raise ValueError(f"Graph rollout feature contract failed: {checks}")
    payload = {
        name: np.load(directory / f"{name}.npy", allow_pickle=False)
        for name in (
            "rollout_node_condition",
            "seed",
            "counterfactual_group_id",
            "branch_strategy",
        )
    }
    alignment = {
        "count": len(payload["seed"]) == len(arrays["seed"]),
        "seed": np.array_equal(payload["seed"], arrays["seed"]),
        "group": np.array_equal(payload["counterfactual_group_id"], arrays["group_id"]),
        "strategy": np.array_equal(
            payload["branch_strategy"], arrays["branch_strategy"]
        ),
    }
    if not all(alignment.values()):
        raise ValueError(f"Graph rollout feature alignment failed: {alignment}")
    arrays["trajectory_rollout_node_condition"] = np.asarray(
        payload["rollout_node_condition"], np.float32
    )
    return manifest


def _directory_hash(directory: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (Path(directory) / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _actor_anchored_pairs(
    arrays: Mapping[str, np.ndarray],
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    strategy = np.asarray(arrays["branch_strategy"])
    left, right, preference, weight = pairs
    anchored = (strategy[left] == "actor_base") ^ (strategy[right] == "actor_base")
    return (
        np.asarray(left)[anchored],
        np.asarray(right)[anchored],
        np.asarray(preference)[anchored],
        np.asarray(weight)[anchored],
    )


def _weighted_graph_training_pairs(
    arrays: Mapping[str, np.ndarray],
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    alternative_pair_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    strategy = np.asarray(arrays["branch_strategy"])
    left, right, preference, weight = pairs
    anchored = (strategy[left] == "actor_base") ^ (strategy[right] == "actor_base")
    adjusted_weight = np.asarray(weight, np.float32) * np.where(
        anchored, 1.0, float(alternative_pair_weight)
    )
    return left, right, preference, np.asarray(adjusted_weight, np.float32)


def _evaluate_graph_critic(
    trainer: JointGraphAdvantageCriticTrainer,
    *,
    arrays: Mapping[str, np.ndarray],
    inputs: JointGraphAdvantageInputs,
    indices: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    auxiliary_pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    advantage: np.ndarray,
    utility_scale: float,
    gate_config: JointGraphAdvantageTrainingConfig,
    calibrate_decision_guard: bool = False,
    decision_guard: Mapping[str, float] | None = None,
) -> dict[str, float]:
    output = trainer.outputs(inputs)
    lower = np.minimum(output["normalized_q1"], output["normalized_q2"])
    predicted = utility_scale * lower
    left, right, preference, _weight = pairs
    pair_margin = preference * (predicted[left] - predicted[right])
    auxiliary_left, auxiliary_right, auxiliary_preference, _ = auxiliary_pairs
    strategy = np.asarray(arrays["branch_strategy"])
    alternative_mask = (strategy[auxiliary_left] != "actor_base") & (
        strategy[auxiliary_right] != "actor_base"
    )
    alternative_margin = auxiliary_preference[alternative_mask] * (
        predicted[auxiliary_left[alternative_mask]]
        - predicted[auxiliary_right[alternative_mask]]
    )
    baseline_mae = float(np.mean(np.abs(advantage[indices])))
    raw_mae = float(np.mean(np.abs(predicted[indices] - advantage[indices])))
    if calibrate_decision_guard:
        confidence_metrics = _calibrate_confidence_policy_metrics(
            arrays,
            normalized_q1=np.asarray(output["normalized_q1"], np.float32),
            normalized_q2=np.asarray(output["normalized_q2"], np.float32),
            lower_advantage=predicted,
            indices=indices,
            config=gate_config,
        )
    else:
        if decision_guard is None:
            raise ValueError("Graph Critic evaluation has no frozen decision guard.")
        minimum = float(decision_guard["minimum_normalized_q_improvement"])
        maximum = float(decision_guard["maximum_normalized_twin_disagreement"])
        normalized_q1 = np.asarray(output["normalized_q1"], np.float32)
        normalized_q2 = np.asarray(output["normalized_q2"], np.float32)
        eligible = (np.minimum(normalized_q1, normalized_q2) >= minimum) & (
            np.abs(normalized_q1 - normalized_q2) <= maximum
        )
        confidence_metrics = {
            **_confidence_policy_metrics(
                arrays,
                lower_advantage=predicted,
                indices=indices,
                eligible_mask=eligible,
            ),
            "confidence_minimum_normalized_q_improvement": minimum,
            "confidence_maximum_normalized_twin_disagreement": maximum,
        }
    return {
        "raw_advantage_mae": raw_mae,
        "baseline_advantage_mae": baseline_mae,
        "relative_advantage_mae": raw_mae / max(baseline_mae, 1.0e-6),
        "pairwise_accuracy": float(np.mean(pair_margin > 0.0)),
        "actor_anchored_pairwise_accuracy": float(np.mean(pair_margin > 0.0)),
        "alternative_pairwise_accuracy": (
            float(np.mean(alternative_margin > 0.0))
            if len(alternative_margin)
            else float("nan")
        ),
        "actor_anchored_pair_count": float(len(pair_margin)),
        "alternative_pair_count": float(len(alternative_margin)),
        "mean_positive_pair_margin": float(np.mean(pair_margin)),
        "mean_twin_q_disagreement": float(
            np.mean(
                np.abs(
                    output["normalized_q1"][indices] - output["normalized_q2"][indices]
                )
            )
        ),
        **_group_choice_metrics(arrays, q_value=predicted, indices=indices),
        **confidence_metrics,
    }


def _confidence_policy_metrics(
    arrays: Mapping[str, np.ndarray],
    *,
    lower_advantage: np.ndarray,
    indices: np.ndarray,
    eligible_mask: np.ndarray | None = None,
) -> dict[str, float]:
    groups = np.asarray(arrays["group_id"])
    strategy = np.asarray(arrays["branch_strategy"])
    utility = np.asarray(arrays["utility"], np.float32)
    safe = np.asarray(arrays["safe_candidate"], bool)
    allowed = set(int(value) for value in indices)
    eligible = (
        np.asarray(eligible_mask, bool)
        if eligible_mask is not None
        else np.asarray(lower_advantage > 0.0, bool)
    )
    if eligible.shape != lower_advantage.shape:
        raise ValueError("Confidence eligibility mask has an invalid shape.")
    deltas: list[float] = []
    deltas_by_seed: dict[int, list[float]] = {}
    regrets: list[float] = []
    intervention_count = 0
    harm_count = 0
    material_count = 0
    unsafe_count = 0
    for group in sorted(set(str(value) for value in groups[indices])):
        members = np.asarray(
            [
                int(value)
                for value in np.flatnonzero(groups == group)
                if int(value) in allowed
            ],
            np.int64,
        )
        actor = members[strategy[members] == "actor_base"]
        if len(actor) != 1:
            raise ValueError("Confidence evaluation group lacks one Actor base.")
        base = int(actor[0])
        safe_members = members[safe[members]]
        alternatives = members[
            (members != base) & eligible[members] & (lower_advantage[members] > 0.0)
        ]
        chosen = (
            int(alternatives[np.argmax(lower_advantage[alternatives])])
            if len(alternatives)
            else base
        )
        best = int(safe_members[np.argmax(utility[safe_members])])
        delta = float(utility[chosen] - utility[base])
        deltas.append(delta)
        seed = int(np.asarray(arrays["seed"])[base])
        deltas_by_seed.setdefault(seed, []).append(delta)
        regrets.append(float(utility[best] - utility[chosen]))
        intervention_count += int(chosen != base)
        harm_count += int(chosen != base and delta < -0.05)
        material_count += int(chosen != base and delta >= 0.5)
        unsafe_count += int(not safe[chosen])
    group_count = len(deltas)
    seed_totals = tuple(sum(values) for values in deltas_by_seed.values())
    return {
        "confidence_group_count": float(group_count),
        "confidence_intervention_count": float(intervention_count),
        "confidence_intervention_rate": intervention_count / max(group_count, 1),
        "confidence_mean_utility_delta_vs_actor": float(np.mean(deltas)),
        "confidence_total_utility_delta_vs_actor": float(np.sum(deltas)),
        "confidence_harm_rate": harm_count / max(intervention_count, 1),
        "confidence_material_improvement_rate": material_count
        / max(intervention_count, 1),
        "confidence_unsafe_selection_rate": unsafe_count / max(group_count, 1),
        "confidence_minimum_seed_total_utility_delta": float(min(seed_totals)),
        "confidence_noninferior_seed_fraction": float(
            np.mean(np.asarray(seed_totals) >= -1.0e-9)
        ),
        "confidence_mean_safe_regret": float(np.mean(regrets)),
    }


def _calibrate_confidence_policy_metrics(
    arrays: Mapping[str, np.ndarray],
    *,
    normalized_q1: np.ndarray,
    normalized_q2: np.ndarray,
    lower_advantage: np.ndarray,
    indices: np.ndarray,
    config: JointGraphAdvantageTrainingConfig,
) -> dict[str, float]:
    lower = np.minimum(normalized_q1, normalized_q2)
    disagreement = np.abs(normalized_q1 - normalized_q2)
    minimum_grid = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0)
    disagreement_grid = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0, 2.0)
    best: dict[str, float] | None = None
    best_key: tuple[float, ...] | None = None
    for minimum in minimum_grid:
        for maximum in disagreement_grid:
            eligible = (lower >= minimum) & (disagreement <= maximum)
            metrics = _confidence_policy_metrics(
                arrays,
                lower_advantage=lower_advantage,
                indices=indices,
                eligible_mask=eligible,
            )
            admissible = bool(
                metrics["confidence_intervention_rate"]
                >= config.minimum_confidence_intervention_rate
                and metrics["confidence_mean_utility_delta_vs_actor"]
                > config.minimum_confidence_mean_utility_delta
                and metrics["confidence_harm_rate"]
                <= config.maximum_confidence_harm_rate
                and metrics["confidence_unsafe_selection_rate"]
                <= config.maximum_confidence_unsafe_selection_rate
                and metrics["confidence_minimum_seed_total_utility_delta"]
                >= config.minimum_per_seed_total_utility_delta - 1.0e-9
            )
            key = (
                float(admissible),
                -metrics["confidence_unsafe_selection_rate"],
                -metrics["confidence_harm_rate"],
                metrics["confidence_noninferior_seed_fraction"],
                metrics["confidence_total_utility_delta_vs_actor"],
                metrics["confidence_intervention_rate"],
                -minimum,
                maximum,
            )
            if best_key is None or key > best_key:
                best_key = key
                best = {
                    **metrics,
                    "confidence_minimum_normalized_q_improvement": minimum,
                    "confidence_maximum_normalized_twin_disagreement": maximum,
                }
    assert best is not None
    return best


def _selection_score(metrics: Mapping[str, float]) -> float:
    return float(
        metrics["confidence_mean_safe_regret"]
        + 2.0 * metrics["confidence_harm_rate"]
        + 0.25 * (1.0 - metrics["actor_anchored_pairwise_accuracy"])
        + 0.10 * metrics["relative_advantage_mae"]
    )


def _graph_gate_checks(
    metrics: Mapping[str, float],
    *,
    config: JointGraphAdvantageTrainingConfig,
    prefix: str,
) -> dict[str, bool]:
    return {
        f"{prefix}_actor_anchored_pairwise_accuracy": (
            metrics["actor_anchored_pairwise_accuracy"]
            >= config.minimum_pairwise_accuracy
        ),
        f"{prefix}_confidence_materially_active": (
            metrics["confidence_intervention_rate"]
            >= config.minimum_confidence_intervention_rate
        ),
        f"{prefix}_confidence_improves_actor": (
            metrics["confidence_mean_utility_delta_vs_actor"]
            > config.minimum_confidence_mean_utility_delta
        ),
        f"{prefix}_confidence_harm_bounded": (
            metrics["confidence_harm_rate"] <= config.maximum_confidence_harm_rate
        ),
        f"{prefix}_confidence_unsafe_selection_bounded": (
            metrics["confidence_unsafe_selection_rate"]
            <= config.maximum_confidence_unsafe_selection_rate
        ),
        f"{prefix}_confidence_each_seed_noninferior": (
            metrics["confidence_minimum_seed_total_utility_delta"]
            >= config.minimum_per_seed_total_utility_delta - 1.0e-9
        ),
        f"{prefix}_raw_unsafe_top1_zero": (
            metrics["unsafe_top1_selection_rate"] <= 0.0
        ),
    }
