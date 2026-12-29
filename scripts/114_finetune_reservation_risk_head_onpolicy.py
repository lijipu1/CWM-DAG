#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.diffusion_dataset import _directory_hash  # noqa: E402
from src.models.diffusion_wm import ProbabilityCalibrator  # noqa: E402
from src.models.reservation_risk_head import (  # noqa: E402
    ReservationRiskHeadTrainer,
    risk_head_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune an approved reservation risk head on executed online "
            "candidates while retaining the original conflict dataset."
        )
    )
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--source-training-run-manifest",
        type=Path,
        help=(
            "Required when the Diffusion source is an unapproved, review-eligible "
            "training candidate rather than an already approved control artifact."
        ),
    )
    parser.add_argument(
        "--initial-risk-head",
        type=Path,
        help="Reviewed offline risk head used instead of the source artifact head.",
    )
    parser.add_argument("--offline-dataset", type=Path, required=True)
    parser.add_argument("--onpolicy-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--online-batch-size", type=int, default=32)
    parser.add_argument("--online-tune-episode-count", type=int, default=4)
    parser.add_argument("--evaluation-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--input-feature-mode",
        choices=("all", "plan_engineered"),
        default="all",
    )
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    args = parser.parse_args()
    result = finetune_risk_head(
        source_checkpoint=args.source_checkpoint.resolve(),
        source_training_run_manifest=(
            args.source_training_run_manifest.resolve()
            if args.source_training_run_manifest
            else None
        ),
        initial_risk_head=(
            args.initial_risk_head.resolve() if args.initial_risk_head else None
        ),
        offline_dataset=args.offline_dataset.resolve(),
        onpolicy_dataset=args.onpolicy_dataset.resolve(),
        output_dir=args.output_dir.resolve(),
        updates=args.updates,
        batch_size=args.batch_size,
        online_batch_size=args.online_batch_size,
        online_tune_episode_count=args.online_tune_episode_count,
        evaluation_interval=args.evaluation_interval,
        seed=args.seed,
        input_feature_mode=args.input_feature_mode,
        ranking_loss_weight=args.ranking_loss_weight,
        ranking_margin=args.ranking_margin,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def finetune_risk_head(
    *,
    source_checkpoint: Path,
    source_training_run_manifest: Path | None,
    initial_risk_head: Path | None,
    offline_dataset: Path,
    onpolicy_dataset: Path,
    output_dir: Path,
    updates: int,
    batch_size: int,
    online_batch_size: int,
    online_tune_episode_count: int,
    evaluation_interval: int,
    seed: int,
    input_feature_mode: str = "all",
    ranking_loss_weight: float = 0.0,
    ranking_margin: float = 1.0,
) -> dict[str, Any]:
    if min(
        updates,
        batch_size,
        online_batch_size,
        online_tune_episode_count,
        evaluation_interval,
    ) <= 0:
        raise ValueError("Risk-head fine-tuning dimensions must be positive.")
    if online_batch_size >= batch_size:
        raise ValueError("Online batch must leave room for offline replay.")
    source_manifest = _json(source_checkpoint / "manifest.json")
    offline_manifest = _json(offline_dataset / "manifest.json")
    online_manifest = _json(onpolicy_dataset / "manifest.json")
    source_control_approved = bool(source_manifest.get("approved_for_control"))
    migration_review = _migration_review(
        source_checkpoint=source_checkpoint,
        source_manifest=source_manifest,
        run_manifest_path=source_training_run_manifest,
        offline_manifest=offline_manifest,
        offline_dataset=offline_dataset,
    )
    if not source_control_approved and migration_review is None:
        raise RuntimeError(
            "Source reservation Diffusion is neither approved nor backed by an "
            "eligible training review."
        )
    if not online_manifest.get("approved_for_risk_head_finetuning"):
        raise RuntimeError("Online risk dataset is not approved for fine-tuning.")
    if not bool(
        offline_manifest.get("collision_labels", {}).get(
            "same_movement_pairs_excluded", False
        )
    ) or not bool(online_manifest.get("same_movement_pairs_excluded", False)):
        raise RuntimeError(
            "Risk-head fine-tuning requires coordination-only conflict labels."
        )
    if int(online_manifest.get("seed100_access_count", -1)) != 0:
        raise RuntimeError("Held-out seed 100 entered online risk fine-tuning.")
    source_risk_dir = (
        initial_risk_head
        if initial_risk_head is not None
        else source_checkpoint / str(source_manifest["risk_head_checkpoint_path"])
    )
    _validate_initial_risk_head(
        source_risk_dir=source_risk_dir,
        source_manifest=source_manifest,
        offline_dataset=offline_dataset,
        offline_manifest=offline_manifest,
    )
    trainer = ReservationRiskHeadTrainer.restore(source_risk_dir)
    offline_features, offline_target, offline_seed = _offline_features(
        offline_dataset
    )
    with np.load(
        onpolicy_dataset / "reservation_onpolicy_risk.npz", allow_pickle=False
    ) as payload:
        online_features = np.asarray(payload["risk_feature"], np.float32)
        online_target = np.asarray(payload["target"], np.float32)
        online_gate = np.asarray(payload["is_gate"], bool)
        online_episode = np.asarray(payload["episode_id"], np.int32)
    if offline_features.shape[1] != online_features.shape[1]:
        raise ValueError("Offline and online risk feature widths differ.")
    offline_train = np.flatnonzero(np.isin(offline_seed, (7, 13, 21)))
    offline_validation = np.flatnonzero(offline_seed == 42)
    split_rng = np.random.default_rng(seed + 1000)
    shuffled_offline_validation = split_rng.permutation(offline_validation)
    if len(shuffled_offline_validation) < 2048:
        raise RuntimeError("Offline seed-42 split requires at least 2048 samples.")
    offline_selection = shuffled_offline_validation[:1024]
    offline_calibration = shuffled_offline_validation[1024:1536]
    offline_gate = shuffled_offline_validation[1536:2048]

    fit_episodes = np.unique(online_episode[~online_gate])
    gate_episodes = np.unique(online_episode[online_gate])
    if len(fit_episodes) <= online_tune_episode_count:
        raise RuntimeError("Online fit episodes cannot provide train and tune splits.")
    tune_episodes = fit_episodes[-online_tune_episode_count:]
    train_episodes = fit_episodes[:-online_tune_episode_count]
    online_train = np.flatnonzero(np.isin(online_episode, train_episodes))
    online_tune = np.flatnonzero(np.isin(online_episode, tune_episodes))
    online_validation = np.flatnonzero(online_gate)
    if min(
        len(offline_train),
        len(offline_selection),
        len(offline_calibration),
        len(offline_gate),
        len(online_train),
        len(online_tune),
        len(online_validation),
    ) == 0:
        raise RuntimeError("Risk-head train/validation partitions are empty.")
    for name, indices in {
        "online_tune": online_tune,
        "online_gate": online_validation,
    }.items():
        if len(np.unique(online_target[indices])) != 2:
            raise RuntimeError(f"{name} requires positive and negative samples.")

    source_offline_metrics = trainer.evaluate(
        offline_features[offline_selection],
        offline_target[offline_selection],
    )
    trainer.set_input_feature_mode(input_feature_mode)
    trainer.set_ranking_objective(
        weight=ranking_loss_weight,
        margin=ranking_margin,
    )
    best_score = math.inf
    best_params: Any | None = None
    best_optimizer_state: Any | None = None
    best_step = trainer.global_step
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    offline_batch_size = batch_size - online_batch_size
    for update in range(1, updates + 1):
        offline_selected = rng.choice(
            offline_train, offline_batch_size, replace=True
        )
        online_selected = rng.choice(
            online_train, online_batch_size, replace=True
        )
        feature_batch = np.concatenate(
            [
                offline_features[offline_selected],
                online_features[online_selected],
            ]
        )
        target_batch = np.concatenate(
            [offline_target[offline_selected], online_target[online_selected]]
        )
        order = rng.permutation(len(feature_batch))
        train_metrics = trainer.update(
            feature_batch[order], target_batch[order]
        )
        if update != 1 and update % evaluation_interval:
            continue
        online_probability = trainer.predict(
            online_features[online_tune]
        )
        online_metrics = _binary_metrics(
            online_probability,
            online_target[online_tune],
            threshold=0.5,
        )
        online_auc = _roc_auc(
            online_probability, online_target[online_tune]
        )
        offline_metrics = trainer.evaluate(
            offline_features[offline_selection],
            offline_target[offline_selection],
        )
        auc_drop = max(
            0.0,
            source_offline_metrics["roc_auc"]
            - 0.02
            - offline_metrics["roc_auc"],
        )
        score = (
            2.0 * (1.0 - online_auc)
            + 0.5 * online_metrics["false_positive_rate"]
            + 3.0 * (1.0 - online_metrics["recall"])
            + 10.0 * auc_drop
            + 0.1 * online_metrics["brier_score"]
        )
        row = {
            "update": update,
            "global_step": trainer.global_step,
            "score": score,
            "online_roc_auc": online_auc,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"online_{key}": value for key, value in online_metrics.items()},
            **{f"offline_{key}": value for key, value in offline_metrics.items()},
        }
        history.append(row)
        if score < best_score:
            best_score = score
            best_params = trainer.jax.device_get(trainer.params)
            best_optimizer_state = trainer.jax.device_get(
                trainer.optimizer_state
            )
            best_step = trainer.global_step
            best_metrics = row
    if best_params is None or best_optimizer_state is None:
        raise RuntimeError("Risk-head fine-tuning produced no checkpoint candidate.")
    trainer.params = trainer.jax.tree.map(trainer.jnp.asarray, best_params)
    trainer.optimizer_state = trainer.jax.tree.map(
        trainer.jnp.asarray, best_optimizer_state
    )
    trainer.global_step = best_step

    source_gate_trainer = ReservationRiskHeadTrainer.restore(source_risk_dir)
    source_offline_gate_metrics = source_gate_trainer.evaluate(
        offline_features[offline_gate],
        offline_target[offline_gate],
    )
    source_online_gate_metrics = _binary_metrics(
        source_gate_trainer.predict(online_features[online_validation]),
        online_target[online_validation],
        threshold=0.5,
    )
    calibration = _calibrate_and_gate(
        trainer=trainer,
        offline_features=offline_features,
        offline_target=offline_target,
        offline_calibration=offline_calibration,
        offline_gate=offline_gate,
        online_features=online_features,
        online_target=online_target,
        online_tune=online_tune,
        online_validation=online_validation,
    )
    checks = {
        "source_diffusion_review_eligible": bool(
            source_control_approved or migration_review is not None
        ),
        "source_seed100_access_zero": int(
            source_manifest.get(
                "seed100_access_count",
                -1 if migration_review is None else migration_review["seed100_access_count"],
            )
        ) == 0,
        "online_dataset_seed100_access_zero": int(
            online_manifest.get("seed100_access_count", -1)
        )
        == 0,
        "online_episode_partitions_disjoint": not (
            set(train_episodes) & set(tune_episodes)
            or set(train_episodes) & set(gate_episodes)
            or set(tune_episodes) & set(gate_episodes)
        ),
        "offline_partitions_disjoint": not (
            set(offline_selection) & set(offline_calibration)
            or set(offline_selection) & set(offline_gate)
            or set(offline_calibration) & set(offline_gate)
        ),
        "offline_tuning_recall": (
            calibration["threshold_selection"]["offline"]["recall"]
            >= 0.95
        ),
        "online_tuning_recall": (
            calibration["threshold_selection"]["online"]["recall"]
            >= 0.95
        ),
        "offline_collision_recall": calibration["offline"]["recall"] >= 0.95,
        "offline_false_positive_rate": (
            calibration["offline"]["false_positive_rate"] <= 0.75
        ),
        "offline_brier_score": calibration["offline"]["brier_score"] <= 0.18,
        "offline_expected_calibration_error": (
            calibration["offline"]["expected_calibration_error"] <= 0.05
        ),
        "online_collision_recall": calibration["online"]["recall"] >= 0.95,
        "online_false_positive_rate": (
            calibration["online"]["false_positive_rate"] <= 0.20
        ),
        "online_brier_score": calibration["online"]["brier_score"] <= 0.18,
        "offline_roc_auc_preserved": (
            calibration["offline_raw_roc_auc"]
            >= source_offline_gate_metrics["roc_auc"] - 0.03
        ),
        "all_metrics_finite": _all_finite(calibration),
    }
    approved = all(checks.values())
    if output_dir.exists():
        raise FileExistsError(f"Fine-tuning output already exists: {output_dir}")
    shutil.copytree(source_checkpoint, output_dir)
    dependencies = {
        "offline_dataset_source_sha256": _directory_hash(
            offline_dataset, tuple(offline_manifest["content_files"])
        ),
        "onpolicy_dataset_sha256": str(online_manifest["data_sha256"]),
        "source_risk_head_sha256": _sha256(
            source_risk_dir / "checkpoint.pkl"
        ),
        "diffusion_checkpoint_sha256": str(
            source_manifest["checkpoint_sha256"]
        ),
        "label_semantics": "future_25_step_conflict_overlap_any_center_distance_4m",
        "same_movement_pairs_excluded": "true",
    }
    risk_manifest = trainer.save_checkpoint(
        output_dir / "risk_head", dependencies=dependencies
    )
    risk_manifest["approved_for_control"] = approved
    (output_dir / "risk_head/manifest.json").write_text(
        json.dumps(risk_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    calibrator = ProbabilityCalibrator(
        input_knots=tuple(calibration["calibrator"]["input_knots"]),
        output_values=tuple(calibration["calibrator"]["output_values"]),
        method=str(calibration["method"]),
    )
    calibrator.save(output_dir / "probability_calibrator.json")
    result = {
        "schema_version": "reservation_risk_head_onpolicy_finetune_v2",
        "backend": trainer.jax.default_backend(),
        "source_checkpoint": str(source_checkpoint),
        "source_training_run_manifest": (
            None
            if source_training_run_manifest is None
            else str(source_training_run_manifest)
        ),
        "initial_risk_head": str(source_risk_dir),
        "source_control_approved": source_control_approved,
        "source_migration_review": migration_review,
        "offline_dataset": str(offline_dataset),
        "onpolicy_dataset": str(onpolicy_dataset),
        "updates": updates,
        "batch_size": batch_size,
        "online_batch_size": online_batch_size,
        "input_feature_mode": input_feature_mode,
        "ranking_loss_weight": ranking_loss_weight,
        "ranking_margin": ranking_margin,
        "online_train_episodes": [int(value) for value in train_episodes],
        "online_tune_episodes": [int(value) for value in tune_episodes],
        "online_gate_episodes": [int(value) for value in gate_episodes],
        "online_train_sample_count": len(online_train),
        "online_tune_sample_count": len(online_tune),
        "online_gate_sample_count": len(online_validation),
        "best_step": best_step,
        "best_selection_metrics": best_metrics,
        "source_offline_metrics": source_offline_metrics,
        "source_offline_gate_metrics": source_offline_gate_metrics,
        "source_online_gate_metrics": source_online_gate_metrics,
        "calibration": calibration,
        "checks": checks,
        "training_history": history,
        "risk_head_checkpoint_sha256": risk_manifest["checkpoint_sha256"],
        "probability_calibrator_sha256": _sha256(
            output_dir / "probability_calibrator.json"
        ),
        "seed100_access_count": 0,
        "approved_for_control": approved,
    }
    manifest = _json(output_dir / "manifest.json")
    manifest["approved_for_control"] = approved
    manifest["approval_kind"] = (
        "roadside_diffusion_with_onpolicy_risk_head"
    )
    manifest["risk_head_checkpoint_path"] = "risk_head"
    manifest["risk_head_checkpoint_sha256"] = risk_manifest[
        "checkpoint_sha256"
    ]
    manifest["probability_calibrator_sha256"] = result[
        "probability_calibrator_sha256"
    ]
    manifest["onpolicy_risk_head_finetuning"] = result
    manifest.setdefault("validation_summary", {}).update(
        {
            "passed": approved,
            "online_risk_head_gate_passed": approved,
            "decision_threshold": calibration["decision_threshold"],
            "probability_calibration_method": calibration["method"],
            "probability_calibration_knot_count": len(
                calibration["calibrator"]["input_knots"]
            ),
            "risk_head_checkpoint_path": "risk_head",
            "risk_head_checkpoint_sha256": risk_manifest[
                "checkpoint_sha256"
            ],
            "collision_recall": calibration["online"]["recall"],
            "false_positive_rate": calibration["online"][
                "false_positive_rate"
            ],
            "brier_score": calibration["online"]["brier_score"],
            "expected_calibration_error": calibration["online"][
                "expected_calibration_error"
            ],
            "offline_audit_collision_recall": calibration["offline"]["recall"],
            "offline_audit_false_positive_rate": calibration["offline"][
                "false_positive_rate"
            ],
        }
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "onpolicy_risk_head_gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _migration_review(
    *,
    source_checkpoint: Path,
    source_manifest: dict[str, Any],
    run_manifest_path: Path | None,
    offline_manifest: dict[str, Any],
    offline_dataset: Path,
) -> dict[str, Any] | None:
    if run_manifest_path is None:
        return None
    run = _json(run_manifest_path)
    expected_source = _directory_hash(
        offline_dataset, tuple(offline_manifest["content_files"])
    )
    hard_errors = run.get("hard_error_counts", {})
    checks = {
        "checkpoint_belongs_to_run": (
            source_checkpoint.parent.resolve() == run_manifest_path.parent.resolve()
        ),
        "checkpoint_is_reviewed_best_step": int(
            source_manifest.get("global_step", -1)
        ) == int(run.get("best_step", -2)),
        "dataset_hash_matches_checkpoint": (
            source_manifest.get("dataset_metadata", {}).get("source_sha256")
            == expected_source
        ),
        "dataset_hash_matches_run": (
            run.get("dataset", {}).get("source_sha256") == expected_source
        ),
        "eligible_for_control_review": bool(
            run.get("eligible_for_control_review", False)
        ),
        "all_hard_errors_zero": bool(run.get("all_hard_errors_zero", False))
        and all(int(value) == 0 for value in hard_errors.values()),
        "seed100_access_zero": int(run.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Diffusion migration review failed: {checks}")
    return {
        "schema_version": "reservation_diffusion_migration_review_v1",
        "checks": checks,
        "seed100_access_count": int(run["seed100_access_count"]),
        "run_manifest": str(run_manifest_path),
    }


def _validate_initial_risk_head(
    *,
    source_risk_dir: Path,
    source_manifest: dict[str, Any],
    offline_dataset: Path,
    offline_manifest: dict[str, Any],
) -> None:
    risk_manifest = _json(source_risk_dir / "manifest.json")
    dependencies = risk_manifest.get("dependencies", {})
    expected_dataset = _directory_hash(
        offline_dataset, tuple(offline_manifest["content_files"])
    )
    if dependencies.get("dataset_source_sha256") != expected_dataset:
        raise RuntimeError("Initial risk head was not trained on the offline dataset.")
    if dependencies.get("diffusion_checkpoint_sha256") != source_manifest.get(
        "checkpoint_sha256"
    ):
        raise RuntimeError("Initial risk head and Diffusion checkpoint do not align.")


def _offline_features(
    dataset: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    latent = np.load(dataset / "rssm_latent.npy", mmap_mode="r")
    plan = np.load(dataset / "phase_embedding.npy", mmap_mode="r")
    agents = np.load(dataset / "agent_condition.npy", mmap_mode="r")
    mask = np.load(dataset / "agent_mask.npy", mmap_mode="r")
    pairs = np.load(dataset / "conflict_pair_mask.npy", mmap_mode="r")
    target = np.load(
        dataset / "conflict_overlap_by_horizon.npy", mmap_mode="r"
    ).any(axis=1).astype(np.float32)
    seed = np.asarray(np.load(dataset / "seed.npy", mmap_mode="r"), np.int32)
    return risk_head_inputs(latent, plan, agents, mask, pairs), target, seed


def _calibrate_and_gate(
    *,
    trainer: ReservationRiskHeadTrainer,
    offline_features: np.ndarray,
    offline_target: np.ndarray,
    offline_calibration: np.ndarray,
    offline_gate: np.ndarray,
    online_features: np.ndarray,
    online_target: np.ndarray,
    online_tune: np.ndarray,
    online_validation: np.ndarray,
) -> dict[str, Any]:
    offline_calibration_raw = trainer.predict(
        offline_features[offline_calibration]
    )
    online_tune_raw = trainer.predict(online_features[online_tune])
    offline_calibrator = ProbabilityCalibrator.fit_logit_affine(
        offline_calibration_raw, offline_target[offline_calibration]
    )
    online_calibrator = ProbabilityCalibrator.fit_logit_affine(
        online_tune_raw, online_target[online_tune]
    )
    offline_calibration_probability = np.asarray(
        offline_calibrator.apply(offline_calibration_raw), np.float64
    )
    online_tune_probability = np.asarray(
        online_calibrator.apply(online_tune_raw), np.float64
    )
    offline_audit_threshold = _select_decision_threshold(
        ((offline_calibration_probability, offline_target[offline_calibration]),),
        minimum_recall=0.95,
    )
    runtime_decision_threshold = _select_decision_threshold(
        ((online_tune_probability, online_target[online_tune]),),
        minimum_recall=0.95,
    )
    offline_raw = trainer.predict(offline_features[offline_gate])
    online_raw = trainer.predict(online_features[online_validation])
    offline_probability = np.asarray(
        offline_calibrator.apply(offline_raw), np.float64
    )
    online_probability = np.asarray(
        online_calibrator.apply(online_raw), np.float64
    )
    offline_metrics = _binary_metrics(
        offline_probability,
        offline_target[offline_gate],
        threshold=offline_audit_threshold,
    )
    online_metrics = _binary_metrics(
        online_probability,
        online_target[online_validation],
        threshold=runtime_decision_threshold,
    )
    return {
        "method": online_calibrator.method,
        "decision_threshold": runtime_decision_threshold,
        "runtime_calibration_domain": "executed_onpolicy_candidates",
        "offline_audit_threshold": offline_audit_threshold,
        "offline_calibration_fit_count": len(offline_calibration),
        "online_calibration_fit_count": len(online_tune),
        "offline_gate_count": len(offline_gate),
        "online_gate_count": len(online_validation),
        "threshold_selection": {
            "minimum_recall": 0.95,
            "offline": _binary_metrics(
                offline_calibration_probability,
                offline_target[offline_calibration],
                threshold=offline_audit_threshold,
            ),
            "online": _binary_metrics(
                online_tune_probability,
                online_target[online_tune],
                threshold=runtime_decision_threshold,
            ),
            "offline_audit_threshold": offline_audit_threshold,
            "runtime_decision_threshold": runtime_decision_threshold,
        },
        "offline_raw_roc_auc": _roc_auc(
            offline_raw, offline_target[offline_gate]
        ),
        "online_raw_roc_auc": _roc_auc(
            online_raw, online_target[online_validation]
        ),
        "offline": offline_metrics,
        "online": online_metrics,
        "calibrator": {
            "input_knots": list(online_calibrator.input_knots),
            "output_values": list(online_calibrator.output_values),
        },
        "offline_audit_calibrator": {
            "method": offline_calibrator.method,
            "input_knots": list(offline_calibrator.input_knots),
            "output_values": list(offline_calibrator.output_values),
        },
    }


def _select_decision_threshold(
    partitions: tuple[tuple[np.ndarray, np.ndarray], ...],
    *,
    minimum_recall: float,
) -> float:
    if not 0.0 < minimum_recall <= 1.0 or not partitions:
        raise ValueError("Decision threshold recall constraint is invalid.")
    probabilities = np.concatenate(
        [np.asarray(probability, np.float64) for probability, _ in partitions]
    )
    if not len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Decision threshold probabilities are empty or invalid.")
    unique = np.unique(probabilities)
    candidates = np.unique(
        np.concatenate(
            [
                np.asarray([1.0e-8], np.float64),
                unique,
                np.nextafter(unique, -np.inf),
            ]
        )
    )
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        if not 0.0 < threshold < 1.0:
            continue
        metrics = [
            _binary_metrics(probability, target, threshold=float(threshold))
            for probability, target in partitions
        ]
        if all(metric["recall"] >= minimum_recall for metric in metrics):
            mean_false_positive_rate = float(
                np.mean(
                    [metric["false_positive_rate"] for metric in metrics]
                )
            )
            feasible.append((mean_false_positive_rate, -float(threshold)))
    if not feasible:
        raise RuntimeError("No decision threshold satisfies the recall constraint.")
    _false_positive_rate, negative_threshold = min(feasible)
    return -negative_threshold


def _binary_metrics(
    probability: np.ndarray, target: np.ndarray, *, threshold: float
) -> dict[str, float]:
    probability = np.asarray(probability, np.float64)
    target = np.asarray(target, np.float64)
    positive = target >= 0.5
    negative = ~positive
    predicted = probability > threshold
    prevalence = float(target.mean())
    brier = float(np.mean(np.square(probability - target)))
    return {
        "sample_count": float(len(target)),
        "positive_count": float(positive.sum()),
        "negative_count": float(negative.sum()),
        "recall": float((predicted & positive).sum() / max(positive.sum(), 1)),
        "precision": float(
            (predicted & positive).sum() / max(predicted.sum(), 1)
        ),
        "false_positive_rate": float(
            (predicted & negative).sum() / max(negative.sum(), 1)
        ),
        "brier_score": brier,
        "brier_skill_score": float(
            1.0 - brier / max(prevalence * (1.0 - prevalence), 1.0e-12)
        ),
        "expected_calibration_error": _ece(probability, target),
        "mean_probability": float(probability.mean()),
    }


def _ece(probability: np.ndarray, target: np.ndarray) -> float:
    result = 0.0
    for lower in np.linspace(0.0, 1.0, 11)[:-1]:
        upper = lower + 0.1
        selected = (probability >= lower) & (
            probability <= upper if upper >= 1.0 else probability < upper
        )
        if np.any(selected):
            result += float(selected.mean()) * abs(
                float(probability[selected].mean())
                - float(target[selected].mean())
            )
    return result


def _roc_auc(probability: np.ndarray, target: np.ndarray) -> float:
    positive = np.asarray(probability)[np.asarray(target) >= 0.5]
    negative = np.asarray(probability)[np.asarray(target) < 0.5]
    if not len(positive) or not len(negative):
        return 0.5
    return float(
        (
            (positive[:, None] > negative[None, :]).sum()
            + 0.5 * (positive[:, None] == negative[None, :]).sum()
        )
        / (len(positive) * len(negative))
    )


def _all_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    if isinstance(value, (int, float, np.number)):
        return math.isfinite(float(value))
    return True


def _json(path: Path) -> dict[str, Any]:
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


if __name__ == "__main__":
    main()
