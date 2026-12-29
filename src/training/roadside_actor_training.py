from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from src.agents.roadside.actor_critic import (
    RoadsideActorCriticBatch,
    RoadsideActorCriticConfig,
    RoadsideActorCriticTrainer,
    RoadsideValueSupport,
)


@dataclass(frozen=True)
class RoadsideActorOfflineTrainingConfig:
    updates: int = 2000
    batch_size: int = 64
    evaluation_interval: int = 50
    validation_batches: int = 8
    early_stop_patience: int = 10
    discount: float = 0.997
    support_margin: float = 0.1

    def __post_init__(self) -> None:
        if min(
            self.updates,
            self.batch_size,
            self.evaluation_interval,
            self.validation_batches,
            self.early_stop_patience,
        ) <= 0:
            raise ValueError("Roadside Actor training dimensions must be positive.")
        if not 0.0 < self.discount <= 1.0 or self.support_margin < 0.0:
            raise ValueError("Roadside return configuration is invalid.")


def discounted_episode_returns(
    reward: np.ndarray,
    continuation: np.ndarray,
    episode_id: np.ndarray,
    *,
    discount: float,
) -> np.ndarray:
    reward = np.asarray(reward, np.float32)
    continuation = np.asarray(continuation, np.float32)
    episode_id = np.asarray(episode_id)
    if not (reward.shape == continuation.shape == episode_id.shape):
        raise ValueError("Roadside return arrays must have equal shapes.")
    result = np.zeros_like(reward)
    for episode in np.unique(episode_id):
        indices = np.flatnonzero(episode_id == episode)
        if len(indices) and np.any(np.diff(indices) != 1):
            raise ValueError("Roadside replay episode rows must be contiguous.")
        future = 0.0
        for index in indices[::-1]:
            future = float(reward[index]) + discount * float(continuation[index]) * future
            result[index] = future
    return result


def train_roadside_actor_full_offline(
    *,
    replay_dir: Path,
    latent_dir: Path,
    output_dir: Path,
    training_config: RoadsideActorOfflineTrainingConfig,
    seed: int = 7,
) -> dict[str, Any]:
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Formal Roadside Actor training requires GPU, got {jax.default_backend()}.")
    replay_dir, latent_dir = Path(replay_dir), Path(latent_dir)
    replay_manifest = json.loads((replay_dir / "manifest.json").read_text(encoding="utf-8"))
    latent_manifest = json.loads((latent_dir / "manifest.json").read_text(encoding="utf-8"))
    if replay_manifest.get("seed100_access_count") != 0 or latent_manifest.get("seed100_access_count") != 0:
        raise RuntimeError("seed100 is forbidden during Roadside Actor development.")
    if latent_manifest.get("replay_sha256") != replay_manifest.get("replay_sha256"):
        raise ValueError("Roadside Replay and posterior latent hashes do not match.")
    causal_source_latent = (
        replay_manifest.get("schema_version") == "roadside_replay_v2"
        and latent_manifest.get("schema_version")
        == "roadside_source_posterior_latent_v2"
        and latent_manifest.get("posterior_action_semantics")
        == "previous_phase_action_t_minus_1"
        and int(latent_manifest.get("current_action_in_source_latent_count", -1)) == 0
    )
    if not causal_source_latent:
        raise ValueError("Roadside Actor requires causal Replay V2 source latents.")
    replay_path = _payload_path(
        replay_manifest, "replay_path", replay_dir, "roadside_replay_v2.npz"
    )
    latent_path = _payload_path(
        latent_manifest,
        "latent_path",
        latent_dir,
        "roadside_source_posterior_latent_v2.npz",
    )
    with np.load(replay_path, allow_pickle=False) as source:
        replay = {key: np.asarray(source[key]) for key in source.files}
    with np.load(latent_path, allow_pickle=False) as source:
        latent = np.asarray(source["latent"], np.float32)
        latent_seed = np.asarray(source["seed"], np.int32)
        latent_episode = np.asarray(source["episode_id"], np.int32)
        latent_scenario = np.asarray(source["scenario_id"]).astype(str)
        latent_time = np.asarray(source["simulation_time"], np.float32)
    if not np.array_equal(latent_seed, replay["seed"]) or not np.array_equal(
        latent_episode, replay["episode_id"]
    ) or not np.array_equal(latent_scenario, replay["scenario_id"].astype(str)) or not np.allclose(
        latent_time, replay["simulation_time"], atol=1e-6
    ):
        raise ValueError("Roadside latent rows do not align with Replay.")
    train_indices = np.flatnonzero(np.isin(replay["seed"], (7, 13, 21)))
    validation_indices = np.flatnonzero(replay["seed"] == 42)
    if len(train_indices) < training_config.batch_size or len(validation_indices) < training_config.batch_size:
        raise ValueError("Roadside Actor train/validation split is too small.")
    returns = discounted_episode_returns(
        replay["reward"], replay["continuation"], replay["episode_id"], discount=training_config.discount
    )
    support = _value_support(
        returns[train_indices], returns[validation_indices], margin=training_config.support_margin
    )
    mean, std = float(returns[train_indices].mean()), max(float(returns[train_indices].std()), 1e-6)
    advantages = ((returns - mean) / std).astype(np.float32)
    phase_ids = tuple(replay_manifest["phase_ids"])
    trainer = RoadsideActorCriticTrainer(
        RoadsideActorCriticConfig(
            latent_dimension=latent.shape[-1], action_dimension=replay["phase_action"].shape[-1]
        ),
        support,
        phase_ids=phase_ids,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    validation_groups = _fixed_groups(
        validation_indices,
        batch_size=training_config.batch_size,
        maximum_batches=training_config.validation_batches,
        seed=seed + 42,
    )

    def make_batch(indices: np.ndarray) -> RoadsideActorCriticBatch:
        return RoadsideActorCriticBatch(
            latent[indices],
            np.zeros((len(indices), 8), np.float32),
            replay["phase_action_mask"][indices],
            replay["phase_action"][indices],
            returns[indices],
            advantages[indices],
        )

    initial_validation = _evaluate(trainer, make_batch, validation_groups)
    best_score = float(initial_validation["raw_value_mae"])
    best_validation = dict(initial_validation)
    best_step = 0
    patience = 0
    history: list[dict[str, Any]] = []
    hard_errors = {
        "world_model_update_count": 0,
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "illegal_action_count": 0,
        "nan_inf_count": 0,
        "sumo_access_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": 0,
    }
    dependencies = {
        "roadside_world_model": str(latent_manifest["world_model_checkpoint_sha256"]),
        "roadside_replay": str(replay_manifest["replay_sha256"]),
        "roadside_latent": str(latent_manifest["latent_sha256"]),
        "posterior_action_semantics": "previous_phase_action_t_minus_1",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    stop_reason = "completed_requested_updates"
    for update in range(1, training_config.updates + 1):
        selected = rng.choice(train_indices, size=training_config.batch_size, replace=True)
        metrics = trainer.update(make_batch(selected))
        hard_errors["illegal_action_count"] += int(metrics["illegal_action_probability"] != 0.0)
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            hard_errors["nan_inf_count"] += 1
            stop_reason = "non_finite_training_metric"
            break
        row: dict[str, Any] = {
            "global_step": trainer.global_step,
            **{f"train_{key}": value for key, value in metrics.items()},
        }
        due = update == 1 or update % training_config.evaluation_interval == 0
        due = due or update == training_config.updates
        if due:
            validation = _evaluate(trainer, make_batch, validation_groups)
            row.update({f"validation_{key}": value for key, value in validation.items()})
            score = float(validation["raw_value_mae"])
            if score < best_score * 0.995:
                best_score = score
                best_validation = dict(validation)
                best_step = trainer.global_step
                patience = 0
                trainer.save_checkpoint(output_dir / "best_checkpoint", dependencies=dependencies)
            else:
                patience += 1
            if patience >= training_config.early_stop_patience:
                stop_reason = "validation_value_mae_patience_exhausted"
                history.append(row)
                break
        history.append(row)
    final_validation = _evaluate(trainer, make_batch, validation_groups)
    final_checkpoint = trainer.save_checkpoint(output_dir / "final_checkpoint", dependencies=dependencies)
    if not (output_dir / "best_checkpoint" / "manifest.json").is_file():
        best_step = trainer.global_step
        best_validation = dict(final_validation)
        trainer.save_checkpoint(output_dir / "best_checkpoint", dependencies=dependencies)
    restored = RoadsideActorCriticTrainer.restore(
        output_dir / "final_checkpoint", expected_support=support, expected_phase_ids=phase_ids
    )
    restored_validation = _evaluate(restored, make_batch, validation_groups)
    if restored.global_step != trainer.global_step or not _metrics_close(
        final_validation, restored_validation
    ):
        hard_errors["checkpoint_restore_mismatch_count"] += 1
    manifest = {
        "schema_version": "roadside_actor_full_offline_v2_causal",
        "stage": "roadside_actor_full_offline",
        "backend": jax.default_backend(),
        "training_config": asdict(training_config),
        "support": asdict(support),
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "best_step": best_step,
        "final_validation": final_validation,
        "final_step": trainer.global_step,
        "stop_reason": stop_reason,
        "stopped_early": stop_reason != "completed_requested_updates",
        "eligible_for_control_review": bool(
            best_validation["illegal_action_probability"] == 0.0
            and support.validation_clipping_ratio <= 0.05
            and all(value == 0 for value in hard_errors.values())
        ),
        "approved_for_control": False,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "dependencies": dependencies,
        "final_checkpoint": final_checkpoint,
        "runtime_seconds": time.monotonic() - start,
        "seed100_access_count": 0,
        "causal_source_latent": True,
        "current_action_in_source_latent_count": 0,
    }
    _write_history(output_dir / "training_history.csv", history)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _payload_path(
    manifest: Mapping[str, Any], key: str, parent: Path, default_name: str
) -> Path:
    value = manifest.get(key)
    candidates: list[Path] = []
    if value:
        path = Path(str(value))
        candidates.extend((path, Path.cwd() / path, parent / path.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _value_support(train: np.ndarray, validation: np.ndarray, *, margin: float) -> RoadsideValueSupport:
    transformed = np.sign(train) * np.log1p(np.abs(train))
    lower, upper = float(transformed.min() - margin), float(transformed.max() + margin)
    raw_lower = -math.expm1(abs(lower)) if lower < 0.0 else math.expm1(lower)
    raw_upper = -math.expm1(abs(upper)) if upper < 0.0 else math.expm1(upper)
    validation_clipping = float(np.mean((validation < raw_lower) | (validation > raw_upper)))
    return RoadsideValueSupport(
        lower,
        upper,
        source="train_seeds_7_13_21_discounted_episode_return",
        validation_clipping_ratio=validation_clipping,
    )


def _fixed_groups(
    indices: np.ndarray, *, batch_size: int, maximum_batches: int, seed: int
) -> tuple[np.ndarray, ...]:
    selected = np.random.default_rng(seed).permutation(indices)[: batch_size * maximum_batches]
    usable = len(selected) - len(selected) % batch_size
    return tuple(selected[offset : offset + batch_size] for offset in range(0, usable, batch_size))


def _evaluate(trainer: Any, make_batch: Any, groups: tuple[np.ndarray, ...]) -> dict[str, float]:
    rows = [trainer.evaluate(make_batch(group)) for group in groups]
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _metrics_close(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    return set(left) == set(right) and all(
        math.isclose(float(left[key]), float(right[key]), rel_tol=1e-7, abs_tol=1e-7)
        for key in left
    )


def _write_history(path: Path, rows: list[Mapping[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
