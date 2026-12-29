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


CHECKPOINT_SCHEMA = "vehicle_roadside_context_encoder_v1"


@dataclass(frozen=True)
class ContextEncoderTrainingConfig:
    updates: int = 1000
    batch_size: int = 128
    evaluation_interval: int = 25
    validation_sample_count: int = 1024
    early_stop_patience: int = 12
    learning_rate: float = 1.0e-4
    context_dimension: int = 128
    hidden_dimension: int = 256
    traffic_loss_scale: float = 0.25

    def __post_init__(self) -> None:
        dimensions = (
            self.updates,
            self.batch_size,
            self.evaluation_interval,
            self.validation_sample_count,
            self.early_stop_patience,
            self.context_dimension,
            self.hidden_dimension,
        )
        if min(dimensions) <= 0 or self.learning_rate <= 0.0 or self.traffic_loss_scale < 0.0:
            raise ValueError("Context encoder training configuration is invalid.")


def train_context_encoder(
    *,
    dataset_dir: Path,
    output_dir: Path,
    config: ContextEncoderTrainingConfig = ContextEncoderTrainingConfig(),
    seed: int = 7,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import optax

    if jax.default_backend() != "gpu":
        raise RuntimeError("Formal Roadside context encoder training requires JAX GPU.")
    dataset_dir = Path(dataset_dir)
    source_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("schema_version") != "vehicle_roadside_joint_source_latent_v1":
        raise ValueError("Unsupported joint latent dataset schema.")
    if int(source_manifest.get("seed100_access_count", -1)) != 0:
        raise RuntimeError("seed100 entered context encoder training.")
    arrays = {
        name: np.load(dataset_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in (
            "roadside_latent",
            "current_phase_target",
            "candidate_phase_target",
            "traffic_risk_target",
            "traffic_risk_target_mask",
            "seed",
        )
    }
    train_indices = np.flatnonzero(np.isin(arrays["seed"], (7, 13, 21)))
    validation_indices = np.flatnonzero(arrays["seed"] == 42)
    if len(train_indices) < config.batch_size or len(validation_indices) < config.batch_size:
        raise ValueError("Context encoder train/validation split is too small.")
    latent_mean = np.asarray(arrays["roadside_latent"][train_indices].mean(0), np.float32)
    latent_std = np.maximum(
        np.asarray(arrays["roadside_latent"][train_indices].std(0), np.float32), 1.0e-3
    )
    traffic_mean, traffic_std = _masked_statistics(
        arrays["traffic_risk_target"], arrays["traffic_risk_target_mask"], train_indices
    )

    rng = np.random.default_rng(seed)
    validation_selected = np.random.default_rng(seed + 42).permutation(validation_indices)[
        : min(config.validation_sample_count, len(validation_indices))
    ]
    key = jax.random.PRNGKey(seed)
    params = _init_params(
        key,
        latent_dimension=int(arrays["roadside_latent"].shape[-1]),
        hidden_dimension=config.hidden_dimension,
        context_dimension=config.context_dimension,
        phase_dimension=int(arrays["current_phase_target"].shape[-1]),
        traffic_dimension=int(arrays["traffic_risk_target"].shape[-1]),
        jax=jax,
        jnp=jnp,
    )
    optimizer = optax.chain(optax.clip_by_global_norm(100.0), optax.adam(config.learning_rate))
    optimizer_state = optimizer.init(params)

    def loss_fn(current: Any, batch: Mapping[str, Any]) -> tuple[Any, Mapping[str, Any]]:
        output = context_encoder_outputs(current, batch["latent"], jax=jax, jnp=jnp)
        phase_log_probability = jax.nn.log_softmax(output["phase_logits"], axis=-1)
        phase_loss = -(phase_log_probability * batch["phase"]).sum(-1).mean()
        candidate_element_loss = optax.sigmoid_binary_cross_entropy(
            output["candidate_logits"], batch["candidate"]
        )
        candidate_positive = batch["candidate"] >= 0.5
        candidate_negative = ~candidate_positive
        candidate_positive_loss = (
            candidate_element_loss * candidate_positive
        ).sum() / jnp.maximum(candidate_positive.sum(), 1)
        candidate_negative_loss = (
            candidate_element_loss * candidate_negative
        ).sum() / jnp.maximum(candidate_negative.sum(), 1)
        candidate_loss = 0.5 * (candidate_positive_loss + candidate_negative_loss)
        traffic_error = jnp.square(output["traffic"] - batch["traffic"]) * batch["traffic_mask"]
        traffic_loss = traffic_error.sum() / jnp.maximum(batch["traffic_mask"].sum(), 1.0)
        total = phase_loss + candidate_loss + config.traffic_loss_scale * traffic_loss
        phase_accuracy = (
            jnp.argmax(output["phase_logits"], -1) == jnp.argmax(batch["phase"], -1)
        ).mean()
        candidate_prediction = jax.nn.sigmoid(output["candidate_logits"]) >= 0.5
        candidate_target = batch["candidate"] >= 0.5
        positive_recall = (candidate_prediction & candidate_target).sum() / jnp.maximum(
            candidate_target.sum(), 1
        )
        negative_recall = ((~candidate_prediction) & (~candidate_target)).sum() / jnp.maximum(
            (~candidate_target).sum(), 1
        )
        return total, {
            "total_loss": total,
            "phase_cross_entropy": phase_loss,
            "candidate_binary_cross_entropy": candidate_loss,
            "traffic_normalized_mse": traffic_loss,
            "phase_accuracy": phase_accuracy,
            "candidate_balanced_accuracy": 0.5 * (positive_recall + negative_recall),
            "context_rms": jnp.sqrt(jnp.mean(jnp.square(output["context"]))),
        }

    @jax.jit
    def update(current: Any, state: Any, batch: Mapping[str, Any]):
        (loss, metrics), gradients = jax.value_and_grad(loss_fn, has_aux=True)(current, batch)
        updates, state = optimizer.update(gradients, state, current)
        current = optax.apply_updates(current, updates)
        return current, state, metrics | {"gradient_norm": optax.global_norm(gradients), "loss": loss}

    @jax.jit
    def evaluate(current: Any, batch: Mapping[str, Any]):
        return loss_fn(current, batch)[1]

    def make_batch(indices: np.ndarray) -> dict[str, Any]:
        return {
            "latent": jnp.asarray(
                (np.asarray(arrays["roadside_latent"][indices]) - latent_mean) / latent_std,
                jnp.float32,
            ),
            "phase": jnp.asarray(arrays["current_phase_target"][indices], jnp.float32),
            "candidate": jnp.asarray(arrays["candidate_phase_target"][indices], jnp.float32),
            "traffic": jnp.asarray(
                (np.asarray(arrays["traffic_risk_target"][indices]) - traffic_mean) / traffic_std,
                jnp.float32,
            ),
            "traffic_mask": jnp.asarray(arrays["traffic_risk_target_mask"][indices], jnp.float32),
        }

    def eval_host(current: Any) -> dict[str, float]:
        host = jax.device_get(evaluate(current, make_batch(validation_selected)))
        return {key: float(np.asarray(value)) for key, value in host.items()}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_validation = eval_host(params)
    best_validation = dict(initial_validation)
    best_loss = float(initial_validation["total_loss"])
    best_step = 0
    best_payload: tuple[Any, Any] | None = None
    patience = 0
    history: list[dict[str, float | int]] = []
    start = time.monotonic()
    stop_reason = "completed_requested_updates"
    hard_errors = {
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "world_model_update_count": 0,
        "nan_inf_count": 0,
        "cpu_fallback_count": 0,
    }
    for step in range(1, config.updates + 1):
        selected = rng.choice(train_indices, size=config.batch_size, replace=True)
        params, optimizer_state, metrics = update(params, optimizer_state, make_batch(selected))
        host = {key: float(np.asarray(value)) for key, value in jax.device_get(metrics).items()}
        if not all(math.isfinite(value) for value in host.values()):
            hard_errors["nan_inf_count"] += 1
            stop_reason = "non_finite_training_metric"
            break
        if step == 1 or step % config.evaluation_interval == 0 or step == config.updates:
            validation = eval_host(params)
            row = {"step": step, **{f"train_{k}": v for k, v in host.items()}, **{f"validation_{k}": v for k, v in validation.items()}}
            history.append(row)
            if validation["total_loss"] < best_loss * 0.995:
                best_loss = validation["total_loss"]
                best_validation = validation
                best_step = step
                best_payload = (jax.device_get(params), jax.device_get(optimizer_state))
                patience = 0
            else:
                patience += 1
            if patience >= config.early_stop_patience:
                stop_reason = "validation_total_loss_patience_exhausted"
                break
    if best_payload is None:
        best_step = step
        best_validation = eval_host(params)
        best_payload = (jax.device_get(params), jax.device_get(optimizer_state))
    checkpoint_dir = output_dir / "best_checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "params": best_payload[0],
        "optimizer_state": best_payload[1],
        "global_step": best_step,
        "config": asdict(config),
        "latent_mean": latent_mean,
        "latent_std": latent_std,
        "traffic_mean": traffic_mean,
        "traffic_std": traffic_std,
        "dataset_sha256": source_manifest["dataset_sha256"],
    }
    checkpoint_path = checkpoint_dir / "checkpoint.pkl"
    with checkpoint_path.open("wb") as handle:
        pickle.dump(payload, handle)
    checkpoint_manifest = {
        "schema_version": CHECKPOINT_SCHEMA,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "global_step": best_step,
        "contains_optimizer_state": True,
        "dataset_sha256": source_manifest["dataset_sha256"],
        "roadside_latent_conditioned": True,
        "context_dimension": config.context_dimension,
    }
    (checkpoint_dir / "manifest.json").write_text(
        json.dumps(checkpoint_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    relative_improvement = (
        initial_validation["total_loss"] - best_validation["total_loss"]
    ) / max(abs(initial_validation["total_loss"]), 1e-8)
    eligible = bool(
        relative_improvement >= 0.10
        and best_validation["phase_accuracy"] >= 0.90
        and best_validation["candidate_balanced_accuracy"] >= 0.75
        and all(value == 0 for value in hard_errors.values())
    )
    manifest = {
        "schema_version": "vehicle_roadside_context_training_v1",
        "backend": jax.default_backend(),
        "training_config": asdict(config),
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "best_step": best_step,
        "relative_validation_improvement": relative_improvement,
        "stop_reason": stop_reason,
        "stopped_early": stop_reason != "completed_requested_updates",
        "eligible_for_vehicle_film": eligible,
        "roadside_latent_conditioned": True,
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "seed100_access_count": 0,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "dataset_sha256": source_manifest["dataset_sha256"],
        "checkpoint": checkpoint_manifest,
        "runtime_seconds": time.monotonic() - start,
        "history": history,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def context_encoder_outputs(
    params: Mapping[str, Any], latent: Any, *, jax: Any, jnp: Any
) -> dict[str, Any]:
    hidden = jax.nn.silu(latent @ params["encoder"][0]["w"] + params["encoder"][0]["b"])
    context = jax.nn.silu(hidden @ params["encoder"][1]["w"] + params["encoder"][1]["b"])
    return {
        "context": context,
        "phase_logits": context @ params["phase_head"]["w"] + params["phase_head"]["b"],
        "candidate_logits": context @ params["candidate_head"]["w"] + params["candidate_head"]["b"],
        "traffic": context @ params["traffic_head"]["w"] + params["traffic_head"]["b"],
    }


def _init_params(
    key: Any,
    *,
    latent_dimension: int,
    hidden_dimension: int,
    context_dimension: int,
    phase_dimension: int,
    traffic_dimension: int,
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    keys = jax.random.split(key, 5)

    def layer(layer_key: Any, input_dimension: int, output_dimension: int, scale: float = 1.0):
        return {
            "w": jax.random.normal(
                layer_key, (input_dimension, output_dimension), dtype=jnp.float32
            )
            * math.sqrt(2.0 / input_dimension)
            * scale,
            "b": jnp.zeros((output_dimension,), jnp.float32),
        }

    return {
        "encoder": [
            layer(keys[0], latent_dimension, hidden_dimension),
            layer(keys[1], hidden_dimension, context_dimension),
        ],
        "phase_head": layer(keys[2], context_dimension, phase_dimension, 0.01),
        "candidate_head": layer(keys[3], context_dimension, phase_dimension, 0.01),
        "traffic_head": layer(keys[4], context_dimension, traffic_dimension, 0.01),
    }


def _masked_statistics(
    values: np.ndarray, mask: np.ndarray, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    selected_values = np.asarray(values[indices], np.float64)
    selected_mask = np.asarray(mask[indices], np.float64)
    count = np.maximum(selected_mask.sum(0), 1.0)
    mean = (selected_values * selected_mask).sum(0) / count
    variance = (np.square(selected_values - mean) * selected_mask).sum(0) / count
    return np.asarray(mean, np.float32), np.maximum(np.sqrt(variance), 1.0e-3).astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
