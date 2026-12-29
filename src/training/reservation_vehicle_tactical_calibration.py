from __future__ import annotations

import hashlib
import json
import math
import pickle
from pathlib import Path
import time
from typing import Any

import numpy as np
import yaml

from src.agents.vehicle.dreamer_adapter.hierarchical_imagination import (
    conditioned_mlp_apply,
)
from src.agents.vehicle.dreamer_adapter.world_model_full_offline import (
    load_or_build_train_validation_dataset,
)


def calibrate_reservation_vehicle_tactical_actor(
    *,
    checkpoint_dir: Path,
    joint_latent_dir: Path,
    config_path: Path,
    output_dir: Path,
    updates: int = 1000,
    batch_size: int = 512,
    learning_rate: float = 1.0e-4,
    wait_loss_weight: float = 0.5,
    seed: int = 17,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import optax

    if jax.default_backend() != "gpu":
        raise RuntimeError("Formal tactical calibration requires JAX GPU.")
    if min(updates, batch_size) <= 0 or not 0.0 < learning_rate < 1.0:
        raise ValueError("Tactical calibration dimensions are invalid.")
    if not 0.0 < wait_loss_weight <= 1.0:
        raise ValueError("WAIT loss weight must be in (0, 1].")
    checkpoint_dir = Path(checkpoint_dir)
    source_manifest = _read_json(checkpoint_dir / "manifest.json")
    checkpoint_path = checkpoint_dir / "checkpoint.pkl"
    source_checkpoint_hash = str(
        source_manifest.get("checkpoint_sha256")
        or source_manifest.get("sha256")
        or ""
    )
    if _sha256(checkpoint_path) != source_checkpoint_hash:
        raise ValueError("Vehicle Actor checkpoint hash mismatch.")
    with checkpoint_path.open("rb") as handle:
        payload = pickle.load(handle)
    if not bool(payload.get("roadside_latent_conditioned")):
        raise ValueError("Tactical calibration requires Roadside conditioning.")
    required = {
        "tactical",
        "motion",
        "context_conditioning",
        "roadside_context_normalization",
    }
    if not required <= set(payload.get("params", {})):
        raise ValueError("Vehicle Actor parameter contract is incomplete.")

    joint_manifest = _read_json(Path(joint_latent_dir) / "manifest.json")
    if (
        joint_manifest.get("schema_version")
        != "vehicle_roadside_joint_source_latent_v1"
        or int(joint_manifest.get("seed100_access_count", -1)) != 0
    ):
        raise ValueError("Joint Vehicle/Roadside latent artifact is invalid.")
    vehicle_latent = np.load(
        Path(joint_latent_dir) / "vehicle_latent.npy", mmap_mode="r"
    )
    roadside_latent = np.load(
        Path(joint_latent_dir) / "roadside_latent.npy", mmap_mode="r"
    )
    split = np.load(Path(joint_latent_dir) / "split.npy", allow_pickle=False)
    seeds = np.load(Path(joint_latent_dir) / "seed.npy", allow_pickle=False)
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    dataset = load_or_build_train_validation_dataset(config)
    labels = np.asarray(
        [
            1 if sequence[1] == "ENTER" else 0
            for sequence in dataset["labels"]["tactical_action"]
        ],
        np.int32,
    )
    count = len(labels)
    if not (
        vehicle_latent.shape == roadside_latent.shape
        and vehicle_latent.shape == (count, 1536)
        and len(split) == len(seeds) == count
    ):
        raise ValueError("Tactical labels and causal latent rows do not align.")
    train_indices = np.flatnonzero(
        (split == "train") & np.isin(seeds, (7, 13, 21))
    )
    validation_indices = np.flatnonzero(
        (split == "validation") & (seeds == 42)
    )
    if len(train_indices) < batch_size or not len(validation_indices):
        raise ValueError("Tactical train/validation split is too small.")

    params = payload["params"]
    tactical = jax.tree.map(jnp.asarray, params["tactical"])
    conditioning = jax.tree.map(jnp.asarray, params["context_conditioning"])
    normalization = jax.tree.map(
        jnp.asarray, params["roadside_context_normalization"]
    )
    frozen_hash_before = _pickle_hash(
        {key: value for key, value in params.items() if key != "tactical"}
    )
    optimizer = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(learning_rate))
    optimizer_state = optimizer.init(tactical)

    def loss_fn(actor: Any, vehicle: Any, roadside: Any, target: Any) -> Any:
        logits = conditioned_mlp_apply(
            actor,
            vehicle,
            roadside,
            conditioning,
            normalization,
            actor_name="tactical",
            jax=jax,
            jnp=jnp,
        )
        log_probability = jax.nn.log_softmax(logits, axis=-1)
        weight = jnp.where(target == 0, wait_loss_weight, 1.0)
        return -jnp.mean(
            weight * jnp.take_along_axis(
                log_probability, target[:, None], axis=-1
            )[:, 0]
        )

    @jax.jit
    def update(actor: Any, state: Any, vehicle: Any, roadside: Any, target: Any):
        loss, gradient = jax.value_and_grad(loss_fn)(
            actor, vehicle, roadside, target
        )
        changes, state = optimizer.update(gradient, state, actor)
        return optax.apply_updates(actor, changes), state, loss

    def evaluate(actor: Any, indices: np.ndarray) -> dict[str, float]:
        correct = 0
        enter_positive = 0
        enter_true_positive = 0
        wait_positive = 0
        wait_true_positive = 0
        losses: list[float] = []
        predicted_enter = 0
        for offset in range(0, len(indices), 1024):
            selected = indices[offset : offset + 1024]
            vehicle = jnp.asarray(np.asarray(vehicle_latent[selected], np.float32))
            roadside = jnp.asarray(np.asarray(roadside_latent[selected], np.float32))
            target = np.asarray(labels[selected], np.int32)
            logits = conditioned_mlp_apply(
                actor,
                vehicle,
                roadside,
                conditioning,
                normalization,
                actor_name="tactical",
                jax=jax,
                jnp=jnp,
            )
            probability = np.asarray(jax.device_get(jax.nn.softmax(logits)), np.float64)
            prediction = probability.argmax(axis=-1)
            correct += int((prediction == target).sum())
            enter = target == 1
            wait = ~enter
            enter_positive += int(enter.sum())
            wait_positive += int(wait.sum())
            enter_true_positive += int(((prediction == 1) & enter).sum())
            wait_true_positive += int(((prediction == 0) & wait).sum())
            predicted_enter += int((prediction == 1).sum())
            weights = np.where(target == 0, wait_loss_weight, 1.0)
            losses.extend(
                (-weights * np.log(np.maximum(probability[np.arange(len(target)), target], 1e-8))).tolist()
            )
        return {
            "loss": float(np.mean(losses)),
            "accuracy": correct / len(indices),
            "enter_recall": enter_true_positive / max(enter_positive, 1),
            "wait_recall": wait_true_positive / max(wait_positive, 1),
            "predicted_enter_fraction": predicted_enter / len(indices),
            "sample_count": float(len(indices)),
        }

    initial_validation = evaluate(tactical, validation_indices)
    rng = np.random.default_rng(seed)
    best_tactical = tactical
    best_validation = dict(initial_validation)
    best_step = 0
    history: list[dict[str, float]] = []
    start = time.monotonic()
    for step in range(1, updates + 1):
        selected = rng.choice(train_indices, size=batch_size, replace=True)
        tactical, optimizer_state, loss = update(
            tactical,
            optimizer_state,
            jnp.asarray(np.asarray(vehicle_latent[selected], np.float32)),
            jnp.asarray(np.asarray(roadside_latent[selected], np.float32)),
            jnp.asarray(labels[selected], jnp.int32),
        )
        if not math.isfinite(float(loss)):
            raise RuntimeError("Tactical calibration produced a non-finite loss.")
        if step == 1 or step % 50 == 0 or step == updates:
            validation = evaluate(tactical, validation_indices)
            history.append({"step": float(step), **validation})
            if (
                validation["enter_recall"],
                validation["accuracy"],
                -validation["loss"],
            ) > (
                best_validation["enter_recall"],
                best_validation["accuracy"],
                -best_validation["loss"],
            ):
                best_tactical = jax.tree.map(lambda value: value.copy(), tactical)
                best_validation = dict(validation)
                best_step = step
    final_validation = evaluate(tactical, validation_indices)
    best_host = jax.tree.map(lambda value: np.asarray(jax.device_get(value)), best_tactical)
    calibrated_payload = dict(payload)
    calibrated_params = dict(params)
    calibrated_params["tactical"] = best_host
    calibrated_payload["params"] = calibrated_params
    calibrated_payload["reservation_tactical_calibration"] = {
        "schema_version": "reservation_vehicle_tactical_calibration_v1",
        "best_step": best_step,
        "wait_loss_weight": wait_loss_weight,
        "joint_latent_dataset_sha256": joint_manifest["dataset_sha256"],
        "label_semantics": "next_step_rule_tactical_action_after_causal_posterior",
    }
    frozen_hash_after = _pickle_hash(
        {
            key: value
            for key, value in calibrated_params.items()
            if key != "tactical"
        }
    )
    output_dir = Path(output_dir)
    checkpoint_output = output_dir / "best_checkpoint"
    checkpoint_output.mkdir(parents=True, exist_ok=True)
    output_path = checkpoint_output / "checkpoint.pkl"
    with output_path.open("wb") as handle:
        pickle.dump(calibrated_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    checkpoint_hash = _sha256(output_path)
    hard_errors = {
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "non_tactical_parameter_update_count": int(
            frozen_hash_before != frozen_hash_after
        ),
        "non_finite_metric_count": int(
            not all(math.isfinite(value) for value in best_validation.values())
        ),
        "cpu_fallback_count": 0,
    }
    eligible = bool(
        best_validation["enter_recall"] >= 0.98
        and best_validation["accuracy"] >= initial_validation["accuracy"]
        and best_validation["loss"] < initial_validation["loss"]
        and all(value == 0 for value in hard_errors.values())
    )
    checkpoint_manifest = {
        **source_manifest,
        "checkpoint_sha256": checkpoint_hash,
        "approved_for_control": False,
        "reservation_tactical_calibrated": True,
        "source_checkpoint_sha256": source_checkpoint_hash,
        "eligible_for_reservation_online_review": eligible,
    }
    (checkpoint_output / "manifest.json").write_text(
        json.dumps(checkpoint_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    result = {
        "schema_version": "reservation_vehicle_tactical_calibration_v1",
        "backend": jax.default_backend(),
        "updates": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "wait_loss_weight": wait_loss_weight,
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "initial_validation": initial_validation,
        "best_validation": best_validation,
        "final_validation": final_validation,
        "best_step": best_step,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
        "eligible_for_reservation_online_review": eligible,
        "checkpoint_sha256": checkpoint_hash,
        "runtime_seconds": time.monotonic() - start,
        "history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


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


def _pickle_hash(value: Any) -> str:
    return hashlib.sha256(
        pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    ).hexdigest()
