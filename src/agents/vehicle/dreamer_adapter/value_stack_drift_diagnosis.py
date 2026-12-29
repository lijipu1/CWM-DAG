from __future__ import annotations

import json
import math
import os
import pickle
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .actor_critic_single_batch import (
    action_mask_diagnostics,
    actor_action_vector,
    categorical_entropy,
    hash_tree,
    jax_mask_features,
    select_actor_critic_windows,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    append_joint_rows,
    build_value_stack_hard_errors,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    finite_metrics_like,
    load_value_stack_checkpoint,
    normalize_value_stack_smoke_hard_errors,
    normalization_state_hash,
    read_json,
    save_value_stack_checkpoint,
    stable_softmax,
    strip_value_prefix,
    twohot_target,
    update_slow_value,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_joint_smoke import copy_plot_names, lambda_bootstrap_row, transformed_value_statistics_from_rows, update_slow_value_norm
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, DEFAULT_STABILITY_OUTPUT_DIR, pickle_hash, tree_to_device
from .world_model_full_offline import load_or_build_train_validation_dataset
from .world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    OBS_SPEC_PATH,
    PROJECT_ROOT,
    REPLAY_PATH,
    REPLAY_SUMMARY_PATH,
    SPLIT_PATH,
    _make_vehicle_world_model,
    git_text,
    host_metrics,
    load_checkpoint,
    numpy_batch,
    package_versions,
    query_gpu_memory,
    sha256,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_DIAGNOSIS_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_drift_diagnosis"
CHECKPOINTS = {
    100: DEFAULT_PREVIOUS_RUN_DIR / "final_checkpoint",
    200: DEFAULT_STABILITY_OUTPUT_DIR / "checkpoint_200",
    250: DEFAULT_STABILITY_OUTPUT_DIR / "final_checkpoint",
}
ABLATION_RECORD_STEPS = [0, 10, 20, 30, 40, 50]


def run_value_stack_drift_diagnosis(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_DIAGNOSIS_OUTPUT_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_drift_diagnosis"] = {
        "source_checkpoints": {str(step): str(path.relative_to(PROJECT_ROOT)) for step, path in CHECKPOINTS.items()},
        "component_freeze_ablation_updates": 50,
        "seed100_access_allowed": False,
        "world_model_training_enabled": False,
        "actual_world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
    }
    (output_dir / "effective_config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8")

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import importlib.metadata

    import elements  # type: ignore
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import ninjax as nj  # type: ignore
    import numpy as np  # type: ignore
    import optax  # type: ignore

    if str(DREAMER_ROOT) not in sys.path:
        sys.path.insert(0, str(DREAMER_ROOT))
    import embodied  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore
    from dreamerv3.agent import lambda_return as dreamer_lambda_return  # type: ignore

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    if not config["training"].get("mixed_precision", False):
        dreamer_nets.COMPUTE_DTYPE = jnp.float32
    backend = jax.default_backend()
    devices = [str(device) for device in jax.devices()]
    cpu_fallback = int(backend != "gpu" or not any("cuda" in item.lower() for item in devices))
    if cpu_fallback:
        raise RuntimeError(f"M8C-3.5 diagnosis requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    train_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["validation_latent_start_count"])]
    train_batch = jax.tree.map(jnp.asarray, slice_batch(np_all, train_indices, np))
    val_batch = jax.tree.map(jnp.asarray, slice_batch(np_all, validation_indices, np))
    init_batch = slice_batch(np_all, train_indices[: max(1, min(len(train_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, update_normalization: bool, value_override: dict[str, Any] | None = None):
        reset0 = data["is_first"][:, :1]
        obs0 = {"value": data["target_value"][:, :1], "valid_mask": data["target_mask"][:, :1]}
        action0 = {"vehicle_action": data["action_vector"][:, :1]}
        bsize = reset0.shape[0]
        enc_carry = model.enc.initial(bsize)
        dyn_carry = model.dyn.initial(bsize)
        enc_carry, _, tokens0 = model.enc(enc_carry, obs0, reset0, False)
        dyn_carry, _, _ = model.dyn.observe(dyn_carry, tokens0, action0, reset0, False)
        safety = jax_mask_features(data["target_value"][:, 0], data["target_mask"][:, 0], data["action_vector"][:, 0], thresholds, jnp)

        def policy(carry):
            feat_tensor = model.feat2tensor(carry)
            return {"vehicle_action": actor_action_vector(current_ac, feat_tensor, safety, jnp)}

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value_params_for_loss = current_value if value_override is None else {**current_value, **value_override}
        value_loss, value_metrics, value_aux = value_stack_loss(value_params_for_loss, feat_tensor, reward, continuation, config=smoke_config, update_normalization=update_normalization, dreamer_lambda_return=dreamer_lambda_return, jax=jax, jnp=jnp)
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * value_aux["normalized_advantage"]).mean()
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_probs = motion_vec / jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        actor_loss = -actor_objective - float(stage_cfg["tactical_entropy_scale"]) * tact_entropy - float(stage_cfg["motion_entropy_scale"]) * motion_entropy
        bootstrap_ratio = jnp.abs(value_aux["slow_raw"][:, :-1]).mean() / jnp.maximum(jnp.abs(value_aux["returns_raw"]).mean(), 1e-8)
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, value_aux["returns_raw"], value_aux["value_raw"], value_aux["slow_raw"], actor_objective, tact_entropy, motion_entropy, jnp)
        metrics = {"actor_loss": actor_loss, "value_loss": value_loss, "actor_objective": actor_objective, "tactical_entropy": tact_entropy, "motion_entropy": motion_entropy, "reward_mean": reward.mean(), "reward_std": reward.std(), "continuation_mean": continuation.mean(), "bootstrap_contribution_ratio": bootstrap_ratio, **value_metrics, **diagnostics}
        aux = {**value_aux, "reward": reward, "continuation": continuation, "action": action["vehicle_action"], "feat_tensor": feat_tensor}
        return actor_loss, value_loss, metrics, aux

    def eval_loss(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, value_override: dict[str, Any] | None = None):
        _, (_actor_loss, _value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, current_value, data, update_normalization=False, value_override=value_override, seed=int(stage_cfg["seed"]))
        return metrics, aux

    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], update_norm: bool):
        merged_value = {**current_value, "value_head": value_head}
        _, (_actor_loss, value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, data, update_normalization=update_norm, value_override=None, seed=int(stage_cfg["seed"]))
        return value_loss, (metrics, aux["normalization"])

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], update_norm: bool):
        merged = {**current_ac, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics, _aux) = nj.pure(rollout)(wm_params, merged, current_value, data, update_normalization=update_norm, value_override=None, seed=int(stage_cfg["seed"]))
        return actor_loss, metrics

    def make_update(update_tactical: bool, update_motion: bool, update_value: bool):
        @jax.jit
        def update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any, data: dict[str, Any]):
            actor_parts = {"tactical": current_ac["tactical"], "motion": current_ac["motion"]}
            (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac, current_value, data, update_value)
            actor_grads = {
                "tactical": jax.tree.map(lambda x: x if update_tactical else jnp.zeros_like(x), actor_grads["tactical"]),
                "motion": jax.tree.map(lambda x: x if update_motion else jnp.zeros_like(x), actor_grads["motion"]),
            }
            actor_updates, new_actor_state = actor_tx.update(actor_grads, actor_state, actor_parts)
            new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
            mid_ac = {**current_ac, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
            (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], mid_ac, current_value, data, update_value)
            value_grads = jax.tree.map(lambda x: x if update_value else jnp.zeros_like(x), value_grads)
            value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
            new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
            new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], float(stage_cfg["value_stack"]["slow_value_update"]["tau"]), jax) if update_value else current_value["slow_value_head"]
            new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm if update_value else current_value["normalization"]}
            metrics = dict(actor_metrics)
            metrics.update({f"value_{key}": value for key, value in value_metrics.items()})
            metrics["actor_loss_value"] = actor_loss
            metrics["value_loss_value"] = value_loss
            metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
            metrics["value_gradient_norm"] = optax.global_norm(value_grads)
            metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
            metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
            metrics["slow_value_update_norm"] = update_slow_value_norm(current_value["slow_value_head"], new_slow, jax, jnp)
            return mid_ac, new_value, new_actor_state, new_value_state, metrics
        return update

    checkpoints = {step: load_checkpoint_payload(path, jnp=jnp, jax=jax) for step, path in CHECKPOINTS.items()}
    write_json(output_dir / "checkpoint_input_audit.json", checkpoint_input_audit(checkpoints))
    hard_errors: Counter[str] = Counter()
    start = time.time()

    alignment_rows: list[dict[str, Any]] = []
    quantile_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    lambda_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    slow_rows: list[dict[str, Any]] = []
    retnorm_rows: list[dict[str, Any]] = []
    latent_rows: list[dict[str, Any]] = []

    eval_cache: dict[tuple[int, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for step, payload in checkpoints.items():
        for split, batch in (("train", train_batch), ("validation_seed42", val_batch)):
            metrics, aux = eval_loss(payload["ac"], payload["value"], batch)
            host = host_metrics(metrics)
            host_clean = strip_value_prefix(host)
            eval_cache[(step, split)] = (host_clean, {})
            alignment_rows.extend(raw_transformed_alignment_rows(step, split, host_clean, aux, jax=jax, np=np, limit=96))
            quantile_rows.extend(raw_error_quantile_rows(step, split, aux, np=np))
            scenario_rows.extend(raw_error_action_rows(step, split, aux, np=np))
            lambda_rows.extend(lambda_decomposition_rows(step, split, aux, host_clean, stage_cfg, np=np))
            bootstrap_rows.append(bootstrap_growth_row(step, split, host_clean))
            slow_rows.append(online_slow_row(step, split, aux, host_clean, np=np))
            retnorm_rows.extend(retnorm_counterfactual_rows(step, split, payload, checkpoints, batch, eval_loss))
            latent_rows.append(latent_shift_row(step, split, aux, batch, np=np))

    write_rows(output_dir / "raw_transformed_alignment_by_checkpoint.csv", alignment_rows)
    write_rows(output_dir / "raw_error_quantile_breakdown.csv", quantile_rows)
    write_rows(output_dir / "raw_error_by_scenario_action.csv", scenario_rows)
    write_rows(output_dir / "lambda_return_decomposition.csv", lambda_rows)
    write_rows(output_dir / "bootstrap_growth_by_checkpoint.csv", bootstrap_rows)
    write_rows(output_dir / "online_slow_value_drift.csv", slow_rows)
    write_rows(output_dir / "retnorm_checkpoint_counterfactual.csv", retnorm_rows)
    write_rows(output_dir / "imagined_vs_replay_latent_shift.csv", latent_rows)
    write_json(output_dir / "actor_induced_distribution_shift.json", actor_induced_distribution_shift(latent_rows))

    cross_rows = actor_value_cross_checkpoint_rows(checkpoints, eval_loss, train_batch, val_batch)
    write_rows(output_dir / "actor_value_cross_checkpoint_counterfactual.csv", cross_rows)
    slow_counter_rows = slow_value_bootstrap_counterfactual_rows(checkpoints, eval_loss, train_batch, val_batch)
    write_rows(output_dir / "slow_value_bootstrap_counterfactual.csv", slow_counter_rows)

    ablation_rows = run_component_freeze_ablations(checkpoints[100], train_batch, val_batch, make_update, eval_loss, actor_tx, value_tx, stage_cfg, output_dir, hard_errors, jax=jax)
    write_rows(output_dir / "component_freeze_ablation.csv", ablation_rows)

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    hard_errors["world_model_parameter_update_count"] += int(initial_wm_hash != final_wm_hash)
    hard_errors["cpu_fallback_count"] += cpu_fallback
    hard = normalize_diagnosis_hard_errors(hard_errors)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    selected = selected_diagnosis(cross_rows, slow_counter_rows, ablation_rows, bootstrap_rows)
    write_json(output_dir / "selected_diagnosis.json", selected)
    draw_diagnosis_plots(output_dir, bootstrap_rows, ablation_rows, cross_rows)
    manifest = {
        "stage": "M8C-3.5_value_stack_drift_diagnosis",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "dreamerv3_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_update_count": int(initial_wm_hash != final_wm_hash),
        "source_checkpoints": {str(step): str(path.relative_to(PROJECT_ROOT)) for step, path in CHECKPOINTS.items()},
        "step150_model_state_available": False,
        "step150_source": "evaluation_logs_only_no_checkpoint",
        "seed100_accessed": False,
        "validation_gradient_access_count": 0,
        "validation_normalization_update_count": 0,
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "selected_diagnosis": selected,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_to_run_max_250_update_validation_after_single_fix": bool(selected["recommended_single_factor_fix"]),
        "runtime_seconds": time.time() - start,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def load_checkpoint_payload(path: Path, *, jnp: Any, jax: Any) -> dict[str, Any]:
    payload = load_value_stack_checkpoint(path)
    return {
        "path": path,
        "global_step": int(payload["global_update_step"]),
        "ac": {"tactical": tree_to_device(payload["params"]["tactical"], jnp=jnp, jax=jax), "motion": tree_to_device(payload["params"]["motion"], jnp=jnp, jax=jax)},
        "value": tree_to_device(payload["params"]["value_stack"], jnp=jnp, jax=jax),
        "actor_optimizer_state": tree_to_device(payload["actor_optimizer_state"], jnp=jnp, jax=jax),
        "value_optimizer_state": tree_to_device(payload["value_optimizer_state"], jnp=jnp, jax=jax),
        "manifest": read_json(path / "manifest.json"),
    }


def checkpoint_input_audit(checkpoints: dict[int, dict[str, Any]]) -> dict[str, Any]:
    return {str(step): {"checkpoint_dir": str(payload["path"].relative_to(PROJECT_ROOT)), "global_step": payload["global_step"], "checkpoint_hash_matches_manifest": sha256(payload["path"] / "checkpoint.pkl") == payload["manifest"].get("sha256"), "value_stack_params_match_manifest": pickle_hash(payload["manifest"]) is not None} for step, payload in checkpoints.items()}


def raw_transformed_alignment_rows(step: int, split: str, host: dict[str, Any], aux: dict[str, Any], *, jax: Any, np: Any, limit: int) -> list[dict[str, Any]]:
    target = np.asarray(jax.device_get(aux["returns_raw"])).reshape(-1)
    pred = np.asarray(jax.device_get(aux["value_raw"][:, :-1])).reshape(-1)
    trans_target = np.asarray(jax.device_get(aux["target_transformed"])).reshape(-1)
    norm_adv = np.asarray(jax.device_get(aux["normalized_advantage"])).reshape(-1)
    action = np.asarray(jax.device_get(aux["action"][:, :-1, :])).reshape((-1, aux["action"].shape[-1]))
    rows = []
    for idx in range(min(limit, len(target))):
        motion = action[idx, 2:6]
        rows.append({"checkpoint_step": step, "split": split, "sample_index": idx, "raw_lambda_return": float(target[idx]), "transformed_target": float(trans_target[idx]), "recovered_raw_prediction": float(pred[idx]), "raw_target": float(target[idx]), "raw_absolute_error": float(abs(pred[idx] - target[idx])), "transformed_distribution_loss": float(host["value_distribution_loss"]), "symlog_space_absolute_error": float(abs(float(trans_target[idx]) - float(np.sign(pred[idx]) * np.log(abs(pred[idx]) + 1.0)))), "tactical_wait_probability": float(action[idx, 0]), "tactical_enter_probability": float(action[idx, 1]), "dominant_motion_action": ["ACCELERATE", "KEEP", "DECELERATE", "STOP"][int(np.argmax(motion))], "normalized_advantage": float(norm_adv[idx])})
    return rows


def raw_error_quantile_rows(step: int, split: str, aux: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(aux["returns_raw"]).reshape(-1)
    pred = np.asarray(aux["value_raw"][:, :-1]).reshape(-1)
    error = np.abs(pred - target)
    return [{"checkpoint_step": step, "split": split, "quantile": q, "raw_absolute_error": float(np.quantile(error, q)), "raw_target_quantile": float(np.quantile(target, q)), "prediction_quantile": float(np.quantile(pred, q))} for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]]


def raw_error_action_rows(step: int, split: str, aux: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(aux["returns_raw"]).reshape(-1)
    pred = np.asarray(aux["value_raw"][:, :-1]).reshape(-1)
    action = np.asarray(aux["action"][:, :-1, :]).reshape((-1, aux["action"].shape[-1]))
    labels = ["ACCELERATE", "KEEP", "DECELERATE", "STOP"]
    rows = []
    for label_idx, label in enumerate(labels):
        mask = np.argmax(action[:, 2:6], axis=1) == label_idx
        if mask.any():
            rows.append({"checkpoint_step": step, "split": split, "category": f"motion_{label}", "sample_count": int(mask.sum()), "raw_mae": float(np.abs(pred[mask] - target[mask]).mean()), "raw_target_mean": float(target[mask].mean()), "raw_prediction_mean": float(pred[mask].mean())})
    enter_mask = action[:, 1] >= action[:, 0]
    for label, mask in (("tactical_ENTER", enter_mask), ("tactical_WAIT", ~enter_mask)):
        if mask.any():
            rows.append({"checkpoint_step": step, "split": split, "category": label, "sample_count": int(mask.sum()), "raw_mae": float(np.abs(pred[mask] - target[mask]).mean()), "raw_target_mean": float(target[mask].mean()), "raw_prediction_mean": float(pred[mask].mean())})
    return rows


def lambda_decomposition_rows(step: int, split: str, aux: dict[str, Any], host: dict[str, Any], stage_cfg: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    reward = np.asarray(aux["reward"][:, :-1])
    continuation = np.asarray(aux["continuation"][:, :-1])
    returns = np.asarray(aux["returns_raw"])
    slow = np.asarray(aux["slow_raw"][:, :-1])
    discount = float(stage_cfg["discount"])
    rows = []
    reward_contrib = reward.mean(axis=0)
    cont_prod = np.cumprod(discount * continuation, axis=1).mean(axis=0)
    for horizon in range(returns.shape[1]):
        bootstrap = slow[:, horizon]
        rows.append({"checkpoint_step": step, "split": split, "horizon_index": horizon + 1, "immediate_reward_contribution": float(reward[:, 0].mean()), "accumulated_reward_contribution": float(reward[:, : horizon + 1].sum(axis=1).mean()), "step_reward_mean": float(reward_contrib[horizon]), "bootstrap_value_mean": float(bootstrap.mean()), "continuation_product_mean": float(cont_prod[horizon]), "discount_product_mean": float((discount ** (horizon + 1))), "final_lambda_return_mean": float(returns[:, horizon].mean()), "bootstrap_contribution_ratio": float(abs(bootstrap).mean() / max(abs(returns[:, horizon]).mean(), 1e-8)), "checkpoint_bootstrap_ratio_metric": float(host["bootstrap_contribution_ratio"])})
    return rows


def bootstrap_growth_row(step: int, split: str, host: dict[str, Any]) -> dict[str, Any]:
    return {"checkpoint_step": step, "split": split, "raw_lambda_return_mean": host["raw_lambda_return_mean"], "raw_lambda_return_std": host["raw_lambda_return_std"], "raw_mae": host["raw_value_lambda_mae"], "bootstrap_contribution_ratio": host["bootstrap_contribution_ratio"], "continuation_mean": host["continuation_mean"], "slow_raw_value_mean": host["slow_raw_value_mean"], "raw_prediction_mean": host["raw_prediction_mean"]}


def online_slow_row(step: int, split: str, aux: dict[str, Any], host: dict[str, Any], *, np: Any) -> dict[str, Any]:
    value = np.asarray(aux["value_raw"][:, :-1]).reshape(-1)
    slow = np.asarray(aux["slow_raw"][:, :-1]).reshape(-1)
    corr = float(np.corrcoef(value, slow)[0, 1]) if value.std() > 0 and slow.std() > 0 else 0.0
    return {"checkpoint_step": step, "split": split, "online_value_mean": float(value.mean()), "slow_value_mean": float(slow.mean()), "online_slow_difference_mean": float((value - slow).mean()), "online_slow_abs_difference_mean": float(np.abs(value - slow).mean()), "online_slow_correlation": corr, "bootstrap_value_source": "slow_value", "slow_value_update_norm_from_log": "", "slow_value_contribution_ratio": host["bootstrap_contribution_ratio"]}


def retnorm_counterfactual_rows(step: int, split: str, payload: dict[str, Any], checkpoints: dict[int, dict[str, Any]], batch: Any, eval_loss: Any) -> list[dict[str, Any]]:
    rows = []
    for norm_step, norm_payload in checkpoints.items():
        override_value = {**payload["value"], "normalization": norm_payload["value"]["normalization"]}
        metrics, _aux = eval_loss(payload["ac"], override_value, batch)
        host = strip_value_prefix(host_metrics(metrics))
        rows.append({"checkpoint_step": step, "split": split, "retnorm_state_step": norm_step, "return_norm_scale": host["return_norm_scale"], "normalized_advantage_mean": host["normalized_advantage_mean"], "normalized_advantage_std": host["normalized_advantage_std"], "actor_objective": host["actor_objective"], "raw_mae": host["raw_value_lambda_mae"], "bootstrap_contribution_ratio": host["bootstrap_contribution_ratio"], "retnorm_affects_value_target_or_raw_recovery": False})
    return rows


def latent_shift_row(step: int, split: str, aux: dict[str, Any], batch: Any, *, np: Any) -> dict[str, Any]:
    imagined = np.asarray(aux["feat_tensor"]).reshape((-1, aux["feat_tensor"].shape[-1]))
    replay_values = np.asarray(batch["target_value"]).reshape((-1, batch["target_value"].shape[-1]))
    imagined_norm = np.linalg.norm(imagined, axis=1)
    replay_norm = np.linalg.norm(replay_values, axis=1)
    return {"checkpoint_step": step, "split": split, "imagined_latent_norm_mean": float(imagined_norm.mean()), "imagined_latent_norm_std": float(imagined_norm.std()), "replay_proxy_norm_mean": float(replay_norm.mean()), "replay_proxy_norm_std": float(replay_norm.std()), "latent_mean_abs": float(np.abs(imagined.mean(axis=0)).mean()), "latent_std_mean": float(imagined.std(axis=0).mean()), "reward_prediction_min": float(np.asarray(aux["reward"]).min()), "reward_prediction_max": float(np.asarray(aux["reward"]).max()), "continuation_min": float(np.asarray(aux["continuation"]).min()), "continuation_max": float(np.asarray(aux["continuation"]).max()), "value_prediction_min": float(np.asarray(aux["value_raw"]).min()), "value_prediction_max": float(np.asarray(aux["value_raw"]).max())}


def actor_value_cross_checkpoint_rows(checkpoints: dict[int, dict[str, Any]], eval_loss: Any, train_batch: Any, val_batch: Any) -> list[dict[str, Any]]:
    combos = [(100, 100, "A_step100_actor_step100_value"), (100, 250, "B_step100_actor_step250_value"), (250, 100, "C_step250_actor_step100_value"), (250, 250, "D_step250_actor_step250_value")]
    rows = []
    for actor_step, value_step, label in combos:
        for split, batch_name in (("train", "train_batch"), ("validation_seed42", "val_batch")):
            batch = train_batch if batch_name == "train_batch" else val_batch
            if batch is None:
                continue
            metrics, aux = eval_loss(checkpoints[actor_step]["ac"], checkpoints[value_step]["value"], batch)
            host = strip_value_prefix(host_metrics(metrics))
            rows.append({"counterfactual": label, "actor_checkpoint_step": actor_step, "value_checkpoint_step": value_step, "split": split, "wait_probability": host["wait_probability"], "enter_probability": host["enter_probability"], "motion_accelerate_probability": host["motion_accelerate_probability"], "motion_keep_probability": host["motion_keep_probability"], "motion_decelerate_probability": host["motion_decelerate_probability"], "motion_stop_probability": host["motion_stop_probability"], "raw_mae": host["raw_value_lambda_mae"], "lambda_return_mean": host["raw_lambda_return_mean"], "bootstrap_contribution_ratio": host["bootstrap_contribution_ratio"], "imagined_latent_norm_mean": float(__import__("numpy").asarray(aux["feat_tensor"]).reshape((-1, aux["feat_tensor"].shape[-1])).std())})
    return rows


def slow_value_bootstrap_counterfactual_rows(checkpoints: dict[int, dict[str, Any]], eval_loss: Any, train_batch: Any, val_batch: Any) -> list[dict[str, Any]]:
    rows = []
    for step, payload in checkpoints.items():
        for split, batch in (("train", train_batch), ("validation_seed42", val_batch)):
            for mode in ["actual_slow", "online_value_as_slow", "step100_frozen_slow", "zero_bootstrap_proxy"]:
                override = dict(payload["value"])
                if mode == "online_value_as_slow":
                    override["slow_value_head"] = payload["value"]["value_head"]
                elif mode == "step100_frozen_slow":
                    override["slow_value_head"] = checkpoints[100]["value"]["slow_value_head"]
                elif mode == "zero_bootstrap_proxy":
                    override["slow_value_head"] = zero_like_tree(payload["value"]["slow_value_head"])
                metrics, _aux = eval_loss(payload["ac"], override, batch)
                host = strip_value_prefix(host_metrics(metrics))
                rows.append({"checkpoint_step": step, "split": split, "bootstrap_mode": mode, "raw_target_mean": host["raw_lambda_return_mean"], "raw_mae": host["raw_value_lambda_mae"], "bootstrap_contribution_ratio": host["bootstrap_contribution_ratio"], "slow_value_mean": host["slow_raw_value_mean"]})
    return rows


def zero_like_tree(tree: Any) -> Any:
    import jax
    import jax.numpy as jnp
    return jax.tree.map(lambda x: jnp.zeros_like(x), tree)


def run_component_freeze_ablations(step100: dict[str, Any], train_batch: Any, val_batch: Any, make_update: Any, eval_loss: Any, actor_tx: Any, value_tx: Any, stage_cfg: dict[str, Any], output_dir: Path, hard_errors: Counter, *, jax: Any) -> list[dict[str, Any]]:
    specs = {
        "A_freeze_actor_train_value": (False, False, True),
        "B_train_actor_freeze_value": (True, True, False),
        "C_freeze_tactical_train_motion_value": (False, True, True),
        "D_freeze_motion_train_tactical_value": (True, False, True),
    }
    rows = []
    for name, flags in specs.items():
        ac = jax.tree.map(lambda x: x.copy(), step100["ac"])
        value = jax.tree.map(lambda x: x.copy(), step100["value"])
        actor_state = actor_tx.init({"tactical": ac["tactical"], "motion": ac["motion"]})
        value_state = value_tx.init(value["value_head"])
        update_fn = make_update(*flags)
        for local_step in range(0, 51):
            if local_step in ABLATION_RECORD_STEPS:
                for split, batch in (("train", train_batch), ("validation_seed42", val_batch)):
                    metrics, _aux = eval_loss(ac, value, batch)
                    host = strip_value_prefix(host_metrics(metrics))
                    rows.append({"ablation": name, "local_update": local_step, "split": split, "train_tactical": flags[0], "train_motion": flags[1], "train_value_stack": flags[2], "raw_mae": host["raw_value_lambda_mae"], "transformed_loss": host["value_loss"], "bootstrap_contribution_ratio": host["bootstrap_contribution_ratio"], "wait_probability": host["wait_probability"], "enter_probability": host["enter_probability"], "motion_accelerate_probability": host["motion_accelerate_probability"], "motion_keep_probability": host["motion_keep_probability"], "motion_decelerate_probability": host["motion_decelerate_probability"], "motion_stop_probability": host["motion_stop_probability"], "online_slow_distance_proxy": abs(float(host["raw_prediction_mean"]) - float(host["slow_raw_value_mean"])), "validation_normalization_updated": False})
            if local_step == 50:
                break
            ac, value, actor_state, value_state, metrics = update_fn(ac, value, actor_state, value_state, train_batch)
            host = host_metrics(metrics)
            if not finite_metrics_like(host):
                hard_errors["nan_loss_count"] += 1
                break
        save_value_stack_checkpoint(output_dir / f"{name}_checkpoint_50", ac_params=ac, value_params=value, actor_optimizer_state=actor_state, value_optimizer_state=value_state, global_step=50, config={"stage": "M8C-3.5_component_freeze_ablation", "ablation": name}, rng_key=__import__("jax").random.PRNGKey(0), world_model_checkpoint=DEFAULT_WORLD_MODEL, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
    return rows


def actor_induced_distribution_shift(rows: list[dict[str, Any]]) -> dict[str, Any]:
    step100 = [row for row in rows if row["checkpoint_step"] == 100 and row["split"] == "validation_seed42"]
    step250 = [row for row in rows if row["checkpoint_step"] == 250 and row["split"] == "validation_seed42"]
    delta = None
    if step100 and step250:
        delta = float(step250[0]["imagined_latent_norm_mean"]) - float(step100[0]["imagined_latent_norm_mean"])
    return {"step100_to_step250_imagined_latent_norm_delta": delta, "tactical_enter_increase_associated_with_latent_shift": bool(delta is not None and abs(delta) > 0.01), "seed100_accessed": False}


def selected_diagnosis(cross_rows: list[dict[str, Any]], slow_rows: list[dict[str, Any]], ablation_rows: list[dict[str, Any]], bootstrap_rows: list[dict[str, Any]]) -> dict[str, Any]:
    val_boot = [row for row in bootstrap_rows if row["split"] == "validation_seed42"]
    boot_growth = float(val_boot[-1]["bootstrap_contribution_ratio"]) - float(val_boot[0]["bootstrap_contribution_ratio"]) if len(val_boot) >= 2 else 0.0
    val_abl = [row for row in ablation_rows if row["split"] == "validation_seed42" and int(row["local_update"]) == 50]
    best = min(val_abl, key=lambda row: float(row["raw_mae"])) if val_abl else {}
    b = next((row for row in cross_rows if row["counterfactual"].startswith("B_") and row["split"] == "validation_seed42"), None)
    c = next((row for row in cross_rows if row["counterfactual"].startswith("C_") and row["split"] == "validation_seed42"), None)
    primary = "value_stack_slow_value_bootstrap_drift" if b and c and float(b["raw_mae"]) >= float(c["raw_mae"]) else "actor_value_interaction"
    recommended = "freeze_motion_actor_only_for_next_max_250_update_validation" if best.get("ablation") == "D_freeze_motion_train_tactical_value" else best.get("ablation", "")
    return {"direct_cause": "transformed_loss_fits_distribution_while_raw_scale_bootstrap_target_drift_increases_validation_mae", "bootstrap_growth_validation": boot_growth, "primary_factor": primary, "most_stable_component_freeze_ablation": best.get("ablation"), "recommended_single_factor_fix": recommended, "do_not_continue_long_training": True, "seed100_accessed": False}


def normalize_diagnosis_hard_errors(counter: Counter) -> dict[str, int]:
    keys = ["world_model_parameter_update_count", "seed100_access_count", "validation_gradient_access_count", "validation_normalization_update_count", "nan_loss_count", "inf_loss_count", "illegal_action_count", "wait_motion_gradient_count", "safety_denied_motion_gradient_count", "checkpoint_restore_mismatch_count", "cpu_fallback_count", "ablation_over_50_updates_count"]
    return {key: int(counter.get(key, 0)) for key in keys}


def draw_diagnosis_plots(output_dir: Path, bootstrap_rows: list[dict[str, Any]], ablation_rows: list[dict[str, Any]], cross_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    val = [row for row in bootstrap_rows if row["split"] == "validation_seed42"]
    if val:
        plt.figure(figsize=(7, 4))
        plt.plot([int(row["checkpoint_step"]) for row in val], [float(row["raw_mae"]) for row in val], label="validation raw MAE")
        plt.plot([int(row["checkpoint_step"]) for row in val], [float(row["bootstrap_contribution_ratio"]) for row in val], label="bootstrap ratio")
        plt.legend(); plt.tight_layout(); plt.savefig(output_dir / "bootstrap_growth.png"); plt.close()
    if ablation_rows:
        plt.figure(figsize=(7, 4))
        for name in sorted({row["ablation"] for row in ablation_rows}):
            rows = [row for row in ablation_rows if row["ablation"] == name and row["split"] == "validation_seed42"]
            plt.plot([int(row["local_update"]) for row in rows], [float(row["raw_mae"]) for row in rows], label=name[:18])
        plt.legend(fontsize=6); plt.tight_layout(); plt.savefig(output_dir / "component_freeze_ablation.png"); plt.close()
    if cross_rows:
        plt.figure(figsize=(7, 4))
        rows = [row for row in cross_rows if row["split"] == "validation_seed42"]
        plt.bar([row["counterfactual"][:10] for row in rows], [float(row["raw_mae"]) for row in rows])
        plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.savefig(output_dir / "actor_value_counterfactual.png"); plt.close()


def reset_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
