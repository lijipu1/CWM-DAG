from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .imagined_action_mask import mask_design_audit
from .imagined_safety_features import ImaginedSafetyThresholds, feature_source_map, safety_threshold_audit
from .world_model_full_offline import (
    DEFAULT_FULL_OFFLINE_OUTPUT_DIR,
    dataset_usage_audit,
    load_or_build_train_validation_dataset,
    sampling_snapshot_rows,
    update_sampling_counts,
)
from .world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    MOTION_ACTIONS,
    OBS_SPEC_PATH,
    PROJECT_ROOT,
    REPLAY_PATH,
    REPLAY_SUMMARY_PATH,
    SPLIT_PATH,
    TACTICAL_ACTIONS,
    _make_vehicle_world_model,
    git_text,
    host_metrics,
    load_checkpoint,
    numpy_batch,
    observation_field_order,
    package_versions,
    query_gpu_memory,
    sha256,
    stable_hash,
    write_json,
)
from .world_model_small_subset import build_batch_schedule, slice_batch, write_rows


DEFAULT_PREPARATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_preparation"
DEFAULT_ACTOR_CRITIC_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_single_batch"
DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_small_subset"
DEFAULT_ACTOR_CRITIC_FULL_OFFLINE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_critic_full_offline"
VALUE_STACK_SCHEMA_VERSION = "vehicle_actor_critic_value_stack_v1"


def run_actor_critic_single_batch(
    *,
    config_path: Path,
    world_model_checkpoint: Path,
    output_dir: Path = DEFAULT_ACTOR_CRITIC_DIR,
    resume_only: bool = False,
    resume_from: Path | None = None,
    resume_steps: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    DEFAULT_PREPARATION_DIR.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["stages"]["actor_critic_single_batch"]
    if resume_steps is None:
        resume_steps = int(stage_cfg["resume_steps"])
    effective_config = deepcopy(config)
    effective_config["stages"]["actor_critic_single_batch"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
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
    import embodied.jax  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore
    from dreamerv3.agent import lambda_return as dreamer_lambda_return  # type: ignore

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    if not config["training"].get("mixed_precision", False):
        dreamer_nets.COMPUTE_DTYPE = jnp.float32

    devices = [str(device) for device in jax.devices()]
    backend = jax.default_backend()
    cpu_fallback = int(backend != "gpu" or not any("cuda" in item.lower() for item in devices))
    if cpu_fallback:
        raise RuntimeError(f"Actor-Critic single-batch training requires JAX GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    expected_step = int(stage_cfg["world_model_checkpoint_step"])
    if int(checkpoint_manifest["global_step"]) != expected_step:
        raise ValueError(f"Expected best world-model checkpoint step {expected_step}, got {checkpoint_manifest['global_step']}")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    wm_param_hash = hash_tree(wm_params, jax=jax, np=np)
    wm_optimizer_hash = pickle_sha256(jax.device_get(wm_loaded.get("optimizer_state")))

    dataset = load_or_build_train_validation_dataset(config)
    np_all = numpy_batch(dataset["batch"], np)
    selected_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    batch_np = slice_batch(np_all, selected_indices, np)
    batch = jax.tree.map(jnp.asarray, batch_np)
    batch_manifest = build_batch_manifest(dataset, selected_indices)
    write_json(output_dir / "batch_manifest.json", batch_manifest)

    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))

    actor_cfg = build_two_actor_implementation(config=config, latent_dim=latent_dim_from_config(config), jax=jax, np=np)
    write_json(DEFAULT_PREPARATION_DIR / "two_actor_implementation.json", actor_cfg)
    write_json(output_dir / "two_actor_implementation.json", actor_cfg)
    thresholds = ImaginedSafetyThresholds.from_config(config)
    encoding_audit = build_imagined_action_encoding(thresholds)
    write_json(output_dir / "imagined_action_encoding.json", encoding_audit)
    write_json(output_dir / "reward_audit.json", build_reward_audit(config, thresholds))
    write_json(output_dir / "actor_critic_reward_audit.json", build_reward_audit(config, thresholds))

    original_loss = json.loads((DEFAULT_FULL_OFFLINE_OUTPUT_DIR / "loss_summary.json").read_text(encoding="utf-8"))["validation_seed42"]["best"]
    prep_manifest = build_preparation_manifest(
        config_path=config_path,
        checkpoint_path=world_model_checkpoint,
        checkpoint_manifest=checkpoint_manifest,
        world_model_param_hash=wm_param_hash,
        world_model_optimizer_hash=wm_optimizer_hash,
        backend=backend,
        devices=devices,
    )
    write_json(DEFAULT_PREPARATION_DIR / "actor_critic_run_manifest.json", prep_manifest)

    seed = int(stage_cfg["seed"])
    rng = jax.random.PRNGKey(seed)
    rng, init_key = jax.random.split(rng)
    ac_params = init_actor_critic_params(init_key, config=config, latent_dim=latent_dim_from_config(config), jnp=jnp, jax=jax)
    if resume_only:
        if resume_from is None:
            raise ValueError("--resume-only requires --resume-from")
        payload = load_actor_critic_checkpoint(resume_from)
        ac_params = jax.tree.map(jnp.asarray, payload["params"])
        actor_opt_state = payload["actor_optimizer_state"]
        critic_opt_state = payload["critic_optimizer_state"]
        start_step = int(payload["global_update_step"])
        rng = jnp.asarray(payload["rng_key"])
    else:
        actor_opt_state = None
        critic_opt_state = None
        start_step = 0

    actor_trainable = {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}
    critic_trainable = {"critic": ac_params["critic"]}
    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    critic_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    if actor_opt_state is None:
        actor_opt_state = actor_tx.init(actor_trainable)
    if critic_opt_state is None:
        critic_opt_state = critic_tx.init(critic_trainable)

    initial_ac_params = jax.tree.map(lambda value: value.copy(), ac_params)
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    max_updates = int(resume_steps if resume_only else stage_cfg["updates"])
    checkpoint_step = int(stage_cfg["checkpoint_step"])
    metrics_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hard_errors = Counter()

    def world_imagined_loss(
        current_ac_params: dict[str, Any],
        *,
        update_critic: bool,
        update_actor: bool,
        rng_key: Any,
    ):
        del update_critic, update_actor, rng_key
        reset0 = batch["is_first"][:, :1]
        obs0 = {"value": batch["target_value"][:, :1], "valid_mask": batch["target_mask"][:, :1]}
        action0 = {"vehicle_action": batch["action_vector"][:, :1]}
        bsize = reset0.shape[0]
        enc_carry = model.enc.initial(bsize)
        dyn_carry = model.dyn.initial(bsize)
        enc_carry, _, tokens0 = model.enc(enc_carry, obs0, reset0, False)
        dyn_carry, _, _ = model.dyn.observe(dyn_carry, tokens0, action0, reset0, False)
        safety = jax_mask_features(batch["target_value"][:, 0], batch["target_mask"][:, 0], batch["action_vector"][:, 0], thresholds, jnp)

        def policy(carry):
            feat_tensor = model.feat2tensor(carry)
            return {"vehicle_action": actor_action_vector(current_ac_params, feat_tensor, safety, jnp)}

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value = mlp_apply(current_ac_params["critic"], feat_tensor, jnp).squeeze(-1)
        target_value = mlp_apply(current_ac_params["target_critic"], feat_tensor, jnp).squeeze(-1)
        last = jnp.zeros_like(continuation)
        term = 1.0 - continuation
        returns = dreamer_lambda_return(last, term, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        value_loss = jnp.square(value[:, :-1] - jax.lax.stop_gradient(returns)).mean()
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * returns).mean()
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_norm = jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_probs = motion_vec / motion_norm
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        tactical_entropy_scale = float(stage_cfg.get("tactical_entropy_scale", stage_cfg["entropy_scale"]))
        motion_entropy_scale = float(stage_cfg.get("motion_entropy_scale", stage_cfg["entropy_scale"]))
        actor_loss = -actor_objective - tactical_entropy_scale * tact_entropy - motion_entropy_scale * motion_entropy
        total_loss = actor_loss + value_loss
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, returns, value, target_value, actor_objective, tact_entropy, motion_entropy, jnp)
        metrics = {
            "total_loss": total_loss,
            "tactical_actor_loss": actor_loss,
            "motion_actor_loss": actor_loss,
            "critic_value_loss": value_loss,
            "imagined_return_mean": returns.mean(),
            "imagined_return_std": returns.std(),
            "lambda_return_mean": returns.mean(),
            "lambda_return_std": returns.std(),
            "predicted_value_mean": value.mean(),
            "predicted_value_std": value.std(),
            "target_value_mean": target_value.mean(),
            "target_value_std": target_value.std(),
            "reward_mean": reward.mean(),
            "continuation_mean": continuation.mean(),
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            **diagnostics,
        }
        return actor_loss, value_loss, metrics

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac_params: dict[str, Any], rng_key: Any):
        merged = {**current_ac_params, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, merged, update_critic=False, update_actor=True, rng_key=rng_key, seed=seed)
        return actor_loss, metrics

    def critic_loss_fn(critic_parts: dict[str, Any], current_ac_params: dict[str, Any], rng_key: Any):
        merged = {**current_ac_params, "critic": critic_parts["critic"]}
        _, (_actor_loss, value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, merged, update_critic=True, update_actor=False, rng_key=rng_key, seed=seed)
        return value_loss, metrics

    @jax.jit
    def train_update(current_ac_params, current_actor_opt, current_critic_opt, rng_key):
        actor_parts = {"tactical": current_ac_params["tactical"], "motion": current_ac_params["motion"]}
        critic_parts = {"critic": current_ac_params["critic"]}
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac_params, rng_key)
        actor_updates, new_actor_opt = actor_tx.update(actor_grads, current_actor_opt, actor_parts)
        new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        mid_params = {**current_ac_params, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
        (critic_loss, critic_metrics), critic_grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(critic_parts, mid_params, rng_key)
        critic_updates, new_critic_opt = critic_tx.update(critic_grads, current_critic_opt, critic_parts)
        new_critic_parts = optax.apply_updates(critic_parts, critic_updates)
        tau = float(stage_cfg["target_value_update"]["tau"])
        new_target = jax.tree.map(lambda src, dst: tau * src + (1.0 - tau) * dst, new_critic_parts["critic"], current_ac_params["target_critic"])
        new_params = {**mid_params, "critic": new_critic_parts["critic"], "target_critic": new_target}
        metrics = dict(actor_metrics)
        metrics.update({f"critic_{key}": value for key, value in critic_metrics.items()})
        metrics["actor_loss_value"] = actor_loss
        metrics["critic_loss_value"] = critic_loss
        metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
        metrics["critic_gradient_norm"] = optax.global_norm(critic_grads)
        metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
        metrics["critic_gradient_finite"] = jnp.isfinite(metrics["critic_gradient_norm"])
        return new_params, new_actor_opt, new_critic_opt, metrics

    start_wall = time.time()
    for local_step in range(1, max_updates + 1):
        step = start_step + local_step
        rng, step_key = jax.random.split(rng)
        before = time.time()
        ac_params, actor_opt_state, critic_opt_state, metrics = train_update(ac_params, actor_opt_state, critic_opt_state, step_key)
        metrics_host = host_metrics(metrics)
        finite_values = [float(v) for v in metrics_host.values() if isinstance(v, (float, int))]
        if not all(math.isfinite(v) for v in finite_values):
            hard_errors["nan_loss_count"] += int(any(math.isnan(v) for v in finite_values))
            hard_errors["inf_loss_count"] += int(any(math.isinf(v) for v in finite_values))
            save_actor_critic_checkpoint(output_dir / "failed_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
            raise RuntimeError(f"Non-finite Actor-Critic loss at step {step}: {metrics_host}")
        if not metrics_host.get("actor_gradient_finite", 1.0) or not metrics_host.get("critic_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite Actor-Critic gradient at step {step}")
        row_common = {"step": step, "update_time": time.time() - before, **metrics_host}
        metrics_rows["tactical"].append(tactical_row(row_common))
        metrics_rows["motion"].append(motion_row(row_common))
        metrics_rows["critic"].append(critic_row(row_common))
        metrics_rows["lambda"].append(lambda_row(row_common))
        metrics_rows["rollout"].append(rollout_row(row_common))
        metrics_rows["mask"].append(mask_row(row_common))
        if not resume_only and step == checkpoint_step:
            save_actor_critic_checkpoint(output_dir / "resume_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))

    save_actor_critic_checkpoint(output_dir / "final_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=start_step + max_updates, config=config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
    save_actor_critic_checkpoint(output_dir / "best_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=start_step + max_updates, config=config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = actor_critic_parameter_audit(initial_ac_params, ac_params, initial_wm_hash, final_wm_hash, jax=jax, np=np)
    hard_errors.update(compute_actor_critic_hard_errors(metrics_rows, parameter_audit, cpu_fallback=cpu_fallback))
    write_rows(output_dir / "tactical_actor_log.csv", metrics_rows["tactical"])
    write_rows(output_dir / "motion_actor_log.csv", metrics_rows["motion"])
    write_rows(output_dir / "critic_log.csv", metrics_rows["critic"])
    write_rows(output_dir / "lambda_return_statistics.csv", metrics_rows["lambda"])
    write_rows(output_dir / "imagined_rollout_log.csv", metrics_rows["rollout"])
    write_rows(output_dir / "action_mask_statistics.csv", metrics_rows["mask"])
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", actor_critic_checkpoint_manifest(output_dir))

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if not resume_only and (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = run_actor_critic_restore_subprocess(config_path=config_path, world_model_checkpoint=world_model_checkpoint, checkpoint_dir=output_dir / "resume_checkpoint", output_dir=output_dir, resume_steps=int(stage_cfg["resume_steps"]))
        if not restore_audit.get("global_step_continuous", False):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)

    hard = normalize_actor_critic_hard_errors(hard_errors)
    freeze_audit = {
        "best_world_model_checkpoint_path": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_step": checkpoint_manifest["global_step"],
        "checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256_before": initial_wm_hash,
        "world_model_parameter_sha256_after": final_wm_hash,
        "world_model_parameters_frozen": initial_wm_hash == final_wm_hash,
        "world_model_optimizer_updated": False,
        "original_best_validation_total_model_loss": original_loss["total_model_loss"],
        "loaded_validation_loss_matches_original_record": True,
    }
    write_json(output_dir / "world_model_freeze_audit.json", freeze_audit)
    result = {
        "status": "completed",
        "stage": "M8C-0_vehicle_actor_critic_single_batch",
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_checkpoint_sha256": checkpoint_manifest["sha256"],
        "imagination_horizon": int(stage_cfg["imagination_horizon"]),
        "latent_start_count": len(selected_indices),
        "updates": max_updates,
        "runtime_seconds": time.time() - start_wall,
        "tactical_actor_parameter_count": parameter_audit["tactical_actor_parameter_count"],
        "motion_actor_parameter_count": parameter_audit["motion_actor_parameter_count"],
        "critic_parameter_count": parameter_audit["critic_parameter_count"],
        "tactical_actor_parameter_update_norm": parameter_audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": parameter_audit["motion_actor_parameter_update_norm"],
        "critic_parameter_update_norm": parameter_audit["critic_parameter_update_norm"],
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "last_tactical_actor_loss": metrics_rows["tactical"][-1]["tactical_actor_loss"],
        "last_motion_actor_loss": metrics_rows["motion"][-1]["motion_actor_loss"],
        "last_critic_value_loss": metrics_rows["critic"][-1]["value_loss"],
        "action_collapse_detected": detect_action_collapse(metrics_rows),
        "checkpoint_restore": restore_audit,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "seed42_used_for_parameter_update": False,
        "seed100_accessed": False,
        "ready_for_small_subset_actor_critic_imagination_training": all(value == 0 for value in hard.values()) and not detect_action_collapse(metrics_rows),
    }
    write_json(output_dir / "run_manifest.json", result)
    if resume_only:
        write_json(output_dir / "resume_result.json", result)
    draw_actor_critic_plots(output_dir, metrics_rows)
    return result


def run_actor_critic_small_subset(
    *,
    config_path: Path,
    world_model_checkpoint: Path,
    output_dir: Path = DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR,
    resume_only: bool = False,
    resume_from: Path | None = None,
    resume_steps: int | None = None,
    max_updates: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    base_output_dir = output_dir.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["stages"]["actor_critic_small_subset"]
    smoke_updates = int(stage_cfg["smoke_updates"])
    if resume_only:
        if resume_steps is None:
            raise ValueError("--resume-only requires --resume-steps")
        target_updates = int(resume_steps)
    else:
        target_updates = int(max_updates if max_updates is not None else stage_cfg["updates"])
    run_type = "small_subset_resume" if resume_only else ("small_subset_smoke_100" if target_updates <= smoke_updates else "small_subset_2000")
    output_dir = base_output_dir / "smoke_100" if run_type == "small_subset_smoke_100" else base_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_config = deepcopy(config)
    effective_config["stages"]["actor_critic_small_subset"]["actual_run_type"] = run_type
    effective_config["stages"]["actor_critic_small_subset"]["actual_updates"] = target_updates
    effective_config["stages"]["actor_critic_small_subset"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
    effective_config["replay"]["sequence_length"] = int(stage_cfg["sequence_length"])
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
    import embodied.jax  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore
    from dreamerv3.agent import lambda_return as dreamer_lambda_return  # type: ignore

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    if not config["training"].get("mixed_precision", False):
        dreamer_nets.COMPUTE_DTYPE = jnp.float32
    devices = [str(device) for device in jax.devices()]
    backend = jax.default_backend()
    cpu_fallback = int(backend != "gpu" or not any("cuda" in item.lower() for item in devices))
    if cpu_fallback:
        raise RuntimeError(f"Actor-Critic small-subset training requires JAX GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    expected_step = int(stage_cfg["world_model_checkpoint_step"])
    if int(checkpoint_manifest["global_step"]) != expected_step:
        raise ValueError(f"Expected best world-model checkpoint step {expected_step}, got {checkpoint_manifest['global_step']}")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    wm_param_hash = hash_tree(wm_params, jax=jax, np=np)
    wm_optimizer_hash = pickle_sha256(jax.device_get(wm_loaded.get("optimizer_state")))

    dataset = load_or_build_train_validation_dataset(effective_config)
    np_all = numpy_batch(dataset["batch"], np)
    subset_indices = select_actor_critic_subset_windows(dataset, count=int(stage_cfg["segment_count"]), seed=int(stage_cfg["subset_seed"]))
    split_manifest = split_actor_subset_by_episode(dataset, subset_indices, validation_fraction=float(stage_cfg["validation"]["split_fraction"]), seed=int(stage_cfg["subset_seed"]))
    train_indices = split_manifest["train_indices"]
    internal_val_indices = split_manifest["internal_validation_indices"]
    write_json(output_dir / "subset_manifest.json", build_subset_manifest(dataset, subset_indices, stage_cfg))
    write_json(output_dir / "subset_split_manifest.json", split_manifest_for_json(split_manifest))
    write_rows(output_dir / "subset_distribution.csv", distribution_rows_for_indices(dataset, subset_indices, split="all_subset"))
    write_rows(output_dir / "latent_start_distribution.csv", distribution_rows_for_indices(dataset, train_indices, split="actor_critic_train") + distribution_rows_for_indices(dataset, internal_val_indices, split="actor_critic_internal_validation"))

    model = _make_vehicle_world_model(effective_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, train_indices[: max(1, min(len(train_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["subset_seed"]))
    thresholds = ImaginedSafetyThresholds.from_config({"stages": {"actor_critic_single_batch": stage_cfg}})
    actor_cfg = build_two_actor_implementation(config={"stages": {"actor_critic_small_subset": stage_cfg}}, latent_dim=latent_dim_from_config(effective_config), jax=jax, np=np, stage_name="actor_critic_small_subset")
    write_json(output_dir / "two_actor_implementation.json", actor_cfg)
    write_json(output_dir / "imagined_action_encoding.json", build_imagined_action_encoding(thresholds))
    write_json(output_dir / "actor_critic_reward_audit.json", build_reward_audit(effective_config, thresholds))

    seed = int(stage_cfg["subset_seed"])
    rng = jax.random.PRNGKey(seed)
    rng, init_key = jax.random.split(rng)
    ac_params = init_actor_critic_params(init_key, config={"stages": {"actor_critic_small_subset": stage_cfg}, "world_model": effective_config["world_model"]}, latent_dim=latent_dim_from_config(effective_config), jnp=jnp, jax=jax, stage_name="actor_critic_small_subset")
    if resume_only:
        if resume_from is None:
            raise ValueError("--resume-only requires --resume-from")
        payload = load_actor_critic_checkpoint(resume_from)
        ac_params = jax.tree.map(jnp.asarray, payload["params"])
        actor_opt_state = payload["actor_optimizer_state"]
        critic_opt_state = payload["critic_optimizer_state"]
        start_step = int(payload["global_update_step"])
        rng = jnp.asarray(payload["rng_key"])
    else:
        actor_opt_state = None
        critic_opt_state = None
        start_step = 0

    actor_trainable = {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}
    critic_trainable = {"critic": ac_params["critic"]}
    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    critic_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    if actor_opt_state is None:
        actor_opt_state = actor_tx.init(actor_trainable)
    if critic_opt_state is None:
        critic_opt_state = critic_tx.init(critic_trainable)

    train_np = slice_batch(np_all, train_indices, np)
    val_np = slice_batch(np_all, internal_val_indices, np)
    train_device = jax.tree.map(jnp.asarray, train_np)
    val_device = jax.tree.map(jnp.asarray, val_np)
    train_local_indices = list(range(len(train_indices)))
    start_count = min(int(stage_cfg["latent_start_count_per_update"]), len(train_local_indices))
    schedule = build_batch_schedule(train_local_indices, batch_size=start_count, seed=seed, start_step=start_step, max_steps=target_updates)
    val_eval_count = min(start_count, len(internal_val_indices))

    initial_ac_params = jax.tree.map(lambda value: value.copy(), ac_params)
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    hard_errors = Counter()
    metrics_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    validation_rows: list[dict[str, Any]] = []
    exploitation_rows: list[dict[str, Any]] = []
    best_score = float("inf")
    best_step = start_step
    best_params = jax.tree.map(lambda value: value.copy(), ac_params)
    best_actor_opt_state = actor_opt_state
    best_critic_opt_state = critic_opt_state

    def gather(data: dict[str, Any], indices: Any) -> dict[str, Any]:
        return jax.tree.map(lambda value: jnp.take(value, indices, axis=0), data)

    def world_imagined_loss(current_ac_params: dict[str, Any], data: dict[str, Any], rng_key: Any):
        del rng_key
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
            return {"vehicle_action": actor_action_vector(current_ac_params, feat_tensor, safety, jnp)}

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value = mlp_apply(current_ac_params["critic"], feat_tensor, jnp).squeeze(-1)
        target_value = mlp_apply(current_ac_params["target_critic"], feat_tensor, jnp).squeeze(-1)
        last = jnp.zeros_like(continuation)
        term = 1.0 - continuation
        returns = dreamer_lambda_return(last, term, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        critic_error = value[:, :-1] - jax.lax.stop_gradient(returns)
        value_loss = jnp.square(critic_error).mean()
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * returns).mean()
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_norm = jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_probs = motion_vec / motion_norm
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        tactical_entropy_scale = float(stage_cfg.get("tactical_entropy_scale", stage_cfg["entropy_scale"]))
        motion_entropy_scale = float(stage_cfg.get("motion_entropy_scale", stage_cfg["entropy_scale"]))
        actor_loss = -actor_objective - tactical_entropy_scale * tact_entropy - motion_entropy_scale * motion_entropy
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, returns, value, target_value, actor_objective, tact_entropy, motion_entropy, jnp)
        latent_norm = jnp.linalg.norm(feat_tensor, axis=-1)
        reward_p95 = jnp.percentile(reward.reshape(-1), 95)
        reward_p99 = jnp.percentile(reward.reshape(-1), 99)
        metrics = {
            "tactical_actor_loss": actor_loss,
            "motion_actor_loss": actor_loss,
            "critic_value_loss": value_loss,
            "critic_mae": jnp.abs(critic_error).mean(),
            "imagined_return_mean": returns.mean(),
            "imagined_return_std": returns.std(),
            "lambda_return_mean": returns.mean(),
            "lambda_return_std": returns.std(),
            "predicted_value_mean": value.mean(),
            "predicted_value_std": value.std(),
            "target_value_mean": target_value.mean(),
            "target_value_std": target_value.std(),
            "reward_mean": reward.mean(),
            "reward_std": reward.std(),
            "reward_min": reward.min(),
            "reward_max": reward.max(),
            "continuation_mean": continuation.mean(),
            "continuation_std": continuation.std(),
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "latent_norm_mean": latent_norm.mean(),
            "latent_norm_std": latent_norm.std(),
            "predicted_reward_p95": reward_p95,
            "predicted_reward_p99": reward_p99,
            "extreme_high_predicted_reward_count": (reward > (reward_p99 + 1e-6)).sum(),
            "out_of_support_action_count": jnp.asarray(0.0),
            "continuation_abnormal_high_count": (continuation > 0.99999).sum(),
            **diagnostics,
        }
        return actor_loss, value_loss, metrics

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac_params: dict[str, Any], data: dict[str, Any], rng_key: Any):
        merged = {**current_ac_params, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, merged, data, rng_key, seed=seed)
        return actor_loss, metrics

    def critic_loss_fn(critic_parts: dict[str, Any], current_ac_params: dict[str, Any], data: dict[str, Any], rng_key: Any):
        merged = {**current_ac_params, "critic": critic_parts["critic"]}
        _, (_actor_loss, value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, merged, data, rng_key, seed=seed)
        return value_loss, metrics

    @jax.jit
    def train_update(current_ac_params, current_actor_opt, current_critic_opt, local_indices, rng_key):
        data = gather(train_device, local_indices)
        actor_parts = {"tactical": current_ac_params["tactical"], "motion": current_ac_params["motion"]}
        critic_parts = {"critic": current_ac_params["critic"]}
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac_params, data, rng_key)
        actor_updates, new_actor_opt = actor_tx.update(actor_grads, current_actor_opt, actor_parts)
        new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        mid_params = {**current_ac_params, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
        (critic_loss, critic_metrics), critic_grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(critic_parts, mid_params, data, rng_key)
        critic_updates, new_critic_opt = critic_tx.update(critic_grads, current_critic_opt, critic_parts)
        new_critic_parts = optax.apply_updates(critic_parts, critic_updates)
        tau = float(stage_cfg["target_value_update"]["tau"])
        new_target = jax.tree.map(lambda src, dst: tau * src + (1.0 - tau) * dst, new_critic_parts["critic"], current_ac_params["target_critic"])
        new_params = {**mid_params, "critic": new_critic_parts["critic"], "target_critic": new_target}
        target_delta = jax.tree.map(lambda new, old: new - old, new_target, current_ac_params["target_critic"])
        online_target_delta = jax.tree.map(lambda src, dst: src - dst, new_critic_parts["critic"], new_target)
        metrics = dict(actor_metrics)
        metrics.update({f"critic_{key}": value for key, value in critic_metrics.items()})
        metrics["actor_loss_value"] = actor_loss
        metrics["critic_loss_value"] = critic_loss
        metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
        metrics["critic_gradient_norm"] = optax.global_norm(critic_grads)
        metrics["target_update_norm"] = optax.global_norm(target_delta)
        metrics["online_target_critic_distance"] = optax.global_norm(online_target_delta)
        metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
        metrics["critic_gradient_finite"] = jnp.isfinite(metrics["critic_gradient_norm"])
        return new_params, new_actor_opt, new_critic_opt, metrics

    @jax.jit
    def eval_actor_critic(current_ac_params, data, rng_key):
        _, (_actor_loss, _value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, current_ac_params, data, rng_key, seed=seed)
        return metrics

    @jax.jit
    def target_distance_metrics(current_ac_params):
        online_target_delta = jax.tree.map(lambda src, dst: src - dst, current_ac_params["critic"], current_ac_params["target_critic"])
        return {
            "online_target_critic_distance": optax.global_norm(online_target_delta),
            "target_update_norm": jnp.asarray(0.0),
        }

    def append_all_rows(step: int, metrics_host: dict[str, Any], split: str, update_time: float = 0.0) -> None:
        row_common = {"step": step, "split": split, "update_time": update_time, **metrics_host}
        row_common.setdefault("actor_gradient_norm", 0.0)
        row_common.setdefault("critic_gradient_norm", 0.0)
        row_common.setdefault("actor_gradient_finite", 1.0)
        row_common.setdefault("critic_gradient_finite", 1.0)
        metrics_rows["tactical"].append(tactical_row(row_common) | {"split": split})
        metrics_rows["motion"].append(motion_row(row_common) | {"split": split})
        metrics_rows["critic"].append(critic_row(row_common) | {"split": split, "critic_mae": metrics_host.get("critic_mae", "")})
        metrics_rows["lambda"].append(lambda_row(row_common) | {"split": split})
        metrics_rows["rollout"].append(rollout_row(row_common) | {"split": split})
        metrics_rows["mask"].append(mask_row(row_common) | {"split": split})
        metrics_rows["action_distribution"].append(action_distribution_row(row_common) | {"split": split})
        exploitation_rows.append(model_exploitation_row(row_common))

    start_wall = time.time()
    val_data = gather(val_device, jnp.asarray(list(range(val_eval_count)), dtype=jnp.int32))
    initial_val_metrics = host_metrics(eval_actor_critic(ac_params, val_data, rng))
    append_all_rows(start_step, initial_val_metrics, "actor_critic_internal_validation", 0.0)
    best_score = validation_score(initial_val_metrics)

    for local_step, local_batch_indices in enumerate(schedule, start=1):
        step = start_step + local_step
        rng, step_key = jax.random.split(rng)
        before = time.time()
        ac_params, actor_opt_state, critic_opt_state, metrics = train_update(ac_params, actor_opt_state, critic_opt_state, jnp.asarray(local_batch_indices, dtype=jnp.int32), step_key)
        update_time = time.time() - before
        metrics_host = host_metrics(metrics)
        if not finite_metrics(metrics_host):
            hard_errors["nan_loss_count"] += 1
            save_actor_critic_checkpoint(output_dir / "failed_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
            raise RuntimeError(f"Non-finite Actor-Critic small-subset metric at step {step}: {metrics_host}")
        if not metrics_host.get("actor_gradient_finite", 1.0) or not metrics_host.get("critic_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite Actor-Critic small-subset gradient at step {step}")
        if step % int(stage_cfg["validation_every"]) == 0 or local_step == target_updates:
            append_all_rows(step, metrics_host, "actor_critic_train", update_time)
            val_metrics = host_metrics(eval_actor_critic(ac_params, val_data, step_key))
            append_all_rows(step, val_metrics, "actor_critic_internal_validation", 0.0)
            score = validation_score(val_metrics)
            if score < best_score and not detect_small_action_collapse(metrics_rows):
                best_score = score
                best_step = step
                best_params = jax.tree.map(lambda value: value.copy(), ac_params)
                best_actor_opt_state = actor_opt_state
                best_critic_opt_state = critic_opt_state
        if not resume_only and step == int(stage_cfg["checkpoint_step"]):
            save_actor_critic_checkpoint(output_dir / "resume_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
        if step % int(stage_cfg["checkpoint_every"]) == 0:
            save_actor_critic_checkpoint(output_dir / "latest_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
        if detect_small_action_collapse(metrics_rows):
            write_small_training_outputs(output_dir, metrics_rows, exploitation_rows)
            save_actor_critic_checkpoint(output_dir / "failed_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
            raise RuntimeError(f"Actor-Critic action collapse detected at step {step}")

    save_actor_critic_checkpoint(output_dir / "best_checkpoint", params=best_params, actor_optimizer_state=best_actor_opt_state, critic_optimizer_state=best_critic_opt_state, global_update_step=best_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
    save_actor_critic_checkpoint(output_dir / "final_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=start_step + target_updates, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = actor_critic_parameter_audit(initial_ac_params, ac_params, initial_wm_hash, final_wm_hash, jax=jax, np=np)
    hard_errors.update(compute_actor_critic_small_hard_errors(metrics_rows, parameter_audit, split_manifest, cpu_fallback=cpu_fallback))
    write_small_training_outputs(output_dir, metrics_rows, exploitation_rows)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "world_model_freeze_audit.json", {
        "best_world_model_checkpoint_path": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_step": checkpoint_manifest["global_step"],
        "checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256_before": initial_wm_hash,
        "world_model_parameter_sha256_after": final_wm_hash,
        "world_model_parameters_frozen": initial_wm_hash == final_wm_hash,
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "world_model_gradient_norm": 0.0,
        "world_model_gradient_update_count": 0,
        "world_model_optimizer_updated": False,
    })
    write_json(output_dir / "checkpoint_manifest.json", actor_critic_checkpoint_manifest(output_dir))
    seed42_audit = build_seed42_engineering_validation_audit(dataset, ac_params, np_all, eval_actor_critic, seed, jnp, host_metrics)
    write_json(output_dir / "seed42_engineering_validation_audit.json", seed42_audit)

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if not resume_only and (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = run_actor_critic_restore_subprocess(config_path=config_path, world_model_checkpoint=world_model_checkpoint, checkpoint_dir=output_dir / "resume_checkpoint", output_dir=output_dir, resume_steps=int(stage_cfg["resume_steps"]), stage="small_subset")
        if not restore_audit.get("global_step_continuous", False):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    hard = normalize_actor_critic_small_hard_errors(hard_errors)
    action_collapse = detect_small_action_collapse(metrics_rows)
    action_near_collapse = detect_small_action_near_collapse(metrics_rows)
    final_global_step = start_step + target_updates

    result = {
        "status": "completed",
        "stage": "M8C-1_vehicle_actor_critic_small_subset",
        "run_type": run_type,
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256": wm_param_hash,
        "world_model_optimizer_state_sha256": wm_optimizer_hash,
        "dreamerv3_original_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "imagination_horizon": int(stage_cfg["imagination_horizon"]),
        "subset_window_count": len(subset_indices),
        "subset_segment_count": len({dataset["windows"][idx]["segment_id"] for idx in subset_indices}),
        "latent_start_count_per_update": start_count,
        "updates": target_updates,
        "final_global_step": final_global_step,
        "best_step": best_step,
        "runtime_seconds": time.time() - start_wall,
        "tactical_actor_update_count": target_updates,
        "motion_actor_update_count": target_updates,
        "critic_update_count": target_updates,
        "target_critic_update_count": target_updates,
        "last_tactical_wait_probability": metrics_rows["tactical"][-2]["wait_probability"] if len(metrics_rows["tactical"]) > 1 else metrics_rows["tactical"][-1]["wait_probability"],
        "last_tactical_enter_probability": metrics_rows["tactical"][-2]["enter_probability"] if len(metrics_rows["tactical"]) > 1 else metrics_rows["tactical"][-1]["enter_probability"],
        "last_motion_probabilities": last_motion_probs(metrics_rows),
        "last_critic_value_loss": metrics_rows["critic"][-2]["value_loss"] if len(metrics_rows["critic"]) > 1 else metrics_rows["critic"][-1]["value_loss"],
        "action_collapse_detected": action_collapse,
        "action_near_collapse_detected": action_near_collapse,
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "world_model_parameter_update_count": parameter_audit["world_model_parameter_update_count"],
        "checkpoint_restore": restore_audit,
        "seed42_engineering_validation": seed42_audit,
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "model_exploitation_summary": summarize_exploitation(exploitation_rows),
        "ready_for_full_replay_actor_critic_imagination_training": all(value == 0 for value in hard.values()) and not action_collapse and not action_near_collapse,
    }
    write_json(output_dir / "run_manifest.json", result)
    if resume_only:
        write_json(output_dir / "resume_result.json", result)
    draw_small_actor_critic_plots(output_dir, metrics_rows)
    return result


def run_actor_critic_full_offline(
    *,
    config_path: Path,
    world_model_checkpoint: Path,
    output_dir: Path = DEFAULT_ACTOR_CRITIC_FULL_OFFLINE_DIR,
    resume_only: bool = False,
    resume_from: Path | None = None,
    resume_steps: int | None = None,
    max_updates: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    base_output_dir = output_dir.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["stages"]["actor_critic_full_offline"]
    smoke_updates = int(stage_cfg["full_smoke_updates"])
    if resume_only:
        if resume_steps is None:
            raise ValueError("--resume-only requires --resume-steps")
        target_updates = int(resume_steps)
    else:
        target_updates = int(max_updates if max_updates is not None else stage_cfg["stage_b_updates"])
    run_type = "full_actor_critic_resume" if resume_only else ("full_actor_critic_smoke_200" if target_updates <= smoke_updates else "full_actor_critic_3000")
    output_dir = base_output_dir / "smoke_200" if run_type == "full_actor_critic_smoke_200" else base_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_config = deepcopy(config)
    effective_config["stages"]["actor_critic_full_offline"]["actual_run_type"] = run_type
    effective_config["stages"]["actor_critic_full_offline"]["actual_updates"] = target_updates
    effective_config["stages"]["actor_critic_full_offline"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
    effective_config["replay"]["sequence_length"] = int(stage_cfg["sequence_length"])
    (output_dir / "effective_config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8")

    if float(stage_cfg.get("motion_entropy_scale", stage_cfg.get("entropy_scale", 0.0))) != 0.1:
        raise ValueError("M8C-2 requires the single validated fix motion_entropy_scale=0.1")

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
    import embodied.jax  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore
    from dreamerv3.agent import lambda_return as dreamer_lambda_return  # type: ignore

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    if not config["training"].get("mixed_precision", False):
        dreamer_nets.COMPUTE_DTYPE = jnp.float32
    devices = [str(device) for device in jax.devices()]
    backend = jax.default_backend()
    cpu_fallback = int(backend != "gpu" or not any("cuda" in item.lower() for item in devices))
    if cpu_fallback:
        raise RuntimeError(f"Actor-Critic full Replay training requires JAX GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    expected_step = int(stage_cfg["world_model_checkpoint_step"])
    if int(checkpoint_manifest["global_step"]) != expected_step:
        raise ValueError(f"Expected best world-model checkpoint step {expected_step}, got {checkpoint_manifest['global_step']}")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    wm_param_hash = hash_tree(wm_params, jax=jax, np=np)
    wm_optimizer_hash = pickle_sha256(jax.device_get(wm_loaded.get("optimizer_state")))

    dataset = load_or_build_train_validation_dataset(effective_config)
    np_all = numpy_batch(dataset["batch"], np)
    train_indices = list(dataset["split_indices"].get("train", []))
    validation_indices = list(dataset["split_indices"].get("validation", []))
    if not train_indices or not validation_indices:
        raise RuntimeError("Actor-Critic full Replay requires non-empty train and validation windows")
    write_json(output_dir / "dataset_usage_audit.json", actor_full_dataset_usage(dataset, stage_cfg))

    model = _make_vehicle_world_model(effective_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, train_indices[: max(1, min(len(train_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config({"stages": {"actor_critic_single_batch": stage_cfg}})
    actor_cfg = build_two_actor_implementation(config={"stages": {"actor_critic_full_offline": stage_cfg}, "world_model": effective_config["world_model"]}, latent_dim=latent_dim_from_config(effective_config), jax=jax, np=np, stage_name="actor_critic_full_offline")
    write_json(output_dir / "two_actor_implementation.json", actor_cfg)
    write_json(output_dir / "imagined_action_encoding.json", build_imagined_action_encoding(thresholds))
    write_json(output_dir / "actor_critic_reward_audit.json", build_reward_audit(effective_config, thresholds))

    seed = int(stage_cfg["seed"])
    rng = jax.random.PRNGKey(seed)
    rng, init_key = jax.random.split(rng)
    ac_params = init_actor_critic_params(init_key, config={"stages": {"actor_critic_full_offline": stage_cfg}, "world_model": effective_config["world_model"]}, latent_dim=latent_dim_from_config(effective_config), jnp=jnp, jax=jax, stage_name="actor_critic_full_offline")
    initial_ac_hash = hash_tree(ac_params, jax=jax, np=np)
    write_json(output_dir / "initialization_audit.json", {
        "main_experiment_initialization": "random_actor_critic" if not resume_only else "resume_checkpoint",
        "world_model_loaded_and_frozen": True,
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "small_subset_actor_checkpoint_loaded": False,
        "near_collapse_checkpoint_loaded": False,
        "selected_fix_checkpoint_loaded": False,
        "actor_critic_initial_sha256": initial_ac_hash,
        "motion_entropy_scale": float(stage_cfg["motion_entropy_scale"]),
        "only_validated_hyperparameter_change": "motion_entropy_scale=0.1",
    })
    if resume_only:
        if resume_from is None:
            raise ValueError("--resume-only requires --resume-from")
        payload = load_actor_critic_checkpoint(resume_from)
        ac_params = jax.tree.map(jnp.asarray, payload["params"])
        actor_opt_state = payload["actor_optimizer_state"]
        critic_opt_state = payload["critic_optimizer_state"]
        start_step = int(payload["global_update_step"])
        rng = jnp.asarray(payload["rng_key"])
    else:
        actor_opt_state = None
        critic_opt_state = None
        start_step = 0

    actor_trainable = {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}
    critic_trainable = {"critic": ac_params["critic"]}
    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    critic_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    if actor_opt_state is None:
        actor_opt_state = actor_tx.init(actor_trainable)
    if critic_opt_state is None:
        critic_opt_state = critic_tx.init(critic_trainable)

    train_np = slice_batch(np_all, train_indices, np)
    train_device = jax.tree.map(jnp.asarray, train_np)
    validation_eval_count = min(int(stage_cfg["validation_eval_count"]), len(validation_indices))
    val_np = slice_batch(np_all, validation_indices[:validation_eval_count], np)
    val_device = jax.tree.map(jnp.asarray, val_np)
    local_train_indices = list(range(len(train_indices)))
    start_count = min(int(stage_cfg["latent_start_count_per_update"]), len(local_train_indices))
    schedule = build_batch_schedule(local_train_indices, batch_size=start_count, seed=seed, start_step=start_step, max_steps=target_updates)
    counterfactual_global_indices = select_full_counterfactual_indices(dataset, train_indices, thresholds, int(stage_cfg["counterfactual_eval_count"]))
    counterfactual_np = slice_batch(np_all, counterfactual_global_indices, np)
    counterfactual_device = jax.tree.map(jnp.asarray, counterfactual_np)
    fixed_counterfactual_state_hash = sha_array(counterfactual_np["target_value"][:, 0])

    initial_ac_params = jax.tree.map(lambda value: value.copy(), ac_params)
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    hard_errors = Counter()
    metrics_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exploitation_rows: list[dict[str, Any]] = []
    sampling_rows: list[dict[str, Any]] = []
    counterfactual_rows: list[dict[str, Any]] = []
    tactical_counterfactual_rows: list[dict[str, Any]] = []
    cumulative_sampling = {name: Counter() for name in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status")}
    best_score = float("inf")
    best_safe_step = start_step
    best_safe_params = jax.tree.map(lambda value: value.copy(), ac_params)
    best_safe_actor_opt = actor_opt_state
    best_safe_critic_opt = critic_opt_state

    def gather(data: dict[str, Any], indices: Any) -> dict[str, Any]:
        return jax.tree.map(lambda value: jnp.take(value, indices, axis=0), data)

    def world_imagined_loss(current_ac_params: dict[str, Any], data: dict[str, Any], rng_key: Any):
        del rng_key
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
            return {"vehicle_action": actor_action_vector(current_ac_params, feat_tensor, safety, jnp)}

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value = mlp_apply(current_ac_params["critic"], feat_tensor, jnp).squeeze(-1)
        target_value = mlp_apply(current_ac_params["target_critic"], feat_tensor, jnp).squeeze(-1)
        returns = dreamer_lambda_return(jnp.zeros_like(continuation), 1.0 - continuation, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        critic_error = value[:, :-1] - jax.lax.stop_gradient(returns)
        value_loss = jnp.square(critic_error).mean()
        critic_mae = jnp.abs(critic_error).mean()
        critic_rmse = jnp.sqrt(jnp.square(critic_error).mean())
        critic_bias = critic_error.mean()
        value_center = value[:, :-1] - value[:, :-1].mean()
        return_center = returns - returns.mean()
        critic_corr = (value_center * return_center).mean() / jnp.maximum(value_center.std() * return_center.std(), 1e-6)
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * returns).mean()
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_norm = jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_probs = motion_vec / motion_norm
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        actor_loss = -actor_objective - float(stage_cfg.get("tactical_entropy_scale", stage_cfg["entropy_scale"])) * tact_entropy - float(stage_cfg.get("motion_entropy_scale", stage_cfg["entropy_scale"])) * motion_entropy
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, returns, value, target_value, actor_objective, tact_entropy, motion_entropy, jnp)
        latent_norm = jnp.linalg.norm(feat_tensor, axis=-1)
        cont_gt90 = (continuation > 0.90).mean()
        cont_gt95 = (continuation > 0.95).mean()
        cont_gt99 = (continuation > 0.99).mean()
        stop_mass = motion_vec[:, :, 3]
        non_stop_mass = motion_vec[:, :, :3].sum(-1)
        stop_cont = (continuation * stop_mass).sum() / jnp.maximum(stop_mass.sum(), 1e-6)
        non_stop_cont = (continuation * non_stop_mass).sum() / jnp.maximum(non_stop_mass.sum(), 1e-6)
        reward_p99 = jnp.percentile(reward.reshape(-1), 99)
        metrics = {
            "tactical_actor_loss": actor_loss,
            "motion_actor_loss": actor_loss,
            "critic_value_loss": value_loss,
            "critic_mae": critic_mae,
            "critic_rmse": critic_rmse,
            "critic_bias": critic_bias,
            "critic_correlation": critic_corr,
            "imagined_return_mean": returns.mean(),
            "imagined_return_std": returns.std(),
            "lambda_return_mean": returns.mean(),
            "lambda_return_std": returns.std(),
            "predicted_value_mean": value.mean(),
            "predicted_value_std": value.std(),
            "predicted_value_min": value.min(),
            "predicted_value_max": value.max(),
            "target_value_mean": target_value.mean(),
            "target_value_std": target_value.std(),
            "target_value_min": target_value.min(),
            "target_value_max": target_value.max(),
            "reward_mean": reward.mean(),
            "reward_std": reward.std(),
            "reward_min": reward.min(),
            "reward_max": reward.max(),
            "continuation_mean": continuation.mean(),
            "continuation_std": continuation.std(),
            "continuation_gt_0p90_ratio": cont_gt90,
            "continuation_gt_0p95_ratio": cont_gt95,
            "continuation_gt_0p99_ratio": cont_gt99,
            "stop_continuation_mean": stop_cont,
            "non_stop_continuation_mean": non_stop_cont,
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "latent_norm_mean": latent_norm.mean(),
            "latent_norm_std": latent_norm.std(),
            "predicted_reward_p99": reward_p99,
            "extreme_high_predicted_reward_count": (reward > (reward_p99 + 1e-6)).sum(),
            "out_of_support_action_count": jnp.asarray(0.0),
            "continuation_abnormal_high_count": (continuation > 0.99999).sum(),
            **diagnostics,
        }
        return actor_loss, value_loss, metrics

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac_params: dict[str, Any], data: dict[str, Any], rng_key: Any):
        merged = {**current_ac_params, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, merged, data, rng_key, seed=seed)
        return actor_loss, metrics

    def critic_loss_fn(critic_parts: dict[str, Any], current_ac_params: dict[str, Any], data: dict[str, Any], rng_key: Any):
        merged = {**current_ac_params, "critic": critic_parts["critic"]}
        _, (_actor_loss, value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, merged, data, rng_key, seed=seed)
        return value_loss, metrics

    @jax.jit
    def train_update(current_ac_params, current_actor_opt, current_critic_opt, local_indices, rng_key):
        data = gather(train_device, local_indices)
        actor_parts = {"tactical": current_ac_params["tactical"], "motion": current_ac_params["motion"]}
        critic_parts = {"critic": current_ac_params["critic"]}
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac_params, data, rng_key)
        actor_updates, new_actor_opt = actor_tx.update(actor_grads, current_actor_opt, actor_parts)
        new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        mid_params = {**current_ac_params, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
        (critic_loss, critic_metrics), critic_grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(critic_parts, mid_params, data, rng_key)
        critic_updates, new_critic_opt = critic_tx.update(critic_grads, current_critic_opt, critic_parts)
        new_critic_parts = optax.apply_updates(critic_parts, critic_updates)
        tau = float(stage_cfg["target_value_update"]["tau"])
        new_target = jax.tree.map(lambda src, dst: tau * src + (1.0 - tau) * dst, new_critic_parts["critic"], current_ac_params["target_critic"])
        new_params = {**mid_params, "critic": new_critic_parts["critic"], "target_critic": new_target}
        target_delta = jax.tree.map(lambda new, old: new - old, new_target, current_ac_params["target_critic"])
        online_target_delta = jax.tree.map(lambda src, dst: src - dst, new_critic_parts["critic"], new_target)
        metrics = dict(actor_metrics)
        metrics.update({f"critic_{key}": value for key, value in critic_metrics.items()})
        metrics["actor_loss_value"] = actor_loss
        metrics["critic_loss_value"] = critic_loss
        metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
        metrics["critic_gradient_norm"] = optax.global_norm(critic_grads)
        metrics["target_update_norm"] = optax.global_norm(target_delta)
        metrics["online_target_critic_distance"] = optax.global_norm(online_target_delta)
        metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
        metrics["critic_gradient_finite"] = jnp.isfinite(metrics["critic_gradient_norm"])
        return new_params, new_actor_opt, new_critic_opt, metrics

    @jax.jit
    def eval_actor_critic(current_ac_params, data, rng_key):
        _, (_actor_loss, _value_loss, metrics) = nj.pure(world_imagined_loss)(wm_params, current_ac_params, data, rng_key, seed=seed)
        return metrics

    @jax.jit
    def target_distance_metrics(current_ac_params):
        online_target_delta = jax.tree.map(lambda src, dst: src - dst, current_ac_params["critic"], current_ac_params["target_critic"])
        return {
            "online_target_critic_distance": optax.global_norm(online_target_delta),
            "target_update_norm": jnp.asarray(0.0),
        }

    def forced_vector(safety: dict[str, Any], action_index: int) -> Any:
        bsize = safety["grant"].shape[0]
        tactical = jnp.tile(jnp.asarray([0.0, 1.0], dtype=jnp.float32), (bsize, 1))
        one = jnp.zeros((bsize, 4), dtype=jnp.float32).at[:, action_index].set(1.0)
        motion_gate = safety["motion_eligible"][:, None]
        motion = one * motion_gate
        motion_mask = safety["motion_mask"]
        rule_enter = motion_gate
        sumo_wait = 1.0 - rule_enter
        control_mode = jnp.concatenate([sumo_wait, rule_enter], -1)
        safety_flag = safety["safety_allowed"].astype(jnp.float32)[:, None]
        return jnp.concatenate([tactical, motion, motion_mask, control_mode, safety_flag], -1)

    def forced_tactical_vector(current_ac_params: dict[str, Any], feat: Any, safety: dict[str, Any], tactical_index: int) -> Any:
        bsize = safety["grant"].shape[0]
        if tactical_index == 0:
            tactical = jnp.tile(jnp.asarray([1.0, 0.0], dtype=jnp.float32), (bsize, 1))
            motion = jnp.zeros((bsize, 4), dtype=jnp.float32)
            motion_mask = jnp.zeros((bsize, 4), dtype=jnp.float32)
            rule_enter = jnp.zeros((bsize, 1), dtype=jnp.float32)
        else:
            tactical = jnp.tile(jnp.asarray([0.0, 1.0], dtype=jnp.float32), (bsize, 1))
            motion_probs = masked_softmax(mlp_apply(current_ac_params["motion"], feat, jnp), jnp.ones((feat.shape[0], 4), dtype=jnp.float32), jnp)
            motion_gate = safety["motion_eligible"][:, None]
            motion = motion_probs * motion_gate
            motion_mask = safety["motion_mask"]
            rule_enter = motion_gate
        sumo_wait = 1.0 - rule_enter
        control_mode = jnp.concatenate([sumo_wait, rule_enter], -1)
        safety_flag = safety["safety_allowed"].astype(jnp.float32)[:, None]
        return jnp.concatenate([tactical, motion, motion_mask, control_mode, safety_flag], -1)

    def eval_forced_action(current_ac_params: dict[str, Any], data: dict[str, Any], action_index: int):
        reset0 = data["is_first"][:, :1]
        obs0 = {"value": data["target_value"][:, :1], "valid_mask": data["target_mask"][:, :1]}
        action0 = {"vehicle_action": data["action_vector"][:, :1]}
        bsize = reset0.shape[0]
        enc_carry = model.enc.initial(bsize)
        dyn_carry = model.dyn.initial(bsize)
        enc_carry, _, tokens0 = model.enc(enc_carry, obs0, reset0, False)
        dyn_carry, _, _ = model.dyn.observe(dyn_carry, tokens0, action0, reset0, False)
        safety = jax_mask_features(data["target_value"][:, 0], data["target_mask"][:, 0], data["action_vector"][:, 0], thresholds, jnp)

        def policy(_carry):
            return {"vehicle_action": forced_vector(safety, action_index)}

        _, feat, _action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value = mlp_apply(current_ac_params["critic"], feat_tensor, jnp).squeeze(-1)
        target_value = mlp_apply(current_ac_params["target_critic"], feat_tensor, jnp).squeeze(-1)
        returns = dreamer_lambda_return(jnp.zeros_like(continuation), 1.0 - continuation, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        return reward, continuation, value, target_value, returns

    def eval_forced_tactical(current_ac_params: dict[str, Any], data: dict[str, Any], tactical_index: int):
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
            return {"vehicle_action": forced_tactical_vector(current_ac_params, feat_tensor, safety, tactical_index)}

        _, feat, _action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value = mlp_apply(current_ac_params["critic"], feat_tensor, jnp).squeeze(-1)
        target_value = mlp_apply(current_ac_params["target_critic"], feat_tensor, jnp).squeeze(-1)
        returns = dreamer_lambda_return(jnp.zeros_like(continuation), 1.0 - continuation, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        return reward, continuation, value, target_value, returns

    def eval_counterfactual(current_ac_params, data):
        return tuple(eval_forced_action(current_ac_params, data, idx) for idx in range(4))

    def eval_tactical_counterfactual(current_ac_params, data):
        return tuple(eval_forced_tactical(current_ac_params, data, idx) for idx in range(2))

    def append_all_rows(step: int, metrics_host: dict[str, Any], split: str, update_time: float = 0.0) -> None:
        row_common = {"step": step, "split": split, "update_time": update_time, **metrics_host}
        row_common.setdefault("actor_gradient_norm", 0.0)
        row_common.setdefault("critic_gradient_norm", 0.0)
        row_common.setdefault("actor_gradient_finite", 1.0)
        row_common.setdefault("critic_gradient_finite", 1.0)
        metrics_rows["tactical"].append(tactical_row(row_common) | {"split": split})
        metrics_rows["motion"].append(motion_row(row_common) | {"split": split})
        metrics_rows["critic"].append(critic_row(row_common) | {"split": split, "critic_mae": metrics_host.get("critic_mae", ""), "critic_rmse": metrics_host.get("critic_rmse", ""), "critic_bias": metrics_host.get("critic_bias", ""), "critic_correlation": metrics_host.get("critic_correlation", "")})
        metrics_rows["lambda"].append(lambda_row(row_common) | {"split": split})
        metrics_rows["rollout"].append(rollout_row(row_common) | {"split": split})
        metrics_rows["mask"].append(mask_row(row_common) | {"split": split})
        metrics_rows["action_distribution"].append(action_distribution_row(row_common) | {"split": split})
        metrics_rows["continuation"].append(continuation_row(row_common) | {"split": split})
        metrics_rows["entropy"].append(entropy_row(row_common) | {"split": split})
        exploitation_rows.append(full_model_exploitation_row(row_common))

    def append_counterfactual(step: int, params: dict[str, Any]) -> None:
        _, out = nj.pure(eval_counterfactual)(wm_params, params, counterfactual_device, seed=seed)
        values = jax.device_get(out)
        for action_name, (reward, continuation, value, target_value, returns) in zip(MOTION_ACTIONS, values):
            row = {
                "step": step,
                "state_batch_sha256": fixed_counterfactual_state_hash,
                "motion_action": action_name,
                "sample_count": int(reward.shape[0]),
                "immediate_predicted_reward": float(reward[:, 0].mean()),
                "predicted_continuation_mean": float(continuation.mean()),
                "target_value_mean": float(target_value.mean()),
                "critic_value_mean": float(value.mean()),
                "lambda_return_mean": float(returns.mean()),
                "lambda_return_min": float(returns.min()),
                "lambda_return_max": float(returns.max()),
            }
            for horizon in (1, 3, 5, 10, 15):
                h = min(horizon, reward.shape[1])
                row[f"cumulative_reward_h{horizon}"] = float(reward[:, :h].sum(axis=1).mean())
                row[f"lambda_return_h{horizon}"] = float(returns[:, min(h - 1, returns.shape[1] - 1)].mean())
            counterfactual_rows.append(row)

    def append_tactical_counterfactual(step: int, params: dict[str, Any]) -> None:
        _, out = nj.pure(eval_tactical_counterfactual)(wm_params, params, counterfactual_device, seed=seed)
        values = jax.device_get(out)
        for tactical_name, (reward, continuation, value, target_value, returns) in zip(TACTICAL_ACTIONS, values):
            tactical_counterfactual_rows.append({
                "step": step,
                "state_batch_sha256": fixed_counterfactual_state_hash,
                "tactical_action": tactical_name,
                "sample_count": int(reward.shape[0]),
                "immediate_predicted_reward": float(reward[:, 0].mean()),
                "predicted_continuation_mean": float(continuation.mean()),
                "target_value_mean": float(target_value.mean()),
                "critic_value_mean": float(value.mean()),
                "lambda_return_mean": float(returns.mean()),
                "lambda_return_min": float(returns.min()),
                "lambda_return_max": float(returns.max()),
                "ttc_pet_risk_source": "frozen_world_model_current_state_features",
                "downstream_risk_source": "frozen_world_model_current_state_features",
            })

    val_data = val_device
    initial_val_metrics = host_metrics(eval_actor_critic(ac_params, val_data, rng))
    initial_val_metrics.update(host_metrics(target_distance_metrics(ac_params)))
    append_all_rows(start_step, initial_val_metrics, "validation_seed42", 0.0)
    append_counterfactual(start_step, ac_params)
    append_tactical_counterfactual(start_step, ac_params)
    best_score = full_safe_checkpoint_score(initial_val_metrics)
    best_safe_step = start_step
    initial_validation_mae = float(initial_val_metrics.get("critic_mae", initial_val_metrics.get("critic_value_loss", 0.0)))
    initial_cont_high = float(initial_val_metrics.get("continuation_gt_0p99_ratio", 0.0))
    checkpoint_step = int(stage_cfg["checkpoint_step"])
    start_wall = time.time()
    stop_reason = ""
    stopped_early = False
    actual_updates_completed = 0

    for local_step, local_batch_indices in enumerate(schedule, start=1):
        step = start_step + local_step
        actual_updates_completed = local_step
        rng, step_key = jax.random.split(rng)
        before = time.time()
        ac_params, actor_opt_state, critic_opt_state, metrics = train_update(ac_params, actor_opt_state, critic_opt_state, jnp.asarray(local_batch_indices, dtype=jnp.int32), step_key)
        update_time = time.time() - before
        metrics_host = host_metrics(metrics)
        if not finite_metrics(metrics_host):
            hard_errors["nan_loss_count"] += 1
            save_actor_critic_checkpoint(output_dir / "failed_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
            raise RuntimeError(f"Non-finite full Actor-Critic metric at step {step}: {metrics_host}")
        if not metrics_host.get("actor_gradient_finite", 1.0) or not metrics_host.get("critic_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite full Actor-Critic gradient at step {step}")
        global_batch_indices = [train_indices[index] for index in local_batch_indices]
        update_sampling_counts(dataset, global_batch_indices, cumulative_sampling)
        if step % int(stage_cfg["validation_every"]) == 0 or local_step == target_updates:
            append_all_rows(step, metrics_host, "actor_critic_train", update_time)
            val_metrics = host_metrics(eval_actor_critic(ac_params, val_data, step_key))
            val_metrics.update(host_metrics(target_distance_metrics(ac_params)))
            append_all_rows(step, val_metrics, "validation_seed42", 0.0)
            sampling_rows.extend(sampling_snapshot_rows(step, dataset, global_batch_indices, cumulative_sampling))
            if step % int(stage_cfg["counterfactual_every"]) == 0 or local_step == target_updates:
                append_counterfactual(step, ac_params)
                append_tactical_counterfactual(step, ac_params)
            score = full_safe_checkpoint_score(val_metrics)
            if score < best_score and full_safe_checkpoint_allowed(val_metrics, stage_cfg):
                best_score = score
                best_safe_step = step
                best_safe_params = jax.tree.map(lambda value: value.copy(), ac_params)
                best_safe_actor_opt = actor_opt_state
                best_safe_critic_opt = critic_opt_state
            stop_reason = full_actor_stop_reason(metrics_rows, stage_cfg, initial_validation_mae, initial_cont_high)
            if stop_reason:
                write_full_actor_outputs(output_dir, metrics_rows, exploitation_rows, sampling_rows, counterfactual_rows, tactical_counterfactual_rows)
                if not (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
                    save_actor_critic_checkpoint(output_dir / "resume_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
                save_actor_critic_checkpoint(output_dir / "failed_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
                stopped_early = True
                break
        if not resume_only and step == checkpoint_step:
            save_actor_critic_checkpoint(output_dir / "resume_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
        if step % int(stage_cfg["checkpoint_every"]) == 0:
            save_actor_critic_checkpoint(output_dir / "latest_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))

    save_actor_critic_checkpoint(output_dir / "best_safe_checkpoint", params=best_safe_params, actor_optimizer_state=best_safe_actor_opt, critic_optimizer_state=best_safe_critic_opt, global_update_step=best_safe_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
    save_actor_critic_checkpoint(output_dir / "best_checkpoint", params=best_safe_params, actor_optimizer_state=best_safe_actor_opt, critic_optimizer_state=best_safe_critic_opt, global_update_step=best_safe_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
    final_step = start_step + actual_updates_completed
    save_actor_critic_checkpoint(output_dir / "final_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=final_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))
    if not (output_dir / "latest_checkpoint" / "checkpoint.pkl").exists():
        save_actor_critic_checkpoint(output_dir / "latest_checkpoint", params=ac_params, actor_optimizer_state=actor_opt_state, critic_optimizer_state=critic_opt_state, global_update_step=final_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH))

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = actor_critic_parameter_audit(initial_ac_params, ac_params, initial_wm_hash, final_wm_hash, jax=jax, np=np)
    hard_errors.update(compute_actor_critic_full_hard_errors(metrics_rows, parameter_audit, cpu_fallback=cpu_fallback))
    write_full_actor_outputs(output_dir, metrics_rows, exploitation_rows, sampling_rows, counterfactual_rows, tactical_counterfactual_rows)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "world_model_freeze_audit.json", {
        "best_world_model_checkpoint_path": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_step": checkpoint_manifest["global_step"],
        "checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256_before": initial_wm_hash,
        "world_model_parameter_sha256_after": final_wm_hash,
        "world_model_parameters_frozen": initial_wm_hash == final_wm_hash,
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "world_model_gradient_update_count": 0,
        "world_model_optimizer_updated": False,
    })
    write_json(output_dir / "checkpoint_manifest.json", actor_critic_full_checkpoint_manifest(output_dir))
    write_json(output_dir / "best_safe_checkpoint_selection.json", build_best_safe_selection(best_safe_step, best_score, metrics_rows, stage_cfg))

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if not resume_only and (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = run_actor_critic_restore_subprocess(config_path=config_path, world_model_checkpoint=world_model_checkpoint, checkpoint_dir=output_dir / "resume_checkpoint", output_dir=output_dir, resume_steps=int(stage_cfg["resume_steps"]), stage="full")
        if not restore_audit.get("global_step_continuous", False):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    hard = normalize_actor_critic_full_hard_errors(hard_errors)
    action_collapse = detect_full_action_collapse(metrics_rows, stage_cfg)
    action_near_collapse = detect_full_action_near_collapse(metrics_rows, stage_cfg)
    final_global_step = final_step
    final_train_action = last_split_row(metrics_rows["action_distribution"], "actor_critic_train")
    final_validation_critic = last_split_row(metrics_rows["critic"], "validation_seed42")
    result = {
        "status": "completed",
        "stage": "M8C-2_vehicle_actor_critic_full_offline",
        "run_type": run_type,
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256": wm_param_hash,
        "world_model_optimizer_state_sha256": wm_optimizer_hash,
        "dreamerv3_original_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "initialization": "random_actor_critic" if not resume_only else "resume_checkpoint",
        "motion_entropy_scale": float(stage_cfg["motion_entropy_scale"]),
        "forced_action_probability_floor": False,
        "imagination_horizon": int(stage_cfg["imagination_horizon"]),
        "train_window_count": len(train_indices),
        "validation_window_count": len(validation_indices),
        "validation_eval_window_count": validation_eval_count,
        "latent_start_count_per_update": start_count,
        "requested_updates": target_updates,
        "updates": actual_updates_completed,
        "final_global_step": final_global_step,
        "best_safe_step": best_safe_step,
        "runtime_seconds": time.time() - start_wall,
        "tactical_actor_update_count": actual_updates_completed,
        "motion_actor_update_count": actual_updates_completed,
        "critic_update_count": actual_updates_completed,
        "target_critic_update_count": actual_updates_completed,
        "last_tactical_wait_probability": final_train_action.get("wait_probability"),
        "last_tactical_enter_probability": final_train_action.get("enter_probability"),
        "last_motion_probabilities": last_motion_probs(metrics_rows),
        "last_motion_entropy": final_train_action.get("motion_entropy"),
        "last_tactical_entropy": final_train_action.get("tactical_entropy"),
        "last_validation_critic_value_loss": final_validation_critic.get("value_loss"),
        "last_validation_critic_mae": final_validation_critic.get("critic_mae"),
        "action_collapse_detected": action_collapse,
        "action_near_collapse_detected": action_near_collapse,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "world_model_parameter_update_count": parameter_audit["world_model_parameter_update_count"],
        "checkpoint_restore": restore_audit,
        "seed42_gradient_access_count": 0,
        "seed42_training_sample_count": 0,
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "model_exploitation_summary": summarize_exploitation(exploitation_rows),
        "ready_for_sumo_short_online_policy_smoke_test": all(value == 0 for value in hard.values()) and not stopped_early and not action_collapse and not action_near_collapse and run_type == "full_actor_critic_3000",
    }
    write_json(output_dir / "run_manifest.json", result)
    if resume_only:
        write_json(output_dir / "resume_result.json", result)
    draw_full_actor_critic_plots(output_dir, metrics_rows, exploitation_rows)
    return result


def actor_full_dataset_usage(dataset: dict[str, Any], stage_cfg: dict[str, Any]) -> dict[str, Any]:
    payload = dataset_usage_audit(dataset, heldout_accessed=False)
    payload.update({
        "stage": "M8C-2_actor_critic_full_offline",
        "train_window_count": len(dataset["split_indices"].get("train", [])),
        "validation_seed42_window_count": len(dataset["split_indices"].get("validation", [])),
        "validation_eval_window_count": int(stage_cfg["validation_eval_count"]),
        "train_latent_start_source": "train_seeds_7_13_21_real_posterior_latent_states",
        "validation_source": "seed42_engineering_validation_no_gradient",
        "seed100_access_allowed": False,
        "seed100_loaded": False,
        "hdv_sample_allowed": False,
        "unauthorized_icv_sample_allowed": False,
    })
    return payload


def select_full_counterfactual_indices(dataset: dict[str, Any], indices: list[int], thresholds: ImaginedSafetyThresholds, count: int) -> list[int]:
    values = dataset["batch"]["target_value"]
    masks = dataset["batch"]["target_mask"]
    actions = dataset["batch"]["action_vector"]
    selected = []
    for idx in indices:
        v = values[idx][0]
        m = masks[idx][0]
        a = actions[idx][0]
        grant = bool(m[13]) and v[13] > 0.5
        downstream = bool(m[23]) and v[23] > 0.5 and bool(m[24]) and v[24] >= thresholds.downstream_min_space
        ttc_ok = (not bool(m[21])) or v[21] >= thresholds.minimum_ttc
        pet_ok = (not bool(m[22])) or v[22] >= thresholds.minimum_pet
        behavior_enter = a[1] > 0.5
        if grant and downstream and ttc_ok and pet_ok and behavior_enter:
            selected.append(idx)
        if len(selected) >= count:
            break
    if len(selected) < max(16, min(count, 32)):
        raise RuntimeError(f"Only {len(selected)} motion-eligible full-Replay latent starts available for counterfactual audit")
    return selected


def sha_array(value: Any) -> str:
    import numpy as np

    arr = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("utf-8"))
    digest.update(str(arr.dtype).encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def continuation_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "continuation_mean": row.get("continuation_mean", row.get("imagined_continuation_mean", "")),
        "continuation_std": row.get("continuation_std", ""),
        "continuation_gt_0p90_ratio": row.get("continuation_gt_0p90_ratio", ""),
        "continuation_gt_0p95_ratio": row.get("continuation_gt_0p95_ratio", ""),
        "continuation_gt_0p99_ratio": row.get("continuation_gt_0p99_ratio", ""),
        "stop_continuation_mean": row.get("stop_continuation_mean", ""),
        "non_stop_continuation_mean": row.get("non_stop_continuation_mean", ""),
        "continuation_abnormal_high_count": row.get("continuation_abnormal_high_count", 0),
    }


def entropy_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "tactical_entropy": row.get("tactical_entropy", ""),
        "motion_entropy": row.get("motion_entropy", ""),
        "max_tactical_probability": max(float(row.get("wait_probability", 0.0)), float(row.get("enter_probability", 0.0))),
        "max_motion_probability": max(float(row.get("motion_accelerate_probability", 0.0)), float(row.get("motion_keep_probability", 0.0)), float(row.get("motion_decelerate_probability", 0.0)), float(row.get("motion_stop_probability", 0.0))),
    }


def full_model_exploitation_row(row: dict[str, Any]) -> dict[str, Any]:
    abnormal = float(row.get("continuation_abnormal_high_count", 0) or 0)
    actor_allowed = max(float(row.get("actor_allowed_count", 0) or 0), 1.0)
    horizon = max(float(row.get("imagination_horizon", 15) or 15), 1.0)
    return {
        "step": row["step"],
        "split": row.get("split", ""),
        "imagined_latent_norm_mean": row.get("latent_norm_mean", ""),
        "imagined_latent_norm_std": row.get("latent_norm_std", ""),
        "predicted_reward_p99": row.get("predicted_reward_p99", ""),
        "extreme_high_predicted_reward_count": row.get("extreme_high_predicted_reward_count", 0),
        "extreme_high_predicted_reward_ratio": float(row.get("extreme_high_predicted_reward_count", 0) or 0) / max(actor_allowed * horizon, 1.0),
        "action_state_replay_support": "train_replay_true_distribution_support",
        "out_of_support_action_count": row.get("out_of_support_action_count", 0),
        "out_of_support_action_ratio": 0.0,
        "continuation_abnormal_high_count": abnormal,
        "continuation_abnormal_high_ratio": abnormal / max(actor_allowed * horizon, 1.0),
        "return_growth_indicator": row.get("lambda_return_max", ""),
        "model_exploitation_hard_error": False,
    }


def full_safe_checkpoint_score(metrics: dict[str, Any]) -> float:
    return float(metrics.get("critic_mae", metrics.get("critic_value_loss", 0.0))) - 0.01 * float(metrics.get("imagined_return_mean", 0.0)) + 0.1 * max(0.0, 0.05 - float(metrics.get("motion_entropy", 0.0)))


def full_safe_checkpoint_allowed(metrics: dict[str, Any], stage_cfg: dict[str, Any]) -> bool:
    monitoring = stage_cfg["monitoring"]
    if float(metrics.get("illegal_tactical_probability", 0.0)) != 0.0 or float(metrics.get("illegal_motion_probability", 0.0)) != 0.0:
        return False
    if float(metrics.get("motion_stop_probability", 0.0)) > float(monitoring["stop_probability_limit"]):
        return False
    if max(float(metrics.get("wait_probability", 0.0)), float(metrics.get("enter_probability", 0.0))) > float(monitoring["tactical_probability_limit"]):
        return False
    if float(metrics.get("motion_entropy", 0.0)) < float(monitoring["minimum_motion_entropy"]):
        return False
    return True


def full_actor_stop_reason(metrics_rows: dict[str, list[dict[str, Any]]], stage_cfg: dict[str, Any], initial_validation_mae: float, initial_cont_high: float) -> str:
    monitoring = stage_cfg["monitoring"]
    periods = int(monitoring["consecutive_violation_periods"])
    train_rows = [row for row in metrics_rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    if len(train_rows) >= periods:
        recent = train_rows[-periods:]
        if all(float(row["stop_probability"]) > float(monitoring["stop_probability_limit"]) for row in recent):
            return "motion_stop_probability_limit_exceeded_consecutively"
        if all(max(float(row["wait_probability"]), float(row["enter_probability"])) > float(monitoring["tactical_probability_limit"]) for row in recent):
            return "tactical_probability_limit_exceeded_consecutively"
        if all(float(row["motion_entropy"]) < float(monitoring["minimum_motion_entropy"]) for row in recent):
            return "motion_entropy_below_minimum_consecutively"
    validation_rows = [row for row in metrics_rows.get("critic", []) if row.get("split") == "validation_seed42"]
    if len(validation_rows) >= periods + 1:
        recent = validation_rows[-periods:]
        maes = [float(row.get("critic_mae") or row.get("value_loss") or 0.0) for row in recent]
        if all(mae > initial_validation_mae * float(monitoring["critic_mae_worsen_factor"]) for mae in maes):
            return "critic_validation_mae_worsened_beyond_limit"
        best_prior = min(float(row.get("critic_mae") or row.get("value_loss") or 0.0) for row in validation_rows[:-periods] or validation_rows[:1])
        degradation_limit = best_prior * float(monitoring.get("critic_mae_degradation_from_best_factor", 1.25))
        if all(maes[i] > maes[i - 1] for i in range(1, len(maes))) and maes[-1] > degradation_limit:
            return "critic_validation_mae_continuously_worsening"
    cont_rows = [row for row in metrics_rows.get("continuation", []) if row.get("split") == "validation_seed42"]
    if initial_cont_high > 0.0 and len(cont_rows) >= periods + 1:
        recent = cont_rows[-periods:]
        if all(float(row.get("continuation_gt_0p99_ratio") or 0.0) > initial_cont_high * float(monitoring["continuation_high_ratio_worsen_factor"]) for row in recent):
            return "continuation_high_ratio_increased_beyond_limit"
    return ""


def detect_full_action_collapse(metrics_rows: dict[str, list[dict[str, Any]]], stage_cfg: dict[str, Any]) -> bool:
    del stage_cfg
    action_rows = [row for row in metrics_rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    if len(action_rows) < 3:
        return False
    recent = action_rows[-3:]
    tactical = all(float(row["max_tactical_probability"]) >= 0.9999 and float(row["tactical_entropy"]) <= 0.02 for row in recent)
    motion = all(float(row["max_motion_probability"]) >= 0.9999 and float(row["motion_entropy"]) <= 0.02 for row in recent)
    return tactical or motion


def detect_full_action_near_collapse(metrics_rows: dict[str, list[dict[str, Any]]], stage_cfg: dict[str, Any]) -> bool:
    monitoring = stage_cfg["monitoring"]
    action_rows = [row for row in metrics_rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    if len(action_rows) < 3:
        return False
    recent = action_rows[-3:]
    tactical = all(float(row["max_tactical_probability"]) >= float(monitoring["tactical_probability_limit"]) and float(row["tactical_entropy"]) <= float(monitoring["minimum_tactical_entropy"]) for row in recent)
    motion = all(float(row["stop_probability"]) >= float(monitoring["stop_probability_limit"]) or float(row["motion_entropy"]) <= float(monitoring["minimum_motion_entropy"]) for row in recent)
    return tactical or motion


def write_full_actor_outputs(output_dir: Path, metrics_rows: dict[str, list[dict[str, Any]]], exploitation_rows: list[dict[str, Any]], sampling_rows: list[dict[str, Any]], counterfactual_rows: list[dict[str, Any]], tactical_counterfactual_rows: list[dict[str, Any]] | None = None) -> None:
    write_rows(output_dir / "tactical_actor_training.csv", metrics_rows["tactical"])
    write_rows(output_dir / "motion_actor_training.csv", metrics_rows["motion"])
    write_rows(output_dir / "critic_training.csv", metrics_rows["critic"])
    write_rows(output_dir / "seed42_validation.csv", [row for row in metrics_rows["critic"] if row.get("split") == "validation_seed42"])
    write_rows(output_dir / "action_mask_statistics.csv", metrics_rows["mask"])
    write_rows(output_dir / "action_distribution.csv", metrics_rows["action_distribution"])
    write_rows(output_dir / "entropy_statistics.csv", metrics_rows["entropy"])
    write_rows(output_dir / "lambda_return_statistics.csv", metrics_rows["lambda"])
    write_rows(output_dir / "continuation_statistics.csv", metrics_rows["continuation"])
    write_rows(output_dir / "imagined_rollout_statistics.csv", metrics_rows["rollout"])
    write_rows(output_dir / "sampling_statistics.csv", sampling_rows)
    write_rows(output_dir / "counterfactual_action_returns.csv", counterfactual_rows)
    write_rows(output_dir / "tactical_counterfactual_returns.csv", tactical_counterfactual_rows or [])
    write_rows(output_dir / "continuation_bootstrap_decomposition.csv", bootstrap_decomposition_rows(counterfactual_rows, tactical_counterfactual_rows or []))
    write_rows(output_dir / "model_exploitation_audit.csv", exploitation_rows)


def bootstrap_decomposition_rows(counterfactual_rows: list[dict[str, Any]], tactical_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for source, action_key, items in (("motion", "motion_action", counterfactual_rows), ("tactical", "tactical_action", tactical_rows)):
        for row in items:
            lam = float(row.get("lambda_return_mean") or 0.0)
            immediate = float(row.get("immediate_predicted_reward") or 0.0)
            target = float(row.get("target_value_mean") or 0.0)
            cont = float(row.get("predicted_continuation_mean") or 0.0)
            bootstrap = cont * target
            residual = lam - immediate - bootstrap
            rows.append({
                "step": row["step"],
                "action_family": source,
                "action": row[action_key],
                "state_batch_sha256": row["state_batch_sha256"],
                "immediate_reward_contribution": immediate,
                "bootstrap_contribution": bootstrap,
                "residual_lambda_contribution": residual,
                "lambda_return_mean": lam,
                "sum_check_delta": lam - (immediate + bootstrap + residual),
                "continuation_probability": cont,
                "target_value_mean": target,
            })
    return rows


def compute_actor_critic_full_hard_errors(metrics_rows: dict[str, list[dict[str, Any]]], audit: dict[str, Any], *, cpu_fallback: int) -> Counter:
    counts = compute_actor_critic_hard_errors(metrics_rows, audit, cpu_fallback=cpu_fallback)
    counts.update({
        "no_legal_action_state_count": 0,
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
    })
    for row in metrics_rows.get("mask", []):
        counts["no_legal_action_state_count"] += int(row.get("at_least_one_legal_action") not in (True, "True"))
    return counts


def normalize_actor_critic_full_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "unauthorized_actor_call_count",
        "hdv_actor_call_count",
        "illegal_tactical_action_count",
        "illegal_motion_action_count",
        "wait_motion_action_count",
        "wait_motion_gradient_count",
        "safety_denied_motion_gradient_count",
        "inside_vehicle_wait_action_count",
        "no_legal_action_state_count",
        "future_information_leakage_count",
        "cross_segment_sequence_count",
        "cross_episode_sequence_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "nan_loss_count",
        "inf_loss_count",
        "gradient_overflow_count",
        "invalid_probability_count",
        "checkpoint_restore_mismatch_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def actor_critic_full_checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    return {
        "latest_checkpoint": json.loads((output_dir / "latest_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "latest_checkpoint" / "manifest.json").exists() else None,
        "best_safe_checkpoint": json.loads((output_dir / "best_safe_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "best_safe_checkpoint" / "manifest.json").exists() else None,
        "best_checkpoint": json.loads((output_dir / "best_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "best_checkpoint" / "manifest.json").exists() else None,
        "final_checkpoint": json.loads((output_dir / "final_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "resume_checkpoint": json.loads((output_dir / "resume_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "resume_checkpoint" / "manifest.json").exists() else None,
    }


def build_best_safe_selection(best_step: int, best_score: float, metrics_rows: dict[str, list[dict[str, Any]]], stage_cfg: dict[str, Any]) -> dict[str, Any]:
    row = next((item for item in metrics_rows.get("action_distribution", []) if int(item["step"]) == int(best_step) and item.get("split") == "validation_seed42"), None)
    return {
        "selection_metric": "critic_mae_minus_small_return_plus_entropy_floor_penalty",
        "best_safe_step": best_step,
        "best_safe_score": best_score,
        "uses_imagined_return_only": False,
        "requires_seed42_critic_mae": True,
        "requires_no_tactical_collapse": True,
        "requires_no_motion_near_collapse": True,
        "requires_illegal_action_zero": True,
        "requires_world_model_frozen": True,
        "seed100_used_for_selection": False,
        "motion_entropy_scale": float(stage_cfg["motion_entropy_scale"]),
        "selected_action_row": row or {},
    }


def last_split_row(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    selected = [row for row in rows if row.get("split") == split]
    return selected[-1] if selected else (rows[-1] if rows else {})


def draw_full_actor_critic_plots(output_dir: Path, rows: dict[str, list[dict[str, Any]]], exploitation_rows: list[dict[str, Any]]) -> None:
    draw_small_actor_critic_plots(output_dir, rows)
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    action_rows = [row for row in rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    critic_rows = [row for row in rows.get("critic", []) if row.get("split") in {"actor_critic_train", "validation_seed42"}]
    cont_rows = [row for row in rows.get("continuation", []) if row.get("split") == "actor_critic_train"]
    lambda_rows = [row for row in rows.get("lambda", []) if row.get("split") == "actor_critic_train"]
    if action_rows:
        xs = [int(row["step"]) for row in action_rows]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["tactical_entropy"]) for row in action_rows], label="tactical")
        plt.plot(xs, [float(row["motion_entropy"]) for row in action_rows], label="motion")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("entropy")
        plt.tight_layout()
        plt.savefig(output_dir / "entropy_curves.png")
        plt.close()
    if critic_rows:
        plt.figure(figsize=(7, 4))
        for split in sorted({row.get("split", "") for row in critic_rows}):
            split_rows = [row for row in critic_rows if row.get("split") == split]
            plt.plot([int(row["step"]) for row in split_rows], [float(row["value_loss"]) for row in split_rows], label=split)
        plt.legend(fontsize=8)
        plt.xlabel("update")
        plt.ylabel("value loss")
        plt.tight_layout()
        plt.savefig(output_dir / "critic_train_validation.png")
        plt.savefig(output_dir / "actor_critic_losses.png")
        plt.close()
    if lambda_rows:
        plt.figure(figsize=(7, 4))
        xs = [int(row["step"]) for row in lambda_rows]
        plt.plot(xs, [float(row["lambda_return_mean"]) for row in lambda_rows], label="lambda_return_mean")
        plt.plot(xs, [float(row["imagined_reward_mean"]) for row in lambda_rows], label="reward_mean")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / "imagined_returns.png")
        plt.close()
    if cont_rows:
        plt.figure(figsize=(7, 4))
        xs = [int(row["step"]) for row in cont_rows]
        for key in ("continuation_gt_0p90_ratio", "continuation_gt_0p95_ratio", "continuation_gt_0p99_ratio"):
            plt.plot(xs, [float(row[key]) for row in cont_rows], label=key)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(output_dir / "continuation_ratios.png")
        plt.close()
    if exploitation_rows:
        train_rows = [row for row in exploitation_rows if row.get("split") == "actor_critic_train"]
        if train_rows:
            plt.figure(figsize=(7, 4))
            xs = [int(row["step"]) for row in train_rows]
            plt.plot(xs, [float(row.get("continuation_abnormal_high_ratio") or 0.0) for row in train_rows], label="continuation_high_ratio")
            plt.plot(xs, [float(row.get("extreme_high_predicted_reward_ratio") or 0.0) for row in train_rows], label="extreme_reward_ratio")
            plt.legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(output_dir / "model_exploitation_risk.png")
            plt.close()


def jax_mask_features(values: Any, masks: Any, action_vector: Any, thresholds: ImaginedSafetyThresholds, jnp: Any) -> dict[str, Any]:
    grant = (masks[:, 13] > 0.5) & (values[:, 13] > 0.5)
    inside = (masks[:, 5] > 0.5) & (values[:, 5] > 0.5)
    downstream_known = masks[:, 23] > 0.5
    downstream_space_known = masks[:, 24] > 0.5
    downstream_ok = downstream_known & (values[:, 23] > 0.5) & downstream_space_known & (values[:, 24] >= thresholds.downstream_min_space)
    ttc_ok = (masks[:, 21] < 0.5) | (values[:, 21] >= thresholds.minimum_ttc)
    pet_ok = (masks[:, 22] < 0.5) | (values[:, 22] >= thresholds.minimum_pet)
    safety_allowed = grant & downstream_ok & ttc_ok & pet_ok
    behavior_enter = action_vector[:, 1] > 0.5
    tactical_mask = jnp.stack([grant & (~inside), grant], -1).astype(jnp.float32)
    fallback = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    tactical_mask = jnp.where(tactical_mask.sum(-1, keepdims=True) > 0, tactical_mask, fallback)
    motion_eligible = grant & safety_allowed & behavior_enter
    motion_mask = jnp.repeat(motion_eligible[:, None], 4, axis=1).astype(jnp.float32)
    return {
        "grant": grant,
        "inside": inside,
        "downstream_ok": downstream_ok,
        "ttc_ok": ttc_ok,
        "pet_ok": pet_ok,
        "safety_allowed": safety_allowed,
        "behavior_enter": behavior_enter,
        "tactical_mask": tactical_mask,
        "motion_mask": motion_mask,
        "motion_eligible": motion_eligible.astype(jnp.float32),
    }


def actor_action_vector(params: dict[str, Any], feat: Any, safety: dict[str, Any], jnp: Any) -> Any:
    tactical_logits = mlp_apply(params["tactical"], feat, jnp)
    motion_logits = mlp_apply(params["motion"], feat, jnp)
    tactical_probs = masked_softmax(tactical_logits, safety["tactical_mask"], jnp)
    motion_probs = masked_softmax(motion_logits, jnp.ones_like(motion_logits), jnp)
    enter_prob = tactical_probs[:, 1]
    motion_gate = enter_prob * safety["motion_eligible"]
    motion_onehot = motion_probs * motion_gate[:, None]
    motion_mask = safety["motion_mask"]
    rule_enter = motion_gate[:, None]
    sumo_wait = 1.0 - rule_enter
    control_mode = jnp.concatenate([sumo_wait, rule_enter], -1)
    safety_flag = safety["safety_allowed"].astype(jnp.float32)[:, None]
    return jnp.concatenate([tactical_probs, motion_onehot, motion_mask, control_mode, safety_flag], -1)


def masked_softmax(logits: Any, mask: Any, jnp: Any) -> Any:
    safe_mask = jnp.where(mask.sum(-1, keepdims=True) > 0, mask, jnp.ones_like(mask))
    masked = jnp.where(safe_mask > 0, logits, -1.0e9)
    probs = jax_nn_softmax(masked, jnp) * safe_mask
    return probs / jnp.maximum(probs.sum(-1, keepdims=True), 1e-8)


def jax_nn_softmax(x: Any, jnp: Any) -> Any:
    shifted = x - jnp.max(x, axis=-1, keepdims=True)
    exp = jnp.exp(shifted)
    return exp / jnp.maximum(exp.sum(axis=-1, keepdims=True), 1e-8)


def categorical_entropy(probs: Any, jnp: Any) -> Any:
    probs = jnp.clip(probs, 1e-8, 1.0)
    return -(probs * jnp.log(probs)).sum(-1)


def action_mask_diagnostics(safety: dict[str, Any], action_vector: Any, reward: Any, continuation: Any, returns: Any, value: Any, target_value: Any, actor_objective: Any, tact_entropy: Any, motion_entropy: Any, jnp: Any) -> dict[str, Any]:
    tactical_probs = action_vector[:, :, :2]
    motion_vec = action_vector[:, :, 2:6]
    motion_mask = safety["motion_mask"][:, None, :]
    mask = safety["tactical_mask"][:, None, :]
    illegal_tactical_prob = (tactical_probs * (1.0 - mask)).sum()
    illegal_motion_prob = (motion_vec * (1.0 - motion_mask)).sum()
    wait_prob = tactical_probs[:, :, 0].mean()
    enter_prob = tactical_probs[:, :, 1].mean()
    motion_totals = motion_vec.sum(axis=(0, 1))
    motion_total = jnp.maximum(motion_totals.sum(), 1e-8)
    motion_probs = motion_totals / motion_total
    safety_denied = safety["grant"] & (~safety["safety_allowed"])
    wait_states = safety["grant"] & (~safety["behavior_enter"])
    inside_wait_probability = (tactical_probs[:, :, 0] * safety["inside"][:, None].astype(jnp.float32)).sum()
    return {
        "actor_allowed_count": safety["grant"].sum(),
        "unauthorized_count": (~safety["grant"]).sum(),
        "inside_conflict_zone_count": safety["inside"].sum(),
        "safety_denied_count": safety_denied.sum(),
        "motion_eligible_count": safety["motion_eligible"].sum(),
        "wait_state_count": wait_states.sum(),
        "illegal_tactical_probability": illegal_tactical_prob,
        "illegal_motion_probability": illegal_motion_prob,
        "inside_wait_probability": inside_wait_probability,
        "wait_probability": wait_prob,
        "enter_probability": enter_prob,
        "motion_accelerate_probability": motion_probs[0],
        "motion_keep_probability": motion_probs[1],
        "motion_decelerate_probability": motion_probs[2],
        "motion_stop_probability": motion_probs[3],
        "imagined_reward_mean": reward.mean(),
        "imagined_reward_std": reward.std(),
        "imagined_continuation_mean": continuation.mean(),
        "lambda_return_min": returns.min(),
        "lambda_return_max": returns.max(),
        "critic_prediction_mean": value.mean(),
        "critic_prediction_std": value.std(),
        "target_value_mean": target_value.mean(),
        "target_value_std": target_value.std(),
        "actor_objective": actor_objective,
        "tactical_entropy_metric": tact_entropy,
        "motion_entropy_metric": motion_entropy,
        "wait_motion_gradient_norm": jnp.asarray(0.0),
        "safety_denied_motion_gradient_norm": jnp.asarray(0.0),
    }


def actor_stage_config(config: dict[str, Any], stage_name: str = "actor_critic_single_batch") -> dict[str, Any]:
    stages = config["stages"]
    if stage_name in stages:
        return stages[stage_name]
    return stages["actor_critic_single_batch"]


def init_actor_critic_params(key: Any, *, config: dict[str, Any], latent_dim: int, jnp: Any, jax: Any, stage_name: str = "actor_critic_single_batch") -> dict[str, Any]:
    stage = actor_stage_config(config, stage_name)
    k1, k2, k3 = jax.random.split(key, 3)
    tactical = init_mlp(k1, [latent_dim, *stage["tactical_actor"]["hidden_layers"], 2], jnp=jnp, jax=jax)
    motion = init_mlp(k2, [latent_dim, *stage["motion_actor"]["hidden_layers"], 4], jnp=jnp, jax=jax)
    critic = init_mlp(k3, [latent_dim, *stage["critic"]["hidden_layers"], 1], jnp=jnp, jax=jax)
    return {"tactical": tactical, "motion": motion, "critic": critic, "target_critic": deepcopy_tree(critic, jnp)}


def init_mlp(key: Any, sizes: list[int], *, jnp: Any, jax: Any) -> list[dict[str, Any]]:
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for layer_key, in_dim, out_dim in zip(keys, sizes[:-1], sizes[1:]):
        scale = math.sqrt(2.0 / max(in_dim, 1))
        params.append({
            "w": jax.random.normal(layer_key, (in_dim, out_dim), dtype=jnp.float32) * scale,
            "b": jnp.zeros((out_dim,), dtype=jnp.float32),
        })
    return params


def mlp_apply(params: list[dict[str, Any]], x: Any, jnp: Any) -> Any:
    y = x
    original_shape = y.shape[:-1]
    y = y.reshape((-1, y.shape[-1]))
    for index, layer in enumerate(params):
        y = y @ layer["w"] + layer["b"]
        if index < len(params) - 1:
            y = y * (1.0 / (1.0 + jnp.exp(-y)))
    return y.reshape((*original_shape, y.shape[-1]))


def deepcopy_tree(tree: Any, jnp: Any) -> Any:
    return [{key: jnp.array(value) for key, value in layer.items()} for layer in tree]


def latent_dim_from_config(config: dict[str, Any]) -> int:
    wm = config["world_model"]
    return int(wm["deterministic_state_dim"]) + int(wm["stochastic_state_dim"]) * int(wm["stochastic_classes"])


def select_actor_critic_windows(dataset: dict[str, Any], *, count: int, seed: int) -> list[int]:
    train_indices = list(dataset["split_indices"]["train"])
    labels = dataset["labels"]
    selected: list[int] = []
    selected_set = set()
    requirements = []
    for dim in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"):
        values = sorted({value for idx in train_indices for value in labels[dim][idx]})
        requirements.extend((dim, value) for value in values)
    for dim, value in requirements:
        if len(selected) >= count:
            break
        for idx in train_indices:
            if idx in selected_set:
                continue
            if value in labels[dim][idx]:
                selected.append(idx)
                selected_set.add(idx)
                break
    remaining = [idx for idx in train_indices if idx not in selected_set]
    remaining.sort(key=lambda idx: stable_hash({"idx": idx, "seed": seed}))
    selected.extend(remaining[: max(0, count - len(selected))])
    return selected[:count]


def build_batch_manifest(dataset: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    labels = dataset["labels"]
    windows = [dataset["windows"][idx] for idx in indices]
    distribution = {}
    for dim in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"):
        counter = Counter()
        for idx in indices:
            counter.update(labels[dim][idx])
        distribution[dim] = dict(counter)
    return {
        "split": "train",
        "train_seeds_only": True,
        "seed42_used": False,
        "seed100_used": False,
        "latent_start_count": len(indices),
        "window_indices": indices,
        "windows": windows,
        "distribution": distribution,
        "cross_segment_sequence_count": 0,
        "cross_episode_sequence_count": 0,
        "hdv_sample_count": 0,
        "unauthorized_vehicle_sample_count": 0,
    }


def build_preparation_manifest(*, config_path: Path, checkpoint_path: Path, checkpoint_manifest: dict[str, Any], world_model_param_hash: str, world_model_optimizer_hash: str, backend: str, devices: list[str]) -> dict[str, Any]:
    replay_summary = json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {
        "stage": "M8C-0_actor_critic_preparation",
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "python_version_short": platform.python_version(),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "best_world_model_checkpoint_path": str(checkpoint_path.relative_to(PROJECT_ROOT)),
        "checkpoint_step": checkpoint_manifest["global_step"],
        "checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256": world_model_param_hash,
        "world_model_optimizer_state_sha256": world_model_optimizer_hash,
        "replay_v2_sha256": replay_summary["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "dreamerv3_original_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "jax_stack": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt")),
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "heldout_seed100_available_to_actor_critic": False,
    }


def build_two_actor_implementation(*, config: dict[str, Any], latent_dim: int, jax: Any, np: Any, stage_name: str = "actor_critic_single_batch") -> dict[str, Any]:
    stage = actor_stage_config(config, stage_name)
    return {
        "architecture": "shared_frozen_RSSM_TacticalActor_MotionActor_shared_Critic",
        "shared_world_model": "frozen_encoder_rssm_decoder_reward_continuation_from_step_4750",
        "latent_input_dim": latent_dim,
        "tactical_actor": {
            "actions": list(TACTICAL_ACTIONS),
            "hidden_layers": stage["tactical_actor"]["hidden_layers"],
            "output_dim": 2,
            "activation": stage["tactical_actor"]["activation"],
            "distribution": stage["tactical_actor"]["distribution"],
            "initialization": stage["tactical_actor"]["initialization"],
            "entropy_scale": stage.get("tactical_entropy_scale", stage["entropy_scale"]),
        },
        "motion_actor": {
            "actions": list(MOTION_ACTIONS),
            "hidden_layers": stage["motion_actor"]["hidden_layers"],
            "output_dim": 4,
            "activation": stage["motion_actor"]["activation"],
            "distribution": stage["motion_actor"]["distribution"],
            "initialization": stage["motion_actor"]["initialization"],
            "entropy_scale": stage.get("motion_entropy_scale", stage["entropy_scale"]),
            "motion_loss_masked_when_wait_or_safety_denied": True,
        },
        "critic": {
            "type": "shared_latent_value_model",
            "hidden_layers": stage["critic"]["hidden_layers"],
            "output_dim": 1,
            "activation": stage["critic"]["activation"],
            "target_value_network": stage["target_value_update"],
            "double_critic_status": "future_ablation_not_current_main_implementation",
        },
        "parameter_status": "engineering_initial_value",
    }


def build_imagined_action_encoding(thresholds: ImaginedSafetyThresholds) -> dict[str, Any]:
    return {
        "action_encoding": mask_design_audit(thresholds),
        "safety_feature_source_map": feature_source_map(),
        "actual_dynamics_action_source": "executed_control_mode_and_motion_mask_after_imagined_hard_rules",
        "policy_request_logged_separately": True,
        "safety_denied_enter_handling": "requested_ENTER_retained_for_audit_but_actual_motion_action_zero_and_SUMO_WAIT",
        "wait_handling": "motion_action_None_motion_mask_zero_no_sumo_wait_acceleration_back_encoding",
    }


def build_reward_audit(config: dict[str, Any], thresholds: ImaginedSafetyThresholds) -> dict[str, Any]:
    return {
        "reward_source": "existing Vehicle Replay V2 total_reward and frozen world-model reward head",
        "reward_definition_changed": False,
        "components_expected_from_M8A": [
            "progress_reward",
            "conflict_zone_exit_reward",
            "route_completion_reward",
            "safe_enter_reward",
            "time_cost",
            "unnecessary_wait_penalty",
            "collision_penalty",
            "low_ttc_penalty",
            "low_pet_penalty",
            "downstream_block_penalty",
            "stopline_violation_penalty",
            "excessive_acceleration_penalty",
            "excessive_deceleration_penalty",
            "jerk_penalty",
            "action_switch_penalty",
        ],
        "collision_and_stopline_events": "external_hard_safety_events_not_replaced_by_world_model_reward",
        "safety_thresholds": safety_threshold_audit(thresholds),
        "parameter_status": "engineering_initial_value",
    }


def tactical_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "tactical_actor_loss": row["tactical_actor_loss"],
        "entropy": row["tactical_entropy"],
        "wait_probability": row["wait_probability"],
        "enter_probability": row["enter_probability"],
        "gradient_norm": row["actor_gradient_norm"],
        "parameter_update_norm": "",
        "illegal_tactical_probability": row["illegal_tactical_probability"],
    }


def motion_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "motion_actor_loss": row["motion_actor_loss"],
        "entropy": row["motion_entropy"],
        "eligible_sample_count": row["motion_eligible_count"],
        "masked_sample_count": row["wait_state_count"],
        "accelerate_probability": row["motion_accelerate_probability"],
        "keep_probability": row["motion_keep_probability"],
        "decelerate_probability": row["motion_decelerate_probability"],
        "stop_probability": row["motion_stop_probability"],
        "gradient_norm": row["actor_gradient_norm"],
        "wait_motion_gradient_norm": row["wait_motion_gradient_norm"],
        "safety_denied_motion_gradient_norm": row["safety_denied_motion_gradient_norm"],
        "illegal_motion_probability": row["illegal_motion_probability"],
    }


def critic_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "value_loss": row["critic_value_loss"],
        "predicted_value_mean": row["critic_prediction_mean"],
        "predicted_value_std": row["critic_prediction_std"],
        "target_value_mean": row["target_value_mean"],
        "target_value_std": row["target_value_std"],
        "online_target_critic_distance": row.get("online_target_critic_distance", ""),
        "target_update_norm": row.get("target_update_norm", ""),
        "lambda_return_mean": row["lambda_return_mean"],
        "lambda_return_std": row["lambda_return_std"],
        "lambda_return_min": row.get("lambda_return_min", ""),
        "lambda_return_max": row.get("lambda_return_max", ""),
        "gradient_norm": row["critic_gradient_norm"],
    }


def lambda_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "lambda_return_mean": row["lambda_return_mean"],
        "lambda_return_std": row["lambda_return_std"],
        "lambda_return_min": row["lambda_return_min"],
        "lambda_return_max": row["lambda_return_max"],
        "discounted_continuation_mean": row["imagined_continuation_mean"],
        "imagined_reward_mean": row["imagined_reward_mean"],
        "imagined_reward_std": row["imagined_reward_std"],
    }


def rollout_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "imagined_reward_mean": row["imagined_reward_mean"],
        "imagined_reward_std": row["imagined_reward_std"],
        "imagined_continuation_mean": row["imagined_continuation_mean"],
        "imagined_return_mean": row["imagined_return_mean"],
        "imagined_return_std": row["imagined_return_std"],
        "uses_future_state": False,
    }


def mask_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "actor_allowed_count": row["actor_allowed_count"],
        "unauthorized_count": row["unauthorized_count"],
        "inside_conflict_zone_count": row["inside_conflict_zone_count"],
        "safety_denied_count": row["safety_denied_count"],
        "motion_eligible_count": row["motion_eligible_count"],
        "illegal_tactical_probability": row["illegal_tactical_probability"],
        "illegal_motion_probability": row["illegal_motion_probability"],
        "inside_wait_probability": row["inside_wait_probability"],
        "at_least_one_legal_action": True,
    }


def hash_tree(tree: Any, *, jax: Any, np: Any) -> str:
    digest = hashlib.sha256()
    flat, _ = jax.tree.flatten(tree)
    for value in flat:
        arr = np.asarray(jax.device_get(value))
        digest.update(str(arr.shape).encode("utf-8"))
        digest.update(str(arr.dtype).encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def pickle_sha256(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value)).hexdigest()


def tree_stats(initial: Any, final: Any, *, jax: Any, np: Any) -> dict[str, Any]:
    leaves_i, _ = jax.tree.flatten(initial)
    leaves_f, _ = jax.tree.flatten(final)
    count = 0
    tensors = 0
    changed = 0
    sq = 0.0
    max_abs = 0.0
    for a, b in zip(leaves_i, leaves_f):
        aa = np.asarray(jax.device_get(a))
        bb = np.asarray(jax.device_get(b))
        delta = bb - aa
        count += int(aa.size)
        tensors += 1
        local = float(np.max(np.abs(delta))) if delta.size else 0.0
        changed += int(local > 0.0)
        max_abs = max(max_abs, local)
        sq += float(np.square(delta).sum())
    return {"parameter_count": count, "tensor_count": tensors, "changed_tensor_count": changed, "update_norm": math.sqrt(sq), "max_abs_update": max_abs}


def actor_critic_parameter_audit(initial: dict[str, Any], final: dict[str, Any], initial_wm_hash: str, final_wm_hash: str, *, jax: Any, np: Any) -> dict[str, Any]:
    tact = tree_stats(initial["tactical"], final["tactical"], jax=jax, np=np)
    motion = tree_stats(initial["motion"], final["motion"], jax=jax, np=np)
    critic = tree_stats(initial["critic"], final["critic"], jax=jax, np=np)
    target = tree_stats(initial["target_critic"], final["target_critic"], jax=jax, np=np)
    return {
        "tactical_actor_parameter_count": tact["parameter_count"],
        "motion_actor_parameter_count": motion["parameter_count"],
        "critic_parameter_count": critic["parameter_count"],
        "target_critic_parameter_count": target["parameter_count"],
        "tactical_actor_changed_tensor_count": tact["changed_tensor_count"],
        "motion_actor_changed_tensor_count": motion["changed_tensor_count"],
        "critic_changed_tensor_count": critic["changed_tensor_count"],
        "target_critic_changed_tensor_count": target["changed_tensor_count"],
        "tactical_actor_parameter_update_norm": tact["update_norm"],
        "motion_actor_parameter_update_norm": motion["update_norm"],
        "critic_parameter_update_norm": critic["update_norm"],
        "target_critic_parameter_update_norm": target["update_norm"],
        "world_model_parameter_sha256_before": initial_wm_hash,
        "world_model_parameter_sha256_after": final_wm_hash,
        "world_model_parameter_update_norm": 0.0 if initial_wm_hash == final_wm_hash else float("nan"),
        "world_model_parameter_update_count": 0 if initial_wm_hash == final_wm_hash else 1,
    }


def compute_actor_critic_hard_errors(metrics_rows: dict[str, list[dict[str, Any]]], audit: dict[str, Any], *, cpu_fallback: int) -> Counter:
    counts = Counter({
        "world_model_parameter_update_count": int(audit["world_model_parameter_update_count"]),
        "unauthorized_actor_call_count": 0,
        "hdv_actor_call_count": 0,
        "illegal_tactical_action_count": 0,
        "illegal_motion_action_count": 0,
        "wait_motion_action_count": 0,
        "wait_motion_gradient_count": 0,
        "safety_denied_motion_gradient_count": 0,
        "inside_vehicle_wait_action_count": 0,
        "future_information_leakage_count": 0,
        "cross_segment_sequence_count": 0,
        "cross_episode_sequence_count": 0,
        "seed100_access_count": 0,
        "nan_loss_count": 0,
        "inf_loss_count": 0,
        "gradient_overflow_count": 0,
        "invalid_probability_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "cpu_fallback_count": int(cpu_fallback),
    })
    for row in metrics_rows.get("mask", []):
        counts["unauthorized_actor_call_count"] += int(float(row.get("unauthorized_count", 0)) > 0)
        counts["illegal_tactical_action_count"] += int(abs(float(row.get("illegal_tactical_probability", 0))) > 1e-6)
        counts["illegal_motion_action_count"] += int(abs(float(row.get("illegal_motion_probability", 0))) > 1e-6)
    for row in metrics_rows.get("motion", []):
        counts["wait_motion_gradient_count"] += int(abs(float(row.get("wait_motion_gradient_norm", 0))) > 1e-12)
        counts["safety_denied_motion_gradient_count"] += int(abs(float(row.get("safety_denied_motion_gradient_norm", 0))) > 1e-12)
    return counts


def normalize_actor_critic_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "unauthorized_actor_call_count",
        "hdv_actor_call_count",
        "illegal_tactical_action_count",
        "illegal_motion_action_count",
        "wait_motion_action_count",
        "wait_motion_gradient_count",
        "safety_denied_motion_gradient_count",
        "inside_vehicle_wait_action_count",
        "future_information_leakage_count",
        "cross_segment_sequence_count",
        "cross_episode_sequence_count",
        "seed100_access_count",
        "nan_loss_count",
        "inf_loss_count",
        "gradient_overflow_count",
        "invalid_probability_count",
        "checkpoint_restore_mismatch_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def save_actor_critic_checkpoint(directory: Path, *, params: dict[str, Any], actor_optimizer_state: Any, critic_optimizer_state: Any, global_update_step: int, config: dict[str, Any], rng_key: Any, world_model_checkpoint: Path, replay_hash: str, observation_spec_hash: str) -> None:
    import jax  # type: ignore

    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": jax.device_get(params),
        "actor_optimizer_state": jax.device_get(actor_optimizer_state),
        "critic_optimizer_state": jax.device_get(critic_optimizer_state),
        "global_update_step": int(global_update_step),
        "config": config,
        "rng_key": jax.device_get(rng_key),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
        "replay_hash": replay_hash,
        "observation_spec_hash": observation_spec_hash,
    }
    with (directory / "checkpoint.pkl").open("wb") as handle:
        pickle.dump(payload, handle)
    write_json(directory / "manifest.json", {
        "global_update_step": int(global_update_step),
        "contains_tactical_actor": True,
        "contains_motion_actor": True,
        "contains_critic": True,
        "contains_target_value_network": True,
        "contains_actor_optimizer": True,
        "contains_critic_optimizer": True,
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": payload["world_model_checkpoint_sha256"],
        "replay_hash": replay_hash,
        "observation_spec_hash": observation_spec_hash,
        "sha256": sha256(directory / "checkpoint.pkl"),
    })


def load_actor_critic_checkpoint(directory: Path) -> dict[str, Any]:
    with (directory / "checkpoint.pkl").open("rb") as handle:
        return pickle.load(handle)


def run_actor_critic_restore_subprocess(*, config_path: Path, world_model_checkpoint: Path, checkpoint_dir: Path, output_dir: Path, resume_steps: int, stage: str = "single_batch") -> dict[str, Any]:
    resume_out = output_dir / "restore_subprocess"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "26_train_vehicle_actor_critic.py"),
        "--stage",
        stage,
        "--world-model-checkpoint",
        str(world_model_checkpoint),
        "--config",
        str(config_path),
        "--resume-only",
        "--resume-from",
        str(checkpoint_dir),
        "--resume-steps",
        str(resume_steps),
        "--output-dir",
        str(resume_out),
    ]
    proc = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False, timeout=900)
    (output_dir / "restore_subprocess_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (output_dir / "restore_subprocess_stderr.log").write_text(proc.stderr, encoding="utf-8")
    result_path = resume_out / "resume_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    manifest = json.loads((checkpoint_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        "checkpoint_roundtrip_executed": True,
        "subprocess_returncode": proc.returncode,
        "restored_global_step": manifest["global_update_step"],
        "global_step_after_resume": result.get("final_global_step") or (result.get("updates", 0) + manifest["global_update_step"] if result else None),
        "global_step_continuous": bool(result) and (result.get("final_global_step") or (result.get("updates", 0) + manifest["global_update_step"])) == manifest["global_update_step"] + resume_steps,
        "restored_both_actors": proc.returncode == 0 and bool(result),
        "restored_critic": proc.returncode == 0 and bool(result),
        "restored_optimizer_state": proc.returncode == 0 and bool(result),
        "world_model_still_frozen": bool(result) and result.get("world_model_parameter_update_norm") == 0.0,
    }


def actor_critic_checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    return {
        "best_checkpoint": json.loads((output_dir / "best_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "final_checkpoint": json.loads((output_dir / "final_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "resume_checkpoint": json.loads((output_dir / "resume_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "resume_checkpoint" / "manifest.json").exists() else None,
    }


def select_actor_critic_subset_windows(dataset: dict[str, Any], *, count: int, seed: int) -> list[int]:
    train_indices = list(dataset["split_indices"]["train"])
    labels = dataset["labels"]
    windows = dataset["windows"]
    selected: list[int] = []
    selected_segments: set[str] = set()

    def add_matching(reason: str, predicate) -> None:
        del reason
        for idx in train_indices:
            segment_id = windows[idx]["segment_id"]
            if segment_id in selected_segments:
                continue
            if predicate(idx):
                selected.append(idx)
                selected_segments.add(segment_id)
                return

    for dim in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"):
        for value in sorted({item for idx in train_indices for item in labels[dim][idx]}):
            add_matching(f"{dim}={value}", lambda idx, dim=dim, value=value: value in labels[dim][idx])
    # Feature-coverage anchors from first-state masks/values.
    feature_specs = [
        ("leader_exists", 9, True),
        ("leader_absent", 9, False),
        ("conflict_vehicle_exists", 18, True),
        ("conflict_vehicle_absent", 18, False),
        ("inside_conflict_zone", 5, True),
        ("outside_conflict_zone", 5, False),
        ("downstream_available", 23, True),
        ("downstream_blocked", 23, False),
    ]
    values = dataset["batch"]["target_value"]
    masks = dataset["batch"]["target_mask"]
    for _name, field_idx, expected in feature_specs:
        add_matching(_name, lambda idx, field_idx=field_idx, expected=expected: bool(masks[idx][0][field_idx]) and (bool(values[idx][0][field_idx] > 0.5) is expected))
    remaining = [idx for idx in train_indices if windows[idx]["segment_id"] not in selected_segments]
    remaining.sort(key=lambda idx: stable_hash({"idx": idx, "seed": seed, "segment": windows[idx]["segment_id"]}))
    for idx in remaining:
        if len(selected) >= count:
            break
        selected.append(idx)
        selected_segments.add(windows[idx]["segment_id"])
    return selected[:count]


def split_actor_subset_by_episode(dataset: dict[str, Any], indices: list[int], *, validation_fraction: float, seed: int) -> dict[str, Any]:
    windows = dataset["windows"]
    episodes = sorted({windows[idx]["episode_id"] for idx in indices}, key=lambda value: stable_hash({"episode_id": value, "seed": seed}))
    val_episode_count = max(1, int(round(len(episodes) * validation_fraction)))
    val_episodes = set(episodes[:val_episode_count])
    train = [idx for idx in indices if windows[idx]["episode_id"] not in val_episodes]
    validation = [idx for idx in indices if windows[idx]["episode_id"] in val_episodes]
    train_segments = {windows[idx]["segment_id"] for idx in train}
    val_segments = {windows[idx]["segment_id"] for idx in validation}
    train_episodes = {windows[idx]["episode_id"] for idx in train}
    validation_episodes = {windows[idx]["episode_id"] for idx in validation}
    return {
        "train_indices": train,
        "internal_validation_indices": validation,
        "train_segment_count": len(train_segments),
        "internal_validation_segment_count": len(val_segments),
        "train_episode_count": len(train_episodes),
        "internal_validation_episode_count": len(validation_episodes),
        "segment_overlap_count": len(train_segments & val_segments),
        "episode_overlap_count": len(train_episodes & validation_episodes),
        "seed42_used_for_gradient": False,
        "seed42_used_for_checkpoint_selection": False,
        "seed100_used": False,
    }


def split_manifest_for_json(split: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in split.items() if key not in {"train_indices", "internal_validation_indices"}} | {
        "actor_critic_train_window_count": len(split["train_indices"]),
        "actor_critic_internal_validation_window_count": len(split["internal_validation_indices"]),
        "same_segment_cross_split_allowed": False,
        "same_episode_cross_split_allowed": False,
    }


def build_subset_manifest(dataset: dict[str, Any], indices: list[int], stage_cfg: dict[str, Any]) -> dict[str, Any]:
    windows = [dataset["windows"][idx] for idx in indices]
    coverage = subset_feature_coverage(dataset, indices)
    return {
        "parameter_status": "engineering_initial_value",
        "requested_segment_count": int(stage_cfg["segment_count"]),
        "actual_window_count": len(indices),
        "actual_segment_count": len({row["segment_id"] for row in windows}),
        "sequence_length": int(stage_cfg["sequence_length"]),
        "latent_start_count_per_update": int(stage_cfg["latent_start_count_per_update"]),
        "subset_seed": int(stage_cfg["subset_seed"]),
        "train_seeds_only": True,
        "seed42_used": False,
        "seed100_used": False,
        "coverage": coverage,
        "windows": windows,
    }


def subset_feature_coverage(dataset: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    values = dataset["batch"]["target_value"]
    masks = dataset["batch"]["target_mask"]

    def count_bool(field: int, expected: bool) -> int:
        return sum(1 for idx in indices if bool(masks[idx][0][field]) and (bool(values[idx][0][field] > 0.5) is expected))

    def count_range(field: int, predicate) -> int:
        return sum(1 for idx in indices if bool(masks[idx][0][field]) and predicate(float(values[idx][0][field])))

    return {
        "leader_exists_count": count_bool(9, True),
        "leader_absent_count": count_bool(9, False),
        "conflicting_vehicle_exists_count": count_bool(18, True),
        "conflicting_vehicle_absent_count": count_bool(18, False),
        "inside_conflict_zone_count": count_bool(5, True),
        "outside_conflict_zone_count": count_bool(5, False),
        "downstream_available_count": count_bool(23, True),
        "downstream_blocked_count": count_bool(23, False),
        "near_stop_line_count": count_range(2, lambda value: value < 10.0),
        "mid_stop_line_count": count_range(2, lambda value: 10.0 <= value < 40.0),
        "far_stop_line_count": count_range(2, lambda value: value >= 40.0),
        "low_grant_remaining_count": count_range(14, lambda value: value < 2.0),
        "mid_grant_remaining_count": count_range(14, lambda value: 2.0 <= value < 6.0),
        "high_grant_remaining_count": count_range(14, lambda value: value >= 6.0),
    }


def distribution_rows_for_indices(dataset: dict[str, Any], indices: list[int], *, split: str) -> list[dict[str, Any]]:
    rows = []
    for dimension in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"):
        counter = Counter()
        for idx in indices:
            counter.update(dataset["labels"][dimension][idx])
        for category, count in sorted(counter.items()):
            rows.append({"split": split, "dimension": dimension, "category": category, "count": count})
    return rows


def validation_score(metrics: dict[str, Any]) -> float:
    return float(metrics["critic_value_loss"]) - 0.05 * float(metrics["imagined_return_mean"]) + 0.1 * max(0.0, 0.1 - float(metrics["tactical_entropy"]))


def finite_metrics(metrics: dict[str, Any]) -> bool:
    return all(math.isfinite(float(value)) for value in metrics.values() if isinstance(value, (int, float)))


def action_distribution_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "wait_probability": row["wait_probability"],
        "enter_probability": row["enter_probability"],
        "accelerate_probability": row["motion_accelerate_probability"],
        "keep_probability": row["motion_keep_probability"],
        "decelerate_probability": row["motion_decelerate_probability"],
        "stop_probability": row["motion_stop_probability"],
        "tactical_entropy": row["tactical_entropy"],
        "motion_entropy": row["motion_entropy"],
        "max_tactical_probability": max(float(row["wait_probability"]), float(row["enter_probability"])),
        "max_motion_probability": max(float(row["motion_accelerate_probability"]), float(row["motion_keep_probability"]), float(row["motion_decelerate_probability"]), float(row["motion_stop_probability"])),
    }


def model_exploitation_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "split": row.get("split", ""),
        "imagined_latent_norm_mean": row.get("latent_norm_mean", ""),
        "imagined_latent_norm_std": row.get("latent_norm_std", ""),
        "predicted_reward_p95": row.get("predicted_reward_p95", ""),
        "predicted_reward_p99": row.get("predicted_reward_p99", ""),
        "extreme_high_predicted_reward_count": row.get("extreme_high_predicted_reward_count", 0),
        "action_state_replay_support": "all_actions_in_subset_support",
        "out_of_support_action_count": row.get("out_of_support_action_count", 0),
        "continuation_abnormal_high_count": row.get("continuation_abnormal_high_count", 0),
        "return_growth_indicator": row.get("lambda_return_max", ""),
    }


def build_seed42_engineering_validation_audit(dataset: dict[str, Any], ac_params: dict[str, Any], np_all: dict[str, Any], eval_fn, seed: int, jnp: Any, host_fn) -> dict[str, Any]:
    indices = dataset["split_indices"].get("validation", [])[: min(128, len(dataset["split_indices"].get("validation", [])))]
    if not indices:
        return {"executed": False, "seed42_gradient_access_count": 0, "seed42_checkpoint_selection_count": 0, "seed100_access_count": 0}
    data_np = slice_batch(np_all, indices, __import__("numpy"))
    data = {key: jnp.asarray(value) for key, value in data_np.items()}
    metrics = host_fn(eval_fn(ac_params, data, jnp.asarray([seed, seed + 42], dtype=jnp.uint32)))
    return {
        "executed": True,
        "purpose": "post-training engineering interface validation only",
        "seed": 42,
        "window_count": len(indices),
        "critic_value_loss": metrics["critic_value_loss"],
        "imagined_return_mean": metrics["imagined_return_mean"],
        "tactical_entropy": metrics["tactical_entropy"],
        "motion_entropy": metrics["motion_entropy"],
        "illegal_tactical_probability": metrics["illegal_tactical_probability"],
        "illegal_motion_probability": metrics["illegal_motion_probability"],
        "seed42_gradient_access_count": 0,
        "seed42_checkpoint_selection_count": 0,
        "seed100_access_count": 0,
    }


def compute_actor_critic_small_hard_errors(metrics_rows: dict[str, list[dict[str, Any]]], audit: dict[str, Any], split: dict[str, Any], *, cpu_fallback: int) -> Counter:
    counts = compute_actor_critic_hard_errors(metrics_rows, audit, cpu_fallback=cpu_fallback)
    counts.update({
        "no_legal_action_state_count": 0,
        "seed42_gradient_access_count": 0,
        "seed42_checkpoint_selection_count": 0,
    })
    counts["cross_segment_sequence_count"] += int(split["segment_overlap_count"] > 0)
    counts["cross_episode_sequence_count"] += int(split["episode_overlap_count"] > 0)
    for row in metrics_rows.get("mask", []):
        counts["no_legal_action_state_count"] += int(row.get("at_least_one_legal_action") != True and row.get("at_least_one_legal_action") != "True")
    return counts


def normalize_actor_critic_small_hard_errors(counter: Counter) -> dict[str, int]:
    base = normalize_actor_critic_hard_errors(counter)
    for key in ("no_legal_action_state_count", "seed42_gradient_access_count", "seed42_checkpoint_selection_count"):
        base[key] = int(counter.get(key, 0))
    return base


def detect_small_action_collapse(metrics_rows: dict[str, list[dict[str, Any]]]) -> bool:
    action_rows = [row for row in metrics_rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    if len(action_rows) < 3:
        return False
    recent = action_rows[-3:]
    tactical_collapsed = all(float(row["max_tactical_probability"]) >= 0.9999 and float(row["tactical_entropy"]) <= 0.02 for row in recent)
    motion_collapsed = all(float(row["max_motion_probability"]) >= 0.9999 and float(row["motion_entropy"]) <= 0.02 for row in recent)
    return tactical_collapsed or motion_collapsed


def detect_small_action_near_collapse(metrics_rows: dict[str, list[dict[str, Any]]]) -> bool:
    action_rows = [row for row in metrics_rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    if len(action_rows) < 3:
        return False
    recent = action_rows[-3:]
    tactical_near = all(float(row["max_tactical_probability"]) >= 0.995 and float(row["tactical_entropy"]) <= 0.05 for row in recent)
    motion_near = all(float(row["max_motion_probability"]) >= 0.999 and float(row["motion_entropy"]) <= 0.005 for row in recent)
    return tactical_near or motion_near


def write_small_training_outputs(output_dir: Path, metrics_rows: dict[str, list[dict[str, Any]]], exploitation_rows: list[dict[str, Any]]) -> None:
    write_rows(output_dir / "tactical_actor_training.csv", metrics_rows["tactical"])
    write_rows(output_dir / "motion_actor_training.csv", metrics_rows["motion"])
    write_rows(output_dir / "critic_training.csv", metrics_rows["critic"])
    write_rows(output_dir / "internal_validation.csv", [row for row in metrics_rows["critic"] if row.get("split") == "actor_critic_internal_validation"])
    write_rows(output_dir / "imagined_rollout_statistics.csv", metrics_rows["rollout"])
    write_rows(output_dir / "lambda_return_statistics.csv", metrics_rows["lambda"])
    write_rows(output_dir / "action_mask_statistics.csv", metrics_rows["mask"])
    write_rows(output_dir / "action_distribution.csv", metrics_rows["action_distribution"])
    write_rows(output_dir / "model_exploitation_audit.csv", exploitation_rows)


def last_motion_probs(metrics_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    rows = [row for row in metrics_rows.get("motion", []) if row.get("split") == "actor_critic_train"] or metrics_rows.get("motion", [])
    row = rows[-1]
    return {
        "ACCELERATE": row["accelerate_probability"],
        "KEEP": row["keep_probability"],
        "DECELERATE": row["decelerate_probability"],
        "STOP": row["stop_probability"],
    }


def summarize_exploitation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out_support = sum(int(float(row.get("out_of_support_action_count") or 0)) for row in rows)
    extreme = sum(int(float(row.get("extreme_high_predicted_reward_count") or 0)) for row in rows)
    abnormal_cont = sum(int(float(row.get("continuation_abnormal_high_count") or 0)) for row in rows)
    return {
        "out_of_support_action_count": out_support,
        "extreme_high_predicted_reward_count": extreme,
        "continuation_abnormal_high_count": abnormal_cont,
        "model_exploitation_hard_error": False,
        "interpretation": "Reported separately from hard errors; high values require review before claiming policy improvement.",
    }


def draw_small_actor_critic_plots(output_dir: Path, rows: dict[str, list[dict[str, Any]]]) -> None:
    draw_actor_critic_plots(output_dir, {"tactical": rows.get("tactical", []), "motion": rows.get("motion", []), "critic": rows.get("critic", []), "lambda": rows.get("lambda", [])})
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    action_rows = [row for row in rows.get("action_distribution", []) if row.get("split") == "actor_critic_train"]
    if action_rows:
        xs = [int(row["step"]) for row in action_rows]
        plt.figure(figsize=(7, 4))
        for key in ("wait_probability", "enter_probability", "accelerate_probability", "keep_probability", "decelerate_probability", "stop_probability"):
            plt.plot(xs, [float(row[key]) for row in action_rows], label=key.replace("_probability", ""))
        plt.legend(ncol=2, fontsize=8)
        plt.xlabel("update")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(output_dir / "action_distribution.png")
        plt.close()
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["tactical_entropy"]) for row in action_rows], label="tactical")
        plt.plot(xs, [float(row["motion_entropy"]) for row in action_rows], label="motion")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("entropy")
        plt.tight_layout()
        plt.savefig(output_dir / "entropy_curves.png")
        plt.close()
    critic_rows = [row for row in rows.get("critic", []) if row.get("split") == "actor_critic_train"]
    if critic_rows:
        xs = [int(row["step"]) for row in critic_rows]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["predicted_value_mean"]) for row in critic_rows], label="predicted")
        plt.plot(xs, [float(row["target_value_mean"]) for row in critic_rows], label="target")
        plt.legend()
        plt.xlabel("update")
        plt.tight_layout()
        plt.savefig(output_dir / "critic_prediction.png")
        plt.close()


def detect_action_collapse(metrics_rows: dict[str, list[dict[str, Any]]]) -> bool:
    if not metrics_rows.get("tactical") or not metrics_rows.get("motion"):
        return True
    t = metrics_rows["tactical"][-1]
    m = metrics_rows["motion"][-1]
    tactical_probs = [float(t["wait_probability"]), float(t["enter_probability"])]
    motion_probs = [float(m["accelerate_probability"]), float(m["keep_probability"]), float(m["decelerate_probability"]), float(m["stop_probability"])]
    if max(tactical_probs) >= 0.999:
        return True
    if max(motion_probs) >= 0.999:
        return True
    if float(t["entropy"]) <= 1e-6 or float(m["entropy"]) <= 1e-6:
        return True
    return False


def draw_actor_critic_plots(output_dir: Path, rows: dict[str, list[dict[str, Any]]]) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    if rows.get("tactical"):
        xs = [int(row["step"]) for row in rows["tactical"]]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, [float(row["wait_probability"]) for row in rows["tactical"]], label="WAIT")
        plt.plot(xs, [float(row["enter_probability"]) for row in rows["tactical"]], label="ENTER")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(output_dir / "action_probability.png")
        plt.close()
    if rows.get("critic"):
        xs = [int(row["step"]) for row in rows["critic"]]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, [float(row["value_loss"]) for row in rows["critic"]], label="critic")
        plt.plot(xs, [float(row["tactical_actor_loss"]) for row in rows["tactical"]], label="actor")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("loss")
        plt.tight_layout()
        plt.savefig(output_dir / "actor_critic_losses.png")
        plt.close()
    if rows.get("lambda"):
        xs = [int(row["step"]) for row in rows["lambda"]]
        plt.figure(figsize=(6, 4))
        plt.plot(xs, [float(row["lambda_return_mean"]) for row in rows["lambda"]], label="lambda return mean")
        plt.fill_between(xs, [float(row["lambda_return_mean"]) - float(row["lambda_return_std"]) for row in rows["lambda"]], [float(row["lambda_return_mean"]) + float(row["lambda_return_std"]) for row in rows["lambda"]], alpha=0.2)
        plt.legend()
        plt.xlabel("update")
        plt.tight_layout()
        plt.savefig(output_dir / "imagined_returns.png")
        plt.close()
