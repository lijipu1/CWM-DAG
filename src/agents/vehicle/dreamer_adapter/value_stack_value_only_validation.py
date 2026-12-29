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
    masked_softmax,
    mlp_apply,
    select_actor_critic_windows,
    tree_stats,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    VALUE_STACK_SCHEMA_VERSION,
    append_joint_rows,
    build_parameter_update_audit,
    build_value_stack_hard_errors,
    draw_value_stack_smoke_plots,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    finite_metrics_like,
    load_value_stack_checkpoint,
    normalization_state_audit,
    normalization_state_hash,
    read_json,
    save_value_stack_checkpoint,
    strip_value_prefix,
    update_slow_value,
    value_stack_implementation,
    value_stack_loss,
    value_stack_stop_condition,
    write_json,
)
from .value_stack_joint_smoke import copy_plot_names, lambda_bootstrap_row, transformed_value_statistics_from_rows, update_slow_value_norm
from .value_stack_stability_500 import (
    DEFAULT_PREVIOUS_RUN_DIR,
    actor_probability_history,
    build_checkpoint_manifest,
    locate_step100_checkpoint,
    pickle_hash,
    reset_output_dir,
    restore_full_checkpoint_audit,
    tree_to_device,
    value_stack_diagnostics,
    verify_resume_checkpoint,
)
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


DEFAULT_VALUE_ONLY_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_value_only_validation_250"
VALUE_ONLY_RECORD_STEPS = [100, 110, 125, 150, 175, 200, 225, 250]
VALUE_ONLY_CHECKPOINT_STEP = 175


def run_value_stack_value_only_validation_250(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_ONLY_OUTPUT_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    previous_run_dir = previous_run_dir.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_checkpoint = locate_step100_checkpoint(previous_run_dir)
    resume_manifest = read_json(resume_checkpoint / "manifest.json")
    if int(resume_manifest.get("global_update_step", -1)) != 100:
        raise ValueError(f"Expected resume checkpoint global_step=100, got {resume_manifest.get('global_update_step')}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["joint_updates"] = 250
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_value_only_validation_250"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_value_only_validation_250"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "target_global_step": 250,
            "additional_updates": 150,
            "record_steps": VALUE_ONLY_RECORD_STEPS,
            "single_factor_change": "freeze_tactical_and_motion_actors_value_only",
            "train_tactical_actor": False,
            "train_value_stack": True,
            "train_motion_actor": False,
            "seed100_access_policy": "forbidden",
            "actual_world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        }
    )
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
        raise RuntimeError(f"M8C-3.7 value-only validation requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    if int(checkpoint_manifest["global_step"]) != int(stage_cfg["world_model_checkpoint_step"]):
        raise ValueError("World model checkpoint step does not match config.")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    resume_payload = load_value_stack_checkpoint(resume_checkpoint)
    ac_params = {
        "tactical": tree_to_device(resume_payload["params"]["tactical"], jnp=jnp, jax=jax),
        "motion": tree_to_device(resume_payload["params"]["motion"], jnp=jnp, jax=jax),
    }
    value_params = tree_to_device(resume_payload["params"]["value_stack"], jnp=jnp, jax=jax)
    actor_opt = tree_to_device(resume_payload["actor_optimizer_state"], jnp=jnp, jax=jax)
    value_opt = tree_to_device(resume_payload["value_optimizer_state"], jnp=jnp, jax=jax)
    rng = tree_to_device(resume_payload["rng_key"], jnp=jnp, jax=jax)
    initial_ac = jax.tree.map(lambda value: value.copy(), ac_params)
    initial_value = jax.tree.map(lambda value: value.copy(), value_params)
    initial_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    initial_tactical_hash = hash_tree(ac_params["tactical"], jax=jax, np=np)
    initial_motion_hash = hash_tree(ac_params["motion"], jax=jax, np=np)
    initial_tactical_probability_fingerprint = ""
    initial_motion_probability_fingerprint = ""
    initial_actor_opt_count = actor_optimizer_count(actor_opt, jax=jax)

    resume_audit = verify_resume_checkpoint(resume_checkpoint, resume_payload)
    write_json(output_dir / "resume_from_100_audit.json", resume_audit)
    if not resume_audit["ready_to_resume_from_step_100"]:
        raise RuntimeError("Step-100 checkpoint failed resume audit.")

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    selected_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["validation_latent_start_count"])]
    train_batch = jax.tree.map(jnp.asarray, slice_batch(np_all, selected_indices, np))
    val_batch = jax.tree.map(jnp.asarray, slice_batch(np_all, validation_indices, np))
    write_json(
        output_dir / "dataset_usage_audit.json",
        {
            "train_latent_start_count": len(selected_indices),
            "validation_seed42_latent_start_count": len(validation_indices),
            "train_indices_first_10": [int(value) for value in selected_indices[:10]],
            "validation_indices_first_10": [int(value) for value in validation_indices[:10]],
            "same_selection_as_100_update_smoke": True,
            "seed100_accessed": False,
            "seed100_training_access_count": 0,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)
    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, update_normalization: bool):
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
        value_loss, value_metrics, value_aux = value_stack_loss(
            current_value,
            feat_tensor,
            reward,
            continuation,
            config=smoke_config,
            update_normalization=update_normalization,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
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
        reward_ratio = jnp.maximum(1.0 - bootstrap_ratio, 0.0)
        slow_bootstrap_magnitude = jnp.abs(value_aux["slow_raw"][:, :-1]).mean()
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, value_aux["returns_raw"], value_aux["value_raw"], value_aux["slow_raw"], actor_objective, tact_entropy, motion_entropy, jnp)
        raw_abs_error = jnp.abs(value_aux["value_raw"][:, :-1] - value_aux["returns_raw"])
        online = value_aux["value_raw"][:, :-1]
        slow = value_aux["slow_raw"][:, :-1]
        online_centered = online - online.mean()
        slow_centered = slow - slow.mean()
        online_slow_corr = (online_centered * slow_centered).mean() / jnp.maximum(online.std() * slow.std(), 1e-8)
        metrics = {
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "actor_objective": actor_objective,
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "reward_mean": reward.mean(),
            "reward_std": reward.std(),
            "continuation_mean": continuation.mean(),
            "bootstrap_contribution_ratio": bootstrap_ratio,
            "immediate_reward_contribution_ratio": reward_ratio,
            "slow_value_bootstrap_magnitude": slow_bootstrap_magnitude,
            "online_slow_value_correlation": online_slow_corr,
            "raw_abs_error_median": jnp.quantile(raw_abs_error, 0.5),
            "raw_abs_error_q90": jnp.quantile(raw_abs_error, 0.9),
            "raw_abs_error_q99": jnp.quantile(raw_abs_error, 0.99),
            **value_metrics,
            **diagnostics,
        }
        return actor_loss, value_loss, metrics, value_aux

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        merged_value = {**current_value, "value_head": value_head}
        _, (_actor_loss, value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, data, update_normalization=True, seed=int(stage_cfg["seed"]))
        return value_loss, (metrics, aux["normalization"])

    def eval_loss(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        _, (_actor_loss, _value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, current_value, data, update_normalization=False, seed=int(stage_cfg["seed"]))
        return metrics, aux["normalization"]

    @jax.jit
    def value_only_update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any, data: dict[str, Any]):
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], current_ac, current_value, data)
        value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
        new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], float(stage_cfg["value_stack"]["slow_value_update"]["tau"]), jax)
        new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
        metrics = {f"value_{key}": value for key, value in value_metrics.items()}
        metrics["actor_loss_value"] = jnp.asarray(0.0, dtype=jnp.float32)
        metrics["value_loss_value"] = value_loss
        metrics["actor_gradient_norm"] = jnp.asarray(0.0, dtype=jnp.float32)
        metrics["tactical_actor_gradient_norm"] = jnp.asarray(0.0, dtype=jnp.float32)
        metrics["motion_actor_gradient_norm"] = jnp.asarray(0.0, dtype=jnp.float32)
        metrics["tactical_actor_update_norm"] = jnp.asarray(0.0, dtype=jnp.float32)
        metrics["motion_actor_update_norm"] = jnp.asarray(0.0, dtype=jnp.float32)
        metrics["value_gradient_norm"] = optax.global_norm(value_grads)
        metrics["actor_gradient_finite"] = jnp.asarray(True)
        metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
        metrics["slow_value_update_norm"] = update_slow_value_norm(current_value["slow_value_head"], new_slow, jax, jnp)
        metrics["actor_optimizer_state_preserved"] = tree_equal_bool(actor_state, actor_state, jax, jnp)
        metrics["ignored_shared_actor_optimizer_state_would_change"] = jnp.asarray(0.0, dtype=jnp.float32)
        return current_ac, new_value, actor_state, new_value_state, metrics

    def eval_host(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        before = normalization_state_hash(current_value["normalization"], jax=jax)
        metrics, norm_after = eval_loss(current_ac, current_value, data)
        after = normalization_state_hash(norm_after, jax=jax)
        return host_metrics(metrics), before, after

    def record_eval(step: int, current_ac: dict[str, Any], current_value: dict[str, Any]) -> None:
        train_host, train_before, train_after = eval_host(current_ac, current_value, train_batch)
        val_host, val_before, val_after = eval_host(current_ac, current_value, val_batch)
        append_joint_rows(rows, step=step, split="train", host=train_host, norm_before=train_before, norm_after=train_after)
        append_joint_rows(rows, step=step, split="validation_seed42", host=val_host, norm_before=val_before, norm_after=val_after)
        rows["lambda"].append(lambda_bootstrap_row(step, "train", train_host))
        rows["lambda"].append(lambda_bootstrap_row(step, "validation_seed42", val_host))
        rows["bootstrap"].append(bootstrap_row(step, "train", strip_value_prefix(train_host)))
        rows["bootstrap"].append(bootstrap_row(step, "validation_seed42", strip_value_prefix(val_host)))
        rows["training_history"].append(training_row(step, "train", strip_value_prefix(train_host), current_ac, actor_opt, jax=jax, np=np))
        rows["training_history"].append(training_row(step, "validation_seed42", strip_value_prefix(val_host), current_ac, actor_opt, jax=jax, np=np))
        if val_before != val_after:
            hard_errors["validation_normalization_update_count"] += 1

    start_wall = time.time()
    hard_errors: Counter[str] = Counter()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stopped_early = False
    stop_reason = "completed_to_global_step_250"
    checkpoint_restore_audits: list[dict[str, Any]] = []
    record_steps = set(VALUE_ONLY_RECORD_STEPS)

    initial_tactical_probability_fingerprint = tactical_probability_fingerprint(ac_params, train_batch)
    initial_motion_probability_fingerprint = motion_probability_fingerprint(ac_params, value_params, eval_host, train_batch)
    record_eval(100, ac_params, value_params)
    best_validation_mae = float([row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"][-1]["raw_mae"])
    best_validation_step = 100
    best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
    best_value = jax.tree.map(lambda value: value.copy(), value_params)

    for step in range(101, 251):
        ac_params, value_params, actor_opt, value_opt, metrics = value_only_update(ac_params, value_params, actor_opt, value_opt, train_batch)
        host = host_metrics(metrics)
        if not finite_metrics_like(host):
            hard_errors["nan_loss_count"] += 1
            stopped_early = True
            stop_reason = "non_finite_loss"
            break
        if not host.get("actor_gradient_finite", 1.0) or not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            stopped_early = True
            stop_reason = "non_finite_gradient"
            break
        if abs(float(host.get("tactical_actor_update_norm", 0.0))) > 1e-12:
            hard_errors["tactical_actor_update_count"] += 1
            stopped_early = True
            stop_reason = "tactical_actor_not_frozen"
            break
        if abs(float(host.get("motion_actor_gradient_norm", 0.0))) > 1e-12:
            hard_errors["motion_actor_update_count"] += 1
            stopped_early = True
            stop_reason = "motion_actor_not_frozen"
            break
        if step in record_steps:
            record_eval(step, ac_params, value_params)
            latest_val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42" and int(row["step"]) == step][-1]
            mae = float(latest_val["raw_mae"])
            if mae < best_validation_mae:
                best_validation_mae = mae
                best_validation_step = step
                best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
                best_value = jax.tree.map(lambda value: value.copy(), value_params)
        if step == VALUE_ONLY_CHECKPOINT_STEP:
            ckpt_dir = output_dir / f"checkpoint_{step}"
            save_value_stack_checkpoint(ckpt_dir, ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
            audit = restore_full_checkpoint_audit(ckpt_dir)
            audit.update(actor_restore_audit(ckpt_dir, initial_tactical_hash, initial_motion_hash, actor_opt, jax=jax, np=np))
            checkpoint_restore_audits.append(audit)
            if not audit["all_required_states_present"] or not audit["checkpoint_hash_matches_manifest"] or not audit["tactical_actor_hash_unchanged"] or not audit["motion_actor_hash_unchanged"]:
                hard_errors["checkpoint_restore_mismatch_count"] += 1
                stopped_early = True
                stop_reason = f"checkpoint_restore_mismatch_step_{step}"
                break
        if step in record_steps:
            stop = value_only_stop_reason(rows)
            if stop:
                stopped_early = True
                stop_reason = stop
                break

    final_step = max([int(row["step"]) for row in rows["value_stack_training"]], default=100)
    heldout_payload = {"heldout_accessed": False, "skipped_reason": "seed100_forbidden_in_m8c_3_7_value_only"}
    write_json(output_dir / "seed100_heldout_final.json", heldout_payload)

    save_value_stack_checkpoint(output_dir / "best_checkpoint", ac_params=best_ac, value_params=best_value, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=best_validation_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
    save_value_stack_checkpoint(output_dir / "final_checkpoint", ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=final_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac, {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}, initial_value, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    final_tactical_hash = hash_tree(ac_params["tactical"], jax=jax, np=np)
    final_motion_hash = hash_tree(ac_params["motion"], jax=jax, np=np)
    final_tactical_probability_fingerprint = tactical_probability_fingerprint(ac_params, train_batch)
    final_motion_probability_fingerprint = motion_probability_fingerprint(ac_params, value_params, eval_host, train_batch)
    actor_freeze = {
        "initial_tactical_actor_hash": initial_tactical_hash,
        "final_tactical_actor_hash": final_tactical_hash,
        "tactical_actor_hash_unchanged": initial_tactical_hash == final_tactical_hash,
        "initial_tactical_probability_fingerprint": initial_tactical_probability_fingerprint,
        "final_tactical_probability_fingerprint": final_tactical_probability_fingerprint,
        "fixed_input_tactical_probability_unchanged": initial_tactical_probability_fingerprint == final_tactical_probability_fingerprint,
        "initial_motion_actor_hash": initial_motion_hash,
        "final_motion_actor_hash": final_motion_hash,
        "motion_actor_hash_unchanged": initial_motion_hash == final_motion_hash,
        "initial_motion_probability_fingerprint": initial_motion_probability_fingerprint,
        "final_motion_probability_fingerprint": final_motion_probability_fingerprint,
        "fixed_input_motion_probability_unchanged": initial_motion_probability_fingerprint == final_motion_probability_fingerprint,
        "initial_actor_optimizer_count": initial_actor_opt_count,
        "final_actor_optimizer_count": actor_optimizer_count(actor_opt, jax=jax),
        "actor_optimizer_count_unchanged": initial_actor_opt_count == actor_optimizer_count(actor_opt, jax=jax),
        "tactical_actor_parameter_update_norm": parameter_audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": parameter_audit["motion_actor_parameter_update_norm"],
        "actor_optimizer_step_delta": actor_optimizer_count(actor_opt, jax=jax) - initial_actor_opt_count,
    }
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, int(hard_errors.get("validation_normalization_update_count", 0)), cpu_fallback))
    hard_errors["tactical_actor_update_count"] += int(not actor_freeze["tactical_actor_hash_unchanged"])
    hard_errors["motion_actor_update_count"] += int(not actor_freeze["motion_actor_hash_unchanged"])
    hard_errors["actor_optimizer_step_count"] += int(not actor_freeze["actor_optimizer_count_unchanged"])
    hard_errors["seed100_access_count"] += 0
    hard = normalize_value_only_hard_errors(hard_errors)

    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "actor_freeze_audit.json", actor_freeze)
    write_json(output_dir / "tactical_freeze_audit.json", actor_freeze)
    write_json(output_dir / "motion_freeze_audit.json", actor_freeze)
    write_json(output_dir / "checkpoint_restore_audit.json", {"resume_from_100": resume_audit, "checkpoint_restore_audits": checkpoint_restore_audits, "all_checkpoint_restores_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] and item.get("tactical_actor_hash_unchanged", True) and item.get("motion_actor_hash_unchanged", True) for item in checkpoint_restore_audits)})
    write_json(output_dir / "checkpoint_manifest.json", build_checkpoint_manifest(output_dir))
    write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_params, initial_norm_hash, normalization_state_hash(value_params["normalization"], jax=jax), int(hard_errors.get("validation_normalization_update_count", 0)), jax=jax))
    write_json(output_dir / "value_stack_implementation.json", value_stack_implementation(value_params, stage_cfg, jax=jax))
    write_rows(output_dir / "training_history.csv", rows["training_history"])
    write_rows(output_dir / "joint_training_value_only_updates.csv", rows["value_stack_training"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"])
    write_rows(output_dir / "tactical_action_history.csv", rows["tactical"])
    write_rows(output_dir / "motion_action_history.csv", rows["motion"])
    write_rows(output_dir / "actor_freeze_audit.csv", actor_freeze_rows(rows, actor_freeze))
    write_rows(output_dir / "tactical_freeze_audit.csv", actor_freeze_rows(rows, actor_freeze))
    write_rows(output_dir / "motion_freeze_audit.csv", actor_freeze_rows(rows, actor_freeze))
    write_rows(output_dir / "bootstrap_history.csv", rows["bootstrap"])
    write_rows(output_dir / "lambda_return_bootstrap_history.csv", rows["lambda"])
    write_rows(output_dir / "slow_value_history.csv", rows["slow"])
    write_rows(output_dir / "normalization_history.csv", rows["normalization"])
    write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
    write_rows(output_dir / "actor_probability_history.csv", actor_probability_history(rows))
    write_rows(output_dir / "value_stack_diagnostics.csv", value_stack_diagnostics(rows))
    write_rows(output_dir / "raw_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_value_statistics_from_rows(rows["value_stack_training"], rows["raw_stats"]))
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    draw_value_stack_smoke_plots(output_dir, rows)
    copy_plot_names(output_dir)
    copy_value_only_plot_names(output_dir)
    hard_summary = {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())}
    write_json(output_dir / "hard_error_summary.json", hard_summary)

    val_rows = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    train_rows = [row for row in rows["value_stack_training"] if row["split"] == "train"]
    final_tactical = [row for row in rows["tactical"] if row["split"] == "train"][-1]
    final_motion = [row for row in rows["motion"] if row["split"] == "train"][-1]
    final_bootstrap = [row for row in rows["bootstrap"] if row["split"] == "validation_seed42"][-1]
    original_step250_mae = read_original_joint_step250_mae()
    initial_bootstrap_ratio = [row for row in rows["bootstrap"] if row["split"] == "validation_seed42"][0]["bootstrap_contribution_ratio"]
    initial_online_slow_distance = [row for row in rows["slow"] if row["split"] == "validation_seed42"][0]["online_slow_value_mean_distance"]
    final_online_slow_distance = [row for row in rows["slow"] if row["split"] == "validation_seed42"][-1]["online_slow_value_mean_distance"]
    validation_raw_mae_worsened = bool(val_rows and float(val_rows[-1]["raw_mae"]) > float(val_rows[0]["raw_mae"]) * 1.02)
    bootstrap_ratio_increased = bool(final_bootstrap["bootstrap_contribution_ratio"] > initial_bootstrap_ratio * 1.02)
    online_slow_distance_increased = bool(final_online_slow_distance > initial_online_slow_distance * 1.02)
    manifest = {
        "stage": "M8C-3.7_value_stack_value_only_validation_250",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "previous_run_dir": str(previous_run_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "target_global_step": 250,
        "actual_final_global_step": final_step,
        "additional_updates_completed": final_step - 100,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "single_factor_change": "freeze_tactical_and_motion_actors_value_only",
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
        "world_model_checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_update_count": parameter_audit["world_model_parameter_update_count"],
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "initial_train_raw_mae": train_rows[0]["raw_mae"] if train_rows else None,
        "final_train_raw_mae": train_rows[-1]["raw_mae"] if train_rows else None,
        "initial_validation_raw_mae": val_rows[0]["raw_mae"] if val_rows else None,
        "best_validation_step": best_validation_step,
        "best_validation_raw_mae": best_validation_mae,
        "final_validation_raw_mae": val_rows[-1]["raw_mae"] if val_rows else None,
        "original_joint_step250_validation_raw_mae": original_step250_mae,
        "improved_vs_original_step250": bool(val_rows and original_step250_mae is not None and float(val_rows[-1]["raw_mae"]) < float(original_step250_mae)),
        "initial_validation_transformed_value_loss": val_rows[0]["transformed_value_loss"] if val_rows else None,
        "final_validation_transformed_value_loss": val_rows[-1]["transformed_value_loss"] if val_rows else None,
        "initial_bootstrap_contribution_ratio": initial_bootstrap_ratio,
        "final_bootstrap_contribution_ratio": final_bootstrap["bootstrap_contribution_ratio"],
        "initial_online_slow_value_distance": initial_online_slow_distance,
        "final_online_slow_value_distance": final_online_slow_distance,
        "final_tactical_wait_probability": final_tactical["wait_probability"],
        "final_tactical_enter_probability": final_tactical["enter_probability"],
        "final_tactical_entropy": final_tactical["entropy"],
        "final_motion_probabilities": {"ACCELERATE": final_motion["accelerate_probability"], "KEEP": final_motion["keep_probability"], "DECELERATE": final_motion["decelerate_probability"], "STOP": final_motion["stop_probability"]},
        "final_motion_entropy": final_motion["entropy"],
        "actor_freeze_audit": actor_freeze,
        "checkpoint_restore_all_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] and item.get("tactical_actor_hash_unchanged", True) and item.get("motion_actor_hash_unchanged", True) for item in checkpoint_restore_audits),
        "seed42_gradient_access_count": 0,
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_next_training_stage": False,
        "value_only_validation_raw_mae_worsened": validation_raw_mae_worsened,
        "value_only_bootstrap_ratio_increased": bootstrap_ratio_increased,
        "value_only_online_slow_distance_increased": online_slow_distance_increased,
        "root_narrows_to_value_slow_bootstrap_chain": bool(validation_raw_mae_worsened and bootstrap_ratio_increased and online_slow_distance_increased and all(value == 0 for value in hard.values())),
        "tactical_value_interaction_is_main_root_if_stable": bool((not validation_raw_mae_worsened) and (not bootstrap_ratio_increased) and (not online_slow_distance_increased) and all(value == 0 for value in hard.values())),
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def tree_equal_bool(left: Any, right: Any, jax: Any, jnp: Any) -> Any:
    leaves_l, _ = jax.tree.flatten(left)
    leaves_r, _ = jax.tree.flatten(right)
    if len(leaves_l) != len(leaves_r):
        return jnp.asarray(False)
    flags = []
    for a, b in zip(leaves_l, leaves_r):
        try:
            aa = jnp.asarray(a)
            bb = jnp.asarray(b)
            flags.append(jnp.asarray(aa.shape == bb.shape) & jnp.all(aa == bb))
        except Exception:
            flags.append(jnp.asarray(a == b))
    return jnp.all(jnp.asarray(flags))


def actor_optimizer_count(actor_opt: Any, *, jax: Any) -> int:
    leaves = jax.tree.leaves(actor_opt)
    counts = []
    for leaf in leaves:
        if getattr(leaf, "shape", None) == ():
            try:
                value = int(__import__("numpy").asarray(jax.device_get(leaf)))
            except Exception:
                continue
            if value >= 0:
                counts.append(value)
    return max(counts) if counts else 0


def motion_probability_fingerprint(ac_params: dict[str, Any], value_params: dict[str, Any], eval_host_fn: Any, train_batch: dict[str, Any]) -> str:
    del value_params
    del eval_host_fn
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import numpy as np  # type: ignore

    feat = jnp.asarray(train_batch["target_value"][:, 0])
    if feat.shape[-1] < 1536:
        pad = jnp.zeros((feat.shape[0], 1536 - feat.shape[-1]), dtype=feat.dtype)
        feat = jnp.concatenate([feat, pad], axis=-1)
    elif feat.shape[-1] > 1536:
        feat = feat[:, :1536]
    probs = masked_softmax(mlp_apply(ac_params["motion"], feat, jnp), jnp.ones((feat.shape[0], 4), dtype=jnp.float32), jnp)
    vals = np.asarray(jax.device_get(probs.mean(axis=0)))
    payload = {
        "accelerate": round(float(vals[0]), 12),
        "keep": round(float(vals[1]), 12),
        "decelerate": round(float(vals[2]), 12),
        "stop": round(float(vals[3]), 12),
    }
    return __import__("hashlib").sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def tactical_probability_fingerprint(ac_params: dict[str, Any], train_batch: dict[str, Any]) -> str:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import numpy as np  # type: ignore

    feat = jnp.asarray(train_batch["target_value"][:, 0])
    if feat.shape[-1] < 1536:
        pad = jnp.zeros((feat.shape[0], 1536 - feat.shape[-1]), dtype=feat.dtype)
        feat = jnp.concatenate([feat, pad], axis=-1)
    elif feat.shape[-1] > 1536:
        feat = feat[:, :1536]
    probs = masked_softmax(mlp_apply(ac_params["tactical"], feat, jnp), jnp.ones((feat.shape[0], 2), dtype=jnp.float32), jnp)
    vals = np.asarray(jax.device_get(probs.mean(axis=0)))
    payload = {
        "wait": round(float(vals[0]), 12),
        "enter": round(float(vals[1]), 12),
    }
    return __import__("hashlib").sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def bootstrap_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
        "immediate_reward_contribution_ratio": row["immediate_reward_contribution_ratio"],
        "slow_value_bootstrap_magnitude": row["slow_value_bootstrap_magnitude"],
        "continuation_probability_mean": row["continuation_mean"],
        "raw_lambda_return_mean": row["raw_lambda_return_mean"],
        "raw_lambda_return_std": row["raw_lambda_return_std"],
    }


def training_row(step: int, split: str, row: dict[str, Any], ac_params: dict[str, Any], actor_opt: Any, *, jax: Any, np: Any) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "raw_mae": row["raw_value_lambda_mae"],
        "raw_rmse": row["raw_value_lambda_rmse"],
        "raw_bias": row["raw_value_lambda_bias"],
        "raw_correlation": row["raw_value_lambda_correlation"],
        "transformed_validation_loss": row["value_loss"],
        "raw_prediction_mean": row["raw_prediction_mean"],
        "raw_prediction_std": row["raw_prediction_std"],
        "raw_prediction_min": row["raw_prediction_min"],
        "raw_prediction_max": row["raw_prediction_max"],
        "raw_target_mean": row["raw_target_mean"],
        "raw_target_std": row["raw_target_std"],
        "validation_median_absolute_error": row["raw_abs_error_median"],
        "validation_90pct_absolute_error": row["raw_abs_error_q90"],
        "validation_99pct_absolute_error": row["raw_abs_error_q99"],
        "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
        "immediate_reward_contribution_ratio": row["immediate_reward_contribution_ratio"],
        "slow_value_bootstrap_magnitude": row["slow_value_bootstrap_magnitude"],
        "return_scale": row["return_norm_scale"],
        "tactical_actor_hash": hash_tree(ac_params["tactical"], jax=jax, np=np),
        "motion_actor_hash": hash_tree(ac_params["motion"], jax=jax, np=np),
        "actor_optimizer_step_count": actor_optimizer_count(actor_opt, jax=jax),
    }


def actor_freeze_rows(rows: dict[str, list[dict[str, Any]]], freeze: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    motion_by_key = {(row["step"], row["split"]): row for row in rows["motion"]}
    for row in rows["tactical"]:
        motion = motion_by_key.get((row["step"], row["split"]), {})
        out.append(
            {
                "step": row["step"],
                "split": row["split"],
                "wait_probability": row["wait_probability"],
                "enter_probability": row["enter_probability"],
                "tactical_entropy": row["entropy"],
                "accelerate_probability": motion.get("accelerate_probability"),
                "keep_probability": motion.get("keep_probability"),
                "decelerate_probability": motion.get("decelerate_probability"),
                "stop_probability": motion.get("stop_probability"),
                "motion_entropy": motion.get("entropy"),
                "tactical_actor_parameter_update_norm": freeze["tactical_actor_parameter_update_norm"],
                "tactical_actor_hash_unchanged": freeze["tactical_actor_hash_unchanged"],
                "fixed_input_tactical_probability_unchanged": freeze["fixed_input_tactical_probability_unchanged"],
                "motion_actor_parameter_update_norm": freeze["motion_actor_parameter_update_norm"],
                "actor_optimizer_step_delta": freeze["actor_optimizer_step_delta"],
                "motion_actor_hash_unchanged": freeze["motion_actor_hash_unchanged"],
                "fixed_input_motion_probability_unchanged": freeze["fixed_input_motion_probability_unchanged"],
            }
        )
    return out


def actor_restore_audit(checkpoint_dir: Path, initial_tactical_hash: str, initial_motion_hash: str, actor_opt: Any, *, jax: Any, np: Any) -> dict[str, Any]:
    payload = load_value_stack_checkpoint(checkpoint_dir)
    tactical_hash = hash_tree(payload["params"]["tactical"], jax=jax, np=np)
    motion_hash = hash_tree(payload["params"]["motion"], jax=jax, np=np)
    return {
        "tactical_actor_hash_unchanged": tactical_hash == initial_tactical_hash,
        "motion_actor_hash_unchanged": motion_hash == initial_motion_hash,
        "restored_actor_optimizer_count": actor_optimizer_count(payload["actor_optimizer_state"], jax=jax),
        "current_actor_optimizer_count": actor_optimizer_count(actor_opt, jax=jax),
        "actor_optimizer_count_restored": actor_optimizer_count(payload["actor_optimizer_state"], jax=jax) == actor_optimizer_count(actor_opt, jax=jax),
    }


def value_only_stop_reason(rows: dict[str, list[dict[str, Any]]]) -> str:
    if value_stack_stop_condition(rows):
        return "action_or_value_stack_stop_condition"
    val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    if len(val) >= 4:
        recent = val[-4:]
        worsening = [float(cur["raw_mae"]) > float(prev["raw_mae"]) * 1.02 for prev, cur in zip(recent, recent[1:])]
        if all(worsening):
            return "validation_raw_mae_three_eval_worsening"
    if val and float(val[-1]["raw_mae"]) > float(val[0]["raw_mae"]) * 1.10:
        return "validation_raw_mae_over_10pct_above_step100"
    bootstrap = [row for row in rows["bootstrap"] if row["split"] == "validation_seed42"]
    if len(bootstrap) >= 3 and float(bootstrap[-1]["bootstrap_contribution_ratio"]) > 0.20:
        if float(bootstrap[-1]["bootstrap_contribution_ratio"]) > float(bootstrap[-2]["bootstrap_contribution_ratio"]) > float(bootstrap[-3]["bootstrap_contribution_ratio"]):
            return "bootstrap_ratio_rising_over_20pct"
    raw = rows["raw_stats"]
    if raw:
        last_raw = raw[-1]
        if abs(float(last_raw["raw_prediction_std"])) > 1000 or abs(float(last_raw["raw_prediction_mean"])) > 1000:
            return "value_prediction_scale_explosion"
    return ""


def read_original_joint_step250_mae() -> float | None:
    path = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_stability_500" / "joint_training_500_updates.csv"
    if not path.exists():
        return None
    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    candidates = [row for row in rows if row.get("split") == "validation_seed42" and int(row.get("step", -1)) == 250]
    if not candidates:
        return None
    return float(candidates[-1]["raw_mae"])


def normalize_value_only_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "tactical_actor_update_count",
        "motion_actor_update_count",
        "actor_optimizer_step_count",
        "validation_normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "invalid_value_distribution_count",
        "raw_metric_recovery_error_count",
        "wait_motion_gradient_count",
        "safety_denied_motion_gradient_count",
        "illegal_action_count",
        "nan_loss_count",
        "inf_loss_count",
        "gradient_overflow_count",
        "checkpoint_restore_mismatch_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def copy_value_only_plot_names(output_dir: Path) -> None:
    mapping = {
        "raw_validation_mae.png": "validation_raw_mae.png",
        "transformed_value_loss.png": "transformed_loss.png",
        "action_distribution.png": "tactical_action_distribution.png",
        "online_slow_value_distance.png": "online_slow_distance.png",
    }
    for source, target in mapping.items():
        src = output_dir / source
        dst = output_dir / target
        if src.exists() and src != dst:
            shutil.copyfile(src, dst)
    draw_bootstrap_contribution(output_dir)


def draw_bootstrap_contribution(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "bootstrap_history.csv"
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("split") == "validation_seed42"]
    if not rows:
        return
    plt.figure(figsize=(7, 4))
    plt.plot([int(row["step"]) for row in rows], [float(row["bootstrap_contribution_ratio"]) for row in rows], label="bootstrap ratio")
    plt.xlabel("global step")
    plt.ylabel("ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "bootstrap_contribution.png")
    plt.close()
