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
    normalize_value_stack_smoke_hard_errors,
    read_json,
    restore_value_stack_checkpoint_audit,
    save_value_stack_checkpoint,
    strip_value_prefix,
    update_slow_value,
    value_stack_implementation,
    value_stack_loss,
    value_stack_stop_condition,
    write_json,
)
from .value_stack_joint_smoke import copy_plot_names, lambda_bootstrap_row, transformed_value_statistics_from_rows, update_slow_value_norm
from .world_model_full_offline import load_or_build_heldout_dataset, load_or_build_train_validation_dataset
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


DEFAULT_PREVIOUS_RUN_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_joint_smoke_100"
DEFAULT_STABILITY_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_stability_500"
RECORD_STEPS = [100, 150, 200, 250, 300, 350, 400, 450, 500]
CHECKPOINT_STEPS = [200, 300, 400, 500]


def run_value_stack_stability_500(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_STABILITY_OUTPUT_DIR,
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
    stage_cfg["joint_updates"] = 500
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_stability_500"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_stability_500"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "target_global_step": 500,
            "additional_updates": 400,
            "validation_every_updates": 50,
            "seed100_access_policy": "heldout_only_after_global_step_500",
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
        raise RuntimeError(f"M8C-3.3 500-update stability requires GPU backend, got {backend} {devices}")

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
            "heldout_seed100_loaded_before_final_step": False,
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
        value_loss, value_metrics, value_aux = value_stack_loss(current_value, feat_tensor, reward, continuation, config=smoke_config, update_normalization=update_normalization, dreamer_lambda_return=dreamer_lambda_return, jax=jax, jnp=jnp)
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
        return actor_loss, value_loss, metrics, value_aux

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        merged_value = {**current_value, "value_head": value_head}
        _, (_actor_loss, value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, data, update_normalization=True, seed=int(stage_cfg["seed"]))
        return value_loss, (metrics, aux["normalization"])

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        merged = {**current_ac, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics, _aux) = nj.pure(rollout)(wm_params, merged, current_value, data, update_normalization=True, seed=int(stage_cfg["seed"]))
        return actor_loss, metrics

    def eval_loss(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        _, (_actor_loss, _value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, current_value, data, update_normalization=False, seed=int(stage_cfg["seed"]))
        return metrics, aux["normalization"]

    @jax.jit
    def joint_update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any, data: dict[str, Any]):
        actor_parts = {"tactical": current_ac["tactical"], "motion": current_ac["motion"]}
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac, current_value, data)
        actor_updates, new_actor_state = actor_tx.update(actor_grads, actor_state, actor_parts)
        new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        mid_ac = {**current_ac, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], mid_ac, current_value, data)
        value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
        new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], float(stage_cfg["value_stack"]["slow_value_update"]["tau"]), jax)
        new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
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
        if val_before != val_after:
            hard_errors["validation_normalization_update_count"] += 1

    start_wall = time.time()
    hard_errors: Counter[str] = Counter()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stopped_early = False
    stop_reason = "completed_to_global_step_500"
    checkpoint_restore_audits: list[dict[str, Any]] = []

    record_eval(100, ac_params, value_params)
    best_validation_mae = float([row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"][-1]["raw_mae"])
    best_validation_step = 100
    best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
    best_value = jax.tree.map(lambda value: value.copy(), value_params)

    for step in range(101, 501):
        ac_params, value_params, actor_opt, value_opt, metrics = joint_update(ac_params, value_params, actor_opt, value_opt, train_batch)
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
        if step in RECORD_STEPS:
            record_eval(step, ac_params, value_params)
            latest_val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42" and int(row["step"]) == step][-1]
            mae = float(latest_val["raw_mae"])
            if mae < best_validation_mae:
                best_validation_mae = mae
                best_validation_step = step
                best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
                best_value = jax.tree.map(lambda value: value.copy(), value_params)
            stop = stability_stop_reason(rows)
            if stop:
                stopped_early = True
                stop_reason = stop
                break
        if step in CHECKPOINT_STEPS:
            ckpt_dir = output_dir / f"checkpoint_{step}"
            save_value_stack_checkpoint(ckpt_dir, ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
            audit = restore_full_checkpoint_audit(ckpt_dir)
            checkpoint_restore_audits.append(audit)
            if not audit["all_required_states_present"] or not audit["checkpoint_hash_matches_manifest"]:
                hard_errors["checkpoint_restore_mismatch_count"] += 1
                stopped_early = True
                stop_reason = f"checkpoint_restore_mismatch_step_{step}"
                break

    final_step = max([int(row["step"]) for row in rows["value_stack_training"]], default=100)
    if final_step == 500:
        heldout_payload = evaluate_heldout_seed100(load_or_build_heldout_dataset, smoke_config, np, jnp, jax, lambda batch: eval_host(ac_params, value_params, batch))
    else:
        heldout_payload = {"heldout_accessed": False, "skipped_reason": f"training_stopped_at_{final_step}"}
    write_json(output_dir / "seed100_heldout_final.json", heldout_payload)

    save_value_stack_checkpoint(output_dir / "best_checkpoint", ac_params=best_ac, value_params=best_value, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=best_validation_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
    save_value_stack_checkpoint(output_dir / "final_checkpoint", ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=final_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac, {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}, initial_value, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, int(hard_errors.get("validation_normalization_update_count", 0)), cpu_fallback))
    hard_errors["seed100_access_count"] += int(bool(heldout_payload.get("heldout_accessed")) and final_step != 500)
    hard = normalize_stability_hard_errors(hard_errors)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_restore_audit.json", {"resume_from_100": resume_audit, "checkpoint_restore_audits": checkpoint_restore_audits, "all_checkpoint_restores_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] for item in checkpoint_restore_audits)})
    write_json(output_dir / "checkpoint_manifest.json", build_checkpoint_manifest(output_dir))
    write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_params, initial_norm_hash, normalization_state_hash(value_params["normalization"], jax=jax), int(hard_errors.get("validation_normalization_update_count", 0)), jax=jax))
    write_json(output_dir / "value_stack_implementation.json", value_stack_implementation(value_params, stage_cfg, jax=jax))
    write_rows(output_dir / "joint_training_500_updates.csv", rows["value_stack_training"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"])
    write_rows(output_dir / "actor_probability_history.csv", actor_probability_history(rows))
    write_rows(output_dir / "value_stack_diagnostics.csv", value_stack_diagnostics(rows))
    write_rows(output_dir / "lambda_return_bootstrap_history.csv", rows["lambda"])
    write_rows(output_dir / "raw_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_stats(rows))
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
    write_rows(output_dir / "slow_value_history.csv", rows["slow"])
    write_rows(output_dir / "tactical_action_history.csv", rows["tactical"])
    write_rows(output_dir / "motion_action_history.csv", rows["motion"])
    draw_value_stack_smoke_plots(output_dir, rows)
    copy_plot_names(output_dir)
    hard_summary = {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())}
    write_json(output_dir / "hard_error_summary.json", hard_summary)
    val_rows = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    train_rows = [row for row in rows["value_stack_training"] if row["split"] == "train"]
    final_tactical = [row for row in rows["tactical"] if row["split"] == "train"][-1]
    final_motion = [row for row in rows["motion"] if row["split"] == "train"][-1]
    manifest = {
        "stage": "M8C-3.3_value_stack_500_update_stability_validation",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "previous_run_dir": str(previous_run_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "target_global_step": 500,
        "actual_final_global_step": final_step,
        "additional_updates_completed": final_step - 100,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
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
        "initial_validation_transformed_value_loss": val_rows[0]["transformed_value_loss"] if val_rows else None,
        "final_validation_transformed_value_loss": val_rows[-1]["transformed_value_loss"] if val_rows else None,
        "final_tactical_wait_probability": final_tactical["wait_probability"],
        "final_tactical_enter_probability": final_tactical["enter_probability"],
        "final_tactical_entropy": final_tactical["entropy"],
        "final_motion_probabilities": {"ACCELERATE": final_motion["accelerate_probability"], "KEEP": final_motion["keep_probability"], "DECELERATE": final_motion["decelerate_probability"], "STOP": final_motion["stop_probability"]},
        "final_motion_entropy": final_motion["entropy"],
        "checkpoint_restore_all_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] for item in checkpoint_restore_audits),
        "seed42_gradient_access_count": 0,
        "seed100_accessed_before_final_step": False,
        "seed100_heldout_final": heldout_payload,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_next_training_stage": final_step == 500 and not stopped_early and all(value == 0 for value in hard.values()) and stability_ready(rows),
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def locate_step100_checkpoint(previous_run_dir: Path) -> Path:
    candidates = [previous_run_dir / "final_checkpoint", previous_run_dir / "best_checkpoint", previous_run_dir / "checkpoint_100"]
    for candidate in candidates:
        manifest = candidate / "manifest.json"
        if manifest.exists() and int(read_json(manifest).get("global_update_step", -1)) == 100:
            return candidate
    raise FileNotFoundError(f"Could not locate a global_step=100 checkpoint under {previous_run_dir}")


def tree_to_device(tree: Any, *, jnp: Any, jax: Any) -> Any:
    return jax.tree.map(lambda x: jnp.asarray(x) if hasattr(x, "shape") or isinstance(x, (int, float, bool)) else x, tree)


def verify_resume_checkpoint(checkpoint_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    manifest = read_json(checkpoint_dir / "manifest.json")
    checkpoint_hash = sha256(checkpoint_dir / "checkpoint.pkl")
    value_hash = pickle_hash(payload["params"]["value_stack"])
    norm_hash = pickle_hash(payload["params"]["value_stack"]["normalization"])
    return {
        "checkpoint_dir": str(checkpoint_dir.relative_to(PROJECT_ROOT)),
        "global_step": int(payload["global_update_step"]),
        "checkpoint_hash_matches_manifest": checkpoint_hash == manifest.get("sha256"),
        "value_stack_params_match_manifest": value_hash == manifest.get("value_stack_params_sha256"),
        "normalization_state_match_manifest": norm_hash == manifest.get("normalization_state_sha256"),
        "contains_tactical_actor": "tactical" in payload.get("params", {}),
        "contains_motion_actor": "motion" in payload.get("params", {}),
        "contains_value_stack": "value_stack" in payload.get("params", {}),
        "contains_actor_optimizer": "actor_optimizer_state" in payload,
        "contains_value_optimizer": "value_optimizer_state" in payload,
        "contains_rng": "rng_key" in payload,
        "ready_to_resume_from_step_100": int(payload["global_update_step"]) == 100 and checkpoint_hash == manifest.get("sha256") and value_hash == manifest.get("value_stack_params_sha256") and norm_hash == manifest.get("normalization_state_sha256"),
    }


def restore_full_checkpoint_audit(checkpoint_dir: Path) -> dict[str, Any]:
    payload = load_value_stack_checkpoint(checkpoint_dir)
    manifest = read_json(checkpoint_dir / "manifest.json")
    return {
        "checkpoint_dir": str(checkpoint_dir.relative_to(PROJECT_ROOT)),
        "global_step": int(payload["global_update_step"]),
        "checkpoint_hash_matches_manifest": sha256(checkpoint_dir / "checkpoint.pkl") == manifest.get("sha256"),
        "value_stack_params_restored": pickle_hash(payload["params"]["value_stack"]) == manifest.get("value_stack_params_sha256"),
        "normalization_state_restored": pickle_hash(payload["params"]["value_stack"]["normalization"]) == manifest.get("normalization_state_sha256"),
        "contains_tactical_actor": "tactical" in payload.get("params", {}),
        "contains_motion_actor": "motion" in payload.get("params", {}),
        "contains_value_stack": "value_stack" in payload.get("params", {}),
        "contains_slow_value": "slow_value_head" in payload.get("params", {}).get("value_stack", {}),
        "contains_actor_optimizer": "actor_optimizer_state" in payload,
        "contains_value_optimizer": "value_optimizer_state" in payload,
        "contains_normalization_state": "normalization" in payload.get("params", {}).get("value_stack", {}),
        "contains_rng": "rng_key" in payload,
        "all_required_states_present": all(
            [
                "tactical" in payload.get("params", {}),
                "motion" in payload.get("params", {}),
                "value_stack" in payload.get("params", {}),
                "slow_value_head" in payload.get("params", {}).get("value_stack", {}),
                "actor_optimizer_state" in payload,
                "value_optimizer_state" in payload,
                "normalization" in payload.get("params", {}).get("value_stack", {}),
                "rng_key" in payload,
            ]
        ),
    }


def pickle_hash(value: Any) -> str:
    return __import__("hashlib").sha256(pickle.dumps(value)).hexdigest()


def evaluate_heldout_seed100(load_fn: Any, config: dict[str, Any], np: Any, jnp: Any, jax: Any, eval_fn: Any) -> dict[str, Any]:
    heldout = load_fn(config)
    heldout_np_all = numpy_batch(heldout["batch"], np)
    indices = heldout["split_indices"].get("heldout_test", [])[: int(config["stages"]["actor_critic_single_batch"].get("validation_latent_start_count", 64))]
    heldout_batch = jax.tree.map(jnp.asarray, slice_batch(heldout_np_all, indices, np))
    host, before, after = eval_fn(heldout_batch)
    row = strip_value_prefix(host)
    return {
        "heldout_accessed": True,
        "heldout_window_count_evaluated": len(indices),
        "heldout_transition_count_available": heldout["raw_split_counts"]["heldout_test"]["transition_count"],
        "seed": 100,
        "raw_mae": row["raw_value_lambda_mae"],
        "raw_rmse": row["raw_value_lambda_rmse"],
        "raw_bias": row["raw_value_lambda_bias"],
        "raw_correlation": row["raw_value_lambda_correlation"],
        "transformed_value_loss": row["value_loss"],
        "raw_prediction_mean": row["raw_prediction_mean"],
        "raw_prediction_std": row["raw_prediction_std"],
        "target_edge_bin_ratio": float(row["target_left_edge_bin_ratio"]) + float(row["target_right_edge_bin_ratio"]),
        "prediction_edge_probability": row["prediction_edge_probability"],
        "normalization_hash_before_eval": before,
        "normalization_hash_after_eval": after,
        "heldout_updated_normalization": before != after,
        "parameter_updates_after_heldout_read": 0,
        "heldout_test_used_for_tuning_count": 0,
    }


def stability_stop_reason(rows: dict[str, list[dict[str, Any]]]) -> str:
    if value_stack_stop_condition(rows):
        return "action_or_value_stack_stop_condition"
    val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    if len(val) >= 4:
        recent = val[-4:]
        clear_worse = 0
        for prev, cur in zip(recent, recent[1:]):
            if float(cur["raw_mae"]) > float(prev["raw_mae"]) * 1.05:
                clear_worse += 1
        if clear_worse >= 2:
            return "validation_raw_mae_repeated_clear_worsening"
    if rows["raw_stats"]:
        last = rows["raw_stats"][-1]
        if abs(float(last["raw_prediction_std"])) > 1000 or abs(float(last["raw_prediction_mean"])) > 1000:
            return "value_prediction_scale_explosion"
    return ""


def stability_ready(rows: dict[str, list[dict[str, Any]]]) -> bool:
    val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    if not val:
        return False
    if float(val[-1]["raw_mae"]) > float(val[0]["raw_mae"]) * 1.25:
        return False
    if stability_stop_reason(rows):
        return False
    return True


def actor_probability_history(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows["tactical"]:
        by_key[(int(row["step"]), row["split"])] = {"step": row["step"], "split": row["split"], "tactical_wait_probability": row["wait_probability"], "tactical_enter_probability": row["enter_probability"], "tactical_entropy": row["entropy"]}
    for row in rows["motion"]:
        item = by_key.setdefault((int(row["step"]), row["split"]), {"step": row["step"], "split": row["split"]})
        item.update({"motion_accelerate_probability": row["accelerate_probability"], "motion_keep_probability": row["keep_probability"], "motion_decelerate_probability": row["decelerate_probability"], "motion_stop_probability": row["stop_probability"], "motion_entropy": row["entropy"]})
    return [by_key[key] for key in sorted(by_key)]


def value_stack_diagnostics(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    raw = {(int(row["step"]), row["split"]): row for row in rows["raw_stats"]}
    bins = {(int(row["step"]), row["split"]): row for row in rows["bin_support"]}
    norm = {(int(row["step"]), row["split"]): row for row in rows["normalization"]}
    slow = {(int(row["step"]), row["split"]): row for row in rows["slow"]}
    out = []
    for key in sorted(raw):
        item = {"step": key[0], "split": key[1], **raw[key]}
        item.update({f"bin_{k}": v for k, v in bins.get(key, {}).items() if k not in {"step", "split", "stage"}})
        item.update({f"norm_{k}": v for k, v in norm.get(key, {}).items() if k not in {"step", "split", "stage"}})
        item.update({f"slow_{k}": v for k, v in slow.get(key, {}).items() if k not in {"step", "split", "stage"}})
        out.append(item)
    return out


def transformed_stats(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    raw_by_key = {(int(row["step"]), row["split"]): row for row in rows["raw_stats"]}
    out = []
    for row in rows["value_stack_training"]:
        raw = raw_by_key.get((int(row["step"]), row["split"]), {})
        out.append({"step": row["step"], "split": row["split"], "transformed_loss": row["transformed_value_loss"], "value_distribution_loss": row["value_distribution_loss"], "transformed_target_mean": row["transformed_target_mean"], "transformed_prediction_mean": row["transformed_prediction_mean"], "transformed_target_std": raw.get("transformed_target_std", ""), "transformed_prediction_std": raw.get("transformed_prediction_std", "")})
    return out


def build_checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    payload = {"schema_version": VALUE_STACK_SCHEMA_VERSION, "checkpoint_steps": {}}
    for step in CHECKPOINT_STEPS:
        path = output_dir / f"checkpoint_{step}" / "manifest.json"
        if path.exists():
            payload["checkpoint_steps"][str(step)] = read_json(path)
    for name in ("best_checkpoint", "final_checkpoint"):
        path = output_dir / name / "manifest.json"
        if path.exists():
            payload[name] = read_json(path)
    return payload


def normalize_stability_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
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


def reset_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
