from __future__ import annotations

import json
import math
import os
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
    init_actor_critic_params,
    jax_mask_features,
    latent_dim_from_config,
    select_actor_critic_windows,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_scale_recovery_audit import output_layer_zero_initialized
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
    init_value_stack_params,
    legacy_value_path_disable_audit,
    normalization_state_audit,
    normalization_state_hash,
    normalize_value_stack_smoke_hard_errors,
    read_json,
    restore_value_stack_checkpoint_audit,
    save_value_stack_checkpoint,
    strip_value_prefix,
    update_slow_value,
    value_representation_audit,
    value_stack_checkpoint_manifest,
    value_stack_implementation,
    value_stack_loss,
    value_stack_stop_condition,
    write_json,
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


DEFAULT_VALUE_STACK_JOINT_SMOKE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_joint_smoke_100"
JOINT_RECORD_STEPS = [0, 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def run_value_stack_joint_smoke_100(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_STACK_JOINT_SMOKE_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    reset_joint_smoke_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["joint_updates"] = 100
    stage_cfg["checkpoint_step"] = 50
    stage_cfg["joint_record_steps"] = JOINT_RECORD_STEPS
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_joint_smoke_100"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_joint_smoke_100"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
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
        raise RuntimeError(f"M8C-3.3 joint smoke requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    expected_step = int(stage_cfg["world_model_checkpoint_step"])
    if int(checkpoint_manifest["global_step"]) != expected_step:
        raise ValueError(f"Expected world model checkpoint step {expected_step}, got {checkpoint_manifest['global_step']}")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    selected_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["validation_latent_start_count"])]
    train_np = slice_batch(np_all, selected_indices, np)
    val_np = slice_batch(np_all, validation_indices, np)
    train_batch = jax.tree.map(jnp.asarray, train_np)
    val_batch = jax.tree.map(jnp.asarray, val_np)
    write_json(
        output_dir / "batch_manifest.json",
        {
            "train_latent_start_count": len(selected_indices),
            "validation_seed42_latent_start_count": len(validation_indices),
            "train_indices_first_10": [int(value) for value in selected_indices[:10]],
            "validation_indices_first_10": [int(value) for value in validation_indices[:10]],
            "seed100_used": False,
            "fresh_joint_initialization": True,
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
        diagnostics = action_mask_diagnostics(
            safety,
            action["vehicle_action"],
            reward,
            continuation,
            value_aux["returns_raw"],
            value_aux["value_raw"],
            value_aux["slow_raw"],
            actor_objective,
            tact_entropy,
            motion_entropy,
            jnp,
        )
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
            **value_metrics,
            **diagnostics,
        }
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
    rng = jax.random.PRNGKey(int(stage_cfg["seed"]) + 3300)
    rng, actor_key, value_key = jax.random.split(rng, 3)
    ac_params = init_actor_critic_params(
        actor_key,
        config={"stages": {"value_stack_smoke": stage_cfg}, "world_model": smoke_config["world_model"]},
        latent_dim=latent_dim_from_config(smoke_config),
        jnp=jnp,
        jax=jax,
        stage_name="value_stack_smoke",
    )
    value_params = init_value_stack_params(value_key, config=smoke_config, latent_dim=latent_dim_from_config(smoke_config), jnp=jnp, jax=jax)
    initial_ac = jax.tree.map(lambda value: value.copy(), {"tactical": ac_params["tactical"], "motion": ac_params["motion"]})
    initial_value = jax.tree.map(lambda value: value.copy(), value_params)
    initial_value_hash = hash_tree(value_params, jax=jax, np=np)
    initial_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    actor_opt = actor_tx.init({"tactical": ac_params["tactical"], "motion": ac_params["motion"]})
    value_opt = value_tx.init(value_params["value_head"])

    write_json(output_dir / "legacy_value_path_disable_audit.json", legacy_value_path_disable_audit())
    write_json(output_dir / "official_module_reuse_audit.json", {"source": "value_stack_single_batch", "lambda_return": "dreamerv3.agent.lambda_return", "raw_scalar_critic_disabled": True})
    write_json(output_dir / "value_representation_audit.json", value_representation_audit(jnp))
    write_json(
        output_dir / "initialization_audit.json",
        {
            "fresh_initialization": True,
            "loaded_stage_a_checkpoint": False,
            "loaded_fixed_five_update_checkpoint": False,
            "loaded_pre_fix_checkpoint": False,
            "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
            "world_model_checkpoint_step": checkpoint_manifest.get("global_step"),
            "value_head_outscale": float(stage_cfg["value_stack"].get("outscale", 0.0)),
            "outscale_zero_effective": output_layer_zero_initialized(value_params, jax=jax, jnp=jnp),
            "initial_actor_critic_sha256": hash_tree({"tactical": ac_params["tactical"], "motion": ac_params["motion"]}, jax=jax, np=np),
            "initial_value_stack_sha256": initial_value_hash,
            "initial_normalization_state_sha256": initial_norm_hash,
            "seed": int(stage_cfg["seed"]) + 3300,
        },
    )
    write_json(output_dir / "run_boundaries.json", {"requested_updates": 100, "auto_extend_beyond_100": False, "seed100_access_allowed": False, "world_model_training_enabled": False})

    record_steps = set(JOINT_RECORD_STEPS)
    record_eval(0, ac_params, value_params)
    best_validation_mae = float(strip_value_prefix(eval_host(ac_params, value_params, val_batch)[0])["raw_value_lambda_mae"])
    best_validation_step = 0
    best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
    best_value = jax.tree.map(lambda value: value.copy(), value_params)
    stopped_early = False
    stop_reason = "completed_100_updates"

    for step in range(1, 101):
        ac_params, value_params, actor_opt, value_opt, step_metrics = joint_update(ac_params, value_params, actor_opt, value_opt, train_batch)
        host = host_metrics(step_metrics)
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
        if step in record_steps:
            record_eval(step, ac_params, value_params)
            latest_val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42" and int(row["step"]) == step][-1]
            mae = float(latest_val["raw_mae"])
            if mae < best_validation_mae:
                best_validation_mae = mae
                best_validation_step = step
                best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
                best_value = jax.tree.map(lambda value: value.copy(), value_params)
        if step == 50:
            save_value_stack_checkpoint(
                output_dir / "resume_checkpoint",
                ac_params=ac_params,
                value_params=value_params,
                actor_optimizer_state=actor_opt,
                value_optimizer_state=value_opt,
                global_step=step,
                config=effective_config,
                rng_key=rng,
                world_model_checkpoint=world_model_checkpoint,
                replay_hash=sha256(REPLAY_PATH),
                observation_spec_hash=sha256(OBS_SPEC_PATH),
                jax=jax,
            )
            restore_precheck = restore_value_stack_checkpoint_audit(output_dir / "resume_checkpoint", ac_params, value_params, jax=jax)
            if not restore_precheck.get("value_stack_params_restored") or not restore_precheck.get("normalization_state_restored"):
                hard_errors["checkpoint_restore_mismatch_count"] += 1
                stopped_early = True
                stop_reason = "checkpoint_restore_mismatch_at_50"
                break
        if step in record_steps and value_stack_stop_condition(rows):
            stopped_early = True
            stop_reason = "joint_smoke_stop_condition"
            break

    final_step = max([int(row["step"]) for row in rows["value_stack_training"]], default=0)
    save_value_stack_checkpoint(
        output_dir / "best_checkpoint",
        ac_params=best_ac,
        value_params=best_value,
        actor_optimizer_state=actor_opt,
        value_optimizer_state=value_opt,
        global_step=best_validation_step,
        config=effective_config,
        rng_key=rng,
        world_model_checkpoint=world_model_checkpoint,
        replay_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        jax=jax,
    )
    save_value_stack_checkpoint(
        output_dir / "final_checkpoint",
        ac_params=ac_params,
        value_params=value_params,
        actor_optimizer_state=actor_opt,
        value_optimizer_state=value_opt,
        global_step=final_step,
        config=effective_config,
        rng_key=rng,
        world_model_checkpoint=world_model_checkpoint,
        replay_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        jax=jax,
    )

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac, {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}, initial_value, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, int(hard_errors.get("validation_normalization_update_count", 0)), cpu_fallback))
    if stopped_early:
        hard_errors["joint_early_stop_count"] += 1
    hard = normalize_value_stack_smoke_hard_errors(hard_errors)
    restore_audit = {"checkpoint_roundtrip_executed": False}
    if (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = restore_value_stack_checkpoint_audit(output_dir / "resume_checkpoint", ac_params, value_params, jax=jax)
        if not restore_audit.get("normalization_state_restored") or not restore_audit.get("raw_value_output_restored"):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
            hard = normalize_value_stack_smoke_hard_errors(hard_errors)

    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", value_stack_checkpoint_manifest(output_dir))
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_params, initial_norm_hash, normalization_state_hash(value_params["normalization"], jax=jax), int(hard_errors.get("validation_normalization_update_count", 0)), jax=jax))
    write_json(output_dir / "value_stack_implementation.json", value_stack_implementation(value_params, stage_cfg, jax=jax))
    write_rows(output_dir / "joint_training_100_updates.csv", rows["value_stack_training"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"])
    write_rows(output_dir / "seed42_validation.csv", [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"])
    write_rows(output_dir / "raw_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_value_statistics_from_rows(rows["value_stack_training"], rows["raw_stats"]))
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
    write_rows(output_dir / "slow_value_history.csv", rows["slow"])
    write_rows(output_dir / "tactical_action_history.csv", rows["tactical"])
    write_rows(output_dir / "tactical_actor_training.csv", rows["tactical"])
    write_rows(output_dir / "motion_action_history.csv", rows["motion"])
    write_rows(output_dir / "motion_actor_training.csv", rows["motion"])
    write_rows(output_dir / "lambda_return_bootstrap_history.csv", rows["lambda"])
    draw_value_stack_smoke_plots(output_dir, rows)
    copy_plot_names(output_dir)

    val_rows = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    train_rows = [row for row in rows["value_stack_training"] if row["split"] == "train"]
    final_val = val_rows[-1] if val_rows else {}
    final_train = train_rows[-1] if train_rows else {}
    final_tactical = [row for row in rows["tactical"] if row["split"] == "train"][-1]
    final_motion = [row for row in rows["motion"] if row["split"] == "train"][-1]
    ready = joint_smoke_ready(rows, hard, stopped_early, best_validation_step)
    manifest = {
        "stage": "M8C-3.3_value_stack_joint_smoke_100",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "source_value_stack_stage_a_rerun_not_overwritten": True,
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
        "world_model_parameter_sha256": initial_wm_hash,
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "value_stack_implementation_sha256": sha256(PROJECT_ROOT / "src" / "agents" / "vehicle" / "dreamer_adapter" / "value_stack.py"),
        "joint_updates_requested": 100,
        "actual_updates_completed": final_step,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "initial_train_raw_mae": train_rows[0]["raw_mae"] if train_rows else None,
        "final_train_raw_mae": final_train.get("raw_mae"),
        "initial_validation_raw_mae": val_rows[0]["raw_mae"] if val_rows else None,
        "best_validation_step": best_validation_step,
        "best_validation_raw_mae": best_validation_mae,
        "final_validation_raw_mae": final_val.get("raw_mae"),
        "initial_validation_transformed_value_loss": val_rows[0]["transformed_value_loss"] if val_rows else None,
        "final_validation_transformed_value_loss": final_val.get("transformed_value_loss"),
        "final_tactical_wait_probability": final_tactical["wait_probability"],
        "final_tactical_enter_probability": final_tactical["enter_probability"],
        "final_tactical_entropy": final_tactical["entropy"],
        "final_motion_probabilities": {
            "ACCELERATE": final_motion["accelerate_probability"],
            "KEEP": final_motion["keep_probability"],
            "DECELERATE": final_motion["decelerate_probability"],
            "STOP": final_motion["stop_probability"],
        },
        "final_motion_entropy": final_motion["entropy"],
        "world_model_update_count": parameter_audit["world_model_parameter_update_count"],
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "tactical_actor_parameter_update_norm": parameter_audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": parameter_audit["motion_actor_parameter_update_norm"],
        "value_head_parameter_update_norm": parameter_audit["value_head_parameter_update_norm"],
        "slow_value_parameter_update_norm": parameter_audit["slow_value_parameter_update_norm"],
        "seed42_gradient_access_count": 0,
        "seed100_accessed": False,
        "checkpoint_restore_audit": restore_audit,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_500_update_short_stability_validation": ready,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    return manifest


def reset_joint_smoke_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def update_slow_value_norm(initial: Any, final: Any, jax: Any, jnp: Any) -> Any:
    deltas = jax.tree.map(lambda a, b: b - a, initial, final)
    leaves = [jnp.sum(jnp.square(leaf)) for leaf in jax.tree.leaves(deltas)]
    return jnp.sqrt(sum(leaves)) if leaves else jnp.asarray(0.0)


def lambda_bootstrap_row(step: int, split: str, host: dict[str, Any]) -> dict[str, Any]:
    row = strip_value_prefix(host)
    return {
        "step": step,
        "split": split,
        "raw_lambda_return_mean": row["raw_lambda_return_mean"],
        "raw_lambda_return_std": row["raw_lambda_return_std"],
        "raw_lambda_return_min": row["raw_lambda_return_min"],
        "raw_lambda_return_max": row["raw_lambda_return_max"],
        "continuation_probability_mean": row["continuation_mean"],
        "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
        "normalized_advantage_mean": row["normalized_advantage_mean"],
        "normalized_advantage_std": row["normalized_advantage_std"],
        "actor_objective_scale": row["actor_objective_scale"],
        "actor_objective": row["actor_objective"],
    }


def transformed_value_statistics_from_rows(value_rows: list[dict[str, Any]], raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    raw_by_key = {(int(row["step"]), row["split"]): row for row in raw_rows}
    out = []
    for row in value_rows:
        raw = raw_by_key.get((int(row["step"]), row["split"]), {})
        out.append(
            {
                "step": row["step"],
                "split": row["split"],
                "transformed_loss": row["transformed_value_loss"],
                "value_distribution_loss": row["value_distribution_loss"],
                "transformed_target_mean": row["transformed_target_mean"],
                "transformed_prediction_mean": row["transformed_prediction_mean"],
                "transformed_target_std": raw.get("transformed_target_std", ""),
                "transformed_prediction_std": raw.get("transformed_prediction_std", ""),
            }
        )
    return out


def joint_smoke_ready(rows: dict[str, list[dict[str, Any]]], hard: dict[str, int], stopped_early: bool, best_step: int) -> bool:
    if stopped_early or any(value != 0 for value in hard.values()):
        return False
    val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    if len(val) < 2:
        return False
    val0 = float(val[0]["raw_mae"])
    valf = float(val[-1]["raw_mae"])
    transformed0 = float(val[0]["transformed_value_loss"])
    transformedf = float(val[-1]["transformed_value_loss"])
    if max(val0, valf) >= 100000.0:
        return False
    if best_step <= 0 and valf > val0 * 1.02:
        return False
    if transformedf > transformed0 * 1.02:
        return False
    for row in rows["bin_support"]:
        if row["edge_saturation_detected"] in {True, "True", "true"}:
            return False
    tactical = [row for row in rows["tactical"] if row["split"] == "train"]
    motion = [row for row in rows["motion"] if row["split"] == "train"]
    if tactical:
        last = tactical[-1]
        if max(float(last["wait_probability"]), float(last["enter_probability"])) > 0.98 or float(last["entropy"]) < 1e-4:
            return False
    if motion:
        last = motion[-1]
        if max(float(last["accelerate_probability"]), float(last["keep_probability"]), float(last["decelerate_probability"]), float(last["stop_probability"])) > 0.95 or float(last["entropy"]) < 1e-4:
            return False
    return True


def copy_plot_names(output_dir: Path) -> None:
    mapping = {
        "transformed_value_loss.png": "transformed_validation_loss.png",
        "action_distribution.png": "action_distribution.png",
        "entropy_curves.png": "actor_entropy.png",
        "normalization_scale.png": "normalization_scale.png",
    }
    for source, target in mapping.items():
        src = output_dir / source
        dst = output_dir / target
        if src.exists() and src != dst:
            shutil.copyfile(src, dst)
    draw_online_slow_value_distance(output_dir)


def draw_online_slow_value_distance(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "slow_value_history.csv"
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("stage") == "joint_smoke" and row.get("split") == "train"]
    if not rows:
        return
    plt.figure(figsize=(7, 4))
    plt.plot([int(row["step"]) for row in rows], [float(row["online_slow_value_mean_distance"]) for row in rows], label="online-slow value distance")
    plt.xlabel("update")
    plt.ylabel("mean distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "online_slow_value_distance.png")
    plt.close()
