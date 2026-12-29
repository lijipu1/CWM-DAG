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
    jax_mask_features,
    select_actor_critic_windows,
    tree_stats,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    append_joint_rows,
    build_parameter_update_audit,
    build_value_stack_hard_errors,
    draw_value_stack_smoke_plots,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    finite_metrics_like,
    load_value_stack_checkpoint,
    mlp_apply,
    normalization_state_hash,
    normalize_stats,
    read_json,
    save_value_stack_checkpoint,
    stable_softmax,
    strip_value_prefix,
    twohot_loss,
    twohot_pred_from_logits,
    update_slow_value,
    value_bins,
    value_stack_loss,
    value_stack_stop_condition,
    write_json,
)
from .value_stack_joint_smoke import copy_plot_names, lambda_bootstrap_row, transformed_value_statistics_from_rows, update_slow_value_norm
from .value_stack_slowtar_false_smoke import normalize_slowtar_false_hard_errors, slowtar_fix_audit
from .value_stack_stability_500 import (
    DEFAULT_PREVIOUS_RUN_DIR,
    actor_probability_history,
    build_checkpoint_manifest,
    locate_step100_checkpoint,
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


DEFAULT_SLOWTAR_FALSE_DRIFT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_slowtar_false_drift_diagnosis"
DIAG_RECORD_STEPS = list(range(100, 151, 5))
DIAG_FINAL_STEP = 150
FIXED_TARGET_UPDATES = 10


def run_value_stack_slowtar_false_drift_diagnosis(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_SLOWTAR_FALSE_DRIFT_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    previous_run_dir = previous_run_dir.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.time()

    resume_checkpoint = locate_step100_checkpoint(previous_run_dir)
    resume_manifest = read_json(resume_checkpoint / "manifest.json")
    if int(resume_manifest.get("global_update_step", -1)) != 100:
        raise ValueError(f"Expected resume checkpoint global_step=100, got {resume_manifest.get('global_update_step')}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    original_stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    if bool(original_stage_cfg["value_stack"].get("slowtar")) is not True:
        raise ValueError("M8C-3.11 expects the checked-in config to remain slowtar=true before the single-factor override.")
    stage_cfg = deepcopy(original_stage_cfg)
    stage_cfg["joint_updates"] = DIAG_FINAL_STEP
    stage_cfg["record_steps"] = list(DIAG_RECORD_STEPS)
    stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_slowtar_false_drift_diagnosis"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_slowtar_false_drift_diagnosis"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "target_global_step": DIAG_FINAL_STEP,
            "additional_updates": DIAG_FINAL_STEP - 100,
            "record_every_updates": 5,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "single_factor_change": "value_stack.slowtar true->false",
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
        raise RuntimeError(f"M8C-3.11 requires GPU backend, got {backend} {devices}")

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
        last = jnp.zeros_like(continuation)
        term = 1.0 - continuation
        zero_value = jnp.zeros_like(value_aux["value_raw"])
        reward_component = dreamer_lambda_return(last, term, reward, zero_value, zero_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        bootstrap_component = value_aux["returns_raw"] - reward_component
        bootstrap_source = value_aux["value_raw"][:, :-1]
        returns_abs = jnp.maximum(jnp.abs(value_aux["returns_raw"]).mean(), 1e-8)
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
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, value_aux["returns_raw"], value_aux["value_raw"], value_aux["slow_raw"], actor_objective, tact_entropy, motion_entropy, jnp)
        raw_error = jnp.abs(value_aux["value_raw"][:, :-1] - value_aux["returns_raw"])
        metrics = {
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "actor_objective": actor_objective,
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "reward_mean": reward.mean(),
            "reward_std": reward.std(),
            "immediate_imagined_reward_mean": reward[:, 1:2].mean(),
            "immediate_imagined_reward_std": reward[:, 1:2].std(),
            "continuation_mean": continuation.mean(),
            "accumulated_reward_return_mean": reward_component.mean(),
            "accumulated_reward_return_std": reward_component.std(),
            "reward_contribution_ratio": jnp.abs(reward_component).mean() / returns_abs,
            "bootstrap_value_mean": bootstrap_source.mean(),
            "bootstrap_value_std": bootstrap_source.std(),
            "discounted_bootstrap_mean": bootstrap_component.mean(),
            "discounted_bootstrap_std": bootstrap_component.std(),
            "bootstrap_contribution_ratio": jnp.abs(bootstrap_component).mean() / returns_abs,
            "raw_lambda_return_median": jnp.quantile(value_aux["returns_raw"], 0.5),
            "raw_lambda_return_q90": jnp.quantile(value_aux["returns_raw"], 0.9),
            "raw_lambda_return_q99": jnp.quantile(value_aux["returns_raw"], 0.99),
            "reward_component_median": jnp.quantile(reward_component, 0.5),
            "reward_component_q90": jnp.quantile(reward_component, 0.9),
            "reward_component_q99": jnp.quantile(reward_component, 0.99),
            "bootstrap_component_median": jnp.quantile(bootstrap_component, 0.5),
            "bootstrap_component_q90": jnp.quantile(bootstrap_component, 0.9),
            "bootstrap_component_q99": jnp.quantile(bootstrap_component, 0.99),
            "raw_abs_error_median": jnp.quantile(raw_error, 0.5),
            "raw_abs_error_q90": jnp.quantile(raw_error, 0.9),
            "raw_abs_error_q99": jnp.quantile(raw_error, 0.99),
            **value_metrics,
            **diagnostics,
        }
        aux = {**value_aux, "feat_tensor": feat_tensor, "reward_component": reward_component, "bootstrap_component": bootstrap_component}
        return actor_loss, value_loss, metrics, aux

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

    hard_errors: Counter[str] = Counter()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    update_metrics_by_step: dict[int, dict[str, Any]] = {100: {"value_gradient_norm": 0.0, "online_value_parameter_update_norm": 0.0}}

    def record_eval(step: int, current_ac: dict[str, Any], current_value: dict[str, Any]) -> None:
        train_host, train_before, train_after = eval_host(current_ac, current_value, train_batch)
        val_host, val_before, val_after = eval_host(current_ac, current_value, val_batch)
        cumulative_value_update = tree_stats(initial_value["value_head"], current_value["value_head"], jax=jax, np=np)["update_norm"]
        latest_update = update_metrics_by_step.get(step, {})
        for split, host, before, after in (
            ("train", train_host, train_before, train_after),
            ("validation_seed42", val_host, val_before, val_after),
        ):
            clean = strip_value_prefix(host)
            clean["value_gradient_norm"] = latest_update.get("value_gradient_norm", 0.0)
            clean["online_value_parameter_update_norm"] = cumulative_value_update
            append_joint_rows(rows, step=step, split=split, host=clean, norm_before=before, norm_after=after)
            rows["lambda"].append(lambda_bootstrap_row(step, split, clean))
            rows["reward_component"].append(reward_component_row(step, split, clean))
            rows["bootstrap_component"].append(bootstrap_component_row(step, split, clean))
            rows["lambda_decomposition"].append(lambda_decomposition_row(step, split, clean))
            rows["online_value"].append(online_value_row(step, split, clean))
            rows["value_target"].append(value_target_row(step, split, clean))
            rows["validation_detail"].append(validation_detail_row(step, split, clean))
        if val_before != val_after:
            hard_errors["validation_normalization_update_count"] += 1

    stopped_early = False
    stop_reason = "completed_to_global_step_150"
    checkpoint_restore_audits: list[dict[str, Any]] = []
    record_eval(100, ac_params, value_params)
    baseline_by_split = build_baselines(rows)

    for step in range(101, DIAG_FINAL_STEP + 1):
        ac_params, value_params, actor_opt, value_opt, metrics = joint_update(ac_params, value_params, actor_opt, value_opt, train_batch)
        host = host_metrics(metrics)
        update_metrics_by_step[step] = host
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
        if step in DIAG_RECORD_STEPS:
            record_eval(step, ac_params, value_params)
            if value_stack_stop_condition(rows):
                stopped_early = True
                stop_reason = "action_or_value_stack_stop_condition"
                break

    final_step = max([int(row["step"]) for row in rows["value_stack_training"]], default=100)
    save_value_stack_checkpoint(output_dir / "final_checkpoint", ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=final_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
    audit = restore_full_checkpoint_audit(output_dir / "final_checkpoint")
    checkpoint_restore_audits.append(audit)
    if not audit["all_required_states_present"] or not audit["checkpoint_hash_matches_manifest"]:
        hard_errors["checkpoint_restore_mismatch_count"] += 1

    fixed_target_rows = run_fixed_target_fit(
        ac_params=initial_ac,
        value_params=initial_value,
        train_batch=train_batch,
        wm_params=wm_params,
        model=model,
        thresholds=thresholds,
        stage_cfg=stage_cfg,
        smoke_config=smoke_config,
        value_tx=value_tx,
        dreamer_lambda_return=dreamer_lambda_return,
        jax=jax,
        jnp=jnp,
        nj=nj,
        optax=optax,
    )

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac, {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}, initial_value, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, int(hard_errors.get("validation_normalization_update_count", 0)), cpu_fallback))
    hard = normalize_slowtar_false_hard_errors(hard_errors)
    add_relative_drift(rows, baseline_by_split)
    timeline = drift_timeline(rows)
    conclusion = diagnose_remaining_drift(rows, fixed_target_rows, timeline)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_restore_audit.json", {"checkpoint_restore_audits": checkpoint_restore_audits, "all_checkpoint_restores_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] for item in checkpoint_restore_audits)})
    write_json(output_dir / "checkpoint_manifest.json", build_checkpoint_manifest(output_dir))
    write_rows(output_dir / "joint_training_50_updates.csv", rows["value_stack_training"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in rows["validation_detail"] if row["split"] == "validation_seed42"])
    write_rows(output_dir / "reward_component_history.csv", rows["reward_component"])
    write_rows(output_dir / "bootstrap_component_history.csv", rows["bootstrap_component"])
    write_rows(output_dir / "lambda_return_decomposition.csv", rows["lambda_decomposition"])
    write_rows(output_dir / "online_value_history.csv", rows["online_value"])
    write_rows(output_dir / "value_target_history.csv", rows["value_target"])
    write_rows(output_dir / "raw_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_value_statistics_from_rows(rows["value_stack_training"], rows["raw_stats"]))
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
    write_rows(output_dir / "slow_value_history.csv", rows["slow"])
    write_rows(output_dir / "tactical_action_history.csv", rows["tactical"])
    write_rows(output_dir / "motion_action_history.csv", rows["motion"])
    write_rows(output_dir / "actor_probability_history.csv", actor_probability_history(rows))
    write_rows(output_dir / "value_stack_diagnostics.csv", value_stack_diagnostics(rows))
    write_rows(output_dir / "fixed_target_fit.csv", fixed_target_rows)
    write_json(output_dir / "drift_timeline.json", timeline)
    write_json(output_dir / "remaining_drift_diagnosis.json", conclusion)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_value_stack_smoke_plots(output_dir, rows)
    copy_plot_names(output_dir)
    draw_diagnosis_plots(output_dir)
    if (output_dir / "raw_validation_mae.png").exists():
        shutil.copyfile(output_dir / "raw_validation_mae.png", output_dir / "validation_raw_mae.png")

    val_rows = [row for row in rows["validation_detail"] if row["split"] == "validation_seed42"]
    train_rows = [row for row in rows["validation_detail"] if row["split"] == "train"]
    final_tactical = [row for row in rows["tactical"] if row["split"] == "train"][-1]
    final_motion = [row for row in rows["motion"] if row["split"] == "train"][-1]
    manifest = {
        "stage": "M8C-3.11_slowtar_false_remaining_value_bootstrap_drift_diagnosis",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "actual_final_global_step": final_step,
        "additional_updates_completed": final_step - 100,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "single_factor_condition": "value_stack.slowtar=false",
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "dreamerv3_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_update_count": parameter_audit["world_model_parameter_update_count"],
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "initial_validation_raw_mae": val_rows[0]["validation_raw_mae"] if val_rows else None,
        "final_validation_raw_mae": val_rows[-1]["validation_raw_mae"] if val_rows else None,
        "initial_validation_transformed_loss": val_rows[0]["transformed_validation_loss"] if val_rows else None,
        "final_validation_transformed_loss": val_rows[-1]["transformed_validation_loss"] if val_rows else None,
        "initial_bootstrap_contribution_ratio": rows["bootstrap_component"][1]["bootstrap_contribution_ratio"] if len(rows["bootstrap_component"]) > 1 else None,
        "final_bootstrap_contribution_ratio": [row for row in rows["bootstrap_component"] if row["split"] == "validation_seed42"][-1]["bootstrap_contribution_ratio"],
        "fixed_target_initial_raw_mae": fixed_target_rows[0]["raw_mae"],
        "fixed_target_final_raw_mae": fixed_target_rows[-1]["raw_mae"],
        "fixed_target_raw_mae_improved": float(fixed_target_rows[-1]["raw_mae"]) < float(fixed_target_rows[0]["raw_mae"]),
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
        "drift_timeline": timeline,
        "remaining_drift_diagnosis": conclusion,
        "seed42_gradient_access_count": 0,
        "seed100_accessed": False,
        "checkpoint_restore_all_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] for item in checkpoint_restore_audits),
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_longer_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def run_fixed_target_fit(
    *,
    ac_params: dict[str, Any],
    value_params: dict[str, Any],
    train_batch: dict[str, Any],
    wm_params: dict[str, Any],
    model: Any,
    thresholds: ImaginedSafetyThresholds,
    stage_cfg: dict[str, Any],
    smoke_config: dict[str, Any],
    value_tx: Any,
    dreamer_lambda_return: Any,
    jax: Any,
    jnp: Any,
    nj: Any,
    optax: Any,
) -> list[dict[str, Any]]:
    def fixed_rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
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

        _, feat, _action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        _loss, _metrics, aux = value_stack_loss(current_value, feat_tensor, reward, continuation, config=smoke_config, update_normalization=False, dreamer_lambda_return=dreamer_lambda_return, jax=jax, jnp=jnp)
        return feat_tensor, jax.lax.stop_gradient(aux["returns_raw"]), jax.lax.stop_gradient(aux["target_transformed"]), value_params["normalization"]

    _, fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, train_batch, seed=int(stage_cfg["seed"]))
    fixed_feat, fixed_returns_raw, fixed_target_transformed, fixed_norm = fixed
    bins = value_bins(jnp, int(stage_cfg["value_stack"]["bins"]))
    voffset, vscale = normalize_stats(fixed_norm["valnorm"], stage_cfg["value_stack"]["valnorm"], jnp)

    def fixed_metrics(value_head: Any) -> dict[str, Any]:
        logits = mlp_apply(value_head, fixed_feat, jnp)
        pred_transformed = twohot_pred_from_logits(logits, bins, jnp)
        raw_prediction = pred_transformed[:, :-1] * vscale + voffset
        raw_error = raw_prediction - fixed_returns_raw
        probs = stable_softmax(logits[:, :-1], jnp)
        loss = twohot_loss(logits[:, :-1], fixed_target_transformed, bins, jnp).mean()
        return {
            "transformed_loss": loss,
            "raw_mae": jnp.abs(raw_error).mean(),
            "raw_bias": raw_error.mean(),
            "raw_prediction_mean": raw_prediction.mean(),
            "raw_prediction_std": raw_prediction.std(),
            "raw_target_mean": fixed_returns_raw.mean(),
            "raw_target_std": fixed_returns_raw.std(),
            "probability_sum_error": jnp.abs(probs.sum(-1) - 1.0).max(),
        }

    def fixed_loss(value_head: Any):
        metrics = fixed_metrics(value_head)
        return metrics["transformed_loss"], metrics

    @jax.jit
    def fixed_update(value_head: Any, value_state: Any):
        (loss, metrics), grads = jax.value_and_grad(fixed_loss, has_aux=True)(value_head)
        updates, new_state = value_tx.update(grads, value_state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        metrics = {**metrics, "gradient_norm": optax.global_norm(grads), "loss_value": loss}
        return new_head, new_state, metrics

    current_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    state = value_tx.init(current_head)
    rows: list[dict[str, Any]] = []
    rows.append({"update": 0, **host_metrics(fixed_metrics(current_head)), "value_head_update_norm": 0.0, "normalization_updated": False, "actor_updated": False, "slow_value_updated": False})
    initial_head = jax.tree.map(lambda x: x.copy(), current_head)
    for update in range(1, FIXED_TARGET_UPDATES + 1):
        current_head, state, metrics = fixed_update(current_head, state)
        host = host_metrics(metrics)
        host["value_head_update_norm"] = tree_stats(initial_head, current_head, jax=jax, np=__import__("numpy"))["update_norm"]
        host["normalization_updated"] = False
        host["actor_updated"] = False
        host["slow_value_updated"] = False
        rows.append({"update": update, **host})
    return rows


def reward_component_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "immediate_imagined_reward_mean": row["immediate_imagined_reward_mean"],
        "immediate_imagined_reward_std": row["immediate_imagined_reward_std"],
        "accumulated_reward_return_mean": row["accumulated_reward_return_mean"],
        "accumulated_reward_return_std": row["accumulated_reward_return_std"],
        "reward_contribution_ratio": row["reward_contribution_ratio"],
        "reward_component_median": row["reward_component_median"],
        "reward_component_q90": row["reward_component_q90"],
        "reward_component_q99": row["reward_component_q99"],
    }


def bootstrap_component_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "bootstrap_value_mean": row["bootstrap_value_mean"],
        "bootstrap_value_std": row["bootstrap_value_std"],
        "discounted_bootstrap_mean": row["discounted_bootstrap_mean"],
        "discounted_bootstrap_std": row["discounted_bootstrap_std"],
        "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
        "bootstrap_component_median": row["bootstrap_component_median"],
        "bootstrap_component_q90": row["bootstrap_component_q90"],
        "bootstrap_component_q99": row["bootstrap_component_q99"],
    }


def lambda_decomposition_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "raw_lambda_return_mean": row["raw_lambda_return_mean"],
        "raw_lambda_return_std": row["raw_lambda_return_std"],
        "raw_lambda_return_median": row["raw_lambda_return_median"],
        "raw_lambda_return_q90": row["raw_lambda_return_q90"],
        "raw_lambda_return_q99": row["raw_lambda_return_q99"],
        "reward_contribution_ratio": row["reward_contribution_ratio"],
        "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
    }


def online_value_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "raw_prediction_mean": row["raw_prediction_mean"],
        "raw_prediction_std": row["raw_prediction_std"],
        "transformed_prediction_mean": row["transformed_prediction_mean"],
        "transformed_prediction_std": row["transformed_prediction_std"],
        "prediction_bias": row["raw_value_lambda_bias"],
        "online_value_parameter_update_norm": row["online_value_parameter_update_norm"],
        "value_gradient_norm": row["value_gradient_norm"],
    }


def value_target_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "raw_target_mean": row["raw_target_mean"],
        "raw_target_std": row["raw_target_std"],
        "transformed_target_mean": row["transformed_lambda_return_mean"],
        "transformed_target_std": row["transformed_lambda_return_std"],
    }


def validation_detail_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "validation_raw_mae": row["raw_value_lambda_mae"],
        "median_absolute_error": row["raw_abs_error_median"],
        "q90_absolute_error": row["raw_abs_error_q90"],
        "q99_absolute_error": row["raw_abs_error_q99"],
        "transformed_validation_loss": row["value_loss"],
    }


def build_baselines(rows: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    baselines: dict[str, dict[str, float]] = {}
    for split in ("train", "validation_seed42"):
        target = [row for row in rows["value_target"] if row["split"] == split][0]
        pred = [row for row in rows["online_value"] if row["split"] == split][0]
        bootstrap = [row for row in rows["bootstrap_component"] if row["split"] == split][0]
        val = [row for row in rows["validation_detail"] if row["split"] == split][0]
        reward = [row for row in rows["reward_component"] if row["split"] == split][0]
        baselines[split] = {
            "raw_prediction_mean": float(pred["raw_prediction_mean"]),
            "raw_prediction_std": float(pred["raw_prediction_std"]),
            "bootstrap_contribution_ratio": float(bootstrap["bootstrap_contribution_ratio"]),
            "raw_target_mean": float(target["raw_target_mean"]),
            "raw_target_std": float(target["raw_target_std"]),
            "validation_raw_mae": float(val["validation_raw_mae"]),
            "reward_contribution_ratio": float(reward["reward_contribution_ratio"]),
        }
    return baselines


def add_relative_drift(rows: dict[str, list[dict[str, Any]]], baselines: dict[str, dict[str, float]]) -> None:
    mapping = {
        "online_value": ("raw_prediction_mean", "raw_prediction_std"),
        "bootstrap_component": ("bootstrap_contribution_ratio",),
        "value_target": ("raw_target_mean", "raw_target_std"),
        "validation_detail": ("validation_raw_mae",),
        "reward_component": ("reward_contribution_ratio",),
    }
    for name, keys in mapping.items():
        for row in rows[name]:
            base = baselines[row["split"]]
            for key in keys:
                value = float(row[key])
                row[f"{key}_relative_drift"] = abs(value - base[key]) / max(abs(base[key]), 1e-8)


def drift_timeline(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    val_online = [row for row in rows["online_value"] if row["split"] == "validation_seed42"]
    val_bootstrap = [row for row in rows["bootstrap_component"] if row["split"] == "validation_seed42"]
    val_target = [row for row in rows["value_target"] if row["split"] == "validation_seed42"]
    val_detail = [row for row in rows["validation_detail"] if row["split"] == "validation_seed42"]
    val_reward = [row for row in rows["reward_component"] if row["split"] == "validation_seed42"]
    timeline = {
        "raw_prediction_drift_first_step": first_relative_step(val_online, ("raw_prediction_mean_relative_drift", "raw_prediction_std_relative_drift")),
        "bootstrap_contribution_increase_first_step": first_relative_step(val_bootstrap, ("bootstrap_contribution_ratio_relative_drift",)),
        "lambda_return_target_drift_first_step": first_relative_step(val_target, ("raw_target_mean_relative_drift", "raw_target_std_relative_drift")),
        "validation_mae_worsening_first_step": first_relative_step(val_detail, ("validation_raw_mae_relative_drift",)),
        "reward_component_drift_first_step": first_relative_step(val_reward, ("reward_contribution_ratio_relative_drift",)),
        "raw_prediction_first_increase_step": first_increase_from_baseline(val_online, "raw_prediction_mean", absolute=True),
        "bootstrap_contribution_first_increase_step": first_increase_from_baseline(val_bootstrap, "bootstrap_contribution_ratio"),
        "lambda_return_target_first_change_step": first_increase_from_baseline(val_target, "raw_target_mean", absolute=True),
        "validation_mae_first_increase_step": first_increase_from_baseline(val_detail, "validation_raw_mae"),
        "reward_component_first_change_step": first_increase_from_baseline(val_reward, "reward_contribution_ratio", absolute=True),
    }
    relative_events = {
        "raw_prediction": timeline["raw_prediction_drift_first_step"],
        "bootstrap_contribution": timeline["bootstrap_contribution_increase_first_step"],
        "lambda_return_target": timeline["lambda_return_target_drift_first_step"],
        "validation_mae": timeline["validation_mae_worsening_first_step"],
        "reward_component": timeline["reward_component_drift_first_step"],
    }
    first_change_events = {
        "raw_prediction": timeline["raw_prediction_first_increase_step"],
        "bootstrap_contribution": timeline["bootstrap_contribution_first_increase_step"],
        "lambda_return_target": timeline["lambda_return_target_first_change_step"],
        "validation_mae": timeline["validation_mae_first_increase_step"],
        "reward_component": timeline["reward_component_first_change_step"],
    }
    timeline["ordered_events_relative_10pct"] = ordered_events(relative_events)
    timeline["ordered_events_first_change"] = ordered_events(first_change_events)
    return timeline


def first_relative_step(rows: list[dict[str, Any]], keys: tuple[str, ...], threshold: float = 0.10) -> int | None:
    for row in rows:
        if int(row["step"]) == 100:
            continue
        if any(float(row.get(key, 0.0)) > threshold for key in keys):
            return int(row["step"])
    return None


def first_increase_from_baseline(rows: list[dict[str, Any]], key: str, *, absolute: bool = False) -> int | None:
    if not rows:
        return None
    base = abs(float(rows[0][key])) if absolute else float(rows[0][key])
    for row in rows[1:]:
        value = abs(float(row[key])) if absolute else float(row[key])
        if value > base:
            return int(row["step"])
    return None


def ordered_events(events: dict[str, int | None]) -> list[dict[str, Any]]:
    return [{"event": name, "step": step} for name, step in sorted(((name, step) for name, step in events.items() if step is not None), key=lambda item: (item[1], item[0]))]


def diagnose_remaining_drift(rows: dict[str, list[dict[str, Any]]], fixed_target_rows: list[dict[str, Any]], timeline: dict[str, Any]) -> dict[str, Any]:
    fixed_improved = float(fixed_target_rows[-1]["raw_mae"]) < float(fixed_target_rows[0]["raw_mae"])
    reward_first = timeline["reward_component_drift_first_step"]
    pred_first = timeline["raw_prediction_drift_first_step"]
    boot_first = timeline["bootstrap_contribution_increase_first_step"]
    target_first = timeline["lambda_return_target_drift_first_step"]
    mae_first = timeline["validation_mae_worsening_first_step"]
    if pred_first is not None and (boot_first is None or pred_first <= boot_first):
        likely = "Online Value Objective / Online Value optimization"
    elif boot_first is not None and (target_first is None or boot_first <= target_first):
        likely = "Bootstrap Target / Lambda Return target construction"
    elif reward_first is not None:
        likely = "Reward prediction component drift"
    else:
        likely = "weak residual drift; no single clear first mover within 50 updates"
    return {
        "slowtar_false_has_residual_bootstrap_drift": boot_first is not None,
        "online_value_first_mover": pred_first is not None and (boot_first is None or pred_first <= boot_first),
        "bootstrap_growth_first_mover": boot_first is not None and (pred_first is None or boot_first < pred_first),
        "lambda_return_target_moves": target_first is not None,
        "reward_component_stable": reward_first is None,
        "fixed_target_value_can_learn": fixed_improved,
        "fixed_target_initial_raw_mae": fixed_target_rows[0]["raw_mae"],
        "fixed_target_final_raw_mae": fixed_target_rows[-1]["raw_mae"],
        "most_likely_remaining_root": likely,
        "recommended_next_single_factor": "audit value objective / actor-updated online value target feedback" if fixed_improved else "audit two-hot value objective itself",
        "timeline": {
            "raw_prediction_first": pred_first,
            "bootstrap_first": boot_first,
            "lambda_target_first": target_first,
            "reward_component_first": reward_first,
            "validation_mae_first": mae_first,
            "validation_mae_first_increase": timeline["validation_mae_first_increase_step"],
        },
    }


def draw_diagnosis_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    plot_specs = [
        ("seed42_validation_history.csv", "validation_raw_mae", "validation_raw_mae_vs_step.png"),
        ("bootstrap_component_history.csv", "bootstrap_contribution_ratio", "bootstrap_ratio_vs_step.png"),
        ("reward_component_history.csv", "reward_contribution_ratio", "reward_ratio_vs_step.png"),
        ("online_value_history.csv", "raw_prediction_mean", "raw_prediction_mean_vs_step.png"),
        ("value_target_history.csv", "raw_target_mean", "raw_target_mean_vs_step.png"),
    ]
    for filename, key, image in plot_specs:
        path = output_dir / filename
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("split") == "validation_seed42"]
        if not rows:
            continue
        plt.figure(figsize=(7, 4))
        plt.plot([int(row["step"]) for row in rows], [float(row[key]) for row in rows])
        plt.xlabel("global step")
        plt.ylabel(key)
        plt.tight_layout()
        plt.savefig(output_dir / image)
        plt.close()
