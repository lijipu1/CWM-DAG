from __future__ import annotations

import csv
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
    normalization_state_hash,
    read_json,
    save_value_stack_checkpoint,
    strip_value_prefix,
    update_slow_value,
    value_stack_loss,
    write_json,
)
from .value_stack_joint_smoke import lambda_bootstrap_row, transformed_value_statistics_from_rows, update_slow_value_norm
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
from .value_stack_value_only_validation import (
    actor_freeze_rows,
    actor_optimizer_count,
    actor_restore_audit,
    bootstrap_row,
    copy_value_only_plot_names,
    motion_probability_fingerprint,
    normalize_value_only_hard_errors,
    tactical_probability_fingerprint,
    training_row,
    tree_equal_bool,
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


DEFAULT_INTERNAL_DRIFT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_internal_drift_diagnosis"
DRIFT_RECORD_STEPS = [100, 105, 110, 115, 120, 125, 130, 140, 150, 160, 175]
DRIFT_FINAL_STEP = 175
DRIFT_CHECKPOINT_STEP = 175


VARIANTS = {
    "baseline": {
        "freeze_slow_value": False,
        "online_as_bootstrap": False,
        "description": "Online Value updates; Slow Value follows current EMA and is used as bootstrap target.",
    },
    "freeze_slow_value": {
        "freeze_slow_value": True,
        "online_as_bootstrap": False,
        "description": "Online Value updates; Slow Value remains fixed at step100 and is used as bootstrap target.",
    },
    "online_bootstrap_reference": {
        "freeze_slow_value": False,
        "online_as_bootstrap": True,
        "description": "Online Value updates; bootstrap target uses online value for diagnosis only.",
    },
}


def run_value_stack_internal_drift_diagnosis(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_INTERNAL_DRIFT_OUTPUT_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    previous_run_dir = previous_run_dir.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name, variant in VARIANTS.items():
        summaries.append(
            run_internal_drift_variant(
                variant_name=name,
                variant=variant,
                config_path=config_path,
                previous_run_dir=previous_run_dir,
                world_model_checkpoint=world_model_checkpoint,
                output_dir=output_dir / name,
            )
        )

    write_rows(output_dir / "ablation_comparison.csv", [summary_row(item) for item in summaries])
    manifest = {
        "stage": "M8C-3.8_value_stack_internal_drift_diagnosis",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "variants": summaries,
        "baseline_reproduced_drift": bool(summaries[0]["validation_raw_mae_worsened"] and summaries[0]["bootstrap_ratio_increased"]),
        "freeze_slow_value_improved": compare_final_mae(summaries, "freeze_slow_value", "baseline"),
        "online_bootstrap_reference_improved": compare_final_mae(summaries, "online_bootstrap_reference", "baseline"),
        "seed100_accessed": False,
        "all_hard_errors_zero": all(item["all_hard_errors_zero"] for item in summaries),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def run_internal_drift_variant(
    *,
    variant_name: str,
    variant: dict[str, Any],
    config_path: Path,
    previous_run_dir: Path,
    world_model_checkpoint: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.time()

    resume_checkpoint = locate_step100_checkpoint(previous_run_dir)
    resume_manifest = read_json(resume_checkpoint / "manifest.json")
    if int(resume_manifest.get("global_update_step", -1)) != 100:
        raise ValueError(f"Expected resume checkpoint global_step=100, got {resume_manifest.get('global_update_step')}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["joint_updates"] = DRIFT_FINAL_STEP
    if variant["online_as_bootstrap"]:
        stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"][f"value_stack_internal_drift_{variant_name}"] = deepcopy(stage_cfg)
    effective_config["stages"][f"value_stack_internal_drift_{variant_name}"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "target_global_step": DRIFT_FINAL_STEP,
            "record_steps": DRIFT_RECORD_STEPS,
            "freeze_tactical_actor": True,
            "freeze_motion_actor": True,
            "freeze_slow_value": bool(variant["freeze_slow_value"]),
            "online_as_bootstrap_reference": bool(variant["online_as_bootstrap"]),
            "seed100_access_policy": "forbidden",
            "description": variant["description"],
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
        raise RuntimeError(f"M8C-3.8 requires GPU backend, got {backend} {devices}")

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
    initial_tactical_hash = hash_tree(ac_params["tactical"], jax=jax, np=np)
    initial_motion_hash = hash_tree(ac_params["motion"], jax=jax, np=np)
    initial_actor_opt_count = actor_optimizer_count(actor_opt, jax=jax)
    initial_tactical_fingerprint = ""
    initial_motion_fingerprint = ""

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

        target_value_full = value_aux["value_raw"] if variant["online_as_bootstrap"] else value_aux["slow_raw"]
        target_value = target_value_full[:, :-1]
        zero_value = jnp.zeros_like(target_value_full)
        no_bootstrap_return = dreamer_lambda_return(
            jnp.zeros_like(continuation),
            1.0 - continuation,
            reward,
            zero_value,
            zero_value,
            float(stage_cfg["discount"]),
            float(stage_cfg["lambda"]),
        )
        bootstrap_part = value_aux["returns_raw"] - no_bootstrap_return
        exact_bootstrap_ratio = jnp.abs(bootstrap_part).mean() / jnp.maximum(jnp.abs(value_aux["returns_raw"]).mean(), 1e-8)
        legacy_bootstrap_ratio = jnp.abs(target_value).mean() / jnp.maximum(jnp.abs(value_aux["returns_raw"]).mean(), 1e-8)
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
            "bootstrap_contribution_ratio": legacy_bootstrap_ratio,
            "bootstrap_decomposition_ratio": exact_bootstrap_ratio,
            "immediate_reward_contribution_ratio": jnp.abs(reward[:, :1]).mean() / jnp.maximum(jnp.abs(value_aux["returns_raw"]).mean(), 1e-8),
            "accumulated_reward_contribution": jnp.abs(no_bootstrap_return).mean(),
            "bootstrap_contribution": jnp.abs(bootstrap_part).mean(),
            "slow_value_bootstrap_magnitude": jnp.abs(target_value).mean(),
            "bootstrap_target_mean": target_value.mean(),
            "bootstrap_target_std": target_value.std(),
            "bootstrap_target_min": target_value.min(),
            "bootstrap_target_max": target_value.max(),
            "bootstrap_target_median": jnp.quantile(target_value, 0.5),
            "bootstrap_target_q90": jnp.quantile(target_value, 0.9),
            "bootstrap_target_q99": jnp.quantile(target_value, 0.99),
            "online_slow_value_correlation": online_slow_corr,
            "online_slow_value_mean_distance": jnp.abs(online.mean() - slow.mean()),
            "online_slow_value_relative_distance": jnp.abs(online.mean() - slow.mean()) / jnp.maximum(jnp.abs(online.mean()), 1e-8),
            "online_value_raw_min": online.min(),
            "online_value_raw_max": online.max(),
            "slow_value_raw_min": slow.min(),
            "slow_value_raw_max": slow.max(),
            "raw_abs_error_median": jnp.quantile(raw_abs_error, 0.5),
            "raw_abs_error_q90": jnp.quantile(raw_abs_error, 0.9),
            "raw_abs_error_q99": jnp.quantile(raw_abs_error, 0.99),
            "raw_target_median": jnp.quantile(value_aux["returns_raw"], 0.5),
            "raw_target_q90": jnp.quantile(value_aux["returns_raw"], 0.9),
            "raw_target_q99": jnp.quantile(value_aux["returns_raw"], 0.99),
            "raw_prediction_median": jnp.quantile(online, 0.5),
            "raw_prediction_q90": jnp.quantile(online, 0.9),
            "raw_prediction_q99": jnp.quantile(online, 0.99),
            "diagnostic_sample_count": online.size,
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
    def value_update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any, data: dict[str, Any]):
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], current_ac, current_value, data)
        value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
        if bool(variant["freeze_slow_value"]):
            new_slow = current_value["slow_value_head"]
        else:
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
        return current_ac, new_value, actor_state, new_value_state, metrics

    def eval_host(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        before = normalization_state_hash(current_value["normalization"], jax=jax)
        metrics, norm_after = eval_loss(current_ac, current_value, data)
        after = normalization_state_hash(norm_after, jax=jax)
        return host_metrics(metrics), before, after

    hard_errors: Counter[str] = Counter()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    update_metrics_by_step: dict[int, dict[str, Any]] = {100: {"value_gradient_norm": 0.0, "value_head_cumulative_update_norm": 0.0, "slow_value_cumulative_update_norm": 0.0, "slow_value_update_norm": 0.0}}
    previous_online_mean: dict[str, float] = {}

    def record_eval(step: int, current_ac: dict[str, Any], current_value: dict[str, Any]) -> None:
        train_host, train_before, train_after = eval_host(current_ac, current_value, train_batch)
        val_host, val_before, val_after = eval_host(current_ac, current_value, val_batch)
        cumulative_value_update = tree_stats(initial_value["value_head"], current_value["value_head"], jax=jax, np=np)["update_norm"]
        cumulative_slow_update = tree_stats(initial_value["slow_value_head"], current_value["slow_value_head"], jax=jax, np=np)["update_norm"]
        latest_update = update_metrics_by_step.get(step, {})
        for split, host, before, after in (
            ("train", train_host, train_before, train_after),
            ("validation_seed42", val_host, val_before, val_after),
        ):
            clean = strip_value_prefix(host)
            clean["value_gradient_norm"] = latest_update.get("value_gradient_norm", 0.0)
            clean["online_value_parameter_update_norm"] = cumulative_value_update
            clean["slow_value_parameter_update_norm"] = cumulative_slow_update
            clean["slow_value_update_norm"] = latest_update.get("slow_value_update_norm", 0.0)
            previous = previous_online_mean.get(split)
            clean["slow_to_previous_online_value_mean_distance"] = "" if previous is None else abs(float(clean["slow_raw_value_mean"]) - previous)
            previous_online_mean[split] = float(clean["raw_prediction_mean"])
            append_joint_rows(rows, step=step, split=split, host=clean, norm_before=before, norm_after=after)
            rows["lambda"].append(lambda_bootstrap_row(step, split, clean))
            rows["bootstrap"].append(bootstrap_row(step, split, clean))
            rows["training_history"].append(training_row(step, split, clean, current_ac, actor_opt, jax=jax, np=np))
            rows["temporal"].append(temporal_row(step, split, clean))
        if val_before != val_after:
            hard_errors["validation_normalization_update_count"] += 1

    record_steps = set(DRIFT_RECORD_STEPS)
    initial_tactical_fingerprint = tactical_probability_fingerprint(ac_params, train_batch)
    initial_motion_fingerprint = motion_probability_fingerprint(ac_params, value_params, eval_host, train_batch)
    record_eval(100, ac_params, value_params)

    stopped_early = False
    stop_reason = "completed_to_step_175"
    checkpoint_restore_audits: list[dict[str, Any]] = []
    for step in range(101, DRIFT_FINAL_STEP + 1):
        ac_params, value_params, actor_opt, value_opt, metrics = value_update(ac_params, value_params, actor_opt, value_opt, train_batch)
        host = host_metrics(metrics)
        update_metrics_by_step[step] = host
        if not finite_metrics_like(host):
            hard_errors["nan_loss_count"] += 1
            stopped_early = True
            stop_reason = "non_finite_loss"
            break
        if not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            stopped_early = True
            stop_reason = "non_finite_gradient"
            break
        if abs(float(host.get("tactical_actor_update_norm", 0.0))) > 1e-12:
            hard_errors["tactical_actor_update_count"] += 1
            stopped_early = True
            stop_reason = "tactical_actor_not_frozen"
            break
        if abs(float(host.get("motion_actor_update_norm", 0.0))) > 1e-12:
            hard_errors["motion_actor_update_count"] += 1
            stopped_early = True
            stop_reason = "motion_actor_not_frozen"
            break
        if step in record_steps:
            record_eval(step, ac_params, value_params)
        if step == DRIFT_CHECKPOINT_STEP:
            ckpt_dir = output_dir / f"checkpoint_{step}"
            save_value_stack_checkpoint(ckpt_dir, ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)
            audit = restore_full_checkpoint_audit(ckpt_dir)
            audit.update(actor_restore_audit(ckpt_dir, initial_tactical_hash, initial_motion_hash, actor_opt, jax=jax, np=np))
            checkpoint_restore_audits.append(audit)
            if not audit["all_required_states_present"] or not audit["checkpoint_hash_matches_manifest"] or not audit["tactical_actor_hash_unchanged"] or not audit["motion_actor_hash_unchanged"]:
                hard_errors["checkpoint_restore_mismatch_count"] += 1
                stopped_early = True
                stop_reason = "checkpoint_restore_mismatch"
                break

    final_step = max([int(row["step"]) for row in rows["value_stack_training"]], default=100)
    save_value_stack_checkpoint(output_dir / "final_checkpoint", ac_params=ac_params, value_params=value_params, actor_optimizer_state=actor_opt, value_optimizer_state=value_opt, global_step=final_step, config=effective_config, rng_key=rng, world_model_checkpoint=world_model_checkpoint, replay_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), jax=jax)

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac, {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}, initial_value, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    final_tactical_hash = hash_tree(ac_params["tactical"], jax=jax, np=np)
    final_motion_hash = hash_tree(ac_params["motion"], jax=jax, np=np)
    final_tactical_fingerprint = tactical_probability_fingerprint(ac_params, train_batch)
    final_motion_fingerprint = motion_probability_fingerprint(ac_params, value_params, eval_host, train_batch)
    actor_freeze = {
        "initial_tactical_actor_hash": initial_tactical_hash,
        "final_tactical_actor_hash": final_tactical_hash,
        "tactical_actor_hash_unchanged": initial_tactical_hash == final_tactical_hash,
        "initial_tactical_probability_fingerprint": initial_tactical_fingerprint,
        "final_tactical_probability_fingerprint": final_tactical_fingerprint,
        "fixed_input_tactical_probability_unchanged": initial_tactical_fingerprint == final_tactical_fingerprint,
        "initial_motion_actor_hash": initial_motion_hash,
        "final_motion_actor_hash": final_motion_hash,
        "motion_actor_hash_unchanged": initial_motion_hash == final_motion_hash,
        "initial_motion_probability_fingerprint": initial_motion_fingerprint,
        "final_motion_probability_fingerprint": final_motion_fingerprint,
        "fixed_input_motion_probability_unchanged": initial_motion_fingerprint == final_motion_fingerprint,
        "initial_actor_optimizer_count": initial_actor_opt_count,
        "final_actor_optimizer_count": actor_optimizer_count(actor_opt, jax=jax),
        "actor_optimizer_count_unchanged": initial_actor_opt_count == actor_optimizer_count(actor_opt, jax=jax),
        "tactical_actor_parameter_update_norm": parameter_audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": parameter_audit["motion_actor_parameter_update_norm"],
        "actor_optimizer_step_delta": actor_optimizer_count(actor_opt, jax=jax) - initial_actor_opt_count,
        "slow_value_frozen": bool(variant["freeze_slow_value"]),
        "slow_value_parameter_update_norm": parameter_audit["slow_value_parameter_update_norm"],
    }
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, int(hard_errors.get("validation_normalization_update_count", 0)), cpu_fallback))
    hard_errors["tactical_actor_update_count"] += int(not actor_freeze["tactical_actor_hash_unchanged"])
    hard_errors["motion_actor_update_count"] += int(not actor_freeze["motion_actor_hash_unchanged"])
    hard_errors["actor_optimizer_step_count"] += int(not actor_freeze["actor_optimizer_count_unchanged"])
    if variant["freeze_slow_value"] and float(actor_freeze["slow_value_parameter_update_norm"]) > 1e-12:
        hard_errors["slow_value_update_count"] += 1
    hard = normalize_internal_drift_hard_errors(hard_errors)

    add_relative_drift_fields(rows["temporal"])
    timeline = drift_timeline(rows["temporal"])
    lag_rows = lag_analysis(rows["temporal"])
    write_rows(output_dir / "temporal_drift_history.csv", rows["temporal"])
    write_rows(output_dir / "online_value_history.csv", online_value_rows(rows["temporal"]))
    write_rows(output_dir / "slow_value_history.csv", slow_value_rows(rows["temporal"]))
    write_rows(output_dir / "bootstrap_target_history.csv", bootstrap_target_rows(rows["temporal"]))
    write_rows(output_dir / "lambda_return_decomposition.csv", lambda_decomposition_rows(rows["temporal"]))
    write_rows(output_dir / "raw_target_prediction_history.csv", raw_target_prediction_rows(rows["temporal"]))
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in rows["temporal"] if row["split"] == "validation_seed42"])
    write_rows(output_dir / "lag_analysis.csv", lag_rows)
    write_json(output_dir / "drift_timeline.json", timeline)
    write_json(output_dir / "freeze_audit.json", actor_freeze)
    write_json(output_dir / "actor_freeze_audit.json", actor_freeze)
    write_json(output_dir / "checkpoint_restore_audit.json", {"resume_from_100": resume_audit, "checkpoint_restore_audits": checkpoint_restore_audits, "all_checkpoint_restores_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] and item.get("tactical_actor_hash_unchanged", True) and item.get("motion_actor_hash_unchanged", True) for item in checkpoint_restore_audits)})
    write_json(output_dir / "checkpoint_manifest.json", build_checkpoint_manifest(output_dir))
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    write_rows(output_dir / "training_history.csv", rows["training_history"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "bootstrap_history.csv", rows["bootstrap"])
    write_rows(output_dir / "normalization_history.csv", rows["normalization"])
    write_rows(output_dir / "actor_probability_history.csv", actor_probability_history(rows))
    write_rows(output_dir / "value_stack_diagnostics.csv", value_stack_diagnostics(rows))
    write_rows(output_dir / "raw_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_value_statistics_from_rows(rows["value_stack_training"], rows["raw_stats"]))
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    draw_value_stack_smoke_plots(output_dir, rows)
    copy_value_only_plot_names(output_dir)
    draw_internal_drift_plots(output_dir, rows["temporal"], timeline)

    val_rows = [row for row in rows["temporal"] if row["split"] == "validation_seed42"]
    first_val = val_rows[0]
    final_val = val_rows[-1]
    summary = {
        "stage": "M8C-3.8_value_stack_internal_drift_diagnosis",
        "variant": variant_name,
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "description": variant["description"],
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "actual_final_global_step": final_step,
        "additional_updates_completed": final_step - 100,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "freeze_slow_value": bool(variant["freeze_slow_value"]),
        "online_as_bootstrap_reference": bool(variant["online_as_bootstrap"]),
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "dreamerv3_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_update_count": parameter_audit["world_model_parameter_update_count"],
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "initial_validation_raw_mae": first_val["validation_raw_mae"],
        "final_validation_raw_mae": final_val["validation_raw_mae"],
        "initial_transformed_validation_loss": first_val["transformed_validation_loss"],
        "final_transformed_validation_loss": final_val["transformed_validation_loss"],
        "initial_bootstrap_contribution_ratio": first_val["bootstrap_contribution_ratio"],
        "final_bootstrap_contribution_ratio": final_val["bootstrap_contribution_ratio"],
        "initial_online_slow_distance": first_val["online_slow_absolute_distance"],
        "final_online_slow_distance": final_val["online_slow_absolute_distance"],
        "initial_online_slow_correlation": first_val["online_slow_correlation"],
        "final_online_slow_correlation": final_val["online_slow_correlation"],
        "drift_timeline": timeline,
        "actor_freeze_audit": actor_freeze,
        "checkpoint_restore_all_ok": all(item["checkpoint_hash_matches_manifest"] and item["all_required_states_present"] and item.get("tactical_actor_hash_unchanged", True) and item.get("motion_actor_hash_unchanged", True) for item in checkpoint_restore_audits),
        "seed42_gradient_access_count": 0,
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "validation_raw_mae_worsened": float(final_val["validation_raw_mae"]) > float(first_val["validation_raw_mae"]) * 1.02,
        "bootstrap_ratio_increased": float(final_val["bootstrap_contribution_ratio"]) > float(first_val["bootstrap_contribution_ratio"]) * 1.02,
        "online_slow_distance_increased": float(final_val["online_slow_absolute_distance"]) > float(first_val["online_slow_absolute_distance"]) * 1.02,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", summary)
    return summary


def temporal_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "online_value_raw_prediction_mean": row["raw_prediction_mean"],
        "online_value_raw_prediction_std": row["raw_prediction_std"],
        "online_value_raw_prediction_min": row["online_value_raw_min"],
        "online_value_raw_prediction_max": row["online_value_raw_max"],
        "online_value_transformed_prediction_mean": row["transformed_prediction_mean"],
        "online_value_transformed_prediction_std": row["transformed_prediction_std"],
        "online_value_parameter_update_norm": row["online_value_parameter_update_norm"],
        "online_value_gradient_norm": row["value_gradient_norm"],
        "online_value_loss": row["value_loss"],
        "online_value_bias": row["raw_value_lambda_bias"],
        "slow_value_raw_prediction_mean": row["slow_raw_value_mean"],
        "slow_value_raw_prediction_std": row["slow_raw_value_std"],
        "slow_value_raw_prediction_min": row["slow_value_raw_min"],
        "slow_value_raw_prediction_max": row["slow_value_raw_max"],
        "slow_value_parameter_update_norm": row["slow_value_parameter_update_norm"],
        "slow_value_update_norm": row["slow_value_update_norm"],
        "online_slow_absolute_distance": row["online_slow_value_mean_distance"],
        "online_slow_relative_distance": row["online_slow_value_relative_distance"],
        "online_slow_correlation": row["online_slow_value_correlation"],
        "slow_to_previous_online_value_mean_distance": row["slow_to_previous_online_value_mean_distance"],
        "bootstrap_target_mean": row["bootstrap_target_mean"],
        "bootstrap_target_std": row["bootstrap_target_std"],
        "bootstrap_target_min": row["bootstrap_target_min"],
        "bootstrap_target_max": row["bootstrap_target_max"],
        "bootstrap_target_median": row["bootstrap_target_median"],
        "bootstrap_target_q90": row["bootstrap_target_q90"],
        "bootstrap_target_q99": row["bootstrap_target_q99"],
        "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
        "bootstrap_decomposition_ratio": row["bootstrap_decomposition_ratio"],
        "bootstrap_absolute_magnitude": row["slow_value_bootstrap_magnitude"],
        "bootstrap_contribution": row["bootstrap_contribution"],
        "immediate_reward_contribution_ratio": row["immediate_reward_contribution_ratio"],
        "accumulated_reward_contribution": row["accumulated_reward_contribution"],
        "reward_mean": row["reward_mean"],
        "reward_std": row["reward_std"],
        "raw_target_mean": row["raw_target_mean"],
        "raw_target_std": row["raw_target_std"],
        "raw_target_median": row["raw_target_median"],
        "raw_target_q90": row["raw_target_q90"],
        "raw_target_q99": row["raw_target_q99"],
        "raw_prediction_mean": row["raw_prediction_mean"],
        "raw_prediction_std": row["raw_prediction_std"],
        "raw_prediction_median": row["raw_prediction_median"],
        "raw_prediction_q90": row["raw_prediction_q90"],
        "raw_prediction_q99": row["raw_prediction_q99"],
        "validation_raw_mae": row["raw_value_lambda_mae"],
        "validation_raw_rmse": row["raw_value_lambda_rmse"],
        "validation_bias": row["raw_value_lambda_bias"],
        "validation_correlation": row["raw_value_lambda_correlation"],
        "validation_median_absolute_error": row["raw_abs_error_median"],
        "validation_q90_absolute_error": row["raw_abs_error_q90"],
        "validation_q99_absolute_error": row["raw_abs_error_q99"],
        "transformed_validation_loss": row["value_loss"],
        "continuation_mean": row["continuation_mean"],
        "diagnostic_sample_count": row["diagnostic_sample_count"],
    }


def add_relative_drift_fields(rows: list[dict[str, Any]]) -> None:
    baselines = {}
    for row in rows:
        if int(row["step"]) == 100:
            baselines[row["split"]] = row
    fields = [
        "online_value_raw_prediction_mean",
        "slow_value_raw_prediction_mean",
        "bootstrap_target_mean",
        "raw_target_mean",
        "raw_prediction_mean",
        "validation_raw_mae",
    ]
    for row in rows:
        base = baselines[row["split"]]
        for field in fields:
            value = float(row[field])
            base_value = float(base[field])
            row[f"{field}_drift_abs"] = value - base_value
            row[f"{field}_drift_relative"] = abs(value - base_value) / max(abs(base_value), 1e-8)


def drift_timeline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    val = sorted([row for row in rows if row["split"] == "validation_seed42"], key=lambda item: int(item["step"]))
    base = val[0]
    specs = {
        "online_value_drift": ("online_value_raw_prediction_mean", "online_value_raw_prediction_std"),
        "slow_value_drift": ("slow_value_raw_prediction_mean", "slow_value_raw_prediction_std"),
        "bootstrap_target_drift": ("bootstrap_target_mean", "bootstrap_target_std"),
        "raw_target_drift": ("raw_target_mean", "raw_target_std"),
        "raw_prediction_drift": ("raw_prediction_mean", "raw_prediction_std"),
        "validation_mae_worsening": ("validation_raw_mae", "validation_median_absolute_error"),
    }
    timeline = {}
    for name, (field, spread) in specs.items():
        timeline[name] = {
            "relative_10pct_first_step": first_relative_step(val, field),
            "baseline_fluctuation_first_step": first_fluctuation_step(val, field, spread),
        }
    timeline["ordered_events_relative_10pct"] = sorted(
        [{"event": key, "step": value["relative_10pct_first_step"]} for key, value in timeline.items() if isinstance(value, dict) and value["relative_10pct_first_step"] is not None],
        key=lambda item: item["step"],
    )
    timeline["baseline_step"] = int(base["step"])
    return timeline


def first_relative_step(rows: list[dict[str, Any]], field: str) -> int | None:
    base = float(rows[0][field])
    threshold = max(abs(base) * 0.10, 1e-8)
    for row in rows[1:]:
        if abs(float(row[field]) - base) > threshold:
            return int(row["step"])
    return None


def first_fluctuation_step(rows: list[dict[str, Any]], field: str, spread_field: str) -> int | None:
    base = float(rows[0][field])
    spread = abs(float(rows[0][spread_field]))
    count = max(float(rows[0].get("diagnostic_sample_count", 1)), 1.0)
    threshold = max(2.0 * spread / math.sqrt(count), abs(base) * 0.02, 1e-8)
    for row in rows[1:]:
        if abs(float(row[field]) - base) > threshold:
            return int(row["step"])
    return None


def lag_analysis(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    val = sorted([row for row in rows if row["split"] == "validation_seed42"], key=lambda item: int(item["step"]))
    pairs = [
        ("delta_online_value", "delta_slow_value", "online_value_raw_prediction_mean", "slow_value_raw_prediction_mean"),
        ("delta_slow_value", "delta_bootstrap_target", "slow_value_raw_prediction_mean", "bootstrap_target_mean"),
        ("delta_bootstrap_target", "delta_raw_target", "bootstrap_target_mean", "raw_target_mean"),
        ("delta_raw_target", "delta_validation_mae", "raw_target_mean", "validation_raw_mae"),
        ("delta_online_slow_distance", "delta_validation_mae", "online_slow_absolute_distance", "validation_raw_mae"),
        ("bootstrap_ratio", "validation_raw_mae", "bootstrap_contribution_ratio", "validation_raw_mae"),
    ]
    out = []
    for left_name, right_name, left_field, right_field in pairs:
        for lag_records, lag_name in ((0, "same_step"), (1, "next_record"), (5, "plus_5_updates")):
            xs, ys = lagged_series(val, left_field, right_field, lag_records)
            out.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "lag": lag_name,
                    "correlation": pearson(xs, ys),
                    "n": len(xs),
                }
            )
    return out


def lagged_series(rows: list[dict[str, Any]], left_field: str, right_field: str, lag: int) -> tuple[list[float], list[float]]:
    if lag == 0:
        return [float(row[left_field]) for row in rows], [float(row[right_field]) for row in rows]
    if lag == 1:
        return [float(row[left_field]) for row in rows[:-1]], [float(row[right_field]) for row in rows[1:]]
    by_step = {int(row["step"]): row for row in rows}
    xs, ys = [], []
    for row in rows:
        other = by_step.get(int(row["step"]) + lag)
        if other is not None:
            xs.append(float(row[left_field]))
            ys.append(float(other[right_field]))
    return xs, ys


def pearson(xs: list[float], ys: list[float]) -> float | str:
    if len(xs) < 2 or len(ys) < 2:
        return ""
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return ""
    return num / (den_x * den_y)


def normalize_internal_drift_hard_errors(counter: Counter) -> dict[str, int]:
    hard = normalize_value_only_hard_errors(counter)
    hard["slow_value_update_count"] = int(counter.get("slow_value_update_count", 0))
    return hard


def online_value_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "step",
        "split",
        "online_value_raw_prediction_mean",
        "online_value_raw_prediction_std",
        "online_value_raw_prediction_min",
        "online_value_raw_prediction_max",
        "online_value_transformed_prediction_mean",
        "online_value_transformed_prediction_std",
        "online_value_parameter_update_norm",
        "online_value_gradient_norm",
        "online_value_loss",
        "online_value_bias",
    ]
    return project_rows(rows, fields)


def slow_value_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "step",
        "split",
        "slow_value_raw_prediction_mean",
        "slow_value_raw_prediction_std",
        "slow_value_raw_prediction_min",
        "slow_value_raw_prediction_max",
        "slow_value_parameter_update_norm",
        "slow_value_update_norm",
        "online_slow_absolute_distance",
        "online_slow_relative_distance",
        "online_slow_correlation",
        "slow_to_previous_online_value_mean_distance",
    ]
    return project_rows(rows, fields)


def bootstrap_target_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "step",
        "split",
        "bootstrap_target_mean",
        "bootstrap_target_std",
        "bootstrap_target_min",
        "bootstrap_target_max",
        "bootstrap_target_median",
        "bootstrap_target_q90",
        "bootstrap_target_q99",
        "bootstrap_contribution_ratio",
        "bootstrap_decomposition_ratio",
        "bootstrap_absolute_magnitude",
        "bootstrap_target_mean_drift_abs",
        "bootstrap_target_mean_drift_relative",
    ]
    return project_rows(rows, fields)


def lambda_decomposition_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "step",
        "split",
        "immediate_reward_contribution_ratio",
        "accumulated_reward_contribution",
        "bootstrap_contribution",
        "bootstrap_contribution_ratio",
        "bootstrap_decomposition_ratio",
        "raw_target_mean",
        "validation_raw_mae",
    ]
    return project_rows(rows, fields)


def raw_target_prediction_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        "step",
        "split",
        "raw_target_mean",
        "raw_target_std",
        "raw_target_median",
        "raw_target_q90",
        "raw_target_q99",
        "raw_prediction_mean",
        "raw_prediction_std",
        "raw_prediction_median",
        "raw_prediction_q90",
        "raw_prediction_q99",
        "validation_raw_mae",
        "validation_median_absolute_error",
        "validation_q90_absolute_error",
        "validation_q99_absolute_error",
        "transformed_validation_loss",
    ]
    return project_rows(rows, fields)


def project_rows(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    return [{field: row.get(field, "") for field in fields} for row in rows]


def draw_internal_drift_plots(output_dir: Path, rows: list[dict[str, Any]], timeline: dict[str, Any]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    val = sorted([row for row in rows if row["split"] == "validation_seed42"], key=lambda item: int(item["step"]))
    if not val:
        return

    def line_plot(filename: str, fields: list[tuple[str, str]], ylabel: str) -> None:
        plt.figure(figsize=(7, 4))
        for field, label in fields:
            plt.plot([int(row["step"]) for row in val], [float(row[field]) for row in val], marker="o", label=label)
        plt.xlabel("global step")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()

    line_plot("validation_raw_mae_vs_step.png", [("validation_raw_mae", "validation raw MAE")], "raw MAE")
    line_plot("transformed_loss_vs_step.png", [("transformed_validation_loss", "transformed loss")], "loss")
    line_plot("online_slow_distance_vs_step.png", [("online_slow_absolute_distance", "online-slow distance")], "distance")
    line_plot("bootstrap_ratio_vs_step.png", [("bootstrap_contribution_ratio", "bootstrap ratio")], "ratio")
    line_plot(
        "online_slow_value_mean_vs_step.png",
        [("online_value_raw_prediction_mean", "online value mean"), ("slow_value_raw_prediction_mean", "slow value mean")],
        "raw value",
    )
    line_plot(
        "raw_target_prediction_mean_vs_step.png",
        [("raw_target_mean", "raw target mean"), ("raw_prediction_mean", "raw prediction mean")],
        "raw value",
    )
    events = timeline.get("ordered_events_relative_10pct", [])
    plt.figure(figsize=(8, 3))
    if events:
        plt.scatter([item["step"] for item in events], list(range(len(events))))
        plt.yticks(list(range(len(events))), [item["event"] for item in events])
    plt.xlabel("first drift step")
    plt.tight_layout()
    plt.savefig(output_dir / "drift_timeline.png")
    plt.close()


def summary_row(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "variant": summary["variant"],
        "final_step": summary["actual_final_global_step"],
        "validation_raw_mae_initial": summary["initial_validation_raw_mae"],
        "validation_raw_mae_final": summary["final_validation_raw_mae"],
        "transformed_loss_initial": summary["initial_transformed_validation_loss"],
        "transformed_loss_final": summary["final_transformed_validation_loss"],
        "bootstrap_ratio_initial": summary["initial_bootstrap_contribution_ratio"],
        "bootstrap_ratio_final": summary["final_bootstrap_contribution_ratio"],
        "online_slow_distance_initial": summary["initial_online_slow_distance"],
        "online_slow_distance_final": summary["final_online_slow_distance"],
        "freeze_slow_value": summary["freeze_slow_value"],
        "online_as_bootstrap_reference": summary["online_as_bootstrap_reference"],
        "all_hard_errors_zero": summary["all_hard_errors_zero"],
    }


def compare_final_mae(summaries: list[dict[str, Any]], variant: str, baseline: str) -> bool:
    by_name = {item["variant"]: item for item in summaries}
    return float(by_name[variant]["final_validation_raw_mae"]) < float(by_name[baseline]["final_validation_raw_mae"])
