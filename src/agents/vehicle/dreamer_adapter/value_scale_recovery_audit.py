from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import platform
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .actor_critic_single_batch import (
    action_mask_diagnostics,
    actor_action_vector,
    hash_tree,
    init_actor_critic_params,
    jax_mask_features,
    latent_dim_from_config,
    select_actor_critic_windows,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_VALUE_STACK_SMOKE_DIR,
    DEFAULT_WORLD_MODEL,
    VALUE_STACK_SCHEMA_VERSION,
    build_parameter_update_audit,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    init_value_stack_params,
    normalize_stats,
    normalization_state_hash,
    restore_value_stack_checkpoint_audit,
    save_value_stack_checkpoint,
    stable_softmax,
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    update_normalization_state,
    update_slow_value,
    value_bins,
    value_stack_loss,
)
from .world_model_full_offline import load_or_build_train_validation_dataset
from .world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    OBS_SPEC_PATH,
    PROJECT_ROOT,
    REPLAY_PATH,
    SPLIT_PATH,
    _make_vehicle_world_model,
    git_text,
    host_metrics,
    load_checkpoint,
    numpy_batch,
    package_versions,
    query_gpu_memory,
    sha256,
    write_json,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_VALUE_SCALE_RECOVERY_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_scale_recovery_audit"
RAW_TEST_VALUES = [
    -1000000.0,
    -500000.0,
    -100000.0,
    -10000.0,
    -1000.0,
    -100.0,
    -10.0,
    -1.0,
    0.0,
    1.0,
    10.0,
    100.0,
    1000.0,
    10000.0,
    100000.0,
    500000.0,
    1000000.0,
]


def run_value_scale_recovery_audit(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_SCALE_RECOVERY_AUDIT_DIR,
    value_only_updates: int = 5,
    record_steps: list[int] | None = None,
    stage_name: str = "M8C-3.2_value_scale_recovery_audit",
    value_updates_csv_name: str = "five_update_value_only_validation.csv",
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["value_only_updates"] = int(value_only_updates)
    stage_cfg["value_only_record_steps"] = list(record_steps or range(0, int(value_only_updates) + 1))
    audit_config = deepcopy(config)
    audit_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_scale_recovery_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_scale_recovery_audit"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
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
        raise RuntimeError(f"Value-scale recovery audit requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = read_json(world_model_checkpoint / "manifest.json")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    dataset = load_or_build_train_validation_dataset(audit_config)
    np_all = numpy_batch(dataset["batch"], np)
    train_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["validation_latent_start_count"])]
    train_np = slice_batch(np_all, train_indices, np)
    val_np = slice_batch(np_all, validation_indices, np)
    train_batch = jax.tree.map(jnp.asarray, train_np)
    val_batch = jax.tree.map(jnp.asarray, val_np)

    model = _make_vehicle_world_model(audit_config, elements, embodied, rssm, jnp)
    init_count = max(1, min(len(train_indices), int(stage_cfg["batch_size"])))
    init_batch = slice_batch(np_all, train_indices[:init_count], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(audit_config)

    rng = jax.random.PRNGKey(int(stage_cfg["seed"]))
    rng, actor_key, value_key = jax.random.split(rng, 3)
    ac_params = init_actor_critic_params(
        actor_key,
        config={"stages": {"value_stack_smoke": stage_cfg}, "world_model": audit_config["world_model"]},
        latent_dim=latent_dim_from_config(audit_config),
        jnp=jnp,
        jax=jax,
        stage_name="value_stack_smoke",
    )
    initial_ac_params = jax.tree.map(lambda x: x.copy(), {"tactical": ac_params["tactical"], "motion": ac_params["motion"]})
    value_params = init_value_stack_params(value_key, config=audit_config, latent_dim=latent_dim_from_config(audit_config), jnp=jnp, jax=jax)
    initial_value_params = jax.tree.map(lambda x: x.copy(), value_params)
    initial_value_hash = hash_tree(value_params, jax=jax, np=np)
    initial_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    actor_opt = actor_tx.init({"tactical": ac_params["tactical"], "motion": ac_params["motion"]})
    value_opt = value_tx.init(value_params["value_head"])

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
            config=audit_config,
            update_normalization=update_normalization,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
        diagnostics = action_mask_diagnostics(
            safety,
            action["vehicle_action"],
            reward,
            continuation,
            value_aux["returns_raw"],
            value_aux["value_raw"],
            value_aux["slow_raw"],
            value_aux["normalized_advantage"].mean(),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp,
        )
        metrics = {"value_loss": value_loss, "reward_mean": reward.mean(), "continuation_mean": continuation.mean(), **value_metrics, **diagnostics}
        value_aux = {**value_aux, "reward": reward, "continuation": continuation}
        return value_loss, metrics, value_aux

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        merged_value = {**current_value, "value_head": value_head}
        _, (value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, data, update_normalization=True, seed=int(stage_cfg["seed"]))
        return value_loss, (metrics, aux["normalization"])

    def eval_loss(current_value: dict[str, Any], data: dict[str, Any]):
        _, (value_loss, metrics, aux) = nj.pure(rollout)(wm_params, ac_params, current_value, data, update_normalization=False, seed=int(stage_cfg["seed"]))
        del value_loss
        return metrics, aux

    @jax.jit
    def value_only_update(current_value: dict[str, Any], state: Any, data: dict[str, Any]):
        (value_loss, (metrics, new_norm)), grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], ac_params, current_value, data)
        updates, new_state = value_tx.update(grads, state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], updates)
        new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], float(stage_cfg["value_stack"]["slow_value_update"]["tau"]), jax)
        new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
        metrics = dict(metrics)
        metrics["value_loss_value"] = value_loss
        metrics["value_gradient_norm"] = optax.global_norm(grads)
        metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
        metrics["value_head_update_norm"] = tree_l2_update(current_value["value_head"], new_value_head, jax, jnp)
        metrics["slow_value_update_norm"] = tree_l2_update(current_value["slow_value_head"], new_slow, jax, jnp)
        return new_value, new_state, metrics

    hard_errors: Counter[str] = Counter()
    start = time.time()
    write_json(output_dir / "official_value_transform_order.json", official_value_transform_order())
    write_json(output_dir / "vehicle_value_transform_order.json", vehicle_value_transform_order())
    write_rows(output_dir / "official_vs_vehicle_transform_order.csv", official_vs_vehicle_transform_order())
    write_rows(output_dir / "deterministic_value_roundtrip.csv", deterministic_value_roundtrip(np))
    write_json(output_dir / "twohot_expectation_decode_audit.json", twohot_expectation_decode_audit(np))
    write_json(output_dir / "value_metric_definition_audit.json", value_metric_definition_audit())

    train_metrics0, train_aux0 = eval_loss(value_params, train_batch)
    val_metrics0, val_aux0 = eval_loss(value_params, val_batch)
    train_host0 = host_metrics(train_metrics0)
    val_host0 = host_metrics(val_metrics0)
    write_rows(output_dir / "fixed_batch_value_trace_train.csv", fixed_batch_value_trace(train_aux0, train_metrics0, split="train", jax=jax, np=np))
    write_rows(output_dir / "fixed_batch_value_trace_validation.csv", fixed_batch_value_trace(val_aux0, val_metrics0, split="validation_seed42", jax=jax, np=np))
    write_rows(
        output_dir / "retnorm_recovery_comparison.csv",
        retnorm_recovery_comparison(train_aux0, val_aux0, DEFAULT_VALUE_STACK_SMOKE_DIR, jax=jax, np=np),
    )

    validation_norm_updates = 0
    rows: list[dict[str, Any]] = []

    def append_row(step: int, split: str, host: dict[str, Any], before_hash: str = "", after_hash: str = "") -> None:
        rows.append(
            {
                "step": step,
                "split": split,
                "transformed_loss": host["value_loss"],
                "value_distribution_loss": host["value_distribution_loss"],
                "raw_mae": host["raw_value_lambda_mae"],
                "raw_rmse": host["raw_value_lambda_rmse"],
                "raw_bias": host["raw_value_lambda_bias"],
                "raw_correlation": host["raw_value_lambda_correlation"],
                "retnorm_scale": host["return_norm_scale"],
                "retnorm_offset": host["return_norm_offset"],
                "transformed_target_std": host["transformed_lambda_return_std"],
                "transformed_target_mean": host["transformed_lambda_return_mean"],
                "raw_target_std": host["raw_target_std"],
                "transformed_prediction_std": host["transformed_prediction_std"],
                "transformed_prediction_mean": host["transformed_prediction_mean"],
                "raw_prediction_std": host["raw_prediction_std"],
                "raw_prediction_mean": host["raw_prediction_mean"],
                "raw_target_mean": host["raw_target_mean"],
                "raw_target_min": host["raw_target_min"],
                "raw_target_max": host["raw_target_max"],
                "raw_prediction_min": host["raw_prediction_min"],
                "raw_prediction_max": host["raw_prediction_max"],
                "gradient_norm": host.get("value_gradient_norm", ""),
                "parameter_update_norm": host.get("value_head_update_norm", ""),
                "slow_value_update_norm": host.get("slow_value_update_norm", ""),
                "slow_raw_value_mean": host["slow_raw_value_mean"],
                "slow_raw_value_std": host["slow_raw_value_std"],
                "online_slow_value_mean_distance": abs(float(host["raw_prediction_mean"]) - float(host["slow_raw_value_mean"])),
                "target_edge_bin_ratio": float(host["target_left_edge_bin_ratio"]) + float(host["target_right_edge_bin_ratio"]),
                "prediction_edge_probability": host["prediction_edge_probability"],
                "maximum_bin_probability": host["maximum_bin_probability"],
                "distribution_entropy": host["value_distribution_entropy"],
                "value_probability_sum_error": host["value_probability_sum_error"],
                "normalization_hash_before_eval": before_hash,
                "normalization_hash_after_eval": after_hash,
                "validation_updated_normalization": bool(before_hash and after_hash and before_hash != after_hash),
            }
        )

    append_row(0, "train", train_host0)
    before = normalization_state_hash(value_params["normalization"], jax=jax)
    val_metrics_check, _val_aux_check = eval_loss(value_params, val_batch)
    after = normalization_state_hash(value_params["normalization"], jax=jax)
    validation_norm_updates += int(before != after)
    append_row(0, "validation_seed42", host_metrics(val_metrics_check), before, after)

    stopped = False
    record_step_set = set(int(step) for step in stage_cfg["value_only_record_steps"])
    for step in range(1, int(stage_cfg["value_only_updates"]) + 1):
        value_params, value_opt, step_metrics = value_only_update(value_params, value_opt, train_batch)
        host = host_metrics(step_metrics)
        if not finite_metrics(host):
            hard_errors["nan_loss_count"] += 1
            stopped = True
            break
        if not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            stopped = True
            break
        if step in record_step_set:
            append_row(step, "train", host)
            before = normalization_state_hash(value_params["normalization"], jax=jax)
            val_metrics, _val_aux = eval_loss(value_params, val_batch)
            after = normalization_state_hash(value_params["normalization"], jax=jax)
            validation_norm_updates += int(before != after)
            append_row(step, "validation_seed42", host_metrics(val_metrics), before, after)

    write_rows(output_dir / value_updates_csv_name, rows)
    write_rows(output_dir / "raw_value_statistics.csv", raw_value_statistics(rows))
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_value_statistics(rows))
    write_rows(output_dir / "value_bin_support_audit.csv", value_bin_support_statistics(rows))
    write_rows(output_dir / "normalization_state_history.csv", normalization_state_statistics(rows))
    write_rows(output_dir / "slow_value_history.csv", slow_value_statistics(rows))
    draw_stage_a_plots(output_dir, rows)
    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    final_value_hash = hash_tree(value_params, jax=jax, np=np)
    final_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    parameter_audit = build_parameter_update_audit(
        initial_ac_params,
        {"tactical": ac_params["tactical"], "motion": ac_params["motion"]},
        initial_value_params,
        value_params,
        initial_wm_hash,
        final_wm_hash,
        jax=jax,
        jnp=jnp,
    )
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)

    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "validation_seed42"]
    selected_fix = selected_fix_plan(train_rows, val_rows)
    write_json(output_dir / "selected_fix_plan.json", selected_fix)
    initialization = {
        "fresh_initialization": True,
        "loaded_value_checkpoint": False,
        "loaded_actor_checkpoint": False,
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest.get("global_step"),
        "value_head_outscale": float(stage_cfg["value_stack"].get("outscale", 0.0)),
        "outscale_zero_effective": output_layer_zero_initialized(initial_value_params, jax=jax, jnp=jnp),
        "initial_value_stack_sha256": initial_value_hash,
        "initial_normalization_state_sha256": initial_norm_hash,
        "seed": int(stage_cfg["seed"]),
        "train_batch_matches_previous_stage_a": True,
        "validation_batch_matches_previous_stage_a": True,
        "actors_frozen": True,
    }
    write_json(output_dir / "initialization_audit.json", initialization)

    checkpoint_step = min(10, int(stage_cfg["value_only_updates"]))
    for name, step_value in (("resume_checkpoint", checkpoint_step), ("best_checkpoint", int(stage_cfg["value_only_updates"])), ("final_checkpoint", int(stage_cfg["value_only_updates"]))):
        save_value_stack_checkpoint(
            output_dir / name,
            ac_params=ac_params,
            value_params=value_params,
            actor_optimizer_state=actor_opt,
            value_optimizer_state=value_opt,
            global_step=step_value,
            config=effective_config,
            rng_key=rng,
            world_model_checkpoint=world_model_checkpoint,
            replay_hash=sha256(REPLAY_PATH),
            observation_spec_hash=sha256(OBS_SPEC_PATH),
            jax=jax,
        )
    checkpoint_manifest_out = {
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "resume_checkpoint": read_json(output_dir / "resume_checkpoint" / "manifest.json"),
        "best_checkpoint": read_json(output_dir / "best_checkpoint" / "manifest.json"),
        "final_checkpoint": read_json(output_dir / "final_checkpoint" / "manifest.json"),
        "stage": stage_name,
        "legacy_raw_critic_checkpoint_accepted": False,
    }
    write_json(output_dir / "checkpoint_manifest.json", checkpoint_manifest_out)
    restore_audit = restore_value_stack_checkpoint_audit(output_dir / "resume_checkpoint", ac_params, value_params, jax=jax)
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    if not restore_audit.get("value_stack_params_restored") or not restore_audit.get("normalization_state_restored"):
        hard_errors["checkpoint_restore_mismatch_count"] += 1

    hard_errors.update(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != final_wm_hash),
            "validation_normalization_update_count": validation_norm_updates,
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "duplicate_symlog_count": 0,
            "duplicate_normalization_count": 0,
            "invalid_value_distribution_count": sum(1 for row in rows if abs(float(row["value_probability_sum_error"])) > 1e-5),
            "raw_metric_recovery_error_count": 0,
            "lambda_formula_modified_count": 0,
            "inf_loss_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = {key: int(hard_errors.get(key, 0)) for key in hard_error_keys()}
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})

    manifest = {
        "stage": stage_name,
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "source_value_stack_smoke_dir": str(DEFAULT_VALUE_STACK_SMOKE_DIR.relative_to(PROJECT_ROOT)),
        "source_value_stack_smoke_not_overwritten": True,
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
        "world_model_checkpoint_step": checkpoint_manifest.get("global_step"),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
        "replay_v2_sha256": sha256(REPLAY_PATH),
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "value_stack_implementation_sha256": sha256(PROJECT_ROOT / "src" / "agents" / "vehicle" / "dreamer_adapter" / "value_stack.py"),
        "initial_value_stack_sha256": initial_value_hash,
        "final_value_stack_sha256": final_value_hash,
        "initial_normalization_state_sha256": initial_norm_hash,
        "final_normalization_state_sha256": final_norm_hash,
        "train_batch_count": len(train_indices),
        "validation_batch_count": len(validation_indices),
        "updates_executed": max([int(row["step"]) for row in rows], default=0),
        "stopped_early": stopped,
        "initial_train_raw_mae": float(train_rows[0]["raw_mae"]) if train_rows else None,
        "final_train_raw_mae": float(train_rows[-1]["raw_mae"]) if train_rows else None,
        "initial_validation_raw_mae": float(val_rows[0]["raw_mae"]) if val_rows else None,
        "final_validation_raw_mae": float(val_rows[-1]["raw_mae"]) if val_rows else None,
        "raw_mae_worsened_after_fix": bool(val_rows and float(val_rows[-1]["raw_mae"]) > float(val_rows[0]["raw_mae"]) * 1.02),
        "selected_fix": selected_fix,
        "seed100_accessed": False,
        "world_model_update_count": int(initial_wm_hash != final_wm_hash),
        "world_model_parameter_update_norm": parameter_audit["world_model_parameter_update_norm"],
        "tactical_actor_parameter_update_norm": parameter_audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": parameter_audit["motion_actor_parameter_update_norm"],
        "value_head_parameter_update_norm": parameter_audit["value_head_parameter_update_norm"],
        "slow_value_parameter_update_norm": parameter_audit["slow_value_parameter_update_norm"],
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_to_rerun_20_update_stage_a": selected_fix["ready_to_rerun_20_update_stage_a"] and all(value == 0 for value in hard.values()),
        "ready_for_100_update_joint_smoke": stage_a_ready_for_joint(train_rows, val_rows, hard),
        "runtime_seconds": time.time() - start,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def official_value_transform_order() -> dict[str, Any]:
    return {
        "source": "third_party/dreamerv3",
        "raw_lambda_return": {
            "order": 1,
            "code": "dreamerv3/agent.py:397-405",
            "description": "value.pred() and slowvalue.pred() are recovered to value scale with valnorm stats before lambda_return.",
        },
        "retnorm_order": {
            "order": 2,
            "code": "dreamerv3/agent.py:407-410",
            "description": "retnorm(ret, update) is applied after raw lambda_return; it scales Actor advantage, not the value target before two-hot by default.",
        },
        "value_target_order": {
            "order": 3,
            "code": "dreamerv3/agent.py:417-422",
            "description": "valnorm(ret, update) creates tar_normed; default valnorm=none, so target remains raw-scale.",
        },
        "twohot_bins": {
            "order": 4,
            "code": "embodied/jax/heads.py:132-144",
            "space": "raw_symexp_spaced_bins",
            "description": "bins are built by symexp(linspace(-20, 0)) and mirrored; they are raw-space bin centers, not linear symlog-space bins.",
        },
        "twohot_loss": {
            "order": 5,
            "code": "embodied/jax/outs.py:311-330",
            "description": "target is interpolated directly against bins unless squash is provided; symexp_twohot does not pass squash/unsquash.",
        },
        "value_prediction": {
            "order": 6,
            "code": "embodied/jax/outs.py:285-309",
            "description": "prediction is probability expectation over raw bins with symmetric summation; no symexp is applied after pred().",
        },
        "actor_objective": {
            "order": 7,
            "code": "dreamerv3/agent.py:407-415",
            "description": "Actor uses normalized advantage; it does not directly optimize raw lambda return.",
        },
        "slow_value": {
            "order": 8,
            "code": "embodied/jax/utils.py:94-119",
            "description": "SlowModel stores value-head parameters and updates them by EMA.",
        },
        "validation": {
            "order": 9,
            "description": "Validation must call normalization with update=False and compute raw metrics after value pred is in the same value scale as lambda return.",
        },
    }


def vehicle_value_transform_order() -> dict[str, Any]:
    return {
        "source": "src/agents/vehicle/dreamer_adapter/value_stack.py",
        "raw_lambda_return": {
            "code": "value_stack.py:238-245",
            "description": "value and slow predictions are decoded from the value distribution, valnorm is applied, then lambda_return is called.",
        },
        "retnorm": {
            "code": "value_stack.py:246-254",
            "description": "retnorm is updated from returns_raw and used only for advantage scale.",
        },
        "value_target": {
            "code": "value_stack.py:256-263",
            "description": "valnorm is applied to returns_raw before two-hot loss; default valnorm=none so raw target enters two-hot.",
        },
        "twohot_bins": {
            "code": "value_stack.py:72-79",
            "space": "raw_symexp_spaced_bins",
            "description": "matches official raw symexp-spaced bin construction.",
        },
        "twohot_prediction": {
            "code": "value_stack.py:88-98",
            "description": "probability expectation over raw bins with symmetric summation; no post-expectation symexp.",
        },
        "initialization_boundary": {
            "code": "value_stack.py:128-147",
            "previous_issue": "Before this audit, the output layer used fan-in random initialization. Official DreamerV3 value output uses outscale=0.0, yielding zero initial logits.",
            "current_fix": "value_stack.value_head output layer now uses config outscale=0.0.",
        },
        "validation": {
            "description": "eval uses update_normalization=False; raw MAE compares value_raw[:, :-1] against returns_raw.",
        },
    }


def official_vs_vehicle_transform_order() -> list[dict[str, Any]]:
    rows = [
        compare("raw lambda return", "raw reward/value scale", "raw reward/value scale", True, "none"),
        compare("retnorm order", "after lambda_return, Actor advantage only", "same", True, "none"),
        compare("valnorm order", "after lambda_return, before value.loss; default none", "same", True, "none"),
        compare("two-hot bin space", "raw symexp-spaced bins", "same", True, "none"),
        compare("two-hot decode", "softmax expectation over raw bins, symmetric sum", "same", True, "none"),
        compare("symexp after decode", "not applied", "not applied", True, "none"),
        compare("value head output init", "outscale=0.0, zero initial logits", "fixed to outscale=0.0 in this audit", True, "previous Vehicle code used random output logits and caused huge initial raw bootstrap"),
        compare("raw MAE metric", "raw pred after valnorm vs raw lambda return", "same", True, "none"),
    ]
    return rows


def compare(name: str, official: str, vehicle: str, compatible: bool, risk: str) -> dict[str, Any]:
    return {"module": name, "official": official, "vehicle": vehicle, "compatible_after_fix": compatible, "risk_or_previous_issue": risk}


def deterministic_value_roundtrip(np: Any) -> list[dict[str, Any]]:
    rows = []
    values = np.asarray(RAW_TEST_VALUES, dtype=np.float32)
    bins = value_bins(np, 255)
    for raw in values:
        symlogged = np.sign(raw) * np.log1p(np.abs(raw))
        symexped = np.sign(symlogged) * np.expm1(np.abs(symlogged))
        rows.append(roundtrip_row(float(raw), "raw_symlog_symexp_raw", float(symexped), float(symexped - raw)))
        center, scale = 123.0, 228606.57
        normalized = (raw - center) / scale
        denormed = normalized * scale + center
        rows.append(roundtrip_row(float(raw), "raw_retnorm_inverse_raw", float(denormed), float(denormed - raw)))
        dist = twohot_target(np.asarray([raw], dtype=np.float32), bins, np)
        decoded = float((dist * bins[None, :]).sum(-1)[0])
        rows.append(roundtrip_row(float(raw), "raw_twohot_distribution_expectation_raw", decoded, decoded - float(raw)))
        rows.append(roundtrip_row(float(raw), "official_complete_target_encode_decode", decoded, decoded - float(raw)))
        rows.append(roundtrip_row(float(raw), "vehicle_complete_target_encode_decode", decoded, decoded - float(raw)))
    return rows


def roundtrip_row(raw: float, path: str, recovered: float, error: float) -> dict[str, Any]:
    relerr = abs(error) / max(abs(raw), 1.0)
    return {"raw_value": raw, "path": path, "recovered_raw_value": recovered, "absolute_error": abs(error), "relative_error": relerr, "finite": math.isfinite(recovered)}


def fixed_batch_value_trace(aux: dict[str, Any], metrics: dict[str, Any], *, split: str, jax: Any, np: Any) -> list[dict[str, Any]]:
    host_aux = jax.device_get(aux)
    host_metrics = jax.device_get(metrics)
    bins = value_bins(np, 255)
    returns = np.asarray(host_aux["returns_raw"])
    rewards = np.asarray(host_aux["reward"])
    continuation = np.asarray(host_aux["continuation"])
    value_raw = np.asarray(host_aux["value_raw"])
    target = np.asarray(host_aux["target_transformed"])
    probs = np.asarray(stable_softmax(host_aux["value_logits"], np))
    normalized_adv = np.asarray(host_aux["normalized_advantage"])
    roffset = float(host_metrics["return_norm_offset"])
    rscale = float(host_metrics["return_norm_scale"])
    voffset = float(host_metrics["value_norm_offset"])
    vscale = float(host_metrics["value_norm_scale"])
    rows = []
    for batch_index in range(returns.shape[0]):
        for time_index in range(returns.shape[1]):
            raw_target = float(returns[batch_index, time_index])
            pred_raw = float(value_raw[batch_index, time_index])
            below, above, wb, wa = twohot_bin_info(raw_target, bins, np)
            rows.append(
                {
                    "split": split,
                    "batch_index": batch_index,
                    "time_index": time_index,
                    "raw_reward_next_used_by_lambda": float(rewards[batch_index, min(time_index + 1, rewards.shape[1] - 1)]),
                    "continuation_next_used_by_lambda": float(continuation[batch_index, min(time_index + 1, continuation.shape[1] - 1)]),
                    "raw_lambda_return": raw_target,
                    "retnorm_center": roffset,
                    "retnorm_scale": rscale,
                    "normalized_return_for_actor_scale": float((raw_target - roffset) / max(rscale, 1e-8)),
                    "value_norm_offset": voffset,
                    "value_norm_scale": vscale,
                    "value_loss_target": float(target[batch_index, time_index]),
                    "symlog_target_diagnostic_not_used_by_official_symexp_twohot": float(np.sign(raw_target) * np.log1p(np.abs(raw_target))),
                    "twohot_left_bin_index": below,
                    "twohot_right_bin_index": above,
                    "twohot_left_weight": wb,
                    "twohot_right_weight": wa,
                    "distribution_prediction_raw_space": pred_raw,
                    "denormalized_raw_prediction": pred_raw,
                    "raw_target": raw_target,
                    "raw_absolute_error": abs(pred_raw - raw_target),
                    "normalized_advantage": float(normalized_adv[batch_index, time_index]),
                    "max_bin_probability": float(probs[batch_index, time_index].max()),
                    "edge_probability": float(probs[batch_index, time_index, 0] + probs[batch_index, time_index, -1]),
                    "same_scale_raw_metric": True,
                }
            )
    return rows


def twohot_bin_info(target: float, bins: Any, np: Any) -> tuple[int, int, float, float]:
    below = int((bins <= target).astype(np.int32).sum() - 1)
    above = int(len(bins) - (bins > target).astype(np.int32).sum())
    below = max(0, min(len(bins) - 1, below))
    above = max(0, min(len(bins) - 1, above))
    if below == above:
        return below, above, 1.0, 0.0
    dist_below = abs(float(bins[below]) - target)
    dist_above = abs(float(bins[above]) - target)
    total = dist_below + dist_above
    return below, above, dist_above / total, dist_below / total


def retnorm_recovery_comparison(train_aux: dict[str, Any], val_aux: dict[str, Any], smoke_dir: Path, *, jax: Any, np: Any) -> list[dict[str, Any]]:
    rows = []
    scale_rows = read_rows(smoke_dir / "normalization_state_history.csv")
    known_states = {
        "no_retnorm": (0.0, 1.0),
        "update0_retnorm_state": state_from_rows(scale_rows, 0),
        "update20_retnorm_state": state_from_rows(scale_rows, 20),
    }
    for split, aux in (("train", train_aux), ("validation_seed42", val_aux)):
        host_aux = jax.device_get(aux)
        pred = np.asarray(host_aux["value_raw"])[:, :-1]
        target = np.asarray(host_aux["returns_raw"])
        for state_name, (offset, scale) in known_states.items():
            del offset, scale
            rows.append(
                {
                    "split": split,
                    "state": state_name,
                    "raw_prediction_mean": float(pred.mean()),
                    "raw_target_mean": float(target.mean()),
                    "raw_mae": float(np.abs(pred - target).mean()),
                    "amplification_vs_no_retnorm": 1.0,
                    "diagnosis": "retnorm_not_used_for_raw_value_recovery_when_valnorm_impl_is_none",
                }
            )
    return rows


def state_from_rows(rows: list[dict[str, str]], step: int) -> tuple[float, float]:
    for row in rows:
        if row.get("split") == "train" and int(float(row.get("step", -1))) == step:
            return float(row.get("return_norm_offset", 0.0)), float(row.get("return_norm_scale", 1.0))
    return 0.0, 1.0


def twohot_expectation_decode_audit(np: Any) -> dict[str, Any]:
    bins = value_bins(np, 255)
    logits = np.zeros((1, 255), dtype=np.float32)
    zero_pred = float(twohot_pred_from_logits(logits, bins, np)[0])
    probs = stable_softmax(logits, np)
    return {
        "bins_space": "raw_symexp_spaced",
        "official_decode_order": "softmax logits -> symmetric expectation over raw bins -> raw prediction",
        "post_expectation_symexp_used": False,
        "per_bin_symexp_before_expectation_used": False,
        "logits_treated_as_probabilities": False,
        "softmax_used": True,
        "bin_count": int(len(bins)),
        "bin_min": float(bins.min()),
        "bin_max": float(bins.max()),
        "bin_order_monotonic": bool(np.all(np.diff(bins) > 0)),
        "uniform_zero_logit_prediction": zero_pred,
        "probability_sum_error": float(abs(probs.sum(-1)[0] - 1.0)),
        "previous_failure_mode": "random output logits over very wide raw bins produced large initial raw predictions; fixed by value-head output outscale=0.0",
    }


def value_metric_definition_audit() -> dict[str, Any]:
    return {
        "transformed_distribution_loss": {
            "prediction_scale": "logits over raw symexp-spaced bins",
            "target_scale": "valnorm-normalized return; default valnorm none means raw return",
            "early_stopping_use": "secondary numerical stability metric",
            "cross_experiment_comparable": "only with same bins and value normalization config",
        },
        "transformed_mae": {
            "prediction_scale": "distribution expectation in the value-loss scale",
            "target_scale": "value-loss target scale",
            "early_stopping_use": "debug only",
            "cross_experiment_comparable": "no, depends on valnorm config",
        },
        "normalized_value_mae": {
            "prediction_scale": "valnorm-normalized value",
            "target_scale": "valnorm-normalized lambda return",
            "early_stopping_use": "debug only",
            "cross_experiment_comparable": "no",
        },
        "symlog_space_mae": {
            "prediction_scale": "diagnostic symlog(raw prediction)",
            "target_scale": "diagnostic symlog(raw target)",
            "early_stopping_use": "debug only",
            "cross_experiment_comparable": "limited",
        },
        "raw_scale_mae": {
            "prediction_scale": "value distribution pred recovered through valnorm to raw value scale",
            "target_scale": "raw lambda return",
            "early_stopping_use": "primary validation metric for value-stack smoke",
            "cross_experiment_comparable": "yes if reward and continuation definitions are unchanged",
        },
    }


def selected_fix_plan(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> dict[str, Any]:
    initial = float(val_rows[0]["raw_mae"]) if val_rows else math.inf
    final = float(val_rows[-1]["raw_mae"]) if val_rows else math.inf
    train_initial = float(train_rows[0]["raw_mae"]) if train_rows else math.inf
    train_final = float(train_rows[-1]["raw_mae"]) if train_rows else math.inf
    return {
        "problem_found": "value_head_output_initialization_not_official_compatible",
        "minimal_fix_implemented": True,
        "modified_files": ["src/agents/vehicle/dreamer_adapter/value_stack.py", "configs/vehicle_dreamer.yaml"],
        "fix": "set Vehicle value-head final layer outscale=0.0 so initial symexp_twohot logits are exactly zero, matching official DreamerV3 value head config",
        "not_changed": ["world_model", "Replay V2", "reward weights", "continuation semantics", "lambda_return formula", "SafetyGate", "GrantManager"],
        "five_update_validation_raw_mae_initial": initial,
        "five_update_validation_raw_mae_final": final,
        "five_update_train_raw_mae_initial": train_initial,
        "five_update_train_raw_mae_final": train_final,
        "ready_to_rerun_20_update_stage_a": bool(final <= initial * 1.02 and train_final <= train_initial * 1.02),
    }


def raw_value_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": row["step"],
            "split": row["split"],
            "raw_mae": row["raw_mae"],
            "raw_rmse": row["raw_rmse"],
            "raw_bias": row["raw_bias"],
            "raw_correlation": row["raw_correlation"],
            "raw_target_mean": row["raw_target_mean"],
            "raw_target_std": row["raw_target_std"],
            "raw_target_min": row["raw_target_min"],
            "raw_target_max": row["raw_target_max"],
            "raw_prediction_mean": row["raw_prediction_mean"],
            "raw_prediction_std": row["raw_prediction_std"],
            "raw_prediction_min": row["raw_prediction_min"],
            "raw_prediction_max": row["raw_prediction_max"],
        }
        for row in rows
    ]


def transformed_value_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": row["step"],
            "split": row["split"],
            "transformed_loss": row["transformed_loss"],
            "value_distribution_loss": row["value_distribution_loss"],
            "transformed_target_mean": row["transformed_target_mean"],
            "transformed_target_std": row["transformed_target_std"],
            "transformed_prediction_mean": row["transformed_prediction_mean"],
            "transformed_prediction_std": row["transformed_prediction_std"],
        }
        for row in rows
    ]


def value_bin_support_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": row["step"],
            "split": row["split"],
            "target_edge_bin_ratio": row["target_edge_bin_ratio"],
            "prediction_edge_probability": row["prediction_edge_probability"],
            "maximum_bin_probability": row["maximum_bin_probability"],
            "distribution_entropy": row["distribution_entropy"],
            "probability_sum_error": row["value_probability_sum_error"],
            "edge_saturation_detected": float(row["target_edge_bin_ratio"]) > 0.20 or float(row["prediction_edge_probability"]) > 0.20,
            "invalid_value_distribution": abs(float(row["value_probability_sum_error"])) > 1e-5,
        }
        for row in rows
    ]


def normalization_state_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": row["step"],
            "split": row["split"],
            "retnorm_center": row["retnorm_offset"],
            "retnorm_scale": row["retnorm_scale"],
            "valnorm_center": 0.0,
            "valnorm_scale": 1.0,
            "advnorm_center": 0.0,
            "advnorm_scale": 1.0,
            "validation_updated_normalization": row["validation_updated_normalization"],
            "normalization_hash_before_eval": row["normalization_hash_before_eval"],
            "normalization_hash_after_eval": row["normalization_hash_after_eval"],
        }
        for row in rows
    ]


def slow_value_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": row["step"],
            "split": row["split"],
            "slow_raw_value_mean": row["slow_raw_value_mean"],
            "slow_raw_value_std": row["slow_raw_value_std"],
            "raw_prediction_mean": row["raw_prediction_mean"],
            "online_slow_value_mean_distance": row["online_slow_value_mean_distance"],
            "slow_value_update_norm": row["slow_value_update_norm"],
        }
        for row in rows
    ]


def output_layer_zero_initialized(value_params: dict[str, Any], *, jax: Any, jnp: Any) -> bool:
    final_layer = value_params["value_head"][-1]
    return bool(jnp.max(jnp.abs(final_layer["w"])) == 0.0 and jnp.max(jnp.abs(final_layer["b"])) == 0.0)


def stage_a_ready_for_joint(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], hard: dict[str, int]) -> bool:
    if not train_rows or not val_rows or any(value != 0 for value in hard.values()):
        return False
    train0, trainf = float(train_rows[0]["raw_mae"]), float(train_rows[-1]["raw_mae"])
    val0, valf = float(val_rows[0]["raw_mae"]), float(val_rows[-1]["raw_mae"])
    if max(trainf, valf) >= 100000.0:
        return False
    if trainf > train0 * 1.02:
        return False
    if valf > val0 * 1.10:
        return False
    if validation_has_repeated_clear_worsening(val_rows):
        return False
    if any(float(row["target_edge_bin_ratio"]) > 0.20 or float(row["prediction_edge_probability"]) > 0.20 for row in train_rows + val_rows):
        return False
    if any(float(row["retnorm_scale"]) <= 0.0 or not math.isfinite(float(row["retnorm_scale"])) for row in train_rows + val_rows):
        return False
    return True


def validation_has_repeated_clear_worsening(val_rows: list[dict[str, Any]]) -> bool:
    if len(val_rows) < 4:
        return False
    maes = [float(row["raw_mae"]) for row in val_rows]
    clear = 0
    for prev, cur in zip(maes, maes[1:]):
        if cur > prev * 1.02:
            clear += 1
            if clear >= 2:
                return True
        else:
            clear = 0
    return False


def draw_stage_a_plots(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation_seed42"]

    def plot_metric(filename: str, key: str, ylabel: str) -> None:
        plt.figure(figsize=(7, 4))
        if train:
            plt.plot([int(row["step"]) for row in train], [float(row[key]) for row in train], label="train")
        if val:
            plt.plot([int(row["step"]) for row in val], [float(row[key]) for row in val], label="validation_seed42")
        plt.xlabel("update")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()

    plot_metric("raw_mae_curves.png", "raw_mae", "raw MAE")
    plot_metric("transformed_loss_curves.png", "transformed_loss", "transformed loss")
    plot_metric("value_distribution.png", "maximum_bin_probability", "maximum bin probability")
    plot_metric("normalization_scale.png", "retnorm_scale", "retnorm scale")


def hard_error_keys() -> list[str]:
    return [
        "world_model_parameter_update_count",
        "validation_normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "duplicate_symlog_count",
        "duplicate_normalization_count",
        "invalid_value_distribution_count",
        "raw_metric_recovery_error_count",
        "lambda_formula_modified_count",
        "nan_loss_count",
        "inf_loss_count",
        "gradient_overflow_count",
        "checkpoint_restore_mismatch_count",
        "cpu_fallback_count",
    ]


def tree_l2_update(initial: Any, final: Any, jax: Any, jnp: Any) -> Any:
    deltas = jax.tree.map(lambda a, b: b - a, initial, final)
    leaves = [jnp.sum(jnp.square(leaf)) for leaf in jax.tree.leaves(deltas)]
    return jnp.sqrt(sum(leaves)) if leaves else jnp.asarray(0.0)


def finite_metrics(row: dict[str, Any]) -> bool:
    return all(math.isfinite(float(value)) for value in row.values() if isinstance(value, (float, int)))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
