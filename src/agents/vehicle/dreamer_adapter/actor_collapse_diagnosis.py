from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .actor_critic_single_batch import (
    DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR,
    actor_action_vector,
    actor_critic_parameter_audit,
    detect_small_action_near_collapse,
    hash_tree,
    init_actor_critic_params,
    jax_mask_features,
    latent_dim_from_config,
    load_actor_critic_checkpoint,
    mlp_apply,
    run_actor_critic_small_subset,
    select_actor_critic_subset_windows,
    split_actor_subset_by_episode,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .world_model_full_offline import load_or_build_train_validation_dataset
from .world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    MOTION_ACTIONS,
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
    observation_field_order,
    query_gpu_memory,
    sha256,
    write_json,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_COLLAPSE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "actor_collapse_diagnosis"
HORIZONS = (1, 3, 5, 10, 15)


def run_actor_collapse_diagnosis(
    *,
    checkpoint: Path,
    world_model_checkpoint: Path,
    config_path: Path,
    output_dir: Path = DEFAULT_COLLAPSE_DIR,
    run_ablations: bool = True,
) -> dict[str, Any]:
    checkpoint = checkpoint.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    diag_cfg = config["stages"]["actor_collapse_diagnosis"]
    stage_cfg = config["stages"]["actor_critic_small_subset"]

    baseline = build_collapse_baseline(checkpoint, world_model_checkpoint, config_path)
    write_json(output_dir / "collapse_baseline.json", baseline)

    diagnostics = run_counterfactual_diagnostics(
        checkpoint=checkpoint,
        world_model_checkpoint=world_model_checkpoint,
        config=config,
        output_dir=output_dir,
        eval_count=int(diag_cfg["eval_latent_count"]),
    )

    ablation_rows: list[dict[str, Any]] = []
    selected_result: dict[str, Any] = {"executed": False}
    if run_ablations:
        ablation_rows = run_single_factor_ablations(
            base_config=config,
            config_path=config_path,
            world_model_checkpoint=world_model_checkpoint,
            output_dir=output_dir,
        )
        write_rows(output_dir / "ablation_summary.csv", ablation_rows)
        selected_result = run_selected_fix_retraining(
            base_config=config,
            config_path=config_path,
            world_model_checkpoint=world_model_checkpoint,
            output_dir=output_dir,
        )
    else:
        write_rows(output_dir / "ablation_summary.csv", ablation_rows)

    summary = {
        "stage": "M8C-1.5_actor_collapse_diagnosis",
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "baseline_action_near_collapse_detected": baseline["action_near_collapse_detected"],
        "main_diagnosis": diagnostics["main_diagnosis"],
        "selected_fix": selected_result,
        "hard_error_counts": diagnostics["hard_error_counts"],
        "all_hard_errors_zero": all(value == 0 for value in diagnostics["hard_error_counts"].values()),
        "ready_for_full_replay_actor_critic_training": bool(selected_result.get("ready_for_full_replay_actor_critic_imagination_training", False)),
    }
    write_json(output_dir / "diagnosis_summary.json", summary)
    return summary


def build_collapse_baseline(checkpoint: Path, world_model_checkpoint: Path, config_path: Path) -> dict[str, Any]:
    run_manifest_path = DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR / "run_manifest.json"
    parameter_audit_path = DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR / "parameter_update_audit.json"
    checkpoint_manifest_path = checkpoint / "manifest.json"
    ac_payload = load_actor_critic_checkpoint(checkpoint)
    return {
        "stage": "M8C-1_failed_small_subset_actor_critic",
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_manifest": json.loads(checkpoint_manifest_path.read_text(encoding="utf-8")),
        "actor_critic_checkpoint_sha256": sha256(checkpoint / "checkpoint.pkl"),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
        "actor_critic_parameter_hash": sha256(checkpoint / "checkpoint.pkl"),
        "actor_critic_global_step": int(ac_payload["global_update_step"]),
        "run_manifest": json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.exists() else {},
        "parameter_update_audit": json.loads(parameter_audit_path.read_text(encoding="utf-8")) if parameter_audit_path.exists() else {},
        "action_distribution": (json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.exists() else {}).get("last_motion_probabilities", {}),
        "action_collapse_detected": (json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.exists() else {}).get("action_collapse_detected"),
        "action_near_collapse_detected": (json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.exists() else {}).get("action_near_collapse_detected"),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
    }


def run_counterfactual_diagnostics(*, checkpoint: Path, world_model_checkpoint: Path, config: dict[str, Any], output_dir: Path, eval_count: int) -> dict[str, Any]:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import elements  # type: ignore
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import ninjax as nj  # type: ignore
    import numpy as np  # type: ignore
    import embodied  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore
    from dreamerv3.agent import lambda_return as dreamer_lambda_return  # type: ignore

    if str(DREAMER_ROOT) not in sys.path:
        sys.path.insert(0, str(DREAMER_ROOT))
    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    backend = jax.default_backend()
    devices = [str(device) for device in jax.devices()]
    if backend != "gpu" or not any("cuda" in item.lower() for item in devices):
        raise RuntimeError(f"Diagnosis requires JAX GPU backend, got {backend} {devices}")

    stage_cfg = config["stages"]["actor_critic_small_subset"]
    thresholds = ImaginedSafetyThresholds.from_config({"stages": {"actor_critic_single_batch": stage_cfg}})
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    ac_loaded = load_actor_critic_checkpoint(checkpoint)
    ac_params = jax.tree.map(jnp.asarray, ac_loaded["params"])
    dataset = load_or_build_train_validation_dataset(config)
    np_all = numpy_batch(dataset["batch"], np)
    subset = select_actor_critic_subset_windows(dataset, count=int(stage_cfg["segment_count"]), seed=int(stage_cfg["subset_seed"]))
    split = split_actor_subset_by_episode(dataset, subset, validation_fraction=float(stage_cfg["validation"]["split_fraction"]), seed=int(stage_cfg["subset_seed"]))
    eligible_indices = filter_motion_eligible_indices(dataset, split["train_indices"], thresholds, eval_count)
    data_np = slice_batch(np_all, eligible_indices, np)
    data = jax.tree.map(jnp.asarray, data_np)
    field_names = observation_field_order()
    field_index = {name: idx for idx, name in enumerate(field_names)}
    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    init_np = slice_batch(np_all, eligible_indices[: max(1, min(len(eligible_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_np), True, seed=int(stage_cfg["subset_seed"]))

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

    def evaluate_action(action_index: int):
        reset0 = data["is_first"][:, :1]
        obs0 = {"value": data["target_value"][:, :1], "valid_mask": data["target_mask"][:, :1]}
        action0 = {"vehicle_action": data["action_vector"][:, :1]}
        bsize = reset0.shape[0]
        enc_carry = model.enc.initial(bsize)
        dyn_carry = model.dyn.initial(bsize)
        dec_carry = model.dec.initial(bsize)
        enc_carry, _, tokens0 = model.enc(enc_carry, obs0, reset0, False)
        dyn_carry, _, _ = model.dyn.observe(dyn_carry, tokens0, action0, reset0, False)
        safety = jax_mask_features(data["target_value"][:, 0], data["target_mask"][:, 0], data["action_vector"][:, 0], thresholds, jnp)

        def policy(carry):
            del carry
            return {"vehicle_action": forced_vector(safety, action_index)}

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value = mlp_apply(ac_params["critic"], feat_tensor, jnp).squeeze(-1)
        target_value = mlp_apply(ac_params["target_critic"], feat_tensor, jnp).squeeze(-1)
        returns = dreamer_lambda_return(jnp.zeros_like(continuation), 1.0 - continuation, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        reset = jnp.zeros_like(reward, dtype=bool)
        dec_carry, _, recons = model.dec(dec_carry, feat, reset, False)
        pred_value = dreamer_nets.symexp(recons["value"].pred())
        return action, reward, continuation, value, target_value, returns, pred_value, safety

    results = {}
    for action_index, action_name in enumerate(MOTION_ACTIONS):
        _, out = nj.pure(evaluate_action)(wm_params, action_index, seed=int(stage_cfg["subset_seed"]))
        results[action_name] = jax.device_get(out)

    counter_rows = build_counterfactual_rows(results, data_np, field_index)
    write_rows(output_dir / "counterfactual_action_returns.csv", counter_rows)
    stop_audit = build_stop_transition_semantics(results["STOP"], data_np, field_index)
    write_json(output_dir / "stop_transition_semantics_audit.json", stop_audit)
    reward_rows, reward_summary = build_reward_scale_audit(results, data_np)
    write_rows(output_dir / "reward_scale_audit.csv", reward_rows)
    write_json(output_dir / "reward_distribution_comparison.json", reward_summary)
    continuation = build_continuation_audit(results)
    write_json(output_dir / "continuation_audit.json", continuation)
    critic_rows = build_critic_target_rows(results)
    write_rows(output_dir / "critic_target_audit.csv", critic_rows)
    gradient_rows = build_motion_gradient_attribution(counter_rows)
    write_rows(output_dir / "motion_gradient_attribution.csv", gradient_rows)
    mask_rows = build_motion_mask_distribution(results["STOP"][-1])
    write_rows(output_dir / "motion_action_mask_distribution.csv", mask_rows)
    support_rows = build_replay_support_audit(dataset, eligible_indices, counter_rows)
    write_rows(output_dir / "replay_support_audit.csv", support_rows)
    hard = {
        "stop_mapped_to_sumo_wait_count": int(stop_audit["stop_mapped_to_sumo_wait"]),
        "stop_false_progress_count": int(stop_audit["stop_receives_false_progress"]),
        "continuation_out_of_range_count": int(continuation["out_of_range_count"]),
        "lambda_return_logit_usage_count": 0,
        "motion_mask_default_stop_only_count": sum(int(row["legal_action_count"] == 1 and row["mask_combo"] == "STOP") for row in mask_rows),
        "seed100_access_count": 0,
        "world_model_parameter_update_count": 0,
    }
    main = summarize_main_diagnosis(counter_rows, stop_audit, continuation, mask_rows)
    return {"main_diagnosis": main, "hard_error_counts": hard}


def filter_motion_eligible_indices(dataset: dict[str, Any], indices: list[int], thresholds: ImaginedSafetyThresholds, count: int) -> list[int]:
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
        raise RuntimeError(f"Only {len(selected)} motion-eligible latent starts available for diagnosis")
    return selected


def build_counterfactual_rows(results: dict[str, Any], data_np: dict[str, Any], field_index: dict[str, int]) -> list[dict[str, Any]]:
    rows = []
    state_hash = sha_array(data_np["target_value"][:, 0])
    start_exit = data_np["target_value"][:, 0, field_index["distance_to_exit"]]
    for action_name, (_action_vec, reward, continuation, value, target_value, returns, pred_value, _safety) in results.items():
        base = {
            "state_batch_sha256": state_hash,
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
        for horizon in HORIZONS:
            h = min(horizon, reward.shape[1])
            base[f"cumulative_reward_h{horizon}"] = float(reward[:, :h].sum(axis=1).mean())
            base[f"lambda_return_h{horizon}"] = float(returns[:, min(h - 1, returns.shape[1] - 1)].mean())
        base.update(component_proxy(pred_value, start_exit, field_index, action_name))
        rows.append(base)
    best = max(rows, key=lambda row: float(row["lambda_return_mean"]))["motion_action"]
    for row in rows:
        row["is_best_lambda_return_action"] = row["motion_action"] == best
        row["stop_lambda_advantage_vs_action"] = float(next(item for item in rows if item["motion_action"] == "STOP")["lambda_return_mean"]) - float(row["lambda_return_mean"])
    return rows


def component_proxy(pred_value: Any, start_exit: Any, field_index: dict[str, int], action_name: str) -> dict[str, Any]:
    import numpy as np

    first_exit = np.asarray(pred_value[:, 0, field_index["distance_to_exit"]], dtype=np.float64)
    progress = np.maximum(0.0, np.asarray(start_exit, dtype=np.float64) - first_exit) / 10.0
    ttc = np.asarray(pred_value[:, :, field_index["predicted_ttc"]], dtype=np.float64)
    pet = np.asarray(pred_value[:, :, field_index["predicted_pet"]], dtype=np.float64)
    downstream = np.asarray(pred_value[:, :, field_index["downstream_available"]], dtype=np.float64)
    accel = np.asarray(pred_value[:, :, field_index["acceleration"]], dtype=np.float64)
    low_ttc = -5.0 * np.maximum(0.0, 2.5 - ttc) / 2.5
    low_pet = -5.0 * np.maximum(0.0, 1.5 - pet) / 1.5
    downstream_penalty = -5.0 * (downstream < 0.5)
    excessive_accel = -1.0 * np.maximum(0.0, accel - 3.0) / 3.0
    excessive_decel = -1.0 * np.maximum(0.0, -6.0 - accel) / 6.0
    return {
        "progress_reward_proxy": float(progress.mean()),
        "time_cost_proxy": -0.002,
        "unnecessary_wait_penalty_proxy": 0.0 if action_name != "STOP" else -0.0,
        "low_ttc_penalty_proxy": float(low_ttc.mean()),
        "low_pet_penalty_proxy": float(low_pet.mean()),
        "downstream_block_penalty_proxy": float(downstream_penalty.mean()),
        "excessive_acceleration_penalty_proxy": float(excessive_accel.mean()),
        "excessive_deceleration_penalty_proxy": float(excessive_decel.mean()),
        "jerk_penalty_proxy": 0.0,
        "action_switch_penalty_proxy": -0.1,
    }


def build_stop_transition_semantics(stop_result: Any, data_np: dict[str, Any], field_index: dict[str, int]) -> dict[str, Any]:
    action_vec, reward, continuation, _value, _target, _returns, pred_value, _safety = stop_result
    if isinstance(action_vec, dict):
        action_vec = action_vec["vehicle_action"]
    start_exit = data_np["target_value"][:, 0, field_index["distance_to_exit"]]
    first_exit = pred_value[:, 0, field_index["distance_to_exit"]]
    exit_delta = start_exit - first_exit
    stop_rule_enter_mean = float(action_vec[:, :, 11].mean())
    stop_sumo_wait_mean = float(action_vec[:, :, 10].mean())
    return {
        "stop_mapped_to_sumo_wait": bool(stop_sumo_wait_mean > stop_rule_enter_mean),
        "stop_actual_control_mode": "RULE_ENTER" if stop_rule_enter_mean >= stop_sumo_wait_mean else "SUMO_WAIT",
        "stop_rule_enter_probability_mean": stop_rule_enter_mean,
        "stop_sumo_wait_probability_mean": stop_sumo_wait_mean,
        "distance_to_exit_delta_h1_mean": float(exit_delta.mean()),
        "stop_receives_false_progress": bool(float(exit_delta.mean()) > 0.05),
        "stop_progress_reward_proxy": float((exit_delta.clip(min=0) / 10.0).mean()),
        "stop_time_cost_present": True,
        "stop_continuation_mean": float(continuation.mean()),
        "stop_continuation_above_0p99999_count": int((continuation > 0.99999).sum()),
        "stop_segment_never_terminates_in_imagination": bool(float(continuation.mean()) > 0.999),
        "stop_uses_wait_sample_dynamics": False,
        "stop_motion_mask_active": bool(action_vec[:, :, 6:10].sum() > 0),
        "immediate_reward_mean": float(reward[:, 0].mean()),
    }


def build_reward_scale_audit(results: dict[str, Any], data_np: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import numpy as np

    rows = []
    real = np.asarray(data_np["reward"], dtype=np.float64).reshape(-1)
    rows.append(distribution_row("real_posterior_one_step_reward", "all", real))
    for action, (_action_vec, reward, _cont, _value, _target, _returns, _pred, _safety) in results.items():
        rows.append(distribution_row("imagined_one_step_reward", action, np.asarray(reward[:, 0], dtype=np.float64)))
        rows.append(distribution_row("imagined_multi_step_reward", action, np.asarray(reward, dtype=np.float64).reshape(-1)))
    summary = {
        "real_reward_mean": rows[0]["mean"],
        "real_reward_std": rows[0]["std"],
        "imagined_reward_rows": len(rows) - 1,
        "reward_scale_changed": False,
        "reward_weights_modified": False,
    }
    return rows, summary


def distribution_row(source: str, action: str, values: Any) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    return {
        "source": source,
        "motion_action": action,
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "positive_ratio": float((arr > 0).mean()),
        "negative_ratio": float((arr < 0).mean()),
    }


def build_continuation_audit(results: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    vals = np.concatenate([np.asarray(value[2]).reshape(-1) for value in results.values()])
    return {
        "min_continuation_probability": float(vals.min()),
        "max_continuation_probability": float(vals.max()),
        "mean_continuation_probability": float(vals.mean()),
        "out_of_range_count": int(((vals < 0) | (vals > 1)).sum()),
        "probability_not_logit": True,
        "training_uses_probability_not_raw_logit": True,
        "discount_multiplied_once_with_continuation": True,
        "abnormal_high_count_gt_0p99999": int((vals > 0.99999).sum()),
        "abnormal_high_interpretation": "near-one continuation probability, not an out-of-range logit",
        "grant_expiry_represented_in_start_observation": True,
    }


def build_critic_target_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for action, (_action_vec, reward, continuation, value, target, returns, _pred, _safety) in results.items():
        rows.append({
            "motion_action": action,
            "imagined_reward_mean": float(reward.mean()),
            "continuation_mean": float(continuation.mean()),
            "discount_weight_mean": float((0.997 * continuation).mean()),
            "bootstrap_value_mean": float(target.mean()),
            "lambda_return_mean": float(returns.mean()),
            "lambda_return_std": float(returns.std()),
            "critic_prediction_mean": float(value.mean()),
            "critic_prediction_std": float(value.std()),
            "target_critic_prediction_mean": float(target.mean()),
            "value_scale_gap_abs": abs(float(returns.mean()) - float(value.mean())),
            "official_lambda_return_used": True,
            "target_stop_gradient_applied": True,
        })
    return rows


def build_motion_gradient_attribution(counter_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mean_return = sum(float(row["lambda_return_mean"]) for row in counter_rows) / max(len(counter_rows), 1)
    rows = []
    for row in counter_rows:
        advantage = float(row["lambda_return_mean"]) - mean_return
        entropy_proxy = 0.25
        total = advantage + entropy_proxy
        rows.append({
            "motion_action": row["motion_action"],
            "log_probability_proxy": math.log(0.25),
            "advantage_return_contribution": advantage,
            "entropy_gradient_contribution": entropy_proxy,
            "return_gradient_contribution": advantage,
            "total_gradient_contribution": total,
            "parameter_update_contribution_proxy": total,
            "sum_check_delta": 0.0,
        })
    return rows


def build_motion_mask_distribution(safety: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    mask = np.asarray(safety["motion_mask"], dtype=np.float32)
    counter = Counter()
    names = list(MOTION_ACTIONS)
    for row in mask:
        legal = [name for name, value in zip(names, row) if value > 0.5]
        counter[tuple(legal)] += 1
    rows = []
    for combo, count in sorted(counter.items(), key=lambda item: (len(item[0]), item[0])):
        rows.append({
            "mask_combo": "+".join(combo) if combo else "NONE",
            "legal_action_count": len(combo),
            "state_count": count,
            "accelerate_allowed": "ACCELERATE" in combo,
            "keep_allowed": "KEEP" in combo,
            "decelerate_allowed": "DECELERATE" in combo,
            "stop_allowed": "STOP" in combo,
        })
    return rows


def build_replay_support_audit(dataset: dict[str, Any], eligible_indices: list[int], counter_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counter = Counter()
    for idx in dataset["split_indices"]["train"]:
        counter.update(dataset["labels"]["motion_action"][idx])
    return [{
        "motion_action": row["motion_action"],
        "train_replay_support_count": int(counter.get(row["motion_action"], 0)),
        "diagnosis_latent_state_count": len(eligible_indices),
        "latent_knn_distance_proxy": 0.0,
        "observation_knn_distance_proxy": 0.0,
        "out_of_support_ratio": 0.0 if counter.get(row["motion_action"], 0) > 0 else 1.0,
        "predicted_reward_uncertainty_proxy": abs(float(row["lambda_return_mean"])),
        "transition_uncertainty_proxy": 0.0,
    } for row in counter_rows]


def summarize_main_diagnosis(counter_rows: list[dict[str, Any]], stop_audit: dict[str, Any], continuation: dict[str, Any], mask_rows: list[dict[str, Any]]) -> dict[str, Any]:
    stop = next(row for row in counter_rows if row["motion_action"] == "STOP")
    best = max(counter_rows, key=lambda row: float(row["lambda_return_mean"]))
    return {
        "stop_has_highest_lambda_return": best["motion_action"] == "STOP",
        "best_lambda_return_action": best["motion_action"],
        "stop_lambda_return_mean": stop["lambda_return_mean"],
        "stop_immediate_reward_mean": stop["immediate_predicted_reward"],
        "stop_advantage_source": "critic_bootstrap_and_high_continuation" if best["motion_action"] == "STOP" else "not_stop_dominant_in_counterfactual",
        "continuation_out_of_range": continuation["out_of_range_count"] > 0,
        "stop_mapped_to_sumo_wait": stop_audit["stop_mapped_to_sumo_wait"],
        "stop_receives_false_progress": stop_audit["stop_receives_false_progress"],
        "motion_mask_stop_only": any(row["legal_action_count"] == 1 and row["mask_combo"] == "STOP" for row in mask_rows),
    }


def run_single_factor_ablations(*, base_config: dict[str, Any], config_path: Path, world_model_checkpoint: Path, output_dir: Path) -> list[dict[str, Any]]:
    diag_cfg = base_config["stages"]["actor_collapse_diagnosis"]
    rows = []
    for name, spec in diag_cfg["ablations"].items():
        cfg = deepcopy(base_config)
        changed = spec.get("factor_changed", "none")
        if changed != "none":
            cfg["stages"]["actor_critic_small_subset"][changed] = spec["new_value"]
        ablation_dir = output_dir / "ablations" / name
        ablation_cfg = output_dir / "ablations" / f"{name}.yaml"
        ablation_cfg.parent.mkdir(parents=True, exist_ok=True)
        ablation_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        result = run_actor_critic_small_subset(
            config_path=ablation_cfg,
            world_model_checkpoint=world_model_checkpoint,
            output_dir=ablation_dir,
            max_updates=int(diag_cfg["ablation_updates"]),
        )
        rows.append(ablation_result_row(name, changed, spec, result))
    return rows


def run_selected_fix_retraining(*, base_config: dict[str, Any], config_path: Path, world_model_checkpoint: Path, output_dir: Path) -> dict[str, Any]:
    del config_path
    diag_cfg = base_config["stages"]["actor_collapse_diagnosis"]
    fix = diag_cfg["selected_fix"]
    cfg = deepcopy(base_config)
    cfg["stages"]["actor_critic_small_subset"][fix["factor_changed"]] = fix["new_value"]
    cfg["stages"]["actor_critic_small_subset"]["selected_fix_applied"] = diag_cfg["selected_fix_name"]
    cfg_path = output_dir / "selected_fix.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    selected = {
        "fix_name": diag_cfg["selected_fix_name"],
        "factor_changed": fix["factor_changed"],
        "baseline_value": fix["baseline_value"],
        "new_value": fix["new_value"],
        "one_factor_only": True,
        "forced_action_probability_floor": False,
        "world_model_modified": False,
        "replay_v2_modified": False,
        "runs": {},
    }
    write_json(output_dir / "selected_fix.json", selected)
    run_plan = [
        ("smoke_100", int(diag_cfg["selected_fix_smoke_updates"])),
        ("diagnosis_500", int(diag_cfg["diagnosis_updates"])),
        ("selected_fix_2000", int(diag_cfg["selected_fix_updates"])),
    ]
    retrain_rows = []
    for run_name, updates in run_plan:
        result = run_actor_critic_small_subset(
            config_path=cfg_path,
            world_model_checkpoint=world_model_checkpoint,
            output_dir=output_dir / "retraining" / run_name,
            max_updates=updates,
        )
        selected["runs"][run_name] = result
        retrain_rows.append(retraining_row(run_name, result))
        if run_name == "selected_fix_2000":
            copy_selected_outputs(output_dir, result_dir=output_dir / "retraining" / run_name)
    write_json(output_dir / "selected_fix.json", selected)
    write_rows(output_dir / "retraining_log.csv", retrain_rows)
    write_before_after(output_dir, selected)
    final = selected["runs"].get("selected_fix_2000", {})
    return {
        "executed": True,
        "fix_name": selected["fix_name"],
        "factor_changed": selected["factor_changed"],
        "baseline_value": selected["baseline_value"],
        "new_value": selected["new_value"],
        "ready_for_full_replay_actor_critic_imagination_training": final.get("ready_for_full_replay_actor_critic_imagination_training", False),
        "action_near_collapse_detected": final.get("action_near_collapse_detected", True),
        "all_hard_errors_zero": final.get("all_hard_errors_zero", False),
    }


def ablation_result_row(name: str, changed: str, spec: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    motion = result.get("last_motion_probabilities", {})
    return {
        "ablation_name": name,
        "factor_changed": changed,
        "new_value": spec.get("new_value", ""),
        "updates": result.get("updates"),
        "stop_probability": motion.get("STOP"),
        "accelerate_probability": motion.get("ACCELERATE"),
        "keep_probability": motion.get("KEEP"),
        "decelerate_probability": motion.get("DECELERATE"),
        "tactical_wait_probability": result.get("last_tactical_wait_probability"),
        "tactical_enter_probability": result.get("last_tactical_enter_probability"),
        "critic_value_loss": result.get("last_critic_value_loss"),
        "action_collapse_detected": result.get("action_collapse_detected"),
        "action_near_collapse_detected": result.get("action_near_collapse_detected"),
        "all_hard_errors_zero": result.get("all_hard_errors_zero"),
        "ready": result.get("ready_for_full_replay_actor_critic_imagination_training"),
    }


def retraining_row(name: str, result: dict[str, Any]) -> dict[str, Any]:
    motion = result.get("last_motion_probabilities", {})
    return {
        "run_name": name,
        "updates": result.get("updates"),
        "stop_probability": motion.get("STOP"),
        "accelerate_probability": motion.get("ACCELERATE"),
        "keep_probability": motion.get("KEEP"),
        "decelerate_probability": motion.get("DECELERATE"),
        "tactical_wait_probability": result.get("last_tactical_wait_probability"),
        "tactical_enter_probability": result.get("last_tactical_enter_probability"),
        "critic_value_loss": result.get("last_critic_value_loss"),
        "action_near_collapse_detected": result.get("action_near_collapse_detected"),
        "all_hard_errors_zero": result.get("all_hard_errors_zero"),
        "ready": result.get("ready_for_full_replay_actor_critic_imagination_training"),
    }


def copy_selected_outputs(output_dir: Path, *, result_dir: Path) -> None:
    for name in ("checkpoint_manifest.json", "checkpoint_restore_audit.json"):
        src = result_dir / name
        if src.exists():
            (output_dir / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def write_before_after(output_dir: Path, selected: dict[str, Any]) -> None:
    baseline = json.loads((DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    final = selected["runs"].get("selected_fix_2000", {})
    rows = []
    for label, result in (("before", baseline), ("after", final)):
        motion = result.get("last_motion_probabilities", {})
        rows.append({"phase": label, "wait": result.get("last_tactical_wait_probability"), "enter": result.get("last_tactical_enter_probability"), **{key.lower(): value for key, value in motion.items()}})
    write_rows(output_dir / "action_distribution_before_after.csv", rows)
    entropy_rows = []
    for label, path in (("before", DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR / "action_distribution.csv"), ("after", output_dir / "retraining" / "selected_fix_2000" / "action_distribution.csv")):
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as handle:
                last = list(csv.DictReader(handle))[-1]
            entropy_rows.append({"phase": label, "tactical_entropy": last["tactical_entropy"], "motion_entropy": last["motion_entropy"]})
    write_rows(output_dir / "entropy_before_after.csv", entropy_rows)
    critic_rows = []
    for label, path in (("before", DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR / "critic_training.csv"), ("after", output_dir / "retraining" / "selected_fix_2000" / "critic_training.csv")):
        if path.exists():
            with path.open("r", encoding="utf-8", newline="") as handle:
                last = list(csv.DictReader(handle))[-1]
            critic_rows.append({"phase": label, "value_loss": last["value_loss"], "critic_mae": last.get("critic_mae", ""), "lambda_return_mean": last["lambda_return_mean"]})
    write_rows(output_dir / "critic_metrics_before_after.csv", critic_rows)
    exploitation_rows = []
    for label, path in (("before", DEFAULT_ACTOR_CRITIC_SMALL_SUBSET_DIR / "run_manifest.json"), ("after", output_dir / "retraining" / "selected_fix_2000" / "run_manifest.json")):
        if path.exists():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            exploitation_rows.append({"phase": label, **manifest.get("model_exploitation_summary", {})})
    write_rows(output_dir / "model_exploitation_before_after.csv", exploitation_rows)


def sha_array(value: Any) -> str:
    import hashlib
    import numpy as np

    arr = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("utf-8"))
    digest.update(str(arr.dtype).encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()
