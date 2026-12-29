from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .actor_critic_single_batch import actor_action_vector, hash_tree, jax_mask_features, select_actor_critic_windows, tree_stats
from .imagined_safety_features import ImaginedSafetyThresholds
from .m8c_value_support_ab_smoke import (
    DEFAULT_D3_DIR,
    SUPPORT_VERSION,
    VALUE_SUPPORT_SCHEMA_V2,
    build_migrated_value_state,
    build_support_metadata,
    load_value_support_checkpoint_v2_checked,
    save_value_support_checkpoint_v2,
)
from .m8c_value_representation_audit import support_from_z_range
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    load_value_stack_checkpoint,
    mlp_apply,
    read_json,
    stable_softmax,
    twohot_loss,
    twohot_target,
    update_slow_value,
    write_json,
)
from .value_stack_metric_aligned_objective_smoke import normalize_hard_errors
from .value_stack_objective_alignment_audit import tree_norm
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .world_model_full_offline import load_or_build_train_validation_dataset
from .world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    OBS_SPEC_PATH,
    PROJECT_ROOT,
    REPLAY_SUMMARY_PATH,
    SPLIT_PATH,
    _make_vehicle_world_model,
    git_text,
    load_checkpoint,
    numpy_batch,
    package_versions,
    query_gpu_memory,
    sha256,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_DYNAMIC_VALUE_ONLY_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d5a_value_support_dynamic_target_value_only_smoke"
DEFAULT_D5B_DYNAMIC_SLOW_VALUE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d5b_value_support_slow_value_ema_smoke"
MAX_UPDATES = 25
SNAPSHOT_STEPS = (0, 1, 2, 5, 10, 15, 20, 25)
TAIL_WIDTH = 16


def run_m8c_value_support_dynamic_value_only_smoke(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    d3_output_dir: Path = DEFAULT_D3_DIR,
    output_dir: Path = DEFAULT_DYNAMIC_VALUE_ONLY_DIR,
    slow_value_ema_update: bool = False,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    previous_run_dir = previous_run_dir.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    d3_output_dir = d3_output_dir.resolve()
    output_dir = output_dir.resolve()
    reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.time()

    resume_checkpoint = locate_step100_checkpoint(previous_run_dir)
    resume_manifest = read_json(resume_checkpoint / "manifest.json")
    if int(resume_manifest.get("global_update_step", -1)) != 100:
        raise ValueError(f"Expected step100 checkpoint, got {resume_manifest.get('global_update_step')}")
    d3_support = read_json(d3_output_dir / "support_fixed_audit.json")
    if d3_support["train_target_clipping_ratio"] != 0.0 or d3_support["validation_target_clipping_ratio"] != 0.0:
        raise RuntimeError("Dynamic smoke requires D3 train/validation clipping ratio to be zero.")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    original_stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg = deepcopy(original_stage_cfg)
    stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    stage_key = "m8c_d5b_value_support_slow_value_ema_smoke" if slow_value_ema_update else "m8c_d5a_value_support_dynamic_target_value_only_smoke"
    stage_label = "M8C-D5B_vehicle_specific_support_slow_value_ema_value_only_smoke" if slow_value_ema_update else "M8C-D5A_vehicle_specific_value_support_dynamic_target_value_only_smoke"
    effective_config["stages"][stage_key] = deepcopy(stage_cfg)
    effective_config["stages"][stage_key].update(
        {
            "schema_version": VALUE_SUPPORT_SCHEMA_V2,
            "support_version": SUPPORT_VERSION,
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "updates": MAX_UPDATES,
            "snapshot_steps": list(SNAPSHOT_STEPS),
            "support_type": "vehicle_train_absmax_margin",
            "support_source": "train_seeds_7_13_21_lambda_return_targets_only",
            "slowtar": False,
            "dynamic_lambda_return_target": True,
            "fixed_imagined_trajectory": True,
            "world_model_trainable": False,
            "tactical_actor_trainable": False,
            "motion_actor_trainable": False,
            "online_value_trainable": True,
            "slow_value_ema_update": bool(slow_value_ema_update),
            "normalization_state_trainable": False,
            "seed100_access_policy": "forbidden",
            "sumo_access_policy": "forbidden",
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
        raise RuntimeError(f"Dynamic Vehicle support value-only smoke requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    resume_payload = load_value_stack_checkpoint(resume_checkpoint)
    ac_params = {
        "tactical": tree_to_device(resume_payload["params"]["tactical"], jnp=jnp, jax=jax),
        "motion": tree_to_device(resume_payload["params"]["motion"], jnp=jnp, jax=jax),
    }
    old_value = tree_to_device(resume_payload["params"]["value_stack"], jnp=jnp, jax=jax)
    initial_ac_hash = hash_tree(ac_params, jax=jax, np=np)

    resume_audit = verify_resume_checkpoint(resume_checkpoint, resume_payload)
    write_json(output_dir / "resume_from_100_audit.json", resume_audit)
    if not resume_audit["ready_to_resume_from_step_100"]:
        raise RuntimeError("Step100 checkpoint failed restore audit.")

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    # Keep the same selection policy as prior fixed-batch audits.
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
            "fixed_imagined_trajectory": True,
            "dynamic_lambda_return_target": True,
            "seed42_gradient_access": False,
            "seed100_accessed": False,
            "sumo_accessed": False,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)

    def imagine_once(data: dict[str, Any]) -> dict[str, Any]:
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
            return {"vehicle_action": actor_action_vector(ac_params, feat_tensor, safety, jnp)}

        _, feat, _action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        return {
            "feat": feat_tensor,
            "reward": model.rew(feat_tensor, 2).pred(),
            "continuation": model.con(feat_tensor, 2).prob(jnp.ones(feat_tensor.shape[:2], dtype=jnp.float32)),
        }

    _, train_fixed = nj.pure(imagine_once)(wm_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(imagine_once)(wm_params, val_batch, seed=int(stage_cfg["seed"]))

    vehicle_support = support_from_z_range(float(d3_support["symlog_range"]), np)
    support_meta = build_support_metadata(
        "B_vehicle_specific_support",
        "vehicle_train_absmax_margin",
        "train_seeds_7_13_21_lambda_return_targets_only",
        vehicle_support,
        bin_count=int(stage_cfg["value_stack"]["bins"]),
    )
    bins = jnp.asarray(vehicle_support["raw_bins"], dtype=jnp.float32)
    write_json(output_dir / "support_metadata.json", support_meta)

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    final_key = jax.random.PRNGKey(int(stage_cfg["seed"]) + 404)
    migrated = build_migrated_value_state(old_value, final_key, config=smoke_config, value_tx=value_tx, support_meta=support_meta, jax=jax, jnp=jnp)
    value_params = {key: value for key, value in migrated["value_params"].items() if key != "support_metadata"}
    opt_state = migrated["optimizer_state"]
    initial_value_head = jax.tree.map(lambda value: value.copy(), value_params["value_head"])
    initial_slow_hash = hash_tree(value_params["slow_value_head"], jax=jax, np=np)
    initial_norm_hash = hash_tree(value_params["normalization"], jax=jax, np=np)

    def dynamic_value_loss(current_value: dict[str, Any], data: dict[str, Any]):
        value_logits = mlp_apply(current_value["value_head"], data["feat"], jnp)
        slow_logits = mlp_apply(current_value["slow_value_head"], data["feat"], jnp)
        value_probs = stable_softmax(value_logits, jnp)
        slow_probs = stable_softmax(slow_logits, jnp)
        value_raw = (value_probs * bins).sum(-1)
        slow_raw = (slow_probs * bins).sum(-1)
        target_value = value_raw if not bool(stage_cfg["value_stack"]["slowtar"]) else slow_raw
        last = jnp.zeros_like(data["continuation"])
        term = 1.0 - data["continuation"]
        returns = dreamer_lambda_return(last, term, data["reward"], target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        value_ce = twohot_loss(value_logits[:, :-1], jax.lax.stop_gradient(returns), bins, jnp)
        slow_reg = twohot_loss(value_logits[:, :-1], jax.lax.stop_gradient(slow_raw[:, :-1]), bins, jnp)
        loss = (value_ce + float(stage_cfg["value_stack"]["slowreg"]) * slow_reg).mean()
        target_dist = twohot_target(returns.astype(jnp.float32), bins, jnp)
        probs = value_probs[:, :-1]
        pred = value_raw[:, :-1]
        raw_error = pred - returns
        pred_centered = pred - pred.mean()
        target_centered = returns - returns.mean()
        corr = (pred_centered * target_centered).mean() / jnp.maximum(pred.std() * returns.std(), 1e-8)
        tail_idx = jnp.concatenate([jnp.arange(TAIL_WIDTH), jnp.arange(bins.shape[-1] - TAIL_WIDTH, bins.shape[-1])])
        tail_probs = probs[..., tail_idx]
        tail_bins = bins[tail_idx]
        bootstrap_component = jnp.prod(float(stage_cfg["discount"]) * data["continuation"][:, :-1], axis=1) * target_value[:, -1]
        reward_component = returns[:, 0] - bootstrap_component
        metrics = {
            "loss": loss,
            "value_ce": value_ce.mean(),
            "slow_regularization_loss": slow_reg.mean(),
            "raw_mae": jnp.abs(raw_error).mean(),
            "raw_rmse": jnp.sqrt(jnp.square(raw_error).mean()),
            "raw_bias": raw_error.mean(),
            "raw_correlation": corr,
            "raw_prediction_mean": pred.mean(),
            "raw_prediction_std": pred.std(),
            "raw_prediction_min": pred.min(),
            "raw_prediction_max": pred.max(),
            "online_value_prediction_mean": value_raw[:, :-1].mean(),
            "online_value_prediction_std": value_raw[:, :-1].std(),
            "slow_value_prediction_mean": slow_raw[:, :-1].mean(),
            "slow_value_prediction_std": slow_raw[:, :-1].std(),
            "raw_target_mean": returns.mean(),
            "raw_target_std": returns.std(),
            "raw_target_min": returns.min(),
            "raw_target_max": returns.max(),
            "target_bin_probability": (probs * (target_dist > 0)).sum(-1).mean(),
            "outer_tail_probability_mass": tail_probs.sum(-1).mean(),
            "tail_raw_contribution_abs": jnp.abs(tail_probs * tail_bins).sum(-1).mean(),
            "prediction_edge_probability": (probs[..., 0] + probs[..., -1]).mean(),
            "probability_sum_max_error": jnp.abs(probs.sum(-1) - 1.0).max(),
            "lambda_return_mean": returns.mean(),
            "lambda_return_std": returns.std(),
            "lambda_return_min": returns.min(),
            "lambda_return_max": returns.max(),
            "continuation_mean": data["continuation"].mean(),
            "bootstrap_contribution_ratio": jnp.abs(bootstrap_component).mean() / jnp.maximum(jnp.abs(returns[:, 0]).mean(), 1e-8),
            "bootstrap_component_mean": bootstrap_component.mean(),
            "reward_component_mean": reward_component.mean(),
            "online_slow_distance": jnp.abs(value_raw - slow_raw).mean(),
            "online_slow_correlation": correlation(value_raw, slow_raw, jnp),
        }
        aux = {
            "ce": value_ce,
            "abs_error": jnp.abs(raw_error),
            "returns": returns,
            "pred": pred,
        }
        return loss, metrics, aux

    @jax.jit
    def train_update(current_value: dict[str, Any], state: Any):
        def loss_fn(value_head: Any):
            merged = {**current_value, "value_head": value_head}
            loss, metrics, _aux = dynamic_value_loss(merged, train_fixed)
            return loss, metrics

        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(current_value["value_head"])
        updates, new_state = value_tx.update(grads, state, current_value["value_head"])
        new_head = optax.apply_updates(current_value["value_head"], updates)
        if slow_value_ema_update:
            new_slow = update_slow_value(new_head, current_value["slow_value_head"], float(stage_cfg["value_stack"]["slow_value_update"]["tau"]), jax)
            slow_update_norm = tree_norm(jax.tree.map(lambda a, b: b - a, current_value["slow_value_head"], new_slow), jax, jnp)
        else:
            new_slow = current_value["slow_value_head"]
            slow_update_norm = jnp.asarray(0.0, dtype=jnp.float32)
        new_value = {**current_value, "value_head": new_head, "slow_value_head": new_slow}
        out = dict(metrics)
        out["value_loss"] = loss
        out["gradient_norm"] = optax.global_norm(grads)
        out["parameter_update_norm"] = tree_norm(updates, jax, jnp)
        out["slow_value_update_norm"] = slow_update_norm
        return new_value, new_state, out

    def eval_metrics(current_value: dict[str, Any], data: dict[str, Any], initial_aux: dict[str, Any]) -> dict[str, float]:
        _loss, metrics, aux = dynamic_value_loss(current_value, data)
        host = {key: float(value) for key, value in jax.device_get(metrics).items()}
        aux_host = jax.device_get(aux)
        init_host = jax.device_get(initial_aux)
        ce_delta = aux_host["ce"] - init_host["ce"]
        raw_delta = aux_host["abs_error"] - init_host["abs_error"]
        returns_delta = aux_host["returns"] - init_host["returns"]
        pred_delta = aux_host["pred"] - init_host["pred"]
        ce_improved = ce_delta < 0
        host.update(
            {
                "ce_improved_raw_worsened_ratio": float(np.mean(ce_improved & (raw_delta > 0))),
                "ce_improved_raw_improved_ratio": float(np.mean(ce_improved & (raw_delta < 0))),
                "lambda_return_target_drift_mean": float(np.mean(returns_delta)),
                "lambda_return_target_drift_abs_mean": float(np.mean(np.abs(returns_delta))),
                "raw_prediction_mean_shift": float(np.mean(pred_delta)),
                "slow_value_update_norm": 0.0,
            }
        )
        return host

    def current_gradient_norm(current_value: dict[str, Any]) -> float:
        def loss_fn(value_head: Any):
            merged = {**current_value, "value_head": value_head}
            loss, _metrics, _aux = dynamic_value_loss(merged, train_fixed)
            return loss

        grads = jax.grad(loss_fn)(current_value["value_head"])
        return float(jax.device_get(tree_norm(grads, jax, jnp)))

    rows: list[dict[str, Any]] = []
    last_slow_update_norm = 0.0
    best_validation = math.inf
    best_step = 0
    _initial_train_loss, _initial_train_metrics, initial_train_aux = dynamic_value_loss(value_params, train_fixed)
    _initial_val_loss, _initial_val_metrics, initial_val_aux = dynamic_value_loss(value_params, val_fixed)
    for step in range(MAX_UPDATES + 1):
        if step in SNAPSHOT_STEPS:
            train_metrics = eval_metrics(value_params, train_fixed, initial_train_aux)
            val_metrics = eval_metrics(value_params, val_fixed, initial_val_aux)
            current_update_norm = tree_stats(initial_value_head, value_params["value_head"], jax=jax, np=np)["update_norm"]
            current_grad_norm = current_gradient_norm(value_params)
            for split, metrics in (("train", train_metrics), ("validation_seed42", val_metrics)):
                rows.append(
                    {
                        "step": step,
                        "split": split,
                        "value_head_update_norm_from_initial": current_update_norm,
                        "gradient_norm": current_grad_norm,
                        "last_slow_value_update_norm": last_slow_update_norm,
                        **metrics,
                        "slow_value_update_norm": last_slow_update_norm,
                    }
                )
            if val_metrics["raw_mae"] < best_validation:
                best_validation = val_metrics["raw_mae"]
                best_step = step
        if step < MAX_UPDATES:
            value_params, opt_state, update_metrics = train_update(value_params, opt_state)
            update_host = {key: float(value) for key, value in jax.device_get(update_metrics).items()}
            if not all(math.isfinite(value) for value in update_host.values()):
                raise RuntimeError(f"Non-finite D5 dynamic value-only update metric at step {step + 1}: {update_host}")
            last_slow_update_norm = float(update_host["slow_value_update_norm"])

    write_rows(output_dir / "dynamic_value_training.csv", rows)
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in rows if row["split"] == "validation_seed42"])
    write_rows(output_dir / "lambda_bootstrap_history.csv", lambda_rows(rows))
    d4_gate_path = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_value_support_ab_smoke" / "stage1_gate.json"
    d5a_gate_path = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d5a_value_support_dynamic_target_value_only_smoke" / "dynamic_value_gate.json"
    d4_fixed_target_gate = read_json(d4_gate_path) if d4_gate_path.exists() else {}
    d5a_gate = read_json(d5a_gate_path) if d5a_gate_path.exists() and slow_value_ema_update else {}
    gate = build_dynamic_gate(rows, best_step, best_validation, d4_fixed_target_gate, d5a_gate, slow_value_ema_update=slow_value_ema_update)
    write_json(output_dir / "dynamic_value_gate.json", gate)
    save_value_support_checkpoint_v2(
        output_dir / "final_checkpoint",
        ac_params=ac_params,
        value_params={**value_params, "support_metadata": support_meta},
        value_optimizer_state=opt_state,
        global_step=125,
        config=effective_config,
        support_metadata=support_meta,
        world_model_checkpoint=world_model_checkpoint,
        jax=jax,
    )
    restore_payload = load_value_support_checkpoint_v2_checked(output_dir / "final_checkpoint", expected_support_metadata=support_meta)
    restored_value_stack = tree_to_device(restore_payload["params"]["value_stack"], jnp=jnp, jax=jax)
    restored_core_value_stack = {key: value for key, value in restored_value_stack.items() if key != "support_metadata"}
    restore_audit = {
        "checkpoint_restore_executed": True,
        "schema_version": restore_payload["schema_version"],
        "support_metadata_restored": restore_payload["support_metadata"] == support_meta,
        "global_step_restored": int(restore_payload["global_update_step"]) == 125,
        "value_stack_restored_hash": hash_tree(restored_core_value_stack, jax=jax, np=np),
        "current_value_stack_hash": hash_tree(value_params, jax=jax, np=np),
    }
    restore_audit["value_stack_restored"] = restore_audit["value_stack_restored_hash"] == restore_audit["current_value_stack_hash"]
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    final_ac_hash = hash_tree(ac_params, jax=jax, np=np)
    slow_value_changed = initial_slow_hash != hash_tree(value_params["slow_value_head"], jax=jax, np=np)
    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != final_wm_hash),
            "actor_parameter_update_count": int(initial_ac_hash != final_ac_hash),
            "slow_value_update_count": 0 if slow_value_ema_update else int(slow_value_changed),
            "normalization_update_count": int(initial_norm_hash != hash_tree(value_params["normalization"], jax=jax, np=np)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "sumo_access_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_hard_errors(hard_errors)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    write_report(output_dir / "m8c_value_support_dynamic_value_only_smoke.md", gate, rows)

    manifest = {
        "stage": stage_label,
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "schema_version": VALUE_SUPPORT_SCHEMA_V2,
        "support_metadata": support_meta,
        "updates": MAX_UPDATES,
        "final_global_step_label": 125,
        "dynamic_lambda_return_target": True,
        "slow_value_ema_update": bool(slow_value_ema_update),
        "slow_value_parameter_changed": bool(slow_value_changed),
        "stage2_or_sumo_executed": False,
        "world_model_update_count": hard["world_model_parameter_update_count"],
        "actor_update_count": hard["actor_parameter_update_count"],
        "slow_value_update_count": MAX_UPDATES if slow_value_ema_update else hard["slow_value_update_count"],
        "slow_value_unexpected_update_count": hard["slow_value_update_count"],
        "normalization_update_count": hard["normalization_update_count"],
        "seed100_accessed": False,
        "sumo_accessed": False,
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
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "checkpoint_restore": restore_audit,
        "gate": gate,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def correlation(x: Any, y: Any, jnp: Any) -> Any:
    xc = x - x.mean()
    yc = y - y.mean()
    return (xc * yc).mean() / jnp.maximum(x.std() * y.std(), 1e-8)


def lambda_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "step",
        "split",
        "lambda_return_mean",
        "lambda_return_std",
        "lambda_return_min",
        "lambda_return_max",
        "continuation_mean",
        "bootstrap_contribution_ratio",
        "bootstrap_component_mean",
        "reward_component_mean",
        "online_slow_distance",
        "online_slow_correlation",
        "slow_value_update_norm",
    )
    return [{key: row.get(key, "") for key in keys} for row in rows]


def build_dynamic_gate(
    rows: list[dict[str, Any]],
    best_step: int,
    best_validation: float,
    d4_fixed_target_gate: dict[str, Any],
    d5a_gate: dict[str, Any],
    *,
    slow_value_ema_update: bool,
) -> dict[str, Any]:
    def row(split: str, step: int) -> dict[str, Any]:
        return [item for item in rows if item["split"] == split and int(item["step"]) == step][-1]

    v0 = row("validation_seed42", 0)
    v25 = row("validation_seed42", 25)
    t0 = row("train", 0)
    t25 = row("train", 25)
    val_delta = float(v25["raw_mae"]) - float(v0["raw_mae"])
    train_delta = float(t25["raw_mae"]) - float(t0["raw_mae"])
    d4_vehicle_final = float(d4_fixed_target_gate.get("vehicle_validation_raw_mae_step25", math.inf))
    d5a_final = float(d5a_gate.get("validation_raw_mae_step25", d4_vehicle_final))
    validation_values = [float(item["raw_mae"]) for item in rows if item["split"] == "validation_seed42"]
    consecutive_clear_worsening = has_three_consecutive_clear_worsening(validation_values)
    checks = {
        "validation_raw_mae_not_worse_than_initial_by_5pct": float(v25["raw_mae"]) <= float(v0["raw_mae"]) * 1.05,
        "validation_raw_mae_no_three_eval_clear_worsening": not consecutive_clear_worsening,
        "transformed_ce_decreased": float(v25["value_ce"]) < float(v0["value_ce"]),
        "raw_prediction_std_bounded": float(v25["raw_prediction_std"]) < 1.0,
        "prediction_mean_shift_bounded": abs(float(v25["raw_prediction_mean_shift"])) < 0.05,
        "tail_raw_contribution_bounded": float(v25["tail_raw_contribution_abs"]) < 10.0,
        "bootstrap_ratio_no_fast_growth": float(v25["bootstrap_contribution_ratio"]) < 0.05,
        "lambda_return_target_drift_bounded": float(v25["lambda_return_target_drift_abs_mean"]) < 0.05,
        "ce_raw_worsened_ratio_not_back_to_official_failure": float(v25["ce_improved_raw_worsened_ratio"]) < 0.5,
        "online_slow_distance_bounded": float(v25["online_slow_distance"]) < 0.25,
    }
    if slow_value_ema_update:
        checks.update(
            {
                "raw_mae_regression_vs_d5a_small": float(v25["raw_mae"]) <= d5a_final + 0.03,
                "slow_value_update_norm_positive": float(v25["slow_value_update_norm"]) > 0.0,
                "slow_value_update_norm_bounded": float(v25["slow_value_update_norm"]) < 0.01,
            }
        )
    else:
        checks["raw_mae_regression_vs_d4_fixed_target_small"] = float(v25["raw_mae"]) <= d4_vehicle_final + 0.03
    passed = all(checks.values())
    return {
        "d5a_dynamic_target_value_only_passed": passed if not slow_value_ema_update else False,
        "d5b_slow_value_ema_value_only_passed": passed if slow_value_ema_update else False,
        "checks": checks,
        "validation_raw_mae_step0": float(v0["raw_mae"]),
        "validation_raw_mae_step25": float(v25["raw_mae"]),
        "validation_raw_mae_delta": val_delta,
        "train_raw_mae_step0": float(t0["raw_mae"]),
        "train_raw_mae_step25": float(t25["raw_mae"]),
        "train_raw_mae_delta": train_delta,
        "best_validation_raw_mae": float(best_validation),
        "best_validation_step": int(best_step),
        "validation_value_ce_step0": float(v0["value_ce"]),
        "validation_value_ce_step25": float(v25["value_ce"]),
        "bootstrap_ratio_step0": float(v0["bootstrap_contribution_ratio"]),
        "bootstrap_ratio_step25": float(v25["bootstrap_contribution_ratio"]),
        "online_slow_distance_step0": float(v0["online_slow_distance"]),
        "online_slow_distance_step25": float(v25["online_slow_distance"]),
        "online_slow_correlation_step25": float(v25["online_slow_correlation"]),
        "online_value_prediction_mean_step25": float(v25["online_value_prediction_mean"]),
        "online_value_prediction_std_step25": float(v25["online_value_prediction_std"]),
        "slow_value_prediction_mean_step25": float(v25["slow_value_prediction_mean"]),
        "slow_value_prediction_std_step25": float(v25["slow_value_prediction_std"]),
        "slow_value_update_norm_step25": float(v25["slow_value_update_norm"]),
        "lambda_return_target_drift_abs_mean_step25": float(v25["lambda_return_target_drift_abs_mean"]),
        "prediction_mean_shift_step25": float(v25["raw_prediction_mean_shift"]),
        "ce_improved_raw_worsened_ratio_step25": float(v25["ce_improved_raw_worsened_ratio"]),
        "ce_improved_raw_improved_ratio_step25": float(v25["ce_improved_raw_improved_ratio"]),
        "tail_raw_contribution_step25": float(v25["tail_raw_contribution_abs"]),
        "d4_fixed_target_validation_raw_mae_step25": d4_vehicle_final,
        "d4_fixed_target_ce_raw_worsened_ratio_step25": float(d4_fixed_target_gate.get("vehicle_ce_raw_worsened_ratio_step25", 1.0)),
        "d5a_validation_raw_mae_step25": d5a_final,
        "slow_value_ema_update": bool(slow_value_ema_update),
        "ready_for_actor_or_sumo": False,
        "ready_for_d5b_restore_slow_value_ema": (passed and not slow_value_ema_update),
        "ready_for_d6_actor_critic_100_update_smoke": (passed and slow_value_ema_update),
        "recommended_next": (
            "If passed, design M8C-D6: restore Actor updates for 100-update smoke; do not enter SUMO."
            if slow_value_ema_update
            else "If passed, run M8C-D5B: restore Slow Value EMA only, keep slowtar=false, Actor/World Model frozen."
        ),
    }


def has_three_consecutive_clear_worsening(values: list[float]) -> bool:
    if len(values) < 4:
        return False
    streak = 0
    for prev, cur in zip(values, values[1:]):
        if cur > prev + max(0.005, abs(prev) * 0.01):
            streak += 1
            if streak >= 3:
                return True
        else:
            streak = 0
    return False


def write_report(path: Path, gate: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    del rows
    slow_enabled = bool(gate.get("slow_value_ema_update", False))
    title = "M8C-D5B Vehicle-specific Support + Slow Value EMA Value-only Smoke" if slow_enabled else "M8C-D5A Vehicle-specific Support Dynamic-target Value-only Smoke"
    pass_key = "d5b_slow_value_ema_value_only_passed" if slow_enabled else "d5a_dynamic_target_value_only_passed"
    next_line = (
        "- 本轮不允许作为进入 SUMO 的条件；若通过，下一轮只能设计 D6：100-update Actor-Critic smoke。"
        if slow_enabled
        else "- 本轮不允许作为进入 SUMO 的条件；若通过，下一轮只允许 D5B：单独恢复 Slow Value EMA。"
    )
    slow_line = (
        "- World Model、TacticalActor、MotionActor、normalization 均保持冻结；Slow Value EMA 按 tau=0.01/every=1 更新。"
        if slow_enabled
        else "- World Model、TacticalActor、MotionActor、Slow Value EMA、normalization 均保持冻结。"
    )
    lines = [
        f"# {title}",
        "",
        "## 直接结论",
        f"- Smoke passed: `{gate[pass_key]}`。",
        f"- validation raw MAE: `{gate['validation_raw_mae_step0']}` -> `{gate['validation_raw_mae_step25']}`。",
        f"- best validation raw MAE: `{gate['best_validation_raw_mae']}` at step `{gate['best_validation_step']}`。",
        f"- validation value CE: `{gate['validation_value_ce_step0']}` -> `{gate['validation_value_ce_step25']}`。",
        f"- bootstrap ratio: `{gate['bootstrap_ratio_step0']}` -> `{gate['bootstrap_ratio_step25']}`。",
        f"- online-slow distance: `{gate['online_slow_distance_step0']}` -> `{gate['online_slow_distance_step25']}`。",
        f"- slow value update norm step25: `{gate['slow_value_update_norm_step25']}`。",
        f"- CE improved/raw worsened ratio: `{gate['ce_improved_raw_worsened_ratio_step25']}`。",
        f"- D5A validation raw MAE step25: `{gate['d5a_validation_raw_mae_step25']}`。",
        "",
        "## 边界",
        slow_line,
        "- 本轮未访问 seed100，未进入 SUMO。",
        next_line,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
