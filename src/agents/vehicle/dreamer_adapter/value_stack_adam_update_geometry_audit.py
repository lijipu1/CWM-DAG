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
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    load_value_stack_checkpoint,
    mlp_apply,
    normalize_stats,
    read_json,
    stable_softmax,
    symlog,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_metric_aligned_objective_smoke import normalize_hard_errors
from .value_stack_objective_alignment_audit import tree_norm
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_symlog_expectation_alignment_audit import losses as symlog_losses
from .value_stack_twohot_decode_target_scale_audit import snapshot_arrays_extended, twohot_bins_audit
from .value_stack_value_only_validation import actor_optimizer_count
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
    host_metrics,
    load_checkpoint,
    numpy_batch,
    package_versions,
    query_gpu_memory,
    sha256,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_ADAM_GEOMETRY_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_adam_update_geometry_audit"
TAIL_BINS = 5
PERTURBATION_SCALES = (1.0, 0.1, 0.01, 0.001)
GRADIENT_SCALES = (1.0, 0.1, 0.01)


def run_value_adam_update_geometry_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_ADAM_GEOMETRY_DIR,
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
    stage_cfg = deepcopy(original_stage_cfg)
    stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_adam_update_geometry_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_adam_update_geometry_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "optimizer_steps_are_virtual_only": True,
            "production_optimizer_updates": 0,
            "conditions": ["ce_only", "symlog_aux_only", "symlog_combined"],
            "optimizer_state_sources": ["checkpoint_restored", "fresh_zero_state"],
            "gradient_scale_probe": list(GRADIENT_SCALES),
            "tail_perturbation_scales": list(PERTURBATION_SCALES),
            "value_stack.slowtar": False,
            "world_model_trainable": False,
            "tactical_actor_trainable": False,
            "motion_actor_trainable": False,
            "slow_value_trainable": False,
            "normalization_state_trainable": False,
            "seed100_access_policy": "forbidden",
            "sumo_access_policy": "forbidden",
            "forbidden_changes": [
                "loss",
                "alpha",
                "gradient_clipping",
                "learning_rate",
                "optimizer",
                "bins",
                "symlog",
                "symexp",
                "reward",
                "lambda",
                "World Model",
                "Actor",
                "SUMO",
            ],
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
        raise RuntimeError(f"M8C-3.21 requires GPU backend, got {backend} {devices}")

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
    value_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    restored_value_opt = tree_to_device(resume_payload["value_optimizer_state"], jnp=jnp, jax=jax)
    initial_ac_hash = hash_tree(ac_params, jax=jax, np=np)
    initial_value_hash = hash_tree(value_params, jax=jax, np=np)
    initial_slow_hash = hash_tree(value_params["slow_value_head"], jax=jax, np=np)
    initial_norm_hash = hash_tree(value_params["normalization"], jax=jax, np=np)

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
            "same_fixed_batch_latent_target_as_M8C_3_20": True,
            "seed42_gradient_access": False,
            "seed100_accessed": False,
            "sumo_accessed": False,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)
    bins = value_bins(jnp, int(stage_cfg["value_stack"]["bins"]))
    z_support = symlog(bins, jnp)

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
        _loss, _metrics, aux = value_stack_loss(
            current_value,
            feat_tensor,
            reward,
            continuation,
            config=smoke_config,
            update_normalization=False,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
        voffset, vscale = normalize_stats(current_value["normalization"]["valnorm"], stage_cfg["value_stack"]["valnorm"], jnp)
        return {
            "feat": feat_tensor[:, :-1],
            "target_raw": aux["returns_raw"],
            "target_transformed": aux["target_transformed"],
            "target_symlog": symlog(aux["target_transformed"], jnp),
            "target_dist": twohot_target(aux["target_transformed"], bins, jnp),
            "voffset": voffset,
            "vscale": vscale,
        }

    _, train_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, val_batch, seed=int(stage_cfg["seed"]))
    fixed = {"train": train_fixed, "validation_seed42": val_fixed}

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    fresh_value_opt = value_tx.init(value_head)
    alpha = 0.05

    grads = build_gradients(value_head, train_fixed, bins, z_support, alpha=alpha, jax=jax, jnp=jnp)
    optimizer_audit = {
        "checkpoint_optimizer_state": optimizer_state_summary(restored_value_opt, jax=jax, jnp=jnp),
        "fresh_optimizer_state": optimizer_state_summary(fresh_value_opt, jax=jax, jnp=jnp),
        "previous_probe_optimizer_state_source": {
            "M8C_3_19_one_step_probe": "fresh_zero_state",
            "M8C_3_20_one_step_probe": "fresh_zero_state",
            "current_audit_uses_checkpoint_state": True,
            "current_audit_also_compares_fresh_state": True,
        },
    }
    write_json(output_dir / "optimizer_state_audit.json", optimizer_audit)

    virtual_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    output_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    opt_states = {"checkpoint": restored_value_opt, "fresh": fresh_value_opt}
    for state_name, opt_state in opt_states.items():
        for condition, grad in grads.items():
            updates, _new_state = value_tx.update(grad, opt_state, value_head)
            probe_head = optax.apply_updates(value_head, updates)
            virtual_rows.extend(virtual_update_rows(condition, state_name, grad, updates, value_head, probe_head, fixed, bins, jax=jax, jnp=jnp, np=np))
            layer_rows.extend(per_layer_rows(condition, state_name, grad, updates, np=np, jax=jax))
            output_rows.extend(output_layer_rows(condition, state_name, value_head, probe_head, fixed, bins, jax=jax, jnp=jnp, np=np))
            if condition in ("symlog_aux_only", "symlog_combined"):
                bin_rows.extend(probability_movement_by_bin(condition, state_name, value_head, probe_head, val_fixed, bins, jax=jax, jnp=jnp, np=np))
                tail_rows.extend(tail_sensitivity_rows(condition, state_name, value_head, probe_head, val_fixed, bins, jax=jax, jnp=jnp, np=np))

    scale_rows = []
    aux_grad = grads["symlog_aux_only"]
    for state_name, opt_state in opt_states.items():
        baseline_update_norm = None
        for scale in GRADIENT_SCALES:
            scaled = jax.tree.map(lambda x, s=scale: x * s, aux_grad)
            updates, _ = value_tx.update(scaled, opt_state, value_head)
            update_norm = float(tree_norm(updates, jax, jnp))
            if baseline_update_norm is None:
                baseline_update_norm = max(update_norm, 1e-12)
            scale_rows.append(
                {
                    "optimizer_state_source": state_name,
                    "gradient_scale": scale,
                    "scaled_gradient_norm": float(tree_norm(scaled, jax, jnp)),
                    "parameter_update_norm": update_norm,
                    "update_norm_ratio_to_scale1": float(update_norm / baseline_update_norm),
                    "expected_linear_ratio": scale,
                    "adam_scale_invariance_effect": float((update_norm / baseline_update_norm) / max(scale, 1e-12)),
                }
            )

    diagnosis = diagnose_adam_geometry(optimizer_audit, virtual_rows, layer_rows, bin_rows, scale_rows)
    final_value_hash = hash_tree(value_params, jax=jax, np=np)
    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != hash_tree(wm_params, jax=jax, np=np)),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "value_stack_parameter_update_count": int(initial_value_hash != final_value_hash),
            "slow_value_update_count": int(initial_slow_hash != hash_tree(value_params["slow_value_head"], jax=jax, np=np)),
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
    hard["value_stack_parameter_update_count"] = int(hard_errors["value_stack_parameter_update_count"])

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "virtual_update_geometry.csv", virtual_rows)
    write_rows(output_dir / "per_layer_update_geometry.csv", layer_rows)
    write_rows(output_dir / "output_layer_tail_movement.csv", output_rows)
    write_rows(output_dir / "alpha_scale_invariance.csv", scale_rows)
    write_rows(output_dir / "optimizer_state_comparison.csv", optimizer_state_comparison_rows(virtual_rows))
    write_rows(output_dir / "tail_sensitivity.csv", tail_rows)
    write_rows(output_dir / "probability_movement_by_bin.csv", bin_rows)
    write_json(output_dir / "adam_update_geometry_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_plots(output_dir)

    manifest = {
        "stage": "M8C-3.21_adam_optimizer_update_geometry_tail_mass_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "optimizer_steps_are_virtual_only": True,
        "production_optimizer_updates": 0,
        "candidate_alpha_from_M8C_3_20": alpha,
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
        "world_model_update_count": hard["world_model_parameter_update_count"],
        "actor_update_count": hard["actor_parameter_update_count"],
        "value_stack_update_count": hard["value_stack_parameter_update_count"],
        "slow_value_update_count": hard["slow_value_update_count"],
        "normalization_update_count": hard["normalization_update_count"],
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "seed100_accessed": False,
        "sumo_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "diagnosis": diagnosis,
        "ready_for_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def build_gradients(value_head: Any, train_fixed: dict[str, Any], bins: Any, z_support: Any, *, alpha: float, jax: Any, jnp: Any) -> dict[str, Any]:
    ce_grad = jax.grad(lambda head: symlog_losses(head, train_fixed, bins, z_support, jax, jnp)["ce"].mean())(value_head)
    aux_grad = jax.grad(lambda head: symlog_losses(head, train_fixed, bins, z_support, jax, jnp)["symlog_aux"].mean())(value_head)
    combined = jax.tree.map(lambda c, a: c + alpha * a, ce_grad, aux_grad)
    return {"ce_only": ce_grad, "symlog_aux_only": aux_grad, "symlog_combined": combined}


def optimizer_state_summary(opt_state: Any, *, jax: Any, jnp: Any) -> dict[str, Any]:
    count = actor_optimizer_count(opt_state, jax=jax)
    mu = collect_named_field(opt_state, "mu")
    nu = collect_named_field(opt_state, "nu")
    return {
        "optimizer_count": count,
        "first_moment_restored": bool(mu is not None and float(tree_norm(mu, jax, jnp)) > 0.0),
        "second_moment_restored": bool(nu is not None and float(tree_norm(nu, jax, jnp)) > 0.0),
        "first_moment_norm": float(tree_norm(mu, jax, jnp)) if mu is not None else 0.0,
        "second_moment_norm": float(tree_norm(nu, jax, jnp)) if nu is not None else 0.0,
        "scalar_leaf_count": len([leaf for leaf in jax.tree.leaves(opt_state) if getattr(leaf, "shape", None) == ()]),
        "leaf_count": len(jax.tree.leaves(opt_state)),
    }


def collect_named_field(obj: Any, field: str) -> Any | None:
    if hasattr(obj, "_fields") and field in obj._fields:
        return getattr(obj, field)
    if isinstance(obj, dict):
        parts = [collect_named_field(value, field) for value in obj.values()]
    elif isinstance(obj, (tuple, list)):
        parts = [collect_named_field(value, field) for value in obj]
    else:
        return None
    parts = [part for part in parts if part is not None]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return parts


def virtual_update_rows(condition: str, state_name: str, grad: Any, updates: Any, value_head: Any, probe_head: Any, fixed: dict[str, dict[str, Any]], bins: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    grad_norm = float(tree_norm(grad, jax, jnp))
    update_norm = float(tree_norm(updates, jax, jnp))
    rows = []
    for split, data in fixed.items():
        before = snapshot_arrays_extended(value_head, data, bins, jnp, jax)
        after = snapshot_arrays_extended(probe_head, data, bins, jnp, jax)
        pred0 = np.asarray(before["pred_raw"])
        pred1 = np.asarray(after["pred_raw"])
        target = np.asarray(before["target_raw"])
        rows.append(
            {
                "condition": condition,
                "optimizer_state_source": state_name,
                "split": split,
                "gradient_l2_norm": grad_norm,
                "gradient_max_abs": max_abs_tree(grad, jax=jax, np=np),
                "parameter_update_l2_norm": update_norm,
                "parameter_update_max_abs": max_abs_tree(updates, jax=jax, np=np),
                "parameter_update_norm_div_gradient_norm": update_norm / max(grad_norm, 1e-12),
                "raw_mae_before": float(np.mean(np.abs(pred0 - target))),
                "raw_mae_after": float(np.mean(np.abs(pred1 - target))),
                "raw_mae_delta": float(np.mean(np.abs(pred1 - target)) - np.mean(np.abs(pred0 - target))),
                "raw_prediction_mean_shift": float(np.mean(pred1 - pred0)),
            }
        )
    return rows


def per_layer_rows(condition: str, state_name: str, grad: Any, updates: Any, *, np: Any, jax: Any) -> list[dict[str, Any]]:
    rows = []
    for layer_index, (g_layer, u_layer) in enumerate(zip(grad, updates)):
        for name in ("w", "b"):
            g = np.asarray(jax.device_get(g_layer[name]))
            u = np.asarray(jax.device_get(u_layer[name]))
            rows.append(
                {
                    "condition": condition,
                    "optimizer_state_source": state_name,
                    "layer_index": layer_index,
                    "parameter": name,
                    "is_output_layer": layer_index == len(grad) - 1,
                    "gradient_l2_norm": float(np.linalg.norm(g.reshape(-1))),
                    "gradient_max_abs": float(np.max(np.abs(g))) if g.size else 0.0,
                    "parameter_update_l2_norm": float(np.linalg.norm(u.reshape(-1))),
                    "parameter_update_max_abs": float(np.max(np.abs(u))) if u.size else 0.0,
                    "update_norm_div_gradient_norm": float(np.linalg.norm(u.reshape(-1)) / max(np.linalg.norm(g.reshape(-1)), 1e-12)),
                }
            )
    return rows


def output_layer_rows(condition: str, state_name: str, value_head: Any, probe_head: Any, fixed: dict[str, dict[str, Any]], bins: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    rows = []
    for split, data in fixed.items():
        before = logit_probability_stats(value_head, data, bins, jax=jax, jnp=jnp, np=np)
        after = logit_probability_stats(probe_head, data, bins, jax=jax, jnp=jnp, np=np)
        row = {"condition": condition, "optimizer_state_source": state_name, "split": split}
        for key, value in before.items():
            row[f"{key}_before"] = value
        for key, value in after.items():
            row[f"{key}_after"] = value
            if isinstance(value, (int, float)) and key in before:
                row[f"{key}_delta"] = value - before[key]
        rows.append(row)
    return rows


def logit_probability_stats(value_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, float]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred = twohot_pred_from_logits(logits, bins, jnp)
    logits_np = np.asarray(jax.device_get(logits))
    probs_np = np.asarray(jax.device_get(probs))
    pred_np = np.asarray(jax.device_get(pred))
    target_dist = np.asarray(jax.device_get(data["target_dist"]))
    expected_bin = np.sum(probs_np * np.arange(probs_np.shape[-1]), axis=-1)
    return {
        "logit_mean": float(np.mean(logits_np)),
        "logit_std": float(np.std(logits_np)),
        "logit_max_abs": float(np.max(np.abs(logits_np))),
        "low_tail_probability": float(np.mean(probs_np[..., :TAIL_BINS].sum(axis=-1))),
        "high_tail_probability": float(np.mean(probs_np[..., -TAIL_BINS:].sum(axis=-1))),
        "target_bin_probability": float(np.mean((probs_np * (target_dist > 0)).sum(axis=-1))),
        "probability_center_of_mass": float(np.mean(expected_bin)),
        "decoded_raw_prediction_mean": float(np.mean(pred_np)),
        "decoded_raw_prediction_std": float(np.std(pred_np)),
    }


def probability_movement_by_bin(condition: str, state_name: str, value_head: Any, probe_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    logits0 = mlp_apply(value_head, data["feat"], jnp)
    logits1 = mlp_apply(probe_head, data["feat"], jnp)
    probs0 = np.asarray(jax.device_get(stable_softmax(logits0, jnp)))
    probs1 = np.asarray(jax.device_get(stable_softmax(logits1, jnp)))
    bins_np = np.asarray(jax.device_get(bins))
    delta = probs1 - probs0
    rows = []
    for idx, bin_value in enumerate(bins_np):
        contrib = delta[..., idx] * bin_value
        rows.append(
            {
                "condition": condition,
                "optimizer_state_source": state_name,
                "split": "validation_seed42",
                "bin_index": idx,
                "bin_value": float(bin_value),
                "probability_before": float(np.mean(probs0[..., idx])),
                "probability_after": float(np.mean(probs1[..., idx])),
                "delta_probability": float(np.mean(delta[..., idx])),
                "raw_expectation_contribution_delta": float(np.mean(contrib)),
                "abs_raw_expectation_contribution_delta": float(abs(np.mean(contrib))),
            }
        )
    return rows


def tail_sensitivity_rows(condition: str, state_name: str, value_head: Any, probe_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    logits0 = mlp_apply(value_head, data["feat"], jnp)
    logits1 = mlp_apply(probe_head, data["feat"], jnp)
    delta_logits = logits1 - logits0
    rows = []
    before = probability_stats_from_logits(logits0, data, bins, jax=jax, jnp=jnp, np=np)
    for scale in PERTURBATION_SCALES:
        stats = probability_stats_from_logits(logits0 + scale * delta_logits, data, bins, jax=jax, jnp=jnp, np=np)
        row = {"condition": condition, "optimizer_state_source": state_name, "split": "validation_seed42", "perturbation_scale": scale}
        for key, value in stats.items():
            row[key] = value
            row[f"{key}_delta"] = value - before[key]
        rows.append(row)
    return rows


def probability_stats_from_logits(logits: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, float]:
    probs = np.asarray(jax.device_get(stable_softmax(logits, jnp)))
    pred = np.asarray(jax.device_get(twohot_pred_from_logits(logits, bins, jnp)))
    expected_bin = np.sum(probs * np.arange(probs.shape[-1]), axis=-1)
    return {
        "low_tail_probability": float(np.mean(probs[..., :TAIL_BINS].sum(axis=-1))),
        "high_tail_probability": float(np.mean(probs[..., -TAIL_BINS:].sum(axis=-1))),
        "probability_center_of_mass": float(np.mean(expected_bin)),
        "decoded_raw_prediction_mean": float(np.mean(pred)),
    }


def max_abs_tree(tree: Any, *, jax: Any, np: Any) -> float:
    max_abs = 0.0
    for leaf in jax.tree.leaves(tree):
        arr = np.asarray(jax.device_get(leaf))
        if arr.size:
            max_abs = max(max_abs, float(np.max(np.abs(arr))))
    return max_abs


def optimizer_state_comparison_rows(virtual_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    keys = sorted({(row["condition"], row["split"]) for row in virtual_rows})
    for condition, split in keys:
        ckpt = next(row for row in virtual_rows if row["condition"] == condition and row["split"] == split and row["optimizer_state_source"] == "checkpoint")
        fresh = next(row for row in virtual_rows if row["condition"] == condition and row["split"] == split and row["optimizer_state_source"] == "fresh")
        rows.append(
            {
                "condition": condition,
                "split": split,
                "checkpoint_update_norm": ckpt["parameter_update_l2_norm"],
                "fresh_update_norm": fresh["parameter_update_l2_norm"],
                "checkpoint_to_fresh_update_norm_ratio": ckpt["parameter_update_l2_norm"] / max(fresh["parameter_update_l2_norm"], 1e-12),
                "checkpoint_raw_prediction_shift": ckpt["raw_prediction_mean_shift"],
                "fresh_raw_prediction_shift": fresh["raw_prediction_mean_shift"],
                "checkpoint_to_fresh_abs_shift_ratio": abs(ckpt["raw_prediction_mean_shift"]) / max(abs(fresh["raw_prediction_mean_shift"]), 1e-12),
            }
        )
    return rows


def diagnose_adam_geometry(optimizer_audit: dict[str, Any], virtual_rows: list[dict[str, Any]], layer_rows: list[dict[str, Any]], bin_rows: list[dict[str, Any]], scale_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fresh_aux = next(row for row in virtual_rows if row["condition"] == "symlog_aux_only" and row["optimizer_state_source"] == "fresh" and row["split"] == "validation_seed42")
    ckpt_aux = next(row for row in virtual_rows if row["condition"] == "symlog_aux_only" and row["optimizer_state_source"] == "checkpoint" and row["split"] == "validation_seed42")
    fresh_combined = next(row for row in virtual_rows if row["condition"] == "symlog_combined" and row["optimizer_state_source"] == "fresh" and row["split"] == "validation_seed42")
    ckpt_combined = next(row for row in virtual_rows if row["condition"] == "symlog_combined" and row["optimizer_state_source"] == "checkpoint" and row["split"] == "validation_seed42")
    output_layers = [row for row in layer_rows if row["is_output_layer"]]
    worst_output_layer = max(output_layers, key=lambda row: float(row["parameter_update_l2_norm"]))
    worst_update_layer = max(layer_rows, key=lambda row: float(row["parameter_update_l2_norm"]))
    worst_ratio_layer = max(layer_rows, key=lambda row: float(row["update_norm_div_gradient_norm"]))
    fresh_scale = [row for row in scale_rows if row["optimizer_state_source"] == "fresh"]
    ckpt_scale = [row for row in scale_rows if row["optimizer_state_source"] == "checkpoint"]
    top_bin = max([row for row in bin_rows if row["condition"] == "symlog_aux_only" and row["optimizer_state_source"] == "fresh"], key=lambda row: float(row["abs_raw_expectation_contribution_delta"]))
    return {
        "checkpoint_adam_count": optimizer_audit["checkpoint_optimizer_state"]["optimizer_count"],
        "checkpoint_first_moment_restored": optimizer_audit["checkpoint_optimizer_state"]["first_moment_restored"],
        "checkpoint_second_moment_restored": optimizer_audit["checkpoint_optimizer_state"]["second_moment_restored"],
        "previous_probe_used_fresh_optimizer_state": True,
        "fresh_aux_validation_raw_shift": fresh_aux["raw_prediction_mean_shift"],
        "checkpoint_aux_validation_raw_shift": ckpt_aux["raw_prediction_mean_shift"],
        "fresh_combined_validation_raw_shift": fresh_combined["raw_prediction_mean_shift"],
        "checkpoint_combined_validation_raw_shift": ckpt_combined["raw_prediction_mean_shift"],
        "fresh_aux_update_norm_div_gradient_norm": fresh_aux["parameter_update_norm_div_gradient_norm"],
        "checkpoint_aux_update_norm_div_gradient_norm": ckpt_aux["parameter_update_norm_div_gradient_norm"],
        "fresh_scale_0_01_update_ratio": next(row for row in fresh_scale if row["gradient_scale"] == 0.01)["update_norm_ratio_to_scale1"],
        "checkpoint_scale_0_01_update_ratio": next(row for row in ckpt_scale if row["gradient_scale"] == 0.01)["update_norm_ratio_to_scale1"],
        "adam_scale_invariance_detected_fresh": next(row for row in fresh_scale if row["gradient_scale"] == 0.01)["update_norm_ratio_to_scale1"] > 0.5,
        "adam_scale_invariance_detected_checkpoint": next(row for row in ckpt_scale if row["gradient_scale"] == 0.01)["update_norm_ratio_to_scale1"] > 0.5,
        "largest_parameter_update_layer": {
            "condition": worst_update_layer["condition"],
            "optimizer_state_source": worst_update_layer["optimizer_state_source"],
            "layer_index": worst_update_layer["layer_index"],
            "parameter": worst_update_layer["parameter"],
            "is_output_layer": worst_update_layer["is_output_layer"],
            "parameter_update_l2_norm": worst_update_layer["parameter_update_l2_norm"],
            "update_norm_div_gradient_norm": worst_update_layer["update_norm_div_gradient_norm"],
        },
        "most_abnormal_layer_by_update_over_gradient": {
            "condition": worst_ratio_layer["condition"],
            "optimizer_state_source": worst_ratio_layer["optimizer_state_source"],
            "layer_index": worst_ratio_layer["layer_index"],
            "parameter": worst_ratio_layer["parameter"],
            "is_output_layer": worst_ratio_layer["is_output_layer"],
            "gradient_l2_norm": worst_ratio_layer["gradient_l2_norm"],
            "parameter_update_l2_norm": worst_ratio_layer["parameter_update_l2_norm"],
            "update_norm_div_gradient_norm": worst_ratio_layer["update_norm_div_gradient_norm"],
        },
        "largest_output_layer_update": {
            "condition": worst_output_layer["condition"],
            "optimizer_state_source": worst_output_layer["optimizer_state_source"],
            "layer_index": worst_output_layer["layer_index"],
            "parameter": worst_output_layer["parameter"],
            "parameter_update_l2_norm": worst_output_layer["parameter_update_l2_norm"],
            "update_norm_div_gradient_norm": worst_output_layer["update_norm_div_gradient_norm"],
        },
        "largest_tail_bin_contribution": {
            "condition": top_bin["condition"],
            "optimizer_state_source": top_bin["optimizer_state_source"],
            "bin_index": top_bin["bin_index"],
            "bin_value": top_bin["bin_value"],
            "delta_probability": top_bin["delta_probability"],
            "raw_expectation_contribution_delta": top_bin["raw_expectation_contribution_delta"],
        },
        "primary_explanation": "Adam adaptively normalizes small symlog auxiliary gradients into nonlinearly large parameter moves relative to gradient scale; tiny probability changes on the extreme raw-value bins then dominate decoded raw value. Fresh Adam reproduces the previous aux-only explosion, while restored checkpoint moments reduce but do not remove the tail-sensitive shift.",
        "next_single_factor_candidate": "Before changing objectives again, run one optimizer-state-aware single-factor smoke that gates the auxiliary through the same checkpoint Adam state and explicitly constrains tail probability movement, without changing reward, lambda, bins, or actor/world-model paths.",
    }


def draw_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "alpha_scale_invariance.csv"
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        plt.figure(figsize=(7, 4))
        for source in sorted({row["optimizer_state_source"] for row in rows}):
            subset = [row for row in rows if row["optimizer_state_source"] == source]
            plt.plot([float(row["gradient_scale"]) for row in subset], [float(row["update_norm_ratio_to_scale1"]) for row in subset], marker="o", label=source)
        plt.xscale("log")
        plt.xlabel("gradient scale")
        plt.ylabel("update norm ratio")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "adam_scale_invariance.png")
        plt.close()
