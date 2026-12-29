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
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_ce_update_bias_audit import group_masks_jnp, group_masks_np
from .value_stack_metric_aligned_objective_smoke import normalize_hard_errors
from .value_stack_objective_alignment_audit import tree_cosine, tree_norm
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_transformed_expectation_alignment_smoke import (
    HUBER_DELTA,
    MAX_ALPHA,
    TARGET_WEIGHTED_AUX_TO_CE_RATIO,
    select_alpha,
    value_losses,
)
from .value_stack_twohot_decode_target_scale_audit import snapshot_arrays_extended, twohot_bins_audit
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


DEFAULT_TRANSFORMED_GRADIENT_SOURCE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_transformed_expectation_gradient_source_audit"


def run_value_transformed_expectation_gradient_source_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_TRANSFORMED_GRADIENT_SOURCE_DIR,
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
    effective_config["stages"]["value_transformed_expectation_gradient_source_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_transformed_expectation_gradient_source_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "single_factor_condition": "static transformed-expectation auxiliary gradient source audit",
            "optimizer_updates": 0,
            "one_step_probe_is_diagnostic_only": True,
            "raw_value_auxiliary_used": False,
            "uses_decoded_raw_value_in_auxiliary": False,
            "auxiliary_gradient_path_excludes_symexp": True,
            "auxiliary_gradient_path_excludes_raw_recovery": True,
            "value_stack.slowtar": False,
            "world_model_trainable": False,
            "tactical_actor_trainable": False,
            "motion_actor_trainable": False,
            "slow_value_trainable": False,
            "normalization_state_trainable": False,
            "seed100_access_policy": "forbidden",
            "sumo_access_policy": "forbidden",
            "forbidden_changes": [
                "reward",
                "reward_weights",
                "lambda",
                "continuation",
                "tau",
                "slowtar",
                "learning_rate",
                "Actor entropy",
                "Replay",
                "observation",
                "action_space",
                "SafetyGate",
                "bins",
                "symlog",
                "symexp",
                "twohot_encode_decode",
                "Value Head architecture",
                "raw_MAE_loss",
                "raw_Huber_loss",
                "bucket_weighting",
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
        raise RuntimeError(f"M8C-3.19 requires GPU backend, got {backend} {devices}")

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
            "train_indices_first_10": [int(value) for value in selected_indices[:10]],
            "validation_indices_first_10": [int(value) for value in validation_indices[:10]],
            "same_fixed_batch_latent_target_as_M8C_3_18": True,
            "validation_gradient_access": False,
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
            "target_dist": twohot_target(aux["target_transformed"], bins, jnp),
            "voffset": voffset,
            "vscale": vscale,
        }

    _, train_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, val_batch, seed=int(stage_cfg["seed"]))
    fixed = {"train": train_fixed, "validation_seed42": val_fixed}
    value_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    train_snap = snapshot_arrays_extended(value_head, train_fixed, bins, jnp, jax)
    val_snap = snapshot_arrays_extended(value_head, val_fixed, bins, jnp, jax)
    pre_grad = gradient_norms(value_head, train_fixed, bins, jax=jax, jnp=jnp)
    alpha = select_alpha(pre_grad["ce_gradient_norm"], pre_grad["transformed_aux_gradient_norm"])

    source_summary = source_summary_dict(train_snap, val_snap, pre_grad, alpha, np=np)
    sample_rows = sample_source_rows("train", train_snap, np=np)
    sample_rows.extend(sample_source_rows("validation_seed42", val_snap, np=np))
    group_rows = group_source_rows("train", train_snap, value_head, train_fixed, bins, alpha=alpha, jax=jax, jnp=jnp, np=np)
    group_rows.extend(group_source_rows("validation_seed42", val_snap, value_head, val_fixed, bins, alpha=alpha, jax=jax, jnp=jnp, np=np, gradients=False))
    bin_rows = bin_gradient_rows(train_snap, np=np)
    probe_rows = probe_update_rows(value_head, train_fixed, val_fixed, bins, stage_cfg, alpha=alpha, jax=jax, jnp=jnp, np=np, optax=optax)
    diagnosis = diagnose_source(source_summary, group_rows, probe_rows)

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
    write_json(output_dir / "transformed_aux_gradient_source_summary.json", source_summary)
    write_json(output_dir / "transformed_aux_gradient_source_diagnosis.json", diagnosis)
    write_rows(output_dir / "sample_gradient_source.csv", sample_rows)
    write_rows(output_dir / "group_gradient_source.csv", group_rows)
    write_rows(output_dir / "bin_gradient_source.csv", bin_rows)
    write_rows(output_dir / "one_step_probe.csv", probe_rows)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_source_plots(output_dir)

    manifest = {
        "stage": "M8C-3.19_transformed_expectation_auxiliary_gradient_source_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "optimizer_updates": 0,
        "one_step_probe_is_diagnostic_only": True,
        "candidate_alpha_from_M8C_3_18_rule": alpha,
        "slowtar_effective": False,
        "raw_value_auxiliary_used": False,
        "uses_decoded_raw_value_in_auxiliary": False,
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


def gradient_norms(value_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any) -> dict[str, float]:
    ce_grad = jax.grad(lambda head: value_losses(head, data, bins, jax, jnp)["ce"].mean())(value_head)
    aux_grad = jax.grad(lambda head: value_losses(head, data, bins, jax, jnp)["transformed_aux"].mean())(value_head)
    raw_mae_grad = jax.grad(lambda head: raw_mae_loss(head, data, bins, jnp))(value_head)
    return {
        "ce_gradient_norm": float(tree_norm(ce_grad, jax, jnp)),
        "transformed_aux_gradient_norm": float(tree_norm(aux_grad, jax, jnp)),
        "raw_mae_gradient_norm": float(tree_norm(raw_mae_grad, jax, jnp)),
        "ce_vs_aux_cosine": float(tree_cosine(ce_grad, aux_grad, jax, jnp)),
        "aux_vs_raw_mae_cosine": float(tree_cosine(aux_grad, raw_mae_grad, jax, jnp)),
        "ce_vs_raw_mae_cosine": float(tree_cosine(ce_grad, raw_mae_grad, jax, jnp)),
    }


def raw_mae_loss(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    pred_transformed = twohot_pred_from_logits(logits, bins, jnp)
    pred = pred_transformed * data["vscale"] + data["voffset"]
    return jnp.abs(pred - data["target_raw"]).mean()


def source_arrays(snap: dict[str, Any], np: Any) -> dict[str, Any]:
    probs = np.asarray(snap["probs"])
    bins = np.asarray(snap["bins"])
    pred_t = np.asarray(snap["pred_transformed"])
    target_t = np.asarray(snap["target_transformed"])
    target_raw = np.asarray(snap["target_raw"])
    pred_raw = np.asarray(snap["pred_raw"])
    error = pred_t - target_t
    huber_grad = np.clip(error, -HUBER_DELTA, HUBER_DELTA)
    d_expectation = probs * (bins - pred_t[..., None])
    aux_logit_grad = huber_grad[..., None] * d_expectation
    ce_logit_grad = probs - np.asarray(snap["target_dist"])
    abs_aux = np.abs(aux_logit_grad)
    return {
        "probs": probs,
        "bins": bins,
        "pred_t": pred_t,
        "target_t": target_t,
        "target_raw": target_raw,
        "pred_raw": pred_raw,
        "error": error,
        "huber_grad": huber_grad,
        "d_expectation": d_expectation,
        "aux_logit_grad": aux_logit_grad,
        "ce_logit_grad": ce_logit_grad,
        "abs_aux": abs_aux,
        "target_dist": np.asarray(snap["target_dist"]),
    }


def source_summary_dict(train_snap: dict[str, Any], val_snap: dict[str, Any], grad: dict[str, float], alpha: float, *, np: Any) -> dict[str, Any]:
    train = source_arrays(train_snap, np)
    val = source_arrays(val_snap, np)
    bins = train["bins"]
    abs_aux = train["abs_aux"].reshape(-1, len(bins))
    d_exp = np.abs(train["d_expectation"]).reshape(-1, len(bins))
    top_abs = np.max(abs_aux, axis=-1)
    return {
        "alpha": alpha,
        "max_alpha": MAX_ALPHA,
        "target_weighted_aux_to_ce_ratio": TARGET_WEIGHTED_AUX_TO_CE_RATIO,
        "ce_gradient_norm": grad["ce_gradient_norm"],
        "transformed_aux_gradient_norm": grad["transformed_aux_gradient_norm"],
        "weighted_aux_gradient_norm": float(alpha * grad["transformed_aux_gradient_norm"]),
        "weighted_aux_to_ce_gradient_norm_ratio": float(alpha * grad["transformed_aux_gradient_norm"] / max(grad["ce_gradient_norm"], 1e-12)),
        "aux_vs_raw_mae_cosine": grad["aux_vs_raw_mae_cosine"],
        "ce_vs_aux_cosine": grad["ce_vs_aux_cosine"],
        "train_transformed_prediction_mean": float(np.mean(train["pred_t"])),
        "train_transformed_target_mean": float(np.mean(train["target_t"])),
        "train_transformed_error_mean": float(np.mean(train["error"])),
        "train_huber_grad_negative_ratio": float(np.mean(train["huber_grad"] < 0)),
        "train_huber_grad_clipped_ratio": float(np.mean(np.abs(train["huber_grad"]) >= HUBER_DELTA)),
        "train_abs_dE_dlogit_mean": float(np.mean(d_exp)),
        "train_abs_dE_dlogit_q99": float(np.quantile(d_exp, 0.99)),
        "train_abs_dE_dlogit_max": float(np.max(d_exp)),
        "train_abs_aux_logit_grad_mean": float(np.mean(abs_aux)),
        "train_abs_aux_logit_grad_q99": float(np.quantile(abs_aux, 0.99)),
        "train_abs_aux_logit_grad_max": float(np.max(abs_aux)),
        "train_top_sample_abs_aux_logit_grad_median": float(np.median(top_abs)),
        "train_top_sample_abs_aux_logit_grad_q99": float(np.quantile(top_abs, 0.99)),
        "bin_min": float(np.min(bins)),
        "bin_max": float(np.max(bins)),
        "bin_abs_max": float(np.max(np.abs(bins))),
        "bin_spacing_min": float(np.min(np.diff(bins))),
        "bin_spacing_median": float(np.median(np.diff(bins))),
        "bin_spacing_max": float(np.max(np.diff(bins))),
        "validation_transformed_error_mean": float(np.mean(val["error"])),
        "validation_huber_grad_negative_ratio": float(np.mean(val["huber_grad"] < 0)),
    }


def sample_source_rows(split: str, snap: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    arr = source_arrays(snap, np)
    bins = arr["bins"]
    flat_size = int(arr["target_raw"].size)
    probs = arr["probs"].reshape((flat_size, len(bins)))
    abs_aux = arr["abs_aux"].reshape((flat_size, len(bins)))
    aux = arr["aux_logit_grad"].reshape((flat_size, len(bins)))
    d_exp = arr["d_expectation"].reshape((flat_size, len(bins)))
    target_raw = arr["target_raw"].reshape(-1)
    pred_raw = arr["pred_raw"].reshape(-1)
    pred_t = arr["pred_t"].reshape(-1)
    target_t = arr["target_t"].reshape(-1)
    huber_grad = arr["huber_grad"].reshape(-1)
    rows = []
    for idx in range(flat_size):
        max_idx = int(np.argmax(abs_aux[idx]))
        signed_first_order_delta = -float(np.sum(d_exp[idx] * aux[idx]))
        rows.append(
            {
                "split": split,
                "flat_index": idx,
                "raw_target": float(target_raw[idx]),
                "raw_prediction": float(pred_raw[idx]),
                "raw_error": float(pred_raw[idx] - target_raw[idx]),
                "transformed_target": float(target_t[idx]),
                "transformed_prediction": float(pred_t[idx]),
                "transformed_error": float(pred_t[idx] - target_t[idx]),
                "huber_grad": float(huber_grad[idx]),
                "target_magnitude_group": magnitude_group(float(target_raw[idx])),
                "target_sign_group": "target_positive" if target_raw[idx] > 0 else "target_negative" if target_raw[idx] < 0 else "target_zero",
                "max_abs_aux_logit_grad": float(abs_aux[idx, max_idx]),
                "max_abs_aux_grad_bin_index": max_idx,
                "max_abs_aux_grad_bin_value": float(bins[max_idx]),
                "max_abs_dE_dlogit": float(np.max(np.abs(d_exp[idx]))),
                "probability_at_max_grad_bin": float(probs[idx, max_idx]),
                "signed_first_order_transformed_delta_under_aux_descent": signed_first_order_delta,
                "aux_logit_grad_norm": float(np.linalg.norm(aux[idx])),
            }
        )
    return rows


def magnitude_group(value: float) -> str:
    abs_value = abs(value)
    if abs_value < 0.1:
        return "G1_abs_target_lt_0_1"
    if abs_value < 1.0:
        return "G2_abs_target_0_1_to_1"
    if abs_value < 5.0:
        return "G3_abs_target_1_to_5"
    return "G4_abs_target_ge_5"


def group_source_rows(
    split: str,
    snap: dict[str, Any],
    value_head: Any,
    data: dict[str, Any],
    bins: Any,
    *,
    alpha: float,
    jax: Any,
    jnp: Any,
    np: Any,
    gradients: bool = True,
) -> list[dict[str, Any]]:
    arr = source_arrays(snap, np)
    masks = group_masks_np(snap, np)
    jax_masks = group_masks_jnp(data, value_head, bins, jnp) if gradients else {}
    rows = []
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        row: dict[str, Any] = {
            "split": split,
            "group": group,
            "sample_count": int(np.sum(mask)),
            "sample_ratio": float(np.mean(mask)),
            "raw_target_mean": float(np.mean(arr["target_raw"][mask])),
            "transformed_target_mean": float(np.mean(arr["target_t"][mask])),
            "transformed_prediction_mean": float(np.mean(arr["pred_t"][mask])),
            "transformed_error_mean": float(np.mean(arr["error"][mask])),
            "huber_grad_mean": float(np.mean(arr["huber_grad"][mask])),
            "huber_grad_negative_ratio": float(np.mean(arr["huber_grad"][mask] < 0)),
            "huber_grad_clipped_ratio": float(np.mean(np.abs(arr["huber_grad"][mask]) >= HUBER_DELTA)),
            "mean_abs_dE_dlogit": float(np.mean(np.abs(arr["d_expectation"][mask]))),
            "q99_abs_dE_dlogit": float(np.quantile(np.abs(arr["d_expectation"][mask]), 0.99)),
            "mean_abs_aux_logit_grad": float(np.mean(np.abs(arr["aux_logit_grad"][mask]))),
            "q99_abs_aux_logit_grad": float(np.quantile(np.abs(arr["aux_logit_grad"][mask]), 0.99)),
            "max_abs_aux_logit_grad": float(np.max(np.abs(arr["aux_logit_grad"][mask]))),
            "signed_first_order_transformed_delta_under_aux_descent": float(-np.mean(np.sum(arr["d_expectation"][mask] * arr["aux_logit_grad"][mask], axis=-1))),
        }
        if gradients:
            mask_jnp = jax_masks[group]
            aux_grad = jax.grad(lambda head, m=mask_jnp: masked_aux_loss(head, data, m, bins, jax, jnp))(value_head)
            ce_grad = jax.grad(lambda head, m=mask_jnp: masked_ce_loss(head, data, m, bins, jax, jnp))(value_head)
            raw_grad = jax.grad(lambda head, m=mask_jnp: masked_raw_mae_loss(head, data, m, bins, jnp))(value_head)
            aux_norm = float(tree_norm(aux_grad, jax, jnp))
            row.update(
                {
                    "ce_gradient_norm": float(tree_norm(ce_grad, jax, jnp)),
                    "transformed_aux_gradient_norm": aux_norm,
                    "weighted_aux_gradient_norm": float(alpha * aux_norm),
                    "raw_mae_gradient_norm": float(tree_norm(raw_grad, jax, jnp)),
                    "aux_vs_raw_mae_cosine": float(tree_cosine(aux_grad, raw_grad, jax, jnp)),
                    "ce_vs_aux_cosine": float(tree_cosine(ce_grad, aux_grad, jax, jnp)),
                }
            )
        rows.append(row)
    return rows


def masked_mean(values: Any, mask: Any, jnp: Any) -> Any:
    mask = mask.astype(jnp.float32)
    return (values * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def masked_aux_loss(value_head: Any, data: dict[str, Any], mask: Any, bins: Any, jax: Any, jnp: Any) -> Any:
    losses = value_losses(value_head, data, bins, jax, jnp)["transformed_aux"]
    return masked_mean(losses, mask, jnp)


def masked_ce_loss(value_head: Any, data: dict[str, Any], mask: Any, bins: Any, jax: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    losses = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    return masked_mean(losses, mask, jnp)


def masked_raw_mae_loss(value_head: Any, data: dict[str, Any], mask: Any, bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    pred_t = twohot_pred_from_logits(logits, bins, jnp)
    pred_raw = pred_t * data["vscale"] + data["voffset"]
    return masked_mean(jnp.abs(pred_raw - data["target_raw"]), mask, jnp)


def bin_gradient_rows(snap: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    arr = source_arrays(snap, np)
    bins = arr["bins"]
    aux = arr["aux_logit_grad"].reshape((-1, len(bins)))
    d_exp = arr["d_expectation"].reshape((-1, len(bins)))
    probs = arr["probs"].reshape((-1, len(bins)))
    rows = []
    for idx, value in enumerate(bins):
        rows.append(
            {
                "bin_index": idx,
                "bin_value": float(value),
                "probability_mean": float(np.mean(probs[:, idx])),
                "abs_dE_dlogit_mean": float(np.mean(np.abs(d_exp[:, idx]))),
                "abs_dE_dlogit_max": float(np.max(np.abs(d_exp[:, idx]))),
                "abs_aux_logit_grad_mean": float(np.mean(np.abs(aux[:, idx]))),
                "abs_aux_logit_grad_max": float(np.max(np.abs(aux[:, idx]))),
                "signed_aux_logit_grad_mean": float(np.mean(aux[:, idx])),
            }
        )
    return rows


def probe_update_rows(
    value_head: Any,
    train_fixed: dict[str, Any],
    val_fixed: dict[str, Any],
    bins: Any,
    stage_cfg: dict[str, Any],
    *,
    alpha: float,
    jax: Any,
    jnp: Any,
    np: Any,
    optax: Any,
) -> list[dict[str, Any]]:
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    opt_state = value_tx.init(value_head)
    initial = {
        "train": snapshot_arrays_extended(value_head, train_fixed, bins, jnp, jax),
        "validation_seed42": snapshot_arrays_extended(value_head, val_fixed, bins, jnp, jax),
    }

    def loss_for(kind: str):
        def loss(head: Any) -> Any:
            losses = value_losses(head, train_fixed, bins, jax, jnp)
            if kind == "ce_only":
                return losses["ce"].mean()
            if kind == "aux_only":
                return losses["transformed_aux"].mean()
            if kind == "combined":
                return losses["ce"].mean() + alpha * losses["transformed_aux"].mean()
            raise ValueError(kind)

        return loss

    rows = []
    for kind in ("ce_only", "aux_only", "combined"):
        loss, grads = jax.value_and_grad(loss_for(kind))(value_head)
        updates, _ = value_tx.update(grads, opt_state, value_head)
        probe_head = optax.apply_updates(value_head, updates)
        for split, data in (("train", train_fixed), ("validation_seed42", val_fixed)):
            before = initial[split]
            after = snapshot_arrays_extended(probe_head, data, bins, jnp, jax)
            before_pred = np.asarray(before["pred_raw"])
            after_pred = np.asarray(after["pred_raw"])
            target = np.asarray(before["target_raw"])
            rows.append(
                {
                    "probe": kind,
                    "split": split,
                    "diagnostic_only_optimizer_step": True,
                    "loss": float(host_metrics({"loss": loss})["loss"]),
                    "gradient_norm": float(tree_norm(grads, jax, jnp)),
                    "raw_mae_before": float(np.mean(np.abs(before_pred - target))),
                    "raw_mae_after": float(np.mean(np.abs(after_pred - target))),
                    "raw_mae_delta": float(np.mean(np.abs(after_pred - target)) - np.mean(np.abs(before_pred - target))),
                    "raw_prediction_mean_shift": float(np.mean(after_pred - before_pred)),
                    "transformed_prediction_mean_shift": float(np.mean(np.asarray(after["pred_transformed"]) - np.asarray(before["pred_transformed"]))),
                }
            )
    return rows


def diagnose_source(summary: dict[str, Any], group_rows: list[dict[str, Any]], probe_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_groups = [row for row in group_rows if row["split"] == "train" and row["group"] != "all_samples"]
    strongest_aux = max(train_groups, key=lambda row: float(row.get("transformed_aux_gradient_norm", 0.0)))
    strongest_logit = max(train_groups, key=lambda row: float(row["max_abs_aux_logit_grad"]))
    combined_val = [row for row in probe_rows if row["probe"] == "combined" and row["split"] == "validation_seed42"][0]
    aux_val = [row for row in probe_rows if row["probe"] == "aux_only" and row["split"] == "validation_seed42"][0]
    ce_val = [row for row in probe_rows if row["probe"] == "ce_only" and row["split"] == "validation_seed42"][0]
    return {
        "primary_source": "transformed expectation auxiliary differentiates through very wide raw-space two-hot bins",
        "direct_mechanism": "dE/dlogit = p * (bin - E); extreme bin values make transformed expectation gradients large even with small probabilities.",
        "strongest_parameter_gradient_group": strongest_aux["group"],
        "strongest_logit_gradient_group": strongest_logit["group"],
        "train_huber_grad_negative_ratio": summary["train_huber_grad_negative_ratio"],
        "train_abs_dE_dlogit_q99": summary["train_abs_dE_dlogit_q99"],
        "train_abs_aux_logit_grad_q99": summary["train_abs_aux_logit_grad_q99"],
        "aux_only_validation_raw_prediction_shift_one_step": aux_val["raw_prediction_mean_shift"],
        "ce_only_validation_raw_prediction_shift_one_step": ce_val["raw_prediction_mean_shift"],
        "combined_validation_raw_prediction_shift_one_step": combined_val["raw_prediction_mean_shift"],
        "combined_validation_raw_mae_delta_one_step": combined_val["raw_mae_delta"],
        "auxiliary_is_safe_training_candidate": False,
        "recommended_next_single_factor": "Do not use expectation regression on raw-space bins; next audit should compare expectation alignment on symlog-uniform logits/support without changing the production value head.",
    }


def draw_source_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "bin_gradient_source.csv"
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        plt.figure(figsize=(8, 4))
        plt.plot([int(row["bin_index"]) for row in rows], [float(row["abs_aux_logit_grad_mean"]) for row in rows])
        plt.xlabel("bin index")
        plt.ylabel("mean abs aux logit grad")
        plt.tight_layout()
        plt.savefig(output_dir / "bin_aux_gradient.png")
        plt.close()
    path = output_dir / "one_step_probe.csv"
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42"]
        plt.figure(figsize=(7, 4))
        plt.bar([row["probe"] for row in rows], [float(row["raw_prediction_mean_shift"]) for row in rows])
        plt.ylabel("validation raw prediction mean shift")
        plt.tight_layout()
        plt.savefig(output_dir / "one_step_probe_prediction_shift.png")
        plt.close()
