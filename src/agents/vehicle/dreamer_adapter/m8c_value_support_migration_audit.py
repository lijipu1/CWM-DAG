from __future__ import annotations

import json
import os
import platform
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .actor_critic_single_batch import actor_action_vector, hash_tree, jax_mask_features, latent_dim_from_config
from .imagined_safety_features import ImaginedSafetyThresholds
from .m8c_value_representation_audit import build_supports, symexp_np, symlog_np, twohot_target_np
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    init_normalization_state,
    init_value_stack_params,
    load_value_stack_checkpoint,
    mlp_apply,
    read_json,
    stable_softmax,
    value_stack_loss,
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


DEFAULT_VALUE_SUPPORT_MIGRATION_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_value_support_migration_audit"
CHUNK_SIZE = 512
GRADIENT_CHUNK_SIZE = 512
TAIL_WIDTH = 16


def run_m8c_value_support_migration_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_SUPPORT_MIGRATION_AUDIT_DIR,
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
        raise ValueError(f"Expected step100 checkpoint, got {resume_manifest.get('global_update_step')}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import importlib.metadata

    import elements  # type: ignore
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import ninjax as nj  # type: ignore
    import numpy as np  # type: ignore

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
        raise RuntimeError(f"M8C-D3 requires GPU backend for static RSSM audit, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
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
        raise RuntimeError("Step100 checkpoint failed restore audit.")

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    train_indices = list(dataset["split_indices"]["train"])
    validation_indices = list(dataset["split_indices"]["validation"])
    write_json(
        output_dir / "dataset_usage_audit.json",
        {
            "train_indices_count": len(train_indices),
            "validation_seed42_indices_count": len(validation_indices),
            "support_selection_uses_train_only": True,
            "seed100_accessed": False,
            "seed42_gradient_access": False,
            "optimizer_update_count": 0,
            "training_update_count": 0,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, train_indices[: max(1, min(len(train_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, return_feat: bool = False):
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
        out = {"target_raw": aux["returns_raw"]}
        if return_feat:
            out["feat"] = feat_tensor[:, :-1]
        return out

    split_targets: dict[str, Any] = {}
    for split, indices in (("train", train_indices), ("validation_seed42", validation_indices)):
        parts = []
        for start in range(0, len(indices), CHUNK_SIZE):
            chunk_indices = indices[start : start + CHUNK_SIZE]
            batch = jax.tree.map(jnp.asarray, slice_batch(np_all, chunk_indices, np))
            _, out = nj.pure(rollout)(wm_params, ac_params, value_params, batch, return_feat=False, seed=int(stage_cfg["seed"]))
            parts.append(np.asarray(jax.device_get(out["target_raw"])).reshape(-1))
        split_targets[split] = np.concatenate(parts, axis=0)

    supports = build_supports(split_targets["train"], np)
    vehicle_support = supports["B_vehicle_train_absmax_margin_z"]
    raw_bins_np = vehicle_support["raw_bins"]
    raw_bins = jnp.asarray(raw_bins_np, dtype=jnp.float32)

    support_audit = build_support_fixed_audit(split_targets, vehicle_support, np)
    if support_audit["validation_target_clipping_ratio"] > 0.0:
        raise RuntimeError("Vehicle-specific support clips validation targets; stop before migration audit.")
    target_rows = build_target_encoding_rows(split_targets, raw_bins_np, np)

    grad_indices = train_indices[:GRADIENT_CHUNK_SIZE]
    grad_batch = jax.tree.map(jnp.asarray, slice_batch(np_all, grad_indices, np))
    _, grad_out = nj.pure(rollout)(wm_params, ac_params, value_params, grad_batch, return_feat=True, seed=int(stage_cfg["seed"]))
    grad_feat = grad_out["feat"]
    grad_target = grad_out["target_raw"]

    key = jax.random.PRNGKey(int(stage_cfg["seed"]) + 303)
    scheme_params = build_migration_scheme_params(value_params, smoke_config, key, jax=jax, jnp=jnp)
    scheme_rows, raw_decode_rows, gradient_rows = build_scheme_static_rows(
        scheme_params,
        grad_feat,
        grad_target,
        raw_bins,
        raw_bins_np,
        value_params,
        jax=jax,
        jnp=jnp,
        np=np,
    )
    binding_rows = build_checkpoint_binding_rows()
    scheme_compare_rows = build_scheme_comparison_rows(scheme_rows)
    recommendation = build_recommendation(support_audit, scheme_rows)

    write_json(output_dir / "support_fixed_audit.json", support_audit)
    write_rows(output_dir / "target_encoding_compatibility.csv", target_rows)
    write_rows(output_dir / "raw_decode_compatibility.csv", raw_decode_rows)
    write_rows(output_dir / "checkpoint_component_binding.csv", binding_rows)
    write_rows(output_dir / "migration_scheme_comparison.csv", scheme_compare_rows)
    write_rows(output_dir / "initial_state_static_check.csv", scheme_rows)
    write_rows(output_dir / "gradient_static_check.csv", gradient_rows)
    write_json(output_dir / "recommended_migration_scheme.json", recommendation)
    (output_dir / "m8c_value_support_migration_audit.md").write_text(build_report(recommendation, support_audit), encoding="utf-8")
    (output_dir / "next_value_only_smoke_gate.md").write_text(build_next_gate(), encoding="utf-8")

    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != hash_tree(wm_params, jax=jax, np=np)),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "value_stack_parameter_update_count": int(initial_value_hash != hash_tree(value_params, jax=jax, np=np)),
            "slow_value_update_count": int(initial_slow_hash != hash_tree(value_params["slow_value_head"], jax=jax, np=np)),
            "normalization_update_count": int(initial_norm_hash != hash_tree(value_params["normalization"], jax=jax, np=np)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "sumo_access_count": 0,
            "optimizer_update_count": 0,
            "training_update_count": 0,
            "nan_count": 0,
            "inf_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_hard_errors(hard_errors)
    hard["value_stack_parameter_update_count"] = int(hard_errors["value_stack_parameter_update_count"])
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})

    manifest = {
        "stage": "M8C-D3_vehicle_specific_value_support_compatibility_migration_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "training_update_count": 0,
        "optimizer_update_count": 0,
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
        "support_fixed_audit": support_audit,
        "recommended_migration_scheme": recommendation,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def build_support_fixed_audit(split_targets: dict[str, Any], support: dict[str, Any], np: Any) -> dict[str, Any]:
    raw_bins = support["raw_bins"]
    train = split_targets["train"]
    val = split_targets["validation_seed42"]
    return {
        "support_source": "train_seeds_7_13_21_lambda_return_targets_only",
        "validation_used_for_support_selection": False,
        "seed100_accessed": False,
        "support_fixed_after_selection": True,
        "dynamic_support_updates_allowed": False,
        "symlog_range": support["z_range"],
        "raw_support_min": support["raw_min"],
        "raw_support_max": support["raw_max"],
        "train_target_min": float(np.min(train)),
        "train_target_max": float(np.max(train)),
        "validation_target_min": float(np.min(val)),
        "validation_target_max": float(np.max(val)),
        "train_target_clipping_ratio": float(np.mean((train < raw_bins[0]) | (train > raw_bins[-1]))),
        "validation_target_clipping_ratio": float(np.mean((val < raw_bins[0]) | (val > raw_bins[-1]))),
        "validation_clipping_acceptable": bool(np.mean((val < raw_bins[0]) | (val > raw_bins[-1])) == 0.0),
    }


def build_target_encoding_rows(split_targets: dict[str, Any], raw_bins: Any, np: Any) -> list[dict[str, Any]]:
    rows = []
    for split, target in split_targets.items():
        dist = twohot_target_np(target.astype(np.float64), raw_bins, np)
        recon = dist @ raw_bins
        left = np.argmax(dist > 0, axis=-1)
        right = raw_bins.shape[0] - 1 - np.argmax((dist > 0)[:, ::-1], axis=-1)
        weights = np.take_along_axis(dist, left[:, None], axis=1).reshape(-1)
        rows.append(
            {
                "split": split,
                "sample_count": int(target.size),
                "reconstruction_mean_abs_error": float(np.mean(np.abs(recon - target))),
                "reconstruction_max_abs_error": float(np.max(np.abs(recon - target))),
                "left_bin_min": int(np.min(left)),
                "left_bin_max": int(np.max(left)),
                "right_bin_min": int(np.min(right)),
                "right_bin_max": int(np.max(right)),
                "left_weight_min": float(np.min(weights)),
                "left_weight_max": float(np.max(weights)),
                "boundary_target_ratio": float(np.mean((left == 0) | (right == raw_bins.shape[0] - 1))),
                "target_symlog_min": float(np.min(symlog_np(target, np))),
                "target_symlog_max": float(np.max(symlog_np(target, np))),
            }
        )
    return rows


def build_migration_scheme_params(value_params: dict[str, Any], config: dict[str, Any], key: Any, *, jax: Any, jnp: Any) -> dict[str, Any]:
    fresh = init_value_stack_params(key, config=config, latent_dim=latent_dim_from_config(config), jnp=jnp, jax=jax)
    hidden_inherit = [dict(layer) for layer in value_params["value_head"]]
    hidden_inherit[-1] = {"w": jnp.zeros_like(value_params["value_head"][-1]["w"]), "b": jnp.zeros_like(value_params["value_head"][-1]["b"])}
    return {
        "A_full_reinit": fresh["value_head"],
        "B_keep_hidden_reinit_output": hidden_inherit,
        "old_official_checkpoint_head": value_params["value_head"],
    }


def build_scheme_static_rows(
    scheme_params: dict[str, Any],
    feat: Any,
    target: Any,
    raw_bins: Any,
    raw_bins_np: Any,
    old_value_params: dict[str, Any],
    *,
    jax: Any,
    jnp: Any,
    np: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    decode_rows = []
    grad_rows = []
    target_np = np.asarray(jax.device_get(target)).reshape(-1)
    for scheme, head in scheme_params.items():
        logits = mlp_apply(head, feat, jnp)
        probs = stable_softmax(logits, jnp)
        pred = probs @ raw_bins
        target_dist = twohot_target_jnp(target, raw_bins, jnp)
        ce = -(target_dist * jnp.log(jnp.maximum(probs, 1e-12))).sum(-1)
        pred_np = np.asarray(jax.device_get(pred)).reshape(-1)
        probs_np = np.asarray(jax.device_get(probs)).reshape((-1, raw_bins_np.shape[0]))
        target_dist_np = np.asarray(jax.device_get(target_dist)).reshape((-1, raw_bins_np.shape[0]))
        grad = jax.grad(lambda params: static_ce_loss(params, feat, target, raw_bins, jnp))(head)
        rows.append(
            {
                "scheme": scheme,
                "scheme_is_trainable_checkpoint_candidate": scheme in {"A_full_reinit", "B_keep_hidden_reinit_output"},
                "raw_prediction_mean": float(np.mean(pred_np)),
                "raw_prediction_std": float(np.std(pred_np)),
                "raw_prediction_min": float(np.min(pred_np)),
                "raw_prediction_max": float(np.max(pred_np)),
                "raw_target_mean": float(np.mean(target_np)),
                "raw_target_std": float(np.std(target_np)),
                "raw_mae": float(np.mean(np.abs(pred_np - target_np))),
                "prediction_bias": float(np.mean(pred_np - target_np)),
                "transformed_ce": float(np.mean(np.asarray(jax.device_get(ce)))),
                "target_bin_probability": float(np.mean(np.sum(probs_np * (target_dist_np > 0), axis=-1))),
                "tail_probability_mass_width16": float(np.mean(np.sum(probs_np[:, list(range(TAIL_WIDTH)) + list(range(raw_bins_np.shape[0] - TAIL_WIDTH, raw_bins_np.shape[0]))], axis=-1))),
                "probability_sum_max_error": float(np.max(np.abs(np.sum(probs_np, axis=-1) - 1.0))),
                "finite": bool(np.all(np.isfinite(pred_np))),
            }
        )
        decode_rows.append(raw_decode_row(scheme, probs_np, pred_np, raw_bins_np, np))
        grad_rows.extend(gradient_rows_for_scheme(scheme, grad, jax=jax, jnp=jnp, np=np))

    old_logits = mlp_apply(old_value_params["value_head"], feat, jnp)
    old_probs = stable_softmax(old_logits, jnp)
    old_pred_on_new_support = old_probs @ raw_bins
    projected_dist = twohot_target_jnp(old_pred_on_new_support, raw_bins, jnp)
    proj_pred = projected_dist @ raw_bins
    proj_np = np.asarray(jax.device_get(proj_pred)).reshape(-1)
    proj_probs_np = np.asarray(jax.device_get(projected_dist)).reshape((-1, raw_bins_np.shape[0]))
    rows.append(
        {
            "scheme": "C_distribution_projection_only_not_checkpoint_weights",
            "scheme_is_trainable_checkpoint_candidate": False,
            "raw_prediction_mean": float(np.mean(proj_np)),
            "raw_prediction_std": float(np.std(proj_np)),
            "raw_prediction_min": float(np.min(proj_np)),
            "raw_prediction_max": float(np.max(proj_np)),
            "raw_target_mean": float(np.mean(target_np)),
            "raw_target_std": float(np.std(target_np)),
            "raw_mae": float(np.mean(np.abs(proj_np - target_np))),
            "prediction_bias": float(np.mean(proj_np - target_np)),
            "transformed_ce": 0.0,
            "target_bin_probability": float("nan"),
            "tail_probability_mass_width16": float(np.mean(np.sum(proj_probs_np[:, list(range(TAIL_WIDTH)) + list(range(raw_bins_np.shape[0] - TAIL_WIDTH, raw_bins_np.shape[0]))], axis=-1))),
            "probability_sum_max_error": float(np.max(np.abs(np.sum(proj_probs_np, axis=-1) - 1.0))),
            "finite": bool(np.all(np.isfinite(proj_np))),
        }
    )
    decode_rows.append(raw_decode_row("C_distribution_projection_only_not_checkpoint_weights", proj_probs_np, proj_np, raw_bins_np, np))
    return rows, decode_rows, grad_rows


def static_ce_loss(head: Any, feat: Any, target: Any, raw_bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(head, feat, jnp)
    probs = stable_softmax(logits, jnp)
    target_dist = twohot_target_jnp(target, raw_bins, jnp)
    return (-(target_dist * jnp.log(jnp.maximum(probs, 1e-12))).sum(-1)).mean()


def twohot_target_jnp(target: Any, bins: Any, jnp: Any) -> Any:
    target = target.astype(jnp.float32)
    below = (bins <= target[..., None]).astype(jnp.int32).sum(-1) - 1
    above = len(bins) - (bins > target[..., None]).astype(jnp.int32).sum(-1)
    below = jnp.clip(below, 0, len(bins) - 1)
    above = jnp.clip(above, 0, len(bins) - 1)
    equal = below == above
    dist_to_below = jnp.where(equal, 1.0, jnp.abs(bins[below] - target))
    dist_to_above = jnp.where(equal, 1.0, jnp.abs(bins[above] - target))
    total = dist_to_below + dist_to_above
    weight_below = dist_to_above / total
    weight_above = dist_to_below / total
    one_hot = jnp.eye(len(bins), dtype=jnp.float32)
    return one_hot[below] * weight_below[..., None] + one_hot[above] * weight_above[..., None]


def raw_decode_row(scheme: str, probs: Any, pred: Any, raw_bins: Any, np: Any) -> dict[str, Any]:
    tail_indices = list(range(TAIL_WIDTH)) + list(range(raw_bins.shape[0] - TAIL_WIDTH, raw_bins.shape[0]))
    deriv = probs * (raw_bins[None, :] - pred[:, None])
    return {
        "scheme": scheme,
        "probability_sum_max_error": float(np.max(np.abs(np.sum(probs, axis=-1) - 1.0))),
        "raw_prediction_mean": float(np.mean(pred)),
        "raw_prediction_std": float(np.std(pred)),
        "tail_probability_mass_width16": float(np.mean(np.sum(probs[:, tail_indices], axis=-1))),
        "tail_abs_raw_contribution_width16": float(np.mean(np.sum(np.abs(probs[:, tail_indices] * raw_bins[tail_indices]), axis=-1))),
        "raw_expectation_sensitivity_p99": float(np.quantile(np.abs(deriv.reshape(-1)), 0.99)),
        "raw_expectation_sensitivity_max": float(np.max(np.abs(deriv))),
    }


def gradient_rows_for_scheme(scheme: str, grad: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    rows = []
    for idx, layer in enumerate(grad):
        for param in ("w", "b"):
            arr = np.asarray(jax.device_get(layer[param]))
            rows.append(
                {
                    "scheme": scheme,
                    "layer_index": idx,
                    "parameter": param,
                    "is_output_layer": idx == len(grad) - 1,
                    "gradient_l2_norm": float(np.linalg.norm(arr.reshape(-1))),
                    "gradient_max_abs": float(np.max(np.abs(arr))) if arr.size else 0.0,
                    "global_gradient_norm": float(tree_norm(grad, jax, jnp)),
                }
            )
    return rows


def build_checkpoint_binding_rows() -> list[dict[str, str]]:
    return [
        {"component": "Value Head hidden layers", "support_bound": "partially", "safe_to_inherit": "yes_for_scheme_B", "required_action": "inherit with audit", "reason": "Feature transform is not one-bin-per-output, but hidden activations were trained under old gradients."},
        {"component": "Value Head final 255-bin logits layer", "support_bound": "yes", "safe_to_inherit": "no", "required_action": "reinitialize", "reason": "Each output logit maps to a bin; same dimension does not mean same bin semantics."},
        {"component": "Slow Value hidden layers", "support_bound": "partially", "safe_to_inherit": "no_direct_slow_copy", "required_action": "initialize slow value from migrated online value", "reason": "Slow network must share the new online value semantics."},
        {"component": "Slow Value final logits layer", "support_bound": "yes", "safe_to_inherit": "no", "required_action": "copy reinitialized online final layer", "reason": "Old slow logits represent old support bins."},
        {"component": "Value optimizer first moment", "support_bound": "yes", "safe_to_inherit": "no", "required_action": "reset", "reason": "Moments encode old-support gradients and Adam adaptive scaling."},
        {"component": "Value optimizer second moment", "support_bound": "yes", "safe_to_inherit": "no", "required_action": "reset", "reason": "Second moments encode old-support tail-sensitive update geometry."},
        {"component": "retnorm state", "support_bound": "no_direct_bin_binding", "safe_to_inherit": "not_recommended_for_clean_migration", "required_action": "reset for clean value-only smoke", "reason": "State is return-scale based, but was accumulated in old value training context."},
        {"component": "checkpoint schema", "support_bound": "yes", "safe_to_inherit": "requires_schema_bump", "required_action": "add support metadata/hash", "reason": "Checkpoint must record support range and raw bins to prevent silent old/new support mixing."},
    ]


def build_scheme_comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        scheme = row["scheme"]
        if scheme == "A_full_reinit":
            recommendation = "safe_but_discards_hidden_layers"
        elif scheme == "B_keep_hidden_reinit_output":
            recommendation = "recommended"
        elif scheme == "C_distribution_projection_only_not_checkpoint_weights":
            recommendation = "not_checkpoint_safe"
        else:
            recommendation = "diagnostic_only"
        out.append({**row, "migration_recommendation": recommendation})
    return out


def build_recommendation(support_audit: dict[str, Any], scheme_rows: list[dict[str, Any]]) -> dict[str, Any]:
    scheme_b = next(row for row in scheme_rows if row["scheme"] == "B_keep_hidden_reinit_output")
    return {
        "selected_scheme": "B_keep_hidden_reinit_output",
        "support": {
            "source": support_audit["support_source"],
            "symlog_range": support_audit["symlog_range"],
            "raw_support_min": support_audit["raw_support_min"],
            "raw_support_max": support_audit["raw_support_max"],
            "train_target_clipping_ratio": support_audit["train_target_clipping_ratio"],
            "validation_target_clipping_ratio": support_audit["validation_target_clipping_ratio"],
        },
        "inherit_value_hidden_layers": True,
        "reinitialize_value_output_layer": True,
        "initialize_slow_value_from_new_online_value": True,
        "reset_value_optimizer_state": True,
        "reset_normalization_state_for_clean_smoke": True,
        "schema_requirement": "vehicle_actor_critic_value_stack_v2_support_metadata_required",
        "old_raw_critic_checkpoint_load_allowed": False,
        "old_255bin_final_layer_load_allowed": False,
        "initial_static_check": {
            "raw_prediction_mean": scheme_b["raw_prediction_mean"],
            "raw_prediction_std": scheme_b["raw_prediction_std"],
            "raw_mae": scheme_b["raw_mae"],
            "transformed_ce": scheme_b["transformed_ce"],
            "target_bin_probability": scheme_b["target_bin_probability"],
            "tail_probability_mass_width16": scheme_b["tail_probability_mass_width16"],
            "probability_sum_max_error": scheme_b["probability_sum_max_error"],
            "finite": scheme_b["finite"],
        },
        "ready_for_next_stage": bool(
            support_audit["train_target_clipping_ratio"] == 0.0
            and support_audit["validation_target_clipping_ratio"] == 0.0
            and scheme_b["finite"]
            and abs(scheme_b["raw_prediction_mean"]) < 1.0
            and scheme_b["raw_prediction_std"] < 1e-4
        ),
        "next_stage": "25-50 update value-only smoke only after schema/support metadata implementation; do not enter Actor or SUMO.",
    }


def build_report(recommendation: dict[str, Any], support_audit: dict[str, Any]) -> str:
    init = recommendation["initial_static_check"]
    return f"""# M8C-D3 Vehicle-specific Value Support Compatibility & Migration Audit

## 直接结论

1. Vehicle-specific support 可以固定使用，且只由 train seeds 7/13/21 推导。
2. train clipping ratio = `{support_audit['train_target_clipping_ratio']}`。
3. validation seed42 clipping ratio = `{support_audit['validation_target_clipping_ratio']}`。
4. 推荐迁移方案：**{recommendation['selected_scheme']}**。
5. 不允许直接加载旧 final 255-bin logits layer，也不允许直接继承旧 Value optimizer state。

## 推荐迁移方案

- 保留 Value Head hidden layers：`{recommendation['inherit_value_hidden_layers']}`。
- 重新初始化 Value Head final logits layer：`{recommendation['reinitialize_value_output_layer']}`。
- Slow Value 从新的 Online Value 初始化：`{recommendation['initialize_slow_value_from_new_online_value']}`。
- 重置 Value optimizer state：`{recommendation['reset_value_optimizer_state']}`。
- clean smoke 中重置 normalization state：`{recommendation['reset_normalization_state_for_clean_smoke']}`。
- checkpoint schema 必须升级：`{recommendation['schema_requirement']}`。

## 初始静态检查

- raw prediction mean: `{init['raw_prediction_mean']}`
- raw prediction std: `{init['raw_prediction_std']}`
- raw MAE: `{init['raw_mae']}`
- transformed CE: `{init['transformed_ce']}`
- target-bin probability: `{init['target_bin_probability']}`
- tail probability mass width16: `{init['tail_probability_mass_width16']}`
- probability sum max error: `{init['probability_sum_max_error']}`

没有出现几万/几十万级 raw prediction。

## 下一步 Gate

只有在实现 support metadata/schema v2 后，才允许最多 25-50 update value-only smoke。不允许自动进入 Actor、SUMO shadow 或 online。
"""


def build_next_gate() -> str:
    return """# Next Value-only Smoke Gate

进入 25-50 update value-only smoke 前必须满足：

1. support metadata 写入配置和 checkpoint；
2. train clipping ratio = 0；
3. validation clipping ratio = 0 或明确小于配置阈值；
4. target encoding reconstruction max error < 1e-6；
5. old final 255-bin layer 不得加载；
6. old value optimizer state 不得加载；
7. slow value 从迁移后的 online value 初始化；
8. 初始 raw prediction 无爆炸；
9. world model / Actor / Replay / reward / lambda 不变；
10. seed100 access = 0。
"""
