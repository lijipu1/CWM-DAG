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

from .actor_critic_single_batch import (
    actor_action_vector,
    hash_tree,
    jax_mask_features,
    select_actor_critic_windows,
    tree_stats,
)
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
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_objective_alignment_audit import FIXED_TARGET_UPDATES, SNAPSHOT_UPDATES, np_group_masks
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_twohot_objective_audit import twohot_bins_audit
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


DEFAULT_DECODE_SCALE_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_twohot_decode_target_scale_audit"
TOP_K = 5
SENSITIVITY_EPSILON = 1e-3
GROUP_ORDER = (
    "G1_abs_target_lt_0_1",
    "G2_abs_target_0_1_to_1",
    "G3_abs_target_1_to_5",
    "G4_abs_target_ge_5",
    "target_positive",
    "target_negative",
)


def run_value_stack_twohot_decode_target_scale_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_DECODE_SCALE_AUDIT_DIR,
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
    effective_config["stages"]["value_stack_twohot_decode_target_scale_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_twohot_decode_target_scale_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "single_factor_condition": "two-hot raw decode and target scale audit only",
            "value_stack.slowtar": False,
            "weighting": "disabled",
            "raw_mae_formal_training_loss_added": False,
            "forbidden_changes": [
                "reward",
                "lambda",
                "tau",
                "learning_rate",
                "continuation",
                "Actor",
                "World Model",
                "bins",
                "symlog_symexp",
                "twohot_encode_decode",
                "weighting",
                "raw_MAE_training_loss",
            ],
            "seed100_access_policy": "forbidden",
            "seed42_gradient_access_policy": "forbidden",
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
        raise RuntimeError(f"M8C-3.15 requires GPU backend, got {backend} {devices}")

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
            "same_selection_as_M8C_3_13_and_M8C_3_14": True,
            "same_replay_batch_latent_lambda_target_distribution_as_M8C_3_13": True,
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
        _loss, metrics, aux = value_stack_loss(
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
            "metrics": metrics,
        }

    _, train_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, val_batch, seed=int(stage_cfg["seed"]))
    fixed = {"train": train_fixed, "validation_seed42": val_fixed}

    initial_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    current_head = jax.tree.map(lambda x: x.copy(), initial_head)
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    opt_state = value_tx.init(current_head)

    rows: dict[str, list[dict[str, Any]]] = {
        "validation_static_samples": [],
        "group_stats": [],
        "sensitivity": [],
        "bin_mapping": bin_mapping_rows(jax.device_get(bins), np=np),
        "replay": [],
        "sample_movement": [],
        "outcome_summary": [],
        "case_studies": [],
    }

    train0 = snapshot_arrays_extended(initial_head, train_fixed, bins, jnp, jax)
    val0 = snapshot_arrays_extended(initial_head, val_fixed, bins, jnp, jax)
    initial_snapshots = {"train": train0, "validation_seed42": val0}
    sensitivity_rows = decode_sensitivity_rows("validation_seed42", val0, epsilon=SENSITIVITY_EPSILON, np=np)
    rows["sensitivity"].extend(sensitivity_rows)
    local_sensitivity = local_sensitivity_by_sample(sensitivity_rows)
    rows["validation_static_samples"].extend(static_sample_rows("validation_seed42", val0, local_sensitivity, np=np))
    rows["group_stats"].extend(decode_group_statistics("train", train0, {}, np=np))
    rows["group_stats"].extend(decode_group_statistics("validation_seed42", val0, local_sensitivity, np=np))

    def fixed_loss(value_head: Any, data: dict[str, Any]):
        logits = mlp_apply(value_head, data["feat"], jnp)
        return twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp).mean()

    @jax.jit
    def fixed_update(value_head: Any, opt_state: Any):
        loss, grads = jax.value_and_grad(lambda head: fixed_loss(head, train_fixed))(value_head)
        updates, new_state = value_tx.update(grads, opt_state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    nonfinite_count = 0
    final_snapshots: dict[str, dict[str, Any]] = {}
    for update in range(FIXED_TARGET_UPDATES + 1):
        if update in SNAPSHOT_UPDATES:
            update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
            for split, data in fixed.items():
                snap = snapshot_arrays_extended(current_head, data, bins, jnp, jax)
                rows["replay"].append(replay_summary_row(update, split, snap, initial_snapshots[split], update_norm, np=np))
                rows["sample_movement"].extend(sample_movement_rows(update, split, snap, initial_snapshots[split], np=np))
                if update == FIXED_TARGET_UPDATES:
                    final_snapshots[split] = snap
        if update < FIXED_TARGET_UPDATES:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            metrics = host_metrics(step_metrics)
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                nonfinite_count += 1
                raise RuntimeError(f"Non-finite M8C-3.15 fixed target metric at update {update + 1}: {metrics}")

    for split in ("train", "validation_seed42"):
        rows["outcome_summary"].extend(outcome_summary_rows(split, initial_snapshots[split], final_snapshots[split], np=np))
    rows["case_studies"].extend(case_study_rows("validation_seed42", initial_snapshots["validation_seed42"], final_snapshots["validation_seed42"], local_sensitivity, np=np))

    final_value = {**value_params, "value_head": current_head}
    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != hash_tree(wm_params, jax=jax, np=np)),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "slow_value_update_count": int(initial_slow_hash != hash_tree(final_value["slow_value_head"], jax=jax, np=np)),
            "normalization_update_count": int(initial_norm_hash != hash_tree(final_value["normalization"], jax=jax, np=np)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": nonfinite_count,
            "cpu_fallback_count": cpu_fallback,
            "sumo_access_count": 0,
            "hard_error_count": 0,
        }
    )
    hard = normalize_decode_scale_hard_errors(hard_errors)
    diagnosis = diagnose_decode_scale(rows, hard, initial_snapshots, final_snapshots, np=np)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "validation_static_sample_decode_audit.csv", rows["validation_static_samples"])
    write_rows(output_dir / "decode_group_statistics.csv", rows["group_stats"])
    write_rows(output_dir / "decode_sensitivity_audit.csv", rows["sensitivity"])
    write_rows(output_dir / "bin_mapping.csv", rows["bin_mapping"])
    write_rows(output_dir / "fixed_target_decode_replay.csv", rows["replay"])
    write_rows(output_dir / "sample_update_decode_movement.csv", rows["sample_movement"])
    write_rows(output_dir / "ce_raw_outcome_summary.csv", rows["outcome_summary"])
    write_rows(output_dir / "decode_case_studies.csv", rows["case_studies"])
    write_json(output_dir / "twohot_decode_target_scale_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_decode_scale_plots(output_dir)

    manifest = {
        "stage": "M8C-3.15_twohot_raw_decode_target_scale_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "fixed_target_updates": FIXED_TARGET_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "single_factor_condition": "two-hot raw decode / target scale audit",
        "slowtar_effective": False,
        "weighting_enabled": False,
        "twohot_encode_decode_modified": False,
        "raw_mae_formal_training_loss_added": False,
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
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "seed42_gradient_accessed": False,
        "seed100_accessed": False,
        "sumo_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "diagnosis": diagnosis,
        "ready_for_longer_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def snapshot_arrays_extended(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any, jax: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred_transformed = twohot_pred_from_logits(logits, bins, jnp)
    pred_raw = pred_transformed * data["vscale"] + data["voffset"]
    target_dist = data["target_dist"]
    target_expected = (target_dist * bins).sum(-1)
    target_expected_raw = target_expected * data["vscale"] + data["voffset"]
    log_pred = logits - jax.scipy.special.logsumexp(logits, -1, keepdims=True)
    ce = -(target_dist * log_pred).sum(-1)
    target_bin_mask = target_dist > 0
    raw_error = pred_raw - data["target_raw"]
    return {
        "logits": jax.device_get(logits),
        "probs": jax.device_get(probs),
        "pred_transformed": jax.device_get(pred_transformed),
        "pred_raw": jax.device_get(pred_raw),
        "target_raw": jax.device_get(data["target_raw"]),
        "target_transformed": jax.device_get(data["target_transformed"]),
        "target_dist": jax.device_get(target_dist),
        "target_expected_raw": jax.device_get(target_expected_raw),
        "target_bin_probability": jax.device_get((probs * target_bin_mask).sum(-1)),
        "target_weighted_probability": jax.device_get((probs * target_dist).sum(-1)),
        "ce": jax.device_get(ce),
        "raw_error": jax.device_get(raw_error),
        "voffset": float(jax.device_get(data["voffset"])),
        "vscale": float(jax.device_get(data["vscale"])),
        "bins": jax.device_get(bins),
    }


def sample_group(target: float) -> str:
    abs_target = abs(target)
    if abs_target < 0.1:
        return "G1_abs_target_lt_0_1"
    if abs_target < 1.0:
        return "G2_abs_target_0_1_to_1"
    if abs_target < 5.0:
        return "G3_abs_target_1_to_5"
    return "G4_abs_target_ge_5"


def sign_group(target: float) -> str:
    if target > 0:
        return "target_positive"
    if target < 0:
        return "target_negative"
    return "target_zero"


def active_bin_info(target_dist_row: Any, bins: Any, np: Any) -> dict[str, Any]:
    active = np.flatnonzero(target_dist_row > 0)
    if active.size == 0:
        left = int(np.argmax(target_dist_row))
        right = left
    else:
        left = int(active[0])
        right = int(active[-1])
    left_weight = float(target_dist_row[left])
    right_weight = float(target_dist_row[right])
    return {
        "left": left,
        "right": right,
        "left_weight": left_weight,
        "right_weight": right_weight,
        "left_raw": float(bins[left]),
        "right_raw": float(bins[right]),
        "spacing": float(abs(bins[right] - bins[left])),
    }


def topk_info(probs_row: Any, bins: Any, np: Any, *, prefix: str) -> dict[str, Any]:
    order = np.argsort(probs_row)[::-1][:TOP_K]
    out: dict[str, Any] = {}
    for rank, index in enumerate(order, start=1):
        out[f"{prefix}{rank}_bin_index"] = int(index)
        out[f"{prefix}{rank}_probability"] = float(probs_row[index])
        out[f"{prefix}{rank}_bin_raw_value"] = float(bins[index])
    return out


def static_sample_rows(split: str, snap: dict[str, Any], local_sensitivity: dict[int, dict[str, float]], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(snap["target_raw"]).reshape(-1)
    target_transformed = np.asarray(snap["target_transformed"]).reshape(-1)
    target_dist = np.asarray(snap["target_dist"]).reshape((target.size, -1))
    probs = np.asarray(snap["probs"]).reshape((target.size, -1))
    pred_raw = np.asarray(snap["pred_raw"]).reshape(-1)
    pred_transformed = np.asarray(snap["pred_transformed"]).reshape(-1)
    ce = np.asarray(snap["ce"]).reshape(-1)
    bins = np.asarray(snap["bins"])
    shape = np.asarray(snap["target_raw"]).shape
    rows = []
    for flat_index, raw_target in enumerate(target):
        batch_index, time_index = np.unravel_index(flat_index, shape)
        active = active_bin_info(target_dist[flat_index], bins, np)
        raw_error = float(pred_raw[flat_index] - raw_target)
        row = {
            "split": split,
            "sample_id": f"{split}_{flat_index:04d}",
            "flat_index": flat_index,
            "batch_index": int(batch_index),
            "time_index": int(time_index),
            "group": sample_group(float(raw_target)),
            "sign_group": sign_group(float(raw_target)),
            "raw_target": float(raw_target),
            "symlog_target": float(np.sign(raw_target) * np.log1p(abs(raw_target))),
            "twohot_target_value": float(target_transformed[flat_index]),
            "target_left_bin_index": active["left"],
            "target_right_bin_index": active["right"],
            "left_bin_raw_value": active["left_raw"],
            "right_bin_raw_value": active["right_raw"],
            "target_left_weight": active["left_weight"],
            "target_right_weight": active["right_weight"],
            "active_bin_spacing_raw": active["spacing"],
            "decoded_transformed_expectation": float(pred_transformed[flat_index]),
            "decoded_raw_expectation": float(pred_raw[flat_index]),
            "raw_prediction_error": raw_error,
            "raw_abs_error": abs(raw_error),
            "prediction_bias": raw_error,
            "transformed_space_error": float(pred_transformed[flat_index] - target_transformed[flat_index]),
            "target_bin_probability_mass": float(np.sum(probs[flat_index] * (target_dist[flat_index] > 0))),
            "target_weighted_probability": float(np.sum(probs[flat_index] * target_dist[flat_index])),
            "transformed_ce": float(ce[flat_index]),
            "local_decode_sensitivity_abs_max": local_sensitivity.get(flat_index, {}).get("abs_max", ""),
            "local_target_bin_sensitivity_abs_mean": local_sensitivity.get(flat_index, {}).get("target_abs_mean", ""),
            "local_adjacent_sensitivity_abs_mean": local_sensitivity.get(flat_index, {}).get("adjacent_abs_mean", ""),
        }
        row.update(topk_info(probs[flat_index], bins, np, prefix="top"))
        rows.append(row)
    return rows


def decode_sensitivity_rows(split: str, snap: dict[str, Any], *, epsilon: float, np: Any) -> list[dict[str, Any]]:
    logits = np.asarray(snap["logits"]).reshape((-1, np.asarray(snap["logits"]).shape[-1]))
    probs = np.asarray(snap["probs"]).reshape(logits.shape)
    target = np.asarray(snap["target_raw"]).reshape(-1)
    target_dist = np.asarray(snap["target_dist"]).reshape(logits.shape)
    pred_transformed = np.asarray(snap["pred_transformed"]).reshape(-1)
    pred_raw = np.asarray(snap["pred_raw"]).reshape(-1)
    bins = np.asarray(snap["bins"])
    vscale = float(snap["vscale"])
    rows = []
    for flat_index in range(logits.shape[0]):
        active = active_bin_info(target_dist[flat_index], bins, np)
        candidates = [
            ("target_left", active["left"]),
            ("target_right", active["right"]),
            ("adjacent_lower_nontarget", max(active["left"] - 1, 0)),
            ("adjacent_upper_nontarget", min(active["right"] + 1, len(bins) - 1)),
        ]
        for probe_type, bin_index in candidates:
            plus_logits = logits[flat_index].copy()
            minus_logits = logits[flat_index].copy()
            plus_logits[bin_index] += epsilon
            minus_logits[bin_index] -= epsilon
            plus_probs = softmax_np(plus_logits, np)
            minus_probs = softmax_np(minus_logits, np)
            plus_transformed = twohot_pred_from_probs_np(plus_probs, bins, np)
            minus_transformed = twohot_pred_from_probs_np(minus_probs, bins, np)
            plus_raw = float(plus_transformed * vscale + snap["voffset"])
            minus_raw = float(minus_transformed * vscale + snap["voffset"])
            analytic = float(vscale * probs[flat_index, bin_index] * (bins[bin_index] - pred_transformed[flat_index]))
            central = (plus_raw - minus_raw) / (2.0 * epsilon)
            rows.append(
                {
                    "split": split,
                    "sample_id": f"{split}_{flat_index:04d}",
                    "flat_index": flat_index,
                    "group": sample_group(float(target[flat_index])),
                    "sign_group": sign_group(float(target[flat_index])),
                    "raw_target": float(target[flat_index]),
                    "probe_type": probe_type,
                    "bin_index": int(bin_index),
                    "bin_raw_value": float(bins[bin_index]),
                    "base_probability": float(probs[flat_index, bin_index]),
                    "base_decoded_raw": float(pred_raw[flat_index]),
                    "plus_decoded_raw": plus_raw,
                    "minus_decoded_raw": minus_raw,
                    "d_raw_d_logit_plus": (plus_raw - float(pred_raw[flat_index])) / epsilon,
                    "d_raw_d_logit_minus": (float(pred_raw[flat_index]) - minus_raw) / epsilon,
                    "d_raw_d_logit_central": central,
                    "d_raw_d_logit_analytic": analytic,
                    "finite_diff_analytic_abs_error": abs(central - analytic),
                    "abs_d_raw_d_logit_analytic": abs(analytic),
                }
            )
    return rows


def local_sensitivity_by_sample(rows: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for flat_index in sorted({int(row["flat_index"]) for row in rows}):
        subset = [row for row in rows if int(row["flat_index"]) == flat_index]
        target = [abs(float(row["d_raw_d_logit_analytic"])) for row in subset if str(row["probe_type"]).startswith("target_")]
        adjacent = [abs(float(row["d_raw_d_logit_analytic"])) for row in subset if "adjacent" in str(row["probe_type"])]
        all_values = target + adjacent
        out[flat_index] = {
            "abs_max": max(all_values) if all_values else 0.0,
            "target_abs_mean": sum(target) / len(target) if target else 0.0,
            "adjacent_abs_mean": sum(adjacent) / len(adjacent) if adjacent else 0.0,
        }
    return out


def decode_group_statistics(split: str, snap: dict[str, Any], local_sensitivity: dict[int, dict[str, float]], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(snap["target_raw"]).reshape(-1)
    pred = np.asarray(snap["pred_raw"]).reshape(-1)
    pred_transformed = np.asarray(snap["pred_transformed"]).reshape(-1)
    target_transformed = np.asarray(snap["target_transformed"]).reshape(-1)
    target_dist = np.asarray(snap["target_dist"]).reshape((target.size, -1))
    bins = np.asarray(snap["bins"])
    masks = np_group_masks(target)
    rows = []
    for group in GROUP_ORDER:
        mask = masks[group]
        if not np.any(mask):
            continue
        indices = np.flatnonzero(mask)
        spacing = []
        for index in indices:
            spacing.append(active_bin_info(target_dist[index], bins, np)["spacing"])
        local = [local_sensitivity[index]["abs_max"] for index in indices if index in local_sensitivity]
        target_local = [local_sensitivity[index]["target_abs_mean"] for index in indices if index in local_sensitivity]
        raw_err = pred[mask] - target[mask]
        transformed_err = pred_transformed[mask] - target_transformed[mask]
        rows.append(
            {
                "split": split,
                "group": group,
                "sample_count": int(np.sum(mask)),
                "sample_ratio": float(np.mean(mask)),
                "target_mean": float(np.mean(target[mask])),
                "target_std": float(np.std(target[mask])),
                "raw_prediction_mean": float(np.mean(pred[mask])),
                "raw_prediction_std": float(np.std(pred[mask])),
                "raw_bias": float(np.mean(raw_err)),
                "raw_mae": float(np.mean(np.abs(raw_err))),
                "transformed_space_error_mean": float(np.mean(transformed_err)),
                "transformed_space_abs_error": float(np.mean(np.abs(transformed_err))),
                "average_active_bin_spacing_raw": float(np.mean(spacing)),
                "local_decode_sensitivity_abs_max_mean": float(np.mean(local)) if local else "",
                "local_target_bin_sensitivity_abs_mean": float(np.mean(target_local)) if target_local else "",
            }
        )
    return rows


def replay_summary_row(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], update_norm: float, *, np: Any) -> dict[str, Any]:
    target = np.asarray(snap["target_raw"])
    pred = np.asarray(snap["pred_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    err = pred - target
    init_err = init_pred - target
    return {
        "update": update,
        "split": split,
        "transformed_ce": float(np.mean(snap["ce"])),
        "raw_mae": float(np.mean(np.abs(err))),
        "raw_mae_delta_from_update0": float(np.mean(np.abs(err)) - np.mean(np.abs(init_err))),
        "raw_prediction_mean": float(np.mean(pred)),
        "raw_prediction_std": float(np.std(pred)),
        "raw_prediction_delta_mean": float(np.mean(pred - init_pred)),
        "raw_prediction_bias": float(np.mean(err)),
        "target_bin_probability_mass": float(np.mean(snap["target_bin_probability"])),
        "target_bin_probability_mass_delta_from_update0": float(np.mean(snap["target_bin_probability"] - initial["target_bin_probability"])),
        "target_weighted_probability": float(np.mean(snap["target_weighted_probability"])),
        "decoded_raw_expectation_movement_abs_mean": float(np.mean(np.abs(pred - init_pred))),
        "value_head_update_norm": float(update_norm),
    }


def sample_movement_rows(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(snap["target_raw"]).reshape(-1)
    pred = np.asarray(snap["pred_raw"]).reshape(-1)
    init_pred = np.asarray(initial["pred_raw"]).reshape(-1)
    ce = np.asarray(snap["ce"]).reshape(-1)
    init_ce = np.asarray(initial["ce"]).reshape(-1)
    target_mass = np.asarray(snap["target_bin_probability"]).reshape(-1)
    init_target_mass = np.asarray(initial["target_bin_probability"]).reshape(-1)
    probs = np.asarray(snap["probs"]).reshape((target.size, -1))
    bins = np.asarray(snap["bins"])
    rows = []
    for index, raw_target in enumerate(target):
        raw_abs_error = abs(float(pred[index] - raw_target))
        init_raw_abs_error = abs(float(init_pred[index] - raw_target))
        direction = math.copysign(1.0, float(raw_target - init_pred[index])) if float(raw_target - init_pred[index]) != 0 else 0.0
        pred_delta = float(pred[index] - init_pred[index])
        row = {
            "update": update,
            "split": split,
            "sample_id": f"{split}_{index:04d}",
            "flat_index": index,
            "group": sample_group(float(raw_target)),
            "sign_group": sign_group(float(raw_target)),
            "raw_target": float(raw_target),
            "ce": float(ce[index]),
            "delta_CE_from_update0": float(ce[index] - init_ce[index]),
            "raw_abs_error": raw_abs_error,
            "delta_raw_error_from_update0": raw_abs_error - init_raw_abs_error,
            "raw_prediction": float(pred[index]),
            "delta_raw_prediction_from_update0": pred_delta,
            "prediction_moved_toward_target": bool(direction * pred_delta > 0),
            "target_bin_probability_mass": float(target_mass[index]),
            "target_bin_probability_mass_delta_from_update0": float(target_mass[index] - init_target_mass[index]),
        }
        row.update(topk_info(probs[index], bins, np, prefix="top"))
        rows.append(row)
    return rows


def outcome_summary_rows(split: str, initial: dict[str, Any], final: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(final["target_raw"]).reshape(-1)
    init_pred = np.asarray(initial["pred_raw"]).reshape(-1)
    pred = np.asarray(final["pred_raw"]).reshape(-1)
    init_ce = np.asarray(initial["ce"]).reshape(-1)
    ce = np.asarray(final["ce"]).reshape(-1)
    masks = np_group_masks(target)
    rows = []
    for group in ("all_samples", *GROUP_ORDER):
        mask = np.ones_like(target, dtype=bool) if group == "all_samples" else masks[group]
        if not np.any(mask):
            continue
        ce_improved = ce[mask] < init_ce[mask]
        raw_mae_delta = np.abs(pred[mask] - target[mask]) - np.abs(init_pred[mask] - target[mask])
        raw_worse = raw_mae_delta > 0
        raw_better = raw_mae_delta < 0
        pred_delta = pred[mask] - init_pred[mask]
        direction = np.sign(target[mask] - init_pred[mask])
        rows.append(
            {
                "split": split,
                "group": group,
                "sample_count": int(np.sum(mask)),
                "ce_improved_raw_mae_worse_count": int(np.sum(ce_improved & raw_worse)),
                "ce_improved_raw_mae_worse_ratio": float(np.mean(ce_improved & raw_worse)),
                "ce_improved_raw_mae_better_count": int(np.sum(ce_improved & raw_better)),
                "ce_improved_raw_mae_better_ratio": float(np.mean(ce_improved & raw_better)),
                "ce_improved_ratio": float(np.mean(ce_improved)),
                "raw_mae_worse_ratio": float(np.mean(raw_worse)),
                "raw_mae_better_ratio": float(np.mean(raw_better)),
                "mean_delta_ce": float(np.mean(ce[mask] - init_ce[mask])),
                "mean_delta_raw_abs_error": float(np.mean(raw_mae_delta)),
                "mean_delta_raw_prediction": float(np.mean(pred_delta)),
                "prediction_moved_toward_target_ratio": float(np.mean(direction * pred_delta > 0)),
            }
        )
    return rows


def case_study_rows(split: str, initial: dict[str, Any], final: dict[str, Any], local_sensitivity: dict[int, dict[str, float]], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(final["target_raw"]).reshape(-1)
    init_pred = np.asarray(initial["pred_raw"]).reshape(-1)
    pred = np.asarray(final["pred_raw"]).reshape(-1)
    init_ce = np.asarray(initial["ce"]).reshape(-1)
    ce = np.asarray(final["ce"]).reshape(-1)
    target_mass_delta = np.asarray(final["target_bin_probability"]).reshape(-1) - np.asarray(initial["target_bin_probability"]).reshape(-1)
    raw_delta = np.abs(pred - target) - np.abs(init_pred - target)
    ce_delta = ce - init_ce
    wrong = np.flatnonzero((ce_delta < 0) & (raw_delta > 0))
    near = [idx for idx in wrong if abs(float(target[idx])) < 0.1]
    order = sorted(wrong, key=lambda idx: float(raw_delta[idx]), reverse=True)[:8]
    near_order = sorted(near, key=lambda idx: float(raw_delta[idx]), reverse=True)[:8]
    rows = []
    seen = set()
    for label, indices in (("largest_CE_down_raw_MAE_up", order), ("near_zero_CE_down_raw_MAE_up", near_order)):
        for idx in indices:
            if (label, int(idx)) in seen:
                continue
            seen.add((label, int(idx)))
            rows.append(
                {
                    "case_type": label,
                    "split": split,
                    "sample_id": f"{split}_{int(idx):04d}",
                    "flat_index": int(idx),
                    "group": sample_group(float(target[idx])),
                    "sign_group": sign_group(float(target[idx])),
                    "raw_target": float(target[idx]),
                    "initial_raw_prediction": float(init_pred[idx]),
                    "final_raw_prediction": float(pred[idx]),
                    "delta_raw_prediction": float(pred[idx] - init_pred[idx]),
                    "initial_raw_abs_error": float(abs(init_pred[idx] - target[idx])),
                    "final_raw_abs_error": float(abs(pred[idx] - target[idx])),
                    "delta_raw_abs_error": float(raw_delta[idx]),
                    "delta_ce": float(ce_delta[idx]),
                    "target_bin_probability_delta": float(target_mass_delta[idx]),
                    "local_decode_sensitivity_abs_max": local_sensitivity.get(int(idx), {}).get("abs_max", ""),
                }
            )
    return rows


def bin_mapping_rows(bins: Any, *, np: Any) -> list[dict[str, Any]]:
    bins = np.asarray(bins)
    symlog_bins = np.sign(bins) * np.log1p(np.abs(bins))
    rows = []
    for index, raw in enumerate(bins):
        left_spacing = float(raw - bins[index - 1]) if index > 0 else ""
        right_spacing = float(bins[index + 1] - raw) if index + 1 < len(bins) else ""
        rows.append(
            {
                "bin_index": index,
                "bin_raw_value": float(raw),
                "bin_symlog_value": float(symlog_bins[index]),
                "left_spacing_raw": left_spacing,
                "right_spacing_raw": right_spacing,
                "min_neighbor_spacing_raw": min([value for value in (left_spacing, right_spacing) if value != ""]),
                "max_neighbor_spacing_raw": max([value for value in (left_spacing, right_spacing) if value != ""]),
            }
        )
    return rows


def softmax_np(logits: Any, np: Any) -> Any:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / max(float(np.sum(exp)), 1e-8)


def twohot_pred_from_probs_np(probs: Any, bins: Any, np: Any) -> float:
    probs = np.asarray(probs, dtype=np.float32)
    bins = np.asarray(bins, dtype=np.float32)
    n = probs.shape[-1]
    if n % 2 == 1:
        m = (n - 1) // 2
        center = np.sum(probs[m : m + 1] * bins[m : m + 1], dtype=np.float32)
        paired = np.sum((probs[:m] * bins[:m])[::-1] + (probs[m + 1 :] * bins[m + 1 :]), dtype=np.float32)
        return float(center + paired)
    paired = np.sum((probs[: n // 2] * bins[: n // 2])[::-1] + (probs[n // 2 :] * bins[n // 2 :]), dtype=np.float32)
    return float(paired)


def normalize_decode_scale_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "actor_parameter_update_count",
        "slow_value_update_count",
        "normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "nan_loss_count",
        "inf_loss_count",
        "cpu_fallback_count",
        "sumo_access_count",
        "hard_error_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def diagnose_decode_scale(rows: dict[str, list[dict[str, Any]]], hard: dict[str, int], initial: dict[str, dict[str, Any]], final: dict[str, dict[str, Any]], *, np: Any) -> dict[str, Any]:
    group_stats = {(row["split"], row["group"]): row for row in rows["group_stats"]}
    replay = {(int(row["update"]), row["split"]): row for row in rows["replay"]}
    outcome = {(row["split"], row["group"]): row for row in rows["outcome_summary"]}
    bin_values = np.asarray([row["bin_raw_value"] for row in rows["bin_mapping"]], dtype=np.float64)
    spacings = np.diff(bin_values)
    val0 = replay[(0, "validation_seed42")]
    val10 = replay[(FIXED_TARGET_UPDATES, "validation_seed42")]
    train0 = replay[(0, "train")]
    train10 = replay[(FIXED_TARGET_UPDATES, "train")]
    target_recon = float(np.max(np.abs(np.asarray(initial["validation_seed42"]["target_expected_raw"]) - np.asarray(initial["validation_seed42"]["target_raw"]))))
    decode_naive = float(np.max(np.abs(np.sum(np.asarray(initial["validation_seed42"]["probs"]) * np.asarray(initial["validation_seed42"]["bins"]), axis=-1) - np.asarray(initial["validation_seed42"]["pred_transformed"]))))
    prob_sum_error = float(np.max(np.abs(np.sum(np.asarray(initial["validation_seed42"]["probs"]), axis=-1) - 1.0)))
    near_sens = float(group_stats[("validation_seed42", "G1_abs_target_lt_0_1")]["local_decode_sensitivity_abs_max_mean"])
    medium_sens = float(group_stats[("validation_seed42", "G3_abs_target_1_to_5")]["local_decode_sensitivity_abs_max_mean"])
    large_sens = float(group_stats[("validation_seed42", "G4_abs_target_ge_5")]["local_decode_sensitivity_abs_max_mean"])
    near_spacing = float(group_stats[("validation_seed42", "G1_abs_target_lt_0_1")]["average_active_bin_spacing_raw"])
    large_spacing = float(group_stats[("validation_seed42", "G4_abs_target_ge_5")]["average_active_bin_spacing_raw"])
    near_outcome = outcome[("validation_seed42", "G1_abs_target_lt_0_1")]
    positive_outcome = outcome[("validation_seed42", "target_positive")]
    large_outcome = outcome[("validation_seed42", "G4_abs_target_ge_5")]
    clear_decode_sensitivity = near_sens > medium_sens and near_sens > large_sens and near_spacing >= large_spacing
    finite_diff_errors = [float(row["finite_diff_analytic_abs_error"]) for row in rows["sensitivity"]]
    return {
        "twohot_target_encode_reconstruction_consistent": target_recon < 1e-4,
        "twohot_probability_normalization_consistent": prob_sum_error < 1e-5,
        "twohot_encode_decode_math_consistent": target_recon < 1e-4 and prob_sum_error < 1e-5,
        "target_twohot_reconstruction_max_abs_error_validation_update0": target_recon,
        "official_vs_naive_decode_transformed_max_abs_error_validation_update0": decode_naive,
        "decode_expectation_order_numerically_sensitive": decode_naive > 1e-3,
        "probability_sum_max_error_validation_update0": prob_sum_error,
        "bin_raw_spacing_min": float(np.min(spacings)),
        "bin_raw_spacing_median": float(np.median(spacings)),
        "bin_raw_spacing_max": float(np.max(spacings)),
        "bin_raw_spacing_max_to_min_ratio": float(np.max(spacings) / max(np.min(spacings), 1e-12)),
        "symlog_bin_to_raw_mapping_highly_nonuniform": float(np.max(spacings) / max(np.min(spacings), 1e-12)) > 1000.0,
        "near_zero_average_active_bin_spacing_raw": near_spacing,
        "large_value_average_active_bin_spacing_raw": large_spacing,
        "near_zero_local_decode_sensitivity_abs_max_mean": near_sens,
        "medium_local_decode_sensitivity_abs_max_mean": medium_sens,
        "large_local_decode_sensitivity_abs_max_mean": large_sens,
        "near_zero_has_higher_local_decode_sensitivity_than_medium_or_large": near_sens > medium_sens and near_sens > large_sens,
        "finite_diff_vs_analytic_decode_sensitivity_abs_error_mean": float(np.mean(finite_diff_errors)),
        "finite_diff_vs_analytic_decode_sensitivity_abs_error_max": float(np.max(finite_diff_errors)),
        "finite_diff_decode_sensitivity_matches_analytic": float(np.max(finite_diff_errors)) < 1e-3,
        "validation_raw_prediction_bias_update0": val0["raw_prediction_bias"],
        "validation_raw_prediction_bias_update10": val10["raw_prediction_bias"],
        "validation_raw_prediction_mean_delta_0_to_10": val10["raw_prediction_delta_mean"],
        "train_ce_delta_0_to_10": float(train10["transformed_ce"]) - float(train0["transformed_ce"]),
        "train_raw_mae_delta_0_to_10": train10["raw_mae_delta_from_update0"],
        "validation_ce_delta_0_to_10": float(val10["transformed_ce"]) - float(val0["transformed_ce"]),
        "validation_raw_mae_delta_0_to_10": val10["raw_mae_delta_from_update0"],
        "ce_improved_raw_mae_worse_ratio_validation_all": outcome[("validation_seed42", "all_samples")]["ce_improved_raw_mae_worse_ratio"],
        "ce_improved_raw_mae_better_ratio_validation_all": outcome[("validation_seed42", "all_samples")]["ce_improved_raw_mae_better_ratio"],
        "ce_improved_raw_mae_worse_ratio_validation_near_zero": near_outcome["ce_improved_raw_mae_worse_ratio"],
        "ce_improved_raw_mae_worse_ratio_validation_positive": positive_outcome["ce_improved_raw_mae_worse_ratio"],
        "ce_improved_raw_mae_worse_ratio_validation_large_value": large_outcome["ce_improved_raw_mae_worse_ratio"],
        "clear_decode_sensitivity_or_scale_calibration_root_cause": clear_decode_sensitivity,
        "root_cause_statement": (
            "decode sensitivity around near-zero targets is the leading explanation"
            if clear_decode_sensitivity
            else "decode/bin scale is highly nonuniform, but this audit does not show near-zero targets have the highest local sensitivity; the observed raw-MAE drift is better localized to systematic prediction bias/movement under CE updates."
        ),
        "hard_errors_zero": all(value == 0 for value in hard.values()),
        "next_single_factor_candidate": "M8C-3.16 value-head CE update bias audit: decompose baseline CE update by prediction sign, target sign, and bin-mass movement without changing loss or running longer training.",
        "do_not_continue_automatically": True,
    }


def draw_decode_scale_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    sample_path = output_dir / "sample_update_decode_movement.csv"
    with sample_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    val = [row for row in rows if row["split"] == "validation_seed42"]
    for update in (0, FIXED_TARGET_UPDATES):
        subset = [row for row in val if int(row["update"]) == update]
        plt.figure(figsize=(5, 5))
        plt.scatter([float(row["raw_target"]) for row in subset], [float(row["raw_prediction"]) for row in subset], s=10, alpha=0.7)
        plt.xlabel("raw target")
        plt.ylabel("raw prediction")
        plt.tight_layout()
        plt.savefig(output_dir / f"raw_target_vs_prediction_update{update}.png")
        plt.close()

        plt.figure(figsize=(6, 4))
        plt.scatter([float(row["raw_target"]) for row in subset], [float(row["raw_prediction"]) - float(row["raw_target"]) for row in subset], s=10, alpha=0.7)
        plt.axhline(0.0, color="black", linewidth=0.8)
        plt.xlabel("raw target")
        plt.ylabel("raw prediction error")
        plt.tight_layout()
        plt.savefig(output_dir / f"raw_target_vs_prediction_error_update{update}.png")
        plt.close()

    final = [row for row in val if int(row["update"]) == FIXED_TARGET_UPDATES]
    plt.figure(figsize=(6, 4))
    plt.scatter([abs(float(row["raw_target"])) for row in final], [float(row["delta_raw_error_from_update0"]) for row in final], s=10, alpha=0.7)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("abs(raw target)")
    plt.ylabel("delta raw MAE")
    plt.tight_layout()
    plt.savefig(output_dir / "target_magnitude_vs_delta_raw_mae.png")
    plt.close()

    static_path = output_dir / "validation_static_sample_decode_audit.csv"
    with static_path.open("r", encoding="utf-8", newline="") as handle:
        static = list(csv.DictReader(handle))
    plt.figure(figsize=(6, 4))
    plt.scatter([abs(float(row["raw_target"])) for row in static], [float(row["local_decode_sensitivity_abs_max"]) for row in static], s=10, alpha=0.7)
    plt.xlabel("abs(raw target)")
    plt.ylabel("local decode sensitivity abs max")
    plt.tight_layout()
    plt.savefig(output_dir / "target_magnitude_vs_local_decode_sensitivity.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter([float(row["target_bin_probability_mass_delta_from_update0"]) for row in final], [float(row["delta_raw_error_from_update0"]) for row in final], s=10, alpha=0.7)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.axvline(0.0, color="black", linewidth=0.8)
    plt.xlabel("target-bin probability improvement")
    plt.ylabel("delta raw error")
    plt.tight_layout()
    plt.savefig(output_dir / "target_bin_probability_improvement_vs_delta_raw_error.png")
    plt.close()

    bin_path = output_dir / "bin_mapping.csv"
    with bin_path.open("r", encoding="utf-8", newline="") as handle:
        bins = list(csv.DictReader(handle))
    plt.figure(figsize=(7, 4))
    plt.plot([int(row["bin_index"]) for row in bins], [float(row["bin_raw_value"]) for row in bins])
    plt.xlabel("bin index")
    plt.ylabel("raw bin value")
    plt.tight_layout()
    plt.savefig(output_dir / "symlog_bin_index_to_raw_value.png")
    plt.close()
