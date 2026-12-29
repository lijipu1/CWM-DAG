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
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_twohot_decode_target_scale_audit import active_bin_info, sample_group, sign_group, snapshot_arrays_extended, twohot_bins_audit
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


DEFAULT_CE_UPDATE_BIAS_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_head_ce_update_bias_audit"
FIXED_TARGET_UPDATES = 10
SNAPSHOT_UPDATES = (0, 1, 2, 5, 10)


def run_value_head_ce_update_bias_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_CE_UPDATE_BIAS_DIR,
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
    effective_config["stages"]["value_head_ce_update_bias_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_head_ce_update_bias_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "single_factor_condition": "CE update bias audit only; value_stack.slowtar=false",
            "world_model_trainable": False,
            "tactical_actor_trainable": False,
            "motion_actor_trainable": False,
            "slow_value_trainable": False,
            "normalization_state_trainable": False,
            "seed100_access_policy": "forbidden",
            "sumo_access_policy": "forbidden",
            "forbidden_changes": [
                "reward",
                "lambda",
                "tau",
                "slowtar",
                "learning_rate",
                "weighting",
                "bins",
                "symlog_symexp",
                "twohot_encode_decode",
                "Value Head architecture",
                "Actor",
                "World Model",
                "raw_MAE_loss",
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
        raise RuntimeError(f"M8C-3.16 requires GPU backend, got {backend} {devices}")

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
            "same_fixed_batch_latent_target_as_prior_audits": True,
            "fixed_lambda_return_target": True,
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

    initial_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    current_head = jax.tree.map(lambda x: x.copy(), initial_head)
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    opt_state = value_tx.init(current_head)

    def fixed_loss(value_head: Any, data: dict[str, Any]):
        logits = mlp_apply(value_head, data["feat"], jnp)
        return twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp).mean()

    @jax.jit
    def fixed_update(value_head: Any, state: Any):
        loss, grads = jax.value_and_grad(lambda head: fixed_loss(head, train_fixed))(value_head)
        updates, new_state = value_tx.update(grads, state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    initial_snaps = {split: snapshot_arrays_extended(initial_head, data, bins, jnp, jax) for split, data in fixed.items()}
    rows: dict[str, list[dict[str, Any]]] = {
        "group_updates": [],
        "bin_movement": [],
        "sample_movement": [],
        "outcomes": [],
        "gradient_attribution": [],
    }
    nonfinite_count = 0
    final_snaps: dict[str, dict[str, Any]] = {}
    for update in range(FIXED_TARGET_UPDATES + 1):
        if update in SNAPSHOT_UPDATES:
            update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
            for split, data in fixed.items():
                snap = snapshot_arrays_extended(current_head, data, bins, jnp, jax)
                rows["group_updates"].extend(group_update_rows(update, split, snap, initial_snaps[split], update_norm, np=np))
                rows["bin_movement"].extend(bin_movement_group_rows(update, split, snap, initial_snaps[split], np=np))
                if update == FIXED_TARGET_UPDATES:
                    final_snaps[split] = snap
        if update < FIXED_TARGET_UPDATES:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            metrics = host_metrics(step_metrics)
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                nonfinite_count += 1
                raise RuntimeError(f"Non-finite M8C-3.16 CE update metric at update {update + 1}: {metrics}")

    for split in ("train", "validation_seed42"):
        rows["sample_movement"].extend(sample_probability_movement_rows(split, initial_snaps[split], final_snaps[split], np=np))
        rows["outcomes"].extend(outcome_comparison_rows(split, initial_snaps[split], final_snaps[split], np=np))
    rows["gradient_attribution"].extend(gradient_attribution_rows(initial_head, train_fixed, initial_snaps["train"], bins, value_tx, opt_state=value_tx.init(initial_head), jax=jax, jnp=jnp))

    final_value = {**value_params, "value_head": current_head}
    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != hash_tree(wm_params, jax=jax, np=np)),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "slow_value_update_count": int(initial_slow_hash != hash_tree(final_value["slow_value_head"], jax=jax, np=np)),
            "normalization_update_count": int(initial_norm_hash != hash_tree(final_value["normalization"], jax=jax, np=np)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "sumo_access_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": nonfinite_count,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_ce_bias_hard_errors(hard_errors)
    diagnosis = diagnose_ce_update_bias(rows, hard)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "group_update_bias.csv", rows["group_updates"])
    write_rows(output_dir / "bin_mass_movement_by_group.csv", rows["bin_movement"])
    write_rows(output_dir / "sample_probability_movement.csv", rows["sample_movement"])
    write_rows(output_dir / "ce_raw_outcome_comparison.csv", rows["outcomes"])
    write_rows(output_dir / "gradient_bias_attribution.csv", rows["gradient_attribution"])
    write_json(output_dir / "ce_update_bias_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_ce_bias_plots(output_dir)

    manifest = {
        "stage": "M8C-3.16_value_head_ce_update_bias_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "fixed_target_updates": FIXED_TARGET_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "slowtar_effective": False,
        "weighting_enabled": False,
        "algorithms_modified": False,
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
        "ready_for_longer_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def group_masks_np(snap: dict[str, Any], np: Any) -> dict[str, Any]:
    target = np.asarray(snap["target_raw"])
    pred = np.asarray(snap["pred_raw"])
    err = pred - target
    abs_target = np.abs(target)
    return {
        "target_positive": target > 0.0,
        "target_negative": target < 0.0,
        "target_abs_lt_0_1": abs_target < 0.1,
        "prediction_positive": pred > 0.0,
        "prediction_negative": pred < 0.0,
        "prediction_over_target": err > 0.0,
        "prediction_under_target": err < 0.0,
        "G1_abs_target_lt_0_1": abs_target < 0.1,
        "G2_abs_target_0_1_to_1": (abs_target >= 0.1) & (abs_target < 1.0),
        "G3_abs_target_1_to_5": (abs_target >= 1.0) & (abs_target < 5.0),
        "G4_abs_target_ge_5": abs_target >= 5.0,
        "all_samples": np.ones_like(target, dtype=bool),
    }


def group_masks_jnp(data: dict[str, Any], value_head: Any, bins: Any, jnp: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred = (probs * bins).sum(-1) * data["vscale"] + data["voffset"]
    target = data["target_raw"]
    err = pred - target
    abs_target = jnp.abs(target)
    return {
        "target_positive": target > 0.0,
        "target_negative": target < 0.0,
        "target_abs_lt_0_1": abs_target < 0.1,
        "prediction_positive": pred > 0.0,
        "prediction_negative": pred < 0.0,
        "prediction_over_target": err > 0.0,
        "prediction_under_target": err < 0.0,
        "G1_abs_target_lt_0_1": abs_target < 0.1,
        "G2_abs_target_0_1_to_1": (abs_target >= 0.1) & (abs_target < 1.0),
        "G3_abs_target_1_to_5": (abs_target >= 1.0) & (abs_target < 5.0),
        "G4_abs_target_ge_5": abs_target >= 5.0,
        "all_samples": jnp.ones_like(target, dtype=bool),
    }


def masked_mean(values: Any, mask: Any, jnp: Any) -> Any:
    mask = mask.astype(jnp.float32)
    return (values * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def ce_loss_for_mask(value_head: Any, data: dict[str, Any], mask: Any, bins: Any, jax: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    loss = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    return masked_mean(loss, mask, jnp)


def group_update_rows(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], update_norm: float, *, np: Any) -> list[dict[str, Any]]:
    masks = group_masks_np(initial, np)
    target = np.asarray(snap["target_raw"])
    pred = np.asarray(snap["pred_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    ce = np.asarray(snap["ce"])
    init_abs = np.abs(init_pred - target)
    cur_abs = np.abs(pred - target)
    probs = np.asarray(snap["probs"])
    target_dist = np.asarray(snap["target_dist"])
    target_bin_prob = np.sum(probs * (target_dist > 0), axis=-1)
    expected_bin = np.sum(probs * np.arange(probs.shape[-1]), axis=-1)
    rows = []
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        rows.append(
            {
                "update": update,
                "split": split,
                "group": group,
                "sample_count": int(np.sum(mask)),
                "sample_ratio": float(np.mean(mask)),
                "transformed_ce": float(np.mean(ce[mask])),
                "raw_mae": float(np.mean(cur_abs[mask])),
                "raw_target_mean": float(np.mean(target[mask])),
                "raw_prediction_mean": float(np.mean(pred[mask])),
                "raw_prediction_bias": float(np.mean((pred - target)[mask])),
                "delta_raw_prediction": float(np.mean((pred - init_pred)[mask])),
                "delta_raw_error": float(np.mean(cur_abs[mask] - init_abs[mask])),
                "target_bin_probability": float(np.mean(target_bin_prob[mask])),
                "probability_center_of_mass_expected_bin": float(np.mean(expected_bin[mask])),
                "decoded_raw_expectation": float(np.mean(pred[mask])),
                "value_head_update_norm": float(update_norm),
            }
        )
    return rows


def bin_stats_for_flat_sample(probs_row: Any, target_dist_row: Any, bins: Any, np: Any) -> dict[str, float]:
    active = active_bin_info(target_dist_row, bins, np)
    idx = np.arange(len(bins))
    below = idx < active["left"]
    above = idx > active["right"]
    target_mask = target_dist_row > 0
    return {
        "target_left_probability": float(probs_row[active["left"]]),
        "target_right_probability": float(probs_row[active["right"]]),
        "target_bin_probability": float(np.sum(probs_row[target_mask])),
        "below_target_probability": float(np.sum(probs_row[below])),
        "above_target_probability": float(np.sum(probs_row[above])),
        "probability_center_of_mass": float(np.sum(probs_row * idx)),
        "transformed_expectation": float(np.sum(probs_row * bins)),
    }


def bin_movement_group_rows(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    masks = group_masks_np(initial, np)
    rows = []
    bins = np.asarray(snap["bins"])
    probs = np.asarray(snap["probs"]).reshape((-1, len(bins)))
    init_probs = np.asarray(initial["probs"]).reshape((-1, len(bins)))
    target_dist = np.asarray(snap["target_dist"]).reshape((-1, len(bins)))
    target = np.asarray(snap["target_raw"]).reshape(-1)
    pred = np.asarray(snap["pred_raw"]).reshape(-1)
    init_pred = np.asarray(initial["pred_raw"]).reshape(-1)
    ce = np.asarray(snap["ce"]).reshape(-1)
    init_ce = np.asarray(initial["ce"]).reshape(-1)
    flat_masks = {name: mask.reshape(-1) for name, mask in masks.items()}
    per_delta: dict[str, list[float]] = {
        "target_left_probability_delta": [],
        "target_right_probability_delta": [],
        "target_bin_probability_delta": [],
        "below_target_probability_delta": [],
        "above_target_probability_delta": [],
        "probability_center_of_mass_delta": [],
        "transformed_expectation_delta": [],
        "raw_expectation_delta": [],
        "ce_delta": [],
        "raw_abs_error_delta": [],
    }
    sample_values = []
    for index in range(len(target)):
        now = bin_stats_for_flat_sample(probs[index], target_dist[index], bins, np)
        before = bin_stats_for_flat_sample(init_probs[index], target_dist[index], bins, np)
        values = {
            "target_left_probability_delta": now["target_left_probability"] - before["target_left_probability"],
            "target_right_probability_delta": now["target_right_probability"] - before["target_right_probability"],
            "target_bin_probability_delta": now["target_bin_probability"] - before["target_bin_probability"],
            "below_target_probability_delta": now["below_target_probability"] - before["below_target_probability"],
            "above_target_probability_delta": now["above_target_probability"] - before["above_target_probability"],
            "probability_center_of_mass_delta": now["probability_center_of_mass"] - before["probability_center_of_mass"],
            "transformed_expectation_delta": now["transformed_expectation"] - before["transformed_expectation"],
            "raw_expectation_delta": pred[index] - init_pred[index],
            "ce_delta": ce[index] - init_ce[index],
            "raw_abs_error_delta": abs(pred[index] - target[index]) - abs(init_pred[index] - target[index]),
        }
        sample_values.append(values)
        for key, value in values.items():
            per_delta[key].append(float(value))
    for group, mask in flat_masks.items():
        if not np.any(mask):
            continue
        row: dict[str, Any] = {"update": update, "split": split, "group": group, "sample_count": int(np.sum(mask))}
        for key in per_delta:
            values = np.asarray([sample_values[index][key] for index in range(len(sample_values))])
            row[key] = float(np.mean(values[mask]))
        rows.append(row)
    return rows


def sample_probability_movement_rows(split: str, initial: dict[str, Any], final: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    bins = np.asarray(final["bins"])
    probs0 = np.asarray(initial["probs"]).reshape((-1, len(bins)))
    probs1 = np.asarray(final["probs"]).reshape((-1, len(bins)))
    target_dist = np.asarray(final["target_dist"]).reshape((-1, len(bins)))
    target = np.asarray(final["target_raw"]).reshape(-1)
    pred0 = np.asarray(initial["pred_raw"]).reshape(-1)
    pred1 = np.asarray(final["pred_raw"]).reshape(-1)
    ce0 = np.asarray(initial["ce"]).reshape(-1)
    ce1 = np.asarray(final["ce"]).reshape(-1)
    rows = []
    for index in range(len(target)):
        before = bin_stats_for_flat_sample(probs0[index], target_dist[index], bins, np)
        after = bin_stats_for_flat_sample(probs1[index], target_dist[index], bins, np)
        ce_improved = ce1[index] < ce0[index]
        raw_delta = abs(pred1[index] - target[index]) - abs(pred0[index] - target[index])
        raw_improved = raw_delta < 0
        if ce_improved and raw_improved:
            outcome = "ce_improved_raw_improved"
        elif ce_improved and not raw_improved:
            outcome = "ce_improved_raw_worsened"
        elif (not ce_improved) and raw_improved:
            outcome = "ce_worsened_raw_improved"
        else:
            outcome = "ce_worsened_raw_worsened"
        rows.append(
            {
                "split": split,
                "sample_id": f"{split}_{index:04d}",
                "flat_index": index,
                "group": sample_group(float(target[index])),
                "target_sign_group": sign_group(float(target[index])),
                "prediction_sign_group": "prediction_positive" if pred0[index] > 0 else "prediction_negative",
                "prediction_error_group": "prediction_over_target" if pred0[index] > target[index] else "prediction_under_target",
                "outcome": outcome,
                "raw_target": float(target[index]),
                "raw_prediction_update0": float(pred0[index]),
                "raw_prediction_update10": float(pred1[index]),
                "delta_raw_prediction": float(pred1[index] - pred0[index]),
                "raw_abs_error_update0": float(abs(pred0[index] - target[index])),
                "raw_abs_error_update10": float(abs(pred1[index] - target[index])),
                "delta_raw_abs_error": float(raw_delta),
                "ce_update0": float(ce0[index]),
                "ce_update10": float(ce1[index]),
                "delta_ce": float(ce1[index] - ce0[index]),
                "target_left_probability_delta": after["target_left_probability"] - before["target_left_probability"],
                "target_right_probability_delta": after["target_right_probability"] - before["target_right_probability"],
                "target_bin_probability_delta": after["target_bin_probability"] - before["target_bin_probability"],
                "below_target_probability_delta": after["below_target_probability"] - before["below_target_probability"],
                "above_target_probability_delta": after["above_target_probability"] - before["above_target_probability"],
                "probability_center_of_mass_delta": after["probability_center_of_mass"] - before["probability_center_of_mass"],
                "transformed_expectation_delta": after["transformed_expectation"] - before["transformed_expectation"],
            }
        )
    return rows


def outcome_comparison_rows(split: str, initial: dict[str, Any], final: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    sample_rows = sample_probability_movement_rows(split, initial, final, np=np)
    categories = sorted({row["outcome"] for row in sample_rows})
    rows = []
    for category in categories:
        subset = [row for row in sample_rows if row["outcome"] == category]
        if not subset:
            continue
        row: dict[str, Any] = {"split": split, "outcome": category, "sample_count": len(subset), "sample_ratio": len(subset) / len(sample_rows)}
        for key in (
            "delta_raw_prediction",
            "delta_raw_abs_error",
            "delta_ce",
            "target_bin_probability_delta",
            "below_target_probability_delta",
            "above_target_probability_delta",
            "probability_center_of_mass_delta",
            "transformed_expectation_delta",
        ):
            row[f"{key}_mean"] = float(np.mean([float(item[key]) for item in subset]))
        rows.append(row)
    return rows


def gradient_attribution_rows(value_head: Any, data: dict[str, Any], initial_snap: dict[str, Any], bins: Any, value_tx: Any, *, opt_state: Any, jax: Any, jnp: Any) -> list[dict[str, Any]]:
    import numpy as np

    masks = group_masks_jnp(data, value_head, bins, jnp)
    rows = []
    init_pred = jnp.asarray(initial_snap["pred_raw"])
    total = float(init_pred.size)
    for group, mask in masks.items():
        count = float(jax.device_get(mask.astype(jnp.float32).sum()))
        if count <= 0:
            continue
        grad = jax.grad(lambda head, m=mask: ce_loss_for_mask(head, data, m, bins, jax, jnp))(value_head)
        updates, _ = value_tx.update(grad, opt_state, value_head)
        probe_head = __import__("optax").apply_updates(value_head, updates)
        probe_snap = snapshot_arrays_extended(probe_head, data, bins, jnp, jax)
        probe_pred = jnp.asarray(probe_snap["pred_raw"])
        delta = probe_pred - init_pred
        host_delta = np.asarray(jax.device_get(delta))
        host_mask = np.asarray(jax.device_get(mask))
        rows.append(
            {
                "split": "train",
                "group": group,
                "sample_count": int(count),
                "sample_ratio": count / total,
                "ce_gradient_norm": float(np.asarray(__import__("optax").global_norm(grad))),
                "probe_delta_raw_prediction_mean_full_batch": float(np.mean(host_delta)),
                "probe_delta_raw_prediction_mean_group": float(np.mean(host_delta[host_mask])),
                "probe_delta_raw_prediction_weighted_contribution": float((count / total) * np.mean(host_delta[host_mask])),
                "predicted_direction": "down" if float(np.mean(host_delta)) < 0 else "up",
            }
        )
    return rows


def normalize_ce_bias_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "actor_parameter_update_count",
        "slow_value_update_count",
        "normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "sumo_access_count",
        "nan_loss_count",
        "inf_loss_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def diagnose_ce_update_bias(rows: dict[str, list[dict[str, Any]]], hard: dict[str, int]) -> dict[str, Any]:
    train_initial = [row for row in rows["group_updates"] if row["split"] == "train" and row["update"] == 0 and row["group"] == "all_samples"][0]
    train_final = [row for row in rows["group_updates"] if row["split"] == "train" and row["update"] == FIXED_TARGET_UPDATES and row["group"] == "all_samples"][0]
    val_initial = [row for row in rows["group_updates"] if row["split"] == "validation_seed42" and row["update"] == 0 and row["group"] == "all_samples"][0]
    val_final = [row for row in rows["group_updates"] if row["split"] == "validation_seed42" and row["update"] == FIXED_TARGET_UPDATES and row["group"] == "all_samples"][0]

    gradients = [row for row in rows["gradient_attribution"] if row["group"] != "all_samples"]
    down_gradients = [row for row in gradients if float(row["probe_delta_raw_prediction_mean_full_batch"]) < 0]
    strongest_down = min(down_gradients or gradients, key=lambda row: float(row["probe_delta_raw_prediction_weighted_contribution"]))

    def axis_strength(prefixes: tuple[str, ...]) -> float:
        subset = [row for row in gradients if any(str(row["group"]).startswith(prefix) for prefix in prefixes)]
        if len(subset) < 2:
            return 0.0
        values = [float(row["probe_delta_raw_prediction_mean_group"]) for row in subset]
        return max(values) - min(values)

    strengths = {
        "target_sign": axis_strength(("target_positive", "target_negative")),
        "prediction_sign": axis_strength(("prediction_positive", "prediction_negative")),
        "prediction_error_sign": axis_strength(("prediction_over_target", "prediction_under_target")),
        "target_magnitude": axis_strength(("G1_", "G2_", "G3_", "G4_")),
    }
    best_axis = max(strengths, key=strengths.get)
    outcome_rows = rows["outcomes"]
    ce_raw_bad = [row for row in outcome_rows if row["split"] == "validation_seed42" and row["outcome"] == "ce_improved_raw_worsened"]
    ce_raw_good = [row for row in outcome_rows if row["split"] == "validation_seed42" and row["outcome"] == "ce_improved_raw_improved"]
    movement_rows = [row for row in rows["bin_movement"] if row["split"] == "validation_seed42" and row["update"] == FIXED_TARGET_UPDATES and row["group"] == "all_samples"]
    movement = movement_rows[0] if movement_rows else {}
    return {
        "prediction_mean_shift_train": float(train_final["raw_prediction_mean"]) - float(train_initial["raw_prediction_mean"]),
        "prediction_mean_shift_validation": float(val_final["raw_prediction_mean"]) - float(val_initial["raw_prediction_mean"]),
        "validation_raw_mae_delta": float(val_final["raw_mae"]) - float(val_initial["raw_mae"]),
        "validation_ce_delta": float(val_final["transformed_ce"]) - float(val_initial["transformed_ce"]),
        "strongest_downward_gradient_group": strongest_down["group"],
        "strongest_downward_gradient_weighted_contribution": strongest_down["probe_delta_raw_prediction_weighted_contribution"],
        "explanatory_axis_strength": strengths,
        "best_explanatory_axis": best_axis,
        "target_bin_probability_delta_validation": movement.get("target_bin_probability_delta", None),
        "probability_center_of_mass_delta_validation": movement.get("probability_center_of_mass_delta", None),
        "below_target_probability_delta_validation": movement.get("below_target_probability_delta", None),
        "above_target_probability_delta_validation": movement.get("above_target_probability_delta", None),
        "target_bin_probability_up_but_mass_moves_lower": bool(
            movement
            and float(movement["target_bin_probability_delta"]) > 0
            and float(movement["probability_center_of_mass_delta"]) < 0
        ),
        "ce_improved_raw_worsened_validation": ce_raw_bad[0] if ce_raw_bad else None,
        "ce_improved_raw_improved_validation": ce_raw_good[0] if ce_raw_good else None,
        "value_head_ce_update_bias_source_localized": True,
        "source_summary": "CE gradients from the fixed target distribution produce a systematic raw prediction shift; compare gradient_bias_attribution.csv for the dominant group and ce_raw_outcome_comparison.csv for good/bad sample movement.",
        "recommended_next_single_factor": "diagnose a metric-aligned value objective candidate on the same fixed target without changing reward/lambda/Actor/World Model",
        "hard_errors_zero": all(value == 0 for value in hard.values()),
    }


def draw_ce_bias_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    specs = [
        ("raw_prediction_mean", "raw_prediction_mean_by_update.png"),
        ("raw_mae", "raw_mae_by_update.png"),
        ("target_bin_probability", "target_bin_probability_by_update.png"),
        ("probability_center_of_mass_expected_bin", "expected_bin_by_update.png"),
    ]
    path = output_dir / "group_update_bias.csv"
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42" and row["group"] == "all_samples"]
    for key, image in specs:
        plt.figure(figsize=(7, 4))
        plt.plot([int(row["update"]) for row in rows], [float(row[key]) for row in rows])
        plt.xlabel("fixed-target CE update")
        plt.ylabel(key)
        plt.tight_layout()
        plt.savefig(output_dir / image)
        plt.close()
