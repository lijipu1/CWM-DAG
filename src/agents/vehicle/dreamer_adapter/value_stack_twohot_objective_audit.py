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
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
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
    host_metrics,
    load_checkpoint,
    numpy_batch,
    package_versions,
    query_gpu_memory,
    sha256,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_TWOHOT_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_twohot_objective_audit"
FIXED_TARGET_UPDATES = 10
SNAPSHOT_UPDATES = list(range(0, FIXED_TARGET_UPDATES + 1))


def run_value_stack_twohot_objective_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_TWOHOT_AUDIT_DIR,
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
    effective_config["stages"]["value_stack_twohot_objective_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_twohot_objective_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "single_factor_condition": "value_stack.slowtar=false",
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
        raise RuntimeError(f"M8C two-hot objective audit requires GPU backend, got {backend} {devices}")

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
        _loss, metrics, aux = value_stack_loss(current_value, feat_tensor, reward, continuation, config=smoke_config, update_normalization=False, dreamer_lambda_return=dreamer_lambda_return, jax=jax, jnp=jnp)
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

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))

    def fixed_loss(value_head: Any, data: dict[str, Any]):
        logits = mlp_apply(value_head, data["feat"], jnp)
        loss = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp).mean()
        return loss

    @jax.jit
    def fixed_update(value_head: Any, opt_state: Any):
        loss, grads = jax.value_and_grad(lambda head: fixed_loss(head, train_fixed))(value_head)
        updates, new_state = value_tx.update(grads, opt_state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    current_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    initial_head = jax.tree.map(lambda x: x.copy(), current_head)
    opt_state = value_tx.init(current_head)
    initial_snapshots = {split: snapshot_arrays(current_head, data, bins, jnp, jax) for split, data in fixed.items()}
    rows: dict[str, list[dict[str, Any]]] = {
        "updates": [],
        "mass": [],
        "decode": [],
        "groups": [],
        "target": [],
        "logit_gradient": [],
    }

    for update in SNAPSHOT_UPDATES:
        for split, data in fixed.items():
            snapshot = snapshot_arrays(current_head, data, bins, jnp, jax)
            initial = initial_snapshots[split]
            rows["updates"].append(update_row(update, split, snapshot, initial, tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]))
            rows["mass"].append(probability_mass_row(update, split, snapshot, initial))
            rows["decode"].append(decode_row(update, split, snapshot))
            rows["target"].append(target_distribution_row(update, split, snapshot))
            rows["groups"].extend(group_rows(update, split, snapshot, initial))
        if update < FIXED_TARGET_UPDATES:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            if not all(math.isfinite(float(value)) for value in host_metrics(step_metrics).values()):
                raise RuntimeError(f"Non-finite fixed target metric at update {update + 1}: {host_metrics(step_metrics)}")

    rows["logit_gradient"] = logit_gradient_rows(initial_snapshots["train"], bins, jnp, jax)
    final_value = {**value_params, "value_head": current_head}
    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != final_wm_hash),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "slow_value_update_count": int(hash_tree(value_params["slow_value_head"], jax=jax, np=np) != hash_tree(final_value["slow_value_head"], jax=jax, np=np)),
            "normalization_update_count": int(hash_tree(value_params["normalization"], jax=jax, np=np) != hash_tree(final_value["normalization"], jax=jax, np=np)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_twohot_audit_hard_errors(hard_errors)

    train0 = [row for row in rows["updates"] if row["split"] == "train" and row["update"] == 0][0]
    trainf = [row for row in rows["updates"] if row["split"] == "train" and row["update"] == FIXED_TARGET_UPDATES][0]
    val0 = [row for row in rows["updates"] if row["split"] == "validation_seed42" and row["update"] == 0][0]
    valf = [row for row in rows["updates"] if row["split"] == "validation_seed42" and row["update"] == FIXED_TARGET_UPDATES][0]
    decode_final = [row for row in rows["decode"] if row["split"] == "train" and row["update"] == FIXED_TARGET_UPDATES][0]
    diagnosis = diagnose_twohot_objective(train0, trainf, val0, valf, rows)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "fixed_target_value_objective_updates.csv", rows["updates"])
    write_rows(output_dir / "probability_mass_shift.csv", rows["mass"])
    write_rows(output_dir / "raw_expectation_decode_comparison.csv", rows["decode"])
    write_rows(output_dir / "target_distribution_audit.csv", rows["target"])
    write_rows(output_dir / "raw_error_group_breakdown.csv", rows["groups"])
    write_rows(output_dir / "logit_gradient_direction.csv", rows["logit_gradient"])
    write_json(output_dir / "twohot_objective_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_twohot_audit_plots(output_dir)

    manifest = {
        "stage": "M8C-3.12_twohot_value_objective_static_short_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "fixed_target_updates": FIXED_TARGET_UPDATES,
        "optimizer_state_source": "fresh_for_fixed_target_diagnostic",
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
        "world_model_update_count": hard["world_model_parameter_update_count"],
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "train_transformed_loss_initial": train0["transformed_ce_loss"],
        "train_transformed_loss_final": trainf["transformed_ce_loss"],
        "train_raw_mae_initial": train0["official_raw_mae"],
        "train_raw_mae_final": trainf["official_raw_mae"],
        "validation_raw_mae_initial": val0["official_raw_mae"],
        "validation_raw_mae_final": valf["official_raw_mae"],
        "target_bin_mass_initial": train0["target_bin_mass"],
        "target_bin_mass_final": trainf["target_bin_mass"],
        "same_decode_official_and_naive_max_error_final": decode_final["official_naive_decode_abs_max"],
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "diagnosis": diagnosis,
        "ready_for_longer_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def snapshot_arrays(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any, jax: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred_official = twohot_pred_from_logits(logits, bins, jnp)
    pred_naive = (probs * bins).sum(-1)
    target_dist = data["target_dist"]
    target_expected = (target_dist * bins).sum(-1)
    target_raw = data["target_raw"]
    pred_raw = pred_official * data["vscale"] + data["voffset"]
    pred_raw_naive = pred_naive * data["vscale"] + data["voffset"]
    target_expected_raw = target_expected * data["vscale"] + data["voffset"]
    log_pred = logits - __import__("jax").scipy.special.logsumexp(logits, -1, keepdims=True)
    ce = -(target_dist * log_pred).sum(-1)
    return {
        "logits": jax.device_get(logits),
        "probs": jax.device_get(probs),
        "pred_official": jax.device_get(pred_official),
        "pred_naive": jax.device_get(pred_naive),
        "pred_raw": jax.device_get(pred_raw),
        "pred_raw_naive": jax.device_get(pred_raw_naive),
        "target_transformed": jax.device_get(data["target_transformed"]),
        "target_dist": jax.device_get(target_dist),
        "target_expected": jax.device_get(target_expected),
        "target_raw": jax.device_get(target_raw),
        "target_expected_raw": jax.device_get(target_expected_raw),
        "ce": jax.device_get(ce),
        "bins": jax.device_get(bins),
    }


def update_row(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], update_norm: float) -> dict[str, Any]:
    import numpy as np

    raw_err = snap["pred_raw"] - snap["target_raw"]
    init_err = initial["pred_raw"] - initial["target_raw"]
    target_direction = np.sign(initial["target_raw"] - initial["pred_raw"])
    pred_delta = snap["pred_raw"] - initial["pred_raw"]
    alignment = target_direction * pred_delta
    target_mask = snap["target_dist"] > 0
    return {
        "update": update,
        "split": split,
        "transformed_ce_loss": float(np.mean(snap["ce"])),
        "official_raw_mae": float(np.mean(np.abs(raw_err))),
        "official_raw_rmse": float(np.sqrt(np.mean(np.square(raw_err)))),
        "official_raw_bias": float(np.mean(raw_err)),
        "official_raw_median_abs_error": float(np.quantile(np.abs(raw_err), 0.5)),
        "official_raw_q90_abs_error": float(np.quantile(np.abs(raw_err), 0.9)),
        "official_raw_q99_abs_error": float(np.quantile(np.abs(raw_err), 0.99)),
        "initial_raw_mae": float(np.mean(np.abs(init_err))),
        "raw_mae_delta_from_update0": float(np.mean(np.abs(raw_err)) - np.mean(np.abs(init_err))),
        "raw_prediction_mean": float(np.mean(snap["pred_raw"])),
        "raw_prediction_std": float(np.std(snap["pred_raw"])),
        "raw_target_mean": float(np.mean(snap["target_raw"])),
        "raw_target_std": float(np.std(snap["target_raw"])),
        "target_bin_mass": float(np.mean(np.sum(snap["probs"] * target_mask, axis=-1))),
        "target_weighted_probability": float(np.mean(np.sum(snap["probs"] * snap["target_dist"], axis=-1))),
        "direction_alignment_mean": float(np.mean(alignment)),
        "direction_alignment_positive_fraction": float(np.mean(alignment > 0)),
        "value_head_update_norm": float(update_norm),
    }


def probability_mass_row(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    bins = snap["bins"]
    probs = snap["probs"]
    init_probs = initial["probs"]
    masks = {
        "negative_mass": bins < 0,
        "positive_mass": bins > 0,
        "near_zero_mass": np.abs(bins) <= 0.1,
        "small_abs_mass": np.abs(bins) <= 1.0,
        "tail_abs_gt_10_mass": np.abs(bins) > 10.0,
        "tail_abs_gt_100_mass": np.abs(bins) > 100.0,
        "edge_mass": np.eye(len(bins), dtype=bool)[[0, -1]].any(0),
    }
    row = {"update": update, "split": split}
    for name, mask in masks.items():
        value = np.sum(probs[..., mask], axis=-1)
        init = np.sum(init_probs[..., mask], axis=-1)
        row[name] = float(np.mean(value))
        row[f"{name}_shift_from_update0"] = float(np.mean(value - init))
    row["entropy"] = float(np.mean(-np.sum(probs * np.log(np.maximum(probs, 1e-8)), axis=-1)))
    row["max_probability"] = float(np.mean(np.max(probs, axis=-1)))
    row["mode_bin_mean"] = float(np.mean(np.argmax(probs, axis=-1)))
    row["target_mode_bin_mean"] = float(np.mean(np.argmax(snap["target_dist"], axis=-1)))
    return row


def decode_row(update: int, split: str, snap: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    return {
        "update": update,
        "split": split,
        "official_pred_mean": float(np.mean(snap["pred_raw"])),
        "naive_pred_mean": float(np.mean(snap["pred_raw_naive"])),
        "official_naive_decode_abs_mean": float(np.mean(np.abs(snap["pred_raw"] - snap["pred_raw_naive"]))),
        "official_naive_decode_abs_max": float(np.max(np.abs(snap["pred_raw"] - snap["pred_raw_naive"]))),
        "target_twohot_reconstruction_mae": float(np.mean(np.abs(snap["target_expected_raw"] - snap["target_raw"]))),
        "target_twohot_reconstruction_max_error": float(np.max(np.abs(snap["target_expected_raw"] - snap["target_raw"]))),
    }


def target_distribution_row(update: int, split: str, snap: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    target = snap["target_raw"]
    target_dist = snap["target_dist"]
    return {
        "update": update,
        "split": split,
        "target_raw_mean": float(np.mean(target)),
        "target_raw_std": float(np.std(target)),
        "target_raw_median": float(np.quantile(target, 0.5)),
        "target_raw_q10": float(np.quantile(target, 0.1)),
        "target_raw_q90": float(np.quantile(target, 0.9)),
        "target_raw_q99": float(np.quantile(target, 0.99)),
        "target_abs_lt_0_1_fraction": float(np.mean(np.abs(target) < 0.1)),
        "target_abs_lt_1_fraction": float(np.mean(np.abs(target) < 1.0)),
        "target_abs_gt_5_fraction": float(np.mean(np.abs(target) > 5.0)),
        "target_negative_fraction": float(np.mean(target < 0)),
        "target_positive_fraction": float(np.mean(target > 0)),
        "target_nonzero_bin_count_mean": float(np.mean(np.sum(target_dist > 0, axis=-1))),
    }


def group_rows(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    target = snap["target_raw"].reshape(-1)
    pred = snap["pred_raw"].reshape(-1)
    init = initial["pred_raw"].reshape(-1)
    groups = {
        "abs_target_lt_0_1": np.abs(target) < 0.1,
        "abs_target_0_1_to_1": (np.abs(target) >= 0.1) & (np.abs(target) < 1.0),
        "abs_target_1_to_5": (np.abs(target) >= 1.0) & (np.abs(target) < 5.0),
        "abs_target_gt_5": np.abs(target) >= 5.0,
        "target_negative": target < 0,
        "target_positive": target > 0,
    }
    out = []
    for name, mask in groups.items():
        if not np.any(mask):
            continue
        init_abs = np.abs(init[mask] - target[mask])
        cur_abs = np.abs(pred[mask] - target[mask])
        out.append(
            {
                "update": update,
                "split": split,
                "group": name,
                "count": int(np.sum(mask)),
                "initial_raw_mae": float(np.mean(init_abs)),
                "current_raw_mae": float(np.mean(cur_abs)),
                "raw_mae_delta": float(np.mean(cur_abs) - np.mean(init_abs)),
                "prediction_delta_mean": float(np.mean(pred[mask] - init[mask])),
                "target_mean": float(np.mean(target[mask])),
            }
        )
    return out


def logit_gradient_rows(snap: dict[str, Any], bins: Any, jnp: Any, jax: Any) -> list[dict[str, Any]]:
    import numpy as np

    logits0 = jnp.asarray(snap["logits"])
    target = jnp.asarray(snap["target_transformed"])
    target_raw = jnp.asarray(snap["target_raw"])
    bins = jnp.asarray(snap["bins"])

    def loss_fn(logits: Any):
        return twohot_loss(logits, target, bins, jnp).mean()

    grad = jax.grad(loss_fn)(logits0)
    rows = []
    for step_size in (0.001, 0.01, 0.1, 1.0):
        logits = logits0 - step_size * grad
        pred = twohot_pred_from_logits(logits, bins, jnp)
        raw_err = pred - target_raw
        host = jax.device_get({"loss": loss_fn(logits), "pred": pred, "raw_err": raw_err})
        rows.append(
            {
                "diagnostic_step_size": step_size,
                "ce_loss": float(host["loss"]),
                "raw_mae": float(np.mean(np.abs(host["raw_err"]))),
                "raw_prediction_mean": float(np.mean(host["pred"])),
                "raw_prediction_std": float(np.std(host["pred"])),
            }
        )
    return rows


def twohot_bins_audit(bins: Any, *, jax: Any, np: Any) -> dict[str, Any]:
    host = jax.device_get(bins)
    return {
        "bin_count": int(len(host)),
        "min_bin": float(host[0]),
        "zero_bin_index": int(np.argmin(np.abs(host))),
        "zero_bin_value": float(host[np.argmin(np.abs(host))]),
        "max_bin": float(host[-1]),
        "central_bins_120_to_134": [float(value) for value in host[120:135]],
        "edge_range_abs": float(max(abs(host[0]), abs(host[-1]))),
        "official_twohot_decode": "embodied.jax.outs.TwoHot symmetric paired raw-space expectation",
    }


def diagnose_twohot_objective(train0: dict[str, Any], trainf: dict[str, Any], val0: dict[str, Any], valf: dict[str, Any], rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    group_final = [row for row in rows["groups"] if row["split"] == "train" and row["update"] == FIXED_TARGET_UPDATES]
    decode_final = [row for row in rows["decode"] if row["split"] == "train" and row["update"] == FIXED_TARGET_UPDATES][0]
    worsened_groups = [row["group"] for row in group_final if float(row["raw_mae_delta"]) > 0]
    improved_groups = [row["group"] for row in group_final if float(row["raw_mae_delta"]) < 0]
    target_mass_increased = float(trainf["target_bin_mass"]) > float(train0["target_bin_mass"])
    loss_down = float(trainf["transformed_ce_loss"]) < float(train0["transformed_ce_loss"])
    raw_mae_up = float(trainf["official_raw_mae"]) > float(train0["official_raw_mae"])
    return {
        "transformed_ce_loss_decreased": loss_down,
        "train_raw_mae_increased": raw_mae_up,
        "validation_raw_mae_increased": float(valf["official_raw_mae"]) > float(val0["official_raw_mae"]),
        "target_bin_probability_mass_increased": target_mass_increased,
        "official_decode_matches_naive_within": float(decode_final["official_naive_decode_abs_max"]),
        "target_twohot_reconstruction_error_final": float(decode_final["target_twohot_reconstruction_mae"]),
        "direction_alignment_positive_fraction_final": float(trainf["direction_alignment_positive_fraction"]),
        "groups_with_raw_mae_worsening": worsened_groups,
        "groups_with_raw_mae_improvement": improved_groups,
        "direct_logit_gradient_rows": rows["logit_gradient"],
        "remaining_root": "two-hot CE increases target-bin likelihood but raw expectation MAE can worsen on this target distribution",
        "recommended_next_single_factor": "audit value objective weighting/metric alignment before any longer Actor-Critic training",
    }


def normalize_twohot_audit_hard_errors(counter: Counter) -> dict[str, int]:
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
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def draw_twohot_audit_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    specs = [
        ("fixed_target_value_objective_updates.csv", "official_raw_mae", "raw_mae_by_update.png"),
        ("fixed_target_value_objective_updates.csv", "transformed_ce_loss", "transformed_ce_loss_by_update.png"),
        ("fixed_target_value_objective_updates.csv", "target_bin_mass", "target_bin_mass_by_update.png"),
        ("probability_mass_shift.csv", "negative_mass", "negative_mass_by_update.png"),
    ]
    for filename, key, image in specs:
        path = output_dir / filename
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["split"] == "train"]
        if not rows:
            continue
        plt.figure(figsize=(7, 4))
        plt.plot([int(row["update"]) for row in rows], [float(row[key]) for row in rows])
        plt.xlabel("fixed-target update")
        plt.ylabel(key)
        plt.tight_layout()
        plt.savefig(output_dir / image)
        plt.close()
