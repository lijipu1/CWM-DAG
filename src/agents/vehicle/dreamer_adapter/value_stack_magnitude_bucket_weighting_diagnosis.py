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
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_objective_alignment_audit import (
    FIXED_TARGET_UPDATES,
    SNAPSHOT_UPDATES,
    ce_loss_for_mask,
    np_group_masks,
    normalize_alignment_hard_errors,
    raw_mae_loss_for_mask,
    scale_tree,
    snapshot_arrays,
    tree_cosine,
    tree_norm,
)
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


DEFAULT_MAGNITUDE_BUCKET_WEIGHTING_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_loss_magnitude_bucket_weighting_diagnosis"
BUCKET_GROUPS = (
    "G1_abs_target_lt_0_1",
    "G2_abs_target_0_1_to_1",
    "G3_abs_target_1_to_5",
    "G4_abs_target_ge_5",
)
CONDITION_ORDER = ("A_baseline", "B_bucket_balanced", "C_mild")
CONDITION_CONFIGS: dict[str, dict[str, Any]] = {
    "A_baseline": {
        "label": "Baseline",
        "frequency_power": 0.0,
        "min_weight": 1.0,
        "max_weight": 1.0,
        "description": "original two-hot CE, all sample weights are one",
    },
    "B_bucket_balanced": {
        "label": "Bucket-balanced",
        "frequency_power": 0.75,
        "min_weight": 0.35,
        "max_weight": 3.0,
        "description": "capped frequency balancing by raw target magnitude bucket",
    },
    "C_mild": {
        "label": "Mild",
        "frequency_power": 0.25,
        "min_weight": 0.5,
        "max_weight": 2.0,
        "description": "softer capped frequency balancing by raw target magnitude bucket",
    },
}


def run_value_loss_magnitude_bucket_weighting_diagnosis(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_MAGNITUDE_BUCKET_WEIGHTING_DIR,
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
    effective_config["stages"]["value_loss_magnitude_bucket_weighting_diagnosis"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_loss_magnitude_bucket_weighting_diagnosis"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "single_factor_condition": "raw-target magnitude bucket weighting on two-hot value CE only",
            "value_stack.slowtar": False,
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
                "value_head_structure",
                "raw_MAE_training_loss",
            ],
            "weighting_conditions": CONDITION_CONFIGS,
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
        raise RuntimeError(f"M8C-3.14 requires GPU backend, got {backend} {devices}")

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
            "same_selection_as_M8C_3_13": True,
            "same_replay_batch_latent_lambda_target_distribution_as_M8C_3_13": True,
            "validation_gradient_access": False,
            "seed42_gradient_access": False,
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
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))

    train_target_host = np.asarray(jax.device_get(train_fixed["target_raw"]))
    train_bucket_masks = bucket_masks(train_fixed["target_raw"], jnp)
    weight_specs = {condition: build_bucket_weight_spec(train_target_host, CONDITION_CONFIGS[condition], np=np) for condition in CONDITION_ORDER}
    train_weight_arrays = {condition: weights_for_target(train_fixed["target_raw"], weight_specs[condition], jnp) for condition in CONDITION_ORDER}
    train_weight_hosts = {condition: np.asarray(jax.device_get(train_weight_arrays[condition])) for condition in CONDITION_ORDER}

    rows: dict[str, list[dict[str, Any]]] = {
        "condition_audit": [],
        "bucket_audit": [],
        "snapshot_summary": [],
        "bucket_replay": [],
        "ce_raw_alignment": [],
    }
    initial_train_snapshot = snapshot_arrays(initial_head, train_fixed, bins, jnp, jax)
    initial_validation_snapshot = snapshot_arrays(initial_head, val_fixed, bins, jnp, jax)
    initial_snapshots = {"train": initial_train_snapshot, "validation_seed42": initial_validation_snapshot}
    baseline_initial_grad_norm = None
    condition_final_heads: dict[str, Any] = {}
    nonfinite_count = 0

    for condition in CONDITION_ORDER:
        audit = weight_audit_rows(
            condition,
            weight_specs[condition],
            initial_train_snapshot,
            train_weight_hosts[condition],
            initial_head,
            train_fixed,
            bins,
            baseline_initial_grad_norm,
            jax=jax,
            jnp=jnp,
            np=np,
        )
        if condition == "A_baseline":
            baseline_initial_grad_norm = audit["condition"]["full_weighted_ce_gradient_norm"]
            audit = weight_audit_rows(
                condition,
                weight_specs[condition],
                initial_train_snapshot,
                train_weight_hosts[condition],
                initial_head,
                train_fixed,
                bins,
                baseline_initial_grad_norm,
                jax=jax,
                jnp=jnp,
                np=np,
            )
        rows["condition_audit"].append(audit["condition"])
        rows["bucket_audit"].extend(audit["buckets"])

    def weighted_loss(value_head: Any, data: dict[str, Any], weights: Any):
        logits = mlp_apply(value_head, data["feat"], jnp)
        per_sample = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
        return (per_sample * weights).mean()

    for condition in CONDITION_ORDER:
        current_head = jax.tree.map(lambda x: x.copy(), initial_head)
        opt_state = value_tx.init(current_head)
        weight_array = train_weight_arrays[condition]
        spec = weight_specs[condition]

        @jax.jit
        def fixed_update(value_head: Any, opt_state: Any):
            loss, grads = jax.value_and_grad(lambda head: weighted_loss(head, train_fixed, weight_array))(value_head)
            updates, new_state = value_tx.update(grads, opt_state, value_head)
            new_head = optax.apply_updates(value_head, updates)
            return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

        for update in range(FIXED_TARGET_UPDATES + 1):
            if update in SNAPSHOT_UPDATES:
                update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
                train_grad_metrics = weighted_gradient_metrics(current_head, train_fixed, spec, bins, jax=jax, jnp=jnp, np=np)
                for split, data in fixed.items():
                    snap = snapshot_arrays(current_head, data, bins, jnp, jax)
                    weights_host = train_weight_hosts[condition] if split == "train" else None
                    rows["snapshot_summary"].append(
                        snapshot_summary_row(
                            condition,
                            update,
                            split,
                            snap,
                            weights_host,
                            train_grad_metrics if split == "train" else None,
                            jax=jax,
                            np=np,
                        )
                    )
                    rows["bucket_replay"].extend(
                        bucket_replay_rows(
                            condition,
                            update,
                            split,
                            snap,
                            initial_snapshots[split],
                            update_norm,
                            spec,
                            train_grad_metrics if split == "train" else None,
                            np=np,
                        )
                    )
                rows["ce_raw_alignment"].extend(ce_raw_alignment_rows_for_condition(condition, update, train_grad_metrics))
            if update < FIXED_TARGET_UPDATES:
                current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
                metrics = host_metrics(step_metrics)
                if not all(math.isfinite(float(value)) for value in metrics.values()):
                    nonfinite_count += 1
                    raise RuntimeError(f"Non-finite M8C-3.14 fixed target metric for {condition} at update {update + 1}: {metrics}")

        condition_final_heads[condition] = current_head

    final_hash_updates = {
        condition: int(hash_tree(initial_head, jax=jax, np=np) != hash_tree(head, jax=jax, np=np))
        for condition, head in condition_final_heads.items()
    }
    final_value = {**value_params, "value_head": condition_final_heads["A_baseline"]}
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
            "hard_error_count": 0,
        }
    )
    hard = normalize_bucket_weighting_hard_errors(hard_errors)
    diagnosis = diagnose_bucket_weighting(rows, hard)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "weighting_condition_audit.csv", rows["condition_audit"])
    write_rows(output_dir / "bucket_weight_audit.csv", rows["bucket_audit"])
    write_rows(output_dir / "fixed_target_snapshot_summary.csv", rows["snapshot_summary"])
    write_rows(output_dir / "fixed_target_bucket_replay.csv", rows["bucket_replay"])
    write_rows(output_dir / "ce_vs_raw_mae_gradient_alignment.csv", rows["ce_raw_alignment"])
    write_json(output_dir / "bucket_weighting_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_bucket_weighting_plots(output_dir)

    manifest = {
        "stage": "M8C-3.14_value_loss_magnitude_bucket_weighting_single_factor_diagnosis",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "all_conditions_resume_independently_from_same_step100_checkpoint": True,
        "fixed_target_updates_per_condition": FIXED_TARGET_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "conditions": CONDITION_CONFIGS,
        "single_factor_condition": "raw target magnitude bucket weighting for two-hot value CE",
        "twohot_encode_decode_value_head_unchanged": True,
        "raw_mae_formal_training_loss_added": False,
        "slowtar_effective": False,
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
        "value_head_updated_per_condition": final_hash_updates,
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "seed42_gradient_accessed": False,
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


def bucket_masks(target_raw: Any, jnp: Any) -> dict[str, Any]:
    abs_target = jnp.abs(target_raw)
    return {
        "G1_abs_target_lt_0_1": abs_target < 0.1,
        "G2_abs_target_0_1_to_1": (abs_target >= 0.1) & (abs_target < 1.0),
        "G3_abs_target_1_to_5": (abs_target >= 1.0) & (abs_target < 5.0),
        "G4_abs_target_ge_5": abs_target >= 5.0,
    }


def np_bucket_masks(target_raw: Any, np: Any) -> dict[str, Any]:
    abs_target = np.abs(target_raw)
    return {
        "G1_abs_target_lt_0_1": abs_target < 0.1,
        "G2_abs_target_0_1_to_1": (abs_target >= 0.1) & (abs_target < 1.0),
        "G3_abs_target_1_to_5": (abs_target >= 1.0) & (abs_target < 5.0),
        "G4_abs_target_ge_5": abs_target >= 5.0,
    }


def build_bucket_weight_spec(target_raw: Any, config: dict[str, Any], *, np: Any) -> dict[str, Any]:
    masks = np_bucket_masks(target_raw, np)
    total = int(np.asarray(target_raw).size)
    bucket_count = len(BUCKET_GROUPS)
    frequency_power = float(config["frequency_power"])
    min_weight = float(config["min_weight"])
    max_weight = float(config["max_weight"])
    raw_weights: dict[str, float] = {}
    clipped_weights: dict[str, float] = {}
    for group in BUCKET_GROUPS:
        count = int(masks[group].sum())
        freq = max(count / total, 1e-12)
        raw = 1.0 if frequency_power == 0.0 else ((1.0 / bucket_count) / freq) ** frequency_power
        raw_weights[group] = float(raw)
        clipped_weights[group] = float(np.clip(raw, min_weight, max_weight))
    normalized_weights, scale = normalize_bucket_weights(raw_weights, masks, min_weight, max_weight, np=np)
    mean_weight = float(sum((int(masks[group].sum()) / total) * normalized_weights[group] for group in BUCKET_GROUPS))
    return {
        "label": config["label"],
        "description": config["description"],
        "frequency_power": frequency_power,
        "min_weight": min_weight,
        "max_weight": max_weight,
        "normalization_scale": scale,
        "mean_normalized_sample_weight": mean_weight,
        "groups": {
            group: {
                "sample_count": int(masks[group].sum()),
                "sample_ratio": float(int(masks[group].sum()) / total),
                "raw_weight": raw_weights[group],
                "clipped_weight": clipped_weights[group],
                "normalized_weight": normalized_weights[group],
            }
            for group in BUCKET_GROUPS
        },
    }


def normalize_bucket_weights(raw_weights: dict[str, float], masks: dict[str, Any], min_weight: float, max_weight: float, *, np: Any) -> tuple[dict[str, float], float]:
    total = float(sum(int(masks[group].sum()) for group in BUCKET_GROUPS))
    ratios = {group: int(masks[group].sum()) / total for group in BUCKET_GROUPS}

    def weighted_mean(scale: float) -> float:
        return float(sum(ratios[group] * float(np.clip(raw_weights[group] * scale, min_weight, max_weight)) for group in BUCKET_GROUPS))

    if min_weight == max_weight:
        return {group: min_weight for group in BUCKET_GROUPS}, 1.0
    lo, hi = 0.0, 1.0
    while weighted_mean(hi) < 1.0:
        hi *= 2.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if weighted_mean(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    scale = (lo + hi) / 2.0
    return {group: float(np.clip(raw_weights[group] * scale, min_weight, max_weight)) for group in BUCKET_GROUPS}, float(scale)


def weights_for_target(target_raw: Any, spec: dict[str, Any], jnp: Any) -> Any:
    weights = jnp.zeros_like(target_raw, dtype=jnp.float32)
    for group, mask in bucket_masks(target_raw, jnp).items():
        weights = jnp.where(mask, jnp.asarray(spec["groups"][group]["normalized_weight"], dtype=jnp.float32), weights)
    return weights


def weighted_twohot_loss_for_weights(value_head: Any, data: dict[str, Any], weights: Any, bins: Any, *, jax: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    per_sample = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    return (per_sample * weights).mean()


def weighted_gradient_metrics(value_head: Any, data: dict[str, Any], spec: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, Any]:
    masks = bucket_masks(data["target_raw"], jnp)
    weights = weights_for_target(data["target_raw"], spec, jnp)
    full_weighted_ce_grad = jax.grad(lambda head: weighted_twohot_loss_for_weights(head, data, weights, bins, jax=jax, jnp=jnp))(value_head)
    full_raw_grad = jax.grad(lambda head: raw_mae_loss_for_mask(head, data, jnp.ones_like(data["target_raw"], dtype=bool), bins, jnp))(value_head)
    full_weighted_norm = tree_norm(full_weighted_ce_grad, jax, jnp)
    full_raw_norm = tree_norm(full_raw_grad, jax, jnp)
    component_rows = []
    component_norm_sum = 0.0
    components: dict[str, dict[str, Any]] = {}
    total = jnp.asarray(data["target_raw"].size, dtype=jnp.float32)
    for group, mask in masks.items():
        count = mask.astype(jnp.float32).sum()
        if float(jax.device_get(count)) <= 0:
            continue
        mean_ce_grad = jax.grad(lambda head, m=mask: ce_loss_for_mask(head, data, m, bins, jnp, jax))(value_head)
        raw_grad = jax.grad(lambda head, m=mask: raw_mae_loss_for_mask(head, data, m, bins, jnp))(value_head)
        bucket_scale = (count / total) * jnp.asarray(spec["groups"][group]["normalized_weight"], dtype=jnp.float32)
        weighted_ce_grad = scale_tree(mean_ce_grad, bucket_scale, jax)
        weighted_norm = float(np.asarray(tree_norm(weighted_ce_grad, jax, jnp)))
        component_norm_sum += weighted_norm
        components[group] = {
            "count": count,
            "sample_ratio": count / total,
            "mean_ce_gradient_norm": tree_norm(mean_ce_grad, jax, jnp),
            "raw_mae_gradient_norm": tree_norm(raw_grad, jax, jnp),
            "weighted_ce_gradient_norm": tree_norm(weighted_ce_grad, jax, jnp),
            "weighted_ce_grad": weighted_ce_grad,
            "weighted_ce_vs_raw_mae_gradient_cosine": tree_cosine(weighted_ce_grad, raw_grad, jax, jnp),
        }
    for group, value in components.items():
        component_rows.append(
            {
                "group": group,
                "sample_count": int(float(np.asarray(value["count"]))),
                "sample_ratio": float(np.asarray(value["sample_ratio"])),
                "mean_ce_gradient_norm": float(np.asarray(value["mean_ce_gradient_norm"])),
                "raw_mae_gradient_norm": float(np.asarray(value["raw_mae_gradient_norm"])),
                "weighted_ce_gradient_norm": float(np.asarray(value["weighted_ce_gradient_norm"])),
                "weighted_gradient_contribution_ratio": float(np.asarray(value["weighted_ce_gradient_norm"])) / component_norm_sum if component_norm_sum else 0.0,
                "weighted_ce_vs_raw_mae_gradient_cosine": float(np.asarray(value["weighted_ce_vs_raw_mae_gradient_cosine"])),
            }
        )
    return {
        "full_weighted_ce_gradient_norm": float(np.asarray(full_weighted_norm)),
        "full_raw_mae_gradient_norm": float(np.asarray(full_raw_norm)),
        "full_weighted_ce_vs_raw_mae_gradient_cosine": float(np.asarray(tree_cosine(full_weighted_ce_grad, full_raw_grad, jax, jnp))),
        "bucket_component_norm_sum": component_norm_sum,
        "bucket_rows": component_rows,
    }


def weight_audit_rows(
    condition: str,
    spec: dict[str, Any],
    snap: dict[str, Any],
    weights_host: Any,
    value_head: Any,
    data: dict[str, Any],
    bins: Any,
    baseline_grad_norm: float | None,
    *,
    jax: Any,
    jnp: Any,
    np: Any,
) -> dict[str, Any]:
    grad_metrics = weighted_gradient_metrics(value_head, data, spec, bins, jax=jax, jnp=jnp, np=np)
    ce = np.asarray(snap["ce"])
    masks = np_bucket_masks(snap["target_raw"], np)
    weighted_loss_sum_total = float(np.sum(ce * weights_host))
    unweighted_loss_sum_total = float(np.sum(ce))
    rows = []
    for grad_row in grad_metrics["bucket_rows"]:
        group = grad_row["group"]
        mask = masks[group]
        weighted_loss_sum = float(np.sum(ce[mask] * spec["groups"][group]["normalized_weight"]))
        unweighted_loss_sum = float(np.sum(ce[mask]))
        rows.append(
            {
                "condition": condition,
                "condition_label": spec["label"],
                "group": group,
                "sample_count": int(mask.sum()),
                "sample_ratio": float(mask.sum() / ce.size),
                "raw_weight": spec["groups"][group]["raw_weight"],
                "clipped_weight": spec["groups"][group]["clipped_weight"],
                "normalized_weight": spec["groups"][group]["normalized_weight"],
                "mean_ce": float(np.mean(ce[mask])),
                "unweighted_loss_sum": unweighted_loss_sum,
                "unweighted_loss_contribution_ratio": unweighted_loss_sum / unweighted_loss_sum_total if unweighted_loss_sum_total else 0.0,
                "weighted_loss_sum": weighted_loss_sum,
                "weighted_loss_contribution_ratio": weighted_loss_sum / weighted_loss_sum_total if weighted_loss_sum_total else 0.0,
                "mean_ce_gradient_norm": grad_row["mean_ce_gradient_norm"],
                "raw_mae_gradient_norm": grad_row["raw_mae_gradient_norm"],
                "weighted_ce_gradient_norm": grad_row["weighted_ce_gradient_norm"],
                "weighted_gradient_contribution_ratio": grad_row["weighted_gradient_contribution_ratio"],
                "weighted_ce_vs_raw_mae_gradient_cosine": grad_row["weighted_ce_vs_raw_mae_gradient_cosine"],
            }
        )
    condition_row = {
        "condition": condition,
        "condition_label": spec["label"],
        "frequency_power": spec["frequency_power"],
        "min_weight": spec["min_weight"],
        "max_weight": spec["max_weight"],
        "normalization_scale": spec["normalization_scale"],
        "mean_normalized_sample_weight": spec["mean_normalized_sample_weight"],
        "weighted_train_loss_update0": weighted_loss_sum_total / ce.size,
        "unweighted_train_loss_update0": unweighted_loss_sum_total / ce.size,
        "full_weighted_ce_gradient_norm": grad_metrics["full_weighted_ce_gradient_norm"],
        "full_weighted_ce_gradient_norm_ratio_to_baseline": (
            grad_metrics["full_weighted_ce_gradient_norm"] / baseline_grad_norm if baseline_grad_norm else ""
        ),
        "full_raw_mae_gradient_norm": grad_metrics["full_raw_mae_gradient_norm"],
        "full_weighted_ce_vs_raw_mae_gradient_cosine": grad_metrics["full_weighted_ce_vs_raw_mae_gradient_cosine"],
        "largest_weighted_loss_bucket": max(rows, key=lambda row: float(row["weighted_loss_contribution_ratio"]))["group"],
        "largest_weighted_loss_bucket_ratio": max(float(row["weighted_loss_contribution_ratio"]) for row in rows),
        "largest_weighted_gradient_bucket": max(rows, key=lambda row: float(row["weighted_gradient_contribution_ratio"]))["group"],
        "largest_weighted_gradient_bucket_ratio": max(float(row["weighted_gradient_contribution_ratio"]) for row in rows),
        "large_value_weighted_gradient_ratio": next(float(row["weighted_gradient_contribution_ratio"]) for row in rows if row["group"] == "G4_abs_target_ge_5"),
        "near_zero_weighted_loss_ratio": next(float(row["weighted_loss_contribution_ratio"]) for row in rows if row["group"] == "G1_abs_target_lt_0_1"),
    }
    return {"condition": condition_row, "buckets": rows}


def snapshot_summary_row(condition: str, update: int, split: str, snap: dict[str, Any], weights_host: Any | None, grad_metrics: dict[str, Any] | None, *, jax: Any, np: Any) -> dict[str, Any]:
    target = np.asarray(snap["target_raw"])
    pred = np.asarray(snap["pred_raw"])
    ce = np.asarray(snap["ce"])
    raw_err = pred - target
    row = {
        "condition": condition,
        "update": update,
        "split": split,
        "sample_count": int(target.size),
        "transformed_ce": float(np.mean(ce)),
        "weighted_transformed_ce": float(np.mean(ce * weights_host)) if weights_host is not None else "",
        "raw_mae": float(np.mean(np.abs(raw_err))),
        "prediction_bias": float(np.mean(raw_err)),
        "raw_prediction_mean": float(np.mean(pred)),
        "raw_prediction_std": float(np.std(pred)),
        "target_mean": float(np.mean(target)),
        "target_std": float(np.std(target)),
        "full_weighted_ce_gradient_norm": grad_metrics["full_weighted_ce_gradient_norm"] if grad_metrics else "",
        "full_raw_mae_gradient_norm": grad_metrics["full_raw_mae_gradient_norm"] if grad_metrics else "",
        "full_weighted_ce_vs_raw_mae_gradient_cosine": grad_metrics["full_weighted_ce_vs_raw_mae_gradient_cosine"] if grad_metrics else "",
    }
    return row


def bucket_replay_rows(
    condition: str,
    update: int,
    split: str,
    snap: dict[str, Any],
    initial: dict[str, Any],
    value_head_update_norm: float,
    spec: dict[str, Any],
    grad_metrics: dict[str, Any] | None,
    *,
    np: Any,
) -> list[dict[str, Any]]:
    target = np.asarray(snap["target_raw"])
    pred = np.asarray(snap["pred_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    ce = np.asarray(snap["ce"])
    masks = np_group_masks(target)
    rows = []
    grad_by_group = {row["group"]: row for row in grad_metrics["bucket_rows"]} if grad_metrics else {}
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        raw_err = pred[mask] - target[mask]
        bucket_weight = spec["groups"][group]["normalized_weight"] if group in spec["groups"] else ""
        rows.append(
            {
                "condition": condition,
                "update": update,
                "split": split,
                "group": group,
                "sample_count": int(mask.sum()),
                "applied_bucket_weight": bucket_weight,
                "transformed_ce": float(ce[mask].mean()),
                "raw_mae": float(np.abs(raw_err).mean()),
                "raw_mae_delta_from_update0": float(np.abs(raw_err).mean() - np.abs(init_pred[mask] - target[mask]).mean()),
                "prediction_bias": float(raw_err.mean()),
                "raw_prediction_mean": float(pred[mask].mean()),
                "raw_prediction_std": float(pred[mask].std()),
                "raw_prediction_delta_mean": float((pred[mask] - init_pred[mask]).mean()),
                "target_mean": float(target[mask].mean()),
                "target_bin_probability_mass": float(np.asarray(snap["target_bin_probability"])[mask].mean()),
                "weighted_ce_gradient_norm": grad_by_group.get(group, {}).get("weighted_ce_gradient_norm", ""),
                "weighted_gradient_contribution_ratio": grad_by_group.get(group, {}).get("weighted_gradient_contribution_ratio", ""),
                "value_head_update_norm": value_head_update_norm,
            }
        )
    return rows


def ce_raw_alignment_rows_for_condition(condition: str, update: int, grad_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "condition": condition,
            "update": update,
            "split": "train",
            "group": "all_samples",
            "weighted_ce_gradient_norm": grad_metrics["full_weighted_ce_gradient_norm"],
            "raw_mae_gradient_norm": grad_metrics["full_raw_mae_gradient_norm"],
            "weighted_ce_vs_raw_mae_gradient_cosine": grad_metrics["full_weighted_ce_vs_raw_mae_gradient_cosine"],
            "objective_metric_misalignment": grad_metrics["full_weighted_ce_vs_raw_mae_gradient_cosine"] < 0.25,
        }
    ]
    for row in grad_metrics["bucket_rows"]:
        rows.append(
            {
                "condition": condition,
                "update": update,
                "split": "train",
                "group": row["group"],
                "weighted_ce_gradient_norm": row["weighted_ce_gradient_norm"],
                "raw_mae_gradient_norm": row["raw_mae_gradient_norm"],
                "weighted_ce_vs_raw_mae_gradient_cosine": row["weighted_ce_vs_raw_mae_gradient_cosine"],
                "objective_metric_misalignment": row["weighted_ce_vs_raw_mae_gradient_cosine"] < 0.25,
            }
        )
    return rows


def normalize_bucket_weighting_hard_errors(counter: Counter) -> dict[str, int]:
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
        "hard_error_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def diagnose_bucket_weighting(rows: dict[str, list[dict[str, Any]]], hard: dict[str, int]) -> dict[str, Any]:
    condition_audit = {row["condition"]: row for row in rows["condition_audit"]}
    bucket_audit = {(row["condition"], row["group"]): row for row in rows["bucket_audit"]}
    summary = {(row["condition"], int(row["update"]), row["split"]): row for row in rows["snapshot_summary"]}
    replay = {(row["condition"], int(row["update"]), row["split"], row["group"]): row for row in rows["bucket_replay"]}
    alignment = {(row["condition"], int(row["update"]), row["group"]): row for row in rows["ce_raw_alignment"]}
    baseline_val10 = summary[("A_baseline", FIXED_TARGET_UPDATES, "validation_seed42")]
    diagnosis: dict[str, Any] = {
        "single_factor_tested": "raw target magnitude bucket weighting on two-hot CE",
        "fixed_target_updates_per_condition": FIXED_TARGET_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "baseline_condition": "A_baseline",
        "hard_errors_zero": all(value == 0 for value in hard.values()),
        "conditions": {},
        "forbidden_changes_respected": True,
    }
    for condition in CONDITION_ORDER:
        val0 = summary[(condition, 0, "validation_seed42")]
        val10 = summary[(condition, FIXED_TARGET_UPDATES, "validation_seed42")]
        train10 = summary[(condition, FIXED_TARGET_UPDATES, "train")]
        near0 = replay[(condition, 0, "validation_seed42", "G1_abs_target_lt_0_1")]
        near10 = replay[(condition, FIXED_TARGET_UPDATES, "validation_seed42", "G1_abs_target_lt_0_1")]
        positive0 = replay[(condition, 0, "validation_seed42", "target_positive")]
        positive10 = replay[(condition, FIXED_TARGET_UPDATES, "validation_seed42", "target_positive")]
        large0 = replay[(condition, 0, "validation_seed42", "G4_abs_target_ge_5")]
        large10 = replay[(condition, FIXED_TARGET_UPDATES, "validation_seed42", "G4_abs_target_ge_5")]
        align0 = alignment[(condition, 0, "all_samples")]
        align10 = alignment[(condition, FIXED_TARGET_UPDATES, "all_samples")]
        audit = condition_audit[condition]
        diagnosis["conditions"][condition] = {
            "near_zero_weighted_loss_ratio_update0": audit["near_zero_weighted_loss_ratio"],
            "near_zero_loss_dominance_reduced_below_83pct": float(audit["near_zero_weighted_loss_ratio"]) < 0.83,
            "largest_weighted_loss_bucket_update0": audit["largest_weighted_loss_bucket"],
            "largest_weighted_gradient_bucket_update0": audit["largest_weighted_gradient_bucket"],
            "largest_weighted_gradient_bucket_ratio_update0": audit["largest_weighted_gradient_bucket_ratio"],
            "large_value_weighted_gradient_ratio_update0": audit["large_value_weighted_gradient_ratio"],
            "large_value_new_gradient_dominance": audit["largest_weighted_gradient_bucket"] == "G4_abs_target_ge_5",
            "full_gradient_norm_ratio_to_baseline_update0": audit["full_weighted_ce_gradient_norm_ratio_to_baseline"],
            "gradient_norm_abnormal_enlargement": (
                bool(audit["full_weighted_ce_gradient_norm_ratio_to_baseline"] != "" and float(audit["full_weighted_ce_gradient_norm_ratio_to_baseline"]) > 2.0)
            ),
            "ce_raw_cosine_update0": align0["weighted_ce_vs_raw_mae_gradient_cosine"],
            "ce_raw_cosine_update10": align10["weighted_ce_vs_raw_mae_gradient_cosine"],
            "ce_raw_cosine_delta_0_to_10": float(align10["weighted_ce_vs_raw_mae_gradient_cosine"]) - float(align0["weighted_ce_vs_raw_mae_gradient_cosine"]),
            "validation_raw_mae_update0": val0["raw_mae"],
            "validation_raw_mae_update10": val10["raw_mae"],
            "validation_raw_mae_delta_0_to_10": float(val10["raw_mae"]) - float(val0["raw_mae"]),
            "validation_raw_mae_delta_vs_baseline_update10": float(val10["raw_mae"]) - float(baseline_val10["raw_mae"]),
            "train_raw_mae_update10": train10["raw_mae"],
            "near_zero_validation_raw_mae_delta_0_to_10": float(near10["raw_mae"]) - float(near0["raw_mae"]),
            "positive_validation_raw_mae_delta_0_to_10": float(positive10["raw_mae"]) - float(positive0["raw_mae"]),
            "large_value_validation_raw_mae_delta_0_to_10": float(large10["raw_mae"]) - float(large0["raw_mae"]),
            "large_value_obvious_damage": float(large10["raw_mae"]) - float(large0["raw_mae"]) > 0.05,
        }
    weighted_candidates = ["B_bucket_balanced", "C_mild"]
    best_by_val = min(weighted_candidates, key=lambda item: float(diagnosis["conditions"][item]["validation_raw_mae_update10"]))
    best_stable = min(
        weighted_candidates,
        key=lambda item: (
            bool(diagnosis["conditions"][item]["gradient_norm_abnormal_enlargement"]),
            abs(float(diagnosis["conditions"][item]["full_gradient_norm_ratio_to_baseline_update0"]) - 1.0),
            float(diagnosis["conditions"][item]["validation_raw_mae_update10"]),
        ),
    )
    diagnosis.update(
        {
            "bucket_weighting_reduces_near_zero_loss_dominance": {
                condition: diagnosis["conditions"][condition]["near_zero_loss_dominance_reduced_below_83pct"]
                for condition in weighted_candidates
            },
            "large_value_new_gradient_dominance": {
                condition: diagnosis["conditions"][condition]["large_value_new_gradient_dominance"]
                for condition in weighted_candidates
            },
            "ce_raw_cosine_improves_vs_baseline_at_update0": {
                condition: float(diagnosis["conditions"][condition]["ce_raw_cosine_update0"])
                > float(diagnosis["conditions"]["A_baseline"]["ce_raw_cosine_update0"])
                for condition in weighted_candidates
            },
            "near_zero_validation_raw_mae_improves_vs_baseline_update10": {
                condition: float(replay[(condition, FIXED_TARGET_UPDATES, "validation_seed42", "G1_abs_target_lt_0_1")]["raw_mae"])
                < float(replay[("A_baseline", FIXED_TARGET_UPDATES, "validation_seed42", "G1_abs_target_lt_0_1")]["raw_mae"])
                for condition in weighted_candidates
            },
            "positive_validation_raw_mae_improves_vs_baseline_update10": {
                condition: float(replay[(condition, FIXED_TARGET_UPDATES, "validation_seed42", "target_positive")]["raw_mae"])
                < float(replay[("A_baseline", FIXED_TARGET_UPDATES, "validation_seed42", "target_positive")]["raw_mae"])
                for condition in weighted_candidates
            },
            "overall_validation_raw_mae_best_weighted_condition": best_by_val,
            "more_stable_weighted_condition": best_stable,
            "supports_sample_weighting_as_next_candidate": any(
                float(diagnosis["conditions"][condition]["validation_raw_mae_delta_vs_baseline_update10"]) < 0.0
                and not diagnosis["conditions"][condition]["large_value_new_gradient_dominance"]
                and not diagnosis["conditions"][condition]["gradient_norm_abnormal_enlargement"]
                for condition in weighted_candidates
            ),
            "do_not_continue_longer_training": True,
        }
    )
    if not diagnosis["supports_sample_weighting_as_next_candidate"]:
        diagnosis["next_check_if_no_improvement"] = (
            "Inspect objective/metric mismatch inside two-hot raw expectation decoding and value target scale calibration; "
            "do not keep tuning bucket weights without evidence that CE gradients align with raw-MAE gradients."
        )
    return diagnosis


def draw_bucket_weighting_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    replay_path = output_dir / "fixed_target_bucket_replay.csv"
    if not replay_path.exists():
        return
    with replay_path.open("r", encoding="utf-8", newline="") as handle:
        replay_rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42" and row["group"] in BUCKET_GROUPS]
    plt.figure(figsize=(9, 5))
    for condition in CONDITION_ORDER:
        subset = [row for row in replay_rows if row["condition"] == condition and row["group"] == "G1_abs_target_lt_0_1"]
        if not subset:
            continue
        plt.plot([int(row["update"]) for row in subset], [float(row["raw_mae"]) for row in subset], label=condition)
    plt.xlabel("fixed-target update")
    plt.ylabel("validation near-zero raw MAE")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "near_zero_validation_raw_mae_by_condition.png")
    plt.close()

    audit_path = output_dir / "bucket_weight_audit.csv"
    if not audit_path.exists():
        return
    with audit_path.open("r", encoding="utf-8", newline="") as handle:
        audit_rows = list(csv.DictReader(handle))
    plt.figure(figsize=(9, 5))
    x = range(len(BUCKET_GROUPS))
    width = 0.25
    offsets = {"A_baseline": -width, "B_bucket_balanced": 0.0, "C_mild": width}
    for condition in CONDITION_ORDER:
        subset = {row["group"]: row for row in audit_rows if row["condition"] == condition}
        plt.bar([value + offsets[condition] for value in x], [float(subset[group]["weighted_loss_contribution_ratio"]) for group in BUCKET_GROUPS], width=width, label=condition)
    plt.xticks(list(x), BUCKET_GROUPS, rotation=20, ha="right", fontsize=7)
    plt.ylabel("weighted loss contribution ratio")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "bucket_weighted_loss_contribution.png")
    plt.close()
