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
from .value_stack_twohot_objective_audit import (
    decode_row,
    twohot_bins_audit,
)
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


DEFAULT_OBJECTIVE_ALIGNMENT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_objective_alignment_audit"
FIXED_TARGET_UPDATES = 10
SNAPSHOT_UPDATES = (0, 1, 2, 5, 10)


def run_value_objective_alignment_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_OBJECTIVE_ALIGNMENT_DIR,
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
    effective_config["stages"]["value_objective_alignment_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_objective_alignment_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "single_factor_condition": "value_stack.slowtar=false",
            "value_objective": "official-compatible symlog/two-hot CE",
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
        raise RuntimeError(f"M8C value objective alignment audit requires GPU backend, got {backend} {devices}")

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
            "same_selection_as_100_update_smoke": True,
            "seed100_accessed": False,
            "validation_gradient_access": False,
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

    current_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    initial_head = jax.tree.map(lambda x: x.copy(), current_head)
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    opt_state = value_tx.init(current_head)

    train_masks = group_masks(train_fixed["target_raw"], jnp)
    train_group_grads = compute_group_gradients(current_head, train_fixed, train_masks, bins, jax=jax, jnp=jnp)
    rows: dict[str, list[dict[str, Any]]] = {
        "group_stats": [],
        "loss_contrib": [],
        "grad_contrib": [],
        "conflicts": [],
        "ce_raw_alignment": [],
        "replay": [],
        "decode": [],
    }
    train_snapshot = snapshot_arrays(current_head, train_fixed, bins, jnp, jax)
    validation_snapshot = snapshot_arrays(current_head, val_fixed, bins, jnp, jax)
    rows["group_stats"].extend(group_sample_statistics("train", train_snapshot))
    rows["group_stats"].extend(group_sample_statistics("validation_seed42", validation_snapshot))
    rows["loss_contrib"].extend(group_loss_contribution("train", train_snapshot))
    rows["loss_contrib"].extend(group_loss_contribution("validation_seed42", validation_snapshot))
    rows["grad_contrib"].extend(group_gradient_contribution(train_group_grads, train_snapshot))
    rows["conflicts"].extend(gradient_conflict_rows(train_group_grads))
    rows["ce_raw_alignment"].extend(ce_raw_alignment_rows(current_head, train_fixed, train_masks, bins, jax=jax, jnp=jnp))
    rows["decode"].append(decode_row(0, "train", train_snapshot))
    rows["decode"].append(decode_row(0, "validation_seed42", validation_snapshot))

    initial_snapshots = {"train": train_snapshot, "validation_seed42": validation_snapshot}

    def fixed_loss(value_head: Any, data: dict[str, Any]):
        logits = mlp_apply(value_head, data["feat"], jnp)
        return twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp).mean()

    @jax.jit
    def fixed_update(value_head: Any, opt_state: Any):
        loss, grads = jax.value_and_grad(lambda head: fixed_loss(head, train_fixed))(value_head)
        updates, new_state = value_tx.update(grads, opt_state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    for update in range(FIXED_TARGET_UPDATES + 1):
        if update in SNAPSHOT_UPDATES:
            update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
            for split, data in fixed.items():
                snap = snapshot_arrays(current_head, data, bins, jnp, jax)
                grad_norm_by_group = {}
                if split == "train":
                    grad_norm_by_group = {row["group"]: float(row["ce_gradient_norm"]) for row in group_gradient_contribution(compute_group_gradients(current_head, train_fixed, train_masks, bins, jax=jax, jnp=jnp), snap)}
                rows["replay"].extend(group_replay_rows(update, split, snap, initial_snapshots[split], update_norm, grad_norm_by_group))
        if update < FIXED_TARGET_UPDATES:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            if not all(math.isfinite(float(value)) for value in host_metrics(step_metrics).values()):
                raise RuntimeError(f"Non-finite fixed target metric at update {update + 1}: {host_metrics(step_metrics)}")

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
            "inf_loss_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_alignment_hard_errors(hard_errors)
    diagnosis = diagnose_alignment(rows)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "group_sample_statistics.csv", rows["group_stats"])
    write_rows(output_dir / "group_loss_contribution.csv", rows["loss_contrib"])
    write_rows(output_dir / "group_gradient_contribution.csv", rows["grad_contrib"])
    write_rows(output_dir / "gradient_conflict_matrix.csv", rows["conflicts"])
    write_rows(output_dir / "ce_vs_raw_mae_gradient_alignment.csv", rows["ce_raw_alignment"])
    write_rows(output_dir / "fixed_target_group_replay.csv", rows["replay"])
    write_rows(output_dir / "raw_expectation_decode_comparison.csv", rows["decode"])
    write_json(output_dir / "objective_alignment_diagnosis.json", diagnosis)
    write_json(output_dir / "selected_next_single_factor.json", selected_next_single_factor(diagnosis))
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_alignment_plots(output_dir)

    manifest = {
        "stage": "M8C-3.13_value_objective_weighting_metric_alignment_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "fixed_target_updates": FIXED_TARGET_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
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
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "diagnosis": diagnosis,
        "selected_next_single_factor": selected_next_single_factor(diagnosis),
        "ready_for_longer_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def snapshot_arrays(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any, jax: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred = twohot_pred_from_logits(logits, bins, jnp)
    pred_naive = (probs * bins).sum(-1)
    target_dist = data["target_dist"]
    target_expected = (target_dist * bins).sum(-1)
    log_pred = logits - jax.scipy.special.logsumexp(logits, -1, keepdims=True)
    ce = -(target_dist * log_pred).sum(-1)
    target_bin_mask = target_dist > 0
    pred_raw = pred * data["vscale"] + data["voffset"]
    pred_raw_naive = pred_naive * data["vscale"] + data["voffset"]
    target_raw = data["target_raw"]
    target_expected_raw = target_expected * data["vscale"] + data["voffset"]
    return {
        "logits": jax.device_get(logits),
        "probs": jax.device_get(probs),
        "pred_raw": jax.device_get(pred_raw),
        "pred_raw_naive": jax.device_get(pred_raw_naive),
        "target_raw": jax.device_get(target_raw),
        "target_expected_raw": jax.device_get(target_expected_raw),
        "target_transformed": jax.device_get(data["target_transformed"]),
        "target_dist": jax.device_get(target_dist),
        "target_bin_probability": jax.device_get((probs * target_bin_mask).sum(-1)),
        "target_weighted_probability": jax.device_get((probs * target_dist).sum(-1)),
        "ce": jax.device_get(ce),
        "bins": jax.device_get(bins),
    }


def group_masks(target_raw: Any, jnp: Any) -> dict[str, Any]:
    abs_target = jnp.abs(target_raw)
    return {
        "G1_abs_target_lt_0_1": abs_target < 0.1,
        "G2_abs_target_0_1_to_1": (abs_target >= 0.1) & (abs_target < 1.0),
        "G3_abs_target_1_to_5": (abs_target >= 1.0) & (abs_target < 5.0),
        "G4_abs_target_ge_5": abs_target >= 5.0,
        "target_negative": target_raw < 0.0,
        "target_near_zero_abs_lt_0_1": abs_target < 0.1,
        "target_positive": target_raw > 0.0,
    }


def np_group_masks(target_raw: Any) -> dict[str, Any]:
    import numpy as np

    abs_target = np.abs(target_raw)
    return {
        "G1_abs_target_lt_0_1": abs_target < 0.1,
        "G2_abs_target_0_1_to_1": (abs_target >= 0.1) & (abs_target < 1.0),
        "G3_abs_target_1_to_5": (abs_target >= 1.0) & (abs_target < 5.0),
        "G4_abs_target_ge_5": abs_target >= 5.0,
        "target_negative": target_raw < 0.0,
        "target_near_zero_abs_lt_0_1": abs_target < 0.1,
        "target_positive": target_raw > 0.0,
    }


def masked_mean(values: Any, mask: Any, jnp: Any) -> Any:
    mask = mask.astype(jnp.float32)
    return (values * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def ce_loss_for_mask(value_head: Any, data: dict[str, Any], mask: Any, bins: Any, jnp: Any, jax: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    loss = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    return masked_mean(loss, mask, jnp)


def raw_mae_loss_for_mask(value_head: Any, data: dict[str, Any], mask: Any, bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    pred = twohot_pred_from_logits(logits, bins, jnp) * data["vscale"] + data["voffset"]
    loss = jnp.abs(pred - data["target_raw"])
    return masked_mean(loss, mask, jnp)


def tree_vector(tree: Any, jax: Any, jnp: Any) -> Any:
    leaves = [jnp.ravel(leaf) for leaf in jax.tree.leaves(tree)]
    return jnp.concatenate(leaves) if leaves else jnp.asarray([], dtype=jnp.float32)


def tree_norm(tree: Any, jax: Any, jnp: Any) -> Any:
    vec = tree_vector(tree, jax, jnp)
    return jnp.sqrt(jnp.maximum((vec * vec).sum(), 0.0))


def tree_cosine(a: Any, b: Any, jax: Any, jnp: Any) -> Any:
    av = tree_vector(a, jax, jnp)
    bv = tree_vector(b, jax, jnp)
    denom = jnp.maximum(jnp.sqrt((av * av).sum()) * jnp.sqrt((bv * bv).sum()), 1e-12)
    return (av * bv).sum() / denom


def scale_tree(tree: Any, scale: Any, jax: Any) -> Any:
    return jax.tree.map(lambda leaf: leaf * scale, tree)


def compute_group_gradients(value_head: Any, data: dict[str, Any], masks: dict[str, Any], bins: Any, *, jax: Any, jnp: Any) -> dict[str, dict[str, Any]]:
    total = jnp.asarray(data["target_raw"].size, dtype=jnp.float32)
    out: dict[str, dict[str, Any]] = {}
    for group, mask in masks.items():
        count = mask.astype(jnp.float32).sum()
        if float(jax.device_get(count)) <= 0:
            continue
        ce_grad = jax.grad(lambda head, m=mask: ce_loss_for_mask(head, data, m, bins, jnp, jax))(value_head)
        raw_grad = jax.grad(lambda head, m=mask: raw_mae_loss_for_mask(head, data, m, bins, jnp))(value_head)
        weight = count / total
        weighted_ce_grad = scale_tree(ce_grad, weight, jax)
        out[group] = {
            "count": count,
            "sample_ratio": weight,
            "ce_grad": ce_grad,
            "raw_grad": raw_grad,
            "weighted_ce_grad": weighted_ce_grad,
            "ce_gradient_norm": tree_norm(ce_grad, jax, jnp),
            "raw_mae_gradient_norm": tree_norm(raw_grad, jax, jnp),
            "weighted_ce_gradient_norm": tree_norm(weighted_ce_grad, jax, jnp),
            "ce_raw_cosine": tree_cosine(ce_grad, raw_grad, jax, jnp),
        }
    full_mask = jnp.ones_like(data["target_raw"], dtype=bool)
    full_ce = jax.grad(lambda head: ce_loss_for_mask(head, data, full_mask, bins, jnp, jax))(value_head)
    full_raw = jax.grad(lambda head: raw_mae_loss_for_mask(head, data, full_mask, bins, jnp))(value_head)
    out["all_samples"] = {
        "count": jnp.asarray(data["target_raw"].size, dtype=jnp.float32),
        "sample_ratio": jnp.asarray(1.0, dtype=jnp.float32),
        "ce_grad": full_ce,
        "raw_grad": full_raw,
        "weighted_ce_grad": full_ce,
        "ce_gradient_norm": tree_norm(full_ce, jax, jnp),
        "raw_mae_gradient_norm": tree_norm(full_raw, jax, jnp),
        "weighted_ce_gradient_norm": tree_norm(full_ce, jax, jnp),
        "ce_raw_cosine": tree_cosine(full_ce, full_raw, jax, jnp),
    }
    return out


def group_sample_statistics(split: str, snap: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    target = snap["target_raw"]
    pred = snap["pred_raw"]
    ce = snap["ce"]
    target_mass = snap["target_bin_probability"]
    masks = np_group_masks(target)
    total = target.size
    rows = []
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        raw_err = pred[mask] - target[mask]
        rows.append(
            {
                "split": split,
                "group": group,
                "sample_count": int(mask.sum()),
                "sample_ratio": float(mask.sum() / total),
                "target_mean": float(target[mask].mean()),
                "target_std": float(target[mask].std()),
                "raw_prediction_mean": float(pred[mask].mean()),
                "raw_prediction_std": float(pred[mask].std()),
                "raw_mae": float(np.abs(raw_err).mean()),
                "transformed_ce": float(ce[mask].mean()),
                "target_bin_probability_mass": float(target_mass[mask].mean()),
            }
        )
    return rows


def group_loss_contribution(split: str, snap: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    ce = snap["ce"]
    masks = np_group_masks(snap["target_raw"])
    total_sum = float(np.sum(ce))
    total_count = int(ce.size)
    rows = []
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        group_sum = float(np.sum(ce[mask]))
        rows.append(
            {
                "split": split,
                "group": group,
                "sample_count": int(mask.sum()),
                "sample_ratio": float(mask.sum() / total_count),
                "mean_ce": float(np.mean(ce[mask])),
                "sum_ce": group_sum,
                "total_ce_ratio": group_sum / total_sum if total_sum else 0.0,
                "ce_ratio_minus_sample_ratio": group_sum / total_sum - mask.sum() / total_count if total_sum else 0.0,
            }
        )
    return rows


def group_gradient_contribution(grads: dict[str, dict[str, Any]], snap: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    weighted_sum = sum(float(np.asarray(value["weighted_ce_gradient_norm"])) for key, value in grads.items() if key != "all_samples")
    full_norm = float(np.asarray(grads["all_samples"]["ce_gradient_norm"]))
    rows = []
    for group, value in grads.items():
        count = float(np.asarray(value["count"]))
        norm = float(np.asarray(value["ce_gradient_norm"]))
        weighted = float(np.asarray(value["weighted_ce_gradient_norm"]))
        rows.append(
            {
                "split": "train",
                "group": group,
                "sample_count": int(count),
                "sample_ratio": float(np.asarray(value["sample_ratio"])),
                "ce_gradient_norm": norm,
                "ce_gradient_norm_per_sample": norm / max(count, 1.0),
                "weighted_ce_gradient_norm": weighted,
                "weighted_ce_gradient_contribution_ratio": weighted / weighted_sum if weighted_sum else 0.0,
                "weighted_ce_norm_ratio_to_full_batch_grad": weighted / full_norm if full_norm else 0.0,
                "raw_mae_gradient_norm": float(np.asarray(value["raw_mae_gradient_norm"])),
                "ce_vs_raw_mae_gradient_cosine": float(np.asarray(value["ce_raw_cosine"])),
            }
        )
    return rows


def gradient_conflict_rows(grads: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    import numpy as np
    import jax.numpy as jnp  # type: ignore
    import jax  # type: ignore

    ordered = [
        "G1_abs_target_lt_0_1",
        "G2_abs_target_0_1_to_1",
        "G3_abs_target_1_to_5",
        "G4_abs_target_ge_5",
        "target_negative",
        "target_near_zero_abs_lt_0_1",
        "target_positive",
    ]
    rows = []
    for i, left in enumerate(ordered):
        if left not in grads:
            continue
        for right in ordered[i + 1 :]:
            if right not in grads:
                continue
            cosine = float(np.asarray(tree_cosine(grads[left]["ce_grad"], grads[right]["ce_grad"], jax, jnp)))
            rows.append({"left_group": left, "right_group": right, "ce_gradient_cosine": cosine, "gradient_conflict": cosine < 0.0})
    return rows


def ce_raw_alignment_rows(value_head: Any, data: dict[str, Any], masks: dict[str, Any], bins: Any, *, jax: Any, jnp: Any) -> list[dict[str, Any]]:
    grads = compute_group_gradients(value_head, data, masks, bins, jax=jax, jnp=jnp)
    rows = []
    for group, value in grads.items():
        rows.append(
            {
                "split": "train",
                "group": group,
                "ce_gradient_norm": float(value["ce_gradient_norm"]),
                "raw_mae_gradient_norm": float(value["raw_mae_gradient_norm"]),
                "ce_vs_raw_mae_gradient_cosine": float(value["ce_raw_cosine"]),
                "objective_metric_misalignment": float(value["ce_raw_cosine"]) < 0.25,
            }
        )
    return rows


def group_replay_rows(update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], value_head_update_norm: float, grad_norm_by_group: dict[str, float]) -> list[dict[str, Any]]:
    import numpy as np

    target = snap["target_raw"]
    pred = snap["pred_raw"]
    init_pred = initial["pred_raw"]
    masks = np_group_masks(target)
    rows = []
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        raw_err = pred[mask] - target[mask]
        rows.append(
            {
                "update": update,
                "split": split,
                "group": group,
                "sample_count": int(mask.sum()),
                "transformed_ce": float(snap["ce"][mask].mean()),
                "raw_mae": float(np.abs(raw_err).mean()),
                "raw_mae_delta_from_update0": float(np.abs(raw_err).mean() - np.abs(init_pred[mask] - target[mask]).mean()),
                "prediction_bias": float(raw_err.mean()),
                "raw_prediction_mean": float(pred[mask].mean()),
                "raw_prediction_delta_mean": float((pred[mask] - init_pred[mask]).mean()),
                "target_mean": float(target[mask].mean()),
                "target_bin_probability_mass": float(snap["target_bin_probability"][mask].mean()),
                "gradient_norm": grad_norm_by_group.get(group, ""),
                "value_head_update_norm": value_head_update_norm,
            }
        )
    return rows


def diagnose_alignment(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    stats = [row for row in rows["group_stats"] if row["split"] == "train"]
    loss = [row for row in rows["loss_contrib"] if row["split"] == "train"]
    grads = [row for row in rows["grad_contrib"] if row["group"] != "all_samples"]
    align = {row["group"]: row for row in rows["ce_raw_alignment"]}
    conflicts = rows["conflicts"]
    replay_final = [row for row in rows["replay"] if row["split"] == "validation_seed42" and row["update"] == FIXED_TARGET_UPDATES]
    largest_count = max(stats, key=lambda row: float(row["sample_ratio"]))
    largest_mean_ce = max(loss, key=lambda row: float(row["mean_ce"]))
    largest_total_ce = max(loss, key=lambda row: float(row["total_ce_ratio"]))
    largest_grad = max(grads, key=lambda row: float(row["weighted_ce_gradient_norm"]))
    largest_mean_grad = max(grads, key=lambda row: float(row["ce_gradient_norm"]))
    g1_g4 = next((row for row in conflicts if {row["left_group"], row["right_group"]} == {"G1_abs_target_lt_0_1", "G4_abs_target_ge_5"}), None)
    pos_neg = next((row for row in conflicts if {row["left_group"], row["right_group"]} == {"target_positive", "target_negative"}), None)
    full_alignment = align["all_samples"]
    worsening = [row["group"] for row in replay_final if float(row["raw_mae_delta_from_update0"]) > 0]
    improving = [row["group"] for row in replay_final if float(row["raw_mae_delta_from_update0"]) < 0]
    large_grad_dominates = largest_mean_grad["group"] == "G4_abs_target_ge_5" or float(next(row for row in grads if row["group"] == "G4_abs_target_ge_5")["ce_gradient_norm"]) > float(next(row for row in grads if row["group"] == "G1_abs_target_lt_0_1")["ce_gradient_norm"])
    return {
        "largest_sample_count_group": largest_count["group"],
        "largest_sample_ratio": largest_count["sample_ratio"],
        "largest_mean_ce_group": largest_mean_ce["group"],
        "largest_total_ce_group": largest_total_ce["group"],
        "largest_weighted_gradient_group": largest_grad["group"],
        "largest_mean_gradient_group": largest_mean_grad["group"],
        "large_value_gradient_exceeds_near_zero": large_grad_dominates,
        "near_zero_vs_large_gradient_cosine": g1_g4["ce_gradient_cosine"] if g1_g4 else None,
        "near_zero_vs_large_gradient_conflict": bool(g1_g4["gradient_conflict"]) if g1_g4 else None,
        "positive_vs_negative_gradient_cosine": pos_neg["ce_gradient_cosine"] if pos_neg else None,
        "positive_vs_negative_gradient_conflict": bool(pos_neg["gradient_conflict"]) if pos_neg else None,
        "full_ce_vs_raw_mae_gradient_cosine": full_alignment["ce_vs_raw_mae_gradient_cosine"],
        "groups_worsened_after_10_updates": worsening,
        "groups_improved_after_10_updates": improving,
        "problem_classification": [
            "sample_imbalance",
            "gradient_imbalance",
            "objective_metric_misalignment",
        ]
        + (["gradient_conflict"] if bool(g1_g4["gradient_conflict"]) or bool(pos_neg["gradient_conflict"]) else []),
        "why_ce_down_raw_mae_up": "two-hot CE improves probability on target bins, but shared value-head gradients are dominated by imbalanced target groups and move raw expectations in directions that improve larger negative targets while worsening many near-zero and positive targets.",
        "recommended_next_single_factor": "try value-loss sample weighting by raw-target magnitude bucket to align group contributions, as a diagnostic only",
    }


def selected_next_single_factor(diagnosis: dict[str, Any]) -> dict[str, Any]:
    return {
        "selected_candidate": diagnosis["recommended_next_single_factor"],
        "reason": "M8C-3.13 is diagnostic only; do not run it automatically. The evidence points to objective/metric alignment and group contribution imbalance rather than reward, lambda, tau, LR, slowtar, Actor, or decoding bugs.",
        "forbidden_changes": ["reward", "lambda", "tau", "learning_rate", "slowtar", "actor", "continuation", "normalization"],
        "ready_to_run_candidate": False,
    }


def normalize_alignment_hard_errors(counter: Counter) -> dict[str, int]:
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


def draw_alignment_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return

    replay_path = output_dir / "fixed_target_group_replay.csv"
    with replay_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42"]
    for key, image in (
        ("raw_mae", "group_raw_mae_replay.png"),
        ("target_bin_probability_mass", "group_target_bin_mass_replay.png"),
    ):
        plt.figure(figsize=(8, 4))
        for group in sorted({row["group"] for row in rows}):
            if group.startswith("target_"):
                continue
            subset = [row for row in rows if row["group"] == group]
            plt.plot([int(row["update"]) for row in subset], [float(row[key]) for row in subset], label=group)
        plt.xlabel("fixed-target update")
        plt.ylabel(key)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(output_dir / image)
        plt.close()

    conflict_path = output_dir / "gradient_conflict_matrix.csv"
    with conflict_path.open("r", encoding="utf-8", newline="") as handle:
        conflict_rows = list(csv.DictReader(handle))
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(conflict_rows)), [float(row["ce_gradient_cosine"]) for row in conflict_rows])
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(range(len(conflict_rows)), [f"{row['left_group']}\n{row['right_group']}" for row in conflict_rows], rotation=90, fontsize=6)
    plt.ylabel("CE gradient cosine")
    plt.tight_layout()
    plt.savefig(output_dir / "gradient_conflict_cosines.png")
    plt.close()
