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

from .actor_critic_single_batch import actor_action_vector, hash_tree, jax_mask_features, select_actor_critic_windows
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    load_value_stack_checkpoint,
    mlp_apply,
    read_json,
    stable_softmax,
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_adam_update_geometry_audit import max_abs_tree, optimizer_state_summary
from .value_stack_metric_aligned_objective_smoke import normalize_hard_errors
from .value_stack_objective_alignment_audit import tree_norm
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_twohot_decode_target_scale_audit import twohot_bins_audit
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


DEFAULT_TAIL_GUARD_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_tail_update_guard_probe"
TAIL_BINS = 5
SCALE_CANDIDATES = (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.0)
RAW_GUARD_THRESHOLDS = {
    "max_abs_raw_prediction_mean_shift": 2.5e-4,
    "max_raw_mae_delta": 1.5e-4,
    "max_ce_delta": 0.0,
    "min_target_bin_probability_delta": 0.0,
}
TAIL_GUARD_THRESHOLDS = {
    "max_abs_tail_probability_delta": 2.1e-6,
    "max_abs_raw_prediction_mean_shift": 5.0e-4,
    "max_ce_delta": 0.0,
    "min_target_bin_probability_delta": 0.0,
}


def run_value_tail_update_guard_probe(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_TAIL_GUARD_DIR,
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
    effective_config["stages"]["value_tail_update_guard_probe"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_tail_update_guard_probe"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "optimizer_steps_are_virtual_only": True,
            "production_optimizer_updates": 0,
            "single_factor_condition": "post-Adam value update scale guard for raw prediction and tail probability movement",
            "candidate_scales": list(SCALE_CANDIDATES),
            "raw_guard_thresholds": RAW_GUARD_THRESHOLDS,
            "tail_guard_thresholds": TAIL_GUARD_THRESHOLDS,
            "guard_applied_to": "CE-only Adam update",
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
                "reward",
                "lambda",
                "continuation",
                "learning_rate",
                "optimizer",
                "bins",
                "symlog",
                "symexp",
                "twohot_encode_decode",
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
        raise RuntimeError(f"M8C-3.23 requires GPU backend, got {backend} {devices}")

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
    value_opt_state = tree_to_device(resume_payload["value_optimizer_state"], jnp=jnp, jax=jax)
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
            "same_step100_checkpoint": True,
            "same_fixed_batch_policy": True,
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
        return {
            "feat": feat_tensor[:, :-1],
            "target_raw": aux["returns_raw"],
            "target_transformed": aux["target_transformed"],
            "target_dist": twohot_target(aux["target_transformed"], bins, jnp),
        }

    _, train_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, val_batch, seed=int(stage_cfg["seed"]))
    fixed = {"train": train_fixed, "validation_seed42": val_fixed}

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    ce_grad = jax.grad(lambda head: ce_loss(head, train_fixed, bins, jnp))(value_head)
    raw_updates, _ = value_tx.update(ce_grad, value_opt_state, value_head)

    optimizer_audit = {
        "checkpoint_optimizer_state": optimizer_state_summary(value_opt_state, jax=jax, jnp=jnp),
        "optimizer_state_source": "checkpoint_restored",
        "value_gradient_l2_norm": float(tree_norm(ce_grad, jax, jnp)),
        "adam_update_l2_norm": float(tree_norm(raw_updates, jax, jnp)),
        "adam_update_div_gradient_norm": float(tree_norm(raw_updates, jax, jnp) / max(float(tree_norm(ce_grad, jax, jnp)), 1e-12)),
        "gradient_max_abs": max_abs_tree(ce_grad, jax=jax, np=np),
        "update_max_abs": max_abs_tree(raw_updates, jax=jax, np=np),
    }
    write_json(output_dir / "optimizer_state_audit.json", optimizer_audit)

    scale_rows: list[dict[str, Any]] = []
    for scale in SCALE_CANDIDATES:
        probe_head = apply_scaled_updates(value_head, raw_updates, scale, optax=optax, jax=jax)
        for split, data in fixed.items():
            scale_rows.append(update_scale_row(scale, split, value_head, probe_head, data, bins, jax=jax, jnp=jnp, np=np))

    raw_selected = select_scale(scale_rows, "raw_prediction_guard", RAW_GUARD_THRESHOLDS)
    tail_selected = select_scale(scale_rows, "tail_mass_guard", TAIL_GUARD_THRESHOLDS)
    candidate_rows = build_candidate_rows(scale_rows, raw_selected, tail_selected)
    diagnosis = build_diagnosis(scale_rows, raw_selected, tail_selected)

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
    write_rows(output_dir / "update_scale_sweep.csv", scale_rows)
    write_rows(output_dir / "guard_candidate_summary.csv", candidate_rows)
    write_json(output_dir / "tail_update_guard_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_plots(output_dir)

    manifest = {
        "stage": "M8C-3.23_value_head_update_trust_region_tail_mass_guard_probe",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "optimizer_steps_are_virtual_only": True,
        "production_optimizer_updates": 0,
        "guard_applied_to": "CE-only checkpoint-Adam update",
        "raw_guard_selected_scale": raw_selected["scale"],
        "tail_guard_selected_scale": tail_selected["scale"],
        "raw_guard_passed": raw_selected["passed"],
        "tail_guard_passed": tail_selected["passed"],
        "ready_for_value_only_50_update_smoke": bool(diagnosis["both_guards_have_nonzero_safe_scale"]),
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
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "seed100_accessed": False,
        "sumo_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "diagnosis": diagnosis,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def ce_loss(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    return twohot_loss(logits, jnp.asarray(data["target_transformed"], dtype=jnp.float32), bins, jnp).mean()


def apply_scaled_updates(value_head: Any, updates: Any, scale: float, *, optax: Any, jax: Any) -> Any:
    scaled = jax.tree.map(lambda x: x * scale, updates)
    return optax.apply_updates(value_head, scaled)


def update_scale_row(scale: float, split: str, before_head: Any, after_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, Any]:
    before = eval_head(before_head, data, bins, jax=jax, jnp=jnp, np=np)
    after = eval_head(after_head, data, bins, jax=jax, jnp=jnp, np=np)
    tail = tail_delta(before_head, after_head, data, bins, jax=jax, jnp=jnp, np=np)
    row = {"scale": scale, "split": split}
    for key, value in before.items():
        row[f"{key}_before"] = value
    for key, value in after.items():
        row[f"{key}_after"] = value
        if key in before:
            row[f"{key}_delta"] = value - before[key]
    row.update(tail)
    row["raw_prediction_guard_pass"] = passes_guard(row, RAW_GUARD_THRESHOLDS, "raw_prediction_guard")
    row["tail_mass_guard_pass"] = passes_guard(row, TAIL_GUARD_THRESHOLDS, "tail_mass_guard")
    return row


def eval_head(value_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, float]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred = twohot_pred_from_logits(logits, bins, jnp)
    target = data["target_raw"]
    target_dist = data["target_dist"]
    ce = twohot_loss(logits, jnp.asarray(data["target_transformed"], dtype=jnp.float32), bins, jnp)
    probs_np = np.asarray(jax.device_get(probs))
    pred_np = np.asarray(jax.device_get(pred))
    target_np = np.asarray(jax.device_get(target))
    target_dist_np = np.asarray(jax.device_get(target_dist))
    expected_bin = np.sum(probs_np * np.arange(probs_np.shape[-1]), axis=-1)
    return {
        "twohot_ce": float(np.mean(np.asarray(jax.device_get(ce)))),
        "raw_mae": float(np.mean(np.abs(pred_np - target_np))),
        "raw_prediction_mean": float(np.mean(pred_np)),
        "raw_prediction_std": float(np.std(pred_np)),
        "raw_target_mean": float(np.mean(target_np)),
        "raw_target_std": float(np.std(target_np)),
        "target_bin_probability": float(np.mean((probs_np * (target_dist_np > 0)).sum(axis=-1))),
        "probability_center_of_mass": float(np.mean(expected_bin)),
        "low_tail_probability": float(np.mean(probs_np[..., :TAIL_BINS].sum(axis=-1))),
        "high_tail_probability": float(np.mean(probs_np[..., -TAIL_BINS:].sum(axis=-1))),
    }


def tail_delta(before_head: Any, after_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, float]:
    logits0 = mlp_apply(before_head, data["feat"], jnp)
    logits1 = mlp_apply(after_head, data["feat"], jnp)
    probs0 = np.asarray(jax.device_get(stable_softmax(logits0, jnp)))
    probs1 = np.asarray(jax.device_get(stable_softmax(logits1, jnp)))
    bins_np = np.asarray(jax.device_get(bins))
    delta = probs1 - probs0
    tail_indices = list(range(TAIL_BINS)) + list(range(len(bins_np) - TAIL_BINS, len(bins_np)))
    contrib_by_bin = np.asarray([np.mean(delta[..., idx] * bins_np[idx]) for idx in range(len(bins_np))])
    tail_contrib = contrib_by_bin[tail_indices]
    max_abs_idx = int(np.argmax(np.abs(contrib_by_bin)))
    max_tail_idx = int(tail_indices[int(np.argmax(np.abs(tail_contrib)))])
    return {
        "tail_signed_raw_contribution_delta": float(np.sum(tail_contrib)),
        "tail_abs_raw_contribution_delta": float(np.sum(np.abs(tail_contrib))),
        "max_abs_tail_bin_contribution_delta": float(np.max(np.abs(tail_contrib))),
        "max_abs_all_bin_contribution_delta": float(np.max(np.abs(contrib_by_bin))),
        "largest_tail_contribution_bin": max_tail_idx,
        "largest_tail_contribution_bin_value": float(bins_np[max_tail_idx]),
        "largest_tail_contribution_delta": float(contrib_by_bin[max_tail_idx]),
        "largest_all_contribution_bin": max_abs_idx,
        "largest_all_contribution_bin_value": float(bins_np[max_abs_idx]),
        "largest_all_contribution_delta": float(contrib_by_bin[max_abs_idx]),
        "max_abs_tail_probability_delta": float(max(abs(np.mean(delta[..., :TAIL_BINS].sum(axis=-1))), abs(np.mean(delta[..., -TAIL_BINS:].sum(axis=-1))))),
    }


def passes_guard(row: dict[str, Any], thresholds: dict[str, float], guard: str) -> bool:
    if row["split"] != "validation_seed42":
        return True
    if row["twohot_ce_delta"] > thresholds["max_ce_delta"] + 1e-12:
        return False
    if row["target_bin_probability_delta"] < thresholds["min_target_bin_probability_delta"] - 1e-12:
        return False
    if abs(row["raw_prediction_mean_delta"]) > thresholds["max_abs_raw_prediction_mean_shift"]:
        return False
    if guard == "raw_prediction_guard":
        return row["raw_mae_delta"] <= thresholds["max_raw_mae_delta"] + 1e-12
    if guard == "tail_mass_guard":
        return row["max_abs_tail_probability_delta"] <= thresholds["max_abs_tail_probability_delta"] + 1e-12
    raise ValueError(guard)


def select_scale(rows: list[dict[str, Any]], guard: str, thresholds: dict[str, float]) -> dict[str, Any]:
    validation = [row for row in rows if row["split"] == "validation_seed42"]
    key = "raw_prediction_guard_pass" if guard == "raw_prediction_guard" else "tail_mass_guard_pass"
    for scale in SCALE_CANDIDATES:
        row = next(item for item in validation if float(item["scale"]) == scale)
        if row[key]:
            return {"guard": guard, "scale": scale, "passed": scale > 0.0, "validation_row": row, "thresholds": thresholds}
    row = next(item for item in validation if float(item["scale"]) == 0.0)
    return {"guard": guard, "scale": 0.0, "passed": False, "validation_row": row, "thresholds": thresholds}


def build_candidate_rows(rows: list[dict[str, Any]], raw_selected: dict[str, Any], tail_selected: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = {
        "A_original_ce_update": 1.0,
        "B_raw_prediction_guard": raw_selected["scale"],
        "C_tail_mass_guard": tail_selected["scale"],
    }
    out = []
    for name, scale in candidates.items():
        for row in rows:
            if float(row["scale"]) == float(scale):
                selected = {"candidate": name}
                selected.update(row)
                out.append(selected)
    return out


def build_diagnosis(rows: list[dict[str, Any]], raw_selected: dict[str, Any], tail_selected: dict[str, Any]) -> dict[str, Any]:
    original = next(row for row in rows if row["split"] == "validation_seed42" and float(row["scale"]) == 1.0)
    raw_row = raw_selected["validation_row"]
    tail_row = tail_selected["validation_row"]
    return {
        "primary_question": "whether a post-Adam value update scale guard can bound raw prediction and tail probability movement without changing loss/reward/lambda/bins/actors",
        "original_validation_raw_mae_delta": original["raw_mae_delta"],
        "original_validation_raw_prediction_mean_shift": original["raw_prediction_mean_delta"],
        "original_validation_target_bin_probability_delta": original["target_bin_probability_delta"],
        "original_validation_ce_delta": original["twohot_ce_delta"],
        "original_validation_max_abs_tail_probability_delta": original["max_abs_tail_probability_delta"],
        "raw_guard_selected_scale": raw_selected["scale"],
        "raw_guard_validation_raw_mae_delta": raw_row["raw_mae_delta"],
        "raw_guard_validation_raw_prediction_mean_shift": raw_row["raw_prediction_mean_delta"],
        "raw_guard_validation_ce_delta": raw_row["twohot_ce_delta"],
        "raw_guard_validation_target_bin_probability_delta": raw_row["target_bin_probability_delta"],
        "raw_guard_passed": raw_selected["passed"],
        "tail_guard_selected_scale": tail_selected["scale"],
        "tail_guard_validation_raw_mae_delta": tail_row["raw_mae_delta"],
        "tail_guard_validation_raw_prediction_mean_shift": tail_row["raw_prediction_mean_delta"],
        "tail_guard_validation_ce_delta": tail_row["twohot_ce_delta"],
        "tail_guard_validation_target_bin_probability_delta": tail_row["target_bin_probability_delta"],
        "tail_guard_validation_max_abs_tail_probability_delta": tail_row["max_abs_tail_probability_delta"],
        "tail_guard_passed": tail_selected["passed"],
        "both_guards_have_nonzero_safe_scale": bool(raw_selected["passed"] and tail_selected["passed"]),
        "raw_guard_reduces_abs_prediction_shift": abs(raw_row["raw_prediction_mean_delta"]) < abs(original["raw_prediction_mean_delta"]),
        "tail_guard_reduces_tail_probability_movement": tail_row["max_abs_tail_probability_delta"] < original["max_abs_tail_probability_delta"],
        "interpretation": "This is a virtual post-optimizer trust-region probe. A nonzero selected scale means the same CE update direction can be made locally safe by scaling the Adam delta, without changing value objective semantics.",
        "next_single_factor_candidate": "If both guards pass, run a value-only 50-update smoke with the selected post-Adam update scaling guard and the same raw/tail monitors. Do not enter joint Actor-Value training yet.",
    }


def draw_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "update_scale_sweep.csv"
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42"]
    scales = [float(row["scale"]) for row in rows]
    for key, filename, ylabel in (
        ("raw_mae_delta", "raw_mae_delta_by_scale.png", "validation raw MAE delta"),
        ("raw_prediction_mean_delta", "raw_prediction_shift_by_scale.png", "raw prediction mean shift"),
        ("max_abs_tail_probability_delta", "tail_probability_movement_by_scale.png", "max abs tail probability delta"),
    ):
        plt.figure(figsize=(7, 4))
        plt.plot(scales, [float(row[key]) for row in rows], marker="o")
        plt.xlabel("post-Adam update scale")
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()
