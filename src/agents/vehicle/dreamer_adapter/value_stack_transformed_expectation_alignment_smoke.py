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
from .value_stack_ce_update_bias_audit import (
    bin_movement_group_rows,
    group_masks_np,
    outcome_comparison_rows,
    sample_probability_movement_rows,
)
from .value_stack_metric_aligned_objective_smoke import find_summary, merge_rows, normalize_hard_errors, outcome_for
from .value_stack_objective_alignment_audit import tree_cosine, tree_norm
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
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


DEFAULT_TRANSFORMED_EXPECTATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_transformed_expectation_alignment_smoke"
FIXED_TARGET_UPDATES = 10
SNAPSHOT_UPDATES = (0, 1, 2, 5, 10)
MAX_ALPHA = 0.05
TARGET_WEIGHTED_AUX_TO_CE_RATIO = 0.10
MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO = 0.25
HUBER_DELTA = 1.0


def run_value_transformed_expectation_alignment_smoke(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_TRANSFORMED_EXPECTATION_DIR,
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
    effective_config["stages"]["value_transformed_expectation_alignment_smoke"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_transformed_expectation_alignment_smoke"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "conditions": ["A_baseline_twohot_CE", "B_CE_plus_transformed_expectation_Huber"],
            "alpha_selection": {
                "method": "single preflight alpha from gradient norms; no sweep",
                "max_alpha": MAX_ALPHA,
                "target_weighted_aux_to_ce_ratio": TARGET_WEIGHTED_AUX_TO_CE_RATIO,
                "dominance_stop_threshold": MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO,
            },
            "huber_delta": HUBER_DELTA,
            "fixed_target_updates": FIXED_TARGET_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "single_factor_condition": "add alpha * transformed expectation Huber auxiliary to two-hot CE",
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
        raise RuntimeError(f"M8C-3.18 requires GPU backend, got {backend} {devices}")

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
            "same_fixed_batch_latent_target_as_M8C_3_16_and_M8C_3_17": True,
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

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    initial_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    initial_snaps = {split: snapshot_arrays_extended(initial_head, data, bins, jnp, jax) for split, data in fixed.items()}
    pre_alpha_grad = gradient_alignment_row("B_transformed_expectation", initial_head, train_fixed, bins, alpha=1.0, jax=jax, jnp=jnp)
    alpha = select_alpha(pre_alpha_grad["ce_gradient_norm"], pre_alpha_grad["transformed_aux_gradient_norm"])
    preflight = build_preflight_audit(initial_snaps, pre_alpha_grad, alpha, np=np)
    write_json(output_dir / "transformed_auxiliary_preflight.json", preflight)

    rows: dict[str, list[dict[str, Any]]] = {
        "training": [],
        "group_metrics": [],
        "bin_movement": [],
        "outcomes": [],
        "sample_movement": [],
        "gradient_alignment": [],
    }
    condition_states = {}
    nonfinite_count = 0
    if not preflight["auxiliary_gradient_would_dominate"]:
        for condition in ("A_baseline", "B_transformed_expectation"):
            current_head = jax.tree.map(lambda x: x.copy(), initial_head)
            opt_state = value_tx.init(current_head)
            condition_rows, condition_states[condition], condition_nonfinite = run_condition(
                condition=condition,
                current_head=current_head,
                opt_state=opt_state,
                initial_head=initial_head,
                initial_snaps=initial_snaps,
                fixed=fixed,
                bins=bins,
                alpha=alpha,
                value_tx=value_tx,
                jax=jax,
                jnp=jnp,
                np=np,
            )
            nonfinite_count += condition_nonfinite
            merge_rows(rows, condition_rows)
    else:
        for condition in ("A_baseline", "B_transformed_expectation"):
            current_head = jax.tree.map(lambda x: x.copy(), initial_head)
            condition_states[condition] = {"head": current_head, "opt_state": value_tx.init(current_head)}
            gradient = gradient_alignment_row(condition, current_head, train_fixed, bins, alpha=alpha, jax=jax, jnp=jnp)
            for split, data in fixed.items():
                snap = snapshot_arrays_extended(current_head, data, bins, jnp, jax)
                rows["training"].append(summary_row(condition, 0, split, snap, initial_snaps[split], alpha, 0.0, gradient, np=np))
                rows["group_metrics"].extend(group_alignment_rows(condition, 0, split, snap, initial_snaps[split], 0.0, np=np))

    for condition, state in condition_states.items():
        final_head = state["head"]
        final_snaps = {split: snapshot_arrays_extended(final_head, data, bins, jnp, jax) for split, data in fixed.items()}
        for split in ("train", "validation_seed42"):
            outcome = outcome_comparison_rows(split, initial_snaps[split], final_snaps[split], np=np)
            for row in outcome:
                row["condition"] = condition
            rows["outcomes"].extend(outcome)
            movement = sample_probability_movement_rows(split, initial_snaps[split], final_snaps[split], np=np)
            for row in movement:
                row["condition"] = condition
            rows["sample_movement"].extend(movement)
        rows["gradient_alignment"].append(gradient_alignment_row(condition, final_head, train_fixed, bins, alpha=alpha, jax=jax, jnp=jnp))

    final_value = {**value_params, "value_head": condition_states["B_transformed_expectation"]["head"]}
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
    hard = normalize_hard_errors(hard_errors)
    gate = evaluate_ten_update_gate(rows, preflight)
    diagnosis = diagnose_transformed_expectation_candidate(rows, gate, hard)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "candidate_training_history.csv", rows["training"])
    write_rows(output_dir / "candidate_group_metrics.csv", rows["group_metrics"])
    write_rows(output_dir / "candidate_bin_movement.csv", rows["bin_movement"])
    write_rows(output_dir / "candidate_outcome_comparison.csv", rows["outcomes"])
    write_rows(output_dir / "candidate_sample_movement.csv", rows["sample_movement"])
    write_rows(output_dir / "candidate_gradient_alignment.csv", rows["gradient_alignment"])
    write_json(output_dir / "ten_update_gate.json", gate)
    write_json(output_dir / "transformed_expectation_candidate_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_transformed_expectation_plots(output_dir)

    manifest = {
        "stage": "M8C-3.18_transformed_expectation_metric_alignment_smoke",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "fixed_target_updates": FIXED_TARGET_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "candidate_alpha": alpha,
        "alpha_selection": preflight["alpha_selection"],
        "continued_to_50_updates": False,
        "slowtar_effective": False,
        "raw_value_auxiliary_used": False,
        "uses_decoded_raw_value_in_auxiliary": False,
        "auxiliary_gradient_path_excludes_symexp": True,
        "auxiliary_gradient_path_excludes_raw_recovery": True,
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
        "ten_update_gate": gate,
        "diagnosis": diagnosis,
        "ready_for_50_update_next_stage": bool(diagnosis["candidate_worth_next_50_update_stage"]),
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def select_alpha(ce_norm: float, aux_norm: float) -> float:
    if not math.isfinite(ce_norm) or not math.isfinite(aux_norm) or aux_norm <= 0.0:
        return 0.0
    return float(min(MAX_ALPHA, TARGET_WEIGHTED_AUX_TO_CE_RATIO * ce_norm / max(aux_norm, 1e-12)))


def build_preflight_audit(initial_snaps: dict[str, dict[str, Any]], grad: dict[str, Any], alpha: float, *, np: Any) -> dict[str, Any]:
    train = initial_snaps["train"]
    pred_transformed = np.asarray(train["pred_transformed"])
    target_transformed = np.asarray(train["target_transformed"])
    ratio = float((alpha * grad["transformed_aux_gradient_norm"]) / max(grad["ce_gradient_norm"], 1e-12))
    return {
        "alpha": alpha,
        "alpha_selection": {
            "method": "single conservative alpha from update0 gradient norms; no sweep",
            "max_alpha": MAX_ALPHA,
            "target_weighted_aux_to_ce_ratio": TARGET_WEIGHTED_AUX_TO_CE_RATIO,
            "actual_weighted_aux_to_ce_ratio": ratio,
        },
        "ce_gradient_norm": grad["ce_gradient_norm"],
        "transformed_auxiliary_gradient_norm": grad["transformed_aux_gradient_norm"],
        "weighted_auxiliary_gradient_norm": float(alpha * grad["transformed_aux_gradient_norm"]),
        "weighted_aux_to_ce_gradient_norm_ratio": ratio,
        "auxiliary_gradient_would_dominate": bool(ratio > MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO),
        "dominance_stop_threshold": MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO,
        "transformed_prediction_mean": float(np.mean(pred_transformed)),
        "transformed_prediction_std": float(np.std(pred_transformed)),
        "transformed_prediction_min": float(np.min(pred_transformed)),
        "transformed_prediction_max": float(np.max(pred_transformed)),
        "transformed_target_mean": float(np.mean(target_transformed)),
        "transformed_target_std": float(np.std(target_transformed)),
        "transformed_target_min": float(np.min(target_transformed)),
        "transformed_target_max": float(np.max(target_transformed)),
        "same_transform_as_twohot_target": True,
        "auxiliary_uses_distribution_expectation_on_bin_support": True,
        "auxiliary_uses_symexp": False,
        "auxiliary_uses_raw_value_recovery": False,
        "raw_mae_used_for_training": False,
    }


def transformed_huber_loss(pred_transformed: Any, target_transformed: Any, jax: Any, jnp: Any) -> Any:
    error = pred_transformed - jax.lax.stop_gradient(target_transformed)
    abs_error = jnp.abs(error)
    quadratic = jnp.minimum(abs_error, HUBER_DELTA)
    linear = abs_error - quadratic
    return 0.5 * quadratic**2 + HUBER_DELTA * linear


def value_losses(value_head: Any, data: dict[str, Any], bins: Any, jax: Any, jnp: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    ce = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    probs = stable_softmax(logits, jnp)
    pred_transformed = twohot_pred_from_logits(logits, bins, jnp)
    transformed_aux = transformed_huber_loss(pred_transformed, data["target_transformed"], jax, jnp)
    pred_raw = pred_transformed * data["vscale"] + data["voffset"]
    return {
        "ce": ce,
        "transformed_aux": transformed_aux,
        "pred_transformed": pred_transformed,
        "pred_raw": pred_raw,
        "probs": probs,
        "logits": logits,
    }


def total_loss(value_head: Any, data: dict[str, Any], bins: Any, condition: str, alpha: float, jax: Any, jnp: Any) -> Any:
    losses = value_losses(value_head, data, bins, jax, jnp)
    ce = losses["ce"].mean()
    aux = losses["transformed_aux"].mean()
    if condition == "B_transformed_expectation":
        return ce + alpha * aux
    return ce


def run_condition(
    *,
    condition: str,
    current_head: Any,
    opt_state: Any,
    initial_head: Any,
    initial_snaps: dict[str, dict[str, Any]],
    fixed: dict[str, dict[str, Any]],
    bins: Any,
    alpha: float,
    value_tx: Any,
    jax: Any,
    jnp: Any,
    np: Any,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], int]:
    import optax  # type: ignore

    @jax.jit
    def fixed_update(value_head: Any, state: Any):
        loss, grads = jax.value_and_grad(lambda head: total_loss(head, fixed["train"], bins, condition, alpha, jax, jnp))(value_head)
        updates, new_state = value_tx.update(grads, state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    rows: dict[str, list[dict[str, Any]]] = {"training": [], "group_metrics": [], "bin_movement": []}
    nonfinite_count = 0
    for update in range(FIXED_TARGET_UPDATES + 1):
        if update in SNAPSHOT_UPDATES:
            update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
            gradient = gradient_alignment_row(condition, current_head, fixed["train"], bins, alpha=alpha, jax=jax, jnp=jnp)
            for split, data in fixed.items():
                snap = snapshot_arrays_extended(current_head, data, bins, jnp, jax)
                rows["training"].append(summary_row(condition, update, split, snap, initial_snaps[split], alpha, update_norm, gradient, np=np))
                rows["group_metrics"].extend(group_alignment_rows(condition, update, split, snap, initial_snaps[split], update_norm, np=np))
                movement = bin_movement_group_rows(update, split, snap, initial_snaps[split], np=np)
                for row in movement:
                    row["condition"] = condition
                rows["bin_movement"].extend(movement)
        if update < FIXED_TARGET_UPDATES:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            metrics = host_metrics(step_metrics)
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                nonfinite_count += 1
                raise RuntimeError(f"Non-finite M8C-3.18 metric at update {update + 1}: {metrics}")
    return rows, {"head": current_head, "opt_state": opt_state}, nonfinite_count


def summary_row(
    condition: str,
    update: int,
    split: str,
    snap: dict[str, Any],
    initial: dict[str, Any],
    alpha: float,
    update_norm: float,
    gradient: dict[str, Any],
    *,
    np: Any,
) -> dict[str, Any]:
    ce = np.asarray(snap["ce"])
    pred = np.asarray(snap["pred_raw"])
    target = np.asarray(snap["target_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    pred_transformed = np.asarray(snap["pred_transformed"])
    target_transformed = np.asarray(snap["target_transformed"])
    transformed_aux = huber_np(pred_transformed - target_transformed, np)
    total = float(np.mean(ce) + (alpha * np.mean(transformed_aux) if condition == "B_transformed_expectation" else 0.0))
    probs = np.asarray(snap["probs"])
    target_dist = np.asarray(snap["target_dist"])
    target_bin_prob = np.sum(probs * (target_dist > 0), axis=-1)
    expected_bin = np.sum(probs * np.arange(probs.shape[-1]), axis=-1)
    raw_err = pred - target
    transformed_err = pred_transformed - target_transformed
    return {
        "condition": condition,
        "update": update,
        "split": split,
        "twohot_transformed_ce": float(np.mean(ce)),
        "transformed_expectation_huber": float(np.mean(transformed_aux)),
        "total_value_loss": total,
        "train_objective_uses_raw_value": False,
        "raw_mae": float(np.mean(np.abs(raw_err))),
        "raw_rmse": float(np.sqrt(np.mean(np.square(raw_err)))),
        "transformed_abs_error": float(np.mean(np.abs(transformed_err))),
        "transformed_prediction_mean": float(np.mean(pred_transformed)),
        "transformed_target_mean": float(np.mean(target_transformed)),
        "transformed_prediction_bias": float(np.mean(transformed_err)),
        "raw_prediction_mean": float(np.mean(pred)),
        "raw_prediction_bias": float(np.mean(raw_err)),
        "raw_prediction_mean_shift": float(np.mean(pred) - np.mean(init_pred)),
        "target_bin_probability_mass": float(np.mean(target_bin_prob)),
        "probability_center_of_mass": float(np.mean(expected_bin)),
        "ce_vs_raw_mae_gradient_cosine": gradient["ce_vs_raw_mae_gradient_cosine"],
        "total_objective_vs_raw_mae_gradient_cosine": gradient["total_objective_vs_raw_mae_gradient_cosine"],
        "ce_gradient_norm": gradient["ce_gradient_norm"],
        "transformed_aux_gradient_norm": gradient["transformed_aux_gradient_norm"],
        "weighted_transformed_aux_gradient_norm": gradient["weighted_transformed_aux_gradient_norm"],
        "total_gradient_norm": gradient["total_gradient_norm"],
        "weighted_aux_to_ce_gradient_norm_ratio": gradient["weighted_aux_to_ce_gradient_norm_ratio"],
        "value_head_update_norm": float(update_norm),
    }


def group_alignment_rows(condition: str, update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], update_norm: float, *, np: Any) -> list[dict[str, Any]]:
    masks = group_masks_np(initial, np)
    target = np.asarray(snap["target_raw"])
    pred = np.asarray(snap["pred_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    pred_transformed = np.asarray(snap["pred_transformed"])
    target_transformed = np.asarray(snap["target_transformed"])
    init_pred_transformed = np.asarray(initial["pred_transformed"])
    ce = np.asarray(snap["ce"])
    init_abs = np.abs(init_pred - target)
    cur_abs = np.abs(pred - target)
    transformed_abs = np.abs(pred_transformed - target_transformed)
    init_transformed_abs = np.abs(init_pred_transformed - target_transformed)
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
                "condition": condition,
                "update": update,
                "split": split,
                "group": group,
                "sample_count": int(np.sum(mask)),
                "sample_ratio": float(np.mean(mask)),
                "twohot_transformed_ce": float(np.mean(ce[mask])),
                "raw_mae": float(np.mean(cur_abs[mask])),
                "raw_mae_delta": float(np.mean(cur_abs[mask]) - np.mean(init_abs[mask])),
                "transformed_abs_error": float(np.mean(transformed_abs[mask])),
                "transformed_error_delta": float(np.mean(transformed_abs[mask]) - np.mean(init_transformed_abs[mask])),
                "raw_target_mean": float(np.mean(target[mask])),
                "raw_prediction_mean": float(np.mean(pred[mask])),
                "raw_prediction_bias": float(np.mean((pred - target)[mask])),
                "raw_prediction_shift": float(np.mean((pred - init_pred)[mask])),
                "transformed_prediction_bias": float(np.mean((pred_transformed - target_transformed)[mask])),
                "target_bin_probability": float(np.mean(target_bin_prob[mask])),
                "probability_center_of_mass": float(np.mean(expected_bin[mask])),
                "value_head_update_norm": float(update_norm),
            }
        )
    return rows


def huber_np(error: Any, np: Any) -> Any:
    abs_error = np.abs(error)
    quadratic = np.minimum(abs_error, HUBER_DELTA)
    linear = abs_error - quadratic
    return 0.5 * quadratic**2 + HUBER_DELTA * linear


def gradient_alignment_row(condition: str, value_head: Any, data: dict[str, Any], bins: Any, *, alpha: float, jax: Any, jnp: Any) -> dict[str, Any]:
    ce_grad = jax.grad(lambda head: value_losses(head, data, bins, jax, jnp)["ce"].mean())(value_head)
    aux_grad = jax.grad(lambda head: value_losses(head, data, bins, jax, jnp)["transformed_aux"].mean())(value_head)
    raw_mae_grad = jax.grad(lambda head: raw_mae_loss(head, data, bins, jnp))(value_head)
    if condition == "B_transformed_expectation":
        objective_grad = jax.tree.map(lambda c, a: c + alpha * a, ce_grad, aux_grad)
    else:
        objective_grad = ce_grad
    ce_norm = float(tree_norm(ce_grad, jax, jnp))
    aux_norm = float(tree_norm(aux_grad, jax, jnp))
    weighted_aux = float(alpha * aux_norm)
    return {
        "condition": condition,
        "ce_gradient_norm": ce_norm,
        "transformed_aux_gradient_norm": aux_norm,
        "weighted_transformed_aux_gradient_norm": weighted_aux,
        "total_gradient_norm": float(tree_norm(objective_grad, jax, jnp)),
        "raw_mae_gradient_norm": float(tree_norm(raw_mae_grad, jax, jnp)),
        "weighted_aux_to_ce_gradient_norm_ratio": float(weighted_aux / max(ce_norm, 1e-12)),
        "ce_vs_raw_mae_gradient_cosine": float(tree_cosine(ce_grad, raw_mae_grad, jax, jnp)),
        "total_objective_vs_raw_mae_gradient_cosine": float(tree_cosine(objective_grad, raw_mae_grad, jax, jnp)),
        "transformed_aux_vs_raw_mae_gradient_cosine": float(tree_cosine(aux_grad, raw_mae_grad, jax, jnp)),
    }


def raw_mae_loss(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    pred_transformed = twohot_pred_from_logits(logits, bins, jnp)
    pred = pred_transformed * data["vscale"] + data["voffset"]
    return jnp.abs(pred - data["target_raw"]).mean()


def evaluate_ten_update_gate(rows: dict[str, list[dict[str, Any]]], preflight: dict[str, Any]) -> dict[str, Any]:
    if preflight["auxiliary_gradient_would_dominate"]:
        return {
            "preflight_failed": True,
            "allow_continue_to_50": False,
            "failure_reason": "transformed auxiliary weighted gradient would dominate CE",
        }
    base0 = find_summary(rows, "A_baseline", 0, "validation_seed42")
    base10 = find_summary(rows, "A_baseline", FIXED_TARGET_UPDATES, "validation_seed42")
    cand0 = find_summary(rows, "B_transformed_expectation", 0, "validation_seed42")
    cand10 = find_summary(rows, "B_transformed_expectation", FIXED_TARGET_UPDATES, "validation_seed42")
    base_mae_delta = float(base10["raw_mae"]) - float(base0["raw_mae"])
    cand_mae_delta = float(cand10["raw_mae"]) - float(cand0["raw_mae"])
    base_shift = abs(float(base10["raw_prediction_mean_shift"]))
    cand_shift = abs(float(cand10["raw_prediction_mean_shift"]))
    base_com_delta = float(base10["probability_center_of_mass"]) - float(base0["probability_center_of_mass"])
    cand_com_delta = float(cand10["probability_center_of_mass"]) - float(cand0["probability_center_of_mass"])
    gate = {
        "preflight_failed": False,
        "candidate_validation_raw_mae_delta": cand_mae_delta,
        "baseline_validation_raw_mae_delta": base_mae_delta,
        "candidate_better_than_baseline_raw_mae_drift": cand_mae_delta < base_mae_delta,
        "candidate_no_raw_prediction_explosion": abs(float(cand10["raw_prediction_mean_shift"])) < 1.0 and float(cand10["raw_mae"]) < 10.0,
        "candidate_ce_not_unstable": float(cand10["twohot_transformed_ce"]) <= float(cand0["twohot_transformed_ce"]) + 0.02,
        "prediction_shift_reduced": cand_shift <= 0.75 * max(base_shift, 1e-12),
        "candidate_probability_com_not_more_wrong": cand_com_delta >= 0.75 * base_com_delta if base_com_delta < 0 else cand_com_delta >= base_com_delta,
        "auxiliary_does_not_dominate_gradient": float(cand10["weighted_aux_to_ce_gradient_norm_ratio"]) <= MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO,
        "gradient_norm_not_exploded": float(cand10["total_gradient_norm"]) <= 5.0 * max(float(base10["total_gradient_norm"]), 1e-12),
        "baseline_prediction_mean_shift": float(base10["raw_prediction_mean_shift"]),
        "candidate_prediction_mean_shift": float(cand10["raw_prediction_mean_shift"]),
        "baseline_probability_center_of_mass_delta": base_com_delta,
        "candidate_probability_center_of_mass_delta": cand_com_delta,
    }
    gate["allow_continue_to_50"] = all(
        bool(gate[key])
        for key in (
            "candidate_better_than_baseline_raw_mae_drift",
            "candidate_no_raw_prediction_explosion",
            "candidate_ce_not_unstable",
            "prediction_shift_reduced",
            "candidate_probability_com_not_more_wrong",
            "auxiliary_does_not_dominate_gradient",
            "gradient_norm_not_exploded",
        )
    )
    return gate


def diagnose_transformed_expectation_candidate(rows: dict[str, list[dict[str, Any]]], gate: dict[str, Any], hard: dict[str, int]) -> dict[str, Any]:
    final_step = 0 if gate.get("preflight_failed") else FIXED_TARGET_UPDATES
    base0 = find_summary(rows, "A_baseline", 0, "validation_seed42")
    basef = find_summary(rows, "A_baseline", final_step, "validation_seed42")
    cand0 = find_summary(rows, "B_transformed_expectation", 0, "validation_seed42")
    candf = find_summary(rows, "B_transformed_expectation", final_step, "validation_seed42")
    base_out = outcome_for(rows, "A_baseline", "validation_seed42", "ce_improved_raw_worsened")
    cand_out = outcome_for(rows, "B_transformed_expectation", "validation_seed42", "ce_improved_raw_worsened")
    return {
        "final_step": final_step,
        "continued_to_50_updates": False,
        "candidate_raw_validation_mae_better_than_baseline": float(candf["raw_mae"]) < float(basef["raw_mae"]),
        "baseline_validation_raw_mae_delta": float(basef["raw_mae"]) - float(base0["raw_mae"]),
        "candidate_validation_raw_mae_delta": float(candf["raw_mae"]) - float(cand0["raw_mae"]),
        "candidate_twohot_ce_delta": float(candf["twohot_transformed_ce"]) - float(cand0["twohot_transformed_ce"]),
        "baseline_prediction_mean_shift": float(basef["raw_prediction_mean_shift"]),
        "candidate_prediction_mean_shift": float(candf["raw_prediction_mean_shift"]),
        "raw_prediction_explosion_avoided": abs(float(candf["raw_prediction_mean_shift"])) < 1.0,
        "prediction_shift_reduced": abs(float(candf["raw_prediction_mean_shift"])) < abs(float(basef["raw_prediction_mean_shift"])),
        "baseline_ce_improved_raw_worsened_ratio": float(base_out["sample_ratio"]) if base_out else None,
        "candidate_ce_improved_raw_worsened_ratio": float(cand_out["sample_ratio"]) if cand_out else None,
        "ce_improved_raw_worsened_ratio_reduced": bool(base_out and cand_out and float(cand_out["sample_ratio"]) < float(base_out["sample_ratio"])),
        "baseline_total_objective_vs_raw_mae_cosine": float(basef["total_objective_vs_raw_mae_gradient_cosine"]),
        "candidate_total_objective_vs_raw_mae_cosine": float(candf["total_objective_vs_raw_mae_gradient_cosine"]),
        "gradient_alignment_improved": float(candf["total_objective_vs_raw_mae_gradient_cosine"]) > float(basef["total_objective_vs_raw_mae_gradient_cosine"]),
        "transformed_auxiliary_gradient_dominates": float(candf["weighted_aux_to_ce_gradient_norm_ratio"]) > MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO,
        "group_improvements": group_improvements(rows, final_step),
        "ten_update_gate": gate,
        "candidate_worth_next_50_update_stage": bool(gate.get("allow_continue_to_50", False)) and all(value == 0 for value in hard.values()),
        "next_diagnostic_candidate_if_failed": "If this gate fails, audit transformed-expectation direction by sign and target magnitude before changing objectives again.",
        "hard_errors_zero": all(value == 0 for value in hard.values()),
    }


def group_improvements(rows: dict[str, list[dict[str, Any]]], final_step: int) -> dict[str, Any]:
    groups = [
        "G1_abs_target_lt_0_1",
        "G2_abs_target_0_1_to_1",
        "G3_abs_target_1_to_5",
        "G4_abs_target_ge_5",
        "target_positive",
        "target_negative",
    ]
    out = {}
    for group in groups:
        base0 = find_group(rows, "A_baseline", 0, "validation_seed42", group)
        basef = find_group(rows, "A_baseline", final_step, "validation_seed42", group)
        cand0 = find_group(rows, "B_transformed_expectation", 0, "validation_seed42", group)
        candf = find_group(rows, "B_transformed_expectation", final_step, "validation_seed42", group)
        base_delta = float(basef["raw_mae"]) - float(base0["raw_mae"])
        cand_delta = float(candf["raw_mae"]) - float(cand0["raw_mae"])
        out[group] = {
            "baseline_raw_mae_delta": base_delta,
            "candidate_raw_mae_delta": cand_delta,
            "candidate_better": cand_delta < base_delta,
            "candidate_transformed_error_delta": float(candf["transformed_abs_error"]) - float(cand0["transformed_abs_error"]),
            "candidate_prediction_shift": float(candf["raw_prediction_shift"]),
        }
    return out


def find_group(rows: dict[str, list[dict[str, Any]]], condition: str, update: int, split: str, group: str) -> dict[str, Any]:
    for row in rows["group_metrics"]:
        if row.get("condition") == condition and int(row["update"]) == update and row["split"] == split and row["group"] == group:
            return row
    raise KeyError((condition, update, split, group))


def draw_transformed_expectation_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "candidate_training_history.csv"
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42"]
    specs = [
        ("raw_mae", "validation_raw_mae.png"),
        ("twohot_transformed_ce", "validation_twohot_ce.png"),
        ("raw_prediction_mean_shift", "prediction_mean_shift.png"),
        ("total_objective_vs_raw_mae_gradient_cosine", "objective_raw_gradient_cosine.png"),
    ]
    for key, filename in specs:
        plt.figure(figsize=(7, 4))
        for condition in sorted({row["condition"] for row in rows}):
            subset = [row for row in rows if row["condition"] == condition]
            plt.plot([int(row["update"]) for row in subset], [float(row[key]) for row in subset], label=condition)
        plt.xlabel("fixed-target update")
        plt.ylabel(key)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()
