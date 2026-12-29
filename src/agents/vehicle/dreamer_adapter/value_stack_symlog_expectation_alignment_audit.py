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
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_ce_update_bias_audit import group_masks_np, outcome_comparison_rows, sample_probability_movement_rows
from .value_stack_metric_aligned_objective_smoke import find_summary, merge_rows, normalize_hard_errors, outcome_for
from .value_stack_objective_alignment_audit import tree_cosine, tree_norm
from .value_stack_slowtar_false_smoke import slowtar_fix_audit
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_transformed_expectation_alignment_smoke import HUBER_DELTA, MAX_ALPHA, TARGET_WEIGHTED_AUX_TO_CE_RATIO, select_alpha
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


DEFAULT_SYMLOG_EXPECTATION_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_symlog_expectation_alignment_audit"
DIAGNOSTIC_UPDATES = 10
SNAPSHOT_UPDATES = (0, 1, 2, 5, 10)
MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO = 0.25


def run_value_symlog_expectation_alignment_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_SYMLOG_EXPECTATION_DIR,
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
    effective_config["stages"]["value_symlog_expectation_alignment_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_symlog_expectation_alignment_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "diagnostic_updates": DIAGNOSTIC_UPDATES,
            "snapshot_updates": list(SNAPSHOT_UPDATES),
            "conditions": ["A_baseline_twohot_CE", "B_CE_plus_symlog_uniform_expectation_Huber"],
            "single_factor_condition": "diagnostic symlog-uniform support expectation auxiliary",
            "production_value_head_replaced": False,
            "official_twohot_bins_changed": False,
            "raw_value_auxiliary_used": False,
            "uses_decoded_raw_value_in_auxiliary": False,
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
                "official bins",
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
        raise RuntimeError(f"M8C-3.20 requires GPU backend, got {backend} {devices}")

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
            "same_fixed_batch_latent_target_as_M8C_3_18_and_M8C_3_19": True,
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
    value_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    initial_snaps = {split: snapshot_arrays_extended(value_head, data, bins, jnp, jax) for split, data in fixed.items()}

    static_grad = gradient_norms(value_head, train_fixed, bins, z_support, jax=jax, jnp=jnp)
    alpha = select_alpha(static_grad["ce_gradient_norm"], static_grad["symlog_aux_gradient_norm"])
    support_audit = support_gradient_audit(initial_snaps["train"], static_grad, alpha, z_support, jax=jax, np=np)
    write_json(output_dir / "support_gradient_audit.json", support_audit)

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    rows: dict[str, list[dict[str, Any]]] = {"training": [], "group_metrics": [], "outcomes": [], "sample_movement": [], "gradient_alignment": []}
    condition_states = {}
    nonfinite_count = 0
    for condition in ("A_baseline", "B_symlog_expectation"):
        current_head = jax.tree.map(lambda x: x.copy(), value_head)
        opt_state = value_tx.init(current_head)
        condition_rows, condition_states[condition], condition_nonfinite = run_condition(
            condition=condition,
            current_head=current_head,
            opt_state=opt_state,
            initial_head=value_head,
            initial_snaps=initial_snaps,
            fixed=fixed,
            bins=bins,
            z_support=z_support,
            alpha=alpha,
            value_tx=value_tx,
            jax=jax,
            jnp=jnp,
            np=np,
        )
        nonfinite_count += condition_nonfinite
        merge_rows(rows, condition_rows)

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
        rows["gradient_alignment"].append(gradient_alignment_row(condition, final_head, train_fixed, bins, z_support, alpha=alpha, jax=jax, jnp=jnp))

    probe_rows = one_step_probe_rows(value_head, train_fixed, val_fixed, bins, z_support, stage_cfg, alpha=alpha, jax=jax, jnp=jnp, np=np, optax=optax)
    gate = evaluate_gate(rows)
    diagnosis = diagnose(rows, support_audit, gate, probe_rows)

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
            "inf_loss_count": nonfinite_count,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_hard_errors(hard_errors)
    hard["value_stack_parameter_update_count"] = int(hard_errors["value_stack_parameter_update_count"])

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "symlog_expectation_training_history.csv", rows["training"])
    write_rows(output_dir / "symlog_expectation_group_metrics.csv", rows["group_metrics"])
    write_rows(output_dir / "symlog_expectation_outcome_comparison.csv", rows["outcomes"])
    write_rows(output_dir / "symlog_expectation_sample_movement.csv", rows["sample_movement"])
    write_rows(output_dir / "symlog_expectation_gradient_alignment.csv", rows["gradient_alignment"])
    write_rows(output_dir / "one_step_probe.csv", probe_rows)
    write_json(output_dir / "ten_update_gate.json", gate)
    write_json(output_dir / "symlog_expectation_alignment_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_plots(output_dir)

    manifest = {
        "stage": "M8C-3.20_symlog_uniform_expectation_alignment_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "diagnostic_updates": DIAGNOSTIC_UPDATES,
        "snapshot_updates": list(SNAPSHOT_UPDATES),
        "production_optimizer_updates": 0,
        "diagnostic_probe_updates": DIAGNOSTIC_UPDATES,
        "candidate_alpha": alpha,
        "slowtar_effective": False,
        "production_value_head_replaced": False,
        "official_twohot_bins_changed": False,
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
        "ten_update_gate": gate,
        "diagnosis": diagnosis,
        "ready_for_longer_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def support_gradient_audit(snap: dict[str, Any], grad: dict[str, float], alpha: float, z_support: Any, *, jax: Any, np: Any) -> dict[str, Any]:
    probs = np.asarray(snap["probs"])
    raw_support = np.asarray(snap["bins"])
    z_support_np = np.asarray(jax.device_get(z_support))
    raw_expectation = np.asarray(snap["pred_transformed"])
    z_expectation = np.sum(probs * z_support_np, axis=-1)
    target = np.asarray(snap["target_transformed"])
    z_target = symlog_np(target, np)
    raw_deriv = probs * (raw_support - raw_expectation[..., None])
    z_deriv = probs * (z_support_np - z_expectation[..., None])
    raw_aux = np.clip(raw_expectation - target, -HUBER_DELTA, HUBER_DELTA)[..., None] * raw_deriv
    z_aux = np.clip(z_expectation - z_target, -HUBER_DELTA, HUBER_DELTA)[..., None] * z_deriv
    return {
        "alpha": alpha,
        "ce_gradient_norm": grad["ce_gradient_norm"],
        "raw_support_aux_gradient_norm": grad["raw_support_aux_gradient_norm"],
        "symlog_support_aux_gradient_norm": grad["symlog_aux_gradient_norm"],
        "raw_to_symlog_aux_gradient_norm_ratio": float(grad["raw_support_aux_gradient_norm"] / max(grad["symlog_aux_gradient_norm"], 1e-12)),
        "weighted_symlog_aux_to_ce_gradient_norm_ratio": float(alpha * grad["symlog_aux_gradient_norm"] / max(grad["ce_gradient_norm"], 1e-12)),
        "raw_support_abs_dE_dlogit_q99": float(np.quantile(np.abs(raw_deriv), 0.99)),
        "symlog_support_abs_dE_dlogit_q99": float(np.quantile(np.abs(z_deriv), 0.99)),
        "raw_to_symlog_dE_dlogit_q99_ratio": float(np.quantile(np.abs(raw_deriv), 0.99) / max(np.quantile(np.abs(z_deriv), 0.99), 1e-12)),
        "raw_support_abs_aux_logit_grad_q99": float(np.quantile(np.abs(raw_aux), 0.99)),
        "symlog_support_abs_aux_logit_grad_q99": float(np.quantile(np.abs(z_aux), 0.99)),
        "raw_to_symlog_aux_logit_grad_q99_ratio": float(np.quantile(np.abs(raw_aux), 0.99) / max(np.quantile(np.abs(z_aux), 0.99), 1e-12)),
        "symlog_support_min": float(np.min(z_support_np)),
        "symlog_support_max": float(np.max(z_support_np)),
        "symlog_support_spacing_min": float(np.min(np.diff(z_support_np))),
        "symlog_support_spacing_median": float(np.median(np.diff(z_support_np))),
        "symlog_support_spacing_max": float(np.max(np.diff(z_support_np))),
        "symlog_prediction_mean": float(np.mean(z_expectation)),
        "symlog_target_mean": float(np.mean(z_target)),
        "symlog_error_mean": float(np.mean(z_expectation - z_target)),
        "symlog_huber_grad_negative_ratio": float(np.mean((z_expectation - z_target) < 0)),
    }


def symlog_np(x: Any, np: Any) -> Any:
    return np.sign(x) * np.log(np.abs(x) + 1.0)


def losses(value_head: Any, data: dict[str, Any], bins: Any, z_support: Any, jax: Any, jnp: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    ce = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    probs = stable_softmax(logits, jnp)
    raw_expectation = twohot_pred_from_logits(logits, bins, jnp)
    z_expectation = (probs * z_support).sum(-1)
    z_target = symlog(data["target_transformed"], jnp)
    raw_aux = huber(raw_expectation - jax.lax.stop_gradient(data["target_transformed"]), jnp)
    z_aux = huber(z_expectation - jax.lax.stop_gradient(z_target), jnp)
    pred_raw = raw_expectation * data["vscale"] + data["voffset"]
    return {
        "ce": ce,
        "raw_support_aux": raw_aux,
        "symlog_aux": z_aux,
        "raw_expectation": raw_expectation,
        "symlog_expectation": z_expectation,
        "symlog_target": z_target,
        "pred_raw": pred_raw,
        "probs": probs,
        "logits": logits,
    }


def huber(error: Any, jnp: Any) -> Any:
    abs_error = jnp.abs(error)
    quadratic = jnp.minimum(abs_error, HUBER_DELTA)
    linear = abs_error - quadratic
    return 0.5 * quadratic**2 + HUBER_DELTA * linear


def total_loss(value_head: Any, data: dict[str, Any], bins: Any, z_support: Any, condition: str, alpha: float, jax: Any, jnp: Any) -> Any:
    values = losses(value_head, data, bins, z_support, jax, jnp)
    ce = values["ce"].mean()
    if condition == "B_symlog_expectation":
        return ce + alpha * values["symlog_aux"].mean()
    return ce


def gradient_norms(value_head: Any, data: dict[str, Any], bins: Any, z_support: Any, *, jax: Any, jnp: Any) -> dict[str, float]:
    ce_grad = jax.grad(lambda head: losses(head, data, bins, z_support, jax, jnp)["ce"].mean())(value_head)
    raw_grad = jax.grad(lambda head: losses(head, data, bins, z_support, jax, jnp)["raw_support_aux"].mean())(value_head)
    z_grad = jax.grad(lambda head: losses(head, data, bins, z_support, jax, jnp)["symlog_aux"].mean())(value_head)
    raw_mae_grad = jax.grad(lambda head: raw_mae_loss(head, data, bins, jnp))(value_head)
    return {
        "ce_gradient_norm": float(tree_norm(ce_grad, jax, jnp)),
        "raw_support_aux_gradient_norm": float(tree_norm(raw_grad, jax, jnp)),
        "symlog_aux_gradient_norm": float(tree_norm(z_grad, jax, jnp)),
        "raw_mae_gradient_norm": float(tree_norm(raw_mae_grad, jax, jnp)),
        "ce_vs_raw_mae_cosine": float(tree_cosine(ce_grad, raw_mae_grad, jax, jnp)),
        "raw_support_aux_vs_raw_mae_cosine": float(tree_cosine(raw_grad, raw_mae_grad, jax, jnp)),
        "symlog_aux_vs_raw_mae_cosine": float(tree_cosine(z_grad, raw_mae_grad, jax, jnp)),
        "ce_vs_symlog_aux_cosine": float(tree_cosine(ce_grad, z_grad, jax, jnp)),
    }


def raw_mae_loss(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    pred_transformed = twohot_pred_from_logits(logits, bins, jnp)
    pred = pred_transformed * data["vscale"] + data["voffset"]
    return jnp.abs(pred - data["target_raw"]).mean()


def run_condition(
    *,
    condition: str,
    current_head: Any,
    opt_state: Any,
    initial_head: Any,
    initial_snaps: dict[str, dict[str, Any]],
    fixed: dict[str, dict[str, Any]],
    bins: Any,
    z_support: Any,
    alpha: float,
    value_tx: Any,
    jax: Any,
    jnp: Any,
    np: Any,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], int]:
    import optax  # type: ignore

    @jax.jit
    def fixed_update(value_head: Any, state: Any):
        loss, grads = jax.value_and_grad(lambda head: total_loss(head, fixed["train"], bins, z_support, condition, alpha, jax, jnp))(value_head)
        updates, new_state = value_tx.update(grads, state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    rows: dict[str, list[dict[str, Any]]] = {"training": [], "group_metrics": []}
    nonfinite_count = 0
    for update in range(DIAGNOSTIC_UPDATES + 1):
        if update in SNAPSHOT_UPDATES:
            update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
            gradient = gradient_alignment_row(condition, current_head, fixed["train"], bins, z_support, alpha=alpha, jax=jax, jnp=jnp)
            for split, data in fixed.items():
                snap = snapshot_arrays_extended(current_head, data, bins, jnp, jax)
                rows["training"].append(summary_row(condition, update, split, snap, data, alpha, update_norm, gradient, np=np))
                rows["group_metrics"].extend(group_rows(condition, update, split, snap, data, initial_snaps[split], update_norm, np=np))
        if update < DIAGNOSTIC_UPDATES:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            metrics = host_metrics(step_metrics)
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                nonfinite_count += 1
                raise RuntimeError(f"Non-finite M8C-3.20 metric at update {update + 1}: {metrics}")
    return rows, {"head": current_head, "opt_state": opt_state}, nonfinite_count


def summary_row(condition: str, update: int, split: str, snap: dict[str, Any], data: dict[str, Any], alpha: float, update_norm: float, gradient: dict[str, Any], *, np: Any) -> dict[str, Any]:
    ce = np.asarray(snap["ce"])
    pred = np.asarray(snap["pred_raw"])
    target = np.asarray(snap["target_raw"])
    init_pred = pred if update == 0 else None
    # Initial prediction shift is recalculated from the persisted first rows in tests/diagnosis;
    # using data-only fields here keeps the row independent from external mutable state.
    z_support = symlog_np(np.asarray(snap["bins"]), np)
    probs = np.asarray(snap["probs"])
    z_pred = np.sum(probs * z_support, axis=-1)
    z_target = symlog_np(np.asarray(data["target_transformed"]), np)
    z_aux = huber_np(z_pred - z_target, np)
    raw_err = pred - target
    target_dist = np.asarray(snap["target_dist"])
    target_bin_prob = np.sum(probs * (target_dist > 0), axis=-1)
    expected_bin = np.sum(probs * np.arange(probs.shape[-1]), axis=-1)
    return {
        "condition": condition,
        "update": update,
        "split": split,
        "twohot_transformed_ce": float(np.mean(ce)),
        "symlog_expectation_huber": float(np.mean(z_aux)),
        "total_value_loss": float(np.mean(ce) + (alpha * np.mean(z_aux) if condition == "B_symlog_expectation" else 0.0)),
        "raw_mae": float(np.mean(np.abs(raw_err))),
        "raw_rmse": float(np.sqrt(np.mean(np.square(raw_err)))),
        "raw_prediction_mean": float(np.mean(pred)),
        "raw_prediction_bias": float(np.mean(raw_err)),
        "symlog_prediction_mean": float(np.mean(z_pred)),
        "symlog_target_mean": float(np.mean(z_target)),
        "symlog_prediction_bias": float(np.mean(z_pred - z_target)),
        "target_bin_probability_mass": float(np.mean(target_bin_prob)),
        "probability_center_of_mass": float(np.mean(expected_bin)),
        "ce_gradient_norm": gradient["ce_gradient_norm"],
        "symlog_aux_gradient_norm": gradient["symlog_aux_gradient_norm"],
        "weighted_symlog_aux_gradient_norm": gradient["weighted_symlog_aux_gradient_norm"],
        "weighted_aux_to_ce_gradient_norm_ratio": gradient["weighted_aux_to_ce_gradient_norm_ratio"],
        "total_gradient_norm": gradient["total_gradient_norm"],
        "ce_vs_raw_mae_gradient_cosine": gradient["ce_vs_raw_mae_gradient_cosine"],
        "total_objective_vs_raw_mae_gradient_cosine": gradient["total_objective_vs_raw_mae_gradient_cosine"],
        "value_head_update_norm": float(update_norm),
        "train_objective_uses_raw_value": False,
        "diagnostic_prediction_shift_placeholder": 0.0 if init_pred is not None else "",
    }


def group_rows(condition: str, update: int, split: str, snap: dict[str, Any], data: dict[str, Any], initial: dict[str, Any], update_norm: float, *, np: Any) -> list[dict[str, Any]]:
    masks = group_masks_np(initial, np)
    pred = np.asarray(snap["pred_raw"])
    target = np.asarray(snap["target_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    z_support = symlog_np(np.asarray(snap["bins"]), np)
    probs = np.asarray(snap["probs"])
    z_pred = np.sum(probs * z_support, axis=-1)
    init_z_pred = np.sum(np.asarray(initial["probs"]) * z_support, axis=-1)
    z_target = symlog_np(np.asarray(data["target_transformed"]), np)
    cur_abs = np.abs(pred - target)
    init_abs = np.abs(init_pred - target)
    z_abs = np.abs(z_pred - z_target)
    init_z_abs = np.abs(init_z_pred - z_target)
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
                "raw_mae": float(np.mean(cur_abs[mask])),
                "raw_mae_delta": float(np.mean(cur_abs[mask]) - np.mean(init_abs[mask])),
                "raw_prediction_shift": float(np.mean((pred - init_pred)[mask])),
                "symlog_abs_error": float(np.mean(z_abs[mask])),
                "symlog_abs_error_delta": float(np.mean(z_abs[mask]) - np.mean(init_z_abs[mask])),
                "symlog_prediction_shift": float(np.mean((z_pred - init_z_pred)[mask])),
                "value_head_update_norm": float(update_norm),
            }
        )
    return rows


def huber_np(error: Any, np: Any) -> Any:
    abs_error = np.abs(error)
    quadratic = np.minimum(abs_error, HUBER_DELTA)
    linear = abs_error - quadratic
    return 0.5 * quadratic**2 + HUBER_DELTA * linear


def gradient_alignment_row(condition: str, value_head: Any, data: dict[str, Any], bins: Any, z_support: Any, *, alpha: float, jax: Any, jnp: Any) -> dict[str, Any]:
    ce_grad = jax.grad(lambda head: losses(head, data, bins, z_support, jax, jnp)["ce"].mean())(value_head)
    z_grad = jax.grad(lambda head: losses(head, data, bins, z_support, jax, jnp)["symlog_aux"].mean())(value_head)
    raw_mae_grad = jax.grad(lambda head: raw_mae_loss(head, data, bins, jnp))(value_head)
    if condition == "B_symlog_expectation":
        objective_grad = jax.tree.map(lambda c, z: c + alpha * z, ce_grad, z_grad)
    else:
        objective_grad = ce_grad
    ce_norm = float(tree_norm(ce_grad, jax, jnp))
    z_norm = float(tree_norm(z_grad, jax, jnp))
    weighted = float(alpha * z_norm)
    return {
        "condition": condition,
        "ce_gradient_norm": ce_norm,
        "symlog_aux_gradient_norm": z_norm,
        "weighted_symlog_aux_gradient_norm": weighted,
        "weighted_aux_to_ce_gradient_norm_ratio": float(weighted / max(ce_norm, 1e-12)),
        "total_gradient_norm": float(tree_norm(objective_grad, jax, jnp)),
        "raw_mae_gradient_norm": float(tree_norm(raw_mae_grad, jax, jnp)),
        "ce_vs_raw_mae_gradient_cosine": float(tree_cosine(ce_grad, raw_mae_grad, jax, jnp)),
        "total_objective_vs_raw_mae_gradient_cosine": float(tree_cosine(objective_grad, raw_mae_grad, jax, jnp)),
        "symlog_aux_vs_raw_mae_gradient_cosine": float(tree_cosine(z_grad, raw_mae_grad, jax, jnp)),
    }


def one_step_probe_rows(value_head: Any, train_fixed: dict[str, Any], val_fixed: dict[str, Any], bins: Any, z_support: Any, stage_cfg: dict[str, Any], *, alpha: float, jax: Any, jnp: Any, np: Any, optax: Any) -> list[dict[str, Any]]:
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    opt_state = value_tx.init(value_head)
    initial = {
        "train": snapshot_arrays_extended(value_head, train_fixed, bins, jnp, jax),
        "validation_seed42": snapshot_arrays_extended(value_head, val_fixed, bins, jnp, jax),
    }

    def loss_for(kind: str):
        def loss(head: Any) -> Any:
            values = losses(head, train_fixed, bins, z_support, jax, jnp)
            if kind == "ce_only":
                return values["ce"].mean()
            if kind == "raw_support_aux_only":
                return values["raw_support_aux"].mean()
            if kind == "symlog_aux_only":
                return values["symlog_aux"].mean()
            if kind == "symlog_combined":
                return values["ce"].mean() + alpha * values["symlog_aux"].mean()
            raise ValueError(kind)

        return loss

    rows = []
    for kind in ("ce_only", "raw_support_aux_only", "symlog_aux_only", "symlog_combined"):
        loss, grads = jax.value_and_grad(loss_for(kind))(value_head)
        updates, _ = value_tx.update(grads, opt_state, value_head)
        probe_head = optax.apply_updates(value_head, updates)
        for split, data in (("train", train_fixed), ("validation_seed42", val_fixed)):
            before = initial[split]
            after = snapshot_arrays_extended(probe_head, data, bins, jnp, jax)
            before_pred = np.asarray(before["pred_raw"])
            after_pred = np.asarray(after["pred_raw"])
            target = np.asarray(before["target_raw"])
            before_z = np.sum(np.asarray(before["probs"]) * np.asarray(jax.device_get(z_support)), axis=-1)
            after_z = np.sum(np.asarray(after["probs"]) * np.asarray(jax.device_get(z_support)), axis=-1)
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
                    "symlog_prediction_mean_shift": float(np.mean(after_z - before_z)),
                }
            )
    return rows


def evaluate_gate(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    base0 = find_summary(rows, "A_baseline", 0, "validation_seed42")
    base10 = find_summary(rows, "A_baseline", DIAGNOSTIC_UPDATES, "validation_seed42")
    cand0 = find_summary(rows, "B_symlog_expectation", 0, "validation_seed42")
    cand10 = find_summary(rows, "B_symlog_expectation", DIAGNOSTIC_UPDATES, "validation_seed42")
    base_delta = float(base10["raw_mae"]) - float(base0["raw_mae"])
    cand_delta = float(cand10["raw_mae"]) - float(cand0["raw_mae"])
    gate = {
        "candidate_validation_raw_mae_delta": cand_delta,
        "baseline_validation_raw_mae_delta": base_delta,
        "candidate_better_than_baseline_raw_mae_drift": cand_delta < base_delta,
        "candidate_no_raw_prediction_explosion": abs(float(cand10["raw_prediction_mean"]) - float(cand0["raw_prediction_mean"])) < 1.0 and float(cand10["raw_mae"]) < 10.0,
        "candidate_ce_not_unstable": float(cand10["twohot_transformed_ce"]) <= float(cand0["twohot_transformed_ce"]) + 0.02,
        "auxiliary_does_not_dominate_gradient": float(cand10["weighted_aux_to_ce_gradient_norm_ratio"]) <= MAX_ALLOWED_WEIGHTED_AUX_TO_CE_RATIO,
        "baseline_raw_prediction_mean_shift": float(base10["raw_prediction_mean"]) - float(base0["raw_prediction_mean"]),
        "candidate_raw_prediction_mean_shift": float(cand10["raw_prediction_mean"]) - float(cand0["raw_prediction_mean"]),
    }
    gate["candidate_worth_static_followup"] = all(
        bool(gate[key])
        for key in (
            "candidate_better_than_baseline_raw_mae_drift",
            "candidate_no_raw_prediction_explosion",
            "candidate_ce_not_unstable",
            "auxiliary_does_not_dominate_gradient",
        )
    )
    return gate


def diagnose(rows: dict[str, list[dict[str, Any]]], support: dict[str, Any], gate: dict[str, Any], probe_rows: list[dict[str, Any]]) -> dict[str, Any]:
    base_out = outcome_for(rows, "A_baseline", "validation_seed42", "ce_improved_raw_worsened")
    cand_out = outcome_for(rows, "B_symlog_expectation", "validation_seed42", "ce_improved_raw_worsened")
    raw_probe = [row for row in probe_rows if row["probe"] == "raw_support_aux_only" and row["split"] == "validation_seed42"][0]
    z_probe = [row for row in probe_rows if row["probe"] == "symlog_aux_only" and row["split"] == "validation_seed42"][0]
    combined_probe = [row for row in probe_rows if row["probe"] == "symlog_combined" and row["split"] == "validation_seed42"][0]
    return {
        "primary_question": "whether symlog-uniform expectation alignment removes raw-space wide-bin gradient amplification",
        "raw_to_symlog_aux_gradient_norm_ratio": support["raw_to_symlog_aux_gradient_norm_ratio"],
        "raw_to_symlog_dE_dlogit_q99_ratio": support["raw_to_symlog_dE_dlogit_q99_ratio"],
        "raw_support_aux_only_validation_shift": raw_probe["raw_prediction_mean_shift"],
        "symlog_aux_only_validation_shift": z_probe["raw_prediction_mean_shift"],
        "symlog_combined_validation_shift": combined_probe["raw_prediction_mean_shift"],
        "baseline_validation_raw_mae_delta": gate["baseline_validation_raw_mae_delta"],
        "candidate_validation_raw_mae_delta": gate["candidate_validation_raw_mae_delta"],
        "baseline_ce_improved_raw_worsened_ratio": float(base_out["sample_ratio"]) if base_out else None,
        "candidate_ce_improved_raw_worsened_ratio": float(cand_out["sample_ratio"]) if cand_out else None,
        "ce_improved_raw_worsened_ratio_reduced": bool(base_out and cand_out and float(cand_out["sample_ratio"]) < float(base_out["sample_ratio"])),
        "candidate_no_raw_prediction_explosion": gate["candidate_no_raw_prediction_explosion"],
        "candidate_auxiliary_dominates": not gate["auxiliary_does_not_dominate_gradient"],
        "candidate_worth_next_static_or_short_smoke": gate["candidate_worth_static_followup"],
        "recommended_next_single_factor": "If this candidate is stable, run one guarded 10-update fixed-target comparison with explicit symlog-support objective reporting; do not replace official value head yet.",
    }


def draw_plots(output_dir: Path) -> None:
    try:
        import csv
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    path = output_dir / "symlog_expectation_training_history.csv"
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["split"] == "validation_seed42"]
        for key, filename in (("raw_mae", "validation_raw_mae.png"), ("symlog_prediction_bias", "symlog_prediction_bias.png")):
            plt.figure(figsize=(7, 4))
            for condition in sorted({row["condition"] for row in rows}):
                subset = [row for row in rows if row["condition"] == condition]
                plt.plot([int(row["update"]) for row in subset], [float(row[key]) for row in subset], label=condition)
            plt.xlabel("diagnostic update")
            plt.ylabel(key)
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / filename)
            plt.close()
