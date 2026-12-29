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
from .value_stack_ce_update_bias_audit import (
    bin_movement_group_rows,
    ce_loss_for_mask,
    group_masks_jnp,
    group_update_rows,
    outcome_comparison_rows,
    sample_probability_movement_rows,
)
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


DEFAULT_METRIC_ALIGNED_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_metric_aligned_objective_smoke"
ALPHA = 1e-7
HUBER_DELTA = 1.0
FIRST_GATE_UPDATES = 10
MAX_UPDATES = 50
FIRST_STAGE_SNAPSHOTS = (0, 1, 2, 5, 10)
FULL_SNAPSHOTS = (0, 5, 10, 20, 30, 40, 50)


def run_value_metric_aligned_objective_smoke(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_METRIC_ALIGNED_DIR,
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
    effective_config["stages"]["value_metric_aligned_objective_smoke"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_metric_aligned_objective_smoke"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "conditions": ["A_baseline_twohot_CE", "B_metric_aligned_CE_plus_raw_Huber"],
            "candidate_alpha": ALPHA,
            "huber_delta": HUBER_DELTA,
            "raw_aux_scale_source": "fixed_train_lambda_return_target_q95_abs_clamped_min_1",
            "first_gate_updates": FIRST_GATE_UPDATES,
            "maximum_updates_if_gate_passes": MAX_UPDATES,
            "single_factor_condition": "add alpha * normalized raw Huber auxiliary to two-hot CE",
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
        raise RuntimeError(f"M8C-3.17 requires GPU backend, got {backend} {devices}")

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
            "same_fixed_batch_latent_target_as_M8C_3_16": True,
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
    raw_scale = robust_raw_scale(train_fixed["target_raw"], jax=jax, jnp=jnp, np=np)
    write_json(
        output_dir / "raw_auxiliary_scale_audit.json",
        {
            "alpha": ALPHA,
            "huber_delta": HUBER_DELTA,
            "scale_source": "q95(abs(train fixed raw lambda-return target)), min clamp 1.0",
            "raw_aux_scale": float(raw_scale),
            "validation_used_for_scale": False,
            "scale_frozen_for_all_updates": True,
        },
    )

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    initial_head = jax.tree.map(lambda x: x.copy(), value_params["value_head"])
    initial_snaps = {split: snapshot_arrays_extended(initial_head, data, bins, jnp, jax) for split, data in fixed.items()}
    initial_grad_rows = {}
    for condition in ("A_baseline", "B_metric_aligned"):
        initial_grad_rows[condition] = gradient_alignment_row(condition, initial_head, train_fixed, bins, raw_scale, jax=jax, jnp=jnp)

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
    for condition in ("A_baseline", "B_metric_aligned"):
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
            raw_scale=raw_scale,
            value_tx=value_tx,
            max_updates=FIRST_GATE_UPDATES,
            snapshots=FIRST_STAGE_SNAPSHOTS,
            jax=jax,
            jnp=jnp,
            np=np,
        )
        nonfinite_count += condition_nonfinite
        merge_rows(rows, condition_rows)

    gate = evaluate_gate(rows)
    if gate["allow_continue_to_50"]:
        for condition in ("A_baseline", "B_metric_aligned"):
            current_head = condition_states[condition]["head"]
            opt_state = condition_states[condition]["opt_state"]
            condition_rows, condition_states[condition], condition_nonfinite = run_condition(
                condition=condition,
                current_head=current_head,
                opt_state=opt_state,
                initial_head=initial_head,
                initial_snaps=initial_snaps,
                fixed=fixed,
                bins=bins,
                raw_scale=raw_scale,
                value_tx=value_tx,
                max_updates=MAX_UPDATES,
                snapshots=tuple(step for step in FULL_SNAPSHOTS if step > FIRST_GATE_UPDATES),
                jax=jax,
                jnp=jnp,
                np=np,
                start_update=FIRST_GATE_UPDATES,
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
        rows["gradient_alignment"].append(gradient_alignment_row(condition, final_head, train_fixed, bins, raw_scale, jax=jax, jnp=jnp))
    for condition, row in initial_grad_rows.items():
        initial = dict(row)
        initial["update"] = 0
        rows["gradient_alignment"].append(initial)

    final_value = {**value_params, "value_head": condition_states["B_metric_aligned"]["head"]}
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
    diagnosis = diagnose_metric_candidate(rows, gate, hard)

    write_json(output_dir / "slowtar_fix_audit.json", slowtar_fix_audit(original_stage_cfg, stage_cfg))
    write_json(output_dir / "twohot_bins_audit.json", twohot_bins_audit(bins, jax=jax, np=np))
    write_rows(output_dir / "candidate_training_history.csv", rows["training"])
    write_rows(output_dir / "candidate_group_metrics.csv", rows["group_metrics"])
    write_rows(output_dir / "candidate_bin_movement.csv", rows["bin_movement"])
    write_rows(output_dir / "candidate_outcome_comparison.csv", rows["outcomes"])
    write_rows(output_dir / "candidate_sample_movement.csv", rows["sample_movement"])
    write_rows(output_dir / "candidate_gradient_alignment.csv", rows["gradient_alignment"])
    write_json(output_dir / "ten_update_gate.json", gate)
    write_json(output_dir / "metric_aligned_candidate_diagnosis.json", diagnosis)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    draw_metric_candidate_plots(output_dir)

    manifest = {
        "stage": "M8C-3.17_metric_aligned_value_objective_candidate_smoke",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "candidate_alpha": ALPHA,
        "huber_delta": HUBER_DELTA,
        "raw_aux_scale": float(raw_scale),
        "ten_update_gate": gate,
        "ran_to_50_updates": bool(gate["allow_continue_to_50"]),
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


def robust_raw_scale(target_raw: Any, *, jax: Any, jnp: Any, np: Any) -> float:
    target = np.asarray(jax.device_get(target_raw)).reshape(-1)
    return float(max(np.quantile(np.abs(target), 0.95), 1.0))


def raw_huber_loss(pred_raw: Any, target_raw: Any, scale: float, jnp: Any) -> Any:
    error = (pred_raw - target_raw) / float(scale)
    abs_error = jnp.abs(error)
    quadratic = jnp.minimum(abs_error, HUBER_DELTA)
    linear = abs_error - quadratic
    return 0.5 * quadratic**2 + HUBER_DELTA * linear


def value_losses(value_head: Any, data: dict[str, Any], bins: Any, scale: float, jax: Any, jnp: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    ce = twohot_loss(logits, jax.lax.stop_gradient(data["target_transformed"]), bins, jnp)
    probs = stable_softmax(logits, jnp)
    pred_raw = (probs * bins).sum(-1) * data["vscale"] + data["voffset"]
    raw_aux = raw_huber_loss(pred_raw, jax.lax.stop_gradient(data["target_raw"]), scale, jnp)
    return {"ce": ce, "raw_aux": raw_aux, "pred_raw": pred_raw, "logits": logits}


def total_loss(value_head: Any, data: dict[str, Any], bins: Any, scale: float, condition: str, jax: Any, jnp: Any) -> Any:
    losses = value_losses(value_head, data, bins, scale, jax, jnp)
    ce = losses["ce"].mean()
    raw_aux = losses["raw_aux"].mean()
    if condition == "B_metric_aligned":
        return ce + ALPHA * raw_aux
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
    raw_scale: float,
    value_tx: Any,
    max_updates: int,
    snapshots: tuple[int, ...],
    jax: Any,
    jnp: Any,
    np: Any,
    start_update: int = 0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], int]:
    import optax  # type: ignore

    @jax.jit
    def fixed_update(value_head: Any, state: Any):
        loss, grads = jax.value_and_grad(lambda head: total_loss(head, fixed["train"], bins, raw_scale, condition, jax, jnp))(value_head)
        updates, new_state = value_tx.update(grads, state, value_head)
        new_head = optax.apply_updates(value_head, updates)
        return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads)}

    rows: dict[str, list[dict[str, Any]]] = {"training": [], "group_metrics": [], "bin_movement": []}
    nonfinite_count = 0
    for update in range(start_update, max_updates + 1):
        if update in snapshots:
            update_norm = tree_stats(initial_head, current_head, jax=jax, np=np)["update_norm"]
            gradient = gradient_alignment_row(condition, current_head, fixed["train"], bins, raw_scale, jax=jax, jnp=jnp)
            for split, data in fixed.items():
                snap = snapshot_arrays_extended(current_head, data, bins, jnp, jax)
                rows["training"].append(summary_row(condition, update, split, snap, initial_snaps[split], raw_scale, update_norm, gradient))
                group_rows = group_update_rows(update, split, snap, initial_snaps[split], update_norm, np=np)
                for row in group_rows:
                    row["condition"] = condition
                rows["group_metrics"].extend(group_rows)
                movement = bin_movement_group_rows(update, split, snap, initial_snaps[split], np=np)
                for row in movement:
                    row["condition"] = condition
                rows["bin_movement"].extend(movement)
        if update < max_updates:
            current_head, opt_state, step_metrics = fixed_update(current_head, opt_state)
            metrics = host_metrics(step_metrics)
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                nonfinite_count += 1
                raise RuntimeError(f"Non-finite M8C-3.17 metric at update {update + 1}: {metrics}")
    return rows, {"head": current_head, "opt_state": opt_state}, nonfinite_count


def merge_rows(dst: dict[str, list[dict[str, Any]]], src: dict[str, list[dict[str, Any]]]) -> None:
    for key, values in src.items():
        dst.setdefault(key, []).extend(values)


def summary_row(condition: str, update: int, split: str, snap: dict[str, Any], initial: dict[str, Any], raw_scale: float, update_norm: float, gradient: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    ce = np.asarray(snap["ce"])
    pred = np.asarray(snap["pred_raw"])
    target = np.asarray(snap["target_raw"])
    init_pred = np.asarray(initial["pred_raw"])
    raw_aux = huber_np((pred - target) / raw_scale, np)
    total = float(np.mean(ce) + (ALPHA * np.mean(raw_aux) if condition == "B_metric_aligned" else 0.0))
    probs = np.asarray(snap["probs"])
    target_dist = np.asarray(snap["target_dist"])
    target_bin_prob = np.sum(probs * (target_dist > 0), axis=-1)
    expected_bin = np.sum(probs * np.arange(probs.shape[-1]), axis=-1)
    raw_err = pred - target
    return {
        "condition": condition,
        "update": update,
        "split": split,
        "transformed_ce": float(np.mean(ce)),
        "raw_auxiliary_loss": float(np.mean(raw_aux)),
        "total_value_loss": total,
        "raw_mae": float(np.mean(np.abs(raw_err))),
        "raw_rmse": float(np.sqrt(np.mean(np.square(raw_err)))),
        "raw_prediction_mean": float(np.mean(pred)),
        "raw_prediction_bias": float(np.mean(raw_err)),
        "raw_prediction_mean_shift": float(np.mean(pred) - np.mean(init_pred)),
        "target_bin_probability_mass": float(np.mean(target_bin_prob)),
        "probability_center_of_mass": float(np.mean(expected_bin)),
        "ce_vs_raw_mae_gradient_cosine": gradient["ce_vs_raw_mae_gradient_cosine"],
        "objective_vs_raw_mae_gradient_cosine": gradient["objective_vs_raw_mae_gradient_cosine"],
        "ce_gradient_norm": gradient["ce_gradient_norm"],
        "raw_aux_gradient_norm": gradient["raw_aux_gradient_norm"],
        "objective_gradient_norm": gradient["objective_gradient_norm"],
        "raw_aux_to_ce_gradient_norm_ratio": gradient["raw_aux_to_ce_gradient_norm_ratio"],
        "value_head_update_norm": float(update_norm),
    }


def huber_np(error: Any, np: Any) -> Any:
    abs_error = np.abs(error)
    quadratic = np.minimum(abs_error, HUBER_DELTA)
    linear = abs_error - quadratic
    return 0.5 * quadratic**2 + HUBER_DELTA * linear


def gradient_alignment_row(condition: str, value_head: Any, data: dict[str, Any], bins: Any, scale: float, *, jax: Any, jnp: Any) -> dict[str, Any]:
    ce_grad = jax.grad(lambda head: value_losses(head, data, bins, scale, jax, jnp)["ce"].mean())(value_head)
    raw_aux_grad = jax.grad(lambda head: value_losses(head, data, bins, scale, jax, jnp)["raw_aux"].mean())(value_head)
    raw_mae_grad = jax.grad(lambda head: raw_mae_loss(head, data, bins, jnp))(value_head)
    if condition == "B_metric_aligned":
        objective_grad = jax.tree.map(lambda c, r: c + ALPHA * r, ce_grad, raw_aux_grad)
    else:
        objective_grad = ce_grad
    ce_norm = float(tree_norm(ce_grad, jax, jnp))
    raw_aux_norm = float(tree_norm(raw_aux_grad, jax, jnp))
    objective_norm = float(tree_norm(objective_grad, jax, jnp))
    return {
        "condition": condition,
        "ce_gradient_norm": ce_norm,
        "raw_aux_gradient_norm": raw_aux_norm,
        "objective_gradient_norm": objective_norm,
        "raw_mae_gradient_norm": float(tree_norm(raw_mae_grad, jax, jnp)),
        "raw_aux_to_ce_gradient_norm_ratio": float((ALPHA * raw_aux_norm) / max(ce_norm, 1e-12)),
        "ce_vs_raw_mae_gradient_cosine": float(tree_cosine(ce_grad, raw_mae_grad, jax, jnp)),
        "objective_vs_raw_mae_gradient_cosine": float(tree_cosine(objective_grad, raw_mae_grad, jax, jnp)),
        "raw_aux_vs_raw_mae_gradient_cosine": float(tree_cosine(raw_aux_grad, raw_mae_grad, jax, jnp)),
    }


def raw_mae_loss(value_head: Any, data: dict[str, Any], bins: Any, jnp: Any) -> Any:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred = (probs * bins).sum(-1) * data["vscale"] + data["voffset"]
    return jnp.abs(pred - data["target_raw"]).mean()


def evaluate_gate(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    base0 = find_summary(rows, "A_baseline", 0, "validation_seed42")
    base10 = find_summary(rows, "A_baseline", FIRST_GATE_UPDATES, "validation_seed42")
    cand0 = find_summary(rows, "B_metric_aligned", 0, "validation_seed42")
    cand10 = find_summary(rows, "B_metric_aligned", FIRST_GATE_UPDATES, "validation_seed42")
    base_mae_delta = float(base10["raw_mae"]) - float(base0["raw_mae"])
    cand_mae_delta = float(cand10["raw_mae"]) - float(cand0["raw_mae"])
    base_shift = abs(float(base10["raw_prediction_mean_shift"]))
    cand_shift = abs(float(cand10["raw_prediction_mean_shift"]))
    base_com_delta = float(base10["probability_center_of_mass"]) - float(base0["probability_center_of_mass"])
    cand_com_delta = float(cand10["probability_center_of_mass"]) - float(cand0["probability_center_of_mass"])
    gate = {
        "candidate_validation_raw_mae_delta": cand_mae_delta,
        "baseline_validation_raw_mae_delta": base_mae_delta,
        "candidate_better_than_baseline_raw_mae_drift": cand_mae_delta < base_mae_delta,
        "candidate_not_obviously_worse_than_update0": cand_mae_delta <= 0.0025,
        "candidate_ce_not_unstable": float(cand10["transformed_ce"]) <= float(cand0["transformed_ce"]) + 0.02,
        "prediction_downward_shift_reduced": cand_shift <= 0.75 * max(base_shift, 1e-12),
        "candidate_probability_com_not_more_wrong": cand_com_delta >= 0.75 * base_com_delta if base_com_delta < 0 else cand_com_delta >= base_com_delta,
        "gradient_norm_not_exploded": float(cand10["objective_gradient_norm"]) <= 5.0 * max(float(base10["objective_gradient_norm"]), 1e-12),
        "baseline_prediction_mean_shift": float(base10["raw_prediction_mean_shift"]),
        "candidate_prediction_mean_shift": float(cand10["raw_prediction_mean_shift"]),
        "baseline_probability_center_of_mass_delta": base_com_delta,
        "candidate_probability_center_of_mass_delta": cand_com_delta,
    }
    gate["allow_continue_to_50"] = all(
        bool(gate[key])
        for key in (
            "candidate_better_than_baseline_raw_mae_drift",
            "candidate_not_obviously_worse_than_update0",
            "candidate_ce_not_unstable",
            "prediction_downward_shift_reduced",
            "candidate_probability_com_not_more_wrong",
            "gradient_norm_not_exploded",
        )
    )
    return gate


def find_summary(rows: dict[str, list[dict[str, Any]]], condition: str, update: int, split: str) -> dict[str, Any]:
    for row in rows["training"]:
        if row["condition"] == condition and int(row["update"]) == update and row["split"] == split:
            return row
    raise KeyError((condition, update, split))


def diagnose_metric_candidate(rows: dict[str, list[dict[str, Any]]], gate: dict[str, Any], hard: dict[str, int]) -> dict[str, Any]:
    final_step = 50 if gate["allow_continue_to_50"] else 10
    base0 = find_summary(rows, "A_baseline", 0, "validation_seed42")
    basef = find_summary(rows, "A_baseline", final_step, "validation_seed42")
    cand0 = find_summary(rows, "B_metric_aligned", 0, "validation_seed42")
    candf = find_summary(rows, "B_metric_aligned", final_step, "validation_seed42")
    base_out = outcome_for(rows, "A_baseline", "validation_seed42", "ce_improved_raw_worsened")
    cand_out = outcome_for(rows, "B_metric_aligned", "validation_seed42", "ce_improved_raw_worsened")
    group_improvements = candidate_group_improvements(rows, final_step)
    return {
        "final_step": final_step,
        "continued_to_50_updates": bool(gate["allow_continue_to_50"]),
        "candidate_raw_validation_mae_better_than_baseline": float(candf["raw_mae"]) < float(basef["raw_mae"]),
        "baseline_validation_raw_mae_delta": float(basef["raw_mae"]) - float(base0["raw_mae"]),
        "candidate_validation_raw_mae_delta": float(candf["raw_mae"]) - float(cand0["raw_mae"]),
        "candidate_transformed_ce_delta": float(candf["transformed_ce"]) - float(cand0["transformed_ce"]),
        "baseline_prediction_mean_shift": float(basef["raw_prediction_mean_shift"]),
        "candidate_prediction_mean_shift": float(candf["raw_prediction_mean_shift"]),
        "prediction_downward_shift_reduced": abs(float(candf["raw_prediction_mean_shift"])) < abs(float(basef["raw_prediction_mean_shift"])),
        "baseline_ce_improved_raw_worsened_ratio": float(base_out["sample_ratio"]) if base_out else None,
        "candidate_ce_improved_raw_worsened_ratio": float(cand_out["sample_ratio"]) if cand_out else None,
        "ce_improved_raw_worsened_ratio_reduced": bool(base_out and cand_out and float(cand_out["sample_ratio"]) < float(base_out["sample_ratio"])),
        "baseline_objective_vs_raw_mae_cosine": float(basef["objective_vs_raw_mae_gradient_cosine"]),
        "candidate_objective_vs_raw_mae_cosine": float(candf["objective_vs_raw_mae_gradient_cosine"]),
        "gradient_alignment_improved": float(candf["objective_vs_raw_mae_gradient_cosine"]) > float(basef["objective_vs_raw_mae_gradient_cosine"]),
        "raw_aux_gradient_dominates": float(candf["raw_aux_to_ce_gradient_norm_ratio"]) > 1.0,
        "group_improvements": group_improvements,
        "ten_update_gate": gate,
        "candidate_satisfies_short_stability_conditions": bool(gate["allow_continue_to_50"]) and all(value == 0 for value in hard.values()),
        "recommended_next": "If candidate fails gate, stop and diagnose a different metric-aligned objective; do not tune alpha by sweep.",
        "hard_errors_zero": all(value == 0 for value in hard.values()),
    }


def outcome_for(rows: dict[str, list[dict[str, Any]]], condition: str, split: str, outcome: str) -> dict[str, Any] | None:
    for row in rows["outcomes"]:
        if row.get("condition") == condition and row.get("split") == split and row.get("outcome") == outcome:
            return row
    return None


def candidate_group_improvements(rows: dict[str, list[dict[str, Any]]], final_step: int) -> dict[str, Any]:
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
        cand0 = find_group(rows, "B_metric_aligned", 0, "validation_seed42", group)
        candf = find_group(rows, "B_metric_aligned", final_step, "validation_seed42", group)
        base_delta = float(basef["raw_mae"]) - float(base0["raw_mae"])
        cand_delta = float(candf["raw_mae"]) - float(cand0["raw_mae"])
        out[group] = {"baseline_raw_mae_delta": base_delta, "candidate_raw_mae_delta": cand_delta, "candidate_better": cand_delta < base_delta}
    return out


def find_group(rows: dict[str, list[dict[str, Any]]], condition: str, update: int, split: str, group: str) -> dict[str, Any]:
    for row in rows["group_metrics"]:
        if row.get("condition") == condition and int(row["update"]) == update and row["split"] == split and row["group"] == group:
            return row
    raise KeyError((condition, update, split, group))


def normalize_hard_errors(counter: Counter) -> dict[str, int]:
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


def draw_metric_candidate_plots(output_dir: Path) -> None:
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
        ("transformed_ce", "validation_transformed_ce.png"),
        ("raw_prediction_mean_shift", "prediction_mean_shift.png"),
        ("objective_vs_raw_mae_gradient_cosine", "objective_raw_gradient_cosine.png"),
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
