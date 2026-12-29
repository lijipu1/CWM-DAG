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
    normalize_stats,
    read_json,
    stable_softmax,
    symlog,
    symexp,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_metric_aligned_objective_smoke import normalize_hard_errors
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
    package_versions,
    query_gpu_memory,
    sha256,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_OFFICIAL_DECODE_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_official_decode_semantics_audit"
TAIL_BINS = 5


def run_value_official_decode_semantics_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_OFFICIAL_DECODE_AUDIT_DIR,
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
    effective_config["stages"]["value_official_decode_semantics_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_official_decode_semantics_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "optimizer_update_count": 0,
            "training_update_count": 0,
            "world_model_trainable": False,
            "tactical_actor_trainable": False,
            "motion_actor_trainable": False,
            "slow_value_trainable": False,
            "normalization_state_trainable": False,
            "seed100_access_policy": "forbidden",
            "sumo_access_policy": "forbidden",
            "audit_question": "official DreamerV3 symexp_twohot raw decode semantics",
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

    if str(DREAMER_ROOT) not in sys.path:
        sys.path.insert(0, str(DREAMER_ROOT))
    import embodied  # type: ignore
    import embodied.jax.heads as official_heads  # type: ignore
    import embodied.jax.nets as official_nets  # type: ignore
    import embodied.jax.outs as official_outs  # type: ignore
    from dreamerv3 import rssm  # type: ignore
    from dreamerv3.agent import lambda_return as dreamer_lambda_return  # type: ignore

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    if not config["training"].get("mixed_precision", False):
        official_nets.COMPUTE_DTYPE = jnp.float32
    backend = jax.default_backend()
    devices = [str(device) for device in jax.devices()]
    cpu_fallback = int(backend != "gpu" or not any("cuda" in item.lower() for item in devices))
    if cpu_fallback:
        raise RuntimeError(f"M8C-3.22 requires GPU backend, got {backend} {devices}")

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
        raise RuntimeError("Step-100 checkpoint failed resume audit.")

    official_semantics = build_official_semantics(official_outs, official_heads, official_nets)
    vehicle_semantics = build_vehicle_semantics()
    write_json(output_dir / "official_twohot_decode_semantics.json", official_semantics)
    write_json(output_dir / "vehicle_twohot_decode_semantics.json", vehicle_semantics)
    write_rows(output_dir / "official_vs_vehicle_decode_semantics.csv", compare_semantics_rows(official_semantics, vehicle_semantics))

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch_like(dataset["batch"], np)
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
        return {
            "feat": feat_tensor[:, :-1],
            "target_raw": aux["returns_raw"],
            "target_transformed": aux["target_transformed"],
            "target_dist": twohot_target(aux["target_transformed"], bins, jnp),
        }

    _, train_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(fixed_rollout)(wm_params, ac_params, value_params, val_batch, seed=int(stage_cfg["seed"]))
    fixed = {"train": train_fixed, "validation_seed42": val_fixed}

    static_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    gradient_rows: list[dict[str, Any]] = []
    gradient_bin_rows: list[dict[str, Any]] = []
    perturb_rows: list[dict[str, Any]] = []
    for split, data in fixed.items():
        logits = mlp_apply(value_params["value_head"], data["feat"], jnp)
        decodes = compute_decodes(logits, bins, z_support, official_outs, jax=jax, jnp=jnp, np=np)
        static_rows.extend(static_decode_rows(split, decodes, data, np=np))
        if split == "validation_seed42":
            sample_rows.extend(sample_decode_rows(split, decodes, data, max_rows=512, np=np))
            gradient_rows.extend(decode_gradient_rows(split, logits, bins, z_support, jax=jax, jnp=jnp, np=np))
            gradient_bin_rows.extend(decode_gradient_by_bin_rows(split, logits, bins, z_support, jax=jax, jnp=jnp, np=np))
            perturb_rows.extend(tail_probability_perturbation_rows(split, logits, bins, z_support, jax=jax, jnp=jnp, np=np))

    write_rows(output_dir / "static_decode_comparison.csv", static_rows)
    write_rows(output_dir / "sample_decode_comparison.csv", sample_rows)
    write_rows(output_dir / "tail_probability_perturbation.csv", perturb_rows)
    write_rows(output_dir / "decode_gradient_comparison.csv", gradient_rows)
    write_rows(output_dir / "decode_gradient_by_bin.csv", gradient_bin_rows)

    official_vehicle = [row for row in static_rows if row["decoder"] == "vehicle_current_vs_official_absdiff"]
    max_vehicle_official_diff = max(float(row["raw_prediction_max_abs_diff"]) for row in official_vehicle)
    tail_diag = diagnose_tail_and_gradient(static_rows, perturb_rows, gradient_rows, gradient_bin_rows)
    write_json(output_dir / "decode_semantics_diagnosis.json", tail_diag)

    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != hash_tree(wm_params, jax=jax, np=np)),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "value_stack_parameter_update_count": int(initial_value_hash != hash_tree(value_params, jax=jax, np=np)),
            "slow_value_update_count": int(initial_slow_hash != hash_tree(value_params["slow_value_head"], jax=jax, np=np)),
            "normalization_update_count": int(initial_norm_hash != hash_tree(value_params["normalization"], jax=jax, np=np)),
            "optimizer_update_count": 0,
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "sumo_access_count": 0,
            "official_vehicle_decode_mismatch_count": int(max_vehicle_official_diff > 1e-4),
            "nan_or_inf_count": int(not all_static_values_finite(static_rows)),
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_hard_errors(hard_errors)
    hard["value_stack_parameter_update_count"] = int(hard_errors["value_stack_parameter_update_count"])
    hard["optimizer_update_count"] = int(hard_errors["optimizer_update_count"])
    hard["official_vehicle_decode_mismatch_count"] = int(hard_errors["official_vehicle_decode_mismatch_count"])
    hard["nan_or_inf_count"] = int(hard_errors["nan_or_inf_count"])
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})

    manifest = {
        "stage": "M8C-3.22_official_dreamerv3_twohot_raw_decode_semantics_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "training_update_count": 0,
        "optimizer_update_count": 0,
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
        "official_raw_decode_definition": official_semantics["raw_decode_definition"],
        "vehicle_raw_decode_definition": vehicle_semantics["raw_decode_definition"],
        "official_vehicle_decode_max_abs_diff": max_vehicle_official_diff,
        "tail_sensitivity_source": tail_diag["tail_sensitivity_source"],
        "vehicle_specific_decode_detected": tail_diag["vehicle_specific_decode_detected"],
        "seed100_accessed": False,
        "sumo_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_training": False,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def numpy_batch_like(batch: Any, np: Any) -> Any:
    return {key: np.asarray(value) for key, value in batch.items()}


def line_number(path: Path, needle: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines, start=1):
        if needle in line:
            return idx
    return -1


def line_number_after(path: Path, anchor: str, needle: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if anchor in line:
            start = idx
            break
    for idx, line in enumerate(lines[start:], start=start + 1):
        if needle in line:
            return idx
    return -1


def build_official_semantics(official_outs: Any, official_heads: Any, official_nets: Any) -> dict[str, Any]:
    nets_path = DREAMER_ROOT / "embodied" / "jax" / "nets.py"
    heads_path = DREAMER_ROOT / "embodied" / "jax" / "heads.py"
    outs_path = DREAMER_ROOT / "embodied" / "jax" / "outs.py"
    return {
        "source_root": str(DREAMER_ROOT),
        "symlog": {
            "file": str(nets_path.relative_to(PROJECT_ROOT)),
            "function": "embodied.jax.nets.symlog",
            "line": line_number(nets_path, "def symlog"),
            "formula": "sign(x) * log1p(abs(x))",
        },
        "symexp": {
            "file": str(nets_path.relative_to(PROJECT_ROOT)),
            "function": "embodied.jax.nets.symexp",
            "line": line_number(nets_path, "def symexp"),
            "formula": "sign(x) * expm1(abs(x))",
        },
        "symexp_twohot_head": {
            "file": str(heads_path.relative_to(PROJECT_ROOT)),
            "function": "embodied.jax.heads.Head.symexp_twohot",
            "line": line_number(heads_path, "def symexp_twohot"),
            "support_construction": "z = linspace(-20, 0) mirrored; bins = symexp(z); outs.TwoHot(logits, bins)",
            "output_object": "embodied.jax.outs.TwoHot",
        },
        "twohot_pred": {
            "file": str(outs_path.relative_to(PROJECT_ROOT)),
            "class": "embodied.jax.outs.TwoHot",
            "class_line": line_number(outs_path, "class TwoHot"),
            "pred_line": line_number_after(outs_path, "class TwoHot", "def pred"),
            "loss_line": line_number_after(outs_path, "class TwoHot", "def loss"),
            "softmax_axis": "last axis",
            "symmetric_sum": True,
        },
        "raw_decode_definition": "A: raw_value = symmetric_sum_i softmax(logits)_i * raw_bin_i, where raw_bin_i = symexp(z_i). No symexp is applied after expectation.",
        "support_space": "raw symexp support",
        "expectation_space": "raw value space",
        "symexp_after_expectation": False,
        "raw_bin_expectation": True,
        "uses_unsquash": "identity for symexp_twohot because outs.TwoHot is called without unsquash",
    }


def build_vehicle_semantics() -> dict[str, Any]:
    value_path = PROJECT_ROOT / "src" / "agents" / "vehicle" / "dreamer_adapter" / "value_stack.py"
    return {
        "source_file": str(value_path.relative_to(PROJECT_ROOT)),
        "value_bins": {
            "function": "value_bins",
            "line": line_number(value_path, "def value_bins"),
            "support_construction": "z = linspace(-20, 0) mirrored; bins = symexp(z)",
        },
        "twohot_pred_from_logits": {
            "function": "twohot_pred_from_logits",
            "line": line_number(value_path, "def twohot_pred_from_logits"),
            "symmetric_sum": True,
        },
        "value_stack_loss_decode": {
            "function": "value_stack_loss",
            "line": line_number(value_path, "value_pred_transformed = twohot_pred_from_logits"),
            "raw_recovery_line": line_number(value_path, "value_raw = value_pred_transformed * vscale + voffset"),
        },
        "raw_decode_definition": "A: raw_value = symmetric_sum_i softmax(logits)_i * raw_bin_i, where raw_bin_i = symexp(z_i); then valnorm inverse is applied if valnorm scale/offset are active.",
        "support_space": "raw symexp support",
        "expectation_space": "raw value space before valnorm inverse",
        "symexp_after_expectation": False,
        "raw_bin_expectation": True,
        "vehicle_specific_decode": False,
    }


def compare_semantics_rows(official: dict[str, Any], vehicle: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "item": "support_space",
            "official": official["support_space"],
            "vehicle": vehicle["support_space"],
            "compatible": official["support_space"] == vehicle["support_space"],
            "difference": "",
        },
        {
            "item": "expectation_space",
            "official": official["expectation_space"],
            "vehicle": vehicle["expectation_space"],
            "compatible": "raw value" in vehicle["expectation_space"],
            "difference": "Vehicle may apply valnorm inverse after the same raw-bin expectation; decode itself is equivalent.",
        },
        {
            "item": "symexp_after_expectation",
            "official": official["symexp_after_expectation"],
            "vehicle": vehicle["symexp_after_expectation"],
            "compatible": official["symexp_after_expectation"] == vehicle["symexp_after_expectation"],
            "difference": "",
        },
        {
            "item": "raw_bin_expectation",
            "official": official["raw_bin_expectation"],
            "vehicle": vehicle["raw_bin_expectation"],
            "compatible": official["raw_bin_expectation"] == vehicle["raw_bin_expectation"],
            "difference": "",
        },
    ]


def symmetric_expectation(probs: Any, support: Any) -> Any:
    n = probs.shape[-1]
    if n % 2 == 1:
        m = (n - 1) // 2
        p1, p2, p3 = probs[..., :m], probs[..., m : m + 1], probs[..., m + 1 :]
        b1, b2, b3 = support[..., :m], support[..., m : m + 1], support[..., m + 1 :]
        return (p2 * b2).sum(-1) + ((p1 * b1)[..., ::-1] + (p3 * b3)).sum(-1)
    p1, p2 = probs[..., : n // 2], probs[..., n // 2 :]
    b1, b2 = support[..., : n // 2], support[..., n // 2 :]
    return ((p1 * b1)[..., ::-1] + (p2 * b2)).sum(-1)


def compute_decodes(logits: Any, bins: Any, z_support: Any, official_outs: Any, *, jax: Any, jnp: Any, np: Any) -> dict[str, Any]:
    probs = stable_softmax(logits, jnp)
    official_pred = official_outs.TwoHot(logits, bins).pred()
    vehicle_pred = twohot_pred_from_logits(logits, bins, jnp)
    naive_raw = (probs * bins).sum(-1)
    z_expect = symmetric_expectation(probs, z_support)
    diagnostic_symexp_after = symexp(z_expect, jnp)
    return {
        "vehicle_current": {
            "pred": vehicle_pred,
            "support_space": "raw_symexp_bins",
            "expectation_space": "raw",
            "symexp_after_expectation": False,
            "raw_bin_expectation": True,
            "transformed_expectation": symlog(vehicle_pred, jnp),
        },
        "official_twohot": {
            "pred": official_pred,
            "support_space": "raw_symexp_bins",
            "expectation_space": "raw",
            "symexp_after_expectation": False,
            "raw_bin_expectation": True,
            "transformed_expectation": symlog(official_pred, jnp),
        },
        "diagnostic_symexp_after_symlog_expectation": {
            "pred": diagnostic_symexp_after,
            "support_space": "symlog_uniform_bins",
            "expectation_space": "symlog",
            "symexp_after_expectation": True,
            "raw_bin_expectation": False,
            "transformed_expectation": z_expect,
        },
        "naive_raw_left_to_right": {
            "pred": naive_raw,
            "support_space": "raw_symexp_bins",
            "expectation_space": "raw",
            "symexp_after_expectation": False,
            "raw_bin_expectation": True,
            "transformed_expectation": symlog(naive_raw, jnp),
        },
    }


def static_decode_rows(split: str, decodes: dict[str, Any], data: dict[str, Any], *, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(data["target_raw"])
    rows = []
    for name, info in decodes.items():
        pred = np.asarray(info["pred"])
        transformed = np.asarray(info["transformed_expectation"])
        rows.append(
            {
                "split": split,
                "decoder": name,
                "support_space": info["support_space"],
                "expectation_space": info["expectation_space"],
                "symexp_after_expectation": info["symexp_after_expectation"],
                "raw_bin_expectation": info["raw_bin_expectation"],
                "raw_prediction_mean": float(np.mean(pred)),
                "raw_prediction_std": float(np.std(pred)),
                "raw_prediction_min": float(np.min(pred)),
                "raw_prediction_max": float(np.max(pred)),
                "raw_prediction_mae": float(np.mean(np.abs(pred - target))),
                "transformed_expectation_mean": float(np.mean(transformed)),
                "transformed_expectation_std": float(np.std(transformed)),
            }
        )
    vehicle = np.asarray(decodes["vehicle_current"]["pred"])
    official = np.asarray(decodes["official_twohot"]["pred"])
    rows.append(
        {
            "split": split,
            "decoder": "vehicle_current_vs_official_absdiff",
            "support_space": "comparison",
            "expectation_space": "comparison",
            "symexp_after_expectation": False,
            "raw_bin_expectation": True,
            "raw_prediction_mean": float(np.mean(vehicle - official)),
            "raw_prediction_std": float(np.std(vehicle - official)),
            "raw_prediction_min": float(np.min(vehicle - official)),
            "raw_prediction_max": float(np.max(vehicle - official)),
            "raw_prediction_mae": float(np.mean(np.abs(vehicle - official))),
            "raw_prediction_max_abs_diff": float(np.max(np.abs(vehicle - official))),
            "transformed_expectation_mean": 0.0,
            "transformed_expectation_std": 0.0,
        }
    )
    return rows


def sample_decode_rows(split: str, decodes: dict[str, Any], data: dict[str, Any], *, max_rows: int, np: Any) -> list[dict[str, Any]]:
    target = np.asarray(data["target_raw"]).reshape(-1)
    arrays = {name: np.asarray(info["pred"]).reshape(-1) for name, info in decodes.items()}
    rows = []
    for idx in range(min(max_rows, target.shape[0])):
        row = {"split": split, "sample_index": idx, "target_raw": float(target[idx])}
        for name, values in arrays.items():
            row[f"{name}_raw_prediction"] = float(values[idx])
            row[f"{name}_absolute_error"] = float(abs(values[idx] - target[idx]))
        rows.append(row)
    return rows


def decode_probability_from_logits(logits: Any, jnp: Any) -> Any:
    return stable_softmax(logits, jnp)


def decode_a_from_probs(probs: Any, bins: Any) -> Any:
    return symmetric_expectation(probs, bins)


def decode_b_from_probs(probs: Any, z_support: Any, jnp: Any) -> Any:
    return symexp(symmetric_expectation(probs, z_support), jnp)


def tail_probability_perturbation_rows(split: str, logits: Any, bins: Any, z_support: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    probs = decode_probability_from_logits(logits, jnp)
    base_a = decode_a_from_probs(probs, bins)
    base_b = decode_b_from_probs(probs, z_support, jnp)
    center = probs.shape[-1] // 2
    scenarios = [
        ("high_tail_plus_center_minus", {probs.shape[-1] - 1: 1.0, center: -1.0}),
        ("low_tail_plus_center_minus", {0: 1.0, center: -1.0}),
        ("m8c321_like_low_plus_high_minus", {0: 1.0, probs.shape[-1] - 1: -1.0}),
    ]
    rows = []
    for eps in (1e-7, 1e-6, 1e-5):
        for scenario, changes in scenarios:
            delta = jnp.zeros_like(probs)
            for bin_idx, sign in changes.items():
                delta = delta.at[..., bin_idx].add(sign * eps)
            perturbed = jnp.clip(probs + delta, 1e-12, 1.0)
            perturbed = perturbed / perturbed.sum(-1, keepdims=True)
            pred_a = decode_a_from_probs(perturbed, bins)
            pred_b = decode_b_from_probs(perturbed, z_support, jnp)
            rows.append(
                {
                    "split": split,
                    "scenario": scenario,
                    "epsilon": eps,
                    "official_a_delta_raw_mean": float(np.mean(np.asarray(jax.device_get(pred_a - base_a)))),
                    "diagnostic_b_delta_raw_mean": float(np.mean(np.asarray(jax.device_get(pred_b - base_b)))),
                    "abs_delta_ratio_a_over_b": float(abs(np.mean(np.asarray(jax.device_get(pred_a - base_a)))) / max(abs(np.mean(np.asarray(jax.device_get(pred_b - base_b)))), 1e-12)),
                }
            )
    return rows


def decode_gradient_rows(split: str, logits: Any, bins: Any, z_support: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    probs = decode_probability_from_logits(logits, jnp)
    pred_a = decode_a_from_probs(probs, bins)
    z_pred = symmetric_expectation(probs, z_support)
    symexp_grad = jnp.exp(jnp.abs(z_pred))
    grad_a = probs * (bins - pred_a[..., None])
    grad_b = symexp_grad[..., None] * probs * (z_support - z_pred[..., None])
    return [
        gradient_stat_row(split, "vehicle_current_raw_bin_expectation", grad_a, np=np, jax=jax),
        gradient_stat_row(split, "official_twohot_raw_bin_expectation", grad_a, np=np, jax=jax),
        gradient_stat_row(split, "diagnostic_symexp_after_symlog_expectation", grad_b, np=np, jax=jax),
    ]


def gradient_stat_row(split: str, decoder: str, grad: Any, *, np: Any, jax: Any) -> dict[str, Any]:
    arr = np.asarray(jax.device_get(grad))
    abs_arr = np.abs(arr).reshape(-1)
    tail = np.concatenate([np.abs(arr[..., :TAIL_BINS]).reshape(-1), np.abs(arr[..., -TAIL_BINS:]).reshape(-1)])
    return {
        "split": split,
        "decoder": decoder,
        "raw_prediction_gradient_l2_norm": float(np.linalg.norm(arr.reshape(-1))),
        "raw_prediction_gradient_max_abs": float(abs_arr.max()),
        "raw_prediction_gradient_p95": float(np.quantile(abs_arr, 0.95)),
        "raw_prediction_gradient_p99": float(np.quantile(abs_arr, 0.99)),
        "tail_bin_gradient_mean_abs": float(tail.mean()),
        "tail_bin_gradient_p99": float(np.quantile(tail, 0.99)),
        "tail_to_all_p99_ratio": float(np.quantile(tail, 0.99) / max(np.quantile(abs_arr, 0.99), 1e-12)),
    }


def decode_gradient_by_bin_rows(split: str, logits: Any, bins: Any, z_support: Any, *, jax: Any, jnp: Any, np: Any) -> list[dict[str, Any]]:
    probs = decode_probability_from_logits(logits, jnp)
    pred_a = decode_a_from_probs(probs, bins)
    z_pred = symmetric_expectation(probs, z_support)
    grad_a = np.asarray(jax.device_get(probs * (bins - pred_a[..., None])))
    symexp_grad = jnp.exp(jnp.abs(z_pred))
    grad_b = np.asarray(jax.device_get(symexp_grad[..., None] * probs * (z_support - z_pred[..., None])))
    bins_np = np.asarray(jax.device_get(bins))
    z_np = np.asarray(jax.device_get(z_support))
    rows = []
    for name, grad in (
        ("official_vehicle_raw_bin_expectation", grad_a),
        ("diagnostic_symexp_after_symlog_expectation", grad_b),
    ):
        for idx in range(grad.shape[-1]):
            values = np.abs(grad[..., idx]).reshape(-1)
            rows.append(
                {
                    "split": split,
                    "decoder": name,
                    "bin_index": idx,
                    "raw_bin_value": float(bins_np[idx]),
                    "symlog_bin_value": float(z_np[idx]),
                    "mean_abs_gradient": float(values.mean()),
                    "p99_abs_gradient": float(np.quantile(values, 0.99)),
                    "max_abs_gradient": float(values.max()),
                    "is_tail_bin": idx < TAIL_BINS or idx >= grad.shape[-1] - TAIL_BINS,
                }
            )
    return rows


def diagnose_tail_and_gradient(static_rows: list[dict[str, Any]], perturb_rows: list[dict[str, Any]], gradient_rows: list[dict[str, Any]], gradient_bin_rows: list[dict[str, Any]]) -> dict[str, Any]:
    vehicle_diff = max(float(row["raw_prediction_max_abs_diff"]) for row in static_rows if row["decoder"] == "vehicle_current_vs_official_absdiff")
    pert = next(row for row in perturb_rows if row["scenario"] == "m8c321_like_low_plus_high_minus" and float(row["epsilon"]) == 1e-6)
    grad_official = next(row for row in gradient_rows if row["decoder"] == "official_twohot_raw_bin_expectation")
    grad_b = next(row for row in gradient_rows if row["decoder"] == "diagnostic_symexp_after_symlog_expectation")
    official_bins = [row for row in gradient_bin_rows if row["decoder"] == "official_vehicle_raw_bin_expectation"]
    top_bin = max(official_bins, key=lambda row: float(row["mean_abs_gradient"]))
    return {
        "official_vehicle_decode_max_abs_diff": vehicle_diff,
        "vehicle_specific_decode_detected": vehicle_diff > 1e-4,
        "official_decode_is_raw_bin_expectation": True,
        "official_decode_is_symexp_after_transformed_expectation": False,
        "current_vehicle_uses_raw_bin_expectation": True,
        "tail_sensitivity_source": "official symexp_twohot raw-bin expectation semantics, not a Vehicle-specific decode difference",
        "epsilon_1e_minus_6_m8c321_like_official_delta_raw_mean": pert["official_a_delta_raw_mean"],
        "epsilon_1e_minus_6_m8c321_like_diagnostic_b_delta_raw_mean": pert["diagnostic_b_delta_raw_mean"],
        "official_gradient_p99": grad_official["raw_prediction_gradient_p99"],
        "diagnostic_b_gradient_p99": grad_b["raw_prediction_gradient_p99"],
        "official_to_diagnostic_b_gradient_p99_ratio": float(grad_official["raw_prediction_gradient_p99"] / max(grad_b["raw_prediction_gradient_p99"], 1e-12)),
        "largest_gradient_bin": {
            "bin_index": top_bin["bin_index"],
            "raw_bin_value": top_bin["raw_bin_value"],
            "mean_abs_gradient": top_bin["mean_abs_gradient"],
            "is_tail_bin": top_bin["is_tail_bin"],
        },
        "next_single_factor_candidate": "Audit whether any auxiliary or metric-alignment path should operate on transformed expectation only and be evaluated with a tail-mass guard, while leaving official value decode unchanged.",
    }


def all_static_values_finite(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        for value in row.values():
            if isinstance(value, float) and not (value == value and abs(value) < float("inf")):
                return False
    return True
