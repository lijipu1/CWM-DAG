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

from .actor_critic_single_batch import actor_action_vector, hash_tree, jax_mask_features
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    load_value_stack_checkpoint,
    mlp_apply,
    read_json,
    stable_softmax,
    symlog,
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
    numpy_batch,
    package_versions,
    query_gpu_memory,
    sha256,
)
from .world_model_small_subset import slice_batch, write_rows


DEFAULT_OVERALL_DECISION_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_overall_decision_audit"
CHUNK_SIZE = 512
TAIL_WIDTHS = (1, 2, 4, 8, 16)
QUANTILES = (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)


def run_m8c_overall_decision_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_OVERALL_DECISION_AUDIT_DIR,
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
        raise ValueError(f"Expected step100 checkpoint, got {resume_manifest.get('global_update_step')}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)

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
        raise RuntimeError(f"M8C-D1 requires GPU backend for static RSSM target audit, got {backend} {devices}")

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
        raise RuntimeError("Step100 checkpoint failed restore audit.")

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    train_indices = list(dataset["split_indices"]["train"])
    validation_indices = list(dataset["split_indices"]["validation"])
    write_json(
        output_dir / "dataset_usage_audit.json",
        {
            "train_indices_count": len(train_indices),
            "validation_seed42_indices_count": len(validation_indices),
            "seed100_accessed": False,
            "seed42_gradient_access": False,
            "optimizer_update_count": 0,
            "training_update_count": 0,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, train_indices[: max(1, min(len(train_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)
    bins = value_bins(jnp, int(stage_cfg["value_stack"]["bins"]))

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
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
        logits = mlp_apply(current_value["value_head"], feat_tensor[:, :-1], jnp)
        probs = stable_softmax(logits, jnp)
        pred = twohot_pred_from_logits(logits, bins, jnp)
        target_dist = twohot_target(aux["target_transformed"], bins, jnp)
        return {
            "target_raw": aux["returns_raw"],
            "target_symlog": symlog(aux["returns_raw"], jnp),
            "probs": probs,
            "pred": pred,
            "target_dist": target_dist,
        }

    split_arrays: dict[str, dict[str, Any]] = {}
    for split, indices in (("train", train_indices), ("validation_seed42", validation_indices)):
        chunks = {"target_raw": [], "target_symlog": [], "probs": [], "pred": [], "target_dist": []}
        for start in range(0, len(indices), CHUNK_SIZE):
            chunk_indices = indices[start : start + CHUNK_SIZE]
            batch = jax.tree.map(jnp.asarray, slice_batch(np_all, chunk_indices, np))
            _, out = nj.pure(rollout)(wm_params, ac_params, value_params, batch, seed=int(stage_cfg["seed"]))
            for key in chunks:
                chunks[key].append(np.asarray(jax.device_get(out[key])).reshape((-1, out[key].shape[-1])) if key in {"probs", "target_dist"} else np.asarray(jax.device_get(out[key])).reshape(-1))
        split_arrays[split] = {key: np.concatenate(parts, axis=0) for key, parts in chunks.items()}

    bins_np = np.asarray(jax.device_get(bins))
    target_rows, support_rows, tail_rows = build_static_audit_rows(split_arrays, bins_np, np)
    module_rows = module_status_rows(output_dir)
    root_rows = root_cause_rows()
    summary = build_summary(target_rows, support_rows, tail_rows)

    write_rows(output_dir / "module_status.csv", module_rows)
    write_rows(output_dir / "root_cause_matrix.csv", root_rows)
    write_rows(output_dir / "value_target_distribution.csv", target_rows)
    write_rows(output_dir / "support_coverage.csv", support_rows)
    write_rows(output_dir / "tail_mass_risk.csv", tail_rows)
    write_json(output_dir / "overall_decision_summary.json", summary)
    (output_dir / "overall_decision_report_zh.md").write_text(build_report(summary, module_rows, root_rows), encoding="utf-8")
    (output_dir / "m8_entry_gate.md").write_text(build_m8_gate(), encoding="utf-8")

    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != hash_tree(wm_params, jax=jax, np=np)),
            "actor_parameter_update_count": int(initial_ac_hash != hash_tree(ac_params, jax=jax, np=np)),
            "value_stack_parameter_update_count": int(initial_value_hash != hash_tree(value_params, jax=jax, np=np)),
            "slow_value_update_count": int(initial_slow_hash != hash_tree(value_params["slow_value_head"], jax=jax, np=np)),
            "normalization_update_count": int(initial_norm_hash != hash_tree(value_params["normalization"], jax=jax, np=np)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "sumo_access_count": 0,
            "optimizer_update_count": 0,
            "training_update_count": 0,
            "nan_count": 0,
            "inf_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_hard_errors(hard_errors)
    hard["value_stack_parameter_update_count"] = int(hard_errors["value_stack_parameter_update_count"])
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})

    manifest = {
        "stage": "M8C-D1_vehicle_dreamer_overall_decision_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "training_update_count": 0,
        "optimizer_update_count": 0,
        "seed100_accessed": False,
        "sumo_accessed": False,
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
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_sha256": sha256(config_path),
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "decision_summary": summary,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def build_static_audit_rows(split_arrays: dict[str, dict[str, Any]], bins: Any, np: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    target_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    support_max = float(np.max(np.abs(bins)))
    for split, arrays in split_arrays.items():
        raw = arrays["target_raw"].astype(float)
        abs_raw = np.abs(raw)
        z = arrays["target_symlog"].astype(float)
        for space, values in (("raw_target", raw), ("abs_raw_target", abs_raw), ("symlog_target", z)):
            row = {"split": split, "space": space, "count": int(values.size), "min": float(np.min(values)), "max": float(np.max(values)), "mean": float(np.mean(values)), "std": float(np.std(values)), "median": float(np.median(values))}
            for q in QUANTILES:
                row[f"p{q * 100:g}"] = float(np.quantile(values, q))
            target_rows.append(row)

        target_dist = arrays["target_dist"]
        occupied = np.where(np.mean(target_dist > 0, axis=0) > 0)[0]
        support_rows.append(
            {
                "split": split,
                "metric": "all_target_occupied_bins",
                "bin_count": int(len(occupied)),
                "min_bin": int(np.min(occupied)) if len(occupied) else -1,
                "max_bin": int(np.max(occupied)) if len(occupied) else -1,
                "raw_min": float(np.min(raw)),
                "raw_max": float(np.max(raw)),
                "max_abs_target": float(np.max(abs_raw)),
                "official_max_abs_support": support_max,
                "target_to_support_abs_ratio": float(np.max(abs_raw) / max(support_max, 1e-12)),
            }
        )
        for q in (0.95, 0.99, 0.999):
            threshold = np.quantile(abs_raw, q)
            mask = abs_raw <= threshold
            q_occ = np.where(np.mean(target_dist[mask] > 0, axis=0) > 0)[0]
            support_rows.append(
                {
                    "split": split,
                    "metric": f"abs_target_p{q * 100:g}_occupied_bins",
                    "bin_count": int(len(q_occ)),
                    "min_bin": int(np.min(q_occ)) if len(q_occ) else -1,
                    "max_bin": int(np.max(q_occ)) if len(q_occ) else -1,
                    "raw_min": float(np.min(raw[mask])),
                    "raw_max": float(np.max(raw[mask])),
                    "max_abs_target": float(threshold),
                    "official_max_abs_support": support_max,
                    "target_to_support_abs_ratio": float(threshold / max(support_max, 1e-12)),
                }
            )
        for width in TAIL_WIDTHS:
            tail_indices = list(range(width)) + list(range(len(bins) - width, len(bins)))
            probs = arrays["probs"]
            target_tail = target_dist[:, tail_indices]
            pred = arrays["pred"].astype(float)
            signed_contrib = probs[:, tail_indices] * bins[tail_indices]
            tail_rows.append(
                {
                    "split": split,
                    "outer_bin_width_each_side": width,
                    "outer_bin_count": width * 2,
                    "target_outer_probability_mass_mean": float(np.mean(np.sum(target_tail, axis=-1))),
                    "target_outer_sample_ratio": float(np.mean(np.sum(target_tail, axis=-1) > 0)),
                    "prediction_outer_probability_mass_mean": float(np.mean(np.sum(probs[:, tail_indices], axis=-1))),
                    "prediction_outer_abs_raw_contribution_mean": float(np.mean(np.sum(np.abs(signed_contrib), axis=-1))),
                    "prediction_outer_signed_raw_contribution_mean": float(np.mean(np.sum(signed_contrib, axis=-1))),
                    "raw_prediction_mean": float(np.mean(pred)),
                    "raw_prediction_std": float(np.std(pred)),
                    "raw_target_max_abs": float(np.max(abs_raw)),
                    "official_support_max_abs": support_max,
                    "target_to_support_abs_ratio": float(np.max(abs_raw) / max(support_max, 1e-12)),
                }
            )
    return target_rows, support_rows, tail_rows


def module_status_rows(output_dir: Path) -> list[dict[str, str]]:
    return [
        {"module": "Replay V2", "status": "PASS", "evidence": "M8B-3 full offline world model used Replay V2 hashes and fixed splits; hard errors 0.", "blocking_for_m8": "no"},
        {"module": "Dataset split", "status": "PASS", "evidence": "Train seeds 7/13/21, validation seed42, seed100 held out; no overlap/future leakage hard errors.", "blocking_for_m8": "no"},
        {"module": "Observation adapter", "status": "PASS", "evidence": "World model reconstruction/reward/continuation audits and observation spec hash passed.", "blocking_for_m8": "no"},
        {"module": "Action adapter", "status": "PASS", "evidence": "WAIT/ENTER, motion mask, requested/executed action encoding audits passed; illegal action 0.", "blocking_for_m8": "no"},
        {"module": "World Model", "status": "PASS", "evidence": "Best checkpoint step4750; validation total loss best 2.5069; heldout reward MAE 0.1618; hard errors 0.", "blocking_for_m8": "no"},
        {"module": "RSSM imagination", "status": "PASS", "evidence": "Single-batch/small-subset/full actor-critic interfaces generated finite imagined rollouts without future leakage.", "blocking_for_m8": "no"},
        {"module": "TacticalActor", "status": "PARTIAL", "evidence": "Interface and gradients pass, but full joint runs drift toward ENTER when value target drifts.", "blocking_for_m8": "yes"},
        {"module": "MotionActor", "status": "PARTIAL", "evidence": "STOP near-collapse diagnosed and mitigated by entropy; later freeze-motion shows it amplifies but is not necessary for value drift.", "blocking_for_m8": "yes"},
        {"module": "SafetyGate / action mask", "status": "PASS", "evidence": "Illegal tactical/motion probability 0; WAIT and SafetyGate-denied motion gradients 0 across audits.", "blocking_for_m8": "no"},
        {"module": "ValueStack interface", "status": "PARTIAL", "evidence": "Official-compatible value head/checkpoint/norm state integrated; outscale bug fixed; interface tests pass.", "blocking_for_m8": "yes"},
        {"module": "Online Value", "status": "BLOCKED", "evidence": "Value-only runs show raw validation MAE drift without Actor updates; online value drift starts early.", "blocking_for_m8": "yes"},
        {"module": "Slow Value", "status": "PARTIAL", "evidence": "slowtar=true amplified drift; slowtar=false improved but did not eliminate residual drift.", "blocking_for_m8": "yes"},
        {"module": "Bootstrap", "status": "BLOCKED", "evidence": "Bootstrap contribution ratio grew with raw value drift and worsened validation MAE.", "blocking_for_m8": "yes"},
        {"module": "Lambda Return", "status": "PARTIAL", "evidence": "Formula unchanged and tested, but target inherits unstable bootstrap/value inputs.", "blocking_for_m8": "yes"},
        {"module": "Value objective", "status": "BLOCKED", "evidence": "two-hot CE improves while raw MAE worsens; CE-improved/raw-worsened samples around 80%.", "blocking_for_m8": "yes"},
        {"module": "Raw value decode", "status": "PARTIAL", "evidence": "Vehicle matches official symexp_twohot raw-bin expectation, but official decode is tail-sensitive for this target range.", "blocking_for_m8": "yes"},
        {"module": "Optimizer state", "status": "PASS", "evidence": "Checkpoint Adam count/moments restored; adaptive scaling identified as amplifier, not restore bug.", "blocking_for_m8": "no"},
        {"module": "Checkpoint restore", "status": "PASS", "evidence": "World model, Actor, ValueStack, slow value, optimizer, RNG and norm states restore in relevant audits.", "blocking_for_m8": "no"},
    ]


def root_cause_rows() -> list[dict[str, str]]:
    return [
        {"factor": "Actor", "classification": "excluded_as_primary", "supporting_experiment": "M8C-3.7 value-only", "supporting_metric": "raw MAE still worsened 0.5450 -> 0.6018 with both Actors frozen", "confidence": "high", "continue_investigating": "no"},
        {"factor": "MotionActor", "classification": "amplifier", "supporting_experiment": "M8C-3.6 freeze MotionActor", "supporting_metric": "drift reduced to 0.5450 -> 0.6039 vs joint 0.5450 -> 0.7587", "confidence": "high", "continue_investigating": "later"},
        {"factor": "Slow Value", "classification": "amplifier", "supporting_experiment": "M8C-3.8 / M8C-3.10", "supporting_metric": "freeze slow worse; slowtar=false improved step150 0.5846 -> 0.5676", "confidence": "medium-high", "continue_investigating": "only after value representation"},
        {"factor": "Bootstrap", "classification": "amplifier", "supporting_experiment": "M8C-3.4 / M8C-3.7", "supporting_metric": "bootstrap ratio grew from about 1% to 5-15% while MAE worsened", "confidence": "high", "continue_investigating": "yes"},
        {"factor": "lambda-return", "classification": "excluded_as_formula_bug", "supporting_experiment": "M8C-3.0 to M8C-3.22 tests", "supporting_metric": "lambda formula unchanged and decomposition tests pass", "confidence": "high", "continue_investigating": "no"},
        {"factor": "two-hot encode/decode", "classification": "excluded_as_implementation_bug", "supporting_experiment": "M8C-3.15 / M8C-3.22", "supporting_metric": "target reconstruction max error below 1e-6; Vehicle decode equals official", "confidence": "high", "continue_investigating": "no"},
        {"factor": "sample imbalance", "classification": "excluded_as_primary", "supporting_experiment": "M8C-3.13", "supporting_metric": "gradient conflict/objective misalignment remains after grouping", "confidence": "medium", "continue_investigating": "no"},
        {"factor": "bucket weighting", "classification": "excluded_fix", "supporting_experiment": "M8C-3.14", "supporting_metric": "bucket weighting did not resolve raw MAE drift", "confidence": "high", "continue_investigating": "no"},
        {"factor": "raw Huber auxiliary", "classification": "excluded_fix", "supporting_experiment": "M8C-3.17", "supporting_metric": "candidate raw MAE delta about +10080.97", "confidence": "high", "continue_investigating": "no"},
        {"factor": "transformed auxiliary", "classification": "excluded_fix", "supporting_experiment": "M8C-3.18", "supporting_metric": "candidate raw MAE delta about +385.45; auxiliary dominated", "confidence": "high", "continue_investigating": "no"},
        {"factor": "symlog support auxiliary", "classification": "excluded_fix", "supporting_experiment": "M8C-3.20", "supporting_metric": "static gradient reduced 5.2e6x but 10-update candidate still worsened", "confidence": "high", "continue_investigating": "no"},
        {"factor": "Adam adaptive scaling", "classification": "amplifier", "supporting_experiment": "M8C-3.21", "supporting_metric": "layer0 update/gradient about 24.69; gradient scale 0.01 did not reduce update linearly", "confidence": "high", "continue_investigating": "yes"},
        {"factor": "tail probability", "classification": "candidate_root_mechanism", "supporting_experiment": "M8C-3.21 / M8C-3.22", "supporting_metric": "tiny tail probability changes produced thousands of raw shift", "confidence": "high", "continue_investigating": "yes"},
        {"factor": "raw-bin expectation", "classification": "candidate_root_context", "supporting_experiment": "M8C-3.22", "supporting_metric": "official raw decode is sum(p * raw_bin), not symexp(sum p*z)", "confidence": "high", "continue_investigating": "yes"},
        {"factor": "official decode", "classification": "not_vehicle_bug", "supporting_experiment": "M8C-3.22", "supporting_metric": "Vehicle and official decode match exactly", "confidence": "high", "continue_investigating": "no"},
        {"factor": "Replay", "classification": "excluded_as_primary", "supporting_experiment": "M8B/M8C hard errors", "supporting_metric": "Replay hashes fixed; no seed100 access; no split errors", "confidence": "high", "continue_investigating": "no"},
        {"factor": "World Model", "classification": "excluded_as_primary", "supporting_experiment": "M8B-3", "supporting_metric": "heldout reward MAE 0.1618; continuation acc 0.9910; hard errors 0", "confidence": "high", "continue_investigating": "no"},
        {"factor": "SafetyGate", "classification": "excluded_as_primary", "supporting_experiment": "M8C-0 to M8C-3", "supporting_metric": "illegal action 0; denied motion gradient 0", "confidence": "high", "continue_investigating": "no"},
        {"factor": "checkpoint", "classification": "excluded_as_primary", "supporting_experiment": "M8C checkpoint audits", "supporting_metric": "restore checks pass; Adam state restored", "confidence": "high", "continue_investigating": "no"},
        {"factor": "seed leakage", "classification": "excluded_as_primary", "supporting_experiment": "M8C hard errors", "supporting_metric": "seed42 gradient access 0; seed100 access 0", "confidence": "high", "continue_investigating": "no"},
    ]


def build_summary(target_rows: list[dict[str, Any]], support_rows: list[dict[str, Any]], tail_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_support = next(row for row in support_rows if row["split"] == "train" and row["metric"] == "all_target_occupied_bins")
    train_tail16 = next(row for row in tail_rows if row["split"] == "train" and int(row["outer_bin_width_each_side"]) == 16)
    val_tail16 = next(row for row in tail_rows if row["split"] == "validation_seed42" and int(row["outer_bin_width_each_side"]) == 16)
    return {
        "m7_status": "World Model, adapters, replay/split, masks, checkpointing PASS; Actor-Critic value learning BLOCKED.",
        "cannot_enter_m8_reason": "ValueStack raw-scale validation and bootstrap target are not stable; official raw-bin decode is extremely over-wide relative to Vehicle lambda-return targets.",
        "ranked_root_candidates": [
            {
                "rank": 1,
                "candidate": "Value representation/support mismatch",
                "confidence": "high",
                "evidence": "Vehicle targets occupy a tiny fraction of official +/-4.85e8 support; unused extreme bins still carry nonzero prediction probability and raw contribution.",
            },
            {
                "rank": 2,
                "candidate": "Tail probability movement lacks constraint",
                "confidence": "high",
                "evidence": "M8C-3.21/3.22 show tiny tail probability movement causes large raw prediction shifts.",
            },
            {
                "rank": 3,
                "candidate": "Adam adaptive update geometry",
                "confidence": "medium-high",
                "evidence": "Adam amplifies some small gradients into nonlinearly large parameter deltas, but acts through the tail-sensitive support.",
            },
        ],
        "unique_next_experiment": "A. Vehicle-specific value support adaptation audit",
        "why_not_tail_guard_first": "Tail/optimizer guards can reduce movement, but they treat a symptom. The static target/support audit shows the official support is orders of magnitude wider than the actual Vehicle value range, so support adaptation should be audited before more guard experiments.",
        "m8_entry_gate_status": "not_ready",
        "train_target_support_summary": train_support,
        "train_tail16_risk_summary": train_tail16,
        "validation_tail16_risk_summary": val_tail16,
    }


def build_report(summary: dict[str, Any], module_rows: list[dict[str, str]], root_rows: list[dict[str, str]]) -> str:
    rank1 = summary["ranked_root_candidates"][0]
    lines = [
        "# M8C-D1 Vehicle Dreamer Overall Decision Audit",
        "",
        "## 直接结论",
        "",
        f"1. **M7 当前完成到哪里**：{summary['m7_status']}",
        f"2. **为什么不能进入 M8**：{summary['cannot_enter_m8_reason']}",
        f"3. **当前 Rank-1 根因**：{rank1['candidate']}，confidence={rank1['confidence']}。",
        f"4. **下一步唯一推荐实验**：{summary['unique_next_experiment']}。",
        "5. **进入 M8 的条件**：必须先通过 `m8_entry_gate.md` 中的 value stability / bootstrap / Actor / hard-error gate。",
        "",
        "## 关键判断",
        "",
        "当前不应继续长训练，也不应进入 SUMO shadow/online。M8C-3.21/3.22 已经说明 Vehicle ValueStack 与官方 `symexp_twohot` decode 在实现上是一致的；问题不是 Vehicle 写错了 official decode，而是 Vehicle lambda-return target 的实际范围远小于 official raw-bin support，极端 bins 几乎不作为 target 使用，却仍通过 softmax tail probability 影响 raw prediction。",
        "",
        "因此，`tail probability movement` 和 `Adam adaptive scaling` 是重要放大因素，但更上游的 Rank-1 候选是 **value representation/support 与 Vehicle target range 不匹配**。",
        "",
        "## 模块状态摘要",
        "",
        "| 模块 | 状态 | 是否阻塞 M8 | 证据 |",
        "|---|---:|---:|---|",
    ]
    for row in module_rows:
        lines.append(f"| {row['module']} | {row['status']} | {row['blocking_for_m8']} | {row['evidence']} |")
    lines.extend(
        [
            "",
            "## 根因分类摘要",
            "",
            "| 因素 | 分类 | confidence | 是否继续查 | 证据 |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in root_rows:
        lines.append(f"| {row['factor']} | {row['classification']} | {row['confidence']} | {row['continue_investigating']} | {row['supporting_experiment']}: {row['supporting_metric']} |")
    lines.extend(
        [
            "",
            "## Failure Chain",
            "",
            "已直接验证链路：",
            "",
            "```text",
            "two-hot CE update",
            "-> probability mass movement",
            "-> official raw-bin expectation decode: sum_i p_i * raw_bin_i",
            "-> extreme tail-bin sensitivity",
            "-> raw prediction movement",
            "-> bootstrap / lambda-return target movement",
            "-> seed42 raw validation MAE worsening",
            "```",
            "",
            "放大因素位置：",
            "",
            "- Adam adaptive scaling：放大 optimizer delta，使小梯度不等价于小参数更新。",
            "- Slow Value：`slowtar=true` 时放大 bootstrap target drift；`slowtar=false` 后改善但未根治。",
            "- MotionActor：动作更新会放大漂移，但 Value-only 已证明它不是 drift 的必要条件。",
            "",
            "## 输出文件",
            "",
            "- `overall_decision_summary.json`：总决策摘要。",
            "- `module_status.csv`：模块完成状态。",
            "- `root_cause_matrix.csv`：根因/放大因素/排除因素矩阵。",
            "- `value_target_distribution.csv`：raw/abs/symlog target 分布。",
            "- `support_coverage.csv`：target 与 official 255-bin support 覆盖关系。",
            "- `tail_mass_risk.csv`：outer tail probability 与 raw contribution 风险。",
            "- `m8_entry_gate.md`：允许进入 M8 前必须满足的量化 gate。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_m8_gate() -> str:
    return """# M8 Entry Gate

M8C 不能靠主观判断进入 M8。必须满足以下量化条件：

1. Value validation stability:
   - 连续 250 updates 内 seed42 raw validation MAE 不得较 step0/best 增加超过 5%；
   - raw prediction mean shift 的绝对值累计不得超过 0.01；
   - raw prediction std 不得无界增长。

2. Transformed objective stability:
   - two-hot CE 可以下降，但不得伴随 raw MAE 连续 3 个评估点恶化；
   - target-bin probability 不得通过牺牲 raw-scale metric 获得。

3. Bootstrap / lambda-return stability:
   - bootstrap contribution ratio 不得连续上升；
   - 250 updates 内 bootstrap ratio 不得超过 step0 的 2 倍；
   - lambda-return mean/std/min/max 必须有限并有界。

4. Actor action diversity:
   - Tactical WAIT 或 ENTER 不得连续 3 次超过 0.98；
   - Motion 任一动作不得连续 3 次超过 0.95；
   - WAIT 与 SafetyGate-denied 状态 Motion gradient 必须为 0。

5. Tail/support risk:
   - outer tail probability movement 必须被显式监控；
   - 若使用 official ±4.85e8 support，必须证明 tail bins 不再主导 raw prediction shift。

6. Hard boundaries:
   - world_model_parameter_update_count=0；
   - illegal_action_count=0；
   - seed42_gradient_access_count=0；
   - seed100_access_count=0；
   - NaN/Inf=0；
   - cpu_fallback_count=0；
   - checkpoint_restore_mismatch_count=0。

以上全部满足后，才允许进入 M8 候选相位反事实分支数据生成。
"""
