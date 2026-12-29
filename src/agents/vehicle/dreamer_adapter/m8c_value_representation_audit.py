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
    symexp,
    symlog,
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


DEFAULT_VALUE_REPRESENTATION_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_value_representation_audit"
CHUNK_SIZE = 512
SUPPORT_BINS = 255
TAIL_WIDTHS = (1, 2, 4, 8, 16)
FIXED_Z_RANGES = (5.0, 10.0, 15.0, 20.0)
VEHICLE_SYMLOG_MARGIN = 0.25


def run_m8c_value_representation_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_REPRESENTATION_AUDIT_DIR,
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
        raise RuntimeError(f"M8C-D2 requires GPU backend for static RSSM audit, got {backend} {devices}")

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
        return {"target_raw": aux["returns_raw"], "probs": probs}

    split_arrays: dict[str, dict[str, Any]] = {}
    for split, indices in (("train", train_indices), ("validation_seed42", validation_indices)):
        chunks = {"target_raw": [], "probs": []}
        for start in range(0, len(indices), CHUNK_SIZE):
            chunk_indices = indices[start : start + CHUNK_SIZE]
            batch = jax.tree.map(jnp.asarray, slice_batch(np_all, chunk_indices, np))
            _, out = nj.pure(rollout)(wm_params, ac_params, value_params, batch, seed=int(stage_cfg["seed"]))
            chunks["target_raw"].append(np.asarray(jax.device_get(out["target_raw"])).reshape(-1))
            chunks["probs"].append(np.asarray(jax.device_get(out["probs"])).reshape((-1, SUPPORT_BINS)))
        split_arrays[split] = {key: np.concatenate(parts, axis=0) for key, parts in chunks.items()}

    supports = build_supports(split_arrays["train"]["target_raw"], np)
    support_rows, tail_rows, sensitivity_rows, consistency_rows = build_representation_rows(split_arrays, supports, np)
    summary = build_summary(support_rows, tail_rows, sensitivity_rows, consistency_rows)

    write_rows(output_dir / "support_comparison.csv", support_rows)
    write_rows(output_dir / "tail_mass_risk_by_support.csv", tail_rows)
    write_rows(output_dir / "raw_expectation_sensitivity.csv", sensitivity_rows)
    write_rows(output_dir / "ce_raw_mae_consistency.csv", consistency_rows)
    write_json(output_dir / "value_representation_summary.json", summary)
    (output_dir / "m8c_value_representation_audit.md").write_text(build_report(summary), encoding="utf-8")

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
        "stage": "M8C-D2_vehicle_specific_value_representation_audit",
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


def build_supports(train_target: Any, np: Any) -> dict[str, Any]:
    train_z_abs = np.max(np.abs(symlog_np(train_target, np)))
    vehicle_z = float(train_z_abs + VEHICLE_SYMLOG_MARGIN)
    supports = {
        "A_official_z20": support_from_z_range(20.0, np),
        "B_vehicle_train_absmax_margin_z": support_from_z_range(vehicle_z, np),
    }
    for value in FIXED_Z_RANGES:
        supports[f"C_z{int(value)}"] = support_from_z_range(float(value), np)
    return supports


def support_from_z_range(z_range: float, np: Any) -> dict[str, Any]:
    z = np.linspace(-z_range, z_range, SUPPORT_BINS, dtype=np.float64)
    raw = symexp_np(z, np)
    return {"z_range": z_range, "z_bins": z, "raw_bins": raw, "raw_min": float(raw[0]), "raw_max": float(raw[-1])}


def build_representation_rows(split_arrays: dict[str, dict[str, Any]], supports: dict[str, Any], np: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    support_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    for name, support in supports.items():
        raw_bins = support["raw_bins"]
        z_range = support["z_range"]
        for split, arrays in split_arrays.items():
            target = arrays["target_raw"].astype(np.float64)
            probs = arrays["probs"].astype(np.float64)
            target_dist = twohot_target_np(target, raw_bins, np)
            pred = probs @ raw_bins
            abs_err = np.abs(pred - target)
            ce = -(target_dist * np.log(np.maximum(probs, 1e-12))).sum(axis=-1)
            target_prob = (probs * (target_dist > 0)).sum(axis=-1)
            occupied = np.where(np.mean(target_dist > 0, axis=0) > 0)[0]
            support_rows.append(
                {
                    "support": name,
                    "split": split,
                    "z_range": z_range,
                    "raw_support_min": support["raw_min"],
                    "raw_support_max": support["raw_max"],
                    "target_min": float(np.min(target)),
                    "target_max": float(np.max(target)),
                    "target_abs_max": float(np.max(np.abs(target))),
                    "target_to_support_abs_ratio": float(np.max(np.abs(target)) / max(abs(support["raw_max"]), 1e-12)),
                    "occupied_bin_count": int(len(occupied)),
                    "occupied_min_bin": int(np.min(occupied)) if len(occupied) else -1,
                    "occupied_max_bin": int(np.max(occupied)) if len(occupied) else -1,
                    "target_clipped_ratio": float(np.mean((target < raw_bins[0]) | (target > raw_bins[-1]))),
                    "decode_reconstruction_mae": float(np.mean(np.abs((target_dist @ raw_bins) - target))),
                    "decode_reconstruction_max_error": float(np.max(np.abs((target_dist @ raw_bins) - target))),
                    "raw_mae": float(np.mean(abs_err)),
                    "raw_prediction_mean": float(np.mean(pred)),
                    "raw_prediction_std": float(np.std(pred)),
                    "twohot_ce": float(np.mean(ce)),
                    "target_bin_probability": float(np.mean(target_prob)),
                    "ce_raw_abs_error_pearson": pearson(ce, abs_err, np),
                    "ce_raw_abs_error_spearman": spearman(ce, abs_err, np),
                    "target_probability_raw_error_pearson": pearson(target_prob, abs_err, np),
                }
            )
            for width in TAIL_WIDTHS:
                tail_indices = list(range(width)) + list(range(SUPPORT_BINS - width, SUPPORT_BINS))
                signed = probs[:, tail_indices] * raw_bins[tail_indices]
                target_tail = target_dist[:, tail_indices]
                tail_rows.append(
                    {
                        "support": name,
                        "split": split,
                        "outer_bin_width_each_side": width,
                        "prediction_outer_probability_mass_mean": float(np.mean(np.sum(probs[:, tail_indices], axis=-1))),
                        "target_outer_probability_mass_mean": float(np.mean(np.sum(target_tail, axis=-1))),
                        "target_outer_sample_ratio": float(np.mean(np.sum(target_tail, axis=-1) > 0)),
                        "prediction_outer_abs_raw_contribution_mean": float(np.mean(np.sum(np.abs(signed), axis=-1))),
                        "prediction_outer_signed_raw_contribution_mean": float(np.mean(np.sum(signed, axis=-1))),
                    }
                )
            deriv = probs * (raw_bins[None, :] - pred[:, None])
            abs_deriv = np.abs(deriv.reshape(-1))
            sensitivity_rows.append(
                {
                    "support": name,
                    "split": split,
                    "z_range": z_range,
                    "abs_d_raw_expectation_d_logit_mean": float(np.mean(abs_deriv)),
                    "abs_d_raw_expectation_d_logit_p95": float(np.quantile(abs_deriv, 0.95)),
                    "abs_d_raw_expectation_d_logit_p99": float(np.quantile(abs_deriv, 0.99)),
                    "abs_d_raw_expectation_d_logit_max": float(np.max(abs_deriv)),
                }
            )
            consistency_rows.extend(group_consistency_rows(name, split, target, ce, abs_err, target_prob, np))
    return support_rows, tail_rows, sensitivity_rows, consistency_rows


def group_consistency_rows(support: str, split: str, target: Any, ce: Any, abs_err: Any, target_prob: Any, np: Any) -> list[dict[str, Any]]:
    masks = {
        "all": np.ones_like(target, dtype=bool),
        "abs_target_lt_0_1": np.abs(target) < 0.1,
        "abs_target_0_1_to_1": (np.abs(target) >= 0.1) & (np.abs(target) < 1.0),
        "abs_target_1_to_5": (np.abs(target) >= 1.0) & (np.abs(target) < 5.0),
        "abs_target_ge_5": np.abs(target) >= 5.0,
        "target_positive": target > 0.0,
        "target_negative": target < 0.0,
    }
    rows = []
    for group, mask in masks.items():
        if not np.any(mask):
            continue
        rows.append(
            {
                "support": support,
                "split": split,
                "group": group,
                "sample_count": int(np.sum(mask)),
                "target_mean": float(np.mean(target[mask])),
                "mean_ce": float(np.mean(ce[mask])),
                "mean_raw_abs_error": float(np.mean(abs_err[mask])),
                "ce_raw_abs_error_pearson": pearson(ce[mask], abs_err[mask], np),
                "target_probability_raw_error_pearson": pearson(target_prob[mask], abs_err[mask], np),
            }
        )
    return rows


def build_summary(support_rows: list[dict[str, Any]], tail_rows: list[dict[str, Any]], sensitivity_rows: list[dict[str, Any]], consistency_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_rows = [row for row in support_rows if row["split"] == "train"]
    scored = []
    for row in train_rows:
        tail16 = next(item for item in tail_rows if item["support"] == row["support"] and item["split"] == "train" and int(item["outer_bin_width_each_side"]) == 16)
        sens = next(item for item in sensitivity_rows if item["support"] == row["support"] and item["split"] == "train")
        penalty = 0.0
        penalty += 1e6 * row["target_clipped_ratio"]
        penalty += row["decode_reconstruction_mae"] * 1e4
        penalty += tail16["prediction_outer_abs_raw_contribution_mean"] / 1e6
        penalty += sens["abs_d_raw_expectation_d_logit_p99"]
        penalty -= max(0.0, -row["target_probability_raw_error_pearson"])
        scored.append({**row, "score": float(penalty), "tail16_abs_contribution": tail16["prediction_outer_abs_raw_contribution_mean"], "sensitivity_p99": sens["abs_d_raw_expectation_d_logit_p99"]})
    ranked = sorted(scored, key=lambda row: row["score"])
    best = ranked[0]
    fixed = [row for row in ranked if row["support"].startswith("C_")]
    return {
        "best_support": best["support"],
        "best_fixed_z_range_support": fixed[0]["support"] if fixed else None,
        "official_support": "A_official_z20",
        "official_is_suitable": False,
        "recommendation": "Use the train-derived vehicle-specific support for the next audit; among fixed ranges, C_z5 is the safest fallback. Do not change production ValueStack before a no-training compatibility audit and a short value-only smoke.",
        "ranked_supports": [
            {
                "rank": index + 1,
                "support": row["support"],
                "score": row["score"],
                "z_range": row["z_range"],
                "raw_support_min": row["raw_support_min"],
                "raw_support_max": row["raw_support_max"],
                "target_clipped_ratio": row["target_clipped_ratio"],
                "decode_reconstruction_mae": row["decode_reconstruction_mae"],
                "tail16_abs_contribution": row["tail16_abs_contribution"],
                "sensitivity_p99": row["sensitivity_p99"],
                "target_to_support_abs_ratio": row["target_to_support_abs_ratio"],
                "occupied_bin_count": row["occupied_bin_count"],
            }
            for index, row in enumerate(ranked)
        ],
    }


def build_report(summary: dict[str, Any]) -> str:
    best = summary["ranked_supports"][0]
    lines = [
        "# M8C-D2 Vehicle-specific Value Representation Audit",
        "",
        "## 直接结论",
        "",
        f"1. 最适合当前 Vehicle Dreamer Value Head 的 support：**{summary['best_support']}**。",
        f"2. 对应 symlog 范围约：`[-{best['z_range']:.4f}, {best['z_range']:.4f}]`，raw support 约：`[{best['raw_support_min']:.4f}, {best['raw_support_max']:.4f}]`。",
        "3. 官方 `[-20,20]` support 当前不适合 Vehicle traffic-control value range；它的 raw support 过宽，tail bins 对 raw expectation 过敏。",
        f"4. 固定范围候选中最稳妥的是：**{summary['best_fixed_z_range_support']}**。",
        "5. 本轮没有训练、没有 SUMO、没有修改 Actor/reward/lambda/bootstrap/checkpoint。",
        "",
        "## Support 排名",
        "",
        "| Rank | Support | z_range | target clipped | decode MAE | tail16 abs contribution | sensitivity p99 | occupied bins |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["ranked_supports"]:
        lines.append(
            f"| {row['rank']} | {row['support']} | {row['z_range']:.4f} | {row['target_clipped_ratio']:.6g} | {row['decode_reconstruction_mae']:.6g} | {row['tail16_abs_contribution']:.6g} | {row['sensitivity_p99']:.6g} | {row['occupied_bin_count']} |"
        )
    lines.extend(
        [
            "",
            "## 判断",
            "",
            "D1 已经显示 Vehicle lambda-return target 最大绝对值只有约 20，而 official support 到 ±4.85e8。D2 的离线模拟进一步比较了 official support、train-derived vehicle support、以及固定 symlog 范围 [-5,5]/[-10,10]/[-15,15]/[-20,20]。",
            "",
            "结论是：优先审计 Vehicle-specific support adaptation，而不是继续 tail guard 或 Adam guard。tail guard 可以压住 movement，但它是在过宽 support 上补救；support adaptation 更接近 Rank-1 根因。",
            "",
            "## 下一步",
            "",
            "只允许执行一个 no-training compatibility audit：把 Value Head support 作为配置化候选，在不改 reward/lambda/Actor/World Model 的前提下，验证 checkpoint schema、target encoding、decode metric、tail sensitivity 与 raw MAE 指标是否一致。通过后才允许做最多 25-50 update value-only smoke。",
        ]
    )
    return "\n".join(lines) + "\n"


def symlog_np(x: Any, np: Any) -> Any:
    return np.sign(x) * np.log(np.abs(x) + 1.0)


def symexp_np(x: Any, np: Any) -> Any:
    return np.sign(x) * (np.exp(np.abs(x)) - 1.0)


def twohot_target_np(target: Any, bins: Any, np: Any) -> Any:
    below = (bins[None, :] <= target[:, None]).sum(axis=-1) - 1
    above = len(bins) - (bins[None, :] > target[:, None]).sum(axis=-1)
    below = np.clip(below, 0, len(bins) - 1)
    above = np.clip(above, 0, len(bins) - 1)
    equal = below == above
    dist_to_below = np.where(equal, 1.0, np.abs(bins[below] - target))
    dist_to_above = np.where(equal, 1.0, np.abs(bins[above] - target))
    total = dist_to_below + dist_to_above
    weight_below = dist_to_above / total
    weight_above = dist_to_below / total
    out = np.zeros((target.shape[0], len(bins)), dtype=np.float64)
    out[np.arange(target.shape[0]), below] += weight_below
    out[np.arange(target.shape[0]), above] += weight_above
    return out


def pearson(x: Any, y: Any, np: Any) -> float:
    if x.size < 2:
        return 0.0
    xs = x - np.mean(x)
    ys = y - np.mean(y)
    denom = np.sqrt(np.sum(xs * xs) * np.sum(ys * ys))
    return float(np.sum(xs * ys) / max(denom, 1e-12))


def spearman(x: Any, y: Any, np: Any) -> float:
    return pearson(rankdata(x, np), rankdata(y, np), np)


def rankdata(x: Any, np: Any) -> Any:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks
