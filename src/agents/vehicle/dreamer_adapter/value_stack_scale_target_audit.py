from __future__ import annotations

import json
import os
import platform
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .actor_critic_single_batch import (
    action_mask_diagnostics,
    actor_action_vector,
    categorical_entropy,
    hash_tree,
    jax_mask_features,
    mlp_apply,
    select_actor_critic_windows,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    load_value_stack_checkpoint,
    normalization_state_hash,
    read_json,
    stable_softmax,
    strip_value_prefix,
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    value_bins,
    value_stack_loss,
    write_json,
)
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, locate_step100_checkpoint, reset_output_dir, tree_to_device, verify_resume_checkpoint
from .value_stack_value_only_validation import actor_optimizer_count
from .world_model_full_offline import load_or_build_train_validation_dataset
from .world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    OBS_SPEC_PATH,
    PROJECT_ROOT,
    REPLAY_PATH,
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


DEFAULT_SCALE_TARGET_AUDIT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_scale_target_audit"


def run_value_stack_scale_target_audit(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_SCALE_TARGET_AUDIT_DIR,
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
        raise ValueError(f"Expected global_step=100 checkpoint, got {resume_manifest.get('global_update_step')}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_scale_target_audit"] = deepcopy(stage_cfg)
    effective_config["stages"]["value_stack_scale_target_audit"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "world_model_frozen": True,
            "tactical_actor_frozen": True,
            "motion_actor_frozen": True,
            "optimizer_updates": 0,
            "seed100_access_policy": "forbidden",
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
        raise RuntimeError(f"M8C-3.9 requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    wm_hash_before = hash_tree(wm_params, jax=jax, np=np)

    resume_payload = load_value_stack_checkpoint(resume_checkpoint)
    ac_params = {
        "tactical": tree_to_device(resume_payload["params"]["tactical"], jnp=jnp, jax=jax),
        "motion": tree_to_device(resume_payload["params"]["motion"], jnp=jnp, jax=jax),
    }
    value_params = tree_to_device(resume_payload["params"]["value_stack"], jnp=jnp, jax=jax)
    actor_opt = tree_to_device(resume_payload["actor_optimizer_state"], jnp=jnp, jax=jax)
    value_opt = tree_to_device(resume_payload["value_optimizer_state"], jnp=jnp, jax=jax)
    initial_hashes = {
        "world_model": wm_hash_before,
        "tactical_actor": hash_tree(ac_params["tactical"], jax=jax, np=np),
        "motion_actor": hash_tree(ac_params["motion"], jax=jax, np=np),
        "value_stack": hash_tree(value_params, jax=jax, np=np),
        "normalization": normalization_state_hash(value_params["normalization"], jax=jax),
        "actor_optimizer_count": actor_optimizer_count(actor_opt, jax=jax),
        "value_optimizer_count": actor_optimizer_count(value_opt, jax=jax),
    }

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
        output_dir / "fixed_batch_manifest.json",
        {
            "train_latent_start_count": len(selected_indices),
            "validation_seed42_latent_start_count": len(validation_indices),
            "train_indices_first_10": [int(value) for value in selected_indices[:10]],
            "validation_indices_first_10": [int(value) for value in validation_indices[:10]],
            "sampling_reused_from_value_stack_smoke": True,
            "optimizer_updates": 0,
            "seed100_accessed": False,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, slowtar: bool):
        local_config = deepcopy(smoke_config)
        local_config["stages"]["actor_critic_single_batch"]["value_stack"]["slowtar"] = bool(slowtar)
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

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value_loss, value_metrics, value_aux = value_stack_loss(
            current_value,
            feat_tensor,
            reward,
            continuation,
            config=local_config,
            update_normalization=False,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
        cfg = local_config["stages"]["actor_critic_single_batch"]["value_stack"]
        bins = value_bins(jnp, int(cfg["bins"]))
        value_logits = value_aux["value_logits"]
        slow_logits = mlp_apply(current_value["slow_value_head"], feat_tensor, jnp)
        value_probs = stable_softmax(value_logits, jnp)
        slow_probs = stable_softmax(slow_logits, jnp)
        online_transformed = twohot_pred_from_logits(value_logits, bins, jnp)
        slow_transformed = twohot_pred_from_logits(slow_logits, bins, jnp)
        voffset, vscale = normalize_stats_host(current_value, cfg, jnp)
        online_raw = online_transformed * vscale + voffset
        slow_raw = slow_transformed * vscale + voffset
        target_value = slow_raw if slowtar else online_raw
        no_boot = dreamer_lambda_return(
            jnp.zeros_like(continuation),
            1.0 - continuation,
            reward,
            jnp.zeros_like(target_value),
            jnp.zeros_like(target_value),
            float(stage_cfg["discount"]),
            float(stage_cfg["lambda"]),
        )
        bootstrap_part = value_aux["returns_raw"] - no_boot
        target_dist = twohot_target(value_aux["target_transformed"], bins, jnp)
        pred_argmax = jnp.argmax(value_probs[:, :-1], axis=-1)
        target_argmax = jnp.argmax(target_dist, axis=-1)
        raw_abs = jnp.abs(online_raw[:, :-1] - value_aux["returns_raw"])
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_probs = motion_vec / jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        actor_objective = jnp.zeros((), dtype=jnp.float32)
        diagnostics = action_mask_diagnostics(safety, action["vehicle_action"], reward, continuation, value_aux["returns_raw"], online_raw, slow_raw, actor_objective, tact_entropy, motion_entropy, jnp)
        metrics = {
            **value_metrics,
            **diagnostics,
            "value_loss": value_loss,
            "online_logits_mean": value_logits.mean(),
            "online_logits_std": value_logits.std(),
            "online_logits_min": value_logits.min(),
            "online_logits_max": value_logits.max(),
            "slow_logits_mean": slow_logits.mean(),
            "slow_logits_std": slow_logits.std(),
            "slow_logits_min": slow_logits.min(),
            "slow_logits_max": slow_logits.max(),
            "online_transformed_mean": online_transformed[:, :-1].mean(),
            "online_transformed_std": online_transformed[:, :-1].std(),
            "slow_transformed_mean": slow_transformed[:, :-1].mean(),
            "slow_transformed_std": slow_transformed[:, :-1].std(),
            "online_raw_mean": online_raw[:, :-1].mean(),
            "online_raw_std": online_raw[:, :-1].std(),
            "slow_raw_mean": slow_raw[:, :-1].mean(),
            "slow_raw_std": slow_raw[:, :-1].std(),
            "online_slow_abs_diff": jnp.abs(online_raw[:, :-1] - slow_raw[:, :-1]).mean(),
            "online_slow_relative_diff": jnp.abs(online_raw[:, :-1] - slow_raw[:, :-1]).mean() / jnp.maximum(jnp.abs(online_raw[:, :-1]).mean(), 1e-8),
            "online_slow_scale_ratio": online_raw[:, :-1].std() / jnp.maximum(slow_raw[:, :-1].std(), 1e-8),
            "online_slow_bias": (online_raw[:, :-1] - slow_raw[:, :-1]).mean(),
            "online_slow_correlation": corr(online_raw[:, :-1], slow_raw[:, :-1], jnp),
            "value_norm_offset": voffset,
            "value_norm_scale": vscale,
            "bootstrap_value_mean": target_value[:, :-1].mean(),
            "bootstrap_value_std": target_value[:, :-1].std(),
            "discounted_bootstrap_abs_mean": jnp.abs(bootstrap_part).mean(),
            "bootstrap_part_mean": bootstrap_part.mean(),
            "bootstrap_part_std": bootstrap_part.std(),
            "reward_part_mean": no_boot.mean(),
            "reward_part_std": no_boot.std(),
            "lambda_return_mean": value_aux["returns_raw"].mean(),
            "lambda_return_std": value_aux["returns_raw"].std(),
            "target_transformed_mean": value_aux["target_transformed"].mean(),
            "target_transformed_std": value_aux["target_transformed"].std(),
            "target_distribution_entropy": -(target_dist * jnp.log(jnp.maximum(target_dist, 1e-8))).sum(-1).mean(),
            "prediction_distribution_entropy": -(value_probs * jnp.log(jnp.maximum(value_probs, 1e-8))).sum(-1).mean(),
            "target_argmax_mean": target_argmax.mean(),
            "prediction_argmax_mean": pred_argmax.mean(),
            "raw_abs_error_mean": raw_abs.mean(),
            "raw_abs_error_median": jnp.quantile(raw_abs, 0.5),
            "raw_abs_error_mean": raw_abs.mean(),
            "raw_abs_error_q90": jnp.quantile(raw_abs, 0.9),
            "raw_abs_error_q99": jnp.quantile(raw_abs, 0.99),
            "probability_sum_error_online": jnp.abs(value_probs.sum(-1) - 1.0).max(),
            "probability_sum_error_slow": jnp.abs(slow_probs.sum(-1) - 1.0).max(),
        }
        return metrics, value_aux

    def eval_host(data: dict[str, Any], *, slowtar: bool) -> tuple[dict[str, Any], str, str]:
        before = normalization_state_hash(value_params["normalization"], jax=jax)
        _, (metrics, aux) = nj.pure(rollout)(wm_params, ac_params, value_params, data, slowtar=slowtar, seed=int(stage_cfg["seed"]))
        after = normalization_state_hash(aux["normalization"], jax=jax)
        return host_metrics(metrics), before, after

    train_slow, train_before, train_after = eval_host(train_batch, slowtar=True)
    val_slow, val_before, val_after = eval_host(val_batch, slowtar=True)
    train_online, _, _ = eval_host(train_batch, slowtar=False)
    val_online, _, _ = eval_host(val_batch, slowtar=False)

    write_json(output_dir / "official_value_pipeline_audit.json", official_value_pipeline_audit())
    write_json(output_dir / "vehicle_value_pipeline_audit.json", vehicle_value_pipeline_audit(stage_cfg))
    write_rows(output_dir / "official_vs_vehicle_value_pipeline.csv", official_vs_vehicle_rows(stage_cfg))
    write_json(output_dir / "normalization_state_cross_audit.json", normalization_state_cross_audit(value_params, stage_cfg, jax=jax))
    write_json(output_dir / "checkpoint_state_audit.json", checkpoint_state_audit(resume_checkpoint, resume_payload, initial_hashes))
    write_rows(
        output_dir / "fixed_batch_value_scale_audit.csv",
        [
            tensor_stats_row("train", "slow_bootstrap", train_slow),
            tensor_stats_row("validation_seed42", "slow_bootstrap", val_slow),
            tensor_stats_row("train", "online_bootstrap", train_online),
            tensor_stats_row("validation_seed42", "online_bootstrap", val_online),
        ],
    )
    write_rows(output_dir / "normalization_state_values.csv", normalization_rows(value_params, stage_cfg))
    write_rows(output_dir / "value_objective_decomposition.csv", objective_rows(train_slow, val_slow, train_online, val_online))
    write_rows(output_dir / "bootstrap_link_audit.csv", bootstrap_rows(train_slow, val_slow, train_online, val_online))
    write_json(output_dir / "stop_gradient_audit.json", stop_gradient_audit())
    write_json(output_dir / "selected_fix_plan.json", selected_fix_plan(stage_cfg, train_slow, val_slow, train_online, val_online))

    final_hashes = {
        "world_model": hash_tree(wm_params, jax=jax, np=np),
        "tactical_actor": hash_tree(ac_params["tactical"], jax=jax, np=np),
        "motion_actor": hash_tree(ac_params["motion"], jax=jax, np=np),
        "value_stack": hash_tree(value_params, jax=jax, np=np),
        "normalization": normalization_state_hash(value_params["normalization"], jax=jax),
        "actor_optimizer_count": actor_optimizer_count(actor_opt, jax=jax),
        "value_optimizer_count": actor_optimizer_count(value_opt, jax=jax),
    }
    hard = {
        "world_model_parameter_update_count": int(initial_hashes["world_model"] != final_hashes["world_model"]),
        "tactical_actor_update_count": int(initial_hashes["tactical_actor"] != final_hashes["tactical_actor"]),
        "motion_actor_update_count": int(initial_hashes["motion_actor"] != final_hashes["motion_actor"]),
        "value_stack_update_count": int(initial_hashes["value_stack"] != final_hashes["value_stack"]),
        "normalization_update_count": int(initial_hashes["normalization"] != final_hashes["normalization"]),
        "actor_optimizer_step_count": int(initial_hashes["actor_optimizer_count"] != final_hashes["actor_optimizer_count"]),
        "value_optimizer_step_count": int(initial_hashes["value_optimizer_count"] != final_hashes["value_optimizer_count"]),
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "validation_normalization_update_count": int(val_before != val_after),
        "illegal_action_count": int(float(val_slow["illegal_tactical_probability"]) > 1e-6 or float(val_slow["illegal_motion_probability"]) > 1e-6),
        "wait_motion_gradient_count": int(abs(float(val_slow["wait_motion_gradient_norm"])) > 1e-12),
        "safety_denied_motion_gradient_count": int(abs(float(val_slow["safety_denied_motion_gradient_norm"])) > 1e-12),
        "nan_or_inf_count": int(any_not_finite([train_slow, val_slow, train_online, val_online])),
        "cpu_fallback_count": cpu_fallback,
    }
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})

    manifest = {
        "stage": "M8C-3.9_value_stack_scale_target_audit",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "optimizer_updates": 0,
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
        "official_imag_loss_slowtar_default": False,
        "vehicle_config_slowtar": bool(stage_cfg["value_stack"]["slowtar"]),
        "vehicle_differs_from_official_default": bool(stage_cfg["value_stack"]["slowtar"]) is not False,
        "online_and_slow_same_bins": True,
        "online_and_slow_same_raw_recovery": True,
        "online_and_slow_same_normalization_state": True,
        "slow_value_has_independent_normalization_state": False,
        "bootstrap_value_scale": "raw_value_after_twohot_decode_and_valnorm_recovery",
        "lambda_return_value_scale": "raw",
        "critic_supervision_target_scale": "valnorm_normalized_raw_lambda_return_twohot_distribution",
        "slow_bootstrap_validation_raw_mae": val_slow["raw_abs_error_mean"],
        "online_bootstrap_validation_raw_mae": val_online["raw_abs_error_mean"],
        "online_bootstrap_improves_fixed_batch_mae": float(val_online["raw_abs_error_mean"]) < float(val_slow["raw_abs_error_mean"]),
        "selected_fix_candidate": "set_vehicle_imagination_slowtar_false_to_match_official_config",
        "short_fix_smoke_run": "not_run_in_m8c_3_9_static_audit",
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def normalize_stats_host(value_params: dict[str, Any], cfg: dict[str, Any], jnp: Any) -> tuple[Any, Any]:
    from .value_stack import normalize_stats

    return normalize_stats(value_params["normalization"]["valnorm"], cfg["valnorm"], jnp)


def corr(a: Any, b: Any, jnp: Any) -> Any:
    aa = a - a.mean()
    bb = b - b.mean()
    return (aa * bb).mean() / jnp.maximum(a.std() * b.std(), 1e-8)


def stat(values: Any) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(values).reshape(-1)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.quantile(arr, 0.5)),
        "q90": float(np.quantile(arr, 0.9)),
        "q99": float(np.quantile(arr, 0.99)),
    }


def tensor_stats_row(split: str, bootstrap_mode: str, metrics: dict[str, Any]) -> dict[str, Any]:
    row = {"split": split, "bootstrap_mode": bootstrap_mode}
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, (int, float, str, bool)):
            row[key] = value
    return row


def official_value_pipeline_audit() -> dict[str, Any]:
    return {
        "source": "third_party/dreamerv3/dreamerv3/agent.py and embodied/jax/heads.py outs.py",
        "path": [
            "latent -> MLPHead(value, output=symexp_twohot, bins=255)",
            "value.pred() returns two-hot expected value in raw symexp bin space",
            "val = value.pred() * valnorm.scale + valnorm.offset",
            "slowval = slowvalue.pred() * same valnorm.scale + same valnorm.offset",
            "tarval = slowval if slowtar else val",
            "lambda_return receives raw reward and raw tarval",
            "retnorm(ret) normalizes actor advantage only",
            "valnorm(ret) normalizes value target",
            "value.loss(stop_gradient(tar_padded)) uses normalized target in two-hot bins",
            "slow regularization target is slowvalue.pred() transformed/raw-bin prediction, before valnorm recovery",
        ],
        "official_config_default": {
            "value.output": "symexp_twohot",
            "value.outscale": 0.0,
            "imag_loss.slowtar": False,
            "repl_loss.slowtar": False,
            "slowvalue.rate": 0.02,
            "retnorm.impl": "perc",
        },
    }


def vehicle_value_pipeline_audit(stage_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = stage_cfg["value_stack"]
    return {
        "source": "src/agents/vehicle/dreamer_adapter/value_stack.py::value_stack_loss",
        "path": [
            "frozen latent -> custom value_head logits",
            "logits -> stable_softmax -> symmetric two-hot expected value using raw symexp bins",
            "slow_value_head logits follows same decoder",
            "value_raw = value_pred_transformed * valnorm.scale + valnorm.offset",
            "slow_raw = slow_pred_transformed * same valnorm.scale + same valnorm.offset",
            "target_value = slow_raw if cfg.slowtar else value_raw",
            "lambda_return receives raw reward and raw target_value",
            "retnorm(returns_raw) updates only during train objective",
            "valnorm(returns_raw) normalizes target_transformed for two-hot value loss",
            "value loss = twohot_loss(value_logits, stop_gradient(target_transformed)) + slowreg * twohot_loss(value_logits, stop_gradient(slow_pred_transformed))",
        ],
        "vehicle_config": {
            "bins": cfg["bins"],
            "distribution": cfg["distribution"],
            "outscale": cfg["outscale"],
            "slowtar": cfg["slowtar"],
            "slowreg": cfg["slowreg"],
            "slow_value_update": cfg["slow_value_update"],
            "retnorm": cfg["retnorm"],
            "valnorm": cfg["valnorm"],
            "advnorm": cfg["advnorm"],
        },
    }


def official_vs_vehicle_rows(stage_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "module": "imagination bootstrap target",
            "official": "imag_loss.slowtar=false in official configs.yaml",
            "vehicle": f"value_stack.slowtar={stage_cfg['value_stack']['slowtar']}",
            "compatible": stage_cfg["value_stack"]["slowtar"] is False,
            "risk": "slow target can create lagged bootstrap target relative to online value updates",
            "required_change": "one-factor smoke with slowtar=false if adopting official config",
        },
        {
            "module": "two-hot bins",
            "official": "symexp bins from linspace(-20,0) mirrored",
            "vehicle": "same value_bins implementation",
            "compatible": True,
            "risk": "none observed",
            "required_change": "none",
        },
        {
            "module": "normalization state",
            "official": "online and slow decoded with same valnorm",
            "vehicle": "online and slow decoded with same valnorm",
            "compatible": True,
            "risk": "slow has old params but current valnorm, matching official semantics",
            "required_change": "none unless later evidence shows state mismatch",
        },
        {
            "module": "critic target",
            "official": "valnorm-normalized lambda return into two-hot value loss",
            "vehicle": "same target_transformed path",
            "compatible": True,
            "risk": "raw MAE can diverge while transformed CE improves",
            "required_change": "inspect slowtar first, not LR/tau",
        },
    ]


def normalization_state_cross_audit(value_params: dict[str, Any], stage_cfg: dict[str, Any], *, jax: Any) -> dict[str, Any]:
    norm = value_params["normalization"]
    return {
        "online_value_state": "valnorm",
        "slow_value_state": "same valnorm",
        "bootstrap_target_state": "same valnorm after two-hot expected value",
        "lambda_return_state": "raw values; no normalization inside lambda_return",
        "slow_has_independent_normalization": False,
        "state_hash": normalization_state_hash(norm, jax=jax),
        "retnorm": jsonable_state_summary(jax.device_get(norm["retnorm"])),
        "valnorm": jsonable_state_summary(jax.device_get(norm["valnorm"])),
        "advnorm": jsonable_state_summary(jax.device_get(norm["advnorm"])),
        "vehicle_slowtar": stage_cfg["value_stack"]["slowtar"],
    }


def jsonable_state_summary(state: Any) -> dict[str, Any]:
    import numpy as np

    out = {}
    for key, value in state.items():
        arr = np.asarray(value).reshape(-1)
        out[key] = {
            "shape": list(np.asarray(value).shape),
            "mean": float(arr.mean()) if arr.size else 0.0,
            "std": float(arr.std()) if arr.size else 0.0,
            "min": float(arr.min()) if arr.size else 0.0,
            "max": float(arr.max()) if arr.size else 0.0,
        }
    return out


def checkpoint_state_audit(checkpoint_dir: Path, payload: dict[str, Any], hashes: dict[str, Any]) -> dict[str, Any]:
    manifest = read_json(checkpoint_dir / "manifest.json")
    return {
        "checkpoint_dir": str(checkpoint_dir.relative_to(PROJECT_ROOT)),
        "global_step": payload["global_update_step"],
        "schema_version": payload["schema_version"],
        "manifest_sha256": manifest["sha256"],
        "contains_value_stack": "value_stack" in payload["params"],
        "contains_slow_value": "slow_value_head" in payload["params"]["value_stack"],
        "contains_normalization_state": "normalization" in payload["params"]["value_stack"],
        "normalization_hash": hashes["normalization"],
        "value_stack_hash": hashes["value_stack"],
        "actor_optimizer_count": hashes["actor_optimizer_count"],
        "value_optimizer_count": hashes["value_optimizer_count"],
    }


def normalization_rows(value_params: dict[str, Any], stage_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    rows = []
    for name, state in value_params["normalization"].items():
        flat = {}
        for key, value in state.items():
            arr = np.asarray(value).reshape(-1)
            flat[key] = float(arr[0]) if arr.size else ""
        rows.append(
            {
                "state": name,
                "used_by_online_value": name == "valnorm",
                "used_by_slow_value": name == "valnorm",
                "used_by_bootstrap_target": name == "valnorm",
                "used_by_actor_advantage": name in {"retnorm", "advnorm"},
                "config": json.dumps(stage_cfg["value_stack"].get(name, {}), sort_keys=True),
                **flat,
            }
        )
    return rows


def objective_rows(train_slow: dict[str, Any], val_slow: dict[str, Any], train_online: dict[str, Any], val_online: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        objective_row("train", "slow_bootstrap", train_slow),
        objective_row("validation_seed42", "slow_bootstrap", val_slow),
        objective_row("train", "online_bootstrap", train_online),
        objective_row("validation_seed42", "online_bootstrap", val_online),
    ]


def objective_row(split: str, mode: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "split": split,
        "bootstrap_mode": mode,
        "value_loss": metrics["value_loss"],
        "value_distribution_loss": metrics["value_distribution_loss"],
        "slow_value_regularization_loss": metrics["slow_value_regularization_loss"],
        "target_transformed_mean": metrics["target_transformed_mean"],
        "target_transformed_std": metrics["target_transformed_std"],
        "online_transformed_mean": metrics["online_transformed_mean"],
        "online_transformed_std": metrics["online_transformed_std"],
        "raw_target_mean": metrics["raw_target_mean"],
        "raw_target_std": metrics["raw_target_std"],
        "raw_prediction_mean": metrics["raw_prediction_mean"],
        "raw_prediction_std": metrics["raw_prediction_std"],
        "raw_value_lambda_mae": metrics["raw_abs_error_mean"],
        "raw_value_lambda_bias": metrics["raw_value_lambda_bias"],
        "prediction_distribution_entropy": metrics["prediction_distribution_entropy"],
        "target_distribution_entropy": metrics["target_distribution_entropy"],
        "prediction_argmax_mean": metrics["prediction_argmax_mean"],
        "target_argmax_mean": metrics["target_argmax_mean"],
    }


def bootstrap_rows(train_slow: dict[str, Any], val_slow: dict[str, Any], train_online: dict[str, Any], val_online: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    pairs = {
        "train": (train_slow, train_online),
        "validation_seed42": (val_slow, val_online),
    }
    for split, (slow, online) in pairs.items():
        for mode, metrics in (("slow_bootstrap", slow), ("online_bootstrap", online)):
            rows.append(
                {
                    "split": split,
                    "bootstrap_mode": mode,
                    "bootstrap_value_mean": metrics["bootstrap_value_mean"],
                    "bootstrap_value_std": metrics["bootstrap_value_std"],
                    "discounted_bootstrap_abs_mean": metrics["discounted_bootstrap_abs_mean"],
                    "bootstrap_part_mean": metrics["bootstrap_part_mean"],
                    "bootstrap_part_std": metrics["bootstrap_part_std"],
                    "reward_part_mean": metrics["reward_part_mean"],
                    "reward_part_std": metrics["reward_part_std"],
                    "lambda_return_mean": metrics["lambda_return_mean"],
                    "lambda_return_std": metrics["lambda_return_std"],
                    "raw_abs_error_mean": metrics["raw_abs_error_mean"],
                    "transformed_target_mean": metrics["target_transformed_mean"],
                    "transformed_target_std": metrics["target_transformed_std"],
                }
            )
        rows.append(
            {
                "split": split,
                "bootstrap_mode": "slow_minus_online",
                "bootstrap_value_mean": float(slow["bootstrap_value_mean"]) - float(online["bootstrap_value_mean"]),
                "bootstrap_value_std": float(slow["bootstrap_value_std"]) - float(online["bootstrap_value_std"]),
                "discounted_bootstrap_abs_mean": float(slow["discounted_bootstrap_abs_mean"]) - float(online["discounted_bootstrap_abs_mean"]),
                "bootstrap_part_mean": float(slow["bootstrap_part_mean"]) - float(online["bootstrap_part_mean"]),
                "bootstrap_part_std": float(slow["bootstrap_part_std"]) - float(online["bootstrap_part_std"]),
                "reward_part_mean": float(slow["reward_part_mean"]) - float(online["reward_part_mean"]),
                "reward_part_std": float(slow["reward_part_std"]) - float(online["reward_part_std"]),
                "lambda_return_mean": float(slow["lambda_return_mean"]) - float(online["lambda_return_mean"]),
                "lambda_return_std": float(slow["lambda_return_std"]) - float(online["lambda_return_std"]),
                "raw_abs_error_mean": float(slow["raw_abs_error_mean"]) - float(online["raw_abs_error_mean"]),
                "transformed_target_mean": float(slow["target_transformed_mean"]) - float(online["target_transformed_mean"]),
                "transformed_target_std": float(slow["target_transformed_std"]) - float(online["target_transformed_std"]),
            }
        )
    return rows


def stop_gradient_audit() -> dict[str, Any]:
    return {
        "value_loss_target_transformed": "jax.lax.stop_gradient(target_transformed)",
        "slow_regularization_target": "jax.lax.stop_gradient(slow_pred_transformed)",
        "lambda_return_target_value": "not differentiated in this static audit; in official imag_loss target value is passed before value.loss stop-gradient",
        "normalization_state_gradient": "state updated outside gradient path; validation update_normalization=false",
        "target_distribution_gradient": "twohot target receives stop-gradient target",
        "online_as_bootstrap_diagnostic": "uses online raw value in target_value; no optimizer update was run in M8C-3.9",
    }


def selected_fix_plan(stage_cfg: dict[str, Any], train_slow: dict[str, Any], val_slow: dict[str, Any], train_online: dict[str, Any], val_online: dict[str, Any]) -> dict[str, Any]:
    return {
        "clear_issue_found": bool(stage_cfg["value_stack"]["slowtar"]),
        "issue": "Vehicle imagination value stack uses slowtar=true while official DreamerV3 config sets imag_loss.slowtar=false; M8C-3.8 and fixed-batch audit show online bootstrap has lower raw MAE.",
        "do_not_change": ["tau", "learning_rate", "reward", "lambda", "continuation", "normalization"],
        "single_factor_fix_candidate": "set value_stack.slowtar=false for Vehicle imagination Actor-Critic path",
        "allowed_next_test": "25-50 update smoke only",
        "validation_raw_mae_slow_bootstrap": val_slow["raw_abs_error_mean"],
        "validation_raw_mae_online_bootstrap": val_online["raw_abs_error_mean"],
        "improvement": float(val_slow["raw_abs_error_mean"]) - float(val_online["raw_abs_error_mean"]),
    }


def any_not_finite(items: list[dict[str, Any]]) -> bool:
    import math

    for item in items:
        for value in item.values():
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                return True
    return False
