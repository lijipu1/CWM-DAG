from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
import numpy as np

from .actor_critic_single_batch import (
    categorical_entropy,
    hash_tree,
    select_actor_critic_windows,
)
from .hierarchical_imagination import hierarchical_actor_action, hierarchical_imagination_diagnostics
from .imagined_safety_features import ImaginedSafetyThresholds
from .m8c_value_support_ab_smoke import VALUE_SUPPORT_SCHEMA_V2, load_value_support_checkpoint_v2_checked
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    append_joint_rows,
    build_parameter_update_audit,
    build_value_stack_hard_errors,
    draw_value_stack_smoke_plots,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    finite_metrics_like,
    load_value_stack_checkpoint,
    mlp_apply,
    normalization_state_audit,
    normalization_state_hash,
    normalize_value_stack_hard_errors,
    normalize_stats,
    read_json,
    stable_softmax,
    strip_value_prefix,
    symexp,
    twohot_loss,
    twohot_pred_from_logits,
    twohot_target,
    update_normalization_state,
    update_slow_value,
    write_json,
)
from .value_stack_joint_smoke import copy_plot_names, lambda_bootstrap_row, transformed_value_statistics_from_rows, update_slow_value_norm
from .value_stack_stability_500 import DEFAULT_PREVIOUS_RUN_DIR, reset_output_dir, tree_to_device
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


DEFAULT_D5B_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d5b_value_support_slow_value_ema_smoke"
DEFAULT_D6_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d6_vehicle_support_actor_critic_100_smoke"
DEFAULT_D7_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d7_actor_critic_500_stability"
DEFAULT_GATE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_d6_d7_gate"
D6_LOCAL_RECORD_STEPS = tuple(range(0, 101, 10))
D7_LOCAL_RECORD_STEPS = tuple(range(0, 501, 25))
TAIL_WIDTH = 16


def run_m8c_d6_d7_gate(
    *,
    config_path: Path,
    d5b_run_dir: Path = DEFAULT_D5B_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    d6_output_dir: Path = DEFAULT_D6_DIR,
    d7_output_dir: Path = DEFAULT_D7_DIR,
    gate_output_dir: Path = DEFAULT_GATE_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    d5b_run_dir = d5b_run_dir.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    d6_output_dir = d6_output_dir.resolve()
    d7_output_dir = d7_output_dir.resolve()
    gate_output_dir = gate_output_dir.resolve()
    reset_output_dir(d6_output_dir)
    reset_output_dir(d7_output_dir)
    reset_output_dir(gate_output_dir)
    d6_output_dir.mkdir(parents=True, exist_ok=True)
    d7_output_dir.mkdir(parents=True, exist_ok=True)
    gate_output_dir.mkdir(parents=True, exist_ok=True)

    d5b_gate = read_json(d5b_run_dir / "dynamic_value_gate.json")
    if not bool(d5b_gate.get("d5b_slow_value_ema_value_only_passed")):
        raise RuntimeError("M8C-D6 is gated by D5B PASS, but D5B gate is not PASS.")

    d6_manifest = run_vehicle_support_actor_critic_stage(
        config_path=config_path,
        stage_name="D6",
        max_updates=100,
        record_steps=D6_LOCAL_RECORD_STEPS,
        input_checkpoint=d5b_run_dir / "final_checkpoint",
        output_dir=d6_output_dir,
        world_model_checkpoint=world_model_checkpoint,
        parent_actor_optimizer_checkpoint=None,
        gate_output_dir=gate_output_dir,
    )
    if not bool(d6_manifest["gate"]["d6_pass"]):
        write_json(gate_output_dir / "d7_gate.json", {"d7_pass": False, "skipped": True, "reason": "D6 failed; D7 forbidden by gate."})
        write_final_gate(gate_output_dir, d6_manifest=d6_manifest, d7_manifest=None)
        return {"d6": d6_manifest, "d7": None, "ready_for_M8_preflight": False}

    d7_manifest = run_vehicle_support_actor_critic_stage(
        config_path=config_path,
        stage_name="D7",
        max_updates=500,
        record_steps=D7_LOCAL_RECORD_STEPS,
        input_checkpoint=d6_output_dir / "final_checkpoint",
        output_dir=d7_output_dir,
        world_model_checkpoint=world_model_checkpoint,
        parent_actor_optimizer_checkpoint=None,
        gate_output_dir=gate_output_dir,
    )
    write_final_gate(gate_output_dir, d6_manifest=d6_manifest, d7_manifest=d7_manifest)
    return {"d6": d6_manifest, "d7": d7_manifest, "ready_for_M8_preflight": bool(d7_manifest["gate"]["d7_pass"])}


def run_vehicle_support_actor_critic_stage(
    *,
    config_path: Path,
    stage_name: str,
    max_updates: int,
    record_steps: tuple[int, ...],
    input_checkpoint: Path,
    output_dir: Path,
    world_model_checkpoint: Path,
    parent_actor_optimizer_checkpoint: Path | None,
    gate_output_dir: Path,
    update_actors: bool = True,
    reset_actor_optimizer: bool = False,
    update_tactical_actor: bool = True,
    update_motion_actor: bool = True,
    tactical_entropy_scale_override: float | None = None,
    actor_learning_rate_override: float | None = None,
    critic_learning_rate_override: float | None = None,
    roadside_context_dataset: Path | None = None,
    context_encoder_checkpoint: Path | None = None,
    update_context_conditioning: bool = True,
    update_value: bool = True,
) -> dict[str, Any]:
    start_wall = time.time()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg["imagination_horizon"] = 5
    stage_cfg["motion_entropy_scale"] = 0.1
    if tactical_entropy_scale_override is not None:
        stage_cfg["tactical_entropy_scale"] = float(tactical_entropy_scale_override)
    if actor_learning_rate_override is not None:
        if actor_learning_rate_override <= 0.0:
            raise ValueError("actor_learning_rate_override must be positive.")
        stage_cfg["actor_learning_rate"] = float(actor_learning_rate_override)
    if critic_learning_rate_override is not None:
        if critic_learning_rate_override <= 0.0:
            raise ValueError("critic_learning_rate_override must be positive.")
        stage_cfg["critic_learning_rate"] = float(critic_learning_rate_override)
    stage_cfg["value_stack"]["slowtar"] = False
    stage_cfg["joint_updates"] = int(max_updates)
    stage_cfg["joint_record_steps"] = list(record_steps)
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    stage_key = "m8c_d6_vehicle_support_actor_critic_100_smoke" if stage_name == "D6" else "m8c_d7_actor_critic_500_stability"
    effective_config = deepcopy(config)
    effective_config["stages"][stage_key] = deepcopy(stage_cfg)
    effective_config["stages"][stage_key].update(
        {
            "input_checkpoint": str(input_checkpoint.relative_to(PROJECT_ROOT)),
            "updates": int(max_updates),
            "record_steps": list(record_steps),
            "vehicle_specific_support_required": True,
            "slowtar": False,
            "world_model_trainable": False,
            "tactical_actor_trainable": True,
            "motion_actor_trainable": True,
            "online_value_trainable": True,
            "slow_value_ema_update": True,
            "sumo_access_policy": "forbidden",
            "seed100_access_policy": "forbidden",
            "actual_world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        }
    )
    effective_config["stages"][stage_key]["roadside_context_conditioning_trainable"] = bool(
        update_context_conditioning
    )
    effective_config["stages"][stage_key]["value_training_enabled"] = bool(update_value)
    effective_config["stages"][stage_key]["actor_updates_enabled"] = bool(update_actors)
    output_dir.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(f"M8C-{stage_name} requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = read_json(world_model_checkpoint / "manifest.json")
    if int(checkpoint_manifest["global_step"]) != int(stage_cfg["world_model_checkpoint_step"]):
        raise ValueError("World model checkpoint step does not match config.")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    input_payload, input_audit = load_vehicle_support_resume_payload(
        input_checkpoint=input_checkpoint,
        parent_actor_optimizer_checkpoint=parent_actor_optimizer_checkpoint,
        jax=jax,
        jnp=jnp,
        np=np,
    )
    write_json(output_dir / "resume_checkpoint_audit.json", input_audit)
    if not input_audit["ready_to_resume"]:
        raise RuntimeError(f"M8C-{stage_name} resume checkpoint audit failed: {input_audit}")

    support_meta = input_payload["support_metadata"]
    bins = vehicle_bins_from_support(support_meta, jnp)
    ac_params = {
        "tactical": tree_to_device(input_payload["params"]["tactical"], jnp=jnp, jax=jax),
        "motion": tree_to_device(input_payload["params"]["motion"], jnp=jnp, jax=jax),
    }
    context_metadata: dict[str, Any] | None = None
    if "context_conditioning" in input_payload["params"]:
        ac_params["context_conditioning"] = tree_to_device(
            input_payload["params"]["context_conditioning"], jnp=jnp, jax=jax
        )
        ac_params["roadside_context_normalization"] = tree_to_device(
            input_payload["params"]["roadside_context_normalization"], jnp=jnp, jax=jax
        )
        context_metadata = dict(input_payload.get("roadside_context_metadata", {}))
    elif context_encoder_checkpoint is not None:
        ac_params, context_metadata = initialize_roadside_context_conditioning(
            ac_params,
            context_encoder_checkpoint=Path(context_encoder_checkpoint).resolve(),
            jax=jax,
            jnp=jnp,
        )
    if roadside_context_dataset is not None and "context_conditioning" not in ac_params:
        raise ValueError("Roadside context data was provided without a context encoder.")
    if "context_conditioning" in ac_params and roadside_context_dataset is None:
        raise ValueError("Roadside-conditioned Actor requires its aligned context dataset.")
    effective_config["roadside_context_metadata"] = context_metadata or {}
    value_payload = input_payload["params"]["value_stack"]
    value_params = tree_to_device({key: value for key, value in value_payload.items() if key != "support_metadata"}, jnp=jnp, jax=jax)
    actor_opt = tree_to_device(input_payload["actor_optimizer_state"], jnp=jnp, jax=jax)
    value_opt = tree_to_device(input_payload["value_optimizer_state"], jnp=jnp, jax=jax)
    rng = tree_to_device(input_payload["rng_key"], jnp=jnp, jax=jax)
    start_global = int(input_payload["global_update_step"])

    initial_ac = jax.tree.map(lambda value: value.copy(), ac_params)
    initial_value = jax.tree.map(lambda value: value.copy(), value_params)
    initial_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    initial_value_optimizer_hash = pickle_hash(jax.device_get(value_opt))
    initial_actor_optimizer_hash = pickle_hash(jax.device_get(actor_opt))

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    selected_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["validation_latent_start_count"])]
    train_batch_np = slice_batch(np_all, selected_indices, np)
    val_batch_np = slice_batch(np_all, validation_indices, np)
    if roadside_context_dataset is not None:
        context_dir = Path(roadside_context_dataset).resolve()
        joint_manifest = read_json(context_dir / "manifest.json")
        if joint_manifest.get("schema_version") != "vehicle_roadside_joint_source_latent_v1":
            raise ValueError("Unsupported Vehicle/Roadside joint latent dataset.")
        if int(joint_manifest.get("seed100_access_count", -1)) != 0:
            raise RuntimeError("seed100 entered Roadside-conditioned Vehicle Actor training.")
        if context_metadata and context_metadata.get("dataset_sha256") != joint_manifest.get(
            "dataset_sha256"
        ):
            raise ValueError("Context encoder and joint latent dataset hashes do not match.")
        aligned_context = np.load(
            context_dir / "roadside_latent.npy", mmap_mode="r", allow_pickle=False
        )
        window_index = np.load(context_dir / "window_index.npy", allow_pickle=False)
        if len(aligned_context) != len(dataset["windows"]) or not np.array_equal(
            window_index, np.arange(len(dataset["windows"]), dtype=window_index.dtype)
        ):
            raise ValueError("Joint Roadside context does not align with Vehicle window indices.")
        train_batch_np["roadside_latent_context"] = np.asarray(
            aligned_context[selected_indices], np.float32
        )
        val_batch_np["roadside_latent_context"] = np.asarray(
            aligned_context[validation_indices], np.float32
        )
    train_batch = jax.tree.map(jnp.asarray, train_batch_np)
    val_batch = jax.tree.map(jnp.asarray, val_batch_np)
    write_json(
        output_dir / "dataset_usage_audit.json",
        {
            "train_latent_start_count": len(selected_indices),
            "validation_seed42_latent_start_count": len(validation_indices),
            "train_indices_first_10": [int(value) for value in selected_indices[:10]],
            "validation_indices_first_10": [int(value) for value in validation_indices[:10]],
            "seed42_gradient_access": False,
            "seed100_accessed": False,
            "sumo_accessed": False,
            "roadside_latent_conditioned": roadside_context_dataset is not None,
            "roadside_context_dataset": str(Path(roadside_context_dataset).resolve().relative_to(PROJECT_ROOT))
            if roadside_context_dataset is not None
            else None,
        },
    )

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)
    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    if reset_actor_optimizer:
        actor_opt = actor_tx.init(actor_trainable_parts(ac_params))
    write_json(
        output_dir / "actor_optimizer_policy_audit.json",
        {
            "reset_actor_optimizer": bool(reset_actor_optimizer),
            "actor_parameters_preserved": True,
            "value_optimizer_preserved": True,
        },
    )

    def support_value_loss(params: dict[str, Any], feat_tensor: Any, reward: Any, continuation: Any, *, update_normalization: bool):
        cfg = stage_cfg["value_stack"]
        value_logits = mlp_apply(params["value_head"], feat_tensor, jnp)
        slow_logits = mlp_apply(params["slow_value_head"], feat_tensor, jnp)
        value_probs = stable_softmax(value_logits, jnp)
        slow_probs = stable_softmax(slow_logits, jnp)
        value_pred = twohot_pred_from_logits(value_logits, bins, jnp)
        slow_pred = twohot_pred_from_logits(slow_logits, bins, jnp)
        voffset, vscale = normalize_stats(params["normalization"]["valnorm"], cfg["valnorm"], jnp)
        value_raw = value_pred * vscale + voffset
        slow_raw = slow_pred * vscale + voffset
        target_value = value_raw if not bool(cfg["slowtar"]) else slow_raw
        last = jnp.zeros_like(continuation)
        term = 1.0 - continuation
        returns_raw = dreamer_lambda_return(last, term, reward, target_value, target_value, float(stage_cfg["discount"]), float(stage_cfg["lambda"]))
        norm_state = params["normalization"]
        if update_normalization:
            norm_state = update_normalization_state(norm_state, "retnorm", returns_raw, cfg["retnorm"], jnp)
        roffset, rscale = normalize_stats(norm_state["retnorm"], cfg["retnorm"], jnp)
        advantage = (returns_raw - target_value[:, :-1]) / rscale
        if update_normalization:
            norm_state = update_normalization_state(norm_state, "advnorm", advantage, cfg["advnorm"], jnp)
        aoffset, ascale = normalize_stats(norm_state["advnorm"], cfg["advnorm"], jnp)
        normalized_advantage = (advantage - aoffset) / ascale
        if update_normalization:
            norm_state = update_normalization_state(norm_state, "valnorm", returns_raw, cfg["valnorm"], jnp)
        voffset_loss, vscale_loss = normalize_stats(norm_state["valnorm"], cfg["valnorm"], jnp)
        target_transformed = (returns_raw - voffset_loss) / vscale_loss
        target_dist = twohot_target(target_transformed, bins, jnp)
        value_dist_loss = twohot_loss(value_logits[:, :-1], jax.lax.stop_gradient(target_transformed), bins, jnp)
        slow_regularization = twohot_loss(value_logits[:, :-1], jax.lax.stop_gradient(slow_pred[:, :-1]), bins, jnp)
        value_loss = (value_dist_loss + float(cfg["slowreg"]) * slow_regularization).mean()
        raw_error = value_raw[:, :-1] - returns_raw
        pred_centered = value_raw[:, :-1] - value_raw[:, :-1].mean()
        target_centered = returns_raw - returns_raw.mean()
        raw_corr = (pred_centered * target_centered).mean() / jnp.maximum(value_raw[:, :-1].std() * returns_raw.std(), 1e-8)
        value_entropy = -(value_probs * jnp.log(jnp.maximum(value_probs, 1e-8))).sum(-1)
        target_left_edge = target_dist[..., 0]
        target_right_edge = target_dist[..., -1]
        tail_idx = jnp.concatenate([jnp.arange(TAIL_WIDTH), jnp.arange(bins.shape[-1] - TAIL_WIDTH, bins.shape[-1])])
        tail_probs = value_probs[:, :-1, :][..., tail_idx]
        tail_bins = bins[tail_idx]
        bootstrap_component = jnp.prod(float(stage_cfg["discount"]) * continuation[:, :-1], axis=1) * target_value[:, -1]
        bootstrap_ratio = jnp.abs(bootstrap_component).mean() / jnp.maximum(jnp.abs(returns_raw[:, 0]).mean(), 1e-8)
        metrics = {
            "value_loss": value_loss,
            "value_distribution_loss": value_dist_loss.mean(),
            "slow_value_regularization_loss": slow_regularization.mean(),
            "raw_value_mean": value_raw.mean(),
            "raw_value_std": value_raw.std(),
            "slow_raw_value_mean": slow_raw.mean(),
            "slow_raw_value_std": slow_raw.std(),
            "raw_lambda_return_mean": returns_raw.mean(),
            "raw_lambda_return_std": returns_raw.std(),
            "raw_lambda_return_min": returns_raw.min(),
            "raw_lambda_return_max": returns_raw.max(),
            "transformed_lambda_return_mean": target_transformed.mean(),
            "transformed_lambda_return_std": target_transformed.std(),
            "normalized_advantage_mean": normalized_advantage.mean(),
            "normalized_advantage_std": normalized_advantage.std(),
            "actor_objective_scale": rscale,
            "return_norm_offset": roffset,
            "return_norm_scale": rscale,
            "value_norm_offset": voffset_loss,
            "value_norm_scale": vscale_loss,
            "adv_norm_offset": aoffset,
            "adv_norm_scale": ascale,
            "value_probability_sum_error": jnp.abs(value_probs.sum(-1) - 1.0).max(),
            "value_probability_min": value_probs.min(),
            "value_probability_max": value_probs.max(),
            "raw_metric_recovery_error": jnp.abs(value_raw - (value_pred * vscale + voffset)).max(),
            "raw_value_lambda_mae": jnp.abs(raw_error).mean(),
            "raw_value_lambda_rmse": jnp.sqrt(jnp.square(raw_error).mean()),
            "raw_value_lambda_bias": raw_error.mean(),
            "raw_value_lambda_correlation": raw_corr,
            "raw_target_mean": returns_raw.mean(),
            "raw_target_std": returns_raw.std(),
            "raw_target_min": returns_raw.min(),
            "raw_target_max": returns_raw.max(),
            "raw_prediction_mean": value_raw[:, :-1].mean(),
            "raw_prediction_std": value_raw[:, :-1].std(),
            "raw_prediction_min": value_raw[:, :-1].min(),
            "raw_prediction_max": value_raw[:, :-1].max(),
            "transformed_prediction_mean": value_pred[:, :-1].mean(),
            "transformed_prediction_std": value_pred[:, :-1].std(),
            "target_bin_index_mean": jnp.argmax(target_dist, axis=-1).mean(),
            "target_left_edge_bin_ratio": (target_left_edge > 0.5).mean(),
            "target_right_edge_bin_ratio": (target_right_edge > 0.5).mean(),
            "prediction_left_edge_probability": value_probs[..., 0].mean(),
            "prediction_right_edge_probability": value_probs[..., -1].mean(),
            "prediction_edge_probability": (value_probs[..., 0] + value_probs[..., -1]).mean(),
            "maximum_bin_probability": value_probs.max(-1).mean(),
            "value_distribution_entropy": value_entropy.mean(),
            "tail_raw_contribution_abs": jnp.abs(tail_probs * tail_bins).sum(-1).mean(),
            "tail_probability_mass": tail_probs.sum(-1).mean(),
            "online_slow_value_correlation": correlation(value_raw, slow_raw, jnp),
            "online_slow_value_mean_distance": jnp.abs(value_raw - slow_raw).mean(),
            "terminal_bootstrap_component_mean": bootstrap_component.mean(),
            "terminal_bootstrap_contribution_ratio": bootstrap_ratio,
            "retnorm_count": norm_state["retnorm"]["count"],
            "valnorm_count": norm_state["valnorm"]["count"],
            "advnorm_count": norm_state["advnorm"]["count"],
        }
        aux = {
            "normalization": norm_state,
            "value_raw": value_raw,
            "slow_raw": slow_raw,
            "target_value": target_value,
            "returns_raw": returns_raw,
            "target_transformed": target_transformed,
            "normalized_advantage": normalized_advantage,
        }
        return value_loss, metrics, aux

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, update_normalization: bool):
        reset0 = data["is_first"][:, :1]
        obs0 = {"value": data["target_value"][:, :1], "valid_mask": data["target_mask"][:, :1]}
        action0 = {"vehicle_action": data["action_vector"][:, :1]}
        bsize = reset0.shape[0]
        enc_carry = model.enc.initial(bsize)
        dyn_carry = model.dyn.initial(bsize)
        enc_carry, _, tokens0 = model.enc(enc_carry, obs0, reset0, False)
        dyn_carry, _, _ = model.dyn.observe(dyn_carry, tokens0, action0, reset0, False)
        validity_mask = data["target_mask"][:, 0]
        dec_carry = model.dec.initial(bsize)

        def policy(carry):
            feat_tensor = model.feat2tensor(carry)
            reset = jnp.zeros((bsize,), dtype=bool)
            _next_dec_carry, _dec_entry, recons = model.dec(dec_carry, carry, reset, False, single=True)
            decoded_values = dreamer_nets.symexp(recons["value"].pred())
            return hierarchical_actor_action(
                current_ac,
                feat_tensor,
                decoded_values,
                validity_mask,
                thresholds,
                roadside_latent_context=data.get("roadside_latent_context"),
                jax=jax,
                jnp=jnp,
            )

        _, feat, action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        value_loss, value_metrics, value_aux = support_value_loss(current_value, feat_tensor, reward, continuation, update_normalization=update_normalization)
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * value_aux["normalized_advantage"]).mean()
        tact_probs = action["policy_tactical_probability"]
        motion_probs = action["policy_motion_probability"]
        actor_called = action["actor_called"] > 0.5
        motion_eligible = action["dynamic_motion_mask"][..., 0] > 0.5
        tact_entropy_by_state = categorical_entropy(tact_probs, jnp) * actor_called
        tact_entropy = tact_entropy_by_state.sum() / jnp.maximum(actor_called.sum(), 1)
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * motion_eligible
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum(motion_eligible.sum(), 1)
        actor_loss = -actor_objective - float(stage_cfg["tactical_entropy_scale"]) * tact_entropy - float(stage_cfg["motion_entropy_scale"]) * motion_entropy
        bootstrap_ratio = value_metrics["terminal_bootstrap_contribution_ratio"]
        diagnostics = hierarchical_imagination_diagnostics(
            action,
            reward,
            continuation,
            value_aux["returns_raw"],
            value_aux["value_raw"],
            value_aux["target_value"],
            actor_objective,
            tact_entropy,
            motion_entropy,
            jnp,
        )
        diagnostics["wait_motion_gradient_norm"] = diagnostics["wait_motion_action_leakage_norm"]
        diagnostics["safety_denied_motion_gradient_norm"] = diagnostics["safety_denied_motion_action_leakage_norm"]
        metrics = {
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "actor_objective": actor_objective,
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "reward_mean": reward.mean(),
            "reward_std": reward.std(),
            "continuation_mean": continuation.mean(),
            "bootstrap_contribution_ratio": bootstrap_ratio,
            **value_metrics,
            **diagnostics,
        }
        return actor_loss, value_loss, metrics, value_aux

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], seed: Any):
        merged_value = {**current_value, "value_head": value_head}
        _, (_actor_loss, value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, data, update_normalization=True, seed=seed)
        return value_loss, (metrics, aux["normalization"])

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], seed: Any):
        merged = {**current_ac, **actor_parts}
        _, (actor_loss, _value_loss, metrics, _aux) = nj.pure(rollout)(wm_params, merged, current_value, data, update_normalization=True, seed=seed)
        return actor_loss, metrics

    def eval_loss(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        _, (_actor_loss, _value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, current_value, data, update_normalization=False, seed=int(stage_cfg["seed"]))
        return metrics, aux["normalization"]

    @jax.jit
    def joint_update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any, data: dict[str, Any], seed: Any):
        actor_parts = actor_trainable_parts(current_ac)
        actor_seed, value_seed = jax.random.split(seed)
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac, current_value, data, actor_seed)
        if update_actors:
            actor_updates, new_actor_state = actor_tx.update(actor_grads, actor_state, actor_parts)
            if not update_tactical_actor:
                actor_updates["tactical"] = jax.tree.map(jnp.zeros_like, actor_updates["tactical"])
            if not update_motion_actor:
                actor_updates["motion"] = jax.tree.map(jnp.zeros_like, actor_updates["motion"])
            if "context_conditioning" in actor_updates and not update_context_conditioning:
                actor_updates["context_conditioning"] = jax.tree.map(
                    jnp.zeros_like, actor_updates["context_conditioning"]
                )
            new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        else:
            new_actor_state = actor_state
            new_actor_parts = actor_parts
        mid_ac = {**current_ac, **new_actor_parts}
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], mid_ac, current_value, data, value_seed)
        value_updates, candidate_value_state = value_tx.update(
            value_grads, value_state, current_value["value_head"]
        )
        if update_value:
            new_value_state = candidate_value_state
            new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
            new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], float(stage_cfg["value_stack"]["slow_value_update"]["tau"]), jax)
            new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
        else:
            new_value_state = value_state
            new_value_head = current_value["value_head"]
            new_slow = current_value["slow_value_head"]
            new_value = current_value
        metrics = dict(actor_metrics)
        metrics.update({f"value_{key}": value for key, value in value_metrics.items()})
        metrics["actor_loss_value"] = actor_loss
        metrics["value_loss_value"] = value_loss
        metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
        metrics["actor_update_enabled"] = jnp.asarray(float(update_actors))
        metrics["value_gradient_norm"] = optax.global_norm(value_grads)
        metrics["value_update_enabled"] = jnp.asarray(float(update_value))
        metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
        metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
        metrics["slow_value_update_norm"] = update_slow_value_norm(current_value["slow_value_head"], new_slow, jax, jnp)
        return mid_ac, new_value, new_actor_state, new_value_state, metrics

    def eval_host(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        before = normalization_state_hash(current_value["normalization"], jax=jax)
        metrics, norm_after = eval_loss(current_ac, current_value, data)
        after = normalization_state_hash(norm_after, jax=jax)
        return host_metrics(metrics), before, after

    hard_errors: Counter[str] = Counter()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    extra_rows: list[dict[str, Any]] = []
    stopped_early = False
    stop_reason = f"completed_{max_updates}_updates"
    best_validation_mae = math.inf
    best_validation_step = start_global
    best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
    best_value = jax.tree.map(lambda value: value.copy(), value_params)
    best_actor_opt = jax.tree.map(lambda value: value.copy(), actor_opt)
    best_value_opt = jax.tree.map(lambda value: value.copy(), value_opt)
    best_rng = rng.copy()

    def record_eval(local_step: int) -> None:
        global_step = start_global + local_step
        train_host, train_before, train_after = eval_host(ac_params, value_params, train_batch)
        val_host, val_before, val_after = eval_host(ac_params, value_params, val_batch)
        for split, host, before, after in (
            ("train", train_host, train_before, train_after),
            ("validation_seed42", val_host, val_before, val_after),
        ):
            append_joint_rows(rows, step=global_step, split=split, host=host, norm_before=before, norm_after=after)
            row = strip_value_prefix(host)
            extra_rows.append(
                {
                    "local_step": local_step,
                    "global_step": global_step,
                    "split": split,
                    "validation_raw_mae": row["raw_value_lambda_mae"],
                    "transformed_ce": row["value_distribution_loss"],
                    "total_value_loss": row["value_loss"],
                    "slow_value_regularization_loss": row["slow_value_regularization_loss"],
                    "prediction_mean": row["raw_prediction_mean"],
                    "prediction_bias": row["raw_value_lambda_bias"],
                    "lambda_return_target_mean": row["raw_lambda_return_mean"],
                    "lambda_return_target_std": row["raw_lambda_return_std"],
                    "bootstrap_contribution_ratio": row["bootstrap_contribution_ratio"],
                    "online_slow_distance": row["online_slow_value_mean_distance"],
                    "online_slow_correlation": row.get("online_slow_value_correlation", ""),
                    "tail_raw_contribution": row["tail_raw_contribution_abs"],
                    "tactical_wait_probability": row["wait_probability"],
                    "tactical_enter_probability": row["enter_probability"],
                    "tactical_entropy": row["tactical_entropy"],
                    "motion_accelerate_probability": row["motion_accelerate_probability"],
                    "motion_keep_probability": row["motion_keep_probability"],
                    "motion_decelerate_probability": row["motion_decelerate_probability"],
                    "motion_stop_probability": row["motion_stop_probability"],
                    "motion_entropy": row["motion_entropy"],
                    "illegal_tactical_probability": row["illegal_tactical_probability"],
                    "illegal_motion_probability": row["illegal_motion_probability"],
                    "wait_motion_gradient_norm": row["wait_motion_gradient_norm"],
                    "safety_denied_motion_gradient_norm": row["safety_denied_motion_gradient_norm"],
                    "normalization_hash_before_eval": before,
                    "normalization_hash_after_eval": after,
                }
            )
            rows["lambda"].append(lambda_bootstrap_row(global_step, split, host))
            if split == "validation_seed42" and before != after:
                hard_errors["validation_normalization_update_count"] += 1

    record_eval(0)
    best_validation_mae = latest_validation_mae(rows)
    best_validation_step = start_global

    for local_step in range(1, max_updates + 1):
        rng, update_rng = jax.random.split(rng)
        ac_params, value_params, actor_opt, value_opt, step_metrics = joint_update(ac_params, value_params, actor_opt, value_opt, train_batch, update_rng)
        host = host_metrics(step_metrics)
        if not finite_metrics_like(host):
            hard_errors["nan_loss_count"] += 1
            stopped_early = True
            stop_reason = "non_finite_loss"
            break
        if not host.get("actor_gradient_finite", 1.0) or not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            stopped_early = True
            stop_reason = "non_finite_gradient"
            break
        if local_step in record_steps:
            record_eval(local_step)
            mae = latest_validation_mae(rows)
            if mae < best_validation_mae:
                best_validation_mae = mae
                best_validation_step = start_global + local_step
                best_ac = jax.tree.map(lambda value: value.copy(), ac_params)
                best_value = jax.tree.map(lambda value: value.copy(), value_params)
                best_actor_opt = jax.tree.map(lambda value: value.copy(), actor_opt)
                best_value_opt = jax.tree.map(lambda value: value.copy(), value_opt)
                best_rng = rng.copy()
            stop = gate_stop_reason(rows, extra_rows, stage_name=stage_name)
            if stop:
                stopped_early = True
                stop_reason = stop
                break

    final_global_step = max([int(row["step"]) for row in rows["value_stack_training"]], default=start_global)
    final_local_step = final_global_step - start_global
    save_vehicle_support_ac_checkpoint_v2(
        output_dir / "best_checkpoint",
        ac_params=best_ac,
        value_params=value_params_with_support(best_value, support_meta),
        actor_optimizer_state=best_actor_opt,
        value_optimizer_state=best_value_opt,
        global_step=best_validation_step,
        config=effective_config,
        rng_key=best_rng,
        support_metadata=support_meta,
        world_model_checkpoint=world_model_checkpoint,
        jax=jax,
    )
    save_vehicle_support_ac_checkpoint_v2(
        output_dir / "final_checkpoint",
        ac_params=ac_params,
        value_params=value_params_with_support(value_params, support_meta),
        actor_optimizer_state=actor_opt,
        value_optimizer_state=value_opt,
        global_step=final_global_step,
        config=effective_config,
        rng_key=rng,
        support_metadata=support_meta,
        world_model_checkpoint=world_model_checkpoint,
        jax=jax,
    )
    restore_audit = restore_vehicle_support_checkpoint_audit(output_dir / "final_checkpoint", expected_support_metadata=support_meta)
    if not restore_audit["all_required_states_present"] or not restore_audit["checkpoint_hash_matches_manifest"] or not restore_audit["atomic_state_restored"]:
        hard_errors["checkpoint_restore_mismatch_count"] += 1

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac, ac_params, initial_value, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    if "context_conditioning" in ac_params:
        parameter_audit["roadside_context_parameter_count"] = int(
            sum(np.asarray(value).size for value in jax.tree.leaves(ac_params["context_conditioning"]))
        )
        parameter_audit["roadside_context_parameter_update_norm"] = float(
            optax.global_norm(
                jax.tree.map(
                    lambda initial, final: final - initial,
                    initial_ac["context_conditioning"],
                    ac_params["context_conditioning"],
                )
            )
        )
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, int(hard_errors.get("validation_normalization_update_count", 0)), cpu_fallback))
    hard = normalize_gate_hard_errors(hard_errors)
    gate = build_stage_gate(
        rows=rows,
        extra_rows=extra_rows,
        hard=hard,
        stage_name=stage_name,
        final_local_step=final_local_step,
        requested_updates=max_updates,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
    )
    write_json(output_dir / f"{stage_name.lower()}_gate.json", gate)
    write_json(gate_output_dir / f"{stage_name.lower()}_gate.json", gate)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_params, initial_norm_hash, normalization_state_hash(value_params["normalization"], jax=jax), int(hard_errors.get("validation_normalization_update_count", 0)), jax=jax))
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    write_json(
        output_dir / "optimizer_restore_audit.json",
        {
            "input_checkpoint": str(input_checkpoint.relative_to(PROJECT_ROOT)),
            "actor_optimizer_state_source": input_audit["actor_optimizer_state_source"],
            "actor_optimizer_state_restored": input_audit["contains_actor_optimizer"],
            "value_optimizer_state_source": "input_checkpoint",
            "value_optimizer_state_restored": input_audit["contains_value_optimizer"],
            "initial_actor_optimizer_hash": initial_actor_optimizer_hash,
            "initial_value_optimizer_hash": initial_value_optimizer_hash,
            "support_metadata_restored": input_audit["support_metadata_matches_expected"],
        },
    )
    write_rows(output_dir / "actor_critic_training.csv", extra_rows)
    write_rows(output_dir / "seed42_validation_history.csv", [row for row in extra_rows if row["split"] == "validation_seed42"])
    write_rows(output_dir / "actor_probability_history.csv", actor_probability_rows(rows))
    write_rows(output_dir / "lambda_return_bootstrap_history.csv", rows["lambda"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "raw_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "transformed_value_statistics.csv", transformed_value_statistics_from_rows(rows["value_stack_training"], rows["raw_stats"]))
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
    write_rows(output_dir / "slow_value_history.csv", rows["slow"])
    write_rows(output_dir / "tactical_action_history.csv", rows["tactical"])
    write_rows(output_dir / "motion_action_history.csv", rows["motion"])
    draw_value_stack_smoke_plots(output_dir, rows)
    copy_plot_names(output_dir)
    write_stage_summary(output_dir / ("d6_training_summary_zh.md" if stage_name == "D6" else "d7_stability_summary_zh.md"), stage_name, gate, input_audit)
    if stage_name == "D6":
        shutil.copyfile(output_dir / "d6_training_summary_zh.md", gate_output_dir / "d6_training_summary_zh.md")
    else:
        shutil.copyfile(output_dir / "d7_stability_summary_zh.md", gate_output_dir / "d7_stability_summary_zh.md")

    final_val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"][-1]
    final_tactical = [row for row in rows["tactical"] if row["split"] == "train"][-1]
    final_motion = [row for row in rows["motion"] if row["split"] == "train"][-1]
    manifest = {
        "stage": f"M8C-{stage_name}_vehicle_specific_support_actor_critic_gate",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "input_checkpoint": str(input_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": start_global,
        "actual_final_global_step": final_global_step,
        "updates_requested": max_updates,
        "updates_completed": final_local_step,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "support_metadata": support_meta,
        "slowtar": False,
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_update_count": parameter_audit["world_model_parameter_update_count"],
        "actor_optimizer_state_source": input_audit["actor_optimizer_state_source"],
        "value_optimizer_continued_from_input": True,
        "final_validation_raw_mae": final_val["raw_mae"],
        "final_validation_transformed_ce": final_val["value_distribution_loss"],
        "final_validation_total_value_loss": final_val["transformed_value_loss"],
        "final_tactical_wait_probability": final_tactical["wait_probability"],
        "final_tactical_enter_probability": final_tactical["enter_probability"],
        "final_tactical_entropy": final_tactical["entropy"],
        "final_motion_probabilities": {
            "ACCELERATE": final_motion["accelerate_probability"],
            "KEEP": final_motion["keep_probability"],
            "DECELERATE": final_motion["decelerate_probability"],
            "STOP": final_motion["stop_probability"],
        },
        "final_motion_entropy": final_motion["entropy"],
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "gate": gate,
        "seed100_accessed": False,
        "sumo_accessed": False,
        "roadside_latent_conditioned": "context_conditioning" in ac_params,
        "roadside_context_metadata": context_metadata,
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
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def load_vehicle_support_resume_payload(*, input_checkpoint: Path, parent_actor_optimizer_checkpoint: Path | None, jax: Any, jnp: Any, np: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    with (input_checkpoint / "checkpoint.pkl").open("rb") as handle:
        raw_payload = pickle.load(handle)
    support_meta = raw_payload.get("support_metadata") or raw_payload.get("params", {}).get("value_stack", {}).get("support_metadata")
    if not support_meta:
        raise ValueError("Vehicle support checkpoint is missing support metadata.")
    if raw_payload.get("schema_version") == VALUE_SUPPORT_SCHEMA_V2:
        payload = load_value_support_checkpoint_v2_checked(input_checkpoint, expected_support_metadata=support_meta)
    else:
        payload = raw_payload
    parent_source = ""
    actor_optimizer_source = "input_checkpoint"
    if "actor_optimizer_state" not in payload:
        if parent_actor_optimizer_checkpoint is None:
            manifest = read_json(input_checkpoint.parent / "run_manifest.json") if (input_checkpoint.parent / "run_manifest.json").exists() else {}
            parent_source = manifest.get("resumed_from_checkpoint", str(DEFAULT_PREVIOUS_RUN_DIR / "final_checkpoint"))
            parent_actor_optimizer_checkpoint = PROJECT_ROOT / parent_source
        parent_payload = load_value_stack_checkpoint(parent_actor_optimizer_checkpoint)
        current_ac_hash = hash_tree({"tactical": payload["params"]["tactical"], "motion": payload["params"]["motion"]}, jax=jax, np=np)
        parent_ac_hash = hash_tree({"tactical": parent_payload["params"]["tactical"], "motion": parent_payload["params"]["motion"]}, jax=jax, np=np)
        if current_ac_hash != parent_ac_hash:
            raise RuntimeError("D5B checkpoint does not carry Actor optimizer and parent Actor params do not match; refusing to resume.")
        payload = {
            **payload,
            "actor_optimizer_state": parent_payload["actor_optimizer_state"],
            "rng_key": parent_payload.get("rng_key", jax.random.PRNGKey(0)),
        }
        actor_optimizer_source = str(parent_actor_optimizer_checkpoint.relative_to(PROJECT_ROOT))
    else:
        payload.setdefault("rng_key", jax.random.PRNGKey(0))
    value_stack_payload = payload["params"]["value_stack"]
    payload["params"]["value_stack"] = {key: value for key, value in value_stack_payload.items() if key != "support_metadata"}
    payload["support_metadata"] = support_meta
    actor_count = optimizer_count_max(payload["actor_optimizer_state"], jax=jax, np=np)
    value_count = optimizer_count_max(payload["value_optimizer_state"], jax=jax, np=np)
    audit = {
        "input_checkpoint": str(input_checkpoint.relative_to(PROJECT_ROOT)),
        "schema_version": payload.get("schema_version"),
        "global_update_step": int(payload.get("global_update_step", -1)),
        "contains_tactical_actor": "tactical" in payload.get("params", {}),
        "contains_motion_actor": "motion" in payload.get("params", {}),
        "contains_value_stack": "value_stack" in payload.get("params", {}),
        "contains_actor_optimizer": "actor_optimizer_state" in payload,
        "contains_value_optimizer": "value_optimizer_state" in payload,
        "actor_optimizer_state_source": actor_optimizer_source,
        "actor_optimizer_parent_source": parent_source,
        "actor_optimizer_count_max": actor_count,
        "value_optimizer_count_max": value_count,
        "support_metadata_matches_expected": support_meta.get("support_type") == "vehicle_train_absmax_margin" and support_meta.get("support_version") == "vehicle_support_v1_train_seeds_7_13_21",
        "slowtar_expected_false": True,
    }
    audit["ready_to_resume"] = all(
        [
            audit["contains_tactical_actor"],
            audit["contains_motion_actor"],
            audit["contains_value_stack"],
            audit["contains_actor_optimizer"],
            audit["contains_value_optimizer"],
            audit["support_metadata_matches_expected"],
            audit["value_optimizer_count_max"] >= 25,
        ]
    )
    return payload, audit


def vehicle_bins_from_support(support_meta: dict[str, Any], jnp: Any) -> Any:
    z = jnp.linspace(float(support_meta["symlog_min"]), float(support_meta["symlog_max"]), int(support_meta["bin_count"]), dtype=jnp.float32)
    return symexp(z, jnp)


def actor_trainable_parts(ac_params: dict[str, Any]) -> dict[str, Any]:
    keys = ("tactical", "motion", "context_conditioning")
    return {key: ac_params[key] for key in keys if key in ac_params}


def initialize_roadside_context_conditioning(
    ac_params: dict[str, Any],
    *,
    context_encoder_checkpoint: Path,
    jax: Any,
    jnp: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_dir = Path(context_encoder_checkpoint)
    manifest = read_json(checkpoint_dir / "manifest.json")
    run = read_json(checkpoint_dir.parent / "run_manifest.json")
    checkpoint_path = checkpoint_dir / "checkpoint.pkl"
    if (
        manifest.get("schema_version") != "vehicle_roadside_context_encoder_v1"
        or sha256(checkpoint_path) != manifest.get("checkpoint_sha256")
        or not run.get("eligible_for_vehicle_film")
        or not run.get("all_hard_errors_zero")
    ):
        raise ValueError("Roadside context encoder checkpoint is not eligible for Vehicle FiLM.")
    with checkpoint_path.open("rb") as handle:
        payload = pickle.load(handle)
    encoder = tree_to_device(payload["params"]["encoder"], jnp=jnp, jax=jax)
    context_dimension = int(manifest["context_dimension"])

    def film(actor_name: str) -> dict[str, Any]:
        hidden_dimension = int(ac_params[actor_name][0]["b"].shape[0])
        return {
            "gamma_w": jnp.zeros((context_dimension, hidden_dimension), jnp.float32),
            "gamma_b": jnp.zeros((hidden_dimension,), jnp.float32),
            "beta_w": jnp.zeros((context_dimension, hidden_dimension), jnp.float32),
            "beta_b": jnp.zeros((hidden_dimension,), jnp.float32),
        }

    result = {
        **ac_params,
        "context_conditioning": {
            "encoder": encoder,
            "tactical_film": film("tactical"),
            "motion_film": film("motion"),
        },
        "roadside_context_normalization": {
            "mean": jnp.asarray(payload["latent_mean"], jnp.float32),
            "std": jnp.asarray(payload["latent_std"], jnp.float32),
        },
    }
    metadata = {
        "schema_version": "vehicle_actor_roadside_film_v1",
        "dataset_sha256": payload["dataset_sha256"],
        "context_encoder_checkpoint_sha256": manifest["checkpoint_sha256"],
        "context_dimension": context_dimension,
        "film_scale": 0.1,
        "film_zero_initialized": True,
        "encoder_pretrained": True,
    }
    return result, metadata


def value_params_with_support(value_params: dict[str, Any], support_meta: dict[str, Any]) -> dict[str, Any]:
    return {**value_params, "support_metadata": support_meta}


def save_vehicle_support_ac_checkpoint_v2(
    directory: Path,
    *,
    ac_params: dict[str, Any],
    value_params: dict[str, Any],
    actor_optimizer_state: Any,
    value_optimizer_state: Any,
    global_step: int,
    config: dict[str, Any],
    rng_key: Any,
    support_metadata: dict[str, Any],
    world_model_checkpoint: Path,
    jax: Any,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    ac_payload = jax.device_get(ac_params)
    value_payload = jax.device_get(value_params)
    actor_optimizer_payload = jax.device_get(actor_optimizer_state)
    value_optimizer_payload = jax.device_get(value_optimizer_state)
    rng_payload = jax.device_get(rng_key)
    payload = {
        "schema_version": VALUE_SUPPORT_SCHEMA_V2,
        "support_metadata": support_metadata,
        "params": {
            "tactical": ac_payload["tactical"],
            "motion": ac_payload["motion"],
            **(
                {
                    "context_conditioning": ac_payload["context_conditioning"],
                    "roadside_context_normalization": ac_payload[
                        "roadside_context_normalization"
                    ],
                }
                if "context_conditioning" in ac_payload
                else {}
            ),
            "value_stack": value_payload,
        },
        "actor_optimizer_state": actor_optimizer_payload,
        "value_optimizer_state": value_optimizer_payload,
        "global_update_step": int(global_step),
        "config": config,
        "rng_key": rng_payload,
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
        "roadside_latent_conditioned": "context_conditioning" in ac_payload,
        "roadside_context_metadata": config.get("roadside_context_metadata", {}),
        "raw_transformed_metric_metadata": {
            "support_bound_state": ["final_255bin_logits_layer", "value_optimizer_moments", "support_metadata"],
            "raw_metrics": ["raw_value", "raw_lambda_return", "raw_validation_mae"],
        },
    }
    with (directory / "checkpoint.pkl").open("wb") as handle:
        pickle.dump(payload, handle)
    write_json(
        directory / "manifest.json",
        {
            "schema_version": VALUE_SUPPORT_SCHEMA_V2,
            "global_update_step": int(global_step),
            "support_metadata": support_metadata,
            "contains_support_metadata": True,
            "contains_tactical_actor": True,
            "contains_motion_actor": True,
            "contains_value_stack": True,
            "contains_slow_value": True,
            "contains_actor_optimizer": True,
            "contains_value_optimizer": True,
            "contains_rng": True,
            "roadside_latent_conditioned": "context_conditioning" in ac_payload,
            "contains_context_conditioning": "context_conditioning" in ac_payload,
            "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
            "world_model_checkpoint_sha256": payload["world_model_checkpoint_sha256"],
            "value_stack_params_sha256": tree_content_hash(value_payload, jax=jax),
            "actor_params_sha256": tree_content_hash(ac_payload, jax=jax),
            "actor_optimizer_state_sha256": tree_content_hash(actor_optimizer_payload, jax=jax),
            "value_optimizer_state_sha256": tree_content_hash(value_optimizer_payload, jax=jax),
            "normalization_state_sha256": tree_content_hash(value_payload["normalization"], jax=jax),
            "rng_state_sha256": tree_content_hash(rng_payload, jax=jax),
            "sha256": sha256(directory / "checkpoint.pkl"),
        },
    )


def restore_vehicle_support_checkpoint_audit(checkpoint_dir: Path, *, expected_support_metadata: dict[str, Any]) -> dict[str, Any]:
    with (checkpoint_dir / "checkpoint.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    manifest = read_json(checkpoint_dir / "manifest.json")
    value_stack = payload["params"]["value_stack"]
    actor_params = {
        key: payload["params"][key]
        for key in (
            "tactical",
            "motion",
            "context_conditioning",
            "roadside_context_normalization",
        )
        if key in payload["params"]
    }
    audit = {
        "checkpoint_dir": str(checkpoint_dir.relative_to(PROJECT_ROOT)),
        "schema_version": payload.get("schema_version"),
        "global_step": int(payload.get("global_update_step", -1)),
        "checkpoint_hash_matches_manifest": sha256(checkpoint_dir / "checkpoint.pkl") == manifest.get("sha256"),
        "support_metadata_restored": payload.get("support_metadata") == expected_support_metadata,
        "value_stack_params_restored": tree_content_hash(value_stack, jax=None) == manifest.get("value_stack_params_sha256"),
        "actor_params_restored": tree_content_hash(actor_params, jax=None) == manifest.get("actor_params_sha256"),
        "actor_optimizer_state_restored": tree_content_hash(payload["actor_optimizer_state"], jax=None) == manifest.get("actor_optimizer_state_sha256"),
        "value_optimizer_state_restored": tree_content_hash(payload["value_optimizer_state"], jax=None) == manifest.get("value_optimizer_state_sha256"),
        "normalization_state_restored": tree_content_hash(value_stack["normalization"], jax=None) == manifest.get("normalization_state_sha256"),
        "rng_state_restored": tree_content_hash(payload["rng_key"], jax=None) == manifest.get("rng_state_sha256"),
        "contains_tactical_actor": "tactical" in payload.get("params", {}),
        "contains_motion_actor": "motion" in payload.get("params", {}),
        "contains_value_stack": "value_stack" in payload.get("params", {}),
        "contains_slow_value": "slow_value_head" in value_stack,
        "contains_actor_optimizer": "actor_optimizer_state" in payload,
        "contains_value_optimizer": "value_optimizer_state" in payload,
        "contains_rng": "rng_key" in payload,
        "roadside_latent_conditioned": bool(payload.get("roadside_latent_conditioned")),
        "contains_context_conditioning": "context_conditioning" in payload.get("params", {}),
        "all_required_states_present": all(
            [
                "tactical" in payload.get("params", {}),
                "motion" in payload.get("params", {}),
                "value_stack" in payload.get("params", {}),
                "slow_value_head" in value_stack,
                "actor_optimizer_state" in payload,
                "value_optimizer_state" in payload,
                "normalization" in value_stack,
                "rng_key" in payload,
                payload.get("support_metadata") == expected_support_metadata,
            ]
        ),
    }
    audit["atomic_state_restored"] = all(
        audit[key]
        for key in (
            "value_stack_params_restored",
            "actor_params_restored",
            "actor_optimizer_state_restored",
            "value_optimizer_state_restored",
            "normalization_state_restored",
            "rng_state_restored",
        )
    )
    return audit


def gate_stop_reason(rows: dict[str, list[dict[str, Any]]], extra_rows: list[dict[str, Any]], *, stage_name: str) -> str:
    val = [row for row in extra_rows if row["split"] == "validation_seed42"]
    if len(val) >= 4:
        recent = val[-4:]
        clear = 0
        for prev, cur in zip(recent, recent[1:]):
            if float(cur["validation_raw_mae"]) > float(prev["validation_raw_mae"]) + max(0.005, abs(float(prev["validation_raw_mae"])) * 0.01):
                clear += 1
        if clear >= 3:
            return "validation_raw_mae_three_eval_worsening"
    if len(val) >= 3:
        recent = val[-3:]
        if all(float(row["bootstrap_contribution_ratio"]) > 0.05 for row in recent):
            return "bootstrap_contribution_fast_growth"
        if all(float(row["online_slow_distance"]) > 0.25 for row in recent):
            return "online_slow_distance_growth"
        if all(float(row["tail_raw_contribution"]) > 10.0 for row in recent):
            return "tail_raw_contribution_growth"
    if rows["tactical"]:
        recent_t = [row for row in rows["tactical"] if row["split"] == "train"][-3:]
        if len(recent_t) >= 3:
            if all(max(float(row["wait_probability"]), float(row["enter_probability"])) > 0.98 for row in recent_t):
                return "tactical_action_collapse"
            if all(float(row["entropy"]) < 1e-4 for row in recent_t):
                return "tactical_entropy_collapse"
    if rows["motion"]:
        recent_m = [row for row in rows["motion"] if row["split"] == "train"][-3:]
        if len(recent_m) >= 3:
            if all(max(float(row["accelerate_probability"]), float(row["keep_probability"]), float(row["decelerate_probability"]), float(row["stop_probability"])) > 0.95 for row in recent_m):
                return "motion_action_collapse"
            if all(float(row["entropy"]) < 1e-4 for row in recent_m):
                return "motion_entropy_collapse"
    if rows["bin_support"] and rows["bin_support"][-1].get("edge_saturation_detected") in {True, "True", "true"}:
        return "value_bin_edge_saturation"
    return ""


def build_stage_gate(
    *,
    rows: dict[str, list[dict[str, Any]]],
    extra_rows: list[dict[str, Any]],
    hard: dict[str, int],
    stage_name: str,
    final_local_step: int,
    requested_updates: int,
    stopped_early: bool,
    stop_reason: str,
) -> dict[str, Any]:
    val = [row for row in extra_rows if row["split"] == "validation_seed42"]
    train = [row for row in extra_rows if row["split"] == "train"]
    v0 = val[0]
    vf = val[-1]
    checks = {
        "completed_requested_updates": final_local_step == requested_updates and not stopped_early,
        "validation_raw_mae_stable": float(vf["validation_raw_mae"]) <= float(v0["validation_raw_mae"]) * (1.10 if stage_name == "D6" else 1.20),
        "transformed_ce_not_exploded": float(vf["transformed_ce"]) <= float(v0["transformed_ce"]) * 1.20,
        "bootstrap_ratio_stable": float(vf["bootstrap_contribution_ratio"]) < 0.05,
        "online_slow_distance_stable": float(vf["online_slow_distance"]) < 0.25,
        "tail_raw_contribution_low": float(vf["tail_raw_contribution"]) < 10.0,
        "tactical_no_collapse": tactical_no_collapse(rows),
        "motion_no_collapse": motion_no_collapse(rows),
        "hard_errors_zero": all(value == 0 for value in hard.values()),
    }
    passed = all(checks.values())
    key = "d6_pass" if stage_name == "D6" else "d7_pass"
    return {
        key: passed,
        "checks": checks,
        "updates_requested": requested_updates,
        "updates_completed": final_local_step,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "initial_validation_raw_mae": float(v0["validation_raw_mae"]),
        "final_validation_raw_mae": float(vf["validation_raw_mae"]),
        "initial_transformed_ce": float(v0["transformed_ce"]),
        "final_transformed_ce": float(vf["transformed_ce"]),
        "initial_bootstrap_ratio": float(v0["bootstrap_contribution_ratio"]),
        "final_bootstrap_ratio": float(vf["bootstrap_contribution_ratio"]),
        "initial_online_slow_distance": float(v0["online_slow_distance"]),
        "final_online_slow_distance": float(vf["online_slow_distance"]),
        "final_tail_raw_contribution": float(vf["tail_raw_contribution"]),
        "final_tactical_wait_probability": float(train[-1]["tactical_wait_probability"]),
        "final_tactical_enter_probability": float(train[-1]["tactical_enter_probability"]),
        "final_tactical_entropy": float(train[-1]["tactical_entropy"]),
        "final_motion_accelerate_probability": float(train[-1]["motion_accelerate_probability"]),
        "final_motion_keep_probability": float(train[-1]["motion_keep_probability"]),
        "final_motion_decelerate_probability": float(train[-1]["motion_decelerate_probability"]),
        "final_motion_stop_probability": float(train[-1]["motion_stop_probability"]),
        "final_motion_entropy": float(train[-1]["motion_entropy"]),
        "hard_error_counts": hard,
        "ready_for_d7": bool(stage_name == "D6" and passed),
        "ready_for_M8_preflight": bool(stage_name == "D7" and passed),
    }


def tactical_no_collapse(rows: dict[str, list[dict[str, Any]]]) -> bool:
    tactical = [row for row in rows["tactical"] if row["split"] == "train"]
    if not tactical:
        return False
    last = tactical[-1]
    return max(float(last["wait_probability"]), float(last["enter_probability"])) <= 0.98 and float(last["entropy"]) >= 1e-4


def motion_no_collapse(rows: dict[str, list[dict[str, Any]]]) -> bool:
    motion = [row for row in rows["motion"] if row["split"] == "train"]
    if not motion:
        return False
    last = motion[-1]
    return max(float(last["accelerate_probability"]), float(last["keep_probability"]), float(last["decelerate_probability"]), float(last["stop_probability"])) <= 0.95 and float(last["entropy"]) >= 1e-4


def actor_probability_rows(rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows["tactical"]:
        by_key[(int(row["step"]), row["split"])] = {"step": row["step"], "split": row["split"], "tactical_wait_probability": row["wait_probability"], "tactical_enter_probability": row["enter_probability"], "tactical_entropy": row["entropy"]}
    for row in rows["motion"]:
        item = by_key.setdefault((int(row["step"]), row["split"]), {"step": row["step"], "split": row["split"]})
        item.update({"motion_accelerate_probability": row["accelerate_probability"], "motion_keep_probability": row["keep_probability"], "motion_decelerate_probability": row["decelerate_probability"], "motion_stop_probability": row["stop_probability"], "motion_entropy": row["entropy"]})
    return [by_key[key] for key in sorted(by_key)]


def normalize_gate_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "validation_normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "sumo_access_count",
        "invalid_value_distribution_count",
        "raw_metric_recovery_error_count",
        "wait_motion_gradient_count",
        "safety_denied_motion_gradient_count",
        "illegal_action_count",
        "nan_loss_count",
        "inf_loss_count",
        "gradient_overflow_count",
        "checkpoint_restore_mismatch_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def latest_validation_mae(rows: dict[str, list[dict[str, Any]]]) -> float:
    val = [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"]
    return float(val[-1]["raw_mae"]) if val else math.inf


def correlation(x: Any, y: Any, jnp: Any) -> Any:
    xc = x - x.mean()
    yc = y - y.mean()
    return (xc * yc).mean() / jnp.maximum(x.std() * y.std(), 1e-8)


def optimizer_count_max(state: Any, *, jax: Any, np: Any) -> int:
    values = []
    for leaf in jax.tree.leaves(state):
        arr = np.asarray(jax.device_get(leaf))
        if arr.shape == () and np.issubdtype(arr.dtype, np.integer):
            values.append(int(arr))
    return max(values) if values else 0


def pickle_hash(value: Any) -> str:
    return hashlib.sha256(pickle.dumps(value)).hexdigest()


def tree_content_hash(value: Any, *, jax: Any | None) -> str:
    if jax is not None:
        value = jax.device_get(value)
    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=str):
                digest.update(str(key).encode("utf-8"))
                visit(item[key])
        elif isinstance(item, tuple) and hasattr(item, "_fields"):
            digest.update(type(item).__name__.encode("utf-8"))
            for key in item._fields:
                digest.update(str(key).encode("utf-8"))
                visit(getattr(item, key))
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("utf-8"))
            for child in item:
                visit(child)
        else:
            array = np.asarray(item)
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))

    visit(value)
    return digest.hexdigest()


def write_stage_summary(path: Path, stage_name: str, gate: dict[str, Any], resume_audit: dict[str, Any]) -> None:
    pass_key = "d6_pass" if stage_name == "D6" else "d7_pass"
    lines = [
        f"# M8C-{stage_name} Gate Summary",
        "",
        "## 结论",
        f"- `{pass_key}`: `{gate[pass_key]}`",
        f"- updates completed: `{gate['updates_completed']}` / `{gate['updates_requested']}`",
        f"- stop reason: `{gate['stop_reason']}`",
        f"- validation raw MAE: `{gate['initial_validation_raw_mae']}` -> `{gate['final_validation_raw_mae']}`",
        f"- transformed CE: `{gate['initial_transformed_ce']}` -> `{gate['final_transformed_ce']}`",
        f"- bootstrap ratio: `{gate['initial_bootstrap_ratio']}` -> `{gate['final_bootstrap_ratio']}`",
        f"- online-slow distance: `{gate['initial_online_slow_distance']}` -> `{gate['final_online_slow_distance']}`",
        f"- tail raw contribution: `{gate['final_tail_raw_contribution']}`",
        "",
        "## Actor",
        f"- Tactical WAIT/ENTER: `{gate['final_tactical_wait_probability']}` / `{gate['final_tactical_enter_probability']}`",
        f"- Tactical entropy: `{gate['final_tactical_entropy']}`",
        f"- Motion ACC/KEEP/DEC/STOP: `{gate['final_motion_accelerate_probability']}` / `{gate['final_motion_keep_probability']}` / `{gate['final_motion_decelerate_probability']}` / `{gate['final_motion_stop_probability']}`",
        f"- Motion entropy: `{gate['final_motion_entropy']}`",
        "",
        "## Restore",
        f"- Actor optimizer source: `{resume_audit['actor_optimizer_state_source']}`",
        f"- Actor optimizer count: `{resume_audit['actor_optimizer_count_max']}`",
        f"- Value optimizer count: `{resume_audit['value_optimizer_count_max']}`",
        f"- Support metadata restored: `{resume_audit['support_metadata_matches_expected']}`",
        "",
        "## Hard Errors",
        f"- all zero: `{all(value == 0 for value in gate['hard_error_counts'].values())}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_gate(gate_output_dir: Path, *, d6_manifest: dict[str, Any], d7_manifest: dict[str, Any] | None) -> None:
    d6_pass = bool(d6_manifest["gate"].get("d6_pass"))
    d7_pass = bool(d7_manifest and d7_manifest["gate"].get("d7_pass"))
    roadside_conditioned = bool(
        d6_manifest.get("roadside_latent_conditioned")
        and d7_manifest
        and d7_manifest.get("roadside_latent_conditioned")
    )
    lines = [
        "# M7 Final Stability Gate",
        "",
        f"- D6_PASS: `{d6_pass}`",
        f"- D7_PASS: `{d7_pass}`",
        f"- ready_for_M8_preflight: `{d6_pass and d7_pass and roadside_conditioned}`",
        f"- roadside_latent_conditioned: `{roadside_conditioned}`",
        "",
        "即使 ready_for_M8_preflight=true，本流程也不会自动进入 M8，不会生成正式反事实数据，不会启动 SUMO。",
    ]
    (gate_output_dir / "m7_final_stability_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        gate_output_dir / "overall_gate.json",
        {
            "d6_pass": d6_pass,
            "d7_pass": d7_pass,
            "ready_for_M8_preflight": d6_pass and d7_pass and roadside_conditioned,
            "roadside_latent_conditioned": roadside_conditioned,
            "architecture_blocker": None
            if roadside_conditioned
            else "trained Actor input is Vehicle RSSM latent only (1536-D)",
            "d6_output_dir": d6_manifest["output_dir"],
            "d7_output_dir": None if d7_manifest is None else d7_manifest["output_dir"],
        },
    )
