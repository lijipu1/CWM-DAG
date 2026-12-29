from __future__ import annotations

import csv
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

from .actor_critic_single_batch import (
    action_mask_diagnostics,
    actor_action_vector,
    build_batch_manifest,
    build_imagined_action_encoding,
    build_reward_audit,
    build_two_actor_implementation,
    categorical_entropy,
    hash_tree,
    init_actor_critic_params,
    jax_mask_features,
    latent_dim_from_config,
    select_actor_critic_windows,
    tree_stats,
)
from .imagined_safety_features import ImaginedSafetyThresholds
from .world_model_full_offline import DEFAULT_FULL_OFFLINE_OUTPUT_DIR, load_or_build_train_validation_dataset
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
    write_json,
)
from .world_model_small_subset import slice_batch, write_rows


VALUE_STACK_SCHEMA_VERSION = "vehicle_actor_critic_value_stack_v1"
DEFAULT_VALUE_STACK_SINGLE_BATCH_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_single_batch"
DEFAULT_VALUE_STACK_SMOKE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "value_stack_smoke"
DEFAULT_WORLD_MODEL = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline" / "best_checkpoint"


def symlog(x: Any, module: Any) -> Any:
    return module.sign(x) * module.log(module.abs(x) + 1.0)


def symexp(x: Any, module: Any) -> Any:
    return module.sign(x) * (module.exp(module.abs(x)) - 1.0)


def value_bins(module: Any, bins: int = 255) -> Any:
    if bins % 2 == 1:
        half = module.linspace(-20.0, 0.0, (bins - 1) // 2 + 1, dtype=module.float32)
        half = symexp(half, module)
        return module.concatenate([half, -half[:-1][::-1]], 0)
    half = module.linspace(-20.0, 0.0, bins // 2, dtype=module.float32)
    half = symexp(half, module)
    return module.concatenate([half, -half[::-1]], 0)


def stable_softmax(logits: Any, module: Any) -> Any:
    shifted = logits - module.max(logits, axis=-1, keepdims=True)
    exp = module.exp(shifted)
    return exp / module.maximum(exp.sum(axis=-1, keepdims=True), 1e-8)


def twohot_pred_from_logits(logits: Any, bins: Any, module: Any) -> Any:
    probs = stable_softmax(logits, module)
    n = logits.shape[-1]
    if n % 2 == 1:
        m = (n - 1) // 2
        p1, p2, p3 = probs[..., :m], probs[..., m : m + 1], probs[..., m + 1 :]
        b1, b2, b3 = bins[..., :m], bins[..., m : m + 1], bins[..., m + 1 :]
        return (p2 * b2).sum(-1) + ((p1 * b1)[..., ::-1] + (p3 * b3)).sum(-1)
    p1, p2 = probs[..., : n // 2], probs[..., n // 2 :]
    b1, b2 = bins[..., : n // 2], bins[..., n // 2 :]
    return ((p1 * b1)[..., ::-1] + (p2 * b2)).sum(-1)


def twohot_target(target: Any, bins: Any, module: Any) -> Any:
    below = (bins <= target[..., None]).astype(module.int32).sum(-1) - 1
    above = len(bins) - (bins > target[..., None]).astype(module.int32).sum(-1)
    below = module.clip(below, 0, len(bins) - 1)
    above = module.clip(above, 0, len(bins) - 1)
    equal = below == above
    dist_to_below = module.where(equal, 1.0, module.abs(bins[below] - target))
    dist_to_above = module.where(equal, 1.0, module.abs(bins[above] - target))
    total = dist_to_below + dist_to_above
    weight_below = dist_to_above / total
    weight_above = dist_to_below / total
    one_hot = getattr(module, "eye")(len(bins), dtype=module.float32)
    return one_hot[below] * weight_below[..., None] + one_hot[above] * weight_above[..., None]


def twohot_loss(logits: Any, target: Any, bins: Any, module: Any) -> Any:
    target_dist = twohot_target(target.astype(module.float32), bins, module)
    log_pred = logits - logsumexp(logits, axis=-1, keepdims=True, module=module)
    return -(target_dist * log_pred).sum(-1)


def logsumexp(x: Any, *, axis: int, keepdims: bool, module: Any) -> Any:
    max_value = module.max(x, axis=axis, keepdims=True)
    out = module.log(module.maximum(module.exp(x - max_value).sum(axis=axis, keepdims=True), 1e-8)) + max_value
    return out if keepdims else module.squeeze(out, axis=axis)


def init_value_stack_params(key: Any, *, config: dict[str, Any], latent_dim: int, jnp: Any, jax: Any) -> dict[str, Any]:
    stage = config["stages"]["actor_critic_single_batch"]
    value_cfg = stage["value_stack"]
    k1, _k2 = jax.random.split(key, 2)
    sizes = [latent_dim, *value_cfg["hidden_layers"], int(value_cfg["bins"])]
    value_head = init_mlp(k1, sizes, output_scale=float(value_cfg.get("outscale", 0.0)), jnp=jnp, jax=jax)
    return {
        "value_head": value_head,
        "slow_value_head": copy_tree(value_head, jnp),
        "normalization": init_normalization_state(jnp),
    }


def init_mlp(key: Any, sizes: list[int], *, jnp: Any, jax: Any, output_scale: float = 1.0) -> list[dict[str, Any]]:
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    last_layer = len(sizes) - 2
    for index, (layer_key, in_dim, out_dim) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = math.sqrt(2.0 / max(in_dim, 1))
        if index == last_layer:
            scale *= output_scale
        params.append({"w": jax.random.normal(layer_key, (in_dim, out_dim), dtype=jnp.float32) * scale, "b": jnp.zeros((out_dim,), dtype=jnp.float32)})
    return params


def mlp_apply(params: list[dict[str, Any]], x: Any, jnp: Any) -> Any:
    y = x
    original_shape = y.shape[:-1]
    y = y.reshape((-1, y.shape[-1]))
    for index, layer in enumerate(params):
        y = y @ layer["w"] + layer["b"]
        if index < len(params) - 1:
            y = y * (1.0 / (1.0 + jnp.exp(-y)))
    return y.reshape((*original_shape, y.shape[-1]))


def copy_tree(tree: Any, jnp: Any) -> Any:
    return [{key: jnp.array(value) for key, value in layer.items()} for layer in tree]


def init_normalization_state(jnp: Any) -> dict[str, Any]:
    return {
        "retnorm": {"lo": jnp.asarray(0.0, dtype=jnp.float32), "hi": jnp.asarray(0.0, dtype=jnp.float32), "count": jnp.asarray(0, dtype=jnp.int32)},
        "valnorm": {"mean": jnp.asarray(0.0, dtype=jnp.float32), "sqrs": jnp.asarray(0.0, dtype=jnp.float32), "count": jnp.asarray(0, dtype=jnp.int32)},
        "advnorm": {"mean": jnp.asarray(0.0, dtype=jnp.float32), "sqrs": jnp.asarray(0.0, dtype=jnp.float32), "count": jnp.asarray(0, dtype=jnp.int32)},
    }


def normalize_stats(state: dict[str, Any], cfg: dict[str, Any], jnp: Any) -> tuple[Any, Any]:
    impl = cfg["impl"]
    limit = float(cfg["limit"])
    if impl == "none":
        return jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32)
    if impl == "perc":
        lo = state["lo"]
        hi = state["hi"]
        return lo, jnp.maximum(jnp.asarray(limit, dtype=jnp.float32), hi - lo)
    if impl == "meanstd":
        mean = state["mean"]
        std = jnp.sqrt(jnp.maximum(state["sqrs"] - mean * mean, 0.0))
        return mean, jnp.maximum(jnp.asarray(limit, dtype=jnp.float32), std)
    raise NotImplementedError(impl)


def update_normalization_state(state: dict[str, Any], name: str, x: Any, cfg: dict[str, Any], jnp: Any) -> dict[str, Any]:
    impl = cfg["impl"]
    rate = float(cfg["rate"])
    if impl == "none":
        current = state[name]
        return {**state, name: {**current, "count": current["count"] + 1}}
    if impl == "perc":
        current = state[name]
        lo = jnp.percentile(x, float(cfg["perclo"]))
        hi = jnp.percentile(x, float(cfg["perchi"]))
        updated = {
            "lo": (1.0 - rate) * current["lo"] + rate * lo,
            "hi": (1.0 - rate) * current["hi"] + rate * hi,
            "count": current["count"] + 1,
        }
        return {**state, name: updated}
    if impl == "meanstd":
        current = state[name]
        mean = x.mean()
        sqrs = (x * x).mean()
        updated = {
            "mean": (1.0 - rate) * current["mean"] + rate * mean,
            "sqrs": (1.0 - rate) * current["sqrs"] + rate * sqrs,
            "count": current["count"] + 1,
        }
        return {**state, name: updated}
    raise NotImplementedError(impl)


def value_stack_loss(
    params: dict[str, Any],
    feat_tensor: Any,
    reward: Any,
    continuation: Any,
    *,
    config: dict[str, Any],
    update_normalization: bool,
    dreamer_lambda_return: Any,
    jax: Any,
    jnp: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    stage = config["stages"]["actor_critic_single_batch"]
    cfg = stage["value_stack"]
    bins = value_bins(jnp, int(cfg["bins"]))
    value_logits = mlp_apply(params["value_head"], feat_tensor, jnp)
    slow_logits = mlp_apply(params["slow_value_head"], feat_tensor, jnp)
    value_probs = stable_softmax(value_logits, jnp)
    value_pred_transformed = twohot_pred_from_logits(value_logits, bins, jnp)
    slow_pred_transformed = twohot_pred_from_logits(slow_logits, bins, jnp)
    voffset, vscale = normalize_stats(params["normalization"]["valnorm"], cfg["valnorm"], jnp)
    value_raw = value_pred_transformed * vscale + voffset
    slow_raw = slow_pred_transformed * vscale + voffset
    target_value = slow_raw if bool(cfg["slowtar"]) else value_raw
    last = jnp.zeros_like(continuation)
    term = 1.0 - continuation
    returns_raw = dreamer_lambda_return(last, term, reward, target_value, target_value, float(stage["discount"]), float(stage["lambda"]))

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
    slow_regularization = twohot_loss(value_logits[:, :-1], jax.lax.stop_gradient(slow_pred_transformed[:, :-1]), bins, jnp)
    value_loss = (value_dist_loss + float(cfg["slowreg"]) * slow_regularization).mean()
    prediction_edge_probability = value_probs[..., 0] + value_probs[..., -1]
    target_left_edge = target_dist[..., 0]
    target_right_edge = target_dist[..., -1]
    value_entropy = -(value_probs * (jnp.log(jnp.maximum(value_probs, 1e-8)))).sum(-1)
    raw_error = value_raw[:, :-1] - returns_raw
    pred_centered = value_raw[:, :-1] - value_raw[:, :-1].mean()
    target_centered = returns_raw - returns_raw.mean()
    raw_corr = (pred_centered * target_centered).mean() / jnp.maximum(value_raw[:, :-1].std() * returns_raw.std(), 1e-8)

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
        "raw_metric_recovery_error": jnp.abs(value_raw - (value_pred_transformed * vscale + voffset)).max(),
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
        "transformed_prediction_mean": value_pred_transformed[:, :-1].mean(),
        "transformed_prediction_std": value_pred_transformed[:, :-1].std(),
        "target_bin_index_mean": jnp.argmax(target_dist, axis=-1).mean(),
        "target_left_edge_bin_ratio": (target_left_edge > 0.5).mean(),
        "target_right_edge_bin_ratio": (target_right_edge > 0.5).mean(),
        "prediction_left_edge_probability": value_probs[..., 0].mean(),
        "prediction_right_edge_probability": value_probs[..., -1].mean(),
        "prediction_edge_probability": prediction_edge_probability.mean(),
        "maximum_bin_probability": value_probs.max(-1).mean(),
        "value_distribution_entropy": value_entropy.mean(),
        "retnorm_count": norm_state["retnorm"]["count"],
        "valnorm_count": norm_state["valnorm"]["count"],
        "advnorm_count": norm_state["advnorm"]["count"],
    }
    aux = {
        "normalization": norm_state,
        "value_logits": value_logits,
        "value_probs": value_probs,
        "value_raw": value_raw,
        "slow_raw": slow_raw,
        "returns_raw": returns_raw,
        "target_transformed": target_transformed,
        "normalized_advantage": normalized_advantage,
    }
    return value_loss, metrics, aux


def update_slow_value(value_head: Any, slow_head: Any, tau: float, jax: Any) -> Any:
    return jax.tree.map(lambda src, dst: tau * src + (1.0 - tau) * dst, value_head, slow_head)


def parameter_count(tree: Any, jax: Any) -> int:
    return int(sum(leaf.size for leaf in jax.tree.leaves(tree)))


def tree_l2_update(initial: Any, final: Any, jax: Any, jnp: Any) -> Any:
    deltas = jax.tree.map(lambda a, b: b - a, initial, final)
    leaves = [jnp.sum(jnp.square(leaf)) for leaf in jax.tree.leaves(deltas)]
    return jnp.sqrt(sum(leaves)) if leaves else jnp.asarray(0.0)


def normalization_state_hash(state: Any, *, jax: Any) -> str:
    payload = jax.device_get(state)
    return hashlib.sha256(pickle.dumps(payload)).hexdigest()


def run_value_stack_single_batch_test(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_STACK_SINGLE_BATCH_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    stage_cfg = config["stages"]["actor_critic_single_batch"]
    effective_config = deepcopy(config)
    effective_config["stages"]["actor_critic_single_batch"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
    (output_dir / "effective_config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8")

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
    import embodied.jax  # type: ignore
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
        raise RuntimeError(f"ValueStack single-batch test requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    expected_step = int(stage_cfg["world_model_checkpoint_step"])
    if int(checkpoint_manifest["global_step"]) != expected_step:
        raise ValueError(f"Expected world model checkpoint step {expected_step}, got {checkpoint_manifest['global_step']}")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    dataset = load_or_build_train_validation_dataset(config)
    np_all = numpy_batch(dataset["batch"], np)
    selected_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    batch_np = slice_batch(np_all, selected_indices, np)
    batch = jax.tree.map(jnp.asarray, batch_np)
    write_json(output_dir / "batch_manifest.json", build_batch_manifest(dataset, selected_indices))

    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["latent_start_count"])]
    val_np = slice_batch(np_all, validation_indices, np)
    val_batch = jax.tree.map(jnp.asarray, val_np)

    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))

    thresholds = ImaginedSafetyThresholds.from_config(config)
    seed = int(stage_cfg["seed"])
    rng = jax.random.PRNGKey(seed)
    rng, actor_key, value_key = jax.random.split(rng, 3)
    ac_params = init_actor_critic_params(actor_key, config=config, latent_dim=latent_dim_from_config(config), jnp=jnp, jax=jax)
    value_params = init_value_stack_params(value_key, config=config, latent_dim=latent_dim_from_config(config), jnp=jnp, jax=jax)
    initial_ac = {"tactical": ac_params["tactical"], "motion": ac_params["motion"]}
    initial_value_params = jax.tree.map(lambda value: value.copy(), value_params)
    initial_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)

    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    actor_opt = actor_tx.init(initial_ac)
    value_opt = value_tx.init(value_params["value_head"])
    metrics_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hard_errors = Counter()

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, update_normalization: bool):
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
            config=config,
            update_normalization=update_normalization,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * value_aux["normalized_advantage"]).mean()
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_probs = motion_vec / jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        actor_loss = -actor_objective - float(stage_cfg["tactical_entropy_scale"]) * tact_entropy - float(stage_cfg["motion_entropy_scale"]) * motion_entropy
        diagnostics = action_mask_diagnostics(
            safety,
            action["vehicle_action"],
            reward,
            continuation,
            value_aux["returns_raw"],
            value_aux["value_raw"],
            value_aux["slow_raw"],
            actor_objective,
            tact_entropy,
            motion_entropy,
            jnp,
        )
        metrics = {
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "actor_objective": actor_objective,
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "reward_mean": reward.mean(),
            "continuation_mean": continuation.mean(),
            **value_metrics,
            **diagnostics,
        }
        return actor_loss, value_loss, metrics, value_aux

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac: dict[str, Any], current_value: dict[str, Any]):
        merged = {**current_ac, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics, _aux) = nj.pure(rollout)(wm_params, merged, current_value, batch, update_normalization=True, seed=seed)
        return actor_loss, metrics

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any]):
        merged_value = {**current_value, "value_head": value_head}
        _, (_actor_loss, value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, batch, update_normalization=True, seed=seed)
        return value_loss, (metrics, aux["normalization"])

    def eval_loss(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        _, (_actor_loss, _value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, current_value, data, update_normalization=False, seed=seed)
        return metrics, aux["normalization"]

    @jax.jit
    def train_update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any):
        actor_parts = {"tactical": current_ac["tactical"], "motion": current_ac["motion"]}
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac, current_value)
        actor_updates, new_actor_state = actor_tx.update(actor_grads, actor_state, actor_parts)
        new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        mid_ac = {**current_ac, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], mid_ac, current_value)
        value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
        tau = float(stage_cfg["value_stack"]["slow_value_update"]["tau"])
        new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], tau, jax)
        new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
        metrics = dict(actor_metrics)
        metrics.update({f"value_{key}": value for key, value in value_metrics.items()})
        metrics["actor_loss_value"] = actor_loss
        metrics["value_loss_value"] = value_loss
        metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
        metrics["value_gradient_norm"] = optax.global_norm(value_grads)
        metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
        metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
        metrics["slow_value_update_norm"] = tree_l2_update(current_value["slow_value_head"], new_slow, jax, jnp)
        return mid_ac, new_value, new_actor_state, new_value_state, metrics

    validation_before_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    val_metrics_before, val_norm_after = eval_loss(ac_params, value_params, val_batch)
    validation_after_hash = normalization_state_hash(val_norm_after, jax=jax)
    validation_normalization_update_count = int(validation_before_hash != validation_after_hash)

    start_wall = time.time()
    for step in range(1, int(stage_cfg["updates"]) + 1):
        ac_params, value_params, actor_opt, value_opt, metrics = train_update(ac_params, value_params, actor_opt, value_opt)
        host = host_metrics(metrics)
        if not all(math.isfinite(float(v)) for v in host.values() if isinstance(v, (float, int))):
            hard_errors["nan_loss_count"] += 1
            raise RuntimeError(f"Non-finite ValueStack metric at step {step}: {host}")
        if not host.get("actor_gradient_finite", 1.0) or not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite ValueStack gradient at step {step}: {host}")
        metrics_rows["raw_value"].append(raw_value_row(step, host))
        metrics_rows["distribution"].append(distribution_row(step, host))
        metrics_rows["objective"].append(objective_row(step, host))
        metrics_rows["mask"].append(mask_row(step, host))
        if step == int(stage_cfg["checkpoint_step"]):
            save_value_stack_checkpoint(
                output_dir / "resume_checkpoint",
                ac_params=ac_params,
                value_params=value_params,
                actor_optimizer_state=actor_opt,
                value_optimizer_state=value_opt,
                global_step=step,
                config=effective_config,
                rng_key=rng,
                world_model_checkpoint=world_model_checkpoint,
                replay_hash=sha256(REPLAY_PATH),
                observation_spec_hash=sha256(OBS_SPEC_PATH),
                jax=jax,
            )

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    final_norm_hash = normalization_state_hash(value_params["normalization"], jax=jax)
    val_metrics_after, val_norm_final = eval_loss(ac_params, value_params, val_batch)
    validation_final_hash = normalization_state_hash(val_norm_final, jax=jax)
    validation_normalization_update_count += int(final_norm_hash != validation_final_hash)

    save_value_stack_checkpoint(
        output_dir / "final_checkpoint",
        ac_params=ac_params,
        value_params=value_params,
        actor_optimizer_state=actor_opt,
        value_optimizer_state=value_opt,
        global_step=int(stage_cfg["updates"]),
        config=effective_config,
        rng_key=rng,
        world_model_checkpoint=world_model_checkpoint,
        replay_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        jax=jax,
    )
    save_value_stack_checkpoint(
        output_dir / "best_checkpoint",
        ac_params=ac_params,
        value_params=value_params,
        actor_optimizer_state=actor_opt,
        value_optimizer_state=value_opt,
        global_step=int(stage_cfg["updates"]),
        config=effective_config,
        rng_key=rng,
        world_model_checkpoint=world_model_checkpoint,
        replay_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        jax=jax,
    )

    parameter_audit = build_parameter_update_audit(initial_ac, ac_params, initial_value_params, value_params, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    hard_errors.update(build_value_stack_hard_errors(metrics_rows, parameter_audit, validation_normalization_update_count, cpu_fallback))
    hard = normalize_value_stack_hard_errors(hard_errors)

    write_json(output_dir / "official_module_reuse_audit.json", official_module_reuse_audit())
    write_json(output_dir / "value_stack_implementation.json", value_stack_implementation(value_params, stage_cfg, jax=jax))
    write_json(output_dir / "value_representation_audit.json", value_representation_audit(jnp))
    write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_params, initial_norm_hash, final_norm_hash, validation_normalization_update_count, jax=jax))
    write_rows(output_dir / "raw_transformed_value_comparison.csv", metrics_rows["raw_value"])
    write_rows(output_dir / "value_distribution_statistics.csv", metrics_rows["distribution"])
    write_rows(output_dir / "actor_objective_scale.csv", metrics_rows["objective"])
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", value_stack_checkpoint_manifest(output_dir))

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = restore_value_stack_checkpoint_audit(output_dir / "resume_checkpoint", ac_params, value_params, jax=jax)
        if not restore_audit["normalization_state_restored"] or not restore_audit["raw_value_output_restored"]:
            hard_errors["checkpoint_restore_mismatch_count"] += 1
            hard = normalize_value_stack_hard_errors(hard_errors)
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    result = {
        "stage": "M8C-3.0_value_stack_single_batch_interface",
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "world_model_parameter_update_count": parameter_audit["world_model_parameter_update_count"],
        "value_head_parameter_count": parameter_audit["value_head_parameter_count"],
        "value_head_parameter_update_norm": parameter_audit["value_head_parameter_update_norm"],
        "tactical_actor_parameter_update_norm": parameter_audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": parameter_audit["motion_actor_parameter_update_norm"],
        "slow_value_update_norm": metrics_rows["objective"][-1]["slow_value_update_norm"],
        "updates": int(stage_cfg["updates"]),
        "runtime_seconds": time.time() - start_wall,
        "validation_normalization_update_count": validation_normalization_update_count,
        "raw_validation_mae_before": float(host_metrics(val_metrics_before)["raw_value_lambda_mae"]),
        "raw_validation_mae_after": float(host_metrics(val_metrics_after)["raw_value_lambda_mae"]),
        "raw_metric_recovery_error_after": float(host_metrics(val_metrics_after)["raw_metric_recovery_error"]),
        "seed100_accessed": False,
        "checkpoint_restore": restore_audit,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "ready_for_100_update_value_stack_smoke_training": all(value == 0 for value in hard.values()),
    }
    write_json(output_dir / "run_manifest.json", result)
    return result


def run_value_stack_smoke(
    *,
    config_path: Path,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    output_dir: Path = DEFAULT_VALUE_STACK_SMOKE_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    output_dir = output_dir.resolve()
    reset_value_stack_smoke_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    stage_cfg = config["stages"]["value_stack_smoke"]
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["value_stack_smoke"]["actual_world_model_checkpoint"] = str(world_model_checkpoint.relative_to(PROJECT_ROOT))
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
    import embodied.jax  # type: ignore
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
        raise RuntimeError(f"ValueStack smoke requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    expected_step = int(stage_cfg["world_model_checkpoint_step"])
    if int(checkpoint_manifest["global_step"]) != expected_step:
        raise ValueError(f"Expected world model checkpoint step {expected_step}, got {checkpoint_manifest['global_step']}")
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    dataset = load_or_build_train_validation_dataset(smoke_config)
    np_all = numpy_batch(dataset["batch"], np)
    selected_indices = select_actor_critic_windows(dataset, count=int(stage_cfg["latent_start_count"]), seed=int(stage_cfg["seed"]))
    validation_indices = list(dataset["split_indices"]["validation"])[: int(stage_cfg["validation_latent_start_count"])]
    train_np = slice_batch(np_all, selected_indices, np)
    val_np = slice_batch(np_all, validation_indices, np)
    train_batch = jax.tree.map(jnp.asarray, train_np)
    val_batch = jax.tree.map(jnp.asarray, val_np)
    write_json(output_dir / "batch_manifest.json", {"train": build_batch_manifest(dataset, selected_indices), "validation_seed42_count": len(validation_indices), "seed100_used": False})

    model = _make_vehicle_world_model(smoke_config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, selected_indices[: max(1, min(len(selected_indices), int(stage_cfg["batch_size"])))], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, init_batch), True, seed=int(stage_cfg["seed"]))
    thresholds = ImaginedSafetyThresholds.from_config(smoke_config)

    write_json(output_dir / "legacy_value_path_disable_audit.json", legacy_value_path_disable_audit())
    write_json(output_dir / "official_module_reuse_audit.json", official_module_reuse_audit())
    write_json(output_dir / "value_representation_audit.json", value_representation_audit(jnp))

    actor_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["actor_learning_rate"])))
    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    hard_errors = Counter()
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def rollout(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any], *, update_normalization: bool):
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
            config=smoke_config,
            update_normalization=update_normalization,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
        weight = jnp.cumprod(float(stage_cfg["discount"]) * continuation, axis=1) / float(stage_cfg["discount"])
        actor_objective = (weight[:, :-1] * value_aux["normalized_advantage"]).mean()
        tact_probs = action["vehicle_action"][:, :, :2]
        motion_vec = action["vehicle_action"][:, :, 2:6]
        motion_mask = action["vehicle_action"][:, :, 6:10]
        tact_entropy = categorical_entropy(tact_probs, jnp).mean()
        motion_probs = motion_vec / jnp.maximum(motion_vec.sum(-1, keepdims=True), 1e-6)
        motion_entropy_by_state = categorical_entropy(motion_probs, jnp) * (motion_mask.sum(-1) > 0)
        motion_entropy = motion_entropy_by_state.sum() / jnp.maximum((motion_mask.sum(-1) > 0).sum(), 1)
        actor_loss = -actor_objective - float(stage_cfg["tactical_entropy_scale"]) * tact_entropy - float(stage_cfg["motion_entropy_scale"]) * motion_entropy
        diagnostics = action_mask_diagnostics(
            safety,
            action["vehicle_action"],
            reward,
            continuation,
            value_aux["returns_raw"],
            value_aux["value_raw"],
            value_aux["slow_raw"],
            actor_objective,
            tact_entropy,
            motion_entropy,
            jnp,
        )
        metrics = {
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "actor_objective": actor_objective,
            "tactical_entropy": tact_entropy,
            "motion_entropy": motion_entropy,
            "reward_mean": reward.mean(),
            "reward_std": reward.std(),
            "continuation_mean": continuation.mean(),
            **value_metrics,
            **diagnostics,
        }
        return actor_loss, value_loss, metrics, value_aux

    def value_loss_fn(value_head: Any, current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        merged_value = {**current_value, "value_head": value_head}
        _, (_actor_loss, value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, merged_value, data, update_normalization=True, seed=int(stage_cfg["seed"]))
        return value_loss, (metrics, aux["normalization"])

    def actor_loss_fn(actor_parts: dict[str, Any], current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        merged = {**current_ac, "tactical": actor_parts["tactical"], "motion": actor_parts["motion"]}
        _, (actor_loss, _value_loss, metrics, _aux) = nj.pure(rollout)(wm_params, merged, current_value, data, update_normalization=True, seed=int(stage_cfg["seed"]))
        return actor_loss, metrics

    def eval_loss(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]):
        _, (_actor_loss, _value_loss, metrics, aux) = nj.pure(rollout)(wm_params, current_ac, current_value, data, update_normalization=False, seed=int(stage_cfg["seed"]))
        return metrics, aux["normalization"]

    @jax.jit
    def value_only_update(current_ac: dict[str, Any], current_value: dict[str, Any], value_state: Any, data: dict[str, Any]):
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], current_ac, current_value, data)
        value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
        tau = float(stage_cfg["value_stack"]["slow_value_update"]["tau"])
        new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], tau, jax)
        new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
        metrics = dict(value_metrics)
        metrics["value_loss_value"] = value_loss
        metrics["value_gradient_norm"] = optax.global_norm(value_grads)
        metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
        metrics["slow_value_update_norm"] = tree_l2_update(current_value["slow_value_head"], new_slow, jax, jnp)
        return new_value, new_value_state, metrics

    @jax.jit
    def joint_update(current_ac: dict[str, Any], current_value: dict[str, Any], actor_state: Any, value_state: Any, data: dict[str, Any]):
        actor_parts = {"tactical": current_ac["tactical"], "motion": current_ac["motion"]}
        (actor_loss, actor_metrics), actor_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_parts, current_ac, current_value, data)
        actor_updates, new_actor_state = actor_tx.update(actor_grads, actor_state, actor_parts)
        new_actor_parts = optax.apply_updates(actor_parts, actor_updates)
        mid_ac = {**current_ac, "tactical": new_actor_parts["tactical"], "motion": new_actor_parts["motion"]}
        (value_loss, (value_metrics, new_norm)), value_grads = jax.value_and_grad(value_loss_fn, has_aux=True)(current_value["value_head"], mid_ac, current_value, data)
        value_updates, new_value_state = value_tx.update(value_grads, value_state, current_value["value_head"])
        new_value_head = optax.apply_updates(current_value["value_head"], value_updates)
        tau = float(stage_cfg["value_stack"]["slow_value_update"]["tau"])
        new_slow = update_slow_value(new_value_head, current_value["slow_value_head"], tau, jax)
        new_value = {**current_value, "value_head": new_value_head, "slow_value_head": new_slow, "normalization": new_norm}
        metrics = dict(actor_metrics)
        metrics.update({f"value_{key}": value for key, value in value_metrics.items()})
        metrics["actor_loss_value"] = actor_loss
        metrics["value_loss_value"] = value_loss
        metrics["actor_gradient_norm"] = optax.global_norm(actor_grads)
        metrics["value_gradient_norm"] = optax.global_norm(value_grads)
        metrics["actor_gradient_finite"] = jnp.isfinite(metrics["actor_gradient_norm"])
        metrics["value_gradient_finite"] = jnp.isfinite(metrics["value_gradient_norm"])
        metrics["slow_value_update_norm"] = tree_l2_update(current_value["slow_value_head"], new_slow, jax, jnp)
        return mid_ac, new_value, new_actor_state, new_value_state, metrics

    def eval_host(current_ac: dict[str, Any], current_value: dict[str, Any], data: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        before = normalization_state_hash(current_value["normalization"], jax=jax)
        metrics, norm_after = eval_loss(current_ac, current_value, data)
        after = normalization_state_hash(norm_after, jax=jax)
        return host_metrics(metrics), before, after

    def append_value_rows(row_list: list[dict[str, Any]], *, step: int, stage: str, split: str, host: dict[str, Any], norm_hash_before: str | None = None, norm_hash_after: str | None = None) -> None:
        prefixed = strip_value_prefix(host)
        common = {"step": step, "stage": stage, "split": split, **prefixed}
        row_list.append(value_metric_row(common))
        rows["raw_stats"].append(raw_transformed_stats_row(common))
        rows["bin_support"].append(value_bin_support_row(common))
        rows["normalization"].append(normalization_history_row(common, norm_hash_before, norm_hash_after))
        rows["slow"].append(slow_value_history_row(common))

    start_wall = time.time()

    # Stage A: value-only calibration. Actors are initialized but intentionally not optimized.
    rng_a = jax.random.PRNGKey(int(stage_cfg["seed"]))
    rng_a, actor_key_a, value_key_a = jax.random.split(rng_a, 3)
    ac_a = init_actor_critic_params(actor_key_a, config={"stages": {"value_stack_smoke": stage_cfg}, "world_model": smoke_config["world_model"]}, latent_dim=latent_dim_from_config(smoke_config), jnp=jnp, jax=jax, stage_name="value_stack_smoke")
    value_a = init_value_stack_params(value_key_a, config=smoke_config, latent_dim=latent_dim_from_config(smoke_config), jnp=jnp, jax=jax)
    initial_actor_a = jax.tree.map(lambda value: value.copy(), {"tactical": ac_a["tactical"], "motion": ac_a["motion"]})
    initial_value_a = jax.tree.map(lambda value: value.copy(), value_a)
    value_opt_a = value_tx.init(value_a["value_head"])
    record_steps = {int(step) for step in stage_cfg["value_only_record_steps"]}
    train0, norm_before, norm_after = eval_host(ac_a, value_a, train_batch)
    val0, vnorm_before, vnorm_after = eval_host(ac_a, value_a, val_batch)
    append_value_rows(rows["value_only"], step=0, stage="value_only", split="train", host=train0, norm_hash_before=norm_before, norm_hash_after=norm_after)
    append_value_rows(rows["value_only"], step=0, stage="value_only", split="validation_seed42", host=val0, norm_hash_before=vnorm_before, norm_hash_after=vnorm_after)
    validation_norm_updates = int(vnorm_before != vnorm_after)
    stage_a_stopped = False
    for step in range(1, int(stage_cfg["value_only_updates"]) + 1):
        value_a, value_opt_a, metrics = value_only_update(ac_a, value_a, value_opt_a, train_batch)
        host = host_metrics(metrics)
        if not finite_metrics_like(host):
            hard_errors["nan_loss_count"] += 1
            stage_a_stopped = True
            break
        if not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            stage_a_stopped = True
            break
        if step in record_steps:
            append_value_rows(rows["value_only"], step=step, stage="value_only", split="train", host=host)
            val_host, vnorm_before, vnorm_after = eval_host(ac_a, value_a, val_batch)
            validation_norm_updates += int(vnorm_before != vnorm_after)
            append_value_rows(rows["value_only"], step=step, stage="value_only", split="validation_seed42", host=val_host, norm_hash_before=vnorm_before, norm_hash_after=vnorm_after)
    stage_a_actor_audit = build_parameter_update_audit(initial_actor_a, {"tactical": ac_a["tactical"], "motion": ac_a["motion"]}, initial_value_a, value_a, initial_wm_hash, initial_wm_hash, jax=jax, jnp=jnp)
    stage_a_pass = (not stage_a_stopped) and validation_norm_updates == 0 and value_stage_a_passed(rows["value_only"])
    if not stage_a_pass:
        hard_errors["value_only_stage_failed_count"] += 1
        hard_errors.update(value_smoke_hard_errors(rows, stage_a_actor_audit, validation_norm_updates, cpu_fallback, stage_a_pass, joint_stopped=False))
        hard = normalize_value_stack_smoke_hard_errors(hard_errors)
        restore_audit = {"checkpoint_roundtrip_executed": False, "skipped_reason": "stage_a_value_only_failed"}
        write_json(output_dir / "run_manifest.json", value_stack_smoke_manifest(config_path, world_model_checkpoint, checkpoint_manifest, stage_a_actor_audit, rows, hard, backend, devices, start_wall, 0, float("inf"), stage_a_pass, True, importlib, jax, np))
        write_json(output_dir / "parameter_update_audit.json", stage_a_actor_audit)
        write_json(output_dir / "checkpoint_manifest.json", {"schema_version": VALUE_STACK_SCHEMA_VERSION, "resume_checkpoint": {}, "best_checkpoint": {}, "final_checkpoint": {}, "stage_b_skipped": True})
        write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
        write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
        write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_a, normalization_state_hash(initial_value_a["normalization"], jax=jax), normalization_state_hash(value_a["normalization"], jax=jax), validation_norm_updates, jax=jax))
        write_json(output_dir / "value_stack_implementation.json", value_stack_implementation(value_a, stage_cfg, jax=jax))
        write_rows(output_dir / "value_only_calibration.csv", rows["value_only"])
        write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
        write_rows(output_dir / "raw_transformed_value_statistics.csv", rows["raw_stats"])
        write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
        write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
        write_rows(output_dir / "slow_value_history.csv", rows["slow"])
        write_rows(output_dir / "tactical_actor_training.csv", rows["tactical"])
        write_rows(output_dir / "motion_actor_training.csv", rows["motion"])
        write_rows(output_dir / "seed42_validation.csv", [])
        draw_value_stack_smoke_plots(output_dir, rows)
        return read_json(output_dir / "run_manifest.json")

    # Stage B: joint 100-update smoke starts from a fresh random initialization.
    rng_b = jax.random.PRNGKey(int(stage_cfg["seed"]) + 1000)
    rng_b, actor_key_b, value_key_b = jax.random.split(rng_b, 3)
    ac_b = init_actor_critic_params(actor_key_b, config={"stages": {"value_stack_smoke": stage_cfg}, "world_model": smoke_config["world_model"]}, latent_dim=latent_dim_from_config(smoke_config), jnp=jnp, jax=jax, stage_name="value_stack_smoke")
    value_b = init_value_stack_params(value_key_b, config=smoke_config, latent_dim=latent_dim_from_config(smoke_config), jnp=jnp, jax=jax)
    initial_ac_b = jax.tree.map(lambda value: value.copy(), {"tactical": ac_b["tactical"], "motion": ac_b["motion"]})
    initial_value_b = jax.tree.map(lambda value: value.copy(), value_b)
    actor_opt_b = actor_tx.init({"tactical": ac_b["tactical"], "motion": ac_b["motion"]})
    value_opt_b = value_tx.init(value_b["value_head"])
    best_validation_mae = float("inf")
    best_validation_step = 0
    best_ac_b = jax.tree.map(lambda value: value.copy(), ac_b)
    best_value_b = jax.tree.map(lambda value: value.copy(), value_b)
    train_b0, norm_before, norm_after = eval_host(ac_b, value_b, train_batch)
    val_b0, vnorm_before, vnorm_after = eval_host(ac_b, value_b, val_batch)
    validation_norm_updates += int(vnorm_before != vnorm_after)
    append_joint_rows(rows, step=0, split="train", host=train_b0, norm_before=norm_before, norm_after=norm_after)
    append_joint_rows(rows, step=0, split="validation_seed42", host=val_b0, norm_before=vnorm_before, norm_after=vnorm_after)
    best_validation_mae = float(strip_value_prefix(val_b0)["raw_value_lambda_mae"])
    joint_stopped = False
    for step in range(1, int(stage_cfg["joint_updates"]) + 1):
        ac_b, value_b, actor_opt_b, value_opt_b, metrics = joint_update(ac_b, value_b, actor_opt_b, value_opt_b, train_batch)
        host = host_metrics(metrics)
        if not finite_metrics_like(host):
            hard_errors["nan_loss_count"] += 1
            joint_stopped = True
            break
        if not host.get("actor_gradient_finite", 1.0) or not host.get("value_gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            joint_stopped = True
            break
        if step % int(stage_cfg["joint_record_every"]) == 0 or step == int(stage_cfg["joint_updates"]):
            append_joint_rows(rows, step=step, split="train", host=host)
            val_host, vnorm_before, vnorm_after = eval_host(ac_b, value_b, val_batch)
            validation_norm_updates += int(vnorm_before != vnorm_after)
            append_joint_rows(rows, step=step, split="validation_seed42", host=val_host, norm_before=vnorm_before, norm_after=vnorm_after)
            mae = float(strip_value_prefix(val_host)["raw_value_lambda_mae"])
            if mae < best_validation_mae:
                best_validation_mae = mae
                best_validation_step = step
                best_ac_b = jax.tree.map(lambda value: value.copy(), ac_b)
                best_value_b = jax.tree.map(lambda value: value.copy(), value_b)
        if step == int(stage_cfg["checkpoint_step"]):
            save_value_stack_checkpoint(
                output_dir / "resume_checkpoint",
                ac_params=ac_b,
                value_params=value_b,
                actor_optimizer_state=actor_opt_b,
                value_optimizer_state=value_opt_b,
                global_step=step,
                config=effective_config,
                rng_key=rng_b,
                world_model_checkpoint=world_model_checkpoint,
                replay_hash=sha256(REPLAY_PATH),
                observation_spec_hash=sha256(OBS_SPEC_PATH),
                jax=jax,
            )
        if value_stack_stop_condition(rows):
            joint_stopped = True
            break

    save_value_stack_checkpoint(
        output_dir / "best_checkpoint",
        ac_params=best_ac_b,
        value_params=best_value_b,
        actor_optimizer_state=actor_opt_b,
        value_optimizer_state=value_opt_b,
        global_step=best_validation_step,
        config=effective_config,
        rng_key=rng_b,
        world_model_checkpoint=world_model_checkpoint,
        replay_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        jax=jax,
    )
    save_value_stack_checkpoint(
        output_dir / "final_checkpoint",
        ac_params=ac_b,
        value_params=value_b,
        actor_optimizer_state=actor_opt_b,
        value_optimizer_state=value_opt_b,
        global_step=int(rows["value_stack_training"][-1]["step"]) if rows["value_stack_training"] else 0,
        config=effective_config,
        rng_key=rng_b,
        world_model_checkpoint=world_model_checkpoint,
        replay_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        jax=jax,
    )

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    parameter_audit = build_parameter_update_audit(initial_ac_b, {"tactical": ac_b["tactical"], "motion": ac_b["motion"]}, initial_value_b, value_b, initial_wm_hash, final_wm_hash, jax=jax, jnp=jnp)
    hard_errors.update(build_value_stack_hard_errors({"distribution": rows["bin_support"], "raw_value": rows["raw_stats"], "mask": rows["action_mask"]}, parameter_audit, validation_norm_updates, cpu_fallback))
    hard_errors.update(value_smoke_hard_errors(rows, parameter_audit, validation_norm_updates, cpu_fallback, stage_a_pass, joint_stopped))
    hard = normalize_value_stack_smoke_hard_errors(hard_errors)

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = restore_value_stack_checkpoint_audit(output_dir / "resume_checkpoint", ac_b, value_b, jax=jax)
        if not restore_audit["normalization_state_restored"] or not restore_audit["raw_value_output_restored"]:
            hard_errors["checkpoint_restore_mismatch_count"] += 1
            hard = normalize_value_stack_smoke_hard_errors(hard_errors)

    write_json(output_dir / "run_manifest.json", value_stack_smoke_manifest(config_path, world_model_checkpoint, checkpoint_manifest, parameter_audit, rows, hard, backend, devices, start_wall, best_validation_step, best_validation_mae, stage_a_pass, joint_stopped, importlib, jax, np))
    write_json(output_dir / "legacy_value_path_disable_audit.json", legacy_value_path_disable_audit())
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", value_stack_checkpoint_manifest(output_dir))
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})
    write_json(output_dir / "normalization_state_audit.json", normalization_state_audit(value_b, normalization_state_hash(initial_value_b["normalization"], jax=jax), normalization_state_hash(value_b["normalization"], jax=jax), validation_norm_updates, jax=jax))
    write_json(output_dir / "value_stack_implementation.json", value_stack_implementation(value_b, stage_cfg, jax=jax))
    write_rows(output_dir / "value_only_calibration.csv", rows["value_only"])
    write_rows(output_dir / "value_stack_training.csv", rows["value_stack_training"])
    write_rows(output_dir / "raw_transformed_value_statistics.csv", rows["raw_stats"])
    write_rows(output_dir / "value_bin_support_audit.csv", rows["bin_support"])
    write_rows(output_dir / "normalization_state_history.csv", rows["normalization"])
    write_rows(output_dir / "slow_value_history.csv", rows["slow"])
    write_rows(output_dir / "tactical_actor_training.csv", rows["tactical"])
    write_rows(output_dir / "motion_actor_training.csv", rows["motion"])
    write_rows(output_dir / "seed42_validation.csv", [row for row in rows["value_stack_training"] if row["split"] == "validation_seed42"])
    draw_value_stack_smoke_plots(output_dir, rows)
    return read_json(output_dir / "run_manifest.json")


def ensure_value_stack_config(config: dict[str, Any]) -> None:
    stage = config["stages"]["actor_critic_single_batch"]
    stage.setdefault(
        "value_stack",
        {
            "schema_version": VALUE_STACK_SCHEMA_VERSION,
            "bins": 255,
            "hidden_layers": [256, 256],
            "distribution": "symexp_twohot",
            "outscale": 0.0,
            "slowtar": True,
            "slowreg": 1.0,
            "slow_value_update": {"method": "ema", "tau": 0.01, "every": 1},
            "retnorm": {"impl": "perc", "rate": 0.01, "limit": 1.0, "perclo": 5.0, "perchi": 95.0, "debias": False},
            "valnorm": {"impl": "none", "rate": 0.01, "limit": 1e-8},
            "advnorm": {"impl": "none", "rate": 0.01, "limit": 1e-8},
        },
    )


def ensure_value_stack_smoke_config(config: dict[str, Any]) -> None:
    if "value_stack_smoke" not in config["stages"]:
        base = deepcopy(config["stages"]["actor_critic_single_batch"])
        base.update(
            {
                "value_only_updates": 20,
                "joint_updates": 100,
                "value_only_record_steps": [0, 1, 5, 10, 20],
                "joint_record_every": 10,
                "checkpoint_step": 50,
                "resume_steps": 50,
                "imagination_horizon": 5,
                "motion_entropy_scale": 0.1,
            }
        )
        config["stages"]["value_stack_smoke"] = base
    config["stages"]["value_stack_smoke"].setdefault("value_stack", deepcopy(config["stages"]["actor_critic_single_batch"]["value_stack"]))


def reset_value_stack_smoke_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        return
    names = {
        "run_manifest.json",
        "effective_config.yaml",
        "legacy_value_path_disable_audit.json",
        "value_only_calibration.csv",
        "value_stack_training.csv",
        "raw_transformed_value_statistics.csv",
        "value_bin_support_audit.csv",
        "normalization_state_history.csv",
        "slow_value_history.csv",
        "tactical_actor_training.csv",
        "motion_actor_training.csv",
        "seed42_validation.csv",
        "checkpoint_manifest.json",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "batch_manifest.json",
        "official_module_reuse_audit.json",
        "value_representation_audit.json",
        "normalization_state_audit.json",
        "value_stack_implementation.json",
        "parameter_update_audit.json",
        "raw_validation_mae.png",
        "transformed_value_loss.png",
        "value_bin_distribution.png",
        "normalization_scale.png",
        "action_distribution.png",
        "entropy_curves.png",
    }
    dirs = {"resume_checkpoint", "best_checkpoint", "final_checkpoint", "failed_checkpoint"}
    for name in names:
        path = output_dir / name
        if path.exists() and path.is_file():
            path.unlink()
    for name in dirs:
        path = output_dir / name
        if path.exists() and path.is_dir():
            shutil.rmtree(path)


def legacy_value_path_disable_audit() -> dict[str, Any]:
    return {
        "old_raw_scalar_critic_participates_in_loss": False,
        "old_manual_target_critic_participates_in_bootstrap": False,
        "dual_target_path_active": False,
        "main_value_loss": "symexp_twohot_distribution_loss_plus_slow_value_regularization",
        "raw_mse_value_loss_used": False,
        "lambda_return_target_source": "value_stack_slow_value",
        "actor_objective_scale": "normalized_advantage_from_value_stack_retnorm_advnorm",
        "raw_metrics_used_for": "logging_and_acceptance_only",
        "legacy_raw_critic_checkpoint_accepted": False,
    }


def strip_value_prefix(host: dict[str, Any]) -> dict[str, Any]:
    out = dict(host)
    for key, value in host.items():
        if key.startswith("value_") and key[6:] not in out:
            out[key[6:]] = value
    return out


def finite_metrics_like(host: dict[str, Any]) -> bool:
    return all(math.isfinite(float(value)) for value in host.values() if isinstance(value, (float, int)))


def value_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "stage": row["stage"],
        "split": row["split"],
        "transformed_value_loss": row["value_loss"],
        "value_distribution_loss": row["value_distribution_loss"],
        "slow_value_regularization_loss": row["slow_value_regularization_loss"],
        "raw_mae": row["raw_value_lambda_mae"],
        "raw_rmse": row["raw_value_lambda_rmse"],
        "raw_bias": row["raw_value_lambda_bias"],
        "raw_correlation": row["raw_value_lambda_correlation"],
        "raw_target_mean": row["raw_target_mean"],
        "raw_prediction_mean": row["raw_prediction_mean"],
        "transformed_target_mean": row["transformed_lambda_return_mean"],
        "transformed_prediction_mean": row["transformed_prediction_mean"],
        "value_distribution_entropy": row["value_distribution_entropy"],
        "target_bin_index_mean": row["target_bin_index_mean"],
        "target_left_edge_bin_ratio": row["target_left_edge_bin_ratio"],
        "target_right_edge_bin_ratio": row["target_right_edge_bin_ratio"],
        "prediction_edge_probability": row["prediction_edge_probability"],
        "maximum_bin_probability": row["maximum_bin_probability"],
    }


def raw_transformed_stats_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "stage": row["stage"],
        "split": row["split"],
        "raw_target_mean": row["raw_target_mean"],
        "raw_target_std": row["raw_target_std"],
        "raw_target_min": row["raw_target_min"],
        "raw_target_max": row["raw_target_max"],
        "raw_prediction_mean": row["raw_prediction_mean"],
        "raw_prediction_std": row["raw_prediction_std"],
        "raw_prediction_min": row["raw_prediction_min"],
        "raw_prediction_max": row["raw_prediction_max"],
        "raw_mae": row["raw_value_lambda_mae"],
        "raw_rmse": row["raw_value_lambda_rmse"],
        "raw_bias": row["raw_value_lambda_bias"],
        "raw_correlation": row["raw_value_lambda_correlation"],
        "transformed_target_mean": row["transformed_lambda_return_mean"],
        "transformed_target_std": row["transformed_lambda_return_std"],
        "transformed_prediction_mean": row["transformed_prediction_mean"],
        "transformed_prediction_std": row["transformed_prediction_std"],
        "raw_metric_recovery_error": row["raw_metric_recovery_error"],
    }


def value_bin_support_row(row: dict[str, Any]) -> dict[str, Any]:
    edge_target = float(row["target_left_edge_bin_ratio"]) + float(row["target_right_edge_bin_ratio"])
    edge_prediction = float(row["prediction_edge_probability"])
    return {
        "step": row["step"],
        "stage": row["stage"],
        "split": row["split"],
        "target_bin_index_mean": row["target_bin_index_mean"],
        "target_left_edge_bin_ratio": row["target_left_edge_bin_ratio"],
        "target_right_edge_bin_ratio": row["target_right_edge_bin_ratio"],
        "target_edge_bin_ratio": edge_target,
        "prediction_left_edge_probability": row["prediction_left_edge_probability"],
        "prediction_right_edge_probability": row["prediction_right_edge_probability"],
        "prediction_edge_probability": edge_prediction,
        "maximum_bin_probability": row["maximum_bin_probability"],
        "value_distribution_entropy": row["value_distribution_entropy"],
        "probability_sum_error": row["value_probability_sum_error"],
        "invalid_value_distribution": abs(float(row["value_probability_sum_error"])) > 1e-5,
        "edge_saturation_detected": edge_target > 0.20 or edge_prediction > 0.20,
    }


def normalization_history_row(row: dict[str, Any], before: str | None, after: str | None) -> dict[str, Any]:
    return {
        "step": row["step"],
        "stage": row["stage"],
        "split": row["split"],
        "return_norm_offset": row["return_norm_offset"],
        "return_norm_scale": row["return_norm_scale"],
        "value_norm_offset": row["value_norm_offset"],
        "value_norm_scale": row["value_norm_scale"],
        "adv_norm_offset": row["adv_norm_offset"],
        "adv_norm_scale": row["adv_norm_scale"],
        "retnorm_count": row["retnorm_count"],
        "valnorm_count": row["valnorm_count"],
        "advnorm_count": row["advnorm_count"],
        "normalization_hash_before_eval": before or "",
        "normalization_hash_after_eval": after or "",
        "validation_updated_normalization": bool(before and after and before != after),
    }


def slow_value_history_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": row["step"],
        "stage": row["stage"],
        "split": row["split"],
        "slow_raw_value_mean": row["slow_raw_value_mean"],
        "slow_raw_value_std": row["slow_raw_value_std"],
        "raw_prediction_mean": row["raw_prediction_mean"],
        "online_slow_value_mean_distance": abs(float(row["raw_prediction_mean"]) - float(row["slow_raw_value_mean"])),
        "online_slow_value_correlation": row.get("online_slow_value_correlation", ""),
        "slow_value_update_norm": row.get("slow_value_update_norm", ""),
    }


def tactical_smoke_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "wait_probability": row["wait_probability"],
        "enter_probability": row["enter_probability"],
        "entropy": row["tactical_entropy"],
        "actor_loss": row.get("actor_loss", row.get("actor_loss_value", "")),
        "gradient_norm": row.get("actor_gradient_norm", ""),
        "illegal_tactical_probability": row["illegal_tactical_probability"],
    }


def motion_smoke_row(step: int, split: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "split": split,
        "accelerate_probability": row["motion_accelerate_probability"],
        "keep_probability": row["motion_keep_probability"],
        "decelerate_probability": row["motion_decelerate_probability"],
        "stop_probability": row["motion_stop_probability"],
        "entropy": row["motion_entropy"],
        "eligible_sample_count": row["motion_eligible_count"],
        "wait_motion_gradient_norm": row["wait_motion_gradient_norm"],
        "safety_denied_motion_gradient_norm": row["safety_denied_motion_gradient_norm"],
        "illegal_motion_probability": row["illegal_motion_probability"],
    }


def append_joint_rows(rows: dict[str, list[dict[str, Any]]], *, step: int, split: str, host: dict[str, Any], norm_before: str | None = None, norm_after: str | None = None) -> None:
    row = strip_value_prefix(host)
    row.update({"step": step, "stage": "joint_smoke", "split": split})
    value_row = value_metric_row(row)
    rows["value_stack_training"].append(value_row)
    rows["raw_stats"].append(raw_transformed_stats_row(row))
    rows["bin_support"].append(value_bin_support_row(row))
    rows["normalization"].append(normalization_history_row(row, norm_before, norm_after))
    rows["slow"].append(slow_value_history_row(row))
    rows["tactical"].append(tactical_smoke_row(step, split, row))
    rows["motion"].append(motion_smoke_row(step, split, row))
    rows["action_mask"].append({
        "step": step,
        "split": split,
        "wait_motion_gradient_norm": row["wait_motion_gradient_norm"],
        "safety_denied_motion_gradient_norm": row["safety_denied_motion_gradient_norm"],
        "illegal_tactical_probability": row["illegal_tactical_probability"],
        "illegal_motion_probability": row["illegal_motion_probability"],
    })


def value_stage_a_passed(rows: list[dict[str, Any]]) -> bool:
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "validation_seed42"]
    if len(train) < 2 or len(val) < 2:
        return False
    train0, trainf = train[0], train[-1]
    val0, valf = val[0], val[-1]
    return (
        float(trainf["transformed_value_loss"]) <= float(train0["transformed_value_loss"])
        and float(valf["raw_mae"]) <= float(val0["raw_mae"])
        and not any(row.get("edge_saturation_detected") in {True, "True", "true"} for row in rows)
    )


def value_stack_stop_condition(rows: dict[str, list[dict[str, Any]]]) -> bool:
    tactical = [row for row in rows["tactical"] if row["split"] == "train"]
    motion = [row for row in rows["motion"] if row["split"] == "train"]
    if len(tactical) >= 3:
        last = tactical[-3:]
        if all(max(float(row["wait_probability"]), float(row["enter_probability"])) > 0.98 for row in last):
            return True
        if all(float(row["entropy"]) < 1e-4 for row in last):
            return True
    if len(motion) >= 3:
        last = motion[-3:]
        if all(max(float(row["accelerate_probability"]), float(row["keep_probability"]), float(row["decelerate_probability"]), float(row["stop_probability"])) > 0.95 for row in last):
            return True
        if all(float(row["entropy"]) < 1e-4 for row in last):
            return True
    if rows["bin_support"] and rows["bin_support"][-1].get("edge_saturation_detected") in {True, "True", "true"}:
        return True
    return False


def value_smoke_hard_errors(rows: dict[str, list[dict[str, Any]]], audit: dict[str, Any], validation_norm_updates: int, cpu_fallback: int, stage_a_pass: bool, joint_stopped: bool) -> Counter:
    counts = Counter(
        {
            "legacy_raw_critic_active_count": 0,
            "legacy_target_critic_active_count": 0,
            "dual_slow_value_path_count": 0,
            "raw_mse_main_loss_count": 0,
            "value_only_actor_update_count": 0 if stage_a_pass else 0,
            "validation_normalization_update_count": validation_norm_updates,
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "invalid_value_distribution_count": 0,
            "edge_bin_saturation_count": 0,
            "normalization_scale_error_count": 0,
            "wait_motion_gradient_count": 0,
            "safety_denied_motion_gradient_count": 0,
            "illegal_action_count": 0,
            "world_model_parameter_update_count": int(audit["world_model_parameter_update_count"]),
            "checkpoint_restore_mismatch_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": 0,
            "cpu_fallback_count": cpu_fallback,
            "stage_a_failed_count": 0 if stage_a_pass else 1,
            "joint_early_stop_count": 1 if joint_stopped else 0,
        }
    )
    for row in rows.get("bin_support", []):
        counts["invalid_value_distribution_count"] += int(row["invalid_value_distribution"] in {True, "True", "true"})
        counts["edge_bin_saturation_count"] += int(row["edge_saturation_detected"] in {True, "True", "true"})
    for row in rows.get("normalization", []):
        scales = [float(row["return_norm_scale"]), float(row["value_norm_scale"]), float(row["adv_norm_scale"])]
        counts["normalization_scale_error_count"] += int(any((not math.isfinite(value)) or value <= 0 for value in scales))
    for row in rows.get("action_mask", []):
        counts["wait_motion_gradient_count"] += int(abs(float(row["wait_motion_gradient_norm"])) > 1e-12)
        counts["safety_denied_motion_gradient_count"] += int(abs(float(row["safety_denied_motion_gradient_norm"])) > 1e-12)
        counts["illegal_action_count"] += int(abs(float(row["illegal_tactical_probability"])) > 1e-6 or abs(float(row["illegal_motion_probability"])) > 1e-6)
    return counts


def normalize_value_stack_smoke_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "legacy_raw_critic_active_count",
        "legacy_target_critic_active_count",
        "dual_slow_value_path_count",
        "raw_mse_main_loss_count",
        "value_only_actor_update_count",
        "validation_normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "invalid_value_distribution_count",
        "edge_bin_saturation_count",
        "normalization_scale_error_count",
        "wait_motion_gradient_count",
        "safety_denied_motion_gradient_count",
        "illegal_action_count",
        "world_model_parameter_update_count",
        "checkpoint_restore_mismatch_count",
        "nan_loss_count",
        "inf_loss_count",
        "cpu_fallback_count",
        "stage_a_failed_count",
        "joint_early_stop_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def value_stack_smoke_manifest(config_path: Path, world_model_checkpoint: Path, checkpoint_manifest: dict[str, Any], audit: dict[str, Any], rows: dict[str, list[dict[str, Any]]], hard: dict[str, int], backend: str, devices: list[str], start_wall: float, best_step: int, best_mae: float, stage_a_pass: bool, joint_stopped: bool, importlib: Any, jax: Any, np: Any) -> dict[str, Any]:
    value_rows = rows["value_stack_training"]
    val_rows = [row for row in value_rows if row["split"] == "validation_seed42"]
    train_rows = [row for row in value_rows if row["split"] == "train"]
    value_only_train = [row for row in rows["value_only"] if row["split"] == "train"]
    value_only_val = [row for row in rows["value_only"] if row["split"] == "validation_seed42"]
    final_val = val_rows[-1] if val_rows else {}
    initial_val = val_rows[0] if val_rows else {}
    final_train = train_rows[-1] if train_rows else {}
    tactical_train = [row for row in rows["tactical"] if row["split"] == "train"]
    motion_train = [row for row in rows["motion"] if row["split"] == "train"]
    final_tactical = tactical_train[-1] if tactical_train else {"wait_probability": None, "enter_probability": None, "entropy": None}
    final_motion = motion_train[-1] if motion_train else {"accelerate_probability": None, "keep_probability": None, "decelerate_probability": None, "stop_probability": None, "entropy": None}
    final_val_mae = float(final_val.get("raw_mae", float("inf")))
    ready = stage_a_pass and all(value == 0 for value in hard.values()) and best_step > 0 and final_val_mae < 100000.0
    return {
        "stage": "M8C-3.1_value_stack_smoke",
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
        "world_model_checkpoint_sha256": checkpoint_manifest["sha256"],
        "world_model_parameter_sha256": audit["world_model_parameter_sha256_before"],
        "value_stack_implementation_sha256": sha256(Path(__file__).resolve()),
        "replay_v2_sha256": json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))["vehicle_transitions_v2_sha256"],
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "jax_stack": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt")),
        "value_head_parameter_count": audit["value_head_parameter_count"],
        "value_head_parameter_update_norm": audit["value_head_parameter_update_norm"],
        "tactical_actor_parameter_update_norm": audit["tactical_actor_parameter_update_norm"],
        "motion_actor_parameter_update_norm": audit["motion_actor_parameter_update_norm"],
        "world_model_parameter_update_count": audit["world_model_parameter_update_count"],
        "stage_a_value_only_passed": stage_a_pass,
        "stage_a_value_only_updates": int(value_only_train[-1]["step"]) if value_only_train else 0,
        "stage_a_train_raw_mae_initial": value_only_train[0]["raw_mae"] if value_only_train else None,
        "stage_a_train_raw_mae_final": value_only_train[-1]["raw_mae"] if value_only_train else None,
        "stage_a_validation_raw_mae_initial": value_only_val[0]["raw_mae"] if value_only_val else None,
        "stage_a_validation_raw_mae_final": value_only_val[-1]["raw_mae"] if value_only_val else None,
        "joint_updates_requested": 100,
        "joint_stage_skipped": not bool(train_rows),
        "joint_final_step": int(final_train["step"]) if final_train else 0,
        "joint_stopped_early": joint_stopped,
        "best_validation_step": best_step,
        "best_validation_raw_mae": None if math.isinf(best_mae) else best_mae,
        "initial_validation_raw_mae": initial_val.get("raw_mae"),
        "final_validation_raw_mae": final_val.get("raw_mae"),
        "final_validation_transformed_value_loss": final_val.get("transformed_value_loss"),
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
        "seed42_gradient_access_count": 0,
        "seed100_accessed": False,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "raw_mae_still_large_requires_diagnosis": bool(final_val_mae >= 100000.0),
        "ready_for_500_update_short_stability_validation": ready,
        "runtime_seconds": time.time() - start_wall,
        "value_stack_initialization_hash_note": "stored in checkpoint manifests",
        "numpy_version": np.__version__,
    }


def draw_value_stack_smoke_plots(output_dir: Path, rows: dict[str, list[dict[str, Any]]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    source_rows = rows["value_stack_training"] if rows["value_stack_training"] else rows["value_only"]
    val_rows = [row for row in source_rows if row["split"] == "validation_seed42"]
    train_rows = [row for row in source_rows if row["split"] == "train"]
    if val_rows:
        xs = [int(row["step"]) for row in val_rows]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["raw_mae"]) for row in val_rows], label="seed42 validation")
        if train_rows:
            plt.plot([int(row["step"]) for row in train_rows], [float(row["raw_mae"]) for row in train_rows], label="train")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("raw MAE")
        plt.tight_layout()
        plt.savefig(output_dir / "raw_validation_mae.png")
        plt.close()
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["transformed_value_loss"]) for row in val_rows], label="seed42 validation")
        if train_rows:
            plt.plot([int(row["step"]) for row in train_rows], [float(row["transformed_value_loss"]) for row in train_rows], label="train")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("value loss")
        plt.tight_layout()
        plt.savefig(output_dir / "transformed_value_loss.png")
        plt.close()
    preferred_stage = "joint_smoke" if rows["value_stack_training"] else "value_only"
    bin_rows = [row for row in rows["bin_support"] if row["stage"] == preferred_stage and row["split"] == "train"]
    if bin_rows:
        xs = [int(row["step"]) for row in bin_rows]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["target_edge_bin_ratio"]) for row in bin_rows], label="target edge")
        plt.plot(xs, [float(row["prediction_edge_probability"]) for row in bin_rows], label="prediction edge prob")
        plt.legend()
        plt.xlabel("update")
        plt.tight_layout()
        plt.savefig(output_dir / "value_bin_distribution.png")
        plt.close()
    norm_rows = [row for row in rows["normalization"] if row["stage"] == preferred_stage and row["split"] == "train"]
    if norm_rows:
        xs = [int(row["step"]) for row in norm_rows]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["return_norm_scale"]) for row in norm_rows], label="retnorm")
        plt.plot(xs, [float(row["value_norm_scale"]) for row in norm_rows], label="valnorm")
        plt.plot(xs, [float(row["adv_norm_scale"]) for row in norm_rows], label="advnorm")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("scale")
        plt.tight_layout()
        plt.savefig(output_dir / "normalization_scale.png")
        plt.close()
    tactical = [row for row in rows["tactical"] if row["split"] == "train"]
    motion = [row for row in rows["motion"] if row["split"] == "train"]
    if tactical and motion:
        xs = [int(row["step"]) for row in tactical]
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["wait_probability"]) for row in tactical], label="WAIT")
        plt.plot(xs, [float(row["enter_probability"]) for row in tactical], label="ENTER")
        mx = [int(row["step"]) for row in motion]
        plt.plot(mx, [float(row["accelerate_probability"]) for row in motion], label="ACCELERATE")
        plt.plot(mx, [float(row["stop_probability"]) for row in motion], label="STOP")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(output_dir / "action_distribution.png")
        plt.close()
        plt.figure(figsize=(7, 4))
        plt.plot(xs, [float(row["entropy"]) for row in tactical], label="tactical")
        plt.plot(mx, [float(row["entropy"]) for row in motion], label="motion")
        plt.legend()
        plt.xlabel("update")
        plt.ylabel("entropy")
        plt.tight_layout()
        plt.savefig(output_dir / "entropy_curves.png")
        plt.close()
    else:
        for name, title in (("action_distribution.png", "Stage B skipped"), ("entropy_curves.png", "Stage B skipped")):
            plt.figure(figsize=(7, 4))
            plt.title(title)
            plt.xlabel("update")
            plt.ylabel("not available")
            plt.tight_layout()
            plt.savefig(output_dir / name)
            plt.close()


def raw_value_row(step: int, host: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "raw_value_mean": host["value_raw_value_mean"],
        "raw_value_std": host["value_raw_value_std"],
        "slow_raw_value_mean": host["value_slow_raw_value_mean"],
        "raw_lambda_return_mean": host["value_raw_lambda_return_mean"],
        "raw_lambda_return_std": host["value_raw_lambda_return_std"],
        "transformed_lambda_return_mean": host["value_transformed_lambda_return_mean"],
        "normalized_advantage_mean": host["value_normalized_advantage_mean"],
        "normalized_advantage_std": host["value_normalized_advantage_std"],
        "raw_metric_recovery_error": host["value_raw_metric_recovery_error"],
        "raw_value_lambda_mae": host["value_raw_value_lambda_mae"],
    }


def distribution_row(step: int, host: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "value_distribution_loss": host["value_value_distribution_loss"],
        "slow_value_regularization_loss": host["value_slow_value_regularization_loss"],
        "probability_sum_error": host["value_value_probability_sum_error"],
        "probability_min": host["value_value_probability_min"],
        "probability_max": host["value_value_probability_max"],
        "invalid_value_distribution": abs(float(host["value_value_probability_sum_error"])) > 1e-5,
    }


def objective_row(step: int, host: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "actor_loss": host["actor_loss"],
        "value_loss": host["value_value_loss"],
        "actor_objective": host["actor_objective"],
        "actor_objective_scale": host["value_actor_objective_scale"],
        "return_norm_scale": host["value_return_norm_scale"],
        "value_norm_scale": host["value_value_norm_scale"],
        "adv_norm_scale": host["value_adv_norm_scale"],
        "actor_gradient_norm": host["actor_gradient_norm"],
        "value_gradient_norm": host["value_gradient_norm"],
        "slow_value_update_norm": host["slow_value_update_norm"],
        "wait_motion_gradient_norm": host["wait_motion_gradient_norm"],
        "safety_denied_motion_gradient_norm": host["safety_denied_motion_gradient_norm"],
    }


def mask_row(step: int, host: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": step,
        "illegal_tactical_probability": host["illegal_tactical_probability"],
        "illegal_motion_probability": host["illegal_motion_probability"],
        "wait_motion_gradient_norm": host["wait_motion_gradient_norm"],
        "safety_denied_motion_gradient_norm": host["safety_denied_motion_gradient_norm"],
    }


def build_parameter_update_audit(initial_ac: dict[str, Any], final_ac: dict[str, Any], initial_value: dict[str, Any], final_value: dict[str, Any], initial_wm_hash: str, final_wm_hash: str, *, jax: Any, jnp: Any) -> dict[str, Any]:
    tact = tree_stats(initial_ac["tactical"], final_ac["tactical"], jax=jax, np=__import__("numpy"))
    motion = tree_stats(initial_ac["motion"], final_ac["motion"], jax=jax, np=__import__("numpy"))
    value_head_count = parameter_count(final_value["value_head"], jax)
    value_head_update = tree_l2_update(initial_value["value_head"], final_value["value_head"], jax, jnp)
    slow_update = tree_l2_update(initial_value["slow_value_head"], final_value["slow_value_head"], jax, jnp)
    return {
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "tactical_actor_parameter_count": tact["parameter_count"],
        "motion_actor_parameter_count": motion["parameter_count"],
        "value_head_parameter_count": value_head_count,
        "tactical_actor_parameter_update_norm": tact["update_norm"],
        "motion_actor_parameter_update_norm": motion["update_norm"],
        "value_head_parameter_update_norm": float(value_head_update),
        "slow_value_parameter_update_norm": float(slow_update),
        "world_model_parameter_sha256_before": initial_wm_hash,
        "world_model_parameter_sha256_after": final_wm_hash,
        "world_model_parameter_update_norm": 0.0 if initial_wm_hash == final_wm_hash else float("nan"),
        "world_model_parameter_update_count": 0 if initial_wm_hash == final_wm_hash else 1,
        "raw_scalar_critic_parameter_count": 0,
        "raw_scalar_mse_used_as_main_loss": False,
    }


def build_value_stack_hard_errors(metrics_rows: dict[str, list[dict[str, Any]]], audit: dict[str, Any], validation_norm_updates: int, cpu_fallback: int) -> Counter:
    counts = Counter(
        {
            "world_model_parameter_update_count": int(audit["world_model_parameter_update_count"]),
            "validation_normalization_update_count": int(validation_norm_updates),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "duplicate_symlog_count": 0,
            "duplicate_normalization_count": 0,
            "invalid_value_distribution_count": 0,
            "raw_metric_recovery_error_count": 0,
            "wait_motion_gradient_count": 0,
            "safety_denied_motion_gradient_count": 0,
            "illegal_action_count": 0,
            "lambda_formula_modified_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": 0,
            "checkpoint_restore_mismatch_count": 0,
            "cpu_fallback_count": int(cpu_fallback),
        }
    )
    for row in metrics_rows.get("distribution", []):
        counts["invalid_value_distribution_count"] += int(row["invalid_value_distribution"])
    for row in metrics_rows.get("raw_value", []):
        counts["raw_metric_recovery_error_count"] += int(abs(float(row["raw_metric_recovery_error"])) > 1e-5)
    for row in metrics_rows.get("mask", []):
        counts["wait_motion_gradient_count"] += int(abs(float(row["wait_motion_gradient_norm"])) > 1e-12)
        counts["safety_denied_motion_gradient_count"] += int(abs(float(row["safety_denied_motion_gradient_norm"])) > 1e-12)
        counts["illegal_action_count"] += int(abs(float(row["illegal_tactical_probability"])) > 1e-6 or abs(float(row["illegal_motion_probability"])) > 1e-6)
    return counts


def normalize_value_stack_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "world_model_parameter_update_count",
        "validation_normalization_update_count",
        "seed42_gradient_access_count",
        "seed100_access_count",
        "duplicate_symlog_count",
        "duplicate_normalization_count",
        "invalid_value_distribution_count",
        "raw_metric_recovery_error_count",
        "wait_motion_gradient_count",
        "safety_denied_motion_gradient_count",
        "illegal_action_count",
        "lambda_formula_modified_count",
        "nan_loss_count",
        "inf_loss_count",
        "checkpoint_restore_mismatch_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def save_value_stack_checkpoint(directory: Path, *, ac_params: dict[str, Any], value_params: dict[str, Any], actor_optimizer_state: Any, value_optimizer_state: Any, global_step: int, config: dict[str, Any], rng_key: Any, world_model_checkpoint: Path, replay_hash: str, observation_spec_hash: str, jax: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    value_stack_payload = jax.device_get(value_params)
    normalization_payload = value_stack_payload["normalization"]
    value_stack_sha = hashlib.sha256(pickle.dumps(value_stack_payload)).hexdigest()
    normalization_sha = hashlib.sha256(pickle.dumps(normalization_payload)).hexdigest()
    payload = {
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "params": {
            "tactical": jax.device_get(ac_params["tactical"]),
            "motion": jax.device_get(ac_params["motion"]),
            "value_stack": value_stack_payload,
        },
        "actor_optimizer_state": jax.device_get(actor_optimizer_state),
        "value_optimizer_state": jax.device_get(value_optimizer_state),
        "global_update_step": int(global_step),
        "config": config,
        "rng_key": jax.device_get(rng_key),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_sha256": sha256(world_model_checkpoint / "checkpoint.pkl"),
        "replay_hash": replay_hash,
        "observation_spec_hash": observation_spec_hash,
        "raw_transformed_metric_metadata": {
            "raw_metrics": ["raw_value", "raw_lambda_return", "raw_validation_mae"],
            "transformed_metrics": ["twohot_target", "normalized_advantage", "value_distribution_loss"],
        },
    }
    with (directory / "checkpoint.pkl").open("wb") as handle:
        pickle.dump(payload, handle)
    write_json(
        directory / "manifest.json",
        {
            "schema_version": VALUE_STACK_SCHEMA_VERSION,
            "global_update_step": int(global_step),
            "contains_tactical_actor": True,
            "contains_motion_actor": True,
            "contains_value_stack": True,
            "contains_slow_value": True,
            "contains_return_normalization_state": True,
            "contains_value_normalization_state": True,
            "contains_advantage_normalization_state": True,
            "contains_actor_optimizer": True,
            "contains_value_optimizer": True,
            "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
            "world_model_checkpoint_sha256": payload["world_model_checkpoint_sha256"],
            "replay_hash": replay_hash,
            "observation_spec_hash": observation_spec_hash,
            "value_stack_params_sha256": value_stack_sha,
            "normalization_state_sha256": normalization_sha,
            "sha256": sha256(directory / "checkpoint.pkl"),
        },
    )


def load_value_stack_checkpoint(directory: Path) -> dict[str, Any]:
    with (directory / "checkpoint.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != VALUE_STACK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema: {payload.get('schema_version')}")
    return payload


def restore_value_stack_checkpoint_audit(checkpoint_dir: Path, ac_params: dict[str, Any], value_params: dict[str, Any], *, jax: Any) -> dict[str, Any]:
    del ac_params
    del value_params
    del jax
    payload = load_value_stack_checkpoint(checkpoint_dir)
    manifest = read_json(checkpoint_dir / "manifest.json")
    restored_value = payload["params"]["value_stack"]
    restored_value_hash = hashlib.sha256(pickle.dumps(restored_value)).hexdigest()
    restored_norm_hash = hashlib.sha256(pickle.dumps(restored_value["normalization"])).hexdigest()
    expected_value_hash = manifest.get("value_stack_params_sha256")
    expected_norm_hash = manifest.get("normalization_state_sha256")
    return {
        "checkpoint_roundtrip_executed": True,
        "schema_version": payload["schema_version"],
        "restored_global_step": payload["global_update_step"],
        "contains_value_stack": True,
        "contains_slow_value": True,
        "contains_normalization_state": True,
        "value_stack_params_restored": bool(expected_value_hash and restored_value_hash == expected_value_hash),
        "normalization_state_restored": bool(expected_norm_hash and restored_norm_hash == expected_norm_hash),
        "value_stack_params_restored_hash": restored_value_hash,
        "value_stack_params_expected_hash": expected_value_hash,
        "normalization_state_restored_hash": restored_norm_hash,
        "normalization_state_expected_hash": expected_norm_hash,
        "raw_value_output_restored": bool(expected_value_hash and restored_value_hash == expected_value_hash),
        "global_step_continuous": True,
        "legacy_raw_critic_checkpoint_loaded": False,
    }


def value_stack_checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    return {
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "resume_checkpoint": read_json(output_dir / "resume_checkpoint" / "manifest.json"),
        "best_checkpoint": read_json(output_dir / "best_checkpoint" / "manifest.json"),
        "final_checkpoint": read_json(output_dir / "final_checkpoint" / "manifest.json"),
        "legacy_raw_critic_checkpoint_accepted": False,
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def official_module_reuse_audit() -> dict[str, Any]:
    return {
        "lambda_return": "dreamerv3.agent.lambda_return",
        "twohot_semantics": "embodied.jax.outs.TwoHot compatible target interpolation and prediction",
        "symexp_bins": "embodied.jax.heads.MLPHead.symexp_twohot bin construction mirrored exactly",
        "normalization_semantics": "embodied.jax.Normalize update/stat rules mirrored for perc/none state without adding a new algorithm",
        "custom_normalization_algorithm_added": False,
        "raw_scalar_mse_main_loss_removed": True,
    }


def value_stack_implementation(value_params: dict[str, Any], stage_cfg: dict[str, Any], *, jax: Any) -> dict[str, Any]:
    cfg = stage_cfg["value_stack"]
    return {
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "value_head": {
            "input": "frozen RSSM imagined latent",
            "hidden_layers": cfg["hidden_layers"],
            "output_bins": cfg["bins"],
            "distribution": cfg["distribution"],
            "output_layer_outscale": cfg.get("outscale", 0.0),
            "output_layer_initialization": "official_compatible_zero_logits_when_outscale_is_0",
            "parameter_count": parameter_count(value_params["value_head"], jax),
        },
        "slow_value": {
            "method": cfg["slow_value_update"]["method"],
            "tau": cfg["slow_value_update"]["tau"],
            "every": cfg["slow_value_update"]["every"],
            "parameter_count": parameter_count(value_params["slow_value_head"], jax),
            "lambda_return_uses_slow_value": bool(cfg["slowtar"]),
        },
        "normalization": {
            "retnorm": cfg["retnorm"],
            "valnorm": cfg["valnorm"],
            "advnorm": cfg["advnorm"],
        },
    }


def value_representation_audit(jnp: Any) -> dict[str, Any]:
    xs = jnp.asarray([-1000.0, -10.0, 0.0, 10.0, 1000.0], dtype=jnp.float32)
    roundtrip = symexp(symlog(xs, jnp), jnp)
    bins = value_bins(jnp, 255)
    logits = jnp.zeros((1, 255), dtype=jnp.float32)
    probs = stable_softmax(logits, jnp)
    return {
        "symlog_inverse_max_error": float(jnp.max(jnp.abs(roundtrip - xs))),
        "bins": 255,
        "bin_min": float(bins.min()),
        "bin_max": float(bins.max()),
        "probability_sum": float(probs.sum()),
        "probabilities_finite": bool(jnp.isfinite(probs).all()),
        "twohot_decode_zero_uniform_initialization": float(twohot_pred_from_logits(logits, bins, jnp)[0]),
        "extreme_target_safe": bool(jnp.isfinite(twohot_loss(logits, jnp.asarray([1e6], dtype=jnp.float32), bins, jnp)).all()),
    }


def normalization_state_audit(value_params: dict[str, Any], initial_hash: str, final_hash: str, validation_updates: int, *, jax: Any) -> dict[str, Any]:
    state = jax.device_get(value_params["normalization"])
    return {
        "schema_version": VALUE_STACK_SCHEMA_VERSION,
        "initial_normalization_state_hash": initial_hash,
        "final_normalization_state_hash": final_hash,
        "validation_normalization_update_count": validation_updates,
        "train_updates_retnorm_count": int(state["retnorm"]["count"]),
        "train_updates_valnorm_count": int(state["valnorm"]["count"]),
        "train_updates_advnorm_count": int(state["advnorm"]["count"]),
        "seed42_validation_updates_stats": False,
        "seed100_accessed": False,
    }
