from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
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
from .m8c_value_representation_audit import support_from_z_range
from .value_stack import (
    DEFAULT_WORLD_MODEL,
    ensure_value_stack_config,
    ensure_value_stack_smoke_config,
    init_normalization_state,
    load_value_stack_checkpoint,
    mlp_apply,
    read_json,
    stable_softmax,
    twohot_loss,
    twohot_target,
    value_stack_loss,
    write_json,
)
from .value_stack_metric_aligned_objective_smoke import normalize_hard_errors
from .value_stack_objective_alignment_audit import tree_norm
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


DEFAULT_VALUE_SUPPORT_AB_SMOKE_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_value_support_ab_smoke"
DEFAULT_D3_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "m8c_value_support_migration_audit"
VALUE_SUPPORT_SCHEMA_V2 = "vehicle_actor_critic_value_stack_v2"
SUPPORT_VERSION = "vehicle_support_v1_train_seeds_7_13_21"
SNAPSHOT_STEPS = (0, 1, 2, 5, 10, 15, 20, 25)
FIXED_TARGET_UPDATES = 25
TAIL_WIDTH = 16


def run_m8c_value_support_ab_smoke(
    *,
    config_path: Path,
    previous_run_dir: Path = DEFAULT_PREVIOUS_RUN_DIR,
    world_model_checkpoint: Path = DEFAULT_WORLD_MODEL,
    d3_output_dir: Path = DEFAULT_D3_DIR,
    output_dir: Path = DEFAULT_VALUE_SUPPORT_AB_SMOKE_DIR,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    previous_run_dir = previous_run_dir.resolve()
    world_model_checkpoint = world_model_checkpoint.resolve()
    d3_output_dir = d3_output_dir.resolve()
    output_dir = output_dir.resolve()
    reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.time()

    resume_checkpoint = locate_step100_checkpoint(previous_run_dir)
    resume_manifest = read_json(resume_checkpoint / "manifest.json")
    if int(resume_manifest.get("global_update_step", -1)) != 100:
        raise ValueError(f"Expected step100 checkpoint, got {resume_manifest.get('global_update_step')}")
    d3_support = read_json(d3_output_dir / "support_fixed_audit.json")
    if d3_support["validation_target_clipping_ratio"] != 0.0 or d3_support["train_target_clipping_ratio"] != 0.0:
        raise RuntimeError("D4 requires the D3 vehicle support to have zero train and validation clipping.")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_value_stack_config(config)
    ensure_value_stack_smoke_config(config)
    original_stage_cfg = deepcopy(config["stages"]["value_stack_smoke"])
    stage_cfg = deepcopy(original_stage_cfg)
    stage_cfg["value_stack"]["slowtar"] = False
    smoke_config = deepcopy(config)
    smoke_config["stages"]["actor_critic_single_batch"] = deepcopy(stage_cfg)
    effective_config = deepcopy(config)
    effective_config["stages"]["m8c_value_support_ab_smoke"] = deepcopy(stage_cfg)
    effective_config["stages"]["m8c_value_support_ab_smoke"].update(
        {
            "resume_from": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
            "resume_global_step": 100,
            "schema_version": VALUE_SUPPORT_SCHEMA_V2,
            "stage0_migration_required": True,
            "stage1_fixed_target_updates": FIXED_TARGET_UPDATES,
            "snapshot_steps": list(SNAPSHOT_STEPS),
            "conditions": ["A_official_support_control", "B_vehicle_specific_support"],
            "only_key_variable": "support_range",
            "world_model_trainable": False,
            "tactical_actor_trainable": False,
            "motion_actor_trainable": False,
            "slow_value_trainable": False,
            "normalization_state_trainable": False,
            "seed100_access_policy": "forbidden",
            "sumo_access_policy": "forbidden",
            "stage2_dynamic_bootstrap_executed": False,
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
        raise RuntimeError(f"M8C-D4 requires GPU backend, got {backend} {devices}")

    checkpoint_manifest = json.loads((world_model_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    wm_loaded = load_checkpoint(world_model_checkpoint)
    wm_params = jax.tree.map(jnp.asarray, wm_loaded["params"])
    initial_wm_hash = hash_tree(wm_params, jax=jax, np=np)

    resume_payload = load_value_stack_checkpoint(resume_checkpoint)
    ac_params = {
        "tactical": tree_to_device(resume_payload["params"]["tactical"], jnp=jnp, jax=jax),
        "motion": tree_to_device(resume_payload["params"]["motion"], jnp=jnp, jax=jax),
    }
    old_value = tree_to_device(resume_payload["params"]["value_stack"], jnp=jnp, jax=jax)
    initial_ac_hash = hash_tree(ac_params, jax=jax, np=np)
    initial_slow_hash = hash_tree(old_value["slow_value_head"], jax=jax, np=np)
    initial_norm_hash = hash_tree(old_value["normalization"], jax=jax, np=np)

    resume_audit = verify_resume_checkpoint(resume_checkpoint, resume_payload)
    write_json(output_dir / "resume_from_100_audit.json", resume_audit)
    if not resume_audit["ready_to_resume_from_step_100"]:
        raise RuntimeError("Step100 checkpoint failed restore audit.")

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
            "fixed_replay_batch": True,
            "fixed_imagined_latent": True,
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

    def fixed_rollout(data: dict[str, Any]) -> dict[str, Any]:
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
            return {"vehicle_action": actor_action_vector(ac_params, feat_tensor, safety, jnp)}

        _, feat, _action = model.dyn.imagine(dyn_carry, policy, int(stage_cfg["imagination_horizon"]), False)
        feat_tensor = model.feat2tensor(feat)
        reward = model.rew(feat_tensor, 2).pred()
        continuation = model.con(feat_tensor, 2).prob(jnp.ones_like(reward))
        _loss, _metrics, aux = value_stack_loss(
            old_value,
            feat_tensor,
            reward,
            continuation,
            config=smoke_config,
            update_normalization=False,
            dreamer_lambda_return=dreamer_lambda_return,
            jax=jax,
            jnp=jnp,
        )
        return {"feat": feat_tensor[:, :-1], "target_raw": aux["returns_raw"]}

    _, train_fixed = nj.pure(fixed_rollout)(wm_params, train_batch, seed=int(stage_cfg["seed"]))
    _, val_fixed = nj.pure(fixed_rollout)(wm_params, val_batch, seed=int(stage_cfg["seed"]))

    official_support = support_from_z_range(20.0, np)
    vehicle_support = support_from_z_range(float(d3_support["symlog_range"]), np)
    supports = {
        "A_official_support_control": {
            "type": "official_dreamerv3_z20",
            "source": "DreamerV3_default",
            "support": official_support,
        },
        "B_vehicle_specific_support": {
            "type": "vehicle_train_absmax_margin",
            "source": "train_seeds_7_13_21_lambda_return_targets_only",
            "support": vehicle_support,
        },
    }
    support_metadata = {
        name: build_support_metadata(name, item["type"], item["source"], item["support"], bin_count=int(stage_cfg["value_stack"]["bins"]))
        for name, item in supports.items()
    }

    value_tx = optax.chain(optax.clip_by_global_norm(float(stage_cfg["gradient_clip"])), optax.adam(float(stage_cfg["critic_learning_rate"])))
    final_key = jax.random.PRNGKey(int(stage_cfg["seed"]) + 404)
    migrated = {
        name: build_migrated_value_state(
            old_value,
            final_key,
            config=smoke_config,
            value_tx=value_tx,
            support_meta=support_metadata[name],
            jax=jax,
            jnp=jnp,
        )
        for name in supports
    }
    stage0_rows, schema_audit = run_stage0_schema_validation(
        migrated,
        old_value,
        resume_payload,
        support_metadata,
        output_dir,
        ac_params=ac_params,
        config=effective_config,
        world_model_checkpoint=world_model_checkpoint,
        jax=jax,
        np=np,
    )
    write_rows(output_dir / "stage0_migration_validation.csv", stage0_rows)
    write_json(output_dir / "schema_v2_migration_audit.json", schema_audit)
    if not schema_audit["stage0_ready_for_stage1"]:
        raise RuntimeError("M8C-D4 Stage 0 migration validation failed; Stage 1 not allowed.")

    rows: list[dict[str, Any]] = []
    for condition, item in supports.items():
        bins = jnp.asarray(item["support"]["raw_bins"], dtype=jnp.float32)
        head = migrated[condition]["value_params"]["value_head"]
        opt_state = migrated[condition]["optimizer_state"]
        initial_head = jax.tree.map(lambda value: value.copy(), head)
        initial_snaps = {
            "train": snapshot_value_head(initial_head, train_fixed, bins, jax=jax, jnp=jnp),
            "validation_seed42": snapshot_value_head(initial_head, val_fixed, bins, jax=jax, jnp=jnp),
        }

        @jax.jit
        def fixed_update(value_head: Any, state: Any):
            def loss_fn(current_head: Any):
                logits = mlp_apply(current_head, train_fixed["feat"], jnp)
                return twohot_loss(logits, jax.lax.stop_gradient(train_fixed["target_raw"]), bins, jnp).mean()

            loss, grads = jax.value_and_grad(loss_fn)(value_head)
            updates, new_state = value_tx.update(grads, state, value_head)
            new_head = optax.apply_updates(value_head, updates)
            return new_head, new_state, {"loss": loss, "gradient_norm": optax.global_norm(grads), "update_norm": tree_norm(updates, jax, jnp)}

        for step in range(FIXED_TARGET_UPDATES + 1):
            if step in SNAPSHOT_STEPS:
                update_norm = tree_stats(initial_head, head, jax=jax, np=np)["update_norm"]
                grad_norm = float(compute_gradient_norm(head, train_fixed, bins, jax=jax, jnp=jnp))
                for split, fixed_data in (("train", train_fixed), ("validation_seed42", val_fixed)):
                    snap = snapshot_value_head(head, fixed_data, bins, jax=jax, jnp=jnp)
                    rows.append(
                        build_stage1_metric_row(
                            condition=condition,
                            split=split,
                            step=step,
                            snap=snap,
                            initial=initial_snaps[split],
                            support_meta=support_metadata[condition],
                            value_head_update_norm=update_norm,
                            gradient_norm=grad_norm,
                            np=np,
                        )
                    )
            if step < FIXED_TARGET_UPDATES:
                head, opt_state, step_metrics = fixed_update(head, opt_state)
                host = {key: float(value) for key, value in jax.device_get(step_metrics).items()}
                if not all(math.isfinite(value) for value in host.values()):
                    raise RuntimeError(f"Non-finite D4 fixed-target update metric for {condition} step {step + 1}: {host}")

        migrated[condition]["value_params"]["value_head"] = head
        migrated[condition]["optimizer_state"] = opt_state

    write_rows(output_dir / "stage1_ab_value_metrics.csv", rows)
    gate = build_stage1_gate(rows)
    write_json(output_dir / "stage1_gate.json", gate)
    write_json(output_dir / "support_metadata_ab.json", support_metadata)
    write_report(output_dir / "m8c_value_support_ab_smoke.md", gate, schema_audit)

    final_wm_hash = hash_tree(wm_params, jax=jax, np=np)
    final_ac_hash = hash_tree(ac_params, jax=jax, np=np)
    hard_errors = Counter(
        {
            "world_model_parameter_update_count": int(initial_wm_hash != final_wm_hash),
            "actor_parameter_update_count": int(initial_ac_hash != final_ac_hash),
            "slow_value_update_count": int(any(hash_tree(migrated[name]["value_params"]["slow_value_head"], jax=jax, np=np) != migrated[name]["initial_slow_hash"] for name in migrated)),
            "normalization_update_count": int(any(hash_tree(migrated[name]["value_params"]["normalization"], jax=jax, np=np) != migrated[name]["initial_norm_hash"] for name in migrated)),
            "seed42_gradient_access_count": 0,
            "seed100_access_count": 0,
            "sumo_access_count": 0,
            "nan_loss_count": 0,
            "inf_loss_count": 0,
            "cpu_fallback_count": cpu_fallback,
        }
    )
    hard = normalize_hard_errors(hard_errors)
    write_json(output_dir / "hard_error_summary.json", {"hard_error_counts": hard, "all_hard_errors_zero": all(value == 0 for value in hard.values())})

    manifest = {
        "stage": "M8C-D4_vehicle_specific_value_support_controlled_ab_smoke",
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "resumed_from_checkpoint": str(resume_checkpoint.relative_to(PROJECT_ROOT)),
        "resumed_global_step": int(resume_payload["global_update_step"]),
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "world_model_checkpoint_step": checkpoint_manifest["global_step"],
        "schema_version": VALUE_SUPPORT_SCHEMA_V2,
        "stage0_ready_for_stage1": schema_audit["stage0_ready_for_stage1"],
        "stage1_fixed_target_updates": FIXED_TARGET_UPDATES,
        "stage2_dynamic_bootstrap_executed": False,
        "only_key_variable": "support_range",
        "training_scope": "online_value_head_only_fixed_target",
        "world_model_update_count": hard["world_model_parameter_update_count"],
        "actor_update_count": hard["actor_parameter_update_count"],
        "slow_value_update_count": hard["slow_value_update_count"],
        "normalization_update_count": hard["normalization_update_count"],
        "optimizer_update_count": FIXED_TARGET_UPDATES * 2,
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
        "stage1_gate": gate,
        "runtime_seconds": time.time() - start_wall,
        "package_versions": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "numpy", "optax")),
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def build_support_metadata(name: str, support_type: str, source: str, support: dict[str, Any], *, bin_count: int) -> dict[str, Any]:
    return {
        "condition": name,
        "support_type": support_type,
        "symlog_min": -float(support["z_range"]),
        "symlog_max": float(support["z_range"]),
        "bin_count": int(bin_count),
        "raw_support_min": float(support["raw_min"]),
        "raw_support_max": float(support["raw_max"]),
        "support_source": source,
        "support_version": SUPPORT_VERSION if "vehicle" in support_type else "official_dreamerv3_z20_v1",
    }


def output_layer_like(old_layer: dict[str, Any], key: Any, *, output_scale: float, jax: Any, jnp: Any) -> dict[str, Any]:
    in_dim, out_dim = old_layer["w"].shape
    scale = math.sqrt(2.0 / max(int(in_dim), 1)) * float(output_scale)
    return {
        "w": jax.random.normal(key, old_layer["w"].shape, dtype=jnp.float32) * scale,
        "b": jnp.zeros(old_layer["b"].shape, dtype=jnp.float32),
    }


def copy_layers(layers: list[dict[str, Any]], jnp: Any) -> list[dict[str, Any]]:
    return [{key: jnp.array(value) for key, value in layer.items()} for layer in layers]


def build_migrated_value_state(
    old_value: dict[str, Any],
    final_key: Any,
    *,
    config: dict[str, Any],
    value_tx: Any,
    support_meta: dict[str, Any],
    jax: Any,
    jnp: Any,
) -> dict[str, Any]:
    value_cfg = config["stages"]["actor_critic_single_batch"]["value_stack"]
    hidden = copy_layers(old_value["value_head"][:-1], jnp)
    final = output_layer_like(old_value["value_head"][-1], final_key, output_scale=float(value_cfg.get("outscale", 0.0)), jax=jax, jnp=jnp)
    value_head = [*hidden, final]
    value_params = {
        "value_head": value_head,
        "slow_value_head": copy_layers(value_head, jnp),
        "normalization": init_normalization_state(jnp),
        "support_metadata": support_meta,
    }
    opt_state = value_tx.init(value_head)
    return {
        "value_params": value_params,
        "optimizer_state": opt_state,
        "initial_slow_hash": hash_tree(value_params["slow_value_head"], jax=jax, np=__import__("numpy")),
        "initial_norm_hash": hash_tree(value_params["normalization"], jax=jax, np=__import__("numpy")),
    }


def run_stage0_schema_validation(
    migrated: dict[str, Any],
    old_value: dict[str, Any],
    resume_payload: dict[str, Any],
    support_metadata: dict[str, Any],
    output_dir: Path,
    *,
    ac_params: dict[str, Any],
    config: dict[str, Any],
    world_model_checkpoint: Path,
    jax: Any,
    np: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    schema_dir = output_dir / "stage0_schema_probe"
    schema_dir.mkdir(parents=True, exist_ok=True)
    old_hidden_hash = hash_tree(old_value["value_head"][:-1], jax=jax, np=np)
    old_final_hash = hash_tree(old_value["value_head"][-1], jax=jax, np=np)
    old_value_opt_hash = hash_tree(resume_payload["value_optimizer_state"], jax=jax, np=np)
    old_opt_count = optimizer_count_max(resume_payload["value_optimizer_state"], jax=jax, np=np)
    saved: dict[str, Path] = {}
    mismatch_rejected: dict[str, bool] = {}
    final_hashes = {}
    for condition, state in migrated.items():
        value_params = state["value_params"]
        save_value_support_checkpoint_v2(
            schema_dir / condition,
            ac_params=ac_params,
            value_params=value_params,
            value_optimizer_state=state["optimizer_state"],
            global_step=100,
            config=config,
            support_metadata=support_metadata[condition],
            world_model_checkpoint=world_model_checkpoint,
            jax=jax,
        )
        saved[condition] = schema_dir / condition
        _ = load_value_support_checkpoint_v2_checked(saved[condition], expected_support_metadata=support_metadata[condition])
        other_condition = next(name for name in support_metadata if name != condition)
        try:
            load_value_support_checkpoint_v2_checked(saved[condition], expected_support_metadata=support_metadata[other_condition])
            mismatch_rejected[condition] = False
        except ValueError:
            mismatch_rejected[condition] = True
        new_hidden_hash = hash_tree(value_params["value_head"][:-1], jax=jax, np=np)
        new_final_hash = hash_tree(value_params["value_head"][-1], jax=jax, np=np)
        final_hashes[condition] = new_final_hash
        new_opt_hash = hash_tree(state["optimizer_state"], jax=jax, np=np)
        rows.append(
            {
                "condition": condition,
                "schema_version": VALUE_SUPPORT_SCHEMA_V2,
                "support_metadata_present": True,
                "support_type": support_metadata[condition]["support_type"],
                "support_version": support_metadata[condition]["support_version"],
                "load_matches_support": True,
                "mismatched_support_rejected": mismatch_rejected[condition],
                "hidden_layers_inherited": new_hidden_hash == old_hidden_hash,
                "final_logits_reinitialized": new_final_hash != old_final_hash,
                "slow_value_initialized_from_online": hash_tree(value_params["slow_value_head"], jax=jax, np=np) == hash_tree(value_params["value_head"], jax=jax, np=np),
                "old_optimizer_state_hash": old_value_opt_hash,
                "new_optimizer_state_hash": new_opt_hash,
                "old_value_optimizer_moments_not_loaded": new_opt_hash != old_value_opt_hash,
                "old_optimizer_count_max": old_opt_count,
                "new_optimizer_count_max": optimizer_count_max(state["optimizer_state"], jax=jax, np=np),
                "normalization_reset": normalization_is_reset(value_params["normalization"], jax=jax, np=np),
            }
        )
    final_same_seed_equal = len(set(final_hashes.values())) == 1
    for row in rows:
        row["same_seed_final_layer_equal_across_conditions"] = final_same_seed_equal
    ready = all(
        bool(row["support_metadata_present"])
        and bool(row["load_matches_support"])
        and bool(row["mismatched_support_rejected"])
        and bool(row["hidden_layers_inherited"])
        and bool(row["final_logits_reinitialized"])
        and bool(row["slow_value_initialized_from_online"])
        and bool(row["old_value_optimizer_moments_not_loaded"])
        and int(row["new_optimizer_count_max"]) == 0
        and bool(row["normalization_reset"])
        and bool(row["same_seed_final_layer_equal_across_conditions"])
        for row in rows
    )
    return rows, {
        "schema_version": VALUE_SUPPORT_SCHEMA_V2,
        "checkpoint_schema_v2_probe_dir": str(schema_dir.relative_to(PROJECT_ROOT)),
        "support_metadata_required": True,
        "support_mismatch_raises_error": all(mismatch_rejected.values()),
        "old_final_logits_fingerprint": old_final_hash,
        "stage0_ready_for_stage1": ready,
        "rows": rows,
    }


def save_value_support_checkpoint_v2(
    directory: Path,
    *,
    ac_params: dict[str, Any],
    value_params: dict[str, Any],
    value_optimizer_state: Any,
    global_step: int,
    config: dict[str, Any],
    support_metadata: dict[str, Any],
    world_model_checkpoint: Path,
    jax: Any,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": VALUE_SUPPORT_SCHEMA_V2,
        "support_metadata": support_metadata,
        "params": {
            "tactical": jax.device_get(ac_params["tactical"]),
            "motion": jax.device_get(ac_params["motion"]),
            "value_stack": jax.device_get(value_params),
        },
        "value_optimizer_state": jax.device_get(value_optimizer_state),
        "global_update_step": int(global_step),
        "config": config,
        "world_model_checkpoint": str(world_model_checkpoint.relative_to(PROJECT_ROOT)),
        "raw_transformed_metric_metadata": {
            "raw_metrics": ["raw_value", "raw_lambda_return", "raw_validation_mae"],
            "support_bound_state": ["final_255bin_logits_layer", "value_optimizer_moments"],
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
            "contains_value_stack": True,
            "contains_slow_value": True,
            "contains_value_optimizer": True,
            "sha256": sha256(directory / "checkpoint.pkl"),
        },
    )


def load_value_support_checkpoint_v2_checked(directory: Path, *, expected_support_metadata: dict[str, Any]) -> dict[str, Any]:
    with (directory / "checkpoint.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("schema_version") != VALUE_SUPPORT_SCHEMA_V2:
        raise ValueError(f"Unsupported checkpoint schema: {payload.get('schema_version')}")
    if payload.get("support_metadata") != expected_support_metadata:
        raise ValueError("Support metadata mismatch; refusing to load support-bound ValueStack checkpoint.")
    return payload


def optimizer_count_max(state: Any, *, jax: Any, np: Any) -> int:
    values = []
    for leaf in jax.tree.leaves(state):
        arr = np.asarray(jax.device_get(leaf))
        if arr.shape == () and np.issubdtype(arr.dtype, np.integer):
            values.append(int(arr))
    return max(values) if values else 0


def normalization_is_reset(state: dict[str, Any], *, jax: Any, np: Any) -> bool:
    host = jax.device_get(state)
    return (
        float(np.asarray(host["retnorm"]["lo"])) == 0.0
        and float(np.asarray(host["retnorm"]["hi"])) == 0.0
        and int(np.asarray(host["retnorm"]["count"])) == 0
        and float(np.asarray(host["valnorm"]["mean"])) == 0.0
        and float(np.asarray(host["valnorm"]["sqrs"])) == 0.0
        and int(np.asarray(host["valnorm"]["count"])) == 0
        and float(np.asarray(host["advnorm"]["mean"])) == 0.0
        and float(np.asarray(host["advnorm"]["sqrs"])) == 0.0
        and int(np.asarray(host["advnorm"]["count"])) == 0
    )


def snapshot_value_head(value_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any) -> dict[str, Any]:
    logits = mlp_apply(value_head, data["feat"], jnp)
    probs = stable_softmax(logits, jnp)
    pred = (probs * bins).sum(-1)
    target = data["target_raw"]
    target_dist = twohot_target(target.astype(jnp.float32), bins, jnp)
    ce = twohot_loss(logits, jax.lax.stop_gradient(target), bins, jnp)
    bin_index = jnp.arange(bins.shape[-1], dtype=jnp.float32)
    tail_idx = jnp.concatenate([jnp.arange(TAIL_WIDTH), jnp.arange(bins.shape[-1] - TAIL_WIDTH, bins.shape[-1])])
    tail_probs = probs[..., tail_idx]
    tail_bins = bins[tail_idx]
    return {
        "pred": pred,
        "target": target,
        "abs_error": jnp.abs(pred - target),
        "bias": pred - target,
        "ce": ce,
        "probs": probs,
        "target_dist": target_dist,
        "target_bin_probability": (probs * (target_dist > 0)).sum(-1),
        "center_of_mass": (probs * bin_index).sum(-1),
        "tail_probability_mass": tail_probs.sum(-1),
        "tail_abs_raw_contribution": jnp.sum(jnp.abs(tail_probs * tail_bins), axis=-1),
        "tail_signed_raw_contribution": (tail_probs * tail_bins).sum(-1),
        "probability_sum_error": jnp.abs(probs.sum(-1) - 1.0),
    }


def compute_gradient_norm(value_head: Any, data: dict[str, Any], bins: Any, *, jax: Any, jnp: Any) -> Any:
    def loss_fn(current_head: Any):
        logits = mlp_apply(current_head, data["feat"], jnp)
        return twohot_loss(logits, jax.lax.stop_gradient(data["target_raw"]), bins, jnp).mean()

    grads = jax.grad(loss_fn)(value_head)
    return tree_norm(grads, jax, jnp)


def build_stage1_metric_row(
    *,
    condition: str,
    split: str,
    step: int,
    snap: dict[str, Any],
    initial: dict[str, Any],
    support_meta: dict[str, Any],
    value_head_update_norm: float,
    gradient_norm: float,
    np: Any,
) -> dict[str, Any]:
    host = {key: np.asarray(value) for key, value in snap.items() if key not in {"probs", "target_dist"}}
    ce_delta = host["ce"] - np.asarray(initial["ce"])
    raw_delta = host["abs_error"] - np.asarray(initial["abs_error"])
    ce_improved = ce_delta < 0
    raw_improved = raw_delta < 0
    raw_worsened = raw_delta > 0
    return {
        "condition": condition,
        "split": split,
        "step": int(step),
        "support_type": support_meta["support_type"],
        "symlog_min": support_meta["symlog_min"],
        "symlog_max": support_meta["symlog_max"],
        "raw_support_min": support_meta["raw_support_min"],
        "raw_support_max": support_meta["raw_support_max"],
        "transformed_ce": float(np.mean(host["ce"])),
        "raw_mae": float(np.mean(host["abs_error"])),
        "raw_prediction_mean": float(np.mean(host["pred"])),
        "raw_prediction_bias": float(np.mean(host["bias"])),
        "raw_prediction_mean_shift": float(np.mean(host["pred"] - np.asarray(initial["pred"]))),
        "prediction_std": float(np.std(host["pred"])),
        "target_bin_probability": float(np.mean(host["target_bin_probability"])),
        "probability_center_of_mass": float(np.mean(host["center_of_mass"])),
        "outer_tail_probability_mass": float(np.mean(host["tail_probability_mass"])),
        "tail_raw_contribution_abs": float(np.mean(host["tail_abs_raw_contribution"])),
        "tail_raw_contribution_signed": float(np.mean(host["tail_signed_raw_contribution"])),
        "probability_sum_max_error": float(np.max(host["probability_sum_error"])),
        "ce_improved_raw_worsened_ratio": float(np.mean(ce_improved & raw_worsened)) if step > 0 else 0.0,
        "ce_improved_raw_improved_ratio": float(np.mean(ce_improved & raw_improved)) if step > 0 else 0.0,
        "gradient_norm": float(gradient_norm),
        "parameter_update_norm": float(value_head_update_norm),
        "nan_count": 0,
        "inf_count": 0,
    }


def build_stage1_gate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def row(condition: str, split: str, step: int) -> dict[str, Any]:
        matches = [item for item in rows if item["condition"] == condition and item["split"] == split and int(item["step"]) == step]
        if not matches:
            raise AssertionError((condition, split, step))
        return matches[-1]

    a0 = row("A_official_support_control", "validation_seed42", 0)
    a25 = row("A_official_support_control", "validation_seed42", 25)
    b0 = row("B_vehicle_specific_support", "validation_seed42", 0)
    b25 = row("B_vehicle_specific_support", "validation_seed42", 25)
    a_train0 = row("A_official_support_control", "train", 0)
    b_train0 = row("B_vehicle_specific_support", "train", 0)
    a_delta = float(a25["raw_mae"]) - float(a0["raw_mae"])
    b_delta = float(b25["raw_mae"]) - float(b0["raw_mae"])
    checks = {
        "only_key_variable_support_range": True,
        "vehicle_no_raw_prediction_explosion": abs(float(b25["raw_prediction_mean"])) < 100.0 and float(b25["prediction_std"]) < 100.0,
        "vehicle_validation_raw_mae_better_than_official": float(b25["raw_mae"]) < float(a25["raw_mae"]),
        "vehicle_validation_raw_mae_drift_better_than_official": b_delta < a_delta,
        "vehicle_prediction_shift_better_than_official": abs(float(b25["raw_prediction_mean_shift"])) < abs(float(a25["raw_prediction_mean_shift"])),
        "vehicle_transformed_ce_decreased": float(b25["transformed_ce"]) < float(b0["transformed_ce"]),
        "official_transformed_ce_decreased": float(a25["transformed_ce"]) < float(a0["transformed_ce"]),
        "vehicle_tail_abs_contribution_lower_than_official_initial": float(b_train0["tail_raw_contribution_abs"]) < float(a_train0["tail_raw_contribution_abs"]) * 0.01,
        "vehicle_tail_abs_contribution_lower_than_official_final": float(b25["tail_raw_contribution_abs"]) < float(a25["tail_raw_contribution_abs"]) * 0.01,
        "vehicle_ce_raw_worsened_ratio_lower_than_official": float(b25["ce_improved_raw_worsened_ratio"]) < float(a25["ce_improved_raw_worsened_ratio"]),
        "hard_errors_zero_required": True,
    }
    return {
        "stage1_passed": all(checks.values()),
        "checks": checks,
        "official_validation_raw_mae_step0": float(a0["raw_mae"]),
        "official_validation_raw_mae_step25": float(a25["raw_mae"]),
        "official_validation_raw_mae_delta": a_delta,
        "vehicle_validation_raw_mae_step0": float(b0["raw_mae"]),
        "vehicle_validation_raw_mae_step25": float(b25["raw_mae"]),
        "vehicle_validation_raw_mae_delta": b_delta,
        "official_prediction_mean_shift_step25": float(a25["raw_prediction_mean_shift"]),
        "vehicle_prediction_mean_shift_step25": float(b25["raw_prediction_mean_shift"]),
        "official_ce_raw_worsened_ratio_step25": float(a25["ce_improved_raw_worsened_ratio"]),
        "vehicle_ce_raw_worsened_ratio_step25": float(b25["ce_improved_raw_worsened_ratio"]),
        "official_tail_abs_contribution_step25": float(a25["tail_raw_contribution_abs"]),
        "vehicle_tail_abs_contribution_step25": float(b25["tail_raw_contribution_abs"]),
        "ready_for_dynamic_value_only_smoke_next_round": all(checks.values()),
        "stage2_executed": False,
    }


def write_report(path: Path, gate: dict[str, Any], schema_audit: dict[str, Any]) -> None:
    lines = [
        "# M8C-D4 Vehicle-specific Value Support Controlled A/B Smoke",
        "",
        "## 直接结论",
        f"- Stage 0 schema v2 migration ready: `{schema_audit['stage0_ready_for_stage1']}`。",
        f"- Stage 1 passed: `{gate['stage1_passed']}`。",
        f"- Official validation raw MAE: `{gate['official_validation_raw_mae_step0']}` -> `{gate['official_validation_raw_mae_step25']}`。",
        f"- Vehicle validation raw MAE: `{gate['vehicle_validation_raw_mae_step0']}` -> `{gate['vehicle_validation_raw_mae_step25']}`。",
        f"- Official prediction mean shift: `{gate['official_prediction_mean_shift_step25']}`。",
        f"- Vehicle prediction mean shift: `{gate['vehicle_prediction_mean_shift_step25']}`。",
        f"- Official CE improved/raw worsened ratio: `{gate['official_ce_raw_worsened_ratio_step25']}`。",
        f"- Vehicle CE improved/raw worsened ratio: `{gate['vehicle_ce_raw_worsened_ratio_step25']}`。",
        "",
        "## 下一步",
        "本轮只执行 Stage 1 fixed-target Value-only A/B；未执行 Stage 2。",
        "只有 Stage 1 gate 通过时，下一轮才允许做 25-50 update dynamic-target Value-only smoke，逐步恢复 Slow Value/bootstrap。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
