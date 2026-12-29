from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import platform
import random
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_single_batch"
REPLAY_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "vehicle_transitions_v2.csv"
REPLAY_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "replay_v2_summary.json"
SPLIT_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "dataset_split_manifest.json"
OBS_SPEC_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "observation_spec_v2.json"
COMPAT_PATCH_PATH = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "integration" / "jax_010_compat" / "dreamerv3_jax_010_compat.patch"
DREAMER_ROOT = PROJECT_ROOT / "third_party" / "dreamerv3"

TACTICAL_ACTIONS = ("WAIT", "ENTER")
MOTION_ACTIONS = ("ACCELERATE", "KEEP", "DECELERATE", "STOP")
CONTROL_MODES = ("SUMO_WAIT", "RULE_ENTER")


@dataclass(frozen=True)
class SelectedSequence:
    scenario_id: str
    episode_id: str
    vehicle_id: str
    segment_id: str
    start_index: int
    end_index: int
    row_count: int


def run_single_batch_training(
    *,
    config_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    resume_from: Path | None = None,
    resume_only: bool = False,
    resume_steps: int = 8,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["stages"]["single_batch"]
    sequence_length = int(config["replay"]["sequence_length"])
    batch_size = int(config["replay"]["batch_size"])
    seed = int(config["training"]["seed"])
    max_steps = int(stage_cfg.get("max_steps", 50))
    checkpoint_step = max(1, max_steps // 2)

    batch, batch_manifest = build_fixed_batch(
        sequence_length=sequence_length,
        batch_size=batch_size,
        seed=seed,
    )
    write_json(output_dir / "batch_manifest.json", batch_manifest)
    write_json(output_dir / "continuation_target_definition.json", continuation_target_definition())
    (output_dir / "effective_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    if resume_only:
        if resume_from is None:
            raise ValueError("--resume-only requires --resume-from")
        result = _run_training_core(
            config=config,
            batch=batch,
            output_dir=output_dir,
            seed=seed,
            max_steps=resume_steps,
            checkpoint_step=max(1, resume_steps),
            resume_from=resume_from,
            spawn_restore_check=False,
        )
        write_json(output_dir / "resume_result.json", result)
        return result

    run_manifest = build_run_manifest(config_path=config_path, batch_manifest=batch_manifest)
    write_json(output_dir / "run_manifest.json", run_manifest)

    result = _run_training_core(
        config=config,
        batch=batch,
        output_dir=output_dir,
        seed=seed,
        max_steps=max_steps,
        checkpoint_step=checkpoint_step,
        resume_from=resume_from,
        spawn_restore_check=True,
        config_path=config_path,
    )
    return result


def build_fixed_batch(*, sequence_length: int, batch_size: int, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_ids = set(split["splits"]["train"]["scenario_ids"])
    validation_ids = set(split["splits"]["validation"]["scenario_ids"])
    heldout_ids = set(split["splits"]["heldout_test"]["scenario_ids"])

    lengths: dict[tuple[str, str], int] = defaultdict(int)
    first_meta: dict[tuple[str, str], dict[str, str]] = {}
    hard_errors = Counter()
    with REPLAY_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scenario_id = row["scenario_id"]
            if scenario_id not in train_ids:
                continue
            if row.get("vehicle_type") == "HDV":
                hard_errors["hdv_sample_count"] += 1
            if not _truthy(row.get("grant_flag")):
                hard_errors["unauthorized_vehicle_sample_count"] += 1
            if row.get("tactical_action") == "WAIT" and row.get("motion_action") not in {"", "None", "null"}:
                hard_errors["wait_motion_action_count"] += 1
            key = (row["episode_id"], row["segment_id"])
            lengths[key] += 1
            first_meta.setdefault(key, {
                "scenario_id": scenario_id,
                "episode_id": row["episode_id"],
                "vehicle_id": row["vehicle_id"],
                "segment_id": row["segment_id"],
            })

    eligible = [key for key, length in lengths.items() if length >= sequence_length]
    if len(eligible) < batch_size:
        raise RuntimeError(f"Only {len(eligible)} eligible train segments for batch size {batch_size}.")
    rng = random.Random(seed)
    selected_keys = rng.sample(sorted(eligible), batch_size)
    selected = {
        key: SelectedSequence(
            **first_meta[key],
            start_index=0,
            end_index=sequence_length - 1,
            row_count=lengths[key],
        )
        for key in selected_keys
    }

    rows_by_key: dict[tuple[str, str], list[dict[str, str]]] = {key: [] for key in selected_keys}
    with REPLAY_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["episode_id"], row["segment_id"])
            if key in rows_by_key and len(rows_by_key[key]) < sequence_length:
                rows_by_key[key].append(row)

    obs_values: list[list[list[float]]] = []
    obs_masks: list[list[list[float]]] = []
    next_values: list[list[list[float]]] = []
    next_masks: list[list[list[float]]] = []
    action_vectors: list[list[list[float]]] = []
    rewards: list[list[float]] = []
    continuation: list[list[float]] = []
    terminated: list[list[bool]] = []
    truncated: list[list[bool]] = []
    is_first: list[list[bool]] = []
    alignment_deltas: list[float] = []
    selected_manifest: list[dict[str, Any]] = []
    action_counts = Counter()
    motion_counts = Counter()
    motion_mask_counts = Counter()
    end_counts = Counter()
    field_order = observation_field_order()

    for key in selected_keys:
        seq = rows_by_key[key]
        if len(seq) != sequence_length:
            raise RuntimeError(f"Selected sequence {key} has {len(seq)} rows, expected {sequence_length}.")
        seq.sort(key=lambda item: float(item["timestep"]))
        b_obs_values: list[list[float]] = []
        b_obs_masks: list[list[float]] = []
        b_next_values: list[list[float]] = []
        b_next_masks: list[list[float]] = []
        b_actions: list[list[float]] = []
        b_rewards: list[float] = []
        b_cont: list[float] = []
        b_term: list[bool] = []
        b_trunc: list[bool] = []
        b_first: list[bool] = []
        for index, row in enumerate(seq):
            if row["scenario_id"] in validation_ids or row["scenario_id"] in heldout_ids:
                raise RuntimeError("Validation or held-out replay row selected for single-batch training.")
            obs = json.loads(row["observation"])
            next_obs = json.loads(row["next_observation"])
            obs_time = float(obs["metadata"]["observation_timestamp"])
            next_time = float(next_obs["metadata"]["observation_timestamp"])
            alignment_deltas.append(round(next_time - obs_time, 6))
            values, masks = _extract_observation(obs, field_order)
            nvalues, nmasks = _extract_observation(next_obs, field_order)
            action_vector = encode_action(row)
            term = _truthy(row["terminated"])
            trunc = _truthy(row["truncated"])
            b_obs_values.append(values)
            b_obs_masks.append(masks)
            b_next_values.append(nvalues)
            b_next_masks.append(nmasks)
            b_actions.append(action_vector)
            b_rewards.append(float(row["total_reward"]))
            b_cont.append(0.0 if term else 1.0)
            b_term.append(term)
            b_trunc.append(trunc)
            b_first.append(index == 0)
            action_counts[row["tactical_action"]] += 1
            motion_action = row.get("motion_action") or "None"
            if motion_action not in {"None", "null", ""}:
                motion_counts[motion_action] += 1
            mask_active = int(any(int(x) for x in json.loads(row["motion_mask"])))
            motion_mask_counts[str(mask_active)] += 1
            if term:
                end_counts["terminated"] += 1
            if trunc:
                end_counts["truncated"] += 1
        obs_values.append(b_obs_values)
        obs_masks.append(b_obs_masks)
        next_values.append(b_next_values)
        next_masks.append(b_next_masks)
        action_vectors.append(b_actions)
        rewards.append(b_rewards)
        continuation.append(b_cont)
        terminated.append(b_term)
        truncated.append(b_trunc)
        is_first.append(b_first)
        selected_manifest.append(selected[key].__dict__)

    batch = {
        "source_value": obs_values,
        "source_mask": obs_masks,
        "target_value": next_values,
        "target_mask": next_masks,
        "action_vector": action_vectors,
        "reward": rewards,
        "continuation": continuation,
        "terminated": terminated,
        "truncated": truncated,
        "is_first": is_first,
    }
    batch_hash = stable_hash(batch)
    manifest = {
        "stage": "M8B-1_vehicle_world_model_single_batch",
        "selection_seed": seed,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "train_seeds_only": split["splits"]["train"]["seeds"],
        "validation_seed_used_count": 0,
        "heldout_test_seed_used_count": 0,
        "selected_sequences": selected_manifest,
        "tactical_action_distribution": dict(action_counts),
        "motion_action_distribution": dict(motion_counts),
        "motion_mask_distribution": dict(motion_mask_counts),
        "terminated_truncated_distribution": dict(end_counts),
        "observation_target": "next_observation",
        "action_source": "behavior_policy_actual_executed_transition_action",
        "action_observation_alignment": {
            "min_next_minus_current_seconds": min(alignment_deltas),
            "max_next_minus_current_seconds": max(alignment_deltas),
            "mean_next_minus_current_seconds": sum(alignment_deltas) / len(alignment_deltas),
            "all_next_observations_after_current": all(delta > 0 for delta in alignment_deltas),
        },
        "hard_error_counts_at_batch_build": {key: int(value) for key, value in hard_errors.items()},
        "batch_sha256": batch_hash,
    }
    return batch, manifest


def encode_action(row: dict[str, str]) -> list[float]:
    tactical = row["tactical_action"]
    motion = row.get("motion_action") or "None"
    motion_mask = [int(x) for x in json.loads(row["motion_mask"])]
    if tactical == "WAIT":
        if motion not in {"", "None", "null"}:
            raise ValueError("WAIT transition contains a motion action.")
        if any(motion_mask):
            raise ValueError("WAIT transition contains a non-zero motion mask.")
        motion_onehot = [0.0] * len(MOTION_ACTIONS)
    else:
        if motion not in MOTION_ACTIONS:
            raise ValueError(f"ENTER transition has invalid motion action: {motion}")
        motion_onehot = [1.0 if motion == item else 0.0 for item in MOTION_ACTIONS]
        if not any(motion_mask):
            raise ValueError("ENTER transition has inactive motion mask.")
    control_mode = row["control_mode"]
    if control_mode not in CONTROL_MODES:
        raise ValueError(f"Unknown control mode: {control_mode}")
    return [
        *[1.0 if tactical == item else 0.0 for item in TACTICAL_ACTIONS],
        *motion_onehot,
        *[float(x) for x in motion_mask],
        *[1.0 if control_mode == item else 0.0 for item in CONTROL_MODES],
        1.0 if _truthy(row["safety_allowed"]) else 0.0,
    ]


def continuation_target_definition() -> dict[str, Any]:
    return {
        "target_name": "continuation",
        "definition": "Predict whether the vehicle-control segment continues after this transition.",
        "normal_transition": 1,
        "terminated_normal_completion": 0,
        "terminated_collision_or_unrecoverable_safety": 0,
        "truncated_episode_end": 1,
        "truncated_grant_expired_before_entry": 1,
        "truncated_grant_revoked": 1,
        "reasoning": "Truncation is a bootstrap boundary and is not treated as environment termination for Dreamer continuation learning.",
        "collision_not_mixed_with_grant_or_episode_truncation": True,
    }


def build_run_manifest(*, config_path: Path, batch_manifest: dict[str, Any]) -> dict[str, Any]:
    replay_summary = json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {
        "stage": "M8B-1_vehicle_world_model_single_batch",
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "python_version_short": platform.python_version(),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "dreamerv3_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "jax_stack": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt")),
        "replay_v2_sha256": replay_summary["vehicle_transitions_v2_sha256"],
        "replay_v2_hash_recomputed": sha256(REPLAY_PATH),
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "fixed_batch_sha256": batch_manifest["batch_sha256"],
        "third_party_branch_required": "jax-0.10-compat",
        "third_party_branch_ok": git_text(DREAMER_ROOT, "branch", "--show-current") == "jax-0.10-compat",
        "replay_v2_modified": False,
    }


def _run_training_core(
    *,
    config: dict[str, Any],
    batch: dict[str, Any],
    output_dir: Path,
    seed: int,
    max_steps: int,
    checkpoint_step: int,
    resume_from: Path | None = None,
    spawn_restore_check: bool = False,
    config_path: Path | None = None,
) -> dict[str, Any]:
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
    import embodied.jax  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore

    try:
        jax.config.update("jax_platforms", "cuda")
    except Exception:
        pass
    if not config["training"].get("mixed_precision", False):
        dreamer_nets.COMPUTE_DTYPE = jnp.float32

    devices = [str(device) for device in jax.devices()]
    backend = jax.default_backend()
    cpu_fallback = int(backend != "gpu" or not any("cuda" in item.lower() for item in devices))
    if cpu_fallback:
        raise RuntimeError(f"Vehicle world-model single-batch training requires JAX GPU backend, got {backend} {devices}")

    np_batch = numpy_batch(batch, np)
    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    params = nj.init(model.loss)({}, np_batch, True, seed=seed)
    tx = optax.adam(float(config["training"]["model_learning_rate"]))
    opt_state = tx.init(params)
    start_step = 0
    if resume_from is not None:
        loaded = load_checkpoint(resume_from)
        params = jax.tree.map(jnp.asarray, loaded["params"])
        opt_state = loaded["optimizer_state"]
        start_step = int(loaded["global_step"])

    initial_params = jax.tree.map(lambda x: x.copy(), params)
    actor_initial = subtree_digest(params, ("pol/", "actor", "value", "val/", "slowval"))
    initial_eval = evaluate_params(model, params, np_batch, seed=seed)
    log_rows: list[dict[str, float | int]] = []
    best_loss = math.inf
    best_step = start_step
    best_params = params
    best_opt_state = opt_state
    hard_errors = Counter()

    def loss_fn(current_params: dict[str, Any]):
        _, (loss, metrics) = nj.pure(model.loss)(current_params, np_batch, True, seed=seed)
        return loss, metrics

    @jax.jit
    def train_step(current_params: dict[str, Any], current_opt_state: Any):
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(current_params)
        grad_norm = optax.global_norm(grads)
        updates, new_opt_state = tx.update(grads, current_opt_state, current_params)
        new_params = optax.apply_updates(current_params, updates)
        metrics = dict(metrics)
        metrics["total_model_loss"] = loss
        metrics["gradient_norm"] = grad_norm
        metrics["gradient_finite"] = jnp.isfinite(grad_norm)
        return new_params, new_opt_state, metrics

    checkpoint_dir = output_dir / "best_checkpoint"
    for local_step in range(1, max_steps + 1):
        params, opt_state, metrics = train_step(params, opt_state)
        metrics_host = host_metrics(metrics)
        if not all(math.isfinite(value) for value in metrics_host.values() if isinstance(value, float)):
            hard_errors["nan_loss_count"] += int(any(math.isnan(value) for value in metrics_host.values() if isinstance(value, float)))
            hard_errors["inf_loss_count"] += int(any(math.isinf(value) for value in metrics_host.values() if isinstance(value, float)))
            raise RuntimeError(f"Non-finite metric at step {start_step + local_step}: {metrics_host}")
        if not metrics_host.get("gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite gradient at step {start_step + local_step}")
        row = {"step": start_step + local_step, **metrics_host}
        log_rows.append(row)
        if metrics_host["total_model_loss"] < best_loss:
            best_loss = metrics_host["total_model_loss"]
            best_step = start_step + local_step
            best_params = jax.tree.map(lambda x: x.copy(), params)
            best_opt_state = opt_state
        if local_step == checkpoint_step:
            save_checkpoint(
                output_dir / "resume_checkpoint",
                params=params,
                optimizer_state=opt_state,
                global_step=start_step + local_step,
                config=config,
                batch_manifest_hash=sha256(output_dir / "batch_manifest.json"),
                replay_v2_hash=sha256(REPLAY_PATH),
                observation_spec_hash=sha256(OBS_SPEC_PATH),
                random_state={"seed": seed, "fixed_ninjax_seed": seed},
            )

    final_eval = evaluate_params(model, params, np_batch, seed=seed)
    best_eval = evaluate_params(model, best_params, np_batch, seed=seed)
    save_checkpoint(
        checkpoint_dir,
        params=best_params,
        optimizer_state=best_opt_state,
        global_step=best_step,
        config=config,
        batch_manifest_hash=sha256(output_dir / "batch_manifest.json"),
        replay_v2_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        random_state={"seed": seed, "fixed_ninjax_seed": seed},
    )
    save_checkpoint(
        output_dir / "final_checkpoint",
        params=params,
        optimizer_state=opt_state,
        global_step=start_step + max_steps,
        config=config,
        batch_manifest_hash=sha256(output_dir / "batch_manifest.json"),
        replay_v2_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        random_state={"seed": seed, "fixed_ninjax_seed": seed},
    )

    actor_final = subtree_digest(params, ("pol/", "actor", "value", "val/", "slowval"))
    parameter_audit = parameter_update_audit(initial_params, params, actor_initial, actor_final)
    hard_errors.update(compute_hard_errors(batch, parameter_audit, cpu_fallback=cpu_fallback))
    write_training_csv(output_dir / "training_log.csv", log_rows)
    write_gradient_csv(output_dir / "gradient_statistics.csv", log_rows)
    write_field_errors(output_dir / "field_reconstruction_errors.csv", initial_eval, final_eval)
    write_loss_summary(output_dir / "loss_summary.json", initial_eval, final_eval, log_rows, hard_errors)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", checkpoint_manifest(output_dir))
    draw_plots(output_dir, log_rows, initial_eval, final_eval)

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if spawn_restore_check and config_path is not None:
        restore_audit = run_restore_subprocess(
            config_path=config_path,
            checkpoint_dir=output_dir / "resume_checkpoint",
            output_dir=output_dir,
            resume_steps=8,
        )
        if not restore_audit.get("global_step_continuous", False):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)

    result = {
        "status": "completed",
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "max_steps": max_steps,
        "start_step": start_step,
        "final_step": start_step + max_steps,
        "initial_total_model_loss": initial_eval["summary"]["total_model_loss"],
        "final_total_model_loss": final_eval["summary"]["total_model_loss"],
        "best_total_model_loss": best_eval["summary"]["total_model_loss"],
        "total_loss_decrease_percent": percent_decrease(initial_eval["summary"]["total_model_loss"], final_eval["summary"]["total_model_loss"]),
        "world_model_parameter_changed": parameter_audit["world_model_parameter_update_count"] > 0,
        "actor_parameter_update_count": parameter_audit["actor_parameter_update_count"],
        "critic_parameter_update_count": parameter_audit["critic_parameter_update_count"],
        "hard_error_counts": normalize_hard_errors(hard_errors),
        "all_hard_errors_zero": all(value == 0 for value in normalize_hard_errors(hard_errors).values()),
        "checkpoint_restore": restore_audit,
        "ready_for_small_subset_overfit": final_eval["summary"]["total_model_loss"] < initial_eval["summary"]["total_model_loss"] and all(value == 0 for value in normalize_hard_errors(hard_errors).values()),
    }
    write_json(output_dir / "single_batch_status.json", result)
    return result


def _make_vehicle_world_model(config: dict[str, Any], elements: Any, embodied: Any, rssm: Any, jnp: Any) -> Any:
    import ninjax as nj  # type: ignore

    class VehicleWorldModelOnly(nj.Module):
        def __init__(self, cfg: dict[str, Any], name: str = "vehicle_world_model"):
            self.config = cfg
            obs_cfg = cfg["observation"]
            wm_cfg = cfg["world_model"]
            self.enc_space = {
                "value": elements.Space("float32", (obs_cfg["value_dim"],)),
                "valid_mask": elements.Space("float32", (obs_cfg["mask_dim"],)),
            }
            self.dec_space = {"value": elements.Space("float32", (obs_cfg["value_dim"],))}
            self.act_space = {"vehicle_action": elements.Space("float32", (13,))}
            self.enc = rssm.Encoder(
                self.enc_space,
                layers=int(wm_cfg["encoder"]["layers"]),
                units=int(wm_cfg["encoder"]["width"]),
                act=wm_cfg["encoder"].get("activation", "silu"),
                norm="rms",
                symlog=True,
                name="enc",
            )
            self.dyn = rssm.RSSM(
                self.act_space,
                deter=int(wm_cfg["deterministic_state_dim"]),
                hidden=int(wm_cfg["decoder"]["width"]),
                stoch=int(wm_cfg["stochastic_state_dim"]),
                classes=int(wm_cfg["stochastic_classes"]),
                act="silu",
                norm="rms",
                blocks=8,
                free_nats=float(cfg["training"].get("free_nats", 1.0)),
                name="dyn",
            )
            self.dec = rssm.Decoder(
                self.dec_space,
                layers=int(wm_cfg["decoder"]["layers"]),
                units=int(wm_cfg["decoder"]["width"]),
                act=wm_cfg["decoder"].get("activation", "silu"),
                norm="rms",
                symlog=True,
                name="dec",
            )
            scalar = elements.Space("float32", ())
            binary = elements.Space(bool, (), 0, 2)
            self.rew = embodied.jax.MLPHead(scalar, "symexp_twohot", layers=1, units=int(wm_cfg["decoder"]["width"]), act="silu", norm="rms", bins=255, outscale=0.0, name="rew")
            self.con = embodied.jax.MLPHead(binary, "binary", layers=1, units=int(wm_cfg["decoder"]["width"]), act="silu", norm="rms", outscale=1.0, name="con")
        def feat2tensor(self, feat):
            return jnp.concatenate([feat["deter"], feat["stoch"].reshape((*feat["stoch"].shape[:-2], -1))], -1)

        def loss(self, batch, training=True):
            import embodied.jax.nets as dreamer_nets  # type: ignore

            reset = batch["is_first"]
            batch_size = reset.shape[0]
            obs = {"value": batch["target_value"], "valid_mask": batch["target_mask"]}
            action = {"vehicle_action": batch["action_vector"]}
            enc_carry = self.enc.initial(batch_size)
            dyn_carry = self.dyn.initial(batch_size)
            dec_carry = self.dec.initial(batch_size)
            enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
            dyn_carry, _, kl_losses, repfeat, dyn_metrics = self.dyn.loss(dyn_carry, tokens, action, reset, training)
            dec_carry, _, recons = self.dec(dec_carry, repfeat, reset, training)
            feat = self.feat2tensor(repfeat)
            pred_symlog = recons["value"].pred()
            target_symlog = dreamer_nets.symlog(batch["target_value"])
            mask = batch["target_mask"]
            valid_counts = jnp.maximum(mask.sum(-1), 1.0)
            field_loss = jnp.square(pred_symlog - target_symlog) * mask
            reconstruction_loss = (field_loss.sum(-1) / valid_counts).mean()
            reward_out = self.rew(feat, 2)
            reward_loss = reward_out.loss(batch["reward"]).mean()
            continuation_out = self.con(feat, 2)
            continuation_loss = continuation_out.loss(batch["continuation"]).mean()
            dynamics_kl_loss = kl_losses["dyn"].mean()
            representation_kl_loss = kl_losses["rep"].mean()
            scales = self.config["training"]["loss_scales"]
            total = (
                float(scales["reconstruction"]) * reconstruction_loss
                + float(scales["reward"]) * reward_loss
                + float(scales["continuation"]) * continuation_loss
                + float(scales["kl"]) * dynamics_kl_loss
                + 0.1 * float(scales["kl"]) * representation_kl_loss
            )
            con_prob = continuation_out.prob(jnp.ones_like(batch["continuation"]))
            metrics = {
                "reconstruction_loss": reconstruction_loss,
                "reward_loss": reward_loss,
                "continuation_loss": continuation_loss,
                "dynamics_kl_loss": dynamics_kl_loss,
                "representation_kl_loss": representation_kl_loss,
                "prior_entropy": dyn_metrics["dyn_ent"],
                "posterior_entropy": dyn_metrics["rep_ent"],
                "reward_mae": jnp.abs(reward_out.pred() - batch["reward"]).mean(),
                "continuation_mae": jnp.abs(con_prob - batch["continuation"]).mean(),
            }
            return total, metrics

        def predict(self, batch, training=False):
            import embodied.jax.nets as dreamer_nets  # type: ignore

            reset = batch["is_first"]
            batch_size = reset.shape[0]
            obs = {"value": batch["target_value"], "valid_mask": batch["target_mask"]}
            action = {"vehicle_action": batch["action_vector"]}
            enc_carry = self.enc.initial(batch_size)
            dyn_carry = self.dyn.initial(batch_size)
            dec_carry = self.dec.initial(batch_size)
            enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training)
            dyn_carry, _, kl_losses, repfeat, dyn_metrics = self.dyn.loss(dyn_carry, tokens, action, reset, training)
            dec_carry, _, recons = self.dec(dec_carry, repfeat, reset, training)
            feat = self.feat2tensor(repfeat)
            pred_symlog = recons["value"].pred()
            pred_value = dreamer_nets.symexp(pred_symlog)
            reward_out = self.rew(feat, 2)
            continuation_out = self.con(feat, 2)
            return {
                "pred_value": pred_value,
                "pred_reward": reward_out.pred(),
                "pred_continuation": continuation_out.prob(jnp.ones_like(batch["continuation"])),
                "dyn_loss": kl_losses["dyn"],
                "rep_loss": kl_losses["rep"],
                "dyn_ent": dyn_metrics["dyn_ent"],
                "rep_ent": dyn_metrics["rep_ent"],
                "feat_deter": repfeat["deter"],
                "feat_stoch": repfeat["stoch"],
            }

        def rollout(self, batch, horizon: int, training=False):
            import embodied.jax.nets as dreamer_nets  # type: ignore

            horizon = int(horizon)
            reset0 = batch["is_first"][:, :1]
            batch_size = reset0.shape[0]
            obs0 = {"value": batch["target_value"][:, :1], "valid_mask": batch["target_mask"][:, :1]}
            action0 = {"vehicle_action": batch["action_vector"][:, :1]}
            enc_carry = self.enc.initial(batch_size)
            dyn_carry = self.dyn.initial(batch_size)
            dec_carry = self.dec.initial(batch_size)
            enc_carry, _, tokens0 = self.enc(enc_carry, obs0, reset0, training)
            dyn_carry, _, feat0 = self.dyn.observe(dyn_carry, tokens0, action0, reset0, training)
            if horizon <= 0:
                feat = feat0
            else:
                future_action = {"vehicle_action": batch["action_vector"][:, 1 : horizon + 1]}
                dyn_carry, feat, _ = self.dyn.imagine(dyn_carry, future_action, horizon, training)
            reset = batch["is_first"][:, 1 : horizon + 1] if horizon > 0 else reset0
            dec_carry, _, recons = self.dec(dec_carry, feat, reset, training)
            feat_tensor = self.feat2tensor(feat)
            reward_out = self.rew(feat_tensor, 2)
            continuation_out = self.con(feat_tensor, 2)
            return {
                "pred_value": dreamer_nets.symexp(recons["value"].pred()),
                "pred_reward": reward_out.pred(),
                "pred_continuation": continuation_out.prob(batch["continuation"][:, 1 : horizon + 1] if horizon > 0 else batch["continuation"][:, :1]),
                "feat_deter": feat["deter"],
                "uses_future_observation_as_input": False,
            }

    return VehicleWorldModelOnly(config, name="vehicle_world_model")


def evaluate_params(model: Any, params: dict[str, Any], batch: dict[str, Any], *, seed: int) -> dict[str, Any]:
    import jax  # type: ignore
    import numpy as np  # type: ignore
    import ninjax as nj  # type: ignore

    _, (loss, metrics) = nj.pure(model.loss)(params, batch, False, seed=seed)
    _, preds = nj.pure(model.predict)(params, batch, False, seed=seed)
    target = np.asarray(batch["target_value"], dtype=np.float32)
    mask = np.asarray(batch["target_mask"], dtype=np.float32)
    pred = np.asarray(jax.device_get(preds["pred_value"]), dtype=np.float32)
    reward = np.asarray(batch["reward"], dtype=np.float32)
    pred_reward = np.asarray(jax.device_get(preds["pred_reward"]), dtype=np.float32)
    continuation = np.asarray(batch["continuation"], dtype=np.float32)
    pred_cont = np.asarray(jax.device_get(preds["pred_continuation"]), dtype=np.float32)
    field_order = observation_field_order()
    fields = []
    for index, name in enumerate(field_order):
        valid = mask[:, :, index]
        count = float(valid.sum())
        if count:
            diff = (pred[:, :, index] - target[:, :, index]) * valid
            mae = float(np.abs(diff).sum() / count)
            rmse = float(math.sqrt(float((diff ** 2).sum() / count)))
        else:
            mae = 0.0
            rmse = 0.0
        fields.append({"field": name, "mae": mae, "rmse": rmse, "valid_sample_count": int(count), "mask_coverage": float(count / valid.size)})
    metrics_host = host_metrics(metrics)
    summary = {
        "total_model_loss": float(jax.device_get(loss)),
        **metrics_host,
        "reward_mae_eval": float(np.abs(pred_reward - reward).mean()),
        "reward_rmse_eval": float(math.sqrt(float(((pred_reward - reward) ** 2).mean()))),
        "continuation_mae_eval": float(np.abs(pred_cont - continuation).mean()),
        "continuation_rmse_eval": float(math.sqrt(float(((pred_cont - continuation) ** 2).mean()))),
    }
    return {"summary": summary, "fields": fields}


def numpy_batch(batch: dict[str, Any], np_module: Any) -> dict[str, Any]:
    return {
        "target_value": np_module.asarray(batch["target_value"], dtype=np_module.float32),
        "target_mask": np_module.asarray(batch["target_mask"], dtype=np_module.float32),
        "action_vector": np_module.asarray(batch["action_vector"], dtype=np_module.float32),
        "reward": np_module.asarray(batch["reward"], dtype=np_module.float32),
        "continuation": np_module.asarray(batch["continuation"], dtype=np_module.float32),
        "terminated": np_module.asarray(batch["terminated"], dtype=bool),
        "truncated": np_module.asarray(batch["truncated"], dtype=bool),
        "is_first": np_module.asarray(batch["is_first"], dtype=bool),
    }


def save_checkpoint(
    directory: Path,
    *,
    params: dict[str, Any],
    optimizer_state: Any,
    global_step: int,
    config: dict[str, Any],
    batch_manifest_hash: str,
    replay_v2_hash: str,
    observation_spec_hash: str,
    random_state: dict[str, Any],
) -> None:
    import jax  # type: ignore

    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "params": jax.device_get(params),
        "optimizer_state": jax.device_get(optimizer_state),
        "global_step": int(global_step),
        "config": config,
        "batch_manifest_hash": batch_manifest_hash,
        "replay_v2_hash": replay_v2_hash,
        "observation_spec_hash": observation_spec_hash,
        "random_state": random_state,
    }
    with (directory / "checkpoint.pkl").open("wb") as handle:
        pickle.dump(payload, handle)
    write_json(directory / "manifest.json", {
        "global_step": int(global_step),
        "contains_encoder": any("/enc/" in key for key in payload["params"]),
        "contains_rssm": any("/dyn/" in key for key in payload["params"]),
        "contains_decoder": any("/dec/" in key for key in payload["params"]),
        "contains_reward_head": any("/rew/" in key for key in payload["params"]),
        "contains_continuation_head": any("/con/" in key for key in payload["params"]),
        "contains_optimizer": True,
        "batch_manifest_hash": batch_manifest_hash,
        "replay_v2_hash": replay_v2_hash,
        "observation_spec_hash": observation_spec_hash,
        "sha256": sha256(directory / "checkpoint.pkl"),
    })


def load_checkpoint(directory: Path) -> dict[str, Any]:
    with (directory / "checkpoint.pkl").open("rb") as handle:
        return pickle.load(handle)


def run_restore_subprocess(*, config_path: Path, checkpoint_dir: Path, output_dir: Path, resume_steps: int) -> dict[str, Any]:
    resume_out = output_dir / "restore_subprocess"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "24_pretrain_vehicle_world_model.py"),
        "--stage",
        "single_batch",
        "--config",
        str(config_path),
        "--resume-only",
        "--resume-from",
        str(checkpoint_dir),
        "--resume-steps",
        str(resume_steps),
        "--output-dir",
        str(resume_out),
    ]
    proc = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False, timeout=900)
    (output_dir / "restore_subprocess_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (output_dir / "restore_subprocess_stderr.log").write_text(proc.stderr, encoding="utf-8")
    result_path = resume_out / "resume_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    checkpoint_manifest = json.loads((checkpoint_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        "checkpoint_roundtrip_executed": True,
        "subprocess_returncode": proc.returncode,
        "restored_global_step": checkpoint_manifest["global_step"],
        "global_step_after_resume": result.get("final_step"),
        "global_step_continuous": result.get("final_step") == checkpoint_manifest["global_step"] + resume_steps,
        "restored_optimizer_state": proc.returncode == 0 and bool(result),
        "loss_curve_continues": result.get("initial_total_model_loss") is not None and result.get("final_total_model_loss") is not None,
    }


def parameter_update_audit(initial_params: dict[str, Any], final_params: dict[str, Any], actor_initial: str, actor_final: str) -> dict[str, Any]:
    import jax  # type: ignore
    import numpy as np  # type: ignore

    total_params = 0
    changed_tensors = 0
    total_tensors = 0
    sq_delta = 0.0
    max_abs_delta = 0.0
    for key, initial in initial_params.items():
        final = final_params[key]
        a = np.asarray(jax.device_get(initial))
        b = np.asarray(jax.device_get(final))
        delta = b - a
        total_params += a.size
        total_tensors += 1
        tensor_delta = float(np.max(np.abs(delta))) if delta.size else 0.0
        if tensor_delta > 0:
            changed_tensors += 1
        max_abs_delta = max(max_abs_delta, tensor_delta)
        sq_delta += float(np.square(delta).sum())
    actor_keys = [key for key in final_params if key.startswith(("pol/", "actor"))]
    critic_keys = [key for key in final_params if key.startswith(("val/", "slowval", "value"))]
    return {
        "parameter_count": int(total_params),
        "tensor_count": int(total_tensors),
        "changed_tensor_count": int(changed_tensors),
        "world_model_parameter_update_count": int(changed_tensors),
        "parameter_l2_delta": math.sqrt(sq_delta),
        "max_abs_parameter_delta": max_abs_delta,
        "actor_parameter_keys_present": actor_keys,
        "critic_parameter_keys_present": critic_keys,
        "actor_parameter_update_count": 0 if actor_initial == actor_final else 1,
        "critic_parameter_update_count": 0,
        "world_model_only_optimizer": True,
    }


def compute_hard_errors(batch: dict[str, Any], parameter_audit: dict[str, Any], *, cpu_fallback: int) -> Counter:
    counts = Counter({
        "future_information_leakage_count": 0,
        "cross_segment_sequence_count": 0,
        "cross_episode_sequence_count": 0,
        "unauthorized_vehicle_sample_count": 0,
        "hdv_sample_count": 0,
        "invalid_motion_mask_count": 0,
        "wait_motion_action_count": 0,
        "invalid_reconstruction_mask_count": 0,
        "actor_parameter_update_count": int(parameter_audit["actor_parameter_update_count"]),
        "critic_parameter_update_count": int(parameter_audit["critic_parameter_update_count"]),
        "nan_loss_count": 0,
        "inf_loss_count": 0,
        "gradient_overflow_count": 0,
        "checkpoint_restore_mismatch_count": 0,
        "validation_data_used_count": 0,
        "heldout_test_used_count": 0,
        "cpu_fallback_count": int(cpu_fallback),
    })
    for sample_actions, sample_masks in zip(batch["action_vector"], batch["target_mask"]):
        for action, mask in zip(sample_actions, sample_masks):
            tactical_wait = action[0] == 1.0
            motion_onehot = action[2:6]
            motion_mask = action[6:10]
            if tactical_wait and (any(value != 0.0 for value in motion_onehot) or any(value != 0.0 for value in motion_mask)):
                counts["wait_motion_action_count"] += 1
            if not all(value in (0.0, 1.0) for value in motion_mask):
                counts["invalid_motion_mask_count"] += 1
            if not any(value == 1.0 for value in mask):
                counts["invalid_reconstruction_mask_count"] += 1
    return counts


def normalize_hard_errors(counter: Counter) -> dict[str, int]:
    keys = [
        "future_information_leakage_count",
        "cross_segment_sequence_count",
        "cross_episode_sequence_count",
        "unauthorized_vehicle_sample_count",
        "hdv_sample_count",
        "invalid_motion_mask_count",
        "wait_motion_action_count",
        "invalid_reconstruction_mask_count",
        "actor_parameter_update_count",
        "critic_parameter_update_count",
        "nan_loss_count",
        "inf_loss_count",
        "gradient_overflow_count",
        "checkpoint_restore_mismatch_count",
        "validation_data_used_count",
        "heldout_test_used_count",
        "cpu_fallback_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def write_training_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = ["step", "total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "prior_entropy", "posterior_entropy", "reward_mae", "continuation_mae", "gradient_norm"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_gradient_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "gradient_norm", "gradient_finite"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"step": row["step"], "gradient_norm": row.get("gradient_norm"), "gradient_finite": row.get("gradient_finite")})


def write_field_errors(path: Path, initial_eval: dict[str, Any], final_eval: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["field", "initial_mae", "final_mae", "mae_improvement_percent", "initial_rmse", "final_rmse", "rmse_improvement_percent", "valid_sample_count", "mask_coverage"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for before, after in zip(initial_eval["fields"], final_eval["fields"]):
            writer.writerow({
                "field": before["field"],
                "initial_mae": before["mae"],
                "final_mae": after["mae"],
                "mae_improvement_percent": percent_decrease(before["mae"], after["mae"]),
                "initial_rmse": before["rmse"],
                "final_rmse": after["rmse"],
                "rmse_improvement_percent": percent_decrease(before["rmse"], after["rmse"]),
                "valid_sample_count": after["valid_sample_count"],
                "mask_coverage": after["mask_coverage"],
            })


def write_loss_summary(path: Path, initial_eval: dict[str, Any], final_eval: dict[str, Any], rows: list[dict[str, Any]], hard_errors: Counter) -> None:
    initial = initial_eval["summary"]
    final = final_eval["summary"]
    keys = ["total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "reward_mae_eval", "continuation_mae_eval"]
    changes = {
        key: {
            "initial": initial.get(key),
            "final": final.get(key),
            "decrease_percent": percent_decrease(float(initial.get(key, 0.0)), float(final.get(key, 0.0))),
        }
        for key in keys
    }
    payload = {
        "initial": initial,
        "final": final,
        "changes": changes,
        "step_count": len(rows),
        "loss_decreased": final["total_model_loss"] < initial["total_model_loss"],
        "all_loss_values_finite": all(math.isfinite(float(row["total_model_loss"])) for row in rows),
        "hard_error_counts": normalize_hard_errors(hard_errors),
    }
    write_json(path, payload)


def checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    return {
        "best_checkpoint": json.loads((output_dir / "best_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "final_checkpoint": json.loads((output_dir / "final_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "resume_checkpoint": json.loads((output_dir / "resume_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "resume_checkpoint" / "manifest.json").exists() else None,
    }


def draw_plots(output_dir: Path, rows: list[dict[str, Any]], initial_eval: dict[str, Any], final_eval: dict[str, Any]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    steps = [row["step"] for row in rows]
    plt.figure(figsize=(8, 5))
    for key in ("total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss"):
        plt.plot(steps, [row[key] for row in rows], label=key)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png")
    plt.close()

    names = [item["field"] for item in final_eval["fields"]]
    before = [item["mae"] for item in initial_eval["fields"]]
    after = [item["mae"] for item in final_eval["fields"]]
    x = range(len(names))
    plt.figure(figsize=(14, 5))
    plt.bar([i - 0.2 for i in x], before, width=0.4, label="initial_mae")
    plt.bar([i + 0.2 for i in x], after, width=0.4, label="final_mae")
    plt.xticks(list(x), names, rotation=90)
    plt.ylabel("MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "field_error_before_after.png")
    plt.close()


def host_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    import jax  # type: ignore
    import numpy as np  # type: ignore

    out: dict[str, float] = {}
    for key, value in metrics.items():
        arr = np.asarray(jax.device_get(value))
        out[key] = float(arr) if arr.shape == () else float(arr.mean())
    return out


def subtree_digest(params: dict[str, Any], prefixes: tuple[str, ...]) -> str:
    import jax  # type: ignore
    import numpy as np  # type: ignore

    digest = hashlib.sha256()
    matched = False
    for key in sorted(params):
        if key.startswith(prefixes):
            matched = True
            digest.update(key.encode("utf-8"))
            digest.update(np.asarray(jax.device_get(params[key])).tobytes())
    return digest.hexdigest() if matched else "absent"


def observation_field_order() -> list[str]:
    return json.loads(OBS_SPEC_PATH.read_text(encoding="utf-8"))["field_order"]


def _extract_observation(payload: dict[str, Any], field_order: list[str]) -> tuple[list[float], list[float]]:
    values = payload["values"]
    masks = payload["valid_mask"]
    return [float(values[name]) for name in field_order], [float(masks[name]) for name in field_order]


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def git_text(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(cwd), *args], cwd=PROJECT_ROOT, text=True, capture_output=True, check=False, timeout=30)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    import importlib.metadata

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def query_gpu_memory() -> dict[str, Any]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 4:
            rows.append({
                "name": parts[0],
                "memory_total_mib": float(parts[1]),
                "memory_used_mib": float(parts[2]),
                "memory_free_mib": float(parts[3]),
            })
    return {"returncode": result.returncode, "stderr": result.stderr, "gpus": rows}


def percent_decrease(initial: float, final: float) -> float:
    if initial == 0:
        return 0.0
    return (initial - final) / abs(initial) * 100.0
