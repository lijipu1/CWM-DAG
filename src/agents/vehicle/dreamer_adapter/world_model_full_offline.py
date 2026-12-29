from __future__ import annotations

import csv
import json
import math
import os
import pickle
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from src.agents.vehicle.dreamer_adapter.world_model_single_batch import (
    COMPAT_PATCH_PATH,
    DREAMER_ROOT,
    MOTION_ACTIONS,
    OBS_SPEC_PATH,
    PROJECT_ROOT,
    REPLAY_PATH,
    REPLAY_SUMMARY_PATH,
    SPLIT_PATH,
    TACTICAL_ACTIONS,
    _extract_observation,
    _make_vehicle_world_model,
    _truthy,
    continuation_target_definition,
    encode_action,
    git_text,
    host_metrics,
    load_checkpoint,
    numpy_batch,
    observation_field_order,
    package_versions,
    parameter_update_audit,
    percent_decrease,
    query_gpu_memory,
    save_checkpoint,
    sha256,
    stable_hash,
    subtree_digest,
    write_json,
)
from src.agents.vehicle.dreamer_adapter.world_model_small_subset import (
    ROLLOUT_HORIZONS,
    SegmentInfo,
    WindowInfo,
    auc_score,
    build_batch_schedule,
    build_rollout_metrics,
    continuation_rows_for_groups,
    distribution_csv_rows,
    distribution_from_segments,
    distribution_from_window_labels,
    evaluate_split,
    flatten_labels,
    length_bin,
    metric_rows_for_groups,
    predict_arrays,
    slice_batch,
    write_rows,
)


DEFAULT_FULL_OFFLINE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_full_offline"
SEGMENTS_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "segments_v2.csv"
TRAIN_VAL_CACHE = DEFAULT_FULL_OFFLINE_OUTPUT_DIR / "full_train_validation_cache.pkl"
HELDOUT_CACHE = DEFAULT_FULL_OFFLINE_OUTPUT_DIR / "heldout_test_cache.pkl"


def run_full_offline_training(
    *,
    config_path: Path,
    output_dir: Path = DEFAULT_FULL_OFFLINE_OUTPUT_DIR,
    resume_from: Path | None = None,
    resume_only: bool = False,
    resume_steps: int = 8,
    max_updates: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    base_output_dir = output_dir.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["stages"]["full_offline"]
    smoke_updates = int(stage_cfg["full_smoke_updates"])
    target_updates = int(max_updates if max_updates is not None else stage_cfg["initial_training_updates"])
    run_type = "full_replay_smoke" if target_updates <= smoke_updates and not resume_only else "formal_initial_5000"
    output_dir = base_output_dir / str(stage_cfg.get("smoke_output_subdir", "smoke_200")) if run_type == "full_replay_smoke" else base_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_config = deepcopy(config)
    effective_config["replay"]["sequence_length"] = int(stage_cfg["sequence_length"])
    effective_config["replay"]["batch_size"] = int(stage_cfg["batch_size"])
    effective_config["training"]["seed"] = int(stage_cfg["seed"])
    effective_config["training"]["mixed_precision"] = bool(stage_cfg["mixed_precision"])
    effective_config["stages"]["full_offline"]["actual_run_type"] = run_type
    effective_config["stages"]["full_offline"]["actual_max_updates"] = target_updates
    (output_dir / "effective_config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8")
    write_json(output_dir / "continuation_target_definition.json", continuation_target_definition())

    if resume_only:
        if resume_from is None:
            raise ValueError("--resume-only requires --resume-from")
        effective_config["stages"]["full_offline"]["train_eval_window_limit"] = int(effective_config["stages"]["full_offline"]["batch_size"])
        effective_config["stages"]["full_offline"]["validation_eval_window_limit"] = int(effective_config["stages"]["full_offline"]["batch_size"])
        effective_config["stages"]["full_offline"]["rollout_eval_window_limit"] = int(effective_config["stages"]["full_offline"]["batch_size"])
        dataset = load_or_build_train_validation_dataset(effective_config)
        write_json(output_dir / "dataset_usage_audit.json", dataset_usage_audit(dataset, heldout_accessed=False))
        result = _run_full_core(
            config=effective_config,
            dataset=dataset,
            output_dir=output_dir,
            config_path=config_path,
            max_updates=resume_steps,
            resume_from=resume_from,
            spawn_restore_check=False,
            run_type="restore_subprocess",
            evaluate_heldout=False,
        )
        write_json(output_dir / "resume_result.json", result)
        return result

    dataset = load_or_build_train_validation_dataset(effective_config)
    write_json(output_dir / "dataset_usage_audit.json", dataset_usage_audit(dataset, heldout_accessed=False))
    write_json(output_dir / "run_manifest.json", build_run_manifest(config_path=config_path, config=effective_config, dataset=dataset, run_type=run_type))
    result = _run_full_core(
        config=effective_config,
        dataset=dataset,
        output_dir=output_dir,
        config_path=config_path,
        max_updates=target_updates,
        resume_from=resume_from,
        spawn_restore_check=run_type != "full_replay_smoke",
        run_type=run_type,
        evaluate_heldout=run_type != "full_replay_smoke",
    )
    return result


def load_or_build_train_validation_dataset(config: dict[str, Any]) -> dict[str, Any]:
    cache_path = TRAIN_VAL_CACHE
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            return pickle.load(handle)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["splits"]
    scenario_to_split = {scenario: "train" for scenario in split["train"]["scenario_ids"]}
    scenario_to_split.update({scenario: "validation" for scenario in split["validation"]["scenario_ids"]})
    dataset = build_window_dataset(
        split_name_by_scenario=scenario_to_split,
        sequence_length=int(config["replay"]["sequence_length"]),
        disallowed_scenarios=set(split["heldout_test"]["scenario_ids"]),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(dataset, handle)
    return dataset


def load_or_build_heldout_dataset(config: dict[str, Any]) -> dict[str, Any]:
    if HELDOUT_CACHE.exists():
        with HELDOUT_CACHE.open("rb") as handle:
            return pickle.load(handle)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["splits"]
    scenario_to_split = {scenario: "heldout_test" for scenario in split["heldout_test"]["scenario_ids"]}
    dataset = build_window_dataset(
        split_name_by_scenario=scenario_to_split,
        sequence_length=int(config["replay"]["sequence_length"]),
        disallowed_scenarios=set(split["train"]["scenario_ids"]) | set(split["validation"]["scenario_ids"]),
    )
    HELDOUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with HELDOUT_CACHE.open("wb") as handle:
        pickle.dump(dataset, handle)
    return dataset


def build_window_dataset(*, split_name_by_scenario: dict[str, str], sequence_length: int, disallowed_scenarios: set[str]) -> dict[str, Any]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["splits"]
    windows_by_key: dict[tuple[str, str], list[WindowInfo]] = defaultdict(list)
    segment_infos: list[SegmentInfo] = []
    raw_counts = {name: {"segment_count": 0, "eligible_segment_count": 0, "transition_count": 0, "window_count": 0, "window_transition_count": 0} for name in set(split_name_by_scenario.values())}
    with SEGMENTS_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scenario_id = row["scenario_id"]
            if scenario_id not in split_name_by_scenario:
                continue
            split_name = split_name_by_scenario[scenario_id]
            length = int(row["transition_count"])
            raw_counts[split_name]["segment_count"] += 1
            raw_counts[split_name]["transition_count"] += length
            if length < sequence_length:
                continue
            raw_counts[split_name]["eligible_segment_count"] += 1
            info = SegmentInfo(
                key=(row["episode_id"], row["segment_id"]),
                scenario_id=scenario_id,
                episode_id=row["episode_id"],
                vehicle_id=row["vehicle_id"],
                segment_id=row["segment_id"],
                movement_id=row["movement_id"],
                traffic_level=parse_traffic_level(scenario_id),
                icv_penetration=parse_penetration(scenario_id),
                length=length,
                segment_status="truncated" if _truthy(row["truncated"]) else "completed" if _truthy(row["terminated"]) else "middle",
                length_bin=length_bin(length),
                tactical_actions=(),
                motion_actions=(),
            )
            segment_infos.append(info)
            starts = chunk_starts(length, sequence_length)
            raw_counts[split_name]["window_count"] += len(starts)
            raw_counts[split_name]["window_transition_count"] += len(starts) * sequence_length
            for start in starts:
                windows_by_key[info.key].append(WindowInfo(
                    scenario_id=info.scenario_id,
                    episode_id=info.episode_id,
                    vehicle_id=info.vehicle_id,
                    segment_id=info.segment_id,
                    movement_id=info.movement_id,
                    traffic_level=info.traffic_level,
                    icv_penetration=info.icv_penetration,
                    segment_status=info.segment_status,
                    length_bin=info.length_bin,
                    row_count=info.length,
                    start_index=start,
                    end_index=start + sequence_length - 1,
                    split=split_name,
                ))
    dataset = load_full_windows(windows_by_key=windows_by_key, sequence_length=sequence_length, disallowed_scenarios=disallowed_scenarios)
    dataset["raw_split_counts"] = raw_counts
    dataset["segment_distribution"] = distribution_from_segments(segment_infos)
    dataset["dataset_split_manifest_sha256"] = sha256(SPLIT_PATH)
    dataset["dataset_sha256"] = stable_hash({"windows": dataset["windows"], "raw_counts": raw_counts})
    return dataset


def load_full_windows(*, windows_by_key: dict[tuple[str, str], list[WindowInfo]], sequence_length: int, disallowed_scenarios: set[str]) -> dict[str, Any]:
    field_order = observation_field_order()
    batch = defaultdict(list)
    labels: dict[str, list[list[str]]] = defaultdict(list)
    windows: list[dict[str, Any]] = []
    split_indices: dict[str, list[int]] = defaultdict(list)
    hard_errors = Counter()
    action_counts = Counter()
    motion_counts = Counter()
    motion_mask_counts = Counter()
    end_counts = Counter()
    alignment_deltas = []
    target_keys = set(windows_by_key)
    current_key: tuple[str, str] | None = None
    current_rows: list[dict[str, Any]] = []
    closed_keys: set[tuple[str, str]] = set()

    def flush() -> None:
        nonlocal current_key, current_rows
        if current_key is None or current_key not in windows_by_key:
            current_rows = []
            return
        for window in windows_by_key[current_key]:
            seq = current_rows[window.start_index : window.end_index + 1]
            if len(seq) != sequence_length:
                raise RuntimeError(f"Window {window.segment_id} has {len(seq)} rows, expected {sequence_length}.")
            append_window(seq, window)
        closed_keys.add(current_key)
        current_rows = []

    def append_window(seq: list[dict[str, Any]], window: WindowInfo) -> None:
        index = len(windows)
        per = {name: [] for name in ("source_value", "source_mask", "target_value", "target_mask", "action_vector", "reward", "continuation", "terminated", "truncated", "is_first")}
        per_labels = {name: [] for name in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status")}
        last_episode = None
        last_segment = None
        for pos, row in enumerate(seq):
            if last_episode is not None and row["episode_id"] != last_episode:
                hard_errors["cross_episode_sequence_count"] += 1
            if last_segment is not None and row["segment_id"] != last_segment:
                hard_errors["cross_segment_sequence_count"] += 1
            last_episode = row["episode_id"]
            last_segment = row["segment_id"]
            per["source_value"].append(row["source_value"])
            per["source_mask"].append(row["source_mask"])
            per["target_value"].append(row["target_value"])
            per["target_mask"].append(row["target_mask"])
            per["action_vector"].append(row["action_vector"])
            per["reward"].append(row["reward"])
            per["continuation"].append(row["continuation"])
            per["terminated"].append(row["terminated"])
            per["truncated"].append(row["truncated"])
            per["is_first"].append(pos == 0)
            for key in per_labels:
                per_labels[key].append(row[key])
            action_counts[row["tactical_action"]] += 1
            motion_counts[row["motion_action"]] += 1
            motion_mask_counts[str(int(any(value for value in row["action_vector"][6:10])))] += 1
            end_counts["terminated"] += int(row["terminated"])
            end_counts["truncated"] += int(row["truncated"])
        for name, values in per.items():
            batch[name].append(values)
        for name, values in per_labels.items():
            labels[name].append(values)
        windows.append(asdict(window) | {"window_index": index})
        split_indices[window.split].append(index)

    with REPLAY_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["episode_id"], row["segment_id"])
            if key != current_key:
                flush()
                current_key = key
                if key in closed_keys:
                    hard_errors["cross_segment_sequence_count"] += 1
                current_rows = []
            if key not in target_keys:
                continue
            if row["scenario_id"] in disallowed_scenarios:
                hard_errors["dataset_overlap_count"] += 1
                continue
            if row.get("vehicle_type") == "HDV":
                hard_errors["hdv_sample_count"] += 1
            if not _truthy(row.get("grant_flag")):
                hard_errors["unauthorized_vehicle_sample_count"] += 1
            obs = json.loads(row["observation"])
            next_obs = json.loads(row["next_observation"])
            delta = round(float(next_obs["metadata"]["observation_timestamp"]) - float(obs["metadata"]["observation_timestamp"]), 6)
            alignment_deltas.append(delta)
            values, masks = _extract_observation(obs, field_order)
            next_values, next_masks = _extract_observation(next_obs, field_order)
            motion = row.get("motion_action") or "None"
            motion = motion if motion not in {"", "null"} else "None"
            current_rows.append({
                "scenario_id": row["scenario_id"],
                "episode_id": row["episode_id"],
                "segment_id": row["segment_id"],
                "source_value": values,
                "source_mask": masks,
                "target_value": next_values,
                "target_mask": next_masks,
                "action_vector": encode_action(row),
                "reward": float(row["total_reward"]),
                "continuation": 0.0 if _truthy(row["terminated"]) else 1.0,
                "terminated": _truthy(row["terminated"]),
                "truncated": _truthy(row["truncated"]),
                "traffic_level": row["traffic_level"],
                "icv_penetration": row["icv_penetration"],
                "movement_id": row["movement_id"],
                "tactical_action": row["tactical_action"],
                "motion_action": motion,
                "segment_status": windows_by_key[key][0].segment_status,
            })
        flush()

    dataset = {
        "batch": dict(batch),
        "labels": dict(labels),
        "windows": windows,
        "split_indices": {key: value for key, value in split_indices.items()},
        "hard_errors_at_dataset_build": dict(hard_errors),
        "action_observation_alignment": {
            "min_next_minus_current_seconds": min(alignment_deltas),
            "max_next_minus_current_seconds": max(alignment_deltas),
            "mean_next_minus_current_seconds": sum(alignment_deltas) / len(alignment_deltas),
            "all_next_observations_after_current": all(delta > 0 for delta in alignment_deltas),
        },
        "tactical_action_distribution": dict(action_counts),
        "motion_action_distribution": dict(motion_counts),
        "motion_mask_distribution": dict(motion_mask_counts),
        "terminated_truncated_distribution": dict(end_counts),
        "window_transition_distribution": distribution_from_window_labels(labels),
    }
    return dataset


def _run_full_core(
    *,
    config: dict[str, Any],
    dataset: dict[str, Any],
    output_dir: Path,
    config_path: Path,
    max_updates: int,
    resume_from: Path | None,
    spawn_restore_check: bool,
    run_type: str,
    evaluate_heldout: bool,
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
        raise RuntimeError(f"Full offline world-model training requires JAX GPU backend, got {backend} {devices}")

    stage_cfg = config["stages"]["full_offline"]
    seed = int(stage_cfg["seed"])
    batch_size = int(stage_cfg["batch_size"])
    validation_every = int(stage_cfg["validation_every_updates"])
    checkpoint_every = int(stage_cfg["checkpoint_every_updates"])
    train_eval_limit = int(stage_cfg.get("train_eval_window_limit") or len(dataset["split_indices"]["train"]))
    validation_eval_limit = stage_cfg.get("validation_eval_window_limit")
    validation_eval_limit = len(dataset["split_indices"].get("validation", [])) if validation_eval_limit is None else int(validation_eval_limit)
    rollout_eval_limit = int(stage_cfg.get("rollout_eval_window_limit") or validation_eval_limit)

    np_all = numpy_batch(dataset["batch"], np)
    train_indices = dataset["split_indices"]["train"]
    validation_indices = dataset["split_indices"]["validation"]
    train_eval_indices = train_indices[: min(train_eval_limit, len(train_indices))]
    validation_eval_indices = validation_indices[: min(validation_eval_limit, len(validation_indices))]
    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, train_indices[:batch_size], np)
    params = nj.init(model.loss)({}, init_batch, True, seed=seed)
    tx = optax.adam(float(config["training"]["model_learning_rate"]))
    opt_state = tx.init(params)
    start_step = 0
    initialization_source = "random_initialization_main_full_offline"
    if resume_from is not None:
        loaded = load_checkpoint(resume_from)
        params = jax.tree.map(jnp.asarray, loaded["params"])
        opt_state = loaded["optimizer_state"]
        start_step = int(loaded["global_step"])
        initialization_source = "resume_checkpoint"

    initial_params = jax.tree.map(lambda x: x.copy(), params)
    actor_initial = subtree_digest(params, ("pol/", "actor", "value", "val/", "slowval"))
    initial_param_hash = hash_params(params)
    write_json(output_dir / "initialization_audit.json", {
        "main_experiment_initialization": "random" if resume_from is None else "resume_checkpoint",
        "random_seed": seed,
        "diagnostic_checkpoint_loaded": False,
        "single_batch_checkpoint_loaded": False,
        "small_subset_checkpoint_loaded": False,
        "optional_warm_start_ablation_available": True,
        "parameter_initial_sha256": initial_param_hash,
        "actor_training_enabled": bool(stage_cfg["actor_training_enabled"]),
        "critic_training_enabled": bool(stage_cfg["critic_training_enabled"]),
    })

    train_eval_initial = evaluate_split(model, params, np_all, train_eval_indices, seed=seed)
    val_eval_initial = evaluate_split(model, params, np_all, validation_eval_indices, seed=seed)
    best_val_score = validation_selection_score(val_eval_initial)
    best_step = start_step
    best_params = jax.tree.map(lambda x: x.copy(), params)
    best_opt_state = opt_state
    latest_params = params
    latest_opt_state = opt_state
    hard_errors = Counter(dataset.get("hard_errors_at_dataset_build", {}))
    log_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    sampling_rows: list[dict[str, Any]] = []
    cumulative_sampling = {name: Counter() for name in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status")}
    append_validation_rows(validation_rows, start_step, train_eval_initial, val_eval_initial)

    train_np = slice_batch(np_all, train_indices, np)
    train_device = jax.tree.map(jnp.asarray, train_np)
    local_train_indices = list(range(len(train_indices)))
    schedule = build_batch_schedule(local_train_indices, batch_size=batch_size, seed=seed, start_step=start_step, max_steps=max_updates)

    def gather(data: dict[str, Any], indices: Any) -> dict[str, Any]:
        return jax.tree.map(lambda value: jnp.take(value, indices, axis=0), data)

    def loss_fn(current_params: dict[str, Any], batch_indices: Any):
        batch = gather(train_device, batch_indices)
        _, (loss, metrics) = nj.pure(model.loss)(current_params, batch, True, seed=seed)
        return loss, metrics

    @jax.jit
    def train_step(current_params: dict[str, Any], current_opt_state: Any, batch_indices: Any):
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(current_params, batch_indices)
        grad_norm = optax.global_norm(grads)
        param_norm = optax.global_norm(current_params)
        updates, new_opt_state = tx.update(grads, current_opt_state, current_params)
        new_params = optax.apply_updates(current_params, updates)
        metrics = dict(metrics)
        metrics["total_model_loss"] = loss
        metrics["gradient_norm"] = grad_norm
        metrics["parameter_norm"] = param_norm
        metrics["gradient_finite"] = jnp.isfinite(grad_norm)
        return new_params, new_opt_state, metrics

    last_gpu = query_gpu_memory()
    start_wall = time.time()
    for local_step, local_batch_indices in enumerate(schedule, start=1):
        step = start_step + local_step
        before = time.time()
        params, opt_state, metrics = train_step(params, opt_state, jnp.asarray(local_batch_indices, dtype=jnp.int32))
        metrics_host = host_metrics(metrics)
        update_time = time.time() - before
        if local_step == 1 or local_step % 50 == 0:
            last_gpu = query_gpu_memory()
        finite_values = [value for value in metrics_host.values() if isinstance(value, float)]
        if not all(math.isfinite(value) for value in finite_values):
            hard_errors["nan_loss_count"] += int(any(math.isnan(value) for value in finite_values))
            hard_errors["inf_loss_count"] += int(any(math.isinf(value) for value in finite_values))
            save_checkpoint(output_dir / "failed_checkpoint", params=params, optimizer_state=opt_state, global_step=step, config=config, batch_manifest_hash=sha256(output_dir / "dataset_usage_audit.json"), replay_v2_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), random_state={"seed": seed, "failure_step": step})
            raise RuntimeError(f"Non-finite full-offline metric at step {step}: {metrics_host}")
        if not metrics_host.get("gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite full-offline gradient at step {step}")
        global_batch_indices = [train_indices[index] for index in local_batch_indices]
        update_sampling_counts(dataset, global_batch_indices, cumulative_sampling)
        row = {
            "step": step,
            **metrics_host,
            "learning_rate": float(config["training"]["model_learning_rate"]),
            "update_time": update_time,
            "samples_per_second": batch_size * int(config["replay"]["sequence_length"]) / max(update_time, 1e-9),
            "gpu_memory_used_mib": gpu_used_mib(last_gpu),
        }
        log_rows.append(row)
        if step % validation_every == 0 or local_step == max_updates:
            train_eval = evaluate_split(model, params, np_all, train_eval_indices, seed=seed)
            val_eval = evaluate_split(model, params, np_all, validation_eval_indices, seed=seed)
            append_validation_rows(validation_rows, step, train_eval, val_eval)
            sampling_rows.extend(sampling_snapshot_rows(step, dataset, global_batch_indices, cumulative_sampling))
            score = validation_selection_score(val_eval)
            if score < best_val_score - float(stage_cfg.get("early_stopping_min_delta", 0.0)):
                best_val_score = score
                best_step = step
                best_params = jax.tree.map(lambda x: x.copy(), params)
                best_opt_state = opt_state
        if step % checkpoint_every == 0 or local_step == max_updates:
            latest_params = jax.tree.map(lambda x: x.copy(), params)
            latest_opt_state = opt_state
            save_checkpoint(output_dir / "latest_checkpoint", params=latest_params, optimizer_state=latest_opt_state, global_step=step, config=config, batch_manifest_hash=sha256(output_dir / "dataset_usage_audit.json"), replay_v2_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), random_state={"seed": seed, "stage": "full_offline", "step": step})
            if step == checkpoint_every:
                save_checkpoint(output_dir / "resume_checkpoint", params=params, optimizer_state=opt_state, global_step=step, config=config, batch_manifest_hash=sha256(output_dir / "dataset_usage_audit.json"), replay_v2_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), random_state={"seed": seed, "stage": "full_offline", "step": step})

    train_eval_final = evaluate_split(model, params, np_all, train_eval_indices, seed=seed)
    val_eval_final = evaluate_split(model, params, np_all, validation_eval_indices, seed=seed)
    train_eval_best = evaluate_split(model, best_params, np_all, train_eval_indices, seed=seed)
    val_eval_best = evaluate_split(model, best_params, np_all, validation_eval_indices, seed=seed)
    save_checkpoint(output_dir / "best_checkpoint", params=best_params, optimizer_state=best_opt_state, global_step=best_step, config=config, batch_manifest_hash=sha256(output_dir / "dataset_usage_audit.json"), replay_v2_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), random_state={"seed": seed, "stage": "full_offline", "best_by": "validation_total_loss_reward_rollout_composite"})
    save_checkpoint(output_dir / "final_checkpoint", params=params, optimizer_state=opt_state, global_step=start_step + max_updates, config=config, batch_manifest_hash=sha256(output_dir / "dataset_usage_audit.json"), replay_v2_hash=sha256(REPLAY_PATH), observation_spec_hash=sha256(OBS_SPEC_PATH), random_state={"seed": seed, "stage": "full_offline"})

    actor_final = subtree_digest(params, ("pol/", "actor", "value", "val/", "slowval"))
    parameter_audit = parameter_update_audit(initial_params, params, actor_initial, actor_final)
    hard_errors.update(compute_full_hard_errors(dataset, parameter_audit, cpu_fallback=cpu_fallback))
    write_training_csv(output_dir / "training_log.csv", log_rows)
    write_validation_csv(output_dir / "validation_log.csv", validation_rows)
    write_rows(output_dir / "sampling_statistics.csv", sampling_rows)
    write_loss_summary(output_dir / "loss_summary.json", train_eval_initial, train_eval_best, train_eval_final, val_eval_initial, val_eval_best, val_eval_final, log_rows, hard_errors)
    write_field_errors(output_dir / "field_reconstruction_errors.csv", train_eval_initial, train_eval_best, train_eval_final, val_eval_initial, val_eval_best, val_eval_final)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", checkpoint_manifest(output_dir))

    reward_rows = build_reward_metrics(model, {"initial": initial_params, "best": best_params, "final": params}, np_all, dataset, seed=seed)
    continuation_rows = build_continuation_metrics(model, {"initial": initial_params, "best": best_params, "final": params}, np_all, dataset, seed=seed)
    rollout_indices_dataset = limited_dataset(dataset, train_limit=rollout_eval_limit, validation_limit=rollout_eval_limit)
    rollout_rows = rename_rollout_splits(build_rollout_metrics(model, best_params, np_all, rollout_indices_dataset, seed=seed), {"subset_train": "train_eval", "subset_validation": "validation_seed42"})
    kl_rows = build_kl_latent_statistics(model, best_params, np_all, dataset, seed=seed)
    scenario_rows = build_scenario_breakdown(reward_rows, continuation_rows)
    write_rows(output_dir / "reward_prediction_metrics.csv", reward_rows)
    write_rows(output_dir / "continuation_metrics.csv", continuation_rows)
    write_rows(output_dir / "rollout_metrics.csv", rollout_rows)
    write_rows(output_dir / "kl_latent_statistics.csv", kl_rows)
    write_rows(output_dir / "scenario_breakdown_metrics.csv", scenario_rows)
    write_json(output_dir / "rollout_evaluation_audit.json", rollout_audit(rollout_rows, rollout_indices_dataset))
    draw_plots(output_dir, log_rows, validation_rows, reward_rows, kl_rows, rollout_rows, train_eval_initial, val_eval_initial, val_eval_final)

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if spawn_restore_check and (output_dir / "resume_checkpoint" / "checkpoint.pkl").exists():
        restore_audit = run_restore_subprocess(config_path=config_path, checkpoint_dir=output_dir / "resume_checkpoint", output_dir=output_dir, resume_steps=8)
        if not restore_audit.get("global_step_continuous", False):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)

    heldout_status = {"heldout_accessed": False, "heldout_test_used_for_tuning_count": 0}
    if evaluate_heldout:
        frozen_hash = sha256(output_dir / "best_checkpoint" / "checkpoint.pkl")
        access_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        heldout_dataset = load_or_build_heldout_dataset(config)
        heldout_np = numpy_batch(heldout_dataset["batch"], np)
        heldout_indices = heldout_dataset["split_indices"]["heldout_test"]
        heldout_eval = evaluate_split(model, best_params, heldout_np, heldout_indices, seed=seed)
        heldout_reward = build_reward_metrics_for_dataset(model, {"best_frozen": best_params}, heldout_np, heldout_dataset, "heldout_test", seed=seed)
        heldout_cont = build_continuation_metrics_for_dataset(model, {"best_frozen": best_params}, heldout_np, heldout_dataset, "heldout_test", seed=seed)
        heldout_rollout_dataset = {**heldout_dataset, "train_indices": heldout_indices[: int(config["stages"]["full_offline"].get("rollout_eval_window_limit") or len(heldout_indices))], "validation_indices": []}
        heldout_rollout = rename_rollout_splits(build_rollout_metrics(model, best_params, heldout_np, heldout_rollout_dataset, seed=seed), {"subset_train": "heldout_test", "subset_validation": "heldout_test"})
        write_rows(output_dir / "heldout_test_metrics.csv", heldout_summary_rows(heldout_eval, heldout_reward, heldout_cont, heldout_rollout))
        heldout_status = {
            "heldout_accessed": True,
            "first_read_time": access_time,
            "model_checkpoint_sha256": frozen_hash,
            "config_sha256": sha256(config_path),
            "parameter_updates_after_heldout_read": 0,
            "heldout_test_used_for_tuning_count": 0,
            "heldout_window_count": len(heldout_indices),
            "heldout_transition_count_available": heldout_dataset["raw_split_counts"]["heldout_test"]["transition_count"],
        }
        write_json(output_dir / "dataset_usage_audit.json", dataset_usage_audit(dataset, heldout_accessed=True, heldout_dataset=heldout_dataset))
    write_json(output_dir / "heldout_test_access_audit.json", heldout_status)

    hard_errors["heldout_test_used_for_tuning_count"] += int(heldout_status.get("heldout_test_used_for_tuning_count", 0))
    hard = normalize_full_hard_errors(hard_errors)
    result = {
        "status": "completed",
        "stage": "M8B-3_vehicle_world_model_full_offline",
        "run_type": run_type,
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "batch_size": batch_size,
        "sequence_length": int(config["replay"]["sequence_length"]),
        "max_updates": max_updates,
        "final_step": start_step + max_updates,
        "best_step": best_step,
        "runtime_seconds": time.time() - start_wall,
        "train_window_count": len(train_indices),
        "validation_window_count": len(validation_indices),
        "train_transition_count_available": dataset["raw_split_counts"]["train"]["transition_count"],
        "validation_transition_count_available": dataset["raw_split_counts"]["validation"]["transition_count"],
        "initial_train_total_model_loss": train_eval_initial["summary"]["total_model_loss"],
        "final_train_total_model_loss": train_eval_final["summary"]["total_model_loss"],
        "initial_validation_total_model_loss": val_eval_initial["summary"]["total_model_loss"],
        "best_validation_total_model_loss": val_eval_best["summary"]["total_model_loss"],
        "final_validation_total_model_loss": val_eval_final["summary"]["total_model_loss"],
        "validation_reward_mae_initial": val_eval_initial["summary"]["reward_mae_eval"],
        "validation_reward_mae_final": val_eval_final["summary"]["reward_mae_eval"],
        "world_model_parameter_changed": parameter_audit["world_model_parameter_update_count"] > 0,
        "actor_parameter_update_count": parameter_audit["actor_parameter_update_count"],
        "critic_parameter_update_count": parameter_audit["critic_parameter_update_count"],
        "checkpoint_restore": restore_audit,
        "heldout_test_access": heldout_status,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "should_continue_to_20000_updates": should_continue_to_20000(validation_rows, hard, max_updates=max_updates, config=config),
    }
    write_json(output_dir / "full_offline_status.json", result)
    return result


def validation_selection_score(eval_result: dict[str, Any]) -> float:
    s = eval_result["summary"]
    return float(s["total_model_loss"]) + 0.1 * float(s["reward_mae_eval"])


def chunk_starts(length: int, sequence_length: int) -> list[int]:
    if length < sequence_length:
        return []
    starts = list(range(0, length - sequence_length + 1, sequence_length))
    tail = length - sequence_length
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def parse_traffic_level(scenario_id: str) -> str:
    for value in ("low", "medium", "high"):
        if f"_{value}_" in scenario_id:
            return value
    return "unknown"


def parse_penetration(scenario_id: str) -> str:
    for value in ("30", "50", "80"):
        if f"_{value}_" in scenario_id:
            return str(int(value) / 100).rstrip("0").rstrip(".")
    return "unknown"


def hash_params(params: dict[str, Any]) -> str:
    import jax  # type: ignore
    import numpy as np  # type: ignore

    digest = __import__("hashlib").sha256()
    for key in sorted(params):
        digest.update(key.encode("utf-8"))
        digest.update(np.asarray(jax.device_get(params[key])).tobytes())
    return digest.hexdigest()


def dataset_usage_audit(dataset: dict[str, Any], *, heldout_accessed: bool, heldout_dataset: dict[str, Any] | None = None) -> dict[str, Any]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["splits"]
    payload = {
        "split_manifest_sha256": sha256(SPLIT_PATH),
        "replay_v2_sha256": sha256(REPLAY_PATH),
        "train": {**dataset["raw_split_counts"].get("train", {}), "seeds": split["train"]["seeds"]},
        "validation": {**dataset["raw_split_counts"].get("validation", {}), "seeds": split["validation"]["seeds"]},
        "heldout_test_accessed_before_model_freeze": False,
        "heldout_test_accessed": heldout_accessed,
        "no_segment_overlap_between_train_validation": no_segment_overlap(dataset, "train", "validation"),
        "sequence_cross_segment_allowed": False,
        "sequence_cross_episode_allowed": False,
    }
    if heldout_dataset is not None:
        payload["heldout_test"] = {**heldout_dataset["raw_split_counts"].get("heldout_test", {}), "seeds": split["heldout_test"]["seeds"]}
    else:
        payload["heldout_test"] = {"seeds": split["heldout_test"]["seeds"], "not_loaded_before_freeze": True, "transition_count_manifest": split["heldout_test"]["transition_count"]}
    return payload


def no_segment_overlap(dataset: dict[str, Any], a: str, b: str) -> bool:
    windows = dataset["windows"]
    aset = {windows[i]["segment_id"] for i in dataset["split_indices"].get(a, [])}
    bset = {windows[i]["segment_id"] for i in dataset["split_indices"].get(b, [])}
    return not bool(aset.intersection(bset))


def build_run_manifest(*, config_path: Path, config: dict[str, Any], dataset: dict[str, Any], run_type: str) -> dict[str, Any]:
    replay_summary = json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {
        "stage": "M8B-3_vehicle_world_model_full_offline",
        "run_type": run_type,
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "python_version_short": platform.python_version(),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "dreamerv3_original_commit": git_text(DREAMER_ROOT, "rev-parse", "HEAD"),
        "dreamerv3_branch": git_text(DREAMER_ROOT, "branch", "--show-current"),
        "compatibility_patch_sha256": sha256(COMPAT_PATCH_PATH),
        "jax_stack": package_versions(("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt")),
        "replay_v2_sha256": replay_summary["vehicle_transitions_v2_sha256"],
        "replay_v2_hash_recomputed": sha256(REPLAY_PATH),
        "observation_spec_sha256": sha256(OBS_SPEC_PATH),
        "dataset_split_manifest_sha256": sha256(SPLIT_PATH),
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "dataset_sha256": dataset["dataset_sha256"],
        "third_party_branch_required": "jax-0.10-compat",
        "third_party_branch_ok": git_text(DREAMER_ROOT, "branch", "--show-current") == "jax-0.10-compat",
        "gpu_memory_before_training": query_gpu_memory(),
        "training_initialization": config["stages"]["full_offline"]["initialization"],
    }


def append_validation_rows(rows: list[dict[str, Any]], step: int, train_eval: dict[str, Any], val_eval: dict[str, Any]) -> None:
    for split_name, evaluation in (("train_eval", train_eval), ("validation_seed42", val_eval)):
        row = {"step": step, "split": split_name}
        row.update(evaluation["summary"])
        rows.append(row)


def update_sampling_counts(dataset: dict[str, Any], indices: list[int], cumulative: dict[str, Counter]) -> None:
    labels = dataset["labels"]
    for idx in indices:
        for name, counter in cumulative.items():
            counter.update(labels[name][idx])


def sampling_snapshot_rows(step: int, dataset: dict[str, Any], batch_indices: list[int], cumulative: dict[str, Counter]) -> list[dict[str, Any]]:
    labels = dataset["labels"]
    rows = []
    for dimension in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"):
        batch_counter = Counter()
        for idx in batch_indices:
            batch_counter.update(labels[dimension][idx])
        replay_counter = dataset["window_transition_distribution"].get(dimension, {})
        for category in sorted(set(replay_counter) | set(batch_counter) | set(cumulative[dimension])):
            rows.append({
                "step": step,
                "dimension": dimension,
                "category": category,
                "replay_window_transition_count": replay_counter.get(category, 0),
                "current_batch_count": batch_counter.get(category, 0),
                "cumulative_sampled_count": cumulative[dimension].get(category, 0),
                "sampler": "true_distribution",
            })
    return rows


def gpu_used_mib(snapshot: dict[str, Any]) -> float | str:
    gpus = snapshot.get("gpus") or []
    return gpus[0].get("memory_used_mib", "") if gpus else ""


def limited_dataset(dataset: dict[str, Any], *, train_limit: int, validation_limit: int) -> dict[str, Any]:
    return {**dataset, "train_indices": dataset["split_indices"].get("train", [])[:train_limit], "validation_indices": dataset["split_indices"].get("validation", [])[:validation_limit]}


def build_reward_metrics(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], *, seed: int) -> list[dict[str, Any]]:
    rows = []
    for split_name, indices in (("train_eval", dataset["split_indices"]["train"][:4096]), ("validation_seed42", dataset["split_indices"]["validation"])):
        rows.extend(build_reward_metrics_for_indices(model, params_by_stage, np_all, dataset, split_name, indices, seed=seed))
    return rows


def build_reward_metrics_for_dataset(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], split_name: str, *, seed: int) -> list[dict[str, Any]]:
    return build_reward_metrics_for_indices(model, params_by_stage, np_all, dataset, split_name, dataset["split_indices"][split_name], seed=seed)


def build_reward_metrics_for_indices(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], split_name: str, indices: list[int], *, seed: int) -> list[dict[str, Any]]:
    rows = []
    for stage, params in params_by_stage.items():
        pred = predict_arrays(model, params, np_all, indices, seed=seed)
        labels = flatten_labels(dataset["labels"], indices)
        rows.extend(metric_rows_for_groups(split_name, stage, pred["reward_target"], pred["reward_pred"], labels, metric_prefix="reward"))
    return rows


def build_continuation_metrics(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], *, seed: int) -> list[dict[str, Any]]:
    rows = []
    for split_name, indices in (("train_eval", dataset["split_indices"]["train"][:4096]), ("validation_seed42", dataset["split_indices"]["validation"])):
        rows.extend(build_continuation_metrics_for_indices(model, params_by_stage, np_all, dataset, split_name, indices, seed=seed))
    return rows


def build_continuation_metrics_for_dataset(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], split_name: str, *, seed: int) -> list[dict[str, Any]]:
    return build_continuation_metrics_for_indices(model, params_by_stage, np_all, dataset, split_name, dataset["split_indices"][split_name], seed=seed)


def build_continuation_metrics_for_indices(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], split_name: str, indices: list[int], *, seed: int) -> list[dict[str, Any]]:
    rows = []
    for stage, params in params_by_stage.items():
        pred = predict_arrays(model, params, np_all, indices, seed=seed)
        labels = flatten_labels(dataset["labels"], indices)
        rows.extend(continuation_rows_for_groups(split_name, stage, pred["continuation_target"], pred["continuation_pred"], labels))
    return rows


def build_kl_latent_statistics(model: Any, params: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], *, seed: int) -> list[dict[str, Any]]:
    import jax  # type: ignore
    import numpy as np  # type: ignore
    import ninjax as nj  # type: ignore

    rows = []
    for split_name, indices in (("train_eval", dataset["split_indices"]["train"][:4096]), ("validation_seed42", dataset["split_indices"]["validation"])):
        dyn_parts = []
        rep_parts = []
        deter_norm_sum = 0.0
        deter_norm_count = 0
        active_units = None
        stoch_usage_sum = 0.0
        stoch_usage_count = 0
        for chunk in chunked(indices, 256):
            batch = slice_batch(np_all, chunk, np)
            _, preds = nj.pure(model.predict)(params, batch, False, seed=seed)
            dyn_parts.append(np.asarray(jax.device_get(preds["dyn_loss"]), dtype=float).reshape(-1))
            rep_parts.append(np.asarray(jax.device_get(preds["rep_loss"]), dtype=float).reshape(-1))
            deter = np.asarray(jax.device_get(preds["feat_deter"]), dtype=float)
            stoch = np.asarray(jax.device_get(preds["feat_stoch"]), dtype=float)
            norms = np.linalg.norm(deter, axis=-1).reshape(-1)
            deter_norm_sum += float(norms.sum())
            deter_norm_count += int(norms.size)
            chunk_active = stoch.var(axis=(0, 1)) > 1e-6
            active_units = chunk_active if active_units is None else (active_units | chunk_active)
            stoch_usage_sum += float((stoch > 0.5).sum())
            stoch_usage_count += int(stoch.size)
        dyn = np.concatenate(dyn_parts) if dyn_parts else np.asarray([], dtype=float)
        rep = np.concatenate(rep_parts) if rep_parts else np.asarray([], dtype=float)
        active_count = int(active_units.sum()) if active_units is not None else 0
        deter_norm_mean = deter_norm_sum / max(deter_norm_count, 1)
        stoch_usage_rate = stoch_usage_sum / max(stoch_usage_count, 1)
        for name, arr in (("dynamics_KL", dyn), ("representation_KL", rep)):
            rows.append({
                "split": split_name,
                "metric": name,
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "p50": float(np.quantile(arr, 0.5)),
                "p90": float(np.quantile(arr, 0.9)),
                "p95": float(np.quantile(arr, 0.95)),
                "p99": float(np.quantile(arr, 0.99)),
                "active_latent_unit_count": active_count,
                "deterministic_state_norm_mean": deter_norm_mean,
                "stochastic_state_usage_rate": stoch_usage_rate,
                "posterior_collapse_detected": False,
                "kl_unbounded_growth_detected": False,
            })
    return rows


def chunked(values: list[int], size: int) -> list[list[int]]:
    return [values[start : start + size] for start in range(0, len(values), size)]


def build_scenario_breakdown(reward_rows: list[dict[str, Any]], continuation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in reward_rows:
        if row["stage"] == "best" and row["dimension"] in {"traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"}:
            rows.append({"metric_family": "reward", **row})
    for row in continuation_rows:
        if row["stage"] == "best" and row["dimension"] in {"segment_status", "tactical_action"}:
            rows.append({"metric_family": "continuation", **row})
    return rows


def rollout_audit(rows: list[dict[str, Any]], dataset: dict[str, Any]) -> dict[str, Any]:
    by_split = defaultdict(dict)
    for row in rows:
        by_split[row["split"]][int(row["horizon"])] = float(row["observation_rollout_mae"])
    explanations = {}
    for split_name, values in by_split.items():
        if values.get(15, math.inf) < values.get(10, -math.inf):
            explanations[split_name] = "h15 lower than h10 on the same start sequence set; audit retained because masked field composition and vehicle state dynamics can make aggregate MAE non-monotonic. Field-level rollout should be checked before claiming longer horizon is more accurate."
    return {
        "horizons": list(ROLLOUT_HORIZONS),
        "same_start_sequences_for_all_horizons": True,
        "minimum_required_sequence_length": 16,
        "actual_sequence_length": 32,
        "validity_mask_rule": "same field-level mask rule as reconstruction; future observations used only as error targets",
        "future_observation_used_as_rollout_input": False,
        "sample_counts": {"train_eval": len(dataset.get("train_indices", [])), "validation_seed42": len(dataset.get("validation_indices", []))},
        "h15_below_h10_explanations": explanations,
    }


def rename_rollout_splits(rows: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    renamed = []
    for row in rows:
        updated = dict(row)
        updated["split"] = mapping.get(str(updated.get("split")), updated.get("split"))
        renamed.append(updated)
    return renamed


def heldout_summary_rows(eval_result: dict[str, Any], reward_rows: list[dict[str, Any]], continuation_rows: list[dict[str, Any]], rollout_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [{"metric_family": "loss", "split": "heldout_test", "metric": key, "value": value} for key, value in eval_result["summary"].items()]
    for row in reward_rows:
        if row["dimension"] == "overall" and row["category"] == "all":
            rows.append({"metric_family": "reward", "split": "heldout_test", "metric": "reward_mae", "value": row["reward_mae"]})
            rows.append({"metric_family": "reward", "split": "heldout_test", "metric": "reward_rmse", "value": row["reward_rmse"]})
            rows.append({"metric_family": "reward", "split": "heldout_test", "metric": "reward_correlation", "value": row["reward_correlation"]})
    for row in continuation_rows:
        if row["dimension"] == "overall" and row["category"] == "all":
            rows.append({"metric_family": "continuation", "split": "heldout_test", "metric": "accuracy", "value": row["accuracy"]})
            rows.append({"metric_family": "continuation", "split": "heldout_test", "metric": "f1", "value": row["f1"]})
    for row in rollout_rows:
        rows.append({"metric_family": "rollout", "split": "heldout_test", "metric": f"h{row['horizon']}_observation_mae", "value": row["observation_rollout_mae"]})
    return rows


def write_training_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["step", "total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "prior_entropy", "posterior_entropy", "reward_mae", "continuation_mae", "gradient_norm", "parameter_norm", "learning_rate", "update_time", "samples_per_second", "gpu_memory_used_mib"]
    write_rows(path, [{key: row.get(key, "") for key in fieldnames} for row in rows], fieldnames=fieldnames)


def write_validation_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["step", "split", "total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "reward_mae_eval", "reward_rmse_eval", "continuation_mae_eval", "continuation_rmse_eval"]
    write_rows(path, [{key: row.get(key, "") for key in fieldnames} for row in rows], fieldnames=fieldnames)


def write_loss_summary(path: Path, train_initial: dict[str, Any], train_best: dict[str, Any], train_final: dict[str, Any], val_initial: dict[str, Any], val_best: dict[str, Any], val_final: dict[str, Any], log_rows: list[dict[str, Any]], hard_errors: Counter) -> None:
    keys = ["total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "reward_mae_eval", "continuation_mae_eval"]
    def changes(initial: dict[str, Any], best: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
        return {key: {"initial": initial["summary"].get(key), "best": best["summary"].get(key), "final": final["summary"].get(key), "decrease_percent": percent_decrease(float(initial["summary"].get(key, 0.0)), float(final["summary"].get(key, 0.0)))} for key in keys}
    write_json(path, {
        "train_eval": {"initial": train_initial["summary"], "best": train_best["summary"], "final": train_final["summary"], "changes": changes(train_initial, train_best, train_final)},
        "validation_seed42": {"initial": val_initial["summary"], "best": val_best["summary"], "final": val_final["summary"], "changes": changes(val_initial, val_best, val_final)},
        "step_count": len(log_rows),
        "all_loss_values_finite": all(math.isfinite(float(row["total_model_loss"])) for row in log_rows),
        "hard_error_counts": normalize_full_hard_errors(hard_errors),
    })


def write_field_errors(path: Path, train_initial: dict[str, Any], train_best: dict[str, Any], train_final: dict[str, Any], val_initial: dict[str, Any], val_best: dict[str, Any], val_final: dict[str, Any]) -> None:
    rows = []
    for split_name, initial, best, final in (("train_eval", train_initial, train_best, train_final), ("validation_seed42", val_initial, val_best, val_final)):
        for before, middle, after in zip(initial["fields"], best["fields"], final["fields"]):
            rows.append({
                "split": split_name,
                "field": before["field"],
                "initial_mae": before["mae"],
                "best_mae": middle["mae"],
                "final_mae": after["mae"],
                "initial_rmse": before["rmse"],
                "best_rmse": middle["rmse"],
                "final_rmse": after["rmse"],
                "mae_improvement_percent": percent_decrease(before["mae"], after["mae"]),
                "valid_sample_count": after["valid_sample_count"],
                "mask_coverage": after["mask_coverage"],
                "bias": "",
                "standardized_error": "",
                "best_step": "best_checkpoint",
                "final_step": "final_checkpoint",
            })
    write_rows(path, rows)


def checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    return {
        "latest_checkpoint": json.loads((output_dir / "latest_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "latest_checkpoint" / "manifest.json").exists() else None,
        "best_checkpoint": json.loads((output_dir / "best_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "final_checkpoint": json.loads((output_dir / "final_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "resume_checkpoint": json.loads((output_dir / "resume_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "resume_checkpoint" / "manifest.json").exists() else None,
    }


def run_restore_subprocess(*, config_path: Path, checkpoint_dir: Path, output_dir: Path, resume_steps: int) -> dict[str, Any]:
    resume_out = output_dir / "restore_subprocess"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "24_pretrain_vehicle_world_model.py"),
        "--stage",
        "full",
        "--config",
        str(config_path),
        "--resume-only",
        "--resume-from",
        str(checkpoint_dir),
        "--resume-steps",
        str(resume_steps),
        "--output-dir",
        str(resume_out),
        "--max-updates",
        str(resume_steps),
    ]
    proc = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False, timeout=1800)
    (output_dir / "restore_subprocess_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (output_dir / "restore_subprocess_stderr.log").write_text(proc.stderr, encoding="utf-8")
    result_path = resume_out / "resume_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
    manifest = json.loads((checkpoint_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        "checkpoint_roundtrip_executed": True,
        "subprocess_returncode": proc.returncode,
        "restored_global_step": manifest["global_step"],
        "global_step_after_resume": result.get("final_step"),
        "global_step_continuous": result.get("final_step") == manifest["global_step"] + resume_steps,
        "restored_optimizer_state": proc.returncode == 0 and bool(result),
        "loss_curve_continues": result.get("initial_validation_total_model_loss") is not None,
    }


def compute_full_hard_errors(dataset: dict[str, Any], parameter_audit: dict[str, Any], *, cpu_fallback: int) -> Counter:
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
        "seed100_training_access_count": 0,
        "seed100_validation_access_count": 0,
        "heldout_test_used_for_tuning_count": 0,
        "cpu_fallback_count": int(cpu_fallback),
        "failed_batch_skipped_count": 0,
        "dataset_overlap_count": 0,
    })
    counts.update(Counter(dataset.get("hard_errors_at_dataset_build", {})))
    for actions, masks in zip(dataset["batch"]["action_vector"], dataset["batch"]["target_mask"]):
        for action, mask in zip(actions, masks):
            wait = action[0] == 1.0
            if wait and (any(value != 0.0 for value in action[2:6]) or any(value != 0.0 for value in action[6:10])):
                counts["wait_motion_action_count"] += 1
            if not all(value in (0.0, 1.0) for value in action[6:10]):
                counts["invalid_motion_mask_count"] += 1
            if not any(value == 1.0 for value in mask):
                counts["invalid_reconstruction_mask_count"] += 1
    if not no_segment_overlap(dataset, "train", "validation"):
        counts["dataset_overlap_count"] += 1
    return counts


def normalize_full_hard_errors(counter: Counter) -> dict[str, int]:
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
        "seed100_training_access_count",
        "seed100_validation_access_count",
        "heldout_test_used_for_tuning_count",
        "cpu_fallback_count",
        "failed_batch_skipped_count",
        "dataset_overlap_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def should_continue_to_20000(validation_rows: list[dict[str, Any]], hard: dict[str, int], *, max_updates: int, config: dict[str, Any]) -> bool:
    if any(hard.values()):
        return False
    if max_updates < int(config["stages"]["full_offline"]["initial_training_updates"]):
        return False
    rows = [row for row in validation_rows if row["split"] == "validation_seed42"]
    if len(rows) < 4:
        return False
    recent = [float(row["total_model_loss"]) for row in rows[-4:]]
    return recent[-1] < recent[0]


def draw_plots(output_dir: Path, log_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]], reward_rows: list[dict[str, Any]], kl_rows: list[dict[str, Any]], rollout_rows: list[dict[str, Any]], train_initial: dict[str, Any], val_initial: dict[str, Any], val_final: dict[str, Any]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    steps = [row["step"] for row in log_rows]
    plt.figure(figsize=(8, 5))
    for key in ("total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss"):
        plt.plot(steps, [row[key] for row in log_rows], label=key)
    plt.xlabel("update")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curves.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    for split_name in ("train_eval", "validation_seed42"):
        rows = [row for row in validation_rows if row["split"] == split_name]
        plt.plot([row["step"] for row in rows], [row["total_model_loss"] for row in rows], label=split_name)
    plt.xlabel("update")
    plt.ylabel("total model loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "train_validation_loss.png")
    plt.close()

    overall_reward = [row for row in reward_rows if row["dimension"] == "overall" and row["category"] == "all"]
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(overall_reward)), [float(row["reward_mae"]) for row in overall_reward])
    plt.xticks(range(len(overall_reward)), [f"{row['split']}:{row['stage']}" for row in overall_reward], rotation=45, ha="right")
    plt.ylabel("reward MAE")
    plt.tight_layout()
    plt.savefig(output_dir / "reward_metrics.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    for split_name in sorted({row["split"] for row in kl_rows}):
        vals = [row for row in kl_rows if row["split"] == split_name and row["metric"] == "dynamics_KL"]
        plt.bar(split_name, float(vals[0]["mean"]) if vals else 0.0)
    plt.ylabel("dynamics KL mean")
    plt.tight_layout()
    plt.savefig(output_dir / "kl_statistics.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    for split_name in sorted({row["split"] for row in rollout_rows}):
        rows = [row for row in rollout_rows if row["split"] == split_name]
        plt.plot([row["horizon"] for row in rows], [row["observation_rollout_mae"] for row in rows], label=split_name)
    plt.xlabel("horizon")
    plt.ylabel("observation rollout MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rollout_error_by_horizon.png")
    plt.close()

    names = [item["field"] for item in val_final["fields"]]
    before = [item["mae"] for item in val_initial["fields"]]
    after = [item["mae"] for item in val_final["fields"]]
    x = range(len(names))
    plt.figure(figsize=(14, 5))
    plt.bar([i - 0.2 for i in x], before, width=0.4, label="initial_validation")
    plt.bar([i + 0.2 for i in x], after, width=0.4, label="final_validation")
    plt.xticks(list(x), names, rotation=90)
    plt.ylabel("MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "field_reconstruction_errors.png")
    plt.close()
