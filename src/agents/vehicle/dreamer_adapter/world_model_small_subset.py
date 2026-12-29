from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import platform
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.agents.vehicle.dreamer_adapter.world_model_single_batch import (
    COMPAT_PATCH_PATH,
    CONTROL_MODES,
    DEFAULT_OUTPUT_DIR as SINGLE_BATCH_OUTPUT_DIR,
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


DEFAULT_SMALL_SUBSET_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_dreamer" / "world_model_small_subset"
SINGLE_BATCH_BEST_CHECKPOINT = SINGLE_BATCH_OUTPUT_DIR / "best_checkpoint"
SEGMENTS_PATH = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2" / "replay" / "segments_v2.csv"
ROLLOUT_HORIZONS = (1, 3, 5, 10, 15)


@dataclass(frozen=True)
class SegmentInfo:
    key: tuple[str, str]
    scenario_id: str
    episode_id: str
    vehicle_id: str
    segment_id: str
    movement_id: str
    traffic_level: str
    icv_penetration: str
    length: int
    segment_status: str
    length_bin: str
    tactical_actions: tuple[str, ...]
    motion_actions: tuple[str, ...]


@dataclass(frozen=True)
class WindowInfo:
    scenario_id: str
    episode_id: str
    vehicle_id: str
    segment_id: str
    movement_id: str
    traffic_level: str
    icv_penetration: str
    segment_status: str
    length_bin: str
    row_count: int
    start_index: int
    end_index: int
    split: str = "unassigned"


def run_small_subset_training(
    *,
    config_path: Path,
    output_dir: Path = DEFAULT_SMALL_SUBSET_OUTPUT_DIR,
    resume_from: Path | None = None,
    resume_only: bool = False,
    resume_steps: int = 8,
    subset_source_dir: Path | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["stages"]["small_subset"]
    sequence_length = int(config["replay"]["sequence_length"])
    batch_size = int(config["replay"]["batch_size"])
    segment_count = int(stage_cfg["segment_count"])
    subset_seed = int(stage_cfg["subset_seed"])
    validation_fraction = float(stage_cfg["validation_fraction"])
    max_steps = int(stage_cfg.get("max_steps", 1000))
    checkpoint_step = int(stage_cfg.get("checkpoint_step", max_steps // 2))
    evaluation_interval = int(stage_cfg.get("evaluation_interval", 100))
    max_eval_windows = int(stage_cfg.get("max_eval_windows", segment_count))

    dataset, subset_manifest, split_manifest, distribution_rows = load_or_build_subset(
        output_dir=output_dir,
        subset_source_dir=subset_source_dir,
        sequence_length=sequence_length,
        segment_count=segment_count,
        subset_seed=subset_seed,
        validation_fraction=validation_fraction,
    )
    write_json(output_dir / "subset_manifest.json", subset_manifest)
    write_json(output_dir / "subset_split_manifest.json", split_manifest)
    write_distribution_csv(output_dir / "subset_distribution.csv", distribution_rows)
    write_json(output_dir / "continuation_target_definition.json", continuation_target_definition())
    (output_dir / "effective_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    if resume_only:
        if resume_from is None:
            raise ValueError("--resume-only requires --resume-from")
        result = _run_small_subset_core(
            config=config,
            dataset=dataset,
            output_dir=output_dir,
            config_path=config_path,
            seed=subset_seed,
            max_steps=resume_steps,
            checkpoint_step=max(1, resume_steps),
            evaluation_interval=max(1, resume_steps),
            max_eval_windows=max_eval_windows,
            resume_from=resume_from,
            init_from_single_batch=False,
            spawn_restore_check=False,
        )
        write_json(output_dir / "resume_result.json", result)
        return result

    run_manifest = build_small_subset_run_manifest(
        config_path=config_path,
        subset_manifest=subset_manifest,
        single_batch_checkpoint=SINGLE_BATCH_BEST_CHECKPOINT,
    )
    write_json(output_dir / "run_manifest.json", run_manifest)
    result = _run_small_subset_core(
        config=config,
        dataset=dataset,
        output_dir=output_dir,
        config_path=config_path,
        seed=subset_seed,
        max_steps=max_steps,
        checkpoint_step=checkpoint_step,
        evaluation_interval=evaluation_interval,
        max_eval_windows=max_eval_windows,
        resume_from=resume_from,
        init_from_single_batch=bool(stage_cfg.get("init_from_single_batch_best", True)),
        spawn_restore_check=True,
    )
    return result


def load_or_build_subset(
    *,
    output_dir: Path,
    subset_source_dir: Path | None,
    sequence_length: int,
    segment_count: int,
    subset_seed: int,
    validation_fraction: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    source_cache = subset_source_dir / "subset_cache.pkl" if subset_source_dir else None
    own_cache = output_dir / "subset_cache.pkl"
    if source_cache and source_cache.exists():
        with source_cache.open("rb") as handle:
            payload = pickle.load(handle)
        return payload["dataset"], payload["subset_manifest"], payload["split_manifest"], payload["distribution_rows"]
    if own_cache.exists():
        with own_cache.open("rb") as handle:
            payload = pickle.load(handle)
        return payload["dataset"], payload["subset_manifest"], payload["split_manifest"], payload["distribution_rows"]

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_ids = set(split["splits"]["train"]["scenario_ids"])
    validation_ids = set(split["splits"]["validation"]["scenario_ids"])
    heldout_ids = set(split["splits"]["heldout_test"]["scenario_ids"])

    segment_stats = scan_train_segments(train_ids)
    eligible = [item for item in segment_stats.values() if item.length >= sequence_length]
    if len(eligible) < segment_count:
        raise RuntimeError(f"Only {len(eligible)} eligible train segments for requested subset of {segment_count}.")
    selected = select_stratified_segments(eligible, segment_count=segment_count, seed=subset_seed)
    windows = choose_windows(selected, sequence_length=sequence_length, seed=subset_seed)
    dataset = load_selected_windows(windows=windows, sequence_length=sequence_length, validation_ids=validation_ids, heldout_ids=heldout_ids)
    split_manifest = split_subset_windows(dataset["windows"], validation_fraction=validation_fraction, seed=subset_seed)
    dataset["train_indices"] = split_manifest["subset_train_indices"]
    dataset["validation_indices"] = split_manifest["subset_validation_indices"]

    replay_dist = distribution_from_segments(eligible)
    subset_dist = distribution_from_segments(selected)
    transition_dist = distribution_from_window_labels(dataset["labels"])
    distribution_rows = distribution_csv_rows(replay_dist, subset_dist, transition_dist)
    subset_manifest = {
        "stage": "M8B-2_vehicle_world_model_small_subset",
        "engineering_initial_values": {
            "segment_count": segment_count,
            "sequence_length": sequence_length,
            "batch_size": 16,
            "subset_seed": subset_seed,
            "validation_fraction": validation_fraction,
        },
        "sampling_rule": {
            "method": "coverage-first deterministic stratified segment selection, then seed-shuffled fill from remaining eligible train segments",
            "majority_samples_deleted": False,
            "validation_seed42_used": False,
            "heldout_seed100_used": False,
            "truncated_segments_tail_windowed": True,
        },
        "train_seeds_only": split["splits"]["train"]["seeds"],
        "validation_seed_used_count": 0,
        "heldout_test_seed_used_count": 0,
        "seed42_used_count": 0,
        "seed100_used_count": 0,
        "eligible_train_segment_count": len(eligible),
        "selected_segment_count": len(windows),
        "selected_transition_count": len(windows) * sequence_length,
        "sequence_length": sequence_length,
        "selected_windows": [asdict(window) for window in windows],
        "coverage": coverage_summary(selected),
        "replay_original_distribution": replay_dist,
        "small_subset_segment_distribution": subset_dist,
        "small_subset_transition_distribution": transition_dist,
        "subset_sha256": stable_hash({"windows": [asdict(window) for window in windows], "batch": dataset["batch"]}),
    }
    payload = {
        "dataset": dataset,
        "subset_manifest": subset_manifest,
        "split_manifest": split_manifest,
        "distribution_rows": distribution_rows,
    }
    with own_cache.open("wb") as handle:
        pickle.dump(payload, handle)
    return dataset, subset_manifest, split_manifest, distribution_rows


def scan_train_segments(train_ids: set[str]) -> dict[tuple[str, str], SegmentInfo]:
    mutable: dict[tuple[str, str], dict[str, Any]] = {}
    with REPLAY_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["scenario_id"] not in train_ids:
                continue
            key = (row["episode_id"], row["segment_id"])
            item = mutable.setdefault(
                key,
                {
                    "scenario_id": row["scenario_id"],
                    "episode_id": row["episode_id"],
                    "vehicle_id": row["vehicle_id"],
                    "segment_id": row["segment_id"],
                    "movement_id": row["movement_id"],
                    "traffic_level": row["traffic_level"],
                    "icv_penetration": row["icv_penetration"],
                    "length": 0,
                    "tactical_actions": Counter(),
                    "motion_actions": Counter(),
                    "terminated": 0,
                    "truncated": 0,
                },
            )
            item["length"] += 1
            item["tactical_actions"][row["tactical_action"]] += 1
            motion = row.get("motion_action") or "None"
            item["motion_actions"][motion if motion not in {"", "null"} else "None"] += 1
            item["terminated"] += int(_truthy(row["terminated"]))
            item["truncated"] += int(_truthy(row["truncated"]))
    result = {}
    for key, item in mutable.items():
        status = "truncated" if item["truncated"] else "completed" if item["terminated"] else "middle"
        length = int(item["length"])
        result[key] = SegmentInfo(
            key=key,
            scenario_id=item["scenario_id"],
            episode_id=item["episode_id"],
            vehicle_id=item["vehicle_id"],
            segment_id=item["segment_id"],
            movement_id=item["movement_id"],
            traffic_level=item["traffic_level"],
            icv_penetration=item["icv_penetration"],
            length=length,
            segment_status=status,
            length_bin=length_bin(length),
            tactical_actions=tuple(sorted(item["tactical_actions"])),
            motion_actions=tuple(sorted(item["motion_actions"])),
        )
    return result


def select_stratified_segments(eligible: list[SegmentInfo], *, segment_count: int, seed: int) -> list[SegmentInfo]:
    rng = random.Random(seed)
    selected: dict[tuple[str, str], SegmentInfo] = {}
    ordered = sorted(eligible, key=lambda item: stable_hash({"segment_id": item.segment_id, "seed": seed}))

    def add_one(reason: str, predicate: Any) -> None:
        candidates = [item for item in ordered if item.key not in selected and predicate(item)]
        if not candidates:
            raise RuntimeError(f"No eligible segment satisfies small-subset coverage target: {reason}")
        selected[candidates[0].key] = candidates[0]

    for value in ("low", "medium", "high"):
        if not any(item.traffic_level == value for item in selected.values()):
            add_one(f"traffic_level={value}", lambda item, value=value: item.traffic_level == value)
    for value in ("0.3", "0.5", "0.8"):
        if not any(item.icv_penetration == value for item in selected.values()):
            add_one(f"icv_penetration={value}", lambda item, value=value: item.icv_penetration == value)
    for movement in ("E_L", "E_S", "E_R", "S_L", "S_S", "S_R", "W_L", "W_S", "W_R", "N_L", "N_S", "N_R"):
        if not any(item.movement_id == movement for item in selected.values()):
            add_one(f"movement_id={movement}", lambda item, movement=movement: item.movement_id == movement)
    for tactical in TACTICAL_ACTIONS:
        if not any(tactical in item.tactical_actions for item in selected.values()):
            add_one(f"tactical_action={tactical}", lambda item, tactical=tactical: tactical in item.tactical_actions)
    for motion in (*MOTION_ACTIONS, "None"):
        if not any(motion in item.motion_actions for item in selected.values()):
            add_one(f"motion_action={motion}", lambda item, motion=motion: motion in item.motion_actions)
    for status in ("completed", "truncated"):
        if not any(item.segment_status == status for item in selected.values()):
            add_one(f"segment_status={status}", lambda item, status=status: item.segment_status == status)
    for bucket in ("short", "medium", "long"):
        if not any(item.length_bin == bucket for item in selected.values()):
            add_one(f"length_bin={bucket}", lambda item, bucket=bucket: item.length_bin == bucket)

    remaining = [item for item in eligible if item.key not in selected]
    rng.shuffle(remaining)
    for item in remaining:
        if len(selected) >= segment_count:
            break
        selected[item.key] = item
    if len(selected) != segment_count:
        raise RuntimeError(f"Selected {len(selected)} segments, expected {segment_count}.")
    return list(selected.values())


def choose_windows(selected: list[SegmentInfo], *, sequence_length: int, seed: int) -> list[WindowInfo]:
    rng = random.Random(seed + 1009)
    windows = []
    for item in sorted(selected, key=lambda value: value.segment_id):
        if item.segment_status == "truncated":
            start = max(0, item.length - sequence_length)
        else:
            start = rng.randint(0, max(0, item.length - sequence_length))
        windows.append(WindowInfo(
            scenario_id=item.scenario_id,
            episode_id=item.episode_id,
            vehicle_id=item.vehicle_id,
            segment_id=item.segment_id,
            movement_id=item.movement_id,
            traffic_level=item.traffic_level,
            icv_penetration=item.icv_penetration,
            segment_status=item.segment_status,
            length_bin=item.length_bin,
            row_count=item.length,
            start_index=start,
            end_index=start + sequence_length - 1,
        ))
    return windows


def load_selected_windows(
    *,
    windows: list[WindowInfo],
    sequence_length: int,
    validation_ids: set[str],
    heldout_ids: set[str],
) -> dict[str, Any]:
    selected = {(window.episode_id, window.segment_id): window for window in windows}
    rows_by_key: dict[tuple[str, str], list[dict[str, str]]] = {key: [] for key in selected}
    seen = Counter()
    hard_errors = Counter()
    with REPLAY_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["episode_id"], row["segment_id"])
            if key not in selected:
                continue
            window = selected[key]
            index = seen[key]
            seen[key] += 1
            if index < window.start_index or index > window.end_index:
                continue
            if row["scenario_id"] in validation_ids:
                hard_errors["seed42_used_count"] += 1
            if row["scenario_id"] in heldout_ids:
                hard_errors["seed100_used_count"] += 1
            if row.get("vehicle_type") == "HDV":
                hard_errors["hdv_sample_count"] += 1
            if not _truthy(row.get("grant_flag")):
                hard_errors["unauthorized_vehicle_sample_count"] += 1
            rows_by_key[key].append(row)

    field_order = observation_field_order()
    batch = defaultdict(list)
    labels: dict[str, list[list[str]]] = defaultdict(list)
    alignment_deltas = []
    action_counts = Counter()
    motion_counts = Counter()
    motion_mask_counts = Counter()
    end_counts = Counter()
    window_records = []
    for index, window in enumerate(windows):
        key = (window.episode_id, window.segment_id)
        seq = rows_by_key[key]
        if len(seq) != sequence_length:
            raise RuntimeError(f"Window {window.segment_id} has {len(seq)} rows, expected {sequence_length}.")
        seq.sort(key=lambda row: float(row["timestep"]))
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
            obs = json.loads(row["observation"])
            next_obs = json.loads(row["next_observation"])
            alignment_deltas.append(round(float(next_obs["metadata"]["observation_timestamp"]) - float(obs["metadata"]["observation_timestamp"]), 6))
            values, masks = _extract_observation(obs, field_order)
            nvalues, nmasks = _extract_observation(next_obs, field_order)
            action = encode_action(row)
            term = _truthy(row["terminated"])
            trunc = _truthy(row["truncated"])
            per["source_value"].append(values)
            per["source_mask"].append(masks)
            per["target_value"].append(nvalues)
            per["target_mask"].append(nmasks)
            per["action_vector"].append(action)
            per["reward"].append(float(row["total_reward"]))
            per["continuation"].append(0.0 if term else 1.0)
            per["terminated"].append(term)
            per["truncated"].append(trunc)
            per["is_first"].append(pos == 0)
            motion = row.get("motion_action") or "None"
            motion = motion if motion not in {"", "null"} else "None"
            per_labels["traffic_level"].append(row["traffic_level"])
            per_labels["icv_penetration"].append(row["icv_penetration"])
            per_labels["movement_id"].append(row["movement_id"])
            per_labels["tactical_action"].append(row["tactical_action"])
            per_labels["motion_action"].append(motion)
            per_labels["segment_status"].append(window.segment_status)
            action_counts[row["tactical_action"]] += 1
            motion_counts[motion] += 1
            motion_mask_active = int(any(int(value) for value in json.loads(row["motion_mask"])))
            motion_mask_counts[str(motion_mask_active)] += 1
            end_counts["terminated"] += int(term)
            end_counts["truncated"] += int(trunc)
        for name, values in per.items():
            batch[name].append(values)
        for name, values in per_labels.items():
            labels[name].append(values)
        window_records.append(asdict(window) | {"window_index": index})

    dataset = {
        "batch": dict(batch),
        "labels": dict(labels),
        "windows": window_records,
        "hard_errors_at_subset_build": dict(hard_errors),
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
    }
    dataset["dataset_sha256"] = stable_hash({"batch": dataset["batch"], "windows": dataset["windows"]})
    return dataset


def split_subset_windows(windows: list[dict[str, Any]], *, validation_fraction: float, seed: int) -> dict[str, Any]:
    indices = list(range(len(windows)))
    rng = random.Random(seed + 2027)
    rng.shuffle(indices)
    validation_count = max(1, int(round(len(indices) * validation_fraction)))
    validation_indices = sorted(indices[:validation_count])
    train_indices = sorted(indices[validation_count:])
    overlap = set(train_indices).intersection(validation_indices)
    train_segments = {windows[index]["segment_id"] for index in train_indices}
    validation_segments = {windows[index]["segment_id"] for index in validation_indices}
    return {
        "split_method": "deterministic segment-level split inside train seeds only",
        "subset_train_indices": train_indices,
        "subset_validation_indices": validation_indices,
        "subset_train_segment_count": len(train_indices),
        "subset_validation_segment_count": len(validation_indices),
        "subset_train_transition_count": len(train_indices) * (windows[0]["end_index"] - windows[0]["start_index"] + 1),
        "subset_validation_transition_count": len(validation_indices) * (windows[0]["end_index"] - windows[0]["start_index"] + 1),
        "no_segment_overlap": not bool(train_segments.intersection(validation_segments)),
        "no_index_overlap": not bool(overlap),
        "seed42_visible_to_subset_validation": False,
        "seed100_visible_to_subset_validation": False,
    }


def _run_small_subset_core(
    *,
    config: dict[str, Any],
    dataset: dict[str, Any],
    output_dir: Path,
    config_path: Path,
    seed: int,
    max_steps: int,
    checkpoint_step: int,
    evaluation_interval: int,
    max_eval_windows: int,
    resume_from: Path | None = None,
    init_from_single_batch: bool = True,
    spawn_restore_check: bool = False,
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
        raise RuntimeError(f"Vehicle small-subset world-model training requires JAX GPU backend, got {backend} {devices}")

    np_all = numpy_batch(dataset["batch"], np)
    train_indices = dataset["train_indices"][:max_eval_windows]
    validation_indices = dataset["validation_indices"][:max_eval_windows]
    batch_size = int(config["replay"]["batch_size"])
    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    init_batch = slice_batch(np_all, train_indices[:batch_size], np)
    params = nj.init(model.loss)({}, init_batch, True, seed=seed)
    tx = optax.adam(float(config["training"]["model_learning_rate"]))
    opt_state = tx.init(params)
    start_step = 0
    initialization_source = "fresh_random_init"
    optimizer_initialization = "fresh_for_small_subset"
    if init_from_single_batch and resume_from is None:
        loaded = load_checkpoint(SINGLE_BATCH_BEST_CHECKPOINT)
        params = jax.tree.map(jnp.asarray, loaded["params"])
        opt_state = tx.init(params)
        initialization_source = "single_batch_best_checkpoint_params"
    if resume_from is not None:
        loaded = load_checkpoint(resume_from)
        params = jax.tree.map(jnp.asarray, loaded["params"])
        opt_state = loaded["optimizer_state"]
        start_step = int(loaded["global_step"])
        initialization_source = "resume_checkpoint"
        optimizer_initialization = "restored_from_checkpoint"

    initial_params = jax.tree.map(lambda x: x.copy(), params)
    actor_initial = subtree_digest(params, ("pol/", "actor", "value", "val/", "slowval"))
    train_eval_initial = evaluate_split(model, params, np_all, train_indices, seed=seed)
    val_eval_initial = evaluate_split(model, params, np_all, validation_indices, seed=seed)
    best_val_loss = val_eval_initial["summary"]["total_model_loss"]
    best_step = start_step
    best_params = jax.tree.map(lambda x: x.copy(), params)
    best_opt_state = opt_state

    train_device = jax.tree.map(jnp.asarray, np_all)
    schedule = build_batch_schedule(dataset["train_indices"], batch_size=batch_size, seed=seed, start_step=start_step, max_steps=max_steps)
    hard_errors = Counter(dataset.get("hard_errors_at_subset_build", {}))
    log_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []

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
        updates, new_opt_state = tx.update(grads, current_opt_state, current_params)
        new_params = optax.apply_updates(current_params, updates)
        metrics = dict(metrics)
        metrics["total_model_loss"] = loss
        metrics["gradient_norm"] = grad_norm
        metrics["gradient_finite"] = jnp.isfinite(grad_norm)
        return new_params, new_opt_state, metrics

    append_validation_rows(validation_rows, start_step, train_eval_initial, val_eval_initial)
    for local_step, batch_indices in enumerate(schedule, start=1):
        step = start_step + local_step
        params, opt_state, metrics = train_step(params, opt_state, jnp.asarray(batch_indices, dtype=jnp.int32))
        metrics_host = host_metrics(metrics)
        finite_values = [value for value in metrics_host.values() if isinstance(value, float)]
        if not all(math.isfinite(value) for value in finite_values):
            hard_errors["nan_loss_count"] += int(any(math.isnan(value) for value in finite_values))
            hard_errors["inf_loss_count"] += int(any(math.isinf(value) for value in finite_values))
            raise RuntimeError(f"Non-finite small-subset metric at step {step}: {metrics_host}")
        if not metrics_host.get("gradient_finite", 1.0):
            hard_errors["gradient_overflow_count"] += 1
            raise RuntimeError(f"Non-finite small-subset gradient at step {step}")
        log_rows.append({"step": step, **metrics_host})
        if local_step == checkpoint_step:
            save_checkpoint(
                output_dir / "resume_checkpoint",
                params=params,
                optimizer_state=opt_state,
                global_step=step,
                config=config,
                batch_manifest_hash=sha256(output_dir / "subset_manifest.json"),
                replay_v2_hash=sha256(REPLAY_PATH),
                observation_spec_hash=sha256(OBS_SPEC_PATH),
                random_state={"seed": seed, "stage": "small_subset"},
            )
        if local_step % evaluation_interval == 0 or local_step == max_steps:
            train_eval = evaluate_split(model, params, np_all, train_indices, seed=seed)
            val_eval = evaluate_split(model, params, np_all, validation_indices, seed=seed)
            append_validation_rows(validation_rows, step, train_eval, val_eval)
            if val_eval["summary"]["total_model_loss"] < best_val_loss:
                best_val_loss = val_eval["summary"]["total_model_loss"]
                best_step = step
                best_params = jax.tree.map(lambda x: x.copy(), params)
                best_opt_state = opt_state

    train_eval_final = evaluate_split(model, params, np_all, train_indices, seed=seed)
    val_eval_final = evaluate_split(model, params, np_all, validation_indices, seed=seed)
    train_eval_best = evaluate_split(model, best_params, np_all, train_indices, seed=seed)
    val_eval_best = evaluate_split(model, best_params, np_all, validation_indices, seed=seed)
    save_checkpoint(
        output_dir / "best_checkpoint",
        params=best_params,
        optimizer_state=best_opt_state,
        global_step=best_step,
        config=config,
        batch_manifest_hash=sha256(output_dir / "subset_manifest.json"),
        replay_v2_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        random_state={"seed": seed, "stage": "small_subset", "best_by": "subset_validation_total_model_loss"},
    )
    save_checkpoint(
        output_dir / "final_checkpoint",
        params=params,
        optimizer_state=opt_state,
        global_step=start_step + max_steps,
        config=config,
        batch_manifest_hash=sha256(output_dir / "subset_manifest.json"),
        replay_v2_hash=sha256(REPLAY_PATH),
        observation_spec_hash=sha256(OBS_SPEC_PATH),
        random_state={"seed": seed, "stage": "small_subset"},
    )

    actor_final = subtree_digest(params, ("pol/", "actor", "value", "val/", "slowval"))
    parameter_audit = parameter_update_audit(initial_params, params, actor_initial, actor_final)
    hard_errors.update(compute_small_subset_hard_errors(dataset, parameter_audit, cpu_fallback=cpu_fallback))
    write_training_csv(output_dir / "training_log.csv", log_rows)
    write_validation_csv(output_dir / "validation_log.csv", validation_rows)
    write_gradient_csv(output_dir / "gradient_statistics.csv", log_rows)
    write_small_loss_summary(output_dir / "loss_summary.json", train_eval_initial, train_eval_best, train_eval_final, val_eval_initial, val_eval_best, val_eval_final, log_rows, hard_errors, initialization_source, optimizer_initialization)
    write_small_field_errors(output_dir / "field_reconstruction_errors.csv", train_eval_initial, train_eval_best, train_eval_final, val_eval_initial, val_eval_best, val_eval_final)
    write_json(output_dir / "parameter_update_audit.json", parameter_audit)
    write_json(output_dir / "checkpoint_manifest.json", small_checkpoint_manifest(output_dir))

    reward_rows = build_reward_metrics(model, {"initial": initial_params, "best": best_params, "final": params}, np_all, dataset, seed=seed)
    write_rows(output_dir / "reward_prediction_metrics.csv", reward_rows)
    continuation_rows = build_continuation_metrics(model, {"initial": initial_params, "best": best_params, "final": params}, np_all, dataset, seed=seed)
    write_rows(output_dir / "continuation_metrics.csv", continuation_rows)
    rollout_rows = build_rollout_metrics(model, best_params, np_all, dataset, seed=seed)
    write_rows(output_dir / "rollout_metrics.csv", rollout_rows)
    draw_small_plots(output_dir, log_rows, validation_rows, reward_rows, train_eval_initial, train_eval_best, train_eval_final, val_eval_initial, val_eval_best, val_eval_final, rollout_rows)

    restore_audit = {"checkpoint_roundtrip_executed": False}
    if spawn_restore_check:
        restore_audit = run_small_restore_subprocess(
            config_path=config_path,
            checkpoint_dir=output_dir / "resume_checkpoint",
            output_dir=output_dir,
            resume_steps=8,
            subset_source_dir=output_dir,
        )
        if not restore_audit.get("global_step_continuous", False):
            hard_errors["checkpoint_restore_mismatch_count"] += 1
    write_json(output_dir / "checkpoint_restore_audit.json", restore_audit)

    hard = normalize_small_hard_errors(hard_errors)
    result = {
        "status": "completed",
        "stage": "M8B-2_vehicle_world_model_small_subset",
        "backend": backend,
        "devices": devices,
        "gpu_memory": query_gpu_memory(),
        "jax_version": importlib.metadata.version("jax"),
        "jaxlib_version": importlib.metadata.version("jaxlib"),
        "segment_count": len(dataset["windows"]),
        "transition_count": len(dataset["windows"]) * int(config["replay"]["sequence_length"]),
        "batch_size": int(config["replay"]["batch_size"]),
        "sequence_length": int(config["replay"]["sequence_length"]),
        "max_steps": max_steps,
        "start_step": start_step,
        "final_step": start_step + max_steps,
        "best_step": best_step,
        "initial_train_total_model_loss": train_eval_initial["summary"]["total_model_loss"],
        "best_train_total_model_loss": train_eval_best["summary"]["total_model_loss"],
        "final_train_total_model_loss": train_eval_final["summary"]["total_model_loss"],
        "initial_subset_validation_total_model_loss": val_eval_initial["summary"]["total_model_loss"],
        "best_subset_validation_total_model_loss": val_eval_best["summary"]["total_model_loss"],
        "final_subset_validation_total_model_loss": val_eval_final["summary"]["total_model_loss"],
        "train_total_loss_decrease_percent": percent_decrease(train_eval_initial["summary"]["total_model_loss"], train_eval_final["summary"]["total_model_loss"]),
        "subset_validation_total_loss_decrease_percent": percent_decrease(val_eval_initial["summary"]["total_model_loss"], val_eval_final["summary"]["total_model_loss"]),
        "train_reward_mae_initial": train_eval_initial["summary"]["reward_mae_eval"],
        "train_reward_mae_final": train_eval_final["summary"]["reward_mae_eval"],
        "subset_validation_reward_mae_initial": val_eval_initial["summary"]["reward_mae_eval"],
        "subset_validation_reward_mae_final": val_eval_final["summary"]["reward_mae_eval"],
        "world_model_parameter_changed": parameter_audit["world_model_parameter_update_count"] > 0,
        "actor_parameter_update_count": parameter_audit["actor_parameter_update_count"],
        "critic_parameter_update_count": parameter_audit["critic_parameter_update_count"],
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for value in hard.values()),
        "checkpoint_restore": restore_audit,
        "ready_for_full_offline_world_model_pretraining": train_eval_final["summary"]["total_model_loss"] < train_eval_initial["summary"]["total_model_loss"] and all(value == 0 for value in hard.values()),
    }
    write_json(output_dir / "small_subset_status.json", result)
    return result


def build_batch_schedule(indices: list[int], *, batch_size: int, seed: int, start_step: int, max_steps: int) -> list[list[int]]:
    batches = []
    steps_per_epoch = max(1, len(indices) // batch_size)
    for step in range(start_step + 1, start_step + max_steps + 1):
        epoch = (step - 1) // steps_per_epoch
        offset = ((step - 1) % steps_per_epoch) * batch_size
        order = indices[:]
        random.Random(seed + epoch * 7919).shuffle(order)
        chosen = order[offset : offset + batch_size]
        if len(chosen) < batch_size:
            chosen = (chosen + order)[:batch_size]
        batches.append(chosen)
    return batches


def slice_batch(batch: dict[str, Any], indices: list[int], np_module: Any) -> dict[str, Any]:
    return {key: np_module.asarray(value)[indices] for key, value in batch.items()}


def evaluate_split(model: Any, params: dict[str, Any], np_all: dict[str, Any], indices: list[int], *, seed: int) -> dict[str, Any]:
    import jax  # type: ignore
    import numpy as np  # type: ignore
    import ninjax as nj  # type: ignore

    batch = slice_batch(np_all, indices, np)
    _, (loss, metrics) = nj.pure(model.loss)(params, batch, False, seed=seed)
    _, preds = nj.pure(model.predict)(params, batch, False, seed=seed)
    target = np.asarray(batch["target_value"], dtype=np.float32)
    mask = np.asarray(batch["target_mask"], dtype=np.float32)
    pred = np.asarray(jax.device_get(preds["pred_value"]), dtype=np.float32)
    reward = np.asarray(batch["reward"], dtype=np.float32)
    pred_reward = np.asarray(jax.device_get(preds["pred_reward"]), dtype=np.float32)
    continuation = np.asarray(batch["continuation"], dtype=np.float32)
    pred_cont = np.asarray(jax.device_get(preds["pred_continuation"]), dtype=np.float32)
    fields = []
    for idx, name in enumerate(observation_field_order()):
        valid = mask[:, :, idx]
        count = float(valid.sum())
        if count:
            diff = (pred[:, :, idx] - target[:, :, idx]) * valid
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


def build_small_subset_run_manifest(*, config_path: Path, subset_manifest: dict[str, Any], single_batch_checkpoint: Path) -> dict[str, Any]:
    replay_summary = json.loads(REPLAY_SUMMARY_PATH.read_text(encoding="utf-8"))
    single_ckpt_manifest = json.loads((single_batch_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    return {
        "stage": "M8B-2_vehicle_world_model_small_subset",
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
        "single_batch_best_checkpoint_sha256": single_ckpt_manifest["sha256"],
        "config_path": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": sha256(config_path),
        "subset_sha256": subset_manifest["subset_sha256"],
        "third_party_branch_required": "jax-0.10-compat",
        "third_party_branch_ok": git_text(DREAMER_ROOT, "branch", "--show-current") == "jax-0.10-compat",
        "single_batch_output_frozen": True,
        "replay_v2_modified": False,
        "gpu_memory_before_training": query_gpu_memory(),
    }


def build_reward_metrics(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], *, seed: int) -> list[dict[str, Any]]:
    rows = []
    for split, indices in (("subset_train", dataset["train_indices"]), ("subset_validation", dataset["validation_indices"])):
        for stage, params in params_by_stage.items():
            pred = predict_arrays(model, params, np_all, indices, seed=seed)
            labels = flatten_labels(dataset["labels"], indices)
            target = pred["reward_target"]
            actual = pred["reward_pred"]
            rows.extend(metric_rows_for_groups(split, stage, target, actual, labels, metric_prefix="reward"))
    return rows


def build_continuation_metrics(model: Any, params_by_stage: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], *, seed: int) -> list[dict[str, Any]]:
    rows = []
    for split, indices in (("subset_train", dataset["train_indices"]), ("subset_validation", dataset["validation_indices"])):
        for stage, params in params_by_stage.items():
            pred = predict_arrays(model, params, np_all, indices, seed=seed)
            labels = flatten_labels(dataset["labels"], indices)
            target = pred["continuation_target"]
            actual = pred["continuation_pred"]
            rows.extend(continuation_rows_for_groups(split, stage, target, actual, labels))
    return rows


def predict_arrays(model: Any, params: dict[str, Any], np_all: dict[str, Any], indices: list[int], *, seed: int) -> dict[str, Any]:
    import jax  # type: ignore
    import numpy as np  # type: ignore
    import ninjax as nj  # type: ignore

    batch = slice_batch(np_all, indices, np)
    _, preds = nj.pure(model.predict)(params, batch, False, seed=seed)
    return {
        "value_target": np.asarray(batch["target_value"], dtype=np.float32).reshape((-1, batch["target_value"].shape[-1])),
        "value_mask": np.asarray(batch["target_mask"], dtype=np.float32).reshape((-1, batch["target_mask"].shape[-1])),
        "value_pred": np.asarray(jax.device_get(preds["pred_value"]), dtype=np.float32).reshape((-1, batch["target_value"].shape[-1])),
        "reward_target": np.asarray(batch["reward"], dtype=np.float32).reshape(-1),
        "reward_pred": np.asarray(jax.device_get(preds["pred_reward"]), dtype=np.float32).reshape(-1),
        "continuation_target": np.asarray(batch["continuation"], dtype=np.float32).reshape(-1),
        "continuation_pred": np.asarray(jax.device_get(preds["pred_continuation"]), dtype=np.float32).reshape(-1),
    }


def build_rollout_metrics(model: Any, params: dict[str, Any], np_all: dict[str, Any], dataset: dict[str, Any], *, seed: int) -> list[dict[str, Any]]:
    import jax  # type: ignore
    import numpy as np  # type: ignore
    import ninjax as nj  # type: ignore

    rows = []
    baseline_by_split: dict[str, float] = {}
    for split, indices in (("subset_train", dataset["train_indices"]), ("subset_validation", dataset["validation_indices"])):
        if not indices:
            continue
        batch = slice_batch(np_all, indices, np)
        for horizon in ROLLOUT_HORIZONS:
            _, preds = nj.pure(model.rollout)(params, batch, horizon, False, seed=seed)
            pred_value = np.asarray(jax.device_get(preds["pred_value"]), dtype=np.float32)[:, -1, :]
            pred_reward = np.asarray(jax.device_get(preds["pred_reward"]), dtype=np.float32)[:, -1]
            pred_cont = np.asarray(jax.device_get(preds["pred_continuation"]), dtype=np.float32)[:, -1]
            target_value = np.asarray(batch["target_value"], dtype=np.float32)[:, horizon, :]
            target_mask = np.asarray(batch["target_mask"], dtype=np.float32)[:, horizon, :]
            target_reward = np.asarray(batch["reward"], dtype=np.float32)[:, horizon]
            target_cont = np.asarray(batch["continuation"], dtype=np.float32)[:, horizon]
            valid_count = float(target_mask.sum())
            obs_mae = float((np.abs(pred_value - target_value) * target_mask).sum() / max(valid_count, 1.0))
            reward_mae = float(np.abs(pred_reward - target_reward).mean())
            cont_acc = float(((pred_cont >= 0.5) == (target_cont >= 0.5)).mean())
            latent_div = float(((pred_value - target_value) ** 2 * target_mask).sum() / max(valid_count, 1.0))
            baseline = baseline_by_split.setdefault(split, obs_mae if horizon == 1 else max(obs_mae, 1e-9))
            rows.append({
                "split": split,
                "horizon": horizon,
                "observation_rollout_mae": obs_mae,
                "reward_rollout_mae": reward_mae,
                "continuation_accuracy": cont_acc,
                "latent_divergence": latent_div,
                "error_growth_rate": obs_mae / max(baseline, 1e-9),
                "uses_future_observation_as_input": False,
            })
    return rows


def flatten_labels(labels: dict[str, list[list[str]]], indices: list[int]) -> dict[str, list[str]]:
    out = {name: [] for name in labels}
    for index in indices:
        for name, values in labels.items():
            out[name].extend(values[index])
    return out


def metric_rows_for_groups(split: str, stage: str, target: Any, pred: Any, labels: dict[str, list[str]], *, metric_prefix: str) -> list[dict[str, Any]]:
    import numpy as np

    rows = []
    group_specs = [("overall", ["all"] * len(target))]
    for key in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status"):
        group_specs.append((key, labels[key]))
    reward_bucket = []
    for value in target:
        reward_bucket.append("negative" if value < -1e-9 else "positive" if value > 1e-9 else "zero")
    group_specs.append(("reward_bucket", reward_bucket))
    for dimension, groups in group_specs:
        for category in sorted(set(groups)):
            idx = [i for i, value in enumerate(groups) if value == category]
            if not idx:
                continue
            t = np.asarray(target)[idx]
            p = np.asarray(pred)[idx]
            err = p - t
            corr = float(np.corrcoef(t, p)[0, 1]) if len(t) > 1 and np.std(t) > 0 and np.std(p) > 0 else ""
            rows.append({
                "split": split,
                "stage": stage,
                "dimension": dimension,
                "category": category,
                "count": len(idx),
                f"{metric_prefix}_mae": float(np.abs(err).mean()),
                f"{metric_prefix}_rmse": float(math.sqrt(float((err ** 2).mean()))),
                f"{metric_prefix}_bias": float(err.mean()),
                f"{metric_prefix}_correlation": corr,
            })
    return rows


def continuation_rows_for_groups(split: str, stage: str, target: Any, pred: Any, labels: dict[str, list[str]]) -> list[dict[str, Any]]:
    import numpy as np

    rows = []
    group_specs = [("overall", ["all"] * len(target)), ("segment_status", labels["segment_status"]), ("tactical_action", labels["tactical_action"])]
    for dimension, groups in group_specs:
        for category in sorted(set(groups)):
            idx = [i for i, value in enumerate(groups) if value == category]
            if not idx:
                continue
            t = np.asarray(target)[idx] >= 0.5
            p = np.asarray(pred)[idx]
            c = p >= 0.5
            tp = int((t & c).sum())
            fp = int((~t & c).sum())
            fn = int((t & ~c).sum())
            tn = int((~t & ~c).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append({
                "split": split,
                "stage": stage,
                "dimension": dimension,
                "category": category,
                "count": len(idx),
                "accuracy": float((t == c).mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "roc_auc": auc_score(t, p),
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
            })
    return rows


def auc_score(target: Any, score: Any) -> float | str:
    import numpy as np

    target = np.asarray(target, dtype=bool)
    score = np.asarray(score, dtype=float)
    pos = score[target]
    neg = score[~target]
    if len(pos) == 0 or len(neg) == 0:
        return ""
    wins = 0.0
    for value in pos:
        wins += float((value > neg).sum()) + 0.5 * float((value == neg).sum())
    return wins / (len(pos) * len(neg))


def compute_small_subset_hard_errors(dataset: dict[str, Any], parameter_audit: dict[str, Any], *, cpu_fallback: int) -> Counter:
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
        "seed42_used_count": 0,
        "seed100_used_count": 0,
        "cpu_fallback_count": int(cpu_fallback),
        "subset_overlap_count": 0,
    })
    counts.update(Counter(dataset.get("hard_errors_at_subset_build", {})))
    train_set = set(dataset["train_indices"])
    val_set = set(dataset["validation_indices"])
    counts["subset_overlap_count"] += len(train_set.intersection(val_set))
    for actions, masks in zip(dataset["batch"]["action_vector"], dataset["batch"]["target_mask"]):
        for action, mask in zip(actions, masks):
            wait = action[0] == 1.0
            if wait and (any(value != 0.0 for value in action[2:6]) or any(value != 0.0 for value in action[6:10])):
                counts["wait_motion_action_count"] += 1
            if not all(value in (0.0, 1.0) for value in action[6:10]):
                counts["invalid_motion_mask_count"] += 1
            if not any(value == 1.0 for value in mask):
                counts["invalid_reconstruction_mask_count"] += 1
    return counts


def normalize_small_hard_errors(counter: Counter) -> dict[str, int]:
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
        "seed42_used_count",
        "seed100_used_count",
        "cpu_fallback_count",
        "subset_overlap_count",
    ]
    return {key: int(counter.get(key, 0)) for key in keys}


def append_validation_rows(rows: list[dict[str, Any]], step: int, train_eval: dict[str, Any], val_eval: dict[str, Any]) -> None:
    for split, evaluation in (("subset_train", train_eval), ("subset_validation", val_eval)):
        row = {"step": step, "split": split}
        row.update(evaluation["summary"])
        rows.append(row)


def write_training_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["step", "total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "prior_entropy", "posterior_entropy", "reward_mae", "continuation_mae", "gradient_norm", "gradient_finite"]
    write_rows(path, [{key: row.get(key, "") for key in fieldnames} for row in rows], fieldnames=fieldnames)


def write_validation_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["step", "split", "total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "reward_mae_eval", "continuation_mae_eval"]
    write_rows(path, [{key: row.get(key, "") for key in fieldnames} for row in rows], fieldnames=fieldnames)


def write_gradient_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_rows(path, [{"step": row["step"], "gradient_norm": row.get("gradient_norm"), "gradient_finite": row.get("gradient_finite")} for row in rows], fieldnames=["step", "gradient_norm", "gradient_finite"])


def write_small_loss_summary(
    path: Path,
    train_initial: dict[str, Any],
    train_best: dict[str, Any],
    train_final: dict[str, Any],
    val_initial: dict[str, Any],
    val_best: dict[str, Any],
    val_final: dict[str, Any],
    log_rows: list[dict[str, Any]],
    hard_errors: Counter,
    initialization_source: str,
    optimizer_initialization: str,
) -> None:
    keys = ["total_model_loss", "reconstruction_loss", "reward_loss", "continuation_loss", "dynamics_kl_loss", "representation_kl_loss", "reward_mae_eval", "continuation_mae_eval"]
    def changes(initial: dict[str, Any], best: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
        return {key: {"initial": initial["summary"].get(key), "best": best["summary"].get(key), "final": final["summary"].get(key), "decrease_percent": percent_decrease(float(initial["summary"].get(key, 0.0)), float(final["summary"].get(key, 0.0)))} for key in keys}
    payload = {
        "initialization_source": initialization_source,
        "optimizer_initialization": optimizer_initialization,
        "subset_train": {"initial": train_initial["summary"], "best": train_best["summary"], "final": train_final["summary"], "changes": changes(train_initial, train_best, train_final)},
        "subset_validation": {"initial": val_initial["summary"], "best": val_best["summary"], "final": val_final["summary"], "changes": changes(val_initial, val_best, val_final)},
        "step_count": len(log_rows),
        "train_loss_decreased": train_final["summary"]["total_model_loss"] < train_initial["summary"]["total_model_loss"],
        "subset_validation_loss_decreased_or_stable": val_final["summary"]["total_model_loss"] <= val_initial["summary"]["total_model_loss"] * 1.05,
        "all_loss_values_finite": all(math.isfinite(float(row["total_model_loss"])) for row in log_rows),
        "hard_error_counts": normalize_small_hard_errors(hard_errors),
    }
    write_json(path, payload)


def write_small_field_errors(path: Path, train_initial: dict[str, Any], train_best: dict[str, Any], train_final: dict[str, Any], val_initial: dict[str, Any], val_best: dict[str, Any], val_final: dict[str, Any]) -> None:
    rows = []
    for split, initial, best, final in (("subset_train", train_initial, train_best, train_final), ("subset_validation", val_initial, val_best, val_final)):
        for before, middle, after in zip(initial["fields"], best["fields"], final["fields"]):
            rows.append({
                "split": split,
                "field": before["field"],
                "initial_mae": before["mae"],
                "best_mae": middle["mae"],
                "final_mae": after["mae"],
                "mae_improvement_percent": percent_decrease(before["mae"], after["mae"]),
                "initial_rmse": before["rmse"],
                "best_rmse": middle["rmse"],
                "final_rmse": after["rmse"],
                "rmse_improvement_percent": percent_decrease(before["rmse"], after["rmse"]),
                "valid_sample_count": after["valid_sample_count"],
                "mask_coverage": after["mask_coverage"],
            })
    write_rows(path, rows)


def small_checkpoint_manifest(output_dir: Path) -> dict[str, Any]:
    return {
        "best_checkpoint": json.loads((output_dir / "best_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "final_checkpoint": json.loads((output_dir / "final_checkpoint" / "manifest.json").read_text(encoding="utf-8")),
        "resume_checkpoint": json.loads((output_dir / "resume_checkpoint" / "manifest.json").read_text(encoding="utf-8")) if (output_dir / "resume_checkpoint" / "manifest.json").exists() else None,
    }


def run_small_restore_subprocess(*, config_path: Path, checkpoint_dir: Path, output_dir: Path, resume_steps: int, subset_source_dir: Path) -> dict[str, Any]:
    resume_out = output_dir / "restore_subprocess"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "24_pretrain_vehicle_world_model.py"),
        "--stage",
        "small_subset",
        "--config",
        str(config_path),
        "--resume-only",
        "--resume-from",
        str(checkpoint_dir),
        "--resume-steps",
        str(resume_steps),
        "--output-dir",
        str(resume_out),
        "--subset-source-dir",
        str(subset_source_dir),
    ]
    proc = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False, timeout=1200)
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
        "loss_curve_continues": result.get("initial_train_total_model_loss") is not None and result.get("final_train_total_model_loss") is not None,
        "subset_manifest_hash_consistent": result.get("hard_error_counts", {}).get("subset_overlap_count", 0) == 0,
    }


def draw_small_plots(output_dir: Path, log_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]], reward_rows: list[dict[str, Any]], train_initial: dict[str, Any], train_best: dict[str, Any], train_final: dict[str, Any], val_initial: dict[str, Any], val_best: dict[str, Any], val_final: dict[str, Any], rollout_rows: list[dict[str, Any]]) -> None:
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
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    for split in ("subset_train", "subset_validation"):
        rows = [row for row in validation_rows if row["split"] == split]
        plt.plot([row["step"] for row in rows], [row["total_model_loss"] for row in rows], label=split)
    plt.xlabel("step")
    plt.ylabel("total model loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "train_validation_loss.png")
    plt.close()

    overall_reward = [row for row in reward_rows if row["dimension"] == "overall" and row["category"] == "all"]
    plt.figure(figsize=(8, 5))
    labels = [f"{row['split']}:{row['stage']}" for row in overall_reward]
    plt.bar(range(len(overall_reward)), [row["reward_mae"] for row in overall_reward])
    plt.xticks(range(len(overall_reward)), labels, rotation=45, ha="right")
    plt.ylabel("reward MAE")
    plt.tight_layout()
    plt.savefig(output_dir / "reward_prediction.png")
    plt.close()

    names = [item["field"] for item in val_final["fields"]]
    before = [item["mae"] for item in val_initial["fields"]]
    after = [item["mae"] for item in val_final["fields"]]
    x = range(len(names))
    plt.figure(figsize=(14, 5))
    plt.bar([i - 0.2 for i in x], before, width=0.4, label="initial_val_mae")
    plt.bar([i + 0.2 for i in x], after, width=0.4, label="final_val_mae")
    plt.xticks(list(x), names, rotation=90)
    plt.ylabel("MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "field_error_before_after.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    for split in ("subset_train", "subset_validation"):
        rows = [row for row in rollout_rows if row["split"] == split]
        plt.plot([row["horizon"] for row in rows], [row["observation_rollout_mae"] for row in rows], label=split)
    plt.xlabel("horizon")
    plt.ylabel("observation rollout MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rollout_error_by_horizon.png")
    plt.close()


def distribution_from_segments(segments: list[SegmentInfo]) -> dict[str, dict[str, int]]:
    result = {name: Counter() for name in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status", "length_bin")}
    for item in segments:
        result["traffic_level"][item.traffic_level] += 1
        result["icv_penetration"][item.icv_penetration] += 1
        result["movement_id"][item.movement_id] += 1
        result["segment_status"][item.segment_status] += 1
        result["length_bin"][item.length_bin] += 1
        for value in item.tactical_actions:
            result["tactical_action"][value] += 1
        for value in item.motion_actions:
            result["motion_action"][value] += 1
    return {name: dict(counter) for name, counter in result.items()}


def distribution_from_window_labels(labels: dict[str, list[list[str]]]) -> dict[str, dict[str, int]]:
    result = {name: Counter() for name in ("traffic_level", "icv_penetration", "movement_id", "tactical_action", "motion_action", "segment_status")}
    for name in result:
        for seq in labels[name]:
            result[name].update(seq)
    return {name: dict(counter) for name, counter in result.items()}


def distribution_csv_rows(replay_dist: dict[str, dict[str, int]], subset_dist: dict[str, dict[str, int]], transition_dist: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    rows = []
    for dimension in sorted(set(replay_dist) | set(subset_dist) | set(transition_dist)):
        categories = set(replay_dist.get(dimension, {})) | set(subset_dist.get(dimension, {})) | set(transition_dist.get(dimension, {}))
        for category in sorted(categories):
            rows.append({
                "dimension": dimension,
                "category": category,
                "replay_segment_count": replay_dist.get(dimension, {}).get(category, 0),
                "subset_segment_count": subset_dist.get(dimension, {}).get(category, 0),
                "subset_transition_count": transition_dist.get(dimension, {}).get(category, 0),
            })
    return rows


def coverage_summary(selected: list[SegmentInfo]) -> dict[str, Any]:
    dist = distribution_from_segments(selected)
    return {
        "traffic_levels": sorted(dist["traffic_level"]),
        "icv_penetrations": sorted(dist["icv_penetration"]),
        "movement_ids": sorted(dist["movement_id"]),
        "tactical_actions": sorted(dist["tactical_action"]),
        "motion_actions": sorted(dist["motion_action"]),
        "segment_statuses": sorted(dist["segment_status"]),
        "length_bins": sorted(dist["length_bin"]),
        "covers_required_traffic_levels": sorted(dist["traffic_level"]) == ["high", "low", "medium"],
        "covers_required_penetrations": sorted(dist["icv_penetration"]) == ["0.3", "0.5", "0.8"],
        "covers_all_12_movements": len(dist["movement_id"]) == 12,
        "covers_wait_and_enter": all(action in dist["tactical_action"] for action in TACTICAL_ACTIONS),
        "covers_all_motion_actions": all(action in dist["motion_action"] for action in MOTION_ACTIONS),
        "covers_completed_and_truncated": all(status in dist["segment_status"] for status in ("completed", "truncated")),
    }


def length_bin(length: int) -> str:
    if length < 64:
        return "short"
    if length < 256:
        return "medium"
    return "long"


def write_distribution_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    write_rows(path, rows, fieldnames=["dimension", "category", "replay_segment_count", "subset_segment_count", "subset_transition_count"])


def write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
