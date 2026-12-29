from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.models.diffusion_dataset import JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA
from src.training.joint_counterfactual_audit import (
    JOINT_COUNTERFACTUAL_DATASET_SCHEMA,
)


JOINT_COUNTERFACTUAL_LABEL_SEMANTICS = (
    "same_state_group_relative_plan_attributed_adverse_outcome_plus_"
    "executed_joint_plan_future_multi_agent_trajectory"
)
_CORE_ARRAY_NAMES = (
    "trajectory",
    "rssm_latent",
    "phase_embedding",
    "agent_mask",
    "trajectory_mask",
    "agent_condition",
    "seed",
    "episode_id",
    "simulation_time",
    "scenario_id",
    "agent_id",
    "conflict_pair_mask",
    "conflict_overlap_by_horizon",
    "minimum_conflict_distance_m",
    "sumo_collision_label",
)
EMERGENCY_DECELERATION_THRESHOLD_MPS2 = -4.501


def build_joint_counterfactual_diffusion_dataset(
    *,
    observational_dataset_dir: Path,
    counterfactual_branch_dir: Path,
    latent_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Merge accepted same-state branches with the causal teacher corpus."""

    observational_dir = Path(observational_dataset_dir).resolve()
    branch_dir = Path(counterfactual_branch_dir).resolve()
    latent_dir = Path(latent_dir).resolve()
    output_dir = Path(output_dir).resolve()
    observational_manifest = _read_json(observational_dir / "manifest.json")
    branch_manifest = _read_json(branch_dir / "manifest.json")
    latent_manifest = _read_json(latent_dir / "manifest.json")
    _validate_manifests(
        observational_dir=observational_dir,
        observational=observational_manifest,
        branch_dir=branch_dir,
        branch=branch_manifest,
        latent=latent_manifest,
    )

    observational = {
        name: np.asarray(
            np.load(observational_dir / f"{name}.npy", allow_pickle=False)
        )
        for name in _CORE_ARRAY_NAMES
    }
    latent_path = _resolve_payload(
        latent_manifest,
        "latent_path",
        latent_dir,
        "roadside_joint_source_posterior_latent_v1.npz",
    )
    with np.load(latent_path, allow_pickle=False) as archive:
        latent = {name: np.asarray(archive[name]) for name in archive.files}
    latent_index = _causal_latent_index(latent)

    group_audits = _jsonl(branch_dir / "group_audit.jsonl")
    effective_keys = {
        _group_key(row)
        for row in group_audits
        if bool(row.get("effective_counterfactual"))
    }
    rows = [
        row
        for row in _jsonl(branch_dir / "joint_counterfactual_branches.jsonl")
        if _group_key(row) in effective_keys
    ]
    if not rows:
        raise RuntimeError("No audited effective Joint counterfactual groups remain.")
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_group_key(row)].append(row)
    if set(grouped) != effective_keys or any(
        len(alternatives) < 2 for alternatives in grouped.values()
    ):
        raise ValueError("Effective Joint counterfactual alternatives are incomplete.")

    counterfactual, counterfactual_audit = _build_counterfactual_arrays(
        rows=rows,
        latent=latent,
        latent_index=latent_index,
        observational_manifest=observational_manifest,
    )
    count_observational = len(observational["seed"])
    count_counterfactual = len(counterfactual["seed"])
    origins = np.concatenate(
        (
            np.zeros(count_observational, np.uint8),
            np.ones(count_counterfactual, np.uint8),
        )
    )
    group_ids = np.concatenate(
        (
            np.full(count_observational, "", dtype="U256"),
            counterfactual.pop("counterfactual_group_id"),
        )
    )
    branch_strategies = np.concatenate(
        (
            np.full(count_observational, "observational_teacher", dtype="U40"),
            counterfactual.pop("branch_strategy"),
        )
    )
    arrays = {
        name: np.concatenate((observational[name], counterfactual[name]), axis=0)
        for name in _CORE_ARRAY_NAMES
    }
    arrays.update(
        {
            "sample_origin": origins,
            "counterfactual_group_id": group_ids,
            "branch_strategy": branch_strategies,
        }
    )
    observational_emergency_events = np.zeros(count_observational, np.uint16)
    observational_absolute_adverse = np.asarray(
        observational["sumo_collision_label"] > 0, np.uint8
    )
    observational_zero_count = np.zeros(count_observational, np.uint16)
    observational_zero_label = np.zeros(count_observational, np.uint8)
    arrays["emergency_deceleration_event_count"] = np.concatenate(
        (
            observational_emergency_events,
            counterfactual.pop("emergency_deceleration_event_count"),
        )
    )
    arrays["plan_attributed_emergency_deceleration_event_count"] = np.concatenate(
        (
            observational_zero_count,
            counterfactual.pop(
                "plan_attributed_emergency_deceleration_event_count"
            ),
        )
    )
    arrays["plan_attributed_collision_count"] = np.concatenate(
        (
            observational_zero_count,
            counterfactual.pop("plan_attributed_collision_count"),
        )
    )
    arrays["absolute_adverse_safety_outcome_label"] = np.concatenate(
        (
            observational_absolute_adverse,
            counterfactual.pop("absolute_adverse_safety_outcome_label"),
        )
    )
    arrays["background_adverse_event_label"] = np.concatenate(
        (
            observational_absolute_adverse,
            counterfactual.pop("background_adverse_event_label"),
        )
    )
    arrays["adverse_safety_outcome_label"] = np.concatenate(
        (
            observational_zero_label,
            counterfactual.pop("adverse_safety_outcome_label"),
        )
    )
    _merge_counterfactual_optional_float(
        arrays=arrays,
        counterfactual=counterfactual,
        name="minimum_executed_geometry_pet_seconds",
        observational_count=count_observational,
    )
    _merge_counterfactual_optional_float(
        arrays=arrays,
        counterfactual=counterfactual,
        name="target_pair_executed_pet_seconds",
        observational_count=count_observational,
    )
    _merge_counterfactual_optional_float(
        arrays=arrays,
        counterfactual=counterfactual,
        name="trajectory_horizon_minimum_executed_geometry_pet_seconds",
        observational_count=count_observational,
    )
    _merge_counterfactual_optional_float(
        arrays=arrays,
        counterfactual=counterfactual,
        name="trajectory_horizon_target_pair_executed_pet_seconds",
        observational_count=count_observational,
    )
    seeds = arrays["seed"]
    if set(int(value) for value in np.unique(seeds)) != {7, 13, 21, 42}:
        raise RuntimeError("Merged Joint Diffusion seed split is invalid.")
    counterfactual_seed_counts = Counter(
        int(value) for value in counterfactual["seed"]
    )
    required_counterfactual_seeds = {
        int(value) for value in branch_manifest.get("required_seeds", ())
    }
    if (
        not required_counterfactual_seeds
        or set(counterfactual_seed_counts) != required_counterfactual_seeds
    ):
        raise RuntimeError(
            "Effective counterfactual seeds differ from the audited branch contract."
        )
    has_counterfactual_validation = bool(
        branch_manifest.get("has_independent_counterfactual_validation_seed")
    )
    counterfactual_validation_seed = branch_manifest.get("validation_seed")
    if has_counterfactual_validation != (
        counterfactual_validation_seed is not None
        and int(counterfactual_validation_seed) in required_counterfactual_seeds
    ):
        raise RuntimeError("Counterfactual validation seed contract is inconsistent.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = [f"{name}.npy" for name in sorted(arrays)]
    config = dict(observational_manifest["config"])
    strategy_counts = Counter(str(row["branch_strategy"]) for row in rows)
    group_seed_counts = Counter(
        int(alternatives[0]["seed"]) for alternatives in grouped.values()
    )
    manifest = {
        **{
            key: observational_manifest[key]
            for key in (
                "schema_version",
                "action_semantics",
                "agent_condition_semantics",
                "control_plan_condition_schema",
                "posterior_action_semantics",
                "replay_sha256",
                "latent_sha256",
                "world_model_checkpoint_sha256",
                "normalization",
            )
        },
        "schema_version": JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
        "sample_count": int(len(seeds)),
        "observational_sample_count": count_observational,
        "counterfactual_sample_count": count_counterfactual,
        "train_sample_count": int(np.isin(seeds, (7, 13, 21)).sum()),
        "validation_sample_count": int((seeds == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "config": config,
        "label_semantics": JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
        "approved_for_candidate_phase_risk_training": False,
        "approved_for_reservation_plan_risk_training": False,
        "approved_for_joint_plan_trajectory_training": (
            has_counterfactual_validation
        ),
        "approved_for_long_horizon_pet_risk_training": bool(
            branch_manifest.get("causal_pet_audit_required")
            and set(required_counterfactual_seeds) == {7, 13, 21}
        ),
        "approved_counterfactual_branch_source": True,
        "approved_for_collision_risk_calibration": False,
        "risk_calibration_requires_counterfactual_branches": True,
        "risk_calibration_requires_positive_and_negative_outcomes": True,
        "causal_source_latent": True,
        "current_joint_action_in_source_latent_count": 0,
        "stable_slot_identity_checked": True,
        "trajectory_mask_is_temporal": True,
        "trajectory_mask_semantics": (
            "source_slots_only_while_present_in_future_sumo_frame;_"
            "departed_terminal_hold_values_are_padding_and_masked_from_loss"
        ),
        "sample_origin_semantics": {
            "0": "observational_teacher_execution",
            "1": "same_state_sumo_counterfactual_execution",
        },
        "counterfactual_group_count": len(grouped),
        "counterfactual_required_seeds": sorted(required_counterfactual_seeds),
        "counterfactual_validation_seed": counterfactual_validation_seed,
        "has_independent_counterfactual_validation_seed": (
            has_counterfactual_validation
        ),
        "counterfactual_group_count_by_seed": {
            str(seed): count for seed, count in sorted(group_seed_counts.items())
        },
        "counterfactual_sample_count_by_seed": {
            str(seed): count
            for seed, count in sorted(counterfactual_seed_counts.items())
        },
        "counterfactual_strategy_sample_counts": dict(sorted(strategy_counts.items())),
        "counterfactual_branch_sha256": branch_manifest["data_sha256"],
        "counterfactual_group_audit_sha256": branch_manifest[
            "group_audit_sha256"
        ],
        "counterfactual_source_manifest_sha256": _sha256(
            branch_dir / "manifest.json"
        ),
        "observational_content_sha256": observational_manifest["content_sha256"],
        "counterfactual_audit": counterfactual_audit,
        "collision_labels": {
            "center_distance_threshold_m": float(
                observational_manifest["collision_labels"][
                    "center_distance_threshold_m"
                ]
            ),
            "conflict_overlap_positive_count": int(
                arrays["conflict_overlap_by_horizon"].any(axis=1).sum()
            ),
            "sumo_collision_positive_count": int(
                arrays["sumo_collision_label"].sum()
            ),
            "emergency_deceleration_positive_count": int(
                np.count_nonzero(
                    arrays["emergency_deceleration_event_count"]
                )
            ),
            "adverse_safety_outcome_positive_count": int(
                arrays["adverse_safety_outcome_label"].sum()
            ),
            "absolute_adverse_safety_outcome_positive_count": int(
                arrays["absolute_adverse_safety_outcome_label"].sum()
            ),
            "background_adverse_event_positive_count": int(
                arrays["background_adverse_event_label"].sum()
            ),
            "adverse_safety_outcome_semantics": (
                "same_state_group_relative_plan_attributed_collision_or_"
                "emergency_deceleration_increment"
            ),
            "absolute_adverse_safety_outcome_semantics": (
                "sumo_collision_or_trajectory_emergency_deceleration_event_"
                "strictly_below_minus_4_501_mps2_diagnostic_only"
            ),
            "background_adverse_event_semantics": (
                "absolute_adverse_event_with_zero_plan_attributed_increment"
            ),
            "observational_emergency_deceleration_labels_available": False,
            "used_for_diffusion_noise_loss": False,
            "used_for_control_calibration": False,
            "geometry_pet_semantics": {
                "minimum_executed_geometry_pet_seconds": (
                    "long_safety_outcome_horizon_global_minimum_diagnostic_only"
                ),
                "target_pair_executed_pet_seconds": (
                    "long_safety_outcome_horizon_selected_pair_diagnostic_only"
                ),
                "trajectory_horizon_minimum_executed_geometry_pet_seconds": (
                    "diffusion_trajectory_horizon_global_minimum"
                ),
                "trajectory_horizon_target_pair_executed_pet_seconds": (
                    "diffusion_trajectory_horizon_selected_pair_causal_target"
                ),
                "missing_value": "nan_with_explicit_uint8_available_mask",
            },
        },
        "content_files": content_files,
    }
    manifest["content_sha256"] = _directory_hash(output_dir, content_files)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _build_counterfactual_arrays(
    *,
    rows: list[dict[str, Any]],
    latent: Mapping[str, np.ndarray],
    latent_index: Mapping[tuple[str, int], int],
    observational_manifest: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    config = observational_manifest["config"]
    horizon = int(config["horizon"])
    maximum_agents = int(config["maximum_agents"])
    trajectory_dimensions = int(config["trajectory_dimensions"])
    condition_dimension = int(config["agent_condition_dimension"])
    normalization = observational_manifest["normalization"]
    position_scale = float(normalization["position_scale_meters"])
    speed_scale = float(normalization["speed_scale_mps"])
    acceleration_scale = float(normalization["acceleration_scale_mps2"])
    collision_distance = float(
        observational_manifest["collision_labels"]["center_distance_threshold_m"]
    )
    count = len(rows)
    trajectory = np.zeros(
        (count, horizon, maximum_agents, trajectory_dimensions), np.float32
    )
    trajectory_mask = np.zeros((count, horizon, maximum_agents), np.float32)
    agent_mask = np.zeros((count, maximum_agents), np.float32)
    agent_condition = np.zeros(
        (count, maximum_agents, condition_dimension), np.float32
    )
    rssm_latent = np.zeros((count, latent["latent"].shape[-1]), np.float32)
    phase_embedding = np.zeros((count, 128), np.float32)
    seeds = np.zeros(count, np.int32)
    episode_ids = np.zeros(count, np.int32)
    times = np.zeros(count, np.float32)
    scenario_ids = np.empty(count, dtype="U128")
    agent_ids = np.empty((count, maximum_agents), dtype="U96")
    pair_mask = np.zeros((count, maximum_agents, maximum_agents), np.uint8)
    overlap = np.zeros((count, horizon), np.uint8)
    minimum_distance = np.full((count, horizon), np.inf, np.float32)
    collision_label = np.zeros(count, np.uint8)
    emergency_event_count = np.zeros(count, np.uint16)
    absolute_adverse_outcome = np.zeros(count, np.uint8)
    executed_geometry_pet = np.full(count, np.nan, np.float32)
    target_pair_executed_pet = np.full(count, np.nan, np.float32)
    trajectory_horizon_geometry_pet = np.full(count, np.nan, np.float32)
    trajectory_horizon_target_pair_pet = np.full(count, np.nan, np.float32)
    group_ids = np.empty(count, dtype="U256")
    strategies = np.empty(count, dtype="U40")
    terminal_hold_count = 0
    condition_position_mismatch_count = 0
    expected_center = np.asarray(
        normalization["inferred_junction_center_meters"], np.float64
    )

    for output_index, row in enumerate(rows):
        scenario = str(row["source_scenario_id"])
        now = float(row["simulation_time"])
        source_index = latent_index.get((scenario, _time_key(now)))
        if source_index is None:
            raise KeyError(
                f"No causal Joint latent for counterfactual source {scenario}@{now}."
            )
        slot_ids = np.asarray(
            tuple(row["source_icv_slot_ids"]) + tuple(row["source_hdv_slot_ids"]),
            dtype="U96",
        )
        mask = np.asarray(row["source_agent_mask"], np.float32)
        condition = np.asarray(row["source_agent_condition"], np.float32)
        conflicts = np.asarray(row["source_collision_pair_mask"], np.float32)
        embedding = np.asarray(row["joint_plan_embedding"], np.float32)
        if (
            slot_ids.shape != (maximum_agents,)
            or mask.shape != (maximum_agents,)
            or condition.shape != (maximum_agents, condition_dimension)
            or conflicts.shape != (maximum_agents, maximum_agents)
            or embedding.shape != (128,)
        ):
            raise ValueError("Joint counterfactual condition shape differs from schema.")
        active_slots = np.flatnonzero(mask > 0.5)
        active_ids = slot_ids[active_slots]
        if not len(active_slots) or np.any(active_ids == ""):
            raise ValueError("Joint counterfactual active slots or identities are invalid.")
        if len(set(active_ids.tolist())) != len(active_ids):
            raise ValueError("Joint counterfactual stable slot identities are duplicated.")
        initial_by_id = {
            str(value["vehicle_id"]): value for value in row["initial_vehicles"]
        }
        initial_state: dict[int, tuple[float, float, float, float]] = {}
        last_state: dict[int, tuple[float, float, float, float]] = {}
        for slot in active_slots:
            vehicle_id = str(slot_ids[slot])
            initial = initial_by_id.get(vehicle_id)
            if initial is None:
                raise ValueError(
                    f"Counterfactual source vehicle is missing: {vehicle_id}."
                )
            state = _vehicle_state(initial)
            initial_state[int(slot)] = state
            last_state[int(slot)] = state
            inferred_center = np.asarray(state[:2]) - condition[slot, :2] * position_scale
            if float(np.max(np.abs(inferred_center - expected_center))) > 1.0e-2:
                condition_position_mismatch_count += 1
        frames = row["trajectory"]
        if len(frames) != horizon:
            raise ValueError("Joint counterfactual trajectory horizon differs from schema.")
        binary_pair_mask = np.asarray(conflicts > 0.5, np.uint8)
        for horizon_index, frame in enumerate(frames):
            future = {
                str(value["vehicle_id"]): value for value in frame["vehicles"]
            }
            present_positions: dict[int, tuple[float, float]] = {}
            for slot in active_slots:
                slot = int(slot)
                vehicle_id = str(slot_ids[slot])
                future_row = future.get(vehicle_id)
                if future_row is not None:
                    last_state[slot] = _vehicle_state(future_row)
                    present_positions[slot] = last_state[slot][:2]
                    trajectory_mask[output_index, horizon_index, slot] = 1.0
                else:
                    terminal_hold_count += 1
                x, y, speed, acceleration = last_state[slot]
                initial_x, initial_y, _, _ = initial_state[slot]
                trajectory[output_index, horizon_index, slot, :4] = (
                    (x - initial_x) / position_scale,
                    (y - initial_y) / position_scale,
                    speed / speed_scale,
                    acceleration / acceleration_scale,
                )
            distances = [
                float(
                    np.hypot(
                        present_positions[left][0] - present_positions[right][0],
                        present_positions[left][1] - present_positions[right][1],
                    )
                )
                for left in present_positions
                for right in present_positions
                if left < right and binary_pair_mask[left, right]
            ]
            if distances:
                minimum_distance[output_index, horizon_index] = min(distances)
                overlap[output_index, horizon_index] = int(
                    min(distances) <= collision_distance
                )

        source_seed = int(latent["seed"][source_index])
        if source_seed != int(row["seed"]) or source_seed == 100:
            raise ValueError("Joint counterfactual seed differs from its causal latent.")
        rssm_latent[output_index] = latent["latent"][source_index]
        phase_embedding[output_index] = embedding
        agent_mask[output_index] = mask
        agent_condition[output_index] = condition
        seeds[output_index] = source_seed
        episode_ids[output_index] = int(latent["episode_id"][source_index])
        times[output_index] = now
        scenario_ids[output_index] = scenario
        agent_ids[output_index] = slot_ids
        pair_mask[output_index] = binary_pair_mask
        collision_label[output_index] = int(bool(row.get("collision_ids")))
        outcome_frames = row.get("safety_outcome_trajectory", frames)
        if len(outcome_frames) < len(frames):
            raise ValueError(
                "Joint counterfactual safety outcome horizon is incomplete."
            )
        emergency_event_count[output_index] = _emergency_deceleration_event_count(
            outcome_frames,
            initial_vehicles=row.get("initial_vehicles", ()),
        )
        absolute_adverse_outcome[output_index] = int(
            bool(collision_label[output_index])
            or bool(emergency_event_count[output_index])
        )
        group_ids[output_index] = _serialise_group_key(_group_key(row))
        strategies[output_index] = str(row["branch_strategy"])
        minimum_pet = row.get("minimum_executed_geometry_pet_seconds")
        if minimum_pet is not None:
            executed_geometry_pet[output_index] = float(minimum_pet)
        target_pet = row.get("target_pair_executed_pet_seconds")
        if target_pet is not None:
            target_pair_executed_pet[output_index] = float(target_pet)
        trajectory_horizon_pet = row.get(
            "trajectory_horizon_minimum_executed_geometry_pet_seconds"
        )
        if trajectory_horizon_pet is not None:
            trajectory_horizon_geometry_pet[output_index] = float(
                trajectory_horizon_pet
            )
        trajectory_horizon_target_pet = row.get(
            "trajectory_horizon_target_pair_executed_pet_seconds"
        )
        if trajectory_horizon_target_pet is not None:
            trajectory_horizon_target_pair_pet[output_index] = float(
                trajectory_horizon_target_pet
            )

    if condition_position_mismatch_count:
        raise ValueError(
            "Counterfactual Joint conditions do not match their exact SUMO states."
        )
    attribution = _same_state_plan_attribution(
        group_ids=group_ids,
        emergency_event_count=emergency_event_count,
        collision_count=collision_label,
    )
    arrays = {
        "trajectory": trajectory,
        "rssm_latent": rssm_latent,
        "phase_embedding": phase_embedding,
        "agent_mask": agent_mask,
        "trajectory_mask": trajectory_mask,
        "agent_condition": agent_condition,
        "seed": seeds,
        "episode_id": episode_ids,
        "simulation_time": times,
        "scenario_id": scenario_ids,
        "agent_id": agent_ids,
        "conflict_pair_mask": pair_mask,
        "conflict_overlap_by_horizon": overlap,
        "minimum_conflict_distance_m": minimum_distance,
        "sumo_collision_label": collision_label,
        "emergency_deceleration_event_count": emergency_event_count,
        "plan_attributed_emergency_deceleration_event_count": attribution[
            "plan_attributed_emergency_deceleration_event_count"
        ],
        "plan_attributed_collision_count": attribution[
            "plan_attributed_collision_count"
        ],
        "absolute_adverse_safety_outcome_label": absolute_adverse_outcome,
        "background_adverse_event_label": attribution[
            "background_adverse_event_label"
        ],
        "adverse_safety_outcome_label": attribution[
            "adverse_safety_outcome_label"
        ],
        "minimum_executed_geometry_pet_seconds": executed_geometry_pet,
        "target_pair_executed_pet_seconds": target_pair_executed_pet,
        "trajectory_horizon_minimum_executed_geometry_pet_seconds": (
            trajectory_horizon_geometry_pet
        ),
        "trajectory_horizon_target_pair_executed_pet_seconds": (
            trajectory_horizon_target_pair_pet
        ),
        "counterfactual_group_id": group_ids,
        "branch_strategy": strategies,
    }
    audit = {
        "causal_latent_match_count": count,
        "causal_latent_missing_count": 0,
        "current_action_in_source_latent_count": 0,
        "condition_position_mismatch_count": condition_position_mismatch_count,
        "future_vehicle_terminal_hold_count": terminal_hold_count,
        "counterfactual_conflict_overlap_positive_count": int(
            overlap.any(axis=1).sum()
        ),
        "counterfactual_sumo_collision_positive_count": int(collision_label.sum()),
        "counterfactual_emergency_deceleration_positive_count": int(
            np.count_nonzero(emergency_event_count)
        ),
        "counterfactual_adverse_safety_outcome_positive_count": int(
            attribution["adverse_safety_outcome_label"].sum()
        ),
        "counterfactual_absolute_adverse_safety_outcome_positive_count": int(
            absolute_adverse_outcome.sum()
        ),
        "counterfactual_background_adverse_event_positive_count": int(
            attribution["background_adverse_event_label"].sum()
        ),
        "counterfactual_label_varying_group_count": int(
            attribution["label_varying_group_count"]
        ),
        "counterfactual_executed_geometry_pet_available_count": int(
            np.isfinite(executed_geometry_pet).sum()
        ),
        "counterfactual_target_pair_executed_pet_available_count": int(
            np.isfinite(target_pair_executed_pet).sum()
        ),
        "counterfactual_trajectory_horizon_geometry_pet_available_count": int(
            np.isfinite(trajectory_horizon_geometry_pet).sum()
        ),
        "counterfactual_trajectory_horizon_target_pair_pet_available_count": int(
            np.isfinite(trajectory_horizon_target_pair_pet).sum()
        ),
    }
    return arrays, audit


def _same_state_plan_attribution(
    *,
    group_ids: np.ndarray,
    emergency_event_count: np.ndarray,
    collision_count: np.ndarray,
) -> dict[str, np.ndarray | int]:
    """Remove adverse events shared by every plan from the causal risk label."""

    group_ids = np.asarray(group_ids).astype("U256").reshape(-1)
    emergency = np.asarray(emergency_event_count, np.int64).reshape(-1)
    collision = np.asarray(collision_count, np.int64).reshape(-1)
    if not (len(group_ids) == len(emergency) == len(collision)):
        raise ValueError("Same-state attribution arrays have different lengths.")
    attributed_emergency = np.zeros(len(group_ids), np.uint16)
    attributed_collision = np.zeros(len(group_ids), np.uint16)
    labels = np.zeros(len(group_ids), np.uint8)
    background = np.zeros(len(group_ids), np.uint8)
    varying_groups = 0
    for group_id in np.unique(group_ids):
        selected = np.flatnonzero(group_ids == group_id)
        minimum_emergency = int(np.min(emergency[selected]))
        minimum_collision = int(np.min(collision[selected]))
        attributed_emergency[selected] = np.asarray(
            np.maximum(emergency[selected] - minimum_emergency, 0), np.uint16
        )
        attributed_collision[selected] = np.asarray(
            np.maximum(collision[selected] - minimum_collision, 0), np.uint16
        )
        labels[selected] = np.asarray(
            (attributed_emergency[selected] > 0)
            | (attributed_collision[selected] > 0),
            np.uint8,
        )
        background[selected] = np.asarray(
            ((emergency[selected] > 0) | (collision[selected] > 0))
            & (labels[selected] == 0),
            np.uint8,
        )
        varying_groups += int(len(np.unique(labels[selected])) > 1)
    return {
        "plan_attributed_emergency_deceleration_event_count": attributed_emergency,
        "plan_attributed_collision_count": attributed_collision,
        "adverse_safety_outcome_label": labels,
        "background_adverse_event_label": background,
        "label_varying_group_count": varying_groups,
    }


def _merge_counterfactual_optional_float(
    *,
    arrays: dict[str, np.ndarray],
    counterfactual: dict[str, np.ndarray],
    name: str,
    observational_count: int,
) -> None:
    values = np.asarray(counterfactual.pop(name), np.float32)
    arrays[name] = np.concatenate(
        (np.full(observational_count, np.nan, np.float32), values)
    )
    arrays[f"{name}_available"] = np.asarray(np.isfinite(arrays[name]), np.uint8)


def _validate_manifests(
    *,
    observational_dir: Path,
    observational: Mapping[str, Any],
    branch_dir: Path,
    branch: Mapping[str, Any],
    latent: Mapping[str, Any],
) -> None:
    checks = {
        "observational_schema": observational.get("schema_version")
        == JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
        "observational_trajectory_approved": bool(
            observational.get("approved_for_joint_plan_trajectory_training")
        ),
        "observational_causal": bool(observational.get("causal_source_latent")),
        "observational_previous_action": observational.get(
            "posterior_action_semantics"
        )
        == "previous_joint_action_t_minus_1",
        "observational_no_current_action": int(
            observational.get("current_joint_action_in_source_latent_count", -1)
        )
        == 0,
        "observational_seed100_absent": int(
            observational.get("seed100_access_count", -1)
        )
        == 0,
        "observational_content_hash": _directory_hash(
            observational_dir,
            list(observational.get("content_files", ())),
        )
        == observational.get("content_sha256"),
        "branch_schema": branch.get("schema_version")
        == JOINT_COUNTERFACTUAL_DATASET_SCHEMA,
        "branch_approved": bool(
            branch.get("approved_for_joint_counterfactual_training")
        ),
        "branch_checks": all(bool(value) for value in branch.get("checks", {}).values()),
        "branch_seed100_absent": int(branch.get("seed100_access_count", -1)) == 0,
        "branch_data_hash": _sha256(
            branch_dir / "joint_counterfactual_branches.jsonl"
        )
        == branch.get("data_sha256"),
        "branch_audit_hash": _sha256(branch_dir / "group_audit.jsonl")
        == branch.get("group_audit_sha256"),
        "latent_schema": latent.get("schema_version")
        == "roadside_joint_source_posterior_latent_v1",
        "latent_hash_matches": latent.get("latent_sha256")
        == observational.get("latent_sha256"),
        "world_model_hash_matches": latent.get("world_model_checkpoint_sha256")
        == observational.get("world_model_checkpoint_sha256"),
        "latent_seed100_absent": int(latent.get("seed100_access_count", -1)) == 0,
    }
    observational_config = observational.get("config", {})
    expected_dimensions = {
        "agent_condition_dimension": 27,
        "condition_dimension": 1664,
        "horizon": 25,
        "maximum_agents": 64,
        "trajectory_dimensions": 4,
        "trajectory_position_semantics": "relative_to_current_agent_state",
    }
    if any(
        observational_config.get(key) != value
        for key, value in expected_dimensions.items()
    ) or not math.isclose(
        float(observational_config.get("trajectory_horizon_seconds", -1.0)),
        float(observational_config.get("horizon", 0))
        * float(observational_config.get("trajectory_step_seconds", -2.0)),
        rel_tol=0.0,
        abs_tol=1.0e-9,
    ):
        checks["joint_dimensions"] = False
    branch_scenarios = tuple(branch.get("scenario_manifests", ()))
    checks["branch_trajectory_timing"] = bool(branch_scenarios) and all(
        int(item.get("horizon_steps", -1))
        == int(observational_config.get("horizon", -2))
        and math.isclose(
            float(item.get("trajectory_step_seconds", -1.0)),
            float(observational_config.get("trajectory_step_seconds", -2.0)),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        for item in branch_scenarios
    )
    if not all(checks.values()):
        raise ValueError(f"Joint counterfactual dataset contract failed: {checks}")


def _causal_latent_index(
    latent: Mapping[str, np.ndarray],
) -> dict[tuple[str, int], int]:
    required = {
        "latent",
        "seed",
        "episode_id",
        "scenario_id",
        "simulation_time",
    }
    missing = required - set(latent)
    if missing:
        raise ValueError(f"Joint causal latent is missing fields: {sorted(missing)}")
    result: dict[tuple[str, int], int] = {}
    for index, (scenario, time) in enumerate(
        zip(latent["scenario_id"], latent["simulation_time"], strict=True)
    ):
        key = (str(scenario), _time_key(time))
        if key in result:
            raise ValueError(f"Duplicate Joint causal latent key: {key}")
        result[key] = index
    return result


def _group_key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    time_key = (
        _time_key(row["simulation_time"])
        if "simulation_time" in row
        else int(row["simulation_time_milliseconds"])
    )
    return (
        str(row["source_scenario_id"]),
        time_key,
        str(row["initial_state_sha256"]),
    )


def _serialise_group_key(key: tuple[str, int, str]) -> str:
    return f"{key[0]}@{key[1]}:{key[2]}"


def _vehicle_state(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(row["x"]),
        float(row["y"]),
        float(row["speed"]),
        float(row["acceleration"]),
    )


def _emergency_deceleration_event_count(
    frames: list[Mapping[str, Any]],
    *,
    initial_vehicles: Any = (),
) -> int:
    active: dict[str, bool] = {
        str(row["vehicle_id"]): (
            float(row.get("acceleration", 0.0))
            < EMERGENCY_DECELERATION_THRESHOLD_MPS2
        )
        for row in initial_vehicles
    }
    events = 0
    for frame in frames:
        present: set[str] = set()
        for row in frame.get("vehicles", ()):
            vehicle_id = str(row["vehicle_id"])
            present.add(vehicle_id)
            emergency = (
                float(row.get("acceleration", 0.0))
                < EMERGENCY_DECELERATION_THRESHOLD_MPS2
            )
            if emergency and not active.get(vehicle_id, False):
                events += 1
            active[vehicle_id] = emergency
        for vehicle_id in set(active) - present:
            active.pop(vehicle_id, None)
    return events


def _time_key(value: Any) -> int:
    return int(round(float(value) * 1000.0))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _resolve_payload(
    manifest: Mapping[str, Any], key: str, parent: Path, default_name: str
) -> Path:
    candidates: list[Path] = []
    if manifest.get(key):
        configured = Path(str(manifest[key]))
        candidates.extend((configured, Path.cwd() / configured, parent / configured.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_hash(directory: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (Path(directory) / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
