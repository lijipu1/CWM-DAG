from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.agents.roadside.joint_observation import (
    JOINT_AGENT_FEATURES,
    JOINT_GLOBAL_FEATURES,
)
from src.agents.roadside.joint_replay import (
    JOINT_ACTION_SEMANTICS,
    JOINT_POSTERIOR_ACTION_SEMANTICS,
    JOINT_REPLAY_SCHEMA,
)
from src.agents.roadside.latent_export import (
    LATENT_SCHEMA_JOINT,
    LATENT_SCHEMA_JOINT_RUNTIME,
)
from src.training.joint_actor_training import _causal_continuity_inputs
from src.control.joint_graph_schedule_features import (
    JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION,
    JOINT_GRAPH_SCHEDULE_CONTEXT_FEATURES,
    JOINT_GRAPH_SCHEDULE_NODE_DIMENSION,
    JOINT_GRAPH_SCHEDULE_NODE_FEATURES,
    encode_joint_graph_schedule_features,
)


COUNTERFACTUAL_POLICY_DATASET_SCHEMA = "roadside_joint_counterfactual_policy_v1"
COUNTERFACTUAL_POLICY_RUNTIME_DATASET_SCHEMA = (
    "roadside_joint_counterfactual_policy_v2_runtime_actor_latent"
)
COUNTERFACTUAL_POLICY_DATASET_SCHEMAS = frozenset(
    (
        COUNTERFACTUAL_POLICY_DATASET_SCHEMA,
        COUNTERFACTUAL_POLICY_RUNTIME_DATASET_SCHEMA,
    )
)
EMERGENCY_DECELERATION_THRESHOLD_MPS2 = -4.501


@dataclass(frozen=True)
class JointCounterfactualPolicyDatasetConfig:
    maximum_icvs: int = 32
    action_fields_per_icv: int = 4
    planning_horizon_seconds: float = 30.0
    minimum_entry_speed_mps: float = 6.0
    maximum_entry_speed_mps: float = 13.89
    statutory_minimum_pet_seconds: float = 1.5
    throughput_reward_per_vehicle: float = 5.0
    progress_reward_per_meter: float = 0.02
    waiting_cost_per_log_second_integral: float = 0.10
    emergency_braking_penalty: float = 20.0
    collision_penalty: float = 100.0
    teleport_penalty: float = 100.0
    pet_shortfall_penalty: float = 20.0
    validation_group_fraction: float = 0.20
    validation_seeds: tuple[int, ...] = ()
    blind_test_seeds: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        positive = (
            self.maximum_icvs,
            self.action_fields_per_icv,
            self.planning_horizon_seconds,
            self.minimum_entry_speed_mps,
            self.maximum_entry_speed_mps,
            self.statutory_minimum_pet_seconds,
            self.throughput_reward_per_vehicle,
            self.progress_reward_per_meter,
            self.waiting_cost_per_log_second_integral,
            self.emergency_braking_penalty,
            self.collision_penalty,
            self.teleport_penalty,
            self.pet_shortfall_penalty,
        )
        if min(positive) <= 0.0:
            raise ValueError("Counterfactual policy dataset values must be positive.")
        if self.action_fields_per_icv != 4:
            raise ValueError("Counterfactual joint action schema is incompatible.")
        if self.minimum_entry_speed_mps >= self.maximum_entry_speed_mps:
            raise ValueError("Counterfactual entry-speed range is invalid.")
        if not 0.0 < self.validation_group_fraction < 0.5:
            raise ValueError("Counterfactual validation fraction is invalid.")
        validation_seeds = set(int(seed) for seed in self.validation_seeds)
        blind_test_seeds = set(int(seed) for seed in self.blind_test_seeds)
        if validation_seeds & blind_test_seeds or 100 in (
            validation_seeds | blind_test_seeds
        ):
            raise ValueError("Counterfactual evaluation seed contract is invalid.")

    @property
    def action_dimension(self) -> int:
        return self.maximum_icvs * self.action_fields_per_icv


def build_joint_counterfactual_policy_dataset(
    *,
    branch_dir: Path,
    output_dir: Path,
    config: JointCounterfactualPolicyDatasetConfig | None = None,
) -> dict[str, Any]:
    """Build same-state action-utility labels from real SUMO branch rollouts."""

    cfg = config or JointCounterfactualPolicyDatasetConfig()
    branch_dir = Path(branch_dir).resolve()
    output_dir = Path(output_dir).resolve()
    branch_manifest = _read_json(branch_dir / "manifest.json")
    branch_path = branch_dir / "joint_counterfactual_branches.jsonl"
    scenario_sources = _load_scenario_sources(
        branch_manifest=branch_manifest,
        branch_dir=branch_dir,
        branch_path=branch_path,
        config=cfg,
    )
    flat_scenario_sources = tuple(
        source for sources in scenario_sources.values() for source in sources
    )
    records: list[dict[str, Any]] = []
    with branch_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(
                    f"Counterfactual branch row {line_number} is not an object."
                )
            records.append(
                _compact_record(
                    row=row,
                    source=_matching_scenario_source(
                        row,
                        scenario_sources[int(row["seed"])],
                    ),
                    config=cfg,
                )
            )
    if not records:
        raise ValueError("Counterfactual policy dataset has no branch records.")

    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[str(record["group_id"])].append(index)
    _assign_group_outcomes(records, groups=groups, config=cfg)
    split_by_group = _group_split(records, groups=groups, config=cfg)
    for record in records:
        record["split"] = split_by_group[str(record["group_id"])]
    arrays = _stack_records(records, config=cfg)
    _validate_arrays(arrays, records=records, config=cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "joint_counterfactual_policy_v1.npz"
    np.savez_compressed(data_path, **arrays)
    split_names = (
        ("train", "validation", "blind_test")
        if cfg.blind_test_seeds
        else ("train", "validation")
    )
    group_count_by_split = {
        split: len(
            {
                str(record["group_id"])
                for record in records
                if str(record["split"]) == split
            }
        )
        for split in split_names
    }
    sample_count_by_split = {
        split: sum(str(record["split"]) == split for record in records)
        for split in split_names
    }
    safe_count = int(arrays["safe_candidate"].sum())
    best_count = int(arrays["is_group_best_safe"].sum())
    actor_on_distribution_only = bool(np.all(arrays["actor_on_distribution"] == 1))
    outcome_horizon_seconds = _outcome_horizon_seconds(branch_manifest)
    dataset_schema = (
        COUNTERFACTUAL_POLICY_RUNTIME_DATASET_SCHEMA
        if actor_on_distribution_only
        else COUNTERFACTUAL_POLICY_DATASET_SCHEMA
    )
    actor_checkpoint_hashes = {
        str(source["actor_checkpoint_sha256"])
        for source in flat_scenario_sources
        if source["actor_checkpoint_sha256"] is not None
    }
    manifest = {
        "schema_version": dataset_schema,
        "config": asdict(cfg),
        "data_path": str(data_path),
        "data_sha256": _sha256(data_path),
        "sample_count": len(records),
        "group_count": len(groups),
        "group_count_by_split": group_count_by_split,
        "sample_count_by_split": sample_count_by_split,
        "safe_candidate_count": safe_count,
        "unsafe_candidate_count": len(records) - safe_count,
        "group_best_safe_count": best_count,
        "group_without_safe_candidate_count": len(groups) - best_count,
        "emergency_event_positive_count": int(
            np.count_nonzero(arrays["emergency_event_count"])
        ),
        "plan_attributed_emergency_positive_count": int(
            np.count_nonzero(arrays["attributed_emergency_event_count"])
        ),
        "statutory_pet_violation_count": int(
            np.count_nonzero(arrays["statutory_pet_violation"])
        ),
        "pet_observation_unavailable_count": int(
            np.count_nonzero(arrays["pet_observation_available"] == 0)
        ),
        "pet_no_resolved_pair_encoding": (
            "statutory_floor_no_shortfall_with_observation_mask_zero"
        ),
        "collision_positive_count": int(np.count_nonzero(arrays["collision_count"])),
        "teleport_positive_count": int(np.count_nonzero(arrays["teleport_count"])),
        "utility_range": [
            float(arrays["utility"].min()),
            float(arrays["utility"].max()),
        ],
        "strict_group_split": True,
        "train_validation_group_overlap_count": 0,
        "train_blind_test_group_overlap_count": 0,
        "validation_blind_test_group_overlap_count": 0,
        "independent_seed_split": bool(cfg.validation_seeds),
        "independent_blind_seed_split": bool(cfg.blind_test_seeds),
        "validation_split_semantics": (
            "whole_heldout_seed"
            if cfg.validation_seeds
            else "per_development_seed_trailing_time_groups"
        ),
        "development_only": not bool(cfg.blind_test_seeds),
        "train_seeds": sorted(
            set(int(record["seed"]) for record in records)
            - set(cfg.validation_seeds)
            - set(cfg.blind_test_seeds)
        ),
        "validation_seeds": sorted(set(cfg.validation_seeds)),
        "blind_test_seeds": sorted(set(cfg.blind_test_seeds)),
        "source_dependencies": {
            "branch_data_sha256": branch_manifest["data_sha256"],
            "branch_manifest_sha256": _sha256(branch_dir / "manifest.json"),
            "parent_replay_sha256_by_seed": {
                str(seed): sorted(
                    {
                        str(source["replay_manifest"]["replay_sha256"])
                        for source in sources
                    }
                )
                for seed, sources in sorted(scenario_sources.items())
            },
            "parent_latent_sha256_by_seed": {
                str(seed): sorted(
                    {
                        str(source["latent_manifest"]["latent_sha256"])
                        for source in sources
                    }
                )
                for seed, sources in sorted(scenario_sources.items())
            },
            "world_model_checkpoint_sha256": flat_scenario_sources[0][
                "latent_manifest"
            ]["world_model_checkpoint_sha256"],
            "actor_checkpoint_sha256": (
                next(iter(actor_checkpoint_hashes)) if actor_checkpoint_hashes else None
            ),
        },
        "action_semantics": JOINT_ACTION_SEMANTICS,
        "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
        "actor_state_semantics": (
            "causal_online_single_step_rssm_posterior_plus_vlm_guidance_"
            "plus_identity_stable_previous_hard_projected_action"
            if actor_on_distribution_only
            else "causal_offline_sequence_rssm_posterior_plus_vlm_guidance_"
            "plus_identity_stable_previous_hard_projected_action"
        ),
        "outcome_horizon_seconds": outcome_horizon_seconds,
        "utility_semantics": (
            f"same_state_sumo_{outcome_horizon_seconds:g}s_throughput_progress_"
            "waiting_and_plan_attributed_safety_outcome"
        ),
        "request_mask_semantics": (
            "active_requests_equal_executed_passages_union_hard_projection_rejections"
        ),
        "executed_action_mask_semantics": (
            "only_intents_present_in_the_actual_hard_projected_plan"
        ),
        "contains_candidate_projected_agent_condition": True,
        "contains_candidate_conflict_pair_mask": True,
        "contains_causal_global_observation_condition": True,
        "contains_closed_loop_graph_schedule_condition": True,
        "graph_schedule_node_features": list(JOINT_GRAPH_SCHEDULE_NODE_FEATURES),
        "graph_schedule_context_features": list(
            JOINT_GRAPH_SCHEDULE_CONTEXT_FEATURES
        ),
        "graph_schedule_condition_semantics": (
            "candidate_specific_stable_slot_waves_and_rolling_commitment_horizon"
        ),
        "conflict_graph_semantics": (
            "stable_32_icv_plus_32_hdv_nodes_with_projected_candidate_"
            "occupancy_and_geometry_conflict_edges"
        ),
        "seed100_access_count": 0,
        "sumo_access_count": 0,
        "parent_replay_same_run_contract": True,
        "actor_on_distribution_sample_count": int(
            np.count_nonzero(arrays["actor_on_distribution"])
        ),
        "actor_on_distribution_only": actor_on_distribution_only,
        "runtime_posterior_exact_equivalence_contract": bool(
            actor_on_distribution_only
            and all(
                source["latent_manifest"].get(
                    "runtime_equivalent_streaming_posterior", False
                )
                for source in flat_scenario_sources
            )
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _compact_record(
    *,
    row: Mapping[str, Any],
    source: Mapping[str, Any],
    config: JointCounterfactualPolicyDatasetConfig,
) -> dict[str, Any]:
    latent = source["latent"]
    latent_index = source["latent_index"]
    continuity_action = source["continuity_action"]
    continuity_slot_mask = source["continuity_slot_mask"]
    scenario_id = str(row["source_scenario_id"])
    simulation_time = float(row["simulation_time"])
    source_index = latent_index.get((scenario_id, _time_key(simulation_time)))
    if source_index is None:
        raise KeyError(
            "Counterfactual branch has no causal RSSM latent: "
            f"{scenario_id}@{simulation_time}."
        )
    if int(latent["seed"][source_index]) != int(row["seed"]):
        raise ValueError("Counterfactual branch seed differs from its latent.")
    replay_index = int(latent["source_row_index"][source_index])
    slots = tuple(str(value) for value in row["source_icv_slot_ids"])
    latent_slots = tuple(
        str(value) for value in latent["source_icv_slot_ids"][source_index]
    )
    if slots != latent_slots or len(slots) != config.maximum_icvs:
        raise ValueError("Counterfactual ICV slots differ from the causal latent.")
    slot_by_id = {
        vehicle_id: index for index, vehicle_id in enumerate(slots) if vehicle_id
    }
    intents = tuple(row["executed_action"]["intents"])
    rejected_ids = tuple(
        str(value) for value in row["executed_plan"]["rejected_vehicle_ids"]
    )
    request_ids = {str(value["vehicle_id"]) for value in intents}
    request_ids.update(rejected_ids)
    unknown = request_ids - set(slot_by_id)
    if unknown:
        raise ValueError(
            f"Counterfactual requests have no stable ICV slot: {sorted(unknown)}"
        )
    request_mask = np.zeros(config.maximum_icvs, np.float32)
    for vehicle_id in request_ids:
        request_mask[slot_by_id[vehicle_id]] = 1.0
    proposed_action = np.asarray(row["proposed_joint_action"], np.float32)
    source_request_mask = np.asarray(row["source_request_mask"], np.float32)
    if proposed_action.shape != (config.action_dimension,) or (
        source_request_mask.shape != (config.maximum_icvs,)
    ):
        raise ValueError("Counterfactual proposed action shape is invalid.")
    if not np.array_equal(source_request_mask, request_mask):
        raise ValueError(
            "Counterfactual structured requests differ from its proposed-action mask."
        )
    proposed_field_mask = np.repeat(request_mask, 4)
    if np.any(np.abs(proposed_action * (1.0 - proposed_field_mask)) > 1.0e-8):
        raise ValueError("Counterfactual proposed action leaks into inactive slots.")
    executed_action = np.zeros(config.action_dimension, np.float32)
    executed_action_mask = np.zeros(config.maximum_icvs, np.float32)
    action_rows = executed_action.reshape(config.maximum_icvs, 4)
    speed_range = config.maximum_entry_speed_mps - config.minimum_entry_speed_mps
    for intent in intents:
        vehicle_id = str(intent["vehicle_id"])
        slot = slot_by_id[vehicle_id]
        action_rows[slot] = np.asarray(
            (
                np.clip(float(intent["priority"]), 0.0, 1.0),
                np.clip(
                    (float(intent["desired_arrival_time"]) - simulation_time)
                    / config.planning_horizon_seconds,
                    0.0,
                    1.0,
                ),
                np.clip(
                    (
                        float(intent["target_crossing_speed"])
                        - config.minimum_entry_speed_mps
                    )
                    / speed_range,
                    0.0,
                    1.0,
                ),
                np.clip(float(intent.get("flexibility", 0.5)), 0.0, 1.0),
            ),
            np.float32,
        )
        executed_action_mask[slot] = 1.0
    if np.any(executed_action_mask > request_mask):
        raise ValueError("Executed action activates a non-request ICV slot.")
    latent_request_ids = set(
        np.asarray(latent_slots)[np.asarray(latent["request_mask"][source_index]) > 0.5]
    )
    if request_ids != latent_request_ids:
        raise ValueError(
            "Counterfactual requests differ from the same-run parent replay."
        )
    actor_on_distribution = bool(row.get("actor_on_distribution", False))
    if actor_on_distribution != bool(source["actor_on_distribution"]):
        raise ValueError("Counterfactual row and scenario Actor sampling modes differ.")
    stored_actor_latent_hash = row.get("actor_source_latent_sha256")
    causal_latent_hash = hashlib.sha256(
        np.asarray(latent["latent"][source_index], np.float32).tobytes(order="C")
    ).hexdigest()
    if actor_on_distribution and stored_actor_latent_hash != causal_latent_hash:
        raise ValueError(
            "Actor-on-distribution branch latent differs from its runtime-"
            "equivalent parent posterior."
        )
    actor_guidance = (
        np.asarray(row["actor_guidance"], np.float32)
        if actor_on_distribution
        else np.asarray(latent["guidance"][source_index], np.float32)
    )
    if not np.allclose(
        actor_guidance,
        np.asarray(latent["guidance"][source_index], np.float32),
        atol=1.0e-7,
    ):
        raise ValueError("Actor-on-distribution guidance is causally misaligned.")
    actor_request_mask = (
        np.asarray(row["actor_request_mask"], np.float32)
        if actor_on_distribution
        else request_mask
    )
    if not np.array_equal(actor_request_mask, request_mask):
        raise ValueError("Actor-on-distribution request mask is misaligned.")
    actor_continuity_action = (
        np.asarray(row["actor_continuity_action"], np.float32)
        if actor_on_distribution
        else np.asarray(continuity_action[replay_index], np.float32)
    )
    actor_continuity_slot_mask = (
        np.asarray(row["actor_continuity_slot_mask"], np.float32)
        if actor_on_distribution
        else np.asarray(continuity_slot_mask[replay_index], np.float32) * request_mask
    )
    if actor_continuity_action.shape != (config.action_dimension,) or (
        actor_continuity_slot_mask.shape != (config.maximum_icvs,)
    ):
        raise ValueError("Actor-on-distribution continuity shape is invalid.")
    if np.any(actor_continuity_slot_mask > request_mask):
        raise ValueError("Actor continuity activates a non-request slot.")
    agent_condition = np.asarray(row["source_agent_condition"], np.float32)
    agent_mask = np.asarray(row["source_agent_mask"], np.float32)
    collision_pair_mask = np.asarray(row["source_collision_pair_mask"], np.float32)
    if (
        agent_condition.shape != (64, 27)
        or agent_mask.shape != (64,)
        or collision_pair_mask.shape != (64, 64)
    ):
        raise ValueError("Counterfactual conflict-graph condition is invalid.")
    source_observation = np.asarray(
        source["replay"]["source_observation"][replay_index], np.float32
    )
    agent_feature_start = len(JOINT_GLOBAL_FEATURES)
    agent_feature_count = 64 * len(JOINT_AGENT_FEATURES)
    agent_observation_condition = source_observation[
        agent_feature_start : agent_feature_start + agent_feature_count
    ].reshape(64, len(JOINT_AGENT_FEATURES))
    global_observation_condition = source_observation[
        : len(JOINT_GLOBAL_FEATURES)
    ]
    graph_waves = tuple(
        tuple(str(vehicle_id) for vehicle_id in wave)
        for wave in row.get("graph_coordination_waves", ())
    )
    graph_commitment_ids = tuple(
        str(vehicle_id)
        for vehicle_id in row.get("graph_commitment_vehicle_ids", ())
    )
    graph_active = bool(graph_waves or graph_commitment_ids)
    graph_schedule_node_condition, graph_schedule_context_condition = (
        encode_joint_graph_schedule_features(
            slot_vehicle_ids=(
                tuple(str(value) for value in row["source_icv_slot_ids"])
                + tuple(str(value) for value in row["source_hdv_slot_ids"])
            ),
            strategy=str(row["branch_strategy"]),
            commitment_vehicle_ids=graph_commitment_ids,
            coordination_waves=graph_waves,
            commitment_seconds=(
                float(source["graph_commitment_seconds"])
                if graph_active
                else 0.0
            ),
        )
    )

    initial_type = {
        str(value["vehicle_id"]): str(value["vehicle_type"])
        for value in row["initial_vehicles"]
    }
    crossed_ids = set(str(value) for value in row["crossed_initial_ids"])
    crossed_icv_count = sum(initial_type.get(value) == "ICV" for value in crossed_ids)
    crossed_hdv_count = sum(initial_type.get(value) == "HDV" for value in crossed_ids)
    minimum_pet, pet_observation_available = _encoded_minimum_pet(
        row,
        statutory_minimum_pet_seconds=config.statutory_minimum_pet_seconds,
    )
    return {
        "latent": np.asarray(latent["latent"][source_index], np.float32),
        "guidance": actor_guidance,
        "request_mask": request_mask,
        "proposed_action": proposed_action,
        "executed_action": executed_action,
        "executed_action_mask": executed_action_mask,
        "continuity_action": actor_continuity_action,
        "continuity_slot_mask": actor_continuity_slot_mask,
        "agent_condition": agent_condition,
        "agent_mask": agent_mask,
        "collision_pair_mask": collision_pair_mask,
        "agent_observation_condition": agent_observation_condition,
        "global_observation_condition": global_observation_condition,
        "graph_schedule_node_condition": graph_schedule_node_condition,
        "graph_schedule_context_condition": graph_schedule_context_condition,
        "seed": int(row["seed"]),
        "scenario_id": scenario_id,
        "simulation_time": simulation_time,
        "group_id": _group_id(row),
        "branch_strategy": str(row["branch_strategy"]),
        "actor_on_distribution": actor_on_distribution,
        "crossed_icv_count": crossed_icv_count,
        "crossed_hdv_count": crossed_hdv_count,
        "progress_meters": float(row["progress_meters"]),
        "waiting_log_integral": float(row["waiting_log_integral"]),
        "emergency_event_count": _emergency_deceleration_event_count(
            row["safety_outcome_trajectory"],
            initial_vehicles=row["initial_vehicles"],
        ),
        "collision_count": len(row.get("collision_ids", ())),
        "teleport_count": len(row.get("teleport_ids", ())),
        "minimum_pet_seconds": float(minimum_pet),
        "pet_observation_available": int(pet_observation_available),
    }


def _encoded_minimum_pet(
    row: Mapping[str, Any],
    *,
    statutory_minimum_pet_seconds: float,
) -> tuple[float, bool]:
    value = row.get("minimum_executed_geometry_pet_seconds")
    if value is not None:
        minimum_pet = float(value)
        if not math.isfinite(minimum_pet) or minimum_pet < 0.0:
            raise ValueError("Counterfactual geometry PET label is invalid.")
        return minimum_pet, True
    resolved_pair_count = int(
        row.get("resolved_executed_geometry_pet_pair_count", -1)
    )
    if resolved_pair_count != 0:
        raise ValueError(
            "Counterfactual policy branch lacks an executed geometry PET label."
        )
    return float(statutory_minimum_pet_seconds), False


def _assign_group_outcomes(
    records: list[dict[str, Any]],
    *,
    groups: Mapping[str, Sequence[int]],
    config: JointCounterfactualPolicyDatasetConfig,
) -> None:
    for indices in groups.values():
        minimum_emergency = min(
            int(records[index]["emergency_event_count"]) for index in indices
        )
        for index in indices:
            record = records[index]
            attributed_emergency = max(
                0, int(record["emergency_event_count"]) - minimum_emergency
            )
            pet_shortfall = max(
                0.0,
                config.statutory_minimum_pet_seconds
                - float(record["minimum_pet_seconds"]),
            )
            guidance = np.asarray(record["guidance"], np.float32)
            throughput_multiplier = float(guidance[4])
            delay_multiplier = float(guidance[5])
            safety_multiplier = float(guidance[6])
            crossed = int(record["crossed_icv_count"]) + int(
                record["crossed_hdv_count"]
            )
            efficiency = throughput_multiplier * (
                config.throughput_reward_per_vehicle * crossed
                + config.progress_reward_per_meter * float(record["progress_meters"])
            ) - delay_multiplier * config.waiting_cost_per_log_second_integral * float(
                record["waiting_log_integral"]
            )
            safety_penalty = safety_multiplier * (
                config.emergency_braking_penalty * attributed_emergency
                + config.collision_penalty * int(record["collision_count"])
                + config.teleport_penalty * int(record["teleport_count"])
                + config.pet_shortfall_penalty
                * pet_shortfall
                / config.statutory_minimum_pet_seconds
            )
            safe = bool(
                attributed_emergency == 0
                and int(record["collision_count"]) == 0
                and int(record["teleport_count"]) == 0
                and pet_shortfall <= 1.0e-9
            )
            record.update(
                {
                    "attributed_emergency_event_count": attributed_emergency,
                    "statutory_pet_violation": int(pet_shortfall > 1.0e-9),
                    "efficiency_utility": efficiency,
                    "safety_penalty": safety_penalty,
                    "utility": efficiency - safety_penalty,
                    "safe_candidate": int(safe),
                    "is_group_best_safe": 0,
                    "empirical_advantage": -5.0,
                }
            )
        safe_indices = [index for index in indices if records[index]["safe_candidate"]]
        if not safe_indices:
            continue
        best = max(
            safe_indices,
            key=lambda index: (
                float(records[index]["efficiency_utility"]),
                -float(records[index]["waiting_log_integral"]),
                str(records[index]["branch_strategy"]),
            ),
        )
        safe_utilities = np.asarray(
            [float(records[index]["utility"]) for index in safe_indices],
            np.float64,
        )
        scale = max(float(safe_utilities.std()), 0.25)
        best_utility = float(records[best]["utility"])
        for index in safe_indices:
            records[index]["empirical_advantage"] = max(
                -5.0,
                (float(records[index]["utility"]) - best_utility) / scale,
            )
        records[best]["is_group_best_safe"] = 1


def _group_split(
    records: Sequence[Mapping[str, Any]],
    *,
    groups: Mapping[str, Sequence[int]],
    config: JointCounterfactualPolicyDatasetConfig,
) -> dict[str, str]:
    groups_by_seed: dict[int, list[str]] = defaultdict(list)
    for group_id, indices in groups.items():
        seeds = {int(records[index]["seed"]) for index in indices}
        if len(seeds) != 1:
            raise ValueError("Counterfactual group crosses seed boundaries.")
        groups_by_seed[seeds.pop()].append(group_id)
    result: dict[str, str] = {}
    if config.validation_seeds:
        available_seeds = set(groups_by_seed)
        validation_seeds = set(config.validation_seeds)
        blind_test_seeds = set(config.blind_test_seeds)
        train_seeds = available_seeds - validation_seeds - blind_test_seeds
        if (
            not train_seeds
            or not validation_seeds.issubset(available_seeds)
            or not blind_test_seeds.issubset(available_seeds)
        ):
            raise ValueError(
                "Counterfactual independent evaluation seeds are unavailable."
            )
        for seed, group_ids in groups_by_seed.items():
            split = (
                "validation"
                if seed in validation_seeds
                else "blind_test"
                if seed in blind_test_seeds
                else "train"
            )
            result.update({group_id: split for group_id in group_ids})
        return result
    blind_test_seeds = set(config.blind_test_seeds)
    if blind_test_seeds:
        available_seeds = set(groups_by_seed)
        train_validation_seeds = available_seeds - blind_test_seeds
        if (
            not train_validation_seeds
            or not blind_test_seeds.issubset(available_seeds)
        ):
            raise ValueError("Counterfactual blind seed split is unavailable.")
        for seed in blind_test_seeds:
            result.update(
                {group_id: "blind_test" for group_id in groups_by_seed[seed]}
            )
        groups_by_seed = {
            seed: group_ids
            for seed, group_ids in groups_by_seed.items()
            if seed in train_validation_seeds
        }
    for seed, group_ids in sorted(groups_by_seed.items()):
        ordered = sorted(
            group_ids,
            key=lambda value: (
                float(records[groups[value][0]]["simulation_time"]),
                value,
            ),
        )
        validation_count = max(
            1, int(round(len(ordered) * config.validation_group_fraction))
        )
        if validation_count >= len(ordered):
            raise ValueError(
                f"Seed {seed} has too few counterfactual groups for a split."
            )
        for group_id in ordered[:-validation_count]:
            result[group_id] = "train"
        for group_id in ordered[-validation_count:]:
            result[group_id] = "validation"
    return result


def _outcome_horizon_seconds(branch_manifest: Mapping[str, Any]) -> float:
    scenario_manifests = tuple(branch_manifest.get("scenario_manifests", ()))
    if not scenario_manifests:
        scenario_manifests = (branch_manifest,)
    horizons: set[float] = set()
    for scenario in scenario_manifests:
        if scenario.get("outcome_horizon_seconds") is not None:
            horizons.add(round(float(scenario["outcome_horizon_seconds"]), 9))
            continue
        stride = int(scenario.get("trajectory_stride_steps", 0))
        trajectory_step = float(scenario.get("trajectory_step_seconds", 0.0))
        outcome_steps = int(scenario.get("safety_outcome_horizon_steps", 0))
        if stride <= 0 or trajectory_step <= 0.0 or outcome_steps <= 0:
            raise ValueError("Counterfactual branch outcome horizon is unavailable.")
        horizons.add(round(outcome_steps * trajectory_step / stride, 9))
    if len(horizons) != 1:
        raise ValueError("Counterfactual corpus mixes outcome horizons.")
    return horizons.pop()


def _stack_records(
    records: Sequence[Mapping[str, Any]],
    *,
    config: JointCounterfactualPolicyDatasetConfig,
) -> dict[str, np.ndarray]:
    matrix_fields = (
        "latent",
        "guidance",
        "request_mask",
        "proposed_action",
        "executed_action",
        "executed_action_mask",
        "continuity_action",
        "continuity_slot_mask",
        "agent_condition",
        "agent_mask",
        "collision_pair_mask",
        "agent_observation_condition",
        "global_observation_condition",
        "graph_schedule_node_condition",
        "graph_schedule_context_condition",
    )
    arrays = {
        key: np.stack([np.asarray(record[key]) for record in records])
        for key in matrix_fields
    }
    float_fields = (
        "simulation_time",
        "progress_meters",
        "waiting_log_integral",
        "minimum_pet_seconds",
        "efficiency_utility",
        "safety_penalty",
        "utility",
        "empirical_advantage",
    )
    integer_fields = (
        "seed",
        "crossed_icv_count",
        "crossed_hdv_count",
        "emergency_event_count",
        "attributed_emergency_event_count",
        "collision_count",
        "teleport_count",
        "statutory_pet_violation",
        "pet_observation_available",
        "safe_candidate",
        "is_group_best_safe",
        "actor_on_distribution",
    )
    arrays.update(
        {
            key: np.asarray([record[key] for record in records], np.float32)
            for key in float_fields
        }
    )
    arrays.update(
        {
            key: np.asarray([record[key] for record in records], np.int32)
            for key in integer_fields
        }
    )
    arrays.update(
        {
            "scenario_id": np.asarray(
                [record["scenario_id"] for record in records], dtype="U128"
            ),
            "group_id": np.asarray(
                [record["group_id"] for record in records], dtype="U256"
            ),
            "branch_strategy": np.asarray(
                [record["branch_strategy"] for record in records], dtype="U48"
            ),
            "split": np.asarray([record["split"] for record in records], dtype="U12"),
        }
    )
    return arrays


def _validate_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    records: Sequence[Mapping[str, Any]],
    config: JointCounterfactualPolicyDatasetConfig,
) -> None:
    count = len(records)
    expected = {
        "latent": (count, 1536),
        "guidance": (count, 8),
        "request_mask": (count, config.maximum_icvs),
        "proposed_action": (count, config.action_dimension),
        "executed_action": (count, config.action_dimension),
        "executed_action_mask": (count, config.maximum_icvs),
        "continuity_action": (count, config.action_dimension),
        "continuity_slot_mask": (count, config.maximum_icvs),
        "agent_condition": (count, 64, 27),
        "agent_mask": (count, 64),
        "collision_pair_mask": (count, 64, 64),
        "agent_observation_condition": (
            count,
            64,
            len(JOINT_AGENT_FEATURES),
        ),
        "global_observation_condition": (count, len(JOINT_GLOBAL_FEATURES)),
        "graph_schedule_node_condition": (
            count,
            64,
            JOINT_GRAPH_SCHEDULE_NODE_DIMENSION,
        ),
        "graph_schedule_context_condition": (
            count,
            JOINT_GRAPH_SCHEDULE_CONTEXT_DIMENSION,
        ),
    }
    for key, shape in expected.items():
        if arrays[key].shape != shape:
            raise ValueError(
                f"Counterfactual policy {key} shape is invalid: {arrays[key].shape}."
            )
    if any(len(value) != count for value in arrays.values()):
        raise ValueError("Counterfactual policy arrays have inconsistent lengths.")
    for key, values in arrays.items():
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError(f"Counterfactual policy {key} contains NaN or Inf.")
    for key in ("proposed_action", "executed_action"):
        if np.any((arrays[key] < 0.0) | (arrays[key] > 1.0)):
            raise ValueError(f"Counterfactual policy {key} is outside [0, 1].")
    if np.any(arrays["executed_action_mask"] > arrays["request_mask"]):
        raise ValueError("Counterfactual execution mask exceeds its request mask.")
    train_groups = set(arrays["group_id"][arrays["split"] == "train"])
    validation_groups = set(arrays["group_id"][arrays["split"] == "validation"])
    blind_test_groups = set(arrays["group_id"][arrays["split"] == "blind_test"])
    expected_blind = bool(config.blind_test_seeds)
    if (
        not train_groups
        or not validation_groups
        or bool(blind_test_groups) != expected_blind
        or train_groups & validation_groups
        or train_groups & blind_test_groups
        or validation_groups & blind_test_groups
    ):
        raise ValueError("Counterfactual policy group split is invalid.")
    best_by_group = defaultdict(int)
    for group_id, best in zip(
        arrays["group_id"], arrays["is_group_best_safe"], strict=True
    ):
        best_by_group[str(group_id)] += int(best)
    if any(value > 1 for value in best_by_group.values()):
        raise ValueError("Counterfactual group has multiple best-safe actions.")
    if np.any(arrays["seed"] == 100):
        raise RuntimeError("seed100 entered counterfactual policy construction.")


def _load_scenario_sources(
    *,
    branch_manifest: Mapping[str, Any],
    branch_dir: Path,
    branch_path: Path,
    config: JointCounterfactualPolicyDatasetConfig,
) -> dict[int, list[dict[str, Any]]]:
    checks: dict[str, bool] = {
        "branch_approved": bool(
            branch_manifest.get("approved_for_joint_counterfactual_training")
        ),
        "branch_checks": all(
            bool(value) for value in branch_manifest.get("checks", {}).values()
        ),
        "branch_hash": _sha256(branch_path) == branch_manifest.get("data_sha256"),
        "seed100_absent": int(branch_manifest.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Counterfactual policy source contract failed: {checks}")
    scenario_manifests = tuple(branch_manifest.get("scenario_manifests", ()))
    if not scenario_manifests:
        scenario_manifests = (branch_manifest,)
        scenario_directories = (branch_dir,)
    else:
        scenario_directories = tuple(
            Path(str(item["parent_replay_manifest"]["replay_path"]))
            .resolve()
            .parent.parent
            for item in scenario_manifests
        )
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    world_model_hashes: set[str] = set()
    actor_checkpoint_hashes: set[str] = set()
    actor_modes: set[bool] = set()
    for scenario_manifest, scenario_dir in zip(
        scenario_manifests, scenario_directories, strict=True
    ):
        seed = int(scenario_manifest["seed"])
        if seed == 100:
            raise ValueError("Counterfactual parent replay seed contract is invalid.")
        replay_dir = scenario_dir / "parent_replay"
        latent_dir = scenario_dir / "parent_latents"
        replay_manifest = _read_json(replay_dir / "manifest.json")
        latent_manifest = _read_json(latent_dir / "manifest.json")
        actor_on_distribution = bool(
            scenario_manifest.get("actor_on_distribution", False)
        )
        actor_modes.add(actor_on_distribution)
        actor_checkpoint_sha256 = scenario_manifest.get("actor_checkpoint_sha256")
        expected_latent_schema = (
            LATENT_SCHEMA_JOINT_RUNTIME
            if actor_on_distribution
            else LATENT_SCHEMA_JOINT
        )
        replay_path = _resolve_payload(
            replay_manifest,
            "replay_path",
            replay_dir,
            "roadside_joint_replay_v1.npz",
        )
        latent_path = _resolve_payload(
            latent_manifest,
            "latent_path",
            latent_dir,
            "roadside_joint_source_posterior_latent_v1.npz",
        )
        source_checks = {
            "same_run_parent": bool(
                scenario_manifest.get("parent_replay_captures_same_run_branch_states")
            ),
            "branches_excluded": bool(
                scenario_manifest.get(
                    "counterfactual_branches_excluded_from_parent_replay"
                )
            ),
            "replay_schema": replay_manifest.get("schema_version")
            == JOINT_REPLAY_SCHEMA,
            "replay_hash": _sha256(replay_path) == replay_manifest.get("replay_sha256"),
            "latent_schema": latent_manifest.get("schema_version")
            == expected_latent_schema,
            "latent_hash": _sha256(latent_path) == latent_manifest.get("latent_sha256"),
            "latent_replay_match": latent_manifest.get("replay_sha256")
            == replay_manifest.get("replay_sha256"),
            "request_mask_present": bool(
                replay_manifest.get("contains_request_mask")
                and latent_manifest.get("contains_request_mask")
            ),
            "action_semantics": replay_manifest.get("action_semantics")
            == JOINT_ACTION_SEMANTICS
            == latent_manifest.get("action_semantics"),
            "posterior_semantics": replay_manifest.get("posterior_action_semantics")
            == JOINT_POSTERIOR_ACTION_SEMANTICS
            == latent_manifest.get("posterior_action_semantics"),
            "maximum_icvs": int(replay_manifest.get("maximum_icvs", -1))
            == config.maximum_icvs,
            "action_dimension": int(replay_manifest.get("action_dimension", -1))
            == config.action_dimension,
            "seed_match": int(replay_manifest.get("seed", -1)) == seed,
            "runtime_posterior_mode": bool(
                latent_manifest.get("runtime_equivalent_streaming_posterior", False)
            )
            == actor_on_distribution,
            "world_model_match": scenario_manifest.get("world_model_checkpoint_sha256")
            == latent_manifest.get("world_model_checkpoint_sha256"),
            "actor_checkpoint_present": bool(actor_checkpoint_sha256)
            == actor_on_distribution,
            "seed100_absent": int(replay_manifest.get("seed100_access_count", -1)) == 0
            and int(latent_manifest.get("seed100_access_count", -1)) == 0,
        }
        if not all(source_checks.values()):
            raise ValueError(
                f"Counterfactual parent source contract failed for seed {seed}: "
                f"{source_checks}"
            )
        with np.load(latent_path, allow_pickle=False) as source:
            latent = {key: np.asarray(source[key]) for key in source.files}
        with np.load(replay_path, allow_pickle=False) as source:
            replay_for_continuity = {
                key: np.asarray(source[key])
                for key in (
                    "source_observation",
                    "previous_joint_action",
                    "joint_action",
                    "joint_action_mask",
                    "source_icv_slot_ids",
                    "is_first",
                    "episode_id",
                    "simulation_time",
                )
            }
        continuity_action, continuity_slot_mask = _causal_continuity_inputs(
            replay_for_continuity,
            maximum_icvs=config.maximum_icvs,
            planning_horizon_seconds=config.planning_horizon_seconds,
        )
        result[seed].append(
            {
                "replay_manifest": replay_manifest,
                "latent_manifest": latent_manifest,
                "latent": latent,
                "latent_index": _latent_index(latent),
                "continuity_action": continuity_action,
                "continuity_slot_mask": continuity_slot_mask,
                "replay": replay_for_continuity,
                "actor_on_distribution": actor_on_distribution,
                "graph_commitment_seconds": float(
                    scenario_manifest.get("graph_commitment_seconds", 0.0)
                ),
                "actor_checkpoint_sha256": (
                    str(actor_checkpoint_sha256)
                    if actor_checkpoint_sha256 is not None
                    else None
                ),
            }
        )
        world_model_hashes.add(str(latent_manifest["world_model_checkpoint_sha256"]))
        if actor_checkpoint_sha256 is not None:
            actor_checkpoint_hashes.add(str(actor_checkpoint_sha256))
    if len(world_model_hashes) != 1:
        raise ValueError("Counterfactual parent latents use different world models.")
    if len(actor_modes) != 1:
        raise ValueError("Counterfactual corpus mixes Actor sampling modes.")
    if True in actor_modes and len(actor_checkpoint_hashes) != 1:
        raise ValueError(
            "Actor-on-distribution corpus uses inconsistent Actor checkpoints."
        )
    return dict(result)


def _matching_scenario_source(
    row: Mapping[str, Any],
    sources: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Select the exact same-run parent using the recorded Actor latent hash."""

    key = (str(row["source_scenario_id"]), _time_key(row["simulation_time"]))
    expected_hash = row.get("actor_source_latent_sha256")
    matches: list[Mapping[str, Any]] = []
    for source in sources:
        source_index = source["latent_index"].get(key)
        if source_index is None:
            continue
        if expected_hash is not None:
            latent_hash = hashlib.sha256(
                np.asarray(
                    source["latent"]["latent"][source_index], np.float32
                ).tobytes(order="C")
            ).hexdigest()
            if latent_hash != expected_hash:
                continue
        causal_values = (
            ("actor_guidance", source["latent"]["guidance"][source_index]),
            ("actor_request_mask", source["latent"]["request_mask"][source_index]),
        )
        if any(
            name in row
            and not np.allclose(
                np.asarray(row[name], np.float32),
                np.asarray(value, np.float32),
                atol=1.0e-7,
            )
            for name, value in causal_values
        ):
            continue
        matches.append(source)
    if not matches:
        raise ValueError(
            "Counterfactual branch has no hash-matched same-run parent source: "
            f"seed={row['seed']} key={key}."
        )
    # Multiple parents may share an identical prefix state before diverging.
    # The latent and all causal Actor inputs above are exact, so either source
    # is equivalent for this row.
    return matches[0]


def _latent_index(
    latent: Mapping[str, np.ndarray],
) -> dict[tuple[str, int], int]:
    required = {
        "latent",
        "guidance",
        "seed",
        "scenario_id",
        "simulation_time",
        "source_row_index",
        "source_icv_slot_ids",
        "request_mask",
    }
    missing = required - set(latent)
    if missing:
        raise ValueError(f"Counterfactual policy latent is missing: {sorted(missing)}")
    result: dict[tuple[str, int], int] = {}
    for index, (scenario_id, simulation_time) in enumerate(
        zip(latent["scenario_id"], latent["simulation_time"], strict=True)
    ):
        key = (str(scenario_id), _time_key(simulation_time))
        if key in result:
            raise ValueError(f"Duplicate causal latent key: {key}")
        result[key] = index
    return result


def _group_id(row: Mapping[str, Any]) -> str:
    return (
        f"{row['source_scenario_id']}@{_time_key(row['simulation_time'])}:"
        f"{row['initial_state_sha256']}"
    )


def _emergency_deceleration_event_count(
    frames: Sequence[Mapping[str, Any]],
    *,
    initial_vehicles: Sequence[Mapping[str, Any]],
) -> int:
    active = {
        str(row["vehicle_id"]): float(row.get("acceleration", 0.0))
        < EMERGENCY_DECELERATION_THRESHOLD_MPS2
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


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _resolve_payload(
    manifest: Mapping[str, Any],
    key: str,
    parent: Path,
    default_name: str,
) -> Path:
    candidates: list[Path] = []
    if manifest.get(key):
        configured = Path(str(manifest[key]))
        candidates.extend(
            (configured, Path.cwd() / configured, parent / configured.name)
        )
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
