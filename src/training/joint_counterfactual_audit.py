from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from src.baselines.joint_counterfactual_branch_runner import (
    JOINT_COUNTERFACTUAL_BRANCH_SCHEMA,
)


JOINT_COUNTERFACTUAL_DATASET_SCHEMA = (
    "sumo_joint_intent_counterfactual_branch_dataset_v1"
)


def aggregate_and_audit_joint_counterfactual_branches(
    *,
    scenario_directories: Iterable[Path],
    output_dir: Path,
    minimum_effective_trajectory_delta_m: float = 0.5,
    minimum_effective_group_rate: float = 0.5,
    required_seeds: tuple[int, ...] = (7, 13, 21, 42),
    train_seeds: tuple[int, ...] = (7, 13, 21),
    validation_seed: int | None = 42,
    require_actor_closed_loop_continuation: bool = False,
    required_branch_trigger: str | None = None,
) -> dict[str, Any]:
    if minimum_effective_trajectory_delta_m <= 0.0:
        raise ValueError("Joint counterfactual trajectory delta must be positive.")
    if not 0.0 < minimum_effective_group_rate <= 1.0:
        raise ValueError("Joint counterfactual effective-group rate is invalid.")
    if required_branch_trigger not in {None, "periodic", "new_request"}:
        raise ValueError("Joint required branch trigger is invalid.")
    required_seed_set = set(int(seed) for seed in required_seeds)
    train_seed_set = set(int(seed) for seed in train_seeds)
    if (
        not required_seed_set
        or not train_seed_set
        or not train_seed_set.issubset(required_seed_set)
        or 100 in required_seed_set
        or (
            validation_seed is not None
            and int(validation_seed) not in required_seed_set
        )
    ):
        raise ValueError("Joint counterfactual seed contract is invalid.")
    scenario_dirs = tuple(Path(path).resolve() for path in scenario_directories)
    if not scenario_dirs:
        raise ValueError("Joint counterfactual audit requires scenario directories.")
    manifests: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for directory in scenario_dirs:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != JOINT_COUNTERFACTUAL_BRANCH_SCHEMA:
            raise ValueError("Joint counterfactual scenario schema is incompatible.")
        data_path = directory / "joint_counterfactual_branches.jsonl"
        if _sha256(data_path) != manifest.get("data_sha256"):
            raise ValueError("Joint counterfactual scenario data hash mismatch.")
        scenario_rows = [
            json.loads(line)
            for line in data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(scenario_rows) != int(manifest.get("sample_count", -1)):
            raise ValueError("Joint counterfactual scenario row count differs.")
        manifests.append(manifest)
        rows.extend(scenario_rows)

    grouped_input: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_input[
            (
                str(row["source_scenario_id"]),
                _time_key(row["simulation_time"]),
                str(row["initial_state_sha256"]),
            )
        ].append(row)
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    duplicate_input_plan_count = 0
    rows = []
    for key, alternatives in grouped_input.items():
        unique: dict[str, dict[str, Any]] = {}
        for row in alternatives:
            signature = str(row["executed_plan_sha256"])
            if signature in unique:
                duplicate_input_plan_count += 1
                continue
            unique[signature] = row
        grouped[key] = list(unique.values())
        rows.extend(unique.values())
    group_audits: list[dict[str, Any]] = []
    causal_pet_manifests = tuple(
        manifest
        for manifest in manifests
        if (
            bool(manifest.get("target_pair_required_within_trajectory_horizon"))
            or bool(manifest.get("offline_target_pair_sampling_uses_teacher_future"))
        )
    )
    causal_pet_audit_required = bool(causal_pet_manifests)
    strategy_counts: Counter[str] = Counter()
    collision_sample_count = 0
    teleport_sample_count = 0
    hard_constraint_failure_count = 0
    condition_shape_error_count = 0
    duplicate_plan_in_group_count = 0
    target_pair_mismatch_group_count = 0
    target_pair_pet_unavailable_group_count = 0
    target_pair_pet_unresponsive_group_count = 0
    for key, alternatives in sorted(grouped.items()):
        signatures = [str(row["executed_plan_sha256"]) for row in alternatives]
        duplicate_plan_in_group_count += len(signatures) - len(set(signatures))
        pair_deltas = [
            _paired_maximum_trajectory_delta(left, right)
            for left, right in itertools.combinations(alternatives, 2)
        ]
        maximum_delta = max(pair_deltas, default=0.0)
        effective = bool(maximum_delta >= minimum_effective_trajectory_delta_m)
        target_pairs = {
            tuple(str(value) for value in row.get("target_conflict_pair_ids", ()))
            for row in alternatives
        }
        target_pair_consistent = bool(
            len(target_pairs) == 1 and len(next(iter(target_pairs), ())) == 2
        )
        target_pets = [
            float(value)
            for row in alternatives
            if (value := row.get("trajectory_horizon_target_pair_executed_pet_seconds"))
            is not None
        ]
        target_pair_pet_available = len(target_pets) == len(alternatives)
        minimum_pet_delta = max(
            (
                float(manifest.get("minimum_target_pair_pet_delta_seconds", 0.0))
                for manifest in manifests
                if int(manifest["seed"]) == int(alternatives[0]["seed"])
            ),
            default=0.0,
        )
        target_pair_pet_delta = (
            max(target_pets) - min(target_pets) if len(target_pets) >= 2 else 0.0
        )
        target_pair_pet_responsive = bool(
            target_pair_pet_available
            and target_pair_pet_delta + 1.0e-9 >= minimum_pet_delta
        )
        group_requires_causal_pet = bool(
            any(row.get("target_conflict_pair_ids") for row in alternatives)
        )
        if group_requires_causal_pet:
            target_pair_mismatch_group_count += int(not target_pair_consistent)
            target_pair_pet_unavailable_group_count += int(
                not target_pair_pet_available
            )
            target_pair_pet_unresponsive_group_count += int(
                not target_pair_pet_responsive
            )
        for row in alternatives:
            strategy_counts[str(row["branch_strategy"])] += 1
            collision_sample_count += int(bool(row.get("collision_ids")))
            teleport_sample_count += int(bool(row.get("teleport_ids")))
            hard_constraint_failure_count += int(
                not bool(
                    row.get("executed_plan", {}).get(
                        "all_hard_constraints_satisfied", False
                    )
                )
            )
            condition_shape_error_count += int(not _condition_shapes_valid(row))
        group_audits.append(
            {
                "source_scenario_id": key[0],
                "simulation_time_milliseconds": key[1],
                "initial_state_sha256": key[2],
                "alternative_count": len(alternatives),
                "strategies": sorted(
                    str(row["branch_strategy"]) for row in alternatives
                ),
                "maximum_paired_trajectory_delta_m": maximum_delta,
                "effective_counterfactual": effective,
                "target_conflict_pair_ids": list(next(iter(target_pairs), ())),
                "target_pair_consistent": target_pair_consistent,
                "trajectory_horizon_target_pair_pet_available": (
                    target_pair_pet_available
                ),
                "trajectory_horizon_target_pair_pet_delta_seconds": (
                    target_pair_pet_delta
                ),
                "trajectory_horizon_target_pair_pet_responsive": (
                    target_pair_pet_responsive
                ),
                "causal_pet_audit_required": group_requires_causal_pet,
            }
        )
    effective_count = sum(row["effective_counterfactual"] for row in group_audits)
    effective_rate = effective_count / max(len(group_audits), 1)
    seeds = {int(manifest["seed"]) for manifest in manifests}
    maximum_restore_error = max(
        (
            max(
                float(value)
                for value in manifest["maximum_state_restore_error_by_field"].values()
            )
            for manifest in manifests
        ),
        default=float("inf"),
    )
    checks = {
        "all_required_seeds_present": seeds == required_seed_set,
        "seed100_absent": 100 not in seeds,
        "all_scenarios_nonempty": all(
            int(manifest.get("sample_count", 0)) > 0 for manifest in manifests
        ),
        "at_least_two_alternatives_per_group": bool(group_audits)
        and all(row["alternative_count"] >= 2 for row in group_audits),
        "effective_counterfactual_group_rate": effective_rate
        >= minimum_effective_group_rate,
        "multiple_strategies_present": len(strategy_counts) >= 2,
        "state_restore_within_tolerance": maximum_restore_error <= 0.05,
        "all_plans_hard_projected": all(
            bool(manifest.get("all_plans_passed_same_hard_projector"))
            for manifest in manifests
        ),
        "actor_closed_loop_branch_continuation": (
            not require_actor_closed_loop_continuation
            or all(
                bool(manifest.get("actor_closed_loop_branch_continuation"))
                for manifest in manifests
            )
        ),
        "required_branch_trigger": (
            required_branch_trigger is None
            or all(
                manifest.get("branch_trigger") == required_branch_trigger
                for manifest in manifests
            )
        ),
        "no_hard_constraint_failures": hard_constraint_failure_count == 0,
        "condition_shapes_valid": condition_shape_error_count == 0,
        "duplicate_projected_plans_absent": duplicate_plan_in_group_count == 0,
        "duplicate_input_plans_deterministically_removed": True,
        "teleport_free": teleport_sample_count == 0,
        "trajectory_timing_consistent": len(
            {
                (
                    manifest.get("horizon_steps"),
                    manifest.get("trajectory_stride_steps"),
                    manifest.get("trajectory_step_seconds"),
                    manifest.get("trajectory_horizon_seconds"),
                )
                for manifest in manifests
            }
        )
        == 1,
        "target_pair_required_within_trajectory_horizon": (
            not causal_pet_audit_required
            or all(
                bool(manifest.get("target_pair_required_within_trajectory_horizon"))
                for manifest in causal_pet_manifests
            )
        ),
        "offline_teacher_future_only_selects_training_states": (
            not causal_pet_audit_required
            or all(
                bool(manifest.get("offline_target_pair_sampling_uses_teacher_future"))
                and not bool(manifest.get("teacher_future_used_as_model_input"))
                and not bool(manifest.get("teacher_future_used_for_online_control"))
                for manifest in causal_pet_manifests
            )
        ),
        "target_pair_consistent_per_group": (
            not causal_pet_audit_required or target_pair_mismatch_group_count == 0
        ),
        "target_pair_pet_available_per_group": (
            not causal_pet_audit_required
            or target_pair_pet_unavailable_group_count == 0
        ),
        "target_pair_pet_responsive_per_group": (
            not causal_pet_audit_required
            or target_pair_pet_unresponsive_group_count == 0
        ),
    }
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "joint_counterfactual_branches.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    audit_path = output_dir / "group_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as handle:
        for row in group_audits:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = {
        "schema_version": JOINT_COUNTERFACTUAL_DATASET_SCHEMA,
        "scenario_count": len(manifests),
        "branch_point_count": len(group_audits),
        "sample_count": len(rows),
        "required_seeds": sorted(required_seed_set),
        "train_seeds": sorted(train_seed_set),
        "validation_seed": validation_seed,
        "has_independent_counterfactual_validation_seed": (validation_seed is not None),
        "seed100_access_count": 0,
        "causal_pet_audit_required": causal_pet_audit_required,
        "actor_closed_loop_branch_continuation_required": (
            require_actor_closed_loop_continuation
        ),
        "required_branch_trigger": required_branch_trigger,
        "causal_pet_scenario_count": len(causal_pet_manifests),
        "causal_pet_group_count": sum(
            bool(row.get("causal_pet_audit_required")) for row in group_audits
        ),
        "strategy_sample_counts": dict(sorted(strategy_counts.items())),
        "effective_counterfactual_group_count": effective_count,
        "effective_counterfactual_group_rate": effective_rate,
        "minimum_effective_trajectory_delta_m": (minimum_effective_trajectory_delta_m),
        "minimum_effective_group_rate": minimum_effective_group_rate,
        "maximum_group_trajectory_delta_m": max(
            (float(row["maximum_paired_trajectory_delta_m"]) for row in group_audits),
            default=0.0,
        ),
        "collision_sample_count": collision_sample_count,
        "teleport_sample_count": teleport_sample_count,
        "hard_constraint_failure_count": hard_constraint_failure_count,
        "condition_shape_error_count": condition_shape_error_count,
        "duplicate_projected_plan_in_group_count": duplicate_plan_in_group_count,
        "duplicate_input_projected_plan_removed_count": (duplicate_input_plan_count),
        "target_pair_mismatch_group_count": target_pair_mismatch_group_count,
        "target_pair_pet_unavailable_group_count": (
            target_pair_pet_unavailable_group_count
        ),
        "target_pair_pet_unresponsive_group_count": (
            target_pair_pet_unresponsive_group_count
        ),
        "maximum_state_restore_error": maximum_restore_error,
        "checks": checks,
        "approved_for_joint_counterfactual_training": all(checks.values()),
        "data_path": str(data_path),
        "data_sha256": _sha256(data_path),
        "group_audit_path": str(audit_path),
        "group_audit_sha256": _sha256(audit_path),
        "scenario_manifests": manifests,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _condition_shapes_valid(row: Mapping[str, Any]) -> bool:
    return bool(
        np.asarray(row.get("joint_plan_embedding", ())).shape == (128,)
        and np.asarray(row.get("source_agent_condition", ())).shape == (64, 27)
        and np.asarray(row.get("source_agent_mask", ())).shape == (64,)
        and np.asarray(row.get("source_collision_pair_mask", ())).shape == (64, 64)
        and len(row.get("source_icv_slot_ids", ())) == 32
        and len(row.get("source_hdv_slot_ids", ())) == 32
    )


def _paired_maximum_trajectory_delta(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> float:
    maximum = 0.0
    for left_frame, right_frame in zip(
        left.get("trajectory", ()), right.get("trajectory", ()), strict=False
    ):
        left_by_id = {
            str(row["vehicle_id"]): row for row in left_frame.get("vehicles", ())
        }
        right_by_id = {
            str(row["vehicle_id"]): row for row in right_frame.get("vehicles", ())
        }
        for vehicle_id in set(left_by_id) & set(right_by_id):
            left_row = left_by_id[vehicle_id]
            right_row = right_by_id[vehicle_id]
            distance = float(
                np.hypot(
                    float(left_row["x"]) - float(right_row["x"]),
                    float(left_row["y"]) - float(right_row["y"]),
                )
            )
            maximum = max(maximum, distance)
    return maximum


def _time_key(value: float | str) -> int:
    return int(round(float(value) * 1000.0))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
