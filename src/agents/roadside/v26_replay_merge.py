from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.agents.roadside.v26_replay import (
    V26_EXECUTION_DYNAMICS_CONTRACT,
    V26_REPLAY_ACTION_SEMANTICS,
    V26_REPLAY_SCHEMA,
)
from src.control.efss_residual import V26_CONTROL_SEMANTICS
from src.control.efss_residual import V26_RESIDUAL_ACTION_SCHEMA


def merge_v26_replays(
    replay_paths: Sequence[Path],
    *,
    output_dir: Path,
    train_seeds: Sequence[int] = (7, 13, 21),
    validation_seed: int = 42,
) -> dict[str, object]:
    paths = tuple(Path(path).resolve() for path in replay_paths)
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("v26 Replay merge inputs must be unique and non-empty.")
    train_seed_values = tuple(int(seed) for seed in train_seeds)
    if (
        not train_seed_values
        or validation_seed in train_seed_values
        or len(train_seed_values) != len(set(train_seed_values))
    ):
        raise ValueError("v26 Replay merge seed split is invalid.")
    episodes: list[dict[str, np.ndarray]] = []
    field_names: tuple[str, ...] | None = None
    observation_dimension: int | None = None
    action_dimension: int | None = None
    source_rows: list[dict[str, object]] = []
    observed_seeds: set[int] = set()
    analytic_cost_contract: dict[str, float] | None = None
    feasible_action_contract: dict[str, object] | None = None
    projection_audit_contract: dict[str, object] | None = None
    execution_dynamics_contract: dict[str, object] | None = None
    post_episode_safety_credit_contract: dict[str, object] | None = None
    diffusion_training_fields: bool | None = None
    observation_control_zone_distance_m: float | None = None
    observation_position_scale_m: float | None = None
    for episode_id, path in enumerate(paths):
        manifest_path = path.with_name("roadside_v26_replay_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") != V26_REPLAY_SCHEMA
            or manifest.get("control_semantics") != V26_CONTROL_SEMANTICS
            or manifest.get("policy_action_schema") != V26_RESIDUAL_ACTION_SCHEMA
            or manifest.get("action_semantics") != V26_REPLAY_ACTION_SEMANTICS
            or manifest.get("world_model_reward_key") != "model_reward"
            or manifest.get("posterior_action_semantics")
            != "previous_joint_action_t_minus_1"
            or int(manifest.get("teacher_target_count", -1)) != 0
            or int(manifest.get("projected_action_target_count", -1)) != 0
            or _sha256(path) != manifest.get("replay_sha256")
        ):
            raise ValueError(f"Incompatible v26 Replay input: {path}")
        current_control_zone_distance_m = float(
            manifest.get("observation_control_zone_distance_m", float("nan"))
        )
        current_position_scale_m = float(
            manifest.get("observation_position_scale_m", float("nan"))
        )
        if not (
            np.isclose(current_control_zone_distance_m, 100.0)
            and np.isclose(current_position_scale_m, 100.0)
        ):
            raise ValueError(f"v28 Replay observation scale is not 100 m: {path}")
        if observation_control_zone_distance_m is None:
            observation_control_zone_distance_m = current_control_zone_distance_m
            observation_position_scale_m = current_position_scale_m
        elif not (
            np.isclose(
                current_control_zone_distance_m,
                observation_control_zone_distance_m,
            )
            and np.isclose(
                current_position_scale_m,
                observation_position_scale_m,
            )
        ):
            raise ValueError("v26 Replay observation scales differ.")
        current_analytic_contract = dict(
            manifest.get("analytic_residual_cost_contract") or {}
        )
        if not current_analytic_contract:
            raise ValueError(f"v26 Replay has no analytic cost contract: {path}")
        if analytic_cost_contract is None:
            analytic_cost_contract = current_analytic_contract
        elif current_analytic_contract != analytic_cost_contract:
            raise ValueError("v26 Replay analytic cost contracts differ.")
        current_feasible_contract = dict(manifest.get("feasible_action_contract") or {})
        if not current_feasible_contract:
            raise ValueError(f"v26 Replay has no feasible action contract: {path}")
        if feasible_action_contract is None:
            feasible_action_contract = current_feasible_contract
        elif current_feasible_contract != feasible_action_contract:
            raise ValueError("v26 Replay feasible action contracts differ.")
        current_projection_contract = dict(
            manifest.get("projection_audit_contract") or {}
        )
        if not current_projection_contract:
            raise ValueError(f"v26 Replay has no projection audit contract: {path}")
        if projection_audit_contract is None:
            projection_audit_contract = current_projection_contract
        elif current_projection_contract != projection_audit_contract:
            raise ValueError("v26 Replay projection audit contracts differ.")
        current_execution_contract = dict(
            manifest.get("execution_dynamics_contract") or {}
        )
        if current_execution_contract != V26_EXECUTION_DYNAMICS_CONTRACT:
            raise ValueError(
                f"v26 Replay has an incompatible execution dynamics contract: {path}"
            )
        if execution_dynamics_contract is None:
            execution_dynamics_contract = current_execution_contract
        elif current_execution_contract != execution_dynamics_contract:
            raise ValueError("v26 Replay execution dynamics contracts differ.")
        current_safety_credit_contract = {
            "semantics": manifest.get("post_episode_safety_credit_semantics"),
            "horizon_seconds": manifest.get(
                "post_episode_safety_credit_horizon_seconds"
            ),
        }
        if not current_safety_credit_contract["semantics"]:
            raise ValueError(
                f"v26 Replay has no post-episode safety credit contract: {path}"
            )
        if post_episode_safety_credit_contract is None:
            post_episode_safety_credit_contract = current_safety_credit_contract
        elif current_safety_credit_contract != post_episode_safety_credit_contract:
            raise ValueError("v26 Replay post-episode safety credit contracts differ.")
        current_diffusion_fields = bool(
            manifest.get("contains_diffusion_training_fields", False)
        )
        if diffusion_training_fields is None:
            diffusion_training_fields = current_diffusion_fields
        elif current_diffusion_fields != diffusion_training_fields:
            raise ValueError("v26 Replay Diffusion telemetry contracts differ.")
        with np.load(path, allow_pickle=False) as archive:
            current_fields = tuple(archive.files)
            arrays = {key: np.asarray(archive[key]) for key in current_fields}
        if field_names is None:
            field_names = current_fields
            observation_dimension = int(arrays["source_observation"].shape[-1])
            action_dimension = int(arrays["joint_action"].shape[-1])
        if set(current_fields) != set(field_names):
            raise ValueError("v26 Replay fields differ across episodes.")
        if (
            arrays["source_observation"].shape[-1] != observation_dimension
            or arrays["joint_action"].shape[-1] != action_dimension
        ):
            raise ValueError("v26 Replay dimensions differ across episodes.")
        seeds = np.unique(arrays["seed"])
        if seeds.shape != (1,):
            raise ValueError("Each v26 source Replay must contain one seed.")
        seed = int(seeds[0])
        observed_seeds.add(seed)
        arrays["episode_id"] = np.full(len(arrays["reward"]), episode_id, np.int32)
        episodes.append(arrays)
        source_rows.append(
            {
                "path": str(path),
                "sha256": manifest["replay_sha256"],
                "seed": seed,
                "transition_count": len(arrays["reward"]),
                "post_episode_safety_credit_event_count": int(
                    manifest.get("post_episode_safety_credit_event_count", 0)
                ),
                "post_episode_safety_credit_source_counts": dict(
                    manifest.get("post_episode_safety_credit_source_counts", {})
                ),
                "post_episode_safety_credit_unattributed_source_counts": dict(
                    manifest.get(
                        "post_episode_safety_credit_unattributed_source_counts", {}
                    )
                ),
            }
        )
    expected_seeds = set(train_seed_values) | {int(validation_seed)}
    if not expected_seeds <= observed_seeds:
        raise ValueError(
            f"v26 Replay merge is missing split seeds: {sorted(expected_seeds - observed_seeds)}"
        )
    assert field_names is not None
    assert analytic_cost_contract is not None
    assert feasible_action_contract is not None
    assert projection_audit_contract is not None
    assert execution_dynamics_contract is not None
    assert post_episode_safety_credit_contract is not None
    assert observation_control_zone_distance_m is not None
    assert observation_position_scale_m is not None
    merged = {
        key: np.concatenate([episode[key] for episode in episodes], axis=0)
        for key in field_names
    }
    action_rows = merged["joint_action"].reshape(
        -1, int(action_dimension) // 3, 3
    )
    active_action_rows = action_rows[merged["joint_action_mask"] > 0.5]
    if active_action_rows.size == 0:
        raise ValueError("v26 Replay has no active residual actions.")
    active_action_support = {
        "field_order": [
            "service_priority_residual",
            "slot_delay_residual",
            "speed_reduction_residual",
        ],
        "minimum": [float(value) for value in active_action_rows.min(axis=0)],
        "maximum": [float(value) for value in active_action_rows.max(axis=0)],
        "active_vehicle_action_count": int(len(active_action_rows)),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    replay_path = output / "roadside_v26_replay_merged.npz"
    np.savez_compressed(replay_path, **merged)
    manifest = {
        "schema_version": V26_REPLAY_SCHEMA,
        "control_semantics": V26_CONTROL_SEMANTICS,
        "observation_schema": "roadside_joint_scene_v26_efss_risk_vlm_v1",
        "observation_control_zone_distance_m": (
            observation_control_zone_distance_m
        ),
        "observation_position_scale_m": observation_position_scale_m,
        "policy_action_schema": V26_RESIDUAL_ACTION_SCHEMA,
        "action_semantics": V26_REPLAY_ACTION_SEMANTICS,
        "action_key": "joint_action",
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "action_alignment": {
            "source_latent": (
                "posterior(observation_t, previous_joint_action_t_minus_1)"
            )
        },
        "current_action_in_source_latent_count": 0,
        "temporal_alignment": (
            "posterior(target_observation_t_plus_1, joint_action_t)"
        ),
        "world_model_reward_key": "model_reward",
        "feasible_action_contract": feasible_action_contract,
        "analytic_residual_cost_contract": analytic_cost_contract,
        "projection_audit_contract": projection_audit_contract,
        "execution_dynamics_contract": execution_dynamics_contract,
        "post_episode_safety_credit_contract": post_episode_safety_credit_contract,
        "post_episode_safety_credit_event_count": int(
            sum(
                int(row["post_episode_safety_credit_event_count"])
                for row in source_rows
            )
        ),
        "post_episode_safety_credit_source_counts": _sum_count_mappings(
            row.get("post_episode_safety_credit_source_counts", {})
            for row in source_rows
        ),
        "post_episode_safety_credit_unattributed_source_counts": (
            _sum_count_mappings(
                row.get(
                    "post_episode_safety_credit_unattributed_source_counts", {}
                )
                for row in source_rows
            )
        ),
        "trajectory_coupling_shift_count": int(
            merged["trajectory_coupling_shift_count"].sum()
        ),
        "trajectory_coupling_shift_seconds": float(
            merged["trajectory_coupling_shift_seconds"].sum()
        ),
        "trajectory_terminal_speed_projection_count": int(
            merged["trajectory_terminal_speed_projection_count"].sum()
        ),
        "trajectory_feasibility_rejection_count": int(
            merged["trajectory_feasibility_rejection_count"].sum()
        ),
        "empirical_active_action_support": active_action_support,
        "observation_dimension": int(observation_dimension),
        "action_dimension": int(action_dimension),
        "transition_count": int(len(merged["reward"])),
        "episode_count": len(episodes),
        "train_seeds": list(train_seed_values),
        "validation_seed": int(validation_seed),
        "teacher_target_count": 0,
        "projected_action_target_count": 0,
        "raw_actor_action_count": int(len(merged["reward"])),
        "contains_diffusion_training_fields": bool(diffusion_training_fields),
        "plan_embedding_dimension": (
            int(merged["joint_plan_embedding"].shape[-1])
            if "joint_plan_embedding" in merged
            else None
        ),
        "maximum_agents": (
            int(merged["source_agent_mask"].shape[-1])
            if "source_agent_mask" in merged
            else None
        ),
        "agent_condition_dimension": (
            int(merged["source_agent_condition"].shape[-1])
            if "source_agent_condition" in merged
            else None
        ),
        "source_replays": source_rows,
        "replay_sha256": _sha256(replay_path),
    }
    (output / "roadside_v26_replay_merged_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sum_count_mappings(mappings: Sequence[object]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for mapping in mappings:
        if not isinstance(mapping, dict):
            raise ValueError("v26 Replay safety-credit source counts are invalid.")
        for key, value in mapping.items():
            totals[str(key)] = totals.get(str(key), 0) + int(value)
    return dict(sorted(totals.items()))
