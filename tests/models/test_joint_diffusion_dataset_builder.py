from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.models.joint_diffusion_dataset_builder import (
    JOINT_DIFFUSION_DATASET_SCHEMA,
    build_joint_diffusion_dataset,
)


def test_joint_diffusion_dataset_preserves_stable_slots_and_causality(
    tmp_path: Path,
) -> None:
    acceptance, replay_dir, latent_dir = _fixture(tmp_path)
    output = tmp_path / "dataset"

    manifest = build_joint_diffusion_dataset(
        teacher_acceptance_dir=acceptance,
        replay_dir=replay_dir,
        latent_dir=latent_dir,
        output_dir=output,
        horizon=2,
    )

    assert manifest["schema_version"] == JOINT_DIFFUSION_DATASET_SCHEMA
    assert manifest["sample_count"] == 4
    assert manifest["train_sample_count"] == 3
    assert manifest["validation_sample_count"] == 1
    assert manifest["seed100_access_count"] == 0
    assert manifest["causal_source_latent"]
    assert manifest["posterior_action_semantics"] == (
        "previous_joint_action_t_minus_1"
    )
    assert manifest["current_joint_action_in_source_latent_count"] == 0
    assert manifest["approved_for_joint_plan_trajectory_training"]
    trajectory = np.load(output / "trajectory.npy")
    mask = np.load(output / "trajectory_mask.npy")
    ids = np.load(output / "agent_id.npy")
    assert ids[0, 0] == "icv_7"
    assert ids[0, 32] == "hdv_7"
    np.testing.assert_allclose(trajectory[0, 0, 0, :2], (0.01, 0.0))
    np.testing.assert_allclose(trajectory[0, 1, 0, :2], (0.02, 0.0))
    np.testing.assert_allclose(trajectory[0, 0, 32, :2], (0.0, 0.01))
    assert mask[0, :, 0].tolist() == [1.0, 1.0]
    assert mask[0, :, 32].tolist() == [1.0, 1.0]


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    acceptance = tmp_path / "teacher"
    replay_dir = acceptance / "corpus"
    latent_dir = tmp_path / "latent"
    acceptance.mkdir()
    replay_dir.mkdir()
    latent_dir.mkdir()
    (acceptance / "acceptance.json").write_text(
        json.dumps(
            {
                "all_teacher_gates_passed": True,
                "eligible_for_world_model_training": True,
            }
        ),
        encoding="utf-8",
    )
    seeds = np.asarray([7, 13, 21, 42], np.int32)
    count = len(seeds)
    action = np.zeros((count, 128), np.float32)
    action[:, :4] = (0.8, 0.2, 0.5, 0.5)
    action_mask = np.zeros((count, 32), np.float32)
    action_mask[:, 0] = 1.0
    icv_ids = np.full((count, 32), "", dtype="U96")
    hdv_ids = np.full((count, 32), "", dtype="U96")
    source_ids = []
    for index, seed in enumerate(seeds):
        icv_ids[index, 0] = f"icv_{seed}"
        hdv_ids[index, 0] = f"hdv_{seed}"
        source_ids.append(f"scenario_{seed}")
    agent_mask = np.zeros((count, 64), np.float32)
    agent_mask[:, (0, 32)] = 1.0
    agent_condition = np.zeros((count, 64, 27), np.float32)
    agent_condition[:, 0, :2] = (0.1, 0.2)
    agent_condition[:, 32, :2] = (-0.1, -0.2)
    pair_mask = np.zeros((count, 64, 64), np.float32)
    pair_mask[:, 0, 32] = pair_mask[:, 32, 0] = 1.0
    replay = {
        "reward": np.zeros(count, np.float32),
        "seed": seeds,
        "episode_id": np.arange(count, dtype=np.int32),
        "scenario_id": np.asarray(source_ids, dtype="U128"),
        "simulation_time": np.ones(count, np.float32),
        "target_simulation_time": np.full(count, 1.4, np.float32),
        "joint_action": action,
        "joint_action_mask": action_mask,
        "source_icv_slot_ids": icv_ids,
        "source_hdv_slot_ids": hdv_ids,
        "source_agent_mask": agent_mask,
        "source_agent_condition": agent_condition,
        "source_collision_pair_mask": pair_mask,
        "joint_plan_embedding": np.ones((count, 128), np.float32),
    }
    replay_path = replay_dir / "roadside_joint_replay_v1.npz"
    np.savez_compressed(replay_path, **replay)
    replay_hash = _sha256(replay_path)
    (replay_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "roadside_joint_replay_v1_causal",
                "replay_path": str(replay_path),
                "replay_sha256": replay_hash,
                "maximum_agents": 64,
                "maximum_icvs": 32,
                "plan_embedding_dimension": 128,
                "agent_condition_dimension": 27,
                "posterior_action_semantics": "previous_joint_action_t_minus_1",
                "action_semantics": (
                    "stable_icv_slot_x_priority_arrival_speed_flexibility_"
                    "unit_interval"
                ),
                "contains_stable_vehicle_ids": True,
                "contains_joint_plan_embedding": True,
                "contains_agent_plan_conditions": True,
                "seed100_access_count": 0,
                "current_action_in_source_latent_count": 0,
            }
        ),
        encoding="utf-8",
    )
    latent_path = latent_dir / "roadside_joint_source_posterior_latent_v1.npz"
    np.savez_compressed(
        latent_path,
        latent=np.ones((count, 1536), np.float32),
        seed=seeds,
        episode_id=replay["episode_id"],
        scenario_id=replay["scenario_id"],
        simulation_time=replay["simulation_time"],
        joint_action=action,
        joint_action_mask=action_mask,
        source_icv_slot_ids=icv_ids,
        source_hdv_slot_ids=hdv_ids,
        source_row_index=np.arange(count),
    )
    (latent_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "roadside_joint_source_posterior_latent_v1",
                "latent_path": str(latent_path),
                "latent_sha256": _sha256(latent_path),
                "replay_sha256": replay_hash,
                "world_model_checkpoint_sha256": "world",
                "posterior_action_semantics": "previous_joint_action_t_minus_1",
                "action_semantics": (
                    "stable_icv_slot_x_priority_arrival_speed_flexibility_"
                    "unit_interval"
                ),
                "contains_stable_vehicle_ids": True,
                "seed100_access_count": 0,
                "current_action_in_source_latent_count": 0,
            }
        ),
        encoding="utf-8",
    )
    fields = (
        "simulation_time",
        "vehicle_id",
        "x",
        "y",
        "speed",
        "acceleration",
    )
    for seed in seeds:
        directory = acceptance / f"seed_{seed}" / "sumo"
        directory.mkdir(parents=True)
        rows = []
        for step, time in enumerate((1.0, 1.2, 1.4)):
            rows.extend(
                (
                    {
                        "simulation_time": time,
                        "vehicle_id": f"icv_{seed}",
                        "x": 617.16 + step,
                        "y": 333.89,
                        "speed": 5.0,
                        "acceleration": 0.0,
                    },
                    {
                        "simulation_time": time,
                        "vehicle_id": f"hdv_{seed}",
                        "x": 597.16,
                        "y": 293.89 + step,
                        "speed": 4.0,
                        "acceleration": 0.0,
                    },
                )
            )
        with (directory / "vehicle_trajectory.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return acceptance, replay_dir, latent_dir


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()
