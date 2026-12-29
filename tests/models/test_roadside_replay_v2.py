from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.agents.roadside.replay_v2 import build_roadside_replay_v2
from src.agents.roadside.world_model import load_roadside_sequences, roadside_sequence_batch


def test_replay_v2_uses_previous_action_for_source_and_current_action_for_transition(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "v1"
    source_dir.mkdir()
    phases = ["phase_clearance", "phase_a"]
    action = np.asarray([[0, 1], [1, 0], [0, 1]], np.float32)
    previous = np.asarray([[1, 0], [0, 1], [1, 0]], np.float32)
    source_path = source_dir / "roadside_replay_v1.npz"
    np.savez_compressed(
        source_path,
        observation=previous,
        observation_mask=np.ones_like(previous),
        phase_action=action,
        phase_action_mask=np.ones_like(action),
        phase_candidate_mask=np.ones_like(action),
        reward=np.asarray([1, 2, 3], np.float32),
        reward_components=np.zeros((3, 4), np.float32),
        continuation=np.asarray([1, 1, 0], np.float32),
        is_first=np.asarray([1, 0, 0], bool),
        is_terminal=np.asarray([0, 0, 1], bool),
        seed=np.asarray([7, 7, 7], np.int32),
        episode_id=np.asarray([0, 0, 0], np.int32),
        simulation_time=np.asarray([1, 2, 3], np.float32),
        traffic_level=np.asarray([0, 0, 0], np.int8),
        icv_penetration=np.asarray([0.5, 0.5, 0.5], np.float32),
    )
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "roadside_replay_v1",
        "replay_path": str(source_path),
        "replay_sha256": digest,
        "phase_ids": phases,
        "observation_fields": ["current_phase.phase_clearance", "current_phase.phase_a"],
        "reward_components": ["throughput", "delay", "safety", "smooth_phase"],
        "seed100_access_count": 0,
        "scenarios": [{"episode_id": 0, "scenario": "scenario_seed7"}],
    }
    manifest_path = source_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = build_roadside_replay_v2(
        source_replay_path=source_path,
        source_manifest_path=manifest_path,
        output_dir=tmp_path / "v2",
    )

    with np.load(result["replay_path"], allow_pickle=False) as replay:
        assert replay["previous_phase_action"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
        assert replay["phase_action"].tolist() == [[0.0, 1.0], [1.0, 0.0]]
        assert replay["source_observation"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
        assert replay["target_observation"].tolist() == [[0.0, 1.0], [1.0, 0.0]]
        assert replay["continuation"].tolist() == [1.0, 0.0]
    dataset = load_roadside_sequences(Path(result["replay_path"]), sequence_length=2)
    batch = roadside_sequence_batch(dataset, split="train", batch_size=1)
    assert batch["target_value"].tolist() == [[[0.0, 1.0], [1.0, 0.0]]]
    assert batch["action_vector"].tolist() == [[[0.0, 1.0], [1.0, 0.0]]]
