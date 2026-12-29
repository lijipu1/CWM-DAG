from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.agents.roadside.joint_observation import JOINT_OBSERVATION_SCHEMA
from src.agents.roadside.joint_replay import (
    JOINT_ACTION_SEMANTICS,
    JOINT_POSTERIOR_ACTION_SEMANTICS,
    JOINT_REPLAY_SCHEMA,
    JOINT_REWARD_SEMANTICS,
)
from src.control.joint_coordination import JOINT_CONTROL_SEMANTICS
from src.training.joint_online_replay import merge_joint_online_replays


def _source(
    root: Path,
    name: str,
    seed: int,
    policy: str,
    *,
    control_zone_distance_m: float = 50.0,
) -> tuple[Path, Path]:
    directory = root / name
    directory.mkdir()
    replay = directory / "replay.npz"
    np.savez_compressed(
        replay,
        reward=np.asarray([1.0, 2.0], np.float32),
        agent_reward=np.asarray([[1.0, 0.0], [2.0, 0.0]], np.float32),
        agent_reward_components=np.asarray(
            [
                [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                [[0.0, -2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            ],
            np.float32,
        ),
        reward_components=np.asarray(
            [[1.0, 0.0, 0.0, 0.0], [0.0, -2.0, 0.0, 0.0]],
            np.float32,
        ),
        effective_reward_weights=np.asarray(
            [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, 1.0]],
            np.float32,
        ),
        seed=np.asarray([seed, seed], np.int32),
        episode_id=np.asarray([0, 0], np.int32),
        is_first=np.asarray([True, False]),
        is_terminal=np.asarray([False, True]),
        continuation=np.asarray([1.0, 0.0], np.float32),
        policy_source=np.asarray([policy, policy], dtype="U96"),
    )
    manifest = {
        "schema_version": JOINT_REPLAY_SCHEMA,
        "observation_schema": JOINT_OBSERVATION_SCHEMA,
        "observation_dimension": 4,
        "observation_control_zone_distance_m": control_zone_distance_m,
        "observation_position_scale_m": control_zone_distance_m,
        "action_dimension": 8,
        "maximum_icvs": 2,
        "maximum_agents": 4,
        "agent_condition_dimension": 8,
        "plan_embedding_dimension": 128,
        "guidance_dimension": 8,
        "reward_components": [
            "throughput",
            "delay",
            "safety",
            "coordination_stability",
        ],
        "reward_semantics": JOINT_REWARD_SEMANTICS,
        "agent_reward_semantics": (
            "identity_local_icv_efficiency_with_passage_completion_attributed_"
            "to_latest_causal_action_and_shared_safety"
        ),
        "agent_reward_key": "agent_reward",
        "agent_reward_components_key": "agent_reward_components",
        "contains_agent_reward": True,
        "control_semantics": JOINT_CONTROL_SEMANTICS,
        "action_key": "joint_action",
        "action_semantics": JOINT_ACTION_SEMANTICS,
        "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
        "action_alignment": {"future_information_allowed": False},
        "current_action_in_source_latent_count": 0,
        "seed100_access_count": 0,
        "replay_sha256": _sha256(replay),
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return replay, manifest_path


def test_online_merge_accepts_repeated_training_seed_and_isolates_validation(
    tmp_path: Path,
) -> None:
    sources = [
        _source(tmp_path, "train_a", 7, "bounded_environment_exploration_cold_start"),
        _source(tmp_path, "train_b", 7, "dreamerv3_rs_bounded_environment_exploration"),
        _source(tmp_path, "validation", 42, "dreamerv3_rs_joint_model"),
    ]
    result = merge_joint_online_replays(sources, output_dir=tmp_path / "combined")

    assert result["episode_count"] == 3
    assert result["train_episode_count"] == 2
    assert result["validation_episode_count"] == 1
    assert result["episode_seeds"] == [7, 7, 42]
    assert result["teacher_acceptance_required"] is False
    assert result["teacher_policy_source_count"] == 0
    assert result["validation_rows_used_for_gradient_count"] == 0
    assert result["seed73_access_count"] == 0
    assert result["seed100_access_count"] == 0


def test_online_merge_rejects_teacher_rows(tmp_path: Path) -> None:
    sources = [
        _source(tmp_path, "train", 7, "eta_fairness_joint_teacher"),
        _source(tmp_path, "validation", 42, "dreamerv3_rs_joint_model"),
    ]
    with pytest.raises(ValueError, match="Teacher-policy"):
        merge_joint_online_replays(sources, output_dir=tmp_path / "combined")


def test_online_merge_rejects_mixed_observation_distance_contracts(
    tmp_path: Path,
) -> None:
    sources = [
        _source(
            tmp_path,
            "train",
            7,
            "dreamerv3_rs_joint_model",
            control_zone_distance_m=50.0,
        ),
        _source(
            tmp_path,
            "validation",
            42,
            "dreamerv3_rs_joint_model",
            control_zone_distance_m=80.0,
        ),
    ]

    with pytest.raises(ValueError, match="source contracts differ"):
        merge_joint_online_replays(sources, output_dir=tmp_path / "combined")


def test_online_merge_streams_without_full_array_concatenate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = [
        _source(tmp_path, "train", 7, "dreamerv3_rs_joint_model"),
        _source(tmp_path, "validation", 42, "dreamerv3_rs_joint_model"),
    ]

    def fail_concatenate(*args: object, **kwargs: object) -> None:
        raise AssertionError("Online replay merge must not concatenate full arrays")

    monkeypatch.setattr(np, "concatenate", fail_concatenate)
    result = merge_joint_online_replays(sources, output_dir=tmp_path / "combined")

    with np.load(result["replay_path"], allow_pickle=False) as replay:
        np.testing.assert_array_equal(
            replay["episode_id"], np.asarray([0, 0, 1, 1], np.int32)
        )
        assert replay["policy_source"].dtype.itemsize < np.dtype("U96").itemsize
    memory_contract = result["host_memory_merge_contract"]
    assert memory_contract["maximum_simultaneous_output_fields"] == 1
    assert "policy_source" in memory_contract["unicode_dtype_compaction"]


def test_online_merge_reweights_raw_reward_components_consistently(
    tmp_path: Path,
) -> None:
    sources = [
        _source(tmp_path, "train", 7, "dreamerv3_rs_joint_model"),
        _source(tmp_path, "validation", 42, "dreamerv3_rs_joint_model"),
    ]

    result = merge_joint_online_replays(
        sources,
        output_dir=tmp_path / "combined",
        target_effective_reward_weights=(2.0, 3.0, 4.0, 5.0),
    )

    with np.load(result["replay_path"], allow_pickle=False) as replay:
        np.testing.assert_allclose(replay["reward"], np.asarray([2.0, -6.0, 2.0, -6.0]))
        np.testing.assert_allclose(
            replay["effective_reward_weights"],
            np.tile(np.asarray([2.0, 3.0, 4.0, 5.0]), (4, 1)),
        )
        np.testing.assert_allclose(
            replay["agent_reward"],
            np.asarray([[2.0, 0.0], [-6.0, 0.0]] * 2),
        )
    assert result["reward_reweighting"]["applied"] is True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()
