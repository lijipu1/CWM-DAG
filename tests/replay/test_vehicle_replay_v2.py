from __future__ import annotations

import csv
import json
from pathlib import Path

from src.replay.stratified_sequence_sampler import StratifiedSequenceSampler
from src.replay.vehicle_transition import VehicleTransition


PROJECT_ROOT = Path(__file__).resolve().parents[2]
M8A5_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2"


def test_stop_never_comes_from_wait() -> None:
    audit = _json(M8A5_DIR / "stop_action_audit.json")
    assert audit["wait_encoded_as_stop_count"] == 0
    assert audit["stop_from_sumo_wait_acceleration"] is False


def test_stop_requires_motion_mask_one() -> None:
    audit = _json(M8A5_DIR / "stop_action_audit.json")
    assert audit["stop_requires_motion_mask_one"] is True


def test_dataset_split_has_no_episode_overlap() -> None:
    manifest = _json(M8A5_DIR / "dataset_split_manifest.json")
    assert manifest["no_episode_overlap"] is True


def test_dataset_split_has_no_segment_overlap() -> None:
    manifest = _json(M8A5_DIR / "dataset_split_manifest.json")
    assert manifest["no_segment_overlap"] is True


def test_heldout_test_not_in_training() -> None:
    manifest = _json(M8A5_DIR / "dataset_split_manifest.json")
    train = set(manifest["splits"]["train"]["scenario_ids"])
    test = set(manifest["splits"]["heldout_test"]["scenario_ids"])
    assert train.isdisjoint(test)
    assert manifest["heldout_test_not_in_training"] is True


def test_stratified_sampler_preserves_segment_boundaries() -> None:
    transitions = [_transition("e", "seg1", 0), _transition("e", "seg1", 1), _transition("e", "seg2", 2), _transition("e", "seg2", 3)]
    sequences = StratifiedSequenceSampler(transitions, 2).sample(count=4, mode="balanced", strata=("tactical_action",))
    assert sequences
    assert all(len({item.segment_id for item in seq}) == 1 for seq in sequences)


def test_replay_v2_cross_process_roundtrip() -> None:
    audit = _json(M8A5_DIR / "pyarrow_roundtrip_audit.json")
    assert audit["data_integrity_ok"] is True
    assert audit["row_count_matches"] is True


def test_replay_v2_hash_consistency() -> None:
    audit = _json(M8A5_DIR / "pyarrow_roundtrip_audit.json")
    summary = _json(M8A5_DIR / "replay" / "replay_v2_summary.json")
    assert audit["hash_matches"] is True
    assert audit["roundtrip"]["sha256"] == summary["vehicle_transitions_v2_sha256"]


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _transition(episode: str, segment: str, timestep: float) -> VehicleTransition:
    components = {
        "progress_reward": 0.0,
        "conflict_zone_exit_reward": 0.0,
        "route_completion_reward": 0.0,
        "safe_enter_reward": 0.0,
        "time_cost": 0.0,
        "unnecessary_wait_penalty": 0.0,
        "collision_penalty": 0.0,
        "low_ttc_penalty": 0.0,
        "low_pet_penalty": 0.0,
        "downstream_block_penalty": 0.0,
        "stopline_violation_penalty": 0.0,
        "excessive_acceleration_penalty": 0.0,
        "excessive_deceleration_penalty": 0.0,
        "jerk_penalty": 0.0,
        "action_switch_penalty": 0.0,
    }
    return VehicleTransition(
        scenario_id=episode,
        episode_id=episode,
        vehicle_id="veh",
        segment_id=segment,
        timestep=timestep,
        observation={"values": {}, "masks": {}},
        grant_flag=True,
        tactical_action="WAIT",
        tactical_action_mask=(1, 1),
        motion_action=None,
        motion_mask=(0, 0, 0, 0),
        safety_allowed=False,
        control_mode="SUMO_WAIT",
        reward_components=components,
        total_reward=0.0,
        next_observation={"values": {}, "masks": {}},
        terminated=False,
        truncated=False,
    )
