from __future__ import annotations

import csv
import json
from pathlib import Path

from src.replay.sequence_sampler import SequenceSampler
from src.replay.vehicle_replay_buffer import VehicleReplayBuffer
from src.replay.vehicle_transition import VehicleTransition


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPLAY_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation" / "replay"


def test_sequence_does_not_cross_segment() -> None:
    transitions = [_transition("e", "seg1", 0), _transition("e", "seg1", 1), _transition("e", "seg2", 2)]
    sequences = SequenceSampler(transitions, sequence_length=2).sequences()
    assert sequences
    assert all(len({item.segment_id for item in seq}) == 1 for seq in sequences)


def test_sequence_does_not_cross_episode() -> None:
    transitions = [_transition("e1", "seg", 0), _transition("e2", "seg", 1)]
    assert SequenceSampler(transitions, sequence_length=2).sequences() == []


def test_replay_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    buffer = VehicleReplayBuffer([_transition("e", "seg", 0), _transition("e", "seg", 1)])
    buffer.save_csv(path)
    loaded = VehicleReplayBuffer.load_csv(path)
    assert len(loaded.transitions) == 2
    assert loaded.transitions[0].vehicle_type == "ICV"


def test_replay_contains_only_authorized_icv() -> None:
    summary = json.loads((REPLAY_DIR / "replay_summary.json").read_text(encoding="utf-8"))
    assert summary["transition_count"] > 0
    with (REPLAY_DIR / "vehicle_transitions.csv").open(newline="", encoding="utf-8") as file:
        for index, row in enumerate(csv.DictReader(file)):
            assert row["vehicle_type"] == "ICV"
            assert row["grant_flag"] == "True"
            if index > 500:
                break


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

