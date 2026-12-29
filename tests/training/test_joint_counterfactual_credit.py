from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.agents.roadside.joint_replay import JOINT_REWARD_SEMANTICS
from src.rewards.rs_reward import JOINT_RS_COMPONENTS, JointRoadsideRewardConfig
from src.training.joint_counterfactual_credit import (
    apply_paired_counterfactual_credit,
)


def test_counterfactual_credit_assigns_local_efficiency_and_new_background_risk(
    tmp_path: Path,
) -> None:
    replay_path = tmp_path / "replay.npz"
    manifest_path = tmp_path / "manifest.json"
    controlled_metrics_path = tmp_path / "controlled.json"
    native_metrics_path = tmp_path / "native.json"
    controlled_vehicle_path = tmp_path / "controlled_vehicles.csv"
    native_vehicle_path = tmp_path / "native_vehicles.csv"
    component_count = len(JOINT_RS_COMPONENTS)
    arrays = {
        "simulation_time": np.asarray([2.0, 6.0], np.float32),
        "source_icv_slot_ids": np.asarray(
            [["icv_1", ""], ["icv_2", ""]], dtype="<U16"
        ),
        "joint_action_mask": np.asarray([[1.0, 0.0], [1.0, 0.0]], np.float32),
        "reward_components": np.zeros((2, component_count), np.float32),
        "effective_reward_weights": np.ones((2, component_count), np.float32),
        "reward": np.zeros(2, np.float32),
        "agent_reward_components": np.zeros(
            (2, 2, component_count), np.float32
        ),
        "agent_reward": np.zeros((2, 2), np.float32),
    }
    np.savez_compressed(replay_path, **arrays)
    manifest_path.write_text(
        json.dumps(
            {
                "reward_semantics": JOINT_REWARD_SEMANTICS,
                "replay_sha256": _sha256(replay_path),
                "paired_counterfactual_credit_applied": False,
            }
        ),
        encoding="utf-8",
    )
    controlled_metrics_path.write_text(
        json.dumps(
            {
                "surrogate_safety": _safety(
                    [
                        {
                            "begin": 7.0,
                            "end": 9.0,
                            "ego_id": "hdv_a",
                            "foe_id": "hdv_b",
                            "minimum_ttc_seconds": 1.0,
                            "minimum_ttc_time": 8.0,
                            "minimum_pet_seconds": None,
                            "minimum_pet_time": None,
                            "maximum_drac_mps2": 2.0,
                            "maximum_drac_time": 8.0,
                        }
                    ]
                )
            }
        ),
        encoding="utf-8",
    )
    native_metrics_path.write_text(
        json.dumps({"surrogate_safety": _safety([])}), encoding="utf-8"
    )
    _write_vehicle_rows(
        controlled_vehicle_path,
        (
            ("icv_1", "ICV", 10.0, 3.0, 4.0),
            ("icv_2", "ICV", 12.0, 0.0, 1.0),
            ("hdv_a", "HDV", 15.0, 0.0, 1.0),
            ("hdv_b", "HDV", 16.0, 0.0, 1.0),
        ),
    )
    _write_vehicle_rows(
        native_vehicle_path,
        (
            ("icv_1", "ICV", 10.0, 1.0, 1.0),
            ("icv_2", "ICV", 12.0, 0.0, 1.0),
            ("hdv_a", "HDV", 15.0, 0.0, 1.0),
            ("hdv_b", "HDV", 16.0, 0.0, 1.0),
        ),
    )

    report = apply_paired_counterfactual_credit(
        replay_path=replay_path,
        replay_manifest_path=manifest_path,
        controlled_episode_summary_path=controlled_metrics_path,
        native_episode_summary_path=native_metrics_path,
        controlled_vehicle_summary_path=controlled_vehicle_path,
        native_vehicle_summary_path=native_vehicle_path,
        measurement_begin_seconds=0.0,
        measurement_end_seconds=100.0,
    )

    config = JointRoadsideRewardConfig.default()
    delay_index = JOINT_RS_COMPONENTS.index("delay")
    safety_index = JOINT_RS_COMPONENTS.index("safety")
    with np.load(replay_path, allow_pickle=False) as replay:
        assert replay["reward_components"][0, delay_index] == -7.0
        assert replay["agent_reward_components"][0, 0, delay_index] == -7.0
        assert replay["reward_components"][1, safety_index] == (
            -config.counterfactual_background_critical_penalty
        )
        assert replay["agent_reward_components"][1, 0, safety_index] == (
            -config.counterfactual_background_critical_penalty
        )
        assert np.all(replay["agent_reward"][:, 1] == 0.0)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["paired_counterfactual_credit_applied"] is True
    assert manifest["replay_sha256"] == _sha256(replay_path)
    assert report["background_externality_credit_count"] == 1
    assert report["icv_efficiency_credit_count"] == 2


def _safety(encounters: list[dict[str, object]]) -> dict[str, object]:
    return {
        "geometry_validation_available": True,
        "critical_encounter_count": len(encounters),
        "thresholds": {
            "critical_ttc_seconds": 1.5,
            "critical_pet_seconds": 1.0,
            "critical_drac_mps2": 3.0,
        },
        "encounters": encounters,
        "critical_measure_control_relevance": [],
    }


def _write_vehicle_rows(
    path: Path, rows: tuple[tuple[str, str, float, float, float], ...]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "vehicle_id",
                "vehicle_type",
                "scheduled_depart",
                "waiting_time",
                "time_loss",
            )
        )
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()
