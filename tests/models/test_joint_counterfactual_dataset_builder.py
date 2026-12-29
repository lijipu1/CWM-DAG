from __future__ import annotations

import numpy as np

from src.models.joint_counterfactual_dataset_builder import (
    _build_counterfactual_arrays,
    _emergency_deceleration_event_count,
    _group_key,
    _same_state_plan_attribution,
)


def test_joint_counterfactual_arrays_preserve_slots_and_causal_latent() -> None:
    latent = {
        "latent": np.ones((1, 1_536), np.float32),
        "seed": np.asarray([7], np.int32),
        "episode_id": np.asarray([3], np.int32),
        "scenario_id": np.asarray(["joint_teacher_p080_seed7"], dtype="U128"),
        "simulation_time": np.asarray([10.0], np.float32),
    }
    row = _row()
    arrays, audit = _build_counterfactual_arrays(
        rows=[row],
        latent=latent,
        latent_index={("joint_teacher_p080_seed7", 10_000): 0},
        observational_manifest=_manifest(),
    )

    assert arrays["trajectory"].shape == (1, 25, 64, 4)
    np.testing.assert_allclose(arrays["trajectory"][0, 0, 0], (0.01, 0.0, 0.3, 0.1))
    np.testing.assert_allclose(arrays["trajectory"][0, 1, 0], (0.02, 0.0, 0.35, 0.0))
    np.testing.assert_allclose(arrays["trajectory"][0, 2:, 0, 0], 0.02)
    np.testing.assert_allclose(arrays["rssm_latent"][0], 1.0)
    assert arrays["agent_id"][0, 0] == "icv_a"
    assert arrays["agent_id"][0, 32] == "hdv_b"
    assert arrays["trajectory_mask"][0, :, 0].tolist() == [1.0, 1.0] + [0.0] * 23
    assert arrays["trajectory_mask"][0, :, 32].tolist() == [1.0] * 25
    assert audit["causal_latent_match_count"] == 1
    assert audit["condition_position_mismatch_count"] == 0
    assert arrays["emergency_deceleration_event_count"][0] == 0
    assert arrays["adverse_safety_outcome_label"][0] == 0


def test_joint_counterfactual_group_key_accepts_audit_milliseconds() -> None:
    row = {
        "source_scenario_id": "scenario",
        "simulation_time_milliseconds": 1_000,
        "initial_state_sha256": "state",
    }

    assert _group_key(row) == ("scenario", 1_000, "state")


def test_emergency_deceleration_counts_contiguous_events() -> None:
    frames = [
        {"vehicles": [{"vehicle_id": "a", "acceleration": value}]}
        for value in (-4.5, -6.0, -1.0, -4.6)
    ]

    assert _emergency_deceleration_event_count(frames) == 2


def test_normal_maximum_braking_is_not_labeled_emergency() -> None:
    frames = [
        {"vehicles": [{"vehicle_id": "a", "acceleration": -4.5}]}
        for _ in range(3)
    ]

    assert _emergency_deceleration_event_count(frames) == 0


def test_preexisting_emergency_braking_is_not_attributed_to_branch() -> None:
    frames = [
        {"vehicles": [{"vehicle_id": "a", "acceleration": value}]}
        for value in (-6.0, -5.0, -1.0, -4.7)
    ]

    assert _emergency_deceleration_event_count(
        frames,
        initial_vehicles=[{"vehicle_id": "a", "acceleration": -6.0}],
    ) == 1


def test_same_state_attribution_removes_background_adverse_events() -> None:
    attribution = _same_state_plan_attribution(
        group_ids=np.asarray(["a", "a", "b", "b"]),
        emergency_event_count=np.asarray([1, 2, 0, 0]),
        collision_count=np.asarray([0, 0, 1, 1]),
    )

    assert attribution[
        "plan_attributed_emergency_deceleration_event_count"
    ].tolist() == [0, 1, 0, 0]
    assert attribution["plan_attributed_collision_count"].tolist() == [0, 0, 0, 0]
    assert attribution["adverse_safety_outcome_label"].tolist() == [0, 1, 0, 0]
    assert attribution["background_adverse_event_label"].tolist() == [1, 0, 1, 1]
    assert attribution["label_varying_group_count"] == 1


def _manifest() -> dict:
    return {
        "config": {
            "horizon": 25,
            "maximum_agents": 64,
            "trajectory_dimensions": 4,
            "agent_condition_dimension": 27,
        },
        "normalization": {
            "position_scale_meters": 100.0,
            "speed_scale_mps": 20.0,
            "acceleration_scale_mps2": 10.0,
            "inferred_junction_center_meters": [607.16, 313.89],
        },
        "collision_labels": {"center_distance_threshold_m": 5.0},
    }


def _row() -> dict:
    slot_ids = [""] * 64
    slot_ids[0] = "icv_a"
    slot_ids[32] = "hdv_b"
    mask = [0.0] * 64
    mask[0] = mask[32] = 1.0
    condition = [[0.0] * 27 for _ in range(64)]
    condition[0][:2] = [0.1, 0.2]
    condition[32][:2] = [-0.1, -0.2]
    pair_mask = [[0.0] * 64 for _ in range(64)]
    pair_mask[0][32] = pair_mask[32][0] = 1.0
    frames = []
    for step in range(25):
        vehicles = []
        if step < 2:
            vehicles.append(
                {
                    "vehicle_id": "icv_a",
                    "x": 618.16 + step,
                    "y": 333.89,
                    "speed": 6.0 + step,
                    "acceleration": 1.0 if step == 0 else 0.0,
                }
            )
        vehicles.append(
            {
                "vehicle_id": "hdv_b",
                "x": 597.16,
                "y": 294.89 + step,
                "speed": 5.0,
                "acceleration": 0.0,
            }
        )
        frames.append({"vehicles": vehicles})
    return {
        "source_scenario_id": "joint_teacher_p080_seed7",
        "simulation_time": 10.0,
        "initial_state_sha256": "state",
        "seed": 7,
        "branch_strategy": "teacher",
        "source_icv_slot_ids": slot_ids[:32],
        "source_hdv_slot_ids": slot_ids[32:],
        "source_agent_mask": mask,
        "source_agent_condition": condition,
        "source_collision_pair_mask": pair_mask,
        "joint_plan_embedding": [0.0] * 128,
        "initial_vehicles": [
            {
                "vehicle_id": "icv_a",
                "x": 617.16,
                "y": 333.89,
                "speed": 5.0,
                "acceleration": 0.0,
            },
            {
                "vehicle_id": "hdv_b",
                "x": 597.16,
                "y": 293.89,
                "speed": 5.0,
                "acceleration": 0.0,
            },
        ],
        "trajectory": frames,
        "collision_ids": [],
    }
