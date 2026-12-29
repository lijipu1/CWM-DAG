from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.agents.roadside.joint_observation import (
    JOINT_AGENT_FEATURES,
    JOINT_GLOBAL_FEATURES,
    JOINT_OBSERVATION_SCHEMA,
    JointObservationConfig,
    JointSceneEncoder,
    StableVehicleSlotAllocator,
)
from src.phase.icv_request import ICVRequest


def test_stable_slot_allocator_does_not_reorder_existing_vehicles() -> None:
    allocator = StableVehicleSlotAllocator(3)

    assert allocator.update(
        ("far", "near"), priority={"far": (40.0,), "near": (10.0,)}
    ) == ("near", "far", None)
    assert allocator.update(
        ("far", "near", "nearest"),
        priority={"far": (40.0,), "near": (10.0,), "nearest": (1.0,)},
    ) == ("near", "far", "nearest")


def test_stable_slot_allocator_reuses_only_departed_slot() -> None:
    allocator = StableVehicleSlotAllocator(2)
    allocator.update(("a", "b"), priority={"a": (1,), "b": (2,)})

    assert allocator.update(
        ("b", "c"), priority={"b": (2,), "c": (0,)}
    ) == ("c", "b")


def test_stable_slot_allocator_does_not_evict_when_capacity_is_full() -> None:
    allocator = StableVehicleSlotAllocator(2)
    allocator.update(("a", "b"), priority={"a": (10,), "b": (20,)})

    assert allocator.update(
        ("a", "b", "new"), priority={"a": (10,), "b": (20,), "new": (0,)}
    ) == ("a", "b")


def test_joint_scene_encoder_keeps_action_slots_and_masks_absent_slots() -> None:
    config = JointObservationConfig(maximum_icvs=3, maximum_hdvs=2)
    encoder = JointSceneEncoder(config, junction_center=(100.0, 200.0))
    requests = {
        "icv_a": _request("icv_a", "E_S", eta=3.0),
        "icv_b": _request("icv_b", "N_L", eta=4.0),
    }
    first = encoder.encode(
        (
            _state("icv_a", "ICV", "E_S", 25.0),
            _state("icv_b", "ICV", "N_L", 30.0),
            _state("hdv", "HDV", "W_S", 15.0),
        ),
        simulation_time=0.0,
        requests=requests,
        icv_penetration=0.5,
        statutory_priority_hdv_ids=frozenset({"hdv"}),
    )
    second = encoder.encode(
        (
            _state("icv_a", "ICV", "E_S", 20.0),
            _state("icv_b", "ICV", "N_L", 25.0),
            _state("icv_new", "ICV", "S_R", 2.0),
            _state("hdv", "HDV", "W_S", 10.0),
        ),
        simulation_time=0.2,
        requests={**requests, "icv_new": _request("icv_new", "S_R", eta=0.4)},
    )

    assert first.schema_version == JOINT_OBSERVATION_SCHEMA
    assert first.value.shape == (config.observation_dimension,)
    assert first.valid_mask.shape == first.value.shape
    assert second.icv_slot_vehicle_ids[:2] == first.icv_slot_vehicle_ids[:2]
    assert second.icv_slot_vehicle_ids[2] == "icv_new"
    assert first.icv_slot_vehicle_ids[-1] is None
    assert np.count_nonzero(first.valid_mask == 0.0) == (
        2 * config.agent_feature_dimension
    )


def test_joint_scene_encoder_excludes_vehicle_outside_50_meter_zone() -> None:
    config = JointObservationConfig(maximum_icvs=2, maximum_hdvs=2)
    encoder = JointSceneEncoder(config)

    encoded = encoder.encode(
        (
            _state("visible", "ICV", "E_S", 50.0),
            _state("outside", "ICV", "N_S", 50.1),
        ),
        simulation_time=1.0,
    )

    assert "visible" in encoded.icv_slot_vehicle_ids
    assert "outside" not in encoded.icv_slot_vehicle_ids


def test_joint_scene_uses_persistent_icv_service_age_after_creeping() -> None:
    config = JointObservationConfig(maximum_icvs=2, maximum_hdvs=1)
    encoder = JointSceneEncoder(config)
    state = _state("old", "ICV", "E_S", 2.0)
    request = _request("old", "E_S", eta=10.2)

    encoded = encoder.encode(
        (state,),
        simulation_time=10.0,
        requests={"old": request},
    )

    expected_agent = np.log1p(10.0) / np.log1p(
        config.waiting_time_scale_seconds
    )
    slot = encoded.icv_slot_vehicle_ids.index("old")
    waiting_index = (
        config.global_feature_dimension
        + slot * config.agent_feature_dimension
        + JOINT_AGENT_FEATURES.index("log_waiting_time_fraction")
    )
    expected_global = expected_agent / config.count_scale
    global_index = JOINT_GLOBAL_FEATURES.index(
        "E_S_log_waiting_time_fraction"
    )

    assert encoded.value[waiting_index] == pytest.approx(expected_agent)
    assert encoded.value[global_index] == pytest.approx(expected_global)


def _state(
    vehicle_id: str, vehicle_type: str, movement_id: str, distance: float
) -> SimpleNamespace:
    return SimpleNamespace(
        vehicle_id=vehicle_id,
        vehicle_type=vehicle_type,
        movement_id=movement_id,
        distance_to_stop_line=distance,
        speed=8.0,
        acceleration=0.1,
        waiting_time=0.0,
        inside_target_junction=False,
        x=100.0 + distance,
        y=200.0,
    )


def _request(vehicle_id: str, movement_id: str, *, eta: float) -> ICVRequest:
    approach, turn = movement_id.split("_")
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=approach,
        turn=turn,
        lane_id="lane",
        distance_to_stop_line=20.0,
        speed=8.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )
