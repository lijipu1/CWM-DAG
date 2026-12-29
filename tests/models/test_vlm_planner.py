from __future__ import annotations

from src.models.vlm_planner import (
    BaselineVLMProvider,
    StructuredObservationVLMProvider,
    StructuredVLMPlanner,
)


def test_structured_local_provider_maps_observable_long_tail_hazards() -> None:
    provider = StructuredObservationVLMProvider()
    payload = provider.infer(
        bev=b"unused",
        prompt={
            "scene": {
                "road_surface": {
                    "vehicle_acceleration_limit_mps2": 1.5,
                    "vehicle_deceleration_limit_mps2": 2.5,
                },
                "stationary_conflict_zone_vehicle": {"present": True},
                "priority_vehicle": {
                    "present": True,
                    "statutory_priority_required": True,
                },
            }
        },
    )
    assert set(payload["hazard_codes"]) == {
        "LOW_FRICTION_WEATHER",
        "CONFLICT_ZONE_OBSTACLE",
        "EMERGENCY_VEHICLE_PRIORITY",
    }
    assert payload["minimum_ttc_delta"] == 0.8
    assert payload["minimum_pet_delta"] == 0.5
    assert payload["collision_threshold_multiplier"] == 0.7


def test_persistent_event_obeys_cadence_after_first_trigger() -> None:
    planner = StructuredVLMPlanner(BaselineVLMProvider(), frequency_hz=0.5)

    first = planner.evaluate(
        simulation_time=0.0,
        current_episode=0,
        bev=b"unused",
        structured_scene={},
        event_codes=("LOW_FRICTION_WEATHER",),
    )
    repeated = planner.evaluate(
        simulation_time=1.0,
        current_episode=0,
        bev=b"unused",
        structured_scene={},
        event_codes=("LOW_FRICTION_WEATHER",),
    )
    due = planner.evaluate(
        simulation_time=2.0,
        current_episode=0,
        bev=b"unused",
        structured_scene={},
        event_codes=("LOW_FRICTION_WEATHER",),
    )

    assert first.queried is True
    assert repeated.queried is False
    assert due.queried is True


def test_event_only_planner_queries_first_frame_and_changed_event() -> None:
    planner = StructuredVLMPlanner(BaselineVLMProvider(), frequency_hz=None)
    first = planner.evaluate(
        simulation_time=0.0,
        current_episode=0,
        bev=b"unused",
        structured_scene={},
        event_codes=(),
    )
    repeated = planner.evaluate(
        simulation_time=100.0,
        current_episode=0,
        bev=b"unused",
        structured_scene={},
        event_codes=(),
    )
    changed = planner.evaluate(
        simulation_time=101.0,
        current_episode=0,
        bev=b"unused",
        structured_scene={},
        event_codes=("UNCLASSIFIED_SCENE_CHANGE",),
    )

    assert first.queried is True
    assert repeated.queried is False
    assert changed.queried is True
