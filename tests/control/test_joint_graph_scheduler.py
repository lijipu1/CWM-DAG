from __future__ import annotations

import numpy as np

from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    VehiclePassageIntent,
)
from src.control.joint_graph_scheduler import generate_joint_graph_schedules
from src.control.joint_graph_schedule_features import (
    encode_joint_graph_schedule_features,
)
from src.phase.icv_request import ICVRequest


def _request(
    vehicle_id: str,
    movement_id: str,
    lane_id: str,
    *,
    eta: float,
    request_time: float = 0.0,
) -> ICVRequest:
    return ICVRequest(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        approach=movement_id[0],
        turn=movement_id[2],
        lane_id=lane_id,
        distance_to_stop_line=30.0,
        speed=8.0,
        request_time=request_time,
        waiting_time=0.0,
        estimated_arrival_time=eta,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def _intent(vehicle_id: str, eta: float, priority: float) -> VehiclePassageIntent:
    return VehiclePassageIntent(
        vehicle_id=vehicle_id,
        priority=priority,
        desired_arrival_time=eta + 2.0,
        target_crossing_speed=8.0,
        flexibility=0.5,
    )


def test_graph_schedule_waves_are_pairwise_nonconflicting_and_cover_requests() -> None:
    requests = (
        _request("a", "N_S", "n0", eta=11.0),
        _request("b", "E_S", "e0", eta=11.1),
        _request("c", "S_R", "s0", eta=11.2),
        _request("d", "N_S", "n0", eta=11.3),
    )
    action = JointCoordinationAction(
        simulation_time=10.0,
        intents=tuple(
            _intent(request.vehicle_id, request.estimated_arrival_time, 0.5)
            for request in requests
        ),
        source="actor",
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )
    conflicts = {frozenset(("N_S", "E_S"))}

    schedules = generate_joint_graph_schedules(
        base_action=action,
        context=context,
        movements_conflict=lambda left, right: frozenset((left, right)) in conflicts,
    )

    assert schedules
    request_by_id = {request.vehicle_id: request for request in requests}
    for schedule in schedules:
        assert set(schedule.affected_vehicle_ids) == {"a", "b", "c", "d"}
        assert {vehicle_id for wave in schedule.waves for vehicle_id in wave} == {
            "a",
            "b",
            "c",
            "d",
        }
        for wave in schedule.waves:
            for index, left_id in enumerate(wave):
                for right_id in wave[index + 1 :]:
                    left = request_by_id[left_id]
                    right = request_by_id[right_id]
                    assert left.lane_id != right.lane_id
                    assert frozenset((left.movement_id, right.movement_id)) not in (
                        conflicts
                    )


def test_graph_schedule_uses_natural_eta_and_wave_priority() -> None:
    requests = (
        _request("old", "N_S", "n0", eta=11.0, request_time=0.0),
        _request("new", "E_S", "e0", eta=11.0, request_time=9.5),
    )
    action = JointCoordinationAction(
        simulation_time=10.0,
        intents=(_intent("old", 11.0, 0.2), _intent("new", 11.0, 0.9)),
        source="actor",
    )
    context = JointCoordinationContext(
        simulation_time=10.0,
        requests=requests,
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
    )

    schedules = generate_joint_graph_schedules(
        base_action=action,
        context=context,
        movements_conflict=lambda _left, _right: True,
    )
    fair = next(item for item in schedules if item.strategy == "graph_parallel_fair")
    by_id = {intent.vehicle_id: intent for intent in fair.action.intents}

    assert fair.waves[0] == ("old",)
    assert by_id["old"].priority > by_id["new"].priority
    assert by_id["old"].desired_arrival_time == 11.0
    assert by_id["new"].desired_arrival_time == 11.2


def test_graph_schedule_features_preserve_waves_and_commitment_contract() -> None:
    slots = [""] * 64
    slots[:3] = ["a", "b", "c"]

    node, context = encode_joint_graph_schedule_features(
        slot_vehicle_ids=slots,
        strategy="graph_parallel_fair",
        commitment_vehicle_ids=("a", "b", "c"),
        coordination_waves=(("a", "c"), ("b",)),
        commitment_seconds=2.0,
    )
    base_node, base_context = encode_joint_graph_schedule_features(
        slot_vehicle_ids=slots,
        strategy="actor_base",
    )

    np.testing.assert_allclose(node[0], (1.0, 1.0, 1.0, 2.0 / 12.0, 1.0))
    np.testing.assert_allclose(node[1], (1.0, 1.0, 0.0, 1.0 / 12.0, 0.0))
    np.testing.assert_allclose(node[2], node[0])
    assert context[0] == 1.0
    assert context[2] == 1.0
    assert context[10] == 0.2
    assert not np.any(base_node)
    assert not np.any(base_context)


def test_timing_schedule_features_preserve_commitment_without_new_dimensions() -> None:
    slots = ("a", "b") + (None,) * 62

    node, context = encode_joint_graph_schedule_features(
        slot_vehicle_ids=slots,
        strategy="actor_kinematic_eta",
        commitment_vehicle_ids=("a",),
        commitment_seconds=2.0,
    )

    assert node.shape == (64, 5)
    assert context.shape == (11,)
    np.testing.assert_allclose(node[0], [1.0, 1.0, 1.0, 1.0 / 12.0, 1.0])
    assert not np.any(node[1:])
    assert context[0] == 1.0
    assert not np.any(context[1:4])
    np.testing.assert_allclose(context[4:6], [1.0 / 12.0, 1.0 / 12.0])
