from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from src.control.joint_coordination import (
    JointCoordinationAction,
    JointCoordinationContext,
    VehiclePassageIntent,
)
from src.phase.icv_request import ICVRequest


JOINT_GRAPH_SCHEDULE_STRATEGIES = (
    "graph_parallel_throughput",
    "graph_parallel_fair",
    "graph_parallel_actor",
)


@dataclass(frozen=True)
class JointGraphSchedule:
    strategy: str
    action: JointCoordinationAction
    waves: tuple[tuple[str, ...], ...]
    affected_vehicle_ids: tuple[str, ...]


def generate_joint_graph_schedules(
    *,
    base_action: JointCoordinationAction,
    context: JointCoordinationContext,
    movements_conflict: Callable[[str, str], bool],
    requests_conflict: Callable[[ICVRequest, ICVRequest], bool] | None = None,
    maximum_vehicles: int = 12,
) -> tuple[JointGraphSchedule, ...]:
    """Build multi-ICV schedules whose waves are conflict-independent sets."""

    if maximum_vehicles <= 0:
        raise ValueError("Graph schedule vehicle limit must be positive.")
    request_by_id = {request.vehicle_id: request for request in context.requests}
    intent_by_id = {intent.vehicle_id: intent for intent in base_action.intents}
    eligible_ids = tuple(
        sorted(
            set(request_by_id) & set(intent_by_id),
            key=lambda vehicle_id: (
                request_by_id[vehicle_id].estimated_arrival_time,
                request_by_id[vehicle_id].request_time,
                vehicle_id,
            ),
        )[:maximum_vehicles]
    )
    if len(eligible_ids) < 2:
        return ()
    movement_pressure = Counter(
        request_by_id[vehicle_id].movement_id for vehicle_id in eligible_ids
    )
    result: list[JointGraphSchedule] = []
    for strategy in JOINT_GRAPH_SCHEDULE_STRATEGIES:
        weights = {
            vehicle_id: _schedule_weight(
                strategy=strategy,
                simulation_time=float(context.simulation_time),
                request=request_by_id[vehicle_id],
                intent=intent_by_id[vehicle_id],
                movement_pressure=movement_pressure[
                    request_by_id[vehicle_id].movement_id
                ],
            )
            for vehicle_id in eligible_ids
        }
        waves = _maximum_weight_independent_waves(
            eligible_ids,
            request_by_id=request_by_id,
            weights=weights,
            movements_conflict=movements_conflict,
            requests_conflict=requests_conflict,
        )
        wave_by_id = {
            vehicle_id: wave_index
            for wave_index, wave in enumerate(waves)
            for vehicle_id in wave
        }
        transformed: list[VehiclePassageIntent] = []
        for intent in base_action.intents:
            wave_index = wave_by_id.get(intent.vehicle_id)
            if wave_index is None:
                transformed.append(intent)
                continue
            request = request_by_id[intent.vehicle_id]
            target_speed_floor = (
                11.0 if strategy == "graph_parallel_throughput" else 10.0
            )
            transformed.append(
                VehiclePassageIntent(
                    vehicle_id=intent.vehicle_id,
                    priority=max(0.55, 1.0 - 0.12 * wave_index),
                    desired_arrival_time=max(
                        float(context.simulation_time),
                        float(request.estimated_arrival_time),
                    )
                    + 0.2 * wave_index,
                    target_crossing_speed=max(
                        target_speed_floor, intent.target_crossing_speed
                    ),
                    flexibility=1.0,
                )
            )
        action = JointCoordinationAction(
            simulation_time=base_action.simulation_time,
            intents=tuple(transformed),
            source=f"{base_action.source}/counterfactual_planner/{strategy}",
        )
        result.append(
            JointGraphSchedule(
                strategy=strategy,
                action=action,
                waves=waves,
                affected_vehicle_ids=tuple(
                    vehicle_id for wave in waves for vehicle_id in wave
                ),
            )
        )
    return tuple(result)


def _schedule_weight(
    *,
    strategy: str,
    simulation_time: float,
    request: ICVRequest,
    intent: VehiclePassageIntent,
    movement_pressure: int,
) -> float:
    eta_offset = max(
        0.0, float(request.estimated_arrival_time) - simulation_time
    )
    arrival_urgency = 1.0 / (0.5 + eta_offset)
    service_age = min(
        1.0,
        float(request.service_age_at(simulation_time)) / 30.0,
    )
    pressure = min(1.0, float(movement_pressure) / 4.0)
    if strategy == "graph_parallel_throughput":
        return 1.0 + 2.0 * arrival_urgency + 0.5 * pressure
    if strategy == "graph_parallel_fair":
        return 1.0 + 2.0 * service_age + arrival_urgency + 0.25 * pressure
    if strategy == "graph_parallel_actor":
        return 1.0 + 2.0 * intent.priority + arrival_urgency + 0.25 * pressure
    raise ValueError(f"Unknown graph schedule strategy: {strategy}")


def _maximum_weight_independent_waves(
    vehicle_ids: tuple[str, ...],
    *,
    request_by_id: dict[str, ICVRequest],
    weights: dict[str, float],
    movements_conflict: Callable[[str, str], bool],
    requests_conflict: Callable[[ICVRequest, ICVRequest], bool] | None,
) -> tuple[tuple[str, ...], ...]:
    remaining = tuple(vehicle_ids)
    waves: list[tuple[str, ...]] = []
    while remaining:
        wave = _maximum_weight_independent_set(
            remaining,
            request_by_id=request_by_id,
            weights=weights,
            movements_conflict=movements_conflict,
            requests_conflict=requests_conflict,
        )
        if not wave:
            raise RuntimeError("Graph scheduler failed to select an independent set.")
        waves.append(wave)
        selected = set(wave)
        remaining = tuple(value for value in remaining if value not in selected)
    return tuple(waves)


def _maximum_weight_independent_set(
    vehicle_ids: tuple[str, ...],
    *,
    request_by_id: dict[str, ICVRequest],
    weights: dict[str, float],
    movements_conflict: Callable[[str, str], bool],
    requests_conflict: Callable[[ICVRequest, ICVRequest], bool] | None,
) -> tuple[str, ...]:
    count = len(vehicle_ids)
    adjacency = [0] * count
    for left_index, left_id in enumerate(vehicle_ids):
        left = request_by_id[left_id]
        for right_index in range(left_index + 1, count):
            right_id = vehicle_ids[right_index]
            right = request_by_id[right_id]
            conflict = bool(
                left.lane_id == right.lane_id
                or (
                    requests_conflict(left, right)
                    if requests_conflict is not None
                    else movements_conflict(
                        left.movement_id,
                        right.movement_id,
                    )
                )
            )
            if conflict:
                adjacency[left_index] |= 1 << right_index
                adjacency[right_index] |= 1 << left_index
    best_mask = 0
    best_key: tuple[float, int, tuple[str, ...]] | None = None
    for mask in range(1, 1 << count):
        independent = True
        for index in range(count):
            if mask & (1 << index) and adjacency[index] & mask:
                independent = False
                break
        if not independent:
            continue
        selected_ids = tuple(
            vehicle_ids[index] for index in range(count) if mask & (1 << index)
        )
        key = (
            sum(weights[vehicle_id] for vehicle_id in selected_ids),
            len(selected_ids),
            tuple(reversed(sorted(selected_ids))),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_mask = mask
    return tuple(
        vehicle_ids[index] for index in range(count) if best_mask & (1 << index)
    )
