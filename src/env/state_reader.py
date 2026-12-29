from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.env.vehicle_registry import VehicleRegistry, edge_id_from_lane


@dataclass(frozen=True)
class VehicleState:
    simulation_time: float
    vehicle_id: str
    vehicle_type: str
    movement_id: str
    approach: str
    turn: str
    edge_id: str
    lane_id: str
    lane_position: float
    x: float
    y: float
    speed: float
    acceleration: float
    waiting_time: float
    time_loss: float
    inside_target_junction: bool
    distance_to_stop_line: float | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "simulation_time": self.simulation_time,
            "vehicle_id": self.vehicle_id,
            "vehicle_type": self.vehicle_type,
            "movement_id": self.movement_id,
            "approach": self.approach,
            "turn": self.turn,
            "edge_id": self.edge_id,
            "lane_id": self.lane_id,
            "lane_position": self.lane_position,
            "x": self.x,
            "y": self.y,
            "speed": self.speed,
            "acceleration": self.acceleration,
            "waiting_time": self.waiting_time,
            "time_loss": self.time_loss,
            "inside_target_junction": self.inside_target_junction,
            "distance_to_stop_line": self.distance_to_stop_line,
        }


def read_libsumo_vehicle_states(
    libsumo: Any,
    registry: VehicleRegistry,
    target_junction_id: str,
) -> list[VehicleState]:
    simulation_time = float(libsumo.simulation.getTime())
    states = []
    for vehicle_id in libsumo.vehicle.getIDList():
        info = registry.vehicle(vehicle_id)
        if info is None:
            continue
        lane_id = libsumo.vehicle.getLaneID(vehicle_id)
        edge_id = libsumo.vehicle.getRoadID(vehicle_id) or edge_id_from_lane(lane_id)
        x, y = libsumo.vehicle.getPosition(vehicle_id)
        movement = registry.movement(info.movement_id)
        states.append(
            VehicleState(
                simulation_time=simulation_time,
                vehicle_id=vehicle_id,
                vehicle_type=libsumo.vehicle.getTypeID(vehicle_id),
                movement_id=info.movement_id,
                approach=info.approach,
                turn=info.turn,
                edge_id=edge_id,
                lane_id=lane_id,
                lane_position=float(libsumo.vehicle.getLanePosition(vehicle_id)),
                x=float(x),
                y=float(y),
                speed=float(libsumo.vehicle.getSpeed(vehicle_id)),
                acceleration=float(libsumo.vehicle.getAcceleration(vehicle_id)),
                waiting_time=float(libsumo.vehicle.getWaitingTime(vehicle_id)),
                time_loss=float(libsumo.vehicle.getTimeLoss(vehicle_id)),
                inside_target_junction=edge_id.startswith(f":{target_junction_id}_"),
                distance_to_stop_line=_driving_distance_to_stop_line(
                    libsumo,
                    vehicle_id,
                    movement.incoming_edge,
                    movement.target_incoming_lanes,
                ),
            )
        )
    return states


def _driving_distance_to_stop_line(
    libsumo: Any,
    vehicle_id: str,
    incoming_edge: str,
    target_incoming_lanes: tuple[str, ...],
) -> float | None:
    if not target_incoming_lanes:
        return None
    try:
        current_edge = str(libsumo.vehicle.getRoadID(vehicle_id))
        current_lane = str(libsumo.vehicle.getLaneID(vehicle_id))
        # Keep the approach distance continuous while SUMO performs a legal
        # lane change near the stop line. The stop line terminates every lane
        # on this incoming edge; restricting this direct measurement to the
        # movement's final connection lane temporarily made a still-visible
        # vehicle disappear when getDrivingDistance() returned -1 mid-change.
        if current_edge == incoming_edge:
            lane_length = float(libsumo.lane.getLength(current_lane))
            lane_position = float(libsumo.vehicle.getLanePosition(vehicle_id))
            return max(0.0, lane_length - lane_position)

        current_lane_index = _lane_index(current_lane)
        target_lane = min(
            target_incoming_lanes,
            key=lambda lane_id: abs(_lane_index(lane_id) - current_lane_index),
        )
        stop_position = float(libsumo.lane.getLength(target_lane))
        distance = float(
            libsumo.vehicle.getDrivingDistance(
                vehicle_id,
                incoming_edge,
                max(0.0, stop_position - 0.01),
                _lane_index(target_lane),
            )
        )
    except Exception:
        return None
    return max(0.0, distance) if distance >= -1e-6 else None


def _lane_index(lane_id: str) -> int:
    try:
        return int(lane_id.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0
