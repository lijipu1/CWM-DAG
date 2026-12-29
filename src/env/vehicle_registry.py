from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class MovementInfo:
    movement_id: str
    approach: str
    turn: str
    incoming_edge: str
    outgoing_edge: str
    route_edges: tuple[str, ...]
    internal_edges: tuple[str, ...]
    incoming_lanes: tuple[str, ...]
    target_incoming_lanes: tuple[str, ...]


@dataclass(frozen=True)
class VehicleInfo:
    vehicle_id: str
    vehicle_type: str
    movement_id: str
    approach: str
    turn: str
    route_edges: tuple[str, ...]
    depart: float
    depart_lane: str


class VehicleRegistry:
    def __init__(self, movement_map: dict[str, Any], route_path: Path):
        self.movements = _parse_movements(movement_map)
        self.vehicles = _parse_vehicles(Path(route_path), self.movements)
        self.incoming_edge_by_approach = {
            movement.approach: movement.incoming_edge
            for movement in self.movements.values()
        }
        self.outgoing_edge_by_movement = {
            movement_id: movement.outgoing_edge
            for movement_id, movement in self.movements.items()
        }

    def vehicle(self, vehicle_id: str) -> VehicleInfo | None:
        return self.vehicles.get(vehicle_id)

    def movement(self, movement_id: str) -> MovementInfo:
        return self.movements[movement_id]

    def vehicle_count(self) -> int:
        return len(self.vehicles)


def edge_id_from_lane(lane_id: str) -> str:
    if "_" not in lane_id:
        return lane_id
    return lane_id.rsplit("_", 1)[0]


def _parse_movements(movement_map: dict[str, Any]) -> dict[str, MovementInfo]:
    movements = {}
    for movement in movement_map["movements"]:
        movement_id = movement["movement"]
        internal_edges = []
        for connection in movement.get("connection_lanes", []):
            for edge in connection.get("path_edges", []):
                if isinstance(edge, str) and edge.startswith(":") and edge not in internal_edges:
                    internal_edges.append(edge)
        target_incoming_lanes = tuple(
            dict.fromkeys(
                str(connection["from_lane"])
                for connection in movement.get("connection_lanes", ())
                if connection.get("from_lane")
            )
        )
        incoming_lanes = tuple(
            str(value) for value in movement.get("incoming_lanes", ())
        )
        movements[movement_id] = MovementInfo(
            movement_id=movement_id,
            approach=movement["approach"],
            turn=movement["turn"],
            incoming_edge=movement["incoming_edge"],
            outgoing_edge=movement["outgoing_edge"],
            route_edges=tuple(movement["route_edges"]),
            internal_edges=tuple(internal_edges),
            incoming_lanes=incoming_lanes,
            target_incoming_lanes=target_incoming_lanes or incoming_lanes,
        )
    return movements


def _parse_vehicles(
    route_path: Path, movements: dict[str, MovementInfo]
) -> dict[str, VehicleInfo]:
    root = ET.parse(route_path).getroot()
    vehicles = {}
    for vehicle in root.findall("vehicle"):
        vehicle_id = vehicle.get("id", "")
        movement_id = _vehicle_param(vehicle, "movement_id") or _movement_from_id(vehicle_id)
        if movement_id not in movements:
            raise ValueError(f"Vehicle {vehicle_id} has unknown movement_id {movement_id}.")
        movement = movements[movement_id]
        vehicles[vehicle_id] = VehicleInfo(
            vehicle_id=vehicle_id,
            vehicle_type=vehicle.get("type", ""),
            movement_id=movement_id,
            approach=movement.approach,
            turn=movement.turn,
            route_edges=movement.route_edges,
            depart=float(vehicle.get("depart", "0")),
            depart_lane=vehicle.get("departLane", ""),
        )
    return vehicles


def _vehicle_param(vehicle: ET.Element, key: str) -> str | None:
    for param in vehicle.findall("param"):
        if param.get("key") == key:
            return param.get("value")
    return None


def _movement_from_id(vehicle_id: str) -> str:
    parts = vehicle_id.rsplit("_", 2)
    if len(parts) >= 2:
        return f"{parts[-2]}_{parts[-1]}"
    return vehicle_id
