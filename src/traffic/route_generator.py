from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from math import gamma
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from src.network.metadata import write_json
from src.traffic.config import MOVEMENT_IDS, TrafficConfig


@dataclass(frozen=True)
class GeneratedVehicle:
    vehicle_id: str
    vehicle_type: str
    movement_id: str
    depart: float
    route_edges: tuple[str, ...]
    depart_lane: str
    depart_speed: str = "max"
    depart_pos: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_type": self.vehicle_type,
            "movement_id": self.movement_id,
            "depart": round(self.depart, 3),
            "route_edges": list(self.route_edges),
            "depart_lane": self.depart_lane,
            "depart_speed": self.depart_speed,
            "depart_pos": self.depart_pos,
        }


@dataclass(frozen=True)
class MovementRoutePlan:
    movement_id: str
    route_edges: tuple[str, ...]
    depart_position: float | None
    distance_to_stop_line_at_departure: float | None


def generate_routes(config: TrafficConfig) -> dict[str, Any]:
    movement_map = _load_verified_movement_map(config)
    route_plans = build_movement_route_plans(config, movement_map)
    rng = np.random.default_rng(config.route_generation_seed)
    depart_times = generate_weibull_depart_times(
        rng=rng,
        vehicles_per_hour=config.target_vehicles_per_hour,
        weibull_shape=config.weibull_shape,
        horizon_seconds=config.demand_seconds,
    )
    generation = config.raw.get("route_generation", {})
    if isinstance(generation, dict) and "departure_platoon_size" in generation:
        depart_times = group_depart_times_into_platoons(
            depart_times,
            platoon_size=int(generation["departure_platoon_size"]),
            intra_platoon_headway=float(
                generation.get("intra_platoon_headway_seconds", 0.0)
            ),
            horizon_seconds=config.demand_seconds,
        )
    vehicle_limit = (
        int(generation["maximum_vehicle_count"])
        if isinstance(generation, dict) and "maximum_vehicle_count" in generation
        else None
    )
    if vehicle_limit is not None:
        if vehicle_limit <= 0:
            raise ValueError("route_generation.maximum_vehicle_count must be positive")
        depart_times = depart_times[:vehicle_limit]
    movement_cycle = generation.get("movement_cycle") if isinstance(generation, dict) else None
    if movement_cycle is not None:
        cycle = tuple(str(movement) for movement in movement_cycle)
        if not cycle or any(movement not in MOVEMENT_IDS for movement in cycle):
            raise ValueError("route_generation.movement_cycle must contain valid movements")
        movement_ids = np.asarray(
            [cycle[index % len(cycle)] for index in range(len(depart_times))]
        )
    else:
        movement_ids = rng.choice(
            MOVEMENT_IDS,
            size=len(depart_times),
            p=[config.movement_probabilities[movement] for movement in MOVEMENT_IDS],
        )
    vehicle_types = assign_vehicle_types(
        rng=rng,
        total_generated=len(depart_times),
        penetration=config.icv_penetration,
        mode=config.penetration_assignment,
    )
    movements = {movement["movement"]: movement for movement in movement_map["movements"]}
    movement_seen_counts: Counter[str] = Counter()
    vehicles = []
    departure_offsets = (
        generation.get("departure_offset_by_movement", {})
        if isinstance(generation, dict)
        else {}
    )
    if not isinstance(departure_offsets, dict) or any(
        movement not in MOVEMENT_IDS or float(offset) < 0.0
        for movement, offset in departure_offsets.items()
    ):
        raise ValueError(
            "route_generation.departure_offset_by_movement must map valid movements to non-negative seconds"
        )
    for index, (depart, movement_id, vehicle_type) in enumerate(
        zip(depart_times, movement_ids, vehicle_types, strict=True)
    ):
        movement = movements[str(movement_id)]
        route_plan = route_plans[str(movement_id)]
        from_lanes = _allowed_from_lanes(movement)
        selected_lane = from_lanes[movement_seen_counts[str(movement_id)] % len(from_lanes)]
        movement_seen_counts[str(movement_id)] += 1
        vehicles.append(
            GeneratedVehicle(
                vehicle_id=f"veh_{index:05d}_{movement_id}",
                vehicle_type=str(vehicle_type),
                movement_id=str(movement_id),
                depart=float(depart) + float(departure_offsets.get(str(movement_id), 0.0)),
                route_edges=route_plan.route_edges,
                depart_lane=(
                    "best"
                    if route_plan.distance_to_stop_line_at_departure is not None
                    else _lane_index(selected_lane)
                ),
                depart_speed=_depart_speed(config, str(vehicle_type)),
                depart_pos=(
                    _format_time(route_plan.depart_position)
                    if route_plan.depart_position is not None
                    else _depart_pos(config, str(vehicle_type))
                ),
            )
        )
    vehicles.sort(key=lambda vehicle: (vehicle.depart, vehicle.vehicle_id))

    route_path = config.path("route_file")
    summary_path = config.path("generation_summary")
    write_route_file(
        route_path,
        config,
        movement_map,
        vehicles,
        route_edges_by_movement={
            movement_id: plan.route_edges for movement_id, plan in route_plans.items()
        },
    )
    summary = build_generation_summary(
        config, movement_map, vehicles, route_path, route_plans=route_plans
    )
    write_json(summary_path, summary)
    return summary


def generate_weibull_depart_times(
    *,
    rng: np.random.Generator,
    vehicles_per_hour: float,
    weibull_shape: float,
    horizon_seconds: float,
) -> list[float]:
    mean_interval = 3600.0 / vehicles_per_hour
    scale = mean_interval / gamma(1.0 + 1.0 / weibull_shape)
    depart = 0.0
    depart_times: list[float] = []
    while True:
        interval = float(rng.weibull(weibull_shape) * scale)
        if interval <= 0:
            continue
        depart += interval
        if depart >= horizon_seconds:
            break
        depart_times.append(round(depart, 3))
    return depart_times


def group_depart_times_into_platoons(
    depart_times: list[float],
    *,
    platoon_size: int,
    intra_platoon_headway: float,
    horizon_seconds: float,
) -> list[float]:
    if platoon_size <= 0:
        raise ValueError("departure_platoon_size must be positive")
    if intra_platoon_headway < 0.0:
        raise ValueError("intra_platoon_headway_seconds must be non-negative")
    grouped: list[float] = []
    for start in range(0, len(depart_times), platoon_size):
        base = float(depart_times[start])
        count = min(platoon_size, len(depart_times) - start)
        grouped.extend(
            round(base + offset * intra_platoon_headway, 3)
            for offset in range(count)
            if base + offset * intra_platoon_headway < horizon_seconds
        )
    return sorted(grouped)


def assign_vehicle_types(
    *,
    rng: np.random.Generator,
    total_generated: int,
    penetration: float,
    mode: str,
) -> np.ndarray:
    if mode == "exact":
        n_icv = int(round(total_generated * penetration))
        vehicle_types = np.array(["ICV"] * n_icv + ["HDV"] * (total_generated - n_icv))
        rng.shuffle(vehicle_types)
        return vehicle_types
    if mode == "bernoulli":
        return np.where(rng.random(total_generated) < penetration, "ICV", "HDV")
    raise ValueError(f"Unsupported penetration assignment mode: {mode}")


def write_route_file(
    path: Path,
    config: TrafficConfig,
    movement_map: dict[str, Any],
    vehicles: list[GeneratedVehicle],
    route_edges_by_movement: dict[str, tuple[str, ...]] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("routes")
    for type_id in ("ICV", "HDV"):
        attrs = {"id": type_id}
        attrs.update({key: _format_attr(value) for key, value in config.vehicle_types[type_id].items()})
        ET.SubElement(root, "vType", attrs)

    for movement in movement_map["movements"]:
        movement_id = str(movement["movement"])
        route_edges = (
            route_edges_by_movement.get(movement_id, tuple(movement["route_edges"]))
            if route_edges_by_movement is not None
            else tuple(movement["route_edges"])
        )
        ET.SubElement(
            root,
            "route",
            {
                "id": f"route_{movement_id}",
                "edges": " ".join(route_edges),
            },
        )

    for vehicle in vehicles:
        vehicle_attrs = {
            "id": vehicle.vehicle_id,
            "type": vehicle.vehicle_type,
            "route": f"route_{vehicle.movement_id}",
            "depart": _format_time(vehicle.depart),
            "departLane": vehicle.depart_lane,
            "departSpeed": vehicle.depart_speed,
        }
        if vehicle.depart_pos is not None:
            vehicle_attrs["departPos"] = vehicle.depart_pos
        element = ET.SubElement(root, "vehicle", vehicle_attrs)
        ET.SubElement(element, "param", {"key": "movement_id", "value": vehicle.movement_id})
        ET.SubElement(element, "param", {"key": "approach", "value": vehicle.movement_id[0]})
        ET.SubElement(element, "param", {"key": "turn", "value": vehicle.movement_id[2]})

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def build_generation_summary(
    config: TrafficConfig,
    movement_map: dict[str, Any],
    vehicles: list[GeneratedVehicle],
    route_path: Path,
    route_plans: dict[str, MovementRoutePlan] | None = None,
) -> dict[str, Any]:
    movement_counts = Counter(vehicle.movement_id for vehicle in vehicles)
    type_counts = Counter(vehicle.vehicle_type for vehicle in vehicles)
    vehicle_count = len(vehicles)
    return {
        "junction_id": config.junction_id,
        "sumo_junction_id": movement_map["sumo_junction_id"],
        "seed": config.seed,
        "route_generation_seed": config.route_generation_seed,
        "traffic_level": config.traffic_level,
        "target_vehicles_per_hour": config.target_vehicles_per_hour,
        "weibull_shape": config.weibull_shape,
        "target_icv_penetration": config.icv_penetration,
        "icv_penetration_target": config.icv_penetration,
        "penetration_assignment": config.penetration_assignment,
        "vehicle_count": vehicle_count,
        "icv_count": type_counts.get("ICV", 0),
        "hdv_count": type_counts.get("HDV", 0),
        "actual_icv_penetration": (
            type_counts.get("ICV", 0) / vehicle_count if vehicle_count else 0.0
        ),
        "demand_seconds": config.demand_seconds,
        "end_seconds": config.end_seconds,
        "route_file": str(Path(route_path)),
        "movement_counts": {movement: movement_counts.get(movement, 0) for movement in MOVEMENT_IDS},
        "movement_probabilities": config.movement_probabilities,
        "vehicles": [vehicle.to_dict() for vehicle in vehicles],
        "depart_lane_policy": "round_robin_over_verified_connection_lanes",
        "depart_speed_policy": config.raw.get("route_generation", {}).get("depart_speed_by_type", "max"),
        "depart_position_policy": config.raw.get("route_generation", {}).get("depart_position_by_type", "default"),
        "departure_process": {
            "kind": (
                "weibull_platoons"
                if config.raw.get("route_generation", {}).get("departure_platoon_size")
                else "weibull_individual"
            ),
            "platoon_size": config.raw.get("route_generation", {}).get(
                "departure_platoon_size", 1
            ),
            "intra_platoon_headway_seconds": config.raw.get(
                "route_generation", {}
            ).get("intra_platoon_headway_seconds", None),
            "movement_cycle": config.raw.get("route_generation", {}).get(
                "movement_cycle", None
            ),
            "departure_offset_by_movement": config.raw.get(
                "route_generation", {}
            ).get("departure_offset_by_movement", {}),
        },
        "upstream_route_extension": {
            movement_id: {
                "route_edges": list(plan.route_edges),
                "depart_position": plan.depart_position,
                "distance_to_stop_line_at_departure": plan.distance_to_stop_line_at_departure,
            }
            for movement_id, plan in sorted((route_plans or {}).items())
        },
    }


def build_movement_route_plans(
    config: TrafficConfig, movement_map: dict[str, Any]
) -> dict[str, MovementRoutePlan]:
    generation = config.raw.get("route_generation", {})
    enabled = bool(
        isinstance(generation, dict) and generation.get("extend_routes_upstream", False)
    )
    if not enabled:
        return {
            str(movement["movement"]): MovementRoutePlan(
                str(movement["movement"]),
                tuple(str(edge) for edge in movement["route_edges"]),
                None,
                None,
            )
            for movement in movement_map["movements"]
        }
    spawn_distance = float(generation.get("spawn_distance_to_stop_line", 65.0))
    if spawn_distance <= 0.0:
        raise ValueError("route_generation.spawn_distance_to_stop_line must be positive")
    minimum_depart_position = float(
        generation.get("minimum_depart_position_m", 10.0)
    )
    if minimum_depart_position < 5.0:
        raise ValueError(
            "route_generation.minimum_depart_position_m must leave at least one vehicle length"
        )
    edge_lengths, predecessors, connector_lengths = _road_graph(
        config.path("net_file")
    )
    plans: dict[str, MovementRoutePlan] = {}
    for movement in movement_map["movements"]:
        movement_id = str(movement["movement"])
        incoming_edge = str(movement["incoming_edge"])
        upstream_path, total_distance = _shortest_upstream_path(
            incoming_edge,
            required_distance=spawn_distance + minimum_depart_position,
            edge_lengths=edge_lengths,
            predecessors=predecessors,
            connector_lengths=connector_lengths,
            minimum_start_edge_length=minimum_depart_position,
        )
        base_route = tuple(str(edge) for edge in movement["route_edges"])
        route_edges = (*upstream_path[:-1], *base_route)
        plans[movement_id] = MovementRoutePlan(
            movement_id=movement_id,
            route_edges=route_edges,
            depart_position=minimum_depart_position,
            distance_to_stop_line_at_departure=spawn_distance,
        )
    return plans


def _road_graph(
    net_file: Path,
) -> tuple[
    dict[str, float],
    dict[str, tuple[str, ...]],
    dict[tuple[str, str], float],
]:
    root = ET.parse(net_file).getroot()
    edge_lengths: dict[str, float] = {}
    lane_lengths: dict[str, float] = {}
    for edge in root.findall("edge"):
        edge_id = edge.get("id", "")
        for lane in edge.findall("lane"):
            lane_id = lane.get("id", "")
            if lane_id:
                lane_lengths[lane_id] = float(lane.get("length", "0"))
        if not edge_id or edge_id.startswith(":") or edge.get("function") == "internal":
            continue
        lengths = [float(lane.get("length", "0")) for lane in edge.findall("lane")]
        if lengths:
            edge_lengths[edge_id] = max(lengths)
    predecessor_sets: dict[str, set[str]] = {}
    connector_candidates: dict[tuple[str, str], list[float]] = {}
    for connection in root.findall("connection"):
        source = connection.get("from", "")
        target = connection.get("to", "")
        if source in edge_lengths and target in edge_lengths and source != target:
            predecessor_sets.setdefault(target, set()).add(source)
            connector_candidates.setdefault((source, target), []).append(
                lane_lengths.get(connection.get("via", ""), 0.0)
            )
    return (
        edge_lengths,
        {
            target: tuple(sorted(sources))
            for target, sources in predecessor_sets.items()
        },
        {
            edge_pair: min(lengths)
            for edge_pair, lengths in connector_candidates.items()
        },
    )


def _shortest_upstream_path(
    incoming_edge: str,
    *,
    required_distance: float,
    edge_lengths: dict[str, float],
    predecessors: dict[str, tuple[str, ...]],
    connector_lengths: dict[tuple[str, str], float],
    minimum_start_edge_length: float = 0.0,
) -> tuple[tuple[str, ...], float]:
    if incoming_edge not in edge_lengths:
        raise ValueError(f"Incoming edge {incoming_edge!r} has no network length")
    frontier = [((incoming_edge,), edge_lengths[incoming_edge])]
    candidates: list[tuple[tuple[str, ...], float]] = []
    while frontier:
        path, distance = frontier.pop(0)
        if (
            distance + 1e-9 >= required_distance
            and edge_lengths[path[0]] + 1e-9 >= minimum_start_edge_length
        ):
            candidates.append((path, distance))
            continue
        for predecessor in predecessors.get(path[0], ()):
            if predecessor in path:
                continue
            frontier.append(
                (
                    (predecessor, *path),
                    distance
                    + edge_lengths[predecessor]
                    + connector_lengths.get((predecessor, path[0]), 0.0),
                )
            )
        if len(frontier) > 2048:
            raise RuntimeError("Upstream route search exceeded its bounded frontier")
    if not candidates:
        raise ValueError(
            f"No connected upstream route reaches {required_distance:.1f} m for {incoming_edge}"
        )
    return min(candidates, key=lambda item: (item[1], len(item[0]), item[0]))


def _load_verified_movement_map(config: TrafficConfig) -> dict[str, Any]:
    path = config.path("movement_map")
    movement_map = json.loads(path.read_text(encoding="utf-8"))
    if movement_map.get("sumo_junction_id") != config.junction_id:
        raise ValueError(
            f"movement_map SUMO junction is {movement_map.get('sumo_junction_id')}, "
            f"expected {config.junction_id}."
        )
    movements = {movement["movement"]: movement for movement in movement_map.get("movements", [])}
    missing = set(MOVEMENT_IDS) - set(movements)
    if missing:
        raise ValueError(f"movement_map is missing movement(s): {sorted(missing)}")
    for movement_id in MOVEMENT_IDS:
        movement = movements[movement_id]
        if not movement.get("connectivity_verified"):
            raise ValueError(f"Movement {movement_id} is not SUMO-verified.")
        if not movement.get("route_edges") or len(movement["route_edges"]) < 2:
            raise ValueError(f"Movement {movement_id} has invalid route_edges.")
        if not movement.get("connection_lanes"):
            raise ValueError(f"Movement {movement_id} has no lane connection.")
    return movement_map


def _lane_index(lane_id: str | None) -> str:
    if not lane_id or "_" not in lane_id:
        return "best"
    return lane_id.rsplit("_", 1)[1]


def _allowed_from_lanes(movement: dict[str, Any]) -> list[str]:
    lanes: list[str] = []
    for connection in movement.get("connection_lanes", []):
        lane = connection.get("from_lane")
        if isinstance(lane, str) and lane and lane not in lanes:
            lanes.append(lane)
    if not lanes:
        raise ValueError(f"Movement {movement.get('movement')} has no verified from_lane.")
    return lanes


def _format_time(value: float) -> str:
    return f"{value:.3f}"


def _format_attr(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _depart_speed(config: TrafficConfig, vehicle_type: str) -> str:
    generation = config.raw.get("route_generation", {})
    if not isinstance(generation, dict):
        return "max"
    speeds = generation.get("depart_speed_by_type", {})
    if not isinstance(speeds, dict):
        return "max"
    return str(speeds.get(vehicle_type, "max"))


def _depart_pos(config: TrafficConfig, vehicle_type: str) -> str | None:
    generation = config.raw.get("route_generation", {})
    if not isinstance(generation, dict):
        return None
    positions = generation.get("depart_position_by_type", {})
    if not isinstance(positions, dict) or vehicle_type not in positions:
        return None
    return str(positions[vehicle_type])
