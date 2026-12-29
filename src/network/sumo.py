from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

from .opendrive import OpenDriveSummary


TURN_CODES = {
    "l": "left",
    "L": "left",
    "left": "left",
    "s": "straight",
    "S": "straight",
    "straight": "straight",
    "r": "right",
    "R": "right",
    "right": "right",
}

APPROACH_ORDER = ("E", "S", "W", "N")
TURN_ORDER = ("L", "S", "R")
APPROACH_TO_WORD = {"E": "east", "S": "south", "W": "west", "N": "north"}
WORD_TO_APPROACH = {value: key for key, value in APPROACH_TO_WORD.items()}
TURN_TO_WORD = {"L": "left", "S": "straight", "R": "right"}
AUTO_TURN_ORDER = {"Left": 0, "Straight": 1, "Right": 2, "UTurn": 3, "Unknown": 4}
DESTINATION_BY_MOVEMENT = {
    ("N", "L"): "E",
    ("N", "S"): "S",
    ("N", "R"): "W",
    ("E", "L"): "S",
    ("E", "S"): "W",
    ("E", "R"): "N",
    ("S", "L"): "W",
    ("S", "S"): "N",
    ("S", "R"): "E",
    ("W", "L"): "N",
    ("W", "S"): "E",
    ("W", "R"): "S",
}

RIGHT_TURN_MOVEMENTS = ("E_R", "S_R", "W_R", "N_R")


@dataclass(frozen=True)
class SumoLane:
    lane_id: str
    index: int | None
    speed: float | None
    length: float | None
    shape: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class SumoEdge:
    edge_id: str
    from_node: str | None
    to_node: str | None
    function: str
    lanes: tuple[SumoLane, ...]

    @property
    def lane_ids(self) -> tuple[str, ...]:
        return tuple(lane.lane_id for lane in self.lanes)


@dataclass(frozen=True)
class SumoConnection:
    from_edge: str
    to_edge: str
    from_lane: str | None
    to_lane: str | None
    via: str | None
    direction: str | None
    state: str | None
    traffic_light: str | None
    link_index: int | None

    @property
    def normalized_turn(self) -> str | None:
        if self.direction is None:
            return None
        return TURN_CODES.get(self.direction)

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.from_edge,
            "to": self.to_edge,
            "from_lane": self.from_lane,
            "to_lane": self.to_lane,
            "via": self.via,
            "dir": self.direction,
            "turn": self.normalized_turn,
            "state": self.state,
            "tl": self.traffic_light,
            "link_index": self.link_index,
        }


@dataclass(frozen=True)
class SumoJunction:
    junction_id: str
    junction_type: str
    coord: tuple[float, float]
    shape: tuple[tuple[float, float], ...]
    incoming_edges: tuple[str, ...]
    outgoing_edges: tuple[str, ...]
    internal_lanes: tuple[str, ...]

    @property
    def x(self) -> float:
        return self.coord[0]

    @property
    def y(self) -> float:
        return self.coord[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.junction_id,
            "type": self.junction_type,
            "coord": {"x": self.x, "y": self.y},
            "shape": [{"x": x, "y": y} for x, y in self.shape],
            "incoming_edges": list(self.incoming_edges),
            "outgoing_edges": list(self.outgoing_edges),
            "internal_lanes": list(self.internal_lanes),
        }


@dataclass(frozen=True)
class SumoNet:
    path: Path
    junctions: dict[str, SumoJunction]
    edges: dict[str, SumoEdge]
    connections: tuple[SumoConnection, ...]
    traffic_light_count: int
    sumolib_path: Path | None
    junction_foe_link_pairs: dict[str, tuple[tuple[int, int], ...]]
    junction_priority_link_relations: dict[str, tuple[tuple[int, int], ...]]

    @property
    def lane_count(self) -> int:
        return sum(len(edge.lanes) for edge in self.edges.values())

    @property
    def traffic_light_junctions(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                junction_id
                for junction_id, junction in self.junctions.items()
                if junction.junction_type == "traffic_light"
            )
        )

    @property
    def traffic_light_connection_count(self) -> int:
        return sum(1 for connection in self.connections if connection.traffic_light)

    @property
    def has_traffic_lights(self) -> bool:
        return bool(
            self.traffic_light_count
            or self.traffic_light_junctions
            or self.traffic_light_connection_count
        )

    def statistics(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "parser": "sumolib.net.readNet",
            "sumolib_path": str(self.sumolib_path) if self.sumolib_path else None,
            "junction_count": len(self.junctions),
            "edge_count": len(self.edges),
            "lane_count": self.lane_count,
            "connection_count": len(self.connections),
            "traffic_light_count": self.traffic_light_count,
            "traffic_light_junctions": list(self.traffic_light_junctions),
            "traffic_light_connection_count": self.traffic_light_connection_count,
            "has_traffic_lights": self.has_traffic_lights,
        }


def parse_sumo_net(path: Path) -> SumoNet:
    path = Path(path)
    sumolib, sumolib_path = _import_sumolib()
    net = sumolib.net.readNet(
        str(path),
        withInternal=True,
        withConnections=True,
        withFoes=True,
    )

    edges: dict[str, SumoEdge] = {}
    for edge in net.getEdges():
        lanes = tuple(_sumolib_lane_to_dataclass(lane) for lane in edge.getLanes())
        edges[edge.getID()] = SumoEdge(
            edge_id=edge.getID(),
            from_node=edge.getFromNode().getID() if edge.getFromNode() else None,
            to_node=edge.getToNode().getID() if edge.getToNode() else None,
            function=edge.getFunction() or "",
            lanes=lanes,
        )

    junctions: dict[str, SumoJunction] = {}
    for node in net.getNodes():
        incoming_edges = tuple(
            sorted(edge.getID() for edge in node.getIncoming() if edge.getFunction() != "internal")
        )
        outgoing_edges = tuple(
            sorted(edge.getID() for edge in node.getOutgoing() if edge.getFunction() != "internal")
        )
        junctions[node.getID()] = SumoJunction(
            junction_id=node.getID(),
            junction_type=node.getType() or "",
            coord=tuple(float(value) for value in node.getCoord()),
            shape=tuple((float(x), float(y)) for x, y in node.getShape()),
            incoming_edges=incoming_edges,
            outgoing_edges=outgoing_edges,
            internal_lanes=tuple(node.getInternal()),
        )

    raw_nodes = tuple(net.getNodes())
    connections = tuple(
        _sumolib_connection_to_dataclass(
            connection,
            link_index=_sumolib_link_index(node, connection),
        )
        for node in raw_nodes
        for connection in node.getConnections()
    )
    foe_link_pairs: dict[str, tuple[tuple[int, int], ...]] = {}
    priority_link_relations: dict[str, tuple[tuple[int, int], ...]] = {}
    for node in raw_nodes:
        foes, priorities = _sumolib_node_priority_relations(node)
        foe_link_pairs[str(node.getID())] = foes
        priority_link_relations[str(node.getID())] = priorities

    return SumoNet(
        path=path,
        junctions=junctions,
        edges=edges,
        connections=connections,
        traffic_light_count=len(getattr(net, "_id2tls", {})),
        sumolib_path=sumolib_path,
        junction_foe_link_pairs=foe_link_pairs,
        junction_priority_link_relations=priority_link_relations,
    )


def find_sumo_junction_for_opendrive(
    net: SumoNet, opendrive: OpenDriveSummary, opendrive_junction_id: str
) -> str | None:
    if opendrive_junction_id in net.junctions:
        return opendrive_junction_id

    colon_prefix = f":{opendrive_junction_id}_"
    for junction in net.junctions.values():
        if any(lane.startswith(colon_prefix) for lane in junction.internal_lanes):
            return junction.junction_id

    target = opendrive.junctions.get(opendrive_junction_id)
    if target is None:
        return None
    incoming_roads = set(target.incoming_roads)
    best_id: str | None = None
    best_overlap = 0
    for junction in net.junctions.values():
        overlap = len(incoming_roads.intersection(junction.incoming_edges))
        if overlap > best_overlap:
            best_overlap = overlap
            best_id = junction.junction_id
    return best_id if best_overlap > 0 else None


def target_junction_details(net: SumoNet, junction_id: str) -> dict[str, Any]:
    junction = net.junctions[junction_id]
    incoming_edges = list(junction.incoming_edges)
    outgoing_edges = list(junction.outgoing_edges)
    internal_edges = _internal_edges_for_junction(net, junction_id)
    internal_lanes = _lanes_for_edges(net, internal_edges)
    incoming_lanes = _lanes_for_edges(net, incoming_edges)
    outgoing_lanes = _lanes_for_edges(net, outgoing_edges)
    lane_connections = [
        connection.to_dict()
        for connection in _target_lane_connections(net, junction_id)
    ]
    return {
        "sumo_junction_id": junction_id,
        "type": junction.junction_type,
        "coord": {"x": junction.x, "y": junction.y},
        "shape": [{"x": x, "y": y} for x, y in junction.shape],
        "incoming_edges": incoming_edges,
        "outgoing_edges": outgoing_edges,
        "internal_edges": internal_edges,
        "internal_lanes": internal_lanes,
        "junction_internal_lanes": list(junction.internal_lanes),
        "incoming_lanes": incoming_lanes,
        "outgoing_lanes": outgoing_lanes,
        "lane_connections": lane_connections,
        "counts": {
            "incoming_edges": len(incoming_edges),
            "outgoing_edges": len(outgoing_edges),
            "internal_edges": len(internal_edges),
            "internal_lanes": len(internal_lanes),
            "junction_internal_lanes": len(junction.internal_lanes),
            "incoming_lanes": len(incoming_lanes),
            "outgoing_lanes": len(outgoing_lanes),
            "lane_connections": len(lane_connections),
        },
    }


def build_sumo_movement_map(net: SumoNet, junction_id: str) -> dict[str, Any]:
    junction = net.junctions[junction_id]
    incoming_by_approach = _incoming_edges_by_approach(net, junction)
    outgoing_by_destination = _outgoing_edges_by_destination(net, junction)
    movements: list[dict[str, Any]] = []
    for approach in APPROACH_ORDER:
        for turn in TURN_ORDER:
            incoming_edge = _single_or_none(incoming_by_approach.get(approach, []))
            destination = DESTINATION_BY_MOVEMENT[(approach, turn)]
            outgoing_edge = _single_or_none(outgoing_by_destination.get(destination, []))
            lane_connections = [
                connection
                for connection in _target_lane_connections(net, junction_id)
                if connection.from_edge == incoming_edge and connection.to_edge == outgoing_edge
            ]
            route_edges = [incoming_edge, outgoing_edge] if lane_connections else []
            movements.append(
                {
                    "movement": f"{approach}_{turn}",
                    "approach": approach,
                    "approach_name": APPROACH_TO_WORD[approach],
                    "turn": turn,
                    "turn_name": TURN_TO_WORD[turn],
                    "incoming_edge": incoming_edge,
                    "outgoing_edge": outgoing_edge,
                    "incoming_lanes": _lanes_for_edge(net, incoming_edge),
                    "outgoing_lanes": _lanes_for_edge(net, outgoing_edge),
                    "connection_lanes": [
                        {
                            "from_lane": connection.from_lane,
                            "to_lane": connection.to_lane,
                            "via": connection.via,
                            "internal_lanes": _connection_internal_lanes(
                                net, connection
                            ),
                            "path_edges": _connection_path_edges(net, connection),
                            "dir": connection.direction,
                            "state": connection.state,
                            "link_index": connection.link_index,
                        }
                        for connection in lane_connections
                    ],
                    "internal_lanes": _movement_internal_lanes(
                        net, lane_connections
                    ),
                    "route_edges": route_edges,
                    "connection_path_edges": _first_connection_path_edges(
                        net, lane_connections
                    ),
                    "connectivity_verified": bool(
                        incoming_edge
                        and outgoing_edge
                        and lane_connections
                        and route_edges == [incoming_edge, outgoing_edge]
                    ),
                }
            )

    return {
        "source": str(net.path),
        "source_type": "sumo_net_xml_actual_connections",
        "sumo_junction_id": junction_id,
        "movements": movements,
        "connected_count": sum(1 for movement in movements if movement["connectivity_verified"]),
        "total_count": len(movements),
        "all_connected": all(movement["connectivity_verified"] for movement in movements),
        "sumo_priority_contract": _movement_priority_contract(
            net,
            junction_id=junction_id,
            movements=movements,
        ),
    }


def junction_connection_inventory(net: SumoNet, junction_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for connection in _target_lane_connections(net, junction_id):
        incoming_heading = _lane_heading_at_connection(
            net, connection.from_lane, connection.from_edge, incoming=True
        )
        outgoing_heading = _lane_heading_at_connection(
            net, connection.to_lane, connection.to_edge, incoming=False
        )
        heading_difference = _heading_difference(incoming_heading, outgoing_heading)
        rows.append(
            {
                "from_edge": connection.from_edge,
                "from_lane": connection.from_lane,
                "to_edge": connection.to_edge,
                "to_lane": connection.to_lane,
                "via_internal_lane": connection.via,
                "sumo_direction": connection.direction,
                "incoming_heading": _rounded_heading(incoming_heading),
                "outgoing_heading": _rounded_heading(outgoing_heading),
                "heading_difference": _rounded_heading(heading_difference),
                "auto_turn": _classify_turn_from_heading_difference(
                    heading_difference
                ),
                "movement_class": _classify_turn_from_heading_difference(
                    heading_difference
                ),
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["from_edge"] or "",
            row["from_lane"] or "",
            AUTO_TURN_ORDER.get(row["auto_turn"], 99),
            row["to_edge"] or "",
            row["to_lane"] or "",
        ),
    )


def outgoing_inventory_for_incoming_edge(
    net: SumoNet, junction_id: str, incoming_edge: str
) -> list[dict[str, Any]]:
    connected: dict[str, list[dict[str, Any]]] = {}
    for row in junction_connection_inventory(net, junction_id):
        if row["from_edge"] == incoming_edge:
            connected.setdefault(row["to_edge"], []).append(row)

    summaries: list[dict[str, Any]] = []
    for outgoing_edge, rows in connected.items():
        incoming_headings = [
            row["incoming_heading"] for row in rows if row["incoming_heading"] is not None
        ]
        outgoing_headings = [
            row["outgoing_heading"] for row in rows if row["outgoing_heading"] is not None
        ]
        heading_differences = [
            row["heading_difference"]
            for row in rows
            if row["heading_difference"] is not None
        ]
        auto_turn_counts: dict[str, int] = {}
        for row in rows:
            auto_turn_counts[row["auto_turn"]] = auto_turn_counts.get(row["auto_turn"], 0) + 1
        auto_turn = max(auto_turn_counts.items(), key=lambda item: item[1])[0]
        summaries.append(
            {
                "incoming_edge": incoming_edge,
                "outgoing_edge": outgoing_edge,
                "connection_count": len(rows),
                "from_lanes": sorted({row["from_lane"] for row in rows if row["from_lane"]}),
                "to_lanes": sorted({row["to_lane"] for row in rows if row["to_lane"]}),
                "via_internal_lanes": sorted(
                    {row["via_internal_lane"] for row in rows if row["via_internal_lane"]}
                ),
                "sumo_directions": sorted(
                    {row["sumo_direction"] for row in rows if row["sumo_direction"]}
                ),
                "incoming_heading": _rounded_heading(_mean_angle(incoming_headings)),
                "outgoing_heading": _rounded_heading(_mean_angle(outgoing_headings)),
                "heading_difference": _rounded_heading(_mean_signed(heading_differences)),
                "auto_turn": auto_turn,
            }
        )
    return sorted(
        summaries,
        key=lambda row: (AUTO_TURN_ORDER.get(row["auto_turn"], 99), row["outgoing_edge"]),
    )


def all_outgoing_geometry_for_incoming_edge(
    net: SumoNet, junction_id: str, incoming_edge: str
) -> list[dict[str, Any]]:
    junction = net.junctions[junction_id]
    incoming_heading = _edge_heading_at_junction(
        net, incoming_edge, junction_id, incoming=True
    )
    connected_edges = {
        item["outgoing_edge"]: item
        for item in outgoing_inventory_for_incoming_edge(net, junction_id, incoming_edge)
    }
    rows: list[dict[str, Any]] = []
    for outgoing_edge in junction.outgoing_edges:
        outgoing_heading = _edge_heading_at_junction(
            net, outgoing_edge, junction_id, incoming=False
        )
        difference = _heading_difference(incoming_heading, outgoing_heading)
        connected = connected_edges.get(outgoing_edge)
        rows.append(
            {
                "incoming_edge": incoming_edge,
                "outgoing_edge": outgoing_edge,
                "incoming_heading": _rounded_heading(incoming_heading),
                "outgoing_heading": _rounded_heading(outgoing_heading),
                "heading_difference": _rounded_heading(difference),
                "auto_turn": _classify_turn_from_heading_difference(difference),
                "connected": connected is not None,
                "connection_count": connected["connection_count"] if connected else 0,
                "from_lanes": connected["from_lanes"] if connected else [],
                "to_lanes": connected["to_lanes"] if connected else [],
                "via_internal_lanes": connected["via_internal_lanes"] if connected else [],
            }
        )
    return sorted(
        rows,
        key=lambda row: (AUTO_TURN_ORDER.get(row["auto_turn"], 99), row["outgoing_edge"]),
    )


def diagnose_missing_movements(
    net: SumoNet,
    opendrive: OpenDriveSummary,
    sumo_junction_id: str,
    opendrive_junction_id: str,
    movement_map: dict[str, Any],
    movement_names: tuple[str, ...] = ("W_R", "N_R"),
) -> dict[str, Any]:
    movements = {
        movement["movement"]: movement
        for movement in movement_map.get("movements", [])
    }
    diagnoses = []
    for movement_name in movement_names:
        movement = movements.get(movement_name)
        if movement is None:
            diagnoses.append(
                {
                    "movement": movement_name,
                    "cause_code": "E",
                    "cause": "unable_to_determine",
                    "evidence": "movement is absent from movement_map",
                }
            )
            continue

        incoming_edge = movement.get("incoming_edge")
        mapped_outgoing_edge = movement.get("outgoing_edge")
        actual_outgoing = (
            outgoing_inventory_for_incoming_edge(net, sumo_junction_id, incoming_edge)
            if incoming_edge
            else []
        )
        all_outgoing_geometry = (
            all_outgoing_geometry_for_incoming_edge(
                net, sumo_junction_id, incoming_edge
            )
            if incoming_edge
            else []
        )
        right_candidates = [
            row for row in all_outgoing_geometry if row["auto_turn"] == "Right"
        ]
        geometry_right = _best_turn_candidate(right_candidates, "Right")
        xodr_evidence = _opendrive_evidence_for_sumo_edges(
            opendrive=opendrive,
            junction_id=opendrive_junction_id,
            incoming_edge=incoming_edge,
            outgoing_edge=geometry_right["outgoing_edge"] if geometry_right else mapped_outgoing_edge,
        )
        mapped_connection = [
            row
            for row in actual_outgoing
            if row["outgoing_edge"] == mapped_outgoing_edge
        ]
        geometry_connection = [
            row
            for row in actual_outgoing
            if geometry_right and row["outgoing_edge"] == geometry_right["outgoing_edge"]
        ]

        if movement.get("connectivity_verified"):
            cause_code = "verified"
            cause = "movement_is_connected"
            recommendation = "No repair needed."
        elif not incoming_edge or not mapped_outgoing_edge:
            cause_code = "E"
            cause = "unable_to_determine"
            recommendation = "Resolve missing incoming or outgoing edge mapping first."
        elif geometry_right and mapped_outgoing_edge != geometry_right["outgoing_edge"]:
            if geometry_connection:
                cause_code = "A"
                cause = "movement_map_mapping_error"
                recommendation = (
                    "Update movement_map.json to use the geometry-derived right-turn "
                    "outgoing edge; do not modify net.xml."
                )
            else:
                cause_code = "E"
                cause = "unable_to_determine"
                recommendation = (
                    "The geometry-derived right-turn edge differs from movement_map, "
                    "but no SUMO lane-to-lane connection reaches it."
                )
        elif xodr_evidence["lane_link_count"] > 0:
            cause_code = "B"
            cause = "sumo_network_missing_connection"
            recommendation = (
                "OpenDRIVE laneLink exists, but SUMO net.xml has no corresponding "
                "lane-to-lane connection; inspect netconvert conversion before using "
                "this movement."
            )
        elif xodr_evidence["connection_count"] > 0:
            cause_code = "D"
            cause = "turn_restricted_or_no_lane_level_permission"
            recommendation = (
                "OpenDRIVE has a road-level connection but no laneLink for this "
                "movement; treat it as restricted unless source data is corrected."
            )
        elif geometry_right:
            cause_code = "C"
            cause = "opendrive_missing_lane_link"
            recommendation = (
                "The geometric right-turn outlet exists, but OpenDRIVE has no "
                "matching laneLink; do not add a guessed SUMO route."
            )
        else:
            cause_code = "E"
            cause = "unable_to_determine"
            recommendation = "No geometry-derived right-turn outlet could be identified."

        diagnoses.append(
            {
                "movement": movement_name,
                "incoming_edge": incoming_edge,
                "mapped_outgoing_edge": mapped_outgoing_edge,
                "geometry_right_outgoing_edge": geometry_right["outgoing_edge"]
                if geometry_right
                else None,
                "connectivity_verified": movement.get("connectivity_verified", False),
                "mapped_connection_count": len(mapped_connection),
                "geometry_right_connection_count": len(geometry_connection),
                "actual_connected_outgoing_edges": actual_outgoing,
                "all_outgoing_geometry": all_outgoing_geometry,
                "opendrive_evidence": xodr_evidence,
                "cause_code": cause_code,
                "cause": cause,
                "recommendation": recommendation,
            }
        )

    return {
        "sumo_junction_id": sumo_junction_id,
        "opendrive_junction_id": opendrive_junction_id,
        "diagnoses": diagnoses,
    }


def apply_mapping_error_corrections(
    movement_map: dict[str, Any], diagnosis: dict[str, Any], net: SumoNet
) -> dict[str, Any]:
    corrections = {
        item["movement"]: item
        for item in diagnosis.get("diagnoses", [])
        if item.get("cause_code") == "A" and item.get("geometry_right_outgoing_edge")
    }
    if not corrections:
        return movement_map

    corrected = dict(movement_map)
    movements = []
    for movement in movement_map.get("movements", []):
        correction = corrections.get(movement["movement"])
        if correction is None:
            movements.append(movement)
            continue
        updated = dict(movement)
        outgoing_edge = correction["geometry_right_outgoing_edge"]
        incoming_edge = movement.get("incoming_edge")
        lane_connections = [
            connection
            for connection in _target_lane_connections(net, movement_map["sumo_junction_id"])
            if connection.from_edge == incoming_edge and connection.to_edge == outgoing_edge
        ]
        updated["outgoing_edge"] = outgoing_edge
        updated["outgoing_lanes"] = _lanes_for_edge(net, outgoing_edge)
        updated["connection_lanes"] = [
            {
                "from_lane": connection.from_lane,
                "to_lane": connection.to_lane,
                "via": connection.via,
                "internal_lanes": _connection_internal_lanes(net, connection),
                "path_edges": _connection_path_edges(net, connection),
                "dir": connection.direction,
                "state": connection.state,
            }
            for connection in lane_connections
        ]
        updated["internal_lanes"] = _movement_internal_lanes(net, lane_connections)
        updated["route_edges"] = [incoming_edge, outgoing_edge] if lane_connections else []
        updated["connection_path_edges"] = _first_connection_path_edges(net, lane_connections)
        updated["connectivity_verified"] = bool(lane_connections)
        updated["corrected_from_diagnosis"] = True
        movements.append(updated)

    corrected["movements"] = movements
    corrected["connected_count"] = sum(
        1 for movement in movements if movement["connectivity_verified"]
    )
    corrected["all_connected"] = corrected["connected_count"] == corrected["total_count"]
    return corrected


def screen_candidate_junctions(
    net: SumoNet,
    opendrive: OpenDriveSummary,
    opendrive_junction_ids: tuple[str, ...],
    stderr_path: Path | None = None,
) -> dict[str, Any]:
    rows = []
    for opendrive_junction_id in opendrive_junction_ids:
        sumo_junction_id = find_sumo_junction_for_opendrive(
            net, opendrive, opendrive_junction_id
        )
        if sumo_junction_id is None:
            rows.append(
                {
                    "opendrive_junction_id": opendrive_junction_id,
                    "sumo_junction_id": None,
                    "mapped": False,
                    "suitable_for_main_experiment": False,
                    "recommendation_rank_key": [999],
                    "reason": "could_not_map_to_sumo_junction",
                }
            )
            continue
        details = target_junction_details(net, sumo_junction_id)
        movement_map = build_sumo_movement_map(net, sumo_junction_id)
        warning_audit = (
            analyze_netconvert_warnings(stderr_path, net, sumo_junction_id, movement_map)
            if stderr_path is not None
            else {
                "warning_count": 0,
                "warnings_affect_target": False,
                "target_affecting_warnings": [],
                "peripheral_warnings": [],
            }
        )
        incoming_lane_counts = [
            len(_lanes_for_edge(net, edge_id))
            for edge_id in details["incoming_edges"]
        ]
        turn_counts = _movement_turn_connected_counts(movement_map)
        geometry_clear = _junction_geometry_clear(net, sumo_junction_id)
        lane_balance_delta = (
            max(incoming_lane_counts) - min(incoming_lane_counts)
            if incoming_lane_counts
            else None
        )
        has_traffic_light = (
            net.junctions[sumo_junction_id].junction_type == "traffic_light"
            or net.has_traffic_lights
        )
        four_in_four_out = (
            details["counts"]["incoming_edges"] == 4
            and details["counts"]["outgoing_edges"] == 4
        )
        all_connected = movement_map["connected_count"] == 12
        lane_to_lane_complete = all(
            movement["connectivity_verified"]
            and movement["connection_lanes"]
            for movement in movement_map["movements"]
        )
        suitable = bool(
            not has_traffic_light
            and four_in_four_out
            and all_connected
            and lane_to_lane_complete
            and geometry_clear
            and not warning_audit["warnings_affect_target"]
        )
        row = {
            "opendrive_junction_id": opendrive_junction_id,
            "sumo_junction_id": sumo_junction_id,
            "mapped": True,
            "junction_type": net.junctions[sumo_junction_id].junction_type,
            "coord": {
                "x": net.junctions[sumo_junction_id].x,
                "y": net.junctions[sumo_junction_id].y,
            },
            "incoming_edge_count": details["counts"]["incoming_edges"],
            "outgoing_edge_count": details["counts"]["outgoing_edges"],
            "incoming_lane_count": details["counts"]["incoming_lanes"],
            "outgoing_lane_count": details["counts"]["outgoing_lanes"],
            "internal_lane_count": details["counts"]["internal_lanes"],
            "lane_connection_count": details["counts"]["lane_connections"],
            "left_connected_count": turn_counts["L"],
            "straight_connected_count": turn_counts["S"],
            "right_connected_count": turn_counts["R"],
            "total_connected_count": movement_map["connected_count"],
            "total_movement_count": movement_map["total_count"],
            "connectivity_ratio": f"{movement_map['connected_count']}/12",
            "all_connected": all_connected,
            "has_traffic_light": has_traffic_light,
            "four_in_four_out": four_in_four_out,
            "lane_to_lane_complete": lane_to_lane_complete,
            "geometry_clear": geometry_clear,
            "netconvert_warning_count": warning_audit["warning_count"],
            "netconvert_warnings_affect_target": warning_audit["warnings_affect_target"],
            "target_affecting_warning_count": len(
                warning_audit["target_affecting_warnings"]
            ),
            "incoming_lane_counts_by_edge": dict(
                zip(details["incoming_edges"], incoming_lane_counts, strict=False)
            ),
            "incoming_lane_balance_delta": lane_balance_delta,
            "suitable_for_main_experiment": suitable,
            "movement_map": movement_map,
            "warning_audit": warning_audit,
        }
        row["recommendation_rank_key"] = _recommendation_rank_key(row)
        rows.append(row)

    ranked = sorted(rows, key=lambda row: row["recommendation_rank_key"])
    recommended = ranked[0] if ranked else None
    return {
        "source": str(net.path),
        "candidate_opendrive_junction_ids": list(opendrive_junction_ids),
        "screened_junctions": rows,
        "recommended": _recommendation_summary(recommended),
        "has_12_of_12_candidate": any(
            row.get("mapped") and row.get("total_connected_count") == 12
            for row in rows
        ),
    }


def analyze_netconvert_warnings(
    stderr_path: Path,
    net: SumoNet,
    junction_id: str,
    movement_map: dict[str, Any],
) -> dict[str, Any]:
    stderr_path = Path(stderr_path)
    text = stderr_path.read_text(encoding="utf-8") if stderr_path.exists() else ""
    warnings = _parse_netconvert_warning_lines(text)
    details = target_junction_details(net, junction_id)
    target_edges = set(details["incoming_edges"]) | set(details["outgoing_edges"]) | set(details["internal_edges"])
    target_lanes = set(details["incoming_lanes"]) | set(details["outgoing_lanes"]) | set(details["internal_lanes"])
    target_junctions = {junction_id}
    upstream_edges = _one_hop_upstream_edges(net, details["incoming_edges"])
    downstream_edges = _one_hop_downstream_edges(net, details["outgoing_edges"])
    route_edges = {
        edge
        for movement in movement_map.get("movements", [])
        for edge in movement.get("route_edges", [])
        if edge
    }

    analyzed = []
    for warning in warnings:
        edge = warning.get("edge")
        lane = warning.get("lane")
        lane_edge = _edge_id_from_lane(lane) if lane else None
        junction = warning.get("junction")
        affected_movements = _affected_movements_for_warning(
            movement_map, edge=edge or lane_edge, lane=lane
        )
        direct_target = bool(
            edge in target_edges
            or lane in target_lanes
            or lane_edge in target_edges
            or junction in target_junctions
        )
        route_related = bool(edge in route_edges or lane_edge in route_edges)
        adjacent = bool(edge in upstream_edges or edge in downstream_edges or lane_edge in upstream_edges or lane_edge in downstream_edges)
        if direct_target or route_related:
            scope = "target_junction"
        elif adjacent:
            scope = "upstream_downstream_route"
        else:
            scope = "peripheral_network"
        item = dict(warning)
        item["impact_scope"] = scope
        item["affects_target"] = scope in {"target_junction", "upstream_downstream_route"}
        item["affected_movements"] = affected_movements
        item["recommendation"] = _warning_recommendation(item)
        analyzed.append(item)

    affecting = [item for item in analyzed if item["affects_target"]]
    return {
        "stderr_path": str(stderr_path),
        "warning_count": len(analyzed),
        "warnings_affect_target": bool(affecting),
        "target_affecting_warnings": affecting,
        "peripheral_warnings": [item for item in analyzed if not item["affects_target"]],
        "all_warnings": analyzed,
    }


def _import_sumolib() -> tuple[Any, Path | None]:
    try:
        import sumolib  # type: ignore

        return sumolib, _module_path(sumolib)
    except ModuleNotFoundError:
        pass

    for tools_path in _candidate_sumo_tools_paths():
        if (tools_path / "sumolib").is_dir():
            sys.path.insert(0, str(tools_path))
            import sumolib  # type: ignore

            return sumolib, tools_path
    raise ModuleNotFoundError(
        "sumolib is not importable. Set SUMO_HOME or install SUMO Python tools."
    )


def _candidate_sumo_tools_paths() -> tuple[Path, ...]:
    candidates: list[Path] = []
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidates.append(Path(sumo_home) / "tools")
    candidates.extend(
        Path.home().glob("anaconda3/envs/*/lib/python*/site-packages/sumo/tools")
    )
    candidates.extend(
        Path.home().glob("miniconda3/envs/*/lib/python*/site-packages/sumo/tools")
    )
    return tuple(path.resolve() for path in candidates)


def _module_path(module: Any) -> Path | None:
    file_name = getattr(module, "__file__", None)
    return Path(file_name).resolve().parent.parent if file_name else None


def _sumolib_lane_to_dataclass(lane: Any) -> SumoLane:
    return SumoLane(
        lane_id=lane.getID(),
        index=int(lane.getIndex()) if lane.getIndex() is not None else None,
        speed=float(lane.getSpeed()) if lane.getSpeed() is not None else None,
        length=float(lane.getLength()) if lane.getLength() is not None else None,
        shape=tuple((float(x), float(y)) for x, y in lane.getShape()),
    )


def _sumolib_link_index(node: Any, connection: Any) -> int | None:
    try:
        value = int(node.getLinkIndex(connection))
    except (AttributeError, TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _sumolib_node_priority_relations(
    node: Any,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Read authoritative unsignalized priority from SUMO's request matrix."""

    indexed = {
        index: connection
        for connection in node.getConnections()
        if (index := _sumolib_link_index(node, connection)) is not None
    }
    foe_pairs: list[tuple[int, int]] = []
    priority_relations: list[tuple[int, int]] = []
    for first_index, first in sorted(indexed.items()):
        for second_index, second in sorted(indexed.items()):
            if first_index >= second_index:
                continue
            try:
                are_foes = bool(node.areFoes(first_index, second_index))
            except (AttributeError, KeyError, TypeError):
                continue
            if not are_foes:
                continue
            foe_pairs.append((first_index, second_index))
            try:
                first_over_second = bool(node.forbids(first, second))
                second_over_first = bool(node.forbids(second, first))
            except (AttributeError, KeyError, TypeError):
                continue
            if first_over_second and not second_over_first:
                priority_relations.append((first_index, second_index))
            elif second_over_first and not first_over_second:
                priority_relations.append((second_index, first_index))
    return tuple(foe_pairs), tuple(priority_relations)


def _sumolib_connection_to_dataclass(
    connection: Any, *, link_index: int | None
) -> SumoConnection:
    return SumoConnection(
        from_edge=connection.getFrom().getID(),
        to_edge=connection.getTo().getID(),
        from_lane=connection.getFromLane().getID() if connection.getFromLane() else None,
        to_lane=connection.getToLane().getID() if connection.getToLane() else None,
        via=connection.getViaLaneID() or None,
        direction=connection.getDirection() or None,
        state=connection.getState() or None,
        traffic_light=connection.getTLSID() or None,
        link_index=link_index,
    )


def _movement_priority_contract(
    net: SumoNet,
    *,
    junction_id: str,
    movements: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate lane-link priorities only when every foe pair agrees."""

    link_indices = {
        str(movement["movement"]): tuple(
            sorted(
                {
                    int(connection["link_index"])
                    for connection in movement.get("connection_lanes", ())
                    if connection.get("link_index") is not None
                }
            )
        )
        for movement in movements
    }
    foe_pairs = {
        tuple(sorted((int(first), int(second))))
        for first, second in net.junction_foe_link_pairs.get(junction_id, ())
    }
    priorities = {
        (int(priority), int(yielding))
        for priority, yielding in net.junction_priority_link_relations.get(
            junction_id, ()
        )
    }
    relations: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    movement_ids = tuple(link_indices)
    for first_position, first_movement in enumerate(movement_ids):
        for second_movement in movement_ids[first_position + 1 :]:
            relevant_pairs = tuple(
                sorted(
                    (first_link, second_link)
                    for first_link in link_indices[first_movement]
                    for second_link in link_indices[second_movement]
                    if tuple(sorted((first_link, second_link))) in foe_pairs
                )
            )
            if not relevant_pairs:
                continue
            outcomes = []
            for first_link, second_link in relevant_pairs:
                if (first_link, second_link) in priorities:
                    outcomes.append(first_movement)
                elif (second_link, first_link) in priorities:
                    outcomes.append(second_movement)
                else:
                    outcomes.append("")
            unique_outcomes = set(outcomes)
            if unique_outcomes == {first_movement}:
                priority_movement, yielding_movement = (
                    first_movement,
                    second_movement,
                )
            elif unique_outcomes == {second_movement}:
                priority_movement, yielding_movement = (
                    second_movement,
                    first_movement,
                )
            else:
                unresolved.append(
                    {
                        "first_movement": first_movement,
                        "second_movement": second_movement,
                        "foe_link_pairs": [list(pair) for pair in relevant_pairs],
                        "reason": "lane_link_priority_is_mixed_or_undefined",
                    }
                )
                continue
            relations.append(
                {
                    "priority_movement": priority_movement,
                    "yielding_movement": yielding_movement,
                    "foe_link_pairs": [list(pair) for pair in relevant_pairs],
                }
            )
    return {
        "schema_version": "sumo_movement_priority_contract_v1",
        "source": "sumo_junction_request_response_matrix",
        "junction_id": junction_id,
        "movement_link_indices": {
            movement_id: list(indices)
            for movement_id, indices in link_indices.items()
        },
        "priority_relations": relations,
        "unresolved_foe_relations": unresolved,
    }


def _target_lane_connections(net: SumoNet, junction_id: str) -> tuple[SumoConnection, ...]:
    junction = net.junctions[junction_id]
    incoming = set(junction.incoming_edges)
    outgoing = set(junction.outgoing_edges)
    return tuple(
        connection
        for connection in net.connections
        if connection.from_edge in incoming and connection.to_edge in outgoing
    )


def _connection_path_edges(net: SumoNet, connection: SumoConnection) -> list[str]:
    path = [connection.from_edge]
    seen_internal: set[str] = set()
    if connection.via:
        _append_internal_path(net, path, _edge_id_from_lane(connection.via), seen_internal)
    if not path or path[-1] != connection.to_edge:
        path.append(connection.to_edge)
    return path


def _connection_internal_lanes(net: SumoNet, connection: SumoConnection) -> list[str]:
    lanes: list[str] = []
    seen_internal: set[str] = set()
    if connection.via:
        _append_internal_lane_path(net, lanes, connection.via, seen_internal)
    return lanes


def _movement_internal_lanes(
    net: SumoNet, lane_connections: list[SumoConnection]
) -> list[str]:
    lanes: list[str] = []
    seen: set[str] = set()
    for connection in lane_connections:
        for lane_id in _connection_internal_lanes(net, connection):
            if lane_id not in seen:
                lanes.append(lane_id)
                seen.add(lane_id)
    return lanes


def _append_internal_lane_path(
    net: SumoNet, lanes: list[str], internal_lane: str, seen_internal: set[str]
) -> None:
    internal_edge = _edge_id_from_lane(internal_lane)
    if not internal_edge or internal_edge in seen_internal:
        return
    seen_internal.add(internal_edge)
    if internal_lane not in lanes:
        lanes.append(internal_lane)

    next_connections = [
        connection
        for connection in net.connections
        if connection.from_edge == internal_edge
    ]
    if not next_connections:
        return
    preferred = sorted(
        next_connections,
        key=lambda connection: (
            0 if connection.via else 1,
            connection.to_edge,
            connection.to_lane or "",
        ),
    )[0]
    if preferred.via:
        _append_internal_lane_path(net, lanes, preferred.via, seen_internal)


def _append_internal_path(
    net: SumoNet, path: list[str], internal_edge: str, seen_internal: set[str]
) -> None:
    if not internal_edge or internal_edge in seen_internal:
        return
    seen_internal.add(internal_edge)
    if internal_edge not in path:
        path.append(internal_edge)

    next_connections = [
        connection
        for connection in net.connections
        if connection.from_edge == internal_edge
    ]
    if not next_connections:
        return
    preferred = sorted(
        next_connections,
        key=lambda connection: (
            0 if connection.via else 1,
            connection.to_edge,
            connection.to_lane or "",
        ),
    )[0]
    if preferred.via:
        _append_internal_path(
            net, path, _edge_id_from_lane(preferred.via), seen_internal
        )


def _first_connection_path_edges(
    net: SumoNet, lane_connections: list[SumoConnection]
) -> list[str]:
    if not lane_connections:
        return []
    return _connection_path_edges(net, lane_connections[0])


def _lane_heading_at_connection(
    net: SumoNet, lane_id: str | None, edge_id: str, incoming: bool
) -> float | None:
    lane = _lane_by_id(net, lane_id)
    if lane is not None:
        return _heading_from_shape(lane.shape, incoming=incoming)
    return _edge_heading_at_junction(net, edge_id, None, incoming=incoming)


def _edge_heading_at_junction(
    net: SumoNet, edge_id: str, junction_id: str | None, incoming: bool
) -> float | None:
    edge = net.edges.get(edge_id)
    if edge is None:
        return None
    for lane in edge.lanes:
        heading = _heading_from_shape(lane.shape, incoming=incoming)
        if heading is not None:
            return heading
    if junction_id is None:
        return None
    junction = net.junctions[junction_id]
    point = (
        _edge_upstream_point(net, edge, junction_id)
        if incoming
        else _edge_downstream_point(net, edge, junction_id)
    )
    if point is None:
        return None
    if incoming:
        return _heading_between(point, junction.coord)
    return _heading_between(junction.coord, point)


def _lane_by_id(net: SumoNet, lane_id: str | None) -> SumoLane | None:
    if lane_id is None:
        return None
    edge_id = _edge_id_from_lane(lane_id)
    edge = net.edges.get(edge_id)
    if edge is None:
        return None
    for lane in edge.lanes:
        if lane.lane_id == lane_id:
            return lane
    return None


def _heading_from_shape(
    shape: tuple[tuple[float, float], ...], incoming: bool
) -> float | None:
    if len(shape) < 2:
        return None
    if incoming:
        start, end = shape[-2], shape[-1]
    else:
        start, end = shape[0], shape[1]
    return _heading_between(start, end)


def _heading_between(
    start: tuple[float, float], end: tuple[float, float]
) -> float | None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if math.isclose(dx, 0.0) and math.isclose(dy, 0.0):
        return None
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _heading_difference(
    incoming_heading: float | None, outgoing_heading: float | None
) -> float | None:
    if incoming_heading is None or outgoing_heading is None:
        return None
    return ((outgoing_heading - incoming_heading + 180.0) % 360.0) - 180.0


def _classify_turn_from_heading_difference(difference: float | None) -> str:
    if difference is None:
        return "Unknown"
    abs_difference = abs(difference)
    if abs_difference >= 135:
        return "UTurn"
    if abs_difference <= 35:
        return "Straight"
    return "Left" if difference > 0 else "Right"


def _rounded_heading(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def _mean_angle(values: list[float]) -> float | None:
    if not values:
        return None
    sin_sum = sum(math.sin(math.radians(value)) for value in values)
    cos_sum = sum(math.cos(math.radians(value)) for value in values)
    if math.isclose(sin_sum, 0.0) and math.isclose(cos_sum, 0.0):
        return None
    return math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0


def _mean_signed(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _best_turn_candidate(rows: list[dict[str, Any]], turn: str) -> dict[str, Any] | None:
    if not rows:
        return None
    if turn == "Right":
        return min(rows, key=lambda row: abs((row["heading_difference"] or 0.0) + 90.0))
    if turn == "Left":
        return min(rows, key=lambda row: abs((row["heading_difference"] or 0.0) - 90.0))
    return min(rows, key=lambda row: abs(row["heading_difference"] or 0.0))


def _opendrive_evidence_for_sumo_edges(
    *,
    opendrive: OpenDriveSummary,
    junction_id: str,
    incoming_edge: str | None,
    outgoing_edge: str | None,
) -> dict[str, Any]:
    incoming_road = _opendrive_road_id_from_sumo_edge(incoming_edge)
    outgoing_road = _opendrive_road_id_from_sumo_edge(outgoing_edge)
    junction = opendrive.junctions.get(junction_id)
    if junction is None or incoming_road is None or outgoing_road is None:
        return {
            "junction_id": junction_id,
            "incoming_road": incoming_road,
            "outgoing_road": outgoing_road,
            "connection_count": 0,
            "lane_link_count": 0,
            "connections": [],
        }
    matches = [
        connection
        for connection in junction.connections
        if connection.incoming_road == incoming_road
        and connection.outgoing_road == outgoing_road
    ]
    return {
        "junction_id": junction_id,
        "incoming_road": incoming_road,
        "outgoing_road": outgoing_road,
        "connection_count": len(matches),
        "lane_link_count": sum(len(connection.lane_links) for connection in matches),
        "connections": [connection.to_dict() for connection in matches],
    }


def _opendrive_road_id_from_sumo_edge(edge_id: str | None) -> str | None:
    if not edge_id:
        return None
    edge = edge_id[1:] if edge_id.startswith("-") else edge_id
    return edge.split("#", 1)[0]


def _movement_turn_connected_counts(movement_map: dict[str, Any]) -> dict[str, int]:
    counts = {"L": 0, "S": 0, "R": 0}
    for movement in movement_map.get("movements", []):
        if movement.get("connectivity_verified") and movement.get("turn") in counts:
            counts[movement["turn"]] += 1
    return counts


def _junction_geometry_clear(net: SumoNet, junction_id: str) -> bool:
    junction = net.junctions[junction_id]
    incoming_by_approach = _incoming_edges_by_approach(net, junction)
    outgoing_by_destination = _outgoing_edges_by_destination(net, junction)
    return all(len(incoming_by_approach[key]) == 1 for key in APPROACH_ORDER) and all(
        len(outgoing_by_destination[key]) == 1 for key in APPROACH_ORDER
    )


def _recommendation_rank_key(row: dict[str, Any]) -> list[Any]:
    lane_balance = row.get("incoming_lane_balance_delta")
    return [
        0 if not row.get("has_traffic_light") else 1,
        0 if row.get("four_in_four_out") else 1,
        0 if row.get("total_connected_count") == 12 else 1,
        0 if row.get("lane_to_lane_complete") else 1,
        0 if row.get("geometry_clear") else 1,
        row.get("target_affecting_warning_count", 999),
        lane_balance if lane_balance is not None else 999,
        -(row.get("total_connected_count") or 0),
        row.get("opendrive_junction_id") or "",
    ]


def _recommendation_summary(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "opendrive_junction_id": row.get("opendrive_junction_id"),
        "sumo_junction_id": row.get("sumo_junction_id"),
        "connectivity_ratio": row.get("connectivity_ratio"),
        "suitable_for_main_experiment": row.get("suitable_for_main_experiment"),
        "reason": _recommendation_reason(row),
    }


def _recommendation_reason(row: dict[str, Any]) -> str:
    if row.get("suitable_for_main_experiment"):
        return "No traffic lights, four approaches, 12/12 verified movements, clear geometry, and no target-affecting netconvert warnings."
    missing = []
    if row.get("has_traffic_light"):
        missing.append("has traffic light")
    if not row.get("four_in_four_out"):
        missing.append("not four-in/four-out")
    if row.get("total_connected_count") != 12:
        missing.append(f"only {row.get('connectivity_ratio')} connected")
    if row.get("netconvert_warnings_affect_target"):
        missing.append("netconvert warnings affect target")
    if not row.get("geometry_clear"):
        missing.append("geometry classification is not one edge per cardinal direction")
    return "; ".join(missing) if missing else "Best-ranked candidate by tie-breakers."


def _internal_edges_for_junction(net: SumoNet, junction_id: str) -> list[str]:
    colon_prefix = f":{junction_id}_"
    edge_ids = {
        edge.edge_id
        for edge in net.edges.values()
        if edge.function == "internal" and edge.edge_id.startswith(colon_prefix)
    }
    junction = net.junctions[junction_id]
    edge_ids.update(_edge_id_from_lane(lane) for lane in junction.internal_lanes)
    for connection in _target_lane_connections(net, junction_id):
        if connection.via:
            edge_ids.add(_edge_id_from_lane(connection.via))
    return sorted(edge_ids)


def _lanes_for_edges(net: SumoNet, edge_ids: list[str] | tuple[str, ...]) -> list[str]:
    lanes: list[str] = []
    for edge_id in edge_ids:
        lanes.extend(_lanes_for_edge(net, edge_id))
    return lanes


def _lanes_for_edge(net: SumoNet, edge_id: str | None) -> list[str]:
    if edge_id is None or edge_id not in net.edges:
        return []
    return list(net.edges[edge_id].lane_ids)


def _incoming_edges_by_approach(
    net: SumoNet, junction: SumoJunction
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {key: [] for key in APPROACH_ORDER}
    for edge_id in junction.incoming_edges:
        approach_word = _classify_edge_approach(net, junction, edge_id)
        if approach_word is not None:
            grouped[WORD_TO_APPROACH[approach_word]].append(edge_id)
    return grouped


def _outgoing_edges_by_destination(
    net: SumoNet, junction: SumoJunction
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {key: [] for key in APPROACH_ORDER}
    for edge_id in junction.outgoing_edges:
        destination_word = _classify_edge_destination(net, junction, edge_id)
        if destination_word is not None:
            grouped[WORD_TO_APPROACH[destination_word]].append(edge_id)
    return grouped


def _classify_edge_approach(
    net: SumoNet, junction: SumoJunction, edge_id: str
) -> str | None:
    edge = net.edges.get(edge_id)
    if edge is None:
        return None
    point = _edge_upstream_point(net, edge, junction.junction_id)
    return _classify_point(junction.coord, point)


def _classify_edge_destination(
    net: SumoNet, junction: SumoJunction, edge_id: str
) -> str | None:
    edge = net.edges.get(edge_id)
    if edge is None:
        return None
    point = _edge_downstream_point(net, edge, junction.junction_id)
    return _classify_point(junction.coord, point)


def _classify_point(
    center: tuple[float, float], point: tuple[float, float] | None
) -> str | None:
    if point is None:
        return None
    dx = point[0] - center[0]
    dy = point[1] - center[1]
    if math.isclose(dx, 0.0) and math.isclose(dy, 0.0):
        return None
    angle = math.degrees(math.atan2(dy, dx))
    if -45 <= angle < 45:
        return "east"
    if 45 <= angle < 135:
        return "north"
    if -135 <= angle < -45:
        return "south"
    return "west"


def _edge_upstream_point(
    net: SumoNet, edge: SumoEdge, junction_id: str
) -> tuple[float, float] | None:
    for lane in edge.lanes:
        if lane.shape:
            return lane.shape[0] if edge.to_node == junction_id else lane.shape[-1]
    node_id = edge.from_node if edge.to_node == junction_id else edge.to_node
    return _node_coord(net, node_id)


def _edge_downstream_point(
    net: SumoNet, edge: SumoEdge, junction_id: str
) -> tuple[float, float] | None:
    for lane in edge.lanes:
        if lane.shape:
            return lane.shape[-1] if edge.from_node == junction_id else lane.shape[0]
    node_id = edge.to_node if edge.from_node == junction_id else edge.from_node
    return _node_coord(net, node_id)


def _node_coord(net: SumoNet, node_id: str | None) -> tuple[float, float] | None:
    if node_id is None or node_id not in net.junctions:
        return None
    return net.junctions[node_id].coord


def _single_or_none(items: list[str]) -> str | None:
    return items[0] if len(items) == 1 else None


def _edge_id_from_lane(lane_id: str | None) -> str:
    if not lane_id:
        return ""
    if "_" not in lane_id:
        return lane_id
    return lane_id.rsplit("_", 1)[0]


def _parse_netconvert_warning_lines(text: str) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.startswith("Warning:"):
            continue
        sharp = re.search(r"Found sharp turn .* edge '([^']+)'", line)
        lane = re.search(
            r"Lane '([^']+)' is not connected from any incoming edge at junction '([^']+)'",
            line,
        )
        speed = re.search(r"connection '([^']+)->([^']+)' reduced", line)
        summary = re.search(r"total messages of type:", line)
        if sharp:
            warnings.append({"type": "sharp_turn", "edge": sharp.group(1), "message": line})
        elif lane and lane.group(1) != "%":
            warnings.append(
                {
                    "type": "lane_not_connected",
                    "lane": lane.group(1),
                    "edge": _edge_id_from_lane(lane.group(1)),
                    "junction": lane.group(2),
                    "message": line,
                }
            )
        elif speed:
            warnings.append(
                {
                    "type": "speed_reduced_turn_radius",
                    "from_lane": speed.group(1),
                    "to_lane": speed.group(2),
                    "edge": _edge_id_from_lane(speed.group(1)),
                    "message": line,
                }
            )
        elif summary:
            warnings.append({"type": "warning_summary", "message": line})
        else:
            warnings.append({"type": "other", "message": line})
    return warnings


def _one_hop_upstream_edges(net: SumoNet, incoming_edges: list[str]) -> set[str]:
    incoming = set(incoming_edges)
    return {
        connection.from_edge
        for connection in net.connections
        if connection.to_edge in incoming and connection.from_edge not in incoming
    }


def _one_hop_downstream_edges(net: SumoNet, outgoing_edges: list[str]) -> set[str]:
    outgoing = set(outgoing_edges)
    return {
        connection.to_edge
        for connection in net.connections
        if connection.from_edge in outgoing and connection.to_edge not in outgoing
    }


def _affected_movements_for_warning(
    movement_map: dict[str, Any], edge: str | None, lane: str | None
) -> list[str]:
    affected = []
    for movement in movement_map.get("movements", []):
        route_edges = set(movement.get("route_edges", []))
        lane_ids = set(movement.get("incoming_lanes", [])) | set(movement.get("outgoing_lanes", []))
        for connection in movement.get("connection_lanes", []):
            lane_ids.add(connection.get("from_lane"))
            lane_ids.add(connection.get("to_lane"))
            if connection.get("via"):
                lane_ids.add(connection.get("via"))
        if (edge and edge in route_edges) or (lane and lane in lane_ids):
            affected.append(movement["movement"])
    return sorted(affected)


def _warning_recommendation(warning: dict[str, Any]) -> str:
    if not warning.get("affects_target"):
        return "Peripheral network warning; no target junction movement uses this edge or lane."
    if warning["type"] == "lane_not_connected":
        return "Inspect the upstream OpenDRIVE laneLink and SUMO connection for the listed lane before adding any route."
    if warning["type"] in {"sharp_turn", "speed_reduced_turn_radius"}:
        return "Inspect geometry radius around the listed edge; do not change target movement mapping without net.xml connection evidence."
    return "Inspect the reported SUMO object before using the affected route."
