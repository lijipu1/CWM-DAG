from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class LaneLink:
    from_lane: str
    to_lane: str

    def to_dict(self) -> dict[str, str]:
        return {"from": self.from_lane, "to": self.to_lane}


@dataclass(frozen=True)
class RoadInfo:
    road_id: str
    name: str
    length: float
    junction: str
    lane_count: int
    driving_lane_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.road_id,
            "name": self.name,
            "length": self.length,
            "junction": self.junction,
            "lane_count": self.lane_count,
            "driving_lane_count": self.driving_lane_count,
        }


@dataclass(frozen=True)
class ConnectionInfo:
    connection_id: str
    incoming_road: str
    connecting_road: str
    contact_point: str | None
    lane_links: tuple[LaneLink, ...]
    outgoing_road: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.connection_id,
            "incoming_road": self.incoming_road,
            "connecting_road": self.connecting_road,
            "contact_point": self.contact_point,
            "outgoing_road": self.outgoing_road,
            "lane_links": [link.to_dict() for link in self.lane_links],
        }


@dataclass(frozen=True)
class JunctionInfo:
    junction_id: str
    name: str
    connections: tuple[ConnectionInfo, ...]

    @property
    def incoming_roads(self) -> tuple[str, ...]:
        return tuple(sorted({connection.incoming_road for connection in self.connections}))

    @property
    def connecting_roads(self) -> tuple[str, ...]:
        return tuple(sorted({connection.connecting_road for connection in self.connections}))

    @property
    def outgoing_roads(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    connection.outgoing_road
                    for connection in self.connections
                    if connection.outgoing_road is not None
                }
            )
        )

    @property
    def lane_link_count(self) -> int:
        return sum(len(connection.lane_links) for connection in self.connections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.junction_id,
            "name": self.name,
            "connection_count": len(self.connections),
            "lane_link_count": self.lane_link_count,
            "incoming_roads": list(self.incoming_roads),
            "connecting_roads": list(self.connecting_roads),
            "outgoing_roads": list(self.outgoing_roads),
            "connections": [connection.to_dict() for connection in self.connections],
        }


@dataclass(frozen=True)
class OpenDriveSummary:
    path: Path
    header: dict[str, str]
    roads: dict[str, RoadInfo]
    junctions: dict[str, JunctionInfo]
    controller_count: int
    signal_count: int
    signal_reference_count: int

    @property
    def road_count(self) -> int:
        return len(self.roads)

    @property
    def junction_count(self) -> int:
        return len(self.junctions)

    @property
    def lane_count(self) -> int:
        return sum(road.lane_count for road in self.roads.values())

    @property
    def driving_lane_count(self) -> int:
        return sum(road.driving_lane_count for road in self.roads.values())

    @property
    def junction_road_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for road in self.roads.values():
            counts[road.junction] = counts.get(road.junction, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: item[0]))

    def statistics(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "road_count": self.road_count,
            "junction_count": self.junction_count,
            "lane_count": self.lane_count,
            "driving_lane_count": self.driving_lane_count,
            "controller_count": self.controller_count,
            "signal_count": self.signal_count,
            "signal_reference_count": self.signal_reference_count,
            "junction_road_counts": self.junction_road_counts,
            "junction_connection_counts": {
                junction_id: len(junction.connections)
                for junction_id, junction in sorted(self.junctions.items())
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistics": self.statistics(),
            "header": self.header,
            "junctions": {
                junction_id: junction.to_dict()
                for junction_id, junction in sorted(self.junctions.items())
            },
        }


def parse_opendrive(path: Path) -> OpenDriveSummary:
    path = Path(path)
    root = ET.parse(path).getroot()
    header = dict(root.find("header").attrib) if root.find("header") is not None else {}

    roads: dict[str, RoadInfo] = {}
    road_elements: dict[str, ET.Element] = {}
    for road in root.findall("road"):
        road_id = road.attrib["id"]
        road_elements[road_id] = road
        lane_count, driving_lane_count = _count_lanes(road)
        roads[road_id] = RoadInfo(
            road_id=road_id,
            name=road.get("name", ""),
            length=float(road.get("length", "0") or 0),
            junction=road.get("junction", "-1"),
            lane_count=lane_count,
            driving_lane_count=driving_lane_count,
        )

    junctions: dict[str, JunctionInfo] = {}
    for junction in root.findall("junction"):
        connections = tuple(
            _parse_connection(connection, road_elements)
            for connection in junction.findall("connection")
        )
        junction_id = junction.attrib["id"]
        junctions[junction_id] = JunctionInfo(
            junction_id=junction_id,
            name=junction.get("name", ""),
            connections=connections,
        )

    return OpenDriveSummary(
        path=path,
        header=header,
        roads=roads,
        junctions=junctions,
        controller_count=len(root.findall("controller")),
        signal_count=len(root.findall(".//signal")),
        signal_reference_count=len(root.findall(".//signalReference")),
    )


def junction_connection_export(
    summary: OpenDriveSummary, junction_id: str, movement_pairs: dict[str, tuple[str, str]] | None = None
) -> dict[str, Any]:
    junction = summary.junctions[junction_id]
    movement_pairs = movement_pairs or {}
    movement_evidence = {}
    for movement, (incoming_road, outgoing_road) in movement_pairs.items():
        matches = [
            connection
            for connection in junction.connections
            if connection.incoming_road == incoming_road
            and connection.outgoing_road == outgoing_road
        ]
        movement_evidence[movement] = {
            "incoming_road": incoming_road,
            "outgoing_road": outgoing_road,
            "connection_count": len(matches),
            "lane_link_count": sum(len(connection.lane_links) for connection in matches),
            "connections": [connection.to_dict() for connection in matches],
        }
    return {
        "junction": junction.to_dict(),
        "movement_evidence": movement_evidence,
    }


def _count_lanes(road: ET.Element) -> tuple[int, int]:
    lane_count = 0
    driving_lane_count = 0
    for lane in road.findall("./lanes/laneSection/*/lane"):
        lane_id = lane.get("id")
        if lane_id == "0":
            continue
        lane_count += 1
        if lane.get("type") == "driving":
            driving_lane_count += 1
    return lane_count, driving_lane_count


def _parse_connection(
    connection: ET.Element, road_elements: dict[str, ET.Element]
) -> ConnectionInfo:
    connecting_road = connection.get("connectingRoad", "")
    contact_point = connection.get("contactPoint")
    lane_links = tuple(
        LaneLink(from_lane=lane_link.get("from", ""), to_lane=lane_link.get("to", ""))
        for lane_link in connection.findall("laneLink")
    )
    return ConnectionInfo(
        connection_id=connection.get("id", ""),
        incoming_road=connection.get("incomingRoad", ""),
        connecting_road=connecting_road,
        contact_point=contact_point,
        lane_links=lane_links,
        outgoing_road=_infer_outgoing_road(
            road_elements.get(connecting_road), contact_point
        ),
    )


def _infer_outgoing_road(
    connecting_road: ET.Element | None, contact_point: str | None
) -> str | None:
    if connecting_road is None:
        return None
    link = connecting_road.find("link")
    if link is None:
        return None
    tag = "successor" if contact_point == "start" else "predecessor"
    element = link.find(tag)
    if element is None or element.get("elementType") != "road":
        return None
    return element.get("elementId")
