from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .opendrive import OpenDriveSummary


@dataclass(frozen=True)
class GateInfo:
    gate_id: str
    lane_id: str | None
    turn_relation: str | None
    center: tuple[float, float] | None
    signal_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.gate_id,
            "lane_id": self.lane_id,
            "turn_relation": self.turn_relation,
            "center": _point_to_dict(self.center),
            "signal_count": self.signal_count,
        }


@dataclass(frozen=True)
class GeoJsonJunction:
    junction_id: str
    center: tuple[float, float] | None
    lane_ids: tuple[str, ...]
    gate_ids: tuple[str, ...]
    gates: tuple[GateInfo, ...]
    opendrive_junction_candidates: tuple[str, ...]

    @property
    def lane_count(self) -> int:
        return len(self.lane_ids)

    @property
    def gate_count(self) -> int:
        return len(self.gate_ids)

    @property
    def turn_relation_counts(self) -> dict[str, int]:
        counts = Counter(gate.turn_relation or "Unknown" for gate in self.gates)
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.junction_id,
            "center": _point_to_dict(self.center),
            "lane_count": self.lane_count,
            "gate_count": self.gate_count,
            "turn_relation_counts": self.turn_relation_counts,
            "opendrive_junction_candidates": list(self.opendrive_junction_candidates),
            "lanes": list(self.lane_ids),
            "gates": [gate.to_dict() for gate in self.gates],
        }


@dataclass(frozen=True)
class GeoJsonSummary:
    path: Path
    feature_count: int
    feature_type_counts: dict[str, int]
    geometry_type_counts: dict[str, int]
    junctions: tuple[GeoJsonJunction, ...]

    def target_for_opendrive_junction(self, opendrive_junction_id: str) -> GeoJsonJunction | None:
        matches = [
            junction
            for junction in self.junctions
            if opendrive_junction_id in junction.opendrive_junction_candidates
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def statistics(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "feature_count": self.feature_count,
            "feature_type_counts": self.feature_type_counts,
            "geometry_type_counts": self.geometry_type_counts,
            "junction_count": len(self.junctions),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistics": self.statistics(),
            "junctions": [junction.to_dict() for junction in self.junctions],
        }


def parse_geojson(path: Path, opendrive: OpenDriveSummary | None = None) -> GeoJsonSummary:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    features = data.get("features", [])
    feature_type_counts = Counter(
        feature.get("properties", {}).get("Type", "Unknown") for feature in features
    )
    geometry_type_counts = Counter(
        feature.get("geometry", {}).get("type", "Unknown") for feature in features
    )

    gate_features: dict[str, GateInfo] = {}
    for feature in features:
        properties = feature.get("properties", {})
        if properties.get("Type") != "Gate":
            continue
        gate_id = properties.get("Id")
        if not gate_id:
            continue
        gate_features[gate_id] = GateInfo(
            gate_id=gate_id,
            lane_id=_nested_id(properties.get("Lane")),
            turn_relation=properties.get("TurnRelation"),
            center=_centroid(feature.get("geometry", {}).get("coordinates")),
            signal_count=len(properties.get("Signals") or []),
        )

    candidate_map = _opendrive_candidates_by_connection_count(opendrive)
    junctions: list[GeoJsonJunction] = []
    for feature in features:
        properties = feature.get("properties", {})
        if properties.get("Type") != "Junction":
            continue
        junction_id = properties.get("Id")
        if not junction_id:
            continue
        lane_ids = tuple(
            item["Id"] for item in properties.get("Lanes", []) if isinstance(item, dict) and "Id" in item
        )
        gate_ids = tuple(
            item["Id"] for item in properties.get("Gates", []) if isinstance(item, dict) and "Id" in item
        )
        gates = tuple(gate_features[gate_id] for gate_id in gate_ids if gate_id in gate_features)
        junctions.append(
            GeoJsonJunction(
                junction_id=junction_id,
                center=_centroid(feature.get("geometry", {}).get("coordinates")),
                lane_ids=lane_ids,
                gate_ids=gate_ids,
                gates=gates,
                opendrive_junction_candidates=tuple(candidate_map.get(len(gate_ids), ())),
            )
        )

    return GeoJsonSummary(
        path=path,
        feature_count=len(features),
        feature_type_counts=dict(sorted(feature_type_counts.items())),
        geometry_type_counts=dict(sorted(geometry_type_counts.items())),
        junctions=tuple(junctions),
    )


def classify_gate_approach(
    junction_center: tuple[float, float] | None, gate_center: tuple[float, float] | None
) -> str | None:
    if junction_center is None or gate_center is None:
        return None
    dx = gate_center[0] - junction_center[0]
    dy = gate_center[1] - junction_center[1]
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


def _opendrive_candidates_by_connection_count(
    opendrive: OpenDriveSummary | None,
) -> dict[int, tuple[str, ...]]:
    if opendrive is None:
        return {}
    by_count: dict[int, list[str]] = {}
    for junction_id, junction in opendrive.junctions.items():
        by_count.setdefault(len(junction.connections), []).append(junction_id)
    return {count: tuple(sorted(ids)) for count, ids in by_count.items()}


def _nested_id(value: Any) -> str | None:
    if isinstance(value, dict):
        nested = value.get("Id")
        return str(nested) if nested is not None else None
    return None


def _centroid(coordinates: Any) -> tuple[float, float] | None:
    points = list(_iter_positions(coordinates))
    if not points:
        return None
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def _iter_positions(coordinates: Any) -> Iterable[tuple[float, float]]:
    if not isinstance(coordinates, list):
        return
    if len(coordinates) >= 2 and all(isinstance(value, (int, float)) for value in coordinates[:2]):
        yield (float(coordinates[0]), float(coordinates[1]))
        return
    for item in coordinates:
        yield from _iter_positions(item)


def _point_to_dict(point: tuple[float, float] | None) -> dict[str, float] | None:
    if point is None:
        return None
    return {"lon": point[0], "lat": point[1]}

