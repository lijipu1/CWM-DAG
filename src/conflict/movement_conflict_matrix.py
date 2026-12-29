from __future__ import annotations

import json
from itertools import combinations
import math
from pathlib import Path
from typing import Any

import sumolib

from src.network.metadata import write_json


def build_conflict_model(
    *,
    movement_map_path: Path,
    net_path: Path,
    output_matrix_path: Path,
    output_zones_path: Path,
) -> dict[str, Any]:
    movement_map = json.loads(Path(movement_map_path).read_text(encoding="utf-8"))
    net = sumolib.net.readNet(str(net_path), withInternal=True)
    movements = {row["movement"]: _movement_geometry(row, net) for row in movement_map["movements"]}
    movement_ids = list(movements)
    matrix = {
        a: {
            b: _empty_relation(a, b, same=(a == b))
            for b in movement_ids
        }
        for a in movement_ids
    }
    zones: list[dict[str, Any]] = []
    for a, b in combinations(movement_ids, 2):
        relation = _relation_for_pair(a, b, movements[a], movements[b])
        matrix[a][b] = relation
        matrix[b][a] = _mirror_relation(relation)
        if relation["conflict"]:
            zones.append(_zone_from_relation(relation, len(zones)))
    output = {
        "junction_id": "82",
        "movement_ids": movement_ids,
        "matrix": matrix,
        "summary": conflict_summary(matrix),
    }
    zones_output = {
        "junction_id": "82",
        "zone_count": len(zones),
        "zones": zones,
    }
    write_json(output_matrix_path, output)
    write_json(output_zones_path, zones_output)
    return {"matrix": output, "zones": zones_output}


def conflict_summary(matrix: dict[str, dict[str, Any]]) -> dict[str, int]:
    seen = set()
    counts = {
        "movement_count": len(matrix),
        "conflict_pair_count": 0,
        "trajectory_crossing_count": 0,
        "merge_count": 0,
        "shared_conflict_zone_count": 0,
    }
    for a, row in matrix.items():
        for b, relation in row.items():
            if a == b or tuple(sorted((a, b))) in seen:
                continue
            seen.add(tuple(sorted((a, b))))
            if relation["conflict"]:
                counts["conflict_pair_count"] += 1
            for key, count_key in (
                ("trajectory_crossing", "trajectory_crossing_count"),
                ("merge", "merge_count"),
                ("shared_conflict_zone", "shared_conflict_zone_count"),
            ):
                if key in relation["conflict_types"]:
                    counts[count_key] += 1
    return counts


def load_conflict_matrix(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def conflicting_movements(matrix: dict[str, Any], movement_id: str) -> set[str]:
    rows = matrix.get("matrix", matrix)
    return {
        other
        for other, relation in rows[movement_id].items()
        if other != movement_id and relation.get("conflict")
    }


def _movement_geometry(movement: dict[str, Any], net: Any) -> dict[str, Any]:
    internal_lanes = []
    shapes: list[dict[str, Any]] = []
    connection_paths: list[dict[str, Any]] = []
    for lane_id in movement.get("internal_lanes", []):
        if lane_id not in internal_lanes:
            internal_lanes.append(lane_id)

    for connection in movement.get("connection_lanes", []):
        path_offset = 0.0
        for lane_id in connection.get("internal_lanes", []):
            try:
                lane = net.getLane(lane_id)
                shape = [(float(x), float(y)) for x, y in lane.getShape()]
                lane_length = float(lane.getLength())
            except Exception:
                shape = []
                lane_length = 0.0
            if shape:
                shapes.append(
                    {
                        "lane_id": lane_id,
                        "shape": shape,
                        "lane_length_m": lane_length,
                        "path_offset_m": path_offset,
                        "incoming_lane": str(connection.get("from_lane") or ""),
                    }
                )
            path_offset += lane_length
        connection_paths.append(
            {
                "incoming_lane": str(connection.get("from_lane") or ""),
                "outgoing_lane": str(connection.get("to_lane") or ""),
                "internal_lanes": list(connection.get("internal_lanes", [])),
                "path_length_m": path_offset,
            }
        )

    # Old movement maps did not contain connection paths. Their geometry still
    # supports conflict detection, but intentionally carries no stop-line
    # distance so runtime scheduling falls back to its conservative window.
    if not shapes:
        for lane_id in internal_lanes:
            try:
                lane = net.getLane(lane_id)
                shape = [(float(x), float(y)) for x, y in lane.getShape()]
                lane_length = float(lane.getLength())
            except Exception:
                shape = []
                lane_length = 0.0
            if shape:
                shapes.append(
                    {
                        "lane_id": lane_id,
                        "shape": shape,
                        "lane_length_m": lane_length,
                        "path_offset_m": None,
                        "incoming_lane": "",
                    }
                )
    return {
        "movement": movement["movement"],
        "approach": movement["approach"],
        "turn": movement["turn"],
        "incoming_edge": movement["incoming_edge"],
        "outgoing_edge": movement["outgoing_edge"],
        "internal_lanes": internal_lanes,
        "shapes": shapes,
        "connection_paths": connection_paths,
    }


def _relation_for_pair(
    a: str,
    b: str,
    geom_a: dict[str, Any],
    geom_b: dict[str, Any],
) -> dict[str, Any]:
    shared_lanes = sorted(set(geom_a["internal_lanes"]) & set(geom_b["internal_lanes"]))
    crossing_points = _crossing_points(geom_a["shapes"], geom_b["shapes"])
    merge_points = _merge_points(
        geom_a["connection_paths"], geom_b["connection_paths"]
    )
    conflict_types = []
    if crossing_points:
        conflict_types.append("trajectory_crossing")
    if merge_points:
        conflict_types.append("merge")
    if shared_lanes:
        conflict_types.append("shared_conflict_zone")
    return {
        "movement_a": a,
        "movement_b": b,
        "conflict": bool(conflict_types),
        "conflict_types": conflict_types,
        "geometry_evidence": {
            "internal_lanes_a": geom_a["internal_lanes"],
            "internal_lanes_b": geom_b["internal_lanes"],
            "incoming_lanes_a": sorted(
                {
                    path["incoming_lane"]
                    for path in geom_a["connection_paths"]
                    if path["incoming_lane"]
                }
            ),
            "incoming_lanes_b": sorted(
                {
                    path["incoming_lane"]
                    for path in geom_b["connection_paths"]
                    if path["incoming_lane"]
                }
            ),
            "shared_internal_lanes": shared_lanes,
            "crossing_points": crossing_points,
            "merge_points": merge_points,
            "outgoing_edges": [geom_a["outgoing_edge"], geom_b["outgoing_edge"]],
        },
        "internal_lanes": sorted(set(geom_a["internal_lanes"]) | set(geom_b["internal_lanes"])),
    }


def _crossing_points(
    shapes_a: list[dict[str, Any]], shapes_b: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item_a in shapes_a:
        for item_b in shapes_b:
            if item_a["lane_id"] == item_b["lane_id"]:
                continue
            for p_index, (p1, p2) in enumerate(_segments(item_a["shape"])):
                for q_index, (q1, q2) in enumerate(_segments(item_b["shape"])):
                    point = _segment_intersection(p1, p2, q1, q2)
                    if point is not None:
                        rounded = {"x": round(point[0], 3), "y": round(point[1], 3)}
                        evidence = {
                            "lane_a": item_a["lane_id"],
                            "lane_b": item_b["lane_id"],
                            **rounded,
                        }
                        distance_a = _distance_from_stop_line(
                            item_a, segment_index=p_index, point=point
                        )
                        distance_b = _distance_from_stop_line(
                            item_b, segment_index=q_index, point=point
                        )
                        if distance_a is not None:
                            evidence["distance_from_stop_line_a_m"] = round(
                                distance_a, 3
                            )
                        if distance_b is not None:
                            evidence["distance_from_stop_line_b_m"] = round(
                                distance_b, 3
                            )
                        if item_a.get("incoming_lane"):
                            evidence["incoming_lanes_a"] = [item_a["incoming_lane"]]
                        if item_b.get("incoming_lane"):
                            evidence["incoming_lanes_b"] = [item_b["incoming_lane"]]
                        key = (
                            evidence["lane_a"],
                            evidence["lane_b"],
                            evidence["x"],
                            evidence["y"],
                            evidence.get("distance_from_stop_line_a_m"),
                            evidence.get("distance_from_stop_line_b_m"),
                            tuple(evidence.get("incoming_lanes_a", ())),
                            tuple(evidence.get("incoming_lanes_b", ())),
                        )
                        if key not in seen:
                            seen.add(key)
                            points.append(evidence)
    return points


def _distance_from_stop_line(
    item: dict[str, Any],
    *,
    segment_index: int,
    point: tuple[float, float],
) -> float | None:
    path_offset = item.get("path_offset_m")
    if path_offset is None:
        return None
    shape = item["shape"]
    geometric_total = sum(
        math.dist(start, end) for start, end in _segments(shape)
    )
    distance_on_shape = sum(
        math.dist(start, end)
        for start, end in _segments(shape)[:segment_index]
    ) + math.dist(shape[segment_index], point)
    lane_length = float(item.get("lane_length_m", geometric_total))
    if geometric_total > 1.0e-9 and lane_length > 0.0:
        distance_on_shape *= lane_length / geometric_total
    return float(path_offset) + distance_on_shape


def _merge_points(
    paths_a: list[dict[str, Any]], paths_b: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for path_a in paths_a:
        for path_b in paths_b:
            outgoing_lane = str(path_a.get("outgoing_lane") or "")
            if not outgoing_lane or outgoing_lane != path_b.get("outgoing_lane"):
                continue
            points.append(
                {
                    "outgoing_lane": outgoing_lane,
                    "distance_from_stop_line_a_m": round(
                        float(path_a["path_length_m"]), 3
                    ),
                    "distance_from_stop_line_b_m": round(
                        float(path_b["path_length_m"]), 3
                    ),
                    "incoming_lanes_a": [path_a["incoming_lane"]],
                    "incoming_lanes_b": [path_b["incoming_lane"]],
                }
            )
    return points


def _segments(shape: list[tuple[float, float]]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return list(zip(shape, shape[1:], strict=False))


def _segment_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    if _within(px, py, p1, p2) and _within(px, py, q1, q2):
        return (px, py)
    return None


def _within(x: float, y: float, a: tuple[float, float], b: tuple[float, float]) -> bool:
    eps = 1e-6
    return (
        min(a[0], b[0]) - eps <= x <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= y <= max(a[1], b[1]) + eps
    )


def _empty_relation(a: str, b: str, *, same: bool) -> dict[str, Any]:
    return {
        "movement_a": a,
        "movement_b": b,
        "conflict": same,
        "conflict_types": ["same_movement"] if same else [],
        "geometry_evidence": {},
        "internal_lanes": [],
    }


def _mirror_relation(relation: dict[str, Any]) -> dict[str, Any]:
    mirrored = dict(relation)
    mirrored["movement_a"] = relation["movement_b"]
    mirrored["movement_b"] = relation["movement_a"]
    evidence = dict(relation["geometry_evidence"])
    if evidence:
        evidence["internal_lanes_a"], evidence["internal_lanes_b"] = (
            evidence.get("internal_lanes_b", []),
            evidence.get("internal_lanes_a", []),
        )
        evidence["incoming_lanes_a"], evidence["incoming_lanes_b"] = (
            evidence.get("incoming_lanes_b", []),
            evidence.get("incoming_lanes_a", []),
        )
        evidence["crossing_points"] = [
            _mirror_crossing_point(point)
            for point in evidence.get("crossing_points", [])
        ]
        evidence["merge_points"] = [
            _mirror_crossing_point(point)
            for point in evidence.get("merge_points", [])
        ]
    mirrored["geometry_evidence"] = evidence
    return mirrored


def _mirror_crossing_point(point: dict[str, Any]) -> dict[str, Any]:
    mirrored = dict(point)
    if "lane_a" in point or "lane_b" in point:
        mirrored["lane_a"] = point.get("lane_b")
        mirrored["lane_b"] = point.get("lane_a")
    for field_a, field_b in (
        ("distance_from_stop_line_a_m", "distance_from_stop_line_b_m"),
        ("incoming_lanes_a", "incoming_lanes_b"),
    ):
        if field_a in point or field_b in point:
            mirrored[field_a] = point.get(field_b)
            mirrored[field_b] = point.get(field_a)
    return mirrored


def _zone_from_relation(relation: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "zone_id": f"cz_{index:03d}",
        "movements": [relation["movement_a"], relation["movement_b"]],
        "conflict_types": relation["conflict_types"],
        "internal_lanes": relation["internal_lanes"],
        "geometry_evidence": relation["geometry_evidence"],
    }
