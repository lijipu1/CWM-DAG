from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import xml.etree.ElementTree as ET


def issued_icv_control(row: Mapping[str, Any]) -> bool:
    """Count the existing right-of-way signal and accepted longitudinal commands from CGC."""
    if row.get("vehicle_type") != "ICV":
        return False
    if row.get("control_mode") != "SUMO_NATIVE":
        return True
    # SUMO can enforce native yield rules and accept setSpeed in the same step.
    # A negative setSpeed releases longitudinal control. Old records have no execution status.
    return row.get("speed_command_status") == "accepted" and float(row["commanded_speed"]) >= 0.0


@dataclass(frozen=True)
class SurrogateConflict:
    ego_id: str
    foe_id: str
    begin: float
    end: float
    minimum_ttc_seconds: float | None
    minimum_pet_seconds: float | None
    maximum_drac_mps2: float | None
    minimum_ttc_time: float | None = None
    minimum_ttc_type: int | None = None
    minimum_pet_time: float | None = None
    minimum_pet_type: int | None = None
    maximum_drac_time: float | None = None
    maximum_drac_type: int | None = None


@dataclass(frozen=True)
class GeometryConflictPassage:
    vehicle_id: str
    movement_id: str
    incoming_lane_id: str
    point_distance_m: float
    entry_time: float
    exit_time: float


@dataclass(frozen=True)
class GeometryPETSummary:
    minimum_pet_seconds: float | None
    minimum_pair_ids: tuple[str, str] | None
    resolved_pair_count: int
    minimum_pair_evidence: Mapping[str, object] | None


class GeometryPETCalculator:
    """Recompute executed PET at mapped lane-centerline conflict points."""

    def __init__(
        self,
        *,
        movement_map: Mapping[str, Any],
        conflict_matrix: Mapping[str, Any],
        net_path: Path,
        longitudinal_clearance_buffer_m: float = 0.5,
    ) -> None:
        if longitudinal_clearance_buffer_m < 0.0:
            raise ValueError("Geometry PET clearance buffer must be non-negative.")
        self.movement_by_id = {
            str(item["movement"]): item
            for item in movement_map.get("movements", ())
            if isinstance(item, Mapping) and item.get("movement")
        }
        self.conflict_matrix = dict(conflict_matrix)
        self.lane_lengths = _lane_lengths(Path(net_path))
        self.longitudinal_clearance_buffer_m = float(
            longitudinal_clearance_buffer_m
        )

    def pair_pet(
        self,
        left_id: str,
        right_id: str,
        *,
        trajectories: Mapping[str, Sequence[Mapping[str, Any]]],
        vehicle_lengths: Mapping[str, float] | None = None,
        vehicle_widths: Mapping[str, float] | None = None,
    ) -> tuple[float | None, dict[str, object]]:
        left_rows = trajectories.get(left_id, ())
        right_rows = trajectories.get(right_id, ())
        times = [
            float(row["simulation_time"])
            for row in (*left_rows, *right_rows)
            if row.get("simulation_time") is not None
        ]
        encounter = SurrogateConflict(
            ego_id=str(left_id),
            foe_id=str(right_id),
            begin=min(times, default=0.0),
            end=max(times, default=0.0),
            minimum_ttc_seconds=None,
            minimum_pet_seconds=None,
            maximum_drac_mps2=None,
        )
        return _geometry_pet_for_encounter(
            encounter,
            trajectories=trajectories,
            movement_by_id=self.movement_by_id,
            conflict_matrix=self.conflict_matrix,
            lane_lengths=self.lane_lengths,
            vehicle_lengths=vehicle_lengths or {},
            vehicle_widths=vehicle_widths or {},
            longitudinal_clearance_buffer_m=(
                self.longitudinal_clearance_buffer_m
            ),
        )

    def minimum_pet(
        self,
        *,
        trajectories: Mapping[str, Sequence[Mapping[str, Any]]],
        vehicle_lengths: Mapping[str, float] | None = None,
        vehicle_widths: Mapping[str, float] | None = None,
    ) -> GeometryPETSummary:
        vehicle_ids = tuple(sorted(trajectories))
        resolved: list[
            tuple[float, str, str, dict[str, object]]
        ] = []
        matrix = self.conflict_matrix.get("matrix", self.conflict_matrix)
        for left_index, left_id in enumerate(vehicle_ids):
            left_movement = _movement_id(trajectories[left_id])
            if not left_movement:
                continue
            for right_id in vehicle_ids[left_index + 1 :]:
                right_movement = _movement_id(trajectories[right_id])
                relation = matrix.get(left_movement, {}).get(
                    right_movement, {}
                )
                if (
                    not right_movement
                    or left_movement == right_movement
                    or not relation.get("conflict")
                ):
                    continue
                pet, evidence = self.pair_pet(
                    left_id,
                    right_id,
                    trajectories=trajectories,
                    vehicle_lengths=vehicle_lengths,
                    vehicle_widths=vehicle_widths,
                )
                if pet is not None:
                    resolved.append((float(pet), left_id, right_id, evidence))
        if not resolved:
            return GeometryPETSummary(None, None, 0, None)
        pet, left_id, right_id, evidence = min(resolved, key=lambda row: row[:3])
        return GeometryPETSummary(
            minimum_pet_seconds=pet,
            minimum_pair_ids=(left_id, right_id),
            resolved_pair_count=len(resolved),
            minimum_pair_evidence=evidence,
        )


def summarize_sumo_ssm(
    path: Path,
    *,
    vehicle_types: Mapping[str, str] | None = None,
    critical_ttc_seconds: float = 1.5,
    critical_pet_seconds: float = 1.0,
    critical_drac_mps2: float = 3.0,
    begin_time: float | None = None,
    end_time: float | None = None,
    icv_control_start_times: Mapping[str, float] | None = None,
    control_effect_delay_seconds: float = 0.0,
    icv_control_mapping_complete: bool = False,
) -> dict[str, object]:
    """Parse and de-duplicate unmodified SUMO SSM encounters."""

    path = Path(path)
    raw_conflicts = _parse_conflicts(path) if path.is_file() else []
    conflicts = _time_filtered(
        _merge_duplicate_encounters(raw_conflicts), begin_time, end_time
    )
    summary = _summarize_conflicts(
        conflicts,
        vehicle_types=vehicle_types or {},
        critical_ttc_seconds=critical_ttc_seconds,
        critical_pet_seconds=critical_pet_seconds,
        critical_drac_mps2=critical_drac_mps2,
        begin_time=begin_time,
        end_time=end_time,
    )
    summary.update(
        _control_relevance_summary(
            conflicts,
            vehicle_types=vehicle_types or {},
            critical_ttc_seconds=critical_ttc_seconds,
            critical_pet_seconds=critical_pet_seconds,
            critical_drac_mps2=critical_drac_mps2,
            icv_control_start_times=icv_control_start_times,
            control_effect_delay_seconds=control_effect_delay_seconds,
            icv_control_mapping_complete=icv_control_mapping_complete,
        )
    )
    summary.update(
        {
            "schema_version": "sumo_ssm_summary_v2",
            "source_file": str(path),
            "source_exists": path.is_file(),
            "raw_conflict_record_count": len(raw_conflicts),
        }
    )
    return summary


def summarize_geometry_validated_ssm(
    ssm_path: Path,
    *,
    trajectory_path: Path,
    movement_map_path: Path,
    conflict_matrix_path: Path,
    net_path: Path,
    vehicle_types: Mapping[str, str] | None = None,
    vehicle_lengths: Mapping[str, float] | None = None,
    vehicle_widths: Mapping[str, float] | None = None,
    critical_ttc_seconds: float = 1.5,
    critical_pet_seconds: float = 1.0,
    critical_drac_mps2: float = 3.0,
    begin_time: float | None = None,
    end_time: float | None = None,
    longitudinal_clearance_buffer_m: float = 0.5,
    icv_control_start_times: Mapping[str, float] | None = None,
    control_effect_delay_seconds: float = 0.0,
    icv_control_mapping_complete: bool = False,
) -> dict[str, object]:
    """Validate SUMO crossing PET against observed lane-level passage times.

    SUMO SSM remains available verbatim under ``raw_sumo_ssm``. For a mapped
    crossing or merge, PET is recomputed at the actual lane-centerline conflict
    point from front/rear bumper passage times. If geometry cannot be resolved,
    the original SUMO PET is retained conservatively.
    """

    types = vehicle_types or {}
    raw_summary = summarize_sumo_ssm(
        ssm_path,
        vehicle_types=types,
        critical_ttc_seconds=critical_ttc_seconds,
        critical_pet_seconds=critical_pet_seconds,
        critical_drac_mps2=critical_drac_mps2,
        begin_time=begin_time,
        end_time=end_time,
        icv_control_start_times=icv_control_start_times,
        control_effect_delay_seconds=control_effect_delay_seconds,
        icv_control_mapping_complete=icv_control_mapping_complete,
    )
    paths = {
        "trajectory": Path(trajectory_path),
        "movement_map": Path(movement_map_path),
        "conflict_matrix": Path(conflict_matrix_path),
        "net": Path(net_path),
    }
    if not all(path.is_file() for path in paths.values()):
        return {
            **raw_summary,
            "schema_version": "geometry_validated_ssm_v2",
            "geometry_validation_available": False,
            "geometry_validation_error": "missing_geometry_input",
            "raw_sumo_ssm": raw_summary,
        }

    movement_map = _read_json(paths["movement_map"])
    conflict_matrix = _read_json(paths["conflict_matrix"])
    trajectories = _read_trajectories(paths["trajectory"])
    lane_lengths = _lane_lengths(paths["net"])
    movement_by_id = {
        str(item["movement"]): item
        for item in movement_map.get("movements", ())
        if isinstance(item, Mapping) and item.get("movement")
    }
    lengths = vehicle_lengths or {}
    widths = vehicle_widths or {}
    validated: list[SurrogateConflict] = []
    evidence_rows: list[dict[str, object]] = []
    for item in raw_summary.get("encounters", ()):
        if not isinstance(item, Mapping):
            continue
        encounter = SurrogateConflict(**item)
        geometry_pet, evidence = _geometry_pet_for_encounter(
            encounter,
            trajectories=trajectories,
            movement_by_id=movement_by_id,
            conflict_matrix=conflict_matrix,
            lane_lengths=lane_lengths,
            vehicle_lengths=lengths,
            vehicle_widths=widths,
            longitudinal_clearance_buffer_m=longitudinal_clearance_buffer_m,
        )
        effective_pet = (
            geometry_pet
            if geometry_pet is not None
            else encounter.minimum_pet_seconds
        )
        evidence["raw_sumo_pet_seconds"] = encounter.minimum_pet_seconds
        evidence["raw_sumo_pet_time"] = encounter.minimum_pet_time
        evidence["raw_sumo_pet_type"] = encounter.minimum_pet_type
        evidence["effective_pet_seconds"] = effective_pet
        evidence["pet_source"] = (
            "lane_geometry" if geometry_pet is not None else "raw_sumo_fallback"
        )
        evidence_rows.append(evidence)
        validated.append(
            SurrogateConflict(
                ego_id=encounter.ego_id,
                foe_id=encounter.foe_id,
                begin=encounter.begin,
                end=encounter.end,
                minimum_ttc_seconds=encounter.minimum_ttc_seconds,
                minimum_pet_seconds=effective_pet,
                maximum_drac_mps2=encounter.maximum_drac_mps2,
                minimum_ttc_time=encounter.minimum_ttc_time,
                minimum_ttc_type=encounter.minimum_ttc_type,
                minimum_pet_time=(
                    _geometry_pet_resolution_time(evidence)
                    if geometry_pet is not None
                    else encounter.minimum_pet_time
                ),
                minimum_pet_type=encounter.minimum_pet_type,
                maximum_drac_time=encounter.maximum_drac_time,
                maximum_drac_type=encounter.maximum_drac_type,
            )
        )

    summary = _summarize_conflicts(
        validated,
        vehicle_types=types,
        critical_ttc_seconds=critical_ttc_seconds,
        critical_pet_seconds=critical_pet_seconds,
        critical_drac_mps2=critical_drac_mps2,
        begin_time=begin_time,
        end_time=end_time,
    )
    summary.update(
        _control_relevance_summary(
            validated,
            vehicle_types=types,
            critical_ttc_seconds=critical_ttc_seconds,
            critical_pet_seconds=critical_pet_seconds,
            critical_drac_mps2=critical_drac_mps2,
            icv_control_start_times=icv_control_start_times,
            control_effect_delay_seconds=control_effect_delay_seconds,
            icv_control_mapping_complete=icv_control_mapping_complete,
        )
    )
    geometry_count = sum(
        bool(row.get("geometry_pet_available")) for row in evidence_rows
    )
    summary.update(
        {
            "schema_version": "geometry_validated_ssm_v2",
            "source_file": str(Path(ssm_path)),
            "source_exists": Path(ssm_path).is_file(),
            "raw_conflict_record_count": raw_summary["raw_conflict_record_count"],
            "geometry_validation_available": True,
            "geometry_validated_encounter_count": geometry_count,
            "raw_sumo_fallback_encounter_count": len(evidence_rows) - geometry_count,
            "geometry_evidence": evidence_rows,
            "raw_sumo_ssm": raw_summary,
        }
    )
    return summary


def _geometry_pet_for_encounter(
    encounter: SurrogateConflict,
    *,
    trajectories: Mapping[str, Sequence[Mapping[str, Any]]],
    movement_by_id: Mapping[str, Mapping[str, Any]],
    conflict_matrix: Mapping[str, Any],
    lane_lengths: Mapping[str, float],
    vehicle_lengths: Mapping[str, float],
    vehicle_widths: Mapping[str, float],
    longitudinal_clearance_buffer_m: float,
) -> tuple[float | None, dict[str, object]]:
    evidence: dict[str, object] = {
        "ego_id": encounter.ego_id,
        "foe_id": encounter.foe_id,
        "geometry_pet_available": False,
        "points": [],
    }
    ego_rows = trajectories.get(encounter.ego_id, ())
    foe_rows = trajectories.get(encounter.foe_id, ())
    ego_movement_id = _movement_id(ego_rows)
    foe_movement_id = _movement_id(foe_rows)
    evidence.update(
        {"ego_movement_id": ego_movement_id, "foe_movement_id": foe_movement_id}
    )
    if not ego_rows or not foe_rows or not ego_movement_id or not foe_movement_id:
        evidence["unavailable_reason"] = "missing_trajectory_or_movement"
        return None, evidence
    if ego_movement_id == foe_movement_id:
        evidence["unavailable_reason"] = "longitudinal_same_movement"
        return None, evidence
    ego_movement = movement_by_id.get(ego_movement_id)
    foe_movement = movement_by_id.get(foe_movement_id)
    rows = conflict_matrix.get("matrix", conflict_matrix)
    relation = rows.get(ego_movement_id, {}).get(foe_movement_id, {})
    if not ego_movement or not foe_movement or not relation.get("conflict"):
        evidence["unavailable_reason"] = "unmapped_movement_pair"
        return None, evidence
    ego_incoming_lane = _incoming_lane(ego_rows, ego_movement)
    foe_incoming_lane = _incoming_lane(foe_rows, foe_movement)
    evidence.update(
        {
            "ego_incoming_lane_id": ego_incoming_lane,
            "foe_incoming_lane_id": foe_incoming_lane,
        }
    )
    if not ego_incoming_lane or not foe_incoming_lane:
        evidence["unavailable_reason"] = "incoming_lane_unresolved"
        return None, evidence

    geometry = relation.get("geometry_evidence", {})
    points = [
        ("crossing", point)
        for point in geometry.get("crossing_points", ())
        if isinstance(point, Mapping)
    ] + [
        ("merge", point)
        for point in geometry.get("merge_points", ())
        if isinstance(point, Mapping)
    ]
    point_pets: list[float] = []
    point_rows: list[dict[str, object]] = []
    ego_length = max(0.1, float(vehicle_lengths.get(encounter.ego_id, 5.0)))
    foe_length = max(0.1, float(vehicle_lengths.get(encounter.foe_id, 5.0)))
    ego_width = max(0.1, float(vehicle_widths.get(encounter.ego_id, 1.8)))
    foe_width = max(0.1, float(vehicle_widths.get(encounter.foe_id, 1.8)))
    for point_type, point in points:
        if not _point_applies(point, ego_incoming_lane, foe_incoming_lane):
            continue
        ego_distance = _float(point.get("distance_from_stop_line_a_m"))
        foe_distance = _float(point.get("distance_from_stop_line_b_m"))
        if ego_distance is None or foe_distance is None:
            continue
        outgoing_lane = str(point.get("outgoing_lane", ""))
        ego_path = _connection_path(
            ego_movement,
            incoming_lane=ego_incoming_lane,
            point_lane=str(point.get("lane_a", "")),
            outgoing_lane=outgoing_lane,
        )
        foe_path = _connection_path(
            foe_movement,
            incoming_lane=foe_incoming_lane,
            point_lane=str(point.get("lane_b", "")),
            outgoing_lane=outgoing_lane,
        )
        ego_passage = _passage_at_point(
            encounter.ego_id,
            ego_movement_id,
            ego_incoming_lane,
            ego_rows,
            ego_movement,
            ego_path,
            lane_lengths,
            point_distance=ego_distance,
            own_length=ego_length,
            crossing_width=foe_width,
            clearance_buffer=longitudinal_clearance_buffer_m,
        )
        foe_passage = _passage_at_point(
            encounter.foe_id,
            foe_movement_id,
            foe_incoming_lane,
            foe_rows,
            foe_movement,
            foe_path,
            lane_lengths,
            point_distance=foe_distance,
            own_length=foe_length,
            crossing_width=ego_width,
            clearance_buffer=longitudinal_clearance_buffer_m,
        )
        point_evidence: dict[str, object] = {
            "point_type": point_type,
            "x": point.get("x"),
            "y": point.get("y"),
            "ego_point_distance_m": ego_distance,
            "foe_point_distance_m": foe_distance,
            "ego_passage": asdict(ego_passage) if ego_passage else None,
            "foe_passage": asdict(foe_passage) if foe_passage else None,
        }
        if ego_passage and foe_passage:
            pet = _interval_pet(
                (ego_passage.entry_time, ego_passage.exit_time),
                (foe_passage.entry_time, foe_passage.exit_time),
            )
            point_evidence["pet_seconds"] = pet
            point_pets.append(pet)
        point_rows.append(point_evidence)
    evidence["points"] = point_rows
    if not point_pets:
        evidence["unavailable_reason"] = "applicable_conflict_point_unresolved"
        return None, evidence
    geometry_pet = min(point_pets)
    evidence["geometry_pet_available"] = True
    evidence["geometry_pet_seconds"] = geometry_pet
    return geometry_pet, evidence


def _passage_at_point(
    vehicle_id: str,
    movement_id: str,
    incoming_lane_id: str,
    rows: Sequence[Mapping[str, Any]],
    movement: Mapping[str, Any],
    internal_path: tuple[str, ...] | None,
    lane_lengths: Mapping[str, float],
    *,
    point_distance: float,
    own_length: float,
    crossing_width: float,
    clearance_buffer: float,
) -> GeometryConflictPassage | None:
    if internal_path is None:
        return None
    offsets: dict[str, float] = {}
    path_length = 0.0
    for lane_id in internal_path:
        offsets[lane_id] = path_length
        if lane_id not in lane_lengths:
            return None
        path_length += lane_lengths[lane_id]
    progress: list[tuple[float, float]] = []
    outgoing_edge = str(movement.get("outgoing_edge", ""))
    for row in rows:
        time_value = _float(row.get("simulation_time"))
        if time_value is None:
            continue
        lane_id = str(row.get("lane_id", ""))
        edge_id = str(row.get("edge_id", ""))
        lane_position = _float(row.get("lane_position"))
        distance_to_line = _float(row.get("distance_to_stop_line"))
        value: float | None = None
        if lane_id == incoming_lane_id and distance_to_line is not None:
            value = -distance_to_line
        elif lane_id in offsets and lane_position is not None:
            value = offsets[lane_id] + lane_position
        elif edge_id == outgoing_edge and lane_position is not None:
            value = path_length + lane_position
        if value is not None:
            progress.append((time_value, value))
    progress.sort()
    if not progress:
        return None
    half_crossing_width = 0.5 * crossing_width
    entry_progress = point_distance - half_crossing_width
    exit_progress = (
        point_distance + own_length + half_crossing_width + clearance_buffer
    )
    entry_time = _crossing_time(progress, entry_progress)
    exit_time = _crossing_time(progress, exit_progress)
    if entry_time is None or exit_time is None:
        return None
    return GeometryConflictPassage(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        incoming_lane_id=incoming_lane_id,
        point_distance_m=point_distance,
        entry_time=entry_time,
        exit_time=max(entry_time, exit_time),
    )


def _crossing_time(
    progress: Sequence[tuple[float, float]], threshold: float
) -> float | None:
    previous: tuple[float, float] | None = None
    for time_value, distance in progress:
        if distance >= threshold:
            if previous is None:
                return time_value
            previous_time, previous_distance = previous
            if distance <= previous_distance + 1.0e-9:
                return time_value
            fraction = (threshold - previous_distance) / (distance - previous_distance)
            return previous_time + fraction * (time_value - previous_time)
        if previous is None or distance >= previous[1]:
            previous = (time_value, distance)
    return None


def _interval_pet(a: tuple[float, float], b: tuple[float, float]) -> float:
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0.0


def _point_applies(
    point: Mapping[str, Any], ego_lane: str, foe_lane: str
) -> bool:
    ego_lanes = tuple(str(value) for value in point.get("incoming_lanes_a", ()))
    foe_lanes = tuple(str(value) for value in point.get("incoming_lanes_b", ()))
    return (not ego_lanes or ego_lane in ego_lanes) and (
        not foe_lanes or foe_lane in foe_lanes
    )


def _connection_path(
    movement: Mapping[str, Any],
    *,
    incoming_lane: str,
    point_lane: str,
    outgoing_lane: str,
) -> tuple[str, ...] | None:
    candidates: list[tuple[str, ...]] = []
    for connection in movement.get("connection_lanes", ()):
        if not isinstance(connection, Mapping):
            continue
        if str(connection.get("from_lane", "")) != incoming_lane:
            continue
        path = tuple(str(value) for value in connection.get("internal_lanes", ()))
        if point_lane and point_lane not in path:
            continue
        if outgoing_lane and str(connection.get("to_lane", "")) != outgoing_lane:
            continue
        if path and path not in candidates:
            candidates.append(path)
    return candidates[0] if len(candidates) == 1 else None


def _incoming_lane(
    rows: Sequence[Mapping[str, Any]], movement: Mapping[str, Any]
) -> str | None:
    connection_lanes = {
        str(item.get("from_lane", ""))
        for item in movement.get("connection_lanes", ())
        if isinstance(item, Mapping) and item.get("from_lane")
    }
    observed = [
        str(row.get("lane_id", ""))
        for row in rows
        if str(row.get("lane_id", "")) in connection_lanes
    ]
    return observed[-1] if observed else None


def _movement_id(rows: Sequence[Mapping[str, Any]]) -> str | None:
    return next(
        (str(row["movement_id"]) for row in rows if row.get("movement_id")), None
    )


def _read_trajectories(
    path: Path,
) -> dict[str, list[dict[str, str]]]:
    trajectories: dict[str, list[dict[str, str]]] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            vehicle_id = str(row.get("vehicle_id", ""))
            if vehicle_id:
                trajectories.setdefault(vehicle_id, []).append(row)
    return trajectories


def _lane_lengths(path: Path) -> dict[str, float]:
    return {
        str(node.attrib["id"]): float(node.attrib["length"])
        for node in ET.parse(path).getroot().iter("lane")
        if node.attrib.get("id") and _float(node.attrib.get("length")) is not None
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _parse_conflicts(path: Path) -> list[SurrogateConflict]:
    root = ET.parse(path).getroot()
    parsed: list[SurrogateConflict] = []
    for node in root.iter("conflict"):
        ego_id = str(node.attrib.get("ego", ""))
        foe_id = str(node.attrib.get("foe", ""))
        if not ego_id or not foe_id:
            continue
        minimum_ttc, minimum_ttc_time, minimum_ttc_type = _measure_details(
            node, "minTTC"
        )
        minimum_pet, minimum_pet_time, minimum_pet_type = _measure_details(
            node, "PET"
        )
        maximum_drac, maximum_drac_time, maximum_drac_type = _measure_details(
            node, "maxDRAC"
        )
        parsed.append(
            SurrogateConflict(
                ego_id=ego_id,
                foe_id=foe_id,
                begin=_float(node.attrib.get("begin"), default=0.0) or 0.0,
                end=_float(node.attrib.get("end"), default=0.0) or 0.0,
                minimum_ttc_seconds=minimum_ttc,
                minimum_pet_seconds=minimum_pet,
                maximum_drac_mps2=maximum_drac,
                minimum_ttc_time=minimum_ttc_time,
                minimum_ttc_type=minimum_ttc_type,
                minimum_pet_time=minimum_pet_time,
                minimum_pet_type=minimum_pet_type,
                maximum_drac_time=maximum_drac_time,
                maximum_drac_type=maximum_drac_type,
            )
        )
    return parsed


def _measure(node: ET.Element, tag: str) -> float | None:
    return _measure_details(node, tag)[0]


def _measure_details(
    node: ET.Element, tag: str
) -> tuple[float | None, float | None, int | None]:
    child = node.find(tag)
    if child is None:
        return None, None, None
    type_value = _float(child.attrib.get("type"))
    return (
        _float(child.attrib.get("value")),
        _float(child.attrib.get("time")),
        int(type_value) if type_value is not None else None,
    )


def _merge_duplicate_encounters(
    conflicts: Iterable[SurrogateConflict], *, merge_gap_seconds: float = 0.5
) -> list[SurrogateConflict]:
    by_pair: dict[tuple[str, str], list[SurrogateConflict]] = {}
    for item in conflicts:
        by_pair.setdefault(tuple(sorted((item.ego_id, item.foe_id))), []).append(item)
    merged: list[SurrogateConflict] = []
    for pair, items in sorted(by_pair.items()):
        items.sort(key=lambda item: (item.begin, item.end, item.ego_id))
        current: list[SurrogateConflict] = []
        current_end = -math.inf
        for item in items:
            if current and item.begin > current_end + merge_gap_seconds:
                merged.append(_merge_group(pair, current))
                current = []
                current_end = -math.inf
            current.append(item)
            current_end = max(current_end, item.end)
        if current:
            merged.append(_merge_group(pair, current))
    return sorted(merged, key=lambda item: (item.begin, item.ego_id, item.foe_id))


def _merge_group(
    pair: tuple[str, str], items: list[SurrogateConflict]
) -> SurrogateConflict:
    minimum_ttc = _extreme_measure(
        items,
        value_field="minimum_ttc_seconds",
        time_field="minimum_ttc_time",
        type_field="minimum_ttc_type",
        minimum=True,
    )
    minimum_pet = _extreme_measure(
        items,
        value_field="minimum_pet_seconds",
        time_field="minimum_pet_time",
        type_field="minimum_pet_type",
        minimum=True,
    )
    maximum_drac = _extreme_measure(
        items,
        value_field="maximum_drac_mps2",
        time_field="maximum_drac_time",
        type_field="maximum_drac_type",
        minimum=False,
    )
    return SurrogateConflict(
        ego_id=pair[0],
        foe_id=pair[1],
        begin=min(item.begin for item in items),
        end=max(item.end for item in items),
        minimum_ttc_seconds=minimum_ttc[0],
        minimum_pet_seconds=minimum_pet[0],
        maximum_drac_mps2=maximum_drac[0],
        minimum_ttc_time=minimum_ttc[1],
        minimum_ttc_type=minimum_ttc[2],
        minimum_pet_time=minimum_pet[1],
        minimum_pet_type=minimum_pet[2],
        maximum_drac_time=maximum_drac[1],
        maximum_drac_type=maximum_drac[2],
    )


def _extreme_measure(
    items: Sequence[SurrogateConflict],
    *,
    value_field: str,
    time_field: str,
    type_field: str,
    minimum: bool,
) -> tuple[float | None, float | None, int | None]:
    candidates = [
        item
        for item in items
        if (value := getattr(item, value_field)) is not None
        and math.isfinite(float(value))
    ]
    if not candidates:
        return None, None, None
    selected = (min if minimum else max)(
        candidates,
        key=lambda item: float(getattr(item, value_field)),
    )
    return (
        float(getattr(selected, value_field)),
        getattr(selected, time_field),
        getattr(selected, type_field),
    )


def _time_filtered(
    conflicts: Iterable[SurrogateConflict],
    begin_time: float | None,
    end_time: float | None,
) -> list[SurrogateConflict]:
    return [
        item
        for item in conflicts
        if (begin_time is None or item.begin >= begin_time)
        and (end_time is None or item.begin < end_time)
    ]


def _summarize_conflicts(
    conflicts: Sequence[SurrogateConflict],
    *,
    vehicle_types: Mapping[str, str],
    critical_ttc_seconds: float,
    critical_pet_seconds: float,
    critical_drac_mps2: float,
    begin_time: float | None,
    end_time: float | None,
) -> dict[str, object]:
    critical_ttc = [
        item
        for item in conflicts
        if item.minimum_ttc_seconds is not None
        and item.minimum_ttc_seconds < critical_ttc_seconds
    ]
    critical_pet = [
        item
        for item in conflicts
        if item.minimum_pet_seconds is not None
        and item.minimum_pet_seconds < critical_pet_seconds
    ]
    critical_drac = [
        item
        for item in conflicts
        if item.maximum_drac_mps2 is not None
        and item.maximum_drac_mps2 > critical_drac_mps2
    ]
    critical = {
        _encounter_identity(item)
        for item in (*critical_ttc, *critical_pet, *critical_drac)
    }
    icv_conflicts = [
        item
        for item in conflicts
        if vehicle_types.get(item.ego_id) == "ICV"
        or vehicle_types.get(item.foe_id) == "ICV"
    ]
    return {
        "unique_encounter_count": len(conflicts),
        "icv_involved_encounter_count": len(icv_conflicts),
        "critical_ttc_conflict_count": len(critical_ttc),
        "critical_pet_conflict_count": len(critical_pet),
        "critical_drac_conflict_count": len(critical_drac),
        "critical_encounter_count": len(critical),
        "icv_involved_critical_encounter_count": sum(
            _encounter_identity(item) in critical for item in icv_conflicts
        ),
        "minimum_ttc_seconds": _minimum(
            item.minimum_ttc_seconds for item in conflicts
        ),
        "minimum_pet_seconds": _minimum(
            item.minimum_pet_seconds for item in conflicts
        ),
        "maximum_drac_mps2": _maximum(
            item.maximum_drac_mps2 for item in conflicts
        ),
        "thresholds": {
            "critical_ttc_seconds": critical_ttc_seconds,
            "critical_pet_seconds": critical_pet_seconds,
            "critical_drac_mps2": critical_drac_mps2,
        },
        "time_window": {"begin": begin_time, "end": end_time},
        "encounters": [asdict(item) for item in conflicts],
    }


def _control_relevance_summary(
    conflicts: Sequence[SurrogateConflict],
    *,
    vehicle_types: Mapping[str, str],
    critical_ttc_seconds: float,
    critical_pet_seconds: float,
    critical_drac_mps2: float,
    icv_control_start_times: Mapping[str, float] | None,
    control_effect_delay_seconds: float,
    icv_control_mapping_complete: bool,
) -> dict[str, object]:
    if control_effect_delay_seconds < 0.0:
        raise ValueError("Control-effect delay must be non-negative.")
    mapping_available = icv_control_start_times is not None
    control_starts = icv_control_start_times or {}
    encounter_classification: dict[
        tuple[str, str, float, float], str
    ] = {}
    measure_rows: list[dict[str, object]] = []
    for encounter in conflicts:
        icv_ids = tuple(
            vehicle_id
            for vehicle_id in (encounter.ego_id, encounter.foe_id)
            if vehicle_types.get(vehicle_id) == "ICV"
        )
        if not icv_ids:
            continue
        critical_measures = (
            (
                "TTC",
                encounter.minimum_ttc_seconds,
                encounter.minimum_ttc_time,
                encounter.minimum_ttc_type,
                critical_ttc_seconds,
                (
                    encounter.minimum_ttc_seconds is not None
                    and encounter.minimum_ttc_seconds < critical_ttc_seconds
                ),
            ),
            (
                "PET",
                encounter.minimum_pet_seconds,
                encounter.minimum_pet_time,
                encounter.minimum_pet_type,
                critical_pet_seconds,
                (
                    encounter.minimum_pet_seconds is not None
                    and encounter.minimum_pet_seconds < critical_pet_seconds
                ),
            ),
            (
                "DRAC",
                encounter.maximum_drac_mps2,
                encounter.maximum_drac_time,
                encounter.maximum_drac_type,
                critical_drac_mps2,
                (
                    encounter.maximum_drac_mps2 is not None
                    and encounter.maximum_drac_mps2 > critical_drac_mps2
                ),
            ),
        )
        classifications: list[str] = []
        for measure, value, measure_time, encounter_type, threshold, critical in (
            critical_measures
        ):
            if not critical:
                continue
            classification, effective_times = _classify_control_relevance(
                icv_ids=icv_ids,
                measure_time=measure_time,
                control_starts=control_starts,
                mapping_available=mapping_available,
                control_effect_delay_seconds=control_effect_delay_seconds,
                control_mapping_complete=icv_control_mapping_complete,
            )
            classifications.append(classification)
            measure_rows.append(
                {
                    "ego_id": encounter.ego_id,
                    "foe_id": encounter.foe_id,
                    "measure": measure,
                    "value": value,
                    "threshold": threshold,
                    "measure_time": measure_time,
                    "encounter_type": encounter_type,
                    "icv_ids": list(icv_ids),
                    "icv_control_effect_times": effective_times,
                    "classification": classification,
                }
            )
        if classifications:
            identity = _encounter_identity(encounter)
            encounter_classification[identity] = _most_conservative_relevance(
                classifications
            )
    relevant = sum(
        value == "control_relevant"
        for value in encounter_classification.values()
    )
    unknown = sum(
        value == "unknown" for value in encounter_classification.values()
    )
    precontrol = sum(
        value == "precontrol" for value in encounter_classification.values()
    )
    native_uncontrolled = sum(
        value == "native_uncontrolled"
        for value in encounter_classification.values()
    )
    return {
        "control_relevance_available": mapping_available,
        "icv_control_mapping_complete": bool(icv_control_mapping_complete),
        "control_effect_delay_seconds": float(control_effect_delay_seconds),
        "icv_involved_control_relevant_critical_encounter_count": relevant,
        "icv_involved_precontrol_critical_encounter_count": precontrol,
        "icv_involved_unknown_relevance_critical_encounter_count": unknown,
        "icv_involved_native_uncontrolled_critical_encounter_count": (
            native_uncontrolled
        ),
        "icv_involved_teacher_gate_critical_encounter_count": relevant + unknown,
        "critical_measure_control_relevance": measure_rows,
    }


def _classify_control_relevance(
    *,
    icv_ids: Sequence[str],
    measure_time: float | None,
    control_starts: Mapping[str, float],
    mapping_available: bool,
    control_effect_delay_seconds: float,
    control_mapping_complete: bool,
) -> tuple[str, dict[str, float | None]]:
    effective_times = {
        vehicle_id: (
            float(control_starts[vehicle_id]) + control_effect_delay_seconds
            if vehicle_id in control_starts
            else None
        )
        for vehicle_id in icv_ids
    }
    if not mapping_available or measure_time is None:
        return "unknown", effective_times
    if any(
        effective_time is not None
        and float(measure_time) + 1.0e-9 >= effective_time
        for effective_time in effective_times.values()
    ):
        return "control_relevant", effective_times
    if any(value is not None for value in effective_times.values()):
        return "precontrol", effective_times
    if control_mapping_complete:
        return "native_uncontrolled", effective_times
    return "unknown", effective_times


def _most_conservative_relevance(classifications: Sequence[str]) -> str:
    for value in (
        "control_relevant",
        "unknown",
        "precontrol",
        "native_uncontrolled",
    ):
        if value in classifications:
            return value
    raise ValueError("A critical encounter must have a relevance classification.")


def _geometry_pet_resolution_time(evidence: Mapping[str, object]) -> float | None:
    candidates: list[tuple[float, float]] = []
    for point in evidence.get("points", ()):
        if not isinstance(point, Mapping):
            continue
        pet = _float(point.get("pet_seconds"))
        ego = point.get("ego_passage")
        foe = point.get("foe_passage")
        if pet is None or not isinstance(ego, Mapping) or not isinstance(foe, Mapping):
            continue
        ego_entry = _float(ego.get("entry_time"))
        foe_entry = _float(foe.get("entry_time"))
        if ego_entry is not None and foe_entry is not None:
            candidates.append((pet, max(ego_entry, foe_entry)))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _encounter_identity(item: SurrogateConflict) -> tuple[str, str, float, float]:
    return (item.ego_id, item.foe_id, item.begin, item.end)


def _minimum(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(value)
    ]
    return min(finite) if finite else None


def _maximum(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(value)
    ]
    return max(finite) if finite else None


def _float(value: object, *, default: float | None = None) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default
