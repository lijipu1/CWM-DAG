from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from src.network.metadata import write_json
from src.env.state_reader import VehicleState
from src.env.vehicle_registry import VehicleRegistry


TRAJECTORY_FIELDS = [
    "simulation_time",
    "vehicle_id",
    "vehicle_type",
    "movement_id",
    "approach",
    "turn",
    "edge_id",
    "lane_id",
    "lane_position",
    "distance_to_stop_line",
    "x",
    "y",
    "speed",
    "acceleration",
    "waiting_time",
    "time_loss",
    "inside_target_junction",
]

VEHICLE_SUMMARY_FIELDS = [
    "vehicle_id",
    "vehicle_type",
    "movement_id",
    "approach",
    "turn",
    "scheduled_depart",
    "depart_lane",
    "depart",
    "arrival",
    "duration",
    "waiting_time",
    "time_loss",
    "route_length",
    "completed",
    "route_error",
    "teleport",
    "collision",
    "stuck",
    "final_edge",
    "traversed_edges",
]

GLOBAL_STATE_FIELDS = [
    "simulation_time",
    "E_vehicle_count",
    "E_stopped_vehicle_count",
    "E_queue_length",
    "E_waiting_time",
    "S_vehicle_count",
    "S_stopped_vehicle_count",
    "S_queue_length",
    "S_waiting_time",
    "W_vehicle_count",
    "W_stopped_vehicle_count",
    "W_queue_length",
    "W_waiting_time",
    "N_vehicle_count",
    "N_stopped_vehicle_count",
    "N_queue_length",
    "N_waiting_time",
    "icv_count",
    "hdv_count",
    "network_vehicle_count",
    "inside_target_junction_count",
    "cumulative_departed",
    "cumulative_arrived",
    "cumulative_teleport",
    "cumulative_collision",
]


class MetricCollector:
    def __init__(
        self,
        output_dir: Path,
        registry: VehicleRegistry,
        target_junction_id: str,
        queue_speed_threshold_mps: float = 0.1,
    ):
        self.output_dir = Path(output_dir)
        self.registry = registry
        self.target_junction_id = target_junction_id
        self.queue_speed_threshold_mps = float(queue_speed_threshold_mps)
        self.trajectory_rows: list[dict[str, Any]] = []
        self.global_rows: list[dict[str, Any]] = []
        self.departed: set[str] = set()
        self.arrived: set[str] = set()
        self.teleported: set[str] = set()
        self.collided: set[str] = set()

    def collect_step(
        self,
        simulation_time: float,
        vehicle_states: list[VehicleState],
        *,
        departed: list[str],
        arrived: list[str],
        teleported: list[str],
        collided: list[str],
    ) -> dict[str, Any]:
        self.departed.update(departed)
        self.arrived.update(arrived)
        self.teleported.update(teleported)
        self.collided.update(collided)
        for state in vehicle_states:
            self.trajectory_rows.append(_format_row(state.to_row()))
        global_row = build_global_state_row(
            simulation_time=simulation_time,
            vehicle_states=vehicle_states,
            registry=self.registry,
            departed_count=len(self.departed),
            arrived_count=len(self.arrived),
            teleport_count=len(self.teleported),
            collision_count=len(self.collided),
            queue_speed_threshold_mps=self.queue_speed_threshold_mps,
        )
        self.global_rows.append(global_row)
        return global_row

    def write_outputs(
        self,
        *,
        vehicle_summaries: list[dict[str, Any]],
        episode_summary: dict[str, Any],
    ) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(self.output_dir / "vehicle_trajectory.csv", TRAJECTORY_FIELDS, self.trajectory_rows)
        _write_csv(
            self.output_dir / "vehicle_summary.csv",
            VEHICLE_SUMMARY_FIELDS,
            [_format_row(row) for row in vehicle_summaries],
        )
        _write_csv(self.output_dir / "global_state.csv", GLOBAL_STATE_FIELDS, self.global_rows)
        write_json(self.output_dir / "episode_summary.json", episode_summary)


def build_global_state_row(
    *,
    simulation_time: float,
    vehicle_states: list[VehicleState],
    registry: VehicleRegistry,
    departed_count: int,
    arrived_count: int,
    teleport_count: int,
    collision_count: int,
    queue_speed_threshold_mps: float = 0.1,
) -> dict[str, Any]:
    by_type = Counter(state.vehicle_type for state in vehicle_states)
    row: dict[str, Any] = {"simulation_time": _round(simulation_time)}
    for approach in ("E", "S", "W", "N"):
        incoming_edge = registry.incoming_edge_by_approach[approach]
        states = [state for state in vehicle_states if state.edge_id == incoming_edge]
        stopped_count = sum(1 for state in states if state.speed < queue_speed_threshold_mps)
        row[f"{approach}_vehicle_count"] = len(states)
        row[f"{approach}_stopped_vehicle_count"] = stopped_count
        row[f"{approach}_queue_length"] = stopped_count
        row[f"{approach}_waiting_time"] = _round(sum(state.waiting_time for state in states))
    row["icv_count"] = by_type.get("ICV", 0)
    row["hdv_count"] = by_type.get("HDV", 0)
    row["network_vehicle_count"] = len(vehicle_states)
    row["inside_target_junction_count"] = sum(
        1 for state in vehicle_states if state.inside_target_junction
    )
    row["cumulative_departed"] = departed_count
    row["cumulative_arrived"] = arrived_count
    row["cumulative_teleport"] = teleport_count
    row["cumulative_collision"] = collision_count
    return row


def summarize_vehicle_logs(
    *,
    registry: VehicleRegistry,
    tripinfos: dict[str, dict[str, Any]],
    vehroute_edges: dict[str, list[str]],
    teleported: set[str],
    collided: set[str],
    route_error: bool,
    stuck_vehicle_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    summaries = []
    stuck_vehicle_ids = stuck_vehicle_ids or set()
    for vehicle_id, info in registry.vehicles.items():
        trip = tripinfos.get(vehicle_id, {})
        traversed = vehroute_edges.get(vehicle_id, list(info.route_edges))
        final_edge = _last_normal_edge(traversed)
        completed = bool(trip.get("arrival") is not None and final_edge == info.route_edges[-1])
        actual_depart = trip.get("depart")
        summaries.append(
            {
                "vehicle_id": vehicle_id,
                "vehicle_type": info.vehicle_type,
                "movement_id": info.movement_id,
                "approach": info.approach,
                "turn": info.turn,
                "scheduled_depart": info.depart,
                "depart_lane": info.depart_lane,
                "depart": actual_depart,
                "arrival": trip.get("arrival"),
                "duration": trip.get("duration"),
                "waiting_time": trip.get("waiting_time", 0.0),
                "time_loss": trip.get("time_loss", 0.0),
                "route_length": trip.get("route_length", 0.0),
                "completed": completed,
                "route_error": route_error,
                "teleport": vehicle_id in teleported,
                "collision": vehicle_id in collided,
                "stuck": vehicle_id in stuck_vehicle_ids,
                "final_edge": final_edge or "",
                "traversed_edges": " ".join(traversed),
            }
        )
    return summaries


def build_episode_summary(
    *,
    backend: str,
    requested_backend: str,
    actual_backend: str,
    backend_fallback_used: bool,
    libsumo_version: str | None,
    sumo_version: str | None,
    registry: VehicleRegistry,
    vehicle_summaries: list[dict[str, Any]],
    global_rows: list[dict[str, Any]],
    route_error_count: int,
    route_error_messages: list[str],
    sumo_returncode: int | None,
) -> dict[str, Any]:
    vehicle_count = len(vehicle_summaries)
    arrived_count = sum(1 for row in vehicle_summaries if row["completed"])
    departed_count = sum(1 for row in vehicle_summaries if row["depart"] is not None)
    teleport_count = sum(1 for row in vehicle_summaries if row["teleport"])
    collision_count = sum(1 for row in vehicle_summaries if row["collision"])
    stuck_count = sum(1 for row in vehicle_summaries if row["stuck"])
    icv_count = sum(1 for row in vehicle_summaries if row["vehicle_type"] == "ICV")
    hdv_count = sum(1 for row in vehicle_summaries if row["vehicle_type"] == "HDV")
    icv_rows = [row for row in vehicle_summaries if row["vehicle_type"] == "ICV"]
    hdv_rows = [row for row in vehicle_summaries if row["vehicle_type"] == "HDV"]
    icv_arrived_count = sum(1 for row in icv_rows if row["completed"])
    hdv_arrived_count = sum(1 for row in hdv_rows if row["completed"])
    icv_waiting_values = [float(row["waiting_time"] or 0.0) for row in icv_rows]
    hdv_waiting_values = [float(row["waiting_time"] or 0.0) for row in hdv_rows]
    movement_counts = Counter(row["movement_id"] for row in vehicle_summaries)
    waiting_values = [float(row["waiting_time"] or 0.0) for row in vehicle_summaries]
    time_loss_values = [float(row["time_loss"] or 0.0) for row in vehicle_summaries]
    max_queue_length = max(
        (
            max(
                row["E_queue_length"],
                row["S_queue_length"],
                row["W_queue_length"],
                row["N_queue_length"],
            )
            for row in global_rows
        ),
        default=0,
    )
    return {
        "backend": backend,
        "requested_backend": requested_backend,
        "actual_backend": actual_backend,
        "backend_fallback_used": backend_fallback_used,
        "libsumo_version": libsumo_version,
        "sumo_version": sumo_version,
        "target_junction_id": "82",
        "vehicle_count": vehicle_count,
        "icv_count": icv_count,
        "hdv_count": hdv_count,
        "icv_arrived_count": icv_arrived_count,
        "hdv_arrived_count": hdv_arrived_count,
        "icv_completion_rate": (
            icv_arrived_count / icv_count if icv_count else 0.0
        ),
        "hdv_completion_rate": (
            hdv_arrived_count / hdv_count if hdv_count else 0.0
        ),
        "icv_average_waiting_time": (
            sum(icv_waiting_values) / icv_count if icv_count else 0.0
        ),
        "hdv_average_waiting_time": (
            sum(hdv_waiting_values) / hdv_count if hdv_count else 0.0
        ),
        "icv_maximum_waiting_time": max(icv_waiting_values, default=0.0),
        "hdv_maximum_waiting_time": max(hdv_waiting_values, default=0.0),
        "actual_icv_penetration": icv_count / vehicle_count if vehicle_count else 0.0,
        "movement_counts": {
            movement_id: movement_counts.get(movement_id, 0)
            for movement_id in registry.movements
        },
        "departed_count": departed_count,
        "arrived_count": arrived_count,
        "throughput": arrived_count,
        "average_delay": sum(time_loss_values) / vehicle_count if vehicle_count else 0.0,
        "average_waiting_time": sum(waiting_values) / vehicle_count if vehicle_count else 0.0,
        "max_queue_length": max_queue_length,
        "route_error_count": route_error_count,
        "route_error_messages": route_error_messages,
        "teleport_count": teleport_count,
        "collision_count": collision_count,
        "stuck_count": stuck_count,
        "sumo_returncode": sumo_returncode,
        "all_arrived": arrived_count == vehicle_count,
    }


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _format_row(row: dict[str, Any]) -> dict[str, Any]:
    formatted = {}
    for key, value in row.items():
        if isinstance(value, float):
            formatted[key] = _round(value)
        else:
            formatted[key] = value
    return formatted


def _round(value: float) -> float:
    return round(float(value), 3)


def _last_normal_edge(edges: list[str]) -> str | None:
    for edge in reversed(edges):
        if not edge.startswith(":"):
            return edge
    return None
