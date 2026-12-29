from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

from src.network.metadata import write_json
from src.network.routes import SmokeVehicleSpec


@dataclass
class SmokeVehicleState:
    spec: SmokeVehicleSpec
    actual_depart: float | None = None
    arrival_time: float | None = None
    traversed_edges: list[str] | None = None
    completed: bool = False
    route_error: bool = False
    route_error_message: str = ""
    teleport: bool = False
    wrong_turn: bool = False
    stuck: bool = False
    final_edge: str | None = None
    max_waiting_time: float = 0.0

    def __post_init__(self) -> None:
        if self.traversed_edges is None:
            self.traversed_edges = []

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.spec.vehicle_id,
            "movement_id": self.spec.movement_id,
            "depart_time": _format_number(self.spec.depart_time),
            "actual_depart": _format_optional(self.actual_depart),
            "arrival_time": _format_optional(self.arrival_time),
            "route_edges": " ".join(self.spec.route_edges),
            "traversed_edges": " ".join(self.traversed_edges or []),
            "completed": self.completed,
            "route_error": self.route_error,
            "teleport": self.teleport,
            "wrong_turn": self.wrong_turn,
            "stuck": self.stuck,
            "final_edge": self.final_edge or "",
            "route_error_message": self.route_error_message,
        }

    def to_summary_item(self) -> dict[str, Any]:
        row = self.to_csv_row()
        row["route_edges"] = list(self.spec.route_edges)
        row["traversed_edges"] = list(self.traversed_edges or [])
        row["expected_internal_edges"] = list(self.spec.expected_internal_edges)
        row["expected_outgoing_edge"] = self.spec.expected_outgoing_edge
        row["max_waiting_time"] = round(self.max_waiting_time, 3)
        return row


def run_smoke_test(
    *,
    cfg_path: Path,
    route_path: Path,
    output_dir: Path,
    target_junction_id: str,
    specs: list[SmokeVehicleSpec],
    sumo_binary: Path | None = None,
    end_time: float = 300.0,
    stuck_wait_threshold: float = 60.0,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"junction_{target_junction_id}_smoke_vehicles.csv"
    summary_path = output_dir / f"junction_{target_junction_id}_smoke_summary.json"
    log_path = output_dir / f"junction_{target_junction_id}_sumo.log"
    sumo_binary = find_sumo_binary(sumo_binary)

    states = {spec.vehicle_id: SmokeVehicleState(spec=spec) for spec in specs}
    tripinfo_path = output_dir / f"junction_{target_junction_id}_tripinfo.xml"
    vehroute_path = output_dir / f"junction_{target_junction_id}_vehroute.xml"
    command = [
        str(sumo_binary),
        "-c",
        str(Path(cfg_path).resolve()),
        "--seed",
        "82",
        "--log",
        str(log_path),
        "--duration-log.statistics",
        "true",
        "--tripinfo-output",
        str(tripinfo_path),
        "--tripinfo-output.write-unfinished",
        "true",
        "--vehroute-output",
        str(vehroute_path),
        "--vehroute-output.internal",
        "true",
        "--vehroute-output.write-unfinished",
        "true",
    ]

    route_error_message = ""
    completed = subprocess.run(
        command,
        cwd=Path(cfg_path).resolve().parent,
        check=False,
        text=True,
        capture_output=True,
    )
    with log_path.open("a", encoding="utf-8") as log_file:
        if completed.stdout:
            log_file.write("\n[stdout]\n")
            log_file.write(completed.stdout)
        if completed.stderr:
            log_file.write("\n[stderr]\n")
            log_file.write(completed.stderr)
    if completed.returncode != 0:
        route_error_message = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or f"sumo exited with return code {completed.returncode}"
        )
        for state in states.values():
            state.route_error = True
            state.route_error_message = route_error_message
    else:
        _load_tripinfo(tripinfo_path, states)
        _load_vehroute(vehroute_path, states)
        _mark_log_events(log_path, states)

    _finalize_states(
        states,
        target_junction_id=target_junction_id,
        stuck_wait_threshold=stuck_wait_threshold,
    )
    _write_vehicle_csv(csv_path, list(states.values()))
    summary = _build_summary(
        states=list(states.values()),
        target_junction_id=target_junction_id,
        cfg_path=cfg_path,
        route_path=route_path,
        csv_path=csv_path,
        log_path=log_path,
        sumo_binary=sumo_binary,
        command=command,
        route_error_message=route_error_message,
    )
    write_json(summary_path, summary)
    return summary


def find_sumo_binary(explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit).resolve()
        if not path.exists():
            raise FileNotFoundError(f"SUMO executable not found: {path}")
        return path

    from_path = shutil.which("sumo")
    if from_path:
        return Path(from_path).resolve()

    candidates: list[Path] = []
    candidates.extend(Path.home().glob("anaconda3/envs/*/bin/sumo"))
    candidates.extend(
        Path.home().glob("anaconda3/envs/*/lib/python*/site-packages/sumo/bin/sumo")
    )
    candidates.extend(Path.home().glob("miniconda3/envs/*/bin/sumo"))
    candidates.extend(
        Path.home().glob("miniconda3/envs/*/lib/python*/site-packages/sumo/bin/sumo")
    )
    for candidate in sorted(candidates):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("SUMO executable 'sumo' was not found.")


def _load_tripinfo(path: Path, states: dict[str, SmokeVehicleState]) -> None:
    if not path.exists():
        return
    root = ET.parse(path).getroot()
    for tripinfo in root.findall("tripinfo"):
        vehicle_id = tripinfo.get("id")
        if vehicle_id not in states:
            continue
        state = states[vehicle_id]
        state.actual_depart = _parse_float(tripinfo.get("depart"))
        state.arrival_time = _parse_float(tripinfo.get("arrival"))
        waiting_time = _parse_float(tripinfo.get("waitingTime"))
        if waiting_time is not None:
            state.max_waiting_time = waiting_time


def _load_vehroute(path: Path, states: dict[str, SmokeVehicleState]) -> None:
    if not path.exists():
        return
    root = ET.parse(path).getroot()
    for vehicle in root.findall("vehicle"):
        vehicle_id = vehicle.get("id")
        if vehicle_id not in states:
            continue
        route_elements = vehicle.findall(".//route")
        if not route_elements:
            continue
        route_edges = route_elements[-1].get("edges", "").split()
        states[vehicle_id].traversed_edges = route_edges
        states[vehicle_id].final_edge = _last_normal_edge(route_edges)
        if states[vehicle_id].actual_depart is None:
            states[vehicle_id].actual_depart = _parse_float(vehicle.get("depart"))


def _mark_log_events(path: Path, states: dict[str, SmokeVehicleState]) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    for match in re.finditer(r"[Tt]eleport\w* vehicle '([^']+)'", text):
        vehicle_id = match.group(1)
        if vehicle_id in states:
            states[vehicle_id].teleport = True
    route_error_lines = [
        line
        for line in text.splitlines()
        if line.startswith("Error:")
        or "has no valid route" in line
        or "Route" in line
        and "is not connected" in line
    ]
    if route_error_lines:
        message = " | ".join(route_error_lines)
        for state in states.values():
            state.route_error = True
            state.route_error_message = message


def _finalize_states(
    states: dict[str, SmokeVehicleState],
    *,
    target_junction_id: str,
    stuck_wait_threshold: float,
) -> None:
    target_internal_prefix = f":{target_junction_id}_"
    for state in states.values():
        traversed = state.traversed_edges or []
        final_normal_edge = _last_normal_edge(traversed)
        state.final_edge = final_normal_edge
        target_internal_seen = any(edge.startswith(target_internal_prefix) for edge in traversed)
        expected_internal_seen = all(
            edge in traversed for edge in state.spec.expected_internal_edges
        )
        expected_outgoing_seen = state.spec.expected_outgoing_edge in traversed
        route_reached = (
            final_normal_edge == state.spec.expected_outgoing_edge
            and expected_outgoing_seen
        )
        state.completed = bool(state.arrival_time is not None and route_reached)
        state.wrong_turn = bool(
            not target_internal_seen
            or not expected_internal_seen
            or not route_reached
        )
        state.stuck = bool(
            state.stuck
            or state.arrival_time is None
            or state.max_waiting_time >= stuck_wait_threshold
        )


def _build_summary(
    *,
    states: list[SmokeVehicleState],
    target_junction_id: str,
    cfg_path: Path,
    route_path: Path,
    csv_path: Path,
    log_path: Path,
    sumo_binary: Path,
    command: list[str],
    route_error_message: str,
) -> dict[str, Any]:
    route_error_count = sum(1 for state in states if state.route_error)
    teleport_count = sum(1 for state in states if state.teleport)
    wrong_turn_count = sum(1 for state in states if state.wrong_turn)
    stuck_count = sum(1 for state in states if state.stuck)
    completed_count = sum(1 for state in states if state.completed)
    return {
        "target_junction_id": target_junction_id,
        "vehicle_count": len(states),
        "completed_count": completed_count,
        "route_error_count": route_error_count,
        "teleport_count": teleport_count,
        "wrong_turn_count": wrong_turn_count,
        "stuck_count": stuck_count,
        "all_completed": completed_count == len(states),
        "all_passed": (
            completed_count == len(states)
            and route_error_count == 0
            and teleport_count == 0
            and wrong_turn_count == 0
            and stuck_count == 0
        ),
        "route_error_message": route_error_message,
        "sumo_binary": str(sumo_binary),
        "sumo_command": command,
        "sumocfg_path": str(Path(cfg_path)),
        "route_path": str(Path(route_path)),
        "vehicle_csv_path": str(csv_path),
        "sumo_log_path": str(log_path),
        "vehicles": [state.to_summary_item() for state in states],
    }


def _write_vehicle_csv(path: Path, states: list[SmokeVehicleState]) -> None:
    fields = [
        "vehicle_id",
        "movement_id",
        "depart_time",
        "actual_depart",
        "arrival_time",
        "route_edges",
        "traversed_edges",
        "completed",
        "route_error",
        "teleport",
        "wrong_turn",
        "stuck",
        "final_edge",
        "route_error_message",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for state in states:
            writer.writerow(state.to_csv_row())


def _last_normal_edge(edges: list[str]) -> str | None:
    for edge in reversed(edges):
        if not edge.startswith(":"):
            return edge
    return None


def _format_optional(value: float | None) -> str:
    if value is None:
        return ""
    return _format_number(value)


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None
