from __future__ import annotations

import json
import os
import platform
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

from src.env.libsumo_diagnostic import (
    LibsumoImportResult,
    find_tool_binary,
    get_tool_version,
    import_libsumo_for_runtime,
)
from src.env.metric_collector import (
    MetricCollector,
    build_episode_summary,
    build_global_state_row,
    summarize_vehicle_logs,
)
from src.env.state_reader import read_libsumo_vehicle_states, VehicleState
from src.env.sumo_options import surrogate_safety_options
from src.env.vehicle_registry import VehicleRegistry, edge_id_from_lane
from src.traffic.config import TrafficConfig, load_traffic_config, write_effective_config
from src.traffic.route_generator import generate_routes


class BackendUnavailableError(RuntimeError):
    pass


class SumoEnv:
    def __init__(self, project_root: Path | None = None, prefer_libsumo: bool | None = None):
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.config: TrafficConfig | None = None
        self.registry: VehicleRegistry | None = None
        self.collector: MetricCollector | None = None
        self.backend = "uninitialized"
        self.requested_backend = "uninitialized"
        self.actual_backend = "uninitialized"
        self.backend_fallback_used = False
        self.libsumo_version: str | None = None
        self.sumo_version: str | None = None
        self.runtime_environment: dict[str, Any] = {}
        self.libsumo_import_result: LibsumoImportResult | None = None
        self.libsumo: Any | None = None
        self.started = False
        self.done = False
        self._subprocess_ran = False
        self.last_global_state: dict[str, Any] | None = None
        self._low_speed_started_at: dict[str, float] = {}
        self._stuck_vehicle_ids: set[str] = set()

    def reset(self, config: TrafficConfig | Path | str) -> dict[str, Any]:
        self.close()
        self.config = (
            load_traffic_config(Path(config), self.project_root)
            if not isinstance(config, TrafficConfig)
            else config
        )
        if not self.config.path("route_file").exists():
            generate_routes(self.config)
        movement_map = json.loads(self.config.path("movement_map").read_text(encoding="utf-8"))
        self.registry = VehicleRegistry(movement_map, self.config.path("route_file"))
        output_dir = self.config.path("output_dir")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_effective_config(output_dir / "effective_config.yaml", self.config)
        self.collector = MetricCollector(
            output_dir,
            self.registry,
            self.config.junction_id,
            self.config.queue_speed_threshold_mps,
        )
        self.done = False
        self._subprocess_ran = False
        self.last_global_state = None
        self._low_speed_started_at = {}
        self._stuck_vehicle_ids = set()
        self.requested_backend, allow_subprocess_fallback = _read_backend_config(self.config)
        self.actual_backend = "uninitialized"
        self.backend_fallback_used = False
        self.libsumo_version = None
        self.sumo_version = get_tool_version("sumo")
        self.libsumo_import_result = None

        if self.requested_backend == "libsumo":
            self._start_requested_libsumo(output_dir, allow_subprocess_fallback)
        elif self.requested_backend == "sumo_subprocess":
            self._start_subprocess_backend()
        else:
            raise ValueError(f"Unsupported SUMO backend: {self.requested_backend}")
        self.runtime_environment = self._build_runtime_environment()
        write_effective_config(
            output_dir / "effective_config.yaml",
            self.config,
            runtime_environment=self.runtime_environment,
        )
        return {
            "backend": self.backend,
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "backend_fallback_used": self.backend_fallback_used,
            "vehicle_count": self.registry.vehicle_count(),
        }

    def step(self) -> dict[str, Any]:
        self._require_started()
        if self.done:
            return self.last_global_state or {}
        if self.backend == "libsumo":
            return self._step_libsumo()
        return self._step_subprocess()

    def close(self) -> None:
        if self.backend == "libsumo" and self.libsumo is not None and self.started:
            try:
                self.libsumo.close()
            except Exception:
                pass
        self.started = False
        self.done = True
        self.backend = "closed"
        self.libsumo = None

    def _start_requested_libsumo(
        self, output_dir: Path, allow_subprocess_fallback: bool
    ) -> None:
        self.libsumo_import_result = import_libsumo_for_runtime()
        if not self.libsumo_import_result.ok:
            if allow_subprocess_fallback:
                self.backend_fallback_used = True
                self._start_subprocess_backend()
                return
            raise BackendUnavailableError(_format_libsumo_import_failure(self.libsumo_import_result))

        self.libsumo = self.libsumo_import_result.module
        self.libsumo_version = self.libsumo_import_result.version
        self.actual_backend = "libsumo"
        self.backend = "libsumo"
        (output_dir / "sumo_stdout.log").write_text("", encoding="utf-8")
        (output_dir / "sumo_stderr.log").write_text("", encoding="utf-8")
        try:
            self.libsumo.start(self._libsumo_command(output_dir))
        except Exception:
            try:
                self.libsumo.close()
            except Exception:
                pass
            self.started = False
            self.libsumo = None
            raise
        self.started = True

    def _start_subprocess_backend(self) -> None:
        self.actual_backend = "sumo_subprocess"
        self.backend = "sumo_subprocess"
        self.started = True

    def _step_libsumo(self) -> dict[str, Any]:
        assert self.config is not None
        assert self.registry is not None
        assert self.collector is not None
        assert self.libsumo is not None
        try:
            self.libsumo.simulationStep()
            states = read_libsumo_vehicle_states(
                self.libsumo, self.registry, self.config.junction_id
            )
            simulation = self.libsumo.simulation
            self._update_stuck_tracking(states, float(simulation.getTime()))
            departed = list(simulation.getDepartedIDList())
            arrived = list(simulation.getArrivedIDList())
            teleported = list(simulation.getStartingTeleportIDList()) + list(
                simulation.getEndingTeleportIDList()
            )
            collided = _safe_collision_ids(simulation)
            global_state = self.collector.collect_step(
                float(simulation.getTime()),
                states,
                departed=departed,
                arrived=arrived,
                teleported=teleported,
                collided=collided,
            )
            self.last_global_state = global_state
            if (
                simulation.getMinExpectedNumber() == 0
                or simulation.getTime() >= self.config.end_seconds
            ):
                self.done = True
                self._finalize_libsumo()
            return global_state
        except Exception:
            self.close()
            raise

    def _step_subprocess(self) -> dict[str, Any]:
        if self._subprocess_ran:
            self.done = True
            return self.last_global_state or {}
        self._subprocess_ran = True
        assert self.config is not None
        assert self.registry is not None
        assert self.collector is not None
        output_dir = self.config.path("output_dir")
        stdout_path = output_dir / "sumo_stdout.log"
        stderr_path = output_dir / "sumo_stderr.log"
        command = self._subprocess_command(output_dir)
        completed = subprocess.run(
            command,
            cwd=self.project_root,
            check=False,
            text=True,
            capture_output=True,
        )
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        tripinfos = _parse_tripinfo(output_dir / "tripinfo.xml")
        vehroutes = _parse_vehroute(output_dir / "vehroute.xml")
        teleported = _parse_teleports(completed.stdout + "\n" + completed.stderr)
        collided = _parse_collisions(output_dir / "collisions.xml")
        route_errors = _parse_route_errors(completed.returncode, completed.stdout, completed.stderr)
        trajectory_rows, global_rows = _parse_fcd(
            output_dir / "fcd.xml",
            registry=self.registry,
            target_junction_id=self.config.junction_id,
            tripinfos=tripinfos,
            teleported=teleported,
            collided=collided,
        )
        self.collector.trajectory_rows = trajectory_rows
        self.collector.global_rows = global_rows
        vehicle_summaries = summarize_vehicle_logs(
            registry=self.registry,
            tripinfos=tripinfos,
            vehroute_edges=vehroutes,
            teleported=teleported,
            collided=collided,
            route_error=bool(route_errors),
            stuck_vehicle_ids=self._stuck_vehicle_ids,
        )
        episode_summary = build_episode_summary(
            backend=self.backend,
            requested_backend=self.requested_backend,
            actual_backend=self.actual_backend,
            backend_fallback_used=self.backend_fallback_used,
            libsumo_version=self.libsumo_version,
            sumo_version=self.sumo_version,
            registry=self.registry,
            vehicle_summaries=vehicle_summaries,
            global_rows=global_rows,
            route_error_count=len(route_errors),
            route_error_messages=route_errors,
            sumo_returncode=completed.returncode,
        )
        self._augment_episode_summary(episode_summary)
        self.collector.write_outputs(
            vehicle_summaries=vehicle_summaries,
            episode_summary=episode_summary,
        )
        self.last_global_state = global_rows[-1] if global_rows else {}
        self.done = True
        return self.last_global_state

    def _finalize_libsumo(self) -> None:
        assert self.config is not None
        assert self.registry is not None
        assert self.collector is not None
        assert self.libsumo is not None
        output_dir = self.config.path("output_dir")
        try:
            self.libsumo.close()
        finally:
            self.started = False
            self.libsumo = None

        tripinfos = _parse_tripinfo(output_dir / "tripinfo.xml")
        vehroutes = _parse_vehroute(output_dir / "vehroute.xml")
        collided = _parse_collisions(output_dir / "collisions.xml") | self.collector.collided
        vehicle_summaries = summarize_vehicle_logs(
            registry=self.registry,
            tripinfos=tripinfos,
            vehroute_edges=vehroutes,
            teleported=self.collector.teleported,
            collided=collided,
            route_error=False,
            stuck_vehicle_ids=self._stuck_vehicle_ids,
        )
        episode_summary = build_episode_summary(
            backend=self.backend,
            requested_backend=self.requested_backend,
            actual_backend=self.actual_backend,
            backend_fallback_used=self.backend_fallback_used,
            libsumo_version=self.libsumo_version,
            sumo_version=self.sumo_version,
            registry=self.registry,
            vehicle_summaries=vehicle_summaries,
            global_rows=self.collector.global_rows,
            route_error_count=0,
            route_error_messages=[],
            sumo_returncode=0,
        )
        self._augment_episode_summary(episode_summary)
        self.collector.write_outputs(
            vehicle_summaries=vehicle_summaries,
            episode_summary=episode_summary,
        )
        self.last_global_state = self.collector.global_rows[-1] if self.collector.global_rows else {}
        self.done = True

    def _libsumo_command(self, output_dir: Path) -> list[str]:
        assert self.config is not None
        command = [
            "sumo",
            "-n",
            str(self.config.path("net_file")),
            "-r",
            str(self.config.path("route_file")),
            "-b",
            "0",
            "-e",
            str(self.config.end_seconds),
            "--step-length",
            str(self.config.simulation_step),
            "--seed",
            str(self.config.seed),
            "--no-step-log",
            "true",
            "--fcd-output",
            str(output_dir / "fcd.xml"),
            "--fcd-output.acceleration",
            "true",
            "--fcd-output.distance",
            "true",
            "--tripinfo-output",
            str(output_dir / "tripinfo.xml"),
            "--tripinfo-output.write-unfinished",
            "true",
            "--vehroute-output",
            str(output_dir / "vehroute.xml"),
            "--vehroute-output.internal",
            "true",
            "--vehroute-output.write-unfinished",
            "true",
            "--collision-output",
            str(output_dir / "collisions.xml"),
            "--message-log",
            str(output_dir / "sumo_stdout.log"),
            "--error-log",
            str(output_dir / "sumo_stderr.log"),
            "--time-to-teleport",
            "-1",
        ]
        command.extend(surrogate_safety_options(self.config.raw, output_dir))
        return command

    def _build_runtime_environment(self) -> dict[str, Any]:
        libsumo_path = (
            self.libsumo_import_result.file_path
            if self.libsumo_import_result is not None
            else None
        )
        return {
            "sys_executable": sys.executable,
            "python_version": platform.python_version(),
            "python_version_full": sys.version,
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "libsumo_path": libsumo_path,
            "libsumo_version": self.libsumo_version,
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "backend_fallback_used": self.backend_fallback_used,
        }

    def _augment_episode_summary(self, episode_summary: dict[str, Any]) -> None:
        assert self.config is not None
        episode_summary["runtime_environment"] = self.runtime_environment
        episode_summary["target_icv_penetration"] = self.config.icv_penetration
        episode_summary["penetration_assignment"] = self.config.penetration_assignment
        episode_summary["queue_speed_threshold_mps"] = self.config.queue_speed_threshold_mps
        episode_summary["stuck_speed_threshold_mps"] = self.config.stuck_speed_threshold_mps
        episode_summary["stuck_duration_threshold_seconds"] = (
            self.config.stuck_duration_threshold_seconds
        )

    def _update_stuck_tracking(self, states: list[VehicleState], simulation_time: float) -> None:
        assert self.config is not None
        active_ids = {state.vehicle_id for state in states}
        for vehicle_id in list(self._low_speed_started_at):
            if vehicle_id not in active_ids:
                self._low_speed_started_at.pop(vehicle_id, None)
                self._stuck_vehicle_ids.discard(vehicle_id)
        for state in states:
            if state.speed < self.config.stuck_speed_threshold_mps:
                self._low_speed_started_at.setdefault(state.vehicle_id, simulation_time)
                stopped_for = simulation_time - self._low_speed_started_at[state.vehicle_id]
                if stopped_for >= self.config.stuck_duration_threshold_seconds:
                    self._stuck_vehicle_ids.add(state.vehicle_id)
            else:
                self._low_speed_started_at.pop(state.vehicle_id, None)
                self._stuck_vehicle_ids.discard(state.vehicle_id)

    def _subprocess_command(self, output_dir: Path) -> list[str]:
        assert self.config is not None
        command = [
            str(_find_sumo_binary()),
            "-n",
            str(self.config.path("net_file")),
            "-r",
            str(self.config.path("route_file")),
            "-b",
            "0",
            "-e",
            str(self.config.end_seconds),
            "--step-length",
            str(self.config.simulation_step),
            "--seed",
            str(self.config.seed),
            "--no-step-log",
            "true",
            "--fcd-output",
            str(output_dir / "fcd.xml"),
            "--fcd-output.acceleration",
            "true",
            "--fcd-output.distance",
            "true",
            "--tripinfo-output",
            str(output_dir / "tripinfo.xml"),
            "--tripinfo-output.write-unfinished",
            "true",
            "--vehroute-output",
            str(output_dir / "vehroute.xml"),
            "--vehroute-output.internal",
            "true",
            "--vehroute-output.write-unfinished",
            "true",
            "--collision-output",
            str(output_dir / "collisions.xml"),
            "--message-log",
            str(output_dir / "sumo_stdout.log"),
            "--error-log",
            str(output_dir / "sumo_stderr.log"),
            "--time-to-teleport",
            "-1",
        ]
        command.extend(surrogate_safety_options(self.config.raw, output_dir))
        return command

    def _require_started(self) -> None:
        if not self.started:
            raise RuntimeError("SumoEnv.reset(config) must be called before step().")


def _find_sumo_binary() -> Path:
    return find_tool_binary("sumo")


def _read_backend_config(config: TrafficConfig) -> tuple[str, bool]:
    sumo_config = config.raw.get("sumo")
    if not isinstance(sumo_config, dict):
        raise ValueError("sumo must be configured with backend and allow_subprocess_fallback.")
    backend = sumo_config.get("backend")
    allow_subprocess_fallback = sumo_config.get("allow_subprocess_fallback")
    if backend not in {"libsumo", "sumo_subprocess"}:
        raise ValueError("sumo.backend must be either libsumo or sumo_subprocess.")
    if not isinstance(allow_subprocess_fallback, bool):
        raise ValueError("sumo.allow_subprocess_fallback must be a boolean.")
    return str(backend), allow_subprocess_fallback


def _format_libsumo_import_failure(result: LibsumoImportResult) -> str:
    return (
        "SUMO backend requested backend=libsumo, but libsumo could not be imported "
        "and sumo.allow_subprocess_fallback=false. "
        f"{result.error_type}: {result.error_message}"
    )


def _safe_collision_ids(simulation: Any) -> list[str]:
    getter = getattr(simulation, "getCollidingVehiclesIDList", None)
    if getter is None:
        return []
    return list(getter())


def _parse_tripinfo(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    root = ET.parse(path).getroot()
    tripinfos = {}
    for tripinfo in root.findall("tripinfo"):
        vehicle_id = tripinfo.get("id", "")
        tripinfos[vehicle_id] = {
            "depart": _float_or_none(tripinfo.get("depart")),
            "arrival": _float_or_none(tripinfo.get("arrival")),
            "duration": _float_or_none(tripinfo.get("duration")),
            "waiting_time": _float_or_zero(tripinfo.get("waitingTime")),
            "time_loss": _float_or_zero(tripinfo.get("timeLoss")),
            "route_length": _float_or_zero(tripinfo.get("routeLength")),
        }
    return tripinfos


def _parse_vehroute(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    root = ET.parse(path).getroot()
    routes = {}
    for vehicle in root.findall("vehicle"):
        vehicle_id = vehicle.get("id", "")
        route_elements = vehicle.findall(".//route")
        if route_elements:
            routes[vehicle_id] = route_elements[-1].get("edges", "").split()
    return routes


def _parse_fcd(
    path: Path,
    *,
    registry: VehicleRegistry,
    target_junction_id: str,
    tripinfos: dict[str, dict[str, Any]],
    teleported: set[str],
    collided: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    trajectory_rows: list[dict[str, Any]] = []
    global_rows: list[dict[str, Any]] = []
    if not path.exists():
        return trajectory_rows, global_rows

    root = ET.parse(path).getroot()
    for timestep in root.findall("timestep"):
        simulation_time = _float_or_zero(timestep.get("time"))
        states: list[VehicleState] = []
        for vehicle in timestep.findall("vehicle"):
            vehicle_id = vehicle.get("id", "")
            info = registry.vehicle(vehicle_id)
            if info is None:
                continue
            lane_id = vehicle.get("lane", "")
            edge_id = edge_id_from_lane(lane_id)
            state = VehicleState(
                simulation_time=simulation_time,
                vehicle_id=vehicle_id,
                vehicle_type=vehicle.get("type", info.vehicle_type),
                movement_id=info.movement_id,
                approach=info.approach,
                turn=info.turn,
                edge_id=edge_id,
                lane_id=lane_id,
                lane_position=_float_or_zero(vehicle.get("pos")),
                x=_float_or_zero(vehicle.get("x")),
                y=_float_or_zero(vehicle.get("y")),
                speed=_float_or_zero(vehicle.get("speed")),
                acceleration=_float_or_zero(vehicle.get("acceleration")),
                waiting_time=0.0,
                time_loss=0.0,
                inside_target_junction=edge_id.startswith(f":{target_junction_id}_"),
            )
            states.append(state)
            trajectory_rows.append(state.to_row())

        departed = [
            vehicle_id
            for vehicle_id, trip in tripinfos.items()
            if trip.get("depart") is not None and trip["depart"] <= simulation_time
        ]
        arrived = [
            vehicle_id
            for vehicle_id, trip in tripinfos.items()
            if trip.get("arrival") is not None and trip["arrival"] <= simulation_time
        ]
        global_rows.append(
            build_global_state_row(
                simulation_time=simulation_time,
                vehicle_states=states,
                registry=registry,
                departed_count=len(departed),
                arrived_count=len(arrived),
                teleport_count=len(teleported),
                collision_count=len(collided),
            )
        )
    return trajectory_rows, global_rows


def _parse_teleports(text: str) -> set[str]:
    return set(re.findall(r"[Tt]eleport\w* vehicle '([^']+)'", text))


def _parse_collisions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    root = ET.parse(path).getroot()
    ids: set[str] = set()
    for collision in root.findall(".//collision"):
        for key in ("collider", "victim", "vehicle", "id"):
            value = collision.get(key)
            if value:
                ids.add(value)
    return ids


def _parse_route_errors(returncode: int, stdout: str, stderr: str) -> list[str]:
    lines = []
    for line in (stdout + "\n" + stderr).splitlines():
        if line.startswith("Error:") or "has no valid route" in line:
            lines.append(line)
    if returncode != 0 and not lines:
        lines.append(f"sumo returned non-zero exit code {returncode}")
    return lines


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if parsed < 0:
        return None
    return parsed


def _float_or_zero(value: str | None) -> float:
    parsed = _float_or_none(value)
    return parsed if parsed is not None else 0.0
