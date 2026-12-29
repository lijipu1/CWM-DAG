from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from typing import Any, Callable
import xml.etree.ElementTree as ET

import yaml

from src.baselines.rule_controller import HARD_COUNTER_KEYS, RuleController
from src.baselines.rule_episode_runner import (
    CSV_FIELDS,
    _append_rule_config_to_effective,
    _due,
    _leader_info,
    _read_required_json,
    _rule_config_path,
    _safe_collision_ids,
    _sumo_warning_counts,
    _write_csv,
    load_rule_config,
)
from src.env.libsumo_diagnostic import find_tool_binary, get_tool_version, import_libsumo_for_runtime
from src.env.metric_collector import MetricCollector, build_episode_summary, summarize_vehicle_logs
from src.env.state_reader import read_libsumo_vehicle_states
from src.env.sumo_env import _parse_collisions, _parse_tripinfo, _parse_vehroute
from src.env.vehicle_registry import VehicleRegistry
from src.network.metadata import write_json
from src.rules.rule_config import load_hdv_rule_config
from src.traffic.config import TrafficConfig, load_traffic_config, write_effective_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "rule_baseline_gui"

HDV_COLOR = (156, 156, 156, 255)
ICV_COLOR = (0, 200, 70, 255)
CONTROLLED_ICV_COLOR = (255, 215, 0, 255)
CONFLICT_COLOR = (255, 0, 0, 255)
CONFLICT_LINK_COLOR = (255, 32, 32, 230)
CONFLICT_MARKER_COLOR = (255, 255, 255, 230)
CONFLICT_LINK_WIDTH = 0.3


def run_rule_baseline_gui(
    *,
    project_root: Path = PROJECT_ROOT,
    traffic: str = "medium",
    icv_penetration: float = 0.5,
    seed: int = 7,
    duration: float = 300.0,
    gui: bool = True,
    gui_delay_ms: int = 100,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    print_status: bool = True,
    status_interval: float = 1.0,
    sumo_binary: Path | None = None,
    consistency_check: bool = False,
    consistency_duration: float | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    label = scenario_label(traffic, icv_penetration, seed)
    scenario_dir = Path(output_root).resolve() / label
    prepared = prepare_gui_scenario(
        project_root=project_root,
        traffic=traffic,
        icv_penetration=icv_penetration,
        seed=seed,
        output_dir=scenario_dir,
    )
    summary = run_rule_baseline_traci_episode(
        project_root=project_root,
        config=prepared["config"],
        duration=duration,
        gui=gui,
        gui_delay_ms=gui_delay_ms,
        output_dir=scenario_dir,
        print_status=print_status,
        status_interval=status_interval,
        sumo_binary=sumo_binary,
    )
    result = {
        "visualization_summary": summary,
        "scenario_preparation": prepared["manifest"],
        "consistency_check": None,
    }
    if consistency_check:
        check_duration = float(consistency_duration if consistency_duration is not None else duration)
        result["consistency_check"] = run_consistency_check(
            project_root=project_root,
            prepared_config=prepared["config"],
            scenario_dir=scenario_dir,
            duration=check_duration,
            gui_delay_ms=0,
            sumo_binary=sumo_binary,
        )
    write_json(scenario_dir / "run_result.json", result)
    return result


def scenario_label(traffic: str, icv_penetration: float, seed: int) -> str:
    return f"{traffic}_{int(round(float(icv_penetration) * 100))}_seed{int(seed)}"


def formal_config_path(project_root: Path, traffic: str, icv_penetration: float, seed: int) -> Path:
    penetration_label = int(round(float(icv_penetration) * 100))
    return project_root / "configs" / "experiments" / f"rule_formal_{traffic}_{penetration_label}_seed{int(seed)}.yaml"


def prepare_gui_scenario(
    *,
    project_root: Path,
    traffic: str,
    icv_penetration: float,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    formal_config = formal_config_path(project_root, traffic, icv_penetration, seed)
    if not formal_config.exists():
        raise FileNotFoundError(f"M7.5 formal scenario config not found: {formal_config}")
    source_config = load_traffic_config(formal_config, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    route_name = f"rule_formal_{traffic}_{int(round(icv_penetration * 100))}_seed{seed}.rou.xml"
    route_path = output_dir / route_name
    generation_summary_path = output_dir / "traffic_generation_summary.json"
    shutil.copy2(source_config.path("route_file"), route_path)
    shutil.copy2(source_config.path("generation_summary"), generation_summary_path)

    raw = deepcopy(source_config.raw)
    raw["run_type"] = "rule_baseline_gui_visualization"
    raw.setdefault("sumo", {})["backend"] = "traci_sumo_gui"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    raw["paths"] = dict(raw["paths"])
    raw["paths"]["route_file"] = str(route_path.relative_to(project_root))
    raw["paths"]["generation_summary"] = str(generation_summary_path.relative_to(project_root))
    raw["paths"]["output_dir"] = str(output_dir.relative_to(project_root))
    config_path = output_dir / "gui_effective_input.yaml"
    config_path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    config = load_traffic_config(config_path, project_root)
    route_hash_matches = _sha256(source_config.path("route_file")) == _sha256(route_path)
    manifest = {
        "stage": "M7.5_rule_baseline_gui_visualization_preparation",
        "formal_config": str(formal_config.relative_to(project_root)),
        "formal_output_dir": str(source_config.path("output_dir").relative_to(project_root)),
        "gui_output_dir": str(output_dir.relative_to(project_root)),
        "traffic_level": traffic,
        "icv_penetration": icv_penetration,
        "seed": seed,
        "route_source": str(source_config.path("route_file").relative_to(project_root)),
        "route_copy": str(route_path.relative_to(project_root)),
        "route_hash_matches_formal": route_hash_matches,
        "network_reused": str(source_config.path("net_file").relative_to(project_root)),
        "movement_map_reused": str(source_config.path("movement_map").relative_to(project_root)),
        "formal_outputs_not_overwritten": True,
        "rl_components_loaded": False,
    }
    write_json(output_dir / "gui_preparation_manifest.json", manifest)
    return {"config": config, "manifest": manifest}


def run_rule_baseline_traci_episode(
    *,
    project_root: Path,
    config: TrafficConfig,
    duration: float,
    gui: bool,
    gui_delay_ms: int,
    output_dir: Path,
    print_status: bool,
    status_interval: float,
    sumo_binary: Path | None = None,
    hierarchical_runtime: Any | None = None,
    visualize_hierarchical_control: bool = False,
    wall_step_delay_ms: int = 0,
    controller_factory: Callable[..., RuleController] | None = None,
    hdv_color: tuple[int, int, int, int] = HDV_COLOR,
    frame_output_dir: Path | None = None,
    frame_interval_seconds: float = 0.4,
    frame_start_seconds: float = 0.0,
    frame_end_seconds: float | None = None,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> dict[str, Any]:
    import traci  # type: ignore
    from traci.exceptions import FatalTraCIError  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    capture_dir = Path(frame_output_dir).resolve() if frame_output_dir else None
    if capture_dir is not None:
        if not gui:
            raise ValueError("GUI frame capture requires gui=True.")
        if frame_interval_seconds < config.simulation_step - 1.0e-9:
            raise ValueError(
                "Frame interval cannot be shorter than the SUMO simulation step."
            )
        if frame_start_seconds < 0.0:
            raise ValueError("Frame capture start time must be non-negative.")
        if (
            frame_end_seconds is not None
            and frame_end_seconds <= frame_start_seconds
        ):
            raise ValueError("Frame capture end time must follow its start time.")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")
        capture_dir.mkdir(parents=True, exist_ok=True)
    for name in ("sumo_stdout.log", "sumo_stderr.log"):
        (output_dir / name).write_text("", encoding="utf-8")
    movement_map = json.loads(config.path("movement_map").read_text(encoding="utf-8"))
    conflict_matrix = _read_required_json(project_root / "data" / "metadata" / "junction_82_conflict_matrix.json")
    phase_library = _read_required_json(project_root / "data" / "metadata" / "junction_82_phase_library.json")
    registry = VehicleRegistry(movement_map, config.path("route_file"))
    collector = MetricCollector(output_dir, registry, config.junction_id, config.queue_speed_threshold_mps)
    rule_config = load_rule_config(_rule_config_path(config, project_root), config)
    command = traci_command(
        config=config,
        output_dir=output_dir,
        duration=duration,
        gui=gui,
        gui_delay_ms=gui_delay_ms,
        sumo_binary=sumo_binary,
    )
    sumo_binary_version = _tool_binary_version(str(command[0]))
    runtime_environment = {
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "traci_file": str(Path(traci.__file__).resolve()) if getattr(traci, "__file__", None) else None,
        "traci_version": getattr(traci, "__version__", None),
        "sumo_binary": str(command[0]),
        "sumo_binary_version": sumo_binary_version,
        "sumo_version": sumo_binary_version.get("version") or get_tool_version("sumo-gui" if gui else "sumo"),
        "requested_backend": "sumo-gui+traci" if gui else "sumo+traci",
        "actual_backend": "sumo-gui+traci" if gui else "sumo+traci",
        "backend_fallback_used": False,
    }
    write_effective_config(output_dir / "effective_config.yaml", config, runtime_environment)
    _append_rule_config_to_effective(output_dir / "effective_config.yaml", rule_config)
    controller_type = controller_factory or RuleController
    controller = controller_type(
        movement_map=movement_map,
        conflict_matrix=conflict_matrix,
        phase_library=phase_library,
        hdv_rule_config=load_hdv_rule_config(project_root / "configs" / "hdv_rules.yaml"),
        rule_config=rule_config,
        hierarchical_runtime=hierarchical_runtime,
    )
    departed_total: set[str] = set()
    arrived_total: set[str] = set()
    teleported_total: set[str] = set()
    collided_total: set[str] = set()
    vehicle_colors: dict[str, tuple[int, int, int, int]] = {}
    active_conflict_vehicle_ids: set[str] = set()
    controlled_icv_ids: set[str] = set()
    active_conflict_pairs: set[tuple[str, str]] = set()
    active_conflict_pair_overlays: set[str] = set()
    status_rows: list[dict[str, Any]] = []
    last_status_print = -1.0e9
    start_wall = time.time()
    traci_port: int | None = None
    sumo_process: Any | None = None
    last_observed_simulation_time: float | None = None
    last_successful_simulation_time: float | None = None
    traci_operation: str = "startup"
    captured_frame_count = 0
    next_frame_time = float(frame_start_seconds)
    try:
        traci_port = _allocate_traci_port()
        traci.start(command, port=traci_port)
        try:
            sumo_process = getattr(traci.getConnection(), "_process", None)
        except Exception:
            sumo_process = None
        if gui:
            configure_gui_view(traci, config)
        last_arrived: list[str] = []
        last_teleported: list[str] = []
        last_collided: list[str] = []
        while traci.simulation.getTime() < duration:
            traci_operation = "read_simulation_time"
            simulation_time = float(traci.simulation.getTime())
            last_observed_simulation_time = simulation_time
            traci_operation = "read_vehicle_states"
            states = read_libsumo_vehicle_states(traci, registry, config.junction_id)
            color_runtime_vehicles(
                traci,
                states,
                active_conflict_vehicle_ids,
                vehicle_colors,
                controlled_icv_ids=(
                    controlled_icv_ids if visualize_hierarchical_control else None
                ),
                hdv_color=hdv_color,
            )
            if gui:
                update_conflict_pair_overlays(traci, states, active_conflict_pairs, active_conflict_pair_overlays)
            traci_operation = "read_leader_info"
            leader_info = _leader_info(traci, states)
            controller.observe(
                simulation_time=simulation_time,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=leader_info,
            )
            controller.decide_roadside(simulation_time, libsumo=traci)
            if _due(simulation_time, rule_config["timing"]["vehicle_decision_interval"], config.simulation_step):
                controller.decide_vehicles(simulation_time, libsumo=traci)
                controlled_icv_ids = (
                    current_hierarchical_controlled_icv_ids(controller)
                    if visualize_hierarchical_control
                    else set()
                )
                active_conflict_pairs = current_rule_conflict_pairs(controller, simulation_time)
                active_conflict_vehicle_ids = vehicle_ids_from_conflict_pairs(active_conflict_pairs)
                traci_operation = "update_gui_conflict_visualization_before_execute"
                color_runtime_vehicles(
                    traci,
                    states,
                    active_conflict_vehicle_ids,
                    vehicle_colors,
                    controlled_icv_ids=(
                        controlled_icv_ids if visualize_hierarchical_control else None
                    ),
                    hdv_color=hdv_color,
                )
                if gui:
                    update_conflict_pair_overlays(traci, states, active_conflict_pairs, active_conflict_pair_overlays)
                traci_operation = "execute_rule_controller"
                controller.execute(traci, simulation_time)
                new_status_rows = status_rows_from_controller(controller, states, simulation_time)
                status_rows.extend(new_status_rows)
                if print_status and simulation_time - last_status_print + 1e-9 >= status_interval:
                    print_status_rows(new_status_rows[:8])
                    last_status_print = simulation_time
            controller.tick_phase_time(config.simulation_step)
            if (
                capture_dir is not None
                and simulation_time + 1.0e-9 >= next_frame_time
                and (
                    frame_end_seconds is None
                    or simulation_time <= frame_end_seconds + 1.0e-9
                )
            ):
                frame_path = capture_dir / f"frame_{captured_frame_count:06d}.png"
                traci_operation = "request_gui_video_frame"
                traci.gui.screenshot(
                    "View #0",
                    str(frame_path),
                    int(frame_width),
                    int(frame_height),
                )
                captured_frame_count += 1
                while next_frame_time <= simulation_time + 1.0e-9:
                    next_frame_time += float(frame_interval_seconds)
            traci_operation = "simulationStep"
            traci.simulationStep()
            if wall_step_delay_ms > 0:
                time.sleep(float(wall_step_delay_ms) / 1000.0)
            last_successful_simulation_time = float(traci.simulation.getTime())
            traci_operation = "read_step_departures"
            departed = list(traci.simulation.getDepartedIDList())
            arrived = list(traci.simulation.getArrivedIDList())
            teleported = list(traci.simulation.getStartingTeleportIDList()) + list(traci.simulation.getEndingTeleportIDList())
            collided = _safe_collision_ids(traci.simulation)
            departed_total.update(departed)
            arrived_total.update(arrived)
            teleported_total.update(teleported)
            collided_total.update(collided)
            traci_operation = "read_post_step_vehicle_states"
            post_states = read_libsumo_vehicle_states(traci, registry, config.junction_id)
            color_runtime_vehicles(
                traci,
                post_states,
                active_conflict_vehicle_ids,
                vehicle_colors,
                controlled_icv_ids=(
                    controlled_icv_ids if visualize_hierarchical_control else None
                ),
                hdv_color=hdv_color,
            )
            if gui:
                update_conflict_pair_overlays(traci, post_states, active_conflict_pairs, active_conflict_pair_overlays)
            collector.collect_step(
                float(traci.simulation.getTime()),
                post_states,
                departed=departed,
                arrived=arrived,
                teleported=teleported,
                collided=collided,
            )
            last_arrived = arrived
            last_teleported = teleported
            last_collided = collided
            traci_operation = "read_min_expected_number"
            if traci.simulation.getMinExpectedNumber() == 0:
                break
    except FatalTraCIError as exc:
        diagnostic = write_traci_failure_diagnostic(
            output_dir=output_dir,
            command=command,
            traci_module=traci,
            traci_port=traci_port,
            sumo_process=sumo_process,
            duration=duration,
            gui=gui,
            traci_operation=traci_operation,
            exception=exc,
            last_observed_simulation_time=last_observed_simulation_time,
            last_successful_simulation_time=last_successful_simulation_time,
        )
        raise RuntimeError(
            "SUMO/TraCI connection closed before the GUI run completed. "
            f"operation={traci_operation}, "
            f"last_successful_simulation_time={last_successful_simulation_time}, "
            f"sumo_returncode={diagnostic['sumo_process_returncode']}. "
            f"diagnostic={diagnostic['diagnostic_path']}. "
            f"stderr_tail={diagnostic['sumo_stderr_tail']!r}"
        ) from exc
    finally:
        try:
            traci.close()
        except Exception:
            pass
        controller.close()
    summary = finalize_rule_visualization_episode(
        backend="sumo-gui+traci" if gui else "sumo+traci",
        requested_backend="sumo-gui+traci" if gui else "sumo+traci",
        actual_backend="sumo-gui+traci" if gui else "sumo+traci",
        config=config,
        registry=registry,
        collector=collector,
        controller=controller,
        output_dir=output_dir,
        runtime_environment=runtime_environment,
        duration=duration,
        start_wall=start_wall,
        departed_total=departed_total,
        arrived_total=arrived_total,
        teleported_total=teleported_total,
        collided_total=collided_total,
        status_rows=status_rows,
        sumo_returncode=0,
    )
    summary["gui_frame_capture"] = {
        "enabled": capture_dir is not None,
        "frame_count": captured_frame_count,
        "frame_directory": str(capture_dir) if capture_dir is not None else None,
        "frame_interval_seconds": float(frame_interval_seconds),
        "simulation_start_seconds": float(frame_start_seconds),
        "simulation_end_seconds": (
            float(frame_end_seconds) if frame_end_seconds is not None else None
        ),
        "width": int(frame_width),
        "height": int(frame_height),
    }
    return summary


def run_rule_baseline_libsumo_reference(
    *,
    project_root: Path,
    config: TrafficConfig,
    duration: float,
    output_dir: Path,
) -> dict[str, Any]:
    libsumo_result = import_libsumo_for_runtime()
    if not libsumo_result.ok:
        raise RuntimeError(f"libsumo import failed: {libsumo_result.error_type}: {libsumo_result.error_message}")
    libsumo = libsumo_result.module
    output_dir.mkdir(parents=True, exist_ok=True)
    movement_map = json.loads(config.path("movement_map").read_text(encoding="utf-8"))
    conflict_matrix = _read_required_json(project_root / "data" / "metadata" / "junction_82_conflict_matrix.json")
    phase_library = _read_required_json(project_root / "data" / "metadata" / "junction_82_phase_library.json")
    registry = VehicleRegistry(movement_map, config.path("route_file"))
    collector = MetricCollector(output_dir, registry, config.junction_id, config.queue_speed_threshold_mps)
    rule_config = load_rule_config(_rule_config_path(config, project_root), config)
    controller = RuleController(
        movement_map=movement_map,
        conflict_matrix=conflict_matrix,
        phase_library=phase_library,
        hdv_rule_config=load_hdv_rule_config(project_root / "configs" / "hdv_rules.yaml"),
        rule_config=rule_config,
    )
    runtime_environment = {
        "sys_executable": sys.executable,
        "python_version": sys.version,
        "sumo_version": get_tool_version("sumo"),
        "libsumo_version": libsumo_result.version,
        "libsumo_path": libsumo_result.file_path,
        "requested_backend": "libsumo",
        "actual_backend": "libsumo",
        "backend_fallback_used": False,
    }
    write_effective_config(output_dir / "effective_config.yaml", config, runtime_environment)
    _append_rule_config_to_effective(output_dir / "effective_config.yaml", rule_config)
    departed_total: set[str] = set()
    arrived_total: set[str] = set()
    teleported_total: set[str] = set()
    collided_total: set[str] = set()
    status_rows: list[dict[str, Any]] = []
    start_wall = time.time()
    try:
        libsumo.start(libsumo_reference_command(config, output_dir, duration))
        last_arrived: list[str] = []
        last_teleported: list[str] = []
        last_collided: list[str] = []
        while libsumo.simulation.getTime() < duration:
            simulation_time = float(libsumo.simulation.getTime())
            states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
            leader_info = _leader_info(libsumo, states)
            controller.observe(
                simulation_time=simulation_time,
                vehicle_states=states,
                arrived=last_arrived,
                teleported=last_teleported,
                collided=last_collided,
                leader_info=leader_info,
            )
            controller.decide_roadside(simulation_time, libsumo=libsumo)
            if _due(simulation_time, rule_config["timing"]["vehicle_decision_interval"], config.simulation_step):
                controller.decide_vehicles(simulation_time, libsumo=libsumo)
                controller.execute(libsumo, simulation_time)
                status_rows.extend(status_rows_from_controller(controller, states, simulation_time))
            controller.tick_phase_time(config.simulation_step)
            libsumo.simulationStep()
            departed = list(libsumo.simulation.getDepartedIDList())
            arrived = list(libsumo.simulation.getArrivedIDList())
            teleported = list(libsumo.simulation.getStartingTeleportIDList()) + list(libsumo.simulation.getEndingTeleportIDList())
            collided = _safe_collision_ids(libsumo.simulation)
            departed_total.update(departed)
            arrived_total.update(arrived)
            teleported_total.update(teleported)
            collided_total.update(collided)
            post_states = read_libsumo_vehicle_states(libsumo, registry, config.junction_id)
            collector.collect_step(
                float(libsumo.simulation.getTime()),
                post_states,
                departed=departed,
                arrived=arrived,
                teleported=teleported,
                collided=collided,
            )
            last_arrived = arrived
            last_teleported = teleported
            last_collided = collided
            if libsumo.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        try:
            libsumo.close()
        except Exception:
            pass
        controller.close()
    return finalize_rule_visualization_episode(
        backend="libsumo",
        requested_backend="libsumo",
        actual_backend="libsumo",
        config=config,
        registry=registry,
        collector=collector,
        controller=controller,
        output_dir=output_dir,
        runtime_environment=runtime_environment,
        duration=duration,
        start_wall=start_wall,
        departed_total=departed_total,
        arrived_total=arrived_total,
        teleported_total=teleported_total,
        collided_total=collided_total,
        status_rows=status_rows,
        sumo_returncode=0,
    )


def finalize_rule_visualization_episode(
    *,
    backend: str,
    requested_backend: str,
    actual_backend: str,
    config: TrafficConfig,
    registry: VehicleRegistry,
    collector: MetricCollector,
    controller: RuleController,
    output_dir: Path,
    runtime_environment: dict[str, Any],
    duration: float,
    start_wall: float,
    departed_total: set[str],
    arrived_total: set[str],
    teleported_total: set[str],
    collided_total: set[str],
    status_rows: list[dict[str, Any]],
    sumo_returncode: int,
) -> dict[str, Any]:
    tripinfos = _parse_tripinfo(output_dir / "tripinfo.xml")
    vehroutes = _parse_vehroute(output_dir / "vehroute.xml")
    collided_total |= _parse_collisions(output_dir / "collisions.xml")
    vehicle_summaries = summarize_vehicle_logs(
        registry=registry,
        tripinfos=tripinfos,
        vehroute_edges=vehroutes,
        teleported=teleported_total,
        collided=collided_total,
        route_error=False,
        stuck_vehicle_ids=set(),
    )
    episode_summary = build_episode_summary(
        backend=backend,
        requested_backend=requested_backend,
        actual_backend=actual_backend,
        backend_fallback_used=False,
        libsumo_version=runtime_environment.get("libsumo_version"),
        sumo_version=runtime_environment.get("sumo_version"),
        registry=registry,
        vehicle_summaries=vehicle_summaries,
        global_rows=collector.global_rows,
        route_error_count=0,
        route_error_messages=[],
        sumo_returncode=sumo_returncode,
    )
    controller.finalize(duration)
    rule_metrics = controller.collect_metrics()
    rule_metrics["hard_counters"]["collision_count"] = len(collided_total)
    rule_metrics["hard_counters"]["teleport_count"] = len(teleported_total)
    max_queue = max(
        (
            max(row["E_queue_length"], row["S_queue_length"], row["W_queue_length"], row["N_queue_length"])
            for row in collector.global_rows
        ),
        default=0,
    )
    episode_summary.update(rule_metrics)
    episode_summary.update(
        {
            "run_type": "rule_baseline_gui_visualization",
            "traffic_level": config.traffic_level,
            "icv_penetration": config.icv_penetration,
            "seed": config.seed,
            "duration": float(duration),
            "generated": registry.vehicle_count(),
            "generated_vehicle_count": registry.vehicle_count(),
            "departed": len(departed_total),
            "departed_vehicle_count": len(departed_total),
            "arrived": len(arrived_total),
            "arrived_vehicle_count": len(arrived_total),
            "throughput": len(arrived_total),
            "throughput_vph": len(arrived_total) / duration * 3600.0 if duration else 0.0,
            "average_delay": _mean(float(row.get("time_loss") or 0.0) for row in vehicle_summaries if row.get("depart") is not None),
            "average_waiting_time": _mean(float(row.get("waiting_time") or 0.0) for row in vehicle_summaries if row.get("depart") is not None),
            "max_queue": max_queue,
            "maximum_queue_length": max_queue,
            "collisions": len(collided_total),
            "collision_count": len(collided_total),
            "teleport": len(teleported_total),
            "teleport_count": len(teleported_total),
            "deadlock": 0,
            "deadlock_count": 0,
            "sumo_warning_counts": _sumo_warning_counts(output_dir),
            "runtime_seconds": round(time.time() - start_wall, 3),
            "output_dir": str(output_dir),
            "runtime_environment": runtime_environment,
            "gui_visualization_only": backend == "sumo-gui+traci",
            "rl_components_loaded": False,
            "rule_logic_modified": False,
        }
    )
    for key in HARD_COUNTER_KEYS:
        episode_summary[key] = episode_summary["hard_counters"].get(key, 0)
    collector.write_outputs(vehicle_summaries=vehicle_summaries, episode_summary=episode_summary)
    for key, fields in CSV_FIELDS.items():
        _write_csv(output_dir / f"{key}.csv", fields, controller.rows[key])
    write_status_csv(output_dir / "vehicle_status_events.csv", status_rows)
    write_json(output_dir / "basic_statistics.json", basic_statistics(episode_summary))
    return episode_summary


def run_consistency_check(
    *,
    project_root: Path,
    prepared_config: TrafficConfig,
    scenario_dir: Path,
    duration: float,
    gui_delay_ms: int,
    sumo_binary: Path | None = None,
) -> dict[str, Any]:
    libsumo_dir = scenario_dir / "consistency_libsumo"
    traci_dir = scenario_dir / "consistency_traci"
    libsumo_summary = run_rule_baseline_libsumo_reference(
        project_root=project_root,
        config=_config_with_output(prepared_config, libsumo_dir, project_root),
        duration=duration,
        output_dir=libsumo_dir,
    )
    traci_summary = run_rule_baseline_traci_episode(
        project_root=project_root,
        config=_config_with_output(prepared_config, traci_dir, project_root),
        duration=duration,
        gui=False,
        gui_delay_ms=gui_delay_ms,
        output_dir=traci_dir,
        print_status=False,
        status_interval=1.0,
        sumo_binary=sumo_binary,
    )
    comparison = compare_summaries(libsumo_summary, traci_summary, libsumo_dir, traci_dir)
    write_json(scenario_dir / "consistency_check.json", comparison)
    return comparison


def _config_with_output(config: TrafficConfig, output_dir: Path, project_root: Path) -> TrafficConfig:
    raw = deepcopy(config.raw)
    raw["paths"] = dict(raw["paths"])
    raw["paths"]["output_dir"] = str(output_dir.relative_to(project_root))
    path = output_dir / "effective_input.yaml"
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return load_traffic_config(path, project_root)


def compare_summaries(libsumo: dict[str, Any], traci_summary: dict[str, Any], libsumo_dir: Path, traci_dir: Path) -> dict[str, Any]:
    keys = (
        "generated_vehicle_count",
        "departed_vehicle_count",
        "arrived_vehicle_count",
        "collision_count",
        "teleport_count",
        "deadlock_count",
        "grant_issued_count",
        "grant_consumed_count",
        "grant_expired_count",
        "wait_to_enter_count",
        "enter_to_wait_count",
    )
    differences = {
        key: {"libsumo": libsumo.get(key), "traci": traci_summary.get(key)}
        for key in keys
        if libsumo.get(key) != traci_summary.get(key)
    }
    for key in ("hdv_action_counts", "icv_control_mode_counts"):
        if libsumo.get(key) != traci_summary.get(key):
            differences[key] = {"libsumo": libsumo.get(key), "traci": traci_summary.get(key)}
    route_comparison = compare_vehicle_routes(libsumo_dir / "vehroute.xml", traci_dir / "vehroute.xml")
    if route_comparison["mismatch_count"]:
        differences["route_mismatch_count"] = route_comparison["mismatch_count"]
    hard_errors = {
        "count_mismatch": len(differences),
        "collision_mismatch": int(libsumo.get("collision_count") != traci_summary.get("collision_count")),
        "teleport_mismatch": int(libsumo.get("teleport_count") != traci_summary.get("teleport_count")),
        "deadlock_mismatch": int(libsumo.get("deadlock_count") != traci_summary.get("deadlock_count")),
    }
    return {
        "comparison_scope": "same route, same M7.5 rule controller, same duration; libsumo vs TraCI non-GUI backend",
        "duration": libsumo.get("duration"),
        "libsumo_output_dir": str(libsumo_dir),
        "traci_output_dir": str(traci_dir),
        "differences": differences,
        "route_comparison": route_comparison,
        "hard_errors": hard_errors,
        "all_checked_metrics_match": not differences,
    }


def compare_vehicle_routes(left_path: Path, right_path: Path) -> dict[str, Any]:
    left = _parse_vehroute(left_path)
    right = _parse_vehroute(right_path)
    ids = sorted(set(left) | set(right))
    mismatches = [vehicle_id for vehicle_id in ids if left.get(vehicle_id) != right.get(vehicle_id)]
    return {
        "vehicle_count_union": len(ids),
        "matched_route_count": len(ids) - len(mismatches),
        "mismatch_count": len(mismatches),
        "mismatched_vehicle_ids_first_20": mismatches[:20],
    }


def write_traci_failure_diagnostic(
    *,
    output_dir: Path,
    command: list[str],
    traci_module: Any,
    traci_port: int | None,
    sumo_process: Any | None,
    duration: float,
    gui: bool,
    traci_operation: str,
    exception: BaseException,
    last_observed_simulation_time: float | None,
    last_successful_simulation_time: float | None,
) -> dict[str, Any]:
    stdout_text = _read_text_if_exists(output_dir / "sumo_stdout.log")
    stderr_text = _read_text_if_exists(output_dir / "sumo_stderr.log")
    returncode = _poll_process_returncode(sumo_process)
    diagnostic_path = output_dir / "sumo_traci_failure_diagnostic.json"
    diagnostic = {
        "diagnostic_path": str(diagnostic_path),
        "failure_type": type(exception).__name__,
        "failure_message": str(exception),
        "failure_traceback": traceback.format_exc(),
        "traci_operation": traci_operation,
        "last_observed_simulation_time": last_observed_simulation_time,
        "last_successful_simulation_time": last_successful_simulation_time,
        "sumo_stdout_simulation_end_time": _extract_simulation_end_time(stdout_text),
        "requested_duration": float(duration),
        "gui_requested": bool(gui),
        "gui_close_or_quit_evidence": _gui_close_or_quit_evidence(command, stdout_text, stderr_text, returncode, duration),
        "sumo_process_returncode": returncode,
        "sumo_error_before_traci_exception": _first_nonempty_line(stderr_text),
        "sumo_stderr_tail": _tail_lines(stderr_text, 12),
        "sumo_stdout_tail": _tail_lines(stdout_text, 12),
        "sumo_stderr_complete": stderr_text,
        "sumo_stdout_complete": stdout_text,
        "command": command,
        "traci_port": traci_port,
        "python": {
            "sys_executable": sys.executable,
            "version": sys.version,
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
        },
        "traci": {
            "file": str(Path(traci_module.__file__).resolve()) if getattr(traci_module, "__file__", None) else None,
            "version": getattr(traci_module, "__version__", None),
        },
        "sumo": {
            "binary": command[0] if command else None,
            "binary_version": _tool_binary_version(command[0]) if command else None,
            "resolved_sumo_binary": str(find_tool_binary("sumo")) if _tool_binary_available("sumo") else None,
            "resolved_sumo_gui_binary": str(find_tool_binary("sumo-gui")) if _tool_binary_available("sumo-gui") else None,
            "resolved_sumo_version": get_tool_version("sumo"),
            "resolved_sumo_gui_version": get_tool_version("sumo-gui"),
        },
    }
    write_json(diagnostic_path, diagnostic)
    return diagnostic


def _poll_process_returncode(process: Any | None) -> int | None:
    if process is None:
        return None
    try:
        returncode = process.poll()
    except Exception:
        return None
    if returncode is not None:
        return int(returncode)
    try:
        return int(process.wait(timeout=2.0))
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None


def _read_text_if_exists(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _tail_lines(text: str, count: int) -> str:
    return "\n".join(text.splitlines()[-count:])


def _first_nonempty_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _extract_simulation_end_time(stdout_text: str) -> float | None:
    prefix = "Simulation ended at time:"
    for line in stdout_text.splitlines():
        if prefix not in line:
            continue
        try:
            return float(line.split(prefix, 1)[1].strip().rstrip("."))
        except ValueError:
            return None
    return None


def _gui_close_or_quit_evidence(
    command: list[str],
    stdout_text: str,
    stderr_text: str,
    returncode: int | None,
    duration: float,
) -> dict[str, Any]:
    ended_time = _extract_simulation_end_time(stdout_text)
    stderr_has_error_quit = "Quitting (on error)" in stderr_text
    stderr_has_close = "closed" in stderr_text.lower()
    if stderr_has_error_quit:
        inferred = "sumo_quit_on_error_before_traci_exception"
    elif ended_time is not None and ended_time + 1e-9 < float(duration):
        inferred = "sumo_process_ended_before_requested_duration"
    elif returncode == 0:
        inferred = "sumo_process_exited_without_nonzero_returncode"
    elif returncode is None:
        inferred = "sumo_process_returncode_unavailable_or_still_running"
    else:
        inferred = "sumo_process_failed"
    return {
        "quit_on_end_flag": "--quit-on-end" in command,
        "stderr_has_quitting_on_error": stderr_has_error_quit,
        "stderr_has_closed_text": stderr_has_close,
        "stdout_simulation_end_time": ended_time,
        "returncode": returncode,
        "inferred_shutdown_reason": inferred,
    }


def _tool_binary_available(name: str) -> bool:
    try:
        find_tool_binary(name)
    except FileNotFoundError:
        return False
    return True


def _tool_binary_version(binary: str) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [binary, "--version"],
            check=False,
            text=True,
            capture_output=True,
        )
    except (FileNotFoundError, OSError) as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "version": _first_nonempty_line(completed.stdout),
    }


def traci_command(
    *,
    config: TrafficConfig,
    output_dir: Path,
    duration: float,
    gui: bool,
    gui_delay_ms: int,
    sumo_binary: Path | None,
) -> list[str]:
    binary = Path(sumo_binary) if sumo_binary is not None else find_tool_binary("sumo-gui" if gui else "sumo")
    command = [
        str(binary),
        "-n",
        str(config.path("net_file")),
        "-r",
        str(config.path("route_file")),
        "-b",
        "0",
        "-e",
        str(float(duration)),
        "--step-length",
        str(config.simulation_step),
        "--seed",
        str(config.seed),
        "--no-step-log",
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
    if gui:
        command.extend(["--start", "--quit-on-end", "--delay", str(int(gui_delay_ms))])
    return command


def _allocate_traci_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        raise RuntimeError(
            "TraCI requires permission to allocate a local TCP port. "
            "Run this GUI or TraCI consistency check outside the restricted filesystem/network sandbox."
        ) from exc


def libsumo_reference_command(config: TrafficConfig, output_dir: Path, duration: float) -> list[str]:
    return [
        "sumo",
        "-n",
        str(config.path("net_file")),
        "-r",
        str(config.path("route_file")),
        "-b",
        "0",
        "-e",
        str(float(duration)),
        "--step-length",
        str(config.simulation_step),
        "--seed",
        str(config.seed),
        "--no-step-log",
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


def configure_gui_view(traci: Any, config: TrafficConfig) -> None:
    try:
        center = junction_center(config.path("net_file"), config.junction_id)
        view_id = "View #0"
        traci.gui.setOffset(view_id, center[0], center[1])
        traci.gui.setZoom(view_id, 900.0)
        traci.gui.setSchema(view_id, "real world")
    except Exception:
        return


def junction_center(net_file: Path, junction_id: str) -> tuple[float, float]:
    root = ET.parse(net_file).getroot()
    for junction in root.findall("junction"):
        if junction.get("id") == str(junction_id):
            return float(junction.get("x", "0")), float(junction.get("y", "0"))
    raise ValueError(f"Junction {junction_id!r} not found in {net_file}")


def current_rule_conflict_vehicle_ids(controller: RuleController, simulation_time: float) -> set[str]:
    return vehicle_ids_from_conflict_pairs(current_rule_conflict_pairs(controller, simulation_time))


def current_rule_conflict_pairs(controller: RuleController, simulation_time: float) -> set[tuple[str, str]]:
    conflict_pairs: set[tuple[str, str]] = set()
    for row in getattr(controller, "_current_hdv_decision_rows", []):
        related_ids = _vehicle_ids(row.get("conflicting_vehicle_ids"))
        if not related_ids or row.get("reason_code") == "leader_constraint":
            continue
        conflict_pairs.update(_conflict_pairs_from_row(row["vehicle_id"], related_ids))
    for row in reversed(controller.rows.get("safety_decisions", [])):
        row_time = float(row.get("simulation_time", -1.0))
        if row_time < simulation_time - 1e-9:
            break
        if abs(row_time - simulation_time) > 1e-9:
            continue
        related_ids = _vehicle_ids(row.get("conflicting_vehicle_ids"))
        if not related_ids:
            continue
        conflict_pairs.update(_conflict_pairs_from_row(row["vehicle_id"], related_ids))
    return conflict_pairs


def vehicle_ids_from_conflict_pairs(conflict_pairs: set[tuple[str, str]]) -> set[str]:
    return {vehicle_id for pair in conflict_pairs for vehicle_id in pair}


def color_runtime_vehicles(
    traci: Any,
    states: list[Any],
    conflict_vehicle_ids: set[str],
    vehicle_colors: dict[str, tuple[int, int, int, int]],
    *,
    controlled_icv_ids: set[str] | None = None,
    hdv_color: tuple[int, int, int, int] = HDV_COLOR,
) -> None:
    control_palette_active = controlled_icv_ids is not None
    controlled_icv_ids = controlled_icv_ids or set()
    active_vehicle_ids = {state.vehicle_id for state in states}
    for state in states:
        if state.vehicle_type == "ICV" and control_palette_active:
            target_color = (
                CONTROLLED_ICV_COLOR
                if state.vehicle_id in controlled_icv_ids
                else ICV_COLOR
            )
        elif state.vehicle_id in conflict_vehicle_ids:
            target_color = CONFLICT_COLOR
        else:
            target_color = _base_vehicle_color(state, hdv_color=hdv_color)
        if vehicle_colors.get(state.vehicle_id) == target_color:
            continue
        try:
            traci.vehicle.setColor(state.vehicle_id, target_color)
        except Exception:
            continue
        vehicle_colors[state.vehicle_id] = target_color
    for vehicle_id in set(vehicle_colors) - active_vehicle_ids:
        vehicle_colors.pop(vehicle_id, None)


def update_conflict_pair_overlays(
    traci: Any,
    states: list[Any],
    conflict_pairs: set[tuple[str, str]],
    active_overlay_keys: set[str],
) -> None:
    state_by_id = {state.vehicle_id: state for state in states}
    desired: dict[str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = {}
    for vehicle_a, vehicle_b in sorted(conflict_pairs):
        state_a = state_by_id.get(vehicle_a)
        state_b = state_by_id.get(vehicle_b)
        if state_a is None or state_b is None:
            continue
        key = _conflict_pair_key(vehicle_a, vehicle_b)
        point_a = (float(state_a.x), float(state_a.y))
        point_b = (float(state_b.x), float(state_b.y))
        midpoint = ((point_a[0] + point_b[0]) / 2.0, (point_a[1] + point_b[1]) / 2.0)
        desired[key] = (point_a, point_b, midpoint)

    for key, (point_a, point_b, midpoint) in desired.items():
        line_id = _conflict_line_id(key)
        marker_id = _conflict_marker_id(key)
        if key not in active_overlay_keys:
            if _add_conflict_pair_overlay(traci, line_id, marker_id, point_a, point_b, midpoint):
                active_overlay_keys.add(key)
            continue
        try:
            traci.polygon.setShape(line_id, [point_a, point_b])
            traci.polygon.setColor(line_id, CONFLICT_LINK_COLOR)
            traci.poi.setPosition(marker_id, midpoint[0], midpoint[1])
            traci.poi.setColor(marker_id, CONFLICT_MARKER_COLOR)
        except Exception:
            _discard_conflict_pair_overlay(traci, line_id, marker_id)
            active_overlay_keys.discard(key)

    for key in sorted(active_overlay_keys - set(desired)):
        _discard_conflict_pair_overlay(traci, _conflict_line_id(key), _conflict_marker_id(key))
        active_overlay_keys.discard(key)


def _add_conflict_pair_overlay(
    traci: Any,
    line_id: str,
    marker_id: str,
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    midpoint: tuple[float, float],
) -> bool:
    try:
        traci.polygon.add(
            line_id,
            [point_a, point_b],
            CONFLICT_LINK_COLOR,
            fill=False,
            polygonType="m75_conflict_pair_link",
            layer=250,
            lineWidth=CONFLICT_LINK_WIDTH,
        )
        traci.poi.add(
            marker_id,
            midpoint[0],
            midpoint[1],
            CONFLICT_MARKER_COLOR,
            poiType="m75_conflict_pair_marker",
            layer=251,
            width=8,
            height=8,
        )
        return True
    except Exception:
        _discard_conflict_pair_overlay(traci, line_id, marker_id)
        return False


def _discard_conflict_pair_overlay(traci: Any, line_id: str, marker_id: str) -> None:
    try:
        traci.polygon.remove(line_id, layer=250)
    except Exception:
        pass
    try:
        traci.poi.remove(marker_id, layer=251)
    except Exception:
        pass


def _base_vehicle_color(
    state: Any,
    *,
    hdv_color: tuple[int, int, int, int] = HDV_COLOR,
) -> tuple[int, int, int, int]:
    return ICV_COLOR if state.vehicle_type == "ICV" else hdv_color


def current_hierarchical_controlled_icv_ids(controller: RuleController) -> set[str]:
    """ICVs currently receiving any roadside/model command.

    The visual contract is broader than learned ENTER alone: a roadside WAIT
    is still an active controller intervention and must therefore be yellow.
    Only explicit ``SUMO_NATIVE`` execution remains green.
    """

    controlled: set[str] = set()
    for row in controller._current_control_rows:
        control_mode = str(row.get("control_mode", ""))
        if control_mode and control_mode != "SUMO_NATIVE":
            controlled.add(str(row["vehicle_id"]))
    joint_action = getattr(controller, "current_joint_action", None)
    joint_plan = getattr(controller, "current_joint_plan", None)
    joint_source = str(getattr(joint_action, "source", "")).lower()
    if (
        joint_action is not None
        and ("joint" in joint_source or joint_source.startswith("v26_"))
        and "teacher" not in joint_source
        and joint_plan is not None
    ):
        controlled.update(
            str(passage.vehicle_id)
            for passage in getattr(joint_plan, "passages", ())
        )
    return controlled


def _conflict_pairs_from_row(vehicle_id: Any, related_ids: tuple[str, ...]) -> set[tuple[str, str]]:
    source = str(vehicle_id)
    return {_normalized_conflict_pair(source, related) for related in related_ids if str(related) != source}


def _normalized_conflict_pair(vehicle_a: str, vehicle_b: str) -> tuple[str, str]:
    left, right = sorted((str(vehicle_a), str(vehicle_b)))
    return left, right


def _conflict_pair_key(vehicle_a: str, vehicle_b: str) -> str:
    return "__".join(_normalized_conflict_pair(vehicle_a, vehicle_b))


def _conflict_line_id(key: str) -> str:
    return f"m75_conflict_line__{key}"


def _conflict_marker_id(key: str) -> str:
    return f"m75_conflict_marker__{key}"


def _vehicle_ids(raw: Any) -> tuple[str, ...]:
    if raw in (None, ""):
        return ()
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return tuple(item for item in raw.split() if item)
    if isinstance(raw, (list, tuple, set)):
        return tuple(str(item) for item in raw if str(item))
    return ()


def status_rows_from_controller(controller: RuleController, states: list[Any], simulation_time: float) -> list[dict[str, Any]]:
    state_by_id = {state.vehicle_id: state for state in states}
    rows: list[dict[str, Any]] = []
    latest_control = {row["vehicle_id"]: row for row in controller._current_control_rows}
    for row in controller._current_hdv_decision_rows:
        state = state_by_id.get(row["vehicle_id"])
        rows.append(
            {
                "simulation_time": simulation_time,
                "vehicle_id": row["vehicle_id"],
                "vehicle_type": "HDV",
                "movement_id": row["movement_id"],
                "movement": row["movement_id"],
                "tactical_or_rule_action": row["current_action"],
                "grant_valid": "",
                "control_mode": "",
                "safety_allowed": "",
                "inside_conflict_zone": state.inside_target_junction if state else "",
            }
        )
    for row in latest_control.values():
        state = state_by_id.get(row["vehicle_id"])
        rows.append(
            {
                "simulation_time": simulation_time,
                "vehicle_id": row["vehicle_id"],
                "vehicle_type": "ICV",
                "movement_id": row["movement_id"],
                "movement": row["movement_id"],
                "tactical_or_rule_action": row["tactical_action"],
                "grant_valid": row["grant_valid"],
                "control_mode": row["control_mode"],
                "safety_allowed": row["safety_allowed"],
                "inside_conflict_zone": state.inside_target_junction if state else row["inside_conflict_zone"],
            }
        )
    return rows


def print_status_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        print(
            "time={:.1f} vehicle={} type={} movement={} action={} grant={} control={} safety={} inside={}".format(
                float(row["simulation_time"]),
                row["vehicle_id"],
                row["vehicle_type"],
                row["movement"],
                row["tactical_or_rule_action"],
                row["grant_valid"],
                row["control_mode"],
                row["safety_allowed"],
                row["inside_conflict_zone"],
            ),
            flush=True,
        )


def write_status_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "simulation_time",
        "vehicle_id",
        "vehicle_type",
        "movement_id",
        "movement",
        "tactical_or_rule_action",
        "grant_valid",
        "control_mode",
        "safety_allowed",
        "inside_conflict_zone",
    ]
    _write_csv(path, fields, rows)


def basic_statistics(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "generated": summary["generated"],
        "arrived": summary["arrived"],
        "departed": summary["departed"],
        "throughput": summary["throughput"],
        "throughput_vph": summary["throughput_vph"],
        "average_delay": summary["average_delay"],
        "average_waiting_time": summary["average_waiting_time"],
        "max_queue": summary["max_queue"],
        "collisions": summary["collision_count"],
        "teleport": summary["teleport_count"],
        "deadlock": summary["deadlock_count"],
        "hdv_action_counts": summary["hdv_action_counts"],
        "icv_control_mode_counts": summary["icv_control_mode_counts"],
        "grant_issued": summary["grant_issued_count"],
        "grant_consumed": summary["grant_consumed_count"],
        "grant_expired": summary["grant_expired_count"],
        "hard_counters": summary["hard_counters"],
    }


def _mean(values: Any) -> float:
    items = [float(value) for value in values]
    return sum(items) / len(items) if items else 0.0


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
