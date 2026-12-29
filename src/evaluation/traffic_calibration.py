from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.env.sumo_env import SumoEnv
from src.network.metadata import write_json
from src.traffic.config import MOVEMENT_IDS, TrafficConfig, load_traffic_config, validate_traffic_config
from src.traffic.route_generator import generate_routes


DEMAND_SWEEP_FIELDS = [
    "requested_demand_vph",
    "generated_vehicle_count",
    "departed_vehicle_count",
    "arrived_vehicle_count",
    "completion_ratio",
    "throughput_vph",
    "average_delay",
    "average_waiting_time",
    "maximum_waiting_time",
    "average_queue_length",
    "maximum_queue_length",
    "end_queue_length",
    "queue_growth_slope",
    "route_error_count",
    "teleport_count",
    "collision_count",
    "stuck_vehicle_count",
    "runtime_seconds",
    "actual_backend",
]

SCENARIO_SUMMARY_FIELDS = [
    "scenario",
    "traffic_level",
    "target_demand_vph",
    "target_icv_penetration",
    "actual_icv_penetration",
    "penetration_assignment",
    "generated_vehicle_count",
    "departed_vehicle_count",
    "arrived_vehicle_count",
    "completion_ratio",
    "throughput_vph",
    "average_delay",
    "average_waiting_time",
    "maximum_waiting_time",
    "average_queue_length",
    "maximum_queue_length",
    "end_queue_length",
    "queue_growth_slope",
    "route_error_count",
    "teleport_count",
    "collision_count",
    "stuck_vehicle_count",
    "unfinished_vehicle_count",
    "runtime_seconds",
    "actual_backend",
    "backend_fallback_used",
    "output_dir",
]

BACKEND_VALIDATION_FIELDS = [
    "scenario",
    "requested_backend",
    "actual_backend",
    "backend_fallback_used",
    "libsumo_version",
    "runtime_sys_executable",
    "runtime_libsumo_path",
]

MOVEMENT_COUNT_FIELDS = ["scenario", *MOVEMENT_IDS]

EXTENDED_SCENARIO_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "generated_vehicle_count",
    "generated_during_measurement",
    "departed_vehicle_count",
    "arrived_vehicle_count",
    "arrived_during_measurement",
    "completion_ratio",
    "throughput_vph",
    "throughput_demand_ratio",
    "vehicles_remaining_at_measurement_end",
    "vehicles_remaining_after_cooldown",
    "unfinished_vehicle_count",
    "end_queue_length_at_measurement_end",
    "end_queue_length_after_cooldown",
    "queue_growth_slope",
    "average_delay",
    "average_waiting_time",
    "maximum_waiting_time",
    "average_speed",
    "average_time_loss",
    "route_error_count",
    "teleport_count",
    "collision_count",
    "stuck_vehicle_count",
    "runtime_seconds",
    "requested_backend",
    "actual_backend",
    "backend_fallback_used",
    "target_icv_penetration",
    "actual_icv_penetration",
    "penetration_assignment",
    "output_dir",
]

EXTENDED_AGGREGATE_METRICS = [
    "generated_vehicle_count",
    "generated_during_measurement",
    "arrived_vehicle_count",
    "arrived_during_measurement",
    "completion_ratio",
    "throughput_vph",
    "throughput_demand_ratio",
    "vehicles_remaining_at_measurement_end",
    "vehicles_remaining_after_cooldown",
    "unfinished_vehicle_count",
    "end_queue_length_at_measurement_end",
    "end_queue_length_after_cooldown",
    "queue_growth_slope",
    "average_delay",
    "average_waiting_time",
    "maximum_waiting_time",
    "average_speed",
    "average_time_loss",
    "route_error_count",
    "teleport_count",
    "collision_count",
    "stuck_vehicle_count",
]

CAPACITY_REFINEMENT_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "scheduled_vehicle_count",
    "departed_vehicle_count",
    "arrived_vehicle_count",
    "generated_during_warmup",
    "departed_during_warmup",
    "arrived_during_warmup",
    "generated_during_measurement",
    "departed_during_measurement",
    "arrived_during_measurement",
    "generated_during_cooldown",
    "departed_during_cooldown",
    "arrived_during_cooldown",
    "measurement_end_pending",
    "measurement_end_active",
    "measurement_end_unfinished",
    "cooldown_end_pending",
    "cooldown_end_active",
    "cooldown_end_unfinished",
    "real_stuck_vehicle_count",
    "throughput_vph",
    "effective_departure_demand_vph",
    "throughput_requested_ratio",
    "throughput_departure_ratio",
    "net_accumulation",
    "average_delay",
    "average_waiting_time",
    "average_queue_length",
    "maximum_queue_length",
    "queue_growth_slope",
    "teleport_count",
    "collision_count",
    "route_error_count",
    "runtime_seconds",
    "requested_backend",
    "actual_backend",
    "backend_fallback_used",
    "stable",
    "output_dir",
]

CAPACITY_REFINEMENT_AGGREGATE_METRICS = [
    "scheduled_vehicle_count",
    "departed_vehicle_count",
    "arrived_vehicle_count",
    "generated_during_measurement",
    "departed_during_measurement",
    "arrived_during_measurement",
    "measurement_end_pending",
    "measurement_end_active",
    "measurement_end_unfinished",
    "cooldown_end_pending",
    "cooldown_end_active",
    "cooldown_end_unfinished",
    "real_stuck_vehicle_count",
    "throughput_vph",
    "effective_departure_demand_vph",
    "throughput_requested_ratio",
    "throughput_departure_ratio",
    "net_accumulation",
    "average_delay",
    "average_waiting_time",
    "average_queue_length",
    "maximum_queue_length",
    "queue_growth_slope",
    "teleport_count",
    "collision_count",
    "route_error_count",
]

APPROACH_QUEUE_DETAIL_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "timepoint",
    "approach",
    "vehicle_count",
    "stopped_vehicle_count",
    "queue_length",
    "waiting_time",
    "maximum_queue_length",
    "queue_growth_slope",
]

LOWER_REFINEMENT_FIELDS = CAPACITY_REFINEMENT_FIELDS

LOWER_DEMAND_STATISTICS_FIELDS = [
    "requested_demand_vph",
    "seed_count",
    "seeds",
    "stable_seed_count",
    "unstable_seed_count",
    "stability_rate",
    "throughput_vph_mean",
    "throughput_vph_std",
    "pending_mean",
    "pending_max",
    "active_mean",
    "active_max",
    "average_delay_mean",
    "average_delay_std",
    "average_queue_length_mean",
    "average_queue_length_std",
    "maximum_queue_length_mean",
    "maximum_queue_length_std",
]

DEMAND_BY_APPROACH_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "approach",
    "requested_approach_demand_vph",
    "planned_vehicle_count",
    "departed_vehicle_count",
    "arrived_vehicle_count",
]

DEPART_LANE_AUDIT_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "movement_id",
    "approach",
    "incoming_edge",
    "allowed_depart_lanes",
    "selected_depart_lanes",
    "departLane_setting",
    "planned_vehicle_count",
    "departed_vehicle_count",
    "pending_depart_count",
    "movement_compatible",
]

PENDING_BY_APPROACH_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "timepoint",
    "approach",
    "pending_count",
    "active_count",
]

PENDING_BY_MOVEMENT_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "timepoint",
    "movement_id",
    "approach",
    "turn",
    "pending_count",
    "active_count",
]

PENDING_BY_LANE_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "timepoint",
    "approach",
    "incoming_edge",
    "depart_lane",
    "pending_count",
    "departed_count",
]

COOLDOWN_SENSITIVITY_FIELDS = [
    "scenario",
    "requested_demand_vph",
    "seed",
    "base_cooldown_seconds",
    "sensitivity_cooldown_seconds",
    "base_cooldown_end_pending",
    "base_cooldown_end_active",
    "base_cooldown_end_unfinished",
    "sensitivity_cooldown_end_pending",
    "sensitivity_cooldown_end_active",
    "sensitivity_cooldown_end_unfinished",
    "tail_clearance_resolved",
    "output_dir",
]

ALL_CAPACITY_RESULT_FIELDS = [
    "source",
    "scenario",
    "requested_demand_vph",
    "seed",
    "scheduled_vehicle_count",
    "departed_vehicle_count",
    "arrived_vehicle_count",
    "measurement_end_pending",
    "measurement_end_active",
    "cooldown_end_pending",
    "cooldown_end_active",
    "cooldown_end_unfinished",
    "real_stuck_vehicle_count",
    "throughput_vph",
    "average_delay",
    "average_waiting_time",
    "average_queue_length",
    "maximum_queue_length",
    "queue_growth_slope",
    "route_error_count",
    "teleport_count",
    "collision_count",
    "actual_backend",
    "backend_fallback_used",
    "stable",
    "output_dir",
]


def run_demand_sweep(config_path: Path, project_root: Path) -> dict[str, Any]:
    base_config = load_traffic_config(config_path, project_root)
    sweep = _sweep_settings(base_config)
    output_dir = project_root / sweep["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics: list[dict[str, Any]] = []
    for demand in sweep["demand_levels"]:
        config = build_demand_config(base_config, demand, output_dir)
        metrics.append(run_episode_and_collect_metrics(config, project_root))

    csv_path = output_dir / "demand_sweep.csv"
    _write_csv(csv_path, DEMAND_SWEEP_FIELDS, metrics)
    _write_demand_plots(output_dir, metrics)

    capacity = estimate_capacity(
        metrics,
        completion_ratio_threshold=float(sweep["completion_ratio_threshold"]),
        queue_growth_slope_threshold=float(sweep["queue_growth_slope_threshold"]),
    )
    scenario_configs = generate_stability_scenario_configs(
        base_config=base_config,
        capacity_report=capacity,
        project_root=project_root,
        scenario_config_dir=project_root / "configs" / "experiments" / "stability",
    )
    report = {
        "source_config": str(config_path),
        "demand_levels": sweep["demand_levels"],
        "completion_ratio_threshold": sweep["completion_ratio_threshold"],
        "queue_growth_slope_threshold": sweep["queue_growth_slope_threshold"],
        "metrics": metrics,
        "capacity": capacity,
        "scenario_configs": scenario_configs,
        "outputs": {
            "demand_sweep_csv": str(csv_path),
            "demand_vs_throughput_png": str(output_dir / "demand_vs_throughput.png"),
            "demand_vs_delay_png": str(output_dir / "demand_vs_delay.png"),
            "demand_vs_queue_png": str(output_dir / "demand_vs_queue.png"),
        },
    }
    write_json(output_dir / "calibration_report.json", report)
    return report


def build_demand_config(
    base_config: TrafficConfig,
    demand_vph: int,
    calibration_output_dir: Path,
) -> TrafficConfig:
    raw = copy.deepcopy(base_config.raw)
    raw["traffic_level"] = f"demand_{demand_vph}"
    raw["target_vehicles_per_hour"] = int(demand_vph)
    raw["icv_penetration"] = 0.5
    raw["seed"] = 7
    raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
    raw.setdefault("sumo", {})["backend"] = "libsumo"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    scenario_dir = calibration_output_dir / "episodes" / f"demand_{demand_vph}"
    raw["paths"]["route_file"] = _relpath(scenario_dir / f"demand_{demand_vph}.rou.xml", base_config.project_root)
    raw["paths"]["generation_summary"] = _relpath(
        scenario_dir / "traffic_generation_summary.json",
        base_config.project_root,
    )
    raw["paths"]["output_dir"] = _relpath(scenario_dir, base_config.project_root)
    config = TrafficConfig(
        source_path=base_config.source_path,
        project_root=base_config.project_root,
        raw=raw,
    )
    validate_traffic_config(config)
    return config


def run_episode_and_collect_metrics(
    config: TrafficConfig,
    project_root: Path,
    *,
    env: SumoEnv | None = None,
    force_generate: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    if force_generate:
        generation_summary = generate_routes(config)
    else:
        generation_summary = _load_generation_summary(config)
    local_env = env or SumoEnv(project_root)
    try:
        local_env.reset(config)
        while not local_env.done:
            local_env.step()
    finally:
        if env is None:
            local_env.close()
    runtime_seconds = time.perf_counter() - started
    metrics = collect_episode_metrics(config, generation_summary, runtime_seconds)
    return metrics


def collect_episode_metrics(
    config: TrafficConfig,
    generation_summary: dict[str, Any],
    runtime_seconds: float,
) -> dict[str, Any]:
    output_dir = config.path("output_dir")
    episode_summary = json.loads((output_dir / "episode_summary.json").read_text(encoding="utf-8"))
    vehicle_rows = _read_csv(output_dir / "vehicle_summary.csv")
    global_rows = _read_csv(output_dir / "global_state.csv")
    queue_metrics = compute_queue_metrics(global_rows, config.warmup_seconds)
    maximum_waiting_time = max(
        (_float(row.get("waiting_time")) for row in vehicle_rows),
        default=0.0,
    )
    generated_vehicle_count = int(generation_summary["vehicle_count"])
    arrived_vehicle_count = int(episode_summary["arrived_count"])
    completion_ratio = (
        arrived_vehicle_count / generated_vehicle_count if generated_vehicle_count else 0.0
    )
    throughput_vph = (
        arrived_vehicle_count / (config.demand_seconds / 3600.0)
        if config.demand_seconds > 0
        else 0.0
    )
    return {
        "requested_demand_vph": int(config.target_vehicles_per_hour),
        "generated_vehicle_count": generated_vehicle_count,
        "departed_vehicle_count": int(episode_summary["departed_count"]),
        "arrived_vehicle_count": arrived_vehicle_count,
        "completion_ratio": round(completion_ratio, 6),
        "throughput_vph": round(throughput_vph, 3),
        "average_delay": round(float(episode_summary["average_delay"]), 6),
        "average_waiting_time": round(float(episode_summary["average_waiting_time"]), 6),
        "maximum_waiting_time": round(maximum_waiting_time, 6),
        "average_queue_length": queue_metrics["average_queue_length"],
        "maximum_queue_length": queue_metrics["maximum_queue_length"],
        "end_queue_length": queue_metrics["end_queue_length"],
        "queue_growth_slope": queue_metrics["queue_growth_slope"],
        "route_error_count": int(episode_summary["route_error_count"]),
        "teleport_count": int(episode_summary["teleport_count"]),
        "collision_count": int(episode_summary["collision_count"]),
        "stuck_vehicle_count": int(episode_summary["stuck_count"]),
        "runtime_seconds": round(runtime_seconds, 3),
        "actual_backend": str(episode_summary["actual_backend"]),
    }


def compute_queue_metrics(
    global_rows: list[dict[str, str]],
    warmup_seconds: float,
) -> dict[str, float | int]:
    rows = [
        (
            _float(row.get("simulation_time")),
            sum(int(float(row.get(f"{approach}_queue_length", 0) or 0)) for approach in "ESWN"),
        )
        for row in global_rows
    ]
    if not rows:
        return {
            "average_queue_length": 0.0,
            "maximum_queue_length": 0,
            "end_queue_length": 0,
            "queue_growth_slope": 0.0,
        }
    queues = [queue for _, queue in rows]
    slope_rows = [(time_value, queue) for time_value, queue in rows if time_value >= warmup_seconds]
    slope = 0.0
    if len(slope_rows) >= 2:
        times = np.array([row[0] for row in slope_rows], dtype=float)
        slope_queues = np.array([row[1] for row in slope_rows], dtype=float)
        if float(times[-1] - times[0]) > 0:
            slope = float(np.polyfit(times, slope_queues, 1)[0])
    return {
        "average_queue_length": round(float(sum(queues) / len(queues)), 6),
        "maximum_queue_length": int(max(queues)),
        "end_queue_length": int(queues[-1]),
        "queue_growth_slope": round(slope, 9),
    }


def estimate_capacity(
    metrics: list[dict[str, Any]],
    *,
    completion_ratio_threshold: float,
    queue_growth_slope_threshold: float,
) -> dict[str, Any]:
    sorted_metrics = sorted(metrics, key=lambda row: row["requested_demand_vph"])
    stable_rows = [
        row
        for row in sorted_metrics
        if is_stable(
            row,
            completion_ratio_threshold=completion_ratio_threshold,
            queue_growth_slope_threshold=queue_growth_slope_threshold,
        )
    ]
    unstable_rows = [row for row in sorted_metrics if row not in stable_rows]
    max_stable = max((row["requested_demand_vph"] for row in stable_rows), default=None)
    observed_saturation = bool(unstable_rows)
    capacity_estimated = observed_saturation and max_stable is not None
    basis_capacity = max_stable or max(row["requested_demand_vph"] for row in sorted_metrics)
    recommendations = {
        "low": _round_to_100(0.35 * basis_capacity),
        "medium": _round_to_100(0.65 * basis_capacity),
        "high": _round_to_100(0.90 * basis_capacity),
    }
    return {
        "capacity_estimated": capacity_estimated,
        "observed_saturation": observed_saturation,
        "estimated_max_stable_demand_vph": max_stable if capacity_estimated else None,
        "stable_capacity_lower_bound_vph": max_stable,
        "requires_expanded_scan": not capacity_estimated,
        "recommendations_vph": recommendations,
        "recommendation_basis": (
            "estimated_capacity"
            if capacity_estimated
            else "highest_observed_stable_lower_bound"
        ),
        "stable_demands_vph": [row["requested_demand_vph"] for row in stable_rows],
        "unstable_demands_vph": [row["requested_demand_vph"] for row in unstable_rows],
        "criteria": {
            "completion_ratio_threshold": completion_ratio_threshold,
            "queue_growth_slope_threshold": queue_growth_slope_threshold,
            "route_error_count": 0,
            "teleport_count": 0,
            "collision_count": 0,
            "stuck_vehicle_count": 0,
        },
    }


def is_stable(
    row: dict[str, Any],
    *,
    completion_ratio_threshold: float,
    queue_growth_slope_threshold: float,
) -> bool:
    return (
        int(row["route_error_count"]) == 0
        and int(row["teleport_count"]) == 0
        and int(row["collision_count"]) == 0
        and int(row["stuck_vehicle_count"]) == 0
        and float(row["completion_ratio"]) >= completion_ratio_threshold
        and float(row["queue_growth_slope"]) <= queue_growth_slope_threshold
    )


def generate_stability_scenario_configs(
    *,
    base_config: TrafficConfig,
    capacity_report: dict[str, Any],
    project_root: Path,
    scenario_config_dir: Path,
) -> list[dict[str, Any]]:
    scenario_config_dir.mkdir(parents=True, exist_ok=True)
    levels = capacity_report["recommendations_vph"]
    penetrations = {"30": 0.3, "50": 0.5, "80": 0.8}
    configs: list[dict[str, Any]] = []
    for level in ("low", "medium", "high"):
        for penetration_label, penetration in penetrations.items():
            name = f"{level}_{penetration_label}_seed7"
            scenario_dir = project_root / "outputs" / "stability_matrix" / "scenarios" / name
            raw = copy.deepcopy(base_config.raw)
            raw["traffic_level"] = level
            raw["target_vehicles_per_hour"] = int(levels[level])
            raw["icv_penetration"] = penetration
            raw["seed"] = 7
            raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
            raw.setdefault("sumo", {})["backend"] = "libsumo"
            raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
            raw["paths"]["route_file"] = _relpath(scenario_dir / f"{name}.rou.xml", project_root)
            raw["paths"]["generation_summary"] = _relpath(
                scenario_dir / "traffic_generation_summary.json",
                project_root,
            )
            raw["paths"]["output_dir"] = _relpath(scenario_dir, project_root)
            config_path = scenario_config_dir / f"{name}.yaml"
            config_path.write_text(
                yaml.safe_dump(raw, sort_keys=False, default_flow_style=False),
                encoding="utf-8",
            )
            configs.append(
                {
                    "scenario": name,
                    "config_path": str(config_path),
                    "traffic_level": level,
                    "target_demand_vph": int(levels[level]),
                    "target_icv_penetration": penetration,
                    "output_dir": str(scenario_dir),
                }
            )
    return configs


def load_stability_scenario_configs(project_root: Path) -> list[Path]:
    report_path = project_root / "outputs" / "traffic_calibration" / "calibration_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return [Path(row["config_path"]) for row in report["scenario_configs"]]
    scenario_dir = project_root / "configs" / "experiments" / "stability"
    return sorted(scenario_dir.glob("*_seed7.yaml"))


def run_stability_matrix(project_root: Path) -> dict[str, Any]:
    config_paths = load_stability_scenario_configs(project_root)
    if len(config_paths) != 9:
        raise FileNotFoundError(
            "Expected 9 stability scenario configs. Run scripts/07_calibrate_traffic_levels.py first."
        )
    output_dir = project_root / "outputs" / "stability_matrix"
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_rows: list[dict[str, Any]] = []
    movement_rows: list[dict[str, Any]] = []
    backend_rows: list[dict[str, Any]] = []
    clean_state_rows: list[dict[str, Any]] = []
    env = SumoEnv(project_root)
    try:
        for path in config_paths:
            config = load_traffic_config(path, project_root)
            started = time.perf_counter()
            generation_summary = generate_routes(config)
            env.reset(config)
            clean_state_rows.append(_clean_state_snapshot(path.stem, env))
            while not env.done:
                env.step()
            runtime_seconds = time.perf_counter() - started
            metrics = collect_episode_metrics(config, generation_summary, runtime_seconds)
            summary = json.loads(
                (config.path("output_dir") / "episode_summary.json").read_text(encoding="utf-8")
            )
            scenario_rows.append(_scenario_row(path.stem, config, summary, metrics))
            movement_rows.append(
                {"scenario": path.stem}
                | {movement: summary["movement_counts"].get(movement, 0) for movement in MOVEMENT_IDS}
            )
            runtime = summary.get("runtime_environment", {})
            backend_rows.append(
                {
                    "scenario": path.stem,
                    "requested_backend": summary["requested_backend"],
                    "actual_backend": summary["actual_backend"],
                    "backend_fallback_used": summary["backend_fallback_used"],
                    "libsumo_version": summary.get("libsumo_version"),
                    "runtime_sys_executable": runtime.get("sys_executable"),
                    "runtime_libsumo_path": runtime.get("libsumo_path"),
                }
            )
    finally:
        env.close()

    _write_csv(output_dir / "scenario_summary.csv", SCENARIO_SUMMARY_FIELDS, scenario_rows)
    _write_csv(output_dir / "movement_counts.csv", MOVEMENT_COUNT_FIELDS, movement_rows)
    _write_csv(output_dir / "backend_validation.csv", BACKEND_VALIDATION_FIELDS, backend_rows)
    write_json(
        output_dir / "cross_scenario_state.json",
        {"clean_state_before_each_scenario": clean_state_rows},
    )
    report = {
        "scenario_count": len(scenario_rows),
        "scenarios": scenario_rows,
        "backend_validation": backend_rows,
        "clean_state_before_each_scenario": clean_state_rows,
    }
    write_json(output_dir / "stability_matrix_report.json", report)
    return report


def run_extended_demand_sweep(config_path: Path, project_root: Path) -> dict[str, Any]:
    base_config = load_traffic_config(config_path, project_root)
    settings = _extended_sweep_settings(base_config)
    output_dir = project_root / settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_rows: list[dict[str, Any]] = []
    clean_state_rows: list[dict[str, Any]] = []
    env = SumoEnv(project_root)
    try:
        for demand in settings["demand_levels"]:
            for seed in settings["seeds"]:
                config = build_extended_demand_config(
                    base_config=base_config,
                    demand_vph=int(demand),
                    seed=int(seed),
                    output_root=output_dir,
                )
                started = time.perf_counter()
                generation_summary = generate_routes(config)
                env.reset(config)
                clean_state_rows.append(_clean_state_snapshot(f"demand_{demand}_seed{seed}", env))
                while not env.done:
                    env.step()
                runtime_seconds = time.perf_counter() - started
                scenario_rows.append(
                    collect_extended_episode_metrics(
                        config=config,
                        generation_summary=generation_summary,
                        runtime_seconds=runtime_seconds,
                    )
                )
    finally:
        env.close()

    statistics_rows = aggregate_extended_statistics(scenario_rows)
    diagnosis = diagnose_extended_capacity(
        statistics_rows,
        scenario_rows=scenario_rows,
        max_configured_demand=max(settings["demand_levels"]),
    )
    diagnosis["clean_state_before_each_scenario"] = clean_state_rows
    _write_csv(output_dir / "scenario_results.csv", EXTENDED_SCENARIO_FIELDS, scenario_rows)
    _write_csv(
        output_dir / "demand_seed_statistics.csv",
        _extended_statistics_fields(),
        statistics_rows,
    )
    write_json(output_dir / "capacity_diagnosis.json", diagnosis)
    _write_extended_plots(output_dir, statistics_rows)
    return {
        "settings": settings,
        "scenario_results": scenario_rows,
        "statistics": statistics_rows,
        "capacity_diagnosis": diagnosis,
    }


def run_capacity_refinement(config_path: Path, project_root: Path) -> dict[str, Any]:
    base_config = load_traffic_config(config_path, project_root)
    settings = _capacity_refinement_settings(base_config)
    output_dir = project_root / settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_rows: list[dict[str, Any]] = []
    queue_detail_rows: list[dict[str, Any]] = []
    clean_state_rows: list[dict[str, Any]] = []
    env = SumoEnv(project_root)
    try:
        for demand in settings["demand_levels"]:
            for seed in settings["seeds"]:
                config = build_capacity_refinement_config(
                    base_config=base_config,
                    demand_vph=int(demand),
                    seed=int(seed),
                    output_root=output_dir,
                )
                started = time.perf_counter()
                generation_summary = generate_routes(config)
                env.reset(config)
                clean_state_rows.append(_clean_state_snapshot(f"demand_{demand}_seed{seed}", env))
                while not env.done:
                    env.step()
                runtime_seconds = time.perf_counter() - started
                row, detail_rows = collect_capacity_refinement_metrics(
                    config=config,
                    generation_summary=generation_summary,
                    runtime_seconds=runtime_seconds,
                )
                scenario_rows.append(row)
                queue_detail_rows.extend(detail_rows)
    finally:
        env.close()

    statistics_rows = aggregate_capacity_refinement_statistics(scenario_rows)
    report = diagnose_refined_capacity(statistics_rows, scenario_rows=scenario_rows)
    report["clean_state_before_each_scenario"] = clean_state_rows
    report["queue_metric_definition"] = {
        "queue_length": (
            "Vehicles currently on Junction 82 incoming edges with speed below "
            "metrics.queue_speed_threshold_mps; pending departures are excluded."
        ),
        "queue_speed_threshold_mps": base_config.queue_speed_threshold_mps,
        "stuck_vehicle_count": (
            "Vehicles already inserted into the network with speed below "
            "metrics.stuck_speed_threshold_mps continuously for at least "
            "metrics.stuck_duration_threshold_seconds."
        ),
        "stuck_speed_threshold_mps": base_config.stuck_speed_threshold_mps,
        "stuck_duration_threshold_seconds": base_config.stuck_duration_threshold_seconds,
    }

    _write_csv(output_dir / "scenario_results.csv", CAPACITY_REFINEMENT_FIELDS, scenario_rows)
    _write_csv(
        output_dir / "demand_statistics.csv",
        _capacity_refinement_statistics_fields(),
        statistics_rows,
    )
    _write_csv(
        output_dir / "approach_queue_details.csv",
        APPROACH_QUEUE_DETAIL_FIELDS,
        queue_detail_rows,
    )
    write_json(output_dir / "capacity_final_report.json", report)
    _write_capacity_refinement_plots(output_dir, statistics_rows)
    return {
        "settings": settings,
        "scenario_results": scenario_rows,
        "statistics": statistics_rows,
        "capacity_final_report": report,
    }


def run_capacity_lower_refinement(config_path: Path, project_root: Path) -> dict[str, Any]:
    base_config = load_traffic_config(config_path, project_root)
    settings = _capacity_lower_refinement_settings(base_config)
    output_dir = project_root / settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_rows: list[dict[str, Any]] = []
    demand_by_approach_rows: list[dict[str, Any]] = []
    depart_lane_rows: list[dict[str, Any]] = []
    pending_approach_rows: list[dict[str, Any]] = []
    pending_movement_rows: list[dict[str, Any]] = []
    pending_lane_rows: list[dict[str, Any]] = []
    clean_state_rows: list[dict[str, Any]] = []
    env = SumoEnv(project_root)
    try:
        for demand in settings["demand_levels"]:
            for seed in settings["seeds"]:
                config = build_capacity_lower_refinement_config(
                    base_config=base_config,
                    demand_vph=int(demand),
                    seed=int(seed),
                    output_root=output_dir,
                    cooldown_seconds=base_config.cooldown_seconds,
                    suffix="",
                )
                started = time.perf_counter()
                generation_summary = generate_routes(config)
                env.reset(config)
                clean_state_rows.append(_clean_state_snapshot(f"demand_{demand}_seed{seed}", env))
                while not env.done:
                    env.step()
                runtime_seconds = time.perf_counter() - started
                row, _ = collect_capacity_refinement_metrics(
                    config=config,
                    generation_summary=generation_summary,
                    runtime_seconds=runtime_seconds,
                )
                scenario_rows.append(row)
                audits = collect_lower_refinement_audits(
                    config=config,
                    generation_summary=generation_summary,
                    scenario_row=row,
                )
                demand_by_approach_rows.extend(audits["demand_by_approach"])
                depart_lane_rows.extend(audits["depart_lane_audit"])
                pending_approach_rows.extend(audits["pending_by_approach"])
                pending_movement_rows.extend(audits["pending_by_movement"])
                pending_lane_rows.extend(audits["pending_by_lane"])
    finally:
        env.close()

    statistics_rows = aggregate_lower_refinement_statistics(scenario_rows)
    report = diagnose_lower_refined_capacity(
        statistics_rows,
        scenario_rows=scenario_rows,
        pending_by_approach=pending_approach_rows,
        pending_by_movement=pending_movement_rows,
        depart_lane_audit=depart_lane_rows,
        base_config=base_config,
    )
    sensitivity_rows = run_cooldown_sensitivity(
        base_config=base_config,
        scenario_rows=scenario_rows,
        project_root=project_root,
        output_root=output_dir,
        sensitivity_cooldown_seconds=float(settings["sensitivity_cooldown_seconds"]),
    )
    report["cooldown_sensitivity"] = sensitivity_rows
    report["clean_state_before_each_scenario"] = clean_state_rows

    _write_csv(output_dir / "scenario_results.csv", LOWER_REFINEMENT_FIELDS, scenario_rows)
    _write_csv(output_dir / "demand_statistics.csv", LOWER_DEMAND_STATISTICS_FIELDS, statistics_rows)
    _write_csv(output_dir / "demand_by_approach.csv", DEMAND_BY_APPROACH_FIELDS, demand_by_approach_rows)
    _write_csv(output_dir / "depart_lane_audit.csv", DEPART_LANE_AUDIT_FIELDS, depart_lane_rows)
    _write_csv(output_dir / "pending_by_approach.csv", PENDING_BY_APPROACH_FIELDS, pending_approach_rows)
    _write_csv(output_dir / "pending_by_movement.csv", PENDING_BY_MOVEMENT_FIELDS, pending_movement_rows)
    _write_csv(output_dir / "pending_by_lane.csv", PENDING_BY_LANE_FIELDS, pending_lane_rows)
    _write_csv(output_dir / "cooldown_sensitivity.csv", COOLDOWN_SENSITIVITY_FIELDS, sensitivity_rows)
    write_json(output_dir / "capacity_report.json", report)
    _write_lower_refinement_plots(
        output_dir=output_dir,
        statistics_rows=statistics_rows,
        pending_by_approach=pending_approach_rows,
        pending_by_movement=pending_movement_rows,
    )
    return {
        "settings": settings,
        "scenario_results": scenario_rows,
        "statistics": statistics_rows,
        "capacity_report": report,
    }


def run_capacity_final_refinement(config_path: Path, project_root: Path) -> dict[str, Any]:
    base_config = load_traffic_config(config_path, project_root)
    settings = _capacity_final_refinement_settings(base_config)
    output_dir = project_root / settings["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_rows: list[dict[str, Any]] = []
    clean_state_rows: list[dict[str, Any]] = []
    env = SumoEnv(project_root)
    try:
        for demand in settings["demand_levels"]:
            for seed in settings["seeds"]:
                config = build_capacity_final_refinement_config(
                    base_config=base_config,
                    demand_vph=int(demand),
                    seed=int(seed),
                    output_root=output_dir,
                )
                started = time.perf_counter()
                generation_summary = generate_routes(config)
                env.reset(config)
                clean_state_rows.append(_clean_state_snapshot(f"demand_{demand}_seed{seed}", env))
                while not env.done:
                    env.step()
                runtime_seconds = time.perf_counter() - started
                row, _ = collect_capacity_refinement_metrics(
                    config=config,
                    generation_summary=generation_summary,
                    runtime_seconds=runtime_seconds,
                )
                scenario_rows.append(row)
    finally:
        env.close()

    statistics_rows = aggregate_capacity_refinement_statistics(scenario_rows)
    all_rows = collect_all_capacity_results(
        project_root=project_root,
        final_rows=scenario_rows,
    )
    all_statistics = aggregate_final_capacity_statistics(all_rows)
    report = diagnose_final_capacity(
        final_statistics=statistics_rows,
        all_statistics=all_statistics,
        all_rows=all_rows,
        base_config=base_config,
        project_root=project_root,
    )
    report["clean_state_before_each_scenario"] = clean_state_rows
    generated_configs = write_recommended_traffic_configs(
        base_config=base_config,
        recommendations=report["recommended_main_demands"],
        project_root=project_root,
    )
    report["generated_traffic_configs"] = generated_configs

    _write_csv(output_dir / "scenario_results.csv", CAPACITY_REFINEMENT_FIELDS, scenario_rows)
    _write_csv(
        output_dir / "demand_statistics.csv",
        _capacity_refinement_statistics_fields(),
        statistics_rows,
    )
    _write_csv(output_dir / "all_capacity_results.csv", ALL_CAPACITY_RESULT_FIELDS, all_rows)
    write_json(output_dir / "final_capacity_report.json", report)
    _write_final_capacity_plots(output_dir, all_statistics)
    return {
        "settings": settings,
        "scenario_results": scenario_rows,
        "statistics": statistics_rows,
        "all_capacity_results": all_rows,
        "final_capacity_report": report,
    }


def build_extended_demand_config(
    *,
    base_config: TrafficConfig,
    demand_vph: int,
    seed: int,
    output_root: Path,
) -> TrafficConfig:
    raw = copy.deepcopy(base_config.raw)
    raw["traffic_level"] = f"extended_{demand_vph}_seed{seed}"
    raw["target_vehicles_per_hour"] = int(demand_vph)
    raw["icv_penetration"] = 0.5
    raw["seed"] = int(seed)
    raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
    raw.setdefault("sumo", {})["backend"] = "libsumo"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    scenario_dir = output_root / "scenarios" / f"demand_{demand_vph}_seed{seed}"
    raw["paths"]["route_file"] = _relpath(
        scenario_dir / f"demand_{demand_vph}_seed{seed}.rou.xml",
        base_config.project_root,
    )
    raw["paths"]["generation_summary"] = _relpath(
        scenario_dir / "traffic_generation_summary.json",
        base_config.project_root,
    )
    raw["paths"]["output_dir"] = _relpath(scenario_dir, base_config.project_root)
    config = TrafficConfig(
        source_path=base_config.source_path,
        project_root=base_config.project_root,
        raw=raw,
    )
    validate_traffic_config(config)
    return config


def build_capacity_refinement_config(
    *,
    base_config: TrafficConfig,
    demand_vph: int,
    seed: int,
    output_root: Path,
) -> TrafficConfig:
    raw = copy.deepcopy(base_config.raw)
    raw["traffic_level"] = f"capacity_{demand_vph}_seed{seed}"
    raw["target_vehicles_per_hour"] = int(demand_vph)
    raw["icv_penetration"] = 0.5
    raw["seed"] = int(seed)
    raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
    raw.setdefault("sumo", {})["backend"] = "libsumo"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    scenario_dir = output_root / "scenarios" / f"demand_{demand_vph}_seed{seed}"
    raw["paths"]["route_file"] = _relpath(
        scenario_dir / f"demand_{demand_vph}_seed{seed}.rou.xml",
        base_config.project_root,
    )
    raw["paths"]["generation_summary"] = _relpath(
        scenario_dir / "traffic_generation_summary.json",
        base_config.project_root,
    )
    raw["paths"]["output_dir"] = _relpath(scenario_dir, base_config.project_root)
    config = TrafficConfig(
        source_path=base_config.source_path,
        project_root=base_config.project_root,
        raw=raw,
    )
    validate_traffic_config(config)
    return config


def build_capacity_lower_refinement_config(
    *,
    base_config: TrafficConfig,
    demand_vph: int,
    seed: int,
    output_root: Path,
    cooldown_seconds: float,
    suffix: str,
) -> TrafficConfig:
    raw = copy.deepcopy(base_config.raw)
    raw["traffic_level"] = f"lower_capacity_{demand_vph}_seed{seed}{suffix}"
    raw["target_vehicles_per_hour"] = int(demand_vph)
    raw["icv_penetration"] = 0.5
    raw["seed"] = int(seed)
    raw["cooldown_seconds"] = cooldown_seconds
    raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
    raw.setdefault("sumo", {})["backend"] = "libsumo"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    dirname = f"demand_{demand_vph}_seed{seed}{suffix}"
    scenario_dir = output_root / "scenarios" / dirname
    raw["paths"]["route_file"] = _relpath(
        scenario_dir / f"{dirname}.rou.xml",
        base_config.project_root,
    )
    raw["paths"]["generation_summary"] = _relpath(
        scenario_dir / "traffic_generation_summary.json",
        base_config.project_root,
    )
    raw["paths"]["output_dir"] = _relpath(scenario_dir, base_config.project_root)
    config = TrafficConfig(
        source_path=base_config.source_path,
        project_root=base_config.project_root,
        raw=raw,
    )
    validate_traffic_config(config)
    return config


def build_capacity_final_refinement_config(
    *,
    base_config: TrafficConfig,
    demand_vph: int,
    seed: int,
    output_root: Path,
) -> TrafficConfig:
    raw = copy.deepcopy(base_config.raw)
    raw["traffic_level"] = f"final_capacity_{demand_vph}_seed{seed}"
    raw["target_vehicles_per_hour"] = int(demand_vph)
    raw["icv_penetration"] = 0.5
    raw["seed"] = int(seed)
    raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
    raw.setdefault("sumo", {})["backend"] = "libsumo"
    raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
    scenario_dir = output_root / "scenarios" / f"demand_{demand_vph}_seed{seed}"
    raw["paths"]["route_file"] = _relpath(
        scenario_dir / f"demand_{demand_vph}_seed{seed}.rou.xml",
        base_config.project_root,
    )
    raw["paths"]["generation_summary"] = _relpath(
        scenario_dir / "traffic_generation_summary.json",
        base_config.project_root,
    )
    raw["paths"]["output_dir"] = _relpath(scenario_dir, base_config.project_root)
    config = TrafficConfig(
        source_path=base_config.source_path,
        project_root=base_config.project_root,
        raw=raw,
    )
    validate_traffic_config(config)
    return config


def collect_extended_episode_metrics(
    *,
    config: TrafficConfig,
    generation_summary: dict[str, Any],
    runtime_seconds: float,
) -> dict[str, Any]:
    output_dir = config.path("output_dir")
    summary = json.loads((output_dir / "episode_summary.json").read_text(encoding="utf-8"))
    vehicles = _read_csv(output_dir / "vehicle_summary.csv")
    global_rows = _read_csv(output_dir / "global_state.csv")
    trajectory_rows = _read_csv(output_dir / "vehicle_trajectory.csv")
    measurement_start = config.warmup_seconds
    measurement_end = config.demand_seconds
    measurement_seconds = config.simulation_seconds
    generated_vehicle_count = int(generation_summary["vehicle_count"])
    generated_during_measurement = sum(
        1
        for row in vehicles
        if measurement_start <= _float(row.get("scheduled_depart")) <= measurement_end
    )
    arrived_during_measurement = sum(
        1
        for row in vehicles
        if row.get("arrival") not in ("", None)
        and measurement_start <= _float(row.get("arrival")) <= measurement_end
    )
    departed_by_measurement_end = sum(
        1
        for row in vehicles
        if row.get("depart") not in ("", None) and _float(row.get("depart")) <= measurement_end
    )
    arrived_by_measurement_end = sum(
        1
        for row in vehicles
        if row.get("arrival") not in ("", None) and _float(row.get("arrival")) <= measurement_end
    )
    arrived_after_cooldown = int(summary["arrived_count"])
    scheduled_by_measurement_end = sum(
        1 for row in vehicles if _float(row.get("scheduled_depart")) <= measurement_end
    )
    scheduled_by_cooldown_end = sum(
        1 for row in vehicles if _float(row.get("scheduled_depart")) <= config.end_seconds
    )
    remaining_at_measurement_end = (
        scheduled_by_measurement_end - arrived_by_measurement_end
    )
    remaining_after_cooldown = scheduled_by_cooldown_end - arrived_after_cooldown
    queue_metrics = compute_queue_metrics(global_rows, measurement_start)
    measurement_queue = queue_length_at(global_rows, measurement_end)
    cooldown_queue = queue_length_at(global_rows, config.end_seconds)
    average_speed = average_trajectory_speed(
        trajectory_rows,
        start_time=measurement_start,
        end_time=measurement_end,
    )
    maximum_waiting_time = max(
        (_float(row.get("waiting_time")) for row in vehicles),
        default=0.0,
    )
    throughput_vph = (
        arrived_during_measurement / (measurement_seconds / 3600.0)
        if measurement_seconds > 0
        else 0.0
    )
    demand = int(config.target_vehicles_per_hour)
    return {
        "scenario": f"demand_{demand}_seed{config.seed}",
        "requested_demand_vph": demand,
        "seed": config.seed,
        "generated_vehicle_count": generated_vehicle_count,
        "generated_during_measurement": generated_during_measurement,
        "departed_vehicle_count": int(summary["departed_count"]),
        "arrived_vehicle_count": arrived_after_cooldown,
        "arrived_during_measurement": arrived_during_measurement,
        "completion_ratio": round(
            arrived_after_cooldown / generated_vehicle_count if generated_vehicle_count else 0.0,
            6,
        ),
        "throughput_vph": round(throughput_vph, 6),
        "throughput_demand_ratio": round(throughput_vph / demand if demand else 0.0, 6),
        "vehicles_remaining_at_measurement_end": remaining_at_measurement_end,
        "vehicles_remaining_after_cooldown": remaining_after_cooldown,
        "unfinished_vehicle_count": int(summary["stuck_count"]),
        "end_queue_length_at_measurement_end": measurement_queue,
        "end_queue_length_after_cooldown": cooldown_queue,
        "queue_growth_slope": queue_metrics["queue_growth_slope"],
        "average_delay": round(float(summary["average_delay"]), 6),
        "average_waiting_time": round(float(summary["average_waiting_time"]), 6),
        "maximum_waiting_time": round(maximum_waiting_time, 6),
        "average_speed": average_speed,
        "average_time_loss": round(float(summary["average_delay"]), 6),
        "route_error_count": int(summary["route_error_count"]),
        "teleport_count": int(summary["teleport_count"]),
        "collision_count": int(summary["collision_count"]),
        "stuck_vehicle_count": int(summary["stuck_count"]),
        "runtime_seconds": round(runtime_seconds, 3),
        "requested_backend": str(summary["requested_backend"]),
        "actual_backend": str(summary["actual_backend"]),
        "backend_fallback_used": bool(summary["backend_fallback_used"]),
        "target_icv_penetration": float(summary["target_icv_penetration"]),
        "actual_icv_penetration": float(summary["actual_icv_penetration"]),
        "penetration_assignment": str(summary["penetration_assignment"]),
        "output_dir": str(output_dir),
    }


def queue_length_at(global_rows: list[dict[str, str]], simulation_time: float) -> int:
    if not global_rows:
        return 0
    candidates = [
        row for row in global_rows if _float(row.get("simulation_time")) <= simulation_time
    ]
    row = candidates[-1] if candidates else global_rows[0]
    return sum(int(float(row.get(f"{approach}_queue_length", 0) or 0)) for approach in "ESWN")


def average_trajectory_speed(
    trajectory_rows: list[dict[str, str]],
    *,
    start_time: float,
    end_time: float,
) -> float:
    speeds = [
        _float(row.get("speed"))
        for row in trajectory_rows
        if start_time <= _float(row.get("simulation_time")) <= end_time
    ]
    return round(float(sum(speeds) / len(speeds)), 6) if speeds else 0.0


def collect_capacity_refinement_metrics(
    *,
    config: TrafficConfig,
    generation_summary: dict[str, Any],
    runtime_seconds: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output_dir = config.path("output_dir")
    summary = json.loads((output_dir / "episode_summary.json").read_text(encoding="utf-8"))
    vehicles = _read_csv(output_dir / "vehicle_summary.csv")
    global_rows = _read_csv(output_dir / "global_state.csv")
    scenario = f"demand_{int(config.target_vehicles_per_hour)}_seed{config.seed}"
    warmup_end = config.warmup_seconds
    measurement_end = config.demand_seconds
    cooldown_end = config.end_seconds
    measurement_seconds = config.simulation_seconds

    measurement_accounting = vehicle_accounting_at(vehicles, measurement_end)
    cooldown_accounting = vehicle_accounting_at(vehicles, cooldown_end)
    _validate_accounting_identity(measurement_accounting, "measurement_end")
    _validate_accounting_identity(cooldown_accounting, "cooldown_end")

    window_counts = compute_window_counts(
        vehicles,
        warmup_end=warmup_end,
        measurement_end=measurement_end,
        cooldown_end=cooldown_end,
    )
    measurement_queue = compute_approach_queue_metrics(
        global_rows,
        start_time=warmup_end,
        end_time=measurement_end,
    )
    cooldown_queue = compute_approach_queue_metrics(
        global_rows,
        start_time=warmup_end,
        end_time=cooldown_end,
    )
    total_measurement_queue = aggregate_approach_queue_metrics(measurement_queue)
    throughput_vph = (
        window_counts["arrived_during_measurement"] / (measurement_seconds / 3600.0)
        if measurement_seconds > 0
        else 0.0
    )
    effective_departure_demand_vph = (
        window_counts["departed_during_measurement"] / (measurement_seconds / 3600.0)
        if measurement_seconds > 0
        else 0.0
    )
    demand = int(config.target_vehicles_per_hour)
    real_stuck_count = int(summary["stuck_count"])
    stable = is_capacity_refinement_stable(
        {
            "actual_backend": str(summary["actual_backend"]),
            "backend_fallback_used": bool(summary["backend_fallback_used"]),
            "route_error_count": int(summary["route_error_count"]),
            "teleport_count": int(summary["teleport_count"]),
            "collision_count": int(summary["collision_count"]),
            "cooldown_end_pending": cooldown_accounting["pending_depart_count"],
            "cooldown_end_active": cooldown_accounting["active_vehicle_count"],
            "cooldown_end_unfinished": cooldown_accounting["unfinished_vehicle_count"],
            "queue_growth_slope": total_measurement_queue["queue_growth_slope"],
        }
    )
    row: dict[str, Any] = {
        "scenario": scenario,
        "requested_demand_vph": demand,
        "seed": config.seed,
        "scheduled_vehicle_count": int(generation_summary["vehicle_count"]),
        "departed_vehicle_count": int(summary["departed_count"]),
        "arrived_vehicle_count": int(summary["arrived_count"]),
        **window_counts,
        "measurement_end_pending": measurement_accounting["pending_depart_count"],
        "measurement_end_active": measurement_accounting["active_vehicle_count"],
        "measurement_end_unfinished": measurement_accounting["unfinished_vehicle_count"],
        "cooldown_end_pending": cooldown_accounting["pending_depart_count"],
        "cooldown_end_active": cooldown_accounting["active_vehicle_count"],
        "cooldown_end_unfinished": cooldown_accounting["unfinished_vehicle_count"],
        "real_stuck_vehicle_count": real_stuck_count,
        "throughput_vph": round(throughput_vph, 6),
        "effective_departure_demand_vph": round(effective_departure_demand_vph, 6),
        "throughput_requested_ratio": round(throughput_vph / demand if demand else 0.0, 6),
        "throughput_departure_ratio": round(
            throughput_vph / effective_departure_demand_vph
            if effective_departure_demand_vph > 0
            else 0.0,
            6,
        ),
        "net_accumulation": (
            window_counts["departed_during_measurement"]
            - window_counts["arrived_during_measurement"]
        ),
        "average_delay": round(float(summary["average_delay"]), 6),
        "average_waiting_time": round(float(summary["average_waiting_time"]), 6),
        "average_queue_length": total_measurement_queue["average_queue_length"],
        "maximum_queue_length": total_measurement_queue["maximum_queue_length"],
        "queue_growth_slope": total_measurement_queue["queue_growth_slope"],
        "teleport_count": int(summary["teleport_count"]),
        "collision_count": int(summary["collision_count"]),
        "route_error_count": int(summary["route_error_count"]),
        "runtime_seconds": round(runtime_seconds, 3),
        "requested_backend": str(summary["requested_backend"]),
        "actual_backend": str(summary["actual_backend"]),
        "backend_fallback_used": bool(summary["backend_fallback_used"]),
        "stable": stable,
        "output_dir": str(output_dir),
    }
    detail_rows = build_approach_queue_detail_rows(
        scenario=scenario,
        demand=demand,
        seed=config.seed,
        measurement_queue=measurement_queue,
        cooldown_queue=cooldown_queue,
    )
    return row, detail_rows


def vehicle_accounting_at(
    vehicles: list[dict[str, str]],
    simulation_time: float,
) -> dict[str, int]:
    scheduled_ids = {
        row["vehicle_id"]
        for row in vehicles
        if _float(row.get("scheduled_depart", row.get("depart"))) <= simulation_time
    }
    departed_ids = {
        row["vehicle_id"]
        for row in vehicles
        if row.get("depart") not in ("", None) and _float(row.get("depart")) <= simulation_time
    }
    arrived_ids = {
        row["vehicle_id"]
        for row in vehicles
        if row.get("arrival") not in ("", None) and _float(row.get("arrival")) <= simulation_time
    }
    pending = scheduled_ids - departed_ids
    active = departed_ids - arrived_ids
    return {
        "scheduled_vehicle_count": len(scheduled_ids),
        "departed_vehicle_count": len(departed_ids),
        "arrived_vehicle_count": len(arrived_ids),
        "pending_depart_count": len(pending),
        "active_vehicle_count": len(active),
        "unfinished_vehicle_count": len(pending) + len(active),
    }


def compute_window_counts(
    vehicles: list[dict[str, str]],
    *,
    warmup_end: float,
    measurement_end: float,
    cooldown_end: float,
) -> dict[str, int]:
    return {
        "generated_during_warmup": _count_time_window(
            vehicles, "scheduled_depart", 0.0, warmup_end
        ),
        "departed_during_warmup": _count_time_window(vehicles, "depart", 0.0, warmup_end),
        "arrived_during_warmup": _count_time_window(vehicles, "arrival", 0.0, warmup_end),
        "generated_during_measurement": _count_time_window(
            vehicles, "scheduled_depart", warmup_end, measurement_end
        ),
        "departed_during_measurement": _count_time_window(
            vehicles, "depart", warmup_end, measurement_end
        ),
        "arrived_during_measurement": _count_time_window(
            vehicles, "arrival", warmup_end, measurement_end
        ),
        "generated_during_cooldown": _count_time_window(
            vehicles, "scheduled_depart", measurement_end, cooldown_end
        ),
        "departed_during_cooldown": _count_time_window(
            vehicles, "depart", measurement_end, cooldown_end
        ),
        "arrived_during_cooldown": _count_time_window(
            vehicles, "arrival", measurement_end, cooldown_end
        ),
    }


def compute_approach_queue_metrics(
    global_rows: list[dict[str, str]],
    *,
    start_time: float,
    end_time: float,
) -> dict[str, dict[str, float | int]]:
    rows = [
        row
        for row in global_rows
        if start_time <= _float(row.get("simulation_time")) <= end_time
    ]
    if not rows and global_rows:
        rows = [global_rows[-1]]
    output: dict[str, dict[str, float | int]] = {}
    for approach in "ESWN":
        queue_values = [int(float(row.get(f"{approach}_queue_length", 0) or 0)) for row in rows]
        vehicle_values = [int(float(row.get(f"{approach}_vehicle_count", 0) or 0)) for row in rows]
        stopped_values = [
            int(
                float(
                    row.get(
                        f"{approach}_stopped_vehicle_count",
                        row.get(f"{approach}_queue_length", 0),
                    )
                    or 0
                )
            )
            for row in rows
        ]
        waiting_values = [_float(row.get(f"{approach}_waiting_time")) for row in rows]
        times = [_float(row.get("simulation_time")) for row in rows]
        output[approach] = {
            "vehicle_count": vehicle_values[-1] if vehicle_values else 0,
            "stopped_vehicle_count": stopped_values[-1] if stopped_values else 0,
            "queue_length": queue_values[-1] if queue_values else 0,
            "waiting_time": round(waiting_values[-1], 6) if waiting_values else 0.0,
            "average_queue_length": (
                round(float(sum(queue_values) / len(queue_values)), 6)
                if queue_values
                else 0.0
            ),
            "maximum_queue_length": max(queue_values) if queue_values else 0,
            "queue_growth_slope": _linear_slope(times, queue_values),
        }
    return output


def aggregate_approach_queue_metrics(
    approach_metrics: dict[str, dict[str, float | int]],
) -> dict[str, float | int]:
    average_queue_length = sum(
        float(row["average_queue_length"]) for row in approach_metrics.values()
    )
    maximum_queue_length = sum(
        int(row["maximum_queue_length"]) for row in approach_metrics.values()
    )
    queue_growth_slope = sum(
        float(row["queue_growth_slope"]) for row in approach_metrics.values()
    )
    return {
        "average_queue_length": round(average_queue_length, 6),
        "maximum_queue_length": maximum_queue_length,
        "queue_growth_slope": round(queue_growth_slope, 9),
    }


def build_approach_queue_detail_rows(
    *,
    scenario: str,
    demand: int,
    seed: int,
    measurement_queue: dict[str, dict[str, float | int]],
    cooldown_queue: dict[str, dict[str, float | int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for timepoint, metrics_by_approach in (
        ("measurement_end", measurement_queue),
        ("cooldown_end", cooldown_queue),
    ):
        for approach in "ESWN":
            metrics = metrics_by_approach[approach]
            rows.append(
                {
                    "scenario": scenario,
                    "requested_demand_vph": demand,
                    "seed": seed,
                    "timepoint": timepoint,
                    "approach": approach,
                    "vehicle_count": metrics["vehicle_count"],
                    "stopped_vehicle_count": metrics["stopped_vehicle_count"],
                    "queue_length": metrics["queue_length"],
                    "waiting_time": metrics["waiting_time"],
                    "maximum_queue_length": metrics["maximum_queue_length"],
                    "queue_growth_slope": metrics["queue_growth_slope"],
                }
            )
    return rows


def is_capacity_refinement_stable(row: dict[str, Any]) -> bool:
    return (
        str(row["actual_backend"]) == "libsumo"
        and bool(row["backend_fallback_used"]) is False
        and int(row["route_error_count"]) == 0
        and int(row["teleport_count"]) == 0
        and int(row["collision_count"]) == 0
        and int(row["cooldown_end_pending"]) == 0
        and int(row["cooldown_end_active"]) == 0
        and int(row["cooldown_end_unfinished"]) == 0
        and float(row["queue_growth_slope"]) <= 0.01
    )


def collect_lower_refinement_audits(
    *,
    config: TrafficConfig,
    generation_summary: dict[str, Any],
    scenario_row: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    output_dir = config.path("output_dir")
    vehicles = _read_csv(output_dir / "vehicle_summary.csv")
    movement_map = json.loads(config.path("movement_map").read_text(encoding="utf-8"))
    movement_meta = build_movement_lane_metadata(movement_map)
    demand = int(config.target_vehicles_per_hour)
    scenario = str(scenario_row["scenario"])
    measurement_end = config.demand_seconds
    cooldown_end = config.end_seconds
    demand_by_approach = build_demand_by_approach_rows(
        scenario=scenario,
        demand=demand,
        vehicles=vehicles,
        movement_meta=movement_meta,
        movement_probabilities=config.movement_probabilities,
        measurement_end=measurement_end,
    )
    depart_lane_audit = build_depart_lane_audit_rows(
        scenario=scenario,
        demand=demand,
        seed=config.seed,
        vehicles=vehicles,
        movement_meta=movement_meta,
        measurement_end=measurement_end,
    )
    pending_by_approach = []
    pending_by_movement = []
    pending_by_lane = []
    for label, time_value in (("measurement_end", measurement_end), ("cooldown_end", cooldown_end)):
        pending_by_approach.extend(
            group_pending_by_approach(
                scenario=scenario,
                demand=demand,
                seed=config.seed,
                vehicles=vehicles,
                timepoint=label,
                simulation_time=time_value,
            )
        )
        pending_by_movement.extend(
            group_pending_by_movement(
                scenario=scenario,
                demand=demand,
                seed=config.seed,
                vehicles=vehicles,
                movement_meta=movement_meta,
                timepoint=label,
                simulation_time=time_value,
            )
        )
        pending_by_lane.extend(
            group_pending_by_lane(
                scenario=scenario,
                demand=demand,
                seed=config.seed,
                vehicles=vehicles,
                movement_meta=movement_meta,
                timepoint=label,
                simulation_time=time_value,
            )
        )
    return {
        "demand_by_approach": demand_by_approach,
        "depart_lane_audit": depart_lane_audit,
        "pending_by_approach": pending_by_approach,
        "pending_by_movement": pending_by_movement,
        "pending_by_lane": pending_by_lane,
    }


def build_movement_lane_metadata(movement_map: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for movement in movement_map["movements"]:
        movement_id = movement["movement"]
        lanes = []
        for connection in movement.get("connection_lanes", []):
            lane = connection.get("from_lane")
            if isinstance(lane, str) and lane not in lanes:
                lanes.append(lane)
        metadata[movement_id] = {
            "movement_id": movement_id,
            "approach": movement["approach"],
            "turn": movement["turn"],
            "incoming_edge": movement["incoming_edge"],
            "allowed_depart_lanes": lanes,
            "allowed_depart_lane_indices": [_lane_index_from_lane_id(lane) for lane in lanes],
            "requested_probability": None,
        }
    return metadata


def build_demand_by_approach_rows(
    *,
    scenario: str,
    demand: int,
    vehicles: list[dict[str, str]],
    movement_meta: dict[str, dict[str, Any]],
    movement_probabilities: dict[str, float],
    measurement_end: float,
) -> list[dict[str, Any]]:
    rows = []
    for approach in "ESWN":
        movements = [
            movement_id
            for movement_id, meta in movement_meta.items()
            if meta["approach"] == approach
        ]
        requested_approach_demand = sum(movement_probabilities[movement] for movement in movements) * demand
        planned = [
            row
            for row in vehicles
            if row["movement_id"] in movements
            and _float(row.get("scheduled_depart")) <= measurement_end
        ]
        rows.append(
            {
                "scenario": scenario,
                "requested_demand_vph": demand,
                "approach": approach,
                "requested_approach_demand_vph": round(requested_approach_demand, 6),
                "planned_vehicle_count": len(planned),
                "departed_vehicle_count": sum(
                    1
                    for row in planned
                    if row.get("depart") not in ("", None)
                    and _float(row.get("depart")) <= measurement_end
                ),
                "arrived_vehicle_count": sum(
                    1
                    for row in planned
                    if row.get("arrival") not in ("", None)
                    and _float(row.get("arrival")) <= measurement_end
                ),
            }
        )
    return rows


def build_depart_lane_audit_rows(
    *,
    scenario: str,
    demand: int,
    seed: int,
    vehicles: list[dict[str, str]],
    movement_meta: dict[str, dict[str, Any]],
    measurement_end: float,
) -> list[dict[str, Any]]:
    rows = []
    for movement_id in MOVEMENT_IDS:
        meta = movement_meta[movement_id]
        movement_rows = [
            row
            for row in vehicles
            if row["movement_id"] == movement_id
            and _float(row.get("scheduled_depart")) <= measurement_end
        ]
        selected = sorted(
            {
                _lane_id_for_vehicle(row, meta)
                for row in movement_rows
                if _lane_id_for_vehicle(row, meta)
            }
        )
        pending = [
            row
            for row in movement_rows
            if row.get("depart") in ("", None) or _float(row.get("depart")) > measurement_end
        ]
        departed = [
            row
            for row in movement_rows
            if row.get("depart") not in ("", None) and _float(row.get("depart")) <= measurement_end
        ]
        rows.append(
            {
                "scenario": scenario,
                "requested_demand_vph": demand,
                "seed": seed,
                "movement_id": movement_id,
                "approach": meta["approach"],
                "incoming_edge": meta["incoming_edge"],
                "allowed_depart_lanes": " ".join(meta["allowed_depart_lanes"]),
                "selected_depart_lanes": " ".join(selected),
                "departLane_setting": " ".join(
                    sorted({_lane_index_from_lane_id(lane) for lane in selected})
                ),
                "planned_vehicle_count": len(movement_rows),
                "departed_vehicle_count": len(departed),
                "pending_depart_count": len(pending),
                "movement_compatible": set(selected).issubset(set(meta["allowed_depart_lanes"])),
            }
        )
    return rows


def group_pending_by_approach(
    *,
    scenario: str,
    demand: int,
    seed: int,
    vehicles: list[dict[str, str]],
    timepoint: str,
    simulation_time: float,
) -> list[dict[str, Any]]:
    rows = []
    for approach in "ESWN":
        approach_rows = [
            row
            for row in vehicles
            if row["approach"] == approach
            and _float(row.get("scheduled_depart")) <= simulation_time
        ]
        pending, active = _pending_active_rows(approach_rows, simulation_time)
        rows.append(
            {
                "scenario": scenario,
                "requested_demand_vph": demand,
                "seed": seed,
                "timepoint": timepoint,
                "approach": approach,
                "pending_count": len(pending),
                "active_count": len(active),
            }
        )
    return rows


def group_pending_by_movement(
    *,
    scenario: str,
    demand: int,
    seed: int,
    vehicles: list[dict[str, str]],
    movement_meta: dict[str, dict[str, Any]],
    timepoint: str,
    simulation_time: float,
) -> list[dict[str, Any]]:
    rows = []
    for movement_id in MOVEMENT_IDS:
        movement_rows = [
            row
            for row in vehicles
            if row["movement_id"] == movement_id
            and _float(row.get("scheduled_depart")) <= simulation_time
        ]
        pending, active = _pending_active_rows(movement_rows, simulation_time)
        meta = movement_meta[movement_id]
        rows.append(
            {
                "scenario": scenario,
                "requested_demand_vph": demand,
                "seed": seed,
                "timepoint": timepoint,
                "movement_id": movement_id,
                "approach": meta["approach"],
                "turn": meta["turn"],
                "pending_count": len(pending),
                "active_count": len(active),
            }
        )
    return rows


def group_pending_by_lane(
    *,
    scenario: str,
    demand: int,
    seed: int,
    vehicles: list[dict[str, str]],
    movement_meta: dict[str, dict[str, Any]],
    timepoint: str,
    simulation_time: float,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for movement_id in MOVEMENT_IDS:
        meta = movement_meta[movement_id]
        for lane in meta["allowed_depart_lanes"]:
            groups[(meta["approach"], lane)] = {
                "scenario": scenario,
                "requested_demand_vph": demand,
                "seed": seed,
                "timepoint": timepoint,
                "approach": meta["approach"],
                "incoming_edge": meta["incoming_edge"],
                "depart_lane": lane,
                "pending_count": 0,
                "departed_count": 0,
            }
    for row in vehicles:
        if _float(row.get("scheduled_depart")) > simulation_time:
            continue
        meta = movement_meta[row["movement_id"]]
        lane = _lane_id_for_vehicle(row, meta)
        key = (meta["approach"], lane)
        if key not in groups:
            continue
        departed = row.get("depart") not in ("", None) and _float(row.get("depart")) <= simulation_time
        arrived = row.get("arrival") not in ("", None) and _float(row.get("arrival")) <= simulation_time
        if departed:
            groups[key]["departed_count"] += 1
        elif not arrived:
            groups[key]["pending_count"] += 1
    return [groups[key] for key in sorted(groups)]


def _pending_active_rows(
    rows: list[dict[str, str]],
    simulation_time: float,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    pending = []
    active = []
    for row in rows:
        departed = row.get("depart") not in ("", None) and _float(row.get("depart")) <= simulation_time
        arrived = row.get("arrival") not in ("", None) and _float(row.get("arrival")) <= simulation_time
        if not departed:
            pending.append(row)
        elif not arrived:
            active.append(row)
    return pending, active


def _lane_id_for_vehicle(row: dict[str, str], movement_meta: dict[str, Any]) -> str:
    lane_value = row.get("depart_lane") or ""
    if lane_value.startswith(movement_meta["incoming_edge"] + "_"):
        return lane_value
    if lane_value in movement_meta["allowed_depart_lane_indices"]:
        return f"{movement_meta['incoming_edge']}_{lane_value}"
    if lane_value == "best":
        return lane_value
    return lane_value


def _lane_index_from_lane_id(lane_id: str) -> str:
    if "_" not in lane_id:
        return lane_id
    return lane_id.rsplit("_", 1)[1]


def aggregate_extended_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["requested_demand_vph"]), []).append(row)
    statistics: list[dict[str, Any]] = []
    for demand in sorted(grouped):
        demand_rows = grouped[demand]
        output: dict[str, Any] = {
            "requested_demand_vph": demand,
            "seed_count": len(demand_rows),
            "seeds": " ".join(str(row["seed"]) for row in sorted(demand_rows, key=lambda r: r["seed"])),
        }
        for metric in EXTENDED_AGGREGATE_METRICS:
            values = np.array([float(row[metric]) for row in demand_rows], dtype=float)
            output[f"{metric}_mean"] = round(float(np.mean(values)), 6)
            output[f"{metric}_std"] = round(float(np.std(values)), 6)
            output[f"{metric}_min"] = round(float(np.min(values)), 6)
            output[f"{metric}_max"] = round(float(np.max(values)), 6)
        statistics.append(output)
    return statistics


def aggregate_capacity_refinement_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["requested_demand_vph"]), []).append(row)
    statistics: list[dict[str, Any]] = []
    for demand in sorted(grouped):
        demand_rows = grouped[demand]
        stable_count = sum(1 for row in demand_rows if bool(row["stable"]))
        output: dict[str, Any] = {
            "requested_demand_vph": demand,
            "seed_count": len(demand_rows),
            "seeds": " ".join(str(row["seed"]) for row in sorted(demand_rows, key=lambda r: r["seed"])),
            "stable_seed_count": stable_count,
            "unstable_seed_count": len(demand_rows) - stable_count,
            "stability_rate": round(stable_count / len(demand_rows), 6) if demand_rows else 0.0,
        }
        for metric in CAPACITY_REFINEMENT_AGGREGATE_METRICS:
            values = np.array([float(row[metric]) for row in demand_rows], dtype=float)
            output[f"{metric}_mean"] = round(float(np.mean(values)), 6)
            output[f"{metric}_std"] = round(float(np.std(values)), 6)
            output[f"{metric}_min"] = round(float(np.min(values)), 6)
            output[f"{metric}_max"] = round(float(np.max(values)), 6)
        statistics.append(output)
    return statistics


def diagnose_refined_capacity(
    statistics_rows: list[dict[str, Any]],
    *,
    scenario_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    rows = sorted(statistics_rows, key=lambda row: int(row["requested_demand_vph"]))
    robust_stable_demand = max(
        (
            int(row["requested_demand_vph"])
            for row in rows
            if float(row["stability_rate"]) == 1.0
        ),
        default=None,
    )
    capacity_region = derive_capacity_region_from_stability_rates(rows)
    unstable_scenarios = [
        {
            "scenario": row["scenario"],
            "requested_demand_vph": row["requested_demand_vph"],
            "seed": row["seed"],
            "cooldown_end_pending": row["cooldown_end_pending"],
            "cooldown_end_active": row["cooldown_end_active"],
            "cooldown_end_unfinished": row["cooldown_end_unfinished"],
            "teleport_count": row["teleport_count"],
            "collision_count": row["collision_count"],
            "route_error_count": row["route_error_count"],
            "queue_growth_slope": row["queue_growth_slope"],
        }
        for row in scenario_rows
        if not bool(row["stable"])
    ]
    return {
        "robust_stable_demand": robust_stable_demand,
        "estimated_capacity_region": capacity_region,
        "capacity_region_identified": capacity_region is not None,
        "lower_stable_bracket_observed": robust_stable_demand is not None,
        "stability_by_demand": [
            {
                "requested_demand_vph": int(row["requested_demand_vph"]),
                "stable_seed_count": int(row["stable_seed_count"]),
                "unstable_seed_count": int(row["unstable_seed_count"]),
                "stability_rate": float(row["stability_rate"]),
            }
            for row in rows
        ],
        "stable_definition": {
            "actual_backend": "libsumo",
            "backend_fallback_used": False,
            "route_error_count": 0,
            "teleport_count": 0,
            "collision_count": 0,
            "cooldown_end_pending": 0,
            "cooldown_end_active": 0,
            "cooldown_end_unfinished": 0,
            "queue_growth_slope_max": 0.01,
        },
        "unstable_scenarios": unstable_scenarios,
    }


def aggregate_lower_refinement_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["requested_demand_vph"]), []).append(row)
    statistics: list[dict[str, Any]] = []
    for demand in sorted(grouped):
        demand_rows = grouped[demand]
        stable_count = sum(1 for row in demand_rows if bool(row["stable"]))
        output = {
            "requested_demand_vph": demand,
            "seed_count": len(demand_rows),
            "seeds": " ".join(str(row["seed"]) for row in sorted(demand_rows, key=lambda r: r["seed"])),
            "stable_seed_count": stable_count,
            "unstable_seed_count": len(demand_rows) - stable_count,
            "stability_rate": round(stable_count / len(demand_rows), 6),
        }
        metric_map = {
            "throughput_vph": "throughput_vph",
            "pending": "cooldown_end_pending",
            "active": "cooldown_end_active",
            "average_delay": "average_delay",
            "average_queue_length": "average_queue_length",
            "maximum_queue_length": "maximum_queue_length",
        }
        for prefix, metric in metric_map.items():
            values = np.array([float(row[metric]) for row in demand_rows], dtype=float)
            if prefix in {"pending", "active"}:
                output[f"{prefix}_mean"] = round(float(np.mean(values)), 6)
                output[f"{prefix}_max"] = int(np.max(values))
            else:
                output[f"{prefix}_mean"] = round(float(np.mean(values)), 6)
                output[f"{prefix}_std"] = round(float(np.std(values)), 6)
        statistics.append(output)
    return statistics


def aggregate_final_capacity_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["requested_demand_vph"]), []).append(row)
    statistics: list[dict[str, Any]] = []
    for demand in sorted(grouped):
        demand_rows = grouped[demand]
        stable_count = sum(1 for row in demand_rows if bool(row["stable"]))
        output = {
            "requested_demand_vph": demand,
            "seed_count": len(demand_rows),
            "seeds": " ".join(str(row["seed"]) for row in sorted(demand_rows, key=lambda r: r["seed"])),
            "stable_seed_count": stable_count,
            "unstable_seed_count": len(demand_rows) - stable_count,
            "stability_rate": round(stable_count / len(demand_rows), 6),
        }
        for metric in (
            "throughput_vph",
            "cooldown_end_pending",
            "cooldown_end_active",
            "average_delay",
            "average_waiting_time",
            "average_queue_length",
            "maximum_queue_length",
            "queue_growth_slope",
            "route_error_count",
            "teleport_count",
            "collision_count",
            "real_stuck_vehicle_count",
        ):
            values = np.array([float(row[metric]) for row in demand_rows], dtype=float)
            output[f"{metric}_mean"] = round(float(np.mean(values)), 6)
            output[f"{metric}_std"] = round(float(np.std(values)), 6)
            output[f"{metric}_min"] = round(float(np.min(values)), 6)
            output[f"{metric}_max"] = round(float(np.max(values)), 6)
        statistics.append(output)
    return statistics


def diagnose_lower_refined_capacity(
    statistics_rows: list[dict[str, Any]],
    *,
    scenario_rows: list[dict[str, Any]],
    pending_by_approach: list[dict[str, Any]],
    pending_by_movement: list[dict[str, Any]],
    depart_lane_audit: list[dict[str, Any]],
    base_config: TrafficConfig,
) -> dict[str, Any]:
    robust = max(
        (
            int(row["requested_demand_vph"])
            for row in statistics_rows
            if float(row["stability_rate"]) == 1.0
        ),
        default=None,
    )
    region = derive_capacity_region_from_stability_rates(statistics_rows)
    throughput_capacity = estimate_throughput_capacity(statistics_rows)
    return {
        "requested_demand_definition": {
            "requested_demand_vph": "Total Junction 82 entering demand across all four approaches.",
            "approach_demands_sum_to_total": True,
            "approach_probability_share": {
                approach: round(
                    sum(
                        base_config.movement_probabilities[movement]
                        for movement in MOVEMENT_IDS
                        if movement.startswith(f"{approach}_")
                    ),
                    6,
                )
                for approach in "ESWN"
            },
        },
        "robust_stable_demand": robust,
        "throughput_capacity": throughput_capacity,
        "estimated_capacity_region": region,
        "stability_by_demand": [
            {
                "requested_demand_vph": int(row["requested_demand_vph"]),
                "stable_seed_count": int(row["stable_seed_count"]),
                "stability_rate": float(row["stability_rate"]),
            }
            for row in statistics_rows
        ],
        "pending_hotspots": {
            "approach": _top_pending_groups(pending_by_approach, "approach"),
            "movement": _top_pending_groups(pending_by_movement, "movement_id"),
        },
        "depart_lane_policy": "round_robin_over_verified_connection_lanes",
        "depart_lane_all_compatible": all(
            str(row["movement_compatible"]) in {"True", "true", "1"}
            or row["movement_compatible"] is True
            for row in depart_lane_audit
        ),
        "stable_definition": {
            "cooldown_end_pending": 0,
            "cooldown_end_active": 0,
            "teleport": 0,
            "collision": 0,
            "route_error": 0,
            "real_stuck": 0,
            "queue_growth_slope_max": 0.01,
        },
    }


def estimate_throughput_capacity(statistics_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted(statistics_rows, key=lambda row: int(row["requested_demand_vph"]))
    if not rows:
        return {"estimated_vph": None, "plateau_observed": False, "basis": []}
    throughputs = np.array([float(row["throughput_vph_mean"]) for row in rows], dtype=float)
    demands = np.array([float(row["requested_demand_vph"]) for row in rows], dtype=float)
    if len(rows) < 3:
        return {
            "estimated_vph": round(float(np.max(throughputs)), 6),
            "plateau_observed": False,
            "basis": [],
        }
    gains = np.diff(throughputs) / np.diff(demands)
    plateau_indices = [index + 1 for index, gain in enumerate(gains) if gain < 0.35]
    if plateau_indices:
        start = plateau_indices[0]
        plateau_values = throughputs[start:]
        return {
            "estimated_vph": round(float(np.mean(plateau_values)), 6),
            "plateau_observed": True,
            "plateau_start_requested_demand_vph": int(demands[start]),
            "incremental_throughput_per_requested_vph": [round(float(value), 6) for value in gains],
        }
    return {
        "estimated_vph": round(float(np.max(throughputs)), 6),
        "plateau_observed": False,
        "incremental_throughput_per_requested_vph": [round(float(value), 6) for value in gains],
    }


def collect_all_capacity_results(
    *,
    project_root: Path,
    final_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    sources = [
        ("initial_sweep", project_root / "outputs" / "traffic_calibration" / "demand_sweep.csv"),
        (
            "extended_sweep",
            project_root / "outputs" / "traffic_calibration_extended" / "scenario_results.csv",
        ),
        (
            "capacity_refinement",
            project_root / "outputs" / "capacity_refinement" / "scenario_results.csv",
        ),
        (
            "capacity_lower_refinement",
            project_root / "outputs" / "capacity_lower_refinement" / "scenario_results.csv",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for source, path in sources:
        if not path.exists():
            continue
        for row in _read_csv(path):
            rows.append(normalize_capacity_row(row, source))
    rows.extend(normalize_capacity_row(row, "capacity_final_refinement") for row in final_rows)
    return deduplicate_capacity_rows(rows)


def normalize_capacity_row(row: dict[str, Any], source: str) -> dict[str, Any]:
    demand = int(float(row.get("requested_demand_vph", row.get("target_demand_vph", 0)) or 0))
    seed = row.get("seed", "")
    stable = row.get("stable")
    if stable in (None, ""):
        stable = _stable_from_row(row)
    return {
        "source": source,
        "scenario": row.get("scenario", f"demand_{demand}_seed{seed}"),
        "requested_demand_vph": demand,
        "seed": int(float(seed)) if str(seed).strip() else 7,
        "scheduled_vehicle_count": _int_any(row.get("scheduled_vehicle_count", row.get("generated_vehicle_count"))),
        "departed_vehicle_count": _int_any(row.get("departed_vehicle_count")),
        "arrived_vehicle_count": _int_any(row.get("arrived_vehicle_count")),
        "measurement_end_pending": _int_any(row.get("measurement_end_pending", 0)),
        "measurement_end_active": _int_any(row.get("measurement_end_active", row.get("vehicles_remaining_at_measurement_end", 0))),
        "cooldown_end_pending": _int_any(row.get("cooldown_end_pending", 0)),
        "cooldown_end_active": _int_any(row.get("cooldown_end_active", row.get("vehicles_remaining_after_cooldown", 0))),
        "cooldown_end_unfinished": _int_any(row.get("cooldown_end_unfinished", row.get("unfinished_vehicle_count", row.get("vehicles_remaining_after_cooldown", 0)))),
        "real_stuck_vehicle_count": _int_any(row.get("real_stuck_vehicle_count", row.get("stuck_vehicle_count", 0))),
        "throughput_vph": _float(row.get("throughput_vph")),
        "average_delay": _float(row.get("average_delay")),
        "average_waiting_time": _float(row.get("average_waiting_time")),
        "average_queue_length": _float(row.get("average_queue_length")),
        "maximum_queue_length": _int_any(row.get("maximum_queue_length", 0)),
        "queue_growth_slope": _float(row.get("queue_growth_slope")),
        "route_error_count": _int_any(row.get("route_error_count", 0)),
        "teleport_count": _int_any(row.get("teleport_count", 0)),
        "collision_count": _int_any(row.get("collision_count", 0)),
        "actual_backend": str(row.get("actual_backend", "")),
        "backend_fallback_used": _bool_any(row.get("backend_fallback_used", False)),
        "stable": _bool_any(stable),
        "output_dir": str(row.get("output_dir", "")),
    }


def deduplicate_capacity_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    priority = {
        "initial_sweep": 0,
        "extended_sweep": 1,
        "capacity_refinement": 2,
        "capacity_lower_refinement": 3,
        "capacity_final_refinement": 4,
    }
    selected: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        key = (int(row["requested_demand_vph"]), int(row["seed"]))
        current = selected.get(key)
        if current is None or priority[row["source"]] >= priority[current["source"]]:
            selected[key] = row
    return [
        selected[key]
        for key in sorted(selected, key=lambda item: (item[0], item[1]))
    ]


def diagnose_final_capacity(
    *,
    final_statistics: list[dict[str, Any]],
    all_statistics: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    base_config: TrafficConfig,
    project_root: Path,
) -> dict[str, Any]:
    robust = max(
        (
            int(row["requested_demand_vph"])
            for row in all_statistics
            if int(row["seed_count"]) >= 5 and float(row["stability_rate"]) == 1.0
        ),
        default=None,
    )
    region = derive_final_capacity_region(all_statistics)
    throughput_capacity = estimate_throughput_capacity(all_statistics)
    recommendations = recommend_main_demands(robust, all_statistics)
    return {
        "robust_stable_demand": robust,
        "throughput_capacity": throughput_capacity,
        "estimated_capacity_region": region,
        "recommended_main_demands": recommendations,
        "final_scan_statistics": [
            {
                "requested_demand_vph": int(row["requested_demand_vph"]),
                "stable_seed_count": int(row["stable_seed_count"]),
                "stability_rate": float(row["stability_rate"]),
            }
            for row in final_statistics
        ],
        "all_capacity_sources": sorted({row["source"] for row in all_rows}),
        "all_capacity_demand_levels": [
            int(row["requested_demand_vph"]) for row in all_statistics
        ],
        "stable_definition": {
            "actual_backend": "libsumo",
            "backend_fallback_used": False,
            "route_error_count": 0,
            "teleport_count": 0,
            "collision_count": 0,
            "real_stuck_vehicle_count": 0,
            "cooldown_end_pending": 0,
            "cooldown_end_active": 0,
            "cooldown_end_unfinished": 0,
            "queue_growth_slope_max": 0.01,
        },
        "source_config": str(base_config.source_path),
        "project_root": str(project_root),
    }


def recommend_main_demands(
    robust_stable_demand: int | None,
    all_statistics: list[dict[str, Any]],
) -> dict[str, int]:
    if robust_stable_demand is None:
        raise ValueError("Cannot recommend main demands without robust_stable_demand.")
    candidate = {
        "low": _round_to_100(0.40 * robust_stable_demand),
        "medium": _round_to_100(0.65 * robust_stable_demand),
        "high": _round_to_100(0.90 * robust_stable_demand),
    }
    if candidate["high"] >= robust_stable_demand:
        candidate["high"] = _round_down_to_100(robust_stable_demand - 1)
    stable_demands = {
        int(row["requested_demand_vph"])
        for row in all_statistics
        if int(row["seed_count"]) >= 5 and float(row["stability_rate"]) == 1.0
    }
    while candidate["high"] not in stable_demands and candidate["high"] > 0:
        candidate["high"] -= 100
    if not (candidate["low"] < candidate["medium"] < candidate["high"]):
        raise ValueError(f"Invalid recommended demand ordering: {candidate}")
    return candidate


def derive_final_capacity_region(statistics_rows: list[dict[str, Any]]) -> list[int] | None:
    rows = sorted(statistics_rows, key=lambda row: int(row["requested_demand_vph"]))
    robust = max(
        (
            int(row["requested_demand_vph"])
            for row in rows
            if int(row["seed_count"]) >= 5 and float(row["stability_rate"]) == 1.0
        ),
        default=None,
    )
    if robust is None:
        return None
    first_partial = next(
        (
            int(row["requested_demand_vph"])
            for row in rows
            if int(row["requested_demand_vph"]) > robust
            and int(row["seed_count"]) >= 5
            and float(row["stability_rate"]) < 1.0
        ),
        None,
    )
    return [robust, first_partial] if first_partial is not None else None


def write_recommended_traffic_configs(
    *,
    base_config: TrafficConfig,
    recommendations: dict[str, int],
    project_root: Path,
) -> dict[str, str]:
    paths: dict[str, str] = {}
    for level in ("low", "medium", "high"):
        demand = int(recommendations[level])
        raw = copy.deepcopy(base_config.raw)
        raw.pop("capacity_final_refinement", None)
        raw["traffic_level"] = level
        raw["target_vehicles_per_hour"] = demand
        raw["icv_penetration"] = 0.5
        raw["seed"] = 7
        raw.setdefault("traffic", {})["penetration_assignment"] = "exact"
        raw.setdefault("sumo", {})["backend"] = "libsumo"
        raw.setdefault("sumo", {})["allow_subprocess_fallback"] = False
        scenario_dir = project_root / "outputs" / "mixed_traffic" / f"traffic_{level}_seed7"
        raw["paths"]["route_file"] = _relpath(
            project_root / "data" / "sumo" / "routes" / f"junction_82_{level}_50_seed7.rou.xml",
            project_root,
        )
        raw["paths"]["generation_summary"] = _relpath(
            project_root / "data" / "sumo" / "routes" / f"junction_82_{level}_50_seed7_generation_summary.json",
            project_root,
        )
        raw["paths"]["output_dir"] = _relpath(scenario_dir, project_root)
        config_path = project_root / "configs" / "experiments" / f"traffic_{level}.yaml"
        config_path.write_text(
            yaml.safe_dump(raw, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
        paths[level] = str(config_path)
    return paths


def run_cooldown_sensitivity(
    *,
    base_config: TrafficConfig,
    scenario_rows: list[dict[str, Any]],
    project_root: Path,
    output_root: Path,
    sensitivity_cooldown_seconds: float,
) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in scenario_rows
        if not bool(row["stable"])
        and int(row["cooldown_end_unfinished"]) > 0
        and int(row["cooldown_end_unfinished"]) <= max(1, int(round(int(row["scheduled_vehicle_count"]) * 0.01)))
    ]
    sensitivity_rows: list[dict[str, Any]] = []
    env = SumoEnv(project_root)
    try:
        for row in candidates:
            demand = int(row["requested_demand_vph"])
            seed = int(row["seed"])
            config = build_capacity_lower_refinement_config(
                base_config=base_config,
                demand_vph=demand,
                seed=seed,
                output_root=output_root,
                cooldown_seconds=sensitivity_cooldown_seconds,
                suffix="_cooldown600",
            )
            started = time.perf_counter()
            generation_summary = generate_routes(config)
            env.reset(config)
            while not env.done:
                env.step()
            runtime_seconds = time.perf_counter() - started
            sensitivity_row, _ = collect_capacity_refinement_metrics(
                config=config,
                generation_summary=generation_summary,
                runtime_seconds=runtime_seconds,
            )
            sensitivity_rows.append(
                {
                    "scenario": row["scenario"],
                    "requested_demand_vph": demand,
                    "seed": seed,
                    "base_cooldown_seconds": base_config.cooldown_seconds,
                    "sensitivity_cooldown_seconds": sensitivity_cooldown_seconds,
                    "base_cooldown_end_pending": row["cooldown_end_pending"],
                    "base_cooldown_end_active": row["cooldown_end_active"],
                    "base_cooldown_end_unfinished": row["cooldown_end_unfinished"],
                    "sensitivity_cooldown_end_pending": sensitivity_row["cooldown_end_pending"],
                    "sensitivity_cooldown_end_active": sensitivity_row["cooldown_end_active"],
                    "sensitivity_cooldown_end_unfinished": sensitivity_row["cooldown_end_unfinished"],
                    "tail_clearance_resolved": int(sensitivity_row["cooldown_end_unfinished"]) == 0,
                    "output_dir": sensitivity_row["output_dir"],
                }
            )
    finally:
        env.close()
    return sensitivity_rows


def _top_pending_groups(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    totals: dict[str, int] = {}
    for row in rows:
        if row.get("timepoint") != "measurement_end":
            continue
        group = str(row[key])
        totals[group] = totals.get(group, 0) + int(row["pending_count"])
    return [
        {"group": group, "pending_count": count}
        for group, count in sorted(totals.items(), key=lambda item: item[1], reverse=True)[:5]
    ]


def derive_capacity_region_from_stability_rates(
    statistics_rows: list[dict[str, Any]],
) -> list[int] | None:
    rows = sorted(statistics_rows, key=lambda row: int(row["requested_demand_vph"]))
    if not rows:
        return None
    full_stable_demands = [
        int(row["requested_demand_vph"])
        for row in rows
        if float(row["stability_rate"]) == 1.0
    ]
    if not full_stable_demands:
        first_unstable = next(
            (
                int(row["requested_demand_vph"])
                for row in rows
                if float(row["stability_rate"]) < 1.0
            ),
            None,
        )
        if first_unstable is None:
            return None
        near_zero = next(
            (
                int(row["requested_demand_vph"])
                for row in rows
                if int(row["requested_demand_vph"]) >= first_unstable
                and float(row["stability_rate"]) <= 0.2
            ),
            None,
        )
        return [first_unstable, near_zero or int(rows[-1]["requested_demand_vph"])]
    lower = max(full_stable_demands)
    candidate_upper = next(
        (
            int(row["requested_demand_vph"])
            for row in rows
            if int(row["requested_demand_vph"]) > lower
            and float(row["stability_rate"]) < 1.0
        ),
        None,
    )
    if candidate_upper is None:
        return None
    zero_or_near_zero = next(
        (
            int(row["requested_demand_vph"])
            for row in rows
            if int(row["requested_demand_vph"]) >= candidate_upper
            and float(row["stability_rate"]) <= 0.2
        ),
        None,
    )
    return [lower, zero_or_near_zero or candidate_upper]


def diagnose_extended_capacity(
    statistics_rows: list[dict[str, Any]],
    *,
    scenario_rows: list[dict[str, Any]],
    max_configured_demand: int,
) -> dict[str, Any]:
    rows = sorted(statistics_rows, key=lambda row: row["requested_demand_vph"])
    signals = _diagnostic_signals(rows, scenario_rows)
    signal_counts_by_demand = []
    for index, row in enumerate(rows):
        demand = int(row["requested_demand_vph"])
        count = sum(
            1
            for signal in signals.values()
            if demand in signal.get("demands_flagged", [])
        )
        signal_counts_by_demand.append({"demand": demand, "signal_count": count})
    flagged = [row for row in signal_counts_by_demand if row["signal_count"] >= 3]
    if not flagged:
        return {
            "capacity_estimated": False,
            "capacity_interval_identified": False,
            "capacity_interval_vph": None,
            "scan_upper_bound_vph": max_configured_demand,
            "scan_upper_bound_sufficient": False,
            "third_round_recommended_demands_vph": [4400, 4800, 5200, 5600, 6000],
            "refinement_recommended_demands_vph": [],
            "reason": "No saturation or multi-signal capacity interval was observed up to the scan upper bound.",
            "diagnostic_signals": signals,
            "signal_counts_by_demand": signal_counts_by_demand,
        }
    first_flagged = int(flagged[0]["demand"])
    previous_demands = [
        int(row["requested_demand_vph"])
        for row in rows
        if int(row["requested_demand_vph"]) < first_flagged
    ]
    lower = previous_demands[-1] if previous_demands else first_flagged
    interval = [lower, first_flagged]
    step = 100 if first_flagged - lower <= 400 else 200
    refinement = list(range(lower + step, first_flagged, step))
    return {
        "capacity_estimated": False,
        "capacity_interval_identified": True,
        "capacity_interval_vph": interval,
        "scan_upper_bound_vph": max_configured_demand,
        "scan_upper_bound_sufficient": True,
        "third_round_recommended_demands_vph": [],
        "refinement_recommended_demands_vph": refinement,
        "reason": "A candidate capacity interval was identified by multiple diagnostic signals; refine before assigning C.",
        "diagnostic_signals": signals,
        "signal_counts_by_demand": signal_counts_by_demand,
    }


def _diagnostic_signals(
    rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    demands = np.array([float(row["requested_demand_vph"]) for row in rows], dtype=float)
    throughput = np.array([float(row["throughput_vph_mean"]) for row in rows], dtype=float)
    ratio = np.array([float(row["throughput_demand_ratio_mean"]) for row in rows], dtype=float)
    remaining = np.array([float(row["vehicles_remaining_at_measurement_end_mean"]) for row in rows], dtype=float)
    queue = np.array([float(row["end_queue_length_at_measurement_end_mean"]) for row in rows], dtype=float)
    slope = np.array([float(row["queue_growth_slope_mean"]) for row in rows], dtype=float)
    delay = np.array([float(row["average_delay_mean"]) for row in rows], dtype=float)
    waiting = np.array([float(row["average_waiting_time_mean"]) for row in rows], dtype=float)
    completion = np.array([float(row["completion_ratio_mean"]) for row in rows], dtype=float)
    demand_list = [int(value) for value in demands]

    throughput_flags: list[int] = []
    if len(demands) >= 3:
        throughput_gain = np.diff(throughput)
        demand_gain = np.diff(demands)
        gain_ratio = np.divide(
            throughput_gain,
            demand_gain,
            out=np.zeros_like(throughput_gain),
            where=demand_gain != 0,
        )
        for idx, value in enumerate(gain_ratio, start=1):
            if value < 0.5:
                throughput_flags.append(demand_list[idx])
    else:
        gain_ratio = np.array([], dtype=float)

    ratio_flags = [
        demand_list[index]
        for index in range(1, len(ratio))
        if ratio[index] < ratio[index - 1] - 0.03 or ratio[index] < 0.85
    ]
    remaining_flags = _positive_trend_flags(demand_list, remaining, min_increase=5.0)
    queue_flags = _positive_trend_flags(demand_list, queue, min_increase=2.0)
    slope_flags = [
        demand_list[index]
        for index, value in enumerate(slope)
        if value > 0.01
    ]
    delay_flags = _inflection_flags(demand_list, delay)
    waiting_flags = _inflection_flags(demand_list, waiting)
    completion_flags = [
        demand_list[index]
        for index, value in enumerate(completion)
        if value < 0.99
    ]
    error_flags = sorted(
        {
            int(row["requested_demand_vph"])
            for row in scenario_rows
            if int(row["route_error_count"]) > 0
            or int(row["teleport_count"]) > 0
            or int(row["collision_count"]) > 0
            or int(row["stuck_vehicle_count"]) > 0
        }
    )
    return {
        "throughput_plateau": {
            "observed": bool(throughput_flags),
            "demands_flagged": throughput_flags,
            "incremental_throughput_per_demand": [round(float(value), 6) for value in gain_ratio],
        },
        "throughput_demand_ratio_decline": {
            "observed": bool(ratio_flags),
            "demands_flagged": ratio_flags,
            "ratios": [round(float(value), 6) for value in ratio],
        },
        "measurement_remaining_growth": {
            "observed": bool(remaining_flags),
            "demands_flagged": remaining_flags,
            "mean_remaining": [round(float(value), 6) for value in remaining],
        },
        "measurement_queue_growth": {
            "observed": bool(queue_flags),
            "demands_flagged": queue_flags,
            "mean_queue": [round(float(value), 6) for value in queue],
        },
        "positive_queue_growth_slope": {
            "observed": bool(slope_flags),
            "demands_flagged": slope_flags,
            "mean_slopes": [round(float(value), 9) for value in slope],
        },
        "average_delay_inflection": {
            "observed": bool(delay_flags),
            "demands_flagged": delay_flags,
            "mean_delay": [round(float(value), 6) for value in delay],
        },
        "average_waiting_time_inflection": {
            "observed": bool(waiting_flags),
            "demands_flagged": waiting_flags,
            "mean_waiting_time": [round(float(value), 6) for value in waiting],
        },
        "completion_ratio_drop": {
            "observed": bool(completion_flags),
            "demands_flagged": completion_flags,
            "completion_ratios": [round(float(value), 6) for value in completion],
        },
        "teleport_collision_stuck_or_route_error": {
            "observed": bool(error_flags),
            "demands_flagged": error_flags,
        },
    }


def _positive_trend_flags(
    demands: list[int],
    values: np.ndarray,
    *,
    min_increase: float,
) -> list[int]:
    flags: list[int] = []
    for index in range(1, len(values)):
        if values[index] - values[index - 1] >= min_increase:
            flags.append(demands[index])
    return flags


def _inflection_flags(demands: list[int], values: np.ndarray) -> list[int]:
    if len(values) < 3:
        return []
    diffs = np.diff(values)
    positive_diffs = [value for value in diffs if value > 0]
    if not positive_diffs:
        return []
    baseline = float(np.median(positive_diffs))
    if baseline <= 0:
        return []
    return [
        demands[index + 1]
        for index, diff in enumerate(diffs)
        if diff > max(2.0 * baseline, baseline + 1.0)
    ]


def _extended_sweep_settings(config: TrafficConfig) -> dict[str, Any]:
    sweep = config.raw.get("demand_sweep_extended")
    if not isinstance(sweep, dict):
        raise ValueError("demand_sweep_extended section is required.")
    demands = [int(value) for value in sweep.get("demand_levels", [])]
    seeds = [int(value) for value in sweep.get("seeds", [])]
    if not demands or not seeds:
        raise ValueError("demand_sweep_extended requires non-empty demand_levels and seeds.")
    return {
        "demand_levels": demands,
        "seeds": seeds,
        "output_dir": str(sweep.get("output_dir", "outputs/traffic_calibration_extended")),
    }


def _capacity_refinement_settings(config: TrafficConfig) -> dict[str, Any]:
    sweep = config.raw.get("capacity_refinement")
    if not isinstance(sweep, dict):
        raise ValueError("capacity_refinement section is required.")
    demands = [int(value) for value in sweep.get("demand_levels", [])]
    seeds = [int(value) for value in sweep.get("seeds", [])]
    if not demands or not seeds:
        raise ValueError("capacity_refinement requires non-empty demand_levels and seeds.")
    return {
        "demand_levels": demands,
        "seeds": seeds,
        "output_dir": str(sweep.get("output_dir", "outputs/capacity_refinement")),
    }


def _capacity_lower_refinement_settings(config: TrafficConfig) -> dict[str, Any]:
    sweep = config.raw.get("capacity_lower_refinement")
    if not isinstance(sweep, dict):
        raise ValueError("capacity_lower_refinement section is required.")
    demands = [int(value) for value in sweep.get("demand_levels", [])]
    seeds = [int(value) for value in sweep.get("seeds", [])]
    if not demands or not seeds:
        raise ValueError("capacity_lower_refinement requires non-empty demand_levels and seeds.")
    return {
        "demand_levels": demands,
        "seeds": seeds,
        "output_dir": str(sweep.get("output_dir", "outputs/capacity_lower_refinement")),
        "sensitivity_cooldown_seconds": float(
            sweep.get("sensitivity_cooldown_seconds", 600.0)
        ),
    }


def _capacity_final_refinement_settings(config: TrafficConfig) -> dict[str, Any]:
    sweep = config.raw.get("capacity_final_refinement")
    if not isinstance(sweep, dict):
        raise ValueError("capacity_final_refinement section is required.")
    demands = [int(value) for value in sweep.get("demand_levels", [])]
    seeds = [int(value) for value in sweep.get("seeds", [])]
    if not demands or not seeds:
        raise ValueError("capacity_final_refinement requires non-empty demand_levels and seeds.")
    return {
        "demand_levels": demands,
        "seeds": seeds,
        "output_dir": str(sweep.get("output_dir", "outputs/capacity_final_refinement")),
    }


def _extended_statistics_fields() -> list[str]:
    fields = ["requested_demand_vph", "seed_count", "seeds"]
    for metric in EXTENDED_AGGREGATE_METRICS:
        for suffix in ("mean", "std", "min", "max"):
            fields.append(f"{metric}_{suffix}")
    return fields


def _capacity_refinement_statistics_fields() -> list[str]:
    fields = [
        "requested_demand_vph",
        "seed_count",
        "seeds",
        "stable_seed_count",
        "unstable_seed_count",
        "stability_rate",
    ]
    for metric in CAPACITY_REFINEMENT_AGGREGATE_METRICS:
        for suffix in ("mean", "std", "min", "max"):
            fields.append(f"{metric}_{suffix}")
    return fields


def _write_extended_plots(output_dir: Path, statistics_rows: list[dict[str, Any]]) -> None:
    demands = [row["requested_demand_vph"] for row in statistics_rows]
    _plot_metric(
        output_dir / "demand_vs_throughput.png",
        demands,
        [row["throughput_vph_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean measurement throughput (veh/h)",
    )
    _plot_metric(
        output_dir / "demand_vs_ratio.png",
        demands,
        [row["throughput_demand_ratio_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean throughput-demand ratio",
    )
    _plot_metric(
        output_dir / "demand_vs_measurement_end_queue.png",
        demands,
        [row["end_queue_length_at_measurement_end_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean measurement-end queue (veh)",
    )
    _plot_metric(
        output_dir / "demand_vs_delay.png",
        demands,
        [row["average_delay_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean average delay (s)",
    )
    _plot_metric(
        output_dir / "demand_vs_remaining_vehicles.png",
        demands,
        [row["vehicles_remaining_at_measurement_end_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean vehicles remaining at measurement end",
    )


def _write_capacity_refinement_plots(
    output_dir: Path,
    statistics_rows: list[dict[str, Any]],
) -> None:
    demands = [row["requested_demand_vph"] for row in statistics_rows]
    plot_specs = [
        (
            "demand_vs_stability_rate.png",
            [row["stability_rate"] for row in statistics_rows],
            "Stability rate",
        ),
        (
            "demand_vs_pending_depart.png",
            [row["cooldown_end_pending_mean"] for row in statistics_rows],
            "Mean cooldown-end pending departures",
        ),
        (
            "demand_vs_active_remaining.png",
            [row["cooldown_end_active_mean"] for row in statistics_rows],
            "Mean cooldown-end active vehicles",
        ),
        (
            "demand_vs_throughput.png",
            [row["throughput_vph_mean"] for row in statistics_rows],
            "Mean measurement throughput (veh/h)",
        ),
        (
            "demand_vs_delay.png",
            [row["average_delay_mean"] for row in statistics_rows],
            "Mean average delay (s)",
        ),
        (
            "demand_vs_queue.png",
            [row["maximum_queue_length_mean"] for row in statistics_rows],
            "Mean maximum target-approach queue length",
        ),
    ]
    for filename, y_values, ylabel in plot_specs:
        _plot_metric(
            output_dir / filename,
            demands,
            y_values,
            "Requested demand (veh/h)",
            ylabel,
        )


def _write_lower_refinement_plots(
    *,
    output_dir: Path,
    statistics_rows: list[dict[str, Any]],
    pending_by_approach: list[dict[str, Any]],
    pending_by_movement: list[dict[str, Any]],
) -> None:
    demands = [row["requested_demand_vph"] for row in statistics_rows]
    _plot_metric(
        output_dir / "demand_vs_stability.png",
        demands,
        [row["stability_rate"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Strict stability rate",
    )
    _plot_metric(
        output_dir / "demand_vs_throughput.png",
        demands,
        [row["throughput_vph_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean measurement throughput (veh/h)",
    )
    _plot_metric(
        output_dir / "demand_vs_pending.png",
        demands,
        [row["pending_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean cooldown-end pending vehicles",
    )
    _plot_bar_counts(
        output_dir / "pending_by_approach.png",
        _pending_totals(pending_by_approach, "approach"),
        "Approach",
        "Measurement-end pending vehicles",
    )
    _plot_bar_counts(
        output_dir / "pending_by_movement.png",
        _pending_totals(pending_by_movement, "movement_id"),
        "Movement",
        "Measurement-end pending vehicles",
    )


def _write_final_capacity_plots(
    output_dir: Path,
    statistics_rows: list[dict[str, Any]],
) -> None:
    demands = [row["requested_demand_vph"] for row in statistics_rows]
    _plot_metric(
        output_dir / "demand_vs_stability_rate.png",
        demands,
        [row["stability_rate"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Strict stability rate",
    )
    _plot_metric(
        output_dir / "demand_vs_throughput.png",
        demands,
        [row["throughput_vph_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean measurement throughput (veh/h)",
    )
    _plot_metric(
        output_dir / "demand_vs_pending.png",
        demands,
        [row["cooldown_end_pending_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean cooldown-end pending vehicles",
    )
    _plot_metric(
        output_dir / "demand_vs_delay.png",
        demands,
        [row["average_delay_mean"] for row in statistics_rows],
        "Requested demand (veh/h)",
        "Mean average delay (s)",
    )


def _scenario_row(
    scenario: str,
    config: TrafficConfig,
    summary: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "traffic_level": config.traffic_level,
        "target_demand_vph": int(config.target_vehicles_per_hour),
        "target_icv_penetration": config.icv_penetration,
        "actual_icv_penetration": summary["actual_icv_penetration"],
        "penetration_assignment": summary["penetration_assignment"],
        "generated_vehicle_count": metrics["generated_vehicle_count"],
        "departed_vehicle_count": metrics["departed_vehicle_count"],
        "arrived_vehicle_count": metrics["arrived_vehicle_count"],
        "completion_ratio": metrics["completion_ratio"],
        "throughput_vph": metrics["throughput_vph"],
        "average_delay": metrics["average_delay"],
        "average_waiting_time": metrics["average_waiting_time"],
        "maximum_waiting_time": metrics["maximum_waiting_time"],
        "average_queue_length": metrics["average_queue_length"],
        "maximum_queue_length": metrics["maximum_queue_length"],
        "end_queue_length": metrics["end_queue_length"],
        "queue_growth_slope": metrics["queue_growth_slope"],
        "route_error_count": metrics["route_error_count"],
        "teleport_count": metrics["teleport_count"],
        "collision_count": metrics["collision_count"],
        "stuck_vehicle_count": metrics["stuck_vehicle_count"],
        "unfinished_vehicle_count": metrics["generated_vehicle_count"] - metrics["arrived_vehicle_count"],
        "runtime_seconds": metrics["runtime_seconds"],
        "actual_backend": summary["actual_backend"],
        "backend_fallback_used": summary["backend_fallback_used"],
        "output_dir": str(config.path("output_dir")),
    }


def _clean_state_snapshot(scenario: str, env: SumoEnv) -> dict[str, Any]:
    assert env.collector is not None
    assert env.registry is not None
    return {
        "scenario": scenario,
        "departed": len(env.collector.departed),
        "arrived": len(env.collector.arrived),
        "teleported": len(env.collector.teleported),
        "collided": len(env.collector.collided),
        "trajectory_rows": len(env.collector.trajectory_rows),
        "global_rows": len(env.collector.global_rows),
        "registry_vehicle_count": env.registry.vehicle_count(),
    }


def _sweep_settings(config: TrafficConfig) -> dict[str, Any]:
    sweep = config.raw.get("demand_sweep")
    if not isinstance(sweep, dict):
        raise ValueError("demand_sweep section is required.")
    demand_levels = [int(value) for value in sweep.get("demand_levels", [])]
    if not demand_levels:
        raise ValueError("demand_sweep.demand_levels must not be empty.")
    return {
        "demand_levels": demand_levels,
        "completion_ratio_threshold": float(sweep.get("completion_ratio_threshold", 0.99)),
        "queue_growth_slope_threshold": float(sweep.get("queue_growth_slope_threshold", 0.01)),
        "output_dir": str(sweep.get("output_dir", "outputs/traffic_calibration")),
    }


def _write_demand_plots(output_dir: Path, metrics: list[dict[str, Any]]) -> None:
    demands = [row["requested_demand_vph"] for row in metrics]
    _plot_metric(
        output_dir / "demand_vs_throughput.png",
        demands,
        [row["throughput_vph"] for row in metrics],
        "Requested demand (veh/h)",
        "Throughput (veh/h)",
    )
    _plot_metric(
        output_dir / "demand_vs_delay.png",
        demands,
        [row["average_delay"] for row in metrics],
        "Requested demand (veh/h)",
        "Average delay (s)",
    )
    _plot_metric(
        output_dir / "demand_vs_queue.png",
        demands,
        [row["maximum_queue_length"] for row in metrics],
        "Requested demand (veh/h)",
        "Maximum total queue length (veh)",
    )


def _plot_metric(path: Path, x_values: list[float], y_values: list[float], xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_values, y_values, marker="o", linewidth=1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_bar_counts(path: Path, counts: dict[str, int], xlabel: str, ylabel: str) -> None:
    items = sorted(counts.items(), key=lambda item: item[0])
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pending_totals(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in rows:
        if row.get("timepoint") != "measurement_end":
            continue
        group = str(row[key])
        totals[group] = totals.get(group, 0) + int(row["pending_count"])
    return totals


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _load_generation_summary(config: TrafficConfig) -> dict[str, Any]:
    return json.loads(config.path("generation_summary").read_text(encoding="utf-8"))


def _round_to_100(value: float) -> int:
    return max(100, int(round(value / 100.0) * 100))


def _round_down_to_100(value: float) -> int:
    return max(100, int(value // 100 * 100))


def _float(value: str | float | int | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def _int_any(value: Any) -> int:
    if value in (None, ""):
        return 0
    return int(float(value))


def _bool_any(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def _stable_from_row(row: dict[str, Any]) -> bool:
    return (
        str(row.get("actual_backend", "")) == "libsumo"
        and not _bool_any(row.get("backend_fallback_used", False))
        and _int_any(row.get("route_error_count", 0)) == 0
        and _int_any(row.get("teleport_count", 0)) == 0
        and _int_any(row.get("collision_count", 0)) == 0
        and _int_any(row.get("real_stuck_vehicle_count", row.get("stuck_vehicle_count", 0))) == 0
        and _int_any(row.get("cooldown_end_pending", 0)) == 0
        and _int_any(row.get("cooldown_end_active", 0)) == 0
        and _int_any(row.get("cooldown_end_unfinished", row.get("vehicles_remaining_after_cooldown", 0))) == 0
        and _float(row.get("queue_growth_slope", 0.0)) <= 0.01
    )


def _count_time_window(
    vehicles: list[dict[str, str]],
    field: str,
    start_time: float,
    end_time: float,
) -> int:
    count = 0
    for row in vehicles:
        value = row.get(field)
        if value in ("", None):
            continue
        time_value = _float(value)
        if start_time <= time_value <= end_time:
            count += 1
    return count


def _validate_accounting_identity(accounting: dict[str, int], label: str) -> None:
    scheduled = int(accounting["scheduled_vehicle_count"])
    pending = int(accounting["pending_depart_count"])
    active = int(accounting["active_vehicle_count"])
    arrived = int(accounting["arrived_vehicle_count"])
    if scheduled != pending + active + arrived:
        raise ValueError(
            f"Vehicle accounting identity failed at {label}: "
            f"scheduled={scheduled}, pending={pending}, active={active}, arrived={arrived}."
        )


def _linear_slope(times: list[float], values: list[int | float]) -> float:
    if len(times) < 2 or len(values) < 2:
        return 0.0
    x = np.array(times, dtype=float)
    y = np.array(values, dtype=float)
    if float(x[-1] - x[0]) <= 0:
        return 0.0
    return round(float(np.polyfit(x, y, 1)[0]), 9)


def _relpath(path: Path, project_root: Path) -> str:
    return str(Path(path).resolve().relative_to(project_root.resolve()))
