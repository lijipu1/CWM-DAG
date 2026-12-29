from __future__ import annotations

import csv
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

import yaml

from src.baselines.rule_controller import HARD_COUNTER_KEYS, RuleController
from src.env.libsumo_diagnostic import get_tool_version, import_libsumo_for_runtime
from src.env.metric_collector import (
    MetricCollector,
    TRAJECTORY_FIELDS,
    build_episode_summary,
    summarize_vehicle_logs,
)
from src.env.state_reader import read_libsumo_vehicle_states
from src.env.sumo_env import _parse_collisions, _parse_tripinfo, _parse_vehroute
from src.env.sumo_options import (
    surrogate_safety_options,
    surrogate_safety_thresholds,
)
from src.env.vehicle_registry import VehicleRegistry
from src.evaluation.surrogate_safety import issued_icv_control, summarize_geometry_validated_ssm
from src.evaluation.trajectory_dynamics import (
    trajectory_dynamics_metrics,
    trajectory_emergency_deceleration_events,
)
from src.network.metadata import write_json
from src.network.runtime_geometry import load_runtime_movement_map
from src.rules.rule_config import load_hdv_rule_config
from src.traffic.config import (
    TrafficConfig,
    load_traffic_config,
    write_effective_config,
)
from src.traffic.route_generator import generate_routes


PROJECT_ROOT = Path(__file__).resolve().parents[2]


CSV_FIELDS = {
    "hdv_rule_decisions": [
        "simulation_time",
        "vehicle_id",
        "movement_id",
        "current_action",
        "reason_code",
        "conflicting_vehicle_ids",
        "conflict_zones",
        "distance_to_stop_line",
        "inside_conflict_zone",
        "downstream_available",
        "rule_trace",
    ],
    "icv_requests": [
        "simulation_time",
        "vehicle_id",
        "movement_id",
        "approach",
        "turn",
        "lane_id",
        "distance_to_stop_line",
        "speed",
        "request_time",
        "waiting_time",
        "service_age",
        "estimated_arrival_time",
        "downstream_available",
        "inside_conflict_zone",
        "previous_grant_id",
        "request_status",
    ],
    "candidate_phases": [
        "simulation_time",
        "phase_id",
        "movement_ids",
        "requested_vehicle_ids",
        "rejected_vehicle_ids",
        "rejection_reasons",
        "related_hdv_ids",
        "occupied_conflict_zones",
        "downstream_status",
        "feasible",
        "normalized_rejection_reasons",
    ],
    "phase_decisions": [
        "simulation_time",
        "selected_phase_id",
        "candidate_scores",
        "selection_reason",
        "current_phase_age",
        "phase_changed",
        "grant_count",
        "candidate_count",
        "feasible_candidate_count",
        "infeasible_candidate_count",
        "rejection_reasons",
        "selected_reservation_candidate_id",
        "reservation_candidate_features",
        "reservation_candidate_mask",
        "reservation_candidate_plans",
        "reservation_model_scores",
        "reservation_model_risks",
        "reservation_selection_source",
        "reservation_model_error",
        "protected_request_vehicle_id",
        "protected_request_age",
        "no_regret_deferred_vehicle_ids",
    ],
    "joint_coordination_plans": [
        "simulation_time",
        "schema_version",
        "policy_source",
        "vehicle_id",
        "movement_id",
        "lane_id",
        "raw_priority",
        "raw_desired_arrival_time",
        "raw_target_crossing_speed",
        "raw_flexibility",
        "target_stopline_time",
        "target_crossing_speed",
        "earliest_arrival_time",
        "latest_no_stop_arrival_time",
        "requires_stop",
        "projection_delay_seconds",
        "scheduled_arrival_delay_seconds",
        "free_flow_earliest_arrival",
        "predicted_stopline_speed",
        "predicted_stopline_delay_seconds",
        "conflict_profile_speed_cap_mps",
        "conflict_profile_control_distance_m",
        "conflict_profile_predecessor_ids",
        "conflict_profile_minimum_pet_seconds",
        "conflict_profile_planning_minimum_pet_seconds",
        "conflict_profile_successor_ids",
        "conflict_profile_successor_minimum_pet_seconds",
        "conflict_profile_successor_planning_minimum_pet_seconds",
        "no_stop_vehicle_count",
        "planned_vehicle_count",
        "rejected_vehicle_ids",
        "efss_rejections",
        "st_graph_rejections",
        "st_graph_status",
        "fixed_occupancy_vehicle_ids",
        "fixed_occupancy_contracts",
        "probabilistic_stopped_hdv_vehicle_ids",
        "pairwise_conflict_count",
        "minimum_projected_pet_seconds",
        "all_hard_constraints_satisfied",
        "service_order_barrier_vehicle_ids",
        "service_order_inversion_count",
        "joint_diffusion_mode",
        "joint_diffusion_status",
        "joint_diffusion_collision_probability",
        "joint_diffusion_effective_threshold",
        "joint_diffusion_vehicle_probabilities",
    ],
    "grant_log": [
        "simulation_time",
        "grant_id",
        "vehicle_id",
        "movement_id",
        "phase_id",
        "issued_time",
        "valid_from",
        "valid_until",
        "grant_status",
        "revoke_reason",
        "consumed_time",
        "reserved_entry_time",
        "reserved_exit_time",
        "reserved_lane_id",
        "original_reserved_entry_time",
        "original_reserved_exit_time",
        "retime_count",
        "delay_retime_count",
        "advance_retime_count",
        "last_retime_time",
        "predicted_entry_speed_mps",
        "predicted_entry_delay_seconds",
        "conflict_profile_speed_cap_mps",
        "conflict_profile_control_distance_m",
        "conflict_profile_predecessor_ids",
        "conflict_profile_minimum_pet_seconds",
    ],
    "tactical_decisions": [
        "simulation_time",
        "vehicle_id",
        "movement_id",
        "tactical_action",
        "reason_code",
        "safety_checks",
        "grant_remaining_time",
        "conflicting_vehicle_ids",
        "downstream_available",
    ],
    "control_modes": [
        "simulation_time",
        "vehicle_id",
        "vehicle_type",
        "movement_id",
        "distance_to_stop_line",
        "speed",
        "request_waiting_time",
        "leader_id",
        "leader_gap",
        "request_status",
        "selected_phase_id",
        "grant_id",
        "grant_valid",
        "grant_issued_time",
        "grant_reserved_entry_time",
        "grant_original_reserved_entry_time",
        "grant_retime_count",
        "grant_delay_retime_count",
        "grant_advance_retime_count",
        "grant_schedule_shift_seconds",
        "tactical_action",
        "control_mode",
        "planned_next_speed",
        "commanded_speed",
        "speed_command_status",
        "speed_mode_bits",
        "previous_control_mode",
        "safety_allowed",
        "immediate_entry_safe",
        "immediate_entry_failed_checks",
        "immediate_entry_conflicting_vehicle_ids",
        "immediate_entry_hdv_conflict_vehicle_ids",
        "immediate_entry_unavoidable_icv_conflict_vehicle_ids",
        "immediate_entry_physical_hdv_conflict_vehicle_ids",
        "immediate_entry_hdv_precedence_vehicle_ids",
        "native_hdv_service_conflict_vehicle_ids",
        "immediate_entry_ttc",
        "immediate_entry_pet",
        "immediate_entry_ttc_floor_seconds",
        "immediate_entry_pet_floor_seconds",
        "immediate_entry_native_priority_open",
        "immediate_entry_exact_junction_foes_available",
        "safe_gap_status",
        "safe_gap_rejection_reasons",
        "safe_gap_conflicting_vehicle_ids",
        "safe_gap_hdv_conflict_vehicle_ids",
        "safe_gap_non_displaceable_icv_conflict_vehicle_ids",
        "safe_gap_ttc",
        "safe_gap_pet",
        "stop_constraint_active",
        "inside_conflict_zone",
        "transition_reason",
        "reservation_approach_tracking",
        "reservation_slot_open",
        "reservation_entry_gap_verified",
        "sumo_native_arbitration",
        "sumo_native_safe_open_duration",
        "crossing_authorized",
        "junction_priority_override",
        "starvation_guard_blocked",
        "starvation_guard_vehicle_id",
        "starvation_guard_age",
        "motion_action",
    ],
    "safety_decisions": [
        "simulation_time",
        "vehicle_id",
        "allowed",
        "failed_checks",
        "conflicting_vehicle_ids",
        "conflict_zones",
        "hdv_conflict_vehicle_ids",
        "ttc",
        "pet",
        "ttc_floor_seconds",
        "pet_floor_seconds",
        "native_priority_open",
        "exact_junction_foes_available",
        "override_action",
        "decision_trace",
    ],
}


class DemandGenerationAuditError(RuntimeError):
    """Raised when a generated episode misses its configured demand envelope."""


class RuleEpisodeRunner:
    def __init__(self, project_root: Path | None = None):
        self.project_root = Path(project_root or PROJECT_ROOT).resolve()

    def run(
        self,
        config_path: Path | str,
        *,
        hierarchical_runtime: Any | None = None,
        controller_factory: Callable[..., RuleController] | None = None,
        supervisor: Any | None = None,
        scenario_hook: Any | None = None,
        reuse_existing_route: bool = False,
    ) -> dict[str, Any]:
        config = load_traffic_config(Path(config_path), self.project_root)
        rule_config = load_rule_config(
            _rule_config_path(config, self.project_root), config
        )
        if reuse_existing_route:
            if not config.path("route_file").is_file():
                raise FileNotFoundError(
                    f"Paired route does not exist: {config.path('route_file')}"
                )
            if not config.path("generation_summary").is_file():
                raise FileNotFoundError(
                    "Paired generation summary does not exist: "
                    f"{config.path('generation_summary')}"
                )
            generation_summary = json.loads(
                config.path("generation_summary").read_text(encoding="utf-8")
            )
        else:
            if config.path("route_file").exists():
                config.path("route_file").unlink()
            generation_summary = generate_routes(config)
        demand_audit = _demand_generation_audit(config, generation_summary)
        if demand_audit["severity"] == "error":
            raise DemandGenerationAuditError(demand_audit["message"])
        output_dir = config.path("output_dir")
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "sumo_stdout.log").write_text("", encoding="utf-8")
        (output_dir / "sumo_stderr.log").write_text("", encoding="utf-8")
        movement_map = load_runtime_movement_map(
            config.path("movement_map"), config.path("net_file"), config.junction_id
        )
        (output_dir / "runtime_network_geometry.json").write_text(
            json.dumps({
                "net_file": movement_map["source"],
                "net_sha256": _sha256(config.path("net_file")),
                "metadata_source_provenance": movement_map["source_provenance"],
                "junction_id": config.junction_id,
                "junction_center": movement_map["runtime_junction_center"],
            }, indent=2) + "\n", encoding="utf-8",
        )
        conflict_matrix = _read_required_json(
            self.project_root / "data" / "metadata" / "junction_82_conflict_matrix.json"
        )
        phase_library = _read_required_json(
            self.project_root / "data" / "metadata" / "junction_82_phase_library.json"
        )
        registry = VehicleRegistry(movement_map, config.path("route_file"))
        collector = MetricCollector(
            output_dir,
            registry,
            config.junction_id,
            config.queue_speed_threshold_mps,
        )
        runtime_environment = _runtime_environment()
        effective_config_path = output_dir / "effective_config.yaml"
        write_effective_config(effective_config_path, config, runtime_environment)
        _append_rule_config_to_effective(effective_config_path, rule_config)
        controller_type = controller_factory or RuleController
        controller = controller_type(
            movement_map=movement_map,
            conflict_matrix=conflict_matrix,
            phase_library=phase_library,
            hdv_rule_config=load_hdv_rule_config(
                self.project_root / "configs" / "hdv_rules.yaml"
            ),
            rule_config=rule_config,
            hierarchical_runtime=hierarchical_runtime,
        )
        libsumo_result = import_libsumo_for_runtime()
        if not libsumo_result.ok:
            raise RuntimeError(
                f"libsumo import failed: {libsumo_result.error_type}: {libsumo_result.error_message}"
            )
        libsumo = libsumo_result.module
        departed_total: set[str] = set()
        arrived_total: set[str] = set()
        teleported_total: set[str] = set()
        collided_total: set[str] = set()
        observed_spawn_distances: dict[str, float] = {}
        supervision_failure: dict[str, Any] | None = None
        simulation_step_index = 0
        start_wall = time.time()
        try:
            libsumo.start(_libsumo_command(config, output_dir))
            if scenario_hook is not None:
                scenario_hook.on_start(
                    libsumo=libsumo, controller=controller, config=config
                )
            last_arrived: list[str] = []
            last_teleported: list[str] = []
            last_collided: list[str] = []
            while libsumo.simulation.getTime() < config.end_seconds:
                simulation_time = float(libsumo.simulation.getTime())
                states = read_libsumo_vehicle_states(
                    libsumo, registry, config.junction_id
                )
                if scenario_hook is not None:
                    scenario_hook.before_observe(
                        libsumo=libsumo,
                        simulation_time=simulation_time,
                        states=states,
                        controller=controller,
                    )
                leader_info = _leader_info(libsumo, states)
                controller.observe(
                    simulation_time=simulation_time,
                    vehicle_states=states,
                    arrived=last_arrived,
                    teleported=last_teleported,
                    collided=last_collided,
                    leader_info=leader_info,
                )
                if supervisor is not None:
                    event = supervisor.observe_intersection(
                        step=simulation_step_index,
                        vehicle_speeds=controller.intersection_control_speeds(),
                        icv_waiting_times=tuple(
                            float(request.waiting_time)
                            for request in controller.request_manager.active_requests()
                        ),
                        snapshot={
                            "simulation_time": simulation_time,
                            "vehicles": [state.to_row() for state in states],
                            "current_phase_id": controller.roadside.current_phase_id,
                            "recent_phase_decision": controller.rows["phase_decisions"][
                                -1:
                            ],
                            "recent_control_actions": controller._current_control_rows,
                            "hard_counters": dict(controller.hard_counters),
                            "reward_components": {},
                        },
                    )
                    if event is not None:
                        from dataclasses import asdict

                        supervision_failure = asdict(event)
                        if event.code == "deadlock":
                            controller.hard_counters["deadlock_count"] += 1
                            controller.deadlock_events.append(supervision_failure)
                        break
                controller.decide_roadside(simulation_time, libsumo=libsumo)
                if _due(
                    simulation_time,
                    rule_config["timing"]["vehicle_decision_interval"],
                    config.simulation_step,
                ):
                    controller.decide_vehicles(simulation_time, libsumo=libsumo)
                    controller.execute(libsumo, simulation_time)
                    if supervisor is not None:
                        event = supervisor.observe_icv_efficiency(
                            step=simulation_step_index,
                            control_rows=controller._current_control_rows,
                            safety_rows=controller.rows["safety_decisions"][
                                -len(controller._current_control_rows) :
                            ],
                            snapshot={
                                "simulation_time": simulation_time,
                                "vehicles": [state.to_row() for state in states],
                                "current_phase_id": controller.roadside.current_phase_id,
                                "recent_phase_decision": controller.rows[
                                    "phase_decisions"
                                ][-1:],
                                "recent_control_actions": controller._current_control_rows,
                                "hard_counters": dict(controller.hard_counters),
                                "reward_components": {},
                            },
                        )
                        if event is not None:
                            from dataclasses import asdict

                            supervision_failure = asdict(event)
                            break
                controller.tick_phase_time(config.simulation_step)
                libsumo.simulationStep()
                departed = list(libsumo.simulation.getDepartedIDList())
                arrived = list(libsumo.simulation.getArrivedIDList())
                teleported = list(
                    libsumo.simulation.getStartingTeleportIDList()
                ) + list(libsumo.simulation.getEndingTeleportIDList())
                collided = _safe_collision_ids(libsumo.simulation)
                departed_total.update(departed)
                arrived_total.update(arrived)
                teleported_total.update(teleported)
                collided_total.update(collided)
                post_states = read_libsumo_vehicle_states(
                    libsumo, registry, config.junction_id
                )
                for state in post_states:
                    if state.distance_to_stop_line is not None:
                        observed_spawn_distances.setdefault(
                            state.vehicle_id, float(state.distance_to_stop_line)
                        )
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
                simulation_step_index += 1
                if libsumo.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            try:
                libsumo.close()
            except Exception:
                pass
            controller.close()
        training_terminated_early = supervision_failure is not None
        tripinfos = _parse_tripinfo(output_dir / "tripinfo.xml")
        vehroutes = _parse_vehroute(output_dir / "vehroute.xml")
        collided_total |= _parse_collisions(output_dir / "collisions.xml")
        sumo_warning_counts = _sumo_warning_counts(output_dir)
        emergency_braking_audit = _sumo_emergency_braking_audit(
            output_dir=output_dir,
            registry=registry,
            control_rows=controller.rows["control_modes"],
            joint_plan_rows=controller.rows.get("joint_coordination_plans", []),
            conflict_matrix=conflict_matrix,
        )
        sumo_warning_counts.update(
            {
                "controlled_emergency_braking_count": (
                    emergency_braking_audit["controlled_emergency_braking_count"]
                ),
                "background_emergency_braking_count": (
                    emergency_braking_audit["background_emergency_braking_count"]
                ),
            }
        )
        vehicle_summaries = summarize_vehicle_logs(
            registry=registry,
            tripinfos=tripinfos,
            vehroute_edges=vehroutes,
            teleported=teleported_total,
            collided=collided_total,
            route_error=False,
            stuck_vehicle_ids=set(),
        )
        # Geometry validation consumes the observed trajectory. Write that
        # artifact before the final summary, then let MetricCollector rewrite
        # the complete output set atomically at the end of the episode.
        _write_csv(
            output_dir / "vehicle_trajectory.csv",
            TRAJECTORY_FIELDS,
            collector.trajectory_rows,
        )
        surrogate_safety = _geometry_validated_surrogate_safety(
            config=config,
            rule_config=rule_config,
            registry=registry,
            output_dir=output_dir,
            icv_control_start_times=_actual_icv_control_start_times(
                controller.rows["control_modes"]
            ),
            icv_control_mapping_complete=True,
        )
        trajectory_dynamics = trajectory_dynamics_metrics(
            collector.trajectory_rows,
            config.warmup_seconds,
            config.demand_seconds,
        )
        trajectory_safety_events = trajectory_emergency_deceleration_events(
            collector.trajectory_rows,
            config.warmup_seconds,
            config.demand_seconds,
            vehicle_type="ICV",
        )
        if supervisor is not None and supervision_failure is None:
            event = supervisor.observe_post_episode_safety(
                step=simulation_step_index,
                emergency_braking_count=sumo_warning_counts[
                    "controlled_emergency_braking_count"
                ],
                critical_icv_encounter_count=int(
                    surrogate_safety[
                        "icv_involved_teacher_gate_critical_encounter_count"
                    ]
                ),
                geometry_validation_available=bool(
                    surrogate_safety["geometry_validation_available"]
                ),
                snapshot={
                    "output_dir": str(output_dir),
                    "sumo_warning_counts": sumo_warning_counts,
                    "emergency_braking_audit": emergency_braking_audit,
                    "surrogate_safety": surrogate_safety,
                    "recent_control_actions": controller._current_control_rows,
                    "hard_counters": dict(controller.hard_counters),
                    "reward_components": {},
                },
            )
            if event is not None:
                from dataclasses import asdict

                supervision_failure = asdict(event)
                training_terminated_early = True
        episode_summary = build_episode_summary(
            backend="libsumo",
            requested_backend="libsumo",
            actual_backend="libsumo",
            backend_fallback_used=False,
            libsumo_version=libsumo_result.version,
            sumo_version=get_tool_version("sumo"),
            registry=registry,
            vehicle_summaries=vehicle_summaries,
            global_rows=collector.global_rows,
            route_error_count=0,
            route_error_messages=[],
            sumo_returncode=0,
        )
        controller.finalize(config.end_seconds)
        save_joint_replay = getattr(controller, "save_joint_replay", None)
        joint_replay_manifest = (
            save_joint_replay(
                output_dir,
                cumulative_collision_count=len(collided_total),
                terminal_failure_code=(
                    str(supervision_failure.get("code"))
                    if supervision_failure is not None
                    else None
                ),
                post_episode_safety_events=(
                    tuple(
                        {
                            **event,
                            "source": "geometry_surrogate",
                        }
                        for event in surrogate_safety.get(
                            "critical_measure_control_relevance", ()
                        )
                    )
                    + _control_relevant_emergency_braking_credit_events(
                        emergency_braking_audit
                    )
                    + trajectory_safety_events
                ),
            )
            if callable(save_joint_replay)
            else None
        )
        rule_metrics = controller.collect_metrics()
        rule_metrics["hard_counters"]["collision_count"] = len(collided_total)
        rule_metrics["hard_counters"]["teleport_count"] = len(teleported_total)
        window_audit = _window_audit(
            config, vehicle_summaries, collector.global_rows, controller.rows
        )
        spawn_audit = _spawn_boundary_audit(
            generation_summary,
            control_zone_distance=float(
                rule_config["request"]["control_zone_distance"]
            ),
            observed_spawn_distances=observed_spawn_distances,
        )
        generated_count = registry.vehicle_count()
        efficiency_audit = _icv_efficiency_audit(
            controller.rows,
            simulation_step=config.simulation_step,
            starvation_threshold_seconds=supervisor.config.maximum_icv_wait_seconds
            if supervisor is not None
            else 60.0,
            unnecessary_wait_consecutive_steps=(
                supervisor.config.unnecessary_wait_consecutive_steps
                if supervisor is not None
                else 25
            ),
            starvation_guard_maximum_consecutive_steps=(
                supervisor.config.starvation_guard_maximum_consecutive_steps
                if supervisor is not None
                else 150
            ),
            reservation_slot_denial_consecutive_steps=(
                supervisor.config.reservation_slot_denial_consecutive_steps
                if supervisor is not None
                else 25
            ),
        )
        episode_summary.update(
            _extra_summary(
                config, vehicle_summaries, collector.global_rows, window_audit
            )
        )
        episode_summary.update(rule_metrics)
        episode_summary.update(
            {
                "run_type": str(config.raw.get("run_type", "rule_baseline")),
                "warmup_seconds": config.warmup_seconds,
                "measurement_seconds": config.simulation_seconds,
                "cooldown_seconds": config.cooldown_seconds,
                "demand_generation_seconds": config.demand_seconds,
                "time_windows": window_audit["time_windows"],
                "window_counts": window_audit["window_counts"],
                "measurement_metrics": window_audit["measurement_metrics"],
                "cooldown_metrics": window_audit["cooldown_metrics"],
                "candidate_metrics": window_audit["candidate_metrics"],
                "phase_window_metrics": window_audit["phase_window_metrics"],
                "grant_window_metrics": window_audit["grant_window_metrics"],
                "hdv_window_metrics": window_audit["hdv_window_metrics"],
                "icv_window_metrics": window_audit["icv_window_metrics"],
                **window_audit["candidate_metrics"],
                "expected_vehicle_count": demand_audit["expected_vehicle_count"],
                "actual_vehicle_count": demand_audit["actual_vehicle_count"],
                "demand_generation_ratio": demand_audit["demand_generation_ratio"],
                "demand_generation_audit": demand_audit,
                "generated_vehicle_count": generated_count,
                "departed_vehicle_count": len(departed_total),
                "arrived_vehicle_count": len(arrived_total),
                "completion_rate": (
                    len(arrived_total) / generated_count if generated_count else 0.0
                ),
                "abrupt_control_rate": (
                    rule_metrics["enter_to_wait_count"]
                    / max(1, len(controller.rows["control_modes"]))
                ),
                "spawn_boundary_audit": spawn_audit,
                "spawn_boundary_violation_count": spawn_audit["violation_count"],
                "minimum_spawn_distance_to_stop_line": spawn_audit[
                    "minimum_spawn_distance_to_stop_line"
                ],
                "target_icv_penetration": config.icv_penetration,
                "actual_icv_penetration": generation_summary["actual_icv_penetration"],
                "pending_depart_count": registry.vehicle_count() - len(departed_total),
                "active_vehicle_count": len(departed_total - arrived_total),
                "unfinished_vehicle_count": registry.vehicle_count()
                - len(arrived_total),
                "route_error_count": 0,
                "collision_count": len(collided_total),
                "teleport_count": len(teleported_total),
                "deadlock_count": int(
                    rule_metrics["hard_counters"].get("deadlock_count", 0)
                ),
                "training_terminated_early": training_terminated_early,
                "supervision_failure": supervision_failure,
                "sumo_warning_counts": sumo_warning_counts,
                "sumo_emergency_braking_audit": emergency_braking_audit,
                "surrogate_safety": surrogate_safety,
                "dynamics": trajectory_dynamics,
                "trajectory_safety_event_count": len(trajectory_safety_events),
                "hdv_hard_braking_count": sumo_warning_counts[
                    "emergency_braking_count"
                ],
                "control_attributed_emergency_braking_count": (
                    sumo_warning_counts["controlled_emergency_braking_count"]
                ),
                "runtime_seconds": round(time.time() - start_wall, 3),
                "output_dir": str(output_dir),
                "requested_backend": "libsumo",
                "actual_backend": "libsumo",
                "fallback_used": False,
                "backend_fallback_used": False,
                "runtime_environment": runtime_environment,
                "rule_parameters_are_engineering_initial_values": True,
                **efficiency_audit,
                "long_tail_scenario_audit": (
                    scenario_hook.audit() if scenario_hook is not None else None
                ),
                "joint_replay_manifest": joint_replay_manifest,
            }
        )
        for key in HARD_COUNTER_KEYS:
            episode_summary[key] = episode_summary["hard_counters"].get(key, 0)
        collector.write_outputs(
            vehicle_summaries=vehicle_summaries,
            episode_summary=episode_summary,
        )
        for key, fields in CSV_FIELDS.items():
            _write_csv(output_dir / f"{key}.csv", fields, controller.rows.get(key, []))
        return episode_summary


def _geometry_validated_surrogate_safety(
    *,
    config: TrafficConfig,
    rule_config: dict[str, Any],
    registry: VehicleRegistry,
    output_dir: Path,
    icv_control_start_times: Mapping[str, float] | None = None,
    icv_control_mapping_complete: bool = False,
) -> dict[str, Any]:
    vehicle_types = {
        vehicle_id: info.vehicle_type for vehicle_id, info in registry.vehicles.items()
    }
    lengths = {
        vehicle_id: float(config.vehicle_types[info.vehicle_type].get("length", 5.0))
        for vehicle_id, info in registry.vehicles.items()
    }
    widths = {
        vehicle_id: float(config.vehicle_types[info.vehicle_type].get("width", 1.8))
        for vehicle_id, info in registry.vehicles.items()
    }
    configured_thresholds = surrogate_safety_thresholds(config.raw)
    measurement_begin = float(config.warmup_seconds)
    measurement_end = measurement_begin + float(config.simulation_seconds)
    return summarize_geometry_validated_ssm(
        output_dir / "ssm.xml",
        trajectory_path=output_dir / "vehicle_trajectory.csv",
        movement_map_path=config.path("movement_map"),
        conflict_matrix_path=(
            config.project_root / "data/metadata/junction_82_conflict_matrix.json"
        ),
        net_path=config.path("net_file"),
        vehicle_types=vehicle_types,
        vehicle_lengths=lengths,
        vehicle_widths=widths,
        critical_ttc_seconds=configured_thresholds.get(
            "TTC", float(rule_config["safety"]["minimum_ttc"])
        ),
        critical_pet_seconds=configured_thresholds.get(
            "PET", float(rule_config["safety"]["minimum_pet"])
        ),
        critical_drac_mps2=configured_thresholds.get("DRAC", 3.0),
        begin_time=measurement_begin,
        end_time=measurement_end,
        icv_control_start_times=icv_control_start_times,
        control_effect_delay_seconds=float(config.simulation_step),
        icv_control_mapping_complete=icv_control_mapping_complete,
    )


def _actual_icv_control_start_times(
    control_rows: list[dict[str, Any]],
) -> dict[str, float]:
    starts: dict[str, float] = {}
    for row in control_rows:
        if not issued_icv_control(row):
            continue
        vehicle_id = str(row.get("vehicle_id", ""))
        if not vehicle_id:
            continue
        simulation_time = float(row["simulation_time"])
        starts[vehicle_id] = min(
            simulation_time, starts.get(vehicle_id, simulation_time)
        )
    return starts


def load_rule_config(
    path: Path, traffic_config: TrafficConfig | None = None
) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("rule_baseline.yaml must be a mapping.")
    if traffic_config is not None:
        raw = dict(raw)
        raw["timing"] = dict(raw["timing"])
        raw["timing"]["simulation_step"] = traffic_config.simulation_step
        overrides = traffic_config.raw.get("rule_baseline", {}).get("overrides", {})
        if overrides:
            if not isinstance(overrides, dict):
                raise ValueError("rule_baseline.overrides must be a mapping.")
            raw = _deep_merge(raw, overrides)
        scenario_context = raw.get("scenario_context", {})
        if not isinstance(scenario_context, dict):
            raise ValueError("scenario_context must be a mapping when provided.")
        raw["scenario_context"] = {
            **scenario_context,
            "icv_penetration": traffic_config.icv_penetration,
            "target_vehicles_per_hour": traffic_config.target_vehicles_per_hour,
            "traffic_level": traffic_config.traffic_level,
            "seed": traffic_config.seed,
        }
    _validate_rule_config(raw)
    return raw


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def write_m7_manifest(project_root: Path | None = None) -> dict[str, Any]:
    root = Path(project_root or PROJECT_ROOT).resolve()
    output_path = root / "outputs" / "rule_baseline" / "m7_manifest.json"
    manifest = {
        "stage": "M7_rule_baseline_integration",
        "git_commit": _git_commit(root),
        "hashes": {
            "sumo_net": _sha256(root / "data" / "sumo" / "chongqing_full.net.xml"),
            "movement_map": _sha256(root / "data" / "metadata" / "movement_map.json"),
            "conflict_matrix": _sha256(
                root / "data" / "metadata" / "junction_82_conflict_matrix.json"
            ),
            "phase_library": _sha256(
                root / "data" / "metadata" / "junction_82_phase_library.json"
            ),
            "hdv_rules_config": _sha256(root / "configs" / "hdv_rules.yaml"),
            "icv_gate_config": _sha256(root / "configs" / "icv_gate.yaml"),
            "rule_baseline_config": _sha256(root / "configs" / "rule_baseline.yaml"),
        },
        "runtime": _runtime_environment(),
        "frozen_inputs": {
            "hdv_rule_validation": str(root / "outputs" / "hdv_rule_validation"),
            "icv_gate_validation": str(root / "outputs" / "icv_gate_validation"),
            "conflict_matrix": str(
                root / "data" / "metadata" / "junction_82_conflict_matrix.json"
            ),
            "conflict_zones": str(
                root / "data" / "metadata" / "junction_82_conflict_zones.json"
            ),
            "phase_library": str(
                root / "data" / "metadata" / "junction_82_phase_library.json"
            ),
        },
    }
    write_json(output_path, manifest)
    return manifest


def _validate_rule_config(raw: dict[str, Any]) -> None:
    required = {
        "timing",
        "phase_scoring_weights",
        "safety",
        "grant",
        "deadlock",
        "metrics",
    }
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing rule baseline config keys: {sorted(missing)}")
    from src.baselines.rule_controller import _load_timing

    _load_timing(raw)


def _libsumo_command(config: TrafficConfig, output_dir: Path) -> list[str]:
    command = [
        "sumo",
        "-n",
        str(config.path("net_file")),
        "-r",
        str(config.path("route_file")),
        "-b",
        "0",
        "-e",
        str(config.end_seconds),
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
    command.extend(surrogate_safety_options(config.raw, output_dir))
    return command


def _extra_summary(
    config: TrafficConfig,
    vehicle_summaries: list[dict[str, Any]],
    global_rows: list[dict[str, Any]],
    window_audit: dict[str, Any],
) -> dict[str, Any]:
    waits = [float(row["waiting_time"] or 0.0) for row in vehicle_summaries]
    durations = [
        float(row["duration"] or 0.0)
        for row in vehicle_summaries
        if row["duration"] is not None
    ]
    direction_wait = {
        approach: max(
            (
                float(row["waiting_time"] or 0.0)
                for row in vehicle_summaries
                if row["approach"] == approach
            ),
            default=0.0,
        )
        for approach in ("E", "S", "W", "N")
    }
    queue_values = [
        max(
            row["E_queue_length"],
            row["S_queue_length"],
            row["W_queue_length"],
            row["N_queue_length"],
        )
        for row in global_rows
    ]
    return {
        "throughput": sum(1 for row in vehicle_summaries if row["completed"]),
        "throughput_vph": window_audit["measurement_metrics"]["throughput_vph"],
        "total_arrived": sum(1 for row in vehicle_summaries if row["completed"]),
        "measurement_arrived": window_audit["window_counts"]["measurement"]["arrived"],
        "cooldown_arrived": window_audit["window_counts"]["cooldown"]["arrived"],
        "maximum_waiting_time": max(waits, default=0.0),
        "travel_time": sum(durations) / len(durations) if durations else 0.0,
        "average_queue_length": sum(queue_values) / len(queue_values)
        if queue_values
        else 0.0,
        "maximum_queue_length": max(queue_values, default=0),
        "direction_maximum_wait": direction_wait,
        "starvation_event_count": sum(
            1 for value in direction_wait.values() if value > 60.0
        ),
        "service_interval": 0.0,
        "phase_service_share": {},
        "hdv_extra_stop_count": 0,
        "hdv_rule_deceleration_count": 0,
        "hdv_hard_braking_count": 0,
        "grant_to_exit_time": 0.0,
    }


def _icv_efficiency_audit(
    controller_rows: dict[str, list[dict[str, Any]]],
    *,
    simulation_step: float,
    starvation_threshold_seconds: float,
    unnecessary_wait_consecutive_steps: int = 25,
    starvation_guard_maximum_consecutive_steps: int = 150,
    reservation_slot_denial_consecutive_steps: int = 25,
    service_ready_distance_m: float = 12.0,
    service_ready_leader_gap_m: float = 12.0,
) -> dict[str, Any]:
    max_wait_by_vehicle: dict[str, float] = {}
    first_request_by_vehicle: dict[str, float] = {}
    for row in controller_rows.get("icv_requests", []):
        vehicle_id = str(row["vehicle_id"])
        max_wait_by_vehicle[vehicle_id] = max(
            max_wait_by_vehicle.get(vehicle_id, 0.0),
            float(row.get("waiting_time", 0.0) or 0.0),
        )
        first_request_by_vehicle[vehicle_id] = min(
            first_request_by_vehicle.get(vehicle_id, float("inf")),
            float(row.get("request_time", row["simulation_time"])),
        )

    first_grant_by_vehicle: dict[str, float] = {}
    for row in controller_rows.get("grant_log", []):
        vehicle_id = str(row["vehicle_id"])
        first_grant_by_vehicle[vehicle_id] = min(
            first_grant_by_vehicle.get(vehicle_id, float("inf")),
            float(row.get("issued_time", row["simulation_time"])),
        )
    grant_latencies = [
        first_grant_by_vehicle[vehicle_id] - request_time
        for vehicle_id, request_time in first_request_by_vehicle.items()
        if vehicle_id in first_grant_by_vehicle
    ]

    first_service_ready_by_vehicle: dict[str, float] = {}

    safety_by_key = {
        (float(row["simulation_time"]), str(row["vehicle_id"])): set(
            json.loads(row.get("failed_checks") or "[]")
        )
        for row in controller_rows.get("safety_decisions", [])
    }
    unnecessary_steps_by_vehicle: Counter[str] = Counter()
    current_unnecessary_streak: Counter[str] = Counter()
    maximum_unnecessary_streak: Counter[str] = Counter()
    qualifying_unnecessary_vehicles: set[str] = set()
    unnecessary_events = 0
    guard_steps_by_vehicle: Counter[str] = Counter()
    current_guard_streak: Counter[tuple[str, str]] = Counter()
    maximum_guard_streak: Counter[tuple[str, str]] = Counter()
    guard_timeout_vehicles: set[str] = set()
    guard_timeout_events = 0
    slot_denial_steps_by_vehicle: Counter[str] = Counter()
    current_slot_denial_streak: Counter[str] = Counter()
    maximum_slot_denial_streak: Counter[str] = Counter()
    slot_denial_timeout_vehicles: set[str] = set()
    slot_denial_timeout_events = 0
    blockers_at_threshold: dict[
        str, list[tuple[bool, bool, bool, bool, bool, bool, bool]]
    ] = {}
    observed_at_threshold: set[str] = set()
    maximum_avoidable_wait_seconds = 0.0
    current_avoidable_wait_steps: Counter[str] = Counter()
    for row in controller_rows.get("control_modes", []):
        vehicle_id = str(row["vehicle_id"])
        key = (float(row["simulation_time"]), vehicle_id)
        failed_checks = safety_by_key.get(key, set())
        request_wait = float(row.get("request_waiting_time", 0.0) or 0.0)
        hard_hdv_ids = set(
            _json_load(row.get("immediate_entry_hdv_conflict_vehicle_ids") or "[]")
        )
        unavoidable_icv_ids = set(
            _json_load(
                row.get("immediate_entry_unavoidable_icv_conflict_vehicle_ids") or "[]"
            )
        )
        physical_hdv_ids = set(
            _json_load(
                row.get("immediate_entry_physical_hdv_conflict_vehicle_ids") or "[]"
            )
        )
        native_hdv_service_ids = set(
            _json_load(row.get("native_hdv_service_conflict_vehicle_ids") or "[]")
        )
        non_displaceable_icv_ids = set(
            _json_load(
                row.get("safe_gap_non_displaceable_icv_conflict_vehicle_ids") or "[]"
            )
        )
        future_schedule_blockers = set(
            _json_load(row.get("immediate_entry_future_schedule_blockers") or "[]")
        )
        service_debt_predecessor_ids = set(
            _json_load(row.get("service_debt_predecessor_vehicle_ids") or "[]")
        )
        immediate_failed_checks = set(
            _json_load(row.get("immediate_entry_failed_checks") or "[]")
        )
        crossing_authorized = (
            str(row.get("crossing_authorized", "False")).lower() == "true"
        )
        native_priority_blocked = bool(
            str(
                row.get("immediate_entry_exact_junction_foes_available", "False")
            ).lower()
            == "true"
            and str(row.get("immediate_entry_native_priority_open", "")).lower()
            == "false"
        )
        legal_hdv_blocked = (
            bool(hard_hdv_ids or native_hdv_service_ids) or native_priority_blocked
        )
        leader_id = str(row.get("leader_id", ""))
        leader_gap = _value(row.get("leader_gap"))
        close_leader_blocked = bool(
            leader_id
            and (
                leader_gap is None or leader_gap <= service_ready_leader_gap_m + 1.0e-9
            )
        )
        leader_blocked = bool(
            close_leader_blocked
            or (leader_id and "leader_gap" in immediate_failed_checks)
        )
        service_ready = bool(
            str(row.get("inside_conflict_zone", "False")).lower() != "true"
            and float(row.get("distance_to_stop_line", math.inf) or 0.0)
            <= service_ready_distance_m + 1.0e-9
            and not close_leader_blocked
            and not legal_hdv_blocked
            and not unavoidable_icv_ids
            and not physical_hdv_ids
            and not non_displaceable_icv_ids
            and not future_schedule_blockers
            and not service_debt_predecessor_ids
            and str(row.get("immediate_entry_safe", "False")).lower() == "true"
        )
        if service_ready:
            first_service_ready_by_vehicle.setdefault(
                vehicle_id, float(row["simulation_time"])
            )
        avoidable_stopped = bool(
            not crossing_authorized
            and not legal_hdv_blocked
            and not unavoidable_icv_ids
            and not physical_hdv_ids
            and not non_displaceable_icv_ids
            and not future_schedule_blockers
            and not service_debt_predecessor_ids
            and not leader_blocked
            and request_wait > 0.0
            and float(row.get("speed", math.inf) or 0.0) <= 0.1
            and float(row.get("distance_to_stop_line", math.inf) or 0.0) <= 3.0
            and str(row.get("immediate_entry_safe", "False")).lower() == "true"
        )
        if avoidable_stopped:
            current_avoidable_wait_steps[vehicle_id] += 1
            maximum_avoidable_wait_seconds = max(
                maximum_avoidable_wait_seconds,
                current_avoidable_wait_steps[vehicle_id] * simulation_step,
            )
        else:
            current_avoidable_wait_steps.pop(vehicle_id, None)
        if request_wait >= starvation_threshold_seconds:
            observed_at_threshold.add(vehicle_id)
            if not crossing_authorized:
                blockers_at_threshold.setdefault(vehicle_id, []).append(
                    (
                        legal_hdv_blocked,
                        bool(unavoidable_icv_ids),
                        bool(physical_hdv_ids),
                        bool(non_displaceable_icv_ids),
                        leader_blocked,
                        bool(future_schedule_blockers),
                        bool(service_debt_predecessor_ids),
                    )
                )
        guard_blocked = bool(
            str(row.get("starvation_guard_blocked", "False")).lower() == "true"
            and str(row.get("grant_valid", "False")).lower() != "true"
            and str(row.get("inside_conflict_zone", "False")).lower() != "true"
            and float(row.get("request_waiting_time", 0.0) or 0.0) > 0.0
        )
        if guard_blocked:
            protected_vehicle_id = str(row.get("starvation_guard_vehicle_id", ""))
            guard_key = (vehicle_id, protected_vehicle_id)
            for previous_key in tuple(current_guard_streak):
                if previous_key[0] == vehicle_id and previous_key != guard_key:
                    current_guard_streak.pop(previous_key, None)
            guard_steps_by_vehicle[vehicle_id] += 1
            current_guard_streak[guard_key] += 1
            maximum_guard_streak[guard_key] = max(
                maximum_guard_streak[guard_key],
                current_guard_streak[guard_key],
            )
            if (
                current_guard_streak[guard_key]
                == starvation_guard_maximum_consecutive_steps
            ):
                guard_timeout_events += 1
                guard_timeout_vehicles.add(vehicle_id)
        else:
            for guard_key in tuple(current_guard_streak):
                if guard_key[0] == vehicle_id:
                    current_guard_streak.pop(guard_key, None)
        slot_denied = bool(
            row.get("control_mode") == "SUMO_WAIT"
            and str(row.get("grant_valid", "False")).lower() == "true"
            and str(row.get("reservation_slot_open", "False")).lower() == "true"
            and str(row.get("inside_conflict_zone", "False")).lower() != "true"
            and str(row.get("safety_allowed", "False")).lower() != "true"
            and not close_leader_blocked
        )
        if slot_denied:
            slot_denial_steps_by_vehicle[vehicle_id] += 1
            current_slot_denial_streak[vehicle_id] += 1
            maximum_slot_denial_streak[vehicle_id] = max(
                maximum_slot_denial_streak[vehicle_id],
                current_slot_denial_streak[vehicle_id],
            )
            if (
                current_slot_denial_streak[vehicle_id]
                == reservation_slot_denial_consecutive_steps
            ):
                slot_denial_timeout_events += 1
                slot_denial_timeout_vehicles.add(vehicle_id)
        else:
            current_slot_denial_streak.pop(vehicle_id, None)
        unnecessary = bool(
            row.get("control_mode") == "SUMO_WAIT"
            and row.get("transition_reason") == "g_i_zero"
            and str(row.get("grant_valid", "False")).lower() != "true"
            and str(row.get("inside_conflict_zone", "False")).lower() != "true"
            and float(row.get("request_waiting_time", 0.0) or 0.0) > 0.0
            and float(row.get("distance_to_stop_line", float("inf")) or 0.0) <= 3.0
            and (
                not str(row.get("leader_id", ""))
                or float(row.get("leader_gap", float("inf")) or 0.0) > 12.0
            )
            and str(row.get("immediate_entry_safe", "False")).lower() == "true"
            and failed_checks <= {"grant_invalid"}
            and not non_displaceable_icv_ids
            and not future_schedule_blockers
            and not service_debt_predecessor_ids
            and not guard_blocked
        )
        if unnecessary:
            unnecessary_steps_by_vehicle[vehicle_id] += 1
            current_unnecessary_streak[vehicle_id] += 1
            maximum_unnecessary_streak[vehicle_id] = max(
                maximum_unnecessary_streak[vehicle_id],
                current_unnecessary_streak[vehicle_id],
            )
            if (
                current_unnecessary_streak[vehicle_id]
                == unnecessary_wait_consecutive_steps
            ):
                unnecessary_events += 1
                qualifying_unnecessary_vehicles.add(vehicle_id)
        else:
            current_unnecessary_streak.pop(vehicle_id, None)

    raw_starved = sorted(
        vehicle_id
        for vehicle_id, wait in max_wait_by_vehicle.items()
        if wait >= starvation_threshold_seconds
    )
    avoidable_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in observed_at_threshold
        or (
            blockers_at_threshold.get(vehicle_id)
            and any(
                not hard_hdv_blocked
                and not unavoidable_icv_blocked
                and not physical_hdv_blocked
                and not non_displaceable_icv_blocked
                and not leader_blocked_at_threshold
                and not future_schedule_blocked
                and not service_debt_blocked
                for (
                    hard_hdv_blocked,
                    unavoidable_icv_blocked,
                    physical_hdv_blocked,
                    non_displaceable_icv_blocked,
                    leader_blocked_at_threshold,
                    future_schedule_blocked,
                    service_debt_blocked,
                ) in blockers_at_threshold[vehicle_id]
            )
        )
    )
    legally_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and all(
            hard_hdv_blocked
            for hard_hdv_blocked, _, _, _, _, _, _ in blockers_at_threshold.get(
                vehicle_id, []
            )
        )
    )
    committed_icv_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and any(
            unavoidable_icv_blocked
            for _, unavoidable_icv_blocked, _, _, _, _, _ in blockers_at_threshold.get(
                vehicle_id, []
            )
        )
    )
    physically_blocked_hdv_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and any(
            physical_hdv_blocked
            for _, _, physical_hdv_blocked, _, _, _, _ in blockers_at_threshold.get(
                vehicle_id, []
            )
        )
    )
    non_displaceable_icv_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and any(
            non_displaceable_icv_blocked
            for _, _, _, non_displaceable_icv_blocked, _, _, _ in (
                blockers_at_threshold.get(vehicle_id, [])
            )
        )
    )
    leader_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and any(
            leader_blocked
            for _, _, _, _, leader_blocked, _, _ in blockers_at_threshold.get(
                vehicle_id, []
            )
        )
    )
    future_schedule_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and any(
            future_schedule_blocked
            for _, _, _, _, _, future_schedule_blocked, _ in blockers_at_threshold.get(
                vehicle_id, []
            )
        )
    )
    service_debt_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and any(
            service_debt_blocked
            for _, _, _, _, _, _, service_debt_blocked in blockers_at_threshold.get(
                vehicle_id, []
            )
        )
    )
    unavoidable_blocked_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved and blockers_at_threshold.get(vehicle_id)
    )
    released_at_threshold_starved = sorted(
        vehicle_id
        for vehicle_id in raw_starved
        if vehicle_id not in avoidable_starved
        and not blockers_at_threshold.get(vehicle_id)
    )
    unnecessary_step_count = sum(unnecessary_steps_by_vehicle.values())
    service_ready_grant_latencies = [
        max(0.0, first_grant_by_vehicle[vehicle_id] - ready_time)
        for vehicle_id, ready_time in first_service_ready_by_vehicle.items()
        if vehicle_id in first_grant_by_vehicle
    ]
    service_ready_without_grant = sorted(
        set(first_service_ready_by_vehicle) - set(first_grant_by_vehicle)
    )
    return {
        "efficiency_audit_schema": "icv_efficiency_audit_v7_transactional_blockers",
        "maximum_icv_request_wait_seconds": max(
            max_wait_by_vehicle.values(), default=0.0
        ),
        "maximum_avoidable_icv_request_wait_seconds": maximum_avoidable_wait_seconds,
        "icv_starvation_threshold_seconds": float(starvation_threshold_seconds),
        "raw_icv_starvation_vehicle_count": len(raw_starved),
        "raw_icv_starvation_vehicle_ids": raw_starved,
        "icv_starvation_vehicle_count": len(avoidable_starved),
        "icv_starvation_vehicle_ids": avoidable_starved,
        "legally_blocked_icv_wait_vehicle_count": len(legally_blocked_starved),
        "legally_blocked_icv_wait_vehicle_ids": legally_blocked_starved,
        "committed_icv_blocked_wait_vehicle_count": len(committed_icv_blocked_starved),
        "committed_icv_blocked_wait_vehicle_ids": committed_icv_blocked_starved,
        "physically_blocked_hdv_wait_vehicle_count": len(
            physically_blocked_hdv_starved
        ),
        "physically_blocked_hdv_wait_vehicle_ids": physically_blocked_hdv_starved,
        "non_displaceable_icv_blocked_wait_vehicle_count": len(
            non_displaceable_icv_blocked_starved
        ),
        "non_displaceable_icv_blocked_wait_vehicle_ids": (
            non_displaceable_icv_blocked_starved
        ),
        "leader_blocked_icv_wait_vehicle_count": len(leader_blocked_starved),
        "leader_blocked_icv_wait_vehicle_ids": leader_blocked_starved,
        "future_schedule_blocked_icv_wait_vehicle_count": len(
            future_schedule_blocked_starved
        ),
        "future_schedule_blocked_icv_wait_vehicle_ids": (
            future_schedule_blocked_starved
        ),
        "service_debt_blocked_icv_wait_vehicle_count": len(
            service_debt_blocked_starved
        ),
        "service_debt_blocked_icv_wait_vehicle_ids": service_debt_blocked_starved,
        "unavoidable_blocked_icv_wait_vehicle_count": len(unavoidable_blocked_starved),
        "unavoidable_blocked_icv_wait_vehicle_ids": unavoidable_blocked_starved,
        "released_at_wait_threshold_vehicle_count": len(released_at_threshold_starved),
        "released_at_wait_threshold_vehicle_ids": released_at_threshold_starved,
        "maximum_first_request_to_grant_seconds": max(grant_latencies, default=0.0),
        "service_ready_distance_m": float(service_ready_distance_m),
        "service_ready_leader_gap_m": float(service_ready_leader_gap_m),
        "service_ready_vehicle_count": len(first_service_ready_by_vehicle),
        "service_ready_granted_vehicle_count": len(service_ready_grant_latencies),
        "service_ready_without_grant_vehicle_count": len(service_ready_without_grant),
        "service_ready_without_grant_vehicle_ids": service_ready_without_grant,
        "maximum_service_ready_to_grant_seconds": max(
            service_ready_grant_latencies, default=0.0
        ),
        "unnecessary_wait_count": unnecessary_events,
        "unnecessary_wait_step_count": unnecessary_step_count,
        "unnecessary_wait_seconds": unnecessary_step_count * float(simulation_step),
        "unnecessary_wait_vehicle_count": len(qualifying_unnecessary_vehicles),
        "maximum_unnecessary_wait_seconds": max(
            maximum_unnecessary_streak.values(), default=0
        )
        * float(simulation_step),
        "starvation_guard_timeout_count": guard_timeout_events,
        "starvation_guard_timeout_vehicle_count": len(guard_timeout_vehicles),
        "starvation_guard_timeout_vehicle_ids": sorted(guard_timeout_vehicles),
        "starvation_guard_blocked_step_count": sum(guard_steps_by_vehicle.values()),
        "starvation_guard_blocked_seconds": sum(guard_steps_by_vehicle.values())
        * float(simulation_step),
        "maximum_starvation_guard_blocked_seconds": max(
            maximum_guard_streak.values(), default=0
        )
        * float(simulation_step),
        "starvation_guard_timeout_seconds": (
            starvation_guard_maximum_consecutive_steps * float(simulation_step)
        ),
        "reservation_slot_safety_denial_count": slot_denial_timeout_events,
        "reservation_slot_safety_denial_vehicle_count": len(
            slot_denial_timeout_vehicles
        ),
        "reservation_slot_safety_denial_vehicle_ids": sorted(
            slot_denial_timeout_vehicles
        ),
        "reservation_slot_safety_denial_step_count": sum(
            slot_denial_steps_by_vehicle.values()
        ),
        "maximum_reservation_slot_safety_denial_seconds": max(
            maximum_slot_denial_streak.values(), default=0
        )
        * float(simulation_step),
        "reservation_slot_safety_denial_timeout_seconds": (
            reservation_slot_denial_consecutive_steps * float(simulation_step)
        ),
    }


def _rule_config_path(config: TrafficConfig, project_root: Path) -> Path:
    raw = config.raw.get("rule_baseline", {})
    if isinstance(raw, dict) and raw.get("config_file"):
        return (project_root / raw["config_file"]).resolve()
    return project_root / "configs" / "rule_baseline.yaml"


def _demand_generation_audit(
    config: TrafficConfig, generation_summary: dict[str, Any]
) -> dict[str, Any]:
    uncapped_expected = config.target_vehicles_per_hour * config.demand_seconds / 3600.0
    generation = config.raw.get("route_generation", {})
    configured_limit = (
        int(generation["maximum_vehicle_count"])
        if isinstance(generation, dict) and "maximum_vehicle_count" in generation
        else None
    )
    expected = (
        min(uncapped_expected, float(configured_limit))
        if configured_limit is not None
        else uncapped_expected
    )
    actual = int(generation_summary["vehicle_count"])
    ratio = actual / expected if expected else 0.0
    # A fixed +/-15% ratio is meaningful for formal, high-count episodes but
    # rejects ordinary renewal-process variance in sparse curriculum stages.
    # Use a conservative three-sigma count envelope until the sample is large
    # enough for the formal ratio bound to dominate.
    relative_tolerance = max(
        0.15,
        3.0 / math.sqrt(expected) if expected > 0.0 else math.inf,
    )
    minimum_ratio = max(0.0, 1.0 - relative_tolerance)
    maximum_ratio = 1.0 + relative_tolerance
    severity = (
        "ok" if actual > 0 and minimum_ratio <= ratio <= maximum_ratio else "error"
    )
    return {
        "requested_demand_vph": config.target_vehicles_per_hour,
        "demand_generation_seconds": config.demand_seconds,
        "expected_vehicle_count": round(expected, 3),
        "uncapped_expected_vehicle_count": round(uncapped_expected, 3),
        "configured_maximum_vehicle_count": configured_limit,
        "actual_vehicle_count": actual,
        "demand_generation_ratio": round(ratio, 6),
        "accepted_ratio_bounds": [
            round(minimum_ratio, 6),
            round(maximum_ratio, 6),
        ],
        "small_sample_statistical_tolerance": bool(relative_tolerance > 0.15),
        "severity": severity,
        "message": (
            "generated vehicle count is consistent with requested demand"
            if severity == "ok"
            else (
                f"generated vehicle count ratio {ratio:.3f} is outside "
                f"[{minimum_ratio:.3f}, {maximum_ratio:.3f}]"
            )
        ),
    }


def _spawn_boundary_audit(
    generation_summary: dict[str, Any],
    *,
    control_zone_distance: float,
    observed_spawn_distances: dict[str, float],
) -> dict[str, Any]:
    plans = generation_summary.get("upstream_route_extension", {})
    movement_counts = generation_summary.get("movement_counts", {})
    distances = {
        movement: row.get("distance_to_stop_line_at_departure")
        for movement, row in plans.items()
        if isinstance(row, dict)
    }
    violating_movements = [
        movement
        for movement, distance in distances.items()
        if distance is None or float(distance) <= control_zone_distance
    ]
    configured_violation_count = sum(
        int(movement_counts.get(movement, 0)) for movement in violating_movements
    )
    generated_vehicle_count = int(generation_summary.get("vehicle_count", 0))
    missing_observation_count = max(
        0, generated_vehicle_count - len(observed_spawn_distances)
    )
    observed_violations = sorted(
        vehicle_id
        for vehicle_id, distance in observed_spawn_distances.items()
        if float(distance) <= control_zone_distance
    )
    # A generated route may be scheduled after an episode is terminated by the
    # supervisor. Such a vehicle has no runtime observation, but that is not
    # evidence that it spawned inside the control zone. The configured route
    # extension remains auditable independently; keep missing observations as a
    # coverage diagnostic instead of reclassifying them as boundary violations.
    violation_count = configured_violation_count + len(observed_violations)
    finite_distances = [
        float(distance) for distance in distances.values() if distance is not None
    ]
    return {
        "control_zone_distance": control_zone_distance,
        "minimum_spawn_distance_to_stop_line": (
            min(finite_distances) if finite_distances else None
        ),
        "violating_movements": sorted(violating_movements),
        "configured_violation_count": configured_violation_count,
        "minimum_observed_spawn_distance_to_stop_line": (
            min(observed_spawn_distances.values()) if observed_spawn_distances else None
        ),
        "observed_vehicle_count": len(observed_spawn_distances),
        "missing_observation_count": missing_observation_count,
        "observation_coverage_complete": missing_observation_count == 0,
        "observed_violating_vehicle_ids": observed_violations,
        "violation_count": violation_count,
        "all_vehicles_spawn_outside_control_zone": violation_count == 0
        and bool(finite_distances),
    }


def _window_audit(
    config: TrafficConfig,
    vehicle_summaries: list[dict[str, Any]],
    global_rows: list[dict[str, Any]],
    controller_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    windows = {
        "warmup": {"start": 0.0, "end": config.warmup_seconds},
        "measurement": {
            "start": config.warmup_seconds,
            "end": config.warmup_seconds + config.simulation_seconds,
        },
        "cooldown": {
            "start": config.warmup_seconds + config.simulation_seconds,
            "end": config.end_seconds,
        },
    }
    counts = {}
    for name, bounds in windows.items():
        counts[name] = {
            "scheduled": _count_between(
                vehicle_summaries, "scheduled_depart", bounds["start"], bounds["end"]
            ),
            "departed": _count_between(
                vehicle_summaries, "depart", bounds["start"], bounds["end"]
            ),
            "arrived": _count_between(
                vehicle_summaries, "arrival", bounds["start"], bounds["end"]
            ),
        }
    scheduled_by_cooldown_end = sum(
        1
        for row in vehicle_summaries
        if _value(row.get("scheduled_depart")) is not None
        and _value(row.get("scheduled_depart")) <= config.end_seconds
    )
    departed_by_end = sum(
        1
        for row in vehicle_summaries
        if _value(row.get("depart")) is not None
        and _value(row.get("depart")) <= config.end_seconds
    )
    arrived_by_end = sum(
        1
        for row in vehicle_summaries
        if _value(row.get("arrival")) is not None
        and _value(row.get("arrival")) <= config.end_seconds
    )
    counts["cooldown"].update(
        {
            "pending": max(0, scheduled_by_cooldown_end - departed_by_end),
            "active": max(0, departed_by_end - arrived_by_end),
            "unfinished": max(0, scheduled_by_cooldown_end - arrived_by_end),
        }
    )
    measurement_arrivals = [
        row
        for row in vehicle_summaries
        if _in_window(
            _value(row.get("arrival")),
            windows["measurement"]["start"],
            windows["measurement"]["end"],
        )
    ]
    measurement_globals = [
        row
        for row in global_rows
        if _in_window(
            _value(row.get("simulation_time")),
            windows["measurement"]["start"],
            windows["measurement"]["end"],
        )
    ]
    queue_values = [
        max(
            row["E_queue_length"],
            row["S_queue_length"],
            row["W_queue_length"],
            row["N_queue_length"],
        )
        for row in measurement_globals
    ]
    measurement_seconds = config.simulation_seconds
    measurement_metrics = {
        "throughput": len(measurement_arrivals),
        "throughput_vph": len(measurement_arrivals) / measurement_seconds * 3600.0
        if measurement_seconds
        else 0.0,
        "average_delay": _avg(
            _value(row.get("time_loss")) or 0.0 for row in measurement_arrivals
        ),
        "average_waiting_time": _avg(
            _value(row.get("waiting_time")) or 0.0 for row in measurement_arrivals
        ),
        "average_queue_length": _avg(float(value) for value in queue_values),
        "maximum_queue_length": max(queue_values, default=0),
    }
    return {
        "time_windows": windows,
        "window_counts": counts,
        "measurement_metrics": measurement_metrics,
        "cooldown_metrics": counts["cooldown"],
        "candidate_metrics": _candidate_metrics(
            controller_rows.get("phase_decisions", [])
        ),
        "phase_window_metrics": _phase_window_metrics(
            controller_rows.get("phase_decisions", []),
            windows["measurement"],
            config.simulation_seconds,
        ),
        "grant_window_metrics": _grant_window_metrics(
            controller_rows.get("grant_log", []), windows["measurement"]
        ),
        "hdv_window_metrics": _hdv_window_metrics(
            controller_rows.get("hdv_rule_decisions", []), windows["measurement"]
        ),
        "icv_window_metrics": _icv_window_metrics(
            controller_rows.get("control_modes", []),
            windows["measurement"],
            config.simulation_step,
        ),
    }


def _candidate_metrics(phase_rows: list[dict[str, Any]]) -> dict[str, Any]:
    histogram: Counter[int] = Counter()
    rejection_reasons: Counter[str] = Counter()
    zero = one = multiple = 0
    for row in phase_rows:
        feasible = int(row.get("feasible_candidate_count", 0))
        histogram[feasible] += 1
        if feasible == 0:
            zero += 1
        elif feasible == 1:
            one += 1
        else:
            multiple += 1
        reasons = _json_load(row.get("rejection_reasons", "{}"))
        if isinstance(reasons, dict):
            for reason, count in reasons.items():
                rejection_reasons[str(reason)] += int(count)
    return {
        "feasible_candidate_histogram": {
            str(key): histogram[key] for key in sorted(histogram)
        },
        "rejection_reason_statistics": {
            key: rejection_reasons.get(key, 0) for key in _rejection_reason_keys()
        },
        "zero_feasible_count": zero,
        "one_feasible_count": one,
        "multiple_feasible_count": multiple,
        "long_single_feasible_note": (
            "single feasible candidate dominates; inspect rejection_reason_statistics for over-restrictive filters"
            if one > max(zero + multiple, 1)
            else "feasible candidate diversity observed"
        ),
    }


def _phase_window_metrics(
    phase_rows: list[dict[str, Any]],
    window: dict[str, float],
    measurement_seconds: float,
) -> dict[str, Any]:
    rows = [
        row
        for row in phase_rows
        if _in_window(
            _value(row.get("simulation_time")), window["start"], window["end"]
        )
    ]
    switch_count = sum(1 for row in rows if str(row.get("phase_changed")) == "True")
    times_by_phase: Counter[str] = Counter(
        row.get("selected_phase_id", "") for row in rows
    )
    durations = [count for count in times_by_phase.values()]
    return {
        "phase_switch_count": switch_count,
        "phase_switches_per_hour": switch_count / measurement_seconds * 3600.0
        if measurement_seconds
        else 0.0,
        "average_phase_duration": measurement_seconds / max(switch_count + 1, 1)
        if measurement_seconds
        else 0.0,
        "minimum_phase_duration": min(durations, default=0),
        "maximum_phase_duration": max(durations, default=0),
        "clearance_count": sum(
            1 for row in rows if row.get("selected_phase_id") == "phase_clearance"
        ),
        "repeated_same_phase_selection": sum(
            1 for row in rows if str(row.get("phase_changed")) != "True"
        ),
    }


def _grant_window_metrics(
    grant_rows: list[dict[str, Any]], window: dict[str, float]
) -> dict[str, Any]:
    rows = [
        row
        for row in grant_rows
        if _in_window(_value(row.get("issued_time")), window["start"], window["end"])
    ]
    issued = len(rows)
    consumed = sum(1 for row in rows if row.get("grant_status") == "CONSUMED")
    expired = sum(1 for row in rows if row.get("grant_status") == "EXPIRED")
    revoked = sum(1 for row in rows if row.get("grant_status") == "REVOKED")
    active = sum(1 for row in rows if row.get("grant_status") == "ACTIVE")
    return {
        "issued": issued,
        "consumed": consumed,
        "expired": expired,
        "revoked": revoked,
        "active_end": active,
        "accounting_identity_holds": issued == consumed + expired + revoked + active,
        "utilization_rate": consumed / issued if issued else 0.0,
        "expiration_rate": expired / issued if issued else 0.0,
        "revocation_rate": revoked / issued if issued else 0.0,
    }


def _hdv_window_metrics(
    hdv_rows: list[dict[str, Any]], window: dict[str, float]
) -> dict[str, Any]:
    rows = [
        row
        for row in hdv_rows
        if _in_window(
            _value(row.get("simulation_time")), window["start"], window["end"]
        )
    ]
    counts = Counter(row.get("current_action", "") for row in rows)
    return {
        action: counts.get(action, 0)
        for action in ("PROCEED", "YIELD", "STOP", "FOLLOW")
    }


def _icv_window_metrics(
    control_rows: list[dict[str, Any]], window: dict[str, float], simulation_step: float
) -> dict[str, Any]:
    rows = [
        row
        for row in control_rows
        if _in_window(
            _value(row.get("simulation_time")), window["start"], window["end"]
        )
    ]
    counts = Counter(row.get("control_mode", "") for row in rows)
    transitions = Counter()
    by_vehicle: dict[str, str] = {}
    for row in rows:
        vehicle_id = row.get("vehicle_id", "")
        mode = row.get("control_mode", "")
        previous = by_vehicle.get(vehicle_id)
        if previous and previous != mode:
            transitions[f"{previous}_to_{mode}"] += 1
        by_vehicle[vehicle_id] = mode
    return {
        "SUMO_WAIT_duration": counts.get("SUMO_WAIT", 0) * simulation_step,
        "RULE_ENTER_duration": counts.get("RULE_ENTER", 0) * simulation_step,
        "unauthorized_duration": sum(
            1
            for row in rows
            if row.get("grant_valid") == "False"
            and row.get("control_mode") == "RULE_ENTER"
        )
        * simulation_step,
        "granted_wait_duration": sum(
            1
            for row in rows
            if row.get("grant_valid") == "True"
            and row.get("control_mode") == "SUMO_WAIT"
        )
        * simulation_step,
        "safety_denied_wait_duration": sum(
            1
            for row in rows
            if row.get("safety_allowed") == "False"
            and row.get("control_mode") == "SUMO_WAIT"
        )
        * simulation_step,
        "wait_to_enter_transition_count": transitions.get("SUMO_WAIT_to_RULE_ENTER", 0),
        "enter_to_wait_transition_count": transitions.get("RULE_ENTER_to_SUMO_WAIT", 0),
    }


def _leader_info(
    libsumo: Any, states: list[Any]
) -> dict[str, tuple[str | None, float | None]]:
    info: dict[str, tuple[str | None, float | None]] = {}
    for state in states:
        try:
            leader = libsumo.vehicle.getLeader(state.vehicle_id, 80.0)
        except Exception:
            leader = None
        if leader:
            raw_gap = float(leader[1])
            gap = max(0.0, raw_gap) if math.isfinite(raw_gap) else None
            info[state.vehicle_id] = (str(leader[0]), gap)
        else:
            info[state.vehicle_id] = (None, None)
    return info


def _count_between(
    rows: list[dict[str, Any]], key: str, start: float, end: float
) -> int:
    return sum(1 for row in rows if _in_window(_value(row.get(key)), start, end))


def _in_window(value: float | None, start: float, end: float) -> bool:
    return value is not None and start <= value < end


def _value(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return parsed


def _avg(values: Any) -> float:
    items = [float(value) for value in values]
    return sum(items) / len(items) if items else 0.0


def _json_load(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not value:
        return {}
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return {}


def _rejection_reason_keys() -> tuple[str, ...]:
    return (
        "internal_movement_conflict",
        "occupied_conflict_zone",
        "predicted_hdv_conflict",
        "downstream_blocked",
        "minimum_phase_hold",
        "clearance_active",
        "TTC_failed",
        "PET_failed",
        "no_active_request",
        "grant_constraint",
    )


def _read_required_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required frozen M5/M6 file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _runtime_environment() -> dict[str, Any]:
    import_result = import_libsumo_for_runtime()
    return {
        "sys_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_version_full": sys.version,
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "libsumo_path": import_result.file_path,
        "libsumo_version": import_result.version,
        "libsumo_import_ok": import_result.ok,
        "sumo_version": get_tool_version("sumo"),
        "requested_backend": "libsumo",
        "actual_backend": "libsumo" if import_result.ok else "unavailable",
        "backend_fallback_used": False,
    }


def _safe_collision_ids(simulation: Any) -> list[str]:
    getter = getattr(simulation, "getCollidingVehiclesIDList", None)
    if getter is None:
        return []
    return list(getter())


def _sumo_warning_counts(output_dir: Path) -> dict[str, int]:
    text = ""
    for name in ("sumo_stdout.log", "sumo_stderr.log"):
        path = output_dir / name
        if path.exists():
            text += path.read_text(encoding="utf-8", errors="replace")
    return {
        "warning_count": text.count("Warning:"),
        "error_count": text.count("Error:"),
        "emergency_braking_count": text.count("emergency braking"),
    }


def _sumo_emergency_braking_audit(
    *,
    output_dir: Path,
    registry: VehicleRegistry,
    control_rows: list[dict[str, Any]],
    joint_plan_rows: list[dict[str, Any]] | None = None,
    conflict_matrix: dict[str, Any],
) -> dict[str, Any]:
    pattern = re.compile(
        r"Warning: Vehicle '([^']+)' performs emergency braking .*?time=([0-9.]+)\."
    )
    text = ""
    for name in ("sumo_stdout.log", "sumo_stderr.log"):
        path = output_dir / name
        if path.exists():
            text += path.read_text(encoding="utf-8", errors="replace")
    matrix = conflict_matrix.get("matrix", {})
    events: list[dict[str, Any]] = []
    for match in pattern.finditer(text):
        vehicle_id = match.group(1)
        event_time = float(match.group(2))
        vehicle = registry.vehicle(vehicle_id)
        vehicle_type = vehicle.vehicle_type if vehicle is not None else "unknown"
        movement_id = vehicle.movement_id if vehicle is not None else ""
        coarse_conflicting_icv_ids = sorted(
            {
                str(row.get("vehicle_id", ""))
                for row in control_rows
                if abs(float(row.get("simulation_time", -math.inf)) - event_time)
                <= 0.4 + 1.0e-9
                and bool(row.get("inside_conflict_zone"))
                and _conflict_matrix_entry(
                    matrix, movement_id, str(row.get("movement_id", ""))
                )
            }
        )
        occupancy_evidence_available, active_occupancy_icv_ids = (
            _joint_active_conflict_occupancy_icv_ids(
                joint_plan_rows or [],
                event_time=event_time,
                candidate_icv_ids=frozenset(coarse_conflicting_icv_ids),
            )
        )
        conflicting_icv_ids = sorted(
            active_occupancy_icv_ids
            if occupancy_evidence_available
            else coarse_conflicting_icv_ids
        )
        controlled = vehicle_type == "ICV" or bool(conflicting_icv_ids)
        events.append(
            {
                "vehicle_id": vehicle_id,
                "vehicle_type": vehicle_type,
                "movement_id": movement_id,
                "simulation_time": event_time,
                "controlled_attribution": controlled,
                "conflicting_icv_ids": conflicting_icv_ids,
                "coarse_conflicting_icv_ids": coarse_conflicting_icv_ids,
                "transactional_occupancy_evidence_available": (
                    occupancy_evidence_available
                ),
                "attribution_reason": (
                    "controlled_icv_emergency_braking"
                    if vehicle_type == "ICV"
                    else "active_icv_conflict_point_occupancy"
                    if conflicting_icv_ids
                    else "icv_cleared_pair_conflict_before_braking"
                    if occupancy_evidence_available and coarse_conflicting_icv_ids
                    else "native_background_without_conflicting_icv"
                ),
            }
        )
    controlled_count = sum(
        int(bool(event["controlled_attribution"])) for event in events
    )
    return {
        "schema_version": "sumo_emergency_braking_attribution_v2",
        "event_count": len(events),
        "controlled_emergency_braking_count": controlled_count,
        "background_emergency_braking_count": len(events) - controlled_count,
        "events": events,
    }


def _control_relevant_emergency_braking_credit_events(
    audit: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    """Convert causally attributed SUMO warnings into Replay credit events."""

    result: list[dict[str, Any]] = []
    for event in audit.get("events", ()):
        if not isinstance(event, Mapping) or not bool(
            event.get("controlled_attribution", False)
        ):
            continue
        vehicle_type = str(event.get("vehicle_type", "")).upper()
        transactional_evidence = bool(
            event.get("transactional_occupancy_evidence_available", False)
        )
        attribution_reason = str(event.get("attribution_reason", ""))
        live_conflict_fallback = bool(
            vehicle_type != "ICV"
            and not transactional_evidence
            and attribution_reason == "active_icv_conflict_point_occupancy"
            and event.get("conflicting_icv_ids")
        )
        if (
            vehicle_type != "ICV"
            and not transactional_evidence
            and not live_conflict_fallback
        ):
            continue
        icv_ids = {
            str(vehicle_id)
            for vehicle_id in event.get("conflicting_icv_ids", ())
            if str(vehicle_id)
        }
        if vehicle_type == "ICV" and str(event.get("vehicle_id", "")):
            icv_ids.add(str(event["vehicle_id"]))
        if not icv_ids:
            continue
        result.append(
            {
                "classification": "control_relevant",
                "source": "sumo_emergency_braking",
                "measure": "emergency_braking",
                "measure_time": float(event["simulation_time"]),
                "icv_ids": sorted(icv_ids),
                "cost_field": (
                    "icv_harsh_deceleration"
                    if vehicle_type == "ICV"
                    else "hdv_disturbance"
                ),
                "attribution_reason": attribution_reason,
            }
        )
    return tuple(result)


def _joint_active_conflict_occupancy_icv_ids(
    plan_rows: list[dict[str, Any]],
    *,
    event_time: float,
    candidate_icv_ids: frozenset[str],
) -> tuple[bool, frozenset[str]]:
    """Resolve coarse movement conflicts against the live ST-Graph interval."""

    if not plan_rows or not candidate_icv_ids:
        return False, frozenset()
    nearby: list[tuple[float, dict[str, Any]]] = []
    for row in plan_rows:
        try:
            row_time = float(row.get("simulation_time", -math.inf))
        except (TypeError, ValueError):
            continue
        distance = abs(row_time - event_time)
        if distance <= 0.4 + 1.0e-9:
            nearby.append((distance, row))
    if not nearby:
        return False, frozenset()
    minimum_distance = min(item[0] for item in nearby)
    closest = [row for distance, row in nearby if distance <= minimum_distance + 1.0e-9]
    active: set[str] = set()
    parsed_contract = False
    for row in closest:
        payload = row.get("fixed_occupancy_contracts", [])
        try:
            contracts = json.loads(payload) if isinstance(payload, str) else payload
        except (TypeError, ValueError):
            continue
        if not isinstance(contracts, list):
            continue
        parsed_contract = True
        for contract in contracts:
            if not isinstance(contract, dict):
                continue
            vehicle_id = str(contract.get("vehicle_id", ""))
            if vehicle_id not in candidate_icv_ids:
                continue
            try:
                entry_time = float(contract["entry_time"])
                exit_time = float(contract["exit_time"])
            except (KeyError, TypeError, ValueError):
                continue
            if entry_time <= event_time + 1.0e-9 <= exit_time + 1.0e-9:
                active.add(vehicle_id)
    return parsed_contract, frozenset(active)


def _conflict_matrix_entry(matrix: dict[str, Any], left: str, right: str) -> bool:
    if not left or not right or left == right:
        return False
    entry = matrix.get(left, {}).get(right, {})
    return (
        bool(entry.get("conflict", False)) if isinstance(entry, dict) else bool(entry)
    )


def _due(simulation_time: float, interval: float, step: float) -> bool:
    if interval <= step:
        return True
    slots = round(simulation_time / step)
    interval_slots = round(interval / step)
    return slots % interval_slots == 0


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _append_rule_config_to_effective(path: Path, rule_config: dict[str, Any]) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        data = {}
    data["rule_baseline_config"] = rule_config
    path.write_text(
        yaml.safe_dump(
            data, allow_unicode=True, sort_keys=False, default_flow_style=False
        ),
        encoding="utf-8",
    )


def _sha256(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "sha256": None}
    return {
        "exists": True,
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _git_commit(root: Path) -> dict[str, Any]:
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return {"available": False, "commit": None, "error": completed.stderr.strip()}
    return {"available": True, "commit": completed.stdout.strip(), "error": None}
