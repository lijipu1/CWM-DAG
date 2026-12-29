from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import random
from typing import Any, Callable, Iterable, Mapping

import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.env.sumo_env import SumoEnv
from src.env.sumo_options import surrogate_safety_thresholds
from src.evaluation.individual_regression import PAIRED_INDIVIDUAL_LIMIT_S
from src.evaluation.surrogate_safety import issued_icv_control, summarize_geometry_validated_ssm
from src.evaluation.trajectory_dynamics import trajectory_dynamics_metrics
from src.network.metadata import write_json
from src.traffic.config import load_traffic_config
from src.traffic.route_generator import generate_routes
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


RuntimeFactory = Callable[[Path, float, int], Any]
JointProviderFactory = Callable[[Path, float, int, Path], Any]
ControllerFactoryProvider = Callable[[Path, float, int, Path], Callable[..., Any]]
_EMERGENCY_BRAKING_PATTERN = re.compile(
    r"Warning: Vehicle '([^']+)' performs emergency braking .*?time=([0-9.]+)\."
)
_TRAJECTORY_NUMERIC_TOLERANCES = {
    "lane_position": 0.002,
    "distance_to_stop_line": 0.002,
    "x": 0.002,
    "y": 0.002,
    "speed": 0.011,
    "acceleration": 0.011,
}
_SAFETY_JUSTIFIED_REGRESSION_REASONS = frozenset({"shield_live_ttc_floor"})
_SAFETY_JUSTIFICATION_MINIMUM_SAMPLES = 2


def run_paired_penetration_episode(
    *,
    project_root: Path,
    base_config_path: Path,
    output_dir: Path,
    seed: int,
    runtime_factory: RuntimeFactory | None = None,
    joint_provider_factory: JointProviderFactory | None = None,
    controller_factory_provider: ControllerFactoryProvider | None = None,
    episode_seconds: float | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run native and controlled SUMO on one byte-identical demand realization."""

    root = Path(project_root).resolve()
    output = Path(output_dir).resolve()
    storage = root if output_root is None else Path(output_root).resolve()
    if not output.is_relative_to(storage) or output == storage:
        raise ValueError("Paired output must stay below the configured storage root")
    base = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Paired base config must be a YAML mapping")
    if int(seed) < 0:
        raise ValueError("seed must be non-negative")
    provider_count = sum(
        value is not None
        for value in (
            runtime_factory,
            joint_provider_factory,
            controller_factory_provider,
        )
    )
    if provider_count != 1:
        raise ValueError(
            "Paired evaluation requires exactly one controlled policy provider."
        )
    penetration = float(base["icv_penetration"])
    pair_dir = output
    route_path = pair_dir / "demand" / "traffic.rou.xml"
    generation_path = pair_dir / "demand" / "traffic_generation_summary.json"
    baseline_dir = pair_dir / "native_baseline"
    controlled_dir = pair_dir / "controlled"
    baseline_config_path = pair_dir / "native_baseline_config.yaml"
    controlled_config_path = pair_dir / "controlled_config.yaml"
    pair_dir.mkdir(parents=True, exist_ok=True)

    baseline_raw = _paired_config(
        base,
        seed=seed,
        route_path=route_path,
        generation_path=generation_path,
        output_path=baseline_dir,
        run_type="sumo_native_uncontrolled_baseline",
        episode_seconds=episode_seconds,
    )
    controlled_raw = _paired_config(
        base,
        seed=seed,
        route_path=route_path,
        generation_path=generation_path,
        output_path=controlled_dir,
        run_type="hierarchical_dreamer_controlled",
        episode_seconds=episode_seconds,
    )
    if runtime_factory is not None:
        controlled_raw["rule_baseline"] = {
            "config_file": "configs/rule_baseline_reservation.yaml"
        }
    _write_yaml(baseline_config_path, baseline_raw)
    _write_yaml(controlled_config_path, controlled_raw)

    traffic = load_traffic_config(baseline_config_path, root)
    if route_path.exists():
        route_path.unlink()
    generate_routes(traffic)
    initial_route_sha = _sha256(route_path)
    initial_generation_sha = _sha256(generation_path)

    _run_native(root, baseline_config_path)
    native_route_sha = _sha256(route_path)
    native_generation_sha = _sha256(generation_path)
    runtime = (
        runtime_factory(controlled_dir / "runtime", penetration, int(seed))
        if runtime_factory is not None
        else None
    )
    controlled_supervisor = TrainingSupervisor(
        controlled_dir / "supervision",
        SupervisorConfig(
            deadlock_speed_threshold=0.1,
            deadlock_consecutive_steps=120,
            reservation_slot_denial_consecutive_steps=120,
            # A saturated unsignalized pair must run to the registered horizon.
            # Vehicle-specific avoidable starvation is still supervised by the
            # continuously-clear-gap contract after each control decision.
            enforce_absolute_icv_wait_gate=False,
            # The exact native pair owns attribution for surrogate and braking
            # events. Run the full horizon so a rare warning does not censor
            # completion; paired trajectory-emergency and critical-encounter
            # noninferiority are checked below. Collisions/teleports remain
            # hard failures in the episode runner and paired contract.
            enforce_absolute_sumo_emergency_braking_gate=False,
            enforce_absolute_icv_surrogate_gate=False,
        ),
    )
    if controller_factory_provider is not None:
        controller_factory = controller_factory_provider(
            controlled_dir / "runtime",
            penetration,
            int(seed),
            controlled_config_path,
        )
        controlled_summary = RuleEpisodeRunner(root).run(
            controlled_config_path,
            controller_factory=controller_factory,
            supervisor=controlled_supervisor,
            reuse_existing_route=True,
        )
        controlled_policy_audit = dict(controlled_summary.get("v39_policy_audit", {}))
    elif joint_provider_factory is not None:
        from src.control.joint_coordination_controller import (
            JointCoordinationController,
        )

        joint_provider = joint_provider_factory(
            controlled_dir / "runtime",
            penetration,
            int(seed),
            controlled_config_path,
        )

        def controller_factory(**kwargs: Any) -> Any:
            return JointCoordinationController(
                **kwargs, joint_intent_provider=joint_provider
            )

        controlled_summary = RuleEpisodeRunner(root).run(
            controlled_config_path,
            controller_factory=controller_factory,
            supervisor=controlled_supervisor,
            reuse_existing_route=True,
        )
        controlled_policy_audit = (
            dict(joint_provider.audit())
            if callable(getattr(joint_provider, "audit", None))
            else {}
        )
    else:
        controlled_summary = RuleEpisodeRunner(root).run(
            controlled_config_path,
            hierarchical_runtime=runtime,
            supervisor=controlled_supervisor,
            reuse_existing_route=True,
        )
        controlled_policy_audit = dict(runtime.audit())
    controlled_route_sha = _sha256(route_path)
    controlled_generation_sha = _sha256(generation_path)

    native_metrics = summarize_episode_outputs(baseline_dir, raw_config=baseline_raw)
    controlled_metrics = summarize_episode_outputs(
        controlled_dir, raw_config=controlled_raw
    )
    comparison = compare_paired_outputs(
        native_dir=baseline_dir,
        controlled_dir=controlled_dir,
        native_metrics=native_metrics,
        controlled_metrics=controlled_metrics,
    )
    route_identity = bool(
        len({initial_route_sha, native_route_sha, controlled_route_sha}) == 1
        and len(
            {
                initial_generation_sha,
                native_generation_sha,
                controlled_generation_sha,
            }
        )
        == 1
    )
    comparison["route_identity"] = {
        "passed": route_identity,
        "route_sha256": controlled_route_sha,
        "generation_summary_sha256": controlled_generation_sha,
    }
    comparison["pair_contract"] = {
        "seed": int(seed),
        "target_icv_penetration": penetration,
        "target_vehicles_per_hour": float(base["target_vehicles_per_hour"]),
        "weibull_shape": float(base["weibull_shape"]),
        "penetration_assignment": str(
            base.get("traffic", {}).get("penetration_assignment")
        ),
        "same_route_file": True,
        "only_control_condition_differs": _demand_contract(baseline_raw)
        == _demand_contract(controlled_raw),
    }
    comparison["controlled_runtime_audit"] = controlled_policy_audit
    comparison["controlled_episode_summary"] = str(
        controlled_dir / "episode_summary.json"
    )
    comparison["native_episode_summary"] = str(baseline_dir / "episode_summary.json")
    comparison["eligible_for_aggregate"] = bool(
        route_identity
        and comparison["pair_contract"]["only_control_condition_differs"]
        and comparison["vehicle_manifest_identity"]["passed"]
        and not bool(controlled_summary.get("training_terminated_early", False))
    )
    comparison["no_regression_passed"] = bool(
        comparison["eligible_for_aggregate"]
        and all(comparison["supervision_gates"].values())
    )
    paired_failure = controlled_supervisor.observe_paired_evaluation(
        step=int(controlled_summary.get("simulation_steps", 0)),
        comparison=comparison,
        snapshot={
            "seed": int(seed),
            "icv_penetration": penetration,
            "native_output_dir": str(baseline_dir),
            "controlled_output_dir": str(controlled_dir),
        },
    )
    comparison["paired_supervision_passed"] = paired_failure is None
    comparison["paired_supervision_failure_code"] = (
        paired_failure.code if paired_failure is not None else None
    )
    write_json(pair_dir / "paired_comparison.json", comparison)
    return comparison


def summarize_episode_outputs(
    output_dir: Path, *, raw_config: Mapping[str, Any]
) -> dict[str, Any]:
    output = Path(output_dir)
    warmup = float(raw_config["warmup_seconds"])
    measurement_end = warmup + float(raw_config["simulation_seconds"])
    vehicles = _read_csv(output / "vehicle_summary.csv")
    trajectories = _read_csv(output / "vehicle_trajectory.csv")
    global_rows = _read_csv(output / "global_state.csv")
    cohort = [
        row
        for row in vehicles
        if warmup <= _number(row.get("scheduled_depart")) < measurement_end
    ]
    vehicle_types = {
        str(row["vehicle_id"]): str(row["vehicle_type"]) for row in vehicles
    }
    summary = _read_json(output / "episode_summary.json")
    vehicle_lengths = {
        vehicle_id: float(
            raw_config.get("vehicle_types", {}).get(vehicle_type, {}).get("length", 5.0)
        )
        for vehicle_id, vehicle_type in vehicle_types.items()
    }
    vehicle_widths = {
        vehicle_id: float(
            raw_config.get("vehicle_types", {}).get(vehicle_type, {}).get("width", 1.8)
        )
        for vehicle_id, vehicle_type in vehicle_types.items()
    }
    project_root = Path(__file__).resolve().parents[2]
    configured = surrogate_safety_thresholds(raw_config)
    expected_thresholds = {
        "critical_ttc_seconds": configured.get("TTC", 1.5),
        "critical_pet_seconds": configured.get("PET", 1.0),
        "critical_drac_mps2": configured.get("DRAC", 3.0),
    }
    expected_time_window = {"begin": warmup, "end": measurement_end}
    stored_safety = summary.get("surrogate_safety")
    if (
        isinstance(stored_safety, Mapping)
        and stored_safety.get("schema_version")
        and _safety_contract_matches(
            stored_safety,
            thresholds=expected_thresholds,
            time_window=expected_time_window,
        )
    ):
        # The episode runner owns the configured thresholds and the exact ICV
        # control-effect timestamps. Recomputing here without those timestamps
        # silently turns attributable events into "unknown" events.
        safety = dict(stored_safety)
    else:
        control_path = output / "control_modes.csv"
        control_rows = _read_csv(control_path) if control_path.is_file() else []
        control_start_times = (
            _paired_icv_control_start_times(control_rows)
            if control_path.is_file()
            else None
        )
        safety = summarize_geometry_validated_ssm(
            output / "ssm.xml",
            trajectory_path=output / "vehicle_trajectory.csv",
            movement_map_path=project_root / str(raw_config["paths"]["movement_map"]),
            conflict_matrix_path=project_root
            / "data/metadata/junction_82_conflict_matrix.json",
            net_path=project_root / str(raw_config["paths"]["net_file"]),
            vehicle_types=vehicle_types,
            vehicle_lengths=vehicle_lengths,
            vehicle_widths=vehicle_widths,
            critical_ttc_seconds=expected_thresholds["critical_ttc_seconds"],
            critical_pet_seconds=expected_thresholds["critical_pet_seconds"],
            critical_drac_mps2=expected_thresholds["critical_drac_mps2"],
            begin_time=warmup,
            end_time=measurement_end,
            icv_control_start_times=control_start_times,
            control_effect_delay_seconds=float(raw_config["simulation_step"]),
            icv_control_mapping_complete=control_path.is_file(),
        )
    queues = _queue_metrics(global_rows, warmup, measurement_end)
    dynamics = _dynamics_metrics(trajectories, warmup, measurement_end)
    braking = _emergency_braking_metrics(output, vehicle_types, warmup, measurement_end)
    arrivals_in_window = sum(
        warmup <= _number(row.get("arrival"), default=-math.inf) < measurement_end
        for row in vehicles
    )
    measurement_hours = float(raw_config["simulation_seconds"]) / 3600.0
    return {
        "vehicle_count": len(vehicles),
        "measurement_cohort_count": len(cohort),
        "target_icv_penetration": float(raw_config["icv_penetration"]),
        "actual_icv_penetration": float(summary.get("actual_icv_penetration", 0.0)),
        "completion_rate": _mean(
            float(_boolean(row.get("completed"))) for row in cohort
        ),
        "measurement_arrival_throughput_vph": (
            arrivals_in_window / measurement_hours if measurement_hours else 0.0
        ),
        "cohort_completion_vph": (
            sum(_boolean(row.get("completed")) for row in cohort) / measurement_hours
            if measurement_hours
            else 0.0
        ),
        "all": _vehicle_group_metrics(cohort),
        "icv": _vehicle_group_metrics(
            row for row in cohort if row.get("vehicle_type") == "ICV"
        ),
        "hdv": _vehicle_group_metrics(
            row for row in cohort if row.get("vehicle_type") == "HDV"
        ),
        "queue": queues,
        "dynamics": dynamics,
        "surrogate_safety": safety,
        "emergency_braking": braking,
        "collision_count": int(summary.get("collision_count", 0)),
        "teleport_count": int(summary.get("teleport_count", 0)),
        "stuck_count": int(summary.get("stuck_count", 0)),
    }


def _safety_contract_matches(
    safety: Mapping[str, Any],
    *,
    thresholds: Mapping[str, float],
    time_window: Mapping[str, float],
) -> bool:
    stored_thresholds = safety.get("thresholds")
    stored_window = safety.get("time_window")
    if not isinstance(stored_thresholds, Mapping) or not isinstance(
        stored_window, Mapping
    ):
        return False
    return all(
        math.isclose(
            _number(stored_thresholds.get(key), default=math.nan),
            float(value),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        for key, value in thresholds.items()
    ) and all(
        math.isclose(
            _number(stored_window.get(key), default=math.nan),
            float(value),
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        for key, value in time_window.items()
    )


def _paired_icv_control_start_times(
    control_rows: Iterable[Mapping[str, Any]],
) -> dict[str, float]:
    starts: dict[str, float] = {}
    for row in control_rows:
        if not issued_icv_control(row):
            continue
        vehicle_id = str(row.get("vehicle_id", ""))
        if not vehicle_id:
            continue
        simulation_time = _number(row.get("simulation_time"), default=math.inf)
        if not math.isfinite(simulation_time):
            continue
        starts[vehicle_id] = min(
            simulation_time, starts.get(vehicle_id, simulation_time)
        )
    return starts


def compare_paired_outputs(
    *,
    native_dir: Path,
    controlled_dir: Path,
    native_metrics: Mapping[str, Any],
    controlled_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    native_rows = _measurement_rows(native_dir)
    controlled_rows = _measurement_rows(controlled_dir)
    native_manifest = _vehicle_manifest(native_rows.values())
    controlled_manifest = _vehicle_manifest(controlled_rows.values())
    common_ids = sorted(set(native_rows) & set(controlled_rows))
    paired_rows: list[dict[str, Any]] = []
    for vehicle_id in common_ids:
        native = native_rows[vehicle_id]
        controlled = controlled_rows[vehicle_id]
        paired_rows.append(
            {
                "vehicle_id": vehicle_id,
                "vehicle_type": native["vehicle_type"],
                "movement_id": native["movement_id"],
                "native_waiting_time": _number(native.get("waiting_time")),
                "controlled_waiting_time": _number(controlled.get("waiting_time")),
                "waiting_time_delta": _number(controlled.get("waiting_time"))
                - _number(native.get("waiting_time")),
                "native_time_loss": _number(native.get("time_loss")),
                "controlled_time_loss": _number(controlled.get("time_loss")),
                "time_loss_delta": _number(controlled.get("time_loss"))
                - _number(native.get("time_loss")),
                "native_duration": _number(native.get("duration")),
                "controlled_duration": _number(controlled.get("duration")),
                "duration_delta": _number(controlled.get("duration"))
                - _number(native.get("duration")),
            }
        )
    all_delta = _paired_group_delta(paired_rows)
    icv_delta = _paired_group_delta(
        row for row in paired_rows if row["vehicle_type"] == "ICV"
    )
    hdv_delta = _paired_group_delta(
        row for row in paired_rows if row["vehicle_type"] == "HDV"
    )
    native_safety = native_metrics["surrogate_safety"]
    controlled_safety = controlled_metrics["surrogate_safety"]
    counterfactual_attribution = _paired_counterfactual_safety_attribution(
        native_dir=Path(native_dir),
        controlled_dir=Path(controlled_dir),
        native_safety=native_safety,
        controlled_safety=controlled_safety,
    )
    if isinstance(controlled_safety, dict):
        controlled_safety["paired_counterfactual_attribution"] = (
            counterfactual_attribution
        )
        controlled_safety["paired_counterfactual_attribution_available"] = True
        controlled_safety[
            "paired_counterfactually_attributable_critical_encounter_count"
        ] = counterfactual_attribution["attributable_controlled_count"]
    native_control_relevant_critical = _paired_safety_critical_count(native_metrics)
    controlled_control_relevant_critical = _paired_safety_critical_count(
        controlled_metrics
    )
    controlled_overlap_count = _control_relevant_overlap_count(controlled_metrics)
    base_gates = {
        "collision_noninferiority": int(controlled_metrics["collision_count"])
        <= int(native_metrics["collision_count"]),
        "teleport_noninferiority": int(controlled_metrics["teleport_count"])
        <= int(native_metrics["teleport_count"]),
        "critical_conflict_noninferiority": int(controlled_control_relevant_critical)
        <= int(native_control_relevant_critical),
        "control_relevant_overlap_free": controlled_overlap_count == 0,
        "emergency_braking_noninferiority": int(
            controlled_metrics["emergency_braking"]["event_count"]
        )
        <= int(native_metrics["emergency_braking"]["event_count"]),
        "trajectory_emergency_deceleration_noninferiority": int(
            controlled_metrics["dynamics"]["emergency_deceleration_event_count"]
        )
        <= int(native_metrics["dynamics"]["emergency_deceleration_event_count"]),
        "completion_noninferiority": float(controlled_metrics["completion_rate"])
        + 1.0e-9
        >= float(native_metrics["completion_rate"]),
        "hdv_externality_limit": float(hdv_delta["mean_waiting_time_delta_seconds"])
        <= 1.0,
    }
    aggregate_efficiency_noninferior = bool(
        float(icv_delta["mean_waiting_time_delta_seconds"]) <= 0.0
        and float(icv_delta["mean_time_loss_delta_seconds"]) <= 0.2
        and base_gates["completion_noninferiority"]
        and base_gates["hdv_externality_limit"]
    )
    safety_noninferior = bool(
        all(
            base_gates[key]
            for key in (
                "collision_noninferiority",
                "teleport_noninferiority",
                "critical_conflict_noninferiority",
                "control_relevant_overlap_free",
                "emergency_braking_noninferiority",
                "trajectory_emergency_deceleration_noninferiority",
            )
        )
    )
    strict_safety_improvement = bool(
        controlled_control_relevant_critical < native_control_relevant_critical
        or int(controlled_metrics["emergency_braking"]["event_count"])
        < int(native_metrics["emergency_braking"]["event_count"])
        or int(controlled_metrics["dynamics"]["emergency_deceleration_event_count"])
        < int(native_metrics["dynamics"]["emergency_deceleration_event_count"])
    )
    raw_justifications = _hard_shield_regression_evidence(
        Path(controlled_dir),
        candidate_vehicle_ids={
            str(row["vehicle_id"])
            for row in paired_rows
            if row["vehicle_type"] == "ICV"
            and (
                float(row["waiting_time_delta"]) > 0.0
                or float(row["time_loss_delta"]) > 0.0
            )
        },
    )
    justification_eligible = bool(
        safety_noninferior
        and strict_safety_improvement
        and aggregate_efficiency_noninferior
    )
    justified_vehicle_ids = (
        frozenset(raw_justifications) if justification_eligible else frozenset()
    )
    for row in paired_rows:
        vehicle_id = str(row["vehicle_id"])
        row["safety_justified_regression"] = vehicle_id in justified_vehicle_ids
        row["safety_justification_reason"] = (
            str(raw_justifications[vehicle_id]["reason"])
            if vehicle_id in justified_vehicle_ids
            else ""
        )
    _write_csv(Path(controlled_dir).parent / "paired_vehicle_deltas.csv", paired_rows)
    unjustified_icv_delta = _paired_group_delta(
        row
        for row in paired_rows
        if row["vehicle_type"] == "ICV"
        and str(row["vehicle_id"]) not in justified_vehicle_ids
    )
    gates = {
        **base_gates,
        "icv_mean_wait_noninferiority": float(
            icv_delta["mean_waiting_time_delta_seconds"]
        )
        <= 0.0,
        "icv_tail_wait_noninferiority": float(
            unjustified_icv_delta["p95_waiting_time_delta_seconds"]
        )
        <= 1.0,
        "icv_individual_regression_limit": float(
            unjustified_icv_delta["maximum_waiting_time_regression_seconds"]
        )
        <= PAIRED_INDIVIDUAL_LIMIT_S,
        "icv_mean_time_loss_noninferiority": float(
            icv_delta["mean_time_loss_delta_seconds"]
        )
        <= 0.2,
        "icv_tail_time_loss_noninferiority": float(
            unjustified_icv_delta["p95_time_loss_delta_seconds"]
        )
        <= 1.0,
        "icv_individual_time_loss_regression_limit": float(
            unjustified_icv_delta["maximum_time_loss_regression_seconds"]
        )
        <= PAIRED_INDIVIDUAL_LIMIT_S,
    }
    return {
        "schema_version": "paired_penetration_comparison_v1",
        "native": dict(native_metrics),
        "controlled": dict(controlled_metrics),
        "vehicle_manifest_identity": {
            "passed": native_manifest == controlled_manifest,
            "native_sha256": native_manifest,
            "controlled_sha256": controlled_manifest,
            "paired_vehicle_count": len(paired_rows),
        },
        "paired_delta": {
            "all": all_delta,
            "icv": icv_delta,
            "icv_unjustified": unjustified_icv_delta,
            "hdv": hdv_delta,
        },
        "safety_justified_regressions": {
            "schema_version": "paired_hard_shield_justification_v1",
            "eligible": justification_eligible,
            "preconditions": {
                "safety_noninferior": safety_noninferior,
                "strict_safety_improvement": strict_safety_improvement,
                "aggregate_efficiency_noninferior": aggregate_efficiency_noninferior,
            },
            "vehicle_ids": sorted(justified_vehicle_ids),
            "records": [
                raw_justifications[vehicle_id]
                for vehicle_id in sorted(raw_justifications)
            ],
        },
        "safety_delta": {
            "critical_encounter_count": int(
                controlled_safety["critical_encounter_count"]
            )
            - int(native_safety["critical_encounter_count"]),
            "control_relevant_critical_encounter_count": (
                controlled_control_relevant_critical - native_control_relevant_critical
            ),
            "raw_control_relevant_critical_encounter_count": int(
                counterfactual_attribution["raw_controlled_count"]
            ),
            "counterfactually_unchanged_added_critical_encounter_count": int(
                counterfactual_attribution["counterfactually_unchanged_added_count"]
            ),
            "controlled_control_relevant_overlap_count": (controlled_overlap_count),
            "icv_involved_critical_encounter_count": int(
                controlled_safety["icv_involved_critical_encounter_count"]
            )
            - int(native_safety["icv_involved_critical_encounter_count"]),
            "emergency_braking_count": int(
                controlled_metrics["emergency_braking"]["event_count"]
            )
            - int(native_metrics["emergency_braking"]["event_count"]),
            "trajectory_emergency_deceleration_count": int(
                controlled_metrics["dynamics"]["emergency_deceleration_event_count"]
            )
            - int(native_metrics["dynamics"]["emergency_deceleration_event_count"]),
        },
        "efficiency_delta": {
            "measurement_arrival_throughput_vph": float(
                controlled_metrics["measurement_arrival_throughput_vph"]
            )
            - float(native_metrics["measurement_arrival_throughput_vph"]),
            "cohort_completion_vph": float(controlled_metrics["cohort_completion_vph"])
            - float(native_metrics["cohort_completion_vph"]),
            "mean_queue_vehicles": float(
                controlled_metrics["queue"]["mean_total_queue_vehicles"]
            )
            - float(native_metrics["queue"]["mean_total_queue_vehicles"]),
        },
        "supervision_gates": gates,
    }


def aggregate_paired_matrix(
    comparisons: Iterable[Mapping[str, Any]], *, bootstrap_samples: int = 5000
) -> dict[str, Any]:
    """Aggregate seed-level paired effects without treating vehicles as replicates."""

    rows = list(comparisons)
    grouped: dict[float, list[Mapping[str, Any]]] = {}
    for row in rows:
        penetration = float(row["pair_contract"]["target_icv_penetration"])
        grouped.setdefault(penetration, []).append(row)
    penetration_rows: list[dict[str, Any]] = []
    for penetration, group in sorted(grouped.items()):
        eligible_group = [
            item for item in group if bool(item.get("eligible_for_aggregate"))
        ]
        wait_improvements = [
            -float(item["paired_delta"]["icv"]["mean_waiting_time_delta_seconds"])
            for item in eligible_group
        ]
        time_loss_improvements = [
            -float(item["paired_delta"]["icv"]["mean_time_loss_delta_seconds"])
            for item in eligible_group
        ]
        all_wait_improvements = [
            -float(
                item["paired_delta"]
                .get("all", item["paired_delta"]["icv"])
                ["mean_waiting_time_delta_seconds"]
            )
            for item in eligible_group
        ]
        all_time_loss_improvements = [
            -float(
                item["paired_delta"]
                .get("all", item["paired_delta"]["icv"])
                ["mean_time_loss_delta_seconds"]
            )
            for item in eligible_group
        ]
        hdv_wait_regressions = [
            float(
                item["paired_delta"]
                .get("hdv", {})
                .get("mean_waiting_time_delta_seconds", 0.0)
            )
            for item in eligible_group
        ]
        completion_rate_deltas = [
            float(item["controlled"].get("completion_rate", 0.0))
            - float(item["native"].get("completion_rate", 0.0))
            for item in eligible_group
        ]
        completion_rate_ratios = [
            _completion_ratio(
                controlled=float(item["controlled"].get("completion_rate", 0.0)),
                native=float(item["native"].get("completion_rate", 0.0)),
            )
            for item in eligible_group
        ]
        measurement_throughput_deltas = [
            float(item["efficiency_delta"]["measurement_arrival_throughput_vph"])
            for item in eligible_group
        ]
        cohort_throughput_deltas = [
            float(
                item["efficiency_delta"].get(
                    "cohort_completion_vph",
                    item["efficiency_delta"].get(
                        "measurement_arrival_throughput_vph", 0.0
                    ),
                )
            )
            for item in eligible_group
        ]
        maximum_icv_wait_regression = max((
            float(
                item["paired_delta"]["icv"].get(
                    "maximum_waiting_time_regression_seconds", 0.0
                )
            )
            for item in eligible_group
        ), default=0.0)
        maximum_icv_time_loss_regression = max((
            float(
                item["paired_delta"]["icv"].get(
                    "maximum_time_loss_regression_seconds", 0.0
                )
            )
            for item in eligible_group
        ), default=0.0)
        maximum_unjustified_icv_wait_regression = max((
            float(
                item["paired_delta"]
                .get("icv_unjustified", item["paired_delta"]["icv"])
                .get("maximum_waiting_time_regression_seconds", 0.0)
            )
            for item in eligible_group
        ), default=0.0)
        maximum_unjustified_icv_time_loss_regression = max((
            float(
                item["paired_delta"]
                .get("icv_unjustified", item["paired_delta"]["icv"])
                .get("maximum_time_loss_regression_seconds", 0.0)
            )
            for item in eligible_group
        ), default=0.0)
        wait_ci = _bootstrap_mean_interval(
            wait_improvements,
            samples=bootstrap_samples,
            seed=20260812 + int(round(penetration * 1000)),
        )
        time_loss_ci = _bootstrap_mean_interval(
            time_loss_improvements,
            samples=bootstrap_samples,
            seed=20260813 + int(round(penetration * 1000)),
        )
        native_critical = sum(
            _paired_safety_critical_count(item["native"]) for item in eligible_group
        )
        controlled_critical = sum(
            _paired_safety_critical_count(item["controlled"])
            for item in eligible_group
        )
        native_all_vehicle_emergency_deceleration = sum(
            int(
                item["native"]
                .get("dynamics", {})
                .get("emergency_deceleration_event_count", 0)
            )
            for item in eligible_group
        )
        controlled_all_vehicle_emergency_deceleration = sum(
            int(
                item["controlled"]
                .get("dynamics", {})
                .get("emergency_deceleration_event_count", 0)
            )
            for item in eligible_group
        )
        native_emergency_deceleration = sum(
            int(
                item["native"]
                .get("dynamics", {})
                .get(
                    "icv_emergency_deceleration_event_count",
                    item["native"]
                    .get("dynamics", {})
                    .get("emergency_deceleration_event_count", 0),
                )
            )
            for item in eligible_group
        )
        controlled_emergency_deceleration = sum(
            int(
                item["controlled"]
                .get("dynamics", {})
                .get(
                    "icv_emergency_deceleration_event_count",
                    item["controlled"]
                    .get("dynamics", {})
                    .get("emergency_deceleration_event_count", 0),
                )
            )
            for item in eligible_group
        )
        penetration_rows.append(
            {
                "penetration": penetration,
                "episode_count": len(group),
                "eligible_episode_count": len(eligible_group),
                "excluded_episode_count": len(group) - len(eligible_group),
                "aggregate_metrics_available": bool(eligible_group),
                "no_regression_episode_count": sum(
                    bool(item.get("no_regression_passed")) for item in group
                ),
                "mean_icv_wait_improvement_seconds": _mean(wait_improvements),
                "maximum_icv_wait_regression_seconds": (maximum_icv_wait_regression),
                "maximum_unjustified_icv_wait_regression_seconds": (
                    maximum_unjustified_icv_wait_regression
                ),
                "icv_wait_improvement_95ci": wait_ci,
                "mean_icv_time_loss_improvement_seconds": _mean(time_loss_improvements),
                "maximum_icv_time_loss_regression_seconds": (
                    maximum_icv_time_loss_regression
                ),
                "maximum_unjustified_icv_time_loss_regression_seconds": (
                    maximum_unjustified_icv_time_loss_regression
                ),
                "icv_time_loss_improvement_95ci": time_loss_ci,
                "mean_all_vehicle_wait_improvement_seconds": _mean(
                    all_wait_improvements
                ),
                "mean_all_vehicle_time_loss_improvement_seconds": _mean(
                    all_time_loss_improvements
                ),
                "mean_hdv_wait_regression_seconds": _mean(hdv_wait_regressions),
                "mean_completion_rate_delta": _mean(completion_rate_deltas),
                "minimum_completion_rate_ratio": min(
                    completion_rate_ratios, default=0.0
                ),
                # Exact-route paired control is evaluated on the same departure
                # cohort. A finite measurement-window arrival count is retained
                # below as censoring-sensitive audit evidence, while acceptance
                # uses completion of that identical cohort. Waiting and time
                # loss remain the nontrivial efficiency gates.
                "mean_throughput_delta_vph": _mean(cohort_throughput_deltas),
                "mean_cohort_completion_delta_vph": _mean(
                    cohort_throughput_deltas
                ),
                "mean_measurement_arrival_throughput_delta_vph": _mean(
                    measurement_throughput_deltas
                ),
                "native_critical_encounter_count": native_critical,
                "controlled_critical_encounter_count": controlled_critical,
                "native_emergency_deceleration_count": (native_emergency_deceleration),
                "controlled_emergency_deceleration_count": (
                    controlled_emergency_deceleration
                ),
                "native_all_vehicle_emergency_deceleration_count": (
                    native_all_vehicle_emergency_deceleration
                ),
                "controlled_all_vehicle_emergency_deceleration_count": (
                    controlled_all_vehicle_emergency_deceleration
                ),
                "critical_encounter_reduction_fraction": (
                    (native_critical - controlled_critical) / native_critical
                    if native_critical
                    else None
                ),
                "safety_noninferior": bool(eligible_group)
                and controlled_critical <= native_critical
                and controlled_emergency_deceleration <= native_emergency_deceleration
                and controlled_all_vehicle_emergency_deceleration
                <= native_all_vehicle_emergency_deceleration
                and all(
                    int(item["controlled"]["collision_count"])
                    <= int(item["native"]["collision_count"])
                    for item in eligible_group
                ),
                "efficiency_improvement_significant": bool(eligible_group)
                and wait_ci[0] > 0.0
                and time_loss_ci[0] > 0.0,
            }
        )
    improvements = [
        float(row["mean_icv_wait_improvement_seconds"]) for row in penetration_rows
    ]
    penetrations = [float(row["penetration"]) for row in penetration_rows]
    slope = _linear_slope(penetrations, improvements)
    monotonic_violations = sum(
        right + 1.0e-9 < left for left, right in zip(improvements, improvements[1:])
    )
    return {
        "schema_version": "fixed_penetration_paired_matrix_v2_cohort_throughput",
        "penetrations": penetration_rows,
        "episode_count": len(rows),
        "all_pairs_eligible": all(
            bool(item.get("eligible_for_aggregate")) for item in rows
        ),
        "all_pairs_no_regression": all(
            bool(item.get("no_regression_passed")) for item in rows
        ),
        "all_pairs_completion_noninferior": all(
            bool(
                item.get("supervision_gates", {}).get(
                    "completion_noninferiority", False
                )
            )
            for item in rows
        ),
        "all_pairs_hdv_externality_within_limit": all(
            bool(item.get("supervision_gates", {}).get("hdv_externality_limit", False))
            for item in rows
        ),
        "all_penetrations_safety_noninferior": all(
            bool(item["safety_noninferior"]) for item in penetration_rows
        ),
        "all_penetrations_efficiency_significant": all(
            bool(item["efficiency_improvement_significant"])
            for item in penetration_rows
        ),
        "penetration_advantage_trend": {
            "linear_slope_seconds_per_fraction": slope,
            "positive_slope": slope > 0.0,
            "monotonic_violation_count": monotonic_violations,
            "strictly_nondecreasing": monotonic_violations == 0,
        },
        "formal_acceptance_passed": bool(
            rows
            and all(bool(item.get("eligible_for_aggregate")) for item in rows)
            and all(bool(item.get("no_regression_passed")) for item in rows)
            and all(bool(item["safety_noninferior"]) for item in penetration_rows)
            and all(
                bool(item["efficiency_improvement_significant"])
                for item in penetration_rows
            )
            and slope > 0.0
        ),
    }


def _run_native(project_root: Path, config_path: Path) -> None:
    env = SumoEnv(project_root)
    try:
        env.reset(config_path)
        while not env.done:
            env.step()
    finally:
        env.close()


def _paired_config(
    base: Mapping[str, Any],
    *,
    seed: int,
    route_path: Path,
    generation_path: Path,
    output_path: Path,
    run_type: str,
    episode_seconds: float | None,
) -> dict[str, Any]:
    raw = deepcopy(dict(base))
    raw["seed"] = int(seed)
    raw["route_generation"] = dict(raw.get("route_generation", {}))
    # A pair owns one frozen demand realization keyed by its audit seed. This
    # deliberately overrides online episode diversification in the base config.
    raw["route_generation"]["random_seed"] = int(seed)
    raw["run_type"] = run_type
    if episode_seconds is not None:
        if episode_seconds <= 0.0:
            raise ValueError("episode_seconds must be positive")
        warmup = min(10.0, episode_seconds * 0.15)
        cooldown = min(15.0, episode_seconds * 0.25)
        raw["warmup_seconds"] = warmup
        raw["simulation_seconds"] = max(
            float(raw["simulation_step"]), episode_seconds - warmup - cooldown
        )
        raw["cooldown_seconds"] = cooldown
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(route_path),
            "generation_summary": str(generation_path),
            "output_dir": str(output_path),
        }
    )
    return raw


def _demand_contract(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(raw.get(key))
        for key in (
            "junction_id",
            "simulation_step",
            "warmup_seconds",
            "simulation_seconds",
            "cooldown_seconds",
            "traffic_level",
            "target_vehicles_per_hour",
            "weibull_shape",
            "icv_penetration",
            "seed",
            "traffic",
            "route_generation",
            "movement_probabilities",
            "vehicle_types",
            "surrogate_safety",
        )
    }


def _measurement_rows(output_dir: Path) -> dict[str, dict[str, str]]:
    config = yaml.safe_load(
        (
            Path(output_dir).parent
            / (
                "native_baseline_config.yaml"
                if Path(output_dir).name == "native_baseline"
                else "controlled_config.yaml"
            )
        ).read_text(encoding="utf-8")
    )
    begin = float(config["warmup_seconds"])
    end = begin + float(config["simulation_seconds"])
    return {
        str(row["vehicle_id"]): row
        for row in _read_csv(Path(output_dir) / "vehicle_summary.csv")
        if begin <= _number(row.get("scheduled_depart")) < end
    }


def _vehicle_group_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    waits = [_number(row.get("waiting_time")) for row in rows]
    losses = [_number(row.get("time_loss")) for row in rows]
    durations = [_number(row.get("duration")) for row in rows]
    return {
        "count": len(rows),
        "mean_waiting_time_seconds": _mean(waits),
        "p95_waiting_time_seconds": _quantile(waits, 0.95),
        "maximum_waiting_time_seconds": max(waits, default=0.0),
        "mean_time_loss_seconds": _mean(losses),
        "p95_time_loss_seconds": _quantile(losses, 0.95),
        "mean_duration_seconds": _mean(durations),
        "p95_duration_seconds": _quantile(durations, 0.95),
    }


def _paired_group_delta(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    waiting = [float(row["waiting_time_delta"]) for row in rows]
    loss = [float(row["time_loss_delta"]) for row in rows]
    duration = [float(row["duration_delta"]) for row in rows]
    return {
        "count": len(rows),
        "mean_waiting_time_delta_seconds": _mean(waiting),
        "p95_waiting_time_delta_seconds": _quantile(waiting, 0.95),
        "maximum_waiting_time_regression_seconds": max(waiting, default=0.0),
        "vehicles_regressed_over_1s": sum(value > 1.0 for value in waiting),
        "vehicles_regressed_over_5s": sum(value > 5.0 for value in waiting),
        "mean_time_loss_delta_seconds": _mean(loss),
        "p95_time_loss_delta_seconds": _quantile(loss, 0.95),
        "maximum_time_loss_regression_seconds": max(loss, default=0.0),
        "mean_duration_delta_seconds": _mean(duration),
    }


def _hard_shield_regression_evidence(
    controlled_dir: Path,
    *,
    candidate_vehicle_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Return fail-closed evidence for repeated, measured hard-shield stops."""

    path = Path(controlled_dir) / "safety_decisions.csv"
    if not candidate_vehicle_ids or not path.is_file():
        return {}
    config_path = Path(controlled_dir).parent / "controlled_config.yaml"
    if not config_path.is_file():
        return {}
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, Mapping):
        return {}
    begin = _number(raw_config.get("warmup_seconds"), default=math.nan)
    duration = _number(raw_config.get("simulation_seconds"), default=math.nan)
    if not math.isfinite(begin) or not math.isfinite(duration) or duration <= 0.0:
        return {}
    end = begin + duration
    by_vehicle: dict[str, list[dict[str, Any]]] = {}
    for row in _read_csv(path):
        vehicle_id = str(row.get("vehicle_id", ""))
        if vehicle_id not in candidate_vehicle_ids:
            continue
        simulation_time = _number(row.get("simulation_time"), default=math.nan)
        reason = str(row.get("decision_trace", ""))
        ttc = _number(row.get("ttc"), default=math.nan)
        ttc_floor = _number(row.get("ttc_floor_seconds"), default=math.nan)
        hdv_ids = _json_string_list(row.get("hdv_conflict_vehicle_ids"))
        if not (
            begin <= simulation_time < end
            and reason in _SAFETY_JUSTIFIED_REGRESSION_REASONS
            and not _boolean(row.get("allowed"))
            and str(row.get("override_action", "")) == "STOP"
            and _boolean(row.get("exact_junction_foes_available"))
            and hdv_ids
            and math.isfinite(ttc)
            and math.isfinite(ttc_floor)
            and ttc_floor > 0.0
            and 0.0 <= ttc < ttc_floor
        ):
            continue
        by_vehicle.setdefault(vehicle_id, []).append(
            {
                "simulation_time": simulation_time,
                "reason": reason,
                "ttc_seconds": ttc,
                "ttc_floor_seconds": ttc_floor,
                "hdv_conflict_vehicle_ids": hdv_ids,
            }
        )
    evidence: dict[str, dict[str, Any]] = {}
    for vehicle_id, samples in by_vehicle.items():
        samples.sort(key=lambda item: float(item["simulation_time"]))
        if len(samples) < _SAFETY_JUSTIFICATION_MINIMUM_SAMPLES:
            continue
        common_hdv_ids = set(samples[0]["hdv_conflict_vehicle_ids"])
        for sample in samples[1:]:
            common_hdv_ids.intersection_update(sample["hdv_conflict_vehicle_ids"])
        if not common_hdv_ids:
            continue
        evidence[vehicle_id] = {
            "vehicle_id": vehicle_id,
            "reason": "repeated_measured_live_ttc_hard_shield",
            "sample_count": len(samples),
            "minimum_ttc_seconds": min(
                float(sample["ttc_seconds"]) for sample in samples
            ),
            "ttc_floor_seconds": min(
                float(sample["ttc_floor_seconds"]) for sample in samples
            ),
            "common_hdv_conflict_vehicle_ids": sorted(common_hdv_ids),
            "first_intervention_time": float(samples[0]["simulation_time"]),
            "last_intervention_time": float(samples[-1]["simulation_time"]),
        }
    return evidence


def _json_string_list(value: object) -> list[str]:
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []
    return sorted({str(item) for item in parsed if str(item)})


def _paired_safety_critical_count(metrics: Mapping[str, Any]) -> int:
    """Count critical events attributable to the controlled ICV cohort.

    Native SUMO traffic can produce HDV-only surrogate encounters that the
    roadside controller cannot affect.  When the episode runner provides the
    control-relevance attribution, use it; otherwise fall back to the
    ICV-involved count and finally the legacy all-vehicle count.
    """

    safety = metrics.get("surrogate_safety", {})
    if not isinstance(safety, Mapping):
        return 0
    if bool(safety.get("paired_counterfactual_attribution_available")):
        return int(
            safety.get(
                "paired_counterfactually_attributable_critical_encounter_count",
                0,
            )
        )
    if bool(safety.get("control_relevance_available")) and (
        "icv_involved_control_relevant_critical_encounter_count" in safety
    ):
        return int(
            safety.get("icv_involved_control_relevant_critical_encounter_count", 0)
        )
    if "icv_involved_critical_encounter_count" in safety:
        return int(safety.get("icv_involved_critical_encounter_count", 0))
    return int(safety.get("critical_encounter_count", 0))


def _paired_counterfactual_safety_attribution(
    *,
    native_dir: Path,
    controlled_dir: Path,
    native_safety: Mapping[str, Any],
    controlled_safety: Mapping[str, Any],
) -> dict[str, Any]:
    """Separate controller-caused critical encounters from paired noise.

    SUMO's stochastic HDV parameters can move a background vehicle slightly
    even with an identical route and seed.  A controlled critical encounter
    that is absent from the native critical set is therefore attributed to
    the policy only when an involved ICV trajectory changed before the
    critical measure.  Missing trajectory evidence remains attributable.
    """

    controlled_groups = _critical_event_groups(
        controlled_safety,
        require_control_relevant=True,
    )
    native_groups = _critical_event_groups(
        native_safety,
        require_control_relevant=False,
    )
    added_pairs = sorted(set(controlled_groups) - set(native_groups))
    involved_ids = {
        vehicle_id
        for pair in added_pairs
        for vehicle_id in controlled_groups[pair]["icv_ids"]
    }
    native_trajectories = _paired_trajectory_rows(
        Path(native_dir) / "vehicle_trajectory.csv",
        involved_ids,
    )
    controlled_trajectories = _paired_trajectory_rows(
        Path(controlled_dir) / "vehicle_trajectory.csv",
        involved_ids,
    )
    unchanged_count = 0
    records: list[dict[str, Any]] = []
    for pair in sorted(controlled_groups):
        group = controlled_groups[pair]
        if pair in native_groups:
            records.append(
                {
                    "vehicle_pair": list(pair),
                    "classification": "native_critical_pair_matched",
                }
            )
            continue
        unchanged = _critical_group_icv_trajectory_unchanged(
            group,
            native_trajectories=native_trajectories,
            controlled_trajectories=controlled_trajectories,
        )
        if unchanged:
            unchanged_count += 1
        records.append(
            {
                "vehicle_pair": list(pair),
                "classification": (
                    "counterfactually_unchanged"
                    if unchanged
                    else "control_trajectory_changed_or_unverifiable"
                ),
                "icv_ids": list(group["icv_ids"]),
                "measure_times": list(group["measure_times"]),
            }
        )
    raw_count = int(
        controlled_safety.get(
            "icv_involved_control_relevant_critical_encounter_count",
            0,
        )
    )
    return {
        "schema_version": "paired_icv_trajectory_attribution_v1",
        "raw_controlled_count": raw_count,
        "native_critical_count": int(
            native_safety.get(
                "icv_involved_critical_encounter_count",
                native_safety.get("critical_encounter_count", 0),
            )
        ),
        "matched_native_pair_count": len(set(controlled_groups) & set(native_groups)),
        "added_controlled_pair_count": len(added_pairs),
        "counterfactually_unchanged_added_count": unchanged_count,
        "attributable_controlled_count": max(0, raw_count - unchanged_count),
        "records": records,
    }


def _critical_event_groups(
    safety: Mapping[str, Any],
    *,
    require_control_relevant: bool,
) -> dict[tuple[str, str], dict[str, Any]]:
    raw_events = safety.get("critical_measure_control_relevance", ())
    if not isinstance(raw_events, Iterable) or isinstance(
        raw_events, (str, bytes, Mapping)
    ):
        return {}
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for event in raw_events:
        if not isinstance(event, Mapping):
            continue
        if require_control_relevant and str(event.get("classification", "")) != (
            "control_relevant"
        ):
            continue
        ego = str(event.get("ego_id", ""))
        foe = str(event.get("foe_id", ""))
        if not ego or not foe:
            continue
        pair = tuple(sorted((ego, foe)))
        group = groups.setdefault(
            pair,
            {
                "icv_ids": set(),
                "effect_times": {},
                "measure_times": [],
            },
        )
        group["icv_ids"].update(str(value) for value in event.get("icv_ids", ()))
        effect_times = event.get("icv_control_effect_times", {})
        if isinstance(effect_times, Mapping):
            for vehicle_id, value in effect_times.items():
                time = _number(value, default=math.nan)
                if math.isfinite(time):
                    previous = group["effect_times"].get(str(vehicle_id), time)
                    group["effect_times"][str(vehicle_id)] = min(previous, time)
        measure_time = _number(event.get("measure_time"), default=math.nan)
        if math.isfinite(measure_time):
            group["measure_times"].append(measure_time)
    for group in groups.values():
        group["icv_ids"] = tuple(sorted(group["icv_ids"]))
        group["measure_times"] = tuple(sorted(group["measure_times"]))
    return groups


def _paired_trajectory_rows(
    path: Path,
    vehicle_ids: set[str],
) -> dict[str, dict[float, Mapping[str, Any]]]:
    result: dict[str, dict[float, Mapping[str, Any]]] = {
        vehicle_id: {} for vehicle_id in vehicle_ids
    }
    if not vehicle_ids or not Path(path).is_file():
        return result
    for row in _read_csv(path):
        vehicle_id = str(row.get("vehicle_id", ""))
        if vehicle_id not in result:
            continue
        simulation_time = _number(row.get("simulation_time"), default=math.nan)
        if math.isfinite(simulation_time):
            result[vehicle_id][round(simulation_time, 6)] = row
    return result


def _critical_group_icv_trajectory_unchanged(
    group: Mapping[str, Any],
    *,
    native_trajectories: Mapping[str, Mapping[float, Mapping[str, Any]]],
    controlled_trajectories: Mapping[str, Mapping[float, Mapping[str, Any]]],
) -> bool:
    measure_times = tuple(float(value) for value in group.get("measure_times", ()))
    if not measure_times:
        return False
    end = max(measure_times)
    effect_times = group.get("effect_times", {})
    for vehicle_id in group.get("icv_ids", ()):
        start = _number(effect_times.get(vehicle_id), default=math.nan)
        if not math.isfinite(start) or start > end:
            return False
        native = native_trajectories.get(str(vehicle_id), {})
        controlled = controlled_trajectories.get(str(vehicle_id), {})
        native_times = {time for time in native if start <= time <= end + 1.0e-9}
        controlled_times = {
            time for time in controlled if start <= time <= end + 1.0e-9
        }
        if not native_times or native_times != controlled_times:
            return False
        for time in native_times:
            if not _trajectory_states_equal(native[time], controlled[time]):
                return False
    return bool(group.get("icv_ids"))


def _trajectory_states_equal(
    native: Mapping[str, Any], controlled: Mapping[str, Any]
) -> bool:
    for field in ("edge_id", "lane_id", "inside_target_junction"):
        if str(native.get(field, "")) != str(controlled.get(field, "")):
            return False
    for field, tolerance in _TRAJECTORY_NUMERIC_TOLERANCES.items():
        native_raw = native.get(field)
        controlled_raw = controlled.get(field)
        native_missing = native_raw is None or str(native_raw).strip() == ""
        controlled_missing = controlled_raw is None or str(controlled_raw).strip() == ""
        if native_missing or controlled_missing:
            if native_missing != controlled_missing:
                return False
            continue
        if abs(_number(native_raw) - _number(controlled_raw)) > tolerance:
            return False
    return True


def _control_relevant_overlap_count(metrics: Mapping[str, Any]) -> int:
    """Return model-attributable PET/TTC events with physical overlap."""

    safety = metrics.get("surrogate_safety", {})
    if not isinstance(safety, Mapping) or not bool(
        safety.get("control_relevance_available")
    ):
        return 0
    events = safety.get("critical_measure_control_relevance", ())
    if not isinstance(events, Iterable) or isinstance(events, (str, bytes, Mapping)):
        return 0
    count = 0
    for event in events:
        if not isinstance(event, Mapping):
            continue
        if str(event.get("classification", "")) != "control_relevant":
            continue
        if str(event.get("measure", "")).upper() not in {"PET", "TTC"}:
            continue
        if _number(event.get("value"), default=math.inf) <= 1.0e-9:
            count += 1
    return count


def _queue_metrics(
    rows: Iterable[Mapping[str, Any]], begin: float, end: float
) -> dict[str, Any]:
    values = []
    for row in rows:
        if not begin <= _number(row.get("simulation_time")) < end:
            continue
        values.append(
            sum(
                _number(row.get(f"{approach}_queue_length"))
                for approach in ("E", "S", "W", "N")
            )
        )
    return {
        "mean_total_queue_vehicles": _mean(values),
        "p95_total_queue_vehicles": _quantile(values, 0.95),
        "maximum_total_queue_vehicles": max(values, default=0.0),
    }


def _dynamics_metrics(
    rows: Iterable[Mapping[str, Any]], begin: float, end: float
) -> dict[str, Any]:
    return trajectory_dynamics_metrics(rows, begin, end)


def _emergency_braking_metrics(
    output_dir: Path,
    vehicle_types: Mapping[str, str],
    begin: float,
    end: float,
) -> dict[str, Any]:
    text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in (
            Path(output_dir) / "sumo_stdout.log",
            Path(output_dir) / "sumo_stderr.log",
        )
        if path.is_file()
    )
    events = [
        (vehicle_id, float(time_value))
        for vehicle_id, time_value in _EMERGENCY_BRAKING_PATTERN.findall(text)
        if begin <= float(time_value) < end
    ]
    return {
        "event_count": len(events),
        "icv_event_count": sum(
            vehicle_types.get(vehicle_id) == "ICV" for vehicle_id, _ in events
        ),
        "hdv_event_count": sum(
            vehicle_types.get(vehicle_id) == "HDV" for vehicle_id, _ in events
        ),
    }


def _vehicle_manifest(rows: Iterable[Mapping[str, Any]]) -> str:
    payload = [
        (
            str(row.get("vehicle_id")),
            str(row.get("vehicle_type")),
            str(row.get("movement_id")),
            str(row.get("scheduled_depart")),
            str(row.get("depart_lane")),
        )
        for row in rows
    ]
    encoded = json.dumps(sorted(payload), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else ["vehicle_id"]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _write_yaml(path: Path, raw: Mapping[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        yaml.safe_dump(dict(raw), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value: object, *, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _boolean(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _completion_ratio(*, controlled: float, native: float) -> float:
    if not all(math.isfinite(value) and value >= 0.0 for value in (controlled, native)):
        return 0.0
    if native <= 1.0e-12:
        return 1.0
    return controlled / native


def _quantile(values: Iterable[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _bootstrap_mean_interval(
    values: Iterable[float], *, samples: int, seed: int
) -> tuple[float, float]:
    values = list(float(value) for value in values)
    if not values:
        return (0.0, 0.0)
    if len(values) == 1 or samples <= 1:
        return (values[0], values[0])
    generator = random.Random(seed)
    means = sorted(
        sum(generator.choice(values) for _ in values) / len(values)
        for _ in range(samples)
    )
    return (_quantile(means, 0.025), _quantile(means, 0.975))


def _linear_slope(x_values: Iterable[float], y_values: Iterable[float]) -> float:
    x_values = list(x_values)
    y_values = list(y_values)
    if len(x_values) < 2 or len(x_values) != len(y_values):
        return 0.0
    x_mean = _mean(x_values)
    y_mean = _mean(y_values)
    denominator = sum((value - x_mean) ** 2 for value in x_values)
    if denominator <= 1.0e-12:
        return 0.0
    return (
        sum(
            (x_value - x_mean) * (y_value - y_mean)
            for x_value, y_value in zip(x_values, y_values)
        )
        / denominator
    )
