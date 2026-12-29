from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.training.curriculum_acceptance import STAGE_CONFIGS
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


CONTROL_OBSERVATION_SCHEMA = "hierarchical_control_observation_v3_stopline_distance_50m"
DATA_STAGE_IDS = (3, 4, 5, 6, 7, 8)
DATA_SEEDS = (7, 13, 21, 42)


def write_curriculum_corpus_configs(
    *,
    project_root: Path,
    output_root: Path,
    stage_ids: Iterable[int] = DATA_STAGE_IDS,
    seeds: Iterable[int] = DATA_SEEDS,
) -> list[dict[str, Any]]:
    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    specs: list[dict[str, Any]] = []
    for stage_id in stage_ids:
        if stage_id not in DATA_STAGE_IDS:
            raise ValueError(
                f"Curriculum corpus supports fixed-penetration stages {DATA_STAGE_IDS}, "
                f"got {stage_id}."
            )
        base_path = project_root / STAGE_CONFIGS[stage_id]
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        penetration_label = int(round(float(base["icv_penetration"]) * 100))
        for seed in seeds:
            seed = int(seed)
            if seed == 100:
                raise ValueError(
                    "Seed 100 is held out until all development gates are locked."
                )
            scenario = f"rule_formal_low_{penetration_label}_seed{seed}"
            scenario_dir = output_root / scenario
            raw = deepcopy(base)
            raw["seed"] = seed
            raw["run_type"] = f"curriculum_training_corpus_stage_{stage_id}"
            raw["paths"] = dict(raw["paths"])
            raw["paths"].update(
                {
                    "route_file": str(scenario_dir / "traffic.rou.xml"),
                    "generation_summary": str(
                        scenario_dir / "traffic_generation_summary.json"
                    ),
                    "output_dir": str(scenario_dir),
                }
            )
            config_path = scenario_dir / "scenario_config.yaml"
            scenario_dir.mkdir(parents=True, exist_ok=True)
            config_path.write_text(
                yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            specs.append(
                {
                    "scenario": scenario,
                    "stage_id": stage_id,
                    "seed": seed,
                    "icv_penetration": float(base["icv_penetration"]),
                    "target_vehicles_per_hour": float(base["target_vehicles_per_hour"]),
                    "config_path": str(config_path),
                    "output_dir": str(scenario_dir),
                }
            )
    return specs


def generate_curriculum_training_corpus(
    *,
    project_root: Path,
    output_root: Path,
    stage_ids: Iterable[int] = DATA_STAGE_IDS,
    seeds: Iterable[int] = DATA_SEEDS,
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    specs = write_curriculum_corpus_configs(
        project_root=project_root,
        output_root=output_root,
        stage_ids=stage_ids,
        seeds=seeds,
    )
    runner = RuleEpisodeRunner(project_root)
    rows: list[dict[str, Any]] = []
    for spec in specs:
        scenario_dir = Path(spec["output_dir"])
        supervisor = TrainingSupervisor(
            scenario_dir / "diagnosis",
            SupervisorConfig(
                deadlock_speed_threshold=0.1,
                deadlock_consecutive_steps=120,
            ),
        )
        summary = runner.run(Path(spec["config_path"]), supervisor=supervisor)
        controller_hard_error_total = sum(
            int(value) for value in summary.get("hard_counters", {}).values()
        )
        emergency_braking_count = int(
            summary.get("sumo_warning_counts", {}).get("emergency_braking_count", 0)
        )
        surrogate_safety = summary.get("surrogate_safety", {})
        geometry_validation_available = bool(
            surrogate_safety.get("geometry_validation_available", False)
        )
        critical_icv_encounter_count = int(
            surrogate_safety.get("icv_involved_critical_encounter_count", 0)
        )
        surrogate_safety_error_count = critical_icv_encounter_count + int(
            not geometry_validation_available
        )
        hard_error_total = (
            controller_hard_error_total
            + emergency_braking_count
            + surrogate_safety_error_count
        )
        rows.append(
            {
                **spec,
                "generated_vehicle_count": int(
                    summary.get("generated_vehicle_count", 0)
                ),
                "completion_rate": float(summary.get("completion_rate", 0.0)),
                "actual_icv_penetration": float(
                    summary.get("actual_icv_penetration", 0.0)
                ),
                "collision_count": int(summary.get("collision_count", 0)),
                "teleport_count": int(summary.get("teleport_count", 0)),
                "deadlock_count": int(summary.get("deadlock_count", 0)),
                "hdv_control_command_count": int(
                    summary.get("hdv_control_command_count", 0)
                ),
                "spawn_boundary_violation_count": int(
                    summary.get("spawn_boundary_violation_count", 0)
                ),
                "emergency_braking_count": emergency_braking_count,
                "geometry_validation_available": geometry_validation_available,
                "critical_ttc_conflict_count": int(
                    surrogate_safety.get("critical_ttc_conflict_count", 0)
                ),
                "critical_pet_conflict_count": int(
                    surrogate_safety.get("critical_pet_conflict_count", 0)
                ),
                "critical_drac_conflict_count": int(
                    surrogate_safety.get("critical_drac_conflict_count", 0)
                ),
                "critical_icv_encounter_count": critical_icv_encounter_count,
                "surrogate_safety_error_count": surrogate_safety_error_count,
                "sumo_warning_count": int(
                    summary.get("sumo_warning_counts", {}).get("warning_count", 0)
                ),
                "controller_hard_error_total": controller_hard_error_total,
                "efficiency_audit_schema": summary.get("efficiency_audit_schema", ""),
                "icv_starvation_vehicle_count": int(
                    summary.get("icv_starvation_vehicle_count", 0)
                ),
                "unnecessary_wait_count": int(summary.get("unnecessary_wait_count", 0)),
                "starvation_guard_timeout_count": int(
                    summary.get("starvation_guard_timeout_count", 0)
                ),
                "reservation_slot_safety_denial_count": int(
                    summary.get("reservation_slot_safety_denial_count", 0)
                ),
                "maximum_avoidable_icv_request_wait_seconds": float(
                    summary.get("maximum_avoidable_icv_request_wait_seconds", 0.0)
                ),
                "maximum_first_request_to_grant_seconds": float(
                    summary.get("maximum_first_request_to_grant_seconds", 0.0)
                ),
                "maximum_service_ready_to_grant_seconds": float(
                    summary.get("maximum_service_ready_to_grant_seconds", 0.0)
                ),
                "service_ready_without_grant_vehicle_count": int(
                    summary.get("service_ready_without_grant_vehicle_count", 0)
                ),
                "training_terminated_early": bool(
                    summary.get("training_terminated_early", False)
                ),
                "minimum_observed_spawn_distance_to_stop_line": summary.get(
                    "spawn_boundary_audit", {}
                ).get("minimum_observed_spawn_distance_to_stop_line"),
                "hard_error_total": hard_error_total,
            }
        )
    manifest = {
        "schema_version": "curriculum_training_corpus_v1",
        "control_observation_schema": CONTROL_OBSERVATION_SCHEMA,
        "control_zone_distance_m": 50.0,
        "minimum_requested_spawn_distance_to_stop_line_m": 65.0,
        "target_vehicles_per_hour": 1400.0,
        "fixed_penetrations": sorted({float(row["icv_penetration"]) for row in rows}),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "scenario_count": len(rows),
        "all_hard_errors_zero": all(row["hard_error_total"] == 0 for row in rows),
        "all_emergency_braking_zero": all(
            row["emergency_braking_count"] == 0 for row in rows
        ),
        "all_surrogate_safety_passed": all(
            row["geometry_validation_available"]
            and row["critical_icv_encounter_count"] == 0
            for row in rows
        ),
        "all_hdv_native": all(row["hdv_control_command_count"] == 0 for row in rows),
        "all_spawn_boundaries_valid": all(
            row["spawn_boundary_violation_count"] == 0 for row in rows
        ),
        "all_efficiency_audits_passed": all(
            row["efficiency_audit_schema"]
            == "icv_efficiency_audit_v7_transactional_blockers"
            and row["icv_starvation_vehicle_count"] == 0
            and row["unnecessary_wait_count"] == 0
            and row["starvation_guard_timeout_count"] == 0
            and row["reservation_slot_safety_denial_count"] == 0
            and row["maximum_avoidable_icv_request_wait_seconds"] <= 3.0
            and row["maximum_service_ready_to_grant_seconds"] <= 30.0
            and row["service_ready_without_grant_vehicle_count"] == 0
            and row["completion_rate"] >= 1.0 - 1e-9
            and not row["training_terminated_early"]
            for row in rows
        ),
        "scenarios": rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
