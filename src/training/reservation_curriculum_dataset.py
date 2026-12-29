from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.training.curriculum_acceptance import STAGE_CONFIGS
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


RESERVATION_ORDERINGS = (
    "earliest_arrival",
    "longest_wait",
    "movement_batch",
    "phase_prior",
)
DATA_STAGE_IDS = (3, 4, 5, 6, 7, 8)
DATA_SEEDS = (7, 13, 21, 42)


def generate_reservation_curriculum_corpus(
    *,
    project_root: Path,
    output_root: Path,
    stage_ids: Iterable[int] = DATA_STAGE_IDS,
    seeds: Iterable[int] = DATA_SEEDS,
    orderings: Iterable[str] = RESERVATION_ORDERINGS,
    maximum_icv_wait_seconds: float = 60.0,
    maximum_safe_gap_preemptions_per_vehicle: int | None = None,
) -> dict[str, Any]:
    if maximum_icv_wait_seconds <= 0.0:
        raise ValueError("maximum_icv_wait_seconds must be positive.")
    if (
        maximum_safe_gap_preemptions_per_vehicle is not None
        and maximum_safe_gap_preemptions_per_vehicle < 0
    ):
        raise ValueError(
            "maximum_safe_gap_preemptions_per_vehicle must be non-negative."
        )
    root = Path(project_root).resolve()
    output = Path(output_root).resolve()
    runner = RuleEpisodeRunner(root)
    rows: list[dict[str, Any]] = []
    for ordering in tuple(str(value) for value in orderings):
        if ordering not in RESERVATION_ORDERINGS:
            raise ValueError(f"Unknown reservation ordering: {ordering}")
        for stage_id in tuple(int(value) for value in stage_ids):
            if stage_id not in DATA_STAGE_IDS:
                raise ValueError(f"Reservation corpus stage must be one of {DATA_STAGE_IDS}.")
            base = yaml.safe_load(
                (root / STAGE_CONFIGS[stage_id]).read_text(encoding="utf-8")
            )
            penetration = int(round(float(base["icv_penetration"]) * 100))
            for seed in tuple(int(value) for value in seeds):
                if seed == 100:
                    raise ValueError("Seed 100 remains held out during development.")
                scenario = f"rule_formal_low_{penetration}_seed{seed}"
                scenario_dir = output / ordering / scenario
                config = deepcopy(base)
                config["seed"] = seed
                config["run_type"] = (
                    f"reservation_plan_training_{ordering}_stage_{stage_id}"
                )
                coordination_overrides: dict[str, Any] = {
                    "reservation_ordering": ordering
                }
                if maximum_safe_gap_preemptions_per_vehicle is not None:
                    coordination_overrides[
                        "maximum_safe_gap_preemptions_per_vehicle"
                    ] = maximum_safe_gap_preemptions_per_vehicle
                config["rule_baseline"] = {
                    "config_file": "configs/rule_baseline_reservation.yaml",
                    "overrides": {
                        "coordination": coordination_overrides
                    },
                }
                config["paths"] = dict(config["paths"])
                config["paths"].update(
                    {
                        "route_file": str(
                            scenario_dir.relative_to(root) / "traffic.rou.xml"
                        ),
                        "generation_summary": str(
                            scenario_dir.relative_to(root)
                            / "traffic_generation_summary.json"
                        ),
                        "output_dir": str(scenario_dir.relative_to(root)),
                    }
                )
                scenario_dir.mkdir(parents=True, exist_ok=True)
                config_path = scenario_dir / "scenario_config.yaml"
                config_path.write_text(
                    yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )
                supervisor = TrainingSupervisor(
                    scenario_dir / "diagnosis",
                    SupervisorConfig(
                        deadlock_speed_threshold=0.1,
                        deadlock_consecutive_steps=120,
                        maximum_icv_wait_seconds=maximum_icv_wait_seconds,
                    ),
                )
                summary = runner.run(config_path, supervisor=supervisor)
                surrogate_safety = summary.get("surrogate_safety", {})
                geometry_validation_available = bool(
                    surrogate_safety.get("geometry_validation_available", False)
                )
                critical_icv_encounter_count = int(
                    surrogate_safety.get(
                        "icv_involved_critical_encounter_count", 0
                    )
                )
                hard_errors = sum(
                    int(value) for value in summary.get("hard_counters", {}).values()
                ) + int(
                    summary.get("sumo_warning_counts", {}).get(
                        "emergency_braking_count", 0
                    )
                ) + critical_icv_encounter_count + int(
                    not geometry_validation_available
                )
                rows.append(
                    {
                        "ordering": ordering,
                        "stage_id": stage_id,
                        "scenario": scenario,
                        "seed": seed,
                        "icv_penetration": float(base["icv_penetration"]),
                        "output_dir": str(scenario_dir),
                        "collision_count": int(summary.get("collision_count", 0)),
                        "deadlock_count": int(summary.get("deadlock_count", 0)),
                        "teleport_count": int(summary.get("teleport_count", 0)),
                        "hard_error_total": hard_errors,
                        "geometry_validation_available": (
                            geometry_validation_available
                        ),
                        "critical_ttc_conflict_count": int(
                            surrogate_safety.get("critical_ttc_conflict_count", 0)
                        ),
                        "critical_pet_conflict_count": int(
                            surrogate_safety.get("critical_pet_conflict_count", 0)
                        ),
                        "critical_drac_conflict_count": int(
                            surrogate_safety.get("critical_drac_conflict_count", 0)
                        ),
                        "critical_icv_encounter_count": (
                            critical_icv_encounter_count
                        ),
                        "throughput_veh_per_hour": float(
                            summary.get("measurement_metrics", {}).get(
                                "throughput_vph", 0.0
                            )
                        ),
                        "average_delay": float(summary.get("average_delay", 0.0)),
                        "average_waiting_time": float(
                            summary.get("average_waiting_time", 0.0)
                        ),
                        "maximum_icv_request_wait_seconds": float(
                            summary.get("maximum_icv_request_wait_seconds", 0.0)
                        ),
                        "maximum_avoidable_icv_request_wait_seconds": float(
                            summary.get(
                                "maximum_avoidable_icv_request_wait_seconds",
                                0.0,
                            )
                        ),
                        "raw_icv_starvation_vehicle_count": int(
                            summary.get("raw_icv_starvation_vehicle_count", 0)
                        ),
                        "icv_starvation_vehicle_count": int(
                            summary.get("icv_starvation_vehicle_count", 0)
                        ),
                        "legally_blocked_icv_wait_vehicle_count": int(
                            summary.get(
                                "legally_blocked_icv_wait_vehicle_count", 0
                            )
                        ),
                        "committed_icv_blocked_wait_vehicle_count": int(
                            summary.get(
                                "committed_icv_blocked_wait_vehicle_count", 0
                            )
                        ),
                        "physically_blocked_hdv_wait_vehicle_count": int(
                            summary.get(
                                "physically_blocked_hdv_wait_vehicle_count", 0
                            )
                        ),
                        "non_displaceable_icv_blocked_wait_vehicle_count": int(
                            summary.get(
                                "non_displaceable_icv_blocked_wait_vehicle_count",
                                0,
                            )
                        ),
                        "leader_blocked_icv_wait_vehicle_count": int(
                            summary.get(
                                "leader_blocked_icv_wait_vehicle_count", 0
                            )
                        ),
                        "unavoidable_blocked_icv_wait_vehicle_count": int(
                            summary.get(
                                "unavoidable_blocked_icv_wait_vehicle_count", 0
                            )
                        ),
                        "unnecessary_wait_count": int(
                            summary.get("unnecessary_wait_count", 0)
                        ),
                        "starvation_guard_timeout_count": int(
                            summary.get("starvation_guard_timeout_count", 0)
                        ),
                        "reservation_slot_safety_denial_count": int(
                            summary.get(
                                "reservation_slot_safety_denial_count", 0
                            )
                        ),
                        "maximum_reservation_slot_safety_denial_seconds": float(
                            summary.get(
                                "maximum_reservation_slot_safety_denial_seconds",
                                0.0,
                            )
                        ),
                        "maximum_starvation_guard_blocked_seconds": float(
                            summary.get(
                                "maximum_starvation_guard_blocked_seconds", 0.0
                            )
                        ),
                        "maximum_first_request_to_grant_seconds": float(
                            summary.get("maximum_first_request_to_grant_seconds", 0.0)
                        ),
                        "maximum_service_ready_to_grant_seconds": float(
                            summary.get(
                                "maximum_service_ready_to_grant_seconds", 0.0
                            )
                        ),
                        "service_ready_without_grant_vehicle_count": int(
                            summary.get(
                                "service_ready_without_grant_vehicle_count", 0
                            )
                        ),
                        "training_terminated_early": bool(
                            summary.get("training_terminated_early", False)
                        ),
                        "reservation_grant_count": int(
                            summary.get("reservation_grant_count", 0)
                        ),
                        "reservation_safe_conflicting_pair_count": int(
                            summary.get(
                                "reservation_safe_conflicting_pair_count", 0
                            )
                        ),
                    }
                )
    manifest = {
        "schema_version": "reservation_curriculum_corpus_v1",
        "action_semantics": "candidate_conditioned_vehicle_level_reservation_plan",
        "condition_schema": "movement_time_buckets_plus_plan_features_v1",
        "orderings": list(RESERVATION_ORDERINGS),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "scenario_count": len(rows),
        "all_hard_errors_zero": all(row["hard_error_total"] == 0 for row in rows),
        "all_surrogate_safety_passed": all(
            row["geometry_validation_available"]
            and row["critical_icv_encounter_count"] == 0
            for row in rows
        ),
        "scenarios": rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
