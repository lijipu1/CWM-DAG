from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner, load_rule_config
from src.curriculum.stage_manager import StageManager
from src.training.curriculum_loop import aggregate_stage_metrics
from src.training.supervisor import SupervisorConfig, TrainingSupervisor
from src.traffic.config import load_traffic_config


STAGE_CONFIGS = {
    1: "configs/curriculum/stage_1_single_icv.yaml",
    2: "configs/curriculum/stage_2_nonconflicting_platoon.yaml",
    3: "configs/curriculum/stage_3_fixed_10.yaml",
    4: "configs/curriculum/stage_4_fixed_20.yaml",
    5: "configs/curriculum/stage_5_fixed_40.yaml",
    6: "configs/curriculum/stage_6_fixed_60.yaml",
    7: "configs/curriculum/stage_7_fixed_80.yaml",
    8: "configs/curriculum/stage_8_fixed_100_longtail.yaml",
}


def audit_curriculum_contracts(project_root: Path) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    expected_penetration = {
        1: 1.0,
        2: 1.0,
        3: 0.10,
        4: 0.20,
        5: 0.40,
        6: 0.60,
        7: 0.80,
        8: 1.00,
    }
    stage_rows: list[dict[str, Any]] = []
    output_paths: list[str] = []
    for stage_id, relative_path in STAGE_CONFIGS.items():
        config_path = project_root / relative_path
        traffic = load_traffic_config(config_path, project_root)
        rule_path = project_root / str(
            traffic.raw["rule_baseline"]["config_file"]
        )
        rule = load_rule_config(rule_path, traffic)
        generation = dict(traffic.raw.get("route_generation", {}))
        nonzero_movements = sorted(
            movement
            for movement, probability in traffic.movement_probabilities.items()
            if probability > 0.0
        )
        checks = {
            "fixed_exact_penetration": traffic.penetration_assignment == "exact",
            "expected_penetration": abs(
                traffic.icv_penetration - expected_penetration[stage_id]
            )
            < 1e-9,
            "fifty_meter_control_zone": float(
                rule["request"]["control_zone_distance"]
            )
            == 50.0,
            "spawn_outside_control_zone": float(
                generation.get("spawn_distance_to_stop_line", 0.0)
            )
            > float(rule["request"]["control_zone_distance"]),
            "upstream_route_extension": bool(
                generation.get("extend_routes_upstream")
            ),
            "native_hdv_execution": rule.get("integration", {}).get(
                "hdv_execution_mode"
            )
            == "sumo_native",
            "kinematic_icv_wait": rule.get("integration", {}).get(
                "icv_wait_control_mode"
            )
            == "kinematic_stop",
            "dynamic_1400_vph_when_mixed": stage_id < 3
            or traffic.target_vehicles_per_hour == 1400.0,
            "stage_movement_scope": (
                nonzero_movements == ["E_S"]
                if stage_id == 1
                else nonzero_movements == ["E_S", "W_S"]
                if stage_id == 2
                else len(nonzero_movements) == 12
            ),
            "platoon_arrivals_for_batch_gate": stage_id != 2
            or int(generation.get("departure_platoon_size", 0)) >= 2,
            "ssm_enabled_when_mixed": stage_id < 3
            or bool(traffic.raw.get("surrogate_safety", {}).get("enabled")),
        }
        output_path = str(traffic.path("output_dir"))
        output_paths.append(output_path)
        stage_rows.append(
            {
                "stage_id": stage_id,
                "config_path": str(config_path),
                "target_vehicles_per_hour": traffic.target_vehicles_per_hour,
                "fixed_icv_penetration": traffic.icv_penetration,
                "movement_set": nonzero_movements,
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    unique_outputs = len(output_paths) == len(set(output_paths))
    return {
        "schema_version": "curriculum_contract_audit_v2",
        "stage_count": len(stage_rows),
        "stages": stage_rows,
        "unique_stage_output_paths": unique_outputs,
        "all_contracts_passed": unique_outputs
        and all(row["passed"] for row in stage_rows),
    }


def run_rule_safety_acceptance(
    *,
    project_root: Path,
    stage_id: int,
    episodes: int,
    output_dir: Path,
) -> dict[str, Any]:
    if stage_id not in STAGE_CONFIGS:
        raise ValueError(f"Unsupported curriculum stage: {stage_id}")
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    project_root = Path(project_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = project_root / STAGE_CONFIGS[stage_id]
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    summaries: list[dict[str, Any]] = []
    for episode in range(1, episodes + 1):
        raw = deepcopy(base)
        raw["seed"] = int(base["seed"]) + episode - 1
        episode_dir = output_dir / f"episode_{episode:04d}"
        raw["paths"] = dict(raw["paths"])
        raw["paths"]["route_file"] = str(episode_dir / "traffic.rou.xml")
        raw["paths"]["generation_summary"] = str(
            episode_dir / "traffic_generation_summary.json"
        )
        raw["paths"]["output_dir"] = str(episode_dir / "sumo")
        config_path = episode_dir / "effective_stage_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        supervisor = TrainingSupervisor(
            episode_dir / "diagnosis",
            SupervisorConfig(
                deadlock_speed_threshold=0.1,
                deadlock_consecutive_steps=120,
            ),
        )
        summary = RuleEpisodeRunner(project_root).run(
            config_path, supervisor=supervisor
        )
        summary["acceptance_control_stack"] = "rule_safety_baseline"
        summaries.append(summary)
    metrics = aggregate_stage_metrics(summaries)
    manager = StageManager()
    manager.current_stage_id = stage_id
    decision = manager.evaluate(metrics)
    payload = {
        "schema_version": "curriculum_sumo_acceptance_v2",
        "stage": asdict(manager.current),
        "episodes_requested": episodes,
        "metrics": asdict(metrics),
        "decision": asdict(decision),
        "control_stack": "rule_safety_baseline",
        "eligible_for_stage_promotion": decision.passed,
        "note": (
            "Rule safety acceptance validates the scenario and hard controller only. "
            "Model-execution gates intentionally prevent it from promoting a Dreamer stage."
        ),
        "episode_summaries": [
            {
                key: summary.get(key)
                for key in (
                    "output_dir",
                    "completion_rate",
                    "collision_count",
                    "deadlock_count",
                    "grant_utilization_rate",
                    "maximum_grants_per_decision",
                    "mean_grants_per_granting_decision",
                    "clearance_decision_fraction",
                    "hdv_control_command_count",
                    "dreamer_roadside_execution_count",
                    "dreamer_vehicle_decision_count",
                    "diffusion_risk_evaluation_count",
                )
            }
            for summary in summaries
        ],
    }
    (output_dir / "acceptance.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return payload
