from __future__ import annotations

import csv
import json
from math import sqrt
from pathlib import Path
import statistics
from typing import Any

import yaml

from src.baselines.rule_controller import HARD_COUNTER_KEYS
from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.network.metadata import write_json


TRAFFIC_LEVELS = {"low": 1400, "medium": 2200, "high": 3100}
PENETRATIONS = (0.3, 0.5, 0.8)
SEEDS = (7, 13, 21, 42, 100)
MOVEMENT_PROBABILITIES = {
    "E_L": 0.08333333333333333,
    "E_S": 0.08333333333333333,
    "E_R": 0.08333333333333333,
    "S_L": 0.08333333333333333,
    "S_S": 0.08333333333333333,
    "S_R": 0.08333333333333333,
    "W_L": 0.08333333333333333,
    "W_S": 0.08333333333333333,
    "W_R": 0.08333333333333333,
    "N_L": 0.08333333333333333,
    "N_S": 0.08333333333333333,
    "N_R": 0.08333333333333337,
}


def run_formal_rule_baseline(project_root: Path) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    write_smoke_manifest(project_root)
    config_paths = write_formal_configs(project_root)
    runner = RuleEpisodeRunner(project_root)
    summaries: list[dict[str, Any]] = []
    for config_path in config_paths:
        summary = runner.run(config_path)
        summary["scenario"] = config_path.stem
        summaries.append(summary)
    output_dir = project_root / "outputs" / "rule_baseline_formal"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_formal_outputs(output_dir, summaries)
    return {"scenario_count": len(summaries), "scenarios": summaries, "output_dir": str(output_dir)}


def write_smoke_manifest(project_root: Path) -> dict[str, Any]:
    smoke_dir = project_root / "outputs" / "rule_baseline_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    scenario_summary = project_root / "outputs" / "rule_baseline" / "scenario_summary.csv"
    manifest = {
        "stage": "M7_smoke_test_archive",
        "run_type": "smoke_test",
        "generation_duration_seconds": 120,
        "source_output_dir": str(project_root / "outputs" / "rule_baseline"),
        "scenario_summary_exists": scenario_summary.exists(),
        "note": "M7 short-window results are retained as smoke tests and are not used as formal paper baseline.",
    }
    write_json(smoke_dir / "m7_smoke_manifest.json", manifest)
    return manifest


def write_formal_configs(project_root: Path) -> list[Path]:
    config_paths: list[Path] = []
    for level, demand in TRAFFIC_LEVELS.items():
        for penetration in PENETRATIONS:
            penetration_label = int(round(penetration * 100))
            for seed in SEEDS:
                scenario = f"rule_formal_{level}_{penetration_label}_seed{seed}"
                output_dir = f"outputs/rule_baseline_formal/scenarios/{scenario}"
                config = {
                    "junction_id": "82",
                    "run_type": "formal_rule_baseline",
                    "simulation_step": 0.2,
                    "warmup_seconds": 300,
                    "simulation_seconds": 900,
                    "cooldown_seconds": 300,
                    "traffic_level": level,
                    "target_vehicles_per_hour": demand,
                    "weibull_shape": 1.6,
                    "icv_penetration": penetration,
                    "seed": seed,
                    "traffic": {"penetration_assignment": "exact"},
                    "route_generation": {
                        "depart_speed_by_type": {"ICV": "0", "HDV": "max"},
                        "depart_position_by_type": {"ICV": "0"},
                    },
                    "sumo": {"backend": "libsumo", "allow_subprocess_fallback": False},
                    "metrics": {
                        "queue_speed_threshold_mps": 0.1,
                        "stuck_speed_threshold_mps": 0.1,
                        "stuck_duration_threshold_seconds": 60,
                    },
                    "paths": {
                        "net_file": "data/sumo/chongqing_full.net.xml",
                        "movement_map": "data/metadata/movement_map.json",
                        "route_file": f"{output_dir}/{scenario}.rou.xml",
                        "generation_summary": f"{output_dir}/traffic_generation_summary.json",
                        "output_dir": output_dir,
                    },
                    "movement_probabilities": MOVEMENT_PROBABILITIES,
                    "vehicle_types": {
                        "ICV": {
                            "vClass": "passenger",
                            "length": 5.0,
                            "minGap": 2.5,
                            "accel": 2.6,
                            "decel": 4.5,
                            "sigma": 0.5,
                            "maxSpeed": 13.89,
                        },
                        "HDV": {
                            "vClass": "passenger",
                            "length": 5.0,
                            "minGap": 2.5,
                            "accel": 2.4,
                            "decel": 4.2,
                            "sigma": 0.6,
                            "maxSpeed": 13.89,
                        },
                    },
                    "rule_baseline": {"config_file": "configs/rule_baseline_formal.yaml"},
                }
                path = project_root / "configs" / "experiments" / f"{scenario}.yaml"
                path.write_text(
                    yaml.safe_dump(config, allow_unicode=True, sort_keys=False, default_flow_style=False),
                    encoding="utf-8",
                )
                config_paths.append(path)
    return config_paths


def write_formal_outputs(output_dir: Path, summaries: list[dict[str, Any]]) -> None:
    scenario_rows = [_scenario_row(summary) for summary in summaries]
    _write_csv(output_dir / "scenario_summary.csv", list(scenario_rows[0]), scenario_rows)
    _write_csv(output_dir / "hard_constraint_summary.csv", list(_hard_row(summaries[0])), [_hard_row(summary) for summary in summaries])
    _write_csv(output_dir / "candidate_feasibility_statistics.csv", list(_candidate_row(summaries[0])), [_candidate_row(summary) for summary in summaries])
    _write_csv(output_dir / "candidate_rejection_statistics.csv", ["scenario", "reason", "count"], _candidate_rejection_rows(summaries))
    _write_csv(output_dir / "phase_statistics.csv", list(_phase_row(summaries[0])), [_phase_row(summary) for summary in summaries])
    _write_csv(output_dir / "grant_statistics.csv", list(_grant_row(summaries[0])), [_grant_row(summary) for summary in summaries])
    _write_csv(output_dir / "hdv_rule_statistics.csv", list(_hdv_rule_row(summaries[0])), [_hdv_rule_row(summary) for summary in summaries])
    _write_csv(output_dir / "hdv_dynamics_statistics.csv", list(_hdv_dynamics_row(summaries[0])), [_hdv_dynamics_row(summary) for summary in summaries])
    _write_csv(output_dir / "icv_control_mode_statistics.csv", list(_icv_row(summaries[0])), [_icv_row(summary) for summary in summaries])
    _write_csv(output_dir / "timing_window_audit.csv", list(_timing_row(summaries[0])), [_timing_row(summary) for summary in summaries])
    seed_stats = _seed_statistics(scenario_rows)
    _write_csv(output_dir / "seed_statistics.csv", list(seed_stats[0]), seed_stats)


def _scenario_row(summary: dict[str, Any]) -> dict[str, Any]:
    level, penetration, seed = _parse_scenario(summary["scenario"])
    return {
        "scenario": summary["scenario"],
        "traffic_level": level,
        "icv_penetration": penetration,
        "seed": seed,
        "run_type": summary["run_type"],
        "expected_vehicle_count": summary["expected_vehicle_count"],
        "actual_vehicle_count": summary["actual_vehicle_count"],
        "demand_generation_ratio": summary["demand_generation_ratio"],
        "generated_vehicle_count": summary["generated_vehicle_count"],
        "departed_vehicle_count": summary["departed_vehicle_count"],
        "arrived_vehicle_count": summary["arrived_vehicle_count"],
        "total_arrived": summary["total_arrived"],
        "measurement_arrived": summary["measurement_arrived"],
        "cooldown_arrived": summary["cooldown_arrived"],
        "throughput_vph": round(float(summary["throughput_vph"]), 6),
        "average_delay": round(float(summary["measurement_metrics"]["average_delay"]), 6),
        "average_waiting_time": round(float(summary["measurement_metrics"]["average_waiting_time"]), 6),
        "average_queue_length": round(float(summary["measurement_metrics"]["average_queue_length"]), 6),
        "maximum_queue_length": summary["measurement_metrics"]["maximum_queue_length"],
        "cooldown_pending": summary["cooldown_metrics"]["pending"],
        "cooldown_active": summary["cooldown_metrics"]["active"],
        "cooldown_unfinished": summary["cooldown_metrics"]["unfinished"],
        "route_error_count": summary["route_error_count"],
        "collision_count": summary["collision_count"],
        "teleport_count": summary["teleport_count"],
        "deadlock_count": summary["deadlock_count"],
        "actual_backend": summary["actual_backend"],
        "backend_fallback_used": summary["backend_fallback_used"],
        "output_dir": summary["output_dir"],
    }


def _hard_row(summary: dict[str, Any]) -> dict[str, Any]:
    row = {"scenario": summary["scenario"]}
    total = 0
    for key in HARD_COUNTER_KEYS:
        value = int(summary.get(key, 0))
        row[key] = value
        total += value
    row["hard_error_total"] = total
    return row


def _candidate_row(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = summary["candidate_metrics"]
    return {
        "scenario": summary["scenario"],
        "average_candidate_count": round(float(summary["average_candidate_count"]), 6),
        "average_feasible_candidate_count": round(float(summary["average_feasible_candidate_count"]), 6),
        "feasible_candidate_histogram": json.dumps(metrics["feasible_candidate_histogram"], sort_keys=True),
        "zero_feasible_count": metrics["zero_feasible_count"],
        "one_feasible_count": metrics["one_feasible_count"],
        "multiple_feasible_count": metrics["multiple_feasible_count"],
        "single_feasible_note": metrics["long_single_feasible_note"],
    }


def _candidate_rejection_rows(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for summary in summaries:
        for reason, count in summary["candidate_metrics"]["rejection_reason_statistics"].items():
            rows.append({"scenario": summary["scenario"], "reason": reason, "count": count})
    return rows


def _phase_row(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = summary["phase_window_metrics"]
    return {
        "scenario": summary["scenario"],
        "phase_switch_count": metrics["phase_switch_count"],
        "phase_switches_per_hour": round(float(metrics["phase_switches_per_hour"]), 6),
        "average_phase_duration": round(float(metrics["average_phase_duration"]), 6),
        "minimum_phase_duration": metrics["minimum_phase_duration"],
        "maximum_phase_duration": metrics["maximum_phase_duration"],
        "clearance_count": metrics["clearance_count"],
        "phase_hold_violation": summary["phase_hold_violation_count"],
        "repeated_same_phase_selection": metrics["repeated_same_phase_selection"],
    }


def _grant_row(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = summary["grant_window_metrics"]
    return {
        "scenario": summary["scenario"],
        "grant_issued_count": summary["grant_issued_count"],
        "grant_consumed_count": summary["grant_consumed_count"],
        "grant_expired_count": summary["grant_expired_count"],
        "grant_revoked_count": summary["grant_revoked_count"],
        "active_end_grant_count": summary["active_end_grant_count"],
        "window_issued": metrics["issued"],
        "window_consumed": metrics["consumed"],
        "window_expired": metrics["expired"],
        "window_revoked": metrics["revoked"],
        "window_active_end": metrics["active_end"],
        "accounting_identity_holds": metrics["accounting_identity_holds"],
        "grant_to_enter_time": round(float(summary["average_grant_to_enter_time"]), 6),
        "grant_to_exit_time": round(float(summary["grant_to_exit_time"]), 6),
        "grant_wait_duration": round(float(summary["average_grant_wait_duration"]), 6),
        "grant_safety_denial_count": summary["grant_safety_denial_count"],
        "utilization_rate": round(float(summary["grant_utilization_rate"]), 6),
        "expiration_rate": round(float(summary["grant_expiration_rate"]), 6),
        "revocation_rate": round(float(summary["grant_revocation_rate"]), 6),
    }


def _hdv_rule_row(summary: dict[str, Any]) -> dict[str, Any]:
    counts = summary["hdv_action_counts"]
    return {
        "scenario": summary["scenario"],
        "PROCEED": counts.get("PROCEED", 0),
        "YIELD": counts.get("YIELD", 0),
        "STOP": counts.get("STOP", 0),
        "FOLLOW": counts.get("FOLLOW", 0),
        "leader_detected_count": summary["leader_detected_count"],
        "rule_follow_count": summary["rule_follow_count"],
    }


def _hdv_dynamics_row(summary: dict[str, Any]) -> dict[str, Any]:
    counts = summary["hdv_dynamics_counts"]
    return {
        "scenario": summary["scenario"],
        "FREE_DRIVING": counts.get("FREE_DRIVING", 0),
        "FOLLOWING": counts.get("FOLLOWING", 0),
        "STOPPED": counts.get("STOPPED", 0),
        "DECELERATING": counts.get("DECELERATING", 0),
        "following_state_count": summary["following_state_count"],
        "stopped_at_rule_constraint_count": summary["stopped_at_rule_constraint_count"],
        "stopped_by_leader_count": summary["stopped_by_leader_count"],
        "stopped_by_congestion_count": summary["stopped_by_congestion_count"],
        "hdv_hard_braking_count": summary["hdv_hard_braking_count"],
    }


def _icv_row(summary: dict[str, Any]) -> dict[str, Any]:
    metrics = summary["icv_window_metrics"]
    return {
        "scenario": summary["scenario"],
        "SUMO_WAIT": summary["icv_control_mode_counts"].get("SUMO_WAIT", 0),
        "RULE_ENTER": summary["icv_control_mode_counts"].get("RULE_ENTER", 0),
        "SUMO_WAIT_duration": round(float(metrics["SUMO_WAIT_duration"]), 6),
        "RULE_ENTER_duration": round(float(metrics["RULE_ENTER_duration"]), 6),
        "unauthorized_duration": round(float(metrics["unauthorized_duration"]), 6),
        "granted_wait_duration": round(float(metrics["granted_wait_duration"]), 6),
        "safety_denied_wait_duration": round(float(metrics["safety_denied_wait_duration"]), 6),
        "wait_to_enter_transition_count": metrics["wait_to_enter_transition_count"],
        "enter_to_wait_transition_count": metrics["enter_to_wait_transition_count"],
        "inside_vehicle_returned_to_wait_count": summary["inside_vehicle_returned_to_wait_count"],
        "average_wait_before_enter": round(float(summary["average_grant_to_enter_time"]), 6),
        "unnecessary_wait_count": summary["unnecessary_wait_count"],
    }


def _timing_row(summary: dict[str, Any]) -> dict[str, Any]:
    counts = summary["window_counts"]
    return {
        "scenario": summary["scenario"],
        "warmup_seconds": summary["warmup_seconds"],
        "measurement_seconds": summary["measurement_seconds"],
        "cooldown_seconds": summary["cooldown_seconds"],
        "demand_generation_seconds": summary["demand_generation_seconds"],
        "warmup_scheduled": counts["warmup"]["scheduled"],
        "warmup_departed": counts["warmup"]["departed"],
        "warmup_arrived": counts["warmup"]["arrived"],
        "measurement_scheduled": counts["measurement"]["scheduled"],
        "measurement_departed": counts["measurement"]["departed"],
        "measurement_arrived": counts["measurement"]["arrived"],
        "cooldown_scheduled": counts["cooldown"]["scheduled"],
        "cooldown_departed": counts["cooldown"]["departed"],
        "cooldown_arrived": counts["cooldown"]["arrived"],
        "cooldown_pending": counts["cooldown"]["pending"],
        "cooldown_active": counts["cooldown"]["active"],
        "cooldown_unfinished": counts["cooldown"]["unfinished"],
        "throughput_denominator_seconds": summary["measurement_seconds"],
    }


def _seed_statistics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = (
        "actual_vehicle_count",
        "measurement_arrived",
        "throughput_vph",
        "average_delay",
        "average_waiting_time",
        "average_queue_length",
        "maximum_queue_length",
        "cooldown_unfinished",
        "route_error_count",
        "collision_count",
        "teleport_count",
        "deadlock_count",
    )
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["traffic_level"], float(row["icv_penetration"])), []).append(row)
    stats_rows = []
    for (level, penetration), group in sorted(grouped.items()):
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            stats_rows.append(
                {
                    "traffic_level": level,
                    "icv_penetration": penetration,
                    "metric": metric,
                    "seed_count": len(values),
                    "mean": round(mean, 6),
                    "std": round(std, 6),
                    "min": round(min(values), 6),
                    "max": round(max(values), 6),
                    "ci95": round(1.96 * std / sqrt(len(values)), 6) if values else 0.0,
                }
            )
    return stats_rows


def _parse_scenario(scenario: str) -> tuple[str, float, int]:
    parts = scenario.split("_")
    return parts[2], int(parts[3]) / 100.0, int(parts[4].removeprefix("seed"))


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
