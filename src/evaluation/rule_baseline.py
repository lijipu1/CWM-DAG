from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baselines.rule_controller import HARD_COUNTER_KEYS
from src.baselines.rule_episode_runner import RuleEpisodeRunner


SCENARIO_NAMES = (
    "rule_low_30_seed7",
    "rule_low_50_seed7",
    "rule_low_80_seed7",
    "rule_medium_30_seed7",
    "rule_medium_50_seed7",
    "rule_medium_80_seed7",
    "rule_high_30_seed7",
    "rule_high_50_seed7",
    "rule_high_80_seed7",
)


def run_rule_baseline_matrix(project_root: Path) -> dict[str, Any]:
    runner = RuleEpisodeRunner(project_root)
    summaries = []
    for scenario in SCENARIO_NAMES:
        config_path = project_root / "configs" / "experiments" / f"{scenario}.yaml"
        summary = runner.run(config_path)
        summary["scenario"] = scenario
        summaries.append(summary)
    output_dir = project_root / "outputs" / "rule_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_aggregate_outputs(output_dir, summaries)
    return {
        "scenario_count": len(summaries),
        "scenarios": summaries,
        "output_dir": str(output_dir),
    }


def write_aggregate_outputs(output_dir: Path, summaries: list[dict[str, Any]]) -> None:
    scenario_rows = [_scenario_row(summary) for summary in summaries]
    _write_csv(
        output_dir / "scenario_summary.csv",
        [
            "scenario",
            "traffic_level",
            "icv_penetration",
            "generated_vehicle_count",
            "departed_vehicle_count",
            "arrived_vehicle_count",
            "unfinished_vehicle_count",
            "throughput",
            "throughput_vph",
            "average_delay",
            "average_waiting_time",
            "maximum_waiting_time",
            "average_queue_length",
            "maximum_queue_length",
            "phase_switch_count",
            "average_candidate_count",
            "average_feasible_candidate_count",
            "grant_utilization_rate",
            "route_error_count",
            "collision_count",
            "teleport_count",
            "deadlock_count",
            "actual_backend",
            "backend_fallback_used",
        ],
        scenario_rows,
    )
    _write_csv(
        output_dir / "hard_constraint_summary.csv",
        ["scenario", *HARD_COUNTER_KEYS, "hard_error_total"],
        [_hard_row(summary) for summary in summaries],
    )
    _write_csv(
        output_dir / "phase_statistics.csv",
        ["scenario", "phase_id", "duration", "utilization_share"],
        _phase_rows(summaries),
    )
    _write_csv(
        output_dir / "grant_statistics.csv",
        [
            "scenario",
            "grant_issued_count",
            "grant_consumed_count",
            "grant_expired_count",
            "grant_utilization_rate",
            "average_grant_to_enter_time",
            "grant_to_exit_time",
        ],
        [_grant_row(summary) for summary in summaries],
    )
    _write_csv(
        output_dir / "hdv_behavior_statistics.csv",
        ["scenario", "PROCEED", "YIELD", "STOP", "FOLLOW", "hdv_extra_stop_count", "hdv_rule_deceleration_count", "hdv_hard_braking_count"],
        [_hdv_row(summary) for summary in summaries],
    )
    _write_csv(
        output_dir / "control_mode_statistics.csv",
        ["scenario", "SUMO_WAIT", "RULE_ENTER", "wait_to_enter_count", "enter_safety_denial_count", "unnecessary_wait_count"],
        [_control_mode_row(summary) for summary in summaries],
    )
    _plot_by_traffic(output_dir / "traffic_level_vs_delay.png", summaries, "average_delay", "Average Delay")
    _plot_by_traffic(output_dir / "traffic_level_vs_throughput.png", summaries, "throughput_vph", "Throughput vph")
    _plot_by_penetration(output_dir / "penetration_vs_delay.png", summaries, "average_delay", "Average Delay")
    _plot_phase_utilization(output_dir / "phase_utilization.png", summaries)
    _plot_by_penetration(output_dir / "grant_utilization.png", summaries, "grant_utilization_rate", "Grant Utilization")
    _plot_direction_wait(output_dir / "direction_waiting_time.png", summaries)


def _scenario_row(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario": summary["scenario"],
        "traffic_level": _traffic_level(summary["scenario"]),
        "icv_penetration": _penetration(summary["scenario"]),
        "generated_vehicle_count": summary["generated_vehicle_count"],
        "departed_vehicle_count": summary["departed_vehicle_count"],
        "arrived_vehicle_count": summary["arrived_vehicle_count"],
        "unfinished_vehicle_count": summary["unfinished_vehicle_count"],
        "throughput": summary["throughput"],
        "throughput_vph": round(float(summary["throughput_vph"]), 6),
        "average_delay": round(float(summary["average_delay"]), 6),
        "average_waiting_time": round(float(summary["average_waiting_time"]), 6),
        "maximum_waiting_time": round(float(summary["maximum_waiting_time"]), 6),
        "average_queue_length": round(float(summary["average_queue_length"]), 6),
        "maximum_queue_length": summary["maximum_queue_length"],
        "phase_switch_count": summary["phase_switch_count"],
        "average_candidate_count": round(float(summary["average_candidate_count"]), 6),
        "average_feasible_candidate_count": round(float(summary["average_feasible_candidate_count"]), 6),
        "grant_utilization_rate": round(float(summary["grant_utilization_rate"]), 6),
        "route_error_count": summary["route_error_count"],
        "collision_count": summary["collision_count"],
        "teleport_count": summary["teleport_count"],
        "deadlock_count": summary["deadlock_count"],
        "actual_backend": summary["actual_backend"],
        "backend_fallback_used": summary["backend_fallback_used"],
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


def _phase_rows(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for summary in summaries:
        total = sum(float(value) for value in summary.get("phase_utilization", {}).values())
        for phase_id, duration in summary.get("phase_utilization", {}).items():
            rows.append(
                {
                    "scenario": summary["scenario"],
                    "phase_id": phase_id,
                    "duration": round(float(duration), 6),
                    "utilization_share": round(float(duration) / total, 6) if total else 0.0,
                }
            )
    return rows


def _grant_row(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario": summary["scenario"],
        "grant_issued_count": summary["grant_issued_count"],
        "grant_consumed_count": summary["grant_consumed_count"],
        "grant_expired_count": summary["grant_expired_count"],
        "grant_utilization_rate": round(float(summary["grant_utilization_rate"]), 6),
        "average_grant_to_enter_time": round(float(summary["average_grant_to_enter_time"]), 6),
        "grant_to_exit_time": round(float(summary["grant_to_exit_time"]), 6),
    }


def _hdv_row(summary: dict[str, Any]) -> dict[str, Any]:
    counts = summary.get("hdv_action_counts", {})
    return {
        "scenario": summary["scenario"],
        "PROCEED": counts.get("PROCEED", 0),
        "YIELD": counts.get("YIELD", 0),
        "STOP": counts.get("STOP", 0),
        "FOLLOW": counts.get("FOLLOW", 0),
        "hdv_extra_stop_count": summary.get("hdv_extra_stop_count", 0),
        "hdv_rule_deceleration_count": summary.get("hdv_rule_deceleration_count", 0),
        "hdv_hard_braking_count": summary.get("hdv_hard_braking_count", 0),
    }


def _control_mode_row(summary: dict[str, Any]) -> dict[str, Any]:
    counts = summary.get("icv_control_mode_counts", {})
    return {
        "scenario": summary["scenario"],
        "SUMO_WAIT": counts.get("SUMO_WAIT", 0),
        "RULE_ENTER": counts.get("RULE_ENTER", 0),
        "wait_to_enter_count": summary.get("wait_to_enter_count", 0),
        "enter_safety_denial_count": summary.get("enter_safety_denial_count", 0),
        "unnecessary_wait_count": summary.get("unnecessary_wait_count", 0),
    }


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _plot_by_traffic(path: Path, summaries: list[dict[str, Any]], metric: str, ylabel: str) -> None:
    levels = ["low", "medium", "high"]
    values = []
    for level in levels:
        rows = [summary for summary in summaries if _traffic_level(summary["scenario"]) == level]
        values.append(sum(float(row[metric]) for row in rows) / len(rows))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(levels, values, marker="o")
    ax.set_xlabel("Traffic Level")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_by_penetration(path: Path, summaries: list[dict[str, Any]], metric: str, ylabel: str) -> None:
    penetrations = [0.3, 0.5, 0.8]
    values = []
    for penetration in penetrations:
        rows = [summary for summary in summaries if abs(_penetration(summary["scenario"]) - penetration) < 1e-9]
        values.append(sum(float(row[metric]) for row in rows) / len(rows))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([30, 50, 80], values, marker="o")
    ax.set_xlabel("ICV Penetration (%)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_phase_utilization(path: Path, summaries: list[dict[str, Any]]) -> None:
    values = [len(summary.get("phase_utilization", {})) for summary in summaries]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([summary["scenario"].replace("rule_", "") for summary in summaries], values)
    ax.set_ylabel("Used Phase Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_direction_wait(path: Path, summaries: list[dict[str, Any]]) -> None:
    directions = ["E", "S", "W", "N"]
    values = [
        sum(float(summary.get("direction_maximum_wait", {}).get(direction, 0.0)) for summary in summaries)
        / len(summaries)
        for direction in directions
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(directions, values)
    ax.set_xlabel("Approach")
    ax.set_ylabel("Maximum Waiting Time")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _traffic_level(scenario: str) -> str:
    return scenario.split("_")[1]


def _penetration(scenario: str) -> float:
    return int(scenario.split("_")[2]) / 100.0
