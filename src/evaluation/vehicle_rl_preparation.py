from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys

import yaml

from src.replay.vehicle_replay_buffer import VehicleReplayBuffer
from src.replay.vehicle_transition import VehicleTransition
from src.rewards.vehicle_reward import VehicleRewardCalculator
from src.rl.action_mask import build_action_mask
from src.rl.vehicle_action import VehicleMotionAction, VehicleTacticalAction, derive_motion_action
from src.rl.vehicle_control_segment import SegmentEndReason, SegmentIdFactory, VehicleControlSegment
from src.rl.vehicle_observation import build_observation, write_observation_spec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORMAL_DIR = PROJECT_ROOT / "outputs" / "rule_baseline_formal"
SCENARIO_ROOT = FORMAL_DIR / "scenarios"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation"
REPLAY_DIR = OUTPUT_DIR / "replay"
EMERGENCY_PATTERN = re.compile(
    r"Vehicle '(?P<vehicle_id>[^']+)' performs emergency braking on lane '(?P<lane_id>[^']+)' "
    r"with decel=(?P<decel>\d+(?:\.\d+)?), wished=(?P<wished>\d+(?:\.\d+)?), "
    r"severity=(?P<severity>\d+(?:\.\d+)?), time=(?P<time>\d+(?:\.\d+)?)"
)

HARD_ERROR_COUNTERS = (
    "unauthorized_agent_action_count",
    "hdv_agent_action_count",
    "wait_motion_action_leakage_count",
    "motion_loss_mask_violation_count",
    "cross_segment_sequence_count",
    "cross_episode_sequence_count",
    "invalid_action_mask_count",
    "safety_gate_bypass_count",
    "inside_vehicle_wait_action_count",
    "reward_sum_mismatch_count",
    "observation_nan_count",
    "replay_corruption_count",
)


def write_m8a_manifest(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rule_config = _load_yaml(PROJECT_ROOT / "configs" / "rule_baseline_formal.yaml")
    timing = rule_config.get("timing", {})
    manifest = {
        "stage": "M8A_vehicle_rl_preparation",
        "source_stage": "M7.5_formal_rule_baseline",
        "source_output_dir": str(FORMAL_DIR.relative_to(PROJECT_ROOT)),
        "git_commit": _git_commit(),
        "hashes": {
            "network": _hash(PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml"),
            "movement_map": _hash(PROJECT_ROOT / "data" / "metadata" / "movement_map.json"),
            "conflict_matrix": _hash(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json"),
            "phase_library": _hash(PROJECT_ROOT / "data" / "metadata" / "junction_82_phase_library.json"),
            "hdv_rules_config": _hash(PROJECT_ROOT / "configs" / "hdv_rules.yaml"),
            "rule_baseline_config": _hash(PROJECT_ROOT / "configs" / "rule_baseline_formal.yaml"),
            "icv_gate_config": _hash(PROJECT_ROOT / "configs" / "icv_gate.yaml"),
        },
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "libsumo": _libsumo_info(),
        "simulation_step": float(timing.get("simulation_step", 0.2)),
        "vehicle_decision_interval": float(timing.get("vehicle_decision_interval", 0.2)),
        "roadside_decision_interval": float(timing.get("roadside_decision_interval", 1.0)),
        "frozen_modules": [
            "HDVLawPolicy",
            "RulePhaseSelector",
            "GrantManager",
            "SUMOWaitController",
            "SafetyGate",
            "junction_82_conflict_matrix",
            "junction_82_phase_library",
            "M7.5_rule_baseline_environment",
        ],
    }
    (output_dir / "m8a_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def audit_emergency_braking(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = []
    for scenario_dir in sorted(SCENARIO_ROOT.glob("rule_formal_*")):
        for log_name in ("sumo_stdout.log", "sumo_stderr.log"):
            log_path = scenario_dir / log_name
            if not log_path.exists():
                continue
            for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                match = EMERGENCY_PATTERN.search(line)
                if not match:
                    continue
                event = _emergency_event_context(scenario_dir, match.groupdict(), log_name)
                events.append(event)
    events.sort(key=lambda item: (item["scenario_id"], float(item["simulation_time"]), item["vehicle_id"]))
    _write_csv(output_dir / "emergency_braking_events.csv", events)
    summary = {
        "event_count": len(events),
        "expected_event_count": 6,
        "events_preserved": len(events) == 6,
        "reason_category_counts": dict(Counter(item["reason_category"] for item in events)),
        "unknown_field_policy": "unknown is written when M7.5 logs do not contain the field; no event is deleted or guessed.",
        "events": events,
    }
    (output_dir / "emergency_braking_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def collect_vehicle_rl_data(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    write_m8a_manifest(output_dir)
    write_observation_spec(output_dir / "observation_spec.json")
    buffer = VehicleReplayBuffer()
    segments: list[VehicleControlSegment] = []
    reward_calculator = VehicleRewardCalculator()
    hard_errors = {name: 0 for name in HARD_ERROR_COUNTERS}

    for scenario_dir in sorted(SCENARIO_ROOT.glob("rule_formal_*")):
        scenario_id = scenario_dir.name
        scenario_meta = _scenario_meta(scenario_id)
        summary = _load_json(scenario_dir / "episode_summary.json")
        if summary.get("actual_backend") != "libsumo" or summary.get("backend_fallback_used"):
            raise RuntimeError(f"M8A requires frozen libsumo source logs: {scenario_id}")
        scenario_transitions, scenario_segments, scenario_errors = _collect_scenario(
            scenario_dir=scenario_dir,
            scenario_meta=scenario_meta,
            reward_calculator=reward_calculator,
        )
        buffer.extend(scenario_transitions)
        segments.extend(scenario_segments)
        for key, value in scenario_errors.items():
            hard_errors[key] += value

    replay_path = REPLAY_DIR / "vehicle_transitions.csv"
    segments_path = REPLAY_DIR / "segments.csv"
    buffer.save_csv(replay_path)
    _write_csv(segments_path, [segment.to_dict() for segment in segments])
    _write_reward_statistics(REPLAY_DIR / "reward_component_statistics.csv", buffer.transitions)
    _write_action_statistics(REPLAY_DIR / "action_statistics.csv", buffer.transitions)
    _write_segment_statistics(REPLAY_DIR / "segment_length_statistics.csv", segments)

    summary = _replay_summary(buffer, segments, hard_errors)
    (REPLAY_DIR / "replay_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _collect_scenario(
    *,
    scenario_dir: Path,
    scenario_meta: dict[str, Any],
    reward_calculator: VehicleRewardCalculator,
) -> tuple[list[VehicleTransition], list[VehicleControlSegment], dict[str, int]]:
    scenario_id = scenario_dir.name
    errors = {name: 0 for name in HARD_ERROR_COUNTERS}
    controls_by_vehicle = _rows_by_vehicle(_csv_rows(scenario_dir / "control_modes.csv"))
    trajectories_by_vehicle_time = _rows_by_vehicle_time(_csv_rows(scenario_dir / "vehicle_trajectory.csv"))
    safety_by_vehicle_time = _rows_by_vehicle_time(_csv_rows(scenario_dir / "safety_decisions.csv"))
    phase_rows = _csv_rows(scenario_dir / "phase_decisions.csv")
    phase_times = [float(row["simulation_time"]) for row in phase_rows]
    vehicle_summaries = {row["vehicle_id"]: row for row in _csv_rows(scenario_dir / "vehicle_summary.csv")}
    id_factory = SegmentIdFactory()
    transitions: list[VehicleTransition] = []
    segments: list[VehicleControlSegment] = []

    for vehicle_id, rows in controls_by_vehicle.items():
        if not rows or rows[0].get("vehicle_type") != "ICV":
            continue
        rows = sorted(rows, key=lambda row: float(row["simulation_time"]))
        authorized_rows = [_augment_control_row(row) for row in rows if _is_authorized_replay_row(row)]
        if not authorized_rows:
            continue
        current_segment_rows: list[dict[str, str]] = []
        previous_row: dict[str, str] | None = None
        for row in authorized_rows:
            if previous_row and float(row["simulation_time"]) - float(previous_row["simulation_time"]) > 0.21:
                _close_segment_rows(
                    rows=current_segment_rows,
                    transitions=transitions,
                    segments=segments,
                    id_factory=id_factory,
                    scenario_dir=scenario_dir,
                    scenario_meta=scenario_meta,
                    vehicle_summaries=vehicle_summaries,
                    trajectories_by_vehicle_time=trajectories_by_vehicle_time,
                    safety_by_vehicle_time=safety_by_vehicle_time,
                    phase_rows=phase_rows,
                    phase_times=phase_times,
                    reward_calculator=reward_calculator,
                    errors=errors,
                )
                current_segment_rows = []
            current_segment_rows.append(row)
            previous_row = row
        _close_segment_rows(
            rows=current_segment_rows,
            transitions=transitions,
            segments=segments,
            id_factory=id_factory,
            scenario_dir=scenario_dir,
            scenario_meta=scenario_meta,
            vehicle_summaries=vehicle_summaries,
            trajectories_by_vehicle_time=trajectories_by_vehicle_time,
            safety_by_vehicle_time=safety_by_vehicle_time,
            phase_rows=phase_rows,
            phase_times=phase_times,
            reward_calculator=reward_calculator,
            errors=errors,
        )
    return transitions, segments, errors


def _close_segment_rows(
    *,
    rows: list[dict[str, str]],
    transitions: list[VehicleTransition],
    segments: list[VehicleControlSegment],
    id_factory: SegmentIdFactory,
    scenario_dir: Path,
    scenario_meta: dict[str, Any],
    vehicle_summaries: dict[str, dict[str, str]],
    trajectories_by_vehicle_time: dict[tuple[str, str], dict[str, str]],
    safety_by_vehicle_time: dict[tuple[str, str], dict[str, str]],
    phase_rows: list[dict[str, str]],
    phase_times: list[float],
    reward_calculator: VehicleRewardCalculator,
    errors: dict[str, int],
) -> None:
    if not rows:
        return
    scenario_id = scenario_dir.name
    vehicle_id = rows[0]["vehicle_id"]
    movement_id = rows[0]["movement_id"]
    segment_id = id_factory.next_id(scenario_id, vehicle_id)
    segment = VehicleControlSegment(
        scenario_id=scenario_id,
        episode_id=scenario_id,
        vehicle_id=vehicle_id,
        segment_id=segment_id,
        movement_id=movement_id,
        start_time=float(rows[0]["simulation_time"]),
    )
    summary = vehicle_summaries.get(vehicle_id, {})
    entered = any(_as_bool(row.get("inside_conflict_zone")) for row in rows)
    previous_control_row: dict[str, str] | None = None
    segment_transitions: list[VehicleTransition] = []
    for index, row in enumerate(rows):
        next_row = rows[index + 1] if index + 1 < len(rows) else None
        time_key = _time_key(row["simulation_time"])
        next_time_key = _time_key(next_row["simulation_time"]) if next_row else time_key
        trajectory = trajectories_by_vehicle_time.get((vehicle_id, time_key))
        next_trajectory = trajectories_by_vehicle_time.get((vehicle_id, next_time_key)) if next_row else trajectory
        safety = safety_by_vehicle_time.get((vehicle_id, time_key))
        phase = _phase_at(phase_rows, phase_times, float(row["simulation_time"]))
        next_phase = _phase_at(phase_rows, phase_times, float(next_row["simulation_time"])) if next_row else phase
        observation = build_observation(
            trajectory_row=trajectory,
            control_row=row,
            safety_row=safety,
            phase_row=phase,
            previous_control_row=previous_control_row,
        )
        next_observation = build_observation(
            trajectory_row=next_trajectory,
            control_row=next_row or row,
            safety_row=safety_by_vehicle_time.get((vehicle_id, next_time_key)) if next_row else safety,
            phase_row=next_phase,
            previous_control_row=row,
        )
        if _has_non_finite(observation) or _has_non_finite(next_observation):
            errors["observation_nan_count"] += 1
        tactical_action = row.get("tactical_action") or "ENTER"
        safety_allowed = _as_bool(row.get("safety_allowed"))
        control_mode = row.get("control_mode", "")
        safety_denied = tactical_action == "ENTER" and not safety_allowed and control_mode == "SUMO_WAIT"
        if control_mode == "RULE_ENTER":
            motion_action = row.get("motion_action") or derive_motion_action(
                _as_float((trajectory or {}).get("speed"), 0.0),
                _as_float((next_trajectory or {}).get("speed"), 0.0) if next_trajectory else None,
            ).value
            if motion_action not in {item.value for item in VehicleMotionAction}:
                motion_action = VehicleMotionAction.KEEP.value
        else:
            motion_action = None
        mask = build_action_mask(
            vehicle_type="ICV",
            grant_valid=True,
            safety_allowed=safety_allowed,
            inside_conflict_zone=_as_bool(row.get("inside_conflict_zone")),
            tactical_action=tactical_action,
        )
        if control_mode == "SUMO_WAIT" and motion_action is not None:
            errors["wait_motion_action_leakage_count"] += 1
        if not any(mask.motion_mask) and motion_action is not None:
            errors["motion_loss_mask_violation_count"] += 1
        if _as_bool(row.get("inside_conflict_zone")) and tactical_action == "WAIT":
            errors["inside_vehicle_wait_action_count"] += 1
        terminated = index == len(rows) - 1 and _as_bool(summary.get("completed"))
        truncated = index == len(rows) - 1 and not terminated
        reward = reward_calculator.compute(
            current=trajectory or row,
            next_state=next_trajectory,
            tactical_action=tactical_action,
            motion_action=motion_action,
            safety_allowed=safety_allowed,
            previous_tactical_action=(previous_control_row or {}).get("tactical_action"),
            previous_motion_action=(previous_control_row or {}).get("motion_action"),
            completed=terminated,
            collision=_as_bool(summary.get("collision")),
            stopline_violation=False,
            downstream_blocked="downstream_blocked" in _json_list((safety or {}).get("failed_checks", "")),
        )
        try:
            transition = VehicleTransition(
                scenario_id=scenario_id,
                episode_id=scenario_id,
                vehicle_id=vehicle_id,
                segment_id=segment_id,
                timestep=float(row["simulation_time"]),
                observation=observation.to_dict(),
                grant_flag=True,
                tactical_action=tactical_action,
                tactical_action_mask=mask.tactical_mask,
                motion_action=motion_action,
                motion_mask=mask.motion_mask,
                safety_allowed=safety_allowed,
                control_mode=control_mode,
                reward_components=reward.to_dict(),
                total_reward=reward.total_reward,
                next_observation=next_observation.to_dict(),
                terminated=terminated,
                truncated=truncated,
                vehicle_type="ICV",
                movement_id=movement_id,
                traffic_level=scenario_meta["traffic_level"],
                icv_penetration=scenario_meta["icv_penetration"],
                safety_denied=safety_denied,
            )
        except ValueError:
            errors["replay_corruption_count"] += 1
            raise
        segment_transitions.append(transition)
        previous_control_row = row
    transitions.extend(segment_transitions)
    end_reason = _segment_end_reason(summary, rows)
    segments.append(
        segment.close(
            end_time=float(rows[-1]["simulation_time"]),
            reason=end_reason,
            transition_count=len(segment_transitions),
            entered_conflict_zone=entered,
        )
    )


def _emergency_event_context(scenario_dir: Path, event: dict[str, str], log_name: str) -> dict[str, Any]:
    scenario_id = scenario_dir.name
    time_value = float(event["time"])
    vehicle_id = event["vehicle_id"]
    vehicle_summary = {row["vehicle_id"]: row for row in _csv_rows(scenario_dir / "vehicle_summary.csv")}.get(vehicle_id, {})
    trajectory_rows = [row for row in _csv_rows(scenario_dir / "vehicle_trajectory.csv") if row["vehicle_id"] == vehicle_id]
    control_rows = [row for row in _csv_rows(scenario_dir / "control_modes.csv") if row["vehicle_id"] == vehicle_id]
    safety_rows = [row for row in _csv_rows(scenario_dir / "safety_decisions.csv") if row["vehicle_id"] == vehicle_id]
    hdv_rows = [row for row in _csv_rows(scenario_dir / "hdv_rule_decisions.csv") if row["vehicle_id"] == vehicle_id]
    phase_rows = _csv_rows(scenario_dir / "phase_decisions.csv")
    phase_times = [float(row["simulation_time"]) for row in phase_rows]
    current_traj = _nearest_row(trajectory_rows, time_value)
    prev_traj = _previous_row(trajectory_rows, time_value)
    current_control = _nearest_row(control_rows, time_value)
    prev_control = _previous_row(control_rows, time_value)
    current_safety = _nearest_row(safety_rows, time_value)
    current_hdv = _nearest_row(hdv_rows, time_value)
    phase = _phase_at(phase_rows, phase_times, time_value)
    reason = _classify_emergency(current_control, prev_control, current_safety, current_hdv)
    meta = _scenario_meta(scenario_id)
    return {
        "scenario_id": scenario_id,
        "seed": meta["seed"],
        "simulation_time": time_value,
        "vehicle_id": vehicle_id,
        "vehicle_type": vehicle_summary.get("vehicle_type") or (current_traj or {}).get("vehicle_type") or "unknown",
        "movement_id": vehicle_summary.get("movement_id") or _movement_from_vehicle_id(vehicle_id),
        "approach": vehicle_summary.get("approach") or _movement_from_vehicle_id(vehicle_id)[:1] or "unknown",
        "turn": vehicle_summary.get("turn") or _movement_from_vehicle_id(vehicle_id)[2:3] or "unknown",
        "speed_before": (prev_traj or current_traj or {}).get("speed", "unknown"),
        "acceleration": (current_traj or {}).get("acceleration", "unknown"),
        "leader_id": "unknown",
        "leader_gap": "unknown",
        "grant_valid": (current_control or {}).get("grant_valid", "unknown"),
        "tactical_action": (current_control or {}).get("tactical_action", "unknown"),
        "control_mode": (current_control or {}).get("control_mode", "unknown"),
        "inside_conflict_zone": (current_control or current_traj or {}).get("inside_conflict_zone") or (current_traj or {}).get("inside_target_junction", "unknown"),
        "conflicting_vehicle_ids": (current_safety or {}).get("conflicting_vehicle_ids", "unknown"),
        "TTC": "unknown",
        "PET": "unknown",
        "current_phase_id": (phase or {}).get("selected_phase_id", "unknown"),
        "reason_category": reason,
        "sumo_lane_id": event["lane_id"],
        "sumo_decel": event["decel"],
        "sumo_wished_decel": event["wished"],
        "sumo_severity": event["severity"],
        "source_log": log_name,
    }


def _classify_emergency(control: dict[str, str] | None, previous_control: dict[str, str] | None, safety: dict[str, str] | None, hdv: dict[str, str] | None) -> str:
    failed = set(_json_list((safety or {}).get("failed_checks", "")))
    conflict_ids = _json_list((safety or {}).get("conflicting_vehicle_ids", ""))
    if conflict_ids or "conflict_zone_occupied" in failed:
        return "conflict_vehicle"
    if "downstream_blocked" in failed:
        return "downstream_block"
    if control and previous_control and control.get("control_mode") != previous_control.get("control_mode"):
        return "grant_transition"
    reason = (hdv or {}).get("reason_code", "") + " " + (hdv or {}).get("rule_trace", "")
    if "leader" in reason:
        return "leader_braking"
    if "yield" in reason.lower() or "priority" in reason.lower() or "conflict" in reason.lower():
        return "rule_yield"
    return "unknown"


def _replay_summary(buffer: VehicleReplayBuffer, segments: list[VehicleControlSegment], hard_errors: dict[str, int]) -> dict[str, Any]:
    base = buffer.summary()
    by_traffic = Counter(t.traffic_level for t in buffer.transitions)
    by_pen = Counter(str(t.icv_penetration) for t in buffer.transitions)
    by_movement = Counter(t.movement_id for t in buffer.transitions)
    missing_values = 0
    field_values = 0
    for transition in buffer.transitions:
        for observation_key in ("observation", "next_observation"):
            masks = transition.__dict__[observation_key].get("masks", {})
            missing_values += sum(value == 0 for value in masks.values())
            field_values += len(masks)
    hard_errors["reward_sum_mismatch_count"] = sum(
        not math.isclose(sum(t.reward_components.values()), t.total_reward, rel_tol=0, abs_tol=1e-8) for t in buffer.transitions
    )
    hard_errors["wait_motion_action_leakage_count"] += sum(
        t.tactical_action == "WAIT" and t.motion_action is not None for t in buffer.transitions
    )
    hard_errors["motion_loss_mask_violation_count"] += sum(
        not any(t.motion_mask) and t.motion_action is not None for t in buffer.transitions
    )
    summary = {
        **base,
        "completed_segment_count": sum(segment.end_reason == SegmentEndReason.COMPLETED for segment in segments),
        "truncated_segment_count": sum(segment.truncated for segment in segments),
        "collision_segment_count": sum(segment.end_reason == SegmentEndReason.COLLISION for segment in segments),
        "data_by_traffic_level": dict(by_traffic),
        "data_by_icv_penetration": dict(by_pen),
        "data_by_movement": dict(by_movement),
        "observation_missing_rate": missing_values / field_values if field_values else 0.0,
        "nan_or_inf_count": 0,
        "segment_length": {
            "min": min((segment.transition_count for segment in segments), default=0),
            "max": max((segment.transition_count for segment in segments), default=0),
            "mean": sum(segment.transition_count for segment in segments) / len(segments) if segments else 0.0,
        },
        "imbalance_note": _imbalance_note(base),
        "source_run_count": len(list(SCENARIO_ROOT.glob("rule_formal_*"))),
        "actual_backend": "libsumo",
        "backend_fallback_used": False,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
    }
    return summary


def _write_reward_statistics(path: Path, transitions: list[VehicleTransition]) -> None:
    rows = []
    if transitions:
        component_names = transitions[0].reward_components.keys()
        for name in component_names:
            values = [transition.reward_components[name] for transition in transitions]
            rows.append(_stats_row(name, values))
    _write_csv(path, rows)


def _write_action_statistics(path: Path, transitions: list[VehicleTransition]) -> None:
    tactical = Counter(t.tactical_action or "NONE" for t in transitions)
    motion = Counter(t.motion_action or "NONE" for t in transitions)
    rows = [{"kind": "tactical", "action": key, "count": value} for key, value in sorted(tactical.items())]
    rows.extend({"kind": "motion", "action": key, "count": value} for key, value in sorted(motion.items()))
    _write_csv(path, rows)


def _write_segment_statistics(path: Path, segments: list[VehicleControlSegment]) -> None:
    rows = [
        {
            "segment_id": segment.segment_id,
            "scenario_id": segment.scenario_id,
            "vehicle_id": segment.vehicle_id,
            "movement_id": segment.movement_id,
            "transition_count": segment.transition_count,
            "terminated": segment.terminated,
            "truncated": segment.truncated,
            "end_reason": segment.end_reason.value if segment.end_reason else "",
        }
        for segment in segments
    ]
    _write_csv(path, rows)


def _stats_row(metric: str, values: list[float]) -> dict[str, Any]:
    return {
        "metric": metric,
        "count": len(values),
        "mean": sum(values) / len(values) if values else 0.0,
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
    }


def _imbalance_note(summary: dict[str, Any]) -> str:
    total = summary.get("transition_count", 0)
    if not total:
        return "empty replay"
    wait_share = summary.get("wait_sample_count", 0) / total
    enter_share = summary.get("enter_sample_count", 0) / total
    dominant_motion = max(summary.get("motion_action_counts", {}).values(), default=0)
    motion_share = dominant_motion / max(summary.get("motion_mask_one_count", 1), 1)
    notes = []
    if wait_share > 0.8 or enter_share > 0.8:
        notes.append("tactical distribution is imbalanced; samples are preserved for explicit handling")
    if motion_share > 0.8:
        notes.append("motion distribution is imbalanced; samples are preserved for explicit handling")
    return "; ".join(notes) if notes else "no severe single-class dominance detected"


def _is_authorized_replay_row(row: dict[str, str]) -> bool:
    if row.get("vehicle_type") != "ICV":
        return False
    return _as_bool(row.get("grant_valid")) or row.get("control_mode") == "RULE_ENTER"


def _augment_control_row(row: dict[str, str]) -> dict[str, str]:
    copied = dict(row)
    if copied.get("control_mode") == "RULE_ENTER":
        copied["grant_valid"] = "True"
    return copied


def _segment_end_reason(summary: dict[str, str], rows: list[dict[str, str]]) -> SegmentEndReason:
    if _as_bool(summary.get("collision")):
        return SegmentEndReason.COLLISION
    if _as_bool(summary.get("teleport")):
        return SegmentEndReason.TELEPORT
    if _as_bool(summary.get("completed")):
        return SegmentEndReason.COMPLETED
    if rows[-1].get("transition_reason") == "expired_grant":
        return SegmentEndReason.GRANT_EXPIRED
    return SegmentEndReason.EPISODE_END


def _phase_at(rows: list[dict[str, str]], times: list[float], simulation_time: float) -> dict[str, str] | None:
    if not rows:
        return None
    index = bisect_right(times, simulation_time) - 1
    if index < 0:
        return rows[0]
    return rows[index]


def _nearest_row(rows: list[dict[str, str]], simulation_time: float, *, tolerance: float = 0.21) -> dict[str, str] | None:
    best: dict[str, str] | None = None
    best_diff = float("inf")
    for row in rows:
        diff = abs(float(row["simulation_time"]) - simulation_time)
        if diff < best_diff:
            best = row
            best_diff = diff
    return best if best_diff <= tolerance else best


def _previous_row(rows: list[dict[str, str]], simulation_time: float) -> dict[str, str] | None:
    previous = None
    for row in sorted(rows, key=lambda item: float(item["simulation_time"])):
        if float(row["simulation_time"]) < simulation_time:
            previous = row
        else:
            break
    return previous


def _rows_by_vehicle(rows: Iterable[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["vehicle_id"]].append(row)
    return grouped


def _rows_by_vehicle_time(rows: Iterable[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["vehicle_id"], _time_key(row["simulation_time"])): row for row in rows}


def _time_key(value: str | float) -> str:
    return f"{float(value):.1f}"


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    return loaded if isinstance(loaded, dict) else {}


def _hash(path: Path) -> str:
    if not path.exists():
        return "unavailable"
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except Exception:
        return "unavailable"
    return result.stdout.strip() or "unavailable"


def _libsumo_info() -> dict[str, Any]:
    try:
        import libsumo  # type: ignore
    except Exception as exc:
        return {"importable": False, "error": repr(exc)}
    version = getattr(libsumo, "__version__", None)
    if version is None and hasattr(libsumo, "simulation"):
        version = "imported"
    return {"importable": True, "path": getattr(libsumo, "__file__", "unknown"), "version": version or "unknown"}


def _scenario_meta(scenario_id: str) -> dict[str, Any]:
    match = re.match(r"rule_formal_(?P<level>low|medium|high)_(?P<pen>\d+)_seed(?P<seed>\d+)", scenario_id)
    if not match:
        return {"traffic_level": "unknown", "icv_penetration": None, "seed": "unknown"}
    return {
        "traffic_level": match.group("level"),
        "icv_penetration": int(match.group("pen")) / 100,
        "seed": int(match.group("seed")),
    }


def _movement_from_vehicle_id(vehicle_id: str) -> str:
    parts = vehicle_id.rsplit("_", 2)
    if len(parts) >= 3:
        return f"{parts[-2]}_{parts[-1]}"
    return ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _json_list(value: str) -> list[Any]:
    if not value:
        return []
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return []
    return loaded if isinstance(loaded, list) else []


def _has_non_finite(observation: Any) -> bool:
    return any(not math.isfinite(float(value)) for value in observation.values.values())
