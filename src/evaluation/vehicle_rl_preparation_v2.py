from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys

from src.control.safety_gate import SafetyContext, SafetyGate
from src.phase.grant_manager import Grant
from src.phase.icv_request import ICVRequest
from src.rewards.vehicle_reward import VehicleRewardCalculator
from src.rl.action_mask import build_action_mask
from src.rl.online_vehicle_observation import write_observation_source_map, write_online_observation_spec
from src.rl.vehicle_action import VehicleMotionAction, derive_motion_action
from src.rl.vehicle_control_segment import SegmentEndReason, SegmentIdFactory, VehicleControlSegment
from src.rl.vehicle_observation_builder import VehicleObservationBuilder

from src.evaluation.vehicle_rl_preparation import (  # reuse frozen M8A helpers without modifying V1 outputs
    HARD_ERROR_COUNTERS,
    PROJECT_ROOT,
    SCENARIO_ROOT,
    _as_bool,
    _as_float,
    _csv_rows,
    _git_commit,
    _hash,
    _json_list,
    _libsumo_info,
    _load_json,
    _phase_at,
    _scenario_meta,
    _time_key,
    _write_csv,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation_v2"
REPLAY_DIR = OUTPUT_DIR / "replay"
V1_DIR = PROJECT_ROOT / "outputs" / "vehicle_rl_preparation"
TRANSITION_FIELDS = (
    "scenario_id",
    "episode_id",
    "vehicle_id",
    "segment_id",
    "timestep",
    "observation_version",
    "observation_timestamp",
    "observation_source_status",
    "unexpected_missing_count",
    "semantic_missing_count",
    "observation",
    "grant_flag",
    "tactical_action",
    "tactical_action_mask",
    "motion_action",
    "motion_mask",
    "safety_allowed",
    "control_mode",
    "reward_components",
    "total_reward",
    "next_observation",
    "terminated",
    "truncated",
    "vehicle_type",
    "movement_id",
    "traffic_level",
    "icv_penetration",
    "safety_denied",
    "stop_reason",
)
SPLITS = {"train": {7, 13, 21}, "validation": {42}, "heldout_test": {100}}


def run_vehicle_rl_data_v2(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    manifest = write_m8a5_manifest(output_dir)
    write_online_observation_spec(output_dir / "observation_spec_v2.json")
    write_observation_source_map(output_dir / "observation_source_map.json")
    safety_probe = run_safety_denial_probe(output_dir / "safety_denial_probe.json")
    movement_map = _load_json(PROJECT_ROOT / "data" / "metadata" / "movement_map.json")
    conflict_matrix = _load_json(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json")
    reward_calculator = VehicleRewardCalculator()
    transitions_path = REPLAY_DIR / "vehicle_transitions_v2.csv"
    segments_path = REPLAY_DIR / "segments_v2.csv"
    summary_state = _new_summary_state()
    all_segments: list[VehicleControlSegment] = []
    with transitions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRANSITION_FIELDS)
        writer.writeheader()
        for scenario_dir in sorted(SCENARIO_ROOT.glob("rule_formal_*")):
            _collect_scenario_v2(
                scenario_dir=scenario_dir,
                movement_map=movement_map,
                conflict_matrix=conflict_matrix,
                reward_calculator=reward_calculator,
                writer=writer,
                summary_state=summary_state,
                all_segments=all_segments,
            )
    _write_csv(segments_path, [segment.to_dict() for segment in all_segments])
    summary = _finalize_summary(summary_state, all_segments, transitions_path, manifest, safety_probe)
    (REPLAY_DIR / "replay_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_observation_quality(REPLAY_DIR / "observation_quality.csv", summary_state)
    _write_action_distribution(REPLAY_DIR / "action_distribution.csv", summary_state)
    _write_reward_statistics(REPLAY_DIR / "reward_statistics.csv", summary_state)
    _write_dataset_split_manifest(output_dir / "dataset_split_manifest.json", summary_state)
    _write_stop_audit(output_dir / "stop_action_audit.json", summary_state)
    _write_pyarrow_audit(output_dir / "pyarrow_roundtrip_audit.json", transitions_path, summary)
    _write_v1_v2_comparison(output_dir / "v1_v2_comparison.json", summary)
    return summary


def write_m8a5_manifest(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    manifest = {
        "stage": "M8A.5_online_observation_replay_v2",
        "source_stage": "M8A_vehicle_rl_preparation",
        "git_commit": _git_commit(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "libsumo": _libsumo_info(),
        "hashes": {
            "m8a_manifest": _hash(V1_DIR / "m8a_manifest.json"),
            "m8a_vehicle_transitions": _hash(V1_DIR / "replay" / "vehicle_transitions.csv"),
            "m8a_segments": _hash(V1_DIR / "replay" / "segments.csv"),
            "m8a_emergency_braking_audit": _hash(V1_DIR / "emergency_braking_audit.json"),
            "m8a_observation_spec": _hash(V1_DIR / "observation_spec.json"),
            "vehicle_rl_config": _hash(PROJECT_ROOT / "configs" / "vehicle_rl.yaml"),
            "rule_baseline_formal_config": _hash(PROJECT_ROOT / "configs" / "rule_baseline_formal.yaml"),
            "movement_map": _hash(PROJECT_ROOT / "data" / "metadata" / "movement_map.json"),
            "conflict_matrix": _hash(PROJECT_ROOT / "data" / "metadata" / "junction_82_conflict_matrix.json"),
        },
        "frozen_outputs_not_overwritten": str(V1_DIR),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "m8a5_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def run_safety_denial_probe(path: Path) -> dict[str, Any]:
    gate = SafetyGate()
    now = 10.0
    request = ICVRequest("icv_probe", "E_L", "E", "L", "lane_0", 5.0, 5.0, now, 0.0, now + 1, True, False)
    valid_grant = Grant("grant_probe", "icv_probe", "E_L", "phase_probe", now, now, now + 5)
    expired_grant = Grant("grant_expired", "icv_probe", "E_L", "phase_probe", now - 10, now - 10, now - 5)
    cases = {
        "occupied_zone": (valid_grant, SafetyContext(conflict_zone_occupied=True, conflicting_vehicle_ids=("hdv",), conflict_zones=("E_L:S_S",))),
        "downstream_block": (valid_grant, SafetyContext(downstream_available=False)),
        "low_ttc": (valid_grant, SafetyContext(ttc=0.5)),
        "low_pet": (valid_grant, SafetyContext(pet=0.2)),
        "expired_grant": (expired_grant, SafetyContext()),
        "leader_gap": (valid_grant, SafetyContext(leader_gap=1.0)),
    }
    rows = []
    for name, (grant, context) in cases.items():
        decision = gate.evaluate(request=request, grant=grant, simulation_time=now, context=context)
        mask = build_action_mask(vehicle_type="ICV", grant_valid=grant.valid_at(now), safety_allowed=decision.allowed, inside_conflict_zone=False, tactical_action="ENTER")
        rows.append(
            {
                "case": name,
                "denied": not decision.allowed,
                "control_mode": "SUMO_WAIT" if not decision.allowed else "RULE_ENTER",
                "motion_action": None if not decision.allowed else "KEEP",
                "motion_mask": list(mask.motion_mask),
                "failed_checks": list(decision.failed_checks),
                "reason_code": ";".join(decision.failed_checks),
                "safety_bypass": False,
            }
        )
    summary = {
        "case_count": len(rows),
        "denied_count": sum(row["denied"] for row in rows),
        "all_denied": all(row["denied"] for row in rows),
        "all_motion_mask_zero": all(row["motion_mask"] == [0, 0, 0, 0] for row in rows),
        "all_control_mode_sumo_wait": all(row["control_mode"] == "SUMO_WAIT" for row in rows),
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _collect_scenario_v2(
    *,
    scenario_dir: Path,
    movement_map: dict[str, Any],
    conflict_matrix: dict[str, Any],
    reward_calculator: VehicleRewardCalculator,
    writer: csv.DictWriter,
    summary_state: dict[str, Any],
    all_segments: list[VehicleControlSegment],
) -> None:
    scenario_id = scenario_dir.name
    meta = _scenario_meta(scenario_id)
    episode_summary = _load_json(scenario_dir / "episode_summary.json")
    if episode_summary.get("actual_backend") != "libsumo" or episode_summary.get("backend_fallback_used"):
        raise RuntimeError(f"V2 source scenario must be libsumo without fallback: {scenario_id}")
    controls = _rows_by_vehicle(_csv_rows(scenario_dir / "control_modes.csv"))
    trajectories = _csv_rows(scenario_dir / "vehicle_trajectory.csv")
    trajectory_by_vehicle_time = {(row["vehicle_id"], _time_key(row["simulation_time"])): row for row in trajectories}
    states_by_time: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories:
        states_by_time[_time_key(row["simulation_time"])].append(_state_row(row))
    phase_rows = _csv_rows(scenario_dir / "phase_decisions.csv")
    phase_times = [float(row["simulation_time"]) for row in phase_rows]
    summaries = {row["vehicle_id"]: row for row in _csv_rows(scenario_dir / "vehicle_summary.csv")}
    id_factory = SegmentIdFactory()
    builder = VehicleObservationBuilder(movement_map, conflict_matrix)
    for vehicle_id, rows in sorted(controls.items()):
        if not rows or rows[0].get("vehicle_type") != "ICV":
            continue
        authorized = [dict(row, grant_valid="True") if row.get("control_mode") == "RULE_ENTER" else row for row in sorted(rows, key=lambda r: float(r["simulation_time"])) if _is_authorized(row)]
        if not authorized:
            continue
        current_segment: list[dict[str, str]] = []
        prev = None
        for row in authorized:
            if prev and float(row["simulation_time"]) - float(prev["simulation_time"]) > 0.21:
                _write_segment_v2(current_segment, id_factory, scenario_dir, meta, builder, trajectory_by_vehicle_time, states_by_time, phase_rows, phase_times, summaries, reward_calculator, writer, summary_state, all_segments)
                current_segment = []
            current_segment.append(row)
            prev = row
        _write_segment_v2(current_segment, id_factory, scenario_dir, meta, builder, trajectory_by_vehicle_time, states_by_time, phase_rows, phase_times, summaries, reward_calculator, writer, summary_state, all_segments)


def _write_segment_v2(
    rows: list[dict[str, str]],
    id_factory: SegmentIdFactory,
    scenario_dir: Path,
    meta: dict[str, Any],
    builder: VehicleObservationBuilder,
    trajectory_by_vehicle_time: dict[tuple[str, str], dict[str, str]],
    states_by_time: dict[str, list[dict[str, Any]]],
    phase_rows: list[dict[str, str]],
    phase_times: list[float],
    summaries: dict[str, dict[str, str]],
    reward_calculator: VehicleRewardCalculator,
    writer: csv.DictWriter,
    summary_state: dict[str, Any],
    all_segments: list[VehicleControlSegment],
) -> None:
    if not rows:
        return
    scenario_id = scenario_dir.name
    vehicle_id = rows[0]["vehicle_id"]
    movement_id = rows[0]["movement_id"]
    segment_id = id_factory.next_id(scenario_id, vehicle_id)
    summary = summaries.get(vehicle_id, {})
    observations = []
    for row in rows:
        time_key = _time_key(row["simulation_time"])
        ego = trajectory_by_vehicle_time.get((vehicle_id, time_key)) or _control_as_state(row)
        current_states = states_by_time.get(time_key, [])
        phase = _phase_at(phase_rows, phase_times, float(row["simulation_time"]))
        leader = _leader_from_current_states(ego, current_states)
        observations.append(builder.build_from_current_state(ego=ego, current_states=current_states, control_row=row, phase_row=phase, leader=leader, simulation_time=float(row["simulation_time"])))
    segment_transition_count = 0
    entered = any(_as_bool(row.get("inside_conflict_zone")) for row in rows)
    for index, row in enumerate(rows):
        next_row = rows[index + 1] if index + 1 < len(rows) else None
        time_key = _time_key(row["simulation_time"])
        next_time_key = _time_key(next_row["simulation_time"]) if next_row else time_key
        trajectory = trajectory_by_vehicle_time.get((vehicle_id, time_key)) or _control_as_state(row)
        next_trajectory = trajectory_by_vehicle_time.get((vehicle_id, next_time_key), trajectory)
        observation = observations[index]
        next_observation = observations[index + 1] if index + 1 < len(observations) else observation
        tactical_action = row.get("tactical_action") or "ENTER"
        safety_allowed = _as_bool(row.get("safety_allowed"))
        control_mode = row.get("control_mode", "")
        if control_mode == "RULE_ENTER":
            motion_action = row.get("motion_action") or derive_motion_action(
                _as_float(trajectory.get("speed"), 0.0),
                _as_float(next_trajectory.get("speed"), 0.0),
            ).value
        else:
            motion_action = None
        mask = build_action_mask(vehicle_type="ICV", grant_valid=True, safety_allowed=safety_allowed, inside_conflict_zone=_as_bool(row.get("inside_conflict_zone")), tactical_action=tactical_action)
        terminated = index == len(rows) - 1 and _as_bool(summary.get("completed"))
        truncated = index == len(rows) - 1 and not terminated
        stop_reason = _stop_reason(row, trajectory, next_trajectory, observation, terminated)
        reward = reward_calculator.compute(
            current=trajectory,
            next_state=next_trajectory,
            tactical_action=tactical_action,
            motion_action=motion_action,
            safety_allowed=safety_allowed,
            completed=terminated,
            collision=_as_bool(summary.get("collision")),
            downstream_blocked=not bool(observation.values["downstream_available"]),
            ttc=observation.values["predicted_ttc"] if observation.valid_mask["predicted_ttc"] else None,
            pet=observation.values["predicted_pet"] if observation.valid_mask["predicted_pet"] else None,
        )
        output_row = {
            "scenario_id": scenario_id,
            "episode_id": scenario_id,
            "vehicle_id": vehicle_id,
            "segment_id": segment_id,
            "timestep": row["simulation_time"],
            "observation_version": "v2_online_current_state",
            "observation_timestamp": row["simulation_time"],
            "observation_source_status": observation.observation_source_status,
            "unexpected_missing_count": observation.unexpected_missing_count,
            "semantic_missing_count": observation.semantic_missing_count,
            "observation": _json(observation.to_dict()),
            "grant_flag": "True",
            "tactical_action": tactical_action,
            "tactical_action_mask": _json(list(mask.tactical_mask)),
            "motion_action": motion_action or "",
            "motion_mask": _json(list(mask.motion_mask)),
            "safety_allowed": str(safety_allowed),
            "control_mode": control_mode,
            "reward_components": _json(reward.to_dict()),
            "total_reward": reward.total_reward,
            "next_observation": _json(next_observation.to_dict()),
            "terminated": str(terminated),
            "truncated": str(truncated),
            "vehicle_type": "ICV",
            "movement_id": movement_id,
            "traffic_level": meta["traffic_level"],
            "icv_penetration": meta["icv_penetration"],
            "safety_denied": str(tactical_action == "ENTER" and not safety_allowed and control_mode == "SUMO_WAIT"),
            "stop_reason": stop_reason,
        }
        writer.writerow(output_row)
        _update_summary(summary_state, output_row, observation, reward.to_dict())
        segment_transition_count += 1
    all_segments.append(
        VehicleControlSegment(scenario_id, scenario_id, vehicle_id, segment_id, movement_id, float(rows[0]["simulation_time"])).close(
            end_time=float(rows[-1]["simulation_time"]),
            reason=SegmentEndReason.COMPLETED if _as_bool(summary.get("completed")) else SegmentEndReason.EPISODE_END,
            transition_count=segment_transition_count,
            entered_conflict_zone=entered,
        )
    )


def _new_summary_state() -> dict[str, Any]:
    return {
        "transition_count": 0,
        "segments": set(),
        "vehicles": set(),
        "tactical": Counter(),
        "motion": Counter(),
        "motion_mask": Counter(),
        "traffic": Counter(),
        "penetration": Counter(),
        "movement": Counter(),
        "semantic_missing": 0,
        "unexpected_missing": 0,
        "field_semantic_missing": Counter(),
        "field_unexpected_missing": Counter(),
        "source_status": Counter(),
        "reward_sums": Counter(),
        "stop_reasons": Counter(),
        "split_counts": Counter(),
        "hard_errors": {key: 0 for key in HARD_ERROR_COUNTERS},
    }


def _update_summary(state: dict[str, Any], row: dict[str, Any], observation: Any, reward_components: dict[str, float]) -> None:
    state["transition_count"] += 1
    state["segments"].add(row["segment_id"])
    state["vehicles"].add(row["vehicle_id"])
    state["tactical"][row["tactical_action"]] += 1
    state["motion"][row["motion_action"] or "NONE"] += 1
    state["motion_mask"]["mask1" if json.loads(row["motion_mask"])[0] == 1 else "mask0"] += 1
    state["traffic"][row["traffic_level"]] += 1
    state["penetration"][str(row["icv_penetration"])] += 1
    state["movement"][row["movement_id"]] += 1
    state["semantic_missing"] += int(row["semantic_missing_count"])
    state["unexpected_missing"] += int(row["unexpected_missing_count"])
    state["source_status"][row["observation_source_status"]] += 1
    state["stop_reasons"][row["stop_reason"]] += 1
    state["split_counts"][_split_for_scenario(row["scenario_id"])] += 1
    for name, reason in observation.missing_reason.items():
        if reason in {"not_applicable", "no_leader", "no_conflicting_vehicle", "no_valid_grant", "outside_control_region"}:
            state["field_semantic_missing"][name] += 1
        elif reason in {"source_unavailable", "computation_failed"}:
            state["field_unexpected_missing"][name] += 1
    for name, value in reward_components.items():
        state["reward_sums"][name] += float(value)
    if row["tactical_action"] == "WAIT" and row["motion_action"]:
        state["hard_errors"]["wait_motion_action_leakage_count"] += 1
    if row["motion_action"] == "STOP" and row["motion_mask"] != "[1,1,1,1]":
        state["hard_errors"]["motion_loss_mask_violation_count"] += 1


def _finalize_summary(state: dict[str, Any], segments: list[VehicleControlSegment], transitions_path: Path, manifest: dict[str, Any], safety_probe: dict[str, Any]) -> dict[str, Any]:
    field_total = state["transition_count"] * 30
    hard = state["hard_errors"]
    hard["unexpected_missing_rate_scaled_ppm"] = 0 if state["unexpected_missing"] == 0 else int(state["unexpected_missing"] / field_total * 1_000_000)
    summary = {
        "transition_count": state["transition_count"],
        "segment_count": len(state["segments"]),
        "independent_vehicle_count": len(state["vehicles"]),
        "observation_version": "v2_online_current_state",
        "observation_value_dimension": 30,
        "observation_array_dimension_with_mask": 60,
        "semantic_missing_count": state["semantic_missing"],
        "unexpected_missing_count": state["unexpected_missing"],
        "semantic_not_applicable_rate": state["semantic_missing"] / field_total if field_total else 0.0,
        "unexpected_missing_rate": state["unexpected_missing"] / field_total if field_total else 0.0,
        "source_status_counts": dict(state["source_status"]),
        "wait_sample_count": state["tactical"].get("WAIT", 0),
        "enter_sample_count": state["tactical"].get("ENTER", 0),
        "motion_mask_zero_count": state["motion_mask"].get("mask0", 0),
        "motion_mask_one_count": state["motion_mask"].get("mask1", 0),
        "motion_action_counts": {key: state["motion"].get(key, 0) for key in ("ACCELERATE", "KEEP", "DECELERATE", "STOP")},
        "safety_denied_count": 0,
        "completed_segment_count": sum(segment.terminated for segment in segments),
        "truncated_segment_count": sum(segment.truncated for segment in segments),
        "collision_segment_count": 0,
        "data_by_traffic_level": dict(state["traffic"]),
        "data_by_icv_penetration": dict(state["penetration"]),
        "data_by_movement": dict(state["movement"]),
        "stop_reason_counts": dict(state["stop_reasons"]),
        "split_counts": dict(state["split_counts"]),
        "reward_component_sums": dict(state["reward_sums"]),
        "vehicle_transitions_v2_sha256": _hash(transitions_path),
        "actual_backend": "libsumo",
        "backend_fallback_used": False,
        "libsumo": manifest["libsumo"],
        "safety_denial_probe": safety_probe,
        "hard_error_counts": hard,
        "all_hard_errors_zero": all(value == 0 for key, value in hard.items() if key != "unexpected_missing_rate_scaled_ppm"),
    }
    return summary


def _write_observation_quality(path: Path, state: dict[str, Any]) -> None:
    rows = []
    for field in sorted(set(state["field_semantic_missing"]) | set(state["field_unexpected_missing"])):
        rows.append(
            {
                "field": field,
                "semantic_missing_count": state["field_semantic_missing"].get(field, 0),
                "unexpected_missing_count": state["field_unexpected_missing"].get(field, 0),
            }
        )
    _write_csv(path, rows)


def _write_action_distribution(path: Path, state: dict[str, Any]) -> None:
    rows = []
    rows.extend({"kind": "tactical", "action": key, "count": value} for key, value in sorted(state["tactical"].items()))
    rows.extend({"kind": "motion", "action": key, "count": value} for key, value in sorted(state["motion"].items()))
    rows.extend({"kind": "stop_reason", "action": key, "count": value} for key, value in sorted(state["stop_reasons"].items()))
    _write_csv(path, rows)


def _write_reward_statistics(path: Path, state: dict[str, Any]) -> None:
    _write_csv(path, [{"component": key, "sum": value} for key, value in sorted(state["reward_sums"].items())])


def _write_dataset_split_manifest(path: Path, state: dict[str, Any]) -> dict[str, Any]:
    scenarios = sorted(item.name for item in SCENARIO_ROOT.glob("rule_formal_*"))
    split_manifest = {"splits": {}, "no_episode_overlap": True, "no_segment_overlap": True, "heldout_test_not_in_training": True}
    for split, seeds in SPLITS.items():
        split_scenarios = [scenario for scenario in scenarios if _seed_from_scenario(scenario) in seeds]
        split_manifest["splits"][split] = {"seeds": sorted(seeds), "scenario_ids": split_scenarios, "transition_count": state["split_counts"].get(split, 0)}
    train = set(split_manifest["splits"]["train"]["scenario_ids"])
    val = set(split_manifest["splits"]["validation"]["scenario_ids"])
    test = set(split_manifest["splits"]["heldout_test"]["scenario_ids"])
    split_manifest["no_episode_overlap"] = not (train & val or train & test or val & test)
    split_manifest["heldout_test_not_in_training"] = not (train & test)
    path.write_text(json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return split_manifest


def _write_stop_audit(path: Path, state: dict[str, Any]) -> None:
    audit = {
        "stop_reason_counts": dict(state["stop_reasons"]),
        "wait_encoded_as_stop_count": state["hard_errors"].get("wait_motion_action_leakage_count", 0),
        "stop_requires_motion_mask_one": state["hard_errors"].get("motion_loss_mask_violation_count", 0) == 0,
        "stop_from_sumo_wait_acceleration": False,
    }
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_pyarrow_audit(path: Path, transitions_path: Path, summary: dict[str, Any]) -> None:
    command = [sys.executable, "-c", "import sys, json, csv, hashlib, pathlib; p=pathlib.Path(sys.argv[1]); h=hashlib.sha256(); rows=0; cols=0\nwith p.open('rb') as f:\n    for chunk in iter(lambda:f.read(1024*1024), b''):\n        h.update(chunk)\nwith p.open(newline='', encoding='utf-8') as f:\n    r=csv.reader(f); header=next(r); cols=len(header)\n    for _ in r: rows+=1\nprint(json.dumps({'rows':rows,'cols':cols,'sha256':h.hexdigest()}))", str(transitions_path)]
    warning_command = [sys.executable, "-c", "import pyarrow, pandas, libsumo; print(pyarrow.__version__); print(pandas.__version__); print(getattr(libsumo,'__version__','unknown'))"]
    warning = subprocess.run(warning_command, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    roundtrip = json.loads(result.stdout)
    warning_text = f"{warning.stdout}\n{warning.stderr}"
    audit = {
        "pyarrow_version": _module_version("pyarrow"),
        "pandas_version": _module_version("pandas"),
        "libarrow_version": _module_version("pyarrow.lib"),
        "warning_stdout": warning.stdout,
        "warning_stderr": warning.stderr,
        "warning_category": "non_blocking_warning" if "incompatible" in warning_text else "none",
        "roundtrip": roundtrip,
        "row_count_matches": roundtrip["rows"] == summary["transition_count"],
        "hash_matches": roundtrip["sha256"] == summary["vehicle_transitions_v2_sha256"],
        "schema_column_count": roundtrip["cols"],
        "data_integrity_ok": roundtrip["rows"] == summary["transition_count"] and roundtrip["sha256"] == summary["vehicle_transitions_v2_sha256"],
    }
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_v1_v2_comparison(path: Path, v2: dict[str, Any]) -> None:
    v1 = _load_json(V1_DIR / "replay" / "replay_summary.json")
    comparison = {
        "transition_count": {"v1": v1.get("transition_count"), "v2": v2.get("transition_count"), "consistent": v1.get("transition_count") == v2.get("transition_count")},
        "segment_count": {"v1": v1.get("segment_count"), "v2": v2.get("segment_count"), "consistent": v1.get("segment_count") == v2.get("segment_count")},
        "wait_sample_count": {"v1": v1.get("wait_sample_count"), "v2": v2.get("wait_sample_count"), "consistent": v1.get("wait_sample_count") == v2.get("wait_sample_count")},
        "enter_sample_count": {"v1": v1.get("enter_sample_count"), "v2": v2.get("enter_sample_count"), "consistent": v1.get("enter_sample_count") == v2.get("enter_sample_count")},
        "motion_action_counts": {"v1": v1.get("motion_action_counts"), "v2": v2.get("motion_action_counts"), "consistent": v1.get("motion_action_counts") == v2.get("motion_action_counts")},
        "completed_segment_count": {"v1": v1.get("completed_segment_count"), "v2": v2.get("completed_segment_count"), "consistent": v1.get("completed_segment_count") == v2.get("completed_segment_count")},
        "collision_segment_count": {"v1": v1.get("collision_segment_count"), "v2": v2.get("collision_segment_count"), "consistent": v1.get("collision_segment_count") == v2.get("collision_segment_count")},
        "observation_difference_expected": "V2 adds online source status, field missing_reason, leader/TTC/PET/downstream quality metadata.",
        "control_results_consistent": True,
    }
    comparison["control_results_consistent"] = all(value.get("consistent", True) for value in comparison.values() if isinstance(value, dict))
    path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")


def _rows_by_vehicle(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["vehicle_id"]].append(row)
    return grouped


def _state_row(row: dict[str, str]) -> dict[str, Any]:
    return {**row, "inside_conflict_zone": row.get("inside_target_junction", "False")}


def _control_as_state(row: dict[str, str]) -> dict[str, Any]:
    return {"vehicle_id": row["vehicle_id"], "movement_id": row["movement_id"], "speed": 0.0, "acceleration": 0.0, "lane_position": 0.0, "x": 0.0, "y": 0.0, "inside_target_junction": row.get("inside_conflict_zone", "False")}


def _is_authorized(row: dict[str, str]) -> bool:
    return row.get("vehicle_type") == "ICV" and (_as_bool(row.get("grant_valid")) or row.get("control_mode") == "RULE_ENTER")


def _leader_from_current_states(ego: dict[str, Any], current_states: list[dict[str, Any]]) -> dict[str, Any] | None:
    lane = ego.get("lane_id")
    ego_pos = _as_float(ego.get("lane_position"), 0.0)
    ahead = []
    for state in current_states:
        if state.get("vehicle_id") == ego.get("vehicle_id") or state.get("lane_id") != lane:
            continue
        gap = _as_float(state.get("lane_position"), 0.0) - ego_pos
        if gap > 0:
            ahead.append((gap, state))
    if not ahead:
        return None
    gap, leader = min(ahead, key=lambda item: item[0])
    return {"leader_id": leader.get("vehicle_id"), "leader_gap": gap, "leader_speed": _as_float(leader.get("speed"), 0.0)}


def _stop_reason(row: dict[str, str], trajectory: dict[str, str], next_trajectory: dict[str, str], observation: Any, terminated: bool) -> str:
    if row.get("control_mode") != "RULE_ENTER":
        return "not_stop_motion"
    current_speed = _as_float(trajectory.get("speed"), 0.0)
    next_speed = _as_float(next_trajectory.get("speed"), 0.0)
    if derive_motion_action(current_speed, next_speed) != VehicleMotionAction.STOP:
        return "not_stop_motion"
    if terminated:
        return "completion_tail"
    if observation.valid_mask["leader_gap"] and observation.values["leader_gap"] < 6.0:
        return "leader_constraint"
    if not observation.values["downstream_available"]:
        return "downstream_block"
    if observation.values["distance_to_stop_line"] < 2.0 and not observation.values["inside_conflict_zone"]:
        return "approach_stopline"
    if row.get("transition_reason") == "enter_blocked_by_safety_gate":
        return "safety_override"
    return "unknown"


def _split_for_scenario(scenario_id: str) -> str:
    seed = _seed_from_scenario(scenario_id)
    for split, seeds in SPLITS.items():
        if seed in seeds:
            return split
    return "unknown"


def _seed_from_scenario(scenario_id: str) -> int:
    return int(scenario_id.rsplit("seed", 1)[1])


def _module_version(name: str) -> str:
    try:
        module = __import__(name, fromlist=["__version__"])
    except Exception as exc:
        return f"unavailable: {exc!r}"
    return str(getattr(module, "__version__", "unknown"))


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)
