from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def audit_reservation_corpus(corpus_root: Path) -> dict[str, Any]:
    root = Path(corpus_root)
    corpus = _read_json(root / "corpus_manifest.json")
    scenarios = list(corpus.get("scenarios", ()))
    if len(scenarios) != 96:
        raise ValueError("Formal reservation corpus must contain exactly 96 episodes.")
    expected = {
        (ordering, stage, seed)
        for ordering in (
            "earliest_arrival",
            "longest_wait",
            "movement_batch",
            "phase_prior",
        )
        for stage in (3, 4, 5, 6, 7, 8)
        for seed in (7, 13, 21, 42)
    }
    observed = {
        (str(item["ordering"]), int(item["stage_id"]), int(item["seed"]))
        for item in scenarios
    }
    if observed != expected:
        raise ValueError("Reservation corpus cells are incomplete or duplicated.")
    counters: dict[str, int] = {}
    warning_counts: dict[str, int] = {}
    train_deadlocks = 0
    validation_deadlocks = 0
    diagnosis_paths: list[str] = []
    efficiency_failure_episodes: list[str] = []
    missing_efficiency_audit_episodes: list[str] = []
    starvation_vehicle_count = 0
    unnecessary_wait_event_count = 0
    starvation_guard_timeout_count = 0
    reservation_slot_safety_denial_count = 0
    maximum_icv_wait_seconds = 0.0
    maximum_request_to_grant_seconds = 0.0
    maximum_service_ready_to_grant_seconds = 0.0
    maximum_starvation_guard_blocked_seconds = 0.0
    incomplete_episode_count = 0
    service_ready_without_grant_vehicle_count = 0
    critical_icv_encounter_count = 0
    missing_surrogate_safety_episodes: list[str] = []
    surrogate_safety_failure_episodes: list[str] = []
    for item in scenarios:
        episode_dir = Path(str(item["output_dir"]))
        summary = _read_json(episode_dir / "episode_summary.json")
        surrogate_safety = summary.get("surrogate_safety", {})
        geometry_available = bool(
            isinstance(surrogate_safety, dict)
            and surrogate_safety.get("geometry_validation_available", False)
        )
        episode_critical_icv = int(
            surrogate_safety.get("icv_involved_critical_encounter_count", 0)
            if isinstance(surrogate_safety, dict)
            else 0
        )
        critical_icv_encounter_count += episode_critical_icv
        if not geometry_available:
            missing_surrogate_safety_episodes.append(str(episode_dir))
        if not geometry_available or episode_critical_icv:
            surrogate_safety_failure_episodes.append(str(episode_dir))
        for key, value in summary.get("hard_counters", {}).items():
            counters[str(key)] = counters.get(str(key), 0) + int(value)
        for key, value in summary.get("sumo_warning_counts", {}).items():
            warning_counts[str(key)] = warning_counts.get(str(key), 0) + int(value)
        deadlock = int(summary.get("deadlock_count", 0))
        if int(item["seed"]) == 42:
            validation_deadlocks += deadlock
        else:
            train_deadlocks += deadlock
        if deadlock:
            diagnosis_paths.append(str(episode_dir / "diagnosis"))
        required_efficiency_keys = {
            "completion_rate",
            "efficiency_audit_schema",
            "icv_starvation_vehicle_count",
            "raw_icv_starvation_vehicle_count",
            "legally_blocked_icv_wait_vehicle_count",
            "committed_icv_blocked_wait_vehicle_count",
            "physically_blocked_hdv_wait_vehicle_count",
            "non_displaceable_icv_blocked_wait_vehicle_count",
            "leader_blocked_icv_wait_vehicle_count",
            "future_schedule_blocked_icv_wait_vehicle_count",
            "service_debt_blocked_icv_wait_vehicle_count",
            "unavoidable_blocked_icv_wait_vehicle_count",
            "unnecessary_wait_count",
            "maximum_icv_request_wait_seconds",
            "maximum_avoidable_icv_request_wait_seconds",
            "maximum_first_request_to_grant_seconds",
            "maximum_service_ready_to_grant_seconds",
            "service_ready_without_grant_vehicle_count",
            "starvation_guard_timeout_count",
            "maximum_starvation_guard_blocked_seconds",
            "reservation_slot_safety_denial_count",
            "maximum_reservation_slot_safety_denial_seconds",
        }
        missing_efficiency = bool(
            not required_efficiency_keys <= set(summary)
            or summary.get("efficiency_audit_schema")
            != "icv_efficiency_audit_v7_transactional_blockers"
        )
        if missing_efficiency:
            missing_efficiency_audit_episodes.append(str(episode_dir))
        episode_starvation = int(summary.get("icv_starvation_vehicle_count", 0))
        episode_unnecessary = int(summary.get("unnecessary_wait_count", 0))
        episode_guard_timeout = int(summary.get("starvation_guard_timeout_count", 0))
        episode_slot_denial = int(
            summary.get("reservation_slot_safety_denial_count", 0)
        )
        episode_max_wait = float(summary.get("maximum_icv_request_wait_seconds", 0.0))
        episode_grant_latency = float(
            summary.get("maximum_first_request_to_grant_seconds", 0.0)
        )
        episode_service_ready_grant_latency = float(
            summary.get("maximum_service_ready_to_grant_seconds", 0.0)
        )
        episode_service_ready_without_grant = int(
            summary.get("service_ready_without_grant_vehicle_count", 0)
        )
        episode_incomplete = float(summary.get("completion_rate", 0.0)) < 1.0 - 1e-9
        episode_guard_wait = float(
            summary.get("maximum_starvation_guard_blocked_seconds", 0.0)
        )
        starvation_vehicle_count += episode_starvation
        unnecessary_wait_event_count += episode_unnecessary
        starvation_guard_timeout_count += episode_guard_timeout
        reservation_slot_safety_denial_count += episode_slot_denial
        service_ready_without_grant_vehicle_count += episode_service_ready_without_grant
        incomplete_episode_count += int(episode_incomplete)
        maximum_icv_wait_seconds = max(maximum_icv_wait_seconds, episode_max_wait)
        maximum_request_to_grant_seconds = max(
            maximum_request_to_grant_seconds, episode_grant_latency
        )
        maximum_service_ready_to_grant_seconds = max(
            maximum_service_ready_to_grant_seconds,
            episode_service_ready_grant_latency,
        )
        maximum_starvation_guard_blocked_seconds = max(
            maximum_starvation_guard_blocked_seconds, episode_guard_wait
        )
        if (
            missing_efficiency
            or episode_starvation > 0
            or episode_unnecessary > 0
            or episode_guard_timeout > 0
            or episode_slot_denial > 0
            or episode_service_ready_without_grant > 0
            or episode_incomplete
            or float(summary.get("maximum_avoidable_icv_request_wait_seconds", 0.0))
            > 3.0
            or episode_service_ready_grant_latency > 30.0
            or bool(summary.get("training_terminated_early", False))
        ):
            efficiency_failure_episodes.append(str(episode_dir))
    forbidden_policy_errors = sum(
        value
        for key, value in counters.items()
        if key
        not in {
            "deadlock_count",
        }
    )
    forbidden_policy_errors += int(warning_counts.get("emergency_braking_count", 0))
    forbidden_policy_errors += critical_icv_encounter_count
    forbidden_policy_errors += len(missing_surrogate_safety_episodes)
    policy_training_approved = bool(
        forbidden_policy_errors == 0
        and train_deadlocks <= 2
        and validation_deadlocks == 0
        and not efficiency_failure_episodes
        and not surrogate_safety_failure_episodes
        and int(corpus.get("seed100_access_count", -1)) == 0
    )
    diffusion_training_approved = bool(
        counters.get("collision_count", 0) == 0
        and counters.get("teleport_count", 0) == 0
        and counters.get("safety_gate_bypass_count", 0) == 0
        and counters.get("unauthorized_stopline_crossing_count", 0) == 0
        and validation_deadlocks == 0
        and not efficiency_failure_episodes
        and not surrogate_safety_failure_episodes
        and int(corpus.get("seed100_access_count", -1)) == 0
    )
    result = {
        "schema_version": "reservation_curriculum_corpus_audit_v2",
        "scenario_count": len(scenarios),
        "train_episode_count": 72,
        "validation_episode_count": 24,
        "train_deadlock_episode_count": train_deadlocks,
        "validation_deadlock_episode_count": validation_deadlocks,
        "hard_counter_totals": counters,
        "sumo_warning_totals": warning_counts,
        "critical_icv_encounter_count": critical_icv_encounter_count,
        "missing_surrogate_safety_episode_count": len(
            missing_surrogate_safety_episodes
        ),
        "missing_surrogate_safety_episodes": missing_surrogate_safety_episodes,
        "surrogate_safety_failure_episode_count": len(
            surrogate_safety_failure_episodes
        ),
        "surrogate_safety_failure_episodes": surrogate_safety_failure_episodes,
        "forbidden_policy_training_error_count": forbidden_policy_errors,
        "failed_episode_diagnosis_paths": diagnosis_paths,
        "efficiency_failure_episode_count": len(efficiency_failure_episodes),
        "efficiency_failure_episodes": efficiency_failure_episodes,
        "missing_efficiency_audit_episode_count": len(
            missing_efficiency_audit_episodes
        ),
        "missing_efficiency_audit_episodes": missing_efficiency_audit_episodes,
        "icv_starvation_vehicle_count": starvation_vehicle_count,
        "unnecessary_wait_event_count": unnecessary_wait_event_count,
        "service_ready_without_grant_vehicle_count": (
            service_ready_without_grant_vehicle_count
        ),
        "incomplete_episode_count": incomplete_episode_count,
        "starvation_guard_timeout_count": starvation_guard_timeout_count,
        "reservation_slot_safety_denial_count": (reservation_slot_safety_denial_count),
        "maximum_icv_request_wait_seconds": maximum_icv_wait_seconds,
        "maximum_first_request_to_grant_seconds": maximum_request_to_grant_seconds,
        "maximum_service_ready_to_grant_seconds": (
            maximum_service_ready_to_grant_seconds
        ),
        "maximum_starvation_guard_blocked_seconds": (
            maximum_starvation_guard_blocked_seconds
        ),
        "negative_deadlock_examples_retained_for_policy_learning": bool(
            train_deadlocks
        ),
        "approved_for_reservation_policy_training": policy_training_approved,
        "approved_for_reservation_diffusion_training": diffusion_training_approved,
        "formal_control_acceptance_passed": all(
            value == 0 for value in counters.values()
        )
        and not efficiency_failure_episodes
        and not surrogate_safety_failure_episodes
        and int(warning_counts.get("emergency_braking_count", 0)) == 0,
        "seed100_access_count": 0,
    }
    (root / "corpus_training_audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value
