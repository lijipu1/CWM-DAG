from __future__ import annotations

import json

from src.training.reservation_corpus_audit import audit_reservation_corpus


def test_training_corpus_keeps_bounded_train_deadlock_as_negative_example(
    tmp_path,
) -> None:
    scenarios = []
    for ordering in (
        "earliest_arrival",
        "longest_wait",
        "movement_batch",
        "phase_prior",
    ):
        for stage in (3, 4, 5, 6, 7, 8):
            for seed in (7, 13, 21, 42):
                episode = tmp_path / ordering / f"stage{stage}_seed{seed}"
                episode.mkdir(parents=True)
                deadlock = int(
                    ordering == "movement_batch" and stage == 6 and seed == 7
                )
                hard = {
                    "deadlock_count": deadlock,
                    "collision_count": 0,
                    "teleport_count": 0,
                    "safety_gate_bypass_count": 0,
                    "unauthorized_stopline_crossing_count": 0,
                }
                (episode / "episode_summary.json").write_text(
                    json.dumps(
                        {
                            "completion_rate": 1.0,
                            "deadlock_count": deadlock,
                            "hard_counters": hard,
                            "efficiency_audit_schema": (
                                "icv_efficiency_audit_v7_transactional_blockers"
                            ),
                            "icv_starvation_vehicle_count": 0,
                            "raw_icv_starvation_vehicle_count": 0,
                            "legally_blocked_icv_wait_vehicle_count": 0,
                            "committed_icv_blocked_wait_vehicle_count": 0,
                            "physically_blocked_hdv_wait_vehicle_count": 0,
                            "non_displaceable_icv_blocked_wait_vehicle_count": 0,
                            "leader_blocked_icv_wait_vehicle_count": 0,
                            "future_schedule_blocked_icv_wait_vehicle_count": 0,
                            "service_debt_blocked_icv_wait_vehicle_count": 0,
                            "unavoidable_blocked_icv_wait_vehicle_count": 0,
                            "unnecessary_wait_count": 0,
                            "maximum_icv_request_wait_seconds": 10.0,
                            "maximum_avoidable_icv_request_wait_seconds": 2.0,
                            "maximum_first_request_to_grant_seconds": 2.0,
                            "maximum_service_ready_to_grant_seconds": 1.0,
                            "service_ready_without_grant_vehicle_count": 0,
                            "starvation_guard_timeout_count": 0,
                            "maximum_starvation_guard_blocked_seconds": 0.0,
                            "reservation_slot_safety_denial_count": 0,
                            "maximum_reservation_slot_safety_denial_seconds": 0.0,
                            "training_terminated_early": False,
                            "sumo_warning_counts": {"emergency_braking_count": 0},
                            "surrogate_safety": {
                                "geometry_validation_available": True,
                                "icv_involved_critical_encounter_count": 0,
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                scenarios.append(
                    {
                        "ordering": ordering,
                        "stage_id": stage,
                        "seed": seed,
                        "output_dir": str(episode),
                    }
                )
    (tmp_path / "corpus_manifest.json").write_text(
        json.dumps(
            {
                "scenarios": scenarios,
                "seed100_access_count": 0,
            }
        ),
        encoding="utf-8",
    )
    audit = audit_reservation_corpus(tmp_path)
    assert audit["train_episode_count"] == 72
    assert audit["validation_episode_count"] == 24
    assert audit["train_deadlock_episode_count"] == 1
    assert audit["validation_deadlock_episode_count"] == 0
    assert audit["approved_for_reservation_policy_training"] is True
    assert audit["approved_for_reservation_diffusion_training"] is True
    assert audit["formal_control_acceptance_passed"] is False


def test_training_corpus_rejects_starvation_and_missing_efficiency_audit(
    tmp_path,
) -> None:
    scenarios = []
    for ordering in (
        "earliest_arrival",
        "longest_wait",
        "movement_batch",
        "phase_prior",
    ):
        for stage in (3, 4, 5, 6, 7, 8):
            for seed in (7, 13, 21, 42):
                episode = tmp_path / ordering / f"stage{stage}_seed{seed}"
                episode.mkdir(parents=True)
                summary = {
                    "completion_rate": 1.0,
                    "deadlock_count": 0,
                    "hard_counters": {
                        "deadlock_count": 0,
                        "collision_count": 0,
                        "teleport_count": 0,
                        "safety_gate_bypass_count": 0,
                        "unauthorized_stopline_crossing_count": 0,
                    },
                    "sumo_warning_counts": {"emergency_braking_count": 0},
                    "surrogate_safety": {
                        "geometry_validation_available": True,
                        "icv_involved_critical_encounter_count": 0,
                    },
                    "efficiency_audit_schema": (
                        "icv_efficiency_audit_v7_transactional_blockers"
                    ),
                    "icv_starvation_vehicle_count": 0,
                    "raw_icv_starvation_vehicle_count": 0,
                    "legally_blocked_icv_wait_vehicle_count": 0,
                    "committed_icv_blocked_wait_vehicle_count": 0,
                    "physically_blocked_hdv_wait_vehicle_count": 0,
                    "non_displaceable_icv_blocked_wait_vehicle_count": 0,
                    "leader_blocked_icv_wait_vehicle_count": 0,
                    "future_schedule_blocked_icv_wait_vehicle_count": 0,
                    "service_debt_blocked_icv_wait_vehicle_count": 0,
                    "unavoidable_blocked_icv_wait_vehicle_count": 0,
                    "unnecessary_wait_count": 0,
                    "maximum_icv_request_wait_seconds": 10.0,
                    "maximum_avoidable_icv_request_wait_seconds": 2.0,
                    "maximum_first_request_to_grant_seconds": 2.0,
                    "maximum_service_ready_to_grant_seconds": 1.0,
                    "service_ready_without_grant_vehicle_count": 0,
                    "starvation_guard_timeout_count": 0,
                    "maximum_starvation_guard_blocked_seconds": 0.0,
                    "reservation_slot_safety_denial_count": 0,
                    "maximum_reservation_slot_safety_denial_seconds": 0.0,
                    "training_terminated_early": False,
                }
                if ordering == "earliest_arrival" and stage == 5 and seed == 42:
                    summary["icv_starvation_vehicle_count"] = 1
                    summary["maximum_icv_request_wait_seconds"] = 120.0
                    summary["starvation_guard_timeout_count"] = 1
                    summary["maximum_starvation_guard_blocked_seconds"] = 20.0
                if ordering == "longest_wait" and stage == 7 and seed == 13:
                    summary["maximum_avoidable_icv_request_wait_seconds"] = 3.2
                if ordering == "phase_prior" and stage == 6 and seed == 7:
                    summary.pop("efficiency_audit_schema")
                (episode / "episode_summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )
                scenarios.append(
                    {
                        "ordering": ordering,
                        "stage_id": stage,
                        "seed": seed,
                        "output_dir": str(episode),
                    }
                )
    (tmp_path / "corpus_manifest.json").write_text(
        json.dumps({"scenarios": scenarios, "seed100_access_count": 0}),
        encoding="utf-8",
    )

    audit = audit_reservation_corpus(tmp_path)

    assert audit["efficiency_failure_episode_count"] == 3
    assert audit["missing_efficiency_audit_episode_count"] == 1
    assert audit["starvation_guard_timeout_count"] == 1
    assert audit["approved_for_reservation_policy_training"] is False
    assert audit["approved_for_reservation_diffusion_training"] is False
