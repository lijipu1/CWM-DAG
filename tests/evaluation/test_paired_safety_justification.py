from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import yaml

from src.evaluation.paired_penetration import (
    aggregate_paired_matrix,
    compare_paired_outputs,
)
from src.training.v39_supervision import _paired_acceptance_checks


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metrics(*, critical: int, emergency_deceleration: int) -> dict[str, Any]:
    return {
        "collision_count": 0,
        "teleport_count": 0,
        "completion_rate": 1.0,
        "measurement_arrival_throughput_vph": 100.0,
        "cohort_completion_vph": 100.0,
        "queue": {"mean_total_queue_vehicles": 0.0},
        "emergency_braking": {"event_count": 0},
        "dynamics": {
            "emergency_deceleration_event_count": emergency_deceleration,
        },
        "surrogate_safety": {
            "critical_encounter_count": critical,
            "icv_involved_critical_encounter_count": critical,
            "icv_involved_control_relevant_critical_encounter_count": critical,
            "control_relevance_available": True,
            "critical_measure_control_relevance": [],
        },
    }


def _comparison(
    tmp_path: Path,
    *,
    safety_rows: list[dict[str, Any]],
    strict_safety_improvement: bool = True,
) -> dict[str, Any]:
    native_dir = tmp_path / "native_baseline"
    controlled_dir = tmp_path / "controlled"
    config = {"warmup_seconds": 0.0, "simulation_seconds": 100.0}
    for name in ("native_baseline_config.yaml", "controlled_config.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
    native_rows = [
        {
            "vehicle_id": "icv_risk",
            "vehicle_type": "ICV",
            "movement_id": "W_L",
            "scheduled_depart": 1.0,
            "depart_lane": "W_in_0",
            "waiting_time": 0.0,
            "time_loss": 0.0,
            "duration": 10.0,
        },
        {
            "vehicle_id": "icv_fast_1",
            "vehicle_type": "ICV",
            "movement_id": "N_S",
            "scheduled_depart": 2.0,
            "depart_lane": "N_in_0",
            "waiting_time": 5.0,
            "time_loss": 6.0,
            "duration": 16.0,
        },
        {
            "vehicle_id": "icv_fast_2",
            "vehicle_type": "ICV",
            "movement_id": "S_S",
            "scheduled_depart": 3.0,
            "depart_lane": "S_in_0",
            "waiting_time": 5.0,
            "time_loss": 6.0,
            "duration": 16.0,
        },
    ]
    controlled_rows = [
        {**native_rows[0], "waiting_time": 6.0, "time_loss": 7.0, "duration": 17.0},
        {**native_rows[1], "waiting_time": 1.0, "time_loss": 1.0, "duration": 11.0},
        {**native_rows[2], "waiting_time": 1.0, "time_loss": 1.0, "duration": 11.0},
    ]
    _write_csv(native_dir / "vehicle_summary.csv", native_rows)
    _write_csv(controlled_dir / "vehicle_summary.csv", controlled_rows)
    _write_csv(controlled_dir / "safety_decisions.csv", safety_rows)
    native_metrics = _metrics(
        critical=2,
        emergency_deceleration=4,
    )
    controlled_metrics = _metrics(
        critical=1 if strict_safety_improvement else 2,
        emergency_deceleration=2 if strict_safety_improvement else 4,
    )
    return compare_paired_outputs(
        native_dir=native_dir,
        controlled_dir=controlled_dir,
        native_metrics=native_metrics,
        controlled_metrics=controlled_metrics,
    )


def _hard_shield_row(time: float) -> dict[str, Any]:
    return {
        "simulation_time": time,
        "vehicle_id": "icv_risk",
        "allowed": False,
        "failed_checks": '["shield_live_ttc_floor"]',
        "conflicting_vehicle_ids": '["hdv_foe"]',
        "conflict_zones": "[]",
        "hdv_conflict_vehicle_ids": '["hdv_foe"]',
        "ttc": 1.0,
        "pet": 1.1,
        "ttc_floor_seconds": 1.5,
        "pet_floor_seconds": 2.0,
        "native_priority_open": False,
        "exact_junction_foes_available": True,
        "override_action": "STOP",
        "decision_trace": "shield_live_ttc_floor",
    }


def test_repeated_measured_hard_shield_explains_only_individual_tail(
    tmp_path: Path,
) -> None:
    result = _comparison(
        tmp_path,
        safety_rows=[_hard_shield_row(20.0), _hard_shield_row(20.2)],
    )

    audit = result["safety_justified_regressions"]
    assert audit["eligible"] is True
    assert audit["vehicle_ids"] == ["icv_risk"]
    assert (
        result["paired_delta"]["icv"]["maximum_waiting_time_regression_seconds"] == 6.0
    )
    assert (
        result["paired_delta"]["icv_unjustified"][
            "maximum_waiting_time_regression_seconds"
        ]
        == -4.0
    )
    assert result["supervision_gates"]["icv_individual_regression_limit"] is True
    assert result["supervision_gates"]["icv_tail_time_loss_noninferiority"] is True


def test_hard_shield_evidence_fails_closed_when_incomplete(tmp_path: Path) -> None:
    row = _hard_shield_row(20.0)
    row.pop("ttc_floor_seconds")

    result = _comparison(tmp_path, safety_rows=[row, {**row, "simulation_time": 20.2}])

    assert result["safety_justified_regressions"]["vehicle_ids"] == []
    assert result["supervision_gates"]["icv_individual_regression_limit"] is False


def test_hard_shield_evidence_requires_strict_pair_safety_gain(
    tmp_path: Path,
) -> None:
    result = _comparison(
        tmp_path,
        safety_rows=[_hard_shield_row(20.0), _hard_shield_row(20.2)],
        strict_safety_improvement=False,
    )

    assert result["safety_justified_regressions"]["eligible"] is False
    assert result["safety_justified_regressions"]["vehicle_ids"] == []
    assert result["supervision_gates"]["icv_individual_regression_limit"] is False


def test_design_flow_acceptance_uses_audited_unjustified_maximum() -> None:
    aggregate = {
        "all_pairs_eligible": True,
        "all_penetrations_safety_noninferior": True,
        "all_pairs_completion_noninferior": True,
        "all_pairs_hdv_externality_within_limit": True,
        "penetrations": [
            {
                "native_critical_encounter_count": 2,
                "controlled_critical_encounter_count": 1,
                "native_emergency_deceleration_count": 2,
                "controlled_emergency_deceleration_count": 1,
                "mean_icv_wait_improvement_seconds": 1.0,
                "mean_icv_time_loss_improvement_seconds": 1.0,
                "mean_throughput_delta_vph": 0.0,
                "maximum_icv_wait_regression_seconds": 9.0,
                "maximum_unjustified_icv_wait_regression_seconds": 0.0,
                "maximum_icv_time_loss_regression_seconds": 8.0,
                "maximum_unjustified_icv_time_loss_regression_seconds": 0.0,
            }
        ],
    }
    thresholds = {
        "paired_acceptance_mode": "design_flow_efficiency_improvement",
        "maximum_individual_icv_wait_regression_seconds": 0.5,
        "maximum_individual_icv_time_loss_regression_seconds": 2.0,
    }

    checks = _paired_acceptance_checks(aggregate, thresholds=thresholds)
    assert checks["paired_individual_icv_wait_regression_bounded"] is True
    assert checks["paired_individual_icv_time_loss_regression_bounded"] is True

    aggregate["penetrations"][0].pop("maximum_unjustified_icv_wait_regression_seconds")
    aggregate["penetrations"][0].pop(
        "maximum_unjustified_icv_time_loss_regression_seconds"
    )
    legacy_checks = _paired_acceptance_checks(aggregate, thresholds=thresholds)
    assert legacy_checks["paired_individual_icv_wait_regression_bounded"] is False
    assert legacy_checks["paired_individual_icv_time_loss_regression_bounded"] is False


def test_paired_matrix_acceptance_uses_exact_cohort_throughput() -> None:
    comparison = {
        "pair_contract": {"target_icv_penetration": 0.1},
        "eligible_for_aggregate": True,
        "no_regression_passed": True,
        "paired_delta": {
            "icv": {
                "mean_waiting_time_delta_seconds": -1.0,
                "mean_time_loss_delta_seconds": -1.0,
                "maximum_waiting_time_regression_seconds": 0.0,
                "maximum_time_loss_regression_seconds": 0.0,
            },
            "icv_unjustified": {
                "maximum_waiting_time_regression_seconds": 0.0,
                "maximum_time_loss_regression_seconds": 0.0,
            },
        },
        "efficiency_delta": {
            "measurement_arrival_throughput_vph": -6.0,
            "cohort_completion_vph": 0.0,
        },
        "native": {
            "collision_count": 0,
            "dynamics": {"emergency_deceleration_event_count": 2},
            "surrogate_safety": {
                "icv_involved_control_relevant_critical_encounter_count": 2
            },
        },
        "controlled": {
            "collision_count": 0,
            "dynamics": {"emergency_deceleration_event_count": 1},
            "surrogate_safety": {
                "icv_involved_control_relevant_critical_encounter_count": 1
            },
        },
        "supervision_gates": {
            "completion_noninferiority": True,
            "hdv_externality_limit": True,
        },
    }

    aggregate = aggregate_paired_matrix((comparison,), bootstrap_samples=100)
    row = aggregate["penetrations"][0]

    assert row["mean_throughput_delta_vph"] == 0.0
    assert row["mean_cohort_completion_delta_vph"] == 0.0
    assert row["mean_measurement_arrival_throughput_delta_vph"] == -6.0


def test_paired_matrix_excludes_ineligible_censored_episode_from_effects() -> None:
    valid = {
        "pair_contract": {"target_icv_penetration": 0.6},
        "eligible_for_aggregate": True,
        "no_regression_passed": True,
        "paired_delta": {
            "icv": {
                "mean_waiting_time_delta_seconds": -2.0,
                "mean_time_loss_delta_seconds": -3.0,
                "maximum_waiting_time_regression_seconds": 1.0,
                "maximum_time_loss_regression_seconds": 1.5,
            },
            "icv_unjustified": {
                "maximum_waiting_time_regression_seconds": 0.5,
                "maximum_time_loss_regression_seconds": 0.75,
            },
        },
        "efficiency_delta": {
            "measurement_arrival_throughput_vph": 4.0,
            "cohort_completion_vph": 6.0,
        },
        "native": {
            "collision_count": 0,
            "dynamics": {"emergency_deceleration_event_count": 10},
            "surrogate_safety": {
                "control_relevance_available": True,
                "icv_involved_control_relevant_critical_encounter_count": 8
            },
        },
        "controlled": {
            "collision_count": 0,
            "dynamics": {"emergency_deceleration_event_count": 4},
            "surrogate_safety": {
                "control_relevance_available": True,
                "icv_involved_control_relevant_critical_encounter_count": 3
            },
        },
        "supervision_gates": {
            "completion_noninferiority": True,
            "hdv_externality_limit": True,
        },
    }
    censored = {
        **valid,
        "eligible_for_aggregate": False,
        "no_regression_passed": False,
        "paired_delta": {
            "icv": {
                "mean_waiting_time_delta_seconds": 100.0,
                "mean_time_loss_delta_seconds": 100.0,
                "maximum_waiting_time_regression_seconds": 100.0,
                "maximum_time_loss_regression_seconds": 100.0,
            }
        },
        "efficiency_delta": {
            "measurement_arrival_throughput_vph": -1000.0,
            "cohort_completion_vph": -1000.0,
        },
    }

    report = aggregate_paired_matrix((valid, censored), bootstrap_samples=20)
    row = report["penetrations"][0]

    assert row["episode_count"] == 2
    assert row["eligible_episode_count"] == 1
    assert row["excluded_episode_count"] == 1
    assert row["mean_icv_wait_improvement_seconds"] == 2.0
    assert row["mean_icv_time_loss_improvement_seconds"] == 3.0
    assert row["mean_cohort_completion_delta_vph"] == 6.0
    assert row["maximum_icv_wait_regression_seconds"] == 1.0
    assert row["native_critical_encounter_count"] == 8
    assert row["controlled_critical_encounter_count"] == 3
    assert report["all_pairs_eligible"] is False
    assert report["formal_acceptance_passed"] is False
