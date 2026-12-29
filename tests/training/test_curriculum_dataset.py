from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.training import curriculum_dataset
from src.training.curriculum_dataset import (
    generate_curriculum_training_corpus,
    write_curriculum_corpus_configs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_curriculum_corpus_configs_use_fixed_penetration_contract(
    tmp_path: Path,
) -> None:
    specs = write_curriculum_corpus_configs(
        project_root=PROJECT_ROOT,
        output_root=tmp_path,
    )
    assert len(specs) == 24
    assert {row["icv_penetration"] for row in specs} == {
        0.1,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
    }
    assert {row["seed"] for row in specs} == {7, 13, 21, 42}
    for spec in specs:
        raw = yaml.safe_load(Path(spec["config_path"]).read_text(encoding="utf-8"))
        assert raw["target_vehicles_per_hour"] == 1400
        assert raw["traffic"]["penetration_assignment"] == "exact"
        assert raw["route_generation"]["extend_routes_upstream"] is True
        assert raw["route_generation"]["spawn_distance_to_stop_line"] == 65.0
        assert Path(raw["paths"]["output_dir"]) == Path(spec["output_dir"])


def test_curriculum_corpus_rejects_seed100(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Seed 100"):
        write_curriculum_corpus_configs(
            project_root=PROJECT_ROOT,
            output_root=tmp_path,
            stage_ids=(3,),
            seeds=(100,),
        )


def test_curriculum_manifest_requires_efficiency_audit(
    monkeypatch, tmp_path: Path
) -> None:
    class Runner:
        def __init__(self, _project_root: Path) -> None:
            pass

        @staticmethod
        def run(_config_path: Path, *, supervisor) -> dict:
            del supervisor
            return {
                "generated_vehicle_count": 1,
                "completion_rate": 1.0,
                "actual_icv_penetration": 0.1,
                "collision_count": 0,
                "teleport_count": 0,
                "deadlock_count": 0,
                "hdv_control_command_count": 0,
                "spawn_boundary_violation_count": 0,
                "sumo_warning_counts": {
                    "emergency_braking_count": 0,
                    "warning_count": 0,
                },
                "surrogate_safety": {
                    "geometry_validation_available": True,
                    "critical_ttc_conflict_count": 0,
                    "critical_pet_conflict_count": 0,
                    "critical_drac_conflict_count": 0,
                    "icv_involved_critical_encounter_count": 0,
                },
                "hard_counters": {},
                "spawn_boundary_audit": {
                    "minimum_observed_spawn_distance_to_stop_line": 83.85
                },
                "efficiency_audit_schema": (
                    "icv_efficiency_audit_v7_transactional_blockers"
                ),
                "icv_starvation_vehicle_count": 0,
                "unnecessary_wait_count": 1,
                "starvation_guard_timeout_count": 0,
                "reservation_slot_safety_denial_count": 0,
                "maximum_avoidable_icv_request_wait_seconds": 0.0,
                "maximum_first_request_to_grant_seconds": 1.0,
                "maximum_service_ready_to_grant_seconds": 0.2,
                "service_ready_without_grant_vehicle_count": 0,
                "training_terminated_early": False,
            }

    monkeypatch.setattr(curriculum_dataset, "RuleEpisodeRunner", Runner)
    result = generate_curriculum_training_corpus(
        project_root=PROJECT_ROOT,
        output_root=tmp_path,
        stage_ids=(3,),
        seeds=(7,),
    )

    assert result["all_hard_errors_zero"] is True
    assert result["all_surrogate_safety_passed"] is True
    assert result["all_efficiency_audits_passed"] is False
    assert result["scenarios"][0]["unnecessary_wait_count"] == 1
