from pathlib import Path

from src.training.curriculum_acceptance import audit_curriculum_contracts


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_all_curriculum_scenario_contracts_are_explicit_and_consistent() -> None:
    audit = audit_curriculum_contracts(PROJECT_ROOT)

    assert audit["stage_count"] == 8
    assert audit["unique_stage_output_paths"] is True
    assert audit["all_contracts_passed"] is True
    assert all(stage["checks"]["spawn_outside_control_zone"] for stage in audit["stages"])
    assert all(stage["checks"]["native_hdv_execution"] for stage in audit["stages"])
    mixed = [stage for stage in audit["stages"] if stage["stage_id"] >= 3]
    assert [stage["fixed_icv_penetration"] for stage in mixed] == [
        0.1,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
    ]
    assert all(stage["checks"]["ssm_enabled_when_mixed"] for stage in mixed)
