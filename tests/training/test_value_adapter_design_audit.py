from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/value_head_adapter_design")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_m8c29_outputs_exist() -> None:
    for name in (
        "official_value_pipeline_audit.json",
        "vehicle_value_pipeline_audit.json",
        "official_vs_vehicle_value_pipeline.csv",
        "normalization_state_lifecycle.json",
        "checkpoint_state_compatibility.json",
        "continuation_semantics_reaudit.json",
        "candidate_adapter_designs.json",
        "selected_adapter_design.json",
        "implementation_plan.md",
    ):
        assert (RUN_DIR / name).exists()


def test_official_value_path_identifies_twohot_and_normalization() -> None:
    audit = _json("official_value_pipeline_audit.json")
    value_step = next(row for row in audit["pipeline"] if row["step"] == "value representation")
    assert value_step["implementation"] == "config.value.output=symexp_twohot, bins=255"
    norm_step = next(row for row in audit["pipeline"] if row["step"] == "normalization states")
    assert "retnorm" in norm_step["default_config"]
    assert audit["target_critic_role"].startswith("Official path uses SlowModel")


def test_vehicle_path_records_raw_scalar_critic_gap() -> None:
    audit = _json("vehicle_value_pipeline_audit.json")
    critic = next(row for row in audit["pipeline"] if row["step"] == "Critic")
    assert critic["representation"] == "raw scalar"
    assert "symexp_twohot" in critic["missing"]
    assert audit["known_failure_from_M8C_2_8"]["critic_instability_type"] == "bootstrap_target_drift"


def test_difference_matrix_marks_required_value_changes() -> None:
    rows = _rows("official_vs_vehicle_value_pipeline.csv")
    by_module = {row["module"]: row for row in rows}
    assert by_module["value head"]["missing"] == "True"
    assert by_module["return normalization"]["missing"] == "True"
    assert by_module["Critic loss scale"]["numerical risk"] == "high"
    assert by_module["lambda return"]["compatible"] == "True"


def test_normalization_state_boundaries_are_train_only() -> None:
    lifecycle = _json("normalization_state_lifecycle.json")
    assert "Only train imagined returns" in lifecycle["update_rules"]["train_imagination"]
    assert "update=False" in lifecycle["update_rules"]["seed42_validation"]
    assert "inaccessible" in lifecycle["update_rules"]["seed100"]
    assert "original raw return/value scale" in lifecycle["metric_rules"]["validation_mae"]


def test_checkpoint_plan_adds_normalization_state() -> None:
    checkpoint = _json("checkpoint_state_compatibility.json")
    missing = checkpoint["current_actor_critic_checkpoint"]["missing_for_official_value_path"]
    assert "retnorm variables" in missing
    assert "slow value update counter" in missing
    assert checkpoint["recommended_schema"]["schema_version"] == "vehicle_actor_critic_value_stack_v1"


def test_continuation_semantics_interprets_near_one_without_modification() -> None:
    audit = _json("continuation_semantics_reaudit.json")
    assert audit["current_definition"]["truncated_grant_expired_before_entry"] == 1
    assert audit["current_definition"]["terminated_normal_completion"] == 0
    assert audit["do_not_change_in_M8C_2_9"] is True
    assert "bootstrap accumulation" in audit["reaudit_result"]


def test_selected_design_is_adapter_implementation_not_training() -> None:
    selected = _json("selected_adapter_design.json")
    assert selected["selected_design_id"] == "A_value_stack_inside_vehicle_adapter"
    assert selected["ready_for_adapter_implementation"] is True
    assert selected["ready_for_training"] is False
    assert "custom normalization algorithm" in selected["not_allowed_in_implementation"]


def test_summary_preserves_no_training_and_no_seed100_boundaries() -> None:
    summary = _json("value_adapter_design_audit_summary.json")
    assert summary["training_executed"] is False
    assert summary["sumo_executed"] is False
    assert summary["seed100_accessed"] is False
    assert summary["world_model_modified"] is False
    assert summary["custom_normalization_added"] is False
    assert summary["lambda_return_formula_modified"] is False
