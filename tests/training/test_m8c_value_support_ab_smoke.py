from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/m8c_value_support_ab_smoke")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _row(name: str, **match: str) -> dict[str, str]:
    for row in _rows(name):
        if all(row[key] == value for key, value in match.items()):
            return row
    raise AssertionError(f"No row in {name} matching {match}")


def test_value_support_ab_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "dataset_usage_audit.json",
        "resume_from_100_audit.json",
        "support_metadata_ab.json",
        "schema_v2_migration_audit.json",
        "stage0_migration_validation.csv",
        "stage1_ab_value_metrics.csv",
        "stage1_gate.json",
        "hard_error_summary.json",
        "m8c_value_support_ab_smoke.md",
    ):
        assert (RUN_DIR / name).exists(), name


def test_stage0_schema_v2_requires_matching_support_metadata() -> None:
    audit = _json("schema_v2_migration_audit.json")
    assert audit["schema_version"] == "vehicle_actor_critic_value_stack_v2"
    assert audit["support_metadata_required"] is True
    assert audit["support_mismatch_raises_error"] is True
    assert audit["stage0_ready_for_stage1"] is True
    for condition in ("A_official_support_control", "B_vehicle_specific_support"):
        row = _row("stage0_migration_validation.csv", condition=condition)
        assert row["support_metadata_present"] == "True"
        assert row["load_matches_support"] == "True"
        assert row["mismatched_support_rejected"] == "True"


def test_stage0_migration_keeps_hidden_reinitializes_output_and_resets_optimizer() -> None:
    official = _row("stage0_migration_validation.csv", condition="A_official_support_control")
    vehicle = _row("stage0_migration_validation.csv", condition="B_vehicle_specific_support")
    for row in (official, vehicle):
        assert row["hidden_layers_inherited"] == "True"
        assert row["final_logits_reinitialized"] == "True"
        assert row["slow_value_initialized_from_online"] == "True"
        assert row["old_value_optimizer_moments_not_loaded"] == "True"
        assert int(row["old_optimizer_count_max"]) == 100
        assert int(row["new_optimizer_count_max"]) == 0
        assert row["normalization_reset"] == "True"
    assert official["new_optimizer_state_hash"] == vehicle["new_optimizer_state_hash"]
    assert official["same_seed_final_layer_equal_across_conditions"] == "True"
    assert vehicle["same_seed_final_layer_equal_across_conditions"] == "True"


def test_ab_conditions_differ_only_by_support_range() -> None:
    metadata = _json("support_metadata_ab.json")
    official = metadata["A_official_support_control"]
    vehicle = metadata["B_vehicle_specific_support"]
    assert official["support_type"] == "official_dreamerv3_z20"
    assert vehicle["support_type"] == "vehicle_train_absmax_margin"
    assert official["bin_count"] == vehicle["bin_count"] == 255
    assert official["symlog_min"] == -20.0
    assert official["symlog_max"] == 20.0
    assert abs(float(vehicle["symlog_min"]) + 3.2506163120269775) < 1e-9
    assert abs(float(vehicle["symlog_max"]) - 3.2506163120269775) < 1e-9
    manifest = _json("run_manifest.json")
    assert manifest["only_key_variable"] == "support_range"
    assert manifest["training_scope"] == "online_value_head_only_fixed_target"


def test_stage1_runs_fixed_target_25_updates_and_no_stage2() -> None:
    rows = _rows("stage1_ab_value_metrics.csv")
    conditions = {row["condition"] for row in rows}
    splits = {row["split"] for row in rows}
    steps = {int(row["step"]) for row in rows}
    assert conditions == {"A_official_support_control", "B_vehicle_specific_support"}
    assert splits == {"train", "validation_seed42"}
    assert steps == {0, 1, 2, 5, 10, 15, 20, 25}
    manifest = _json("run_manifest.json")
    assert manifest["stage1_fixed_target_updates"] == 25
    assert manifest["stage2_dynamic_bootstrap_executed"] is False


def test_vehicle_support_passes_gate_and_beats_official_raw_validation_mae() -> None:
    gate = _json("stage1_gate.json")
    assert gate["stage1_passed"] is True
    assert gate["ready_for_dynamic_value_only_smoke_next_round"] is True
    assert gate["stage2_executed"] is False
    assert gate["vehicle_validation_raw_mae_step25"] < gate["official_validation_raw_mae_step25"]
    assert gate["vehicle_validation_raw_mae_delta"] < 0
    assert gate["official_validation_raw_mae_delta"] > 0


def test_vehicle_support_reduces_tail_contribution_and_metric_misalignment() -> None:
    gate = _json("stage1_gate.json")
    assert gate["vehicle_tail_abs_contribution_step25"] < 10.0
    assert gate["official_tail_abs_contribution_step25"] > 1_000_000.0
    assert gate["vehicle_ce_raw_worsened_ratio_step25"] < gate["official_ce_raw_worsened_ratio_step25"]
    assert gate["vehicle_ce_raw_worsened_ratio_step25"] < 0.25
    assert gate["official_ce_raw_worsened_ratio_step25"] > 0.75


def test_value_support_ab_does_not_update_forbidden_components_or_access_seed100_sumo() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["world_model_update_count"] == 0
    assert manifest["actor_update_count"] == 0
    assert manifest["slow_value_update_count"] == 0
    assert manifest["normalization_update_count"] == 0
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0


def test_all_value_support_ab_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())

