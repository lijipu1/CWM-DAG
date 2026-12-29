from __future__ import annotations

import csv
import json
from pathlib import Path


RUN_DIR = Path("outputs/vehicle_dreamer/m8c_d5a_value_support_dynamic_target_value_only_smoke")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_d5a_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "dataset_usage_audit.json",
        "support_metadata.json",
        "dynamic_value_training.csv",
        "seed42_validation_history.csv",
        "lambda_bootstrap_history.csv",
        "dynamic_value_gate.json",
        "checkpoint_restore_audit.json",
        "hard_error_summary.json",
        "m8c_value_support_dynamic_value_only_smoke.md",
        "final_checkpoint/checkpoint.pkl",
        "final_checkpoint/manifest.json",
    ):
        assert (RUN_DIR / name).exists(), name


def test_d5a_uses_vehicle_support_and_schema_v2() -> None:
    manifest = _json("run_manifest.json")
    support = _json("support_metadata.json")
    assert manifest["stage"] == "M8C-D5A_vehicle_specific_value_support_dynamic_target_value_only_smoke"
    assert manifest["schema_version"] == "vehicle_actor_critic_value_stack_v2"
    assert support["support_type"] == "vehicle_train_absmax_margin"
    assert support["support_source"] == "train_seeds_7_13_21_lambda_return_targets_only"
    assert support["bin_count"] == 255
    assert abs(support["symlog_min"] + 3.2506163120269775) < 1e-9
    assert abs(support["symlog_max"] - 3.2506163120269775) < 1e-9


def test_d5a_runs_25_updates_and_does_not_execute_d5b_or_sumo() -> None:
    manifest = _json("run_manifest.json")
    rows = _rows("dynamic_value_training.csv")
    assert manifest["updates"] == 25
    assert manifest["final_global_step_label"] == 125
    assert manifest["dynamic_lambda_return_target"] is True
    assert manifest["slow_value_ema_update"] is False
    assert manifest["stage2_or_sumo_executed"] is False
    assert {int(row["step"]) for row in rows} == {0, 1, 2, 5, 10, 15, 20, 25}
    assert {row["split"] for row in rows} == {"train", "validation_seed42"}


def test_d5a_freezes_world_model_actors_slow_value_and_normalization() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["world_model_update_count"] == 0
    assert manifest["actor_update_count"] == 0
    assert manifest["slow_value_update_count"] == 0
    assert manifest["normalization_update_count"] == 0
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0


def test_d5a_dynamic_target_smoke_passes_gate() -> None:
    gate = _json("dynamic_value_gate.json")
    assert gate["d5a_dynamic_target_value_only_passed"] is True
    assert gate["ready_for_d5b_restore_slow_value_ema"] is True
    assert gate["ready_for_actor_or_sumo"] is False
    assert all(gate["checks"].values())
    assert gate["validation_raw_mae_step25"] <= gate["validation_raw_mae_step0"] * 1.05
    assert gate["validation_raw_mae_step25"] <= gate["d4_fixed_target_validation_raw_mae_step25"] + 0.03
    assert gate["bootstrap_ratio_step25"] < 0.05
    assert gate["lambda_return_target_drift_abs_mean_step25"] < 0.05
    assert gate["tail_raw_contribution_step25"] < 10.0
    assert gate["ce_improved_raw_worsened_ratio_step25"] < 0.5


def test_d5a_records_gradient_parameter_and_slow_update_norms() -> None:
    rows = _rows("dynamic_value_training.csv")
    train25 = [row for row in rows if row["split"] == "train" and row["step"] == "25"][-1]
    val25 = [row for row in rows if row["split"] == "validation_seed42" and row["step"] == "25"][-1]
    assert float(train25["gradient_norm"]) > 0.0
    assert float(train25["value_head_update_norm_from_initial"]) > 0.0
    assert float(train25["slow_value_update_norm"]) == 0.0
    assert float(val25["slow_value_update_norm"]) == 0.0


def test_d5a_checkpoint_restore_is_consistent_with_support_metadata() -> None:
    restore = _json("checkpoint_restore_audit.json")
    assert restore["checkpoint_restore_executed"] is True
    assert restore["schema_version"] == "vehicle_actor_critic_value_stack_v2"
    assert restore["support_metadata_restored"] is True
    assert restore["global_step_restored"] is True
    assert restore["value_stack_restored"] is True


def test_d5a_does_not_access_seed100_seed42_gradient_or_sumo() -> None:
    manifest = _json("run_manifest.json")
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert manifest["seed100_accessed"] is False
    assert manifest["sumo_accessed"] is False
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["sumo_access_count"] == 0


def test_all_d5a_hard_errors_zero() -> None:
    hard = _json("hard_error_summary.json")
    assert hard["all_hard_errors_zero"] is True
    assert all(value == 0 for value in hard["hard_error_counts"].values())

