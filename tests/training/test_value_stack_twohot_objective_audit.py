from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_twohot_objective_audit")


def _json(name: str) -> dict:
    return json.loads((RUN_DIR / name).read_text(encoding="utf-8"))


def _rows(name: str) -> list[dict[str, str]]:
    with (RUN_DIR / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _split_rows(name: str, split: str) -> list[dict[str, str]]:
    return [row for row in _rows(name) if row["split"] == split]


def test_twohot_objective_audit_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "slowtar_fix_audit.json",
        "dataset_usage_audit.json",
        "twohot_bins_audit.json",
        "fixed_target_value_objective_updates.csv",
        "probability_mass_shift.csv",
        "raw_expectation_decode_comparison.csv",
        "target_distribution_audit.csv",
        "raw_error_group_breakdown.csv",
        "logit_gradient_direction.csv",
        "twohot_objective_diagnosis.json",
        "hard_error_summary.json",
        "raw_mae_by_update.png",
        "transformed_ce_loss_by_update.png",
        "target_bin_mass_by_update.png",
        "negative_mass_by_update.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_twohot_audit_resumes_step100_and_runs_only_fixed_target_updates() -> None:
    manifest = _json("run_manifest.json")
    resume = _json("resume_from_100_audit.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert resume["ready_to_resume_from_step_100"] is True
    assert manifest["fixed_target_updates"] == 10
    assert manifest["optimizer_state_source"] == "fresh_for_fixed_target_diagnostic"
    assert manifest["ready_for_longer_training"] is False
    assert manifest["seed100_accessed"] is False


def test_twohot_audit_uses_slowtar_false_as_only_config_change() -> None:
    audit = _json("slowtar_fix_audit.json")
    assert audit["original_slowtar"] is True
    assert audit["effective_slowtar"] is False
    assert audit["all_other_tracked_parameters_unchanged"] is True
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_stack_twohot_objective_audit"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["single_factor_condition"] == "value_stack.slowtar=false"


def test_fixed_target_update_rows_cover_train_and_validation() -> None:
    train = _split_rows("fixed_target_value_objective_updates.csv", "train")
    validation = _split_rows("fixed_target_value_objective_updates.csv", "validation_seed42")
    assert [int(row["update"]) for row in train] == list(range(0, 11))
    assert [int(row["update"]) for row in validation] == list(range(0, 11))


def test_transformed_ce_decreases_while_raw_mae_increases() -> None:
    manifest = _json("run_manifest.json")
    diagnosis = _json("twohot_objective_diagnosis.json")
    assert manifest["train_transformed_loss_final"] < manifest["train_transformed_loss_initial"]
    assert manifest["train_raw_mae_final"] > manifest["train_raw_mae_initial"]
    assert manifest["validation_raw_mae_final"] > manifest["validation_raw_mae_initial"]
    assert diagnosis["transformed_ce_loss_decreased"] is True
    assert diagnosis["train_raw_mae_increased"] is True
    assert diagnosis["validation_raw_mae_increased"] is True


def test_target_probability_mass_increases_without_target_drift() -> None:
    updates = _split_rows("fixed_target_value_objective_updates.csv", "train")
    targets = _split_rows("target_distribution_audit.csv", "train")
    assert float(updates[-1]["target_bin_mass"]) > float(updates[0]["target_bin_mass"])
    assert float(updates[-1]["target_weighted_probability"]) > float(updates[0]["target_weighted_probability"])
    assert float(targets[-1]["target_raw_mean"]) == float(targets[0]["target_raw_mean"])
    assert float(targets[-1]["target_raw_std"]) == float(targets[0]["target_raw_std"])


def test_twohot_decode_and_reconstruction_are_recorded() -> None:
    diagnosis = _json("twohot_objective_diagnosis.json")
    decode = _split_rows("raw_expectation_decode_comparison.csv", "train")
    assert float(decode[-1]["target_twohot_reconstruction_mae"]) < 1e-6
    assert float(decode[-1]["target_twohot_reconstruction_max_error"]) < 1e-5
    assert float(decode[-1]["official_naive_decode_abs_max"]) > 0.1
    assert diagnosis["official_decode_matches_naive_within"] == float(decode[-1]["official_naive_decode_abs_max"])


def test_raw_error_group_breakdown_identifies_worsening_and_improvement() -> None:
    diagnosis = _json("twohot_objective_diagnosis.json")
    assert "abs_target_lt_0_1" in diagnosis["groups_with_raw_mae_worsening"]
    assert "target_negative" in diagnosis["groups_with_raw_mae_worsening"]
    assert "target_positive" in diagnosis["groups_with_raw_mae_worsening"]
    assert "abs_target_1_to_5" in diagnosis["groups_with_raw_mae_improvement"]
    assert "abs_target_gt_5" in diagnosis["groups_with_raw_mae_improvement"]


def test_direct_logit_gradient_diagnostic_is_finite() -> None:
    rows = _rows("logit_gradient_direction.csv")
    assert [float(row["diagnostic_step_size"]) for row in rows] == [0.001, 0.01, 0.1, 1.0]
    assert float(rows[-1]["ce_loss"]) < float(rows[0]["ce_loss"])
    assert all(abs(float(row["raw_prediction_mean"])) < 1.0 for row in rows)


def test_world_model_actor_slow_value_and_norm_state_not_updated() -> None:
    hard = _json("hard_error_summary.json")["hard_error_counts"]
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0


def test_all_twohot_objective_hard_errors_zero() -> None:
    summary = _json("hard_error_summary.json")
    assert summary["all_hard_errors_zero"] is True
    assert all(value == 0 for value in summary["hard_error_counts"].values())
