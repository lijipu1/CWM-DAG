from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


RUN_DIR = Path("outputs/vehicle_dreamer/value_stack_twohot_decode_target_scale_audit")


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


def _split_rows(name: str, split: str) -> list[dict[str, str]]:
    return [row for row in _rows(name) if row["split"] == split]


def test_twohot_decode_scale_audit_outputs_exist() -> None:
    for name in (
        "run_manifest.json",
        "effective_config.yaml",
        "resume_from_100_audit.json",
        "slowtar_fix_audit.json",
        "dataset_usage_audit.json",
        "twohot_bins_audit.json",
        "validation_static_sample_decode_audit.csv",
        "decode_group_statistics.csv",
        "decode_sensitivity_audit.csv",
        "bin_mapping.csv",
        "fixed_target_decode_replay.csv",
        "sample_update_decode_movement.csv",
        "ce_raw_outcome_summary.csv",
        "decode_case_studies.csv",
        "twohot_decode_target_scale_diagnosis.json",
        "hard_error_summary.json",
        "raw_target_vs_prediction_update0.png",
        "raw_target_vs_prediction_update10.png",
        "raw_target_vs_prediction_error_update0.png",
        "raw_target_vs_prediction_error_update10.png",
        "target_magnitude_vs_delta_raw_mae.png",
        "target_magnitude_vs_local_decode_sensitivity.png",
        "target_bin_probability_improvement_vs_delta_raw_error.png",
        "symlog_bin_index_to_raw_value.png",
    ):
        assert (RUN_DIR / name).exists(), name


def test_decode_scale_audit_resumes_step100_and_stays_within_constraints() -> None:
    manifest = _json("run_manifest.json")
    dataset = _json("dataset_usage_audit.json")
    resume = _json("resume_from_100_audit.json")
    assert manifest["resumed_global_step"] == 100
    assert manifest["resumed_from_checkpoint"].endswith("value_stack_joint_smoke_100/final_checkpoint")
    assert resume["ready_to_resume_from_step_100"] is True
    assert manifest["fixed_target_updates"] == 10
    assert manifest["snapshot_updates"] == [0, 1, 2, 5, 10]
    assert manifest["weighting_enabled"] is False
    assert manifest["twohot_encode_decode_modified"] is False
    assert manifest["raw_mae_formal_training_loss_added"] is False
    assert manifest["ready_for_longer_training"] is False
    assert manifest["backend"] == "gpu"
    assert any("cuda" in device.lower() for device in manifest["devices"])
    assert dataset["same_replay_batch_latent_lambda_target_distribution_as_M8C_3_13"] is True
    assert dataset["seed42_gradient_access"] is False
    assert dataset["seed100_accessed"] is False
    assert dataset["sumo_accessed"] is False


def test_decode_scale_audit_uses_slowtar_false_without_training_knob_changes() -> None:
    audit = _json("slowtar_fix_audit.json")
    assert audit["original_slowtar"] is True
    assert audit["effective_slowtar"] is False
    assert audit["all_other_tracked_parameters_unchanged"] is True
    effective = yaml.safe_load((RUN_DIR / "effective_config.yaml").read_text(encoding="utf-8"))
    stage = effective["stages"]["value_stack_twohot_decode_target_scale_audit"]
    assert stage["value_stack"]["slowtar"] is False
    assert stage["single_factor_condition"] == "two-hot raw decode and target scale audit only"
    for forbidden in ("reward", "lambda", "tau", "learning_rate", "bins", "twohot_encode_decode", "weighting"):
        assert forbidden in stage["forbidden_changes"]


def test_twohot_encode_decode_is_consistent_but_bin_mapping_is_nonuniform() -> None:
    diagnosis = _json("twohot_decode_target_scale_diagnosis.json")
    assert diagnosis["twohot_target_encode_reconstruction_consistent"] is True
    assert diagnosis["twohot_probability_normalization_consistent"] is True
    assert diagnosis["twohot_encode_decode_math_consistent"] is True
    assert diagnosis["target_twohot_reconstruction_max_abs_error_validation_update0"] < 1e-5
    assert diagnosis["probability_sum_max_error_validation_update0"] < 1e-5
    assert diagnosis["symlog_bin_to_raw_mapping_highly_nonuniform"] is True
    assert diagnosis["bin_raw_spacing_max_to_min_ratio"] > 1_000_000.0
    assert diagnosis["decode_expectation_order_numerically_sensitive"] is True


def test_decode_sensitivity_matches_analytic_and_is_not_largest_near_zero() -> None:
    diagnosis = _json("twohot_decode_target_scale_diagnosis.json")
    near = _row("decode_group_statistics.csv", split="validation_seed42", group="G1_abs_target_lt_0_1")
    medium = _row("decode_group_statistics.csv", split="validation_seed42", group="G3_abs_target_1_to_5")
    large = _row("decode_group_statistics.csv", split="validation_seed42", group="G4_abs_target_ge_5")
    assert diagnosis["finite_diff_decode_sensitivity_matches_analytic"] is True
    assert diagnosis["finite_diff_vs_analytic_decode_sensitivity_abs_error_max"] < 1e-3
    assert diagnosis["near_zero_has_higher_local_decode_sensitivity_than_medium_or_large"] is False
    assert float(near["local_decode_sensitivity_abs_max_mean"]) < float(medium["local_decode_sensitivity_abs_max_mean"])
    assert float(near["local_decode_sensitivity_abs_max_mean"]) < float(large["local_decode_sensitivity_abs_max_mean"])
    assert float(near["average_active_bin_spacing_raw"]) < float(large["average_active_bin_spacing_raw"])


def test_fixed_target_updates_reduce_ce_but_increase_raw_mae() -> None:
    train = _split_rows("fixed_target_decode_replay.csv", "train")
    validation = _split_rows("fixed_target_decode_replay.csv", "validation_seed42")
    assert [int(row["update"]) for row in train] == [0, 1, 2, 5, 10]
    assert [int(row["update"]) for row in validation] == [0, 1, 2, 5, 10]
    assert float(train[-1]["transformed_ce"]) < float(train[0]["transformed_ce"])
    assert float(validation[-1]["transformed_ce"]) < float(validation[0]["transformed_ce"])
    assert float(train[-1]["raw_mae"]) > float(train[0]["raw_mae"])
    assert float(validation[-1]["raw_mae"]) > float(validation[0]["raw_mae"])
    assert float(validation[-1]["target_bin_probability_mass"]) > float(validation[0]["target_bin_probability_mass"])
    assert float(validation[-1]["raw_prediction_delta_mean"]) < 0.0


def test_ce_improvement_raw_mae_worsening_is_concentrated_in_near_zero_and_positive_targets() -> None:
    all_row = _row("ce_raw_outcome_summary.csv", split="validation_seed42", group="all_samples")
    near = _row("ce_raw_outcome_summary.csv", split="validation_seed42", group="G1_abs_target_lt_0_1")
    positive = _row("ce_raw_outcome_summary.csv", split="validation_seed42", group="target_positive")
    large = _row("ce_raw_outcome_summary.csv", split="validation_seed42", group="G4_abs_target_ge_5")
    assert float(all_row["ce_improved_raw_mae_worse_ratio"]) >= 0.80
    assert float(near["ce_improved_raw_mae_worse_ratio"]) > 0.90
    assert float(positive["ce_improved_raw_mae_worse_ratio"]) > 0.95
    assert float(large["ce_improved_raw_mae_worse_ratio"]) == 0.0
    assert float(large["mean_delta_raw_abs_error"]) < 0.0


def test_diagnosis_does_not_overstate_decode_sensitivity_as_root_cause() -> None:
    diagnosis = _json("twohot_decode_target_scale_diagnosis.json")
    assert diagnosis["clear_decode_sensitivity_or_scale_calibration_root_cause"] is False
    assert "systematic prediction bias" in diagnosis["root_cause_statement"]
    assert diagnosis["next_single_factor_candidate"].startswith("M8C-3.16 value-head CE update bias audit")
    assert diagnosis["do_not_continue_automatically"] is True


def test_no_world_model_actor_slow_value_normalization_seed100_or_sumo_access() -> None:
    summary = _json("hard_error_summary.json")
    hard = summary["hard_error_counts"]
    assert summary["all_hard_errors_zero"] is True
    assert hard["world_model_parameter_update_count"] == 0
    assert hard["actor_parameter_update_count"] == 0
    assert hard["slow_value_update_count"] == 0
    assert hard["normalization_update_count"] == 0
    assert hard["seed42_gradient_access_count"] == 0
    assert hard["seed100_access_count"] == 0
    assert hard["cpu_fallback_count"] == 0
    assert hard["sumo_access_count"] == 0
    assert all(value == 0 for value in hard.values())
